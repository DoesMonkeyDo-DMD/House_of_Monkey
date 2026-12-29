"""Suggest reaction paths as a network: A.B -> intermediates -> products.

1. States: A.B, every intermediate known to the rules, and every net product.
2. Every pair of states is a possible step. A quick survey (seconds) follows the atoms from
   one state to the next and accepts or rejects the step, with the reason.
3. An intermediate with several ways out is a branch point and can join different paths.
4. CI-NEB runs on the accepted paths only, on all steps, or not at all.

The survey is a geometric screen. Its peak energy comes from an unrelaxed path and only
ranks alternatives; it is not a barrier.
"""

import csv
import os
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from . import helper
from .atom_mapping import mapped_changes
from .byproducts import byproduct, eliminations, tautomer_key
from .mechanism import (FOUND, build, confirm, difference, intermediates, longest_transfer, pair, plain_smiles,
                        relabel, run_step)
from .molecules import DEFAULT_MAX_FRAGMENT_GAP, KJ, edit, load, read_xyz, validate
from .output_writer import final_title, write_xyz
from .neb_report import write_result
from house_of_monkey.common.messages import advise
from house_of_monkey.common.report import SILENT
from .results_layout import (NEB_TABLE, NEBS, arrange, describe_states, end_note, endpoint_states, neb_row, pair_name,
                             rename_states, replace_codes, write_structures, write_table)

ERRORS = (ValueError, RuntimeError, OSError, ArithmeticError, np.linalg.LinAlgError)
PATHS = 'start end decision reason bond_changes H_jump_A direction_deg survey_peak_kJ edits'.split()
STEPS = NEBS+['attempts']
LATE = 'Not surveyed before the time limit'


def text_edits(edits):
    return ' '.join(f'{i+1}-{j+1}={v}' for i, j, v in edits)


def original_orders(mol, edits):
    """Edits that restore the reactant bonds."""
    result = []
    for i, j, _ in edits:
        bond = mol.GetBondBetweenAtoms(i, j)
        result.append((*pair(i, j), 0 if bond is None else int(bond.GetBondTypeAsDouble())))
    return result


def bond_changes(mol, first, second):
    """Number of connections made or broken; a change of bond order alone does not count."""
    before = edit(mol, first) if first else mol
    return sum((before.GetBondBetweenAtoms(i, j) is not None) != bool(v) for i, j, v in difference(mol, first, second))


def canonical(mol, net):
    """Use the lowest-numbered equivalent H, so states of different channels can be compared."""
    nuc = net[0][0]
    used = [(j if i == nuc else i) for i, j, v in net if not v and nuc in (i, j)]
    used = [h for h in used if mol.GetAtomWithIdx(h).GetAtomicNum() == 1]
    every = sorted(a.GetIdx() for a in mol.GetAtomWithIdx(nuc).GetNeighbors() if a.GetAtomicNum() == 1)
    swap = dict(zip(used, every))
    for h in every:
        if h not in swap:
            swap[h] = next(k for k in every if k not in swap.values())
    return [(swap.get(i, i), swap.get(j, j), v) for i, j, v in net]


def network(mol, channels, labels, max_changes=3, search=True):
    """States and possible steps. channels: list of (product id, reaction, mapped edits).

    search also proposes products that no rule names, by losing a small molecule from an adduct.
    """
    nodes = {'A.B': dict(kind='start', edits=[], name='A.B complex', smiles=plain_smiles(mol), sites=set())}
    known = {}

    def add(kind, title, state, product):
        key = plain_smiles(edit(mol, state))
        site = tuple(state[0][:2])
        if key in known:
            nodes[known[key]]['sites'].add(site)
            if kind == 'intermediate' and nodes[known[key]]['kind'] == 'product':
                nodes[known[key]]['kind'] = kind
            return known[key]
        number = sum(n['kind'] == 'intermediate' for n in nodes.values())+1
        tag = product if kind == 'product' else f'INT{number}'
        nodes[tag] = dict(kind=kind, edits=state, smiles=key, sites={site},
                          name=f'{title} at {labels[state[0][1]]}')
        known[key] = tag
        return tag

    stepwise = set()
    nets = [(product, reaction, canonical(mol, net)) for product, reaction, net in channels]
    for product, _, net in nets:
        for title, state in intermediates(mol, net).values():
            add('intermediate', title, state, product)
            stepwise.add(product)
    for product, reaction, net in nets:
        tag = add('product', reaction, net, product)
        if product in stepwise:
            stepwise.add(tag)
    for node in nodes.values():
        node.update(source='known rule', byproduct='' if node['kind'] != 'product' else byproduct(edit(mol, node['edits'])))
    sources = {}
    if search:
        reactants = tautomer_key(mol)
        for node in nodes.values():
            if node['kind'] == 'product':
                node['family'] = tautomer_key(edit(mol, node['edits']))
        for parent in [t for t, n in nodes.items() if n['kind'] != 'start']:
            for state in eliminations(mol, nodes[parent]['edits']):
                graph = edit(mol, state)
                smiles = plain_smiles(graph)
                family = tautomer_key(graph)
                if family == reactants:
                    continue                    # only the way back to A + B, or to a tautomer of them
                if smiles in known:
                    sources.setdefault(known[smiles], set()).add(parent)
                    continue
                tag = f'PD_G{sum(n["source"] == "guess" for n in nodes.values())+1}'
                lost = byproduct(graph)
                nodes[tag] = dict(kind='product', edits=state, smiles=smiles, sites={tuple(state[0][:2])}, source='guess',
                                  family=family, byproduct=lost, name=f'loss of {lost} from {parent}')
                known[smiles] = tag
                sources[tag] = {parent}
                stepwise.add(tag)
    steps = []
    tags = list(nodes)
    rank = {'start': 0, 'intermediate': 1, 'product': 2}
    for i, first in enumerate(tags):
        for second in tags[i+1:]:
            a, b = sorted((first, second), key=lambda t: rank[nodes[t]['kind']])
            if nodes[a]['kind'] == 'product':
                # An addition product can still lose a small molecule; other product pairs are not steps.
                if a in sources.get(b, ()):
                    pass
                elif b in sources.get(a, ()):
                    a, b = b, a
                else:
                    continue
            count = bond_changes(mol, nodes[a]['edits'], nodes[b]['edits'])
            step = dict(id=f'P{len(steps)+1:02d}', start=a, end=b, bond_changes=count, decision='', reason='')
            # One-step reactions without a known intermediate keep their concerted path.
            if count > max_changes and not (a == 'A.B' and b not in stepwise and nodes[b]['kind'] == 'product'):
                step.update(decision='rejected', reason=f'{count} bonds change at once (limit {max_changes}); '
                                                        'not an elementary step')
            steps.append(step)
    return nodes, steps


def direction(graph, start, end, changes):
    """Largest angle between the motion of a forming pair and the line that joins the pair."""
    worst = 0.
    for i, j, order in changes:
        if order and graph.GetBondBetweenAtoms(i, j) is None:
            line, motion = start[j]-start[i], (end[j]-end[i])-(start[j]-start[i])
            size = np.linalg.norm(line)*np.linalg.norm(motion)
            if size > 1e-9:
                worst = max(worst, float(np.degrees(np.arccos(np.clip(-line@motion/size, -1, 1)))))
    return worst


def survey(job):
    """Build the end state of one step for one H choice and follow the atoms towards it."""
    from house_of_monkey.common.qm import BOHR, XTB
    from .path_geometry import prepare_adaptive_band

    args, step, state, target, changes, xyz, energy, pose, center = job
    result = dict(step=step, pose=pose, edits=changes, start_edits=state, start=xyz, start_kJ=energy, reason='',
                  peak=np.inf, end=None)
    if args.deadline and time.time() > args.deadline:
        return dict(result, reason=LATE)
    a, ea, _ = load(args.A)
    b, eb, _ = load(args.B)
    mol, elements = Chem.CombineMols(a, b), ea+eb
    try:
        graph = edit(mol, state) if state else mol
        new, end, final = build(args, graph, xyz, elements, len(ea), changes, center)
        if plain_smiles(new) != plain_smiles(edit(mol, target)):
            raise ValueError('The built state is not the intended one')
        result.update(end=end, end_kJ=final, end_edits=target)
        far = longest_transfer(((graph, xyz), (new, end)), changes)
        result['far'] = far
        if far > args.shuttle_distance:
            result['reason'] = (f'H must jump between atoms {far:.1f} A apart (limit {args.shuttle_distance:.1f}); '
                                'needs a proton shuttle such as solvent or a second amine')
            result['shuttle'] = True      # only this stands against the step; a helper search may still try it
            if args.run != 'all':
                return result
        starts = [(xyz, energy, False)]
        if not state:
            # A.B rebuilt backwards from the adduct faces the same way as the adduct.
            try:
                _, back, back_energy = build(args, new, end, elements, len(ea),
                                   difference(mol, changes, original_orders(mol, changes)), center)
                starts.append((back, back_energy, True))
            except ERRORS:
                pass
        i, j, _ = next(e for e in changes if e[2] and graph.GetBondBetweenAtoms(*e[:2]) is None)
        nuc, elec = (j, i) if elements[i] == 'H' else (i, j)
        failures = []
        for start, start_energy, rebuilt in starts:
            try:
                band, _, _, reason, *_ = prepare_adaptive_band(graph, elements, start, end, changes, nuc, elec,
                                                              args.images, args.profile, args.images)
                if reason:
                    raise ValueError(reason)
                engine = XTB(elements, start/BOHR, args.solvent)
                energies = [engine(frame/BOHR)[0]*2625.499639 for frame in band]
                peak = max(energies)-energy
            except ERRORS as error:
                failures.append(str(error))
                continue
            if peak < result['peak']:
                result.update(peak=peak, start=start, start_kJ=start_energy, rebuilt=rebuilt,
                              angle=direction(graph, start, end, changes))
        if not np.isfinite(result['peak']) and not result['reason']:
            result['reason'] = 'Atoms collide or bonds distort on the way: '+(failures[0] if failures else 'no path')
    except ERRORS as error:
        result['reason'] = result['reason'] or str(error)
    return result


def calculate(job):
    """CI-NEB and TS check of one candidate (one pose and one H choice) of a step."""
    args, step, name, option = job
    first, last = name.split('_try')[0].split('-')
    row = dict(step, step=step['id'], id=name, start=first, status='no_TS', reason='', edits=text_edits(option['edits']))
    if args.deadline and time.time() > args.deadline:
        return dict(row, status='time_limit', reason='Not started before the time limit')
    a, ea, _ = load(args.A)
    b, eb, _ = load(args.B)
    mol, elements = Chem.CombineMols(a, b), ea+eb
    folder = args.nebs/name
    folder.mkdir()
    write_xyz(folder/'RS.xyz', elements, option['start'], first)
    write_xyz(folder/'PD.xyz', elements, option['end'], last)
    row.update(start_kJ=option['start_kJ'], end_kJ=option['end_kJ'])
    try:
        graph = edit(mol, option['start_edits']) if option['start_edits'] else mol
        try:
            run_step(args, folder, graph, elements, option['start'], option['end'], option['edits'], row)
        except ValueError as error:
            if not args.confirm or 'RS_kJ' not in row:
                raise
            row['reason'] = str(error)      # the peak of a rough band is still a usable start
        if args.confirm:
            confirm(args, folder, elements, option['start'], option['end'], row)
    except TimeoutError:
        if row['status'] != 'CI_candidate':
            row['status'] = 'time_limit'
        row['reason'] = 'Stopped at the time limit; the TS check is not finished'
    except ERRORS as error:
        row['reason'] = '; '.join(filter(None, (row.get('reason'), str(error))))
    if row['status'] in ('neb_unresolved', 'unresolved'):
        row['status'] = 'no_TS'
    if row['status'] in FOUND:
        row.update(forward_kJ=row['peak_kJ']-row['start_kJ'], reverse_kJ=row['peak_kJ']-row['end_kJ'])
    row['reason'] = replace_codes(row['reason'], {'RS': first, 'PD': last})
    write_result(folder, getattr(args, 'report', None), row['status'], row['reason'])
    arrange(folder, first, last, row['status'] == 'confirmed', args.solvent, {
        f'{first}.xyz': final_title(first, row['start_kJ']/KJ, 0., f'start of {name}'),
        f'{last}.xyz': final_title(last, row['end_kJ']/KJ, row['end_kJ']-row['start_kJ'], f'end of {name}; the lowest {last} is in structures/')})
    return row


def best_rows(tries):
    """One row per step: a confirmed TS first, then a TS guess; the lowest TS among equals."""
    level = {'confirmed': 0, 'CI_candidate': 1, 'another_step': 2, 'time_limit': 3}
    result = {}
    for row in tries:
        tag = row['step']
        key = level.get(row['status'], 4), row.get('peak_kJ') if row.get('peak_kJ') is not None else np.inf
        if tag not in result or key < result[tag][0]:
            result[tag] = key, row
    count = {tag: sum(r['step'] == tag for r in tries) for tag in result}
    return [dict(row, id=tag, folder=row['id'], attempts=count[tag]) for tag, (_, row) in sorted(result.items())]


def complete_paths(nodes, steps, accepted=lambda step: step['decision'] != 'rejected'):
    """All paths without loops from A.B to a product, as lists of steps."""
    result = []

    def walk(node, seen, path):
        if nodes[node]['kind'] == 'product':
            result.append(path)                 # an addition product may still react further
        for step in steps:
            if not accepted(step):
                continue
            ends = [(step['start'], step['end'])]
            if all(nodes[t]['kind'] == 'intermediate' for t in ends[0]):
                ends.append(ends[0][::-1])      # a step between intermediates can run both ways
            for first, second in ends:
                if first == node and second not in seen:
                    walk(second, seen | {second}, path+[step])
    walk('A.B', {'A.B'}, [])
    return result


def branches(nodes, steps):
    """Ways out of every intermediate: (possible, rejected) step ids."""
    result = {}
    for tag, node in nodes.items():
        if node['kind'] == 'intermediate':
            out = [s for s in steps if s['start'] == tag or (s['end'] == tag and s['start'] != 'A.B')]
            result[tag] = ([s for s in out if s['decision'] != 'rejected'], [s for s in out if s['decision'] == 'rejected'])
    return result


def decide(nodes, steps):
    """Mark steps on a complete path as accepted; possible steps that lead nowhere are side branches."""
    used = {s['id'] for path in complete_paths(nodes, steps) for s in path}
    for step in steps:
        if step['decision'] != 'rejected':
            step['decision'] = 'accepted' if step['id'] in used else 'side branch'
            if step['decision'] == 'side branch':
                step['reason'] = 'Possible step, but it is not part of a complete accepted path to a product'


def keep_stable_tautomers(nodes, steps):
    """Of products that differ only by the place of an H, keep the known ones and the most stable one within reach."""
    reached = {s['end'] for s in steps if s['decision'] != 'rejected'}
    families = {}
    for tag, node in nodes.items():
        if tag in reached and node.get('family') and node.get('energy') is not None:
            families.setdefault(node['family'], []).append(tag)
    for tags in families.values():
        best = min(tags, key=lambda t: nodes[t]['energy'])
        for step in steps:
            tag = step['end']
            if tag in tags and tag != best and nodes[tag]['source'] == 'guess' and step['decision'] != 'rejected':
                step.update(decision='rejected', reason=f'{tag} is {best} with one H in another place, and '
                                                        f'{nodes[tag]["energy"]-nodes[best]["energy"]:.1f} kJ/mol less stable')


def adopt_confirmed(nodes, steps, rows):
    """A step that the survey rejected but the calculation confirmed takes part in the paths again."""
    sure = {r['id'] for r in rows if r['status'] == 'confirmed'}
    for step in steps:
        if step['decision'] == 'rejected' and step['id'] in sure:
            step.update(decision='possible', reason='')
    decide(nodes, steps)
    for row in rows:
        row['decision'] = next(s['decision'] for s in steps if s['id'] == row['id'])


def adopt_helper(nodes, steps, rows, found):
    """A step confirmed with a helper joins the paths again. Says what the program did not go on to calculate."""
    sure = {r['step'] for r in found if r['part'] == 'step' and 'TS_G' in r}
    if not sure:
        return []
    for step in steps:
        if step['decision'] == 'rejected' and step['id'] in sure:
            step.update(decision='possible', reason='')
    decide(nodes, steps)
    for row in rows:
        row['decision'] = next(s['decision'] for s in steps if s['id'] == row['id'])
    done = sure | {r['id'] for r in rows}
    waiting = [label(s) for s in steps if s['decision'] == 'accepted' and s['id'] not in done]
    lines = []
    if waiting:
        lines.append(f'accepted now, not calculated yet: {", ".join(waiting)}. A new run with %mechanism Run all '
                     'calculates every step that was built.')
    reached = {s['end'] for s in steps if s['id'] in sure}
    for tag in sorted(reached):
        if nodes[tag]['kind'] == 'intermediate' and 'xyz' not in nodes[tag]:
            lines.append(f'steps after {tag} were not searched; this version cannot do that')
    return lines


def path_names(path):
    """Node sequence of a path; steps between intermediates may be used backwards."""
    names = ['A.B']
    for step in path:
        names.append(step['end'] if step['start'] == names[-1] else step['start'])
    return ' -> '.join([path[0].get('rs', 'A.B'), *names[1:]])


def label(step):
    """Name of a step, as in its CI-NEB folder."""
    return f'{step["rs"] if step["start"] == "A.B" else step["start"]}-{step["end"]}' if 'rs' in step else step['id']


def later_step(row):
    """The step starts at an intermediate, not at A.B: it is built from one geometry, and Poses does not act on it."""
    return bool(row.get('start')) and not row['start'].startswith('rs')


def barrier_text(row):
    start = row.get('start', '')
    other = f' from {start}' if start.startswith('rs_') and start != 'rs_01' else ''     # "TS at" is from rs_01
    return f'barrier{other} {row["forward_kJ"]:.1f} kJ/mol'


def report(nodes, steps, zero, results=None, helper_done=()):
    lines = ['STATES (01 = lowest energy; energy relative to rs_01, GFN2-xTB electronic, kJ/mol)']
    lines += [f'  {k["code"]:<6} {k["energy"]-zero:7.1f}  {k["name"]}' for k in nodes['A.B'].get('poses', ())]
    for tag, node in nodes.items():
        if node.get('poses'):
            continue
        energy = '      ?' if node.get('energy') is None else f'{node["energy"]-zero:7.1f}'
        lines.append(f'  {tag:<6} {energy}  {node["name"]:<36} {node["smiles"]}')
    lines += ['', 'PRODUCTS AND BYPRODUCTS ("guess" = found by the search, no reaction rule names it)']
    for tag, node in nodes.items():
        if node['kind'] == 'product':
            energy = 'not built' if node.get('energy') is None else f'{node["energy"]-zero:.1f} kJ/mol'
            lines.append(f'  {tag:<6} {node["source"]:<11} byproduct: {node["byproduct"] or "none (addition)":<18} {energy}')
    paths = complete_paths(nodes, steps)
    lines += ['', 'SUGGESTED PATHS (accepted by the atom-direction survey)']
    lines += [f'  {k}. {path_names(p)}' for k, p in enumerate(paths, 1)] or ['  none']
    for title, decision in (('ACCEPTED STEPS', 'accepted'), ('SIDE BRANCHES', 'side branch'), ('REJECTED STEPS', 'rejected')):
        lines += ['', title]
        chosen = [s for s in steps if s['decision'] == decision]
        for step in chosen:
            detail = step['reason'] if decision != 'accepted' else ''
            if decision == 'accepted':
                detail = (f'direction {step.get("direction_deg", 0):.0f} deg, H jump {step.get("H_jump_A", 0):.1f} A, '
                          f'survey peak {step.get("survey_peak_kJ", 0):.0f}')
            lines.append(f'  {label(step):<16} {detail}')
        if not chosen:
            lines.append('  none')
    if any(s.get('rs') == 'rs' for s in steps):
        lines.append('  (rs = any reactant complex)')
    lines += ['', 'BRANCH POINTS']
    for tag, (possible, closed) in branches(nodes, steps).items():
        other = [s['end'] if s['start'] == tag else s['start'] for s in possible]
        kind = 'branch point' if len(possible) > 1 else 'one way out' if possible else 'dead end'
        lines.append(f'  {tag} ({nodes[tag]["name"]}): {kind}; open to {", ".join(other) or "nothing"}; {len(closed)} rejected')
    if results is not None:
        by_id = {r['id']: r for r in results}
        lines += ['', 'CALCULATED STEPS ("TS confirmed" = 1 imaginary mode and it joins both states)']
        for row in results:
            if row['status'] in FOUND:
                kind = 'TS confirmed' if row['status'] == 'confirmed' else 'TS guess'
                lines.append(f'  {row.get("neb", row["id"]):<20} {kind}: TS at {row["peak_kJ"]-zero:.1f}, '
                             + barrier_text(row)
                             + (f' ({row["reason"]})' if row['status'] != 'confirmed' and row['reason'] else ''))
                if row.get('note'):
                    lines.append(f'      {row["note"]}')
                if row['status'] == 'confirmed' and later_step(row):
                    lines.append('      one start shape, and one end shape for each H atom that can move, were tried; '
                                 'a lower TS may exist')
            else:
                lines.append(f'  {row.get("neb", row["id"]):<20} {row["status"]}: {row["reason"]}')
        lines += ['', 'RESULT FOR EACH SUGGESTED PATH']
        for number, path in enumerate(paths, 1):
            rows = [by_id.get(s['id']) for s in path]
            missing = [label(s)+(' (TS only with helper molecules, see below)' if s['id'] in helper_done else '')
                       for s, r in zip(path, rows) if r is None or r['status'] not in FOUND]
            if missing:
                lines.append(f'  {number}. {path_names(path)}: incomplete, no TS for {", ".join(missing)}')
            else:
                sure = 'all TS confirmed' if all(r['status'] == 'confirmed' for r in rows) else 'contains unconfirmed TS'
                top = max(rows, key=lambda r: r['peak_kJ'])
                lines.append(f'  {number}. {path_names(path)}: complete, {sure}; highest TS {top["peak_kJ"]-zero:.1f} '
                             f'kJ/mol in {top.get("neb", top["id"])}')
        if not paths:
            lines.append('  none')
    return '\n'.join(lines)+'\n'


def neb_rows(rows, zero):
    return [neb_row(dict(row, neb=row.get('folder', row['id'])), zero) for row in rows]


def path_rows(steps):
    return [dict(step, start=step['rs'] if step['start'] == 'A.B' else step['start']) for step in steps]


def read_poses(args, mol, elements):
    """Relaxed A.B poses and mapped net reactions from the endpoints stage."""
    channels, poses = {}, {}
    with (args.endpoints/'summary.csv').open() as f:
        for row in csv.DictReader(f):
            source = args.endpoints/row['id']
            if (args.only and row['product_id'] not in args.only) or not (source/'RS.xyz').is_file() or \
                    not re.fullmatch(r'(?:rxn|PD)_[0-9]{2,}_RS[0-9]{2,}_H[0-9]{2,}', row['id']):
                continue
            net = mapped_changes(row)
            channels.setdefault(row['product_id'], (row['product_id'], row['reaction'], net))
            found = poses.setdefault(tuple(net[0][:2]), {})
            if row['reactant_structure'] in found or len(found) >= args.poses:
                continue
            symbols, xyz = read_xyz(source/'RS.xyz')
            if symbols != elements or not validate(mol, xyz):
                raise ValueError(f'{source}: RS does not match the input molecules')
            found[row['reactant_structure']] = (xyz, float(row['RS_kJ']))
    return list(channels.values()), poses


def job_cores():
    """Cores of this job: the queue says so; without a queue, the cores this process may use."""
    asked = os.environ.get('NSLOTS') or os.environ.get('SLURM_CPUS_PER_TASK')
    if asked:
        return int(asked)
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()


def ncpu_note(log, count, ncpu):
    """More candidate steps than processes: say once what a larger %pal nprocs changes."""
    if count <= ncpu:
        return
    text = (f'{count} candidate steps, {ncpu} at a time; a larger nprocs shortens the waiting time, '
            'not the CPU time')
    cores = job_cores()
    if cores <= ncpu:
        log.text('RUN', f'{text}. This job has {cores} cores, so a larger nprocs also needs more cores.')
        return
    log.text('RUN', text+' (use it in place of any Ncpu line):')
    for line in ('%pal', f'    nprocs {min(count, cores)}', 'end'):
        log.write(' RUN| '+line)


def time_limit_advice(args, log, unfinished):
    """unfinished: ids of the steps the time limit stopped."""
    if not unfinished:
        return
    limit = args.time_limit
    medium = f'ALPB({args.solvent})' if args.solvent else 'GAS'
    error = advise(ValueError(f'The time limit of {limit:g} min stopped these steps: {", ".join(unfinished)}'),
                   'A step that was not finished has no result; this says nothing about its chemistry.',
                   ['Start a new run that reuses these endpoints, with a larger TimeLimit. The CI-NEB and TS '
                    'steps are calculated again. Keep the %molecule block and your other settings.'],
                   f'! MECHANISM GFN2-xTB {medium}\n%reuse\n    Endpoints "{args.endpoints}"\nend\n'
                   f'%mechanism\n    TimeLimit {2*limit:g}\nend')
    log.problem(error, warning=True)


def confirm_advice(args, log, rows):
    """One warning for the steps without a confirmed TS, sorted by what happened to them."""
    groups = {}
    for row in rows:
        reason = row.get('reason') or ''
        if row['status'] == 'confirmed':
            continue
        if row['status'] == 'time_limit' or 'at the time limit' in reason:
            kind = 'time'                                   # time_limit_advice speaks about these
        elif row['status'] == 'another_step':
            kind = 'same' if 'Both sides of the saddle' in reason else 'other'
        elif any(words in reason for words in ('did not converge', 'force tolerance', 'did not activate', 'stalled')):
            kind = 'unconverged'
        else:
            kind = 'unchecked' if not args.confirm else 'rest'
        groups.setdefault(kind, []).append(row)
    groups.pop('time', None)
    if not groups:
        return
    names = lambda kind: ', '.join(r['id'] for r in groups[kind])
    tries, settings = [], {}
    if 'other' in groups:
        folders = ', '.join(f'neb/{r.get("folder", r["id"])}' for r in groups['other'])
        tries.append(f'{names("other")}: another step. This is a result, not a failure: this saddle leads '
                     f'to another state, so the reaction may need more than one step. Look at other_minimum.xyz and other_ts.xyz in {folders}; steps.csv '
                     'has the atoms it differs in.')
    if 'same' in groups:
        tries.append(f'{names("same")}: the saddle has the same state on both sides, so it is not the TS of '
                     'this step. Try other candidates.')
    if 'unconverged' in groups:
        more = min(args.images+4, args.max_images)
        tries.append(f'{names("unconverged")}: not converged. Try the next candidates'
                     + (' and more images.' if more > args.images else '.'))
        if more > args.images:
            settings['neb'] = [f'Images {more}']
    if 'unchecked' in groups:
        tries.append(f'{names("unchecked")}: the TS check is off. Turn Confirm on.')
        settings['mechanism'] = ['Confirm true']
    if 'rest' in groups:
        tries.append(f'{names("rest")}: read the reason of each step in steps.csv.')
    again = groups.get('same', [])+groups.get('unconverged', [])
    if any(not later_step(r) for r in again):                   # only a first step has more poses to try
        settings.setdefault('mechanism', []).extend([f'Tries {args.tries+2}', f'Poses {args.poses+2}'])
    later = [r for r in again if later_step(r)]
    if later:
        tries.append(f'{", ".join(r.get("folder", r["id"]) for r in later)}: starts at an intermediate, from one '
                     'shape. The program has no more shapes to try for it; Poses acts on the first step only.')
    example = '\n'.join(line for table, lines in settings.items()
                        for line in (f'%{table}', *('    '+text for text in lines), 'end'))
    count = sum(map(len, groups.values()))
    log.problem(advise(ValueError(f'No confirmed TS for {count} of {len(rows)} calculated steps'),
                       'A TS counts only with one imaginary mode that joins both states of its step.',
                       tries, example), warning=True)


def run_mechanism(args):
    """Stage entry. Writes structures/ and the suggested paths first, then the CI-NEB results."""
    from .product_complex import hydrogen_choices
    from .solvent import check_medium

    check_medium(args.endpoints, args.solvent)
    a, ea, _ = load(args.A)
    b, eb, _ = load(args.B)
    mol, elements = Chem.CombineMols(a, b), ea+eb
    labels = [f'{tag}:{i+1}' for tag, atoms in (('A', ea), ('B', eb)) for i in range(len(atoms))]
    channels, poses = read_poses(args, mol, elements)
    root = args.outdir.parent
    args.outdir.mkdir(parents=True)
    write_table(args.outdir/'steps.csv', STEPS, [])
    if not channels:
        raise ValueError('No relaxed A.B pose is available for the path survey')
    limit = getattr(args, 'time_limit', 0.)
    deadline = getattr(args, 'started', time.time())+60*limit-15 if limit else None
    with_helper = bool(getattr(args, 'helper_molecule', ''))
    if with_helper:
        helper.check_start(args.helper_molecule, elements)
    plan, helper_out, helper_lines = [], [], []
    shared = SimpleNamespace(**dict(vars(args), deadline=deadline, nebs=root/'neb',
                                    max_fragment_gap=getattr(args, 'max_fragment_gap', DEFAULT_MAX_FRAGMENT_GAP)))
    nodes, steps = network(mol, channels, labels, args.max_bond_changes, args.byproduct_search)
    zero = min(energy for found in poses.values() for _, energy in found.values())
    nodes['A.B']['energy'] = zero
    wanted = [s for s in steps if s['decision'] != 'rejected' or args.run == 'all']
    print(f'{len(nodes)} states, {len(steps)} possible steps, {len(wanted)} to survey', flush=True)

    old = os.environ.get('OMP_NUM_THREADS')
    os.environ['OMP_NUM_THREADS'] = '1'    # one thread per job; the jobs run side by side
    try:
        with ProcessPoolExecutor(args.ncpu) as pool:
            candidates = {s['id']: [] for s in steps}
            # First from A.B: this also builds every intermediate. Then from the intermediates.
            jobs = []
            for step in (s for s in wanted if s['start'] == 'A.B'):
                target = nodes[step['end']]['edits']
                for name, (xyz, energy) in poses.get(tuple(target[0][:2]), {}).items():
                    for chosen in hydrogen_choices(mol, xyz, target):
                        jobs.append((shared, step['id'], [], chosen, chosen, xyz, energy, name, target[0][1]))
            for item in pool.map(survey, jobs):
                candidates[item['step']].append(item)
            for step in (s for s in wanted if s['start'] == 'A.B'):
                built = [c for c in candidates[step['id']] if c['end'] is not None]
                if built:
                    best = min(built, key=lambda c: c['end_kJ'])
                    # The labelled edits say which H atom sits where in this geometry.
                    nodes[step['end']].update(energy=best['end_kJ'], xyz=best['end'], state=best['end_edits'])
            jobs = []
            for step in (s for s in wanted if s['start'] != 'A.B'):
                first, last = nodes[step['start']], nodes[step['end']]
                if 'xyz' not in first:
                    continue
                target = relabel(last['edits'], first['edits'], first['state'])
                changes = difference(mol, first['state'], target)
                graph = edit(mol, first['state'])
                for chosen in hydrogen_choices(graph, first['xyz'], changes):
                    # Full edits from A and B for this H choice.
                    final = {pair(i, j): v for i, j, v in first['state']}
                    final.update({pair(i, j): v for i, j, v in chosen})
                    state = [(*key, v) for key, v in final.items()]
                    jobs.append((shared, step['id'], first['state'], state, chosen, first['xyz'], first['energy'],
                                 step['start'], last['edits'][0][1]))
            for item in pool.map(survey, jobs):
                candidates[item['step']].append(item)

            for step in steps:
                options = sorted(candidates[step['id']], key=lambda c: (bool(c['reason']), c['peak']))
                candidates[step['id']] = options
                if not options:
                    if not step['decision']:
                        step.update(decision='rejected', reason=f'{step["start"]} could not be built')
                    continue
                best = options[0]
                step.update(pose=best['pose'], start_kJ=best['start_kJ'], end_kJ=best.get('end_kJ'),
                            edits=text_edits(best['edits']), H_jump_A=best.get('far', 0.), direction_deg=best.get('angle', 0.),
                            survey_peak_kJ=best['peak'] if np.isfinite(best['peak']) else None)
                node = nodes[step['end']]
                if best.get('end_kJ') is not None and (node.get('energy') is None or
                                                       (node['kind'] == 'product' and best['end_kJ'] < node['energy'])):
                    node.update(energy=best['end_kJ'], structure=best['end'])
                if not step['decision']:
                    step.update(decision='rejected' if best['reason'] else 'possible', reason=best['reason'])
                if best.get('shuttle') and best['end'] is not None:
                    step['shuttle'] = True
            reactants, products, _ = endpoint_states(args.endpoints, mol, elements, args.only)
            for node in nodes.values():
                found = products.get(node['smiles'])
                if node['kind'] == 'product' and found and (node.get('energy') is None or found['energy'] < node['energy']):
                    node.update(energy=found['energy'], structure=found['xyz'])
            if with_helper:
                plan, helper_lines = helper.choose(mol, elements, nodes, steps, candidates)
            keep_stable_tautomers(nodes, steps)
            decide(nodes, steps)
            late = [s for s in steps if any(c['reason'] == LATE for c in candidates[s['id']])]

            chosen = [s for s in steps if s['decision'] == 'accepted' or args.run == 'all']
            picked = []
            for step in chosen:
                usable = [c for c in candidates[step['id']] if c['end'] is not None
                          and (args.run == 'all' or not c['reason'])]
                picked += [(step, number, option) for number, option in enumerate(usable[:args.tries], 1)]
            # A CI-NEB can start from an A.B rebuilt from the adduct: a structure with its own number and energy.
            for step, _, option in picked:
                if step['start'] == 'A.B':
                    site = nodes[step['end']]['edits'][0][:2]
                    option['reactant'] = reactants.add(
                        option['start'], option['start_kJ'], f'A.B complex, {labels[site[0]]} facing {labels[site[1]]}'
                        + (', rebuilt from the adduct' if option.get('rebuilt') else ''))
            nodes['A.B']['poses'] = reactants.number()
            shared.zero = zero = reactants.items[0]['energy']
            nodes = rename_states(nodes, steps)
            for step in steps:
                step['rs'] = 'rs'
            for step, number, option in picked:
                if number == 1 and 'reactant' in option:
                    step['rs'] = option['reactant']['code']
            write_structures(root, elements, reactants.items, nodes)
            describe_states(getattr(args, 'report', None), elements, args.solvent, reactants.items, nodes)
            write_table(args.outdir/'paths.csv', PATHS, path_rows(steps))
            text = report(nodes, steps, zero)
            (args.outdir/'summary.txt').write_text(text, encoding='utf-8')
            print(text, flush=True)
            if args.run == 'suggest':
                if with_helper:
                    print('HELPER: Run suggest only surveys; no helper search', flush=True)
                time_limit_advice(args, getattr(args, 'report', None) or SILENT, [s['id'] for s in late])
                return reactants, nodes

            shared.nebs.mkdir(exist_ok=True)
            used, jobs = {p.name for p in shared.nebs.iterdir()}, []
            for step, number, option in picked:
                first = option['reactant']['code'] if 'reactant' in option else step['start']
                jobs.append((number, (shared, step, pair_name(first, step['end'], used), option)))
            jobs = [job for _, job in sorted(jobs, key=lambda k: k[0])]     # the best candidate of every step goes first
            print(f'Calculating {len(chosen)} steps ({args.run}) with {len(jobs)} candidates, '
                  f'{args.ncpu} at a time', flush=True)
            tries, rows, log = [], [], getattr(args, 'report', None) or SILENT
            log.section('CI-NEB AND TS SEARCH')
            ncpu_note(log, len(jobs), args.ncpu)
            table = log.table('NEB', [('Done', '>7s'), ('CI-NEB', '>24s'), ('Status', '>14s'), ('Barrier [kJ/mol]', '10.2f')])
            for work in as_completed([pool.submit(calculate, job) for job in jobs]):
                tries.append(work.result())
                tries[-1]['note'] = end_note(tries[-1], nodes)
                rows = best_rows(tries)
                write_table(shared.nebs/'neb.csv', NEB_TABLE, neb_rows(sorted(tries, key=lambda r: r['id']), zero))
                write_table(args.outdir/'steps.csv', STEPS, neb_rows(rows, zero))
                last = tries[-1]
                table.row(f'{len(tries)}/{len(jobs)}', last['id'], last['status'],
                          last['forward_kJ'] if last['status'] in FOUND else None)
                if last.get('reason'):
                    log.text('NEB', f'{last["id"]}: {last["reason"]}')
                if last['status'] == 'confirmed' and abs(last['band_top_kJ']-last['forward_kJ']) > 5:
                    log.warning(f'{last["id"]}: highest CI-NEB image {last["band_top_kJ"]:.1f}, refined TS '
                                f'{last["forward_kJ"]:.1f} kJ/mol. Use the refined TS.')
            if plan:
                log.section('TS SEARCH WITH HELPER MOLECULES')
                try:
                    helper_out, more = helper.run(pool, shared, elements, plan, rows, root, log,
                                                  {s['id']: label(s) for s in steps})
                    helper_lines = more+helper_lines
                except Exception as error:          # whatever it is, the normal results must still be written
                    traceback.print_exc()
                    log.warning(f'The helper search stopped: {type(error).__name__}: {error}')
                    helper_lines.append(f'the helper search stopped: {type(error).__name__}: {error}')
    finally:
        if old is None:
            del os.environ['OMP_NUM_THREADS']
        else:
            os.environ['OMP_NUM_THREADS'] = old
    adopt_confirmed(nodes, steps, rows)
    for row in rows:
        row['neb'] = row['folder']
        step = next(s for s in steps if s['id'] == row['id'])
        if step['start'] == 'A.B':
            step['rs'] = row['start']       # the reactant of the best CI-NEB
    if with_helper:
        helper_lines += adopt_helper(nodes, steps, rows, helper_out)
    write_table(args.outdir/'paths.csv', PATHS, path_rows(steps))
    write_table(args.outdir/'steps.csv', STEPS, neb_rows(rows, zero))
    if tries:
        decisions = {r['id']: r['decision'] for r in rows}
        for row in tries:
            row['decision'] = decisions[row['step']]
        write_table(shared.nebs/'neb.csv', NEB_TABLE, neb_rows(sorted(tries, key=lambda r: r['id']), zero))
    text = report(nodes, steps, zero, rows, {r['step'] for r in helper_out if r['part'] == 'step' and 'TS_G' in r})
    if with_helper:
        text += '\n'.join(['', 'STEPS WITH HELPER MOLECULES (upper estimates, kJ/mol from separate molecules)',
                           *(f'  {line}' for line in helper_lines), *helper.lines_of(helper_out),
                           '  Not comparable with the barriers above: another zero and other atoms.'])+'\n'
    (args.outdir/'summary.txt').write_text(text, encoding='utf-8')
    print(text[text.index('CALCULATED STEPS'):], flush=True)
    unfinished = {s['id'] for s in late} | {r['id'] for r in rows
                  if r['status'] == 'time_limit' or 'at the time limit' in (r.get('reason') or '')}
    confirmed = {r['id'] for r in rows if r['status'] == 'confirmed'}
    time_limit_advice(args, log, sorted(unfinished-confirmed))
    confirm_advice(args, log, rows)
    return reactants, nodes
