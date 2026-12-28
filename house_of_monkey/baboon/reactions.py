"""Enumerate plausible mapped reaction channels without constructing product geometries."""

import csv
import math

import numpy as np
from rdkit import Chem

from .molecules import edit, load
from house_of_monkey.common.messages import advise
from .atom_mapping import mapped_changes, validate_ids
from .path_geometry import site_index
from .conjugation import proposals as conjugation_proposals
from .mechanism import intermediates, plain_smiles
from .review_knowledge import reaction_evidence, write_evidence

FIELDS = ['id', 'reaction', 'nuc', 'elec', 'site_score', 'SMILES', 'final_orders_global']


def edit_text(edits):
    return ' '.join(f'{i+1}-{j+1}={order}' for i, j, order in edits)


def activated_aryl_sites(m):
    """Sites activated by ortho/para nitro groups on six-membered aryl fluorides."""
    fluoro = Chem.MolFromSmarts('[c:1]-[F:2]')
    nitro = Chem.MolFromSmarts('[c:1]-[N+](=[O])-[O-]')
    nitro_c = {match[0] for match in m.GetSubstructMatches(nitro)}
    rings = [
        tuple(ring)
        for ring in Chem.GetSymmSSSR(m)
        if len(ring) == 6
        and all(
            m.GetAtomWithIdx(i).GetIsAromatic() and m.GetAtomWithIdx(i).GetAtomicNum() == 6
            for i in ring
        )
    ]
    for c, f in m.GetSubstructMatches(fluoro):
        activated = any(
            c in ring and any(ring[(ring.index(c) + d) % 6] in nitro_c for d in (1, 3, 5))
            for ring in rings
        )
        if activated:
            yield c, f


def proposal_candidates(m, el, cut, mode):
    """Prioritize specific functional-group rules over the general fallback."""
    if mode == 'standard':
        groups = (standard_proposals(m, el, cut),)
    elif mode in ('conjugation', 'plausible'):
        specific = conjugation_proposals(m, cut, tuple(activated_aryl_sites(m)))
        groups = (specific,) if mode == 'conjugation' else (specific, standard_proposals(m, el, cut))
    else:
        raise ValueError('Unknown reaction mode: ' + mode)
    seen = set()
    for priority, group in enumerate(groups):
        for kind, changes in group:
            key = tuple(sorted((min(i, j), max(i, j), order) for i, j, order in changes))
            if key not in seen:
                seen.add(key)
                yield priority, kind, changes


def proposals(m, el, cut, mode='plausible'):
    for _, kind, changes in proposal_candidates(m, el, cut, mode):
        yield kind, changes


def standard_proposals(m, el, cut):
    # Each edit gives the final bond order. The proton transfer is a net edit.
    def near(i, order, symbols):
        for b in m.GetAtomWithIdx(i).GetBonds():
            j = b.GetOtherAtomIdx(i)
            if b.GetBondTypeAsDouble() == order and el[j] in symbols:
                yield j

    for n, atom in enumerate(m.GetAtoms()):
        if el[n] not in ('N', 'O', 'S') or atom.GetFormalCharge():
            continue
        hs = list(near(n, 1, ['H']))
        if not hs:
            continue
        h = hs[0]
        for c, symbol in enumerate(el):
            if symbol != 'C' or (n < cut) == (c < cut) or m.GetAtomWithIdx(c).GetIsAromatic():
                continue
            base = [(n, c, 1), (n, h, 0)]
            oxy = list(near(c, 2, ['O']))
            vinyl = list(near(c, 2, ['C']))
            for lg in near(c, 1, ['Cl', 'Br', 'I', 'O']):
                if el[lg] == 'O' and not (oxy or vinyl):
                    continue
                if m.GetBondBetweenAtoms(c, lg).IsInRing():
                    continue
                yield 'substitution', base + [(c, lg, 0), (lg, h, 1)]
            for o in oxy:
                yield 'carbonyl_addition', base + [(c, o, 1), (o, h, 1)]
                if (
                    el[n] == 'N'
                    and len(hs) == 2
                    and list(near(c, 1, ['C', 'H']))
                    and not list(near(c, 1, ['O', 'N', 'S', 'F', 'Cl', 'Br', 'I']))
                ):
                    yield 'imine_condensation', [
                        (n, c, 2),
                        (c, o, 0),
                        (n, h, 0),
                        (n, hs[1], 0),
                        (o, h, 1),
                        (o, hs[1], 1),
                    ]
            for alpha in vinyl:
                if any(list(near(k, 2, ['O'])) for k in near(alpha, 1, ['C'])):
                    yield 'conjugate_addition', base + [(c, alpha, 1), (alpha, h, 1)]



def reaction_table(folder):
    """Locate reaction definitions in the current or older output layout."""
    current = folder / 'reactions.csv'
    return current if current.is_file() else folder / 'summary.csv'


def read_channels(folder, only=None):
    with reaction_table(folder).open() as f:
        reader = csv.DictReader(f)
        if not set(FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError('Invalid reaction definitions table')
        rows = list(reader)
    validate_ids(rows, only)
    for row in rows:
        if any(not row.get(field) for field in FIELDS):
            raise ValueError('Incomplete reaction definition for '+row['id'])
        if not math.isfinite(float(row['site_score'])):
            raise ValueError('Nonfinite reaction-site score for '+row['id'])
    return [row for row in rows if not only or row['id'] in only]


def validate_channel(mol, n_a, row):
    """Check the same mapped graph and attack sites before every consuming stage."""
    edits = mapped_changes(row)
    n_atoms = mol.GetNumAtoms()
    if not edits or any(max(i,j)>=n_atoms for i,j,_ in edits):
        raise ValueError('Invalid mapped reaction edits for '+row['id'])
    graph = edit(mol,edits)
    if Chem.MolToSmiles(Chem.RemoveHs(graph)) != row['SMILES']:
        raise ValueError('Reaction edits disagree with product graph for '+row['id'])
    nuc = site_index(row['nuc'],n_a,n_atoms)
    elec = site_index(row['elec'],n_a,n_atoms)
    if (nuc<n_a)==(elec<n_a) or not any(set((i,j))=={nuc,elec} and v for i,j,v in edits):
        raise ValueError('Reaction sites disagree with intermolecular bond edit for '+row['id'])
    return edits,graph,nuc,elec


def run_reactions(args):
    a, ea, (na, sa) = load(args.A)
    b, eb, (nb, sb) = load(args.B)
    mol = Chem.CombineMols(a, b)
    elements = ea + eb
    labels = [f'{tag}:{i+1}' for tag, atoms in [('A', ea), ('B', eb)] for i in range(len(atoms))]
    ns, es = np.r_[na, nb], np.r_[sa, sb]
    jobs = []
    for priority, kind, changes in proposal_candidates(mol, elements, len(ea), args.mode):
        n, c, _ = changes[0]
        if args.nuc and args.nuc.upper() != labels[n]:
            continue
        if args.elec and args.elec.upper() != labels[c]:
            continue
        jobs.append((priority, float(ns[n] * es[c]), kind, changes))
    # An adduct that goes on to another listed product is an intermediate, not a product.
    passing = {}
    for _, _, kind, changes in jobs:
        for _, state in intermediates(mol, changes).values():
            try:
                passing.setdefault((*changes[0][:2], plain_smiles(edit(mol, state))), kind)
            except (ValueError, RuntimeError):
                continue
    def role(changes):
        try:
            follow = passing.get((*changes[0][:2], plain_smiles(edit(mol, changes))))
        except (ValueError, RuntimeError):
            follow = None
        return f'intermediate of {follow}' if follow else 'final product'
    jobs = [(*job, role(job[3])) for job in jobs]
    rows, seen, hidden = [], set(), []
    for _, score, kind, changes, part in sorted(
            jobs, key=lambda item: (item[4] != 'final product', item[0], -item[1])):
        try:
            product = edit(mol, changes)
            smiles = Chem.MolToSmiles(Chem.RemoveHs(product))
        except (ValueError, RuntimeError) as exc:
            print('Skipped', kind, str(exc), flush=True)
            continue
        n, c, _ = changes[0]
        # Keep distinct reaction sites even if they lead to the same product graph.
        key = (n, c, smiles)
        if key in seen:
            continue
        seen.add(key)
        if len(rows) >= args.top:
            hidden.append(f'{kind} {labels[n]}->{labels[c]} ({part})')
            continue
        rows.append(dict(id=f'rxn_{len(rows)+1:02d}', reaction=kind, role=part,
                         nuc=labels[n], elec=labels[c], site_score=score,
                         SMILES=smiles, final_orders_global=edit_text(changes)))
    evidence = reaction_evidence(a, b, rows)
    tries, example = [], ''
    if args.nuc or args.elec:
        tries.append(f'Remove Nuc and Elec, or set them to the atoms that really react (now Nuc {args.nuc}, '
                     f'Elec {args.elec}).')
    if args.mode != 'plausible':
        tries.append('Use the wider set of rules.')
        example = '%reactions\n    Mode plausible\nend'
    tries.append('The reaction type may simply not be supported in this version. That is a valid end.')
    advice = ('No reaction rule matches these two molecules at the allowed atoms.', tries, example)
    if not rows and not evidence:
        raise advise(ValueError('No supported reaction channels. Check the input graphs and site settings.'), *advice)
    args.outdir.mkdir(parents=True)
    if evidence:
        write_evidence(args.outdir, evidence)
    if not rows:
        raise advise(ValueError('No supported reaction channels. Review-derived handle matches saved in '
                                'review_knowledge.csv.'), *advice)
    with (args.outdir / 'reactions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, FIELDS+['role'])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'mapped reaction channels; site scores are heuristics.', flush=True)
    for row in rows:
        print(' ', row['id'], row['reaction'], row['nuc'], '->', row['elec'], '|', row['role'], flush=True)
    if hidden:
        print(f'Not calculated because reactions.top = {args.top}:', '; '.join(hidden), flush=True)
