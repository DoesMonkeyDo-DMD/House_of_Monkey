"""Names and folders of the results.

    rs_01   reactant complex A.B       number 01 = lowest energy of its kind
    int_01  intermediate
    pd_01   product with its byproduct
    rs_01-int_01        CI-NEB from reactant 01 to intermediate 01
    rs_01-int_01_try2   the same pair again, from another H choice or start

Each rs number is one A.B structure (every pose is a separate start of a NEB).
An int or pd number is one molecule; its file in structures/ is the lowest structure found.
Energies in the tables are relative to rs_01.

    input/       input file, A.xyz, B.xyz
    structures/  all states and states.csv
    neb/         one folder per CI-NEB and neb.csv
    report/      summary.txt and paths
    details/     sampling and endpoint working files
"""

import csv
import re

import numpy as np

from .atom_mapping import mapped_changes
from .molecules import KJ, edit, read_xyz
from .output_writer import final_title, write_xyz
from house_of_monkey.common.xyz import rename

STATES = 'state energy_kJ total_energy_kJ name SMILES byproduct source'.split()
NEBS = ('neb start end decision status reason start_kJ end_kJ ts_kJ barrier_kJ reverse_kJ '
        'imaginary_cm1 edits').split()
NEB_TABLE = NEBS+['note']              # neb.csv only
HIGH_END = 10.      # kJ/mol above the lowest shape of the state: only a note, no step is refused for it
SAME_RMSD, SAME_ENERGY = .25, .5       # heavy atoms, angstrom; kJ/mol


def monomer_file(stage_folder, key):
    """A.xyz or B.xyz of the run that made a stage folder, in the new or the old layout."""
    old = stage_folder.parent/(key+'.xyz')
    new = stage_folder.parent.parent/'input'/(key+'.xyz')
    return new if new.is_file() and not old.is_file() else old


def rmsd(x, y):
    """Best-fit distance without reflection."""
    x, y = x-x.mean(0), y-y.mean(0)
    u, s, v = np.linalg.svd(x.T@y)
    s[-1] *= np.sign(np.linalg.det(u@v))
    return float(np.sqrt(max(0., (x**2).sum()+(y**2).sum()-2*s.sum())/len(x)))


class Reactants:
    """All A.B structures. Equal structures share one number."""

    def __init__(self, elements):
        self.heavy = [i for i, e in enumerate(elements) if e != 'H']
        self.items, self.keys = [], {}

    def add(self, xyz, energy, name, key=None):
        item = next((k for k in self.items if abs(k['energy']-energy) < SAME_ENERGY
                     and rmsd(k['xyz'][self.heavy], xyz[self.heavy]) < SAME_RMSD), None)
        if item is None:
            item = dict(xyz=xyz, energy=energy, name=name)
            self.items.append(item)
        elif energy < item['energy']:
            item.update(xyz=xyz, energy=energy)
        if key:
            self.keys[key] = item
        return item

    def number(self):
        self.items.sort(key=lambda k: k['energy'])
        for number, item in enumerate(self.items, 1):
            item['code'] = f'rs_{number:02d}'
        return self.items


def endpoint_states(endpoints, mol, elements, only=None):
    """Reactants, and the lowest product of every kind, saved by the endpoints stage."""
    from .mechanism import plain_smiles
    reactants, products, ends = Reactants(elements), {}, {}
    with (endpoints/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        folder = endpoints/row.get('id', '')
        if row.get('status') != 'ready' or not row.get('final_orders_global') or only and row['product_id'] not in only \
                or not (folder/'RS.xyz').is_file() or not (folder/'PD.xyz').is_file():
            continue
        reactants.add(read_xyz(folder/'RS.xyz')[1], float(row['RS_kJ']),
                      f'A.B complex, {row["nuc"]} facing {row["elec"]}', row['reactant_structure'])
        smiles = plain_smiles(edit(mol, mapped_changes(row)))
        ends[row['id']] = smiles
        energy = float(row['PD_kJ'])
        if smiles not in products or energy < products[smiles]['energy']:
            products[smiles] = dict(xyz=read_xyz(folder/'PD.xyz')[1], energy=energy,
                                    name=f'{row["reaction"]} at {row["elec"]}')
    return reactants, products, ends


def replace_codes(text, codes):
    """Swap old state names inside a sentence."""
    if not text or not codes:
        return text
    pattern = '|'.join(re.escape(k) for k in sorted(codes, key=len, reverse=True))
    return re.sub(rf'(?<!\w)(?:{pattern})(?!\w)', lambda m: codes[m[0]], text)


def rename_states(nodes, steps):
    """Number intermediates and products by energy; states without an energy come last."""
    codes = {}
    for kind, prefix in (('intermediate', 'int'), ('product', 'pd')):
        tags = [t for t, n in nodes.items() if n['kind'] == kind]
        tags.sort(key=lambda t: np.inf if nodes[t].get('energy') is None else nodes[t]['energy'])
        codes.update({tag: f'{prefix}_{k:02d}' for k, tag in enumerate(tags, 1)})
    for node in nodes.values():
        node['name'] = replace_codes(node['name'], codes)
    for step in steps:
        step.update(start=codes.get(step['start'], step['start']), end=codes.get(step['end'], step['end']),
                    reason=replace_codes(step['reason'], codes))
    result = {t: n for t, n in nodes.items() if t not in codes}
    result.update({codes[t]: nodes[t] for t in codes})
    return result


def write_structures(root, elements, reactants, nodes):
    """structures/: one XYZ per state, all states in one file and states.csv."""
    folder = root/'structures'
    folder.mkdir()
    zero = reactants[0]['energy']
    states = [(k['code'], k) for k in reactants]+[(t, n) for t, n in nodes.items() if n['kind'] != 'start']
    rows, first = [], True
    for code, state in states:
        energy, xyz = state.get('energy'), state.get('structure', state.get('xyz'))
        rows.append(dict(state=code, energy_kJ='' if energy is None else f'{energy-zero:.2f}',
                         total_energy_kJ='' if energy is None else f'{energy:.4f}', name=state['name'],
                         SMILES=state.get('smiles', ''), byproduct=state.get('byproduct', ''),
                         source=state.get('source', '')))
        if xyz is None or energy is None:
            continue
        title = final_title(code, energy/KJ, energy-zero, state['name'])
        write_xyz(folder/f'{code}.xyz', elements, xyz, title)
        write_xyz(folder/'all_states.xyz', elements, xyz, title, 'w' if first else 'a')
        first = False
    write_table(folder/'states.csv', STATES, rows)


def write_table(path, fields, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def neb_row(row, zero):
    """One line of neb.csv, with energies relative to rs_01."""
    number = lambda value, shift=0.: '' if value in (None, '') else f'{round(float(value)-shift, 2)+0.:.2f}'      # +0. avoids -0.00
    return dict(row, start_kJ=number(row.get('start_kJ'), zero), end_kJ=number(row.get('end_kJ'), zero),
                ts_kJ=number(row.get('peak_kJ'), zero), barrier_kJ=number(row.get('forward_kJ')),
                reverse_kJ=number(row.get('reverse_kJ')), imaginary_cm1=number(row.get('imaginary_cm1')))


def end_note(row, nodes):
    """Says which end of a path lies far above the lowest shape of its state. Each rs is a shape of its own: no note.
    With a TS it also gives the barrier from the lowest shape; the columns of the table stay as they are."""
    found = []
    for side, way, barrier in (('start', 'forward', 'forward_kJ'), ('end', 'reverse', 'reverse_kJ')):
        code, energy = row.get(side), row.get(side+'_kJ')
        lowest = nodes[code].get('energy') if code in nodes else None
        if energy in (None, '') or lowest is None or energy-lowest <= HIGH_END:
            continue
        text = f'{side} {energy-lowest:.1f} kJ/mol above the lowest {code}'
        if row.get('status') in ('confirmed', 'CI_candidate') and row.get(barrier) not in (None, ''):
            text += f', {way} barrier from there {row[barrier]+energy-lowest:.1f}'
        found.append(text)
    return '; '.join(found)


def pair_name(start, end, used):
    """Folder name of a CI-NEB; a repeated pair gets _try2, _try3 ..."""
    base = name = f'{start}-{end}'
    number = 1
    while name in used:
        number += 1
        name = f'{base}_try{number}'
    used.add(name)
    return name


def title(path, text):
    lines = path.read_text().splitlines(keepends=True)
    lines[1] = text+'\n'
    path.write_text(''.join(lines))


def arrange(folder, start, end, confirmed, medium, titles=None):
    """Give the files of a finished CI-NEB their final names; logs go to details/."""
    names = {'RS.xyz': f'{start}.xyz', 'PD.xyz': f'{end}.xyz', 'pathway.xyz': 'path.xyz', 'pathway.csv': 'path.csv',
             'TS_guess.xyz': 'ts.xyz' if confirmed else 'ts_guess.xyz',
             'RS_connected.xyz': f'ts_to_{start}.xyz', 'PD_connected.xyz': f'ts_to_{end}.xyz',
             'other_ts.xyz': 'other_ts.xyz', 'other_minimum.xyz': 'other_minimum.xyz',
             'ts-pos.xyz': 'ts-pos.xyz', 'neb.out': 'neb.out'}
    details = folder/'details'
    details.mkdir(exist_ok=True)           # the image histories are already there
    (details/'medium.txt').write_text(('ALPB '+medium if medium else 'gas')+'\n')
    for path in [p for p in folder.iterdir() if p.is_file()]:
        path.replace(folder/names[path.name] if path.name in names else details/path.name)
    for code in (start, end):
        for name in (code, f'ts_to_{code}'):
            if (folder/f'{name}.xyz').is_file():
                rename(folder/f'{name}.xyz', name)
    for name, text in (titles or {}).items():
        if (folder/name).is_file():
            title(folder/name, text)


def describe_states(report, elements, solvent, reactants, nodes):
    """Full xTB block of every state in structures/."""
    from house_of_monkey.common.qm import BOHR, describe
    if report is None or not report.shows('medium'):
        return
    for code, state in [(k['code'], k) for k in reactants]+[(t, n) for t, n in nodes.items() if n['kind'] != 'start']:
        xyz = state.get('structure', state.get('xyz'))
        if xyz is not None and state.get('energy') is not None:
            describe(report, code, elements, xyz/BOHR, solvent)


def publish_pairs(root, endpoints, mol, elements, solvent, only=None, states=None, report=None):
    """Move the one-step CI-NEB results to neb/ and write the tables. states: result of the path network."""
    from .byproducts import byproduct
    reactants, products, ends = endpoint_states(endpoints, mol, elements, only)
    if not reactants.items:
        return
    (root/'report').mkdir(exist_ok=True)
    if states is None:
        nodes = {f'x{k}': dict(kind='product', energy=p['energy'], structure=p['xyz'], name=p['name'], smiles=smiles,
                               source='known rule') for k, (smiles, p) in enumerate(products.items())}
        for row_id, smiles in ends.items():
            node = next(n for n in nodes.values() if n['smiles'] == smiles)
            if 'byproduct' not in node:
                with (endpoints/'summary.csv').open() as f:
                    row = next(r for r in csv.DictReader(f) if r['id'] == row_id)
                node['byproduct'] = byproduct(edit(mol, mapped_changes(row)))
        nodes = rename_states(nodes, [])
        reactants.number()
        write_structures(root, elements, reactants.items, nodes)
        describe_states(report, elements, solvent, reactants.items, nodes)
        lines = ['STATES (energy relative to rs_01, GFN2-xTB electronic, kJ/mol)']
        lines += [f'  {k["code"]:<7} {k["energy"]-reactants.items[0]["energy"]:7.1f}  {k["name"]}' for k in reactants.items]
        lines += [f'  {t:<7} {n["energy"]-reactants.items[0]["energy"]:7.1f}  {n["name"]} | byproduct: '
                  f'{n["byproduct"] or "none"} | {n["smiles"]}' for t, n in nodes.items()]
        (root/'report'/'summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    else:
        reactants, nodes = states
    source = root/'details'/'neb'
    if not (source/'ranking.csv').is_file():
        return
    with (source/'ranking.csv').open() as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames), list(reader)
    codes = {n['smiles']: t for t, n in nodes.items() if n['kind'] != 'start'}
    zero, target = reactants.items[0]['energy'], root/'neb'
    target.mkdir(exist_ok=True)
    used, table = {p.name for p in target.iterdir()}, []
    if (target/'neb.csv').is_file():
        with (target/'neb.csv').open(encoding='utf-8') as f:
            table = list(csv.DictReader(f))
    for row in rows:
        old, item = row['id'], reactants.keys.get(row['reactant_structure'])
        end = codes.get(ends.get(old))
        if item is None or end is None:
            table.append(dict(neb='', status=row['status'], reason=f'{old}: {row["reason"]}'))
            continue
        start = item['code']
        name = pair_name(start, end, used)
        if (source/old).is_dir():
            arrange(source/old, start, end, False, solvent)
            if (source/old/'path.xyz').is_file():
                rename(source/old/'path.xyz', name)
            (source/old).replace(target/name)
        e0, de = (float(row[k]) if row[k] else None for k in ('RS_kJ', 'reaction_kJ'))
        table.append(neb_row(dict(row, neb=name, start=start, end=end, decision='one step', start_kJ=e0,
                                  end_kJ=None if e0 is None else e0+de), zero))
        row.update(id=name, reactant_structure=start, product_structure=f'neb/{name}/{end}.xyz' if row['product_structure'] else '')
    write_table(target/'neb.csv', NEB_TABLE, table)
    write_table(source/'ranking.csv', fields, rows)
    lines = ['', 'ONE-STEP CI-NEB (TS guess only; not checked by frequencies)']
    for row in table:
        if row.get('decision') == 'one step':
            result = f'TS guess at {row["ts_kJ"]}, barrier {row["barrier_kJ"]} kJ/mol' if row['status'] == 'CI_candidate' \
                else f'{row["status"]}: {row["reason"]}'
            lines.append(f'  {row["neb"]:<20} {result}')
    text = '\n'.join(lines)+'\n'
    with (root/'report'/'summary.txt').open('a', encoding='utf-8') as f:
        f.write(text)
    print(text, flush=True)
