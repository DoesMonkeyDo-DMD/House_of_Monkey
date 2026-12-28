"""Rules for intermediates, and the calculation of one elementary step.

Each intermediate is a neutral closed-shell
graph from a general rule (addition then elimination). They are guesses. Only a
refined saddle, followed downhill to both minima (house_of_monkey.common.saddle), confirms a step.
"""

import csv
import time

import numpy as np
from rdkit import Chem

from .molecules import check_fragment_gap, edit
from .output_writer import write_mapping

FOUND = ('confirmed', 'CI_candidate')


def pair(i, j):
    return min(i, j), max(i, j)


def plain_smiles(graph):
    return Chem.MolToSmiles(Chem.RemoveHs(graph), isomericSmiles=False)


def double_partners(mol, atom, symbols):
    return [b.GetOtherAtomIdx(atom) for b in mol.GetAtomWithIdx(atom).GetBonds()
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(mol.GetAtomWithIdx(atom)).GetSymbol() in symbols]


def intermediates(mol, edits):
    """Return {route: (state name, edits from RS)} for one net reaction, or {} if no rule fits.

    The first edit must be the new bond between nucleophile and electrophile.
    """
    nuc, center, order = edits[0]
    lost = [(j if i == nuc else i) for i, j, v in edits if not v and nuc in (i, j)]
    hs = [h for h in lost if mol.GetAtomWithIdx(h).GetAtomicNum() == 1]
    if not order or not hs or mol.GetAtomWithIdx(center).GetSymbol() != 'C':
        return {}
    h = hs[0]
    add = [(nuc, center, 1), (nuc, h, 0)]
    leaving = [(j if i == center else i) for i, j, v in edits if not v and center in (i, j)]

    def enol(alpha):
        """The H goes to the carbonyl oxygen at the end of the conjugated system."""
        for carbonyl in (a.GetIdx() for a in mol.GetAtomWithIdx(alpha).GetNeighbors() if a.GetIdx() != center):
            for oxygen in double_partners(mol, carbonyl, ('O',)):
                return add+[(center, alpha, 1), (alpha, carbonyl, 2), (carbonyl, oxygen, 1), (oxygen, h, 1)]
        return None

    routes = {}
    if len(leaving) == 1:
        group = leaving[0]
        if mol.GetBondBetweenAtoms(center, group).GetBondType() == Chem.BondType.DOUBLE:
            # Condensation or hydrolysis: C=X + H-Nu -> C(XH)(Nu) -> C=Nu + H2X
            return {'addition-elimination': ('tetrahedral adduct', add+[(center, group, 1), (group, h, 1)])}
        for oxygen in double_partners(mol, center, ('O',)):
            # Acyl substitution through the tetrahedral adduct
            return {'addition-elimination': ('tetrahedral adduct', add+[(center, oxygen, 1), (oxygen, h, 1)])}
        for alpha in double_partners(mol, center, ('C',)):
            state = enol(alpha)
            if state:
                routes['keto'] = ('keto adduct', add+[(center, alpha, 1), (alpha, h, 1)])
                routes['enol'] = ('enol adduct', state)
    elif not leaving:
        final = {pair(i, j): v for i, j, v in edits}
        for alpha in double_partners(mol, center, ('C',)):
            if final.get(pair(center, alpha)) == 1 and final.get(pair(alpha, h)) == 1:
                state = enol(alpha)
                if state:
                    routes['enol'] = ('enol adduct', state)
    return routes


def difference(mol, first, second):
    """Bond edits that turn one state into the next. Both states are edits of mol."""
    a, b = ({pair(i, j): v for i, j, v in state} for state in (first, second))

    def order(edits, key):
        if key in edits:
            return edits[key]
        bond = mol.GetBondBetweenAtoms(*key)
        return 0 if bond is None else int(bond.GetBondTypeAsDouble())
    result = [(*key, order(b, key)) for key in sorted(a.keys() | b.keys()) if order(a, key) != order(b, key)]
    # New bonds first: the first edit defines the forming contact that is monitored.
    return sorted(result, key=lambda e: mol_bond(mol, first, e) or not e[2])


def mol_bond(mol, state, change):
    """Is this pair already bonded in the given state?"""
    edits = {pair(i, j): v for i, j, v in state}
    key = pair(*change[:2])
    return bool(edits[key]) if key in edits else mol.GetBondBetweenAtoms(*key) is not None


def relabel(edits, original, chosen):
    """Apply to later states the hydrogen exchange chosen for the first step."""
    swap = {}
    for (i, j, _), (k, l, _) in zip(original, chosen):
        for old, new in ((i, k), (j, l)):
            if old != new:
                swap[old] = new
    for old, new in list(swap.items()):
        swap.setdefault(new, old)
    return [(swap.get(i, i), swap.get(j, j), v) for i, j, v in edits]


def longest_transfer(states, changes):
    """Largest donor-acceptor distance over which an H has to move, in angstrom.

    states are (graph, xyz) before and after the step. If donor and acceptor belong to one
    molecule in a state, that geometry decides; two separate molecules can still turn.
    """
    far = 0.
    first = states[0][0]
    for i, j, order in changes:
        if not order or first.GetBondBetweenAtoms(i, j) is not None:
            continue
        for h, acceptor in ((i, j), (j, i)):
            if first.GetAtomWithIdx(h).GetAtomicNum() != 1:
                continue
            donor = first.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx()
            same, all_states = [], []
            for graph, xyz in states:
                distance = float(np.linalg.norm(xyz[donor]-xyz[acceptor]))
                all_states.append(distance)
                if any(donor in group and acceptor in group for group in Chem.GetMolFrags(graph)):
                    same.append(distance)
            far = max(far, min(same or all_states))
    return far


def deliver_on_donor_side(graph, new, xyz, changes):
    """Put a transferred H on the side of its donor.

    An adduct can be built with the new H on the far face, where the donor cannot deliver it.
    Exchanging it with an equivalent H of the same atom gives the same molecule and energy.
    """
    xyz = np.array(xyz)
    moved = {i for change in changes for i in change[:2]}
    for i, j, order in changes:
        if not order or graph.GetBondBetweenAtoms(i, j) is not None:
            continue
        for h, acceptor in ((i, j), (j, i)):
            if graph.GetAtomWithIdx(h).GetAtomicNum() != 1:
                continue
            donor = graph.GetAtomWithIdx(h).GetNeighbors()[0].GetIdx()
            if not any(donor in group and acceptor in group for group in Chem.GetMolFrags(new)):
                continue
            others = [a.GetIdx() for a in new.GetAtomWithIdx(acceptor).GetNeighbors()
                      if a.GetAtomicNum() == 1 and a.GetIdx() not in moved]
            if others:
                best = min(others, key=lambda k: np.linalg.norm(xyz[k]-xyz[donor]))
                if np.linalg.norm(xyz[best]-xyz[donor]) < np.linalg.norm(xyz[h]-xyz[donor])-.1:
                    xyz[[h, best]] = xyz[[best, h]]
    return xyz


def build(args, graph, xyz, elements, n_a, changes, center):
    """Relax the next state from the geometry of the present one."""
    from .path_geometry import align_on_a, stereo_preserved
    from .product_complex import product_guess, relax_endpoint

    new = edit(graph, changes)
    new.AddConformer(Chem.Conformer(len(elements)))
    guess, _ = product_guess(new, xyz, elements, n_a, changes, args.anchor_force, args.anchor_radius,
                             max_fragment_gap=args.max_fragment_gap, center=center)
    end, energy = relax_endpoint(args, new, guess)
    end = deliver_on_donor_side(graph, new, end, changes)
    end = align_on_a(xyz, end, elements, n_a, changes)
    if not stereo_preserved(graph, changes, [xyz, end]):
        raise ValueError('Conserved stereochemistry changed')
    check_fragment_gap(new, end, args.max_fragment_gap, 'Relaxed state')
    return new, end, energy


def run_step(args, folder, graph, elements, start, end, changes, report):
    """One CI-NEB. A band with too coarse H motion is repeated with more images."""
    from .ci_neb import neb
    from .path_geometry import geometry_metrics, prepare_adaptive_band

    i, j, _ = next(e for e in changes if e[2] and graph.GetBondBetweenAtoms(*e[:2]) is None)
    nuc, elec = (j, i) if elements[i] == 'H' else (i, j)
    pairs = [(a, b) for a, b, v in changes if bool(v) != (graph.GetBondBetweenAtoms(a, b) is not None)]
    count = args.images
    while True:
        guess, _, _, reason, *_ = prepare_adaptive_band(graph, elements, start, end, changes, nuc, elec, count,
                                                       args.profile, max(count, args.max_images))
        report['images_used'] = len(guess)
        if reason:
            raise ValueError('Initial path rejected: '+reason)
        write_mapping(folder, elements, tuple(range(len(elements))), start, end, len(guess), guess)
        try:
            return neb(args, folder, elements, start, end, report, guess, pairs, geometry_check=lambda frames:
                       geometry_metrics(graph, elements, frames[0], frames[-1], changes, nuc, elec, frames)[2])
        except ValueError as error:
            if 'between consecutive band images' not in str(error) or len(guess) >= args.max_images:
                raise
            count = min(args.max_images, 2*len(guess)-1)


def stereo_notes(elements, found, expected):
    """E/Z and stereocentres that differ between two geometries in angstrom. For information only."""
    from house_of_monkey.common import saddle
    from house_of_monkey.common.bonds import stereo_difference
    from house_of_monkey.common.qm import BOHR
    return stereo_difference(elements, found, expected, saddle.bonds(elements, found/BOHR),
                             saddle.bonds(elements, np.asarray(expected)/BOHR))


def confirm(args, folder, elements, start, end, report):
    """Refine the highest band image to a true saddle and follow it down to both sides."""
    from house_of_monkey.common import saddle
    from house_of_monkey.common.qm import BOHR, XTB, describe, write_xyz as write_bohr
    from house_of_monkey.common.xyz import final_title
    from .neb_report import ts_recorder

    size = len(elements)+2
    lines = (folder/'pathway.xyz').read_text().splitlines()
    frames = np.array([[row.split()[1:4] for row in lines[k+2:k+size]] for k in range(0, len(lines), size)], float)/BOHR
    with (folder/'pathway.csv').open() as f:
        energies = [float(row['absolute_kJ_mol']) for row in csv.DictReader(f)]
    peak = int(np.argmax(energies[1:-1]))+1
    tangent = (frames[peak+1]-frames[peak-1]).ravel()
    notes = []
    log, trace = ts_recorder(folder, elements, getattr(args, 'report', None))
    # The relaxed states of this step, so that every file and table of the folder has the same zero.
    zero = report.get('start_kJ', report['RS_kJ'])
    last = report.get('end_kJ', report['RS_kJ']+report['reaction_kJ'])
    title = lambda name, value, note: final_title(name, value, value*saddle.KJ-zero, note)
    try:
        engine = XTB(elements, frames[peak], args.solvent)
        deadline, energy_of = getattr(args, 'deadline', None), engine.__call__

        class Timed:
            symbols = engine.symbols

            def __call__(self, x):
                if deadline and time.time() > deadline:
                    raise TimeoutError('time limit')
                return energy_of(x)
        result, _ = saddle.characterize(Timed(), frames[peak], start/BOHR, end/BOHR,
                                        tangent/np.linalg.norm(tangent), notes.append, quick=True,
                                        **({'trace': trace} if trace else {}))
    except saddle.Intermediate as error:
        write_bohr(folder/'other_ts.xyz', elements, error.ts, title('other_ts', energy_of(error.ts)[0], 'saddle of another step'))
        write_bohr(folder/'other_minimum.xyz', elements, error.other,
                   title('other_minimum', energy_of(error.other)[0], 'minimum that is neither state of this step'))
        log.text('TS', str(error))
        report['status'] = 'another_step'
        raise ValueError(str(error).replace(' No rate files were written', ''))
    except saddle.WrongSaddle as error:
        report['status'] = 'another_step'
        log.text('TS', str(error))
        raise
    except (ValueError, RuntimeError) as error:
        log.text('TS', 'TS SEARCH FAILED: '+str(error))
        raise
    x, energy, _, wavenumbers, _ = result['TS']
    for role, expected, state in (('RS', start, 'start'), ('PD', end, 'end')):
        for line in stereo_notes(elements, result[role][0]*BOHR, expected):
            log.text('TS', f'Note, {state} of this step: {line} (bonds are the same; the TS stays confirmed)')
    for role, name in (('RS', 'RS_connected.xyz'), ('PD', 'PD_connected.xyz')):
        write_bohr(folder/name, elements, result[role][0],
                   title('ts_to_'+role.lower(), result[role][1], f'minimum reached downhill from the TS, {role} side'))
    write_bohr(folder/'TS_guess.xyz', elements, x, title('ts', energy, 'refined saddle, connected to both states of this step'))
    peak_energy = energy*saddle.KJ
    report.update(status='confirmed', reason='', imaginary_cm1=float(wavenumbers[0]), peak_kJ=peak_energy,
                  forward_kJ=peak_energy-zero, reverse_kJ=peak_energy-last,
                  band_top_kJ=max(energies)-zero)
    if log.shows('medium'):
        describe(log, 'ts', elements, x, args.solvent)
        log.section('CONFIRMED TRANSITION STATE')
    log.value('TS', 'Imaginary frequency', f'{wavenumbers[0]:.2f}', 'cm-1')
    log.value('TS', 'Barrier forward', f'{report["forward_kJ"]:.2f}', 'kJ/mol')
    log.value('TS', 'Barrier reverse', f'{report["reverse_kJ"]:.2f}', 'kJ/mol')
    band_top = report['band_top_kJ']
    if abs(band_top-report['forward_kJ']) > 5:
        log.warning(f'The highest CI-NEB image ({band_top:.1f} kJ/mol) and the refined TS '
                    f'({report["forward_kJ"]:.1f} kJ/mol) differ by more than 5 kJ/mol. Use the refined TS.')
    for note in notes:
        log.text('TS', note)
    log.banner('TRANSITION STATE CONFIRMED')
