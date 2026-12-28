"""Write geometry, energy, endpoint mapping and reaction path outputs."""

import csv
import shutil

import numpy as np

from house_of_monkey.common.xyz import final_title, frame, local_extrema

from .molecules import KJ

def write_xyz(path, el, xyz, comment='', mode='w'):
    coords = np.asarray(xyz, dtype=float)
    if coords.shape != (len(el), 3) or not np.isfinite(coords).all():
        raise ValueError(f'Invalid XYZ coordinates for {path}')
    with open(path, mode, encoding='utf-8') as f:
        # 8 decimals, as in earlier versions: the initial path of a CI-NEB can depend on the 9th.
        f.write(frame(el, np.round(coords, 8), comment))


def combine_xyz(path, sources):
    """Concatenate complete XYZ frames without changing their coordinates or labels."""
    with path.open('wb') as dest:
        for source in sources:
            with source.open('rb') as src:
                shutil.copyfileobj(src, dest)


def write_conformer_energies(folder, rows):
    with (folder / 'energies.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['structure', 'method', 'energy_kJ_mol', 'reference_structure', 'relative_kJ_mol']
        )
        writer.writerows(rows)


def write_atom_map(d, el, order, rs, x):
    with (d / 'atom_map.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['RS_index', 'element', 'input_PD_row', 'NEB_PD_index', 'displacement_A'])
        for i, j in enumerate(order):
            w.writerow([i + 1, el[i], j + 1, i + 1, round(float(np.linalg.norm(rs[i] - x[i])), 6)])


def write_mapping(d, el, order, rs, x, images, frames=None):
    from scipy.spatial.distance import pdist

    write_atom_map(d, el, order, rs, x)
    with (d / 'initial_contacts.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'atom1', 'atom2', 'minimum_distance_A'])
        ii, jj = np.triu_indices(len(rs), 1)
        for k, frame in enumerate(np.linspace(rs, x, images) if frames is None else frames):
            dist = pdist(frame)
            p = int(dist.argmin())
            w.writerow([k, ii[p] + 1, jj[p] + 1, round(float(dist[p]), 6)])


def write_path(d, name, el, path):
    with (d / (name + '.csv')).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'relative_kJ_mol', 'absolute_kJ_mol'])
        flags = local_extrema([e for _, e in path])
        for i, (x, e) in enumerate(path):
            de = e - path[0][1]
            w.writerow([i, de, e])
            comment = final_title(d.name, e/KJ, de, Image=i, Ener_loc_max=flags[i][0], Ener_loc_min=flags[i][1])
            write_xyz(d / (name + '.xyz'), el, x, comment, 'a' if i else 'w')


def write_summary(args, reports):
    good = [r for r in reports if r['status'] == 'CI_candidate']
    if good:
        low = min(r['peak_kJ'] for r in good)
        for r in good:
            r['relative_peak_kJ'] = r['peak_kJ'] - low
            r['priority'] = 'refine' if r['relative_peak_kJ'] <= args.window else 'reserve'
    fields = ('id reaction status reason endpoint edits RS_kJ reaction_kJ forward_kJ reverse_kJ '
              'peak_kJ relative_peak_kJ priority product_id reactant_structure reactant_rank '
              'reactant_energy_method reactant_energy_kJ_mol product_structure initial_path_method initial_path_original_reason initial_path_retry_reason initial_path_attempts images_used initial_path_score initial_rmsd_A '
              'approach_motion_deg attack_angle_deg bond_backtracking_A initial_bond_strain initial_clash_ratio '
              'initial_segment_clash_ratio final_bond_strain final_clash_ratio final_segment_clash_ratio '
              'endpoint_energy_shift_kJ').split()
    target = args.outdir / 'ranking.csv'
    temporary = args.outdir / 'ranking.csv.tmp'
    with temporary.open('w', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(reports)
    temporary.replace(target)


def write_run_ensemble(root, folders):
    ensembles = []
    endpoints = folders.get('endpoints')
    sites = folders.get('sites')
    if endpoints is not None:
        # The current layout uses sibling folders; older runs stored NACs
        # within the endpoints directory.
        for candidate in (endpoints.parent/'reactant', endpoints/'reactant', endpoints/'sites'):
            if (candidate/'sites.csv').is_file():
                sites = candidate
                break
    if sites is not None:
        path = sites/'all_conf.xyz'
        if path.is_file():
            ensembles.append(path)
        else:
            ensembles.extend(sorted(sites.glob('RS_*.xyz')))
    if endpoints is not None:
        path = endpoints/'all_conf.xyz'
        if path.is_file():
            ensembles.append(path)
    if ensembles:
        combine_xyz(root/'all_conf.xyz', ensembles)


def stage_result_summary(stage, result):
    with result.open() as inp:
        rows = list(csv.DictReader(inp))
    count = len(rows)
    if stage == 'neb':
        ok = sum(r['status'] == 'CI_candidate' for r in rows)
        state = f'{ok}/{count} CI candidates'
    elif stage == 'endpoints':
        ok = sum(r['status'] == 'ready' for r in rows)
        state = f'{ok}/{count} reactant-derived pairs ready'
    elif stage == 'mechanism':
        ok = sum(r['status'] in ('confirmed','CI_candidate') for r in rows)
        sure = sum(r['status'] == 'confirmed' for r in rows)
        state = f'{count} elementary-step paths: {ok} with a TS, {sure} confirmed'
    elif stage == 'reactions':
        state = f'{count} proposed reaction channels'
    elif stage == 'sites':
        state = f"{sum(int(r['NAC'])>0 for r in rows)}/{count} pairs with NAC"
    else:
        state = f'{count} structures'
    return state
