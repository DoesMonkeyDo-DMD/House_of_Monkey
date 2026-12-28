"""Run CI-NEB directly on each reactant-derived pair of optimized endpoints."""

import csv
import math
import re

import numpy as np
from rdkit import Chem

from .atom_mapping import validate_ids
from .molecules import DEFAULT_MAX_FRAGMENT_GAP, KJ, check_fragment_gap, cov, load, read_xyz, validate
from .neb_report import BandLog, write_result
from .neb_conditions import NEB_DEFAULTS, relax_orca_band, validate_conditions
from .output_writer import final_title, write_mapping, write_path, write_summary, write_xyz
from .path_geometry import align_on_a, geometry_metrics, initial_path, prepare_adaptive_band, stereo_preserved
from .solvent import ase_solvation, check_medium, save_medium
from .product_complex import FIELDS as PRODUCT_FIELDS, hydrogen_choices, recorded_job, relax_endpoint
from .reactions import read_channels, reaction_table, validate_channel


def has_partial_bond(el, x, pairs):
    """is at least one reacting bond partly formed or broken in this geometry?"""
    return any(
        1.12 < np.linalg.norm(x[i] - x[j]) / (cov(el[i]) + cov(el[j])) < 1.8 for i, j in pairs
    )



def validate_atom_map(folder, elements, rs, pd):
    with (folder/'atom_map.csv').open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(elements):
        raise ValueError('Product atom-map length mismatch')
    for i, (row,element) in enumerate(zip(rows,elements),1):
        if row['element'] != element or any(int(row[key]) != i for key in
                                             ('RS_index','input_PD_row','NEB_PD_index')):
            raise ValueError('Product atom map does not preserve A-then-B numbering')
        displacement = float(row['displacement_A'] or '')
        expected = np.linalg.norm(rs[i-1]-pd[i-1])
        if not np.isfinite(displacement) or not math.isclose(displacement, expected, abs_tol=2.e-6, rel_tol=0):
            raise ValueError('Product atom-map displacements disagree with saved endpoints')


def run_pair(args, row, mol, el, n_a, folder, report, rs_cache=None, proposal=None):
    source = args.endpoints/row['id']
    rs_symbols, rs = read_xyz(source/'RS.xyz')
    pd_symbols, pd = read_xyz(source/'PD.xyz')
    changes,graph,nuc,elec = validate_channel(mol,n_a,row)
    graph.AddConformer(Chem.Conformer(len(el)))
    if rs_symbols != el or pd_symbols != el or not validate(mol,rs) or not validate(graph,pd):
        raise ValueError('Saved endpoints failed atom order or connectivity checks')
    reference = mol.GetConformer().GetPositions()
    if not stereo_preserved(mol, (), [reference,rs]):
        raise ValueError('Saved reactant changed conserved input stereochemistry')
    if not stereo_preserved(mol, changes, [rs,pd]):
        raise ValueError('Saved product failed conserved stereochemistry or SN2 inversion')
    validate_atom_map(source,el,rs,pd)
    e0,e1,de = (float(row[name] or '') for name in ('RS_kJ','PD_kJ','reaction_kJ'))
    if not all(math.isfinite(e) for e in (e0,e1,de)) or not math.isclose(de,e1-e0,abs_tol=1e-5):
        raise ValueError('Saved endpoint energy data are inconsistent')
    if proposal is not None:
        original,_,_,_ = validate_channel(mol,n_a,proposal)
        if any(row[key]!=proposal[key] for key in ('reaction','nuc','elec','SMILES')):
            raise ValueError('Saved endpoint metadata disagrees with original reaction channel')
        variants = hydrogen_choices(mol,rs,original)
        def bond_set(edits):
            return {(min(i,j),max(i,j),v) for i,j,v in edits}
        if not any(bond_set(changes)==bond_set(variant) for variant in variants):
            raise ValueError('Saved endpoint edits do not match a mapped variant of the original channel')
    max_gap = getattr(args, 'max_fragment_gap', DEFAULT_MAX_FRAGMENT_GAP)
    check_fragment_gap(mol,rs,max_gap,'Saved reactant')
    check_fragment_gap(graph,pd,max_gap,'Saved product')
    endpoint = 'reactant-derived'
    if getattr(args, 'optimize_endpoints', False):
        original_rs = rs.copy()
        try:
            key = rs.tobytes()
            if rs_cache is not None and key in rs_cache:
                rs, e0 = rs_cache[key]
            else:
                rs, e0 = relax_endpoint(recorded_job(args, f'{row["id"]} reactant optimization', folder/'rs-pos.xyz'), mol, rs)
                if not validate(mol, rs) or not stereo_preserved(mol, (), [original_rs,rs]):
                    raise ValueError('Reactant connectivity or conserved stereochemistry changed')
                if not math.isfinite(e0):
                    raise ValueError('Nonfinite relaxed reactant energy')
                check_fragment_gap(mol,rs,max_gap,'Reoptimized reactant')
                if rs_cache is not None:
                    rs_cache[key] = (rs.copy(), e0)
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            raise ValueError(f'NEB reactant endpoint reoptimization failed: {exc}') from exc
        try:
            pd, e1 = relax_endpoint(recorded_job(args, f'{row["id"]} product optimization', folder/'pd-pos.xyz'), graph, pd)
            pd = align_on_a(rs,pd,el,n_a,changes)
            if not validate(graph,pd) or not stereo_preserved(mol,changes,[rs,pd]):
                raise ValueError('Product connectivity or stereochemistry check failed')
            if not math.isfinite(e1):
                raise ValueError('Nonfinite relaxed product energy')
            check_fragment_gap(graph,pd,max_gap,'Reoptimized product')
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            raise ValueError(f'NEB product endpoint reoptimization failed: {exc}') from exc
        de = e1-e0
        endpoint = 'reoptimized'
    write_xyz(folder/'RS.xyz',el,rs,final_title('rs',e0/KJ,0.,f'GFN2-xTB reactant endpoint ({endpoint})'))
    write_xyz(folder/'PD.xyz',el,pd,final_title('pd',e1/KJ,de,f'GFN2-xTB product endpoint ({endpoint})'))
    report.update(endpoint=endpoint,edits=row['final_orders_global'],RS_kJ=e0,reaction_kJ=de,
                  product_structure=folder.name+'/PD.xyz')
    guess,metrics,score,reason,method,original_reason,retry_reason,attempts = prepare_adaptive_band(
        mol,el,rs,pd,changes,nuc,elec,args.images,args.profile,
        getattr(args,'max_images',NEB_DEFAULTS['max_images']))
    report.update(initial_path_method=method,initial_path_original_reason=original_reason,
                  initial_path_retry_reason=retry_reason,initial_path_attempts=attempts,
                  images_used=len(guess))
    report.update(initial_path_score=score,initial_rmsd_A=metrics['rmsd_A'],
                  approach_motion_deg=metrics['approach_motion_deg'],
                  attack_angle_deg=metrics['attack_angle_deg'],
                  bond_backtracking_A=metrics['bond_backtracking_A'],
                  initial_bond_strain=metrics['max_bond_strain'],
                  initial_clash_ratio=metrics['clash_ratio'],
                  initial_segment_clash_ratio=metrics['segment_clash_ratio'])
    write_mapping(folder,el,tuple(range(len(el))),rs,pd,len(guess),guess)
    for i,xyz in enumerate(guess):
        write_xyz(folder/'initial_path.xyz',el,xyz,final_title(folder.name,Image=i,note='geometric CI-NEB seed'),'w' if i==0 else 'a')
    if reason:
        raise ValueError('Initial path rejected: '+reason)
    pairs = [(i,j) for i,j,v in changes if bool(v)!=(mol.GetBondBetweenAtoms(i,j) is not None)]
    def validate_final_band(frames):
        metrics, _, reason = geometry_metrics(mol,el,frames[0],frames[-1],changes,nuc,elec,frames)
        report.update(final_bond_strain=metrics['max_bond_strain'],
                      final_clash_ratio=metrics['clash_ratio'],
                      final_segment_clash_ratio=metrics['segment_clash_ratio'])
        return reason

    neb(args,folder,el,rs,pd,report,guess,pairs,geometry_check=validate_final_band)


def run_kinetics(args):
    validate_conditions({k: getattr(args, k, default) for k, default in NEB_DEFAULTS.items()})
    if args.images < 5 or args.maxiter < 1 or not math.isfinite(args.window) or args.window < 0:
        raise ValueError('Use at least 5 images, positive maxiter and nonnegative window')
    if not (args.endpoints/'medium.txt').is_file():
        raise ValueError('Product endpoints have no saved solvent marker')
    check_medium(args.endpoints,args.solvent)
    with (args.endpoints/'summary.csv').open() as f:
        reader = csv.DictReader(f)
        if not set(PRODUCT_FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError('Expected a Ver3 reactant-derived product summary')
        rows = list(reader)
    if any(any(r.get(field) is None for field in PRODUCT_FIELDS) for r in rows):
        raise ValueError('Truncated or malformed product summary row')
    channels = sorted({r['product_id'] for r in rows})
    validate_ids([{'id':tag} for tag in channels],args.only)
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)) or any(
            r['status'] not in ('ready','unresolved') or
            not re.fullmatch(re.escape(r['product_id'])+r'(?:_RS[0-9]{2,}(?:_H[0-9]{2,})?)?',r['id']) or
            (r['status']=='ready' and not re.fullmatch(re.escape(r['product_id'])+r'_RS[0-9]{2,}_H[0-9]{2,}',r['id']))
            for r in rows):
        raise ValueError('Invalid or duplicate reactant-derived pair ID or status')
    a,ea,_ = load(args.A)
    b,eb,_ = load(args.B)
    mol,el = Chem.CombineMols(a,b),ea+eb
    proposals = None
    for upstream in (args.endpoints.parent/'reactant',args.endpoints.parent/'reactions'):
        if reaction_table(upstream).is_file():
            proposals = {row['id']:row for row in read_channels(upstream)}
            break
    args.outdir.mkdir(parents=True)
    save_medium(args.outdir,args.solvent)
    (args.outdir/'settings.txt').write_text(str(args))
    reports, rs_cache = [], {}
    for row in rows:
        if args.only and row['product_id'] not in args.only:
            continue
        report = dict(id=row['id'],product_id=row['product_id'],reaction=row['reaction'],
                      reactant_structure=row['reactant_structure'],reactant_energy_method=row['reactant_energy_method'],
                      reactant_energy_kJ_mol=row['reactant_energy_kJ_mol'],status='unresolved',
                      edits=row['final_orders_global'])
        if row['status']!='ready':
            report['reason'] = row['reason'] or 'Product construction unresolved'
        else:
            folder = args.outdir/row['id']
            folder.mkdir()
            try:
                proposal = None if proposals is None else proposals.get(row['product_id'])
                if proposals is not None and proposal is None:
                    raise ValueError('Saved endpoint has no original reaction channel')
                run_pair(args,row,mol,el,len(ea),folder,report,rs_cache,proposal)
            except (ValueError,RuntimeError,OSError,ArithmeticError,KeyError,np.linalg.LinAlgError) as exc:
                report['reason'] = str(exc)
                write_result(folder,getattr(args,'report',None),report['status'],report['reason'])
        reports.append(report)
        write_summary(args,reports)
        print(report['id'],report['status'],report.get('reason',''),flush=True)


def neb(args, d, el, rs, pd, r, guess=None, pairs=None, geometry_check=None):
    from ase import Atoms
    from ase.mep import NEB
    from ase.optimize import FIRE
    from tblite.ase import TBLite
    from ase.units import kJ, mol

    r['status'] = 'neb_unresolved'
    if np.allclose(rs, pd):
        raise ValueError('identical endpoints')
    options = {k: getattr(args, k, default) for k, default in NEB_DEFAULTS.items()}
    legacy = options['profile'] == 'legacy'
    log = BandLog(d, el, options, getattr(args, 'report', None), args.solvent)
    if guess is None:
        guess = initial_path(el, rs, pd, args.images, options['profile'])
    images = [Atoms(el, positions=x) for x in guess]
    for im in images:
        im.calc = TBLite(
            method='GFN2-xTB',
            verbosity=0,
            max_iterations=500,
            solvation=ase_solvation(args.solvent),
        )
    band = NEB(
        images, method='improvedtangent', climb=legacy, k=1.0, remove_rotation_and_translation=True
    )
    if legacy:
        opt = FIRE(band, dt=0.08, maxstep=0.10, logfile=str(d / 'ci.log'))
        ok = opt.run(fmax=0.08, steps=args.maxiter)
    else:
        log.start(len(images))
        ok = relax_orca_band(band, options, d / 'ci.log', getattr(args, 'deadline', None),
                             **({'observer': log.step} if log.active else {}))
    values = [(im.positions.copy(), im.get_potential_energy() * mol / kJ) for im in images]
    if any(not np.isfinite(x).all() or not np.isfinite(e) for x, e in values):
        raise ValueError('nonfinite CI-NEB geometry or energy')
    write_path(d, 'pathway', el, values)
    log.finish(ok, values)
    # Keep the reported reaction energy and barriers on the actual NEB energy reference.
    e0, e1 = values[0][1], values[-1][1]
    if 'RS_kJ' in r and 'reaction_kJ' in r:
        r['endpoint_energy_shift_kJ'] = max(abs(e0-r['RS_kJ']),
                                            abs(e1-(r['RS_kJ']+r['reaction_kJ'])))
    r.update(RS_kJ=e0, reaction_kJ=e1-e0)
    if not ok:
        if not band.climb:
            raise ValueError('Climbing image did not activate; check the barrier and perpendicular forces in ci.log')
        raise ValueError('CI force tolerance not reached')
    from scipy.spatial.distance import pdist

    frames = np.asarray([x for x,_ in values])
    if not np.allclose(pdist(frames[0]),pdist(rs),atol=1.e-6,rtol=0) or not np.allclose(
            pdist(frames[-1]),pdist(pd),atol=1.e-6,rtol=0):
        raise ValueError('CI-NEB changed the internal geometry of a fixed endpoint')
    if geometry_check is not None:
        reason = geometry_check(frames)
        if reason:
            raise ValueError('Optimized band rejected: '+reason)
    peak = int(np.argmax([v for _, v in values]))
    if peak in (0, len(images) - 1):
        raise ValueError('maximum at endpoint')
    x, e = values[peak]
    if pairs and not has_partial_bond(el, x, pairs):
        raise ValueError(
            'peak image has no partly formed or broken bond, so it is not the reaction TS'
        )
    write_xyz(d / 'TS_guess.xyz', el, x, final_title('ts_guess', e/KJ, e-values[0][1],
                                                    'CI-NEB guess only, verify frequencies and endpoints'))
    r.update(
        status='CI_candidate', forward_kJ=e - values[0][1], reverse_kJ=e - values[-1][1], peak_kJ=e
    )
