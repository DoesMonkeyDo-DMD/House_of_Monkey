"""Generate and retain distinct near-attack reactants for each proposed reaction site."""

import csv

import numpy as np
from rdkit import Chem

from .conformer_search import refine_shortlist, rmsd
from .encounter_search import Scorer, analyse, run_stage1
from .molecules import BOHR, load, parse_site, qeq_charges, read_xyz, validate
from .output_writer import combine_xyz, write_conformer_energies, write_xyz, final_title
from .reactions import read_channels, validate_channel
from .path_geometry import stereo_preserved
from .solvent import save_medium, xtb_calculator


def fukui(path, solvent):
    mol, el, _ = load(path)
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    pos = mol.GetConformer().GetPositions() / BOHR

    def charges(q):
        calc = xtb_calculator('GFN2-xTB', z, pos, solvent, charge=float(q), uhf=abs(q))
        calc.set('verbosity', 0)
        x = np.asarray(calc.singlepoint().get('charges'))
        if x.shape != (len(z),) or not np.isfinite(x).all() or abs(sum(x)-q) > 1e-4:
            raise ValueError('Charge sum failed')
        return x

    neutral = charges(0)
    return charges(1) - neutral, neutral - charges(-1)


def run_sites(args):
    channels = read_channels(args.reactions, args.only)
    pairs = sorted({(r['nuc'], r['elec']) for r in channels})
    ma, a, _ = load(args.A)
    mb, b, _ = load(args.B)
    graph = Chem.CombineMols(ma, mb)
    cut = len(a)
    reference = graph.GetConformer().GetPositions()
    for channel in channels:
        validate_channel(graph,cut,channel)
    x, y = read_xyz(args.A)[1], read_xyz(args.B)[1]
    qA, qB = qeq_charges(a, x), qeq_charges(b, y)
    fs = {}
    if args.fukui:
        for tag, path in [('A', args.A), ('B', args.B)]:
            try:
                fs[tag] = fukui(path, args.solvent)
            except (ValueError, RuntimeError) as exc:
                print(f'Fukui descriptors unavailable for {tag}: {exc}', flush=True)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    if (out/'sites.csv').exists():
        raise FileExistsError(f'Existing NAC result table in {out}')
    save_medium(out, args.solvent)
    saved, energies = [], []
    with (out/'sites.csv').open('w', newline='') as f, (out/'pose_sources.csv').open('w', newline='') as sf:
        w, sources = csv.writer(f), csv.writer(sf)
        w.writerow(['nuc','elec','f_minus_nuc','f_plus_elec','dual_elec','starts',
                    'distinct','NAC','NAC_with_Hbond','saved'])
        sources.writerow(['structure','source','method','distance_A','offnormal_deg'])
        for nu, ele in pairs:
            n, c = parse_site(nu), parse_site(ele)
            scorer = Scorer(a, x, qA, b, y, qB, n, c, 20.0, 15.0, 0.35, 0.30)
            print(f'{nu} -> {ele}: {args.starts} site starts', flush=True)
            def nac(coords):
                return analyse(a, coords[:cut], b, coords[cut:], n, c,nac_only=True)['nac']

            raw = [(f'site_pose_{i+1:03d}', energy, np.vstack([pa,pb]))
                   for i, (energy, pa, pb, _) in enumerate(
                       run_stage1(scorer, args.starts, args.ncpu, args.seed, None, thr=0.0))]
            candidates = []
            for source, energy, coords in raw:
                try:
                    if not validate(graph, coords) or not stereo_preserved(graph, (), [reference, coords]):
                        continue
                    # Keep the complete model energy, including its torsion penalty.
                    if np.isfinite(energy):
                        candidates.append((energy, coords, source))
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    print('Discarded invalid site pose:', source, exc, flush=True)
            candidates.sort(key=lambda item: item[0])
            distinct = []
            for energy, coords, source in candidates:
                near_attack = nac(coords)['ok']
                if not any(near_attack == old[3] and
                           rmsd(coords, old[1]) < args.duplicate_rmsd for old in distinct):
                    distinct.append((energy, coords, source, near_attack))
            near = [(energy, coords, source) for energy, coords, source, near_attack in distinct if near_attack]
            kept = []
            if getattr(args, 'optimization', None) and near:
                refined = refine_shortlist(args, f'{nu} -> {ele}', graph,
                                           [coords for _, coords, _ in near], nac)
                for coords, energy, index in refined:
                    if stereo_preserved(graph, (), [reference,coords]) and nac(coords)['ok'] and not any(
                            rmsd(coords, old[1]) < args.duplicate_rmsd for old in kept):
                        kept.append((energy, coords, near[index][2], 'GFN2-xTB total complex'))
            # Preserve distinct NAC seeds for later electronic relaxation even if
            # preliminary xTB refinement removed or merged some conformers.
            for energy, coords, source in near:
                if not any(rmsd(coords, old[1]) < args.duplicate_rmsd for old in kept):
                    kept.append((energy, coords, source, 'Baboon encounter score'))
            kept = kept[:args.top]
            basename = 'RS_' + (nu + '_' + ele).replace(':', '')
            multiple_methods = len({method for _, _, _, method in kept}) > 1
            hb = sum(bool(analyse(a,coords[:cut],b,coords[cut:],n,c)['hb']) for _,coords,_ in near)
            for rank, (energy, coords, source, method) in enumerate(kept, 1):
                name = basename if rank == 1 else f'{basename}_{rank:02d}'
                info = analyse(a, coords[:cut], b, coords[cut:], n, c)
                path = out/(name+'.xyz')
                write_xyz(path, a+b, coords, final_title(
                    name, note=f'{nu} -> {ele} NAC {rank}; source {source}; {method} {energy:.6f} kJ/mol'))
                delta = '' if multiple_methods else energy-kept[0][0]
                energies.append((name, method, energy, basename, delta))
                sources.writerow([name, source, method, info['nac']['d'], info['nac']['theta']])
                saved.append(path)
            def descriptor(tag, index, orbital):
                return round(float(fs[tag][orbital][index]),5) if tag in fs else ''
            fm = descriptor(n[0], n[1], 0)
            fp = descriptor(c[0], c[1], 1)
            fm_elec = descriptor(c[0], c[1], 0)
            dual = round(fp-fm_elec,5) if fp != '' and fm_elec != '' else ''
            w.writerow([nu,ele,fm,fp,dual,args.starts,len(distinct),len(near),hb,
                        len(kept)])
            f.flush()
            sf.flush()
    if saved:
        combine_xyz(out/'all_conf.xyz', saved)
    write_conformer_energies(out, energies)
