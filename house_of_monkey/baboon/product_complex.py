"""Construct each atom-mapped product from a specific relaxed reactant pose."""

import csv
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem as FF

from .encounter_search import analyse
from .molecules import BOHR, DEFAULT_MAX_FRAGMENT_GAP, check_fragment_gap, cov, edit, fragment_gap, load, parse_site, read_xyz, validate
from .optimization import FORCE_TOLERANCE, relax, xtb_hessian
from .output_writer import combine_xyz, final_title, write_atom_map, write_xyz
from .path_geometry import align_on_a, saved_conformers, stereo_preserved
from .reactions import edit_text, read_channels, validate_channel
from .solvent import save_medium, xtb_calculator
from house_of_monkey.common.report import SILENT, Scf, Steps
from house_of_monkey.common.xyz import Trajectory
from .molecules import KJ

FIELDS = ('id product_id reaction nuc elec SMILES final_orders_global status reason '
          'reactant_structure reactant_energy_method reactant_energy_kJ_mol '
          'source_nac_distance_A source_nac_angle_deg relaxed_nac relaxed_nac_distance_A '
          'relaxed_nac_angle_deg hydrogen_variant ff_method RS_kJ PD_kJ reaction_kJ '
          'pd_rmsd_A').split()


def hydrogen_choices(mol, rs, edits):
    """Enumerate mapped H transfers, ordered by donor H to acceptor distance."""
    transfers = {}
    for i, j, order in edits:
        if order:
            continue
        for h, donor in ((i,j), (j,i)):
            if mol.GetAtomWithIdx(h).GetAtomicNum() != 1:
                continue
            acceptors = [b if a == h else a for a,b,v in edits if v and h in (a,b)]
            if len(acceptors) == 1 and mol.GetBondBetweenAtoms(h, donor):
                transfers.setdefault(donor, []).append((h, acceptors[0]))
    if not transfers:
        return [edits]
    alternatives = []
    for donor, pairs in transfers.items():
        hydrogens = sorted(a.GetIdx() for a in mol.GetAtomWithIdx(donor).GetNeighbors()
                           if a.GetAtomicNum() == 1)
        options = []
        for selected in permutations(hydrogens, len(pairs)):
            mapping = {h: new for (h,_),new in zip(pairs,selected)}
            distance = sum(np.linalg.norm(rs[new]-rs[acceptor])
                           for (_,acceptor),new in zip(pairs,selected))
            options.append((distance,mapping))
        alternatives.append(options)
    choices, seen = [], set()
    for combination in product(*alternatives):
        mapping = {h:new for _,part in combination for h,new in part.items()}
        changes = [(mapping.get(i,i),mapping.get(j,j),v) for i,j,v in edits]
        key = tuple(sorted((min(i,j),max(i,j),v) for i,j,v in changes))
        score = sum(distance for distance,_ in combination)
        choices.append((score,key,changes))
    result = []
    for _,key,changes in sorted(choices,key=lambda item:(item[0],item[1])):
        if key not in seen:
            seen.add(key)
            result.append(changes)
    return result


def product_guess(graph, rs, elements, n_a, edits, anchor_force, anchor_radius,
                  max_fragment_gap=DEFAULT_MAX_FRAGMENT_GAP, center=None):
    """Optimize the edited product graph starting at the exact RS coordinates."""
    p = Chem.Mol(graph)
    conf = Chem.Conformer(len(elements))
    for i, xyz in enumerate(rs):
        conf.SetAtomPosition(i, xyz)
    p.RemoveAllConformers()
    p.AddConformer(conf)
    if FF.MMFFHasAllMoleculeParams(p):
        props = FF.MMFFGetMoleculeProperties(p, mmffVariant='MMFF94s')
        method = 'MMFF94s'
        def make_field():
            return FF.MMFFGetMoleculeForceField(p, props, ignoreInterfragInteractions=False)
    elif FF.UFFHasAllMoleculeParams(p):
        method = 'UFF'
        def make_field():
            return FF.UFFGetMoleculeForceField(p, ignoreInterfragInteractions=False)
    else:
        raise ValueError('No product force-field parameters')

    changed = {i for a,b,_ in edits for i in (a,b)}
    groups = Chem.GetMolFrags(p)
    main = next((group for group in groups if center in group), max(groups,key=len))

    def minimize_guess(restrain_coproduct=False, start=rs):
        # A fresh force field is required after restoring the original geometry.
        p.GetConformer().SetPositions(start)
        ff = make_field()
        if ff is None:
            raise ValueError(f'Cannot construct product {method} force field')
        constrain = ff.MMFFAddPositionConstraint if method == 'MMFF94s' else ff.UFFAddPositionConstraint
        if anchor_force:
            for i, element in enumerate(elements):
                if element == 'H':
                    continue
                if restrain_coproduct and i not in main:
                    # Allow the leaving group to move away from the reaction
                    # center while avoiding accidental dissociation to infinity.
                    constrain(i,max(3.0,anchor_radius),anchor_force)
                elif i not in changed:
                    constrain(i,anchor_radius,anchor_force)
        status = ff.Minimize(maxIts=1000)
        xyz = align_on_a(rs,p.GetConformer().GetPositions(),elements,n_a,edits)
        return status,xyz

    def bounded_guess(start):
        status, xyz = minimize_guess(start=start)
        restrained = False
        if anchor_force and len(groups)>1 and fragment_gap(graph,xyz)>max_fragment_gap:
            status, xyz = minimize_guess(restrain_coproduct=True, start=start)
            restrained = True
        return status, xyz, restrained

    status,xyz,restrained = bounded_guess(rs)
    transferred = False
    if status or not validate(graph,xyz) or fragment_gap(graph,xyz)>max_fragment_gap:
        # A new X-H bond may initially be several angstroms long. Move only
        # the atom-mapped transferred H into bonding range before retrying.
        broken = {i if elements[i]=='H' else j for i,j,v in edits
                  if not v and 'H' in (elements[i], elements[j])}
        seed = rs.copy()
        for i,j,v in edits:
            if not v or 'H' not in (elements[i],elements[j]):
                continue
            h,acceptor = (i,j) if elements[i]=='H' else (j,i)
            direction = rs[h]-rs[acceptor]
            distance = np.linalg.norm(direction)
            if h in broken and distance>1.e-8:
                seed[h] = rs[acceptor]+direction/distance*(cov('H')+cov(elements[acceptor]))
                transferred = True
        if transferred:
            status,xyz,restrained = bounded_guess(seed)
    if status:
        raise ValueError(f'{method} product guess optimization did not converge')
    if not validate(graph,xyz):
        raise ValueError(f'{method} product guess has incorrect connectivity')
    check_fragment_gap(graph,xyz,max_fragment_gap,'Force-field product guess')
    return xyz, method + (' + H-transfer seed' if transferred else '') + (' + coproduct restraint' if restrained else '')


def recorded_job(args, title, path):
    """The same settings, with the steps of the next relax_endpoint printed and saved to path."""
    return SimpleNamespace(**dict(vars(args), opt_job=(title, path)))


def relax_endpoint(args, graph, xyz):
    """Unconstrained GFN2-xTB relaxation in the requested medium."""
    z = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
    report, job = getattr(args,'report',None) or SILENT, getattr(args,'opt_job',None)
    steps = trace = None
    if job and (report.shows('medium') or report.saves('print_opt_trj','medium')):
        scf = Scf(report)
        path = Trajectory(job[1],[atom.GetSymbol() for atom in graph.GetAtoms()]) if report.saves('print_opt_trj','medium') else None
        steps = Steps(report,'OPT',job[0],path,scf)
        def trace(x, energy, gradient):
            steps(x, energy/27.211386246, gradient*(BOHR/27.211386246))
        calc = xtb_calculator('GFN2-xTB', z, xyz/BOHR, args.solvent, logger=scf)
        calc.set('verbosity', 1)
    else:
        calc = xtb_calculator('GFN2-xTB', z, xyz/BOHR, args.solvent)
        calc.set('verbosity', 0)
    opts = getattr(args,'optimization',None)
    matrix = (lambda: xtb_hessian(opts.hessian_model,z,xyz,args.solvent)) if opts and opts.initial_hessian else None
    limit = FORCE_TOLERANCE*BOHR/27.211386246
    try:
        coords, energy = relax(calc, xyz, matrix, trace) if trace else relax(calc, xyz, matrix)
    except (ValueError,RuntimeError) as error:
        if steps:
            steps.finish(limit, str(error))
        raise
    if steps:
        steps.finish(limit)
    if not np.isfinite(energy) or not validate(graph,coords):
        raise ValueError('GFN2-xTB relaxation changed the intended endpoint connectivity')
    return coords, float(energy)


def main_product_center(mol, changes, reaction, electrophile):
    """Select the desired product fragment for the product guess and export."""
    if reaction == 'aryl_boronate_oxidation':
        for i, j, order in changes:
            if order == 1:
                for oxygen, carbon in ((i,j),(j,i)):
                    if (mol.GetAtomWithIdx(oxygen).GetAtomicNum() == 8
                            and mol.GetAtomWithIdx(carbon).GetAtomicNum() == 6
                            and mol.GetAtomWithIdx(carbon).GetIsAromatic()
                            and mol.GetBondBetweenAtoms(oxygen, carbon) is None):
                        return carbon
        raise ValueError('Aryl boronate oxidation has no mapped phenol-forming bond')
    return electrophile


def save_product_graph(folder, graph, el, pd, center):
    p = Chem.Mol(graph)
    conf = Chem.Conformer(len(el))
    for i, xyz in enumerate(pd):
        conf.SetAtomPosition(i, xyz)
    p.RemoveAllConformers()
    p.AddConformer(conf)
    with Chem.SDWriter(str(folder/'PD.sdf')) as writer:
        writer.write(p)
    main = next(group for group in Chem.GetMolFrags(p) if center in group)
    write_xyz(folder/'PD_main.xyz',[el[i] for i in main],pd[list(main)],final_title('pd_main',note='main product only'))


def run_products(args):
    a, ea, _ = load(args.A)
    b, eb, _ = load(args.B)
    mol, el = Chem.CombineMols(a,b), ea+eb
    reference = mol.GetConformer().GetPositions()
    channels = read_channels(args.reactions,args.only)
    max_gap = getattr(args, 'max_fragment_gap', DEFAULT_MAX_FRAGMENT_GAP)
    out = args.outdir
    # The endpoint stage has already created the sites subdirectory.
    out.mkdir(parents=True, exist_ok=True)
    if (out/'summary.csv').exists():
        raise FileExistsError(f'Existing endpoint summary in {out}')
    save_medium(out,args.solvent)
    saved, cache = [], {}
    with (out/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,FIELDS)
        writer.writeheader()

        def record(row):
            writer.writerow(row)
            f.flush()
            print(row['id'],row['status'],row.get('reason',''),flush=True)

        for row in channels:
            tag = row['id']
            common = dict(product_id=tag,reaction=row['reaction'],nuc=row['nuc'],elec=row['elec'],
                          SMILES=row['SMILES'],final_orders_global=row['final_orders_global'],
                          status='unresolved')
            edits,_,nuc,elec = validate_channel(mol,len(ea),row)
            base = 'RS_' + (row['nuc']+'_'+row['elec']).replace(':','')
            candidates = saved_conformers(args.sites,base,r'(?:_[0-9]+)?')[:args.reactant_top]
            if not candidates:
                record(dict(common,id=tag,reason='No saved near-attack reactant'))
                continue
            n,c = parse_site(row['nuc']),parse_site(row['elec'])
            def nac(x):
                return analyse(ea,x[:len(ea)],eb,x[len(ea):],n,c,nac_only=True)['nac']
            for rank,(source,method,energy) in enumerate(candidates,1):
                prefix = f'{tag}_RS{rank:02d}'
                report = dict(common,id=prefix,reactant_structure=source,
                              reactant_energy_method=method,reactant_energy_kJ_mol=energy)
                try:
                    symbols, original = read_xyz(args.sites/(source+'.xyz'))
                    if symbols != el or not validate(mol,original):
                        raise ValueError('Source RS atom order or graph mismatch')
                    if not stereo_preserved(mol, (), [reference,original]):
                        raise ValueError('Source RS changed conserved input stereochemistry')
                    before = nac(original)
                    report.update(source_nac_distance_A=before['d'],source_nac_angle_deg=before['theta'])
                    if not before['ok']:
                        raise ValueError('Source RS no longer meets NAC criteria')
                    if source not in cache:
                        cache[source] = relax_endpoint(recorded_job(
                            args,f'Reactant {source} optimization',out/f'reactant_{source}-pos.xyz'),mol,original)
                    rs,e0 = cache[source]
                    if not stereo_preserved(mol, [], [original,rs]):
                        raise ValueError('RS relaxation changed conserved stereochemistry')
                    try:
                        check_fragment_gap(mol,rs,max_gap,'Relaxed reactant')
                    except ValueError:
                        failed = out/prefix
                        failed.mkdir()
                        write_xyz(failed/'RS_source.xyz',el,original,'original saved NAC '+source)
                        write_xyz(failed/'RS.xyz',el,rs,final_title('rs',e0/KJ,note='relaxed reactant with excessive fragment separation'))
                        raise
                    after = nac(rs)
                    report.update(RS_kJ=e0,relaxed_nac=after['ok'],
                                  relaxed_nac_distance_A=after['d'],relaxed_nac_angle_deg=after['theta'])
                    if args.require_relaxed_nac and not after['ok']:
                        failed = out/prefix
                        failed.mkdir()
                        write_xyz(failed/'RS_source.xyz',el,original,'original saved NAC '+source)
                        write_xyz(failed/'RS.xyz',el,rs,final_title('rs',e0/KJ,note='relaxed reactant outside NAC criterion'))
                        raise ValueError('Unconstrained RS relaxation left the near-attack region')
                    variants = hydrogen_choices(mol,rs,edits)[:args.hydrogen_variants]
                    if not variants:
                        raise ValueError('No valid hydrogen-transfer mapping')
                except (ValueError,RuntimeError,OSError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    record(dict(report,reason=str(exc)))
                    continue
                for variant,changes in enumerate(variants,1):
                    path_id = f'{prefix}_H{variant:02d}'
                    r = dict(report,id=path_id,hydrogen_variant=variant,final_orders_global=edit_text(changes))
                    folder = out/path_id
                    folder.mkdir()
                    write_xyz(folder/'RS_source.xyz',el,original,'original saved NAC '+source)
                    write_xyz(folder/'RS.xyz',el,rs,final_title('rs',e0/KJ,note='unconstrained GFN2-xTB relaxed reactant'))
                    try:
                        graph = edit(mol,changes)
                        if Chem.MolToSmiles(Chem.RemoveHs(graph)) != row['SMILES']:
                            raise ValueError('Hydrogen mapping changes the intended chemical product')
                        graph.AddConformer(Chem.Conformer(len(el)))
                        center = main_product_center(mol,changes,row['reaction'],elec)
                        guess,ff = product_guess(graph,rs,el,len(ea),changes,args.anchor_force,args.anchor_radius,
                                                 max_fragment_gap=max_gap,center=center)
                        if not stereo_preserved(mol,changes,[rs,guess]):
                            raise ValueError('Product guess failed conserved stereochemistry or SN2 inversion')
                        r['ff_method'] = ff
                        write_xyz(folder/'PD_guess.xyz',el,guess,final_title('pd_guess',note='reactant-derived product guess '+ff))
                        check_fragment_gap(graph,guess,max_gap,'Force-field product guess')
                        pd,e1 = relax_endpoint(recorded_job(
                            args,f'Product {path_id} optimization',folder/'pd-pos.xyz'),graph,guess)
                        pd = align_on_a(rs,pd,el,len(ea),changes)
                        if not validate(graph,pd):
                            raise ValueError('Relaxed product graph mismatch')
                        if not stereo_preserved(mol,changes,[rs,pd]):
                            raise ValueError('Product relaxation failed conserved stereochemistry or SN2 inversion')
                        try:
                            check_fragment_gap(graph,pd,max_gap,'Relaxed product')
                        except ValueError:
                            write_xyz(folder/'PD_separated.xyz',el,pd,final_title('pd',e1/KJ,note='unresolved relaxed product with distant fragments'))
                            raise
                        write_xyz(folder/'PD.xyz',el,pd,final_title('pd',e1/KJ,(e1-e0),'unconstrained GFN2-xTB relaxed product complex'))
                        write_atom_map(folder,el,tuple(range(len(el))),rs,pd)
                        save_product_graph(folder,graph,el,pd,center)
                        r.update(status='ready',PD_kJ=e1,reaction_kJ=e1-e0,
                                 pd_rmsd_A=float(np.sqrt(np.mean(np.sum((pd-rs)**2,axis=1)))))
                        saved.append(folder/'PD.xyz')
                    except (ValueError,RuntimeError,OSError,ArithmeticError,np.linalg.LinAlgError) as exc:
                        r['reason'] = str(exc)
                    record(r)
    if saved:
        combine_xyz(out/'all_conf.xyz', saved)
