"""Organic solvent registry and periodic Packmol preparation."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree
from . import ambertools
from .io_baboon import require

# Approximate ambient liquid densities (g/mL), for initial packing only.
# https://cameo.mfa.org/images/f/fe/Download_file_140.pdf
SOLVENTS = {
    "Acetonitrile": ("CC#N", .787),
    "Acetone": ("CC(=O)C", .788),
    "Ethanol": ("CCO", .789),
    "Methanol": ("CO", .787),
    "CH2Cl2": ("ClCCl", 1.326),
    "CCl4": ("ClC(Cl)(Cl)Cl", 1.589),
    "DMF": ("CN(C)C=O", .944),
    "DMSO": ("CS(C)=O", 1.092),
    "THF": ("C1CCOC1", .888),
    "Chloroform": ("ClC(Cl)Cl", 1.485),
    "Hexane": ("CCCCCC", .659),
    "Toluene": ("Cc1ccccc1", .867),
}
ALIASES = {name.lower():name for name in ("Water",*SOLVENTS)}
ALIASES.update(dichloromethane="CH2Cl2",carbon_tetrachloride="CCl4",tetrahydrofuran="THF",
               dimethylformamide="DMF",dimethylsulfoxide="DMSO",n_hexane="Hexane")


def name(value):
    require(isinstance(value,str) and value.strip().lower() in ALIASES,
            "Unknown solvent. Choose Water or one of: "+", ".join(SOLVENTS))
    return ALIASES[value.strip().lower()]


def molecule(solvent):
    smiles,density = SOLVENTS[solvent]
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    require(AllChem.EmbedMolecule(mol,randomSeed=12345)==0,"Solvent embedding failed")
    result = AllChem.MMFFOptimizeMolecule(mol,maxIters=500) if AllChem.MMFFHasAllMoleculeParams(mol) else AllChem.UFFOptimizeMolecule(mol,maxIters=500)
    require(result==0,"Solvent template geometry did not converge")
    Chem.Kekulize(mol,clearAromaticFlags=True)
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    table = Chem.GetPeriodicTable()
    masses = np.array([table.GetAtomicWeight(e) for e in elements])
    coords = np.array(mol.GetConformer().GetPositions())
    coords -= np.average(coords,axis=0,weights=masses)
    types = [e if e in ("H","Cl") else e+{"SP3":".3","SP2":".2","SP":".1"}[str(a.GetHybridization())]
             for e,a in zip(elements,mol.GetAtoms())]
    bonds = [[b.GetBeginAtomIdx()+1,b.GetEndAtomIdx()+1,int(b.GetBondTypeAsDouble())] for b in mol.GetBonds()]
    return dict(name=solvent,smiles=smiles,density_g_ml=density,elements=elements,
                masses=masses.tolist(),types=types,orders=bonds,template_xyz_A=coords.tolist())


def xyz_file(path, symbols, coords):
    path.write_text(str(len(symbols))+"\nCage coordinates (angstrom)\n"+"".join(
        f"{el} {x:.10f} {y:.10f} {z:.10f}\n" for el,(x,y,z) in zip(symbols,coords,strict=True)),encoding="ascii")


def packmol(solute, elements, spec, side, count, seed):
    """Pack complete molecules under PBC, retaining the input atom order."""
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        xyz_file(folder/"solute.xyz",elements,solute)
        xyz_file(folder/"solvent.xyz",spec["elements"],spec["template_xyz_A"])
        text=f"""tolerance 1.8
filetype xyz
output packed.xyz
seed {seed%2147483646+1}
pbc 0 0 0 {side} {side} {side}
structure solute.xyz
  number 1
  fixed 0. 0. 0. 0. 0. 0.
end structure
structure solvent.xyz
  number {count}
  inside box 0. 0. 0. {side} {side} {side}
end structure
"""
        (folder/"packmol.inp").write_text(text,encoding="ascii")
        proc=subprocess.run(ambertools.command("packmol",folder),capture_output=True,text=True,errors="replace")
        if proc.returncode==ambertools.MISSING:
            raise RuntimeError("Packmol was not found. "+ambertools.SETTINGS+" "+proc.stderr.strip()[-300:])
        if proc.returncode or "Success!" not in proc.stdout:
            raise RuntimeError("Packmol failed: "+(proc.stdout+proc.stderr)[-2200:])
        rows=(folder/"packed.xyz").read_text().splitlines()[2:]
        fields=[row.split() for row in rows]
        require([r[0].capitalize() for r in fields]==list(elements)+spec["elements"]*count,
                "Packmol atom ordering changed")
        xyz=np.array([r[1:4] for r in fields],float)
        require(np.isfinite(xyz).all() and np.allclose(xyz[:len(solute)],solute,rtol=0,atol=2e-4),
                "Packmol moved the fixed solute or returned invalid coordinates")
        molecules=xyz[len(solute):].reshape(count,len(spec["elements"]),3)
        # Reconstruct periodic molecules about the first atom and validate internal distances.
        d=molecules-molecules[:,:1]
        molecules=molecules[:,:1]+d-side*np.rint(d/side)
        reference=np.asarray(spec["template_xyz_A"])
        a,b=np.triu_indices(len(reference),1)
        require(np.allclose(np.linalg.norm(molecules[:,a]-molecules[:,b],axis=-1),
                            np.linalg.norm(reference[a]-reference[b],axis=-1),rtol=0,atol=4e-4),
                "Packmol changed solvent internal geometry")
        positions=np.vstack((solute,molecules.reshape(-1,3)))%side
        labels=np.concatenate((np.zeros(len(solute),dtype=int),np.repeat(np.arange(1,count+1),len(reference))))
        pairs=cKDTree(positions,boxsize=side).query_pairs(1.79,output_type="ndarray")
        require(not np.any(labels[pairs[:,0]]!=labels[pairs[:,1]]),"Packmol periodic intermolecular clash")
        return molecules,text,proc.stdout


def prepare_pack(x, elements, masses, radii, sites, solvent, seed, cutoffs, preview, available, edge=None):
    spec=molecule(solvent)
    solvent_mass=np.sum(spec["masses"])
    center=np.average(x,axis=0,weights=masses)
    # Initial packing padding based on the physical size of one solvent molecule.
    template=np.asarray(spec["template_xyz_A"])
    table=Chem.GetPeriodicTable()
    solvent_radii=np.array([table.GetRvdw(e) for e in spec["elements"]])
    padding=max(3.15,float(np.max(np.linalg.norm(template,axis=1)+solvent_radii)))
    radius=float(np.max(np.linalg.norm(x-center,axis=1)+radii)+padding)
    span=np.linalg.norm(x[sites[0]-1]-x[sites[1]-1])
    side=float(np.ceil(20*max(radius+2*padding,span+padding,max(cutoffs)+padding,11.0))/10)
    if edge is not None:
        require(edge>=side,f"Edge {edge:g} A is too small for this complex. Use at least {side:.1f} A or reduce the separation")
        side=float(edge)
    # Sum of atom spheres is an upper estimate of excluded solute volume.
    accessible=side**3-float(np.sum(4*np.pi*radii**3/3))
    count=int(np.floor(spec["density_g_ml"]*.602214076*accessible/solvent_mass))
    require(count>0,"No solvent fits in the estimated box")
    budget=32*1024**2+count*len(spec["elements"])*2048
    print(f"{solvent}: {side:.1f} A cube, {count:,} molecules, estimated {budget/1024**2:.1f} MiB packing budget")
    if preview:
        return None
    require(available is None or budget<available*.75,"Organic packing budget exceeds 75% of available RAM")
    solute=x-center+side/2
    molecules,text,log=packmol(solute,elements,spec,side,count,seed)
    return solute,side,radius,molecules,spec,text,log
