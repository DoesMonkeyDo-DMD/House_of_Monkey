"""Explicit-H, two contiguous neutral fragments in a single supplied geometry."""
import hashlib
import re
from types import SimpleNamespace
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from house_of_monkey.common.bonds import nitro_bonds
from house_of_monkey.common.messages import advise
from .build import frame_records, groups, bonds
from .io_baboon import require


def read_complex(source):
    return parse_complex(source.read_bytes(),str(source))


def parse_complex(raw,name):
    records = list(frame_records(raw.decode("utf-8-sig"),name))
    require(len(records)==1, "Select one XYZ frame")
    el,x,header = records[0]
    edges = bonds(el,x)
    parts = groups(len(el),edges)
    order = ("The first block of atoms in the file is read as A, the second as B.",
             ["Write all atoms of A first, then all atoms of B.",
              "Give the reacting pair in the comment line, numbered within each molecule."], "B:1 -> A:3")
    require(len(parts)==2, "Expected contiguous A and B")
    if max(parts[0])!=len(parts[0]):
        raise advise(ValueError("Expected contiguous A and B: A must come first in the file"),*order)
    split = len(parts[0])
    match = re.search(r"B:(\d+)\s*->\s*A:(\d+)",header)
    if match is None:
        raise advise(ValueError("Expected B:i -> A:j in XYZ comment, and A must come first in the file"),*order)
    b,a = map(int,match.groups())
    require(1<=a<=split and 1<=b<=len(el)-split, "Invalid contact IDs")
    orders,types,smiles = [],[],[]
    for lo,hi in ((0,split),(split,len(el))):
        block = str(hi-lo)+"\n\n"+"".join(f"{e} {i} {j} {k}\n" for e,(i,j,k) in zip(el[lo:hi],x[lo:hi]))
        mol = Chem.MolFromXYZBlock(block)
        try:
            rdDetermineBonds.DetermineBonds(mol,charge=0)
        except (ValueError,RuntimeError):
            mol = nitro_bonds(Chem.MolFromXYZBlock(block))
        smiles.append(Chem.MolToSmiles(Chem.RemoveHs(mol)))
        Chem.Kekulize(mol,clearAromaticFlags=True)
        for atom in mol.GetAtoms():
            e = atom.GetSymbol()
            require(e in ("C","N","O","H","F","S","Cl") and not atom.GetNumRadicalElectrons(),"Unsupported solute atom")
            hybrid = str(atom.GetHybridization())
            typ = e if e in ("H","F","Cl") else e+{"SP3":".3","SP2":".2","SP":".1"}[hybrid]
            if e=="N" and atom.GetFormalCharge()==1:
                typ="N.pl3"
            if e=="N" and any(n.GetSymbol()=="C" and any(
                bond.GetBondTypeAsDouble()==2 and bond.GetOtherAtom(n).GetSymbol()=="O"
                for bond in n.GetBonds()) for n in atom.GetNeighbors()):
                typ="N.am"
            types.append(typ)
        for bond in mol.GetBonds():
            i,j=sorted((bond.GetBeginAtomIdx()+lo+1,bond.GetEndAtomIdx()+lo+1))
            orders.append([i,j,int(bond.GetBondTypeAsDouble())])
    require({(i,j) for i,j,_ in orders}==edges,"Inconsistent XYZ connectivity")
    table = Chem.GetPeriodicTable()
    masses = np.array([table.GetAtomicWeight(e) for e in el])
    radii = np.array([table.GetRvdw(e) for e in el])
    ids = [f"A:{i+1}" if i<split else f"B:{i+1-split}" for i in range(len(el))]
    print("Neutral XYZ fragments:",smiles,"contact",split+b,a,np.linalg.norm(x[split+b-1]-x[a-1]))
    return SimpleNamespace(elements=tuple(el),x=x,split=split,ids=ids,edges=sorted(edges),
        sites=[split+b,a],mass=masses,radii=radii,raw=raw,sha=hashlib.sha256(raw).hexdigest(),
        chemistry=dict(split=split,orders=orders,types=types,smiles=smiles))
