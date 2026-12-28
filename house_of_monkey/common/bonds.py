"""Bond orders of neutral molecules with nitro groups, and stereo differences, from XYZ geometries.

RDKit's DetermineBonds fails on some nitro compounds, depending on the atom order. Here each NO2 is found
from the connectivity and replaced by H, RDKit assigns the rest, and N+(=O)-O- is put back.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


def nitro_bonds(mol):
    """mol: from Chem.MolFromXYZ..., one molecule. Returns it with bond orders and the same atom order."""
    mol = Chem.RWMol(mol)
    rdDetermineBonds.DetermineConnectivity(mol)
    groups = {}
    for atom in mol.GetAtoms():
        ends = [a.GetIdx() for a in atom.GetNeighbors() if a.GetSymbol() == "O" and a.GetDegree() == 1]
        if atom.GetSymbol() == "N" and atom.GetDegree() == 3 and len(ends) == 2:
            groups[atom.GetIdx()] = ends
    if not groups:
        raise ValueError("Could not assign bond orders. Provide one neutral closed-shell molecule with all H atoms.")
    oxygens = {o for ends in groups.values() for o in ends}
    keep = [i for i in range(mol.GetNumAtoms()) if i not in oxygens]
    core = Chem.RWMol(mol)
    for n in groups:
        core.GetAtomWithIdx(n).SetAtomicNum(1)
    for o in sorted(oxygens, reverse=True):
        core.RemoveAtom(o)
    rdDetermineBonds.DetermineBondOrders(core, charge=0)
    Chem.Kekulize(core, clearAromaticFlags=True)
    for bond in core.GetBonds():
        i, j = keep[bond.GetBeginAtomIdx()], keep[bond.GetEndAtomIdx()]
        mol.GetBondBetweenAtoms(i, j).SetBondType(bond.GetBondType())
    for atom in core.GetAtoms():
        mol.GetAtomWithIdx(keep[atom.GetIdx()]).SetFormalCharge(atom.GetFormalCharge())
        mol.GetAtomWithIdx(keep[atom.GetIdx()]).SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
    for n, (double, single) in groups.items():
        mol.GetAtomWithIdx(n).SetFormalCharge(1)
        mol.GetAtomWithIdx(single).SetFormalCharge(-1)
        mol.GetBondBetweenAtoms(n, double).SetBondType(Chem.BondType.DOUBLE)
        mol.GetBondBetweenAtoms(n, single).SetBondType(Chem.BondType.SINGLE)
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(True)
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


# Longest double bond outside rings, angstrom. GFN2-xTB: C=N 1.257 to 1.291, amide C-N 1.337 (pairs 03, 04, 05, 07, 08).
DOUBLE = {("C", "C"): 1.40, ("C", "N"): 1.31, ("N", "N"): 1.30}


def _stereo(symbols, x, pairs):
    """({centre: +1 or -1}, {double bond: 'cis' or 'trans'}) by the rank of the substituents."""
    mol = Chem.RWMol()
    for symbol in symbols:
        atom = Chem.Atom(symbol)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j in sorted(tuple(sorted(map(int, p))) for p in pairs):
        mol.AddBond(i, j, Chem.BondType.SINGLE)
    mol = mol.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))
    near = [sorted((a.GetIdx() for a in atom.GetNeighbors()), key=lambda k: rank[k]) for atom in mol.GetAtoms()]
    centres, doubles = {}, {}
    for k, around in enumerate(near):
        if symbols[k] in "CN" and len(around) == 4 and len({rank[a] for a in around}) == 4:
            a, b, c, d = (x[i] for i in around)
            centres[k] = int(np.sign(np.dot(a-d, np.cross(b-d, c-d))))
    for bond in mol.GetBonds():
        i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        limit = DOUBLE.get(tuple(sorted((symbols[i], symbols[j]))))
        if limit is None or bond.IsInRing() or np.linalg.norm(x[i]-x[j]) > limit:
            continue
        ends = [[a for a in near[k] if a != other] for k, other in ((i, j), (j, i))]
        if any(len(e) not in (1, 2) or len({rank[a] for a in e}) != len(e) for e in ends):
            continue
        axis = (x[j]-x[i])/np.linalg.norm(x[j]-x[i])
        u, v = (x[e[-1]]-x[k]-axis*np.dot(x[e[-1]]-x[k], axis) for e, k in zip(ends, (i, j)))
        doubles[i, j] = "cis" if np.dot(u, v) > 0 else "trans"
    return centres, doubles


def stereo_difference(symbols, found, expected, pairs_found, pairs_expected):
    """Sentences for E/Z and stereocentres that differ between two geometries (angstrom) with the same bonds.

    For information: the bond check cannot see this. The complete mirror image has the same energy and
    is not a difference. So a single stereocentre that is inverted is NOT reported: it looks like the mirror
    image (SN2 with retention, a racemised centre). Centres that differ only through a ring are not seen either.
    """
    (c1, d1), (c2, d2) = (_stereo(symbols, np.asarray(x, float), p)
                          for x, p in ((found, pairs_found), (expected, pairs_expected)))
    name = lambda k: f"{symbols[k]}{k+1}"
    lines = [f"{name(i)}={name(j)} is {d1[i, j]}, expected {d2[i, j]}"
             for i, j in sorted(d1.keys() & d2.keys()) if d1[i, j] != d2[i, j]]
    shared = sorted(c1.keys() & c2.keys())
    changed = [k for k in shared if c1[k] != c2[k]]
    if len(changed) < len(shared):
        lines += [f"stereocentre {name(k)} is inverted" for k in changed]
    return lines
