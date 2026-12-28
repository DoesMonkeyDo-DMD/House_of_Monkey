"""Find products that no reaction rule names: an adduct loses a small neutral molecule HX.

    H-Y-C-X  ->  Y=C + H-X      (Y = C, N, O; X = O, N, S or halogen)

Every sp3 carbon of the adduct is tried. The search only proposes balanced structures.
Whether a product is stable or can form is decided by the later energies and TS.
"""

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from .molecules import edit

LEAVING = ('O', 'N', 'S', 'F', 'Cl', 'Br', 'I')
MAX_HEAVY = 10                 # largest byproduct, in non-hydrogen atoms
NAMES = {'O': 'water', 'CO': 'methanol', 'CCO': 'ethanol', 'CS': 'methanethiol', 'S': 'hydrogen sulfide', 'N': 'ammonia',
         'CN': 'methylamine', 'F': 'HF', 'Cl': 'HCl', 'Br': 'HBr', 'I': 'HI', 'CC(=O)O': 'acetic acid',
         'Oc1ccccc1': 'phenol'}


def fragments(graph):
    """SMILES of the separate molecules, largest first."""
    parts = Chem.GetMolFrags(Chem.RemoveHs(graph), asMols=True)
    parts = sorted(parts, key=lambda m: -m.GetNumHeavyAtoms())
    return [Chem.MolToSmiles(m, isomericSmiles=False) for m in parts]


def byproduct(graph):
    """Readable byproduct of a product complex, or an empty string for a pure addition."""
    return ' + '.join(NAMES.get(s, s) for s in fragments(graph)[1:])


def tautomer_key(graph):
    """Same key for products that differ only by the position of a mobile H."""
    enumerator = rdMolStandardize.TautomerEnumerator()
    keys = []
    for smiles in fragments(graph):
        molecule = Chem.MolFromSmiles(smiles)
        keys.append(smiles if molecule is None else Chem.MolToSmiles(enumerator.Canonicalize(molecule), isomericSmiles=False))
    return '.'.join(sorted(keys))


def merged(state, changes):
    """Add bond edits to a state and keep its attack bond first."""
    new = {(min(i, j), max(i, j)): v for i, j, v in changes}
    result = [(i, j, new.pop((min(i, j), max(i, j)), v)) for i, j, v in state]
    return result+[(*key, v) for key, v in new.items()]


def eliminations(mol, state):
    """Yield the edits (from A.B) of every product made by losing one small neutral HX."""
    adduct = edit(mol, state)
    if len(Chem.GetMolFrags(adduct)) != 1:
        return                 # a coproduct has already left
    for carbon in adduct.GetAtoms():
        if carbon.GetSymbol() != 'C' or carbon.GetDegree() != 4:
            continue
        center = carbon.GetIdx()
        for group in carbon.GetNeighbors():
            bond = adduct.GetBondBetweenAtoms(center, group.GetIdx())
            if group.GetSymbol() not in LEAVING or group.GetFormalCharge() or bond.IsInRing():
                continue
            for donor in carbon.GetNeighbors():
                if donor.GetIdx() == group.GetIdx() or donor.GetSymbol() not in ('C', 'N', 'O') or donor.GetIsAromatic() \
                        or donor.GetFormalCharge():
                    continue
                if any(b.GetBondType() != Chem.BondType.SINGLE for b in donor.GetBonds()):
                    continue
                h = next((a.GetIdx() for a in donor.GetNeighbors() if a.GetAtomicNum() == 1), None)
                if h is None:
                    continue
                product = merged(state, [(center, group.GetIdx(), 0), (donor.GetIdx(), h, 0),
                                         (group.GetIdx(), h, 1), (center, donor.GetIdx(), 2)])
                try:
                    graph = edit(mol, product)
                except (ValueError, RuntimeError):
                    continue
                parts = Chem.GetMolFrags(graph)
                small = min(sum(graph.GetAtomWithIdx(i).GetAtomicNum() > 1 for i in part) for part in parts)
                if len(parts) == 2 and small <= MAX_HEAVY:
                    yield product
