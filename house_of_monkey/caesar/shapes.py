"""Recognize which A·B shape a configuration has. Coordinates in angstrom, A atoms first."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import re

import numpy as np

from house_of_monkey.common.messages import advise
from .io_baboon import bonds, load_run

CONTACT_A = 4.0      # closest A-B heavy-atom distance that counts as touching
SITE_A = 4.0         # reacting-pair distance allowed for a named shape
RMSD_A = 1.5         # B heavy-atom RMSD after fitting A
SAME_A = 0.5         # reference poses closer than this are one shape
LINE_A = 0.1         # heavy atoms of A closer to one line than this cannot fix the orientation


@dataclass
class Shape:
    name: str
    x: np.ndarray    # whole solute
    nuc: int         # zero-based, in B
    elec: int        # zero-based, in A
    members: tuple
    turns: tuple = ()    # atom orders of the same shape with phenyl rings turned by 180 degrees

    def views(self):
        """(coordinates, nuc, elec) of the shape and of its copies with turned phenyl rings."""
        yield self.x, self.nuc, self.elec
        for order in self.turns:
            yield self.x[order], int(order[self.nuc]), int(order[self.elec])


def read_xyz(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    rows = [line.split() for line in lines[2:2+int(lines[0])]]
    return [r[0] for r in rows], np.array([r[1:4] for r in rows], float), lines[1]


def fit(mobile, target):
    """Rotation (never a reflection) and centroids that lay mobile onto target."""
    cm, ct = mobile.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile-cm).T @ (target-ct))
    sign = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, sign]) @ vt, cm, ct


def b_rmsd(x, reference, split, heavy, mirror=True):
    """RMSD of B heavy atoms after fitting A heavy atoms.

    Achiral molecules meet on either face with equal probability, so the mirror
    image of a reference is the same shape when mirror is True.
    """
    a, b = heavy[heavy < split], heavy[heavy >= split]
    best = np.inf
    for flip in ((1, -1) if mirror else (1,)):
        ref = reference*np.array([1, 1, flip])
        rotation, cm, ct = fit(x[a], ref[a])
        moved = (x[b]-cm) @ rotation + ct
        best = min(best, float(np.sqrt(((moved-ref[b])**2).sum(axis=1).mean())))
    return best


def phenyl_turns(elements, x, split):
    """Atom orders that turn one or more phenyl rings by 180 degrees; the shape stays the same.

    A phenyl ring is a six-membered carbon ring that holds a group at one atom and has H on both ortho and both
    meta atoms. The para atom may carry H or another group. The turn swaps ortho with ortho and meta with meta.
    """
    near = [set() for _ in elements]
    for start, stop in ((0, split), (split, len(elements))):
        for i, j in bonds(elements[start:stop], x[start:stop], start):
            near[i-1].add(j-1)
            near[j-1].add(i-1)
    carbon = lambda i: {k for k in near[i] if elements[k] == "C"}
    hydrogen = lambda i: [k for k in near[i] if elements[k] == "H"]
    is_ch = lambda i: elements[i] == "C" and len(near[i]) == 3 and len(hydrogen(i)) == 1
    swaps = {}
    for ipso in range(len(elements)):
        if elements[ipso] != "C" or len(near[ipso]) != 3 or hydrogen(ipso):
            continue
        for o1, o2 in combinations(sorted(filter(is_ch, near[ipso])), 2):
            for m1 in filter(is_ch, carbon(o1)-{ipso}):
                for m2 in filter(is_ch, carbon(o2)-{ipso, m1}):
                    para = (carbon(m1) & carbon(m2))-{o1, o2, ipso}
                    if len(para) == 1 and len(near[next(iter(para))]) == 3:
                        # from the para atom the same ring gives the same swap
                        swaps[frozenset((frozenset((o1, o2)), frozenset((m1, m2))))] = (
                            (o1, o2), (m1, m2), (hydrogen(o1)[0], hydrogen(o2)[0]), (hydrogen(m1)[0], hydrogen(m2)[0]))
    orders = []
    for count in range(1, len(swaps)+1):
        for rings in combinations(swaps.values(), count):
            order = np.arange(len(elements))
            for i, j in (pair for ring in rings for pair in ring):
                order[[i, j]] = j, i
            orders.append(order)
    return tuple(orders)


def measure(x, shape, split, heavy, mirror=True):
    """(site distance, B RMSD) against the closest view of the shape (angstrom)."""
    return min(((float(np.linalg.norm(x[nuc]-x[elec])), b_rmsd(x, ref, split, heavy, mirror))
                for ref, nuc, elec in shape.views()), key=lambda row: row[1])


def heavy_atoms(elements):
    return np.array([i for i, e in enumerate(elements) if e != "H"])


def contact_distance(x, split, heavy):
    a, b = x[heavy[heavy < split]], x[heavy[heavy >= split]]
    return float(np.linalg.norm(a[:, None]-b[None], axis=2).min())


def classify(x, shapes, split, heavy, mirror=True, contact=CONTACT_A, site=SITE_A, rmsd=RMSD_A):
    """'apart', a shape name, or 'other' for a contact that matches no reference."""
    if contact_distance(x, split, heavy) > contact:
        return "apart"
    best, label = rmsd, "other"
    for shape in shapes:
        for ref, nuc, elec in shape.views():
            if np.linalg.norm(x[nuc]-x[elec]) <= site:
                value = b_rmsd(x, ref, split, heavy, mirror)
                if value <= best:
                    best, label = value, shape.name
    return label


def has_stereocentre(elements, edges):
    """True if the bond graph (1-based pairs) has a C or N with four, or an S with three, different groups."""
    from rdkit import Chem
    mol = Chem.RWMol()
    for element in elements:
        atom = Chem.Atom(element)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j in edges:
        mol.AddBond(i-1, j-1, Chem.BondType.SINGLE)
    mol = mol.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))
    for atom in mol.GetAtoms():
        groups = {rank[n.GetIdx()] for n in atom.GetNeighbors()}
        need = {"C": 4, "N": 4, "S": 3}.get(atom.GetSymbol())
        if need == atom.GetDegree() == len(groups):
            return True
    return False


def is_run(system):
    """True for the folder of a Baboon run. A folder with 01_shapes is always read as such."""
    system = Path(system)
    return not (system/"01_shapes").is_dir() and any((system/name).is_dir() for name in ("details/reactant", "reactant"))


def shapes_advice(error, mode="Free"):
    """What Shapes can name."""
    return advise(error, f"Mode {mode} compares the runs with the Baboon poses of this pair. Shapes names the folder that holds them.",
                  ["Give the folder of ONE finished Baboon run of this pair (with ENDPOINTS), for example Baboon_runs/<run>.",
                   "Or a data/<pair> folder with 01_shapes: baboon/RS_*.xyz or user/<name>/A+B.xyz."],
                  f'%Caesar\n    Mode {mode}\n    Shapes "Baboon_runs/<run>"    # or "../data/<pair>"\nend')


def read_run(run, mode="Free"):
    """All poses of one Baboon run, after load_run checked the whole run. Nothing is written there."""
    try:
        return load_run(run)
    except ValueError as error:
        raise shapes_advice(error, mode)


def outside_run(run, target):
    """Results never go into the Baboon run."""
    if Path(target).resolve().is_relative_to(Path(run).resolve()):
        raise advise(ValueError(f"The results would be written inside the Baboon run {run}"), "A finished Baboon run is only read.",
                     ["Put the Caesar input into a folder outside the Baboon run (or choose another --out)."])


def folder_poses(folder, elements, split):
    """(name, where, coordinates, atom of B, atom of A) of every file in 01_shapes."""
    paths = sorted(folder.glob("baboon/RS_*.xyz")) + sorted(folder.glob("user/*/A+B.xyz"))
    if not paths:
        raise shapes_advice(ValueError(f"No A·B poses under {folder}"))
    for path in paths:
        symbols, x, comment = read_xyz(path)
        if symbols != list(elements):
            raise ValueError(f"{path}: atoms differ from the simulated solute (A first, then B)")
        match = re.search(r"B:(\d+)\s*->\s*A:(\d+)", comment)
        if not match:
            raise ValueError(f"{path}: second line needs the contact, for example B:2 -> A:1")
        nuc, elec = split+int(match[1])-1, int(match[2])-1
        if not (split <= nuc < len(symbols) and 0 <= elec < split):
            raise ValueError(f"{path}: contact atom numbers are outside A or B")
        yield path.parent.name if path.parent.parent.name == "user" else path.stem, path, x, nuc, elec


def run_poses(run, elements, split):
    """The same for a Baboon run. The contact comes from its tables and may start at A or at B; the name keeps that direction."""
    data = read_run(run)
    if [a.element for a in data.atoms] != list(elements) or sum(a.source_id.startswith("A:") for a in data.atoms) != split:
        raise ValueError(f"{run}: atoms differ from the simulated solute (A first, then B)")
    for pose in sorted(data.poses, key=lambda p: p.name+".xyz"):       # the order of the files in 01_shapes
        pair = pose.nuc-1, pose.elec-1
        yield pose.name, f"{run}: {pose.name}", np.array(pose.xyz_A), max(pair), min(pair)      # all atoms of B follow those of A


def load_shapes(system, elements, split, mirror=True, same=SAME_A):
    """The poses of one molecule pair, repeats merged. system: a folder with 01_shapes, or one Baboon run."""
    heavy = heavy_atoms(elements)
    shapes = []
    for name, path, x, nuc, elec in (run_poses(system, elements, split) if is_run(system) else
                                     folder_poses(Path(system)/"01_shapes", elements, split)):
        a = x[heavy[heavy < split]]
        spread = np.linalg.svd(a-a.mean(axis=0), compute_uv=False) if len(a) else []
        if len(spread) < 2 or spread[1] < LINE_A:
            error = ValueError(f"{path}: the heavy atoms of A lie on one line, so shapes cannot be named")
            error.cause = "The fit on A leaves the turn about that line open (one or two heavy atoms, or a linear A)."
            error.suggestions = ["Free motion needs an A with three heavy atoms that are not in a line; "
                                 "if B has them, make it A (new poses and a new box)."]
            error.example = "A + B.xyz: first block = the molecule with the bent or branched heavy-atom frame"
            raise error
        for shape in shapes:
            if any((n, e) == (nuc, elec) and b_rmsd(x, ref, split, heavy, mirror) <= same for ref, n, e in shape.views()):
                shape.members += (name,)
                break
        else:
            shapes.append(Shape(name, x, nuc, elec, (name,), phenyl_turns(elements, x, split)))
    return shapes
