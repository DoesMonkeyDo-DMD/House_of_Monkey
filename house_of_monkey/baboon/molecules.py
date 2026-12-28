"""Shared atomic data, molecular graphs, geometry and site descriptors."""

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from scipy.spatial.transform import Rotation
import numpy as np

from house_of_monkey.common.bonds import nitro_bonds
from house_of_monkey.common.messages import advise


HARTREE2KJ = 2625.499638
KCAL2KJ = 4.184
BOHR = 0.529177210903
KJ = HARTREE2KJ
HB_R, HB_ANG = 2.5, 120.0  # H-bond criteria (labelling + ranking)
DEFAULT_MAX_FRAGMENT_GAP = 8.0  # angstrom, finite endpoint-complex criterion
NAC_R, NAC_ANG = 3.5, 40.0  # near-attack criteria: d(Nu...E) / off-normal angle
CONTACT_PAD = 0.5  # dispersion contact: r <= vdW sum + pad (heavy atoms)
POLAR = ('N', 'O')

COV = {
    'H': 0.31,
    'C': 0.76,
    'N': 0.71,
    'O': 0.66,
    'F': 0.57,
    'P': 1.07,
    'S': 1.05,
    'Cl': 1.02,
    'Br': 1.20,
    'I': 1.39,
    'B': 0.84,
    'Si': 1.11,
}
VDW = {
    'H': 1.20,
    'C': 1.70,
    'N': 1.55,
    'O': 1.52,
    'F': 1.47,
    'P': 1.80,
    'S': 1.80,
    'Cl': 1.75,
    'Br': 1.85,
    'I': 1.98,
    'B': 1.92,
    'Si': 2.10,
}
UFF = {
    'H': (2.886, 0.044),
    'C': (3.851, 0.105),
    'N': (3.660, 0.069),
    'O': (3.500, 0.060),
    'F': (3.364, 0.050),
    'P': (4.147, 0.305),
    'S': (4.035, 0.274),
    'Cl': (3.947, 0.227),
    'Br': (4.189, 0.251),
    'I': (4.009, 0.339),
    'B': (4.083, 0.180),
    'Si': (4.295, 0.402),
}
QEQ = {
    'H': (4.528, 13.890),
    'C': (5.343, 10.126),
    'N': (6.899, 11.760),
    'O': (8.741, 13.364),
    'F': (10.874, 14.948),
    'S': (6.928, 8.972),
    'Cl': (8.564, 9.892),
    'Br': (7.790, 8.739),
    'I': (6.822, 7.524),
    'P': (5.463, 8.000),
}
HAL_HUCKEL = {'F': (3.0, 0.7), 'Cl': (2.0, 0.4), 'Br': (1.5, 0.3), 'I': (1.2, 0.3)}  # (h, k) rough
SIGMA_CX = {'Cl': 0.25, 'Br': 0.30, 'I': 0.35}  # nominal f+ of an sp3 C-X carbon (heuristic)
LONE_PAIR_E = {'N': -0.7, 'S': -0.8, 'P': -0.8, 'O': -1.1}  # stand-in n-orbital energies (|beta|)


def cov(e):
    return COV.get(e, 1.2)


def vdw(e):
    return VDW.get(e, 1.9)


def lab(el, i):
    return f"{el[i]}{i+1}"


def read_xyz(path):
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        lines = f.read().splitlines()
    try:
        n = int(lines[0].split()[0])
        if n < 1 or len(lines) < n + 2:
            raise ValueError
        rows = [line.split() for line in lines[2 : 2 + n]]
        el = [row[0].capitalize() for row in rows]
        xyz = np.array([[float(v) for v in row[1:4]] for row in rows])
        if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
            raise ValueError
    except (ValueError, IndexError) as exc:
        raise ValueError(f'Invalid XYZ count or coordinates in {path}') from exc
    return el, xyz


def neighbours(el, xyz, tol=1.25):
    n = len(el)
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    nb = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] < tol * (cov(el[i]) + cov(el[j])):
                nb[i].append(j)
                nb[j].append(i)
    return nb


def six_rings(nb):
    found = set()

    def dfs(path):
        if len(path) == 6:
            if path[0] in nb[path[-1]]:
                found.add(tuple(sorted(path)))
            return
        for k in nb[path[-1]]:
            if k not in path and k > path[0]:
                dfs(path + [k])

    for s in nb:
        dfs([s])
    return [list(r) for r in found]


def donors_acceptors(el, nb):
    don = [(h, k) for h, e in enumerate(el) if e == 'H' for k in nb[h] if el[k] in POLAR]
    acc = [i for i, e in enumerate(el) if e in POLAR]
    return don, acc


def local_normal(xyz, i, nbrs):
    """unit normal of the local plane at atom i (from two of its bonds)"""
    vs = [xyz[k] - xyz[i] for k in nbrs]
    if len(vs) >= 2:
        n = np.cross(vs[0], vs[1])
        if np.linalg.norm(n) < 1e-6:
            n = (
                np.cross(vs[0], [0, 0, 1.0])
                if abs(vs[0][2]) < 0.9 * np.linalg.norm(vs[0])
                else np.cross(vs[0], [1.0, 0, 0])
            )
    elif len(vs) == 1:
        n = vs[0]
    else:
        n = np.array([0, 0, 1.0])
    return n / np.linalg.norm(n)


def linear_center_axis(xyz, i, nbrs):
    """Return the bond axis when two neighbors are nearly antiparallel."""
    if len(nbrs) != 2:
        return None
    vectors = xyz[nbrs] - xyz[i]
    lengths = np.linalg.norm(vectors, axis=1)
    if np.min(lengths) <= 1.e-10:
        return None
    first, second = vectors / lengths[:, None]
    return first if np.dot(first, second) < -0.94 else None


def attack_axis(el, xyz, i, nbrs, rng=None):
    """Preferred attack direction for sampling, with two-face symmetry if applicable."""
    if el[i] == 'S' and len(nbrs) == 2:
        disulfide = [k for k in nbrs if el[k] == 'S']
        if disulfide:
            v = xyz[i] - xyz[disulfide[0]]
            return v / np.linalg.norm(v), False
    rank = ('I', 'Br', 'Cl', 'F', 'O')
    lg = [k for k in nbrs if el[k] in rank]
    if len(nbrs) == 4 and lg:  # sp3 centre (SN2): backside only, anti to the leaving group
        v = xyz[i] - xyz[min(lg, key=lambda k: rank.index(el[k]))]
        return v / np.linalg.norm(v), False
    line = linear_center_axis(xyz, i, nbrs) if el[i] == 'C' else None
    if line is not None and rng is not None:
        # Sample all azimuths in the plane perpendicular to the bond axis.
        direction = rng.normal(size=3)
        direction -= np.dot(direction, line) * line
        length = np.linalg.norm(direction)
        if length > 1.e-10:
            return direction / length, True
    return local_normal(xyz, i, nbrs), True


def attack_cosine(el, xyz, i, nbrs, direction):
    """Cosine of the deviation from the appropriate attack direction or plane."""
    length = np.linalg.norm(direction)
    if length <= 1.e-10:
        return -1.0
    vector = direction / length
    line = linear_center_axis(xyz, i, nbrs) if el[i] == 'C' else None
    if line is not None:
        axial = np.clip(np.dot(vector, line), -1., 1.)
        return float(np.sqrt(max(0.0, 1.0 - axial**2)))
    axis, either_face = attack_axis(el, xyz, i, nbrs)
    cosine = float(np.clip(np.dot(vector, axis), -1., 1.))
    return abs(cosine) if either_face else cosine


def qeq_charges(el, xyz, total=0.0):
    n = len(el)
    chi = np.array([QEQ.get(e, (5.0, 10.0))[0] for e in el])
    J = np.array([QEQ.get(e, (5.0, 10.0))[1] for e in el])
    r = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    Jij = 14.4 / np.sqrt(r**2 + (14.4 / np.sqrt(np.outer(J, J))) ** 2)
    np.fill_diagonal(Jij, J)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = Jij
    M[:n, n] = -1
    M[n, :n] = 1
    return 0.7 * np.linalg.solve(M, np.concatenate([-chi, [total]]))[:n]


def huckel(el, xyz, nb):
    """pi-system Hueckel MO: returns f-(HOMO^2), f+(LUMO^2), eps_HOMO, eps_LUMO (units of |beta|)"""
    n = len(el)
    sp2c = {i for i in range(n) if el[i] == 'C' and len(nb[i]) == 3}
    par = {}  # atom -> (h, k, n_electrons)
    for i in range(n):
        e, deg = el[i], len(nb[i])
        conj = any(j in sp2c for j in nb[i])
        if i in sp2c:
            par[i] = (0.0, 1.0, 1)
        elif e == 'N' and conj and deg == 3:
            par[i] = (1.5, 0.8, 2)
        elif e == 'N' and conj and deg == 2:
            par[i] = (0.5, 1.0, 1)
        elif e == 'O' and conj and deg == 1:
            par[i] = (1.0, 1.0, 1)
        elif e == 'O' and conj and deg == 2:
            par[i] = (2.0, 0.8, 2)
        elif e == 'S' and conj and deg == 2:
            par[i] = (0.0, 0.8, 2)
        elif e in HAL_HUCKEL and conj and deg == 1:
            par[i] = (*HAL_HUCKEL[e], 2)
    idx = sorted(par)
    pos = {a: k for k, a in enumerate(idx)}
    m = len(idx)
    M = np.zeros((m, m))
    for a in idx:
        M[pos[a], pos[a]] = par[a][0]
        for b in nb[a]:
            if b in par and b > a:
                k = par[a][1] if el[a] != 'C' else 1.0
                k = k * (par[b][1] if el[b] != 'C' else 1.0)
                M[pos[a], pos[b]] = M[pos[b], pos[a]] = k
    x, V = np.linalg.eigh(M)
    order = np.argsort(-x)  # lowest energy first (E = alpha + x*beta, beta<0)
    nel = sum(par[a][2] for a in idx)
    nocc = nel // 2
    H = order[nocc - 1] if nocc > 0 else None  # None: no occupied pi MO
    L = order[nocc] if nocc < m else None  # None: no empty pi MO
    fm, fp = np.zeros(n), np.zeros(n)
    for a in idx:
        if H is not None:
            fm[a] = V[pos[a], H] ** 2
        if L is not None:
            fp[a] = V[pos[a], L] ** 2
    # non-conjugated lone-pair heteroatoms (sp3 amine N, ether O, ...) get a nominal sigma n-orbital f-
    for i in range(n):
        if i not in par and el[i] in ('N', 'O', 'S', 'P') and len(nb[i]) <= 3:
            fm[i] = 0.5
    for i in range(n):  # sp3 C-halogen: Hueckel has no sigma*
        if el[i] == 'C' and len(nb[i]) == 4:
            fp[i] = max([fp[i]] + [SIGMA_CX.get(el[k], 0.0) for k in nb[i]])
    eH = (
        -x[H]
        if H is not None
        else max([LONE_PAIR_E[e] for e in el if e in LONE_PAIR_E], default=-2.0)
    )
    eL = -x[L] if L is not None else (1.5 if fp.any() else 2.5)
    return fm, fp, eH, eL, sorted(par)


def descriptors(el, xyz, nb, q, xtbres):
    if xtbres and 'fp' in xtbres:
        return dict(
            fm=xtbres['fm'], fp=xtbres['fp'], eH=xtbres['eH'], eL=xtbres['eL'], src='GFN2-xTB Fukui'
        )
    fm, fp, eH, eL, _ = huckel(el, xyz, nb)
    return dict(fm=fm, fp=fp, eH=eH, eL=eL, src='Hueckel pi-MO')


def site_scores(el, nb, q, d, lg_bonus):
    """nucleophile / electrophile scores for every atom (0 where an atom cannot play the role)"""
    n = len(el)
    nuc = np.zeros(n)
    ele = np.zeros(n)
    sp2c = {i for i in range(n) if el[i] == 'C' and len(nb[i]) == 3}
    for i in range(n):
        if el[i] in ('N', 'O', 'S', 'P'):
            nuc[i] = max(d['fm'][i], 0) * (1 + 3 * max(0.0, -q[i]))
        if el[i] in ('C', 'S', 'P'):
            s = max(d['fp'][i], 0) * (1 + 3 * max(0.0, q[i]))
            lg = any(el[k] in HAL_HUCKEL or (el[k] == 'O' and len(nb[k]) == 2) for k in nb[i])
            if i in sp2c and lg:
                s *= 1 + lg_bonus
            ele[i] = s
    return nuc, ele


def parse_site(s):
    if not s:
        return None
    m, i = s.split(':')
    return (m.upper(), int(i) - 1)


def load(path):
    el, xyz = read_xyz(path)
    mol = Chem.MolFromXYZFile(str(path))
    if mol is None or mol.GetNumAtoms() != len(el):
        raise ValueError(f"Invalid XYZ: {path}")
    advice = ("An ion, a radical, a missing H atom or two molecules in one file.",
              [f"Put one neutral molecule with all its H atoms into {Path(path).name}.",
               "Ions and salts are not supported.", "Do not add or remove an H atom only to pass this check."])
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=0)
    except (ValueError, RuntimeError):
        try:
            mol = nitro_bonds(Chem.MolFromXYZFile(str(path)))
        except ValueError as error:
            raise advise(error, *advice)
    odd = sum(a.GetAtomicNum() for a in mol.GetAtoms()) % 2        # a single ion, e.g. chloride, has no radical mark
    if len(Chem.GetMolFrags(mol)) != 1 or odd or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise advise(ValueError("Provide one neutral closed-shell molecule per file with all H atoms."), *advice)
    nb = {a.GetIdx(): [b.GetIdx() for b in a.GetNeighbors()] for a in mol.GetAtoms()}
    q = qeq_charges(el, xyz)
    d = descriptors(el, xyz, nb, q, None)
    return mol, el, site_scores(el, nb, q, d, 0.5)


def edit(m, edits):
    p = Chem.RWMol(m)
    for i, j, order in edits:
        if p.GetBondBetweenAtoms(i, j):
            p.RemoveBond(i, j)
        if order:
            p.AddBond(i, j, {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[order])
    for i in {i for pair in edits for i in pair[:2]}:
        p.GetAtomWithIdx(i).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    p.RemoveAllConformers()
    Chem.SanitizeMol(p)
    Chem.AssignStereochemistry(p, cleanIt=True, force=True)
    if any(a.GetNumImplicitHs() or a.GetNumRadicalElectrons() for a in p.GetAtoms()):
        raise ValueError("Incomplete valence")
    return p.GetMol()


def validate(m, xyz):
    if np.shape(xyz) != (m.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        return False
    probe = Chem.Mol(m)
    for i, pos in enumerate(xyz):
        probe.GetConformer().SetAtomPosition(i, pos)
    rdDetermineBonds.DetermineConnectivity(probe)

    def edges(g):
        return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in g.GetBonds()}

    return edges(probe) == edges(m) and np.isfinite(xyz).all()


def fragment_gap(mol, xyz):
    """Largest link distance in the minimum connecting tree of molecular fragments."""
    from scipy.spatial.distance import cdist
    from scipy.sparse.csgraph import minimum_spanning_tree

    groups = Chem.GetMolFrags(mol)
    if len(groups) < 2:
        return 0.0
    coords = np.asarray(xyz, dtype=float)
    if coords.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(coords).all():
        raise ValueError('Invalid coordinates for endpoint fragment-distance check')
    gaps = np.zeros((len(groups), len(groups)))
    for i, first in enumerate(groups):
        for j in range(i+1, len(groups)):
            distance = float(cdist(coords[list(first)], coords[list(groups[j])]).min())
            gaps[i,j] = gaps[j,i] = max(distance, 1.e-6)
    return float(minimum_spanning_tree(gaps).data.max())


def check_fragment_gap(mol, xyz, maximum, label):
    gap = fragment_gap(mol, xyz)
    if gap > maximum:
        raise ValueError(f'{label} fragment gap {gap:.2f} A exceeds {maximum:.2f} A')
    return gap


def fit(x, ref):
    p = x - x.mean(0)
    rot, _ = Rotation.align_vectors(ref - ref.mean(0), p)
    return rot.apply(p) + ref.mean(0)
