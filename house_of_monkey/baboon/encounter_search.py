"""Reactant pose sampling, torsional search and intermolecular scoring."""

from copy import copy
from multiprocessing import Pool

from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import numpy as np

from .molecules import (
    CONTACT_PAD,
    HB_ANG,
    HB_R,
    KCAL2KJ,
    NAC_ANG,
    NAC_R,
    POLAR,
    UFF,
    attack_axis,
    attack_cosine,
    donors_acceptors,
    lab,
    neighbours,
    six_rings,
    vdw,
)


R = Rotation


class Torsions:
    """Conservative single-bond guesses from explicit-H XYZ connectivity.

    Rotate the smaller side of a bridge. Periodic restraints refer to the
    input geometry. They are screening heuristics, not fitted torsion energies.
    """

    def __init__(self, el, xyz, nb, rigid=False):
        self.rotors = []
        pairs = set()
        if rigid:
            return

        def side(i, j):
            seen, todo = {j}, [j]
            while todo:
                a = todo.pop()
                for b in nb[a]:
                    if a == j and b == i:
                        continue
                    if b not in seen:
                        seen.add(b)
                        todo.append(b)
            return seen

        for i in nb:
            for j in nb[i]:
                if j <= i or min(len(nb[i]), len(nb[j])) < 2:
                    continue
                # Exclude short multiple bonds, amides and ring bonds.
                c, t = (i, j) if el[i] == 'C' else (j, i)
                if el[c] != 'C' or len(nb[c]) not in (3, 4):
                    continue
                if len(nb[t]) not in {'C': (3, 4), 'N': (3,), 'O': (2,), 'S': (2,)}.get(el[t], ()):
                    continue
                if (
                    np.linalg.norm(xyz[c] - xyz[t])
                    < {'C': 1.42, 'N': 1.32, 'O': 1.30, 'S': 1.69}[el[t]]
                ):
                    continue
                if el[t] == 'N' and any(el[k] in ('O', 'S') and len(nb[k]) == 1 for k in nb[c]):
                    continue
                moving = side(i, j)
                if i in moving:
                    continue
                fixed = side(j, i)
                a, b = i, j
                if len(fixed) < len(moving):
                    a, b, fixed, moving = j, i, moving, fixed
                # Conjugated aryl/alkenyl substituents prefer either face.
                conjugated = len(nb[c]) == 3 and (el[t] != 'C' or len(nb[t]) == 3)
                period, barrier = (2, 15.0) if conjugated else (3, 10.0)
                self.rotors.append((a, b, sorted(moving - {b}), period, barrier))
                for u in fixed - {a}:
                    for v in moving - {b}:
                        pairs.add(tuple(sorted((u, v))))
        if pairs:
            self.u, self.v = np.array(sorted(pairs)).T
            self.limit = np.array([0.80 * (vdw(el[u]) + vdw(el[v])) for u, v in sorted(pairs)])

    def apply(self, xyz, angles):
        if not self.rotors:
            return xyz, 0.0
        x = xyz.copy()
        cost = 0.0
        for (a, b, idx, period, barrier), angle in zip(self.rotors, angles):
            axis = x[b] - x[a]
            rot = R.from_rotvec(axis * (angle / np.linalg.norm(axis)))
            x[idx] = x[b] + rot.apply(x[idx] - x[b])
            cost += 0.5 * barrier * (1 - np.cos(period * angle))
        # Only pairs whose separation can change, excluding 1-2 and 1-3.
        dist = np.linalg.norm(x[self.u] - x[self.v], axis=1)
        cost += 250.0 * np.sum(np.maximum(self.limit - dist, 0.0) ** 2)
        return x, float(cost)


def hb_term(H, D, Acc, eps):
    if len(H) == 0 or len(Acc) == 0:
        return 0.0
    v1 = D - H
    v2 = Acc[None, :, :] - H[:, None, :]
    r = np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1[:, None, :] * v2, axis=-1) / (np.linalg.norm(v1, axis=-1)[:, None] * r)
    return float(-eps * np.sum(((1.0 - cos) / 2.0) ** 2 * np.exp(-(((r - 1.9) / 0.5) ** 2))))


class Scorer:
    def __init__(
        self,
        elA,
        xyzA,
        qA,
        elB,
        xyzB,
        qB,
        nuc,
        elec,
        hb_eps,
        nac_eps,
        hb_frac,
        nac_frac,
        rigid=False,
    ):
        self.A = xyzA
        self.Bc = xyzB - xyzB.mean(0)
        self.elA, self.elB = elA, elB
        P = lambda el, k: np.array([UFF.get(e, (3.8, 0.1))[k] for e in el])
        self.X = np.sqrt(np.outer(P(elA, 0), P(elB, 0)))
        self.D = np.sqrt(np.outer(P(elA, 1), P(elB, 1))) * KCAL2KJ
        self.QQ = 332.06 * KCAL2KJ * np.outer(qA, qB)
        self.vdw = np.add.outer([vdw(e) for e in elA], [vdw(e) for e in elB])
        self.nbA, self.nbB = neighbours(elA, xyzA), neighbours(elB, xyzB)
        self.ta = Torsions(elA, self.A, self.nbA, rigid)
        self.tb = Torsions(elB, self.Bc, self.nbB, rigid)
        self.donA, self.accA = donors_acceptors(elA, self.nbA)
        self.donB, self.accB = donors_acceptors(elB, self.nbB)
        self.hb_eps, self.nac_eps, self.hb_frac, self.nac_frac = hb_eps, nac_eps, hb_frac, nac_frac
        self.pairs = [('B', h, d, a) for h, d in self.donB for a in self.accA] + [
            ('A', h, d, a) for h, d in self.donA for a in self.accB
        ]
        self.nuc, self.elec = nuc, elec

    def pose(self, p):
        return R.from_rotvec(p[3:6]).apply(self.Bc) + p[:3]

    def geometry(self, p):
        split = 6 + len(self.ta.rotors)
        pa, ea = self.ta.apply(self.A, p[6:split])
        b, eb = self.tb.apply(self.Bc, p[split:])
        return pa, R.from_rotvec(p[3:6]).apply(b) + p[:3], ea + eb

    def e_plain(self, pa, pb):
        r = np.maximum(np.linalg.norm(pa[:, None] - pb[None], axis=-1), 0.8)
        s6 = (self.X / r) ** 6
        return float(np.sum(self.D * (s6 * s6 - 2 * s6)) + np.sum(self.QQ / r))

    def nac_geom(self, pa, pb):
        if self.nuc[0] == 'B':
            nu, E = pb[self.nuc[1]], pa[self.elec[1]]
            elements, coords, neighbors = self.elA, pa, self.nbA[self.elec[1]]
        else:
            nu, E = pa[self.nuc[1]], pb[self.elec[1]]
            elements, coords, neighbors = self.elB, pb, self.nbB[self.elec[1]]
        v = nu - E
        d = np.linalg.norm(v)
        n, _ = attack_axis(elements, coords, self.elec[1], neighbors)
        c = attack_cosine(elements, coords, self.elec[1], neighbors, v)
        return d, max(c, 0.0), nu, E, n

    def energy(self, p):
        pa, pb, cost = self.geometry(p)
        return self.score_geometry(pa, pb) + cost

    def score_geometry(self, pa, pb):
        """Common intermolecular score for existing and newly generated poses."""
        e = self.e_plain(pa, pb)
        if self.hb_eps:
            if self.donB:
                e += hb_term(
                    pb[[h for h, d in self.donB]],
                    pb[[d for h, d in self.donB]],
                    pa[self.accA],
                    self.hb_eps,
                )
            if self.donA:
                e += hb_term(
                    pa[[h for h, d in self.donA]],
                    pa[[d for h, d in self.donA]],
                    pb[self.accB],
                    self.hb_eps,
                )
        if self.nac_eps:
            d, c, *_ = self.nac_geom(pa, pb)
            e -= self.nac_eps * np.exp(-(((d - 3.2) / 0.5) ** 2)) * c * c
        return float(e)

    def min_gap(self, p):
        pb = self.pose(p)
        return float(np.min(np.linalg.norm(self.A[:, None] - pb[None], axis=-1) - 0.85 * self.vdw))


_S = None


def _init(S):
    global _S
    _S = S


def _random_start(S, rng):
    rv = R.random(random_state=rng).as_rotvec()
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    cA = S.A.mean(0)
    s = 30.0
    p = np.concatenate([cA + s * u, rv])
    while s > 0 and S.min_gap(p) > 0.0:
        s -= 0.3
        p[:3] = cA + s * u
    p[:3] = cA + (s + 0.3) * u
    return p


def _hb_start(S, rng, min_gap=-0.6):
    mol, h, d, a = S.pairs[rng.integers(len(S.pairs))]
    twist = rng.uniform(0, 2 * np.pi)
    if mol == 'B':
        nbs = S.nbA[a]
        away = S.A[a] - (S.A[nbs].mean(0) if nbs else S.A.mean(0))
        away /= np.linalg.norm(away)
        u = away + 0.6 * rng.normal(size=3)
        u /= np.linalg.norm(u)
        w = -u
        vb = S.Bc[h] - S.Bc[d]
        vb /= np.linalg.norm(vb)
        rot = R.from_rotvec(w * twist) * R.align_vectors([w], [vb])[0]
        t = S.A[a] + 1.9 * u - rot.apply(S.Bc[h])
    else:
        w = S.A[h] - S.A[d]
        w /= np.linalg.norm(w)
        u = w + 0.3 * rng.normal(size=3)
        u /= np.linalg.norm(u)
        nbs = S.nbB[a]
        va = S.Bc[a] - (S.Bc[nbs].mean(0) if nbs else 0.0)
        va /= np.linalg.norm(va)
        rot = R.from_rotvec(-u * twist) * R.align_vectors([-u], [va])[0]
        t = S.A[h] + 1.9 * u - rot.apply(S.Bc[a])
    p = np.concatenate([t, rot.as_rotvec()])
    for _ in range(60):
        if S.min_gap(p) > min_gap:
            break
        p[:3] += 0.1 * u
    return p


def _nac_start(S, rng):
    """place the nucleophile ~3.2 A from the electrophile along the plane normal (either face)"""
    sgn = rng.choice([-1.0, 1.0])
    best = None
    for _ in range(40):
        if S.nuc[0] == 'B':
            nE, either = attack_axis(S.elA, S.A, S.elec[1], S.nbA[S.elec[1]], rng=rng)
            u = (sgn if either else 1.0) * nE + 0.25 * rng.normal(size=3)
            u /= np.linalg.norm(u)
            rot = R.random(random_state=rng)
            t = S.A[S.elec[1]] + 3.2 * u - rot.apply(S.Bc[S.nuc[1]])
        else:
            nB, either = attack_axis(S.elB, S.Bc, S.elec[1], S.nbB[S.elec[1]], rng=rng)
            w = rng.normal(size=3)
            w /= np.linalg.norm(w)  # E -> Nu direction (lab frame)
            rot = (
                R.from_rotvec(w * rng.uniform(0, 2 * np.pi))
                * R.align_vectors([(sgn if either else 1.0) * w], [nB])[0]
            )
            t = (S.A[S.nuc[1]] - 3.2 * w) - rot.apply(S.Bc[S.elec[1]])
        p = np.concatenate([t, rot.as_rotvec()])
        g = S.min_gap(p)
        if best is None or g > best[0]:
            best = (g, p)
        if g > -0.3:
            break
    return best[1]


def _start_geometry(rng):
    S = copy(_S)
    rotors = S.ta.rotors + S.tb.rotors
    angles = np.zeros(len(rotors))
    if rotors and rng.random() < 0.75:
        angles = rng.uniform(-np.pi, np.pi, len(rotors))
        split = len(S.ta.rotors)
        S.A, _ = S.ta.apply(_S.A, angles[:split])
        S.Bc, _ = S.tb.apply(_S.Bc, angles[split:])
    return S, angles


def _minimize_start(p, angles):
    return minimize(
        _S.energy, np.r_[p, angles], method='L-BFGS-B', options={'maxiter': 500, 'eps': 1e-4}
    )


def _one_start(seed):
    rng = np.random.default_rng(seed)
    try:
        r = rng.random()
        S, angles = _start_geometry(rng)
        if r < S.nac_frac:
            p = _nac_start(S, rng)
        elif r < S.nac_frac + S.hb_frac and S.pairs:
            p = _hb_start(S, rng)
        else:
            p = _random_start(S, rng)
        if not np.isfinite(p).all() or not np.isfinite(angles).all():
            return None
        res = _minimize_start(p, angles)
        if np.isfinite(res.fun) and np.isfinite(res.x).all():
            return res.fun, res.x
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        return None
    return None


def pair_fingerprint(xa, xb):
    return np.sort(np.linalg.norm(xa[:, None] - xb[None], axis=-1).ravel())


def is_dup(fp, fps, thr):
    return any(np.sqrt(np.mean((fp - f) ** 2)) < thr for f in fps)


def run_stage1(S, nstart, ncpu, seed, ecut, thr=0.2):
    with Pool(min(ncpu,nstart), initializer=_init, initargs=(S,)) as pool:
        out = pool.map(_one_start, range(seed, seed + nstart))
    finite = [item for item in out if item is not None
              and np.isfinite(item[0]) and np.isfinite(item[1]).all()]
    if len(finite) != len(out):
        print(f'Discarded {len(out)-len(finite)} failed or nonfinite starts', flush=True)
    if not finite:
        return []
    finite.sort(key=lambda t: t[0])
    emin = finite[0][0]
    kept, fps = [], []
    for e, p in finite:
        if ecut is not None and e > emin + ecut:
            break
        try:
            pa, pb, cost = S.geometry(p)
            if not (np.isfinite(pa).all() and np.isfinite(pb).all() and np.isfinite(cost)):
                continue
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
            continue
        if thr > 0:
            fp = pair_fingerprint(pa, pb)
            if is_dup(fp, fps, thr):
                continue
            fps.append(fp)
        kept.append((e, pa, pb, cost))
    return kept


def _angle(v1, v2):
    return np.degrees(
        np.arccos(np.clip(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1))
    )


def lj_attraction(elA, xA, elB, xB):
    """UFF van-der-Waals attraction (dispersion estimate), kJ/mol"""
    P = lambda el, k: np.array([UFF.get(e, (3.8, 0.1))[k] for e in el])
    X = np.sqrt(np.outer(P(elA, 0), P(elB, 0)))
    D = np.sqrt(np.outer(P(elA, 1), P(elB, 1))) * KCAL2KJ
    r = np.linalg.norm(xA[:, None] - xB[None], axis=-1)
    m = r < 10.0
    return float(-np.sum(2 * D[m] * (X[m] / r[m]) ** 6))


def analyse(elA, xA, elB, xB, nuc, elec, nac_only=False):
    nbA, nbB = neighbours(elA, xA), neighbours(elB, xB)
    el = {'A': elA, 'B': elB}
    xy = {'A': xA, 'B': xB}
    nbs = {'A': nbA, 'B': nbB}
    info = dict(hb=[], hb_atoms=set(), xb=[], pi=None, nac=None, contacts=[], disp=0.0)

    # Active site: Nu...E near-attack geometry.
    (mN, iN), (mE, iE) = nuc, elec
    nuP, EP = xy[mN][iN], xy[mE][iE]
    v = nuP - EP
    d = np.linalg.norm(v)
    cosine = attack_cosine(el[mE], xy[mE], iE, nbs[mE][iE], v)
    theta = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    info['nac'] = dict(d=float(d), theta=theta, ok=(d > 1.e-10 and d <= NAC_R and theta <= NAC_ANG))
    if nac_only:
        return info

    def hbonds(tD, tA):
        elD, xD, nbD, elAc, xAc = el[tD], xy[tD], nbs[tD], el[tA], xy[tA]
        for h, e in enumerate(elD):
            if e != 'H':
                continue
            dd = [k for k in nbD[h] if elD[k] in POLAR]
            if not dd:
                continue
            d = dd[0]
            for a, ea in enumerate(elAc):
                if ea not in POLAR:
                    continue
                r = np.linalg.norm(xD[h] - xAc[a])
                if r <= HB_R:
                    ang = _angle(xD[d] - xD[h], xAc[a] - xD[h])
                    if ang >= HB_ANG:
                        info['hb'].append(
                            f"{tD}:{lab(elD,d)}-H{h+1}...{lab(elAc,a)}:{tA}  H...A {r:.2f} A, D-H...A {ang:.0f} deg"
                        )
                        info['hb_atoms'] |= {(tD, h), (tD, d), (tA, a)}

    hbonds('A', 'B')
    hbonds('B', 'A')

    for tX, tY in (('A', 'B'), ('B', 'A')):
        for i, e in enumerate(el[tX]):
            if e in ('Cl', 'Br', 'I') and nbs[tX][i]:
                for j, ey in enumerate(el[tY]):
                    if ey in POLAR + ('S',):
                        r = np.linalg.norm(xy[tX][i] - xy[tY][j])
                        if r < vdw(e) + vdw(ey) + 0.1:
                            ang = _angle(xy[tX][nbs[tX][i][0]] - xy[tX][i], xy[tY][j] - xy[tX][i])
                            info['xb'].append(
                                f"{tX}:{lab(el[tX],i)}...{lab(el[tY],j)}:{tY} {r:.2f} A, C-X...Y {ang:.0f} deg"
                            )

    # dispersion contacts (heavy atoms) + vdW attraction
    for i, ei in enumerate(elA):
        if ei == 'H':
            continue
        for j, ej in enumerate(elB):
            if ej == 'H':
                continue
            r = np.linalg.norm(xA[i] - xB[j])
            if r <= vdw(ei) + vdw(ej) + CONTACT_PAD:
                info['contacts'].append((i, j, r))
    info['disp'] = lj_attraction(elA, xA, elB, xB)

    best = None
    for ra in six_rings(nbA):
        ca = xA[ra].mean(0)
        na = np.linalg.svd(xA[ra] - ca)[2][2]
        for rb in six_rings(nbB):
            cb = xB[rb].mean(0)
            nb_ = np.linalg.svd(xB[rb] - cb)[2][2]
            dd = np.linalg.norm(ca - cb)
            ang = np.degrees(np.arccos(min(1.0, abs(np.dot(na, nb_)))))
            if best is None or dd < best[0]:
                best = (dd, ang)
    if best and best[0] < 5.0:
        info['pi'] = best

    # binding-site atoms = H-bond atoms + atoms in dispersion contact, minus the Nu/E pair itself
    bs = set(info['hb_atoms'])
    for i, j, r in info['contacts']:
        bs |= {('A', i), ('B', j)}
    bs -= {nuc, elec}
    info['bind_A'] = sorted(i for m, i in bs if m == 'A')
    info['bind_B'] = sorted(i for m, i in bs if m == 'B')
    return info


def order(results, mode):
    if mode == 'hb-nac':
        key = lambda r: (len(r['info']['hb']) == 0, not r['info']['nac']['ok'], r['E'])
    elif mode == 'nac-hb':
        key = lambda r: (not r['info']['nac']['ok'], len(r['info']['hb']) == 0, r['E'])
    else:
        key = lambda r: r['E']
    return sorted(results, key=key)
