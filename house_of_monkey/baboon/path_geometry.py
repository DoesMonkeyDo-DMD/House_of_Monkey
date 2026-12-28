"""Atom-mapped endpoint alignment, conformer inventories and geometric CI-NEB seeds."""

import csv
import math
import re

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

from .molecules import attack_cosine, cov

def saved_conformers(folder, base, suffix):
    """Read only conformers of this exact structure, ordered by saved energy."""
    pattern = re.compile(re.escape(base) + suffix)
    def rank(name):
        return int(name[len(base)+1:] or 1)
    names = sorted((p.stem for p in folder.glob(base + '*.xyz') if pattern.fullmatch(p.stem)),
                   key=rank)
    table = folder / 'energies.csv'
    if table.is_file():
        with table.open() as f:
            reader = csv.DictReader(f)
            if not {'structure','method','energy_kJ_mol','reference_structure'} <= set(reader.fieldnames or ()):
                raise ValueError('Invalid NAC energy table')
            rows = [r for r in reader if r['reference_structure'] == base]
        if rows or names:
            ranked = [(r['structure'], r['method'], float(r['energy_kJ_mol'])) for r in rows]
            if len(ranked) != len(names) or {r[0] for r in ranked} != set(names):
                raise ValueError('Energy table and saved conformers disagree for ' + base)
            if not all(math.isfinite(r[2]) for r in ranked):
                raise ValueError('Nonfinite conformer energy for ' + base)
            if len({r[1] for r in ranked}) > 1:
                # Site output orders electronic NACs first, then model poses.
                # Compare energies only within a single energy method.
                return sorted(ranked, key=lambda r: rank(r[0]))
            return sorted(ranked, key=lambda r: (r[2], rank(r[0])))
    return [(name, '', '') for name in names]


def align_on_a(rs, pd, elements, n_a, edits):
    """Align on conserved atoms, using A when it supplies a defined reference."""
    changed = {i for a, b, _ in edits for i in (a, b)}
    conserved_a = [i for i in range(n_a) if i not in changed]
    conserved_b = [i for i in range(n_a, len(elements)) if i not in changed]
    groups = [[i for i in conserved_a if elements[i] != 'H'], conserved_a,
              [i for i in conserved_b if elements[i] != 'H'], conserved_b]
    # Fall back to reacting atoms only if neither monomer supplies a conserved reference.
    if not any(groups):
        groups = [list(range(n_a)), list(range(n_a, len(elements)))]
    for indices in groups:
        if len(indices) < 3:
            continue
        x, y = pd[indices], rs[indices]
        p, q = x - x.mean(0), y - y.mean(0)
        if min(np.linalg.matrix_rank(p), np.linalg.matrix_rank(q)) >= 2:
            rot, _ = Rotation.align_vectors(q, p)
            return rot.apply(pd - x.mean(0)) + y.mean(0)
    for indices in groups:
        if len(indices) < 2:
            continue
        x, y = pd[indices], rs[indices]
        i, j = np.unravel_index(np.argmax(np.linalg.norm(x[:,None]-x,axis=-1)),
                                (len(x),len(x)))
        if min(np.linalg.norm(x[j]-x[i]),np.linalg.norm(y[j]-y[i])) > 1.e-8:
            rot, _ = Rotation.align_vectors([y[j]-y[i]], [x[j]-x[i]])
            return rot.apply(pd-x.mean(0)) + y.mean(0)
    index = next(indices[0] for indices in groups if indices)
    return pd-pd[index]+rs[index]


def angle(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / norm, -1., 1.)))) if norm > 1.e-10 else 180.


def initial_path(el, rs, pd, n, profile, seed=None):
    """Build a linear or IDPP geometric band with fixed endpoints."""
    from ase import Atoms
    from ase.mep import NEB
    from ase.mep.neb import idpp_interpolate

    frames = np.linspace(rs, pd, n) if seed is None else np.array(seed, dtype=float, copy=True)
    if frames.shape != (n, len(el), 3) or not np.isfinite(frames).all():
        raise ValueError('Invalid initial band coordinates')
    frames[0], frames[-1] = rs, pd
    if profile == 'legacy':
        return frames
    images = [Atoms(el, positions=x) for x in frames]
    for image in images[1:-1]:
        distances = image.get_all_distances()
        np.fill_diagonal(distances, np.inf)
        if distances.min() < 1.e-8:
            raise ValueError('Overlapping atoms in linear seed for IDPP; check endpoint mapping')
    initializer = NEB(images, climb=False, method='improvedtangent')
    idpp_interpolate(initializer, traj=None, log=None)
    path = np.array([im.positions for im in images])
    if not np.isfinite(path).all():
        raise ValueError('Nonfinite IDPP initial path')
    if not np.allclose(path[0], rs, atol=1.e-8, rtol=0) or not np.allclose(path[-1], pd, atol=1.e-8, rtol=0):
        raise ValueError('IDPP changed a fixed endpoint')
    return path


def geometry_metrics(m, elements, rs, pd, edits, nuc, elec, frames):
    """Evaluate the geometric seed using the mapped endpoint bond identities."""
    ii, jj = np.triu_indices(len(elements), 1)
    radii = np.array([cov(e) for e in elements])
    scale = radii[ii] + radii[jj]
    vectors = frames[:, jj] - frames[:, ii]
    distances = np.linalg.norm(vectors, axis=2)
    start, delta = vectors[:-1], np.diff(vectors, axis=0)
    t = np.clip(-np.sum(start * delta, axis=2) /
                np.maximum(np.sum(delta * delta, axis=2), 1.e-20), 0., 1.)
    segment_ratio = float(np.min(np.linalg.norm(start + t[:, :, None] * delta, axis=2) / scale))
    closest = np.min(distances, axis=0)
    d0, d1 = distances[0], distances[-1]
    change = {tuple(sorted((i, j))): order for i, j, order in edits}
    old = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m.GetBonds()}
    final = (old - {p for p, order in change.items() if not order}) | {
        p for p, order in change.items() if order}
    pairs = list(zip(ii, jj))
    unaffected = np.array([p in old and p in final for p in pairs], dtype=bool)
    nonbonded = np.array([p not in old and p not in final for p in pairs], dtype=bool)
    # For edited bonds, the minimum separation must still be physically sensible.
    clash_ratio = float(np.min(closest / scale))
    nonbonded_ratio = float(np.min((closest / scale)[nonbonded])) if nonbonded.any() else math.inf
    # Compare conserved bonds to their interpolated endpoint lengths.
    target = np.linspace(d0, d1, len(frames))
    strain = float(np.max(np.abs(distances[:, unaffected] / target[:, unaffected] - 1.))) if unaffected.any() else 0.
    backtracking = 0.
    forming, breaking = final-old, old-final
    for k, p in enumerate(pairs):
        if p in forming:
            backtracking += float(np.maximum(np.diff(distances[:, k]), 0.).sum())
        elif p in breaking:
            backtracking += float(np.maximum(-np.diff(distances[:, k]), 0.).sum())
    r0 = rs[nuc] - rs[elec]
    r1 = pd[nuc] - pd[elec]
    direction = angle(-r0, r1 - r0)
    neighbours = [a.GetIdx() for a in m.GetAtomWithIdx(elec).GetNeighbors()]
    cosine = attack_cosine(elements, rs, elec, neighbours, r0)
    attack = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
    rms = float(np.sqrt(np.mean(np.sum((pd - rs)**2, axis=1))))
    metrics = dict(approach_motion_deg=direction, attack_angle_deg=attack, rmsd_A=rms,
                   bond_backtracking_A=backtracking, max_bond_strain=strain,
                   clash_ratio=clash_ratio, segment_clash_ratio=segment_ratio)
    # A conservative geometric heuristic, in dimensionless terms. Energies are
    # ranked separately because encounter scores and xTB energies differ.
    score = (direction / 90. + attack / 90. + rms + backtracking +
             2. * strain + 4. * max(0., .95 - nonbonded_ratio) +
             2. * max(0., .75 - segment_ratio))
    reason = ''
    if not math.isfinite(score):
        raise ValueError('Nonfinite geometry score')
    if clash_ratio < .60 or nonbonded_ratio < .75:
        reason = 'Severe atomic overlap in band images'
    elif segment_ratio < .60:
        reason = 'Severe atomic overlap between consecutive band images'
    elif np.linalg.norm(r1) >= np.linalg.norm(r0):
        reason = 'Reactive nucleophile-electrophile distance does not decrease'
    elif strain > .50:
        reason = 'Excessive deformation of a conserved bond'
    if not reason and not stereo_preserved(m, edits, frames):
        reason = 'Stereochemistry check failed in band images (conserved geometry or SN2 inversion)'
    return metrics, score, reason


def prepare_initial_band(mol, elements, rs, pd, edits, nuc, elec, images, profile):
    """Try fixed-image IDPP first; repair poor geometry using a denser IDPP seed."""
    frames = initial_path(elements,rs,pd,images,profile)
    metrics,score,reason = geometry_metrics(mol,elements,rs,pd,edits,nuc,elec,frames)
    method = 'linear' if profile == 'legacy' else 'IDPP'
    original_reason = reason
    retry_reason = ''
    if profile != 'legacy' and reason.startswith(('Severe atomic overlap', 'Excessive deformation')):
        try:
            dense = initial_path(elements,rs,pd,2*images-1,profile)
            lengths = np.linalg.norm(np.diff(dense,axis=0).reshape(len(dense)-1,-1),axis=1)
            arclength = np.r_[0.,np.cumsum(lengths)]
            unique, indices = np.unique(arclength,return_index=True)
            if len(unique)<2:
                raise ValueError('Dense seed has zero path length')
            from scipy.interpolate import interp1d
            seed = interp1d(unique,dense[indices],axis=0)(np.linspace(0,unique[-1],images))
            candidate = initial_path(elements,rs,pd,images,profile,seed=seed)
            m2,s2,r2 = geometry_metrics(mol,elements,rs,pd,edits,nuc,elec,candidate)
            if not r2:
                return candidate,m2,s2,r2,'dense IDPP refinement',original_reason,''
            retry_reason = r2
            m3,s3,r3 = geometry_metrics(mol,elements,rs,pd,edits,nuc,elec,seed)
            if not r3:
                return seed,m3,s3,r3,'dense IDPP resampling',original_reason,retry_reason
            retry_reason += '; resampled seed: '+r3
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            retry_reason = str(exc)
    return frames,metrics,score,reason,method,original_reason,retry_reason


def fragment_rotation_seed(mol, elements, rs, pd, edits, nuc, images, opposite=False):
    """Interpolate rotating conserved fragments and freely moving transferred atoms."""
    graph = Chem.RWMol(mol)
    for i,j,order in edits:
        if not order and graph.GetBondBetweenAtoms(i,j):
            graph.RemoveBond(i,j)
    seed = np.linspace(rs,pd,images)
    changed_direction = False
    for group in Chem.GetMolFrags(graph):
        if len(group)<3:
            continue
        ids = list(group)
        heavy = [i for i in ids if elements[i]!='H']
        fit = heavy if len(heavy)>=3 else ids
        start, end = rs[fit].mean(0), pd[fit].mean(0)
        a,b = rs[fit]-start, pd[fit]-end
        if min(np.linalg.matrix_rank(a),np.linalg.matrix_rank(b))<2:
            continue
        rotation,_ = Rotation.align_vectors(b,a)
        rv = rotation.as_rotvec()
        # A large reactant reorientation can approach from either side.
        if opposite and nuc in ids and np.linalg.norm(rv)>=np.pi/4:
            rv *= 1-2*np.pi/np.linalg.norm(rv)
            changed_direction = True
        u,v = rs[ids]-start, rotation.inv().apply(pd[ids]-end)
        for k,t in enumerate(np.linspace(0.,1.,images)):
            seed[k,ids] = Rotation.from_rotvec(t*rv).apply((1-t)*u+t*v)+(1-t)*start+t*end
    seed[0],seed[-1] = rs,pd
    return seed if not opposite or changed_direction else None


def prepare_adaptive_band(mol, elements, rs, pd, edits, nuc, elec, images, profile, max_images):
    """Select the smallest tested image count that passes all geometry checks."""
    counts = [images]
    if profile != 'legacy':
        while counts[-1] < max_images:
            counts.append(min(max_images, counts[-1]+max(2, 2*round(counts[-1]/4))))
    attempts = []
    original = ''
    result = None
    retryable = ('Severe atomic overlap','Excessive deformation','Stereochemistry check failed')
    for count in counts:
        try:
            result = prepare_initial_band(mol,elements,rs,pd,edits,nuc,elec,count,profile)
        except ValueError as exc:
            if 'Overlapping atoms in linear seed' not in str(exc):
                raise
            attempts.append(f'{count} IDPP: {exc}')
            original = original or str(exc)
        else:
            frames,metrics,score,reason,method,first,retry = result
            original = original or first
            details = reason or 'passed'
            if retry:
                details += '; '+retry
            attempts.append(f'{count} {method}: {details}')
            if not reason or not reason.startswith(retryable):
                break
        if profile == 'legacy':
            continue
        for opposite in (False,True):
            seed = fragment_rotation_seed(mol,elements,rs,pd,edits,nuc,count,opposite)
            if seed is None:
                continue
            method = 'alternate fragment rotation IDPP' if opposite else 'fragment rotation IDPP'
            try:
                frames = initial_path(elements,rs,pd,count,profile,seed)
                metrics,score,reason = geometry_metrics(mol,elements,rs,pd,edits,nuc,elec,frames)
            except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
                attempts.append(f'{count} {method}: {exc}')
                continue
            attempts.append(f'{count} {method}: {reason or "passed"}')
            if not reason:
                return frames,metrics,score,reason,method,original,'',' | '.join(attempts)
    if result is None:
        raise ValueError('Initial path rejected: '+' | '.join(attempts))
    frames,metrics,score,reason,method,first,retry = result
    return frames,metrics,score,reason,method,original,retry,' | '.join(attempts)


def sn2_inversion_preserved(mol, edits, frames):
    """Secondary alkyl-halide substitution requires inversion in mapped atom order."""
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.GetChiralTag() not in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
        ):
            continue
        center = atom.GetIdx()
        neighbors = [a.GetIdx() for a in atom.GetNeighbors()]
        if len(neighbors) != 4 or not any(mol.GetAtomWithIdx(i).GetAtomicNum()==1 for i in neighbors):
            continue
        changed = [(j if i==center else i, order) for i,j,order in edits if center in (i,j)]
        removed = [i for i,order in changed if order==0 and i in neighbors
                   and mol.GetAtomWithIdx(i).GetSymbol() in ('Cl','Br','I')]
        added = [i for i,order in changed if order==1 and i not in neighbors
                 and mol.GetAtomWithIdx(i).GetSymbol() in ('N','O','S')]
        if len(changed)!=2 or len(removed)!=1 or len(added)!=1:
            continue
        mapped = [added[0] if i==removed[0] else i for i in neighbors]
        before, after = frames[0][neighbors], frames[-1][mapped]
        volume_before = np.linalg.det(before[:3]-before[3])
        volume_after = np.linalg.det(after[:3]-after[3])
        if min(abs(volume_before),abs(volume_after)) <= 1.e-6 or volume_before*volume_after >= 0:
            return False
    return True


def stereo_preserved(mol, edits, frames):
    """Check conserved stereochemistry and mapped secondary SN2 inversion."""
    changed = {tuple(sorted((i,j))) for i,j,_ in edits}
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        i = atom.GetIdx()
        neighbours = [a.GetIdx() for a in atom.GetNeighbors()]
        if len(neighbours) != 4 or any(tuple(sorted((i,j))) in changed for j in neighbours):
            continue
        volumes = [np.linalg.det(frame[neighbours[:3]]-frame[neighbours[3]]) for frame in frames]
        if not volumes or abs(volumes[0]) <= 1.e-6 or any(np.sign(volumes[0])*v <= 1.e-6 for v in volumes):
            return False
    stereo_types = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ,
                    Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS)
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetStereo() not in stereo_types:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        a, b = bond.GetStereoAtoms()
        defining = {(min(u,v), max(u,v)) for u,v in ((i,j),(a,i),(j,b))}
        if changed.intersection(defining):
            continue
        orientation = []
        for frame in frames:
            axis = frame[j] - frame[i]
            length = np.linalg.norm(axis)
            if length <= 1.e-10:
                return False
            axis /= length
            u, v = frame[a] - frame[i], frame[b] - frame[j]
            u -= np.dot(u, axis) * axis
            v -= np.dot(v, axis) * axis
            norm = np.linalg.norm(u) * np.linalg.norm(v)
            if norm <= 1.e-10:
                return False
            orientation.append(float(np.dot(u, v) / norm))
        if not orientation or abs(orientation[0]) <= 1.e-6 or any(
            np.sign(orientation[0]) * value <= 1.e-6 for value in orientation
        ):
            return False
    return sn2_inversion_preserved(mol, edits, frames)


def site_index(label, n_a, n_atoms):
    match = re.fullmatch(r'([AB]):([1-9][0-9]*)', label)
    if not match:
        raise ValueError('Invalid reaction site: ' + label)
    index = int(match[2]) - 1 + (n_a if match[1] == 'B' else 0)
    if index >= (n_a if match[1] == 'A' else n_atoms):
        raise ValueError('Reaction site index out of range: ' + label)
    return index

