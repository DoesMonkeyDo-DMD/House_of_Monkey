"""Geometry in angstroms. Atom order follows the mapped MVK/MeSH pilot."""
import numpy as np
from scipy.spatial import cKDTree
from .geometry import MASS, ELEMENTS

RADII = np.array([dict(C=1.7,H=1.1,O=1.52,S=1.8)[e] for e in ELEMENTS])


def sphere(x, sigma, side=None):
    """Each fragment must be whole. Bring B to the nearest image of A."""
    x = np.array(x, dtype=float, copy=True)
    if x.shape != (17,3) or not np.isfinite(x).all() or not 0 < sigma < 5:
        raise ValueError("Invalid geometry or water oxygen sigma")
    if side is not None:
        diff = np.average(x[11:],0,MASS[11:])-np.average(x[:11],0,MASS[:11])
        x[11:] -= side*np.rint(diff/side)
    center = np.average(x,0,MASS)
    extent = max(np.linalg.norm(x-center,axis=1)+RADII)
    radius = extent+sigma
    if side is not None and 2*radius >= side:
        raise ValueError("Analysis sphere exceeds periodic half-width")
    return center, radius


def dimensions(x, sigma):
    center,radius = sphere(x,sigma)
    # Two additional solvent diameters beyond the analysis boundary.
    # Both measured site pairs must also have an unambiguous minimum image.
    span = max(np.linalg.norm(x[12]-x[i]) for i in (0,2))
    side = np.ceil(20*max(radius+2*sigma,span+sigma))/10
    return center,radius,float(side)


def members(x, oxygen, ids, sigma, side):
    center,radius = sphere(x,sigma,side)
    d = oxygen-center
    inside = np.linalg.norm(d-side*np.rint(d/side),axis=1)<=radius
    return center,radius,inside,set(np.asarray(ids)[inside].tolist())


def tile(water, period, side, sigma):
    """Crop by oxygen, keeping molecules intact. Resolve new periodic seams."""
    from itertools import product
    shifts = product(range(int(np.ceil(side/period))),repeat=3)
    blocks = []
    for shift in shifts:
        block = water+period*np.asarray(shift)
        blocks.append(block[(block[:,0]<side).all(axis=1)])
    w = np.concatenate(blocks)
    # A periodic atom tree catches cross-face H contacts even when O-O is safe.
    points = w.reshape(-1,3) % side
    tree = cKDTree(points,boxsize=side)
    keep = np.ones(len(w),dtype=bool)
    cut = np.array([[.78*sigma,1.45,1.45],[1.45,1.4,1.4],[1.45,1.4,1.4]])
    for start in range(0,len(points),3072):
        part = points[start:start+3072]
        neighbors = tree.query_ball_point(part,cut.max())
        i = np.repeat(np.arange(start,start+len(part)),list(map(len,neighbors)))
        j = np.concatenate(neighbors).astype(int)
        mask = i//3 < j//3
        i,j = i[mask],j[mask]
        d = points[i]-points[j]
        clash = np.linalg.norm(d-side*np.rint(d/side),axis=1)<cut[i%3,j%3]
        for a,b in zip(i[clash]//3,j[clash]//3):
            if keep[a]:
                keep[b] = False
    return w[keep]
