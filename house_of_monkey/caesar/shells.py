"""Solvent reference-point membership in an orthorhombic periodic box, in angstroms."""
import numpy as np


def shells(a, b, waters, box, cutoffs):
    """Map solvent IDs to shell and gap memberships."""
    box = np.asarray(box, float)
    radii = np.asarray(cutoffs, float)
    if (box.shape != (3,) or radii.shape != (2,) or
            not np.isfinite(box).all() or not np.isfinite(radii).all() or
            min(radii) <= 0 or min(box) <= 2*max(1.5, *radii)):
        raise ValueError("Invalid or ambiguous box or shell cutoffs")

    def displacement(x,y):
        v = np.asarray(x,float)-np.asarray(y,float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("Invalid position")
        return v-box*np.rint(v/box)

    axis = displacement(b,a)
    length = np.linalg.norm(axis)
    if not 0 < length < min(box)/2:
        raise ValueError("Ambiguous site axis")
    axis /= length
    midpoint = np.asarray(a)+axis*length/2
    first, second, gap = set(), set(), set()
    for key, oxygen in waters.items():
        if np.linalg.norm(displacement(oxygen,a)) <= radii[0]:
            first.add(key)
        if np.linalg.norm(displacement(oxygen,b)) <= radii[1]:
            second.add(key)
        v = displacement(oxygen,midpoint)
        z = v@axis
        if abs(z) < length/2 and np.linalg.norm(v-z*axis) <= 1.5:
            gap.add(key)
    return first, second, first & second, gap
