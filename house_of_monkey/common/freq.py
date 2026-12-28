"""Numerical Hessian, harmonic frequencies and the *.freq.json file read by Hanuman.

Full Hessian    : every atom moves; translation and rotation are projected out,
                  giving 6 zero modes (5 for a linear molecule).
Partial Hessian : only `moving` atoms are displaced, the rest are frozen (explicit
                  solvent). There are no zero modes, so nzero is 0 and translation
                  and rotation must not be added to the thermochemistry.
"""
import json
import math

import numpy as np

from .qm import BOHR

AMU = 1822.888486209           # electron masses
CM1 = 4.556335290e-6           # hartree per cm^-1, the value used by Hanuman
STEP = .01                     # bohr
FORMAT = "house-of-monkey-freq-1"


def masses_of(symbols):
    from ase.data import atomic_masses, atomic_numbers
    return np.array([atomic_masses[atomic_numbers[s]] for s in symbols])


def hessian(engine, x, moving=None):
    """Central differences of the gradient, in hartree/bohr^2, for the moving atoms."""
    moving = list(range(len(x)) if moving is None else moving)
    rows = []
    for atom in moving:
        for axis in range(3):
            shift = np.zeros_like(x)
            shift[atom, axis] = STEP
            rows.append((engine(x+shift)[1]-engine(x-shift)[1])[moving].ravel()/(2*STEP))
    matrix = np.array(rows)
    return (matrix+matrix.T)/2


def rigid(x, weights):
    """Orthonormal translations and rotations in weighted coordinates (3N x 6, or x 5 if linear)."""
    r = x-np.average(x, axis=0, weights=weights)
    modes = [np.tile(a, (len(x), 1)) for a in np.eye(3)]+[np.cross(a, r) for a in np.eye(3)]
    modes = np.array([(m*np.sqrt(weights)[:, None]).ravel() for m in modes]).T
    norms = np.linalg.norm(modes, axis=0)
    u, s, _ = np.linalg.svd(modes/np.where(norms > 0, norms, 1), full_matrices=False)
    return u[:, s > 1e-4]


def frequencies(matrix, x, masses, partial=False):
    """Ascending cm^-1 (imaginary as negative), Cartesian mode vectors, number of zero modes."""
    weights = np.repeat(np.sqrt(np.asarray(masses)*AMU), 3)
    dynamic = matrix/np.outer(weights, weights)
    count = 0
    if not partial:
        basis = rigid(x, masses)
        count = basis.shape[1]
        project = np.eye(len(dynamic))-basis@basis.T
        dynamic = project@dynamic@project
    values, vectors = np.linalg.eigh(dynamic)
    if count:
        # Projection leaves these eigenvalues at rounding error; identify them by their vectors.
        zero = np.argsort(-np.linalg.norm(basis.T@vectors, axis=0))[:count]
        values[zero] = 0.
    cm = np.sign(values)*np.sqrt(np.abs(values))/CM1
    order = np.argsort(cm, kind="stable")
    modes = (vectors/weights[:, None])[:, order]
    return cm[order], modes/np.linalg.norm(modes, axis=0), count


def imaginary(cm, limit=.5):
    """Same limit as Hanuman's stationary-point check."""
    return [float(f) for f in cm if f < -limit]


def record(role, engine, x, energy, gradient, cm, count, moving=None, source=None):
    partial = moving is not None
    if partial:
        moving = [int(i) for i in moving]
        gradient = np.asarray(gradient)[moving]     # frozen atoms keep their forces
    return dict(format=FORMAT, role=role, energy_hartree=float(energy),
                frequencies_cm1=[float(f) for f in cm], symbols=list(engine.symbols),
                coordinates_A=(np.asarray(x)*BOHR).tolist(), masses_amu=masses_of(engine.symbols).tolist(),
                method=engine.method, solvent=engine.solvent or "gas", charge=engine.charge,
                hessian="partial" if partial else "full",
                moving_atoms=[int(i)+1 for i in moving] if partial else None,
                nzero=int(count), hessian_step_bohr=STEP,
                max_gradient_hartree_bohr=float(np.abs(gradient).max()), source=source)


def check(data, name="frequency file"):
    """Raise ValueError unless the record is complete and consistent."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{name}: not a {FORMAT} file")
    required = ("role", "energy_hartree", "frequencies_cm1", "symbols", "coordinates_A", "masses_amu",
                "method", "solvent", "charge", "hessian", "nzero")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"{name}: missing {', '.join(missing)}")
    atoms, cm = len(data["symbols"]), data["frequencies_cm1"]
    if len(data["coordinates_A"]) != atoms or len(data["masses_amu"]) != atoms or not atoms:
        raise ValueError(f"{name}: atom counts disagree")
    numbers = [data["energy_hartree"], *cm, *data["masses_amu"], *(c for row in data["coordinates_A"] for c in row)]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in numbers):
        raise ValueError(f"{name}: nonfinite or missing numbers")
    if cm != sorted(cm):
        raise ValueError(f"{name}: frequencies must be in ascending order")
    if data["hessian"] == "full":
        good = len(cm) == 3*atoms and data["nzero"] in (5, 6)
    elif data["hessian"] == "partial":
        good = data["nzero"] == 0 and len(cm) == 3*len(data.get("moving_atoms") or ())
    else:
        good = False
    if not good:
        raise ValueError(f"{name}: Hessian type, nzero and number of frequencies disagree")
    return data


def write(path, data):
    path.write_text(json.dumps(check(data, path.name), indent=1), encoding="utf8")


def read(path):
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: not valid JSON ({error})") from error
    return check(data, str(path))
