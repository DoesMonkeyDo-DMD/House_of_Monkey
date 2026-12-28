"""In-process xTB relaxation, Hessians and saddle optimization."""

from scipy.linalg import null_space
from scipy.optimize import minimize
import numpy as np

from .molecules import BOHR, KJ
from .solvent import xtb_calculator


def cartesian_evaluator(calc):
    """Evaluate a flat Cartesian vector in Å and return eV and eV/Å."""
    result = None

    def f(flat):
        nonlocal result
        p = flat.reshape(-1, 3)
        calc.update(positions=p / BOHR)
        result = calc.singlepoint(result)
        e = result.get('energy') * 27.211386246
        g = result.get('gradient') * (27.211386246 / BOHR)
        return e, g.ravel()

    return f


def xtb_hessian(model, z, x, solvent):
    """Central-difference Cartesian force constants in eV/Å²."""
    calc = xtb_calculator(model, z, x / BOHR, solvent)
    calc.set('verbosity', 0)
    evaluate = cartesian_evaluator(calc)
    matrix = hessian(lambda p: evaluate(p.ravel())[1], x)
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite xTB Hessian')
    return matrix


def seeded_minimum(evaluate, x, matrix, tol, maxiter=350, trace=None):
    """Inverse BFGS with a projected initial Hessian and backtracked, capped steps."""
    x = x.copy()
    weights = np.ones(len(x))
    basis = internal(x, weights)
    curvature, vectors = np.linalg.eigh(basis.T @ matrix @ basis)
    axes = basis @ vectors
    # Regularize soft and downhill directions for a minimum search (eV/Å²).
    inverse = (axes / np.maximum(curvature, 0.1)) @ axes.T
    inverse += np.eye(x.size) - basis @ basis.T
    energy, gradient = evaluate(x.ravel())
    for iteration in range(maxiter + 1):
        if not np.isfinite(energy) or not np.isfinite(gradient).all():
            raise ValueError('Nonfinite energy or gradient in seeded optimization')
        if trace:
            trace(x, energy, gradient)
        if np.max(np.abs(gradient)) <= tol:
            return x, energy
        if iteration == maxiter:
            break
        basis = internal(x, weights)
        direction = -basis @ (basis.T @ (inverse @ (basis @ (basis.T @ gradient))))
        slope = gradient @ direction
        if slope >= 0 or not np.isfinite(slope):
            raise ValueError('No internal descent direction in seeded optimization')
        step = direction.reshape(x.shape)
        scale = min(1.0, 0.2 / np.max(np.linalg.norm(step, axis=1)))
        for _ in range(24):
            trial = x + scale * step
            trial_energy, trial_gradient = evaluate(trial.ravel())
            if (
                np.isfinite(trial_energy)
                and np.isfinite(trial_gradient).all()
                and trial_energy <= energy + 1.0e-4 * scale * slope
            ):
                break
            scale *= 0.5
        else:
            raise ValueError('Seeded optimization line search failed')
        s = scale * direction
        y = trial_gradient - gradient
        sy = s @ y
        if sy > max(1.0e-14, 1.0e-10 * np.linalg.norm(s) * np.linalg.norm(y)):
            hy = inverse @ y
            inverse += ((1 + y @ hy / sy) * np.outer(s, s) - np.outer(s, hy) - np.outer(hy, s)) / sy
        x, energy, gradient = trial, trial_energy, trial_gradient
    raise ValueError('Seeded optimization exceeded its iteration limit')


def recorded(evaluate, trace):
    """Wrap an evaluator for scipy: returns (evaluate, callback). Only accepted steps are recorded.

    The gradient of an accepted step was already calculated, so nothing is evaluated again.
    """
    seen, started = [], False

    def watched(flat):
        energy, gradient = evaluate(flat)
        seen.append((np.array(flat), energy, np.array(gradient)))
        return energy, gradient

    def accepted(xk):
        nonlocal started
        chosen = min(range(len(seen)), key=lambda k: np.abs(seen[k][0] - xk).max()) if seen else None
        if chosen is None:
            return
        for k in ([0] if not started and chosen else []) + [chosen]:
            trace(seen[k][0].reshape(-1, 3), seen[k][1], seen[k][2])
        started = True
        seen.clear()

    return watched, accepted


FORCE_TOLERANCE = 0.025  # eV/A, largest gradient component


def relax(calc, x, initial=None, trace=None):
    """trace(x, energy, gradient) is called once per accepted step, in A, eV and eV/A."""
    f = cartesian_evaluator(calc)
    tol = FORCE_TOLERANCE
    if callable(initial):
        energy, gradient = f(x.ravel())
        if not np.isfinite(energy) or not np.isfinite(gradient).all():
            raise ValueError('Nonfinite energy or gradient before endpoint relaxation')
        if np.max(np.abs(gradient)) <= tol:
            if trace:
                trace(x, energy, gradient)
            return x.copy(), energy * (KJ / 27.211386246)
        initial = initial()
    if initial is not None:
        coords, energy = seeded_minimum(f, x, initial, tol, **({"trace": trace} if trace else {}))
        return coords, energy * (KJ / 27.211386246)
    f, callback = recorded(f, trace) if trace else (f, None)
    opt = minimize(
        f,
        x.ravel(),
        callback=callback,
        jac=True,
        method='L-BFGS-B',
        options=dict(gtol=tol, ftol=1e-14, maxiter=350, maxcor=18),
    )
    if trace and opt.nit == 0:      # the start was already converged: scipy reports no step
        trace(opt.x.reshape(-1, 3), opt.fun, opt.jac)
    if (
        not opt.success
        or not np.isfinite(opt.fun)
        or not np.isfinite(opt.jac).all()
        or max(abs(opt.jac)) > tol * 1.01
    ):
        raise ValueError('relaxation failed, max component ' + str(max(abs(opt.jac))))
    return opt.x.reshape(-1, 3), opt.fun * (KJ / 27.211386246)


def internal(x, weights):
    r = x - np.average(x, axis=0, weights=weights)
    modes = [np.tile(axis, (len(x), 1)) for axis in np.eye(3)]
    modes += [np.cross(r, axis) for axis in np.eye(3)]
    return null_space((np.array(modes) * np.sqrt(weights)[None, :, None]).reshape(6, -1))


def hessian(grad, x):
    h = 0.002
    cols = []
    for v in np.eye(x.size):
        delta = h * v.reshape(x.shape)
        cols.append((grad(x + delta) - grad(x - delta)) / (2 * h))
    mat = np.array(cols)
    return (mat + mat.T) / 2


def saddle(grad, x, follow=None):
    """Partitioned-RFO search that climbs the mode overlapping most with `follow`."""
    g = grad(x)
    trust = 0.15
    for i in range(151):
        basis = internal(x, np.ones(len(x)))
        if not np.isfinite(g).all():
            raise ValueError('Nonfinite saddle gradient')
        if i % 10 == 0 or np.max(abs(g)) < 0.006:
            mat = hessian(grad, x)
            g = grad(x)
            if np.max(abs(g)) < 0.006:
                return x, mat
        vals, u = np.linalg.eigh(basis.T @ mat @ basis)
        axes = basis @ u
        k = 0
        if follow is not None:
            k = int(np.argmax(np.abs(axes.T @ follow)))
            follow = axes[:, k] * np.sign(axes[:, k] @ follow)
        f = axes.T @ g
        rest = np.arange(len(vals)) != k
        shift = 0.5 * (vals[k] + np.sqrt(vals[k] ** 2 + 4 * f[k] ** 2))  # uphill along mode k
        aug = np.diag(np.r_[vals[rest], 0.0])
        aug[-1, :-1] = aug[:-1, -1] = f[rest]
        step = np.zeros(len(vals))
        step[rest] = -f[rest] / (
            vals[rest] - np.linalg.eigvalsh(aug)[0]
        )  # downhill along the others
        if abs(vals[k] - shift) > 1.0e-10:
            step[k] = -f[k] / (vals[k] - shift)
        dx = axes @ step
        dx *= min(1.0, trust / max(1.0e-12, np.linalg.norm(dx)))
        new = x + dx.reshape(x.shape)
        gn = grad(new)
        if np.linalg.norm(gn) > 1.6 * np.linalg.norm(g) and trust > 0.02:
            trust *= 0.5
            g = grad(x)
            continue
        trust = min(0.25, trust * 1.2)
        # Symmetric Bofill Hessian update
        d = gn - g - mat @ dx
        s = dx @ dx
        dot = d @ dx
        if s < 1.0e-18:
            raise ValueError('stalled refinement')
        w = dot**2 / max(1.0e-24, s * (d @ d))
        mat += (1 - w) * ((np.outer(d, dx) + np.outer(dx, d)) / s - dot * np.outer(dx, dx) / s**2)
        if abs(dot) > 1.0e-14:
            mat += w * np.outer(d, d) / dot
        x, g = new, gn
    raise ValueError('saddle refinement did not converge')
