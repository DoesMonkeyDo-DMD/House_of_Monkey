"""ORCA 6.1-inspired CI-NEB controls for the ASE band and tblite forces."""

import csv
import time
from collections import deque

import numpy as np
from ase.mep.neb import ImprovedTangentMethod
from ase.units import Bohr, Hartree
from scipy.optimize import LbfgsInvHessProduct


NEB_DEFAULTS = dict(images=7, max_images=21, maxiter=500, window=40.0, profile='orca', optimize_endpoints=False, tol_turn_on_ci=0.02,
                    tol_maxf_ci=0.0005, tol_rmsf_ci=0.00025, tol_scale=10.,
                    spring_min=0.01, spring_max=0.1, maxmove_bohr=0.1)


def validate_conditions(options):
    if options['profile'] == 'orca' and options['max_images'] < options['images']:
        raise ValueError('neb.max_images must be at least neb.images')
    if options['profile'] not in ('orca', 'legacy'):
        raise ValueError('neb.profile must be orca or legacy')
    for key in ('tol_turn_on_ci', 'tol_maxf_ci', 'tol_rmsf_ci', 'tol_scale',
                'spring_min', 'spring_max', 'maxmove_bohr'):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f'neb.{key} must be finite and positive')
    if options['spring_min'] > options['spring_max']:
        raise ValueError('neb.spring_min exceeds neb.spring_max')


class WeightedTangent(ImprovedTangentMethod):
    """Use the current electronic energies for springs in this force evaluation."""

    def __init__(self, band, options):
        super().__init__(band)
        self.low = options['spring_min'] * Hartree / Bohr**2
        self.high = options['spring_max'] * Hartree / Bohr**2
        self.tangents = np.empty((band.nimages - 2, band.natoms, 3))

    def get_tangent(self, state, spring1, spring2, i):
        reference = max(state.energies[0], state.energies[-1])
        span = state.emax - reference
        for spring in (spring1, spring2):
            energy = max(spring.energy1, spring.energy2)
            weight = np.clip((energy - reference) / span, 0., 1.) if span > 0 else 0.
            spring.k = self.low + weight * (self.high - self.low)
        tangent = super().get_tangent(state, spring1, spring2, i)
        if not np.any(tangent):
            # Equal adjacent energies can make the improved tangent vanish.
            chord = spring1.t + spring2.t
            length = np.linalg.norm(chord)
            if length < 1.e-12:
                raise ValueError(f'Undefined tangent at band image {i}')
            tangent = chord / length
        self.tangents[i - 1] = tangent
        return tangent


def force_metrics(forces, tangents, ci):
    """Worst per-image Cartesian max and RMS, in Eh/bohr. ci is zero-based here."""
    f = forces * (Bohr / Hartree)
    parallel = np.sum(f * tangents, axis=(1, 2))
    regular = f - parallel[:, None, None] * tangents
    ci_max = ci_rms = 0.
    if ci is not None:
        ci_max = np.max(np.abs(f[ci]))
        ci_rms = np.sqrt(np.mean(f[ci]**2))
        regular = np.delete(regular, ci, axis=0)
    return (np.max(np.abs(regular)), np.sqrt(np.mean(regular**2, axis=(1, 2))).max(),
            ci_max, ci_rms)


def relax_orca_band(band, options, log_path, deadline=None, observer=None):
    """Share one displacement budget across ordinary and climbing phases.

    observer(step, band, (max, rms, max CI, rms CI)) sees every force evaluation.
    """
    method = WeightedTangent(band, options)
    band.neb_method = method
    history = deque(maxlen=20)
    previous = previous_ci = None
    steps = 0
    with log_path.open('w', newline='') as stream:
        log = csv.writer(stream)
        log.writerow(['step', 'phase', 'highest_interior_image', 'max_perp_Eh_bohr',
                      'rms_perp_Eh_bohr', 'max_ci_Eh_bohr', 'rms_ci_Eh_bohr'])
        while True:
            if deadline and time.time() > deadline:
                raise TimeoutError('time limit')
            forces = band.get_forces().reshape(method.tangents.shape)
            if not np.isfinite(forces).all() or not np.isfinite(band.energies).all():
                raise ValueError('Nonfinite electronic energy or band force')
            barrier = band.emax > max(band.energies[0], band.energies[-1])
            ci = band.imax - 1 if band.climb else None
            fmax, rms, cmax, crms = force_metrics(forces, method.tangents, ci)
            log.writerow([steps, 'climb' if band.climb else 'relax', band.imax, fmax, rms,
                          cmax if band.climb else '', crms if band.climb else ''])
            stream.flush()
            if observer:
                observer(steps, band, (fmax, rms, cmax, crms))
            if not band.climb and barrier and fmax <= options['tol_turn_on_ci']:
                band.climb = True
                continue  # Re-evaluate the changed force before taking ANY climbing step.
            if band.climb and barrier and (
                cmax <= options['tol_maxf_ci'] and crms <= options['tol_rmsf_ci']
                and fmax <= options['tol_scale'] * options['tol_maxf_ci']
                and rms <= options['tol_scale'] * options['tol_rmsf_ci']
            ):
                return True
            if steps >= options['maxiter'] or not np.any(forces):
                return False

            # A change of climbing image changes the force law.
            if ci != previous_ci:
                history.clear()
                previous = None
            pos = band.get_positions().ravel()
            force = forces.ravel()
            # ASE's conservative initial L-BFGS curvature, in eV/Å².
            alpha = 70.
            if previous is not None:
                s = pos - previous[0]
                y = (previous[1] - force) / alpha
                if s @ y > max(1.e-14, 1.e-10 * np.linalg.norm(s) * np.linalg.norm(y)):
                    history.append((s, y))
                else:
                    history.clear()
            step = force / alpha
            if history:
                displacements, gradients = zip(*history)
                inverse = LbfgsInvHessProduct(np.asarray(displacements), np.asarray(gradients))
                step = inverse @ step
            cap = options['maxmove_bohr'] * Bohr
            largest = np.max(np.abs(step))
            if not np.isfinite(largest):
                raise ValueError('Nonfinite band displacement')
            if largest > cap:
                step *= cap / largest
                history.clear()
                previous = None
            else:
                previous = pos, force
            band.set_positions((pos + step).reshape(-1, 3))
            previous_ci = ci
            steps += 1
