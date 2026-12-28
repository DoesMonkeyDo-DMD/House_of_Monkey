"""Optional xTB refinement and low-mode basin hopping on shortlisted geometries."""

import csv
from time import perf_counter

import numpy as np
from ase.data import atomic_masses

from .molecules import BOHR, fit, validate
from .optimization import internal, relax, xtb_hessian
from .path_geometry import stereo_preserved
from .solvent import xtb_calculator


def low_modes(matrix, xyz, masses, count):
    """Return soft vibrational directions in Cartesian coordinates, one per column."""
    inverse_sqrt = 1 / np.sqrt(np.repeat(masses, 3))
    basis = internal(xyz, masses)
    axes = inverse_sqrt[:, None] * basis
    values, vectors = np.linalg.eigh(axes.T @ matrix @ axes)
    # A lower-level Hessian can have negative modes at a target-level minimum.
    # Favor small absolute curvature; the directions are search proposals.
    return axes @ vectors[:, np.argsort(np.abs(values))[:count]]


def rmsd(x, reference):
    aligned = fit(x, reference)
    return np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1)))


def refine_shortlist(args, label, graph, seeds, nac_info=None):
    """Return distinct (xyz, total kJ/mol, source seed index) in energy order."""
    opts = args.optimization
    z = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
    masses = atomic_masses[z]
    rng = np.random.default_rng(opts.seed)
    archive = []
    log_path = args.outdir / 'refinement.csv'
    new_log = not log_path.exists()
    with log_path.open('a', newline='', encoding='utf-8') as out:
        log = csv.writer(out)
        if new_log:
            log.writerow(
                [
                    'group',
                    'seed',
                    'trial',
                    'status',
                    'total_kJ_mol',
                    'NAC',
                    'distance_A',
                    'offnormal_deg',
                    'hessians_built',
                    'wall_s',
                    'reason',
                ]
            )
        for index, seed in enumerate(seeds[: opts.shortlist]):
            current = current_energy = anchor = matrix = modes = None
            for trial in range(1 + (opts.mc_steps if opts.monte_carlo else 0)):
                started = perf_counter()
                builds = 0
                energy = ''
                nac = {}
                reason = ''
                try:
                    if trial == 0:
                        calc = xtb_calculator('GFN2-xTB', z, seed / BOHR, args.solvent)
                        calc.set('verbosity', 0)
                        start = seed
                        if opts.initial_hessian:
                            builds += 1
                            matrix = xtb_hessian(opts.hessian_model, z, start, args.solvent)
                    else:
                        if anchor is None or rmsd(current, anchor) >= opts.refresh_rmsd:
                            builds += 1
                            matrix = xtb_hessian(opts.hessian_model, z, current, args.solvent)
                            modes = low_modes(matrix, current, masses, opts.modes)
                            anchor = current.copy()
                        if not modes.shape[1]:
                            raise ValueError('No internal vibrational modes')
                        move = (modes @ rng.normal(size=modes.shape[1])).reshape(seed.shape)
                        amplitude = rng.uniform(0.5, 1.0) * opts.step_angstrom
                        largest = np.max(np.linalg.norm(move, axis=1))
                        if not np.isfinite(largest) or largest <= 1.e-12:
                            raise ValueError('Invalid low-mode displacement')
                        start = current + move * (amplitude / largest)
                    coords, energy = relax(calc, start, matrix if opts.initial_hessian else None)
                    if not np.isfinite(energy) or not validate(graph, coords):
                        raise ValueError('Relaxed geometry failed energy or connectivity checks')
                    if not stereo_preserved(graph, (), [seed,coords]):
                        raise ValueError('Relaxed geometry changed conserved stereochemistry')
                    if anchor is not None:
                        coords = fit(coords, anchor)
                    nac = nac_info(coords) if nac_info else {}
                    # Keep useful poses even when the Monte Carlo chain rejects the move.
                    duplicate = next(
                        (
                            i
                            for i, (old, _, _, near) in enumerate(archive)
                            if near == nac.get('ok') and rmsd(coords, old) < opts.duplicate_rmsd
                        ),
                        None,
                    )
                    record = (coords, energy, index, nac.get('ok'))
                    if duplicate is None:
                        archive.append(record)
                    elif energy < archive[duplicate][1]:
                        archive[duplicate] = record
                    uphill = 0.0 if trial == 0 else energy - current_energy
                    if uphill <= 0 or rng.random() < np.exp(
                        -uphill / (0.008314462618 * opts.mc_temperature)
                    ):
                        current, current_energy = coords, energy
                        status = 'seed' if trial == 0 else 'accepted'
                    else:
                        status = 'rejected'
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    status, reason = 'failed', str(exc)
                log.writerow(
                    [
                        label,
                        index + 1,
                        trial,
                        status,
                        energy,
                        nac.get('ok', ''),
                        nac.get('d', ''),
                        nac.get('theta', ''),
                        builds,
                        round(perf_counter() - started, 4),
                        reason,
                    ]
                )
                out.flush()
                if current is None:
                    break
    return [(x, e, i) for x, e, i, _ in sorted(archive, key=lambda row: row[1])]
