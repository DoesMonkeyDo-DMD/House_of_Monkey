"""L-BFGS optimization of rigid water or flexible organic solvent around fixed solutes."""
import csv
import json
import numpy as np

from . import output


DEFAULT_FORCE_TOLERANCE = 10.0  # kJ/mol/nm
DEFAULT_MAX_ITERATIONS = 2000
WATER_PAIRS = ((0, 1), (0, 2), (1, 2))


def validate_options(tolerance, max_iterations):
    if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("optimization_force_tolerance must be positive and finite")
    if type(max_iterations) is not int or max_iterations < 0:
        raise ValueError("optimization_max_iterations must be a nonnegative integer")


def projected_force_rms(positions, forces):
    """Cartesian RMS force on the allowed rigid-water displacement subspace."""
    water = np.asarray(positions).reshape(-1, 3, 3)
    force = np.asarray(forces).reshape(-1, 9, 1)
    jacobian = np.zeros((len(water), 3, 9))
    for k, (i, j) in enumerate(WATER_PAIRS):
        direction = water[:, i] - water[:, j]
        jacobian[:, k, 3*i:3*i+3] = direction
        jacobian[:, k, 3*j:3*j+3] = -direction
    transpose = jacobian.transpose(0, 2, 1)
    normal = np.linalg.solve(jacobian @ transpose, jacobian @ force)
    tangent = force - transpose @ normal
    return float(np.sqrt(np.mean(tangent**2)))


def optimize(sim, out, fixed_count, tolerance=DEFAULT_FORCE_TOLERANCE,
             max_iterations=DEFAULT_MAX_ITERATIONS, *, rigid_water=True):
    """Optimize solvent in the existing context and verify the final geometry."""
    import openmm as mm
    from openmm import unit
    validate_options(tolerance, max_iterations)
    system = sim.system
    n = system.getNumParticles()
    if not 0 <= fixed_count < n or (rigid_water and (n-fixed_count) % 3):
        raise ValueError("Invalid fixed-solute/mobile-solvent particle count")
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]
    if any(masses[:fixed_count]) or min(masses[fixed_count:]) <= 0:
        raise ValueError("Expected fixed solutes and movable water")
    expected = {(row+i, row+j) for row in range(fixed_count,n,3) for i,j in WATER_PAIRS} if rigid_water else set()
    constraints = {}
    for k in range(system.getNumConstraints()):
        i,j,length = system.getConstraintParameters(k)
        constraints[tuple(sorted((i,j)))] = length.value_in_unit(unit.nanometer)
    if set(constraints) != expected:
        raise ValueError("Optimization constraint inventory differs from solvent model")
    pairs = np.array(sorted(constraints))
    target = np.array([constraints[tuple(pair)] for pair in pairs])
    constraint_tolerance = sim.integrator.getConstraintTolerance()
    initial = sim.context.getState(getPositions=True, getEnergy=True)
    reference = initial.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    initial_energy = initial.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    result = dict(method="L-BFGS", fixed_solute_atoms=fixed_count, rigid_water=rigid_water,
                  force_tolerance_kJ_mol_nm=tolerance, max_iterations=max_iterations,
                  constraint_tolerance=constraint_tolerance,
                  initial_energy_kJ_mol=initial_energy, converged=False)
    report = output.REPORT
    report.section("SOLVENT OPTIMIZATION (L-BFGS)")
    report.value("OPT", "Initial energy", f"{initial_energy/output.KJ:.10f}", "hartree")
    report.value("OPT", "Limit on RMS force", f"{tolerance:g}", "kJ/mol/nm")
    table = report.table("OPT", [("Step", "7d"), ("Energy [Eh]", "18.10f"), ("RMS force [kJ/mol/nm]", "14.4f")]) \
        if report.shows("medium") else None
    try:
        with (out/"optimization.csv").open("w", newline="", encoding="utf8") as log:
            writer = csv.writer(log)
            writer.writerow(["reported_iteration", "iteration_in_round", "potential_kJ_mol",
                             "restraint_kJ_mol", "objective_gradient_rms_kJ_mol_nm", "max_constraint_error"])

            class Progress(mm.MinimizationReporter):
                def __init__(self):
                    super().__init__()
                    self.count = 0

                def report(self, iteration, x, grad, args):
                    self.count += 1
                    rms = float(np.sqrt(np.mean(np.asarray(grad)[3*fixed_count:]**2)))
                    writer.writerow([self.count, iteration, args["system energy"],
                                     args["restraint energy"], rms, args["max constraint error"]])
                    log.flush()
                    if table and (self.count == 1 or self.count % 50 == 0 or report.shows("high")):
                        table.row(self.count, args["system energy"]/output.KJ, rms)
                    return False

            progress = Progress()
            # OpenMM's native RMS includes all particles. Leave a small margin
            # for the independent RMS check on the mobile coordinates.
            native_tolerance = tolerance * np.sqrt((n-fixed_count)/n) / 2
            sim.minimizeEnergy(tolerance=native_tolerance*unit.kilojoule_per_mole/unit.nanometer,
                               maxIterations=max_iterations, reporter=progress)
            result["reported_iterations"] = progress.count
        sim.context.applyConstraints(constraint_tolerance)
        final = sim.context.getState(getPositions=True, getEnergy=True, getForces=True)
        positions = final.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        forces = final.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
        energy = final.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not np.isfinite(positions).all() or not np.isfinite(forces).all() or not np.isfinite(energy):
            raise ValueError("Nonfinite optimized system")
        if not np.allclose(positions[:fixed_count],reference[:fixed_count],rtol=0,atol=1e-8):
            raise ValueError("Solute moved during optimization")
        if rigid_water:
            lengths = np.linalg.norm(positions[pairs[:,0]]-positions[pairs[:,1]],axis=1)
            error = float(np.max(abs(lengths-target)/target))
            rms = projected_force_rms(positions[fixed_count:],forces[fixed_count:])
        else:
            error = 0.0
            rms = float(np.sqrt(np.mean(forces[fixed_count:]**2)))
        result.update(final_energy_kJ_mol=energy, projected_force_rms_kJ_mol_nm=rms,
                      max_constraint_error=error)
        report.write()
        report.write(f" OPT| {'Convergence check':<39}{'Value':>14}{'Limit':>14}{'OK':>7}")
        report.check("OPT", "RMS force", rms, tolerance, "kJ/mol/nm")
        report.check("OPT", "Constraint error", error, constraint_tolerance)
        report.value("OPT", "Final energy", f"{energy/output.KJ:.10f}", "hartree")
        if rms > tolerance or error > constraint_tolerance:
            raise RuntimeError(f"Optimization did not converge: projected RMS {rms:.6g} "
                               f"kJ/mol/nm, relative constraint error {error:.6g}")
        result["converged"] = True
        report.banner("SOLVENT OPTIMIZATION COMPLETED")
    except Exception as error:
        result["error"] = str(error)
        (out/"optimization.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        raise
    return result
