"""Validate the Amber handoff, optimize solvent and optionally run NVT."""
import os
from pathlib import Path
import sys

import numpy as np

if not __package__:      # started by file name: import the package, not the files beside this one
    sys.path[0] = str(Path(__file__).resolve().parents[2])
from house_of_monkey.caesar import DEPS, optimization, output


def check_system(system, manifest):
    if not manifest.get("solute_parameters"):
        raise ValueError("Missing verified solute parameters for A and B")
    from openmm import NonbondedForce, unit
    size = len(manifest["solute_ids"])
    split = (manifest.get("chemistry") or {}).get("split",11)
    organic = manifest.get("solvent")
    width = len(organic["elements"]) if organic else 3
    inventory = manifest["solvent_id_to_first_row"] if organic else manifest["water_id_to_oxygen_row"]
    n = size+width*len(inventory)
    if system.getNumParticles()!=n:
        raise ValueError("Particle count mismatch")
    vectors = [v.value_in_unit(unit.angstrom) for v in system.getDefaultPeriodicBoxVectors()]
    if not system.usesPeriodicBoundaryConditions() or not np.allclose(vectors,manifest["box_vectors_A"]):
        raise ValueError("Periodic box mismatch")
    forces = [f for f in system.getForces() if isinstance(f,NonbondedForce)]
    if len(forces)!=1 or forces[0].getNumParticles()!=n:
        raise ValueError("Expected one complete nonbonded force")
    terms = np.array([[q.value_in_unit(unit.elementary_charge),s.value_in_unit(unit.nanometer),
                       e.value_in_unit(unit.kilojoule_per_mole)]
                      for q,s,e in (forces[0].getParticleParameters(i) for i in range(n))])
    if not np.isfinite(terms).all() or (not manifest.get("chemistry") and np.any(terms[12,1:]<=0)):
        raise ValueError("Invalid parameters or missing sulfur Lennard-Jones terms")
    charges = terms[:,0]
    if not np.allclose([charges[:split].sum(),charges[split:size].sum()],0,atol=1e-5):
        raise ValueError("Expected two neutral fragments")
    if not np.allclose(charges[size:].reshape(-1,width).sum(1),0,atol=1e-5):
        raise ValueError("Non-neutral solvent molecule" if organic else "Non-neutral water")
    if organic:
        params = manifest["solute_parameters"]
        if params.get("solvent")!=organic["name"] or params.get("solvent_forcefield")!="GAFF":
            raise ValueError("Organic solvent parameter record mismatch")
        expected_charges = np.asarray(params["solvent_charges_e"],float)
        solvent_terms = terms[size:].reshape(-1,width,3)
        if (expected_charges.shape!=(width,) or not np.allclose(solvent_terms[:,:,0],expected_charges,rtol=0,atol=1e-5)
                or not np.allclose(solvent_terms,solvent_terms[0],rtol=0,atol=1e-5)
                or np.any(solvent_terms[:,:,1:]<0)):
            raise ValueError("Organic solvent parameters differ between molecules or charge record")
        heavy = np.array([el!="H" for el in organic["elements"]])
        if np.any(solvent_terms[:,heavy,1:]<=0):
            raise ValueError("Missing organic solvent heavy-atom Lennard-Jones parameters")
        return
    model = manifest["water_model"].lower()
    if manifest["solute_parameters"].get("water") != model:
        raise ValueError("Amber water model differs from packing manifest")
    # Match the selected three-site water model to the actual topology.
    # Sigma for zero-epsilon hydrogen sites is arbitrary in Amber.
    from openmm import app
    from pathlib import Path
    import xml.etree.ElementTree as ET
    if model not in ("tip3p", "spce"):
        raise ValueError("Unsupported water model")
    xml = ET.parse(Path(app.__file__).parent / "data" / (model+".xml"))
    expected = np.array([[float(xml.find(f"./NonbondedForce/Atom[@type='{model}-{el}']").get(key))
                          for key in ("charge", "sigma", "epsilon")] for el in "OHH"])
    water_terms = terms[size:].reshape(-1,3,3)
    if (not np.allclose(water_terms[:,:,[0,2]],expected[:,[0,2]],rtol=0,atol=1e-5)
            or not np.allclose(water_terms[:,0,1],expected[0,1],rtol=0,atol=1e-5)):
        raise ValueError("Water nonbonded parameters differ from selected model")


def trajectory(stream, sim, symbols, steps, interval, unit, log=None):
    """Stream full unwrapped NVT frames starting at the minimized geometry. log: an output.MdLog.

    stream None: only the log writes the frames. It can ask for steps between the intervals.
    """
    if type(interval) is not int or interval <= 0:
        raise ValueError("xyz_interval must be a positive integer")
    count = 0
    while True:
        state = sim.context.getState(getPositions=True, getEnergy=log is not None, enforcePeriodicBox=False)
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        if pos.shape != (len(symbols),3) or not np.isfinite(pos).all():
            raise ValueError("Invalid XYZ frame")
        time = state.getTime().value_in_unit(unit.picosecond)
        full = sim.currentStep%interval==0 or sim.currentStep>=steps
        if stream is not None and full:
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            lattice = " ".join(f"{v:.10f}" for v in box.ravel())
            stream.write(output.frame(symbols,pos,f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 '
                                      f'step={sim.currentStep} time_ps={time:.9f} units=angstrom pbc="T T T"'))
            stream.flush()
        if log is not None:
            energies = [e.value_in_unit(unit.kilojoule_per_mole) for e in (state.getPotentialEnergy(),state.getKineticEnergy())]
            log.add(sim.currentStep,time,pos,*energies)
        count += full
        remaining = steps-sim.currentStep
        if remaining <= 0:
            return count
        stop = (sim.currentStep//interval+1)*interval
        if log is not None:
            stop = min(stop,log.next_step(sim.currentStep) or stop)
        sim.step(min(stop-sim.currentStep,remaining))


def read_optimized_configuration(source, symbols, packed, fixed_count, box):
    """Validate a saved converged geometry against its original mapped system."""
    import hashlib
    import json
    import re
    from pathlib import Path
    source = Path(source)
    report = json.loads(source.with_name("optimization.json").read_text(encoding="utf8"))
    if not report.get("converged") or report.get("configuration") != source.name:
        raise ValueError("MD restart requires a saved converged optimized.xyz")
    raw = source.read_bytes()
    digest = report.get("configuration_sha256")
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Changed optimized configuration")
    lines = raw.decode("ascii").splitlines()
    rows = [line.split() for line in lines[2:]]
    if (int(lines[0]) != len(symbols) or len(rows) != len(symbols)
            or any(len(row)!=4 for row in rows) or [row[0] for row in rows]!=list(symbols)):
        raise ValueError("Optimized configuration atom order or count differs")
    match = re.search(r'Lattice="([^"]+)"',lines[1])
    if match is None:
        raise ValueError("Optimized configuration lacks periodic box")
    vectors = np.array(match.group(1).split(),float).reshape(3,3)
    if not np.allclose(vectors,box,rtol=0,atol=1e-8):
        raise ValueError("Optimized configuration periodic box differs")
    xyz = np.array([row[1:] for row in rows],float)
    if not np.isfinite(xyz).all() or not np.allclose(xyz[:fixed_count],packed[:fixed_count],rtol=0,atol=1e-7):
        raise ValueError("Optimized configuration has invalid coordinates or moved solutes")
    return xyz


def check_parameter_files(folder, params, packed):
    """Verify the original Amber handoff, including digests in new records."""
    import hashlib
    if hashlib.sha256(packed).hexdigest()!=params["packed_sha256"]:
        raise ValueError("Changed packed coordinates")
    digests=params.get("amber_sha256",{})
    for name in ("system.prmtop","system.inpcrd"):
        path=folder/name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty saved Amber file: {name}")
        if name in digests and hashlib.sha256(path.read_bytes()).hexdigest()!=digests[name]:
            raise ValueError(f"Changed saved Amber file: {name}")


def start(folder, steps=0, xyz_interval=50, *, optimize_only=False, md_only=False,
          initial_configuration=None,
          optimization_force_tolerance=optimization.DEFAULT_FORCE_TOLERANCE,
          optimization_max_iterations=optimization.DEFAULT_MAX_ITERATIONS):
    """Validate, optimize, and optionally continue into fixed-solute NVT."""
    optimization.validate_options(optimization_force_tolerance,optimization_max_iterations)
    if (type(steps) is not int or steps < 0 or (optimize_only and steps)
            or (md_only and (not steps or optimize_only)) or (initial_configuration is not None and not md_only)):
        raise ValueError("Invalid NVT steps or starting configuration for selected stage")
    if type(xyz_interval) is not int or xyz_interval <= 0:
        raise ValueError("xyz_interval must be a positive integer")
    import hashlib
    import json
    from uuid import uuid4
    sys.path.insert(0,str(DEPS))
    import openmm as mm
    from openmm import app,unit
    run = folder.parent
    meta = json.loads((run/"manifest.json").read_text())
    params = json.loads((folder/"parameters.json").read_text())
    rows_of_region = output.region(meta)      # a wrong atom number stops here, before any calculation
    packed = (run/"packed.xyz").read_bytes()
    check_parameter_files(folder,params,packed)
    rows = [l.split() for l in packed.decode().splitlines()[2:]]
    top = app.AmberPrmtopFile(str(folder/"system.prmtop"))
    coords = app.AmberInpcrdFile(str(folder/"system.inpcrd"))
    xyz = np.array([r[1:] for r in rows],float)
    atoms = list(top.topology.atoms())
    if [a.element.symbol for a in atoms]!=[r[0] for r in rows]:
        raise ValueError("Amber atom order mismatch")
    delta = coords.positions.value_in_unit(unit.angstrom)-xyz
    half = np.diag(meta["box_vectors_A"])/2
    if not any(np.allclose(delta,shift,rtol=0,atol=.001) for shift in (0,half)):
        raise ValueError("Amber coordinate mapping mismatch")
    size = len(meta["solute_ids"])
    edges = {tuple(sorted((a.index+1,b.index+1))) for a,b in top.topology.bonds()}
    solute_edges = {edge for edge in edges if edge[0]<=size}
    if solute_edges != {tuple(e) for e in meta["solute_edges"]}:
        raise ValueError("Amber solute bonds differ")
    organic = meta.get("solvent")
    solvent_elements = organic["elements"] if organic else list("OHH")
    width = len(solvent_elements)
    inventory = meta["solvent_id_to_first_row"] if organic else meta["water_id_to_oxygen_row"]
    first_rows = sorted(inventory.values())
    if (first_rows != list(range(size+1,len(atoms)+1,width))
            or [a.element.symbol for a in atoms[size:]] != solvent_elements*len(first_rows)):
        raise ValueError("Invalid solvent molecule row mapping")
    local_edges = {(min(i,j)-1,max(i,j)-1) for i,j,_ in organic["orders"]} if organic else {(0,1),(0,2)}
    solvent_edges = {(row+i,row+j) for row in first_rows for i,j in local_edges}
    if edges-solute_edges != solvent_edges:
        raise ValueError("Amber solvent bonds differ from mapped molecules")
    system = top.createSystem(nonbondedMethod=app.PME,nonbondedCutoff=1*unit.nanometer,
                              constraints=None,rigidWater=not bool(organic),removeCMMotion=False)
    meta["solute_parameters"] = params
    check_system(system,meta)
    print("Verified mapped topology:",len(atoms),"particles",flush=True)
    if not steps and not optimize_only:
        return
    symbols = [r[0] for r in rows]
    starting_xyz = xyz
    if initial_configuration is not None:
        source = Path(initial_configuration).resolve()
        if source.parent.parent != folder.resolve():
            raise ValueError("Optimized configuration must belong to the selected Amber topology")
        starting_xyz = read_optimized_configuration(source,symbols,xyz,size,meta["box_vectors_A"])
    prefix = "optimize_" if optimize_only else ("md_" if md_only else "relax_")
    out = folder/(prefix+uuid4().hex[:10])
    out.mkdir()
    print("MD output:" if md_only else "Optimization output:",out,flush=True)
    with output.to_file(out/"cage.out"):
        for i in range(size):
            system.setParticleMass(i,0)
        seed = int(meta["settings"]["seed"])%2147483646+1
        integrator = mm.LangevinMiddleIntegrator(298.15*unit.kelvin,1/unit.picosecond,0.001*unit.picoseconds)
        integrator.setRandomNumberSeed(seed)
        # The PME grid part ignores "Threads"; it reads this once, at the first context of the process.
        os.environ["OPENMM_CPU_THREADS"] = "2"
        sim = app.Simulation(top.topology,system,integrator,mm.Platform.getPlatformByName("CPU"),{"Threads":"2"})
        sim.context.setPositions(starting_xyz*unit.angstrom)
        def record(label):
            state = sim.context.getState(getEnergy=True,getPositions=True,getVelocities=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            if not np.isfinite(energy) or not np.isfinite(pos).all() or not np.allclose(pos[:size],xyz[:size]):
                raise ValueError("Invalid energy, coordinates or solute movement")
            output.REPORT.value("ENERGY",label,f"{energy/output.KJ:.10f}","hartree")
            return energy

        data = dict(seed=seed,steps=steps,dt_fs=1,temperature_K=298.15,ensemble="fixed-solute NVT",
                    equilibrated=False)
        if md_only:
            # Enforce rigid-water geometry before assigning velocities; no energy optimization.
            if not organic:
                sim.context.applyConstraints(integrator.getConstraintTolerance())
            data.update(calculation="md",initial=record("Initial potential energy"),initial_configuration="initial.xyz",
                        source_configuration=str(initial_configuration) if initial_configuration else "packed.xyz")
            with (out/"initial.xyz").open("w",encoding="ascii",newline="\n") as stream:
                trajectory(stream,sim,symbols,0,xyz_interval,unit)
            (out/"system.xml").write_text(mm.XmlSerializer.serialize(system))
        else:
            optimized = optimization.optimize(sim,out,size,optimization_force_tolerance,optimization_max_iterations,
                                              rigid_water=not bool(organic))
            # Publish the converged first configuration before any dynamics or velocities.
            with (out/"optimized.xyz").open("w",encoding="ascii",newline="\n") as stream:
                trajectory(stream,sim,symbols,0,xyz_interval,unit)
            sim.saveState(str(out/"optimized_state.xml"))
            (out/"system.xml").write_text(mm.XmlSerializer.serialize(system))
            optimized.update(configuration="optimized.xyz",state="optimized_state.xml",system="system.xml",
                             configuration_sha256=hashlib.sha256((out/"optimized.xyz").read_bytes()).hexdigest())
            (out/"optimization.json").write_text(json.dumps(optimized,indent=2),encoding="utf8")
            if optimize_only:
                return out
            data.update(initial=optimized["initial_energy_kJ_mol"],minimized=optimized["final_energy_kJ_mol"],
                        optimization="optimization.json",initial_configuration="optimized.xyz")
        sim.context.setVelocitiesToTemperature(298.15*unit.kelvin,seed)
        sim.reporters.append(app.StateDataReporter(str(out/"nvt.csv"),min(50,steps),
                             step=True,potentialEnergy=True,temperature=True))
        name = output.md_file()
        log = output.MdLog(out,symbols,size,output.degrees_of_freedom(system),rows=rows_of_region,interval=xyz_interval)
        frames = trajectory(None,sim,symbols,steps,xyz_interval,unit,log)
        log.finish(meta["box_vectors_A"])
        data.update(trajectory=name,xyz_interval=xyz_interval,xyz_frames=frames if name else 0)
        if name:
            output.REPORT.value("MD",f"Frames in {name}",frames)
        data["final"] = record("Final potential energy")
        sim.saveState(str(out/"state.xml"))
        (out/"summary.json").write_text(json.dumps(data,indent=2))
        print(out)
        return out


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--steps",type=int,default=0)
    parser.add_argument("--xyz-interval",type=int,default=50)
    parser.add_argument("--optimize",action="store_true",help="Stop after converged solvent optimization")
    parser.add_argument("--md-only",action="store_true",help="Run NVT without geometry optimization")
    parser.add_argument("--initial-configuration",type=Path,help="Saved optimized.xyz under this Amber folder")
    parser.add_argument("--optimization-force-tolerance",type=float,default=optimization.DEFAULT_FORCE_TOLERANCE)
    parser.add_argument("--optimization-max-iterations",type=int,default=optimization.DEFAULT_MAX_ITERATIONS)
    args = parser.parse_args()
    start(args.folder,args.steps,args.xyz_interval,optimize_only=args.optimize,md_only=args.md_only,
          initial_configuration=args.initial_configuration,
          optimization_force_tolerance=args.optimization_force_tolerance,
          optimization_max_iterations=args.optimization_max_iterations)
