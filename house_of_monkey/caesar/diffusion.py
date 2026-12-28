"""Encounter study E1: diffusion of A alone and B alone in one periodic solvent box.

The other solute is kept in the topology with its nonbonded interactions switched
off, so both measurements use the same box, solvent count and force field.

    python -m house_of_monkey.caesar.diffusion run <amber_folder> --ns 1 --replicas 4 --jobs 4
    python -m house_of_monkey.caesar.diffusion analyse <diffusion_folder>
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

if not __package__:      # started by file name: import the package, not the files beside this one
    sys.path[0] = str(Path(__file__).resolve().parents[2])
from house_of_monkey.caesar import DEPS, output
from house_of_monkey.common.messages import advise

DT_PS = 0.001
FRAME_STEPS = 200          # one saved frame every 0.2 ps
CHUNK_FRAMES = 50          # checkpoint every 10 ps
FIT_PS = (10., 100.)       # lag window for the MSD slope
XI = 2.837297              # cubic-box constant, Yeh and Hummer (2004)


def msd(x):
    """Mean squared displacement for every lag, averaged over time origins (FFT)."""
    x = np.asarray(x, float)
    n = len(x)
    f = np.fft.rfft(x, 2*n, axis=0)
    corr = np.fft.irfft(np.abs(f)**2, 2*n, axis=0)[:n].sum(axis=1)
    sq = (x**2).sum(axis=1)
    csum = np.concatenate(([0.], np.cumsum(sq)))
    lag = np.arange(n)
    total = (csum[n]-csum[lag]) + csum[n-lag]
    return (total-2*corr)/(n-lag)


def slope_D(curve, frame_ps, window=FIT_PS):
    """Diffusion coefficient in 1e-9 m2/s from an MSD in A^2 (1 A^2/ps = 1e-8 m2/s)."""
    t = np.arange(len(curve))*frame_ps
    use = (t>=window[0]) & (t<=window[1])
    if use.sum()<3:
        raise ValueError("Trajectory too short for the MSD fit window")
    return 10*np.polyfit(t[use], np.asarray(curve)[use], 1)[0]/6


def finite_size(temperature, viscosity_mPas, edge_A):
    """Yeh-Hummer correction to add to a periodic-box D, in 1e-9 m2/s."""
    return 1e9*XI*1.380649e-23*temperature/(6*np.pi*viscosity_mPas*1e-3*edge_A*1e-10)


def check_length(ns):
    """A shorter run has almost no time origins at the longest lags of the fit."""
    least = 2*FIT_PS[1]/1000
    if ns < least:
        raise advise(ValueError(f"{ns:g} ns per replica is too short for the MSD fit window of "
                                f"{FIT_PS[0]:g} to {FIT_PS[1]:g} ps"),
                     "D needs a trajectory at least twice as long as the longest lag.",
                     [f"Use --ns {least:g} or more, in a new --name."], f"--ns {least:g}")


def check_box(folder):
    meta = json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))
    if not (meta.get("solvent") and meta.get("chemistry")):
        raise advise(ValueError(f"{folder.parent.name} is not an organic-solvent box of an XYZ complex"),
                     "The diffusion study needs an organic solvent and the mapped A and B molecules.",
                     ["Build the box from A+B.xyz with an organic solvent, then run PARAM."],
                     "! USER Sol(Ethanol) PARAM")
    return meta


def ghost(system, indices):
    """Switch off interactions between the selected molecule and everything else."""
    from openmm import NonbondedForce
    forces = [f for f in system.getForces() if isinstance(f, NonbondedForce)]
    if len(forces)!=1:
        raise ValueError("Expected one nonbonded force")
    for i in indices:
        _, sigma, _ = forces[0].getParticleParameters(i)
        forces[0].setParticleParameters(i, 0., sigma, 0.)


def load(folder, target):
    sys.path.insert(0, str(DEPS))
    from openmm import app, unit
    meta = check_box(folder)
    size, split = len(meta["solute_ids"]), meta["chemistry"]["split"]
    top = app.AmberPrmtopFile(str(folder/"system.prmtop"))
    system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1*unit.nanometer,
                              constraints=None, removeCMMotion=True)
    ghost(system, range(split, size) if target=="A" else range(split))
    rows = (folder.parent/"packed.xyz").read_text().splitlines()[2:]
    xyz = np.array([r.split()[1:4] for r in rows], float)/10
    width = len(meta["solvent"]["elements"])
    starts = [0, split, *range(size, len(xyz), width)]
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(len(xyz))])
    return meta, top, system, xyz, masses, np.array(starts), size


def centers(x, masses, starts):
    return np.add.reduceat(x*masses[:,None], starts)/np.add.reduceat(masses, starts)[:,None]


def save(path, data):
    """Write a whole file or nothing: a kill leaves the previous version in place."""
    temp = path.with_name(path.name+".tmp")
    with temp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for _ in range(50):      # Windows refuses while another program is reading the file
        try:
            return os.replace(temp, path)
        except PermissionError:
            time.sleep(.1)
    os.replace(temp, path)


@contextmanager
def only_one(path):
    """Refuse a job that another process is running. The system frees the lock when a process ends."""
    with open(path, "a+b") as f:
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"{path.stem} is already running in another process. "
                             "Wait for it or stop it, then run again.")
        try:
            yield
        finally:
            if os.name=="nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


POS_EVERY = 5              # saved frames per trajectory frame: 1 ps


def cut_trajectory(path, last_step):
    """Keep the complete frames up to last_step, read from " i = step" of every frame.

    The file can begin later than step 0 (Print Low before), so frames cannot be counted by size.
    """
    if not path.exists():
        return
    size = 0
    with path.open("rb") as f:
        while atoms := f.readline():
            title = f.readline()
            if not title.endswith(b"\n") or int(title.split()[2].rstrip(b",")) > last_step:
                break
            if not [f.readline() for _ in range(int(atoms))][-1].endswith(b"\n"):
                break
            size = f.tell()
    cut(path, size)


def cut(record, size):
    """Drop frames written after the last checkpoint. Never lengthen a damaged file."""
    if record.stat().st_size<size:
        raise ValueError(f"{record.name} is shorter than its saved progress; it is damaged or incomplete")
    with record.open("r+b") as f:
        f.truncate(size)


def context(system, integrator, threads):
    import openmm as mm
    # The PME grid part ignores "Threads"; it reads this once, at the first context of the process.
    os.environ["OPENMM_CPU_THREADS"] = str(threads)
    return mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"), {"Threads":str(threads)})


def equilibrate(folder, out, target, temperature, npt_ps, threads):
    """Minimize, 20 ps NVT, then constant pressure. Save a frame at the mean volume."""
    done = out/f"equil_{target}.npz"
    if done.exists():
        return
    meta, top, system, xyz, masses, starts, size = load(folder, target)
    import openmm as mm
    from openmm import unit
    barostat = mm.MonteCarloBarostat(1*unit.atmosphere, temperature*unit.kelvin, 0)
    barostat.setRandomNumberSeed(11)
    system.addForce(barostat)
    integ = mm.LangevinMiddleIntegrator(temperature, 1, DT_PS)
    integ.setRandomNumberSeed(11)
    ctx = context(system, integ, threads)
    ctx.setPositions(xyz)
    mm.LocalEnergyMinimizer.minimize(ctx, 10, 2000)
    ctx.setVelocitiesToTemperature(temperature, 11)
    integ.step(20000)
    barostat.setFrequency(25)  # takes effect when the context is reinitialized
    ctx.reinitialize(preserveState=True)
    edges = []
    for _ in range(int(npt_ps)):
        integ.step(1000)
        box = ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        edges.append(float(box[0][0]))
    half = np.array(edges[len(edges)//2:])
    edge = float(np.cbrt(np.mean(half**3)))
    x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite coordinates after equilibration")
    # Move whole molecules to the mean box; internal geometry is unchanged.
    com = centers(x, masses, starts)
    counts = np.diff(np.append(starts, len(x)))
    x = x+np.repeat(com*(edge/edges[-1]-1), counts, axis=0)
    real = masses.sum()-(masses[starts[1]:size].sum() if target=="A" else masses[:starts[1]].sum())
    density = real*1.66053907e-24/(edge*1e-7)**3
    blocks = [float(np.mean(b)) for b in np.array_split(np.array(edges), 4)]
    (out/f"equil_{target}.json").write_text(json.dumps(dict(
        target=target, temperature_K=temperature, npt_ps=npt_ps, edge_A=10*edge,
        edge_quarter_means_A=[10*b for b in blocks], density_g_ml=density), indent=2), encoding="utf8")
    buffer = io.BytesIO()
    np.savez(buffer, x=x, edge=edge)
    save(done, buffer.getvalue())     # its existence marks the stage as finished
    output.REPORT.value("MD", f"{target}, box edge", f"{10*edge:.2f}", "A")
    output.REPORT.value("MD", f"{target}, density", f"{density:.4f}", "g/mL")


def replica(folder, out, target, number, temperature, ns, threads):
    """Constant-volume dynamics with a global Nose-Hoover thermostat. Resumable."""
    name = out/f"{target}_{number:02d}"
    wanted = round(ns*1000/(FRAME_STEPS*DT_PS))
    meta, top, system, _, masses, starts, size = load(folder, target)
    import openmm as mm
    from openmm import unit
    saved = np.load(out/f"equil_{target}.npz")
    box = np.eye(3)*float(saved["edge"])
    system.setDefaultPeriodicBoxVectors(*box)
    seed = 1000*(1+"AB".index(target))+number
    integ = mm.NoseHooverIntegrator(temperature, 1., DT_PS)
    ctx = context(system, integ, threads)
    record = name.with_suffix(".f32")
    progress = name.with_suffix(".json")
    # The frame count is part of the checkpoint name, so state and trajectory cannot disagree.
    checkpoint = lambda count: out/f"{name.name}.{count:07d}.chk"
    row = 3*(len(starts)+size)
    symbols = [a.element.symbol for a in top.topology.atoms()]
    part = slice(0, int(starts[1])) if target=="A" else slice(int(starts[1]), size)
    trajectory = out/f"{name.name}-pos.xyz" if output.REPORT.shows("medium") else None
    frames = 0
    if progress.exists():
        frames = json.loads(progress.read_text())["frames"]
        chk = checkpoint(frames)
        if not chk.exists():
            chk = name.with_suffix(".chk")      # runs saved before this naming
        ctx.loadCheckpoint(chk.read_bytes())
        cut(record, 4*row*frames)
        if trajectory:
            cut_trajectory(trajectory, frames*FRAME_STEPS)
    else:
        warm = mm.LangevinMiddleIntegrator(temperature, 1, DT_PS)
        warm.setRandomNumberSeed(seed)
        start = context(system, warm, threads)
        start.setPositions(saved["x"])
        mm.LocalEnergyMinimizer.minimize(start, 10, 200)
        start.setVelocitiesToTemperature(temperature, seed)
        warm.step(50000)
        state = start.getState(getPositions=True, getVelocities=True)
        ctx.setPositions(state.getPositions())
        ctx.setVelocities(state.getVelocities())
        del start
        record.write_bytes(b"")
        if trajectory:
            trajectory.write_bytes(b"")
    dof = 3*len(masses)-3
    temps = []
    clock = time.perf_counter()
    first = frames
    while frames<wanted:
        block, text = [], []
        for _ in range(min(CHUNK_FRAMES, wanted-frames)):
            integ.step(FRAME_STEPS)
            state = ctx.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
            x = 10*state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite coordinates")
            temps.append(2*state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)/(dof*.00831446))
            block.append(np.concatenate((centers(x, masses, starts), x[:size])).ravel())
            count = frames+len(block)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)/output.KJ
            if count%POS_EVERY==0:
                text.append(output.frame(symbols[part], x[part],
                                         output.step_title(count*FRAME_STEPS, energy, 1000*count*FRAME_STEPS*DT_PS)))
        with record.open("ab") as f:
            f.write(np.array(block, dtype="<f4").tobytes())
            f.flush()
            os.fsync(f.fileno())
        if trajectory:
            with trajectory.open("a", encoding="utf8", newline="\n") as f:
                f.writelines(text)
        frames += len(block)
        save(checkpoint(frames), ctx.createCheckpoint())
        rate = (frames-first)*FRAME_STEPS/(time.perf_counter()-clock)
        # This one replacement commits the block; only then drop older checkpoints.
        save(progress, json.dumps(dict(target=target, replica=number, seed=seed, frames=frames, wanted=wanted,
            frame_ps=FRAME_STEPS*DT_PS, molecules=len(starts), solute_atoms=size, steps_per_s=rate,
            mean_temperature_K=float(np.mean(temps)))).encode("utf8"))
        for old in [*out.glob(f"{name.name}.*.chk"), name.with_suffix(".chk")]:
            if old!=checkpoint(frames):
                old.unlink(missing_ok=True)
        if output.REPORT.shows("medium"):
            output.REPORT.write(f" MD| {name.name:>6} {frames*FRAME_STEPS*DT_PS:10.1f} {energy:18.8f} {temps[-1]:9.2f} {rate:9.0f}")
    if frames>first:
        title = output.final_title(name.name, energy, lattice=10*box, Time_fs=f"{1000*frames*FRAME_STEPS*DT_PS:.3f}")
        (out/f"{name.name}-last.xyz").write_text(output.frame(symbols, x, title), encoding="utf8")
    output.REPORT.value("MD", f"{name.name}, saved frames", frames)


def analyse(out, viscosity=None):
    """Report D with standard errors over independent replicas."""
    settings = json.loads((out/"settings.json").read_text(encoding="utf8"))
    T = settings["temperature_K"]
    check_length(settings["ns"])
    left_out = []
    result = dict(temperature_K=T, fit_window_ps=FIT_PS, unit="1e-9 m2/s", viscosity_mPas=viscosity)
    solvent = []
    def summary(values):
        v = np.array(values)
        return dict(mean=float(v.mean()), standard_error=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else None,
                    replicas=[float(i) for i in v])
    for column, target in enumerate("AB"):
        equil = json.loads((out/f"equil_{target}.json").read_text(encoding="utf8"))
        values = []
        names = {p.stem for p in out.glob(f"{target}_*.f32")}
        names |= {f"{target}_{i:02d}" for i in range(1, settings.get("replicas", 0)+1)}
        for name in sorted(names):
            path = out/f"{name}.f32"
            record = path.with_suffix(".json")
            info = json.loads(record.read_text(encoding="utf8")) if record.exists() else None
            # Records of older versions have no "wanted": it follows from the settings.
            if not (info and path.exists()
                    and info["frames"]==info.get("wanted", round(settings["ns"]*1000/info["frame_ps"]))):
                left_out.append(name)
                continue
            n = info["molecules"]
            data = np.fromfile(path, dtype="<f4", count=3*(n+info["solute_atoms"])*info["frames"])
            com = data.reshape(info["frames"], -1, 3)[:,:n].astype(float)
            values.append(slope_D(msd(com[:,column]), info["frame_ps"]))
            solvent.append(slope_D(np.mean([msd(com[:,k]) for k in range(2, n)], axis=0), info["frame_ps"]))
        if not values:
            raise advise(ValueError(f"No complete replica of {target} in {out}"),
                         "A stopped or running replica has fewer frames than the study asks for.",
                         ["Repeat the run command; finished replicas are kept and the others continue."])
        correction = finite_size(T, viscosity, equil["edge_A"]) if viscosity else None
        result[target] = dict(D_box=summary(values), box_correction=correction,
                              density_g_ml=equil["density_g_ml"], edge_A=equil["edge_A"])
        if viscosity:
            result[target]["D_corrected"] = result[target]["D_box"]["mean"]+correction
    result["solvent"] = dict(D_box=summary(solvent), box_correction=correction)
    result["left_out"] = left_out
    if left_out:
        output.REPORT.warning(f"Not complete, left out of D: {', '.join(left_out)}")
    (out/"diffusion.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    report = output.REPORT
    report.section("DIFFUSION COEFFICIENTS [1e-9 m2/s]")
    table = report.table("RESULT", [("Molecule", ">10s"), ("D (box)", "10.4f"), ("Std. error", "10.4f"),
                                    ("Box corr.", "10.4f"), ("D corrected", "11.4f")])
    for target in ("A", "B", "solvent"):
        value, shift = result[target]["D_box"], result[target]["box_correction"]
        table.row(target, value["mean"], value["standard_error"], shift, None if shift is None else value["mean"]+shift)
    return result


def run(folder, args):
    check_box(folder)
    out = folder/args.name
    out.mkdir(exist_ok=True)
    settings = dict(temperature_K=args.temperature, ns=args.ns, replicas=args.replicas, npt_ps=args.npt_ps,
                    dt_ps=DT_PS, ensemble="NVT, Nose-Hoover chain, 1/ps", packed_from=folder.parent.name)
    record = out/"settings.json"
    if record.exists() and json.loads(record.read_text(encoding="utf8"))!=settings:
        error = ValueError(f"{out} holds a run with different settings. Choose another --name")
        error.cause = "A study folder continues only with the settings it was started with."
        error.suggestions = ["Use a new --name for the new settings.", "Or repeat the old ones, listed in settings.json."]
        error.example = ""
        raise error
    save(record, json.dumps(settings, indent=2).encode("utf8"))
    def launch(stage, target, number=0):
        cmd = [sys.executable, "-B", __file__, stage, str(folder), "--name", args.name, "--target", target,
               "--number", str(number), "--temperature", str(args.temperature), "--ns", str(args.ns),
               "--npt-ps", str(args.npt_ps), "--threads", str(args.threads), "--print", output.level()]
        subprocess.run(cmd, check=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda t: launch("equilibrate", t), "AB"))
        jobs = [(t, i) for i in range(1, args.replicas+1) for t in "AB"]
        output.REPORT.section("CONSTANT-VOLUME DYNAMICS")
        if output.REPORT.shows("medium"):
            output.REPORT.write(" MD|    Run  Time [ps]         E pot [Eh]  Temp [K]   Steps/s")
        list(pool.map(lambda j: launch("replica", *j), jobs))
    analyse(out, args.viscosity)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("stage", choices=("run","equilibrate","replica","analyse"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("--name", default="diffusion_298K")
    cli.add_argument("--temperature", type=float, default=298.15)
    cli.add_argument("--ns", type=float, default=1.)
    cli.add_argument("--npt-ps", type=int, default=200)
    cli.add_argument("--replicas", type=int, default=4)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--viscosity", type=float, help="Solvent viscosity in mPa s for the box-size correction")
    cli.add_argument("--target", choices=("A","B"))
    cli.add_argument("--number", type=int, default=1)
    cli.add_argument("--print", type=output.level_name, default="medium", help="low, medium or high")
    args = cli.parse_args()
    output.set_level(args.print)
    folder = args.folder.resolve()
    if args.stage in ("run","replica"):
        check_length(args.ns)
    if args.stage=="analyse":
        analyse(folder, args.viscosity)
    elif args.stage=="run":
        run(folder, args)
    elif args.stage=="equilibrate":
        with only_one(folder/args.name/f"equil_{args.target}.lock"):
            equilibrate(folder, folder/args.name, args.target, args.temperature, args.npt_ps, args.threads)
    else:
        with only_one(folder/args.name/f"{args.target}_{args.number:02d}.lock"):
            replica(folder, folder/args.name, args.target, args.number, args.temperature, args.ns, args.threads)


if __name__=="__main__":
    main()
