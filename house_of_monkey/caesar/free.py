"""Caesar module, free motion (E2): which A·B shape forms, and how fast. Nothing is pulled.

    python -m house_of_monkey.caesar.free <amber_folder> --system <pair folder> --out <run> --runs 200

Every run starts with B at a random direction and orientation around A, relaxes the
solvent with both solutes held, then releases everything. A run ends when a known
shape lasts for --hold-ps, when B passes --escape, or at --max-ps.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

if not __package__:      # started by file name: import the package, not the files beside this one
    sys.path[0] = str(Path(__file__).resolve().parents[2])
from house_of_monkey.caesar import DEPS, output, shapes as S
from house_of_monkey.common.messages import Problem, advise

sys.path.insert(0, str(DEPS))

DT_PS = 0.001
FRAME_PS = 0.1
# A start is damaged if solvent is stuck on a solute after minimization (sound starts: 0.04 A and 1.6 A).
MAX_STRETCH_A = 0.15
MIN_CONTACT_A = 1.2
OVERLAP_A = 2.0    # solvent this close to B is moved away when a start is damaged
STARTS = 20        # attempts before a run fails


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q*np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def place(x, masses, split, distance, heavy, rng, clearance=S.CONTACT_A+0.5, tries=2000):
    """Move B to a random direction and orientation at the given A-B mass-center distance."""
    com = lambda part: np.average(x[part], axis=0, weights=masses[part])
    a, b = slice(0, split), slice(split, len(x))
    ca, cb = com(a), com(b)
    for _ in range(tries):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        out = x.copy()
        out[b] = (x[b]-cb) @ random_rotation(rng) + ca + distance*direction
        if S.contact_distance(out, split, heavy) > clearance:
            return out
    raise ValueError(f"Cannot place B {distance} A from A without contact; increase --start")


def nearest_image(x, masses, split, edge):
    """Put B in the periodic copy closest to A. Each molecule is already whole."""
    d = (np.average(x[split:], axis=0, weights=masses[split:])
         - np.average(x[:split], axis=0, weights=masses[:split]))
    x = x.copy()
    x[split:] -= edge*np.rint(d/edge)
    return x, float(np.linalg.norm(d-edge*np.rint(d/edge)))


class Watch:
    """Stop rules, applied to one classified frame at a time."""

    def __init__(self, hold_ps, escape_A, frame_ps=FRAME_PS):
        self.need = max(1, round(hold_ps/frame_ps))
        self.escape, self.frame_ps = escape_A, frame_ps
        self.label, self.count, self.frames = "apart", 0, 0
        self.first_contact = None

    def add(self, label, separation):
        """Return 'formed', 'escaped' or None."""
        self.frames += 1
        if label != "apart" and self.first_contact is None:
            self.first_contact = (self.frames*self.frame_ps, label)
        self.count = self.count+1 if label == self.label else 1
        self.label = label
        if label not in ("apart", "other") and self.count >= self.need:
            return "formed"
        return "escaped" if separation > self.escape else None

    def notes(self):
        """More entries for the result of the run."""
        return {}


def load(folder, solvent_mass):
    from openmm import app, unit
    meta = json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))
    size, split = len(meta["solute_ids"]), meta["chemistry"]["split"]
    top = app.AmberPrmtopFile(str(folder/"system.prmtop"))
    system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1*unit.nanometer,
                              constraints=None, removeCMMotion=True)
    rows = [r.split() for r in (folder.parent/"packed.xyz").read_text().splitlines()[2:]]
    xyz = np.array([r[1:4] for r in rows], float)/10
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(len(rows))])
    # Heavier solvent slows diffusion without changing equilibrium populations.
    for i in range(size, len(rows)):
        system.setParticleMass(i, masses[i]*solvent_mass)
    return system, xyz, masses, size, split, [r[0] for r in rows]


def context(system, integrator, threads):
    import openmm as mm
    # The PME grid part ignores "Threads"; it reads this once, at the first context of the process.
    os.environ["OPENMM_CPU_THREADS"] = str(threads)
    return mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"), {"Threads": str(threads)})


def positions(ctx):
    from openmm import unit
    x = ctx.getState(getPositions=True, enforcePeriodicBox=False).getPositions(asNumpy=True)
    x = x.value_in_unit(unit.nanometer)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite coordinates")
    return x


def bond_list(system):
    """Atom pairs and rest lengths (A) of all bonds."""
    import openmm as mm
    from openmm import unit
    force = next(f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce))
    rows = [force.getBondParameters(i) for i in range(force.getNumBonds())]
    return np.array([r[:2] for r in rows], int), np.array([10*r[2].value_in_unit(unit.nanometer) for r in rows])


def find_rings(pairs, size, largest=8):
    """Smallest ring through each solute bond, as ordered atom lists."""
    near = {i: set() for i in range(size)}
    for i, j in pairs[pairs.max(axis=1) < size].tolist():
        near[i].add(j)
        near[j].add(i)
    rings = {}
    for i in near:
        for j in near[i]:
            paths, seen = [[i]], {i}
            while paths and len(paths[0]) < largest:
                paths = [p+[k] for p in paths for k in sorted(near[p[-1]]-seen) if (p[-1], k) != (i, j)]
                seen.update(p[-1] for p in paths)
                closed = next((p for p in paths if p[-1] == j), None)
                if closed:
                    rings[frozenset(closed)] = closed
                    break
    return list(rings.values())


def threaded(x, pairs, rings, edge):
    """True if a bond of `pairs` passes through a ring (A, cubic box)."""
    for ring in rings:
        center = x[ring].mean(axis=0)
        p = x[pairs[:, 0]]-center
        shift = edge*np.rint(p/edge)
        p, q = p-shift, x[pairs[:, 1]]-center-shift
        close = np.linalg.norm(p, axis=1) < 6
        for a, b in zip(p[close], q[close]):
            for u, v in zip(x[ring]-center, x[ring[1:]+ring[:1]]-center):
                m = np.array([u, v, a-b]).T       # center + s*u + t*v = a + w*(b-a)
                if abs(np.linalg.det(m)) > 1e-9:
                    s, t, w = np.linalg.solve(m, a)
                    if s >= 0 and t >= 0 and s+t <= 1 and 0 <= w <= 1:
                        return True
    return False


def distances(a, b, edge):
    d = a[:, None]-b[None]
    return np.linalg.norm(d-edge*np.rint(d/edge), axis=2)


def solvent_rings(pairs, size, width, atoms):
    """Rings of all solvent molecules, from the bonds of the first one."""
    first = pairs[((pairs >= size) & (pairs < size+width)).all(axis=1)]-size
    template = find_rings(first, width) if len(first) else []
    return [[start+i for i in ring] for start in range(size, atoms, width) for ring in template]


def damage(x, size, bonds, rings, edge, relaxed=True, solvent_ring_list=()):
    """Why this start (A) must not be used, or ''. Bond lengths are checked only right after minimization."""
    pairs, rest = bonds
    solute_bonds = pairs[pairs.max(axis=1) < size]
    solvent = pairs.min(axis=1) >= size
    pairs, rest = pairs[solvent], rest[solvent]
    stretch = np.abs(np.linalg.norm(x[pairs[:, 0]]-x[pairs[:, 1]], axis=1)-rest).max()
    if relaxed and stretch > MAX_STRETCH_A:
        return f"a solvent bond is stretched by {stretch:.2f} A"
    contact = distances(x[:size], x[size:], edge).min()
    if contact < MIN_CONTACT_A:
        return f"solvent is {contact:.2f} A from a solute"
    if threaded(x, pairs, rings, edge):
        return "a solvent bond passes through a ring"
    return "a solute bond passes through a solvent ring" if threaded(x, solute_bonds, solvent_ring_list, edge) else ""


def clear_solvent(x, split, size, width, hole, edge, rng, tries=400):
    """Move whole solvent molecules that overlap B to free space (A), mostly where B was before (`hole`).

    Solvent close to A is its normal shell and stays. The solutes stay where they are: drawing a new pose instead would select against poses that face solvent.
    """
    x = x.copy()
    near = distances(x[split:size], x[size:], edge).min(axis=0).reshape(-1, width).min(axis=1)
    for first in size+width*np.flatnonzero(near < OVERLAP_A):
        own = slice(first, first+width)
        shape = x[own]-x[own].mean(axis=0)
        others = np.delete(x, np.arange(first, first+width), axis=0)
        best = -1.
        for i in range(tries):
            center = rng.uniform(0, edge, 3) if i % 4 == 0 else hole[rng.integers(len(hole))]+rng.normal(size=3)
            trial = shape @ random_rotation(rng)+center
            room = distances(trial, others, edge).min()
            if room > best:
                best, x[own] = room, trial
    return x


def equilibrate(folder, out, args):
    """Constant pressure with A and B free, then keep a frame at the mean box size."""
    import openmm as mm
    from openmm import unit
    system, xyz, masses, size, split, _ = load(folder, args.solvent_mass)
    barostat = mm.MonteCarloBarostat(1*unit.atmosphere, args.temperature*unit.kelvin, 25)
    barostat.setRandomNumberSeed(11)
    integ = mm.LangevinMiddleIntegrator(args.temperature, 1, DT_PS)
    integ.setRandomNumberSeed(11)
    ctx = context(system, integ, args.threads*args.jobs)
    ctx.setPositions(xyz)
    mm.LocalEnergyMinimizer.minimize(ctx, 10, 2000)
    ctx.setVelocitiesToTemperature(args.temperature, 11)
    integ.step(10000)
    system.addForce(barostat)
    ctx.reinitialize(preserveState=True)
    edges = []
    for _ in range(int(args.npt_ps)):
        integ.step(1000)
        edges.append(float(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)[0][0]))
    edge = float(np.cbrt(np.mean(np.array(edges[len(edges)//2:])**3)))
    x = positions(ctx)
    # Rescale molecule centers to the mean box without changing internal geometry.
    meta = json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))
    width = len(meta["solvent"]["elements"])
    starts = [0, split, *range(size, len(x), width)]
    counts = np.diff([*starts, len(x)])
    com = np.add.reduceat(x*masses[:, None], starts)/np.add.reduceat(masses, starts)[:, None]
    x = x+np.repeat(com*(edge/edges[-1]-1), counts, axis=0)
    np.savez(out/"box.npz", x=x, edge=edge)
    output.REPORT.value("MD", f"Box edge after {args.npt_ps:g} ps at constant pressure", f"{10*edge:.2f}", "A")


def settle(system, x, size, split, width, edge, hole, rng, seed, temperature, settle_ps, threads):
    """Relax the solvent with both solutes held, until no solvent is damaged.

    x, edge: nm. hole: where the B atoms were before (A), the free space for molecules that B overlaps.
    Returns the settled coordinates and the number of attempts.
    """
    import openmm as mm
    # Hold both solutes while the solvent moves out of the way.
    held = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for i in range(size):
        held.setParticleMass(i, 0)
    for i in reversed(range(held.getNumForces())):
        if isinstance(held.getForce(i), mm.CMMotionRemover):
            held.removeForce(i)
    integ = mm.LangevinMiddleIntegrator(temperature, 1, DT_PS)
    integ.setRandomNumberSeed(seed)
    ctx = context(held, integ, threads)
    bonds = bond_list(system)
    rings = find_rings(bonds[0], size)
    other = solvent_rings(bonds[0], size, width, len(x))
    placed = x
    for starts in range(1, STARTS+1):
        ctx.setPositions(x)
        mm.LocalEnergyMinimizer.minimize(ctx, 10, 1000)
        problem = damage(10*positions(ctx), size, bonds, rings, 10*edge, solvent_ring_list=other)
        if not problem:
            ctx.setVelocitiesToTemperature(temperature, seed)
            integ.step(round(settle_ps/DT_PS))
            x = positions(ctx)
            problem = damage(10*x, size, bonds, rings, 10*edge, relaxed=False, solvent_ring_list=other)
        if not problem:
            break
        x = clear_solvent(10*placed, split, size, width, hole, 10*edge, rng)/10
    else:
        raise ValueError(f"No sound start in {STARTS} attempts: {problem}")
    del ctx, integ

    return x, starts


def one_run(folder, out, args, number, watch=None, extra=None):
    """One run, also of other modes. watch: a stop rule other than Watch. extra(masses, split, size): a force for the free part."""
    import openmm as mm
    output.configure(args.print, vars(args))
    system, _, masses, size, split, symbols = load(folder, args.solvent_mass)
    saved = np.load(out/"box.npz")
    edge = float(saved["edge"])
    system.setDefaultPeriodicBoxVectors(*(np.eye(3)*edge))
    rng = np.random.default_rng([args.seed, number])
    seed = int(rng.integers(1, 2**31-1))
    elements = symbols[:size]
    heavy = S.heavy_atoms(elements)
    shapes = S.load_shapes(args.system, elements, split, args.mirror)

    x = saved["x"].copy()
    whole, _ = nearest_image(10*x[:size], masses[:size], split, 10*edge)
    x[:size] = place(whole, masses[:size], split, args.start, heavy, rng)/10
    meta = json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))
    width = len(meta["solvent"]["elements"])
    x, starts = settle(system, x, size, split, width, edge, whole[split:], rng, seed,
                       args.temperature, args.settle_ps, args.threads)

    if extra:
        system.addForce(extra(masses, split, size))
    integ = mm.NoseHooverIntegrator(args.temperature, 1., DT_PS)
    ctx = context(system, integ, args.threads)
    ctx.setPositions(x)
    ctx.setVelocitiesToTemperature(args.temperature, seed)
    watch = watch or Watch(args.hold_ps, args.escape)
    frames, labels, outcome = [], [], None
    (out/"traj").mkdir(exist_ok=True)
    log = output.MdLog(out/"traj", symbols, size, prefix=f"run_{number:04d}-", rows=output.region(meta))

    def write():
        from openmm import unit
        now = 10*positions(ctx)
        now[:size], _ = nearest_image(now[:size], masses[:size], split, 10*edge)
        energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        log.add(len(frames)*round(FRAME_PS/DT_PS), len(frames)*FRAME_PS, now, energy)

    write()
    while outcome is None and len(frames) < round(args.max_ps/FRAME_PS):
        integ.step(round(FRAME_PS/DT_PS))
        solute, separation = nearest_image(10*positions(ctx)[:size], masses[:size], split, 10*edge)
        label = S.classify(solute, shapes, split, heavy, args.mirror)
        frames.append(solute)
        labels.append(label)
        outcome = watch.add(label, separation)
        if log.due(len(frames)*round(FRAME_PS/DT_PS)):
            write()
    write()
    log.finish(np.eye(3)*10*edge)
    name = out/"raw"/f"run_{number:04d}"
    np.array(frames, dtype="<f4").tofile(name.with_suffix(".f32"))
    name.with_suffix(".labels").write_text("\n".join(labels)+"\n")
    first = watch.first_contact or ("", "")
    result = dict(run=number, seed=seed, outcome=outcome or "timeout", shape=watch.label if outcome == "formed" else "",
                  time_ps=round(len(frames)*FRAME_PS, 3), first_contact_ps=first[0] and round(first[0], 3),
                  first_contact_shape=first[1], starts=starts)
    result.update(watch.notes())
    name.with_suffix(".json").write_text(json.dumps(result), encoding="utf8")
    return result


def summarize(out, shapes):
    """Fractions with binomial standard errors over independent runs."""
    rows = sorted((json.loads(p.read_text()) for p in (out/"raw").glob("run_*.json")), key=lambda r: r["run"])
    (out/"analysis").mkdir(exist_ok=True)
    with (out/"analysis"/"runs.csv").open("w", newline="") as f:
        # Older runs have no "starts": take the columns of all rows.
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)

    def share(count):
        if not n:
            return dict(count=count, fraction=None, standard_error=None)
        p = count/n
        return dict(count=count, fraction=p, standard_error=float(np.sqrt(p*(1-p)/n)))

    result = dict(runs=n, repaired=sum(r.get("starts", 1) > 1 for r in rows), unchecked=sum("starts" not in r for r in rows),
                  outcomes={k: share(sum(r["outcome"] == k for r in rows))
                                              for k in ("formed", "escaped", "timeout")}, shapes={})
    for shape in shapes:
        formed = [r["time_ps"] for r in rows if r["shape"] == shape.name]
        first = sum(r["first_contact_shape"] == shape.name for r in rows)
        result["shapes"][shape.name] = dict(members=shape.members, formed=share(len(formed)), first_contact=share(first),
                                            mean_time_ps=float(np.mean(formed)) if formed else None)
    result["first_contact_other"] = share(sum(r["first_contact_shape"] == "other" for r in rows))
    # Saved frames of the finished runs: every label except "apart" is A-B contact (classify).
    files = [out/"raw"/f"run_{r['run']:04d}.labels" for r in rows]
    labels = [label for p in files if p.exists() for label in p.read_text().splitlines()]
    contact = [label for label in labels if label != "apart"]
    named = sum(label != "other" for label in contact)
    result["frames"] = dict(saved=len(labels), contact=len(contact), named=named,
                            contact_fraction=len(contact)/len(labels) if labels else None,
                            named_fraction_of_contact=named/len(contact) if contact else None)
    (out/"analysis"/"shapes.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def box_advice(error, start, escape, half):
    """Distances that fit this box, from the present ones; or a box that fits the distances."""
    fits = min(escape, math.floor(0.8*half))      # the default, 14 A in a half box of 17.5 A
    near = start if 0 < start < fits else math.floor(fits*8/14)
    edge = math.ceil(2.5*max(escape, start+1))
    return advise(error, "B must start inside the escape distance, and both must fit in half the box.",
                  [f"Use these distances in this box, or keep yours in a box with an edge of at least {edge} A "
                   "(%sol Edge; a new box needs PARAM).",
                   'Another escape distance changes what "escaped" means: do not mix such runs with old ones.'],
                  f"%Caesar\n    Mode Free\n    StartDistance {near:g}\n    EscapeDistance {fits:g}\nend")


def study_warnings(result, failed):
    """What a finished study does not say: runs that failed, and no shape at all."""
    found = []
    if failed:
        found.append(Problem(f"{failed} runs failed. A failed run is not a run without formation: "
                             "report it separately.", "NaN coordinates mean a clash or an unstable start.",
                             ["The resume command above repeats only the missing runs.",
                              "The same seed can fail again in the same way; then send the run folder."]))
    n = result["runs"]
    if n and not result["outcomes"]["formed"]["count"]:
        bound = f": with 0 of {n}, the chance per run is below about {min(1, 3/n):.2g} (95 %)" if n > 3 else ""
        found.append(Problem(f"0 of {n} runs formed a shape. This does not prove that it cannot form{bound}.",
                             "Formation is rare in free motion; the runs ended by escape or by the time limit.",
                             ["More runs: the resume command with a larger --runs continues this folder.",
                              "A longer MaxTime needs a new folder. Both cost more."]))
    return found


def resume_command(folder, out, args, module="free", own=("escape", "hold_ps")):
    """The command that continues this study, with every setting of the run. monkey finds the Python with the libraries."""
    words = [f'monkey python -m house_of_monkey.caesar.{module} "{folder}" --system "{args.system}" --out "{out}"']
    words += [f"--{name.replace('_', '-')} {getattr(args, name)}" for name in (
        "runs", "max_ps", "temperature", "start", *own, "settle_ps", "npt_ps", "solvent_mass",
        "seed", "jobs", "threads", "print")]
    for key in output.KEYS:
        value = getattr(args, key)
        if value is not None:
            words.append(f"--{key.replace('_', '-')} "+(str(value).lower() if type(value) is bool else f'"{value}"'))
    return " ".join(words+["--no-mirror"]*(not args.mirror))


def solute(folder):
    """(manifest, elements of A and B, number of atoms of A) of a parameterized box."""
    meta = json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))
    size = len(meta["solute_ids"])
    rows = (folder.parent/"packed.xyz").read_text().splitlines()[2:2+size]
    return meta, [r.split()[0] for r in rows], meta["chemistry"]["split"]


def check_distances(args, half):
    if not (0 < args.start < args.escape < half):
        raise box_advice(ValueError(f"Use start < escape < half the box ({half:.1f} A)"), args.start, args.escape, half)


def run_study(args, mode=None):
    """Check the settings, open or continue the study folder and calculate. mode: FREE, or that of another module."""
    mode = mode or FREE
    output.configure(args.print, vars(args))
    folder, out = args.folder.resolve(), args.out.resolve()
    args.system = args.system.resolve()
    meta, elements, split = solute(folder)
    output.region(meta)
    if args.mirror and S.has_stereocentre(elements, meta["solute_edges"]):
        args.mirror = False
        print("A or B has a stereocentre: mirror shapes counted separately")
    shapes = S.load_shapes(args.system, elements, split, args.mirror)
    source = S.read_run(args.system) if S.is_run(args.system) else None
    if source:
        S.outside_run(args.system, out)
    half = meta["box_vectors_A"][0][0]/2
    mode.check(args, half)
    if args.runs < 1 or args.max_ps <= 0 or args.solvent_mass < 1:
        raise ValueError("runs and max-ps must be positive; solvent-mass must be at least 1")
    if not 0 < args.temperature < math.inf:
        raise ValueError(f"Temperature must be above 0 K, not {args.temperature:g}")
    report = output.REPORT
    report.section(f"CAESAR {mode.title} MOTION")
    for shape in shapes:
        report.value("RUN", f"Shape {shape.name}, poses", len(shape.members))
    report.value("RUN", f"{mode.title.capitalize()} runs", args.runs)
    report.value("RUN", "Longest time per run", f"{args.max_ps:g}", "ps")
    report.value("RUN", "Temperature", f"{args.temperature:g}", "K")
    report.value("RUN", "Factor on solvent masses", f"{args.solvent_mass:g}")
    for label, value, unit in mode.lines(args):
        report.value("RUN", label, value, unit)
    report.value("RUN", "Print level", output.level())
    if args.plan:
        return
    (out/"raw").mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(args, k) for k in ("temperature", "start", "escape", "wall", "max_ps", "hold_ps", "settle_ps",
                                              "npt_ps", "solvent_mass", "seed", "mirror") if k in args}
    settings.update(mode.fixed)
    settings.update(packed_from=folder.parent.name, shapes={s.name: s.members for s in shapes},
                    criteria=dict(contact_A=S.CONTACT_A, site_A=S.SITE_A, rmsd_A=S.RMSD_A))
    if any(s.turns for s in shapes):
        settings["criteria"]["phenyl_turn"] = "same shape"      # older runs counted it apart: they are not continued
    if source:
        settings["baboon_run_sha256"] = source.input_sha256
    record = out/"run.json"
    info = json.loads(record.read_text(encoding="utf8")) if record.exists() else None
    if info and info["settings"] != json.loads(json.dumps(settings)):
        raise advise(ValueError(f"{out} holds a run with different settings. Choose another --out"),
                     "A study folder continues only with the settings it was started with; only Runs may grow.",
                     ["Use a new folder (--out) for the new settings.", "Or repeat the old settings, listed in run.json."])
    info = info or dict(purpose=mode.purpose, solvent=meta["solvent"]["name"],
                        temperature_K=args.temperature, date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                        settings=settings)
    if source:
        info["baboon_run"] = source.source_run
    def save(status, result=""):
        info.update(status=status, main_result=result)
        record.write_text(json.dumps(info, indent=2), encoding="utf8")
    save("running")
    print("If this stops, resume with:\n  "+resume_command(folder, out, args, mode.module, mode.own), flush=True)
    with output.to_file(out/"cage.out"):
        mode.calculate(folder, out, args, shapes, save)


def simulate(folder, out, args, run, title, columns, row):
    """Every run that has no result yet; the number of runs that failed. row(result): its line of the table."""
    report = output.REPORT
    if not (out/"box.npz").exists():
        equilibrate(folder, out, args)
    report.section(title)
    table = report.table("MD", columns)
    todo = [i for i in range(1, args.runs+1) if not (out/"raw"/f"run_{i:04d}.json").exists()]
    failed = 0
    # Fresh processes: a forked copy of this one, whose OpenMM threads already ran, can hang on Linux.
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(run, folder, out, args, i): i for i in todo}
        for job in as_completed(jobs):
            try:
                table.row(*row(job.result()))
            except Exception as error:  # one unstable start must not lose the other runs
                failed += 1
                report.warning(f"Run {jobs[job]} failed: {error}")
    return failed


def calculate(folder, out, args, shapes, save):
    report = output.REPORT
    failed = simulate(folder, out, args, one_run, "FREE RUNS",
                      [("Run", "5d"), ("Outcome", ">9s"), ("Shape", ">24s"), ("Time [ps]", "10.1f")],
                      lambda r: (r["run"], r["outcome"], r["shape"] or "-", r["time_ps"]))
    result = summarize(out, shapes)
    for warning in study_warnings(result, failed):
        report.problem(warning, warning=True)
    if not result["runs"]:
        nothing = "No run finished, so nothing can be said about formation."
        report.warning(nothing)
        save("incomplete", nothing)
        return
    report.value("MD", "Runs whose first start was damaged and repaired", result["repaired"])
    if result["unchecked"]:
        report.warning(f"{result['unchecked']} finished runs come from a version without the start check")
    save("completed" if not failed else "incomplete",
         f"{result['outcomes']['formed']['count']}/{result['runs']} formed a known shape; {failed} failed")
    report.section("RESULT")
    for label, share in result["outcomes"].items():
        report.value("RESULT", f"Runs {label}", f"{share['count']} ({100*share['fraction']:.1f} +/- {100*share['standard_error']:.1f} %)")
    for label, shape in result["shapes"].items():
        share = shape["formed"]
        report.value("RESULT", f"Formed {label}", f"{share['count']} ({100*share['fraction']:.1f} +/- {100*share['standard_error']:.1f} %)")
    frames = result["frames"]
    if frames["saved"]:
        report.value("RESULT", "Saved frames with A-B contact",
                     f"{frames['contact']} of {frames['saved']} ({100*frames['contact_fraction']:.1f} %)")
    if frames["contact"]:
        report.value("RESULT", "Contact frames with a named shape",
                     f"{frames['named']} of {frames['contact']} ({100*frames['named_fraction_of_contact']:.1f} %)")


FREE = SimpleNamespace(title="FREE", module="free", purpose="Free A + B runs: which shape forms", own=("escape", "hold_ps"),
                       fixed={}, check=check_distances, lines=lambda args: [], calculate=calculate)


def own_options(cli):
    cli.add_argument("--escape", type=float, default=14., help="stop when B is this far, A")
    cli.add_argument("--hold-ps", type=float, default=1., help="a shape must last this long")


def arguments(argv=None, description=__doc__, own=own_options):
    """own(cli) adds the options of one mode and may set other defaults."""
    cli = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("folder", type=Path, help="amber_... folder of a parameterized box")
    cli.add_argument("--system", type=Path, required=True, help="data/<pair> folder holding 01_shapes, or a finished Baboon run")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--runs", type=int, default=200)
    cli.add_argument("--max-ps", type=float, default=200.)
    cli.add_argument("--temperature", type=float, default=298.15)
    cli.add_argument("--start", type=float, default=8., help="starting A-B mass-center distance, A")
    own(cli)
    cli.add_argument("--settle-ps", type=float, default=2., help="solvent relaxation with solutes held")
    cli.add_argument("--npt-ps", type=float, default=100.)
    cli.add_argument("--solvent-mass", type=float, default=1., help="factor on solvent masses (heavy-solvent test)")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--no-mirror", dest="mirror", action="store_false",
                     help="keep mirror-image poses separate (needed for chiral molecules)")
    cli.add_argument("--print", type=output.level_name, default="medium", help="low, medium or high")
    # The same options as %output of the input file; frames are at least 100 steps apart.
    for label, (key, kind) in output.FILES.items():
        if kind is bool:
            cli.add_argument("--"+key.replace("_", "-"), type=str.lower, choices=("true", "false"), help=label)
        else:
            cli.add_argument("--"+key.replace("_", "-"), type=kind, help=label)
    cli.add_argument("--xyz-interval", type=int, help="XYZInterval, steps between full frames")
    cli.add_argument("--plan", action="store_true")
    args = cli.parse_args(argv)
    for key, kind in output.FILES.values():
        if kind is bool and getattr(args, key) is not None:
            setattr(args, key, getattr(args, key) == "true")
    return args


if __name__ == "__main__":
    try:
        run_study(arguments())
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"Caesar module: {error}")
