"""Gate test of one A·B shape: release it in the solvent box and see how long it stays.

    python -m house_of_monkey.caesar.release <amber_folder> --box <free run>/box.npz --system <pair folder>
                           --shape rs_05.xyz --nuc 1 --elec 13 --out <run>

The shape replaces A and B in the box (A laid on A). Every run settles the solvent with both held
(free.settle) and releases everything with its own velocities. The limits are those of shapes.py
(contact, site distance, RMSD to the start shape). A lifetime ends at the first exit that lasts
longer than EXIT_PS; the strict lifetime ends at the first exit.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np

if not __package__:      # started by file name: import the package, not the files beside this one
    sys.path[0] = str(Path(__file__).resolve().parents[2])
from house_of_monkey.caesar import DEPS, free, shapes as S

sys.path.insert(0, str(DEPS))

FRAME_PS = 0.1
GATE_PS = 5.0      # a run holds the shape when it lives this long
EXIT_PS = 0.2      # a shorter exit with return does not end a lifetime
RUNS, NEEDED = 10, 5
INFORMATION = ((S.SITE_A, 2.0), (5.0, 2.5))    # other (site, RMSD) limits, never used for the verdict


def measure(x, shape, split, heavy, mirror=True):
    """Contact distance, site distance and B RMSD to the start shape of one frame (angstrom)."""
    return (S.contact_distance(x, split, heavy), *S.measure(x, shape, split, heavy, mirror))


def lifetime(inside, exit_ps=EXIT_PS):
    """ps until the shape is left for longer than exit_ps; inside[k] belongs to time (k+1)*FRAME_PS.

    Returns (lifetime, ended). ended is False when the run stopped before such an exit: the
    lifetime is then only a lower limit.
    """
    allowed = round(exit_ps/FRAME_PS)
    last = outside = 0
    for k, good in enumerate(inside, 1):
        if good:
            last, outside = k, 0
        else:
            outside += 1
            if outside > allowed:
                return round(last*FRAME_PS, 3), True
    return round(last*FRAME_PS, 3), False


def one_result(rows, site=S.SITE_A, rmsd=S.RMSD_A):
    """rows: (contact, site, RMSD) of every frame of one run."""
    inside = [c <= S.CONTACT_A and s <= site and r <= rmsd for c, s, r in rows]
    life, ended = lifetime(inside)
    return dict(lifetime_ps=life, ended=ended, strict_ps=lifetime(inside, 0)[0], holds=life >= GATE_PS-1e-9)


def verdict(results, failed):
    """'pass', 'fail' or 'undecided' (failed runs could still change the answer)."""
    holding = sum(r["holds"] for r in results)
    if holding >= NEEDED:
        return "pass"
    return "undecided" if holding+failed >= NEEDED else "fail"


def summarize(runs):
    """runs: the rows of every run, None for a failed one."""
    done = [rows for rows in runs if rows is not None]
    results = [one_result(rows) for rows in done]
    failed = len(runs)-len(done)
    return dict(runs=len(runs), failed=failed, holding=sum(r["holds"] for r in results),
                holding_strict=sum(r["strict_ps"] >= GATE_PS-1e-9 for r in results),
                verdict=verdict(results, failed), results=results,
                information=[dict(site_A=site, rmsd_A=rmsd,
                                  holding=sum(one_result(rows, site, rmsd)["holds"] for rows in done))
                             for site, rmsd in INFORMATION])

def inside_limits(row):
    contact, site, rmsd = row
    return contact <= S.CONTACT_A and site <= S.SITE_A and rmsd <= S.RMSD_A


def history(rows, labels, poses):
    """Where a run is, frame by frame: the start shape, another pose of the same site, the site without a
    named pose, or gone. poses: names of the shapes that share the reacting atom of A with the start.
    """
    states = []
    for row, label in zip(rows, labels):
        at_site = row[0] <= S.CONTACT_A and row[1] <= S.SITE_A
        states.append("start" if inside_limits(row) else label if label in poses else "site" if at_site else "left")
    changes = sum(s in poses and s != before for before, s in zip(["start", *states], states))
    site_ps, left = lifetime([s != "left" for s in states])
    return dict(frames={s: states.count(s) for s in dict.fromkeys(states)}, changes_to_other_pose=changes,
                site_lifetime_ps=site_ps, left_site=left)


def check_start(start, split, heavy):
    """Refuse, before any MD, a shape that is outside the limits in its own geometry."""
    contact, site, _ = measure(start.x, start, split, heavy)
    for label, value, limit in (("closest A-B heavy-atom distance", contact, S.CONTACT_A),
                                (f"distance of the reacting atoms B:{start.nuc-split+1} and A:{start.elec+1}",
                                 site, S.SITE_A)):
        if value > limit:
            raise ValueError(f"{start.name}: the {label} is {value:.2f} A, outside the limit of {limit:g} A. "
                             "Every release would start outside, so the test says nothing. Choose another shape.")


def place_shape(x, shape_x, masses, split, edge, heavy):
    """The solute of the box replaced by the shape, its A laid on the A of the box. Angstrom.

    Returns the new coordinates and where B was before, which is free space for the solvent.
    """
    size = len(shape_x)
    whole, _ = free.nearest_image(x[:size], masses[:size], split, edge)
    a = heavy[heavy < split]
    rotation, moved, onto = S.fit(shape_x[a], whole[a])
    out = x.copy()
    out[:size] = (shape_x-moved) @ rotation+onto
    return out, whole[split:]


def first_other(frames, shapes, own, split, heavy, mirror=True):
    """(ps, name) of the first other shape that a released run reaches, or None."""
    for k, x in enumerate(frames, 1):
        label = S.classify(x, shapes, split, heavy, mirror)
        if label not in ("apart", "other", own):
            return round(k*FRAME_PS, 3), label
    return None


def one_run(folder, out, args, number):
    import openmm as mm
    begun = time.time()
    system, _, masses, size, split, symbols = free.load(folder, 1.0)
    saved = np.load(out/"box.npz")
    edge = float(saved["edge"])
    system.setDefaultPeriodicBoxVectors(*(np.eye(3)*edge))
    rng = np.random.default_rng([args.seed, number])
    seed = int(rng.integers(1, 2**31-1))
    heavy = S.heavy_atoms(symbols[:size])
    start = start_shape(args, symbols[:size], split)
    x, hole = place_shape(10*saved["x"], start.x, masses, split, 10*edge, heavy)
    width = len(json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))["solvent"]["elements"])
    x, starts = free.settle(system, x/10, size, split, width, edge, hole, rng, seed,
                            args.temperature, args.settle_ps, args.threads)
    settled = time.time()
    integ = mm.NoseHooverIntegrator(args.temperature, 1., free.DT_PS)
    ctx = free.context(system, integ, args.threads)
    ctx.setPositions(x)
    ctx.setVelocitiesToTemperature(args.temperature, seed)
    solute = lambda y: free.nearest_image(10*y[:size], masses[:size], split, 10*edge)[0]
    first = measure(solute(x), start, split, heavy)
    if not inside_limits(first):        # the shape itself must pass the limits, or the run says nothing
        raise ValueError("The start in the box is outside the limits (contact, site, RMSD): "
                         + ", ".join(f"{v:.2f}" for v in first))
    frames = []
    for _ in range(round(args.ps/FRAME_PS)):
        integ.step(round(FRAME_PS/free.DT_PS))
        frames.append(solute(free.positions(ctx)))
    name = out/"raw"/f"run_{number:04d}"
    np.array(frames, dtype="<f4").tofile(name.with_suffix(".f32"))
    result = dict(run=number, seed=seed, starts=starts, at_start=first,
                  rows=[measure(y, start, split, heavy) for y in frames],
                  settle_s=round(settled-begun, 1), release_s=round(time.time()-settled, 1))
    name.with_suffix(".json").write_text(json.dumps(result), encoding="utf8")
    return result


def start_shape(args, elements, split):
    symbols, x, _ = S.read_xyz(args.shape)
    if symbols != list(elements):
        raise ValueError(f"{args.shape}: atoms differ from the simulated solute (A first, then B)")
    return S.Shape(args.shape.stem, x, split+args.nuc-1, args.elec-1, (args.shape.stem,), S.phenyl_turns(elements, x, split))


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("folder", type=Path, help="amber_... folder of the box")
    cli.add_argument("--box", type=Path, required=True, help="box.npz of a free run in this box (equilibrated)")
    cli.add_argument("--system", type=Path, required=True, help="data/<pair> folder holding 01_shapes")
    cli.add_argument("--shape", type=Path, required=True, help="xyz of the released shape, A first")
    cli.add_argument("--nuc", type=int, required=True, help="reacting atom of B, counted from 1")
    cli.add_argument("--elec", type=int, required=True, help="reacting atom of A, counted from 1")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--runs", type=int, default=RUNS)
    cli.add_argument("--ps", type=float, default=GATE_PS+EXIT_PS, help="length of a run")
    cli.add_argument("--settle-ps", type=float, default=2.)
    cli.add_argument("--temperature", type=float, default=298.15)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--threads", type=int, default=2)
    return cli.parse_args(argv)


def run_test(args):
    folder, out = args.folder.resolve(), args.out.resolve()
    meta = json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))
    size, split = len(meta["solute_ids"]), meta["chemistry"]["split"]
    elements = [r.split()[0] for r in (folder.parent/"packed.xyz").read_text().splitlines()[2:2+size]]
    start = start_shape(args, elements, split)
    shapes = S.load_shapes(args.system, elements, split)
    heavy = S.heavy_atoms(elements)
    check_start(start, split, heavy)
    own = S.classify(start.x, shapes, split, heavy)
    named = dict(start_is=own, rmsd_to_shapes={s.name: round(S.measure(start.x, s, split, heavy)[1], 2) for s in shapes})
    print(f"Start shape {start.name}: Free mode would call it {own!r}")
    print("RMSD of the start shape to the shapes [A]:", named["rmsd_to_shapes"])
    (out/"raw").mkdir(parents=True, exist_ok=True)
    settings = dict(shape=start.x.tolist(), nuc=args.nuc, elec=args.elec, ps=args.ps, settle_ps=args.settle_ps,
                    temperature=args.temperature, seed=args.seed, box=str(args.box.resolve()))
    if start.turns:
        settings["phenyl_turn"] = "same shape"      # older runs counted it apart: they are not continued
    record = out/"run.json"
    if record.exists() and json.loads(record.read_text()) != settings:
        raise ValueError(f"{out} holds a run with different settings. Choose another --out")
    record.write_text(json.dumps(settings), encoding="utf8")
    (out/"box.npz").write_bytes(args.box.read_bytes())
    runs, errors = {}, {}
    todo = []
    for number in range(1, args.runs+1):
        done = out/"raw"/f"run_{number:04d}.json"
        if done.exists():
            runs[number] = json.loads(done.read_text())
        else:
            todo.append(number)
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(one_run, folder, out, args, i): i for i in todo}
        for job in as_completed(jobs):
            number = jobs[job]
            try:
                runs[number] = job.result()
            except Exception as error:  # a failed run is counted apart, never as a short lifetime
                runs[number], errors[number] = None, str(error)
                print(f"Run {number} failed: {error}", flush=True)
                continue
            r = runs[number]
            print(f"Run {number}: starts {r['starts']}, at start contact/site/RMSD "
                  + "/".join(f"{v:.2f}" for v in r["at_start"])
                  + f" A; settle {r['settle_s']:.0f} s, release {r['release_s']:.0f} s", flush=True)
    result = summarize([None if runs[i] is None else runs[i]["rows"] for i in sorted(runs)])
    good = [i for i in sorted(runs) if runs[i] is not None]
    for number, row in zip(good, result["results"]):
        frames = np.fromfile(out/"raw"/f"run_{number:04d}.f32", dtype="<f4").reshape(-1, size, 3).astype(float)
        labels = [S.classify(y, shapes, split, heavy) for y in frames]
        poses = {s.name for s in shapes if s.elec == start.elec and s.name != own}
        row.update(run=number, first_other=first_other(frames, shapes, own, split, heavy),
                   **history(runs[number]["rows"], labels, poses))
    result.update(named, errors=errors)
    (out/"release.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    for row in result["results"]:
        other = "-" if not row["first_other"] else f"{row['first_other'][1]} at {row['first_other'][0]:g} ps"
        print(f"Run {row['run']}: lifetime {'' if row['ended'] else '>= '}{row['lifetime_ps']:g} ps, "
              f"strict {row['strict_ps']:g} ps, first other shape: {other}")
        print(f"    changes to another pose of this site: {row['changes_to_other_pose']}; left the site: "
              + (f"after {row['site_lifetime_ps']:g} ps" if row["left_site"] else "no")
              + "; frames " + ", ".join(f"{k} {v}" for k, v in row["frames"].items()))
    print(f"{result['holding']} of {result['runs']} runs hold the shape for {GATE_PS:g} ps "
          f"(strict {result['holding_strict']}); failed runs {result['failed']}; verdict: {result['verdict']}")
    for row in result["information"]:
        print(f"Information only: site {row['site_A']:g} A, RMSD {row['rmsd_A']:g} A: {row['holding']} runs")
    return result


if __name__ == "__main__":
    run_test(arguments())
