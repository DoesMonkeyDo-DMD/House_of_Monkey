"""Caesar module, confined motion: how are A and B arranged while they stay together?

    python -m house_of_monkey.caesar.confined <amber_folder> --system <pair folder> --out <run> --runs 8 --max-ps 500

Box, start and settling are those of free motion (free.py). One force is added: a soft wall that acts only when the
mass centres of A and B are more than --wall apart. Nothing pulls A and B together or turns them. Every run goes to
--max-ps. The wall sets the concentration, so no natural time or rate comes from here: that is Mode Free.
"""
import csv
import json
from pathlib import Path
import math
import sys
from types import SimpleNamespace

import numpy as np

if not __package__:      # started by file name: import the package, not the files beside this one
    sys.path[0] = str(Path(__file__).resolve().parents[2])
from house_of_monkey.caesar import free, output, shapes as S
from house_of_monkey.common.messages import Problem, advise

RUNS, MAX_PS = 8, 500.       # defaults
WALL_A = 14.                 # default distance of the wall
WALL_K = 20.                 # kJ/mol/A^2, fixed: B goes about 0.35 A beyond the wall
BOX_SHARE = .8               # largest wall distance, part of half the box
LEFT_OUT = .2                # first part of every run that is not counted
PERIOD_GAP_PS = 2.           # a contact period ends after this time apart
VISIT_GAP_PS = .2            # a visit to a shape ends after this time outside it
MIN_RUNS, MIN_PERIODS = 4, 10
DRIFT = .05                  # chance of a false "the halves differ", shared by all tested quantities
UNCERTAIN = .1               # largest standard error of the contact fraction
NO_DRIFT = "no drift found; a drift smaller than this range would not be seen"
REAL_SHARE = .1              # of the contact time; below it no shape is called a real arrangement
SHOWN = 10                   # rows of the table of other contacts


# ---- the run: free.one_run with another stop rule and one more force

class Wall:
    """U = k/2 (r-R)^2 beyond R; r: distance of the mass centres in the nearest periodic copy."""

    def __init__(self, distance_A):
        self.distance_A = distance_A

    def __call__(self, masses, split, size):
        import openmm as mm
        force = mm.CustomCentroidBondForce(2, "0.5*k*max(0, distance(g1,g2)-R)^2")
        force.addPerBondParameter("k")
        force.addPerBondParameter("R")
        for atoms in (range(split), range(split, size)):
            force.addGroup(list(atoms), [float(masses[i]) for i in atoms])       # the physical masses
        force.addBond([0, 1], [100*WALL_K, self.distance_A/10])                  # kJ/mol/nm^2, nm
        force.setUsesPeriodicBoundaryConditions(True)
        return force


class Together(free.Watch):
    """No stop rule: the run goes to its end."""

    def __init__(self):
        super().__init__(free.FRAME_PS, math.inf)
        self.contact, self.largest = 0, 0.

    def add(self, label, separation):
        super().add(label, separation)
        self.contact += label != "apart"
        self.largest = max(self.largest, separation)

    def notes(self):
        return dict(outcome="complete", contact_fraction=self.contact/self.frames, largest_separation_A=self.largest)


def one_run(folder, out, args, number):
    return free.one_run(folder, out, args, number, watch=Together(), extra=Wall(args.wall))


# ---- statistics on the saved labels, one label per frame and one list per run

def spans(inside, need, skip=0):
    """Stays in a state as (first, last, cut), frame numbers with both ends included.

    A stay ends after `need` frames outside; a shorter gap belongs to it. Only the part from frame skip on is given.
    cut: the stay began before skip, or its end was not seen before the end of the run.
    """
    at = np.flatnonzero(inside)
    if not len(at):
        return []
    breaks = np.flatnonzero(np.diff(at)-1 >= need)
    return [(max(int(first), skip), int(last), bool(first < skip or len(inside)-1-last < need))
            for first, last in zip(at[np.r_[0, breaks+1]], at[np.r_[breaks, len(at)-1]]) if last >= skip]


def mean_error(values):
    """Mean over runs and its standard error (None for one run)."""
    values = np.asarray(values, float)
    return float(values.mean()), float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else None


def ratio(parts, wholes):
    """Sum of parts / sum of wholes over the runs. Error: leaving out one run at a time (jackknife)."""
    parts, wholes = np.asarray(parts, float), np.asarray(wholes, float)
    if not wholes.sum():
        return None, None
    rest = wholes.sum()-wholes
    if len(parts) < 2 or not rest.all():
        return float(parts.sum()/wholes.sum()), None
    without = (parts.sum()-parts)/rest
    return float(parts.sum()/wholes.sum()), float(np.sqrt((len(parts)-1)*np.mean((without-without.mean())**2)))


def fractions(runs, names):
    """Part of the time in each state, every frame as classified: {state: (mean, error)}."""
    runs = [np.asarray(r) for r in runs]
    result = dict(apart=mean_error([np.mean(r == "apart") for r in runs]),
                  contact=mean_error([np.mean(r != "apart") for r in runs]))
    result.update({name: mean_error([np.mean(r == name) for r in runs]) for name in [*names, "other"]})
    return result


def stays(runs, inside, gap_ps, left_out):
    """Number of stays, how many are cut, and their mean length in ps."""
    found = [spans(inside(np.asarray(r)), round(gap_ps/free.FRAME_PS), round(left_out*len(r))) for r in runs]
    lengths = [sum(last-first+1 for first, last, _ in run)*free.FRAME_PS for run in found]
    return dict(count=sum(map(len, found)), cut=sum(cut for run in found for *_, cut in run),
                mean_ps=ratio(lengths, [len(run) for run in found]), per_run=[len(run) for run in found])


def analyse(runs, names, left_out):
    """Everything that is printed, without the first part left_out of every run."""
    kept = [np.asarray(r)[round(left_out*len(r)):] for r in runs]
    touch = [np.sum(r != "apart") for r in kept]
    periods = stays(runs, lambda r: r != "apart", PERIOD_GAP_PS, left_out)
    periods["per_100ps"] = 100*periods["count"]/(sum(map(len, kept))*free.FRAME_PS)
    return dict(fractions=fractions(kept, names), periods=periods,
                share_of_contact={name: ratio([np.sum(r == name) for r in kept], touch) for name in [*names, "other"]},
                visits={name: stays(runs, lambda r: r == name, VISIT_GAP_PS, left_out) for name in names})


def compare_halves(runs, names, tested):
    """Second minus first half of the kept part, as fraction of the time: {state: difference, 95 % range, differs}.

    Each run gives one difference; two-sided t test over the runs. differs: True or False for the states in tested,
    which share the 5 % (DRIFT), otherwise None. Range and differs are None for one run.
    """
    from scipy.special import stdtrit
    kept = [np.asarray(r)[round(LEFT_OUT*len(r)):] for r in runs]
    result = {}
    for state in ("contact", *names, "other"):
        inside = [r != "apart" if state == "contact" else r == state for r in kept]
        change, error = mean_error([np.mean(r[len(r)//2:])-np.mean(r[:len(r)//2]) for r in inside])
        width = lambda chance: float(stdtrit(len(runs)-1, 1-chance/2))*error
        result[state] = dict(difference=change, range=None if error is None else [change-width(.05), change+width(.05)],
                             differs=bool(abs(change) > width(DRIFT/len(tested))+1e-12) if error is not None and state in tested else None)
    return result


def not_converged(runs, kept, halves):
    """The reasons why the result is NOT CONVERGED; [] if there is none. That does not prove convergence."""
    reasons, (_, error) = [], kept["fractions"]["contact"]
    if len(runs) < MIN_RUNS:
        reasons.append(f"{len(runs)} finished runs; at least {MIN_RUNS} are needed")
    if kept["periods"]["count"] < MIN_PERIODS:
        reasons.append(f"{kept['periods']['count']} separate contact periods; at least {MIN_PERIODS} are needed")
    drift = [state for state, half in halves.items() if half["differs"]]
    if drift:
        reasons.append(f"the halves differ: {', '.join(drift)} (see the table of the halves)")
    if error is not None and error > UNCERTAIN:
        reasons.append(f"too uncertain: the error of the contact fraction is {100*error:.1f} %, the limit is {100*UNCERTAIN:.0f} %")
    return reasons


def real_shapes(shares):
    """Named shapes with a real share of the contact time: REAL_SHARE or more, and two errors above zero. No error: not real."""
    return [name for name, (share, error) in shares.items()
            if name != "other" and error is not None and share >= REAL_SHARE and share > 2*error]


def closest(frames, split, heavy):
    """The closest heavy atoms (atom of B, atom of A) of each frame, zero-based in the solute."""
    a, b = heavy[heavy < split], heavy[heavy >= split]
    found = []
    for x in np.asarray(frames, float):
        i, j = divmod(int(np.linalg.norm(x[b][:, None]-x[a][None], axis=2).argmin()), len(a))
        found.append((int(b[i]), int(a[j])))
    return found


def other_contacts(runs, elements, split):
    """Atom pairs of the contacts without a name. runs: closest() of these frames of each run. Largest share first."""
    total = [len(r) for r in runs]
    rows = [dict(contact=f"B:{elements[b]}{b-split+1} -> A:{elements[a]}{a+1}",
                 share=ratio([sum(p == (b, a) for p in r) for r in runs], total)) for b, a in {p for r in runs for p in r}]
    return sorted(rows, key=lambda row: (-row["share"][0], row["contact"]))


# ---- the study: free.run_study with these parts

def summarize(out, names, elements, split):
    """Read the finished runs and write analysis/. The result, or None without a finished run."""
    rows = sorted((json.loads(p.read_text()) for p in (out/"raw").glob("run_*.json")), key=lambda r: r["run"])
    if not rows:
        return None
    path = lambda r, kind: out/"raw"/f"run_{r['run']:04d}.{kind}"
    runs = [np.array(path(r, "labels").read_text().split("\n")[:-1]) for r in rows]
    kept = analyse(runs, names, LEFT_OUT)
    real = real_shapes(kept["share_of_contact"])
    halves = compare_halves(runs, names, ["contact", *real])
    heavy, pairs = S.heavy_atoms(elements), []
    for r, labels in zip(rows, runs):
        x = np.fromfile(path(r, "f32"), dtype="<f4").reshape(-1, len(elements), 3)
        if len(x) != len(labels):
            raise ValueError(f"Run {r['run']}: {len(x)} frames, but {len(labels)} labels")
        chosen = labels == "other"
        chosen[:round(LEFT_OUT*len(labels))] = False
        pairs.append(closest(x[chosen], split, heavy))
    result = dict(runs=len(rows), repaired=sum(r["starts"] > 1 for r in rows), left_out=LEFT_OUT, kept=kept,
                  nothing_left_out=analyse(runs, names, 0.), halves=halves, not_converged=not_converged(runs, kept, halves),
                  real_shapes=real, other_contacts=other_contacts(pairs, elements, split),
                  largest_separation_A=max(r["largest_separation_A"] for r in rows),
                  rules=dict(contact_A=S.CONTACT_A, period_gap_ps=PERIOD_GAP_PS, visit_gap_ps=VISIT_GAP_PS, real_share=REAL_SHARE))
    (out/"analysis").mkdir(exist_ok=True)
    with (out/"analysis"/"runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, [*rows[0], "contact_periods"])
        writer.writeheader()
        writer.writerows(dict(r, contact_periods=n) for r, n in zip(rows, kept["periods"]["per_run"]))
    (out/"analysis"/"confined.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def drift_range(result):
    """95 % range of the change of the contact fraction between the halves."""
    return "{:+.1f} to {:+.1f} %".format(*np.multiply(100, result["halves"]["contact"]["range"]))


def show(report, result, args):
    """Print the result. Every time stands next to the factor on the solvent masses."""
    kept, full = result["kept"], result["nothing_left_out"]
    percent = lambda v: "-" if v[0] is None else f"{100*v[0]:.1f}"+("" if v[1] is None else f" +/- {100*v[1]:.1f}")
    number = lambda v: "-" if v[0] is None else f"{v[0]:.1f}"+("" if v[1] is None else f" +/- {v[1]:.1f}")
    report.section("RESULT")
    report.text("RESULT", f"Mean over {result['runs']} runs +/- its standard error over the runs. The first {100*LEFT_OUT:.0f} % of "
                          "every run is left out; the last column has nothing left out.")
    report.text("RESULT", f"Contact: closest heavy atoms of A and B within {S.CONTACT_A:g} A. Fractions count every saved "
                          "frame as it is classified.")
    table = report.table("RESULT", [("Part of the time [%]", ">24s"), ("Result", ">18s"), ("Nothing left out", ">18s")])
    for state, value in kept["fractions"].items():
        table.row(state, percent(value), percent(full["fractions"][state]))
    report.write()
    tested = sum(half["differs"] is not None for half in result["halves"].values())
    report.text("RESULT", "Drift: second minus first half of the counted part, in % of the time, with its 95 % range over the runs. "
                          "Tested are contact and every shape with a real share"
                          +(f" ({tested} here, which share the 5 % chance of a false alarm)." if tested else "; this needs two runs."))
    table = report.table("RESULT", [("Second minus first half", ">24s"), ("Change [%]", ">10s"), ("95 % range", ">18s"), ("Test", ">15s")])
    for state, half in result["halves"].items():
        table.row(state, f"{100*half['difference']:+.1f}", "-" if half["range"] is None else "{:+.1f} to {:+.1f}".format(*np.multiply(100, half["range"])),
                  {None: "-", True: "DIFFERENT", False: "no drift found"}[half["differs"]])
    times = f"simulation time, solvent masses x {args.solvent_mass:g}"
    report.write()
    report.text("RESULT", f"A contact period ends after {PERIOD_GAP_PS:g} ps apart, a visit to a shape after {VISIT_GAP_PS:g} ps outside "
                          f"it; shorter gaps belong to it. Lengths in ps are {times}. Cut: the begin or the end was not seen, "
                          "so the true length is larger.")
    table = report.table("RESULT", [("Stay", ">20s"), ("Number", "6d"), ("Cut", "4d"), ("Mean length [ps]", ">18s"),
                                    ("Of contact [%]", ">16s")])
    table.row("contact period", kept["periods"]["count"], kept["periods"]["cut"], number(kept["periods"]["mean_ps"]), None)
    for name, visit in kept["visits"].items():
        table.row(name, visit["count"], visit["cut"], number(visit["mean_ps"]), percent(kept["share_of_contact"][name]))
    table.row("other", None, None, None, percent(kept["share_of_contact"]["other"]))
    report.value("RESULT", f"Contact periods per 100 ps ({times})", f"{kept['periods']['per_100ps']:.2f}")
    report.value("RESULT", "Largest distance of the mass centres", f"{result['largest_separation_A']:.2f}", "A")
    if result["other_contacts"]:
        report.write()
        report.text("RESULT", "Contacts without a name, by the closest heavy atoms (atoms count from 1 in each molecule):")
        table = report.table("RESULT", [("Closest atoms", ">24s"), ("Of other contacts [%]", ">22s")])
        for row in result["other_contacts"][:SHOWN]:
            table.row(row["contact"], percent(row["share"]))
        rest = len(result["other_contacts"])-SHOWN
        if rest > 0:
            report.text("RESULT", f"{rest} more pairs are in analysis/confined.json.")
    report.write()
    if not kept["fractions"]["contact"][0]:
        report.text("RESULT", "A and B were never in contact in the part that is counted.")
    elif kept["share_of_contact"]["other"][1] is None:
        report.text("RESULT", "No statement about shapes: the errors of their shares need at least two runs with contact.")
    elif result["not_converged"]:
        found = ("with a real share of the contact time: "+", ".join(result["real_shapes"]) if result["real_shapes"] else
                 "no named shape has a real share of the contact time")
        report.text("RESULT", f"So far {found}. The study is not converged, so this is no statement about the arrangement.")
    elif not result["real_shapes"]:
        report.text("RESULT", f"ONE LOOSE CONTACT COMPLEX: no named shape has a real share of the contact time ({100*REAL_SHARE:.0f} % or "
                              "more, and two errors above zero). A and B touch in many ways.")
    report.text("RESULT", "The wall sets the concentration: these are not natural times or rates. Mode Free tells how fast a shape forms.")
    for reason in result["not_converged"]:
        report.warning("NOT CONVERGED: "+reason)
    if not result["not_converged"]:
        report.text("RESULT", f"Contact, second minus first half, 95 % range {drift_range(result)}: {NO_DRIFT}.")


def wall_advice(error, start, wall, half):
    """Distances that fit this box, or a box that fits the wall."""
    fits = min(wall, math.floor(BOX_SHARE*half+1e-9)) if wall > 0 else math.floor(BOX_SHARE*half+1e-9)
    near = start if 0 < start < fits else math.floor(fits*8/14)
    edge = math.ceil(2*max(wall, start+1)/BOX_SHARE-1e-9)
    return advise(error, "B must start inside the wall, and the wall must stay away from the periodic copies of A.",
                  [f"Use these distances in this box, or keep yours in a box with an edge of at least {edge} A "
                   "(%sol Edge; a new box needs PARAM).",
                   "Another wall distance is another concentration: do not mix such runs with old ones."],
                  f"%Caesar\n    Mode Confined\n    StartDistance {near:g}\n    WallDistance {fits:g}\nend")


def check(args, half):
    if not 0 < args.start < args.wall:
        raise wall_advice(ValueError(f"StartDistance ({args.start:g} A) must be smaller than WallDistance ({args.wall:g} A)"),
                          args.start, args.wall, half)
    if args.wall > BOX_SHARE*half+1e-9:
        raise wall_advice(ValueError(f"WallDistance ({args.wall:g} A) must be at most {BOX_SHARE:g} x half the box "
                                     f"({BOX_SHARE*half:.1f} A)"), args.start, args.wall, half)
    if 0 < args.max_ps < 1:
        raise advise(ValueError(f"MaxTime ({args.max_ps:g} ps) is too short for Mode Confined"),
                     "The first 20 % of every run is left out and the rest is compared in two halves.",
                     ["Use 1 ps or more; a real study needs much longer runs."], "%Caesar\n    Mode Confined\n    MaxTime 500\nend")


def calculate(folder, out, args, shapes, save):
    report = output.REPORT
    failed = free.simulate(folder, out, args, one_run, "CONFINED RUNS",
                           [("Run", "5d"), ("Contact, whole run [%]", "22.1f"), ("First contact [ps]", "18.1f"), ("Largest distance [A]", "20.2f")],
                           lambda r: (r["run"], 100*r["contact_fraction"], r["first_contact_ps"] or None, r["largest_separation_A"]))
    if failed:
        report.problem(Problem(f"{failed} runs failed and are not in the result.", "NaN coordinates mean a clash or an unstable start.",
                               ["The resume command above repeats only the missing runs.",
                                "The same seed can fail again in the same way; then send the run folder."]), warning=True)
    _, elements, split = free.solute(folder)
    result = summarize(out, [s.name for s in shapes], elements, split)
    if result is None:
        nothing = "No run finished, so nothing can be said about the arrangement."
        report.warning(nothing)
        save("incomplete", nothing)
        return
    report.value("MD", "Runs whose first start was damaged and repaired", result["repaired"])
    show(report, result, args)
    contact, error = result["kept"]["fractions"]["contact"]
    save("completed" if not failed else "incomplete",
         f"in contact {100*contact:.1f} %"+("" if error is None else f" +/- {100*error:.1f} %")+f" of the time, {result['runs']} runs; "
         +("NOT CONVERGED" if result["not_converged"] else f"second minus first half {drift_range(result)}: {NO_DRIFT}")+f"; {failed} failed")


CONFINED = SimpleNamespace(title="CONFINED", module="confined", purpose="Confined A + B runs: how they are arranged while together",
                           own=("wall",), fixed=dict(mode="confined", wall_k=WALL_K), check=check, calculate=calculate,
                           lines=lambda args: [("Soft wall at a distance of", f"{args.wall:g}", "A"),
                                               ("Force constant of the wall", f"{WALL_K:g}", "kJ/mol/A^2")])


def own_options(cli):
    cli.add_argument("--wall", type=float, default=WALL_A, help="soft wall at this A-B mass-center distance, A")
    cli.set_defaults(runs=RUNS, max_ps=MAX_PS)


def arguments(argv=None):
    return free.arguments(argv, __doc__, own_options)


def run_study(args):
    free.run_study(args, CONFINED)


if __name__ == "__main__":
    try:
        run_study(arguments())
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f"Caesar module: {error}")
