"""Print level, XYZ options of %output, output file and MD trajectories of the Caesar modules.

    PrintFullTRJ      system-pos.xyz    A, B and solvent
    PrintSoluteTRJ    solute-pos.xyz    A and B only
    PrintRegionTRJ    region-pos.xyz    the atoms of RegionAtoms {A:1:5 B:2}, counted from 1
    PrintLast         last.xyz          last frame with solvent

An option that is not in the input follows the print level.
Nothing here changes the dynamics: energies and positions are only read.
"""
import contextlib
from pathlib import Path
import re
import sys

from house_of_monkey.common.report import LEVELS, Report, Tee, level_name
from house_of_monkey.common.xyz import Trajectory, final_title, frame, step_title

KJ = 2625.499639          # kJ/mol per hartree
GAS = .00831446           # kJ/mol/K
EVERY = 1000               # steps of 1 fs between frames, if the input does not say
REPORT = Report()
OPTIONS = {}               # what the input says; see FILES


def region_text(words):
    """'{A:1:5', 'B:2}' (also with end, as in ORCA) -> 'A:1:5 B:2'."""
    text = " ".join(words if isinstance(words, (list, tuple)) else [words]).strip()
    text = re.sub(r"\}\s*end$", "}", text, flags=re.I).strip("{} ")
    if not text:
        raise ValueError("RegionAtoms needs atoms, for example {A:1:5 B:2}")
    for word in text.split():
        match = re.fullmatch(r"[ABab]:(\d+)(?::(\d+))?", word)
        if not match or int(match[1]) < 1 or int(match[2] or match[1]) < int(match[1]):
            raise ValueError(f"RegionAtoms: {word} is not an atom (B:2) or a range (A:1:5). Atoms count from 1")
    return text.upper()


# Input keyword, internal option and type
FILES = {"PrintFullTRJ": ("print_full_trj", bool), "PrintSoluteTRJ": ("print_solute_trj", bool),
         "PrintRegionTRJ": ("print_region_trj", bool), "RegionAtoms": ("region_atoms", region_text),
         "PrintLast": ("print_last", bool), "SoluteInterval": ("solute_interval", int)}
KEYS = [key for key, _ in FILES.values()]+["xyz_interval"]


def set_level(name):
    REPORT.level = LEVELS[level_name(name)]


def level():
    return list(LEVELS)[REPORT.level]


def configure(name, options):
    """Print level and the options of the input. options may hold other keys and None for 'not given'."""
    chosen = {key: options[key] for key in KEYS if options.get(key) is not None}
    for label, (key, kind) in FILES.items():
        if kind is bool and type(chosen.get(key, True)) is not bool:
            raise ValueError(f"{label} must be true or false")
    for key, label in (("solute_interval", "SoluteInterval"), ("xyz_interval", "xyz_interval")):
        if type(chosen.get(key, 1)) is not int or chosen.get(key, 1) < 1:
            raise ValueError(f"{label} must be a positive integer")
    if "region_atoms" in chosen:
        if not isinstance(chosen["region_atoms"], str):
            raise ValueError("RegionAtoms must be text such as A:1:5 B:2")
        chosen["region_atoms"] = region_text(chosen["region_atoms"])
    elif chosen.get("print_region_trj"):
        raise ValueError("PrintRegionTRJ needs RegionAtoms, for example {A:1:5 B:2}")
    set_level(name)
    OPTIONS.clear()
    OPTIONS.update(chosen)


def wanted(md=False):
    """{file: written or not} for a relax/MD run (md) or a free run."""
    default = {"system-pos.xyz": ("print_full_trj", md or REPORT.shows("high")),
               "solute-pos.xyz": ("print_solute_trj", REPORT.shows("medium")),
               "region-pos.xyz": ("print_region_trj", "region_atoms" in OPTIONS),
               "last.xyz": ("print_last", True)}
    return {name: OPTIONS.get(key, usual) for name, (key, usual) in default.items()}


def md_file():
    """The full trajectory of a relax or MD run, or None if PrintFullTRJ is false."""
    return "system-pos.xyz" if wanted(md=True)["system-pos.xyz"] else None


def region(meta):
    """Rows of RegionAtoms in the packed system, or None. meta: manifest.json of the box."""
    if "region_atoms" not in OPTIONS:
        return None
    size, split, rows = len(meta["solute_ids"]), (meta.get("chemistry") or {}).get("split", 11), set()
    first, count = dict(A=0, B=split), dict(A=split, B=size-split)
    for word in OPTIONS["region_atoms"].split():
        molecule, start, *end = word.split(":")
        end = int(end[0] if end else start)
        if end > count[molecule]:
            raise ValueError(f"RegionAtoms {word}: molecule {molecule} has {count[molecule]} atoms")
        rows.update(range(first[molecule]+int(start)-1, first[molecule]+end))
    return sorted(rows)


@contextlib.contextmanager
def to_file(path):
    """Copy everything printed to path, and end it with how the calculation finished."""
    with open(path, "a", encoding="utf8", newline="\n") as stream, contextlib.redirect_stdout(Tee(sys.stdout, stream)):
        try:
            yield
        except (Exception, SystemExit) as error:
            REPORT.text("ERROR", error)
            REPORT.banner("PROGRAM STOPPED WITH ERROR")
            raise
        REPORT.banner("PROGRAM ENDED NORMALLY")


def degrees_of_freedom(system):
    import openmm as mm
    from openmm import unit
    moving = sum(system.getParticleMass(i).value_in_unit(unit.dalton) > 0 for i in range(system.getNumParticles()))
    centre = any(isinstance(f, mm.CMMotionRemover) for f in system.getForces())
    return 3*moving-system.getNumConstraints()-3*centre


class MdLog:
    """One MD run: a table row and frames of the trajectories described above.

    Every file has its own interval in steps. The first and the last frame are always in it.
    """

    def __init__(self, folder, symbols, size, dof=None, prefix="", rows=None, interval=None):
        """dof: degrees of freedom for the temperature; None writes the trajectories without a table.

        rows: result of region(). interval: steps between full frames and table rows of a relax or MD run.
        """
        path = lambda name: Path(folder)/(prefix+name)
        self.symbols, self.size, self.dof, self.table, self.last = list(symbols), size, dof, None, None
        use = wanted(md=interval is not None)
        self.final = path("last.xyz") if use["last.xyz"] else None
        full, short = interval or OPTIONS.get("xyz_interval", EVERY), OPTIONS.get("solute_interval", EVERY)
        self.every = {"table": full} if dof and REPORT.shows("medium") else {}
        self.files = {}
        for name, part, steps in (("system-pos.xyz", range(len(self.symbols)), full), ("solute-pos.xyz", range(size), short),
                                  ("region-pos.xyz", rows, short)):
            if use[name]:
                self.files[name] = Trajectory(path(name), [self.symbols[k] for k in part]), list(part)
                self.every[name] = steps
        self.written = {}

    def due(self, step):
        """Names of the files (and "table") that need this step."""
        return [name for name, every in self.every.items()
                if name not in self.written or step//every > self.written[name]//every]

    def next_step(self, step):
        """The next step that any file needs, or None."""
        return min(((step//every+1)*every for every in self.every.values()), default=None)

    def add(self, step, time_ps, x, potential, kinetic=None, solute=None):
        """x in A, energies in kJ/mol. solute: A and B as whole molecules, if x has them wrapped."""
        self.last = step, time_ps, x, potential, kinetic, x[:self.size] if solute is None else solute
        self.write(self.due(step))

    def write(self, names):
        step, time_ps, x, potential, kinetic, solute = self.last
        for name in names:
            if name == "table":
                if self.table is None:
                    REPORT.section("MOLECULAR DYNAMICS")
                    self.table = REPORT.table("MD", [("Step", "9d"), ("Time [fs]", "12.1f"), ("E pot [Eh]", "17.8f"),
                                                     ("E kin [Eh]", "15.8f"), ("Temp [K]", "9.2f")])
                self.table.row(step, 1000*time_ps, potential/KJ, kinetic/KJ, 2*kinetic/(self.dof*GAS))
            else:
                trajectory, part = self.files[name]
                trajectory.add(step, x if name == "system-pos.xyz" else solute[part], potential/KJ, 1000*time_ps)
            self.written[name] = step

    def close(self):
        """Put the last frame into every file that does not have it yet."""
        if self.last:
            self.write([name for name in self.every if self.written.get(name) != self.last[0]])

    def finish(self, lattice):
        """close() and last.xyz. lattice: the three box vectors in A."""
        self.close()
        if self.final:
            step, time_ps, x, potential, *_ = self.last
            title = final_title("last", potential/KJ, lattice=lattice, Step=step, Time_fs=f"{1000*time_ps:.3f}")
            self.final.write_text(frame(self.symbols, x, title), encoding="utf8")
