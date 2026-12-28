"""Text output with one strict layout for every module, after CP2K.

Every line starts with the tag of its module (OPT|, NEB|, TS|, XTB| ...), so a result can be
found with grep. Units stand in brackets. Lines are at most 80 columns.

    Low     stages, results and warnings
    Medium  one row per step and the full xTB block of final structures (default)
    High    also the SCF cycles of the optimizations
"""
import os

LEVELS = {"low": 0, "medium": 1, "high": 2}
WIDTH = 80


def level_name(value):
    name = value.strip().lower()
    if name not in LEVELS:
        raise ValueError(f"Print must be Low, Medium or High, not {value!r}")
    return name


def problem_lines(error, warning=False):
    """ERROR| (or WARNING|), then CAUSE|, TRY| and INPUT| where the error brings them (messages.Problem).

    A KeyError, IndexError or TypeError is a fault of the program: the file and line are named,
    and nothing is suggested.
    """
    import textwrap
    lines = []

    def add(tag, message, indent=""):
        for line in textwrap.wrap(message, WIDTH-len(tag)-3, subsequent_indent=indent,
                                  break_long_words=False, break_on_hyphens=False) or [""]:
            lines.append(f" {tag}| {line}".rstrip())

    first = "WARNING" if warning else "ERROR"
    if isinstance(error, (KeyError, IndexError, TypeError)):
        add(first, f"{type(error).__name__}: {error}")
        trace = error.__traceback__
        while trace and trace.tb_next:
            trace = trace.tb_next
        where = f" in {os.path.basename(trace.tb_frame.f_code.co_filename)}, line {trace.tb_lineno}" if trace else ""
        add("CAUSE", f"This looks like a fault of the program{where}. Please send the input file and "
                     "the complete output to the developer.")
        return lines
    add(first, str(error))
    # Some code wraps an error in a new one with a longer message: the advice is on the original.
    while error is not None and not hasattr(error, "suggestions"):
        error = error.__cause__
    if error is None:
        return lines
    if error.cause:
        add("CAUSE", error.cause)
    for number, suggestion in enumerate(error.suggestions, 1):
        first_line, *more = suggestion.split("\n")
        add("TRY", f"{number}. {first_line}", "   ")
        lines += [f" TRY|    {line}" for line in more]
    lines += [f" INPUT| {line}".rstrip() for line in error.example.splitlines()]     # never wrapped
    return lines


class Report:
    """Writes to a file, or to the screen when path is None. Safe to send to a worker process."""

    def __init__(self, path=None, level="medium", silent=False):
        self.path = None if path is None else os.fspath(path)
        self.level, self.silent = LEVELS[level_name(level)], silent
        self.files = {}          # choices of the input, such as {'print_opt_trj': False}

    def __repr__(self):
        return f"Report({list(LEVELS)[self.level]})"

    def shows(self, level):
        return not self.silent and self.level >= LEVELS[level]

    def saves(self, option, level):
        """True when the files of this option are written: the input decides, otherwise the print level."""
        return not self.silent and self.files.get(option, self.shows(level))

    def write(self, text=""):
        if self.silent:
            return
        if self.path is None:
            print(text, flush=True)
        else:
            with open(self.path, "a", encoding="utf8", newline="\n") as f:
                f.write(text+"\n")

    def section(self, title):
        self.write()
        self.write(" "+"-"*(WIDTH-1))
        self.write(" "+title.center(WIDTH-1).rstrip())
        self.write(" "+"-"*(WIDTH-1))

    def value(self, tag, label, value, unit=""):
        """' TAG| label [unit]            value', with the value ending in column 80."""
        left, value = f" {tag}| {label}"+(f" [{unit}]" if unit else ""), str(value)
        self.write(left+" "+value.rjust(WIDTH-len(left)-1))

    def text(self, tag, message):
        """A sentence, wrapped behind the tag. A long path stays in one piece."""
        import textwrap
        for line in textwrap.wrap(str(message), WIDTH-len(tag)-3, break_long_words=False, break_on_hyphens=False) or [""]:
            self.write(f" {tag}| {line}".rstrip())

    def table(self, tag, columns):
        """Start a table. columns: (title, format) pairs such as ('Energy [hartree]', '18.10f')."""
        table = Table(self, tag, columns)
        table.header()
        return table

    def check(self, tag, label, value, limit, unit=""):
        """Value, limit and YES/NO, as in the CP2K convergence block."""
        good = value <= limit
        left = f" {tag}| {label}"+(f" [{unit}]" if unit else "")
        self.write(f"{left:<45}{value:14.8f}{limit:14.8f}{'YES' if good else 'NO':>7}")
        return good

    def banner(self, message):
        self.write()
        self.write(" "+"*"*(WIDTH-1))
        self.write(" ***"+message.center(WIDTH-7)+"***")
        self.write(" "+"*"*(WIDTH-1))

    def warning(self, message):
        self.text("WARNING", message)

    def problem(self, error, warning=False):
        """An exception with its cause, what to try and the input lines to write."""
        for line in problem_lines(error, warning):
            self.write(line)


class Table:
    def __init__(self, report, tag, columns):
        self.report, self.tag = report, tag
        self.titles, self.formats = zip(*columns)
        self.widths = [max(len(t), int(f.lstrip("<>").split(".")[0].rstrip("dsfe"))) for t, f in columns]

    def header(self):
        self.report.write(f" {self.tag}| "+" ".join(t.rjust(w) for t, w in zip(self.titles, self.widths)))

    def row(self, *values):
        cells = ["-" if v is None else format(v, f) for v, f in zip(values, self.formats)]
        self.report.write(f" {self.tag}| "+" ".join(c.rjust(w) for c, w in zip(cells, self.widths)))


SILENT = Report(silent=True)


class Tee:
    """Screen and output file together. Every write is flushed, so the file can be followed live."""

    def __init__(self, screen, stream):
        self.screen, self.stream = screen, stream

    def write(self, text):
        for target in (self.screen, self.stream):
            target.write(text)
            target.flush()
        return len(text)

    def flush(self):
        self.screen.flush()

    def isatty(self):
        return False


class Scf:
    """Receives the lines tblite prints: counts the SCF cycles and shows them at Print High.

    Use as Calculator(..., logger=scf) with verbosity 1. The calculation itself is unchanged.
    """

    def __init__(self, report=SILENT):
        self.report, self.cycles, self.total = report, 0, 0

    def __call__(self, line):
        words = line.split()
        if len(words) == 4 and words[0].isdigit():
            if words[0] == "1":
                self.cycles = 0
                if self.report.shows("high"):
                    self.report.write(" SCF|  cycle        total energy    energy error   density error")
            self.cycles = int(words[0])
            self.total += 1
            if self.report.shows("high"):
                self.report.write(" SCF|"+line.rstrip())


class Steps:
    """One optimization: a table row and a trajectory frame per step, then the convergence block.

    trajectory None: no file. Call it as steps(x_angstrom, energy_hartree, gradient_hartree_per_bohr).
    """

    def __init__(self, report, tag, title, trajectory=None, scf=None):
        self.report, self.tag, self.title = report, tag, title
        self.trajectory, self.scf = trajectory, scf
        self.count, self.last, self.table = 0, None, None

    def __call__(self, x, energy, gradient):
        import numpy as np
        g = np.asarray(gradient, float)
        largest, rms = float(np.abs(g).max()), float(np.sqrt(np.mean(g**2)))
        change = None if self.last is None else energy-self.last[0]
        if self.trajectory is not None:
            self.trajectory.add(self.count, x, energy)
        if self.report.shows("medium"):
            if self.table is None:
                self.report.section(self.title)
            if self.table is None or self.report.shows("high"):
                self.table = self.report.table(self.tag, [
                    ("Step", "5d"), ("Energy [Eh]", "17.10f"), ("Change [Eh]", "13.4e"),
                    ("Max grad", "10.6f"), ("RMS grad", "10.6f"), ("SCF", "4d")])
            self.table.row(self.count, energy, change, largest, rms, self.scf.cycles if self.scf else None)
        self.last = energy, largest, rms
        self.count += 1

    def finish(self, limit, error=""):
        """limit: the tolerance on the largest gradient component, hartree/bohr."""
        if not self.report.shows("medium") or self.last is None:
            return
        energy, largest, _ = self.last
        self.report.write()
        self.report.write(f" {self.tag}| {'Convergence check':<{45-len(self.tag)-3}}{'Value':>14}{'Limit':>14}{'OK':>7}")
        self.report.check(self.tag, "Maximum gradient", largest, limit, "Eh/bohr")
        self.report.value(self.tag, "Final energy", f"{energy:.10f}", "hartree")
        self.report.value(self.tag, "Steps", self.count-1)
        if error:
            self.report.text(self.tag, "NOT CONVERGED: "+error)
        else:
            self.report.banner(self.title.upper()+" COMPLETED")
