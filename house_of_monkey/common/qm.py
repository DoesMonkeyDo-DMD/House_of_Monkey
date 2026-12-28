"""One energy and gradient interface. Hartree and bohr everywhere.

Any engine is an object with .symbols, .method, .solvent, .charge and
engine(x) -> (energy, gradient), where x is an (N, 3) array in bohr.
GFN2-xTB (XTB) is what the programs use. GXTB is an engine that no input can choose yet; ORCA and TURBOMOLE can
follow the same shape.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from . import xyz as _xyz
from .messages import advise
from .report import Scf

BOHR = 0.529177210903          # angstrom


class XTB:
    """GFN2-xTB through tblite, in gas phase or ALPB implicit solvent."""

    def __init__(self, symbols, x, solvent="", charge=0, method="GFN2-xTB"):
        from ase.data import atomic_numbers
        from tblite.interface import Calculator
        numbers = np.array([atomic_numbers[s] for s in symbols])
        if (numbers.sum()-charge) % 2:
            raise ValueError("Odd number of electrons: only closed-shell systems are supported")
        self.symbols, self.solvent, self.charge, self.method = list(symbols), solvent, charge, method
        self.calculator = Calculator(method, numbers, np.asarray(x, float), charge=charge)
        if solvent:
            self.calculator.add("alpb-solvation", solvent)
        self.calculator.set("verbosity", 0)
        self.calculator.set("accuracy", .01)     # clean forces for numerical Hessians
        self.last = None

    def __call__(self, x):
        self.calculator.update(positions=np.asarray(x, float))
        self.last = self.calculator.singlepoint(self.last)
        energy, gradient = float(self.last.get("energy")), np.array(self.last.get("gradient"))
        if not np.isfinite(energy) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite energy or gradient")
        return energy, gradient


class GXTB:
    """g-xTB through the separate xtb binary named by GXTB_BINARY, with the interface of XTB.

    Gas phase only. Not reachable from any input yet. The published binary does not start on the SUT cluster
    (its kernel is too old). Every call runs in its own new folder, so no restart file is carried over and the
    same geometry gives the same numbers. There is never a fall back to GFN2-xTB.
    """

    def __init__(self, symbols, x, solvent="", charge=0, timeout=600.):
        from ase.data import atomic_numbers
        if solvent:
            raise advise(ValueError(f"g-xTB cannot be used with a solvent model ({solvent})"),
                              "It has no solvent model that fits optimisations yet.", ["Use the gas phase, or GFN2-xTB."])
        if (sum(atomic_numbers[s] for s in symbols)-charge) % 2:
            raise ValueError("Odd number of electrons: only closed-shell systems are supported")
        self.binary = os.environ.get("GXTB_BINARY", "")
        if not self.binary or not os.path.isfile(self.binary):
            raise advise(RuntimeError(f"g-xTB binary not found: GXTB_BINARY is '{self.binary}'"),
                              "g-xTB is a separate program.", ["Set GXTB_BINARY to the xtb file of the g-xTB release."])
        self.binary = os.path.abspath(self.binary)       # the call runs in another folder
        self.symbols, self.solvent, self.charge, self.timeout = list(symbols), "", charge, timeout
        self.method = "g-xTB"
        self(x)          # fails here, not hours later, if the binary does not work; also reads its version

    def __call__(self, x):
        x = np.asarray(x, float)
        number = len(self.symbols)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="gxtb_") as folder:
            folder = Path(folder)
            rows = "".join(f"{s} {a:.14f} {b:.14f} {c:.14f}\n" for s, (a, b, c) in zip(self.symbols, x*BOHR))
            (folder/"m.xyz").write_text(f"{number}\n\n{rows}", encoding="utf8")
            command = [self.binary, "m.xyz", "--gxtb", "--grad", "--acc", "0.01", "--chrg", str(self.charge)]
            try:
                done = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True,
                                      errors="replace", timeout=self.timeout)
            except subprocess.TimeoutExpired:
                raise advise(RuntimeError(f"g-xTB did not finish within {self.timeout:g} s"),
                                  "One energy and gradient took too long.", ["Check the binary and the machine."])
            except OSError as error:
                raise advise(RuntimeError(f"g-xTB does not start: {error}"), "", ["Check GXTB_BINARY."])
            if done.returncode:
                last = " | ".join((done.stdout+done.stderr).strip().splitlines()[-3:])
                raise advise(RuntimeError(f"g-xTB stopped with exit code {done.returncode}: {last}"),
                                  "The binary reported a failure, for example no SCF convergence.")
            # only a g-xTB calculation prints this; a plain xtb would ignore --gxtb and run GFN2-xTB
            version = re.search(r"\* xtb version (.+?\))", done.stdout)
            if "core increment energy" not in done.stdout or not version:
                raise advise(RuntimeError(f"{self.binary} did not run g-xTB"),
                                  "Its output is not that of a g-xTB calculation.",
                                  ["Set GXTB_BINARY to the xtb file of the g-xTB release."])
            method = f"g-xTB (xtb {version.group(1)})"
            if self.method not in ("g-xTB", method):
                raise advise(RuntimeError(f"g-xTB changed during the job: {self.method}, now {method}"),
                                  "One job uses one method and one version.")
            self.method = method
            try:
                energy = float((folder/"energy").read_text().split("\n")[1].split()[1])
                lines = (folder/"gradient").read_text().replace("D", "E").splitlines()
                same = float(lines[1].split("SCF energy =")[1].split()[0])
                body = [line.split() for line in lines[2:lines.index("$end")]]
                if len(body) != 2*number or any(len(r) != 4 for r in body[:number]) \
                        or any(len(r) != 3 for r in body[number:]):
                    raise ValueError(f"not {number} atoms in the gradient file")
                gradient = np.array(body[number:], float)
            except (OSError, ValueError, IndexError) as error:
                raise advise(RuntimeError(f"g-xTB result cannot be read: {error}"),
                                  "The energy or gradient file is missing or not complete.")
        if not np.isfinite(energy) or not np.isfinite(gradient).all():
            raise ValueError("Nonfinite energy or gradient")
        if abs(same-energy) > 1e-9:
            raise advise(RuntimeError(f"g-xTB energy {energy} and gradient ({same}) are not from one calculation"))
        return energy, gradient


def read_xyz(path):
    """Symbols and coordinates in bohr of the first frame."""
    lines = path.read_text(encoding="utf8").splitlines()
    rows = [line.split() for line in lines[2:2+int(lines[0])]]
    if len(rows) != int(lines[0]):
        raise ValueError(f"{path}: truncated XYZ file")
    return [r[0] for r in rows], np.array([r[1:4] for r in rows], float)/BOHR


def write_xyz(path, symbols, x, comment=""):
    path.write_text(_xyz.frame(symbols, np.round(np.asarray(x)*BOHR, 8), comment), encoding="utf8")


class _Terms(Scf):
    """Also keeps the energy terms that tblite prints at verbosity 2."""

    def __init__(self, report):
        super().__init__(report)
        self.terms = {}

    def __call__(self, line):
        super().__call__(line)
        words = line.split()
        if len(words) == 4 and words[1] == "energy" and words[3] == "Eh":
            self.terms[words[0]] = float(words[2])


def describe(report, name, symbols, x, solvent="", charge=0, method="GFN2-xTB"):
    """Single point with the full XTB| block. x in bohr. Returns the energy in hartree.

    This only prints: if it fails, it writes a warning and returns None, so the run and its tables go on.
    """
    try:
        return _describe(report, name, symbols, x, solvent, charge, method)
    except (RuntimeError, ValueError) as error:
        report.warning(f"No XTB block for {name}: {error}")


def _describe(report, name, symbols, x, solvent, charge, method):
    from ase.data import atomic_numbers
    from tblite.interface import Calculator
    scf = _Terms(report)
    calculator = Calculator(method, np.array([atomic_numbers[s] for s in symbols]), np.asarray(x, float),
                            charge=charge, logger=scf)
    if solvent:
        calculator.add("alpb-solvation", solvent)
    calculator.set("verbosity", 2)
    result = calculator.singlepoint()
    energy, gradient = float(result.get("energy")), np.array(result.get("gradient"))
    levels, filled = np.ravel(result.get("orbital-energies"))*27.211386246, np.ravel(result.get("orbital-occupations"))
    homo = int(np.flatnonzero(filled > .5).max())
    report.section(f"XTB RESULT FOR {name}")
    report.value("XTB", "Method", method)
    report.value("XTB", "Medium", f"ALPB {solvent}" if solvent else "gas")
    report.value("XTB", "Atoms", len(symbols))
    report.value("XTB", "Electrons", f"{filled.sum():.1f}")
    report.value("XTB", "Charge", charge)
    report.value("SCF", "Cycles", scf.cycles)
    for term in ("electronic", "repulsion", "dispersion", "interaction"):
        if term in scf.terms:
            report.value("ENERGY", term.capitalize()+" energy", f"{scf.terms[term]:.10f}", "hartree")
    report.value("ENERGY", "Total energy", f"{energy:.10f}", "hartree")
    report.value("XTB", "Maximum gradient", f"{np.abs(gradient).max():.8f}", "Eh/bohr")
    report.value("XTB", "HOMO", f"{levels[homo]:.4f}", "eV")
    if homo+1 < len(levels):
        report.value("XTB", "LUMO", f"{levels[homo+1]:.4f}", "eV")
        report.value("XTB", "HOMO-LUMO gap", f"{levels[homo+1]-levels[homo]:.4f}", "eV")
    report.value("XTB", "Dipole moment", f"{np.linalg.norm(result.get('dipole'))*2.541746:.4f}", "debye")
    if report.shows("high"):
        table = report.table("CHARGE", [("Atom", "6d"), ("Element", ">7s"), ("Charge [e]", "12.6f")])
        for number, (symbol, q) in enumerate(zip(symbols, result.get("charges")), 1):
            table.row(number, symbol, float(q))
    return energy
