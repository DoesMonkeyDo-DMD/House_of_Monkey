"""One command for all programs: python -m house_of_monkey baboon|caesar|hanuman <input>, or check."""
import importlib
import runpy
import subprocess
import sys

PROGRAMS = {"baboon": "reaction shapes, products and paths (CI-NEB)",
            "caesar": "the two molecules in a box of solvent",
            "hanuman": "rate constants and equilibrium"}
NEEDED = ("numpy", "scipy", "ase", "rdkit", "tblite", "openmm", "matplotlib")
WATER = ["O", "H", "H"], [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]], -5.0703830979      # GFN2-xTB, gas, Eh


def usage():
    print("Use:  monkey <program> <input file>\n")
    for name, text in PROGRAMS.items():
        print(f"  monkey {name:<8} job.inp    {text}")
    print("  monkey rates run_folder    rates for all steps of a finished Baboon run")
    print("  monkey check               are the libraries there, and do they work?")
    print("  monkey python file.py      a script with the same libraries")


def version(name):
    from importlib.metadata import version as find
    importlib.import_module(name)
    return find(name)


def energy():
    import numpy as np
    from .common.qm import BOHR, XTB
    symbols, x, expected = WATER
    x = np.array(x)/BOHR
    found = XTB(symbols, x)(x)[0]
    if abs(found-expected) > 1e-6:
        raise RuntimeError(f"water: {found:.8f} Eh, expected {expected:.8f}")
    return f"water {found:.8f} Eh"


def amber():
    from .caesar import ambertools
    if subprocess.run(ambertools.command("check", "."), capture_output=True, timeout=60).returncode:
        raise RuntimeError("needed only for PARAM of Caesar; see install/README.md")
    return "found"


def check():
    """Print what is there. Returns the number of missing or broken libraries that every user needs."""
    print(f"House of Monkey, Python {sys.version.split()[0]}")
    bad = 0
    for title, needed, rows in (
            ("Needed", True, [*((name, lambda name=name: version(name)) for name in NEEDED), ("GFN2-xTB energy", energy)]),
            ("Only for some jobs", False, [("AmberTools and Packmol", amber)])):
        print("\n"+title)
        for name, call in rows:
            try:
                state, text = "OK", call()
            except Exception as error:      # a broken library can raise anything
                state, text = "MISSING" if needed else "not there", (str(error).splitlines() or [type(error).__name__])[0]
                bad += needed
            print(f"  {name:<24}{state:<11}{text}")
    print("\n"+("Ready." if not bad else f"{bad} needed parts are missing or broken. Install again."))
    return bad


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        usage()
        return 0
    name, words = sys.argv[1].lower(), sys.argv[2:]
    if name == "check":
        return int(check() > 0)
    if name == "python" and words:
        return subprocess.call([sys.executable, *words])
    if name == "rates":
        from . import rates
        sys.argv = ["monkey rates", *words]
        return rates.main()
    if name not in PROGRAMS:
        print(f"There is no program {sys.argv[1]!r}.\n")
        usage()
        return 2
    sys.argv = [name, *words]
    runpy.run_module(f"house_of_monkey.{name}", run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
