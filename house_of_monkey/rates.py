"""Rates for every CI-NEB step of a finished Baboon run.

    monkey rates <run folder> [--ncpu 4]

For each step with a TS candidate: refine the TS, check that it joins both states, calculate the frequencies, then run
Hanuman. Results are in <run folder>/rates/<step>. Steps that already have a folder there are skipped; if only Hanuman is
missing there, it runs now.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


HIGH_START = 3.     # kJ/mol, the limit named in docs/USER_GUIDE.md


def start_note(out):
    """A rate counted from a shape well above Baboon's start of the step is too fast. The rate itself stays as it is."""
    try:
        report = json.loads((out/"report.json").read_text(encoding="utf8"))
        above, barrier = float(report["RS_energy_vs_baboon_kJ"]), float(report["forward_barrier_kJ"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if not above > HIGH_START:
        return ""
    return (f"\nWARNING: the rate starts from a shape {above:.1f} kJ/mol above Baboon's start of this step, so it is too "
            f"fast. Barrier without zero-point energy: {barrier:.1f} kJ/mol from this shape, {barrier+above:.1f} from "
            "Baboon's start.")


def call(folder, *words):
    root = str(Path(__file__).resolve().parents[1])
    path = os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, *map(str, words)], cwd=folder, capture_output=True, text=True, encoding="utf8",
                          errors="replace", env=dict(os.environ, PYTHONPATH=path, PYTHONIOENCODING="utf8"))
    return done.returncode, done.stdout+done.stderr


def step(run, name):
    """Returns (rates were written, text)."""
    out = run/"rates"/name
    if (out/"kinetic.dat").is_file():
        return True, f"=== {name}: already there, skipped"+start_note(out)
    if (out/"hanuman.inp").is_file():      # saddle.py writes this file last: the TS part is complete
        text = "The TS was finished before; only Hanuman was missing."
    elif out.exists():
        return False, (f"=== {name}: already there, skipped. It has no rates: "
                       +(f"see PROBLEM.txt in {out}" if (out/"PROBLEM.txt").is_file() else
                         f"it stopped too early. Rename this folder and start again: {out}"))
    else:
        out.parent.mkdir(exist_ok=True)
        code, text = call(run, "-m", "house_of_monkey.common.saddle", run/"neb"/name, "--out", out)
        if code or not (out/"hanuman.inp").is_file():
            return False, f"=== {name}: no rates\n{text.strip()}"
    code, result = call(out, "-m", "house_of_monkey.hanuman", "hanuman.inp")
    (out/"hanuman.out").write_text(result, encoding="utf8")
    if code or not (out/"kinetic.dat").is_file():
        return False, f"=== {name}: Hanuman stopped with exit code {code}, see hanuman.out\n{text.strip()}"
    return True, f"=== {name}: done\n{text.strip()}"+start_note(out)


def main():
    cli = argparse.ArgumentParser(prog="monkey rates", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("run", type=Path, help="folder of one Baboon run, for example Baboon_runs/20261228_120000_000000")
    cli.add_argument("--ncpu", type=int, default=4, help="steps at the same time, one core each (default 4)")
    args = cli.parse_args()
    run = args.run.resolve()
    table = run/"neb"/"neb.csv"
    if not table.is_file():
        sys.exit(f"ERROR: {table} not found. Give the folder of a finished Baboon run with MECHANISM.")
    with table.open(encoding="utf8") as f:
        names = [row["neb"] for row in csv.DictReader(f) if row["status"] in ("CI_candidate", "confirmed")]
    if not names:
        sys.exit("ERROR: this run has no TS candidate, so there are no rates to calculate.")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    good = 0
    with ThreadPoolExecutor(max(1, args.ncpu)) as pool:
        for done, text in pool.map(lambda name: step(run, name), names):
            good += done
            print(text, flush=True)
    print(f"\n{good} of {len(names)} steps have rates, in {run/'rates'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
