"""From a Baboon CI-NEB pair to checked RS, TS and PD frequency files for Hanuman.

    python -m house_of_monkey.common.saddle <run>/neb/<pair> --out <new folder> [--solvent ethanol]

1. Refine TS_guess.xyz to a true saddle (exactly 1 imaginary mode).
2. Go downhill from the saddle in both directions to two minima.
3. Require the bonds of those minima to match Baboon's RS and PD.
4. Write rs/ts/pd.freq.json, XYZ files, report.json and a Hanuman input.

With `moving` (a list of atoms), the other atoms are frozen, as solvent is in a box. Translation and rotation are
then real motions: nothing is projected out, the Hessian is partial and there are no zero modes.

RS and PD are the minima connected to this saddle. They can be a different contact
geometry from Baboon's endpoints; report.json gives the distance and energy difference.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from . import freq
from .qm import BOHR, XTB, read_xyz, write_xyz
from .xyz import final_title

GTOL = 2e-5                    # hartree/bohr, largest component
KJ = 2625.499639
REFRESH = 8                    # steps between exact Hessians


def rfo_step(values, force, uphill=None):
    """Rational-function step in the eigenvector basis; optionally climb one mode."""
    step = np.zeros(len(values))
    rest = np.arange(len(values)) != (-1 if uphill is None else uphill)
    if uphill is not None:
        v, f = values[uphill], force[uphill]
        shift = (v+np.sqrt(v*v+4*f*f))/2
        step[uphill] = -f/(v-shift) if abs(v-shift) > 1e-12 else 0.
    augmented = np.diag(np.append(values[rest], 0.))
    augmented[-1, :-1] = augmented[:-1, -1] = force[rest]
    shift = np.linalg.eigvalsh(augmented)[0]
    gap = values[rest]-shift
    step[rest] = np.where(np.abs(gap) > 1e-12, -force[rest]/np.where(gap == 0, 1, gap), 0.)
    return step


def update(matrix, dx, dg):
    """Bofill update: works for minima and saddles."""
    error = dg-matrix@dx
    square, dot = dx@dx, error@dx
    if square < 1e-20 or error@error < 1e-24:
        return matrix
    weight = dot**2/(square*(error@error))
    powell = (np.outer(error, dx)+np.outer(dx, error))/square-dot*np.outer(dx, dx)/square**2
    if abs(dot) < 1e-14:
        return matrix+powell
    return matrix+weight*np.outer(error, error)/dot+(1-weight)*powell


def optimize(engine, x, saddle=False, follow=None, trust=.15, steps=200, gtol=GTOL, trace=None, moving=None):
    """Minimum or first-order saddle. The Hessian is updated between steps, recalculated
    every REFRESH steps or after a rejected step, and always exact at the final geometry.

    trust is the largest move of one atom in bohr. A downhill run with a small trust
    stays in the valley it starts in. Returns x, energy, gradient, frequencies, nzero.
    trace(x, energy, gradient) is called for the start and after every accepted step.
    moving: atoms that may move (all others are frozen); None moves all and removes translation and rotation.
    follow is given for every atom, also with moving.
    """
    x = np.array(x, float)
    masses, limit = freq.masses_of(engine.symbols), trust
    partial = moving is not None
    part = list(moving) if partial else slice(None)
    if partial and follow is not None:
        follow = np.reshape(follow, x.shape)[part].ravel()
    energy, gradient = engine(x)
    if trace:
        trace(x, energy, gradient)
    matrix, age, first = None, 0, True
    for _ in range(steps):
        done = np.abs(gradient[part]).max() < gtol
        if matrix is None or age >= REFRESH or (done and age):
            matrix, age = freq.hessian(engine, x, moving), 0
        if done:
            cm, modes, count = freq.frequencies(matrix, x[part], masses[part], partial)
            extra = len(freq.imaginary(cm))-int(saddle)
            if extra == 0:
                return x, energy, gradient, cm, count
            if extra < 0:
                raise ValueError("Saddle search ended at a minimum")
            # Leave a higher-order point along its unwanted downhill mode.
            x = x.copy()
            x[part] += .1*modes[:, int(saddle)].reshape(-1, 3)/np.abs(modes[:, int(saddle)]).max()
            energy, gradient = engine(x)
            if trace:
                trace(x, energy, gradient)
            matrix = None
            continue
        if partial:
            basis = np.eye(len(matrix))
        else:
            basis = np.linalg.svd(freq.rigid(x, np.ones(len(x))), full_matrices=True)[0]
            basis = basis[:, freq.rigid(x, np.ones(len(x))).shape[1]:]
        values, vectors = np.linalg.eigh(basis.T@matrix@basis)
        axes = basis@vectors
        climb = None
        if saddle:
            if first and (values < -1e-5).sum() == 1 and np.abs(gradient[part]).max() < 1e-3:
                follow = None      # already at a saddle: its own mode is right, a path direction may not be
            first = False
            climb = 0 if follow is None else int(np.argmax(np.abs(axes.T@follow)))
            follow = axes[:, climb]
        move = (axes@rfo_step(values, axes.T@gradient[part].ravel(), climb)).reshape(-1, 3)
        size = np.linalg.norm(move, axis=1).max()
        while True:
            scale = min(1., trust/max(size, 1e-15))
            trial = x.copy()
            trial[part] += scale*move
            new_energy, new_gradient = engine(trial)
            worse = (np.linalg.norm(new_gradient[part]) > 2*np.linalg.norm(gradient[part])+1e-4 if saddle
                     else new_energy > energy+1e-8)
            if not worse:
                break
            if age:            # the updated Hessian may be the reason: recalculate it
                break
            trust = min(trust, scale*size)/3
            if trust < 1e-5:
                raise ValueError("Optimization stalled")
        if worse:
            matrix = None
            continue
        matrix = update(matrix, (trial-x)[part].ravel(), (new_gradient-gradient)[part].ravel())
        age += 1
        x, energy, gradient = trial, new_energy, new_gradient
        if trace:
            trace(x, energy, gradient)
        trust = min(limit, 1.5*trust)
    raise ValueError(f"Optimization did not converge in {steps} steps")


def descend(engine, x, limit=.2, steps=600, gtol=5e-4, trace=None, moving=None):
    """Fast downhill run (L-BFGS, no Hessian) to see which molecules a saddle reaches.

    No atom moves more than limit bohr per step. The end point is close to the minimum but
    not tightly converged, so it must not be used for frequencies. Atoms not in moving stay where they are.
    """
    x = np.array(x, float)
    mask = np.ones_like(x)
    if moving is not None:
        mask[:] = 0
        mask[list(moving)] = 1

    def value(y):
        energy, gradient = engine(y)
        return energy, gradient*mask

    energy, gradient = value(x)
    if trace:
        trace(x, energy, gradient)
    top, pairs, cap = energy, [], limit
    for _ in range(steps):
        if np.abs(gradient).max() < gtol and top-energy > 4e-4:
            return x, energy, gradient, None, None
        q, saved = gradient.ravel().copy(), []
        for s, y in reversed(pairs):
            saved.append((s@q)/(s@y))
            q -= saved[-1]*y
        q *= (pairs[-1][0]@pairs[-1][1])/(pairs[-1][1]@pairs[-1][1]) if pairs else 1.
        for (s, y), factor in zip(pairs, reversed(saved)):
            q += (factor-(y@q)/(s@y))*s
        move = -q.reshape(x.shape)
        move *= min(1., cap/max(np.linalg.norm(move, axis=1).max(), 1e-15))
        new_energy, new_gradient = value(x+move)
        if new_energy > energy+1e-6:
            pairs, cap = [], cap/3
            if cap < 1e-5:
                raise ValueError("Downhill run stalled")
            continue
        s, y = move.ravel(), (new_gradient-gradient).ravel()
        if s@y > 1e-12:
            pairs = [*pairs, (s, y)][-20:]
        x, energy, gradient, cap = x+move, new_energy, new_gradient, min(limit, 2*cap)
        if trace:
            trace(x, energy, gradient)
    raise ValueError(f"Downhill run did not converge in {steps} steps")


def bonds(symbols, x, factor=1.3):
    """Bonded pairs from covalent radii."""
    from ase.data import atomic_numbers, covalent_radii
    r = np.array([covalent_radii[atomic_numbers[s]] for s in symbols])/BOHR
    distance = np.linalg.norm(x[:, None]-x[None], axis=2)
    return {(i, j) for i in range(len(x)) for j in range(i) if distance[i, j] < factor*(r[i]+r[j])}


def skeleton(symbols, pairs):
    """Bonds with equivalent hydrogens treated as identical: heavy-atom bonds and H counts."""
    heavy = frozenset(p for p in pairs if "H" not in (symbols[p[0]], symbols[p[1]]))
    carriers = sorted(tuple(sorted(k if symbols[k] != "H" else -1 for k in p)) for p in pairs if p not in heavy)
    return heavy, tuple(carriers)


class WrongSaddle(ValueError):
    """The saddle is real, but both sides are the same state, so it is not the TS of this step."""


class Intermediate(ValueError):
    """The saddle is real but one side is not RS or PD, so the reaction has another step."""
    def __init__(self, message, ts, other):
        super().__init__(message)
        self.ts, self.other = ts, other


def rmsd(a, b):
    """Best-fit distance between two geometries, in angstrom."""
    a, b = a-a.mean(0), b-b.mean(0)
    u, s, v = np.linalg.svd(a.T@b)
    s[-1] *= np.sign(np.linalg.det(u@v))
    return float(np.sqrt(max(0., (a**2).sum()+(b**2).sum()-2*s.sum())/len(a))*BOHR)


def path_tangent(folder, symbols, guess):
    """Direction of the reaction path at the TS guess, or None without a pathway."""
    path = next((folder/n for n in ("path.xyz", "pathway.xyz") if (folder/n).is_file()), None)
    if path is None:
        return None
    lines, frames = path.read_text(encoding="utf8").splitlines(), []
    for start in range(0, len(lines)-len(symbols)-1, len(symbols)+2):
        frames.append([row.split()[1:4] for row in lines[start+2:start+2+len(symbols)]])
    frames = np.array(frames, float)/BOHR
    k = int(np.argmin([np.abs(f-guess).max() for f in frames]))
    if not 0 < k < len(frames)-1:
        return None
    tangent = (frames[k+1]-frames[k-1]).ravel()
    return tangent/np.linalg.norm(tangent)


def characterize(engine, guess, rs, pd, tangent=None, log=print, quick=False, trace=None, moving=None):
    """Return {role: (x, energy, gradient, frequencies, nzero)} and a report.

    quick checks only which states the saddle joins; its RS and PD have no frequencies.
    trace(kind) gives a step recorder for kind 'ts', 'downhill_1' or 'downhill_2'.
    moving: see optimize. Every check is the same.
    """
    recorder = trace or (lambda kind: None)
    symbols = engine.symbols
    exact = {"RS": bonds(symbols, rs), "PD": bonds(symbols, pd)}
    graph = {role: skeleton(symbols, pairs) for role, pairs in exact.items()}
    if graph["RS"] == graph["PD"]:
        raise ValueError("Reactant and product have the same bonds, so the path cannot be checked")
    steps = recorder("ts")
    ts = optimize(engine, guess, saddle=True, follow=tangent, gtol=1e-4 if quick else GTOL, trace=steps, moving=moving)
    if steps:
        steps.finish(1e-4 if quick else GTOL)
    x, energy, cm = ts[0], ts[1], ts[3]
    log(f"TS: 1 imaginary mode, {cm[0]:.1f} cm-1; moved {rmsd(x, guess):.2f} A from the guess")
    part = slice(None) if moving is None else list(moving)
    matrix = freq.hessian(engine, x, moving)
    mode = np.zeros_like(x)
    mode[part] = freq.frequencies(matrix, x[part], freq.masses_of(symbols)[part], moving is not None)[1][:, 0].reshape(-1, 3)
    result = {"TS": ts}
    for number, sign in enumerate((1, -1), 1):
        start, steps = x+sign*.1*mode/np.linalg.norm(mode, axis=1).max(), recorder(f"downhill_{number}")
        end = (descend(engine, start, trace=steps, moving=moving) if quick else
               optimize(engine, start, trust=.15, steps=600, trace=steps, moving=moving))
        limit = 5e-4 if quick else GTOL
        if quick and skeleton(symbols, bonds(symbols, end[0])) not in graph.values():
            # A flat stretch can look like a minimum. Only the strict search may call it a new state.
            end, limit = optimize(engine, end[0], trust=.15, steps=600, trace=steps, moving=moving), GTOL
        if steps:
            steps.finish(limit)
        found = bonds(symbols, end[0])
        role = next((r for r in graph if skeleton(symbols, found) == graph[r]), None)
        if role is None:
            name = lambda p: "-".join(f"{symbols[k]}{k+1}" for k in sorted(p))
            text = "; ".join(f"compared with {r}: formed {', '.join(map(name, sorted(found-exact[r]))) or 'none'}, "
                             f"broken {', '.join(map(name, sorted(exact[r]-found))) or 'none'}" for r in exact)
            raise Intermediate(f"This TS leads to another structure {(energy-end[1])*KJ:.1f} kJ/mol below it, not to "
                               f"RS or PD ({text}). The reaction has more than one step, and each step needs its "
                               "own TS. No rate files were written", x, end[0])
        if found != exact[role]:
            log(f"{role}: same molecules as Baboon's {role}, but equivalent hydrogens are exchanged")
        if role in result:
            raise WrongSaddle(f"Both sides of the saddle lead to {role}; it is not the TS of this reaction")
        result[role] = end
        log(f"{role}: minimum, {(energy-end[1])*KJ:.1f} kJ/mol below the TS")
    report = dict(imaginary_cm1=float(cm[0]), ts_rmsd_from_guess_A=rmsd(x, guess),
                  forward_barrier_kJ=(energy-result["RS"][1])*KJ, reverse_barrier_kJ=(energy-result["PD"][1])*KJ,
                  reaction_kJ=(result["PD"][1]-result["RS"][1])*KJ)
    for role, reference in (("RS", rs), ("PD", pd)):
        report[f"{role}_rmsd_from_baboon_A"] = rmsd(result[role][0], reference)
        report[f"{role}_energy_vs_baboon_kJ"] = (result[role][1]-engine(reference)[0])*KJ
    return result, report


def pair_files(folder):
    """File and state name of RS, TS and PD in a CI-NEB folder, for example rs_01-int_01_try2."""
    if (folder/"RS.xyz").is_file():        # runs made before the rs/int/pd names
        return ({role: folder/name for role, name in (("RS", "RS.xyz"), ("TS", "TS_guess.xyz"), ("PD", "PD.xyz"))},
                dict(RS="rs", TS="ts", PD="pd"))
    match = re.fullmatch(r"((?:rs|int|pd)_\d+)-((?:int|pd)_\d+)(?:_try\d+)?", folder.name)
    if match is None:
        raise ValueError(f"{folder} is not a CI-NEB folder such as rs_01-int_01")
    names = dict(RS=match[1], TS="ts", PD=match[2])
    files = {role: folder/f"{name}.xyz" for role, name in names.items()}
    if not files["TS"].is_file():
        files["TS"] = folder/"ts_guess.xyz"
    return files, names


def hanuman_input(names):
    species = "".join(f'    {role} "{names[role]}.freq.json"\n' for role in ("RS", "TS", "PD"))
    return (f'! HTST RRHO STRICT\n\n%species\n{species}end\n\n'
            '%thermo\n    Temperatures 283.15 298.15 313.15 328.15 343.15\nend\n\n'
            '%output\n    Thermo "thermo.dat"\n    kinetic "kinetic.dat"\nend\n')


def run(folder, out, solvent=None, log=print):
    folder, out = Path(folder).resolve(), Path(out)
    files, names = pair_files(folder)
    for path in files.values():
        if not path.is_file():
            raise ValueError(f"{path} not found. The pair needs a finished CI-NEB candidate")
    marker = next((p for p in (folder/"details/medium.txt", folder.parent/"medium.txt") if p.is_file()), None)
    medium = marker.read_text().strip() if marker else "gas"
    if solvent is None:
        solvent = medium.removeprefix("ALPB ")
    solvent = "" if solvent.lower() == "gas" else solvent
    read = {role: read_xyz(path) for role, path in files.items()}
    symbols, guess = read["TS"]
    if any(s != symbols for s, _ in read.values()):
        raise ValueError("RS, TS and PD do not have the same atom order")
    engine = XTB(symbols, guess, solvent)
    try:
        result, report = characterize(engine, guess, read["RS"][1], read["PD"][1],
                                      path_tangent(folder, symbols, guess), log)
    except Intermediate as error:
        out.mkdir(parents=True, exist_ok=False)
        write_xyz(out/"ts.xyz", symbols, error.ts, final_title("ts", engine(error.ts)[0], note="TS of one step only"))
        write_xyz(out/"intermediate.xyz", symbols, error.other,
                  final_title("intermediate", engine(error.other)[0], note="minimum on the unexpected side of this TS"))
        (out/"PROBLEM.txt").write_text(str(error)+"\n", encoding="utf8")
        raise
    out.mkdir(parents=True, exist_ok=False)
    source = dict(folder=str(folder), path_medium=medium,
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()})
    for role, (x, energy, gradient, cm, count) in result.items():
        name = names[role]
        freq.write(out/f"{name}.freq.json", freq.record(role, engine, x, energy, gradient, cm, count, source=source))
        write_xyz(out/f"{name}.xyz", symbols, x,
                  final_title(name, energy, (energy-result["RS"][1])*KJ, f"{engine.method} {solvent or 'gas'}"))
    report.update(start=names["RS"], end=names["PD"], method=engine.method, solvent=solvent or "gas", source=source)
    (out/"report.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    (out/"hanuman.inp").write_text(hanuman_input(names), encoding="utf8")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--solvent", help="ALPB solvent or gas (default: the medium of the CI-NEB run)")
    args = cli.parse_args()
    # One thread is fastest for molecules of this size. Run several pairs side by side instead.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.out.exists():
        raise SystemExit(f"ERROR: {args.out} already exists")
    try:
        report = run(args.folder, args.out, args.solvent)
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(f"ERROR: {error}")
    print(f"Barrier {report['forward_barrier_kJ']:.1f} forward, {report['reverse_barrier_kJ']:.1f} reverse, "
          f"reaction {report['reaction_kJ']:.1f} kJ/mol (electronic)\nWritten to {args.out}")


if __name__ == "__main__":
    main()
