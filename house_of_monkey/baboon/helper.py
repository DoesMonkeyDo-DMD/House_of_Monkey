"""H transfer carried by one or two solvent molecules (%mechanism HelperMolecule). Off unless a file is given.

For every chosen step: TS guesses with the helpers between the atom that loses the H and the atom that gets it,
each checked by house_of_monkey.common.saddle.characterize (one imaginary mode, joins both states). Energies are G and G100
from the separate molecules A + B (1 mol/L) and n helpers at HelperConcentration.
"""
from concurrent.futures import as_completed
import csv
import itertools
import time

import numpy as np
from rdkit import Chem
from scipy.optimize import minimize

from house_of_monkey.common import freq, saddle, thermo
from house_of_monkey.common.messages import advise
from house_of_monkey.common.qm import BOHR, XTB, read_xyz, write_xyz

RUN_AWAY_KJ = 150.
SECTORS = 6
RADII = dict(H=.31, B=.84, C=.76, N=.71, O=.66, F=.57, Si=1.11, P=1.07, S=1.05, Cl=1.02, Br=1.20, I=1.39)
# three guess shapes, as factors on the sum of covalent radii: bonds that break or form, then
# (donor-H, H-acceptor) at the first, a middle and the last link of the chain
KINDS = [
    dict(breaking=1.34, forming=1.19, first=(1.28, 1.28), middle=(1.23, 1.25), last=(1.29, 1.23)),    # together
    dict(breaking=1.48, forming=1.09, first=(1.11, 1.60), middle=(1.18, 1.34), last=(1.39, 1.13)),    # leaving first
    dict(breaking=1.20, forming=1.33, first=(1.49, 1.13), middle=(1.34, 1.18), last=(1.23, 1.29)),    # H first
]
SOLVENT_FORMULA = dict(water="H2O", methanol="CH4O", ethanol="C2H6O", acetonitrile="C2H3N", dmso="C2H6OS",
                       thf="C4H8O", toluene="C7H8", chloroform="CHCl3", dichloromethane="CH2Cl2", acetone="C3H6O")
EXAMPLE = ('%mechanism\n    HelperMolecule "ethanol.xyz"\n    HelperCount 2\n    HelperConcentration 17.1\n'
           '    HelperGuesses 12\nend')


class Stop(Exception):
    pass


def check_input(mechanism, raw):
    """mechanism: the settings with defaults filled in; raw: what the user wrote in %mechanism."""
    def fail(text, why, fixes):
        raise advise(ValueError(text), why, fixes, EXAMPLE)
    if not mechanism["helper_molecule"]:
        extra = sorted(k for k in raw if k.startswith("helper_"))
        if extra:
            fail(f"{', '.join(extra)} given without helper_molecule (HelperMolecule)", "No molecule carries the H.",
                 ["Give HelperMolecule, or remove the other Helper lines."])
        return
    if mechanism["helper_concentration"] <= 0:
        fail("HelperMolecule needs HelperConcentration in mol/L", "The free energy of a free helper depends on it.",
             ["Pure liquids: ethanol 17.1, methanol 24.7, water 55.3."])
    if mechanism["helper_count"] > 2:
        fail("HelperCount must be 1 or 2", "Longer chains are not supported.", ["Use HelperCount 2."])
    if not mechanism["confirm"]:
        fail("Confirm false cannot be used with HelperMolecule", "A helper TS is always checked.",
             ["Remove Confirm false."])


def helper_molecule(path):
    """(symbols, x in angstrom): the atom that gives and takes the H first, its H second."""
    from .molecules import load
    mol, symbols, _ = load(path)                        # neutral and closed shell, or an error
    x = np.array(mol.GetConformer().GetPositions())
    groups = [a for a in mol.GetAtoms() if a.GetSymbol() in ("O", "N", "S")
              and any(n.GetSymbol() == "H" for n in a.GetNeighbors())]
    if len(groups) != 1:
        raise advise(ValueError(f"{path}: needs exactly one atom with an O-H, N-H or S-H, found {len(groups)}"),
                     "The program does not guess which group carries the H.",
                     ["Use a simpler molecule, for example ethanol, methanol or water."], EXAMPLE)
    heavy = groups[0].GetIdx()
    hydrogen = min(n.GetIdx() for n in groups[0].GetNeighbors() if n.GetSymbol() == "H")
    order = [heavy, hydrogen]+[i for i in range(len(symbols)) if i not in (heavy, hydrogen)]
    return [symbols[i] for i in order], x[order]-x[heavy]


def check_start(path, elements):
    """Called before the survey, so that a wrong helper file does not stop a job after hours."""
    symbols = helper_molecule(path)[0]
    unknown = sorted(set(symbols)|set(elements))
    unknown = [e for e in unknown if e not in RADII]
    if unknown:
        raise advise(ValueError(f"HelperMolecule cannot be used with these elements: {', '.join(unknown)}"),
                     "The guess needs their covalent radii.", ["Remove HelperMolecule for this reaction."], EXAMPLE)


def solvent_note(symbols, solvent):
    if not solvent:
        return "HelperMolecule in the gas phase: the helpers are the only solvent molecules in the model."
    wanted = SOLVENT_FORMULA.get(solvent.lower())
    count = lambda s: {e: s.count(e) for e in set(s)}
    if wanted and count(symbols) != count([a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(
            dict(water="O", methanol="CO", ethanol="CCO", acetonitrile="CC#N", dmso="CS(C)=O", thf="C1CCOC1",
                 toluene="Cc1ccccc1", chloroform="ClC(Cl)Cl", dichloromethane="ClCCl",
                 acetone="CC(C)=O")[solvent.lower()])).GetAtoms()]):
        return f"HelperMolecule is not the solvent of ALPB ({solvent}). Allowed; check that this is what you mean."
    return ""


def transfer(symbols, before, after):
    """before, after: RDKit graphs of the two states, same atoms.

    Returns (H, atom it leaves, atom it goes to, [(i, j, forming)] for the other bonds), or a reason (str).
    """
    bonds = lambda g: {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in g.GetBonds()}
    first, second = bonds(before), bonds(after)
    broken, formed = first-second, second-first
    heavy_of = lambda pairs: {p[0] if symbols[p[1]] == "H" else p[1]: p for p in pairs}
    moving = [h for h in range(len(symbols)) if symbols[h] == "H"
              and any(h in p for p in broken) and any(h in p for p in formed)]
    if len(moving) != 1:
        return f"{len(moving)} H atoms move; this version searches steps with exactly one"
    h = moving[0]
    donor = next(k for p in broken if h in p for k in p if k != h)
    taker = next(k for p in formed if h in p for k in p if k != h)
    if any(symbols[k] not in ("C", "N", "O", "S") for k in (donor, taker)):
        return "the H does not move between C, N, O or S"
    other = [(i, j, False) for i, j in sorted(broken) if h not in (i, j)]
    other += [(i, j, True) for i, j in sorted(formed) if h not in (i, j)]
    return h, donor, taker, other


def rotation(axis, angle):
    axis = axis/np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3)+np.sin(angle)*k+(1-np.cos(angle))*k@k


def build_guess(job):
    """TS guess before relaxing (angstrom): symbols, x, springs, reaction direction, bond references."""
    symbols, n, number = list(job["symbols"]), job["n"], job["number"]
    h, donor, taker, heavy = job["transfer"]
    helper, hx = job["helper"]
    bases = [b for b in (job["ts"], job["start"], job["end"]) if b is not None]
    x = np.array(job["ts"] if job["ts"] is not None else bases[number % 2], float)
    size = len(symbols)
    rng = np.random.default_rng([job["seed"], n, number])
    kind = KINDS[number % len(KINDS)]
    mid = (x[donor]+x[taker])/2
    line = (x[taker]-x[donor])/np.linalg.norm(x[taker]-x[donor])
    first = np.cross(line, np.eye(3)[np.argmin(np.abs(line))])
    first /= np.linalg.norm(first)
    second = np.cross(line, first)
    rest = np.array([i for i in range(size) if i not in (h, donor, taker)])

    def spots(way):
        if n == 1:
            return [mid+way*2.3]
        return [mid+way*2.4-line*1.3, mid+way*2.4+line*1.3]

    ranked, same = [], np.random.default_rng([job["seed"], n])         # one ranking of the sectors for all guesses
    for sector in range(SECTORS):
        ways = [np.cos(t)*(np.cos(a)*first+np.sin(a)*second)+np.sin(t)*line for a, t in
                zip(same.uniform(sector, sector+1, 100)*2*np.pi/SECTORS, same.uniform(-.3, .3, 100))]
        room = [min((np.linalg.norm(x[rest]-p, axis=1).min() for p in spots(w)), default=9.) for w in ways]
        ranked.append((max(room), sector, ways[int(np.argmax(room))]))
    way = sorted(ranked, key=lambda t: -t[0])[number % SECTORS][2]
    places = [p+rng.normal(scale=.1, size=3) for p in spots(way)]
    helpers = []
    for k, spot in enumerate(places):
        target = places[k+1] if k+1 < n else x[taker]
        aim = (target-spot)/np.linalg.norm(target-spot)
        bond = hx[1]/np.linalg.norm(hx[1])
        axis = np.cross(bond, aim)
        turn = np.eye(3) if np.linalg.norm(axis) < 1e-8 else rotation(axis, np.arccos(np.clip(bond@aim, -1, 1)))
        base = hx@turn.T
        best = max((base@rotation(aim, a).T+spot for a in rng.uniform(0, 2*np.pi, 60)),
                   key=lambda t: np.linalg.norm(t[2:, None]-x[None], axis=2).min() if len(t) > 2 else 0.)
        helpers.append((len(symbols), len(symbols)+1))
        x, symbols = np.vstack([x, best]), symbols+list(helper)

    def far(y):                          # bond reference: the state with its helpers intact and far away
        for k in range(n):
            y = np.vstack([y, hx+[0, 0, 30.*(k+1)]])
        return y

    length = lambda i, j, factor: factor*(RADII[symbols[i]]+RADII[symbols[j]])
    springs, direction = [], np.zeros_like(x)
    chain = [(donor, h)]+helpers+[(taker, None)]           # each donor passes its H to the next heavy atom
    moved = []
    for k in range(len(chain)-1):
        d, moving = chain[k]
        a = chain[k+1][0]
        factors = kind["first"] if k == 0 else kind["last"] if k == len(chain)-2 else kind["middle"]
        first_length = length(d, moving, factors[0])
        ahead = (x[a]-x[d])/np.linalg.norm(x[a]-x[d])
        x[moving] = x[d]+ahead*first_length
        moved.append(moving)
        springs += [(d, moving, first_length), (moving, a, length(moving, a, factors[1]))]
        direction[moving] += ahead
    for i, j, forming in heavy:
        springs.append((i, j, length(i, j, kind["forming" if forming else "breaking"])))
        ahead = (x[j]-x[i])/np.linalg.norm(x[j]-x[i])*(1 if forming else -1)
        direction[i] += .4*ahead
        direction[j] -= .4*ahead
    return dict(symbols=symbols, x=x, springs=springs, direction=direction.ravel()/np.linalg.norm(direction),
                rs=far(np.array(job["start"], float)), pd=far(np.array(job["end"], float)), moved=moved)


def restrained(engine, x, springs, force=.4, steps=200):
    """Relax everything while the listed distances are held by springs. x and distances in bohr."""
    def total(flat):
        y = flat.reshape(-1, 3)
        energy, gradient = engine(y)
        gradient = gradient.copy()
        for i, j, d0 in springs:
            d = y[i]-y[j]
            r = np.linalg.norm(d)
            energy += force*(r-d0)**2
            g = 2*force*(r-d0)*d/r
            gradient[i] += g
            gradient[j] -= g
        return energy, gradient.ravel()
    done = minimize(total, x.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=steps, gtol=1e-3))
    return done.x.reshape(-1, 3)


def watch(deadline, run_away=False):
    lowest = [np.inf]

    def trace(x, energy, gradient):
        if deadline and time.time() > deadline:
            raise Stop("time limit")
        if run_away:
            lowest[0] = min(lowest[0], energy)
            if (energy-lowest[0])*thermo.KJ > RUN_AWAY_KJ:
                raise Stop("the TS search ran away")
    trace.finish = lambda limit: None            # saddle.characterize calls it after each stage
    return trace


def summarise(symbols, states, folder, tag):
    """Writes RS, TS, PD (xyz and freq.json) and returns their E, G, G100 in kJ/mol."""
    out = {}
    for role in ("RS", "TS", "PD"):
        x, energy, gradient, cm, count = states[role]
        engine = XTB(symbols, x, states["solvent"])
        freq.write(folder/f"{tag}_{role.lower()}.freq.json",
                   freq.record(role, engine, x, energy, gradient, cm, count, source=dict(stage="helper")))
        write_xyz(folder/f"{tag}_{role.lower()}.xyz", symbols, x, f"{role} E={energy:.8f} Eh")
        out[role] = dict(zip(("E", "G", "G100"), (energy*thermo.KJ, *thermo.both(symbols, x, energy, cm, count))))
    return out


def one_guess(job):
    """One TS guess of one step. Never raises for a chemical failure: the status says what happened."""
    result = dict(step=job["step"], number=job["number"], status="no_TS", reason="", rows=[])
    folder = job["folder"]
    tag = f"g{job['number']:02d}"
    if job["deadline"] and time.time() > job["deadline"]:
        return dict(result, status="time_limit", reason="Not started before the time limit")
    try:
        guess = build_guess(job)
        symbols = guess["symbols"]
        x, rs, pd = (guess[k]/BOHR for k in ("x", "rs", "pd"))
        engine = XTB(symbols, x, job["solvent"])
        x = restrained(engine, x, [(i, j, d/BOHR) for i, j, d in guess["springs"]])
        write_xyz(folder/f"{tag}_guess.xyz", symbols, x, "TS guess, not confirmed")
        x = saddle.optimize(engine, x, saddle=True, follow=guess["direction"], steps=400,
                            trace=watch(job["deadline"], True))[0]

        def check(at, first, second, name):
            states, _ = saddle.characterize(engine, at, first, second, guess["direction"], log=lambda text: None,
                                            trace=lambda kind: watch(job["deadline"]))
            states["solvent"] = job["solvent"]
            result["rows"].append(dict(kind=name, tag=f"{tag}{'' if name == 'step' else '_'+name}",
                                       **summarise(symbols, states, folder,
                                                   f"{tag}{'' if name == 'step' else '_'+name}")))
        try:
            check(x, rs, pd, "step")
            result["status"] = "confirmed"
        except saddle.Intermediate as error:
            result.update(status="another_step", reason=str(error))
            write_xyz(folder/f"{tag}_other_minimum.xyz", symbols, error.other, "new state")
            for name, ends in (("start-new", (rs, error.other)), ("new-end", (error.other, pd))):
                try:
                    check(error.ts, *ends, name)
                except ValueError:
                    pass
    except Stop as error:
        result.update(status="time_limit" if "time" in str(error) else "no_TS", reason=str(error))
    except (ValueError, RuntimeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as error:
        result["reason"] = f"{type(error).__name__}: {error}"[:300]
    return result


def rotors(symbols, x):
    """(axis atom, axis atom, atoms that turn): single bonds outside rings that do not only spin a CH3."""
    pairs = saddle.bonds(symbols, x)
    near = {i: {j for p in pairs if i in p for j in p if j != i} for i in range(len(x))}
    found = []
    for p in sorted(map(sorted, pairs)):
        i, j = p
        if "H" in (symbols[i], symbols[j]):
            continue
        for a, b in ((i, j), (j, i)):
            side, todo = {b}, [b]
            while todo:
                for k in near[todo.pop()]-side-({a} if b in side else set()):
                    if k != a:
                        side.add(k)
                        todo.append(k)
            if a in side or any(a in near[k] for k in side-{b}) or 2*len(side) > len(x):
                continue
            others = near[b]-{a}
            spin = others and all(symbols[k] == "H" for k in others) and symbols[b] == "C"
            double = len(near[a]) < 3 and symbols[a] == "C" or len(near[b]) == 1
            if not spin and not double:
                found.append((a, b, sorted(side-{b})))
    return found[:3]


PLANAR = 355.                             # sum of the three angles at N, degrees: above this it is flat (amide)


def amines(symbols, x):
    """Pyramidal N atoms. Returns [(N, H, a, b)]: one H, and moving it to the other side gives another shape because
    the two other groups differ or N is in a ring (axial and equatorial H); and the N atoms without H whose two forms
    differ in the same way (not handled)."""
    pairs = saddle.bonds(symbols, x)
    near = {i: sorted(j for p in pairs if i in p for j in p if j != i) for i in range(len(x))}
    mol = Chem.RWMol()
    for symbol in symbols:
        atom = Chem.Atom(symbol)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j in map(sorted, pairs):
        mol.AddBond(i, j, Chem.BondType.SINGLE)
    mol = mol.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))
    found, other = [], []
    for n, symbol in enumerate(symbols):
        if symbol != "N" or len(near[n]) != 3:
            continue
        ways = [(x[k]-x[n])/np.linalg.norm(x[k]-x[n]) for k in near[n]]
        if sum(np.degrees(np.arccos(np.clip(a@b, -1, 1))) for a, b in itertools.combinations(ways, 2)) > PLANAR:
            continue
        hydrogens = [k for k in near[n] if symbols[k] == "H"]
        ring = mol.GetAtomWithIdx(n).IsInRing()
        if len(hydrogens) == 1:
            a, b = [k for k in near[n] if k != hydrogens[0]]
            if rank[a] != rank[b] or ring:
                found.append((n, hydrogens[0], a, b))
        elif not hydrogens and (len({rank[k] for k in near[n]}) == 3 or ring):
            other.append(n)
    return found, other


def conformers(symbols, x):
    """Torsions of up to three bonds, and for an amine N both sides of its H."""
    turns = rotors(symbols, x)
    flips, other = amines(symbols, x)
    for n in other:
        print(f"HELPER: N{n+1} has no H and two different forms: only one of them is tried", flush=True)
    pairs = saddle.bonds(symbols, x)
    for angles in itertools.product((0, 1, 2), repeat=len(turns)):
        y = x.copy()
        for (a, b, side), k in zip(turns, angles):
            if k:
                y[side] = (y[side]-y[b])@rotation(y[b]-y[a], 2*np.pi*k/3).T+y[b]
        for chosen in itertools.product((False, True), repeat=len(flips)):
            z = y.copy()
            for flip, (n, hydrogen, a, b) in zip(chosen, flips):
                if flip:                                   # reflect the H through the plane of N, a and b
                    normal = np.cross(z[a]-z[n], z[b]-z[n])
                    normal /= np.linalg.norm(normal)
                    z[hydrogen] -= 2*((z[hydrogen]-z[n])@normal)*normal
            if saddle.bonds(symbols, z) == pairs or not (any(angles) or any(chosen)):
                yield z


TURNS = (([1., 1, 0], 1.7), ([1., 2, 3], 2.7))


def reference(job):
    """One conformer of a separate molecule or state, fully optimised. x in bohr.

    ALPB is not exactly the same in every orientation, so a small molecule can miss the force limit in one of them:
    it is then turned and tried again, at most twice, with the same limits.
    """
    name, symbols, x, solvent, deadline = job
    for turn in range(len(TURNS)+1):
        try:
            if deadline and time.time() > deadline:
                raise Stop("time limit")
            start = x if not turn else (x-x.mean(axis=0))@rotation(np.array(TURNS[turn-1][0]), TURNS[turn-1][1]).T
            engine = XTB(symbols, start, solvent)
            graph = saddle.skeleton(symbols, saddle.bonds(symbols, start))
            y, energy, _, cm, count = saddle.optimize(engine, start, steps=600, trace=watch(deadline))
            if saddle.skeleton(symbols, saddle.bonds(symbols, y)) != graph:
                raise ValueError("bonds changed on optimising")
            if turn:
                print(f"HELPER: {name} converged after it was turned ({turn})", flush=True)
            G, G100 = thermo.both(symbols, y, energy, cm, count)
            return name, dict(E=energy*thermo.KJ, G=G, G100=G100), ""
        except (Stop, ValueError, RuntimeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as error:
            reason = str(error)[:300]
            if "did not converge" not in reason:
                break
    return name, None, reason


def combine(done):
    """done: the results of reference(). Returns (lowest G and G100 per state, states without a value, notes).

    A state has no value if no conformer finished or one was stopped by the time limit.
    """
    found, lost, total = {}, {}, {}
    for name, values, reason in done:
        total[name] = total.get(name, 0)+1
        if values is None:
            lost.setdefault(name, []).append(reason)
        else:
            found.setdefault(name, []).append(values)
    refs, failed, notes = {}, {}, []
    for name, number in total.items():
        reasons = lost.get(name, [])
        late = [r for r in reasons if "time limit" in r]
        if late or name not in found:
            failed[name] = (late or reasons)[0]
            continue
        refs[name] = {k: min(v[k] for v in found[name]) for k in found[name][0]}
        if reasons:
            notes.append(f"{name}: {len(reasons)} of {number} conformers failed ({reasons[0]})")
    return refs, failed, notes


def zero_level(refs, n, concentration, key):
    """A + B (1 mol/L) and n free helpers at their concentration."""
    free = refs["helper"][key]+thermo.RT*np.log(24.4654*concentration)
    return refs["A"][key]+thermo.MOLAR+refs["B"][key]+thermo.MOLAR+n*free, free


def table(results, refs, order, n, concentration):
    """order: {step id: [state names before it on a path]}. Rows of barriers.csv, kJ/mol from the zero."""
    rows = []
    for step, before in order.items():
        mine = [r for r in results if r["step"] == step]
        confirmed = [(r["number"], row) for r in mine for row in r["rows"]]
        for kind in ("step", "start-new", "new-end"):
            group = sorted((row for _, row in confirmed if row["kind"] == kind), key=lambda row: row["TS"]["G100"])
            if not group:
                continue
            best = group[0]
            row = dict(step=step, part=kind, helpers=n, file=best["tag"],
                       found="found twice" if len(group) > 1 and group[1]["TS"]["G100"]-best["TS"]["G100"] <= 2
                       else "found once",
                       electronic_from_complex=round(best["TS"]["E"]-best["RS"]["E"], 1))
            for key in ("G", "G100"):
                zero, free = zero_level(refs, n, concentration, key)
                ts = best["TS"][key]+thermo.MOLAR-zero
                # the lowest helper complex on the start side, from any confirmed guess of this step
                complexes = [r for _, r in confirmed if r["kind"] in ("step", "start-new") or r["kind"] == kind]
                levels = [0.]+[r["RS"][key]+thermo.MOLAR-zero for r in complexes]
                levels += [refs[s][key]+thermo.MOLAR+n*free-zero for s in before if s in refs]
                row.update({f"TS_{key}": round(ts, 1), f"barrier_{key}": round(ts-min(levels), 1)})
            rows.append(row)
        if not any(r["step"] == step for r in rows):
            reasons = sorted({r["reason"] for r in mine if r["reason"]})
            rows.append(dict(step=step, part="step", helpers=n, found="no confirmed TS",
                             reason="; ".join(reasons)[:300]))
    return rows


FIELDS = ("step direction part helpers TS_G TS_G100 barrier_G barrier_G100 electronic_from_complex found file reason").split()


def write_barriers(folder, rows, zero_text):
    with (folder/"barriers.csv").open("w", newline="", encoding="utf8") as f:
        f.write(f"# kJ/mol. Zero: {zero_text}. Upper estimate: more guesses, more helpers, acid or base can give a "
                "lower barrier.\n")
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (folder/"READ_BEFORE_HANUMAN.txt").write_text(
        "A rate that Hanuman computes from the freq.json files of one TS here starts at the helper complex (rs), not "
        "at separate molecules. For the barrier from separate molecules use barriers.csv.\n", encoding="utf8")


def choose(mol, elements, nodes, steps, candidates):
    """Which steps get a helper search: those on a complete path when the steps that only need a shuttle count as
    open. Works on copies: the normal decisions never change because of it. Returns (jobs, notes)."""
    from .molecules import edit
    from .path_network import complete_paths, keep_stable_tautomers, label
    open_steps = [dict(s) for s in steps]
    for s in open_steps:
        if s.get("shuttle"):
            s.update(decision="possible", reason="")
    before = {s["id"] for s in open_steps if s["decision"] == "rejected"}
    keep_stable_tautomers(nodes, open_steps)
    notes = [f"not searched with a helper: {label(s)}: {s['reason']}" for s in open_steps
             if s["decision"] == "rejected" and s["id"] not in before]
    paths, jobs = complete_paths(nodes, open_steps), []
    for step in open_steps:
        on = [p for p in paths if step in p]
        options = [c for c in candidates.get(step["id"], ()) if c["end"] is not None
                   and (not c["reason"] or c.get("shuttle"))]
        if not on or not options:
            continue
        best = min(options, key=lambda c: (bool(c["reason"]), c["peak"]))
        first = edit(mol, best["start_edits"]) if best["start_edits"] else mol
        found = transfer(elements, first, edit(mol, best["end_edits"]))
        if isinstance(found, str):
            notes.append(f"not searched with a helper: {label(step)}: {found}")
            continue
        earlier = {}                      # states that a path reaches before this step, its own start among them
        for path in on:
            tag = "A.B"
            for other in path:
                if tag != "A.B":
                    node = nodes[tag]
                    earlier[node["smiles"]] = (node["xyz"] if "xyz" in node else node.get("structure"), node.get("state"))
                if other is step:
                    break
                tag = other["end"] if other["start"] == tag else other["start"]
        jobs.append(dict(step=step["id"], option=best, transfer=found, earlier=earlier,
                         from_c=any(elements[k] == "C" for k in found[1:3])))
    return jobs, notes


def write_references(folder, refs, labels):
    """The separate molecules and states behind the zero and the barriers, so that a number can be traced."""
    with (folder/"references.csv").open("w", newline="", encoding="utf8") as f:
        f.write("# kJ/mol (absolute), lowest over the conformers, 1 atm, 298.15 K\n")
        writer = csv.writer(f)
        writer.writerow(["species", "E", "G", "G100"])
        for name, v in refs.items():
            writer.writerow([labels.get(name, name), *(f"{v[k]:.2f}" for k in ("E", "G", "G100"))])


def run(pool, args, elements, plan, rows, root, log, labels):
    """Separate molecules, then the guesses of every planned step. Returns the rows of barriers.csv and the lines."""
    from .molecules import load
    from .path_network import text_edits
    n, lines = args.helper_count, []
    helper, hx = helper_molecule(args.helper_molecule)
    atoms = len(elements)+n*len(helper)
    lines.append(f"{len(plan)} steps x {args.helper_guesses} TS guesses, {atoms} atoms each, {n} helper(s)")
    if n == 1:
        lines.append("A chain of 2 helpers can give a much lower barrier: set HelperCount 2")
    note = solvent_note(helper, args.solvent)
    if note:
        log.warning(note)
    log.text("HELPER", lines[0])
    print("HELPER: "+lines[0], flush=True)
    folder = root/"helper"
    folder.mkdir()

    species = {}
    for name, path in (("A", args.A), ("B", args.B)):
        mol, symbols, _ = load(path)
        species[name] = symbols, np.array(mol.GetConformer().GetPositions())
    species["helper"] = helper, hx
    for item in plan:
        for name, (x, _) in item["earlier"].items():
            if x is not None:
                species[name] = elements, x
    tasks = [(name, symbols, y, args.solvent, args.deadline)
             for name, (symbols, x) in species.items() for y in conformers(symbols, x/BOHR)]
    refs, failed, notes = combine(pool.map(reference, tasks))
    for item in plan:
        for name, (x, _) in item["earlier"].items():
            if x is None:
                failed[name] = "no structure of this state was built"
    lines += notes
    write_references(folder, refs, {s: s for s in refs})

    jobs, order = [], {}
    for item in plan:
        option, step = item["option"], item["step"]
        ts = next((args.nebs/r["folder"]/"ts.xyz" for r in rows if r["id"] == step and r["status"] == "confirmed"
                   and r.get("edits") == text_edits(option["edits"])), None)
        target = folder/step
        target.mkdir()
        order[step] = list(item["earlier"])
        for number in range(args.helper_guesses):
            jobs.append(dict(step=step, number=number, n=n, symbols=elements, start=option["start"],
                             end=option["end"], transfer=item["transfer"], helper=(helper, hx), folder=target,
                             solvent=args.solvent, deadline=args.deadline, seed=int(step.lstrip("P") or 0),
                             ts=read_xyz(ts)[1]*BOHR if ts and ts.is_file() else None))
    results = []
    for work in as_completed([pool.submit(one_guess, job) for job in jobs]):
        result = work.result()
        results.append(result)
        print(f"HELPER {len(results)}/{len(jobs)}: {result['step']} g{result['number']:02d} {result['status']}",
              flush=True)
    results.sort(key=lambda r: (r["step"], r["number"]))

    missing = [name for name in ("A", "B", "helper") if name not in refs]
    if missing:
        out = [dict(step=s, part="step", helpers=n, found="no barrier",
                    reason="; ".join(f"{m}: {failed.get(m, 'not calculated')}" for m in missing)) for s in order]
    else:
        out = table(results, refs, order, n, args.helper_concentration)
        for row in out:
            lost = [s for s in order[row["step"]] if s in failed]
            if lost:
                for key in ("barrier_G", "barrier_G100"):
                    row.pop(key, None)
                row.update(found="no barrier", reason=f"a state before this step: {failed[lost[0]]}")
    for row in out:
        row["direction"] = labels.get(row["step"], row["step"]).replace("-", " -> ")     # the barrier is for this way
        item = next(i for i in plan if i["step"] == row["step"])
        if item["from_c"]:
            row["reason"] = "; ".join(filter(None, ("H from or to C", row.get("reason"))))
    write_barriers(folder, out, f"separate A + B (1 mol/L) and {n} helper(s) at {args.helper_concentration:g} mol/L")
    return out, lines


def lines_of(rows):
    out = []
    for r in rows:
        name = f"{r.get('direction', r['step'])} {'' if r['part'] == 'step' else r['part']}".strip()
        if "TS_G" in r and "barrier_G" in r:
            out.append(f"  {name:<20} barrier {r['barrier_G']:.1f} (G100 {r['barrier_G100']:.1f}), TS {r['TS_G']:.1f}; "
                       f"electronic from the complex {r['electronic_from_complex']:.1f}; {r['found']}"
                       + (f" ({r['reason']})" if r.get("reason") else ""))
        else:
            out.append(f"  {name:<20} {r['found']}: {r.get('reason', '')}")
    return out
