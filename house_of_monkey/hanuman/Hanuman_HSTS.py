#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Ananda Thongyu
# The rate calculation was translated from Fortran to Python from DL-FIND, file dlf_qts.f90 (routine dlf_htst_rate and the
# rotational partition function), and changed and extended in 2026. DL-FIND is under the same licence.
# Copyright 2010-2012 Johannes Kaestner (kaestner@theochem.uni-stuttgart.de),
# Judith B. Rommel (rommel@theochem.uni-stuttgart.de)
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
# version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty
# of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more details.
# The licence texts are in the files LICENSE and COPYING, and at https://www.gnu.org/licenses/.
"""
Hanuman_HSTS.py  --  HTST rates + full RRHO thermodynamics
======================================================

Math reference:
    $DLF/dlf_qts.f90 :: dlf_htst_rate
    + rotational_partition_function
    + Sackur-Tetrode / rigid rotor / harmonic oscillator thermodynamics

For every requested temperature T:
    k_f = (k_B T / 2π) (Qvib_TS/Qvib_RS) (Qrot_TS/Qrot_RS)
          exp(-β ΔE_f)                                    [RS -> TS]
    k_b = (k_B T / 2π) (Qvib_TS/Qvib_PD) (Qrot_TS/Qrot_PD)
          exp(-β ΔE_b)                                    [PD -> TS]
    K_eq = exp(-β (G_PD - G_RS))     [RS <-> PD]

Where Qvib = ∏ 1/(2 sinh(β ħω_i/2)) over real modes and
      Qrot = √(Ia Ib Ic) / σ (nonlinear) or I/σ (linear).

Species thermodynamics: G = H - TS, with
    H = E_elec + ZPE + H_vib + H_rot + H_trans
    S = S_vib + S_rot + S_trans
    (trans contributes S and H but cancels in unimolecular Δ values)

Usage:
    python -m house_of_monkey.hanuman hanuman.inp > hanuman.out
    python Hanuman_HSTS.py hanuman.inp > hanuman.out            the same, by file name

Input file keys:
    dscf_rs,  force_rs          reactant pair (unless orca_hess_rs is given)
    dscf_ts,  force_ts          TS pair (unless orca_hess_ts is given)
    dscf_pd,  force_pd          optional product pair -> k_b, K_eq
    orca_hess_rs/ts/pd          ORCA geometry, masses and vibrational frequencies
    orca_dat_rs/ts/pd           ORCA text output with FINAL SINGLE POINT ENERGY
                                (defaults to the .dat beside each Hessian)
    freq_rs/ts/pd               House of Monkey *.freq.json (house_of_monkey/common/freq.py); sets
                                nzero and trans_rot from its Hessian type
    orca_zero_cutoff            if explicitly set, use the legacy strict ORCA
                                mode-count check and cutoff (cm^-1)
    nzero     or  nzero_rs/ts/pd         mode-skipping count (dlf convention)
    mode_convention {dlf|auto}           default 'dlf'
    ts_validation {strict|warn}          default 'strict'; warn gives exploratory rates
    trans_rot {on|off}                   default 'on'
    tunneling {on|off}                   Wigner correction, default 'off'
    pressure_effect {on|off}             ideal-gas pressure in thermo, default 'off'
    pressure_atm [start end]            pressure range in atm when enabled
    pressure_step                       pressure increment in atm
    symmetry_rs, symmetry_ts, symmetry_pd  σ (default 1)
    ref_temp  298.15                     reference T for Section 0
    T_start, T_end, T_step               T grid by INCREMENT in K
                                         (T_step 50 -> 200, 250, 300, ...)
    T_start, T_end, T_steps, T_spacing   legacy: T_steps = number of points
    T_values 200 250 300                 explicit list of temperatures in K
    output    thermo.dat                  thermodynamic data
    kinetic   kinetic.dat                 kinetic data
    plot {on|off}                        default 'off'  (matplotlib figures)
    plot_format {png|pdf|svg|eps}        default 'png'
    plot_dpi  300                        figure resolution
"""

import difflib, importlib, os, re, sys, math, warnings
from collections import Counter
from pathlib import Path
from datetime import datetime
from time import perf_counter

# ===========================================================================
#  Physical constants
# ===========================================================================
CM1_TO_HARTREE   = 4.556_335_290e-6
KB_AU            = 3.166_811_563e-6
AU_TIME_INV      = 4.134_137_35e16
HARTREE_TO_KJMOL = 2625.499_639
R_SI             = 8.314_462_618
KB_SI            = 1.380_649e-23
H_PLANCK         = 6.626_070_15e-34
HARTREE_J        = 4.359_744_722e-18
AMU_KG           = 1.660_539_066_60e-27
BOHR_M           = 0.529_177_210_92e-10
P_STD_PA         = 101_325.0
ATM_TO_PA        = P_STD_PA
TWO_PI           = 2.0 * math.pi

MASSES = {
    'H': 1.008, 'He': 4.002602, 'C': 12.011, 'N': 14.007, 'O': 15.999,
    'F': 18.998403, 'S': 32.06, 'Cl': 35.45, 'P': 30.973762, 'Si': 28.085,
    'B': 10.81, 'Br': 79.904, 'I': 126.904, 'Se': 78.971,
}


# ===========================================================================
#  TURBOMOLE parsers
# ===========================================================================
def parse_energy(path):
    with open(path) as fh:
        for line in fh:
            m = re.search(r"total energy\s*=\s*(-?\d+\.\d+)", line)
            if m:
                return float(m.group(1))
    raise ValueError(f"no 'total energy' in {path}")


def parse_frequencies(path):
    freqs, in_block = [], False
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if "NORMAL MODES and VIBRATIONAL FREQUENCIES" in line:
                in_block = True; continue
            if not in_block:
                continue
            toks = line.split()
            if not toks or toks[0] != "frequency":
                continue
            for tok in toks[1:]:
                imag = tok.startswith("i")
                try:
                    v = float(tok[1:] if imag else tok)
                except ValueError:
                    break
                freqs.append(-v if imag else v)
    return freqs


def parse_coords(path):
    """Symbols + Cartesian coords (Bohr) from dscf atomic-coordinates block."""
    with open(path) as fh:
        lines = fh.readlines()
    start = None
    for i, line in enumerate(lines):
        if "atomic coordinates" in line and "isotop" in line.lower():
            start = i + 1; break
    if start is None:
        return [], []
    syms, xyz = [], []
    for line in lines[start:]:
        if not line.strip():
            break
        p = line.split()
        if len(p) < 4:
            break
        try:
            x, y, z = float(p[0]), float(p[1]), float(p[2])
        except ValueError:
            break
        syms.append(p[3].capitalize())
        xyz.append((x, y, z))
    return syms, xyz


def parse_orca_hess(path):
    """Read signed cm^-1 frequencies and atoms from an ORCA Hessian.

    ORCA stores the Cartesian Hessian in Eh/bohr^2, but this workflow uses its
    already diagonalized $vibrational_frequencies section. Coordinates in
    $atoms are in bohr and masses are the values used for the vibrational analysis.
    """
    with open(path, encoding='utf-8', errors='replace') as fh:
        lines = fh.readlines()

    def section(name):
        marker = '$' + name
        for i, line in enumerate(lines):
            if line.strip().lower() == marker.lower():
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                return j
        return None

    i = section('vibrational_frequencies')
    if i is None:
        raise ValueError(f"{path}: missing $vibrational_frequencies section")
    nfreq = int(lines[i].split()[0])
    freqs = []
    for line in lines[i + 1:]:
        if line.strip().startswith('$'):
            break
        p = line.split()
        if len(p) >= 2:
            try:
                int(p[0]); freqs.append(float(p[1]))
            except ValueError:
                continue
        if len(freqs) == nfreq:
            break
    if len(freqs) != nfreq:
        raise ValueError(f"{path}: expected {nfreq} frequencies, read {len(freqs)}")

    i = section('atoms')
    if i is None:
        raise ValueError(f"{path}: missing $atoms section")
    natoms = int(lines[i].split()[0])
    symbols, coords, masses = [], [], []
    for line in lines[i + 1:]:
        if line.strip().startswith('$'):
            break
        p = line.split()
        if len(p) >= 5:
            try:
                mass, x, y, z = map(float, p[1:5])
            except ValueError:
                continue
            symbols.append(p[0].capitalize()); masses.append(mass)
            coords.append((x, y, z))
        if len(symbols) == natoms:
            break
    if len(symbols) != natoms:
        raise ValueError(f"{path}: expected {natoms} atoms, read {len(symbols)}")
    if nfreq != 3 * natoms:
        raise ValueError(f"{path}: frequency count {nfreq} != 3*natoms ({3*natoms})")
    return freqs, symbols, coords, masses


def parse_orca_dat_energy(path):
    """Read the final electronic energy from an ORCA text output (.dat/.out)."""
    pattern = re.compile(
        r"FINAL SINGLE POINT ENERGY\s+([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)")
    energy = None
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            match = pattern.search(line)
            if match:
                energy = float(match.group(1))
    if energy is None:
        raise ValueError(f"{path}: no FINAL SINGLE POINT ENERGY found")
    return energy


# ===========================================================================
#  Mode selection (dlf vs auto)
# ===========================================================================
def advise(error, cause, suggestions, example=''):
    """Advice carried by an error; the handler prints it. As house_of_monkey/common/messages.py, which may be absent."""
    error.cause, error.suggestions, error.example = cause, list(suggestions), example
    return error


SPECIES_EXAMPLE = '%species\n    RS "rs_01.freq.json"\n    TS "ts.freq.json"\n    PD "pd_01.freq.json"\nend'


def missing_species(error):
    return advise(error, "A relative name is read from the folder of the input file.",
                  ["Check the file names and the folder."], SPECIES_EXAMPLE)


def check_result_files(outpath, kinpath, inputs):
    """output and kinetic must differ from each other and from every input file (Windows ignores case)."""
    def same(a, b):
        return os.path.normcase(a) == os.path.normcase(b) or (a.exists() and b.exists() and os.path.samefile(a, b))
    for key, path in (('output', outpath), ('kinetic', kinpath)):
        others = list(inputs) + ([outpath] if key == 'kinetic' else [])
        if any(same(path, other) for other in others):
            raise advise(ValueError(f"{key} {path.name} is also an input file or the other result file"),
                         "Writing the results would destroy it.",
                         [f"Give {key} a name of its own, or remove the line."])


def check_same_atoms(symbols):
    """symbols: {state: element of every atom}. A rate between different molecules means nothing."""
    counts = {label: Counter(atoms) for label, atoms in symbols.items()}
    first = next(iter(counts))
    for label, found in counts.items():
        if found != counts[first]:
            formula = lambda c: ''.join(f"{e}{n}" for e, n in sorted(c.items())) or 'no atoms read'
            raise advise(ValueError(f"{label} and {first} have different atoms: {formula(found)} and "
                                    f"{formula(counts[first])}"),
                         "All states of one reaction step hold the same atoms.",
                         ["Check that every file belongs to this step, with every molecule in it."])


def check_skipped(freqs_cm, nzero, is_ts, label, limit=50.0):
    """nzero must not remove a real vibration (dlf order: TS mode, then translations and rotations)."""
    skipped = freqs_cm[int(is_ts):nzero + int(is_ts)]
    real = [f for f in skipped if f > limit]
    if real:
        fits = len(skipped) - len(real)
        name = f"nzero_{label.lower()}"
        raise advise(ValueError(f"{label}: {name}={nzero} would drop a real vibration of "
                                f"{', '.join(f'{f:.1f}' for f in real)} cm^-1"),
                     "nzero is the number of translations and rotations in the file: 5 for a linear molecule, "
                     "6 otherwise, 0 if the file has none.",
                     [f"Set {name} {fits}, the number of skipped modes below {limit:g} cm^-1 in this file."],
                     f"%thermo\n    {name} {fits}\nend")


def mode_advice(error, counts):
    """counts: {'RS'|'TS'|'PD': number of imaginary modes} of the states that are wrong."""
    tries = []
    if 'TS' in counts and counts['TS'] == 0:
        tries.append('TS: it is not a saddle. Search again from the CI-NEB:\n'
                     'monkey python -m house_of_monkey.common.saddle <run>/neb/<pair> --out <new folder>')
    elif 'TS' in counts:
        tries.append('TS: optimise it more tightly. If the extra mode stays, it is not the TS of this step.')
    if set(counts) - {'TS'}:
        tries.append('RS/PD: optimise more tightly and repeat the Hessian. If the mode stays, displace along it '
                     'and optimise again.')
    if any(counts.values()):
        tries.append('A small imaginary mode often means a geometry that is not converged. Do not ignore or remove it.')
    return advise(error, 'A minimum has no imaginary mode; a transition state has exactly one.', tries)


def select_modes(freqs_cm, nzero, is_ts, convention, label):
    """Return positive vibrational frequencies in atomic units."""
    if convention == 'dlf':
        n_skip = nzero + (1 if is_ts else 0)
        if n_skip >= len(freqs_cm):
            raise ValueError(
                f"{label}: nzero={nzero} (+1 TS) leaves no modes "
                f"(N={len(freqs_cm)})")
        selected = freqs_cm[n_skip:]
        if any(f < -0.5 for f in selected):
            raise ValueError(f"{label}: an imaginary mode remains after skipping {n_skip} modes")
        bad = [f for f in selected if abs(f) < 0.5]
        if bad:
            warnings.warn(
                f"{label}: {len(bad)} near-zero/imag mode(s) still "
                f"included — increase nzero_{label.lower()}")
        return [f * CM1_TO_HARTREE for f in selected if f >= 0.5]
    else:  # auto
        return [f * CM1_TO_HARTREE for f in freqs_cm if f >= 1.0]


def select_exploratory_ts_modes(freqs_cm, nzero, convention):
    """Follow the configured mode order while excluding unstable modes."""
    if convention == 'dlf':
        n_skip = nzero + 1
        if n_skip >= len(freqs_cm):
            raise ValueError(f"TS: nzero={nzero} leaves no vibrational modes")
        selected = freqs_cm[n_skip:]
        cutoff = 0.5
    else:
        selected = freqs_cm
        cutoff = 1.0
    return [f * CM1_TO_HARTREE for f in selected if f >= cutoff]


def select_orca_modes(freqs_cm, is_ts, label, cutoff=1.0):
    """Select RRHO modes from ORCA's signed frequencies, removing rigid and TS modes."""
    imag = [f for f in freqs_cm if f < -cutoff]
    real = [f for f in freqs_cm if f > cutoff]
    near_zero = [f for f in freqs_cm if abs(f) <= cutoff]
    expected_imag = 1 if is_ts else 0
    if len(imag) != expected_imag:
        frequencies = ", ".join(f"{f:.2f}" for f in imag)
        details = f" ({frequencies} cm^-1)" if imag else ""
        raise mode_advice(ValueError(f"{label}: expected {expected_imag} imaginary mode(s), "
                                     f"found {len(imag)}{details} at cutoff {cutoff:g} cm^-1"), {label: len(imag)})
    if len(near_zero) < 5:
        warnings.warn(f"{label}: only {len(near_zero)} near-zero modes; check geometry/Hessian projection")
    return [f * CM1_TO_HARTREE for f in real]


def _classify(freqs_cm):
    imag = [f for f in freqs_cm if f < -0.5]
    zero = [f for f in freqs_cm if -0.5 <= f < 1.0]
    real = [f for f in freqs_cm if f >= 1.0]
    return imag, zero, real


def validate_stationary_points(data, labels, nzero, convention, hess_cfg,
                               orca_cutoff, ts_validation):
    """Require minima and a first-order saddle before reporting HTST rates."""
    problems = []
    warnings_list = []
    wrong = {}
    for label in labels:
        freqs = data[label][1]
        imag = [(index, frequency) for index, frequency in enumerate(freqs)
                if frequency < -0.5]
        expected = 1 if label == 'TS' else 0
        values = ", ".join(f"{frequency:.2f}" for _, frequency in imag)
        detail = f" ({values} cm^-1)" if imag else ""
        status = "PASS" if len(imag) == expected else (
            "WARN" if label == 'TS' and ts_validation == 'warn' else "FAIL")
        value("CHECK", f"{label}, {len(imag)} imaginary mode(s){detail}", status)
        if status == "FAIL":
            wrong[label] = len(imag)
            problems.append(f"{label} requires {expected} imaginary mode(s); found {len(imag)}{detail}")
        if status == "WARN":
            warnings_list.append(f"TS has {len(imag)} imaginary mode(s){detail}; rates are exploratory")
        if label == 'TS' and len(imag) == 1 and convention == 'dlf':
            strict_orca = hess_cfg[label] and orca_cutoff is not None
            if not strict_orca and imag[0][0] >= nzero[label] + 1:
                problems.append("TS reaction mode is retained by the DLF mode selection; "
                                "check nzero_ts and frequency ordering")
    if problems:
        error = ValueError("stationary-point validation failed: " + "; ".join(problems))
        raise mode_advice(error, wrong) if wrong else error
    value("CHECK", "Stationary points", "EXPLORATORY" if warnings_list else "VALIDATED")
    return warnings_list


# ===========================================================================
#  Inertia tensor  (Jacobi eigenvalue solver, pure Python)
# ===========================================================================
def _jacobi_eigen_sym3(A):
    A = [row[:] for row in A]
    for _ in range(100):
        p, q, off = 0, 1, abs(A[0][1])
        for i in range(3):
            for j in range(i + 1, 3):
                if abs(A[i][j]) > off:
                    off = abs(A[i][j]); p, q = i, j
        if off < 1e-13:
            break
        theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q])
        t = (1 if theta >= 0 else -1) / (abs(theta) + math.sqrt(theta * theta + 1))
        c = 1.0 / math.sqrt(t * t + 1)
        s = t * c
        Ap, Aq, Apq = A[p][p], A[q][q], A[p][q]
        B = [row[:] for row in A]
        B[p][p] = Ap - t * Apq
        B[q][q] = Aq + t * Apq
        B[p][q] = B[q][p] = 0.0
        for r in range(3):
            if r == p or r == q:
                continue
            Brp, Brq = A[r][p], A[r][q]
            B[r][p] = B[p][r] = c * Brp - s * Brq
            B[r][q] = B[q][r] = s * Brp + c * Brq
        A = B
    return sorted([A[0][0], A[1][1], A[2][2]])


def element_masses(symbols):
    """For files without masses (TURBOMOLE). An unknown element must not get a guessed mass."""
    unknown = sorted(set(symbols) - set(MASSES))
    if unknown:
        raise advise(ValueError(f"no mass for element {', '.join(unknown)}"),
                     "TURBOMOLE files are read without masses, and this element is not in the program's table.",
                     ["Use ORCA .hess or freq.json files, which hold the masses."])
    return [MASSES[s] for s in symbols]


def inertia_eigenvalues(symbols, coords_bohr, masses=None):
    """Principal moments of inertia in amu·Bohr² (sorted ascending). masses: those of the file."""
    masses = masses or element_masses(symbols)
    M = sum(masses)
    com = [sum(m * c[k] for m, c in zip(masses, coords_bohr)) / M
           for k in range(3)]
    I = [[0.0] * 3 for _ in range(3)]
    for m, c in zip(masses, coords_bohr):
        r = [c[k] - com[k] for k in range(3)]
        r2 = sum(x * x for x in r)
        for i in range(3):
            for j in range(3):
                I[i][j] += m * (r2 * (1 if i == j else 0) - r[i] * r[j])
    return _jacobi_eigen_sym3(I)


# ===========================================================================
#  Rotational & translational thermo
# ===========================================================================
def thermo_rot(I_amu, T, sigma):
    """Returns (S_rot[Ha/K], H_rot[Ha], Q_rot, is_linear)."""
    I_kg = [x * AMU_KG * BOHR_M ** 2 for x in I_amu]
    if I_kg[0] / I_kg[-1] < 1e-3:            # linear
        Q = 8.0 * math.pi ** 2 * I_kg[1] * KB_SI * T / (sigma * H_PLANCK ** 2)
        S_J = KB_SI * (math.log(Q) + 1.0)
        H_J = KB_SI * T
        return S_J / HARTREE_J, H_J / HARTREE_J, Q, True
    Ia, Ib, Ic = I_kg
    Q = ((math.sqrt(math.pi) / sigma)
         * (8.0 * math.pi ** 2 * KB_SI * T / H_PLANCK ** 2) ** 1.5
         * math.sqrt(Ia * Ib * Ic))
    S_J = KB_SI * (math.log(Q) + 1.5)
    H_J = 1.5 * KB_SI * T
    return S_J / HARTREE_J, H_J / HARTREE_J, Q, False


def thermo_trans(total_mass_amu, T, P_Pa=P_STD_PA):
    """Sackur–Tetrode: (S_trans[Ha/K], H_trans[Ha])."""
    m = total_mass_amu * AMU_KG
    V = KB_SI * T / P_Pa
    Lam = H_PLANCK / math.sqrt(2.0 * math.pi * m * KB_SI * T)
    Q = V / Lam ** 3
    S_J = KB_SI * (math.log(Q) + 2.5)
    H_J = 2.5 * KB_SI * T
    return S_J / HARTREE_J, H_J / HARTREE_J


# ===========================================================================
#  Vibrational partition function / entropy / enthalpy
# ===========================================================================
def vib_thermo(freqs_au, T):
    """Returns (ZPE, H_vib, S_vib) in Hartree, Hartree, Hartree/K."""
    beta = 1.0 / (KB_AU * T)
    zpe = 0.5 * sum(freqs_au)
    h = 0.0; s = 0.0
    for w in freqs_au:
        u = beta * w
        if u > 50.0 or u < 1e-10:
            continue
        e = math.exp(u)
        h += w / (e - 1.0)
        s += KB_AU * (u / (e - 1.0) - math.log(1.0 - 1.0 / e))
    return zpe, h, s


def ln_Q_vib(freqs_au, beta):
    """Σ −ln(2 sinh(β ħω_i / 2)); safe for ω_i=0."""
    total = 0.0
    for w in freqs_au:
        u = beta * w / 2.0
        if u > 50.0:
            total -= u
        elif u > 1e-10:
            total -= math.log(2.0 * math.sinh(u))
    return total


# ===========================================================================
#  Full per-species thermodynamics
# ===========================================================================
def species_thermo(name, e_elec, freqs_au, T, total_mass, I_amu,
                   sigma=1.0, include_trans_rot=True, pressure_pa=P_STD_PA):
    zpe, h_vib, s_vib = vib_thermo(freqs_au, T)

    h_rot = s_rot = h_trans = s_trans = 0.0
    qrot = 1.0; is_linear = False
    if include_trans_rot:
        s_rot, h_rot, qrot, is_linear = thermo_rot(I_amu, T, sigma)
        s_trans, h_trans = thermo_trans(total_mass, T, pressure_pa)

    H = e_elec + zpe + h_vib + h_rot + h_trans
    S = s_vib + s_rot + s_trans
    G = H - T * S

    return {
        'name': name, 'T': T, 'E_elec': e_elec,
        'ZPE': zpe, 'H_vib': h_vib, 'S_vib': s_vib,
        'H_rot': h_rot, 'S_rot': s_rot,
        'H_trans': h_trans, 'S_trans': s_trans,
        'H_total': H, 'S_total': S, 'G': G,
        'qrot': qrot, 'is_linear': is_linear,
        'freqs_au': freqs_au,
    }


# ===========================================================================
#  HTST rate and equilibrium constant (dlf_htst_rate equivalent)
# ===========================================================================
def exp_in_range(ln_x, what, T):
    """exp(ln_x); a clear stop where the number cannot be held, so that no report is left half written."""
    if not -700 < ln_x < 670:
        raise advise(ValueError(f"{what} at {T:g} K is outside the range of numbers (natural log {ln_x:.0f})"),
                     "The free-energy difference is far too large for this temperature.",
                     ["Check the energies of the states, or remove this temperature."])
    return math.exp(ln_x)


def htst_rate(th_from, th_to, T):
    beta = 1.0 / (KB_AU * T)
    dE = th_to['E_elec'] - th_from['E_elec']
    lnQ_from = ln_Q_vib(th_from['freqs_au'], beta)
    lnQ_to   = ln_Q_vib(th_to['freqs_au'],   beta)
    lnq_rot = (math.log(th_to['qrot'] / th_from['qrot'])
               if th_from['qrot'] > 0 and th_to['qrot'] > 0 else 0.0)
    ln_k = (lnQ_to - lnQ_from
            + math.log(KB_AU * T / TWO_PI)
            - beta * dE
            + lnq_rot)
    return exp_in_range(ln_k, "the rate constant", T) * AU_TIME_INV


def select_reaction_coordinate_frequency(freqs_cm, nzero, convention, label):
    """Choose the TS imaginary mode removed by the configured convention."""
    imag = [f for f in freqs_cm if f < -0.5]
    if not imag:
        raise ValueError(f"{label}: Wigner tunneling requested but no imaginary mode was found")
    if convention == 'dlf':
        skipped = [f for f in freqs_cm[:nzero + 1] if f < -0.5]
        return skipped[0] if skipped else imag[0]
    return max(imag, key=abs)


def wigner_tunneling_factor(ts_freqs_cm, T, reaction_freq_cm=None):
    """First-order Wigner correction using the selected reaction-coordinate mode."""
    if reaction_freq_cm is None:
        imag = [f for f in ts_freqs_cm if f < -0.5]
        if len(imag) != 1:
            raise ValueError(
                "Wigner tunneling needs one selected TS reaction mode; "
                f"found {len(imag)} imaginary modes")
        reaction_freq_cm = imag[0]
    u = abs(reaction_freq_cm) * CM1_TO_HARTREE / (KB_AU * T)
    return 1.0 + u * u / 24.0


def equilibrium_constant(th_rs, th_pd, T):
    """K_eq = exp(-β (G_PD - G_RS)); requires G to include vib + rot."""
    return exp_in_range(-(th_pd['G'] - th_rs['G']) / (KB_AU * T), "the equilibrium constant", T)


# ===========================================================================
#  Fits
# ===========================================================================
def fit_arrhenius(temps, rates):
    data = [(1.0 / T, math.log(k)) for T, k in zip(temps, rates)
            if k > 0 and math.isfinite(k)]
    n = len(data)
    if n < 2:
        return None
    x = [d[0] for d in data]; y = [d[1] for d in data]
    sx = sum(x); sy = sum(y)
    sxx = sum(xi * xi for xi in x)
    sxy = sum(xi * yi for xi, yi in zip(x, y))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-30:
        return None
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    y_mean = sy / n
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    ss_res = sum((yi - (slope * xi + intercept)) ** 2
                 for xi, yi in zip(x, y))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 0.0
    return -slope * R_SI / 1000.0, math.exp(intercept), r2


def fit_eyring(temps, rates):
    """Fit ln(k/T) = -ΔH‡/(RT) + ΔS‡/R + ln(kB/h).
    Returns (ΔH‡[kJ/mol], ΔS‡[J/mol/K], R²)."""
    data = [(1.0 / T, math.log(k / T))
            for T, k in zip(temps, rates) if k > 0]
    n = len(data)
    if n < 2:
        return None
    x = [d[0] for d in data]; y = [d[1] for d in data]
    sx = sum(x); sy = sum(y)
    sxx = sum(xi * xi for xi in x)
    sxy = sum(xi * yi for xi, yi in zip(x, y))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-30:
        return None
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    dH = -slope * R_SI / 1000.0
    ln_kbh = math.log(KB_SI / H_PLANCK)
    dS = R_SI * (intercept - ln_kbh)
    y_mean = sy / n
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    ss_res = sum((yi - (slope * xi + intercept)) ** 2
                 for xi, yi in zip(x, y))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 0.0
    return dH, dS, r2


# ===========================================================================
#  Plotting (matplotlib, optional)
#  ---------------------------------------------------------------------------
#  Enabled with 'plot on' in the input file. Writes into the input directory:
#    1) dG_vs_T.<fmt>     temperature vs. activation free energy  (dG‡)
#    2) arrhenius.<fmt>   ln k vs. 1/T  (apparent activation energy)
#    3) k_vs_T.<fmt>      rate constant vs. temperature  (log scale)
#    4) Keq_vs_T.<fmt>    temperature vs. equilibrium constant
#  Keys:  plot {on|off}  (default off),  plot_format {png|pdf|svg|eps}
#         (default png),  plot_dpi (default 300)
# ===========================================================================


def make_plots(outdir, results, has_pd, fmt='png', dpi=300, suffix='',
               exploratory=False):
    """Render the optional matplotlib figures. Returns list of written paths."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  plot: matplotlib unavailable ({exc}); skipped", file=sys.stderr)
        return []

    H = HARTREE_TO_KJMOL
    temps = [r['T'] for r in results]
    dGf = [(r['th_ts']['G'] - r['th_rs']['G']) * H for r in results]
    lnkf = [math.log(r['k_f']) for r in results]
    invT = [1.0 / T for T in temps]

    written = []

    def styled_axes():
        fig, ax = plt.subplots(figsize=(7.2, 4.8), layout='constrained')
        if exploratory:
            fig.text(0.99, 0.99, 'EXPLORATORY · TS VALIDATION WARNING',
                     ha='right', va='top', fontsize=8, color='#B54735')
        fig.patch.set_facecolor('white')
        ax.set_facecolor('#F7F9FC')
        ax.spines[['top', 'right']].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#A9B6C7')
        ax.tick_params(colors='#344054', labelsize=10, length=0, pad=7)
        ax.grid(axis='y', color='#DCE4ED', lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.label.set_color('#243247')
        ax.yaxis.label.set_color('#243247')
        return fig, ax

    forward = '#087F8C'
    backward = '#D65D39'

    # ---- 1) dG‡ vs T ----
    fig, ax = styled_axes()
    ax.plot(temps, dGf, 'o-', color=forward, lw=2.2, ms=6,
            label='Forward (RS → TS)')
    if has_pd:
        dGb = [(r['th_ts']['G'] - r['th_pd']['G']) * H for r in results]
        ax.plot(temps, dGb, 's-', color=backward, lw=2.2, ms=6,
                label='Reverse (PD → TS)')
    ax.set_xlabel('Temperature (K)')
    ax.set_ylabel('ΔG‡ (kJ mol⁻¹)')
    ax.set_title('Activation free energy', loc='left', fontsize=14,
                 color='#16243A', pad=15)
    ax.legend(frameon=False, loc='best', fontsize=9)
    p1 = outdir / f'dG_vs_T{suffix}.{fmt}'
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    written.append(p1)

    # ---- 2) Arrhenius: ln k vs 1/T (apparent activation energy) ----
    fig, ax = styled_axes()
    ax.plot(invT, lnkf, 'o', color=forward, ms=6, label='Forward data')
    fit_f = fit_arrhenius(temps, [r['k_f'] for r in results])
    if fit_f:
        Ea, A, r2 = fit_f
        x0, x1 = min(invT), max(invT)
        ax.plot([x0, x1],
                [math.log(A) - Ea * 1000.0 / R_SI * x0,
                 math.log(A) - Ea * 1000.0 / R_SI * x1],
                '-', color=forward, lw=2.2,
                label=f'Forward fit · Ea = {Ea:.2f} kJ mol⁻¹')
    if has_pd:
        lnkb = [math.log(r['k_b']) for r in results]
        ax.plot(invT, lnkb, 's', color=backward, ms=6, label='Reverse data')
        fit_b = fit_arrhenius(temps, [r['k_b'] for r in results])
        if fit_b:
            Ea, A, r2 = fit_b
            x0, x1 = min(invT), max(invT)
            ax.plot([x0, x1],
                    [math.log(A) - Ea * 1000.0 / R_SI * x0,
                     math.log(A) - Ea * 1000.0 / R_SI * x1],
                    '-', color=backward, lw=2.2,
                    label=f'Reverse fit · Ea = {Ea:.2f} kJ mol⁻¹')
    ax.set_xlabel('1 / T (K⁻¹)')
    ax.set_ylabel('ln k (s⁻¹)')
    ax.set_title('Arrhenius analysis', loc='left', fontsize=14,
                 color='#16243A', pad=15)
    ax.legend(frameon=False, loc='best', fontsize=9)
    p2 = outdir / f'arrhenius{suffix}.{fmt}'
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    written.append(p2)

    # ---- 3) rate constant vs T ----
    kf = [r['k_f'] for r in results]
    fig, ax = styled_axes()
    ax.semilogy(temps, kf, 'o-', color=forward, lw=2.2, ms=6,
                label='Forward (RS → TS)')
    if has_pd:
        kb = [r['k_b'] for r in results]
        ax.semilogy(temps, kb, 's-', color=backward, lw=2.2, ms=6,
                    label='Reverse (PD → TS)')
    ax.set_xlabel('Temperature (K)')
    ax.set_ylabel('k (s⁻¹)')
    ax.set_title('Rate constant', loc='left', fontsize=14,
                 color='#16243A', pad=15)
    ax.grid(which='minor', axis='y', color='#EBEFF5', lw=0.5)
    ax.legend(frameon=False, loc='best', fontsize=9)
    p3 = outdir / f'k_vs_T{suffix}.{fmt}'
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    written.append(p3)

    # ---- 4) K_eq vs T ----
    if has_pd:
        logK = [math.log10(r['K_eq']) for r in results]
        fig, ax = styled_axes()
        ax.plot(temps, logK, 'o-', color=forward, lw=2.2, ms=6)
        ax.set_xlabel('Temperature (K)')
        ax.set_ylabel('log₁₀ K_eq')
        ax.set_title('Equilibrium constant (RS ⇌ PD)', loc='left',
                     fontsize=14, color='#16243A', pad=15)
        p4 = outdir / f'Keq_vs_T{suffix}.{fmt}'
        fig.savefig(p4, dpi=dpi)
        plt.close(fig)
        written.append(p4)
    else:
        print("  plot: K_eq vs T skipped (no product data)")

    return written




# ===========================================================================
#  Input file
# ===========================================================================
def numeric_value(cfg, key, default=None, convert=float, *, token=None):
    """Convert an active setting and identify its input line on failure."""
    value = cfg.get(key, default) if token is None else token
    try:
        number = convert(value)
        if isinstance(number, float) and not math.isfinite(number):
            raise ValueError("not finite")
        return number
    except (ValueError, TypeError, OverflowError) as exc:
        location = cfg.get('_locations', {}).get(key, key)
        expected = "an integer" if convert is int else "a number"
        hint = ""
        if key in ('temperatures', 't_values'):
            hint = " List each temperature, or use T_start, T_end and T_step."
        elif key == 'pressure_atm':
            hint = " Give one pressure or the two endpoints in atm."
        raise advise(ValueError(f"{location}: expected {expected}, got {value!r}.{hint}"),
                     "The value is not written as a number.", [f"Write {expected} for {key}."]) from exc


SPECIES_KEYS = [f'{kind}_{species}' for species in ('rs', 'ts', 'pd')
                for kind in ('dscf', 'force', 'orca_dat', 'orca_hess', 'freq')]
THERMO_KEYS = ['nzero', 'nzero_rs', 'nzero_ts', 'nzero_pd', 'mode_convention', 'ts_validation', 'trans_rot', 'rot_pf',
               'symmetry_rs', 'symmetry_ts', 'symmetry_pd', 'tunneling', 'pressure_effect', 'pressure_step',
               'ref_temp', 'orca_zero_cutoff', 't_start', 't_end', 't_step', 't_steps', 't_spacing']
OUTPUT_KEYS = ['output', 'kinetic', 'plot', 'plot_format', 'plot_dpi']
NUMBER_KEYS = [k for k in THERMO_KEYS if k.startswith(('nzero', 'symmetry', 't_st', 't_end', 'ref', 'pressure_st', 'orca'))]
ON, OFF = ('on', 'true', '1', 'yes'), ('off', 'false', '0', 'no')
SWITCHES = dict(trans_rot='Trans_Rot', rot_pf='rot_pf', tunneling='Tunneling', pressure_effect='Pressure_Effect', plot='Plot')
HEADER_WORDS = {'htst': None, 'rrho': None, 'strict': ('ts_validation', 'strict'),
                'warn': ('ts_validation', 'warn'), 'tunneling': ('tunneling', 'on'), 'plot': ('plot', 'on')}


def is_keyword_input(text):
    """! line first and at least one %block. Old inputs also allow ! comments."""
    lines = [line.strip() for line in text.splitlines()]
    first = next((line for line in lines if line and not line.startswith('#')), '')
    return first.startswith('!') and any(line.startswith('%') for line in lines)


def shared_module(name):
    """Imported only when needed, so old inputs need this file alone."""
    folder = str(Path(__file__).resolve().parents[2])
    if folder not in sys.path:
        sys.path.append(folder)
    try:
        return importlib.import_module('house_of_monkey.common.' + name)
    except ImportError as exc:
        raise ValueError("ORCA-style input and freq.json files need the whole "
                         "house_of_monkey folder, not Hanuman_HSTS.py alone") from exc


def shared_grammar():
    return shared_module('input_format')


def load_freq_files(cfg, paths, labels):
    """Read freq.json species, check that they belong together, set nzero and trans_rot."""
    try:
        records = {lab: shared_module('freq').read(paths[f'force_{lab.lower()}']) for lab in labels}
    except FileNotFoundError as error:
        raise missing_species(error)
    first = records[labels[0]]
    for lab, rec in records.items():
        if rec['role'] != lab:
            raise ValueError(f"{lab}: the file was written for {rec['role']}")
        for key, what in (('hessian', 'Hessian type'), ('method', 'method'), ('solvent', 'solvent'),
                          ('charge', 'charge'), ('symbols', 'atom order'), ('moving_atoms', 'moving atoms')):
            if rec.get(key) != first.get(key):
                raise advise(ValueError(f"{lab} and {labels[0]} have different {what}; they cannot be combined"),
                             "The files come from different calculations.",
                             ["Compute all states with one method, medium, charge and Hessian type, and with "
                              "the same atoms in the same order."], SPECIES_EXAMPLE)
        name = f'nzero_{lab.lower()}'
        asked = name if name in cfg else 'nzero' if 'nzero' in cfg else None
        if asked and numeric_value(cfg, asked, convert=int) != rec['nzero']:
            raise ValueError(f"{lab}: nzero {cfg[asked]} disagrees with the frequency file "
                             f"({rec['nzero']}). Remove nzero from the input")
    for lab, rec in records.items():
        cfg[f'nzero_{lab.lower()}'] = str(rec['nzero'])
    full = first['hessian'] == 'full'
    asked = cfg.get('trans_rot', cfg.get('rot_pf'))
    if asked is not None and (asked.lower() in ON) != full:
        raise ValueError(f"trans_rot {asked} is wrong for a {first['hessian']} Hessian. Remove it from the input")
    cfg['trans_rot'] = 'on' if full else 'off'
    if cfg.get('mode_convention', 'dlf').lower() != 'dlf':
        raise ValueError("freq.json files need mode_convention dlf")
    return {lab: (rec['energy_hartree'], rec['frequencies_cm1'], rec['symbols'],
                  [tuple(c / (BOHR_M * 1e10) for c in row) for row in rec['coordinates_A']], rec['masses_amu'])
            for lab, rec in records.items()}


def keyword_fields():
    def words(args):
        if not args:
            raise ValueError("Expected a value")
        return ' '.join(args)

    def numbers(args):
        return [float(a) for a in args]

    def span(args):
        numbers(args)
        return args

    def number(args):
        float(words(args))
        return args[0]

    thermo = {k: (k, number if k in NUMBER_KEYS else words) for k in THERMO_KEYS}
    thermo.update(Temperature=('range', span), Temperatures=('t_values', numbers), PressureAtm=('pressure_atm', words))
    output = {k: (k, words) for k in OUTPUT_KEYS[1:]}
    output['Thermo'] = ('output', words)
    species = {k: (k, words) for k in SPECIES_KEYS}
    species.update({s: (f'freq_{s.lower()}', words) for s in ('RS', 'TS', 'PD')})
    return {'species': species, 'thermo': thermo, 'output': output}


def read_keyword_input(path, text):
    header, blocks = shared_grammar().parse(text, keyword_fields())
    cfg = {'_locations': {}}

    def put(key, value, where):
        if key in cfg:
            raise ValueError(f"{path}: {key} is set twice")
        cfg[key] = value
        cfg['_locations'][key] = f"{path} ({where})"

    for word in header:
        if word.lower() not in HEADER_WORDS:
            close = difflib.get_close_matches(word.lower(), list(HEADER_WORDS), n=1)
            raise advise(ValueError(f"{path}: unknown calculation keyword {word}"), "A spelling mistake.",
                         ([f"Write {close[0].upper()} instead of {word}."] if close else [])
                         + [f"Words: {', '.join(w for w in HEADER_WORDS if w != 'warn').upper()}"],
                         '! ' + ' '.join(close[0].upper() if w == word else w for w in header) if close else '')
        if HEADER_WORDS[word.lower()]:
            put(*HEADER_WORDS[word.lower()], '! line')
    for block, values in blocks.items():
        for key, value in values.items():
            if key == 'range':
                if len(value) != 3:
                    raise ValueError(f"{path}: Temperature takes start end step")
                for name, item in zip(('t_start', 't_end', 't_step'), value):
                    put(name, item, '%thermo Temperature')
            else:
                put(key, value, f'%{block}')
    return cfg


def render_keyword_input(cfg):
    """Write the keyword form of an old input. Unknown keys are reported."""
    quote = shared_grammar().quote
    known = set(SPECIES_KEYS + THERMO_KEYS + OUTPUT_KEYS + ['t_values', 'pressure_atm', '_locations'])
    unknown = sorted(set(cfg) - known)
    if unknown:
        raise ValueError("cannot convert unknown setting(s): " + ', '.join(unknown))
    cfg = dict(cfg)
    lines = ['! HTST RRHO']

    def block(name, rows):
        if rows:
            lines.extend(['', '%' + name, *('    ' + row for row in rows), 'end'])

    block('species', [f'{k} {quote(cfg[k])}' for k in SPECIES_KEYS if k in cfg])
    thermo = []
    if all(k in cfg for k in ('t_start', 't_end', 't_step')):
        thermo.append('Temperature ' + ' '.join(cfg.pop(k) for k in ('t_start', 't_end', 't_step')))
    if 't_values' in cfg:
        thermo.append('Temperatures ' + ' '.join(f'{t:g}' for t in cfg['t_values']))
    if 'pressure_atm' in cfg:
        thermo.append('PressureAtm ' + cfg['pressure_atm'])
    block('thermo', thermo + [f'{k} {cfg[k]}' for k in THERMO_KEYS if k in cfg])
    block('output', [f"{'Thermo' if k == 'output' else k} {quote(cfg[k])}" for k in OUTPUT_KEYS if k in cfg])
    return '\n'.join(lines) + '\n'


def read_input(path):
    with open(path, encoding='utf-8-sig', errors='surrogateescape') as fh:
        text = fh.read()
    if is_keyword_input(text):
        return check_settings(read_keyword_input(path, text))
    cfg = {'_locations': {}}
    with open(path, encoding='utf-8-sig', errors='surrogateescape') as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line[0] in '#!':
                continue
            line = re.split(r'\s+[#!]', line, maxsplit=1)[0].strip()
            if not line:
                continue
            m = re.fullmatch(r'([^\s=:]+)(?:\s*[=:]\s*|\s+)(.+)', line)
            if not m:
                continue
            name, raw_value = m.groups()
            key = name.lower()
            value = raw_value.strip()
            cfg['_locations'][key] = f"{path}:{lineno} ({name})"
            if key in ('t_values', 'temperatures'):
                cfg['t_values'] = [numeric_value(cfg, key, token=t) for t in value.split()]
            else:
                cfg[key] = value
                check_key(path, lineno, name, value)
    return check_settings(cfg)


def check_settings(cfg):
    """Stop on values that would be taken for something else, or would have no effect, without a word."""
    where = lambda key: cfg['_locations'].get(key, key)
    for key, name in SWITCHES.items():
        if key in cfg and cfg[key].lower() not in ON + OFF:
            raise advise(ValueError(f"{where(key)}: {name} must be on or off, not {cfg[key]!r}"), "A spelling mistake.",
                         [f"Write {name} on, or {name} off."])
    for state in ('', '_rs', '_ts', '_pd'):
        if numeric_value(cfg, 'nzero' + state, 6, int) < 0:
            raise ValueError(f"{where('nzero' + state)}: NZero{state[1:].upper()} must be 0 or more")
        if state and numeric_value(cfg, 'symmetry' + state, 1.0) <= 0:
            raise advise(ValueError(f"{where('symmetry' + state)}: Symmetry{state[1:].upper()} must be above 0"),
                         "The rotational partition function is divided by this number.", ["Write 1 for a molecule without symmetry."])
    if numeric_value(cfg, 'orca_zero_cutoff', 0) < 0:
        raise ValueError(f"{where('orca_zero_cutoff')}: ORCA_Zero_Cutoff must be 0 or more")
    pressure_parameters(cfg)
    given = [name for key, name in (('pressure_atm', 'PressureAtm'), ('pressure_step', 'Pressure_Step')) if key in cfg]
    if given and 'pressure_effect' not in cfg:
        raise advise(ValueError(f"{' and '.join(given)} would have no effect without Pressure_Effect on"),
                     "The pressure is used only when it is switched on.",
                     ["To use the pressure, add the line: Pressure_Effect on", f"For 1 atm, remove {' and '.join(given)}."])
    return cfg


def check_key(path, lineno, name, value):
    """An old-form line with an unknown key would be ignored without a word."""
    known = SPECIES_KEYS + THERMO_KEYS + OUTPUT_KEYS + ['t_values', 'temperatures', 'pressure_atm']
    if name.lower() in known:
        return
    close = difflib.get_close_matches(name.lower(), known, n=1)
    raise advise(ValueError(f"{path}:{lineno}: unknown setting {name}"),
                 "A spelling mistake, or a setting this program does not have.",
                 [f"Write {close[0]} instead of {name}." if close else "Remove the line, or make it a # comment."],
                 f"{close[0]} {value}" if close else "")


def get_temperatures(cfg):
    if 't_values' in cfg:
        if any(key in cfg for key in ('t_start', 't_end', 't_step', 't_steps')):
            raise advise(ValueError("give either a list of temperatures or a range, not both"),
                         "With both, one of them would be dropped silently.",
                         ["Keep the list, or remove it and keep the range."],
                         "%thermo\n    Temperatures " + ' '.join(f'{t:g}' for t in cfg['t_values']) + "\nend")
        return cfg['t_values']
    t0 = numeric_value(cfg, 't_start', 298.15)
    t1 = numeric_value(cfg, 't_end', t0)

    # T_step = temperature INCREMENT in K  (e.g. 50 -> 200, 250, 300, ...)
    if 't_step' in cfg:
        dT = numeric_value(cfg, 't_step')
        if dT <= 0:
            step = abs(dT) or abs(t1 - t0)/4 or 1
            raise advise(ValueError("T_step must be > 0"), "The step is zero or negative.",
                         ["Give start, end and a positive step, in kelvin."],
                         f"%thermo\n    Temperature {min(t0, t1):g} {max(t0, t1):g} {step:g}\nend")
        if t1 < t0:
            raise advise(ValueError("T_end must be >= T_start"), "Start and end are in the wrong order.",
                         ["Give the lower temperature first."],
                         f"%thermo\n    Temperature {t1:g} {t0:g} {dT:g}\nend")
        n = int(math.floor((t1 - t0) / dT + 1e-9)) + 1
        return [t0 + i * dT for i in range(n)]

    # legacy: T_steps = NUMBER of points between T_start and T_end
    n = numeric_value(cfg, 't_steps', 1, int)
    if n <= 1:
        return [t0]
    if cfg.get('t_spacing', 'geometric').lower() == 'linear':
        step = (t1 - t0) / (n - 1)
        return [t0 + i * step for i in range(n)]
    f = (t1 / t0) ** (1.0 / (n - 1))
    return [t0 * f ** i for i in range(n)]


def pressure_parameters(cfg):
    values = [numeric_value(cfg, 'pressure_atm', token=x)
              for x in cfg.get('pressure_atm', '1').split()]
    if len(values) not in (1, 2):
        raise ValueError("pressure_atm must contain one value or start end")
    start, end = values[0], values[-1]
    step = numeric_value(cfg, 'pressure_step', '1')
    if start <= 0 or end <= 0 or step <= 0:
        raise ValueError("pressures and pressure_step must be > 0")
    if end < start:
        raise ValueError("pressure_atm end must be >= start")
    return start, end, step


def get_pressures_atm(cfg, enabled):
    if not enabled:
        return [1.0]
    start, end, step = pressure_parameters(cfg)
    n = int(math.floor((end - start) / step + 1e-9)) + 1
    return [start + i * step for i in range(n)]


# ===========================================================================
#  Console report
# ===========================================================================
# Same layout as house_of_monkey/common/report.py. Written here too, because old inputs need this file alone.
def section(title):
    print("\n " + "-" * 79)
    print(" " + title.center(79).rstrip())
    print(" " + "-" * 79)


def value(tag, label, item, unit=''):
    left = f" {tag}| {label}" + (f" [{unit}]" if unit else "")
    print(left + " " + str(item).rjust(79 - len(left)), flush=True)


def finished(message):
    print("\n " + "*" * 79)
    print(" ***" + message.center(73) + "***")
    print(" " + "*" * 79, flush=True)


HANUMA = """\
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠛⠿⣿⣷⣶⣶⣦⣤⣄⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⢻⣿⣿⣿⣿⣿⣿⣿⣷⣦⣄⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣦⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣤⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⣀⣀⡀⠀⣠⣤⣶⣦⣤⣄⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⡀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠼⣿⣿⣧⣼⣿⣿⣿⣿⣿⣿⣿⣷⣄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⡀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⣾⣿⢻⣿⢻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣄⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⣿⣿⢸⣿⢸⣿⢹⡟⣿⣿⣿⣿⣿⣿⣿⣿⡄⠀⠀⠀⠀⠀⠀⠀⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣆⠀⠀⠀⠀
⠀⠀⠀⠀⠀⣿⣿⢸⣿⢸⣿⢸⡇⣿⣿⣿⣿⣿⣿⣿⣿⣷⠀⠀⠀⠀⠀⠀⠀⠀⢝⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣦⠀⠀⠀
⠀⠀⠀⠀⠀⣿⡿⢸⡇⢸⣿⢸⡇⢻⣿⣿⣿⣿⣿⣿⣿⡏⢠⣦⠀⠀⠀⠀⠀⠀⠀⠀⠈⣉⠛⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣇⠀⠀
⠀⠀⠀⠀⠀⣿⣇⢸⡇⢸⣿⢸⡇⢸⡿⠋⣼⡿⠛⠻⣿⣿⣿⣿⡆⠀⠀⠀⠀⠀⠀⠀⠀⠹⣷⣬⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡆⠀
⠀⠀⠀⠀⠼⢉⣿⠈⣷⣸⡏⢸⡇⠀⠇⠀⠁⠐⠒⠦⠀⢀⣺⣿⣧⠀⠀⠀⠀⠀⠀⠀⠀⠀⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠀
⠀⠀⠘⢆⠀⠘⠿⢦⡈⠉⣠⡾⠀⠀⠀⠀⢀⡠⠤⠶⠻⠿⣿⣟⠻⠀⠀⠀⠀⠀⠀⠀⢠⣤⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡇
⣆⠀⣀⡀⠑⢤⡀⠈⢿⣿⣿⠀⠀⠀⠀⠀⠀⠀⡦⢸⠇⢾⣿⡏⠀⠀⢀⡴⠶⠶⠶⣄⠈⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣧
⠀⠀⠀⠀⠀⠀⠁⠀⠐⢿⣿⠦⠀⠀⠒⠾⠿⠬⠴⠏⠀⠸⣿⠁⠀⠀⡞⠀⢠⣤⡄⢹⡆⠀⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿
⠀⠀⠀⠀⠀⠀⠀⠀⢰⣿⣿⣴⣶⣤⣀⠀⠀⢭⣙⣒⠶⣤⣹⠀⠀⢀⣁⠀⢸⣿⡟⣸⠁⠀⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿
⠀⠀⠀⠀⠀⠀⠀⠀⣼⣿⣿⣿⣿⣿⣿⣿⣷⣶⣾⣿⣿⣿⣿⣧⠀⣸⠋⠀⢸⡏⠘⠁⠀⠺⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿
⠀⠀⠀⠀⠀⠀⠀⢠⣿⣿⣿⣌⠻⣿⣿⣯⡛⠿⣿⣿⣿⣿⣿⣿⠀⠛⣶⡴⠃⠀⠀⠀⠀⠀⠈⠛⠿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡏
⠀⠀⠀⠀⠀⢀⣤⣤⣄⠉⢀⣤⣾⣿⣿⣿⣿⣦⡀⠈⠙⠀⠈⠁⢀⣴⡟⠀⠀⠀⠀⠀⠀⠀⣦⣄⣀⣤⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠃
⠀⠀⠀⠀⢠⣿⣿⣿⣿⡀⢸⣿⣿⣿⣿⣿⣿⣿⣷⢠⣄⣀⠀⠀⡈⠙⠁⠱⡀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡟⠀
⠀⠀⠀⠀⠸⢿⣿⣿⣿⡇⢸⣿⣿⣿⣿⣿⣿⣿⣿⡇⣿⠻⠀⠀⠘⣄⠀⢀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠙⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠁⠀
⠀⠀⠴⠿⠶⠶⣿⣿⡿⠃⢸⣿⣿⡿⠿⠿⠿⣿⣿⡇⠃⠀⠀⠀⠀⠈⠛⠉⠀⠀⠀⠀⠀⠀⠀⠀⠀⠐⣶⣶⣿⣿⣿⣿⣿⣿⣿⣿⣿⠃⠀⠀
⠀⠀⠀⠀⠀⠀⠀⢀⣀⣴⣤⣀⣠⣤⣴⡆⠀⠀⣬⠄⠀⠀⠀⠀⠀⣄⠀⠀⠀⠀⠀⠀⠀⠀⢀⣦⠀⠀⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⠃⠀⠀⠀
⠀⣀⡀⠀⠀⠀⠘⢿⣿⣿⣿⣿⣿⣿⡿⠁⣠⠂⠋⠀⠀⠀⠀⠀⣰⣿⠀⠀⠀⠀⠀⠀⠀⠀⠸⣿⠀⢴⣿⣿⣿⣿⣿⣿⣿⣿⡿⠁⠀⠀⠀⠀
⠀⠀⠀⠉⠁⠒⠒⠠⠽⠿⠿⣿⣿⣿⣡⡾⠃⠀⠀⠀⠀⠀⢠⣾⣿⡟⣀⠀⠀⠀⠀⠀⠀⠀⠀⠙⢷⣦⣬⡙⢿⣿⣿⣿⣿⠟⠁⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠉⠉⢀⣩⠟⠁⠠⢶⣴⣶⡾⢃⣾⡝⢿⣵⣿⠁⠀⡄⣷⣦⣄⠀⠀⠀⠀⢿⣿⣷⡈⣿⣿⡿⠃⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⡴⠟⠁⠀⢀⣴⣿⣿⠟⣡⣾⣿⣷⡈⠿⠃⠀⠀⡇⣿⣿⣿⣿⣦⠄⠀⠈⣿⣿⣇⠻⠋⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠤⠚⠉⠀⠀⠀⣴⣿⣿⣿⣿⣟⡛⠛⠻⠟⠃⠀⠀⠀⢀⡇⠟⠛⣛⣻⣿⣶⣶⣶⡼⠛⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⣿⣿⠀⠀⣿⣿⠀⣤⣿⣿⣿⣿⣤⠀⣿⣿⣤⠀⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⣤⠀⠀⣤⣿⣿⠀⣤⣿⣿⣿⣿⣤⠀⣿⣿⣤⠀⣿⣿⠀
⠀⣿⣿⣤⣤⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⣿⣤⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⠛⣿⣿⠛⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⣿⣤⣿⣿⠀
⠀⣿⣿⠛⠛⣿⣿⠀⣿⣿⣿⣿⣿⣿⠀⣿⣿⠀⣿⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⠀⠀⠀⠀⣿⣿⠀⣿⣿⣿⣿⣿⣿⠀⣿⣿⠀⣿⣿⣿⠀
⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⠛⣿⣿⣿⣿⠛⠀⣿⣿⠀⠀⠀⠀⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀⣿⣿⠀⠀⣿⣿⠀"""

def print_program_header():
    """Print the supplied Hanuma Braille artwork inside a fixed-width box."""
    width = 74
    print("\n╔" + "═" * (width + 2) + "╗")

    def row(content=''):
        print(f"║ {content:<{width}} ║")

    row("1. HEADER AND PROGRAM INFORMATION")
    row()
    row("HANUMAN".center(width))
    row("Harmonic Transition-State Theory and Molecular Thermodynamics".center(width))
    row()
    for line in HANUMA.splitlines():
        row(line.center(width))
    row()
    row(f"Program file       {Path(__file__).name}")
    row(f"Run started        {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}")
    print("╚" + "═" * (width + 2) + "╝")

def reference_result(results, cfg):
    ref_temp = numeric_value(cfg, 'ref_temp', 298.15)
    return min(results, key=lambda r: (abs(r['T'] - ref_temp),
                                       abs(r['P_atm'] - 1.0)))


def print_final_properties(results, cfg, outpath, kinpath, plot_paths,
                           warnings_list):
    section("5. FINAL PROPERTIES IN BRIEF")
    if warnings_list:
        print(" WARNING| Exploratory results: see the TS check above")
    r = reference_result(results, cfg)
    value("RESULT", "Reference temperature", f"{numeric_value(cfg, 'ref_temp', 298.15):g}", "K")
    value("RESULT", "Calculated temperature", f"{r['T']:.2f}", "K")
    value("RESULT", "Pressure", f"{r['P_atm']:g}", "atm")
    g_rs, g_ts = r['th_rs']['G'], r['th_ts']['G']
    value("RESULT", "Forward ΔG‡", f"{(g_ts - g_rs) * HARTREE_TO_KJMOL:.3f}", "kJ/mol")
    value("RESULT", "Forward k", f"{r['k_f']:.4e}", "s^-1")
    if cfg['_tunneling_on']:
        value("RESULT", "Wigner factor", f"{r['kappa_tunnel']:.6f}")
    if 'th_pd' in r:
        g_pd = r['th_pd']['G']
        value("RESULT", "Reverse ΔG‡", f"{(g_ts - g_pd) * HARTREE_TO_KJMOL:.3f}", "kJ/mol")
        value("RESULT", "Reverse k", f"{r['k_b']:.4e}", "s^-1")
        value("RESULT", "Reaction ΔG", f"{(g_pd - g_rs) * HARTREE_TO_KJMOL:.3f}", "kJ/mol")
        value("RESULT", "Equilibrium K", f"{r['K_eq']:.4e}")
    value("RESULT", "Thermodynamics", outpath)
    value("RESULT", "Kinetics and fits", kinpath)
    for path in plot_paths:
        value("RESULT", "Plot", path)


def print_species(label, e_elec, freqs_cm, total_mass, I_amu, sigma,
                  modes, imag, include_tr, pressure_pa=P_STD_PA):
    print(f"\n THERMO| {label}")
    value("THERMO", "Electronic energy", f"{e_elec:.10f}", "hartree")
    print(f" THERMO| Modes read = {len(freqs_cm)}, used = {len(modes)}, imaginary = {len(imag)}")
    if imag:
        value("THERMO", "Imaginary frequency", ", ".join(f"i{abs(x):.2f}" for x in imag), "cm^-1")
    value("THERMO", "Mass", f"{total_mass:.3f}", "amu")
    value("THERMO", "Moments of inertia", "  ".join(f"{i:.3f}" for i in I_amu[:3]), "amu bohr^2")
    value("THERMO", "Symmetry number", sigma)
    if include_tr:
        S_rot, _, Q_rot, linear = thermo_rot(I_amu, 298.15, sigma)
        S_trans, _ = thermo_trans(total_mass, 298.15, pressure_pa)
        at = f"298.15 K, {pressure_pa / ATM_TO_PA:g} atm"
        value("THERMO", f"S rotation, {at}", f"{S_rot * HARTREE_TO_KJMOL * 1000:.2f}", "J/mol/K")
        value("THERMO", f"S translation, {at}", f"{S_trans * HARTREE_TO_KJMOL * 1000:.2f}", "J/mol/K")
        value("THERMO", "Shape", 'linear' if linear else 'nonlinear')


# ===========================================================================
#  Report writers
#  ---------------------------------------------------------------------------
#  thermo.dat  -> thermodynamic data      (Sections 0-1)
#  kinetic.dat -> kinetic data            (Sections 0, 2-6)
# ===========================================================================
def _report_header(f, title, cfg, warnings_list, include_tr):
    """Write the shared banner used by both report files."""
    def w(s=''):
        f.write(s + '\n')

    w("# " + "=" * 76)
    w("# " + title)
    w("# " + "=" * 76)
    w(f"# Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"# Input     : {cfg.get('_input_path', '?')}")
    w(f"# Trans/rot : {'included' if include_tr else 'excluded (vib only)'}")
    w(f"# Tunneling : Wigner correction {'on' if cfg.get('_tunneling_on') else 'off'}")
    pgrid = cfg.get('_pressure_grid_atm', [1.0])
    w(f"# Pressure  : {min(pgrid):g} to {max(pgrid):g} atm "
      f"({'effect on' if cfg.get('_pressure_on') else 'standard pressure'})")
    for ww in warnings_list:
        w(f"# WARNING   : {ww}")
    w("# " + "=" * 76)
    w()


def _write_system_info(w, r0, paths):
    """Species / electronic-energy table shared by both reports."""
    w("# " + "-" * 76)
    w("# System information")
    w("# " + "-" * 76)
    w(f"# {'Species':<10} {'Energy file':<18} {'Frequency file':<18} "
      f"{'E_elec(Ha)':>16} {'Nmodes':>7}")
    for key, label, dkey, fkey in [
            ('th_rs', 'Reactant', 'dscf_rs', 'force_rs'),
            ('th_ts', 'TS',       'dscf_ts', 'force_ts'),
            ('th_pd', 'Product',  'dscf_pd', 'force_pd')]:
        if key not in r0:
            continue
        th = r0[key]
        w(f"  {label:<10} {paths[dkey].name:<18} {paths[fkey].name:<18} "
          f"{th['E_elec']:>16.8f} {len(th['freqs_au']):>7}")
    w()


def write_thermo_dat(outpath, results, has_pd, cfg, warnings_list,
                     include_tr, paths):
    """thermo.dat: reaction thermodynamics + per-species thermodynamic data."""
    H = HARTREE_TO_KJMOL
    r0 = results[0]

    with open(outpath, 'w', encoding='utf-8') as f:
        def w(s=''):
            f.write(s + '\n')

        _report_header(f, "HTST + Thermodynamics (dlf_htst_rate-equivalent)"
                          "  --  THERMODYNAMIC DATA", cfg, warnings_list,
                       include_tr)
        _write_system_info(w, r0, paths)

        # ---- Section 0: reaction thermodynamics at ref_T ----
        near = reference_result(results, cfg)
        T = near['T']
        w("# " + "-" * 76)
        w(f"# SECTION 0: Reaction thermodynamics at T = {T:.2f} K, "
          f"P = {near['P_atm']:.3f} atm")
        w("# " + "-" * 76)
        dG_f = (near['th_ts']['G'] - near['th_rs']['G']) * H
        dH_f = (near['th_ts']['H_total'] - near['th_rs']['H_total']) * H
        dS_f = (near['th_ts']['S_total'] - near['th_rs']['S_total']) * H * 1000
        w(f"#  Forward (RS -> TS):")
        w(f"#    dE_elec        = {(near['th_ts']['E_elec'] - near['th_rs']['E_elec']) * H:+10.3f} kJ/mol")
        w(f"#    dH (ZPE+th)    = {dH_f:+10.3f} kJ/mol")
        w(f"#    dS             = {dS_f:+10.3f} J/(mol K)")
        w(f"#    dG‡            = {dG_f:+10.3f} kJ/mol")
        if has_pd:
            dG_b = (near['th_ts']['G'] - near['th_pd']['G']) * H
            w(f"#  Backward (PD -> TS):")
            w(f"#    dG‡            = {dG_b:+10.3f} kJ/mol")
            dG_r = (near['th_pd']['G'] - near['th_rs']['G']) * H
            w(f"#  Equilibrium (RS <-> PD):")
            w(f"#    dG_rxn         = {dG_r:+10.3f} kJ/mol")
        w()

        # ---- Section 1: per-species thermodynamics ----
        w("# " + "-" * 76)
        w("# SECTION 1: Per-species thermodynamics")
        if not include_tr:
            w("# (vib only; trans and rot NOT shown)")
        w("# " + "-" * 76)
        for key, label in [('th_rs', 'Reactant'),
                           ('th_ts', 'TS'),
                           ('th_pd', 'Product')]:
            if key not in r0:
                continue
            w(f"#\n# --- {label} ---")
            if include_tr:
                w(f"# {'P(atm)':>8} {'T(K)':>9} {'ZPE(Ha)':>12} {'H_tot(Ha)':>15} "
                  f"{'S_trans':>9} {'S_rot':>8} {'S_vib':>8} "
                  f"{'S_tot':>9} {'G(Ha)':>15} {'G(kJ)':>12}")
                for r in results:
                    th = r[key]
                    w(f"  {r['P_atm']:>8.3f} {th['T']:>9.2f} {th['ZPE']:>12.8f} "
                      f"{th['H_total']:>15.8f} "
                      f"{th['S_trans']*H*1000:>9.2f} "
                      f"{th['S_rot']*H*1000:>8.2f} "
                      f"{th['S_vib']*H*1000:>8.2f} "
                      f"{th['S_total']*H*1000:>9.2f} "
                      f"{th['G']:>15.8f} {th['G']*H:>12.3f}")
            else:
                w(f"# {'P(atm)':>8} {'T(K)':>9} {'ZPE(Ha)':>14} {'H_total(Ha)':>17} "
                  f"{'S_vib(J/mol/K)':>16} {'G(Ha)':>17} {'G(kJ)':>14}")
                for r in results:
                    th = r[key]
                    w(f"  {r['P_atm']:>8.3f} {th['T']:>9.2f} {th['ZPE']:>14.8f} "
                      f"{th['H_total']:>17.8f} "
                      f"{th['S_vib']*H*1000:>16.2f} "
                      f"{th['G']:>17.8f} {th['G']*H:>14.3f}")
            w()

        w("# " + "=" * 76)
        w("# End of thermodynamic data")
        w("# " + "=" * 76)


def write_kinetic_dat(kinpath, results, has_pd, cfg, warnings_list,
                      include_tr, paths):
    """kinetic.dat: HTST rates, Arrhenius/Eyring fits and equilibrium data."""
    H = HARTREE_TO_KJMOL
    r0 = results[0]

    with open(kinpath, 'w', encoding='utf-8') as f:
        def w(s=''):
            f.write(s + '\n')

        _report_header(f, "HTST Kinetics (dlf_htst_rate-equivalent)"
                          "  --  KINETIC DATA", cfg, warnings_list, include_tr)
        _write_system_info(w, r0, paths)

        # ---- Section 0: rate summary at ref_T ----
        near = reference_result(results, cfg)
        T = near['T']
        w("# " + "-" * 76)
        w(f"# SECTION 0: Rate summary at T = {T:.2f} K, "
          f"P = {near['P_atm']:.3f} atm")
        w("# " + "-" * 76)
        w(f"#  Forward (RS -> TS):")
        w(f"#    k_f            = {near['k_f']:>13.4e} s^-1   "
          f"log10 = {math.log10(near['k_f']):.3f}")
        w(f"#    kappa_Wigner   = {near['kappa_tunnel']:.6f}")
        if has_pd:
            w(f"#  Backward (PD -> TS):")
            w(f"#    k_b            = {near['k_b']:>13.4e} s^-1   "
              f"log10 = {math.log10(near['k_b']):.3f}")
            w(f"#  Equilibrium (RS <-> PD):")
            w(f"#    K_eq           = {near['K_eq']:>13.4e}   "
              f"log10 = {math.log10(near['K_eq']):.3f}")
        w()

        # ---- Section 2: forward ----
        w("# " + "-" * 76)
        w("# SECTION 2: Forward reaction (RS -> TS)")
        w("# " + "-" * 76)
        w(f"# {'P(atm)':>8} {'T(K)':>9} {'dE(kJ)':>9} {'dH(kJ)':>9} {'dS(J/mol/K)':>12} "
          f"{'dG‡(kJ)':>10} {'k_f(s^-1)':>13} {'log k_f':>9}")
        for r in results:
            dE = (r['th_ts']['E_elec'] - r['th_rs']['E_elec']) * H
            dH = (r['th_ts']['H_total'] - r['th_rs']['H_total']) * H
            dS = (r['th_ts']['S_total'] - r['th_rs']['S_total']) * H * 1000
            dG = (r['th_ts']['G'] - r['th_rs']['G']) * H
            w(f"  {r['P_atm']:>8.3f} {r['T']:>9.2f} {dE:>9.3f} {dH:>9.3f} {dS:>12.3f} "
              f"{dG:>10.3f} {r['k_f']:>13.4e} "
              f"{math.log10(r['k_f']):>9.3f}")
        w()
        fit_f = fit_arrhenius([r['T'] for r in results],
                              [r['k_f'] for r in results])
        if fit_f:
            Ea, A, r2 = fit_f
            w("# Arrhenius fit (RS -> TS):")
            w(f"#   Ea  = {Ea:>10.3f} kJ/mol   "
              f"A = {A:.4e} s^-1   R^2 = {r2:.6f}")
            w()

        if has_pd:
            # ---- Section 3: backward ----
            w("# " + "-" * 76)
            w("# SECTION 3: Backward reaction (PD -> TS)")
            w("# " + "-" * 76)
            w(f"# {'P(atm)':>8} {'T(K)':>9} {'dE(kJ)':>9} {'dH(kJ)':>9} {'dS(J/mol/K)':>12} "
              f"{'dG‡(kJ)':>10} {'k_b(s^-1)':>13} {'log k_b':>9}")
            for r in results:
                dE = (r['th_ts']['E_elec'] - r['th_pd']['E_elec']) * H
                dH = (r['th_ts']['H_total'] - r['th_pd']['H_total']) * H
                dS = (r['th_ts']['S_total'] - r['th_pd']['S_total']) * H * 1000
                dG = (r['th_ts']['G'] - r['th_pd']['G']) * H
                w(f"  {r['P_atm']:>8.3f} {r['T']:>9.2f} {dE:>9.3f} {dH:>9.3f} {dS:>12.3f} "
                  f"{dG:>10.3f} {r['k_b']:>13.4e} "
                  f"{math.log10(r['k_b']):>9.3f}")
            w()
            fit_b = fit_arrhenius([r['T'] for r in results],
                                  [r['k_b'] for r in results])
            if fit_b:
                Ea, A, r2 = fit_b
                w("# Arrhenius fit (PD -> TS):")
                w(f"#   Ea  = {Ea:>10.3f} kJ/mol   "
                  f"A = {A:.4e} s^-1   R^2 = {r2:.6f}")
                w()

            # ---- Section 4: equilibrium ----
            w("# " + "-" * 76)
            w("# SECTION 4: Equilibrium (RS <-> PD)")
            w("# " + "-" * 76)
            w(f"# {'P(atm)':>8} {'T(K)':>9} {'dE(kJ)':>9} {'dH(kJ)':>9} {'dS(J/mol/K)':>12} "
              f"{'dG(kJ)':>9} {'K_eq':>13} {'log K_eq':>9} {'k_f/k_b':>13}")
            for r in results:
                dE = (r['th_pd']['E_elec'] - r['th_rs']['E_elec']) * H
                dH = (r['th_pd']['H_total'] - r['th_rs']['H_total']) * H
                dS = (r['th_pd']['S_total'] - r['th_rs']['S_total']) * H * 1000
                dG = (r['th_pd']['G'] - r['th_rs']['G']) * H
                ratio = r['k_f'] / r['k_b'] if r['k_b'] > 0 else float('nan')
                w(f"  {r['P_atm']:>8.3f} {r['T']:>9.2f} {dE:>9.3f} {dH:>9.3f} {dS:>12.3f} "
                  f"{dG:>9.3f} {r['K_eq']:>13.4e} "
                  f"{math.log10(r['K_eq']):>9.3f} {ratio:>13.4e}")
            w()

            # ---- Section 5: consistency ----
            w("# " + "-" * 76)
            w("# SECTION 5: Microscopic reversibility  (k_f/k_b = K_eq)")
            w("# " + "-" * 76)
            w(f"# {'P(atm)':>8} {'T(K)':>9} {'K_eq':>18} {'k_f/k_b':>18} {'rel.diff':>12}")
            for r in results:
                ratio = r['k_f'] / r['k_b'] if r['k_b'] > 0 else float('nan')
                rel = abs(ratio / r['K_eq'] - 1.0) if r['K_eq'] > 0 else float('inf')
                w(f"  {r['P_atm']:>8.3f} {r['T']:>9.2f} {r['K_eq']:>18.6e} "
                  f"{ratio:>18.6e} {rel:>12.2e}")
            w()

        # ---- Section 6: Eyring analysis ----
        w("# " + "-" * 76)
        w("# SECTION 6: Eyring analysis   ln(k/T) = -ΔH‡/RT + ΔS‡/R + ln(kB/h)")
        w("# " + "-" * 76)
        temps = [r['T'] for r in results]
        ey_f = fit_eyring(temps, [r['k_f'] for r in results])
        if ey_f:
            dH, dS, r2 = ey_f
            w("# Forward (RS -> TS):")
            w(f"#   ΔH‡ = {dH:>10.3f} kJ/mol")
            w(f"#   ΔS‡ = {dS:>10.3f} J/(mol K)")
            w(f"#   R²  = {r2:>10.6f}")
            w()
        if has_pd:
            ey_b = fit_eyring(temps, [r['k_b'] for r in results])
            if ey_b:
                dH, dS, r2 = ey_b
                w("# Backward (PD -> TS):")
                w(f"#   ΔH‡ = {dH:>10.3f} kJ/mol")
                w(f"#   ΔS‡ = {dS:>10.3f} J/(mol K)")
                w(f"#   R²  = {r2:>10.6f}")
                w()

        w("# " + "=" * 76)
        w("# End of kinetic data")
        w("# " + "=" * 76)


# ===========================================================================
#  Main
# ===========================================================================
def error_lines(exc):
    """The layout of house_of_monkey/common/report.py; a plain line when the common/ folder is not there."""
    try:
        return shared_module('report').problem_lines(exc)
    except ValueError:
        return [f" ERROR| {exc}"]


def main():
    # keep the console report safe on non-UTF-8 Windows code pages
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding='utf-8')
        except Exception:
            pass

    if len(sys.argv) == 3 and sys.argv[1] == '--convert':
        try:
            print(render_keyword_input(read_input(Path(sys.argv[2]))), end='')
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        return 0
    if len(sys.argv) != 2:
        print(__doc__); return 1
    started = perf_counter()
    print_program_header()
    try:
        run_job(Path(sys.argv[1]))
    except (KeyError, IndexError, TypeError) as exc:
        print("\n"+"\n".join(error_lines(exc)))
        raise
    except (OSError, ValueError, ArithmeticError) as exc:
        print("\n"+"\n".join(error_lines(exc)))
        finished("PROGRAM STOPPED WITH ERROR")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    section("TIMING")
    value("TIMING", "total", f"{perf_counter() - started:.2f}", "s")
    finished("PROGRAM ENDED NORMALLY")
    return 0


def run_job(inp):
    section("2. JOB INITIALIZATION AND INPUT SUMMARY")
    value("RUN", "Input file", inp.resolve())
    cfg = read_input(inp)
    cfg['_input_path'] = str(inp.resolve())

    base = inp.parent
    def resolve(p):
        pp = Path(p)
        return pp if pp.is_absolute() else (base / pp).resolve()

    hess_cfg = {lab: cfg.get(f'orca_hess_{lab.lower()}') for lab in ('RS', 'TS', 'PD')}
    freq_cfg = {lab: cfg.get(f'freq_{lab.lower()}') for lab in ('RS', 'TS', 'PD')}
    use_freq = any(freq_cfg.values())
    if use_freq and any(cfg.get(k) for k in SPECIES_KEYS if not k.startswith('freq_')):
        raise ValueError("freq.json species cannot be mixed with ORCA or TURBOMOLE files")
    has_pd = bool(hess_cfg['PD'] or freq_cfg['PD']) or all(k in cfg for k in ('dscf_pd', 'force_pd'))
    half = [k for k in ('dscf_pd', 'force_pd', 'orca_dat_pd') if k in cfg]
    if half and not has_pd:
        missing = ('orca_hess_pd' if half == ['orca_dat_pd'] else
                   'force_pd' if 'dscf_pd' in cfg else 'dscf_pd')
        raise advise(ValueError(f"{', '.join(half)} is given without {missing}"),
                     "Without both files the product, Keq and the reverse rate would be left out silently.",
                     [f"Add {missing} to %species, or remove the PD lines."])
    labels = ['RS', 'TS', 'PD'] if has_pd else ['RS', 'TS']
    paths = {}
    for lab in labels:
        lk = lab.lower()
        dkey, fkey = f'dscf_{lk}', f'force_{lk}'
        if use_freq:
            if not freq_cfg[lab]:
                raise advise(ValueError(f"provide {lab} in %species (freq_{lk})"), f"The {lab} file is not named.",
                             [f"Add the {lab} line to %species."], SPECIES_EXAMPLE)
            paths[dkey] = paths[fkey] = resolve(freq_cfg[lab])
        elif hess_cfg[lab]:
            hess = resolve(hess_cfg[lab])
            paths[fkey] = hess
            paths[dkey] = resolve(cfg.get(f'orca_dat_{lk}', hess.with_suffix('.dat')))
        elif dkey in cfg and fkey in cfg:
            paths[dkey] = resolve(cfg[dkey])
            paths[fkey] = resolve(cfg[fkey])
        else:
            raise advise(ValueError(f"provide orca_hess_{lk} or both {dkey} and {fkey}"),
                         f"The {lab} files are not named.", [f"Name the files of {lab} in %species."], SPECIES_EXAMPLE)

    data = load_freq_files(cfg, paths, labels) if use_freq else {}

    # options
    nzero_def = numeric_value(cfg, 'nzero', 6, int)
    nzero_rs  = numeric_value(cfg, 'nzero_rs', nzero_def, int)
    nzero_ts  = numeric_value(cfg, 'nzero_ts', nzero_def, int)
    nzero_pd  = numeric_value(cfg, 'nzero_pd', nzero_def, int)
    convention = cfg.get('mode_convention', 'dlf').lower()
    ts_validation = cfg.get('ts_validation', 'strict').lower()
    include_tr = cfg.get('trans_rot', cfg.get('rot_pf', 'on')).lower() \
        in ON
    sigma_rs = numeric_value(cfg, 'symmetry_rs', 1.0)
    sigma_ts = numeric_value(cfg, 'symmetry_ts', 1.0)
    sigma_pd = numeric_value(cfg, 'symmetry_pd', 1.0)
    tunneling_on = cfg.get('tunneling', 'off').lower() in ON
    pressure_on = cfg.get('pressure_effect', 'off').lower() in ON
    pressures_atm = get_pressures_atm(cfg, pressure_on)
    if convention not in ('dlf', 'auto'):
        raise ValueError("mode_convention must be 'dlf' or 'auto'")
    if ts_validation not in ('strict', 'warn'):
        raise ValueError("ts_validation must be 'strict' or 'warn'")
    cfg['_tunneling_on'] = tunneling_on
    cfg['_pressure_on'] = pressure_on
    cfg['_pressure_grid_atm'] = pressures_atm

    temperatures = get_temperatures(cfg)
    cfg['ref_temp'] = numeric_value(cfg, 'ref_temp', 298.15)

    outpath = Path(cfg.get('output', 'thermo.dat'))
    if not outpath.is_absolute():
        outpath = (base / outpath).resolve()

    kinpath = Path(cfg.get('kinetic', 'kinetic.dat'))
    if not kinpath.is_absolute():
        kinpath = (base / kinpath).resolve()

    check_result_files(outpath, kinpath, [inp.resolve(), *paths.values()])
    orca_cutoff = numeric_value(cfg, 'orca_zero_cutoff') if 'orca_zero_cutoff' in cfg else None
    nzero = {'RS': nzero_rs, 'TS': nzero_ts, 'PD': nzero_pd}
    for lab in labels:
        lk = lab.lower()
        rule = f"dlf, nzero={nzero[lab]}" if convention == 'dlf' else 'auto'
        source = 'freq.json' if use_freq else 'ORCA' if hess_cfg[lab] else 'TURBOMOLE'
        if hess_cfg[lab] and orca_cutoff is not None:
            rule = f"strict ORCA, cutoff={orca_cutoff:g} cm^-1"
        value("RUN", f"{lab} source", source)
        value("RUN", f"{lab} energy", paths[f'dscf_{lk}'])
        value("RUN", f"{lab} frequencies", paths[f'force_{lk}'])
        value("RUN", f"{lab} mode selection", rule)

    for p in dict.fromkeys(paths.values()):
        if not p.is_file():
            raise missing_species(FileNotFoundError(f"species input file not found: {p}"))
    if not temperatures or any(t <= 0 or not math.isfinite(t) for t in temperatures):
        raise advise(ValueError("temperatures must be positive and finite"), "Temperatures are in kelvin.",
                     ["Give every temperature in kelvin (Celsius + 273.15)."])
    value("RUN", "Temperatures", f"{len(temperatures)}, {min(temperatures):g} to {max(temperatures):g}", "K")
    value("RUN", "Pressure effect on" if pressure_on else "Standard pressure",
          ", ".join(f"{p:g}" for p in pressures_atm), "atm")
    value("RUN", "Translation/rot.", 'Included' if include_tr else 'Excluded')
    value("RUN", "Wigner tunneling", 'On' if tunneling_on else 'Off')
    value("RUN", "TS validation", ts_validation)
    plot_on = cfg.get('plot', 'off').lower() in ON
    if plot_on:
        plot_fmt = cfg.get('plot_format', 'png').lower().lstrip('.')
        plot_dpi = int(numeric_value(cfg, 'plot_dpi', 300))
        value("RUN", "Plots", f"{plot_fmt.upper()}, {plot_dpi} dpi")
    else:
        value("RUN", "Plots", "Off")

    section("3. CITATIONS AND EXECUTION SUMMARY")
    print("  Rate theory        H. Eyring, J. Chem. Phys. 3, 107-115 (1935)")
    print("                     DOI 10.1063/1.1749604")
    print("  Thermochemistry    K. K. Irikura, Essential Statistical Thermodynamics (1998)")
    print("                     https://cccbdb.nist.gov/thermox.asp")
    print("  Reaction path      K. Fukui, J. Phys. Chem. 74, 4161-4163 (1970)")
    print("                     DOI 10.1021/j100717a029")
    if tunneling_on:
        print("  Tunneling          E. Wigner, Z. Phys. Chem. B 19, 203-216 (1932)")
        print("                     DOI 10.1515/zpch-1932-1920")
    if any(hess_cfg[lab] for lab in labels):
        print("  ORCA software      F. Neese, WIREs Comput. Mol. Sci. 15, e70019 (2025)")
        print("                     DOI 10.1002/wcms.70019")
        print("  ORCA Hessian       D. Bykov et al., Mol. Phys. 113, 1961-1977 (2015)")
        print("                     DOI 10.1080/00268976.2015.1025114")
    if use_freq:
        print("  GFN2-xTB           C. Bannwarth et al., J. Chem. Theory Comput. 15, 1652-1671")
        print("                     (2019), DOI 10.1021/acs.jctc.8b01176")
    if not use_freq and any(not hess_cfg[lab] for lab in labels):
        print("  TURBOMOLE          Y. J. Franzke et al., J. Chem. Theory Comput. 19,")
        print("                     6859-6890 (2023), DOI 10.1021/acs.jctc.3c00347")
    print("  DL-FIND            J. Kastner et al., J. Phys. Chem. A 113,")
    print("                     11856-11865 (2009), DOI 10.1021/jp9028968")
    print("  Implementation     DL-FIND, dlf_qts.f90, routine dlf_htst_rate")
    print("  Requested          Species thermodynamics, forward rate"
          + (", reverse rate, equilibrium constant" if has_pd else ""))
    print(f"  Calculation grid   {len(temperatures)} temperature(s) x "
          f"{len(pressures_atm)} pressure(s) = {len(temperatures) * len(pressures_atm)} state point(s)")

    section("4. CALCULATION")
    for lab in [] if use_freq else labels:
        lk = lab.lower()
        if hess_cfg[lab]:
            energy = parse_orca_dat_energy(paths[f'dscf_{lk}'])
            data[lab] = (energy, *parse_orca_hess(paths[f'force_{lk}']))
        else:
            ep = parse_energy(paths[f'dscf_{lk}'])
            fp = parse_frequencies(paths[f'force_{lk}'])
            sy, xyz = parse_coords(paths[f'dscf_{lk}'])
            data[lab] = (ep, fp, sy, xyz, element_masses(sy))

    for lab in labels if include_tr and not use_freq else []:
        if not hess_cfg[lab] and not data[lab][2]:
            raise advise(ValueError(f"no atoms read for {lab} from {paths[f'dscf_{lab.lower()}'].name}"),
                         "Without $coord there are no masses and no moments of inertia.",
                         ["Use the file that holds the $coord block, or set trans_rot off for vibrations only."])
    check_same_atoms({lab: data[lab][2] for lab in labels})
    E_rs, f_rs, s_rs, x_rs, mass_rs = data['RS']
    E_ts, f_ts, s_ts, x_ts, mass_ts = data['TS']
    if not f_rs or not f_ts:
        raise ValueError("cannot parse reactant or transition-state frequencies")

    if has_pd:
        E_pd, f_pd, s_pd, x_pd, mass_pd = data['PD']

    try:
        warnings_list = validate_stationary_points(data, labels, nzero, convention,
                                                   hess_cfg, orca_cutoff, ts_validation)
    except ValueError:
        existing = [path for path in (outpath, kinpath) if path.exists()]
        if existing:
            print(" WARNING| Existing result files belong to an earlier run:")
            for path in existing:
                print(f" WARNING| {path}")
        raise

    # ---- inertia + total mass ----
    I_rs = inertia_eigenvalues(s_rs, x_rs, mass_rs) if s_rs else [1.0, 1.0, 1.0]
    I_ts = inertia_eigenvalues(s_ts, x_ts, mass_ts) if s_ts else [1.0, 1.0, 1.0]
    m_rs = sum(mass_rs) if mass_rs else 1.0
    m_ts = sum(mass_ts) if mass_ts else 1.0
    if has_pd:
        I_pd = inertia_eigenvalues(s_pd, x_pd, mass_pd) if s_pd else [1.0, 1.0, 1.0]
        m_pd = sum(mass_pd) if mass_pd else 1.0

    # ---- mode selection ----
    modes_by_species = {}
    for lab in labels:
        freqs = data[lab][1]
        if convention == 'dlf' and not use_freq and not (hess_cfg[lab] and orca_cutoff is not None):
            check_skipped(freqs, nzero[lab], lab == 'TS', lab)
        if lab == 'TS' and warnings_list:
            modes_by_species[lab] = select_exploratory_ts_modes(freqs, nzero[lab], convention)
            warnings_list.append("Imaginary TS modes excluded from vibrational partition functions")
            if not any(f < -0.5 for f in freqs):
                warnings_list.append("No imaginary TS reaction coordinate was identified")
                if convention == 'dlf':
                    warnings_list.append("DLF selection skips the first mode after nzero_ts")
        elif hess_cfg[lab] and orca_cutoff is not None:
            modes_by_species[lab] = select_orca_modes(freqs, lab == 'TS', lab, orca_cutoff)
        else:
            modes_by_species[lab] = select_modes(freqs, nzero[lab], lab == 'TS', convention, lab)
    modes_rs, modes_ts = modes_by_species['RS'], modes_by_species['TS']
    modes_pd = modes_by_species.get('PD')

    kappa_tunnel = [1.0] * len(temperatures)
    if tunneling_on and warnings_list:
        warnings_list.append("Wigner tunneling disabled because the TS lacks exactly one imaginary mode")
        cfg['_tunneling_on'] = False
        print(" WARNING| Wigner tunneling disabled for exploratory rates")
    elif tunneling_on:
        if hess_cfg['TS'] and orca_cutoff is not None:
            reaction_freq = next(f for f in f_ts if f < -orca_cutoff)
        else:
            reaction_freq = select_reaction_coordinate_frequency(f_ts, nzero_ts, convention, 'TS')
        value("RATE", "Wigner reaction mode", f"{reaction_freq:.2f}", "cm^-1")
        kappa_tunnel = [wigner_tunneling_factor(f_ts, t, reaction_freq) for t in temperatures]

    summaries = [('RS', 'Reactant', E_rs, f_rs, m_rs, I_rs, sigma_rs, modes_rs),
                 ('TS', 'Transition state', E_ts, f_ts, m_ts, I_ts, sigma_ts, modes_ts)]
    if has_pd:
        summaries.append(('PD', 'Product', E_pd, f_pd, m_pd, I_pd, sigma_pd, modes_pd))
    for lab, name, energy, freqs, mass, inertia, sigma, modes in summaries:
        imag = ([f for f in freqs if f < -orca_cutoff] if hess_cfg[lab] and orca_cutoff is not None
                else _classify(freqs)[0])
        print_species(f"{name} ({lab})", energy, freqs, mass, inertia, sigma,
                      modes, imag, include_tr, pressures_atm[0] * ATM_TO_PA)

    # ---- per-temperature loop ----
    results = []
    print("\n RATE|     T [K]   P [atm]   Forward ΔG‡ [kJ/mol]   Forward k [s^-1]"
          + ("   Reverse k [s^-1]" if has_pd else ""))
    for p_atm in pressures_atm:
        p_pa = p_atm * ATM_TO_PA
        for T_index, T in enumerate(temperatures):
            th_rs = species_thermo('RS', E_rs, modes_rs, T, m_rs, I_rs,
                                   sigma_rs, include_tr, p_pa)
            th_ts = species_thermo('TS', E_ts, modes_ts, T, m_ts, I_ts,
                                   sigma_ts, include_tr, p_pa)
            kappa = kappa_tunnel[T_index]
            k_f = htst_rate(th_rs, th_ts, T) * kappa
            entry = {'T': T, 'P_atm': p_atm, 'th_rs': th_rs,
                     'th_ts': th_ts, 'k_f': k_f, 'kappa_tunnel': kappa}
            if has_pd:
                th_pd = species_thermo('PD', E_pd, modes_pd, T, m_pd, I_pd,
                                       sigma_pd, include_tr, p_pa)
                k_b = htst_rate(th_pd, th_ts, T) * kappa
                K_eq = equilibrium_constant(th_rs, th_pd, T)
                entry.update({'th_pd': th_pd, 'k_b': k_b, 'K_eq': K_eq})
            results.append(entry)
            print(f" RATE| {T:9.2f} {p_atm:9g} {(th_ts['G'] - th_rs['G']) * HARTREE_TO_KJMOL:22.3f} {k_f:18.4e}"
                  + (f" {k_b:18.4e}" if has_pd else ""), flush=True)

    write_thermo_dat(outpath, results, has_pd, cfg, warnings_list,
                     include_tr, paths)
    write_kinetic_dat(kinpath, results, has_pd, cfg, warnings_list,
                      include_tr, paths)
    plot_paths = []
    if plot_on:
        for p_atm in pressures_atm:
            pressure_results = [r for r in results if r['P_atm'] == p_atm]
            suffix = f"_P{p_atm:g}atm" if len(pressures_atm) > 1 else ''
            plot_paths.extend(make_plots(base, pressure_results, has_pd,
                                         plot_fmt, plot_dpi, suffix,
                                         exploratory=bool(warnings_list)))
        if not plot_paths:
            print(" WARNING| Requested plots were skipped.")

    print_final_properties(results, cfg, outpath, kinpath, plot_paths,
                           warnings_list)


if __name__ == "__main__":
    sys.exit(main())
