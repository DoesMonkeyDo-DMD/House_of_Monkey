"""Gibbs energy of one species at 298.15 K and 1 atm (rigid rotor, harmonic oscillator, symmetry number 1).

The modes and the linear-molecule limit are those of Hanuman (dlf convention), so both give the same G.
"""
import numpy as np

from . import freq
from .qm import BOHR

KJ = 2625.499639
T = 298.15
K, H, C, NA, AMU = 1.380649e-23, 6.62607015e-34, 2.99792458e10, 6.02214076e23, 1.66053906660e-27
RT = K*T*NA/1000                       # kJ/mol
MOLAR = RT*np.log(24.4654)             # from 1 atm to 1 mol/L


def modes(cm, count):
    """Real vibrations: the imaginary mode(s) and the `count` translations and rotations are left out."""
    cm = np.sort(np.asarray(cm, float))
    rest = cm[count+int((cm < -.5).sum()):]
    if (rest < -.5).any():
        raise ValueError("An imaginary mode remains among the vibrations")
    return rest[rest >= .5]


def free_energy(symbols, x, energy, cm, count, floor=0.):
    """G in kJ/mol. x in bohr, energy in hartree, cm all frequencies, count the zero modes.

    floor: real vibrations below it (cm-1) are raised to it (G100 has floor=100).
    """
    masses = freq.masses_of(symbols)
    r = np.asarray(x, float)*BOHR*1e-10
    r = r-np.average(r, axis=0, weights=masses)
    inertia = np.linalg.eigvalsh(sum(m*AMU*((p@p)*np.eye(3)-np.outer(p, p)) for m, p in zip(masses, r)))
    trans = (2*np.pi*masses.sum()*AMU*K*T/H**2)**1.5*K*T/101325
    if len(masses) == 1:
        rot = 1.
    elif inertia[0]/inertia[-1] < 1e-3:                     # linear
        rot = 8*np.pi**2*inertia[1]*K*T/H**2
    else:
        rot = np.sqrt(np.pi)*(8*np.pi**2*K*T/H**2)**1.5*np.sqrt(inertia.prod())
    u = H*C*np.maximum(modes(cm, count), floor)/(K*T)
    # G = E + ZPE - RT ln(q_trans q_rot q_vib); the RT of PV cancels the RT from ln N!
    return float(energy*KJ+RT*(u/2+np.log1p(-np.exp(-u))).sum()-RT*np.log(trans*rot))


def both(symbols, x, energy, cm, count):
    """(G, G100) in kJ/mol."""
    return free_energy(symbols, x, energy, cm, count), free_energy(symbols, x, energy, cm, count, floor=100.)
