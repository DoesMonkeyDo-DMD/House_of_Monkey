"""XYZ files with the columns and comment lines of CP2K. Angstrom and hartree.

    trajectory (name-pos.xyz)    " i =       41, E =       -63.1802727778"
    MD trajectory                " i =     1000, time =     1000.000, E = ..."   (fs)
    final structure or path      Properties=species:S:1:pos:R:3 pbc="F F F" Name=rs_01 Energy=-63.18 ...

A "-pos" file grows during the run, one frame per step; other files are final results.
Lattice= is written only for a periodic box.
"""
import re

import numpy as np


def frame(symbols, x, title=""):
    """One frame. x is in the unit to be written, angstrom for positions."""
    x = np.asarray(x, dtype=float)
    if x.shape != (len(symbols), 3) or not np.isfinite(x).all():
        raise ValueError("Invalid XYZ coordinates")
    if "\n" in title:
        raise ValueError("An XYZ comment must be one line")
    rows = [f" {s:<2} {a:20.10f}{b:20.10f}{c:20.10f}" for s, (a, b, c) in zip(symbols, x)]
    return "\n".join([f"{len(symbols):8d}", title, *rows])+"\n"


def step_title(step, energy, time_fs=None):
    """Comment of one trajectory frame, readable by Molden and other viewers."""
    time = "" if time_fs is None else f", time = {time_fs:12.3f}"
    return f" i = {step:8d}{time}, E = {energy:20.10f}"


def final_title(name, energy=None, relative=None, note="", lattice=None, **fields):
    """Comment of a final structure (extended XYZ). energy in hartree, relative in kJ/mol."""
    parts = []
    if lattice is not None:
        parts.append('Lattice="'+" ".join(f"{v:.10f}" for v in np.asarray(lattice, float).ravel())+'"')
    parts += ["Properties=species:S:1:pos:R:3", 'pbc="F F F"' if lattice is None else 'pbc="T T T"', f"Name={name}"]
    if energy is not None:
        parts.append(f"Energy={energy:.10f}")
    if relative is not None:
        parts.append(f"Relative_kJ_mol={relative+0.:.4f}")
    parts += [f"{key}={'TF'[not value] if isinstance(value, (bool, np.bool_)) else value}" for key, value in fields.items()]
    if note:
        parts.append('Note="'+note.replace('"', "'")+'"')
    return " ".join(parts)


def local_extrema(energies):
    """(maximum, minimum) flags of every image. The two ends are neither, as in CP2K."""
    e = np.asarray(energies, float)
    result = [(False, False)]*len(e)
    for k in range(1, len(e)-1):
        result[k] = (bool(e[k] > e[k-1] and e[k] > e[k+1]), bool(e[k] < e[k-1] and e[k] < e[k+1]))
    return result


def rename(path, name):
    """Change Name= in every frame of a final file. Files with another comment style stay as they are."""
    text = path.read_text(encoding="utf8")
    changed = re.sub(r"(?m)^((?:Lattice=\"[^\"]*\" )?Properties=\S+ pbc=\"[^\"]*\" Name=)\S+", lambda m: m[1]+name, text)
    if changed != text:
        path.write_text(changed, encoding="utf8")


class Trajectory:
    """A -pos.xyz file that is complete on disk after every frame."""

    def __init__(self, path, symbols):
        self.path, self.symbols, self.started = path, list(symbols), False

    def add(self, step, x, energy, time_fs=None):
        with open(self.path, "a" if self.started else "w", encoding="utf8", newline="\n") as f:
            f.write(frame(self.symbols, x, step_title(step, energy, time_fs)))
        self.started = True
