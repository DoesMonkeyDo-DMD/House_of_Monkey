"""Read the saved reactant ensemble from a Baboon Ver3 / Ver3.1 run."""
import csv
import hashlib
import io
import math
import re
from fnmatch import fnmatchcase
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from .model import Atom, Channel, Ensemble, Pose


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, field):
    result = float(value)
    require(math.isfinite(result), f"{field}: nonfinite number")
    return result


def xyz(text, name):
    lines = text.strip().splitlines()
    require(len(lines) >= 3 and int(lines[0]) == len(lines) - 2,
            f"{name}: expected one complete XYZ frame")
    symbols, coords = [], []
    for line in lines[2:]:
        fields = line.split()
        require(len(fields) == 4, f"{name}: invalid XYZ row")
        symbols.append(fields[0])
        coords.append(tuple(number(x, name) for x in fields[1:]))
    return tuple(symbols), tuple(coords)


def bonds(symbols, coords, offset=0):
    # Mirror the Baboon connectivity check. Preserve atom order including H.
    block = f"{len(symbols)}\nCage\n" + "".join(
        f"{e} {x:.10f} {y:.10f} {z:.10f}\n" for e, (x, y, z) in zip(symbols, coords, strict=True))    # RDKit cannot read 1e-05
    mol = Chem.MolFromXYZBlock(block)
    require(mol is not None, "RDKit could not read the XYZ elements")
    rdDetermineBonds.DetermineConnectivity(mol)
    return {tuple(sorted((b.GetBeginAtomIdx()+offset+1, b.GetEndAtomIdx()+offset+1)))
            for b in mol.GetBonds()}


def indexed(rows, key, table):
    result = {}
    for row in rows:
        value = key(row)
        require(value not in result, f"{table}: duplicate {value}")
        result[value] = row
    return result


def load_run(run, pattern="reactant/RS_*.xyz"):
    """Validate the complete archive before selecting any reference poses."""
    root = Path(run).expanduser().resolve()
    require(root.is_dir(), f"Missing Baboon run directory: {root}")
    require(re.fullmatch(r"reactant/RS_[A-Za-z0-9_*?]+\.xyz", pattern),
            "poses must be a reactant/RS_*.xyz pattern or exact pose path")
    hashes = {}
    # Newer runs keep the monomers in input/ and the poses in details/reactant/.
    new = (root/"details/reactant").is_dir()
    poses_folder = root/"details/reactant" if new else root/"reactant"

    def read(rel):
        path = (root/("details" if rel.startswith("reactant/") else "input")/rel if new else root/rel).resolve()
        require(path.is_relative_to(root), f"Source outside selected run: {rel}")
        require(path.is_file(), f"Missing {rel} in {root}. Select a run with saved NACs.")
        raw = path.read_bytes()
        hashes[rel] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8-sig").replace("\r\n", "\n")

    def table(name, fields):
        rows = csv.DictReader(io.StringIO(read("reactant/" + name)))
        header = rows.fieldnames or []
        require(len(header) == len(set(header)) and set(fields.split()) <= set(header),
                f"{name}: expected columns {fields}")
        data = list(rows)
        for line, row in enumerate(data, 2):
            require(None not in row and None not in row.values(),
                    f"{name} line {line}: invalid column count")
        return data

    a, xa = xyz(read("A.xyz"), "A.xyz")
    b, xb = xyz(read("B.xyz"), "B.xyz")
    graph = bonds(a, xa) | bonds(b, xb, len(a))
    atoms = tuple(Atom(k+1, f"A:{k+1}" if k < len(a) else f"B:{k+1-len(a)}", el)
                  for k, el in enumerate(a+b))
    ids = {atom.source_id: atom.global_id for atom in atoms}
    medium = read("reactant/medium.txt").strip()
    require(medium == "gas" or re.fullmatch(r"ALPB [^\r\n]+", medium),
            "Invalid reactant/medium.txt")

    def pair(row):
        n, e = row["nuc"], row["elec"]
        require(n in ids and e in ids and n[0] != e[0], f"Invalid site {n} -> {e}")
        return n, e

    reactions = table("reactions.csv", "id reaction nuc elec final_orders_global")
    channels = {}
    for key, row in indexed(reactions, lambda r: r["id"], "reactions.csv").items():
        require(key and row["reaction"], "Missing channel ID or reaction")
        channels.setdefault(pair(row), []).append(
            Channel(key, row["reaction"], row["final_orders_global"]))
    sites = indexed(table("sites.csv", "nuc elec saved"), pair, "sites.csv")
    sources = indexed(table("pose_sources.csv", "structure source method distance_A offnormal_deg"),
                      lambda r: r["structure"], "pose_sources.csv")
    energies = indexed(table("energies.csv", "structure method energy_kJ_mol reference_structure relative_kJ_mol"),
                       lambda r: r["structure"], "energies.csv")
    expected = {}
    for (n, e), site in sites.items():
        count = int(site["saved"])
        require(0 <= count <= len(sources), f"{n} -> {e}: inconsistent saved count")
        require((n, e) in channels or not count, f"No reaction channel for {n} -> {e}")
        stem = "RS_" + (n + "_" + e).replace(":", "")
        for rank in range(1, count+1):
            name = stem if rank == 1 else f"{stem}_{rank:02d}"
            expected[name] = (n, e, rank, stem)
    require(expected, "No saved near-attack poses")
    files = {p.stem for p in poses_folder.glob("RS_*.xyz")}
    require(files == set(expected) == set(sources) == set(energies),
            "Pose inventory differs between sites.csv, pose_sources.csv, energies.csv and RS files")
    poses, frames = [], []
    for name, (n, e, rank, stem) in expected.items():
        path = f"reactant/{name}.xyz"
        text = read(path)
        frames.append(text.rstrip())
        symbols, coords = xyz(text, name)
        require(symbols == a+b, f"{name}: atom order differs from A then B")
        require(bonds(symbols, coords) == graph, f"{name}: changed mapped connectivity")
        src, energy = sources[name], energies[name]
        require(src["method"] and src["method"] == energy["method"],
                f"{name}: inconsistent energy method")
        require(energy["reference_structure"] == stem, f"{name}: wrong reference")
        distance = math.dist(coords[ids[n]-1], coords[ids[e]-1])
        require(abs(distance-number(src["distance_A"], name)) <= 1e-5,
                f"{name}: reactive distance disagrees with pose_sources.csv")
        total = number(energy["energy_kJ_mol"], name)
        angle = number(src["offnormal_deg"], name)
        rel = energy["relative_kJ_mol"]
        delta = number(rel, name) if rel else None
        if delta is not None:
            require(energy["method"] == energies[stem]["method"],
                    f"{name}: cross-method energy reference")
            ref = number(energies[stem]["energy_kJ_mol"], stem)
            require(abs((total-ref)-delta) <= 1e-5, f"{name}: inconsistent relative energy")
        if fnmatchcase(path, pattern):
            poses.append(Pose(name, rank, ids[n], ids[e], tuple(channels[n, e]), coords,
                              src["source"], src["method"], distance,
                              angle, total, stem, delta))
    if (poses_folder/"all_conf.xyz").exists():
        combined = read("reactant/all_conf.xyz").rstrip()
        require(combined == "\n".join(frames), "all_conf.xyz disagrees with individual poses")
    require(poses, f"No saved pose matched {pattern}")
    return Ensemble(str(root), medium, atoms, tuple(sorted(graph)), tuple(poses), hashes)
