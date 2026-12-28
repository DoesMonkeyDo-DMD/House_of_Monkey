"""MVK + methanethiol pilot only. All lengths in angstroms."""
import csv
import numpy as np
from rdkit import Chem
from .io_baboon import require

ELEMENTS = tuple("CCCOCHHHHHHCSHHHH")
MASS = np.array([Chem.GetPeriodicTable().GetAtomicWeight(e) for e in ELEMENTS])


def measure(x):
    x = np.asarray(x, dtype=float)
    require(x.shape == (17, 3) and np.isfinite(x).all(), "Bad pilot coordinates")
    result = []
    for site, anchor in ((0, 1), (2, 3)):
        a, b = x[12]-x[site], x[anchor]-x[site]
        d, r = np.linalg.norm(a), np.linalg.norm(b)
        require(min(d, r) > 0, "Coincident sites")
        angle = np.degrees(np.arccos(np.clip(a@b/(d*r), -1, 1)))
        result.append((float(d), float(angle)))
    return result


def classify(metrics):
    eligible = [(d, site) for site, (d, angle) in zip((1, 3), metrics)
                if 2.8 <= d <= 3.6 and 70 <= angle <= 110]
    return min(eligible)[1] if eligible else None


def separate(x, extra, mass=MASS, split=11):
    """Translate whole contiguous A/B fragments along their COM axis, in angstroms."""
    x = np.asarray(x, dtype=float)
    mass = np.asarray(mass, dtype=float)
    require(x.shape == (len(mass), 3) and 0 < split < len(mass)
            and np.isfinite(x).all() and np.isfinite(mass).all()
            and (mass > 0).all() and np.isfinite(extra), "Invalid separation inputs")
    if extra == 0:
        return x.copy()
    a, b = mass[:split], mass[split:]
    axis = np.average(x[split:], 0, b) - np.average(x[:split], 0, a)
    length = np.linalg.norm(axis)
    require(length > 1e-10 and length+extra > 0, "Undefined separation axis")
    delta = axis * (extra / length / mass.sum())
    return np.vstack((x[:split]-b.sum()*delta, x[split:]+a.sum()*delta))


def pilot(data, out=None):
    expected = [(i, f"A:{i}" if i <= 11 else f"B:{i-11}", e)
                for i, e in enumerate(ELEMENTS, 1)]
    require([(a.global_id,a.source_id,a.element) for a in data.atoms] == expected,
            "Expected pilot atom map")
    edges = {(1,2),(2,3),(3,4),(3,5),(1,6),(1,7),(2,8),(5,9),(5,10),
             (5,11),(12,13),(12,14),(12,15),(12,16),(13,17)}
    require(set(data.connectivity) == edges, "Wrong pilot connectivity")
    rows, blocks = [], []
    for pose in data.poses:
        x = np.array(pose.xyz_A)
        metrics = measure(x)
        site = classify(metrics)
        (d1,t1),(d3,t3) = metrics
        rows.append((pose.name,d1,d3,t1,t3,site,pose.elec))
        require(site is not None and (13,site)==(pose.nuc,pose.elec),
                f"{pose.name} failed independent classification: {metrics}")
        frames = []
        for step in (8,6,4,2,0):
            y = separate(x,step)
            require(np.max(abs(separate(y,-step)-x)) < 1e-9, "Reversal failed")
            frames.append(f"17\n{pose.name} COM_offset_A={step}\n"+"".join(
                f"{e} {i:.12f} {j:.12f} {k:.12f}\n"
                for e,(i,j,k) in zip(ELEMENTS,y)))
        blocks.append("".join(frames))
    if out is not None:
        (out/"images").mkdir()
        for row,block in zip(rows,blocks):
            (out/"images"/(row[0]+".xyz")).write_text(block,encoding="utf8")
        (out/"images.xyz").write_text("".join(blocks),encoding="utf8")
        with (out/"geometry.csv").open("w",newline="",encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["pose","S13_C1_A","S13_C3_A","S13_C1_C2_deg",
                             "S13_C3_O4_deg","predicted_C","expected_C"])
            writer.writerows(rows)
    return len(rows)
