"""Extract mapped solute-only XYZ trajectories from saved Cage runs."""
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


TRAJECTORY_NAMES = ("trajectory.xyz", "approach.xyz")      # only in older runs: before PrintFullTRJ, and pulled runs
SYSTEM_TRAJECTORY = "system-pos.xyz"
SOLUTE_TRAJECTORY = "remove_solvent_trj.xyz"


def mapped_run(folder):
    for candidate in (folder, *folder.parents):
        if (candidate/"manifest.json").is_file() and (candidate/"packed.xyz").is_file():
            return candidate
    raise ValueError(f"No packed Cage run found for {folder}")


def solute_mapping(run):
    meta = json.loads((run/"manifest.json").read_text(encoding="utf8"))
    size = len(meta["solute_ids"])
    with (run/"packed.xyz").open("rb") as packed:
        total = int(packed.readline())
        packed.readline()
        if not 0 < size < total:
            raise ValueError("Invalid mapped solute/solvent atom count")
        symbols = []
        for _ in range(size):
            row = packed.readline().split()
            if len(row) != 4:
                raise ValueError("Invalid mapped solute atom in packed.xyz")
            symbols.append(row[0])
    return total, symbols


def extract(source, total, symbols):
    """Stream one complete trajectory and publish its solute-only copy atomically."""
    output = source.with_name(SOLUTE_TRAJECTORY)
    size = len(symbols)
    frames = 0
    before = source.stat()
    temporary = None
    try:
        with source.open("rb") as full, NamedTemporaryFile(dir=source.parent, delete=False) as short:
            temporary = Path(short.name)
            while header := full.readline():
                if int(header) != total:
                    raise ValueError(f"{source}: frame {frames+1} atom count differs from packed system")
                comment = full.readline()
                if not comment:
                    raise ValueError(f"{source}: frame {frames+1} lacks a comment")
                rows = []
                for symbol in symbols:
                    line = full.readline()
                    row = line.split()
                    if len(row) != 4 or row[0] != symbol or not all(math.isfinite(float(v)) for v in row[1:]):
                        raise ValueError(f"{source}: invalid mapped solute row in frame {frames+1}")
                    rows.append(line)
                for _ in range(total-size):
                    if len(full.readline().split()) != 4:
                        raise ValueError(f"{source}: incomplete or invalid solvent row in frame {frames+1}")
                short.write(f"{size}\n".encode("ascii"))
                short.write(comment)
                short.writelines(rows)
                frames += 1
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"{source}: trajectory changed during extraction")
        if not frames:
            raise ValueError(f"{source}: no complete XYZ frames")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Solute trajectory: {output} ({size} atoms, {frames} frames)", flush=True)
    return output


def export_trajectories(path):
    """Export every MD/approach trajectory in one mapped run or selected output directory."""
    path = Path(path).resolve()
    if not path.exists():
        raise ValueError(f"Trajectory or run path does not exist: {path}")
    run = mapped_run(path if path.is_dir() else path.parent)
    if path.is_file():
        if path.name not in (*TRAJECTORY_NAMES, SYSTEM_TRAJECTORY):
            raise ValueError("Select system-pos.xyz, approach.xyz, trajectory.xyz or a Cage run directory")
        sources = [path]
    else:
        sources = sorted(source for name in TRAJECTORY_NAMES for source in path.rglob(name)
                         if mapped_run(source.parent) == run)
        used = {source.parent for source in sources}
        sources += sorted(source for source in path.rglob(SYSTEM_TRAJECTORY)
                          if source.parent not in used and mapped_run(source.parent) == run)
    if len({source.parent for source in sources}) != len(sources):
        raise ValueError("Multiple trajectories in one output directory; select one source file")
    # A directory may contain a failed calculation with an empty trajectory.
    total, symbols = solute_mapping(run)
    return [extract(source,total,symbols) for source in sources if source.stat().st_size]
