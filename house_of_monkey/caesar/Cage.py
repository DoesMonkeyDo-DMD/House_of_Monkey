"""Caesar's Cage command line. Build encounters, import archives or generate pilot geometry."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from rdkit import rdBase

if not __package__:      # started by file name: import the package, not the files beside this one
    sys.path[0] = str(Path(__file__).resolve().parents[2])
from house_of_monkey.caesar.input_format import keyword_style, load_settings, render_input
from house_of_monkey.caesar.io_baboon import load_run
from house_of_monkey.caesar.model import Ensemble
from house_of_monkey.common.report import problem_lines


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def publish(parent: Path, config: bytes, data: Ensemble, geometry=False) -> Path:
    """Publish the complete import in one rename. Never write to the selected archive."""
    if parent.resolve().is_relative_to(Path(data.source_run)):
        raise ValueError("Keep the Cage input and output outside the Baboon run")
    parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    final = parent / now.strftime("%Y%m%d_%H%M%S_%fZ")
    with TemporaryDirectory(dir=parent, prefix=".import-") as temp:
        out = Path(temp)
        (out / "Cage.inp").write_bytes(config)
        write_json(out / "mapping.json", {
            "schema": "cage.mapping/1", "index_base": 1,
            "atoms": [asdict(a) for a in data.atoms],
            "connectivity_without_bond_orders": data.connectivity,
        })
        (out / "structures").mkdir()
        with (out / "all_conf.xyz").open("w", encoding="utf-8") as combined:
            for pose in data.poses:
                n,e=data.atoms[pose.nuc-1].source_id,data.atoms[pose.elec-1].source_id
                rows = [str(len(data.atoms)), f"{pose.name} | Baboon NAC | angstrom | {n} -> {e}"]
                for atom, xyz in zip(data.atoms, pose.xyz_A, strict=True):
                    rows.append(atom.element + " " + " ".join(map(str, xyz)))
                frame = "\n".join(rows) + "\n"
                (out / "structures" / (pose.name + ".xyz")).write_text(frame, encoding="utf-8")
                combined.write(frame)
        write_json(out / "manifest.json", {
            "schema": "cage.import/1", "stage": "geometry" if geometry else "import", "created_utc": now.isoformat(),
            "python": sys.version.split()[0], "rdkit": rdBase.rdkitVersion,
            "config_sha256": sha256(config).hexdigest(),
            "source_run": data.source_run, "source_medium": data.source_medium,
            "input_sha256": data.input_sha256, "mapping": "mapping.json",
            "coordinate_unit": "angstrom", "energy_unit": "kJ/mol",
            "poses": [{**{k: v for k, v in asdict(p).items() if k != "xyz_A"},
                       "file": f"structures/{p.name}.xyz"} for p in data.poses],
        })
        if geometry:
            from house_of_monkey.caesar.geometry import pilot as export_geometry
            export_geometry(data, out)
        if final.exists():
            raise FileExistsError(final)
        out.rename(final)
    return final


def generated_workflow(settings,path,preview):
    """Generate Baboon structures, then feed the selected mapped complex to solvent."""
    from house_of_monkey.caesar.build import build
    from house_of_monkey.caesar.workflow import workflow
    preparation={key:settings[key] for key in ("solvent","workflow","approach") if key in settings}
    build(settings,path,True,keyword_input=True,chained=True)
    workflow(preparation,path,True,keyword_input=True,defer_geometry=True)
    if preview:
        return
    generated=build(settings,path,keyword_input=True,chained=True)
    selected=settings.get("baboon",{}).get("select_conformer",1)
    source=generated/"complex"/f"AB_{selected:03d}.xyz"
    saved=generated/"Cage.inp"
    effective=load_settings(saved.read_bytes())
    effective.update(preparation)
    saved.write_text(render_input(effective),encoding="utf8")
    preparation["solvent"]=dict(preparation["solvent"],xyz=source.as_posix())
    return workflow(preparation,saved,keyword_input=True,beside=path.parent)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    default_config = Path("Cage.inp" if Path("Cage.inp").is_file() else "Cage_AB.inp")      # in the current folder
    cli.add_argument("config", nargs="?", type=Path, default=default_config)
    cli.add_argument("--plan", action="store_true", help="Validate and print without writing files")
    cli.add_argument("--run", type=Path, help="Override baboon_run (relative to the working directory)")
    cli.add_argument("--poses", help="Override the reactant/RS_*.xyz selector")
    cli.add_argument("--remove-solvent-trj", type=Path, metavar="RUN_OR_TRAJECTORY",
                     help="Extract solute-only XYZ trajectories from an existing Cage run")
    args = cli.parse_args(argv)
    try:
        if args.remove_solvent_trj is not None:
            if args.plan or args.run or args.poses:
                raise ValueError("Use --remove-solvent-trj without --plan, --run or --poses")
            from house_of_monkey.caesar.trajectory import export_trajectories
            if not export_trajectories(args.remove_solvent_trj):
                raise ValueError("No nonempty MD or approach trajectories found")
            return
        path = args.config.resolve()
        raw = path.read_bytes()
        style=keyword_style(raw.decode("utf-8-sig"))
        settings=load_settings(raw)
        if style and "complex" in settings and "solvent" in settings:
            if args.run or args.poses:
                raise ValueError("--run and --poses apply to archive import")
            generated_workflow(settings,path,args.plan)
            return
        if "water" in settings or "solvent" in settings:
            section = "solvent" if "solvent" in settings else "water"
            if set(settings) - {section,"workflow","approach"} or args.run or args.poses:
                raise ValueError("Use one [solvent] or [water] section with optional [workflow] and [approach]")
            from house_of_monkey.caesar.workflow import workflow
            workflow(settings, path, args.plan, keyword_input=style)
            return
        if "workflow" in settings or "approach" in settings:
            raise ValueError("[workflow] and [approach] require [solvent] or [water]")
        if "complex" in settings:
            from house_of_monkey.caesar.build import build
            if args.run or args.poses:
                raise ValueError("--run and --poses apply to archive import")
            build(settings, path, args.plan, keyword_input=style)
            return
        pilot = settings.get("pilot")
        if (set(settings) != {"pilot"} or not isinstance(pilot, dict)
                or set(pilot) != {"stage", "baboon_run", "poses"}
                or not all(isinstance(v, str) and v.strip() for v in pilot.values())
                or pilot["stage"] not in ("import","geometry")):
            raise ValueError('Expected [pilot] with stage import or geometry, baboon_run and poses')
        run = args.run if args.run is not None else path.parent / pilot["baboon_run"]
        pattern = args.poses if args.poses is not None else pilot["poses"]
        data = load_run(run, pattern)
        print(f"{len(data.atoms)} atoms | {len(data.poses)} NACs | source medium: {data.source_medium}")
        for p in data.poses:
            labels = ", ".join(f"{c.id} {c.reaction}" for c in p.channels)
            print(f"{p.name:20} {p.nuc:3} -> {p.elec:3}  {p.distance_A:.4f} A  {labels}")
        geometry = pilot["stage"] == "geometry"
        if geometry and args.plan:
            from house_of_monkey.caesar.geometry import pilot as check_geometry
            print("Verified geometry:", check_geometry(data))
        if not args.plan:
            # Save effective inputs so CLI overrides and relocated configs replay correctly.
            effective = ('[pilot]\nstage = ' + json.dumps(pilot["stage"]) + '\nbaboon_run = ' +
                         json.dumps(Path(data.source_run).as_posix(), ensure_ascii=False) +
                         '\nposes = ' + json.dumps(pattern) + '\n').encode("utf-8")
            if style:
                effective=render_input(load_settings(effective)).encode("utf8")
            print("Imported:", publish(path.parent / "Cage_runs", effective, data, geometry))
    except (ValueError, KeyError, TypeError, ImportError, RuntimeError, OSError, csv.Error) as error:
        cli.exit(2, cli.format_usage()+"\n".join(problem_lines(error))+"\n")


if __name__ == "__main__":
    main()
