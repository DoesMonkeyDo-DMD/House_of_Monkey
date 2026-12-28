"""One water input. Pack, validate, optimize and optionally run fixed-solute NVT."""
import json
import hashlib
import numpy as np
from pathlib import Path
import subprocess
from . import solvent, dynamics, optimization, output, ambertools
from .io_baboon import require
from house_of_monkey.common.messages import advise
from .trajectory import export_trajectories
from .input_format import load_settings, no_levels, render_input
from .shapes import is_run, outside_run, read_run, shapes_advice


def amber(run):
    root = Path(__file__).resolve().parents[2]
    cause = "PARAM builds the force field with AmberTools, which is run through WSL or on this Linux computer."
    tries = [f"If AmberTools ran and failed: read commands.log and leap.txt in the amber_... folder of {run}.",
             "If AmberTools was not found: "+ambertools.SETTINGS,
             "If WSL or AmberTools is not installed: build the box on a computer that has it and copy the folder here."]
    try:
        proc = subprocess.run(ambertools.command("amber",run),cwd=root)
    except OSError as error:
        raise advise(error,cause,tries)
    if proc.returncode:
        raise advise(RuntimeError(f"AmberTools failed (exit {proc.returncode}). Check {run} for commands.log or leap.txt"),
                     cause,tries)
    # The packed run was created exclusively for this invocation.
    records = list(run.glob("amber_*/parameters.json"))
    require(len(records)==1, "Expected one completed Amber parameter record")
    return records[0].parent


FREE_KEYS = ("runs","max_ps","start","escape","temperature","solvent_mass","seed")
CONFINED_KEYS = ("runs","max_ps","start","wall","temperature","solvent_mass","seed")


def job_cores(nprocs,runs):
    """(jobs, threads of each job) for %pal nprocs."""
    threads = min(2,nprocs)
    return max(1,min(nprocs//threads,runs)),threads


def free_options(raw,stage,path,medium=None,beside=None):
    """Validate %Caesar Mode Free or Confined. Return None when the input has no %Caesar block.

    beside: the folder of the input the user wrote, if path is a copy of it.
    """
    if raw is None:
        return None
    if not isinstance(raw,dict) or "mode" not in raw:      # an older [approach] section
        raise no_levels("[approach] without mode")
    mode = str(raw["mode"]).capitalize()
    require(mode in ("Free","Confined"),"%Caesar Mode must be Free or Confined")
    keys,distance = (FREE_KEYS,"EscapeDistance") if mode=="Free" else (CONFINED_KEYS,"WallDistance")
    require(set(raw)<=set(keys)|{"mode","shapes","nprocs"},f"Mode {mode} accepts Shapes, Runs, MaxTime, StartDistance, "
            f"{distance}, Temperature, SolventMass and Seed")
    require(stage=="parameters",f"%Caesar Mode {mode} uses PARAM")
    if str(medium).strip().lower()=="water":
        raise advise(ValueError(f"Mode {mode} does not run in water yet"),
                     f"The {mode.lower()} runs move whole molecules of an organic solvent; a water box stops after PARAM.",
                     ["Choose an organic solvent, such as ethanol."], "! USER Sol(Ethanol) PARAM")
    if not (isinstance(raw.get("shapes"),str) and raw["shapes"]):
        raise shapes_advice(ValueError("Set Shapes to a finished Baboon run or to the data/<pair> folder"),mode)
    system = (path.parent/raw["shapes"]).resolve()
    result = {k:raw[k] for k in keys if k in raw}
    require(type(raw.get("seed",0)) is int and raw.get("seed",0)>=0,"%Caesar Seed must be a whole number, 0 or more")
    if is_run(system):
        read_run(system,mode)
        result["results"] = (beside or path.parent).resolve()/"04_caesar"
        outside_run(system,result["results"])
    elif not (system/"01_shapes").is_dir():
        raise shapes_advice(ValueError(f"No 01_shapes folder and no finished Baboon run in {system}"),mode)
    from .confined import RUNS
    if "nprocs" in raw:
        require(type(raw["nprocs"]) is int and raw["nprocs"]>0,"%pal nprocs must be at least 1")
        result["jobs"],result["threads"] = job_cores(raw["nprocs"],result.get("runs",RUNS if mode=="Confined" else 200))
        print(f"Cores: {result['jobs']} jobs x {result['threads']} threads (%pal nprocs {raw['nprocs']})")
    if mode=="Confined":
        print(f"Confined motion (soft wall, no pulling): {result.get('runs',RUNS)} runs, shapes from {system}")
        return dict(result,mode="confined",system=system)
    print(f"Free motion (no pulling): {result.get('runs',200)} runs, shapes from {system}")
    return dict(result,system=system)


def free_run(folder,settings):
    """Store results under data/<pair>/04_caesar/<solvent>_<T>K/rNN; Mode Confined: <solvent>_<T>K_confined/rNN.

    With the shapes of a Baboon run, 04_caesar is beside the input.
    """
    from . import confined, free
    module,keys = (confined,CONFINED_KEYS) if settings.get("mode")=="confined" else (free,FREE_KEYS)
    meta = json.loads((folder.parent/"manifest.json").read_text(encoding="utf8"))
    solvent_name = meta["solvent"]["name"] if meta.get("solvent") else "Water"
    condition = f"{dict(Ethanol='EtOH',Acetonitrile='MeCN').get(solvent_name,solvent_name)}_{settings.get('temperature',298.15):.0f}K"
    base = settings.get("results",settings["system"]/"04_caesar")/(condition+"_confined"*(module is confined))
    number = 1
    while True:
        out = base/f"r{number:02d}"
        try:
            out.mkdir(parents=True)
            break
        except FileExistsError:
            number += 1
    argv = [str(folder),"--system",str(settings["system"]),"--out",str(out),"--print",output.level()]
    for key in (*keys,"jobs","threads"):
        if key in settings:
            argv += ["--"+key.replace("_","-"),str(settings[key])]
    for key,item in output.OPTIONS.items():
        argv += ["--"+key.replace("_","-"),str(item).lower() if type(item) is bool else str(item)]
    try:
        module.run_study(module.arguments(argv))
    except BaseException:
        if not any(out.iterdir()):      # stopped before it wrote anything
            out.rmdir()
        raise
    return out


def trajectory_outputs(record,out,base,remove_solvent):
    if remove_solvent:
        record["solute_trajectories"] = [p.relative_to(base.resolve()).as_posix()
                                         for p in export_trajectories(out)]


def trajectory_path(out,run):
    return (out/output.md_file()).relative_to(run).as_posix() if output.md_file() else None


def free_input(settings):
    """%Caesar in the saved copy of the input. The section keeps its old name, [approach]."""
    return "\n[approach]\n"+"".join(f"{k} = {json.dumps(v)}\n" for k,v in settings.items()) if settings is not None else ""


def md_from_saved(config, section, path, opts, steps, interval, preview, *, keyword_input=False):
    """Reuse the exact packed system/topology belonging to an optimized XYZ."""
    source = (path.parent/opts["md_start"]).resolve()
    require(source.is_file() and source.name=="optimized.xyz","Select a saved optimized.xyz")
    folder = source.parent.parent
    run = folder.parent
    meta = json.loads((run/"manifest.json").read_text(encoding="utf8"))
    params = json.loads((folder/"parameters.json").read_text(encoding="utf8"))
    packed = (run/"packed.xyz").read_bytes()
    dynamics.check_parameter_files(folder,params,packed)
    output.region(meta)
    supplied, medium, model, _, cutoffs, _, offset = solvent.validate_config(config)
    actual = meta["solvent"]["name"] if meta.get("solvent") else "Water"
    require(medium==actual,"MD start solvent differs from input")
    if medium=="Water":
        require(model.upper()==meta["water_model"],"MD start water model differs")
    require(offset==meta["extra_COM_A"] and config["seed"]==meta["settings"]["seed"],
            "MD start extrapolation or seed differs from input")
    require(config.get("edge_A")==meta["settings"].get("edge_A"),"MD start box edge differs from saved system")
    require(cutoffs==meta["shell_cutoffs_A"],"MD start shell cutoffs differ from saved system")
    effective = dict(config)
    if supplied:
        xyz_source = (path.parent/config["xyz"]).resolve()
        require(hashlib.sha256(xyz_source.read_bytes()).hexdigest()==meta["source_sha256"].get("A+B.xyz"),
                "MD start belongs to a different A+B.xyz")
        effective["xyz"] = xyz_source.as_posix()
    else:
        archive = (path.parent/config["archive"]).resolve()
        require("archive" in meta["settings"] and config["pose"]==meta["settings"]["pose"],
                "MD start belongs to a different archive pose")
        from .io_baboon import load_run
        archived=load_run(archive,"reactant/"+config["pose"]+".xyz")
        require(archived.input_sha256==meta["source_sha256"],"MD start archive contents differ from saved system")
        effective["archive"] = archive.as_posix()
    rows = [line.split() for line in packed.decode().splitlines()[2:]]
    dynamics.read_optimized_configuration(source,[r[0] for r in rows],np.array([r[1:] for r in rows],float),
                                          len(meta["solute_ids"]),meta["box_vectors_A"])
    print("Reuse validated Amber topology and optimized coordinates:",source,flush=True)
    if preview:
        return
    out = dynamics.start(folder,steps,interval,md_only=True,initial_configuration=source)
    workflow_opts = dict(opts,md_start=source.as_posix(),nvt_steps=steps)
    (out/"Cage.inp").write_text(f"[{section}]\n"+"".join(f"{k} = {json.dumps(v)}\n" for k,v in effective.items())+
                                "\n[workflow]\n"+"".join(f"{k} = {json.dumps(v)}\n" for k,v in workflow_opts.items()),
                                encoding="utf8")
    if keyword_input:
        saved=out/"Cage.inp"
        saved.write_text(render_input(load_settings(saved.read_bytes())),encoding="utf8")
    record = dict(requested="md",completed="md",equilibrated=False,source_run=run.as_posix(),
                  parameters=folder.as_posix(),md_start=source.as_posix(),
                  initial_configuration="initial.xyz",trajectory=output.md_file())
    trajectory_outputs(record,out,out,opts.get("remove_solvent_trj",False))
    (out/"workflow.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    return out


def workflow(settings,path,preview=False,*,keyword_input=False,defer_geometry=False,beside=None):
    opts = settings.get("workflow",{})
    require(isinstance(opts,dict) and set(opts)<={"stage","nvt_steps","xyz_interval",
                                                         "optimization_force_tolerance","optimization_max_iterations","md_start",
                                                         "remove_solvent_trj","print",*output.KEYS}, "Invalid workflow settings")
    stage = opts.get("stage","pack")
    require(stage in ("pack","parameters","optimize","md","relax"), "Use pack, parameters, optimize, md or relax")
    source = opts.get("md_start","")
    require(isinstance(source,str) and (not source or stage=="md"),"md_start applies only to stage md")
    remove_solvent = opts.get("remove_solvent_trj",False)
    require(type(remove_solvent) is bool, "remove_solvent_trj must be true or false")
    require(isinstance(opts.get("print","medium"),str), "Print must be Low, Medium or High")
    output.configure(opts.get("print","medium"),opts)
    interval = opts.get("xyz_interval",50)
    require(type(interval) is int and interval>0, "xyz_interval must be a positive integer")
    steps = opts.get("nvt_steps",500)
    require(type(steps) is int and steps>0, "nvt_steps must be a positive integer")
    tolerance = opts.get("optimization_force_tolerance",optimization.DEFAULT_FORCE_TOLERANCE)
    limit = opts.get("optimization_max_iterations",optimization.DEFAULT_MAX_ITERATIONS)
    optimization.validate_options(tolerance,limit)
    print("Solvent workflow:",stage,flush=True)
    if remove_solvent:
        print("Export remove_solvent_trj.xyz for each MD trajectory")
    if stage!="pack" and not source:
        print("GAFF / AM1-BCC with AmberTools, then OpenMM topology validation")
    if stage in ("optimize","relax"):
        print(f"Solvent optimization: force RMS <= {tolerance:g} kJ/mol/nm, max iterations = {limit}")
        print("Save optimized.xyz before continuing")
    if stage in ("relax","md"):
        starting = "after converged optimization" if stage=="relax" else ("from optimized.xyz" if source else "from packed.xyz")
        print(f"{steps} fixed-solute NVT steps at 1 fs {starting}")
        if output.md_file():
            print(f"{output.md_file()}: {1+(steps+interval-1)//interval} frames including step 0 and final")
        else:
            require(not remove_solvent,"RemoveSolventTrj needs PrintFullTRJ true. For A and B only, use PrintSoluteTRJ and SoluteInterval")
    if stage in ("relax","md"):
        print("XYZ files, MD:",", ".join(k for k,v in output.wanted(md=True).items() if v) or "none")
    if "solvent" not in settings and "water" not in settings:
        raise advise(ValueError("The input has no [solvent] or [water] section"),
                     "A workflow needs to know which box to build.", ["Add one of the two sections."],
                     '[solvent]\nname = "Ethanol"\nxyz = "A+B.xyz"\nseed = 42\noffset_A = 0')
    section = "solvent" if "solvent" in settings else "water"
    config = settings[section]
    if section=="solvent" and "name" not in config:
        raise ValueError("Set solvent.name")
    free_settings = free_options(settings.get("approach"),stage,path,config.get("name","Water"),beside)
    if free_settings:
        print(f"XYZ files, {free_settings.get('mode','free')} runs:",", ".join(k for k,v in output.wanted().items() if v) or "none")
        # Saved copies of the input live in other folders.
        settings["approach"]=dict(settings["approach"],shapes=free_settings["system"].as_posix())
    if defer_geometry:
        require(preview and not source,"Geometry can only be deferred during a generated-complex preview")
        solvent.validate_config(config)
        print("Solvent box dimensions will be calculated from the selected generated geometry")
        return
    if stage=="md" and source:
        return md_from_saved(config,section,path,opts,steps,interval,preview,keyword_input=keyword_input)
    pack_options={"generic_archive":True} if keyword_input and "archive" in config else {}
    run = solvent.prepare(config,path,preview,**pack_options)
    if preview:
        return run
    if stage=="pack":
        if keyword_input:
            saved=run/"Cage.inp"
            saved.write_text(render_input(load_settings(saved.read_bytes())),encoding="utf8")
        return run
    with (run/"Cage.inp").open("a",encoding="utf8") as f:
        f.write(f'\n[workflow]\nstage = "{stage}"\nnvt_steps = {steps}\n'
                f'optimization_force_tolerance = {tolerance}\noptimization_max_iterations = {limit}\n')
        if "remove_solvent_trj" in opts:
            f.write(f'remove_solvent_trj = {json.dumps(remove_solvent)}\n')
        if "print" in opts:
            f.write(f'print = {json.dumps(opts["print"])}\n')
        for key in output.KEYS:      # only what the input says: the defaults differ between MD and free runs
            if key in opts:
                f.write(f'{key} = {json.dumps(opts[key])}\n')
        f.write(free_input(settings.get("approach")))
    if keyword_input:
        saved=run/"Cage.inp"
        saved.write_text(render_input(load_settings(saved.read_bytes())),encoding="utf8")
    record = dict(requested=stage,completed="pack",equilibrated=False)
    try:
        output.region(json.loads((run/"manifest.json").read_text(encoding="utf8")) if "region_atoms" in opts else {})
        folder = amber(run)
        record["parameters"] = folder.name
        record["completed"] = "parameterized"
        if stage=="parameters":
            dynamics.start(folder,0,interval)
            record["completed"] = "validated"
            if free_settings:
                name = "confined_motion" if free_settings.get("mode")=="confined" else "free_motion"
                record[name] = free_run(folder,free_settings).as_posix()
                record["completed"] = name
            return run
        if stage=="md":
            out = dynamics.start(folder,steps,interval,md_only=True)
            record["completed"] = "md"
            record["md"] = out.relative_to(run).as_posix()
            record["initial_configuration"] = (out/"initial.xyz").relative_to(run).as_posix()
            record["trajectory"] = trajectory_path(out,run)
            trajectory_outputs(record,out,run,remove_solvent)
            return run
        out = dynamics.start(folder,steps if stage=="relax" else 0,interval,
                             optimize_only=stage=="optimize",
                             optimization_force_tolerance=tolerance,optimization_max_iterations=limit)
        record["optimization"] = (out/"optimization.json").relative_to(run).as_posix()
        record["optimized_configuration"] = (out/"optimized.xyz").relative_to(run).as_posix()
        record["completed"] = "optimized"
        if stage=="relax":
            record["relaxation"] = out.relative_to(run).as_posix()
            record["trajectory"] = trajectory_path(out,run)
            record["completed"] = "relax"
        trajectory_outputs(record,out,run,remove_solvent)
    except Exception as error:
        record["error"] = str(error)
        # Optimization may have succeeded before a subsequent NVT failure.
        if "parameters" in record and record["completed"]=="parameterized":
            reports = list((run/record["parameters"]).glob("*/optimization.json"))
            if len(reports)==1:
                report = reports[0]
                record["optimization"] = report.relative_to(run).as_posix()
                record["completed"] = "validated"
                if json.loads(report.read_text())["converged"] and (report.parent/"optimized.xyz").is_file():
                    record["optimized_configuration"] = (report.parent/"optimized.xyz").relative_to(run).as_posix()
                    record["completed"] = "optimized"
        raise
    finally:
        (run/"workflow.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    return run
