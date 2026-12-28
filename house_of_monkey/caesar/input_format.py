"""ORCA-inspired keyword inputs translated into Cage's existing module settings."""
import difflib
import re
import tomllib

from house_of_monkey.common.input_format import convert, keyword_style, normal, parse, quote
from house_of_monkey.common.messages import advise
from .output import FILES


STAGES = {"pack":"pack", "param":"parameters", "opt":"optimize", "md":"md", "relax":"relax"}
# Input keyword, internal option, and value type. Keep syntax translation in one place.
FIELDS = {
    "molecule": {"A":("A",str), "B":("B",str), "AB":("AB",str)},
    "baboon": {"Conformers":("conformers",int), "Starts":("starts",int), "NCPU":("ncpu",int), "Seed":("seed",int),
               "SelectConformer":("select_conformer",int), "Contact":("contact",str)},
    "fragment": {"Mode":("mode",str), "A":("A",str), "B":("B",str)},
    "import": {"Source":("baboon_run",str), "Pose":("pose",str), "Poses":("poses",str)},
    "sol": {"Model":("model",str), "Seed":("seed",int), "Offset":("offset_A",float), "Edge":("edge_A",float),
            "Cutoffs":("cutoffs_A",list), "Extrapolate":("extrapolation",tuple)},
    "opt": {"MaxIter":("optimization_max_iterations",int), "ForceTol":("optimization_force_tolerance",float)},
    "md": {"Steps":("nvt_steps",int), "StartFile":("md_start",str), "Start":("md_start_old",str)},
    # Free motion (Mode Free): nothing is pulled. Mode Confined: the same with a soft wall around A.
    "caesar": {"Mode":("mode",str), "Shapes":("shapes",str), "Runs":("runs",int), "MaxTime":("max_ps",float),
               "StartDistance":("start",float), "EscapeDistance":("escape",float), "WallDistance":("wall",float),
               "Temperature":("temperature",float), "SolventMass":("solvent_mass",float), "Seed":("seed",int)},
    "pal": {"nprocs":("nprocs",int)},
    "output": {"XYZInterval":("xyz_interval",int), "RemoveSolventTrj":("remove_solvent_trj",bool),
               "Directory":("directory",str), "Print":("print",str), **FILES},
}


# Options of the pulled approach, Level1 to Level3, which is no longer in the program.
PULLED = {"enabled","level","step","minstep","clash","forceconstant","stepsperincrement","sampleinterval","replicas",
          "windowsteps","releasesteps","contacttol","angletol","rmsdtol"}


def no_levels(found):
    return advise(ValueError(f"{found}: the pulled approach (Level1 to Level3) is no longer in Caesar"),
                  "It could not show which shape forms by itself, or how fast. Free motion does that without pulling.",
                  ["For free motion use PARAM and %Caesar with Mode Free.",
                   "To prepare the box only, remove the Level word and the %Caesar block."],
                  '! USER Sol(Ethanol) PARAM\n%Caesar\n    Mode Free\n    Shapes "../data/<pair>"\nend')


def old_baboon(found):
    return advise(ValueError(f"{found}: Baboon is part of House of Monkey and needs no path or version"),
                  "The input was written for an older version.", ["Remove Path and Version from %baboon."])


def no_solvent():
    return advise(ValueError("Solvent in %baboon is no longer an option: the complex of A and B is made in gas"),
                  "It accepted only gas.", ["Take the line out of %baboon. The solvent of the box is Sol(name) in the ! line."])


def refuse_old(text):
    """Old inputs stop with the reason, not with an unknown option."""
    block = ""
    for line in text.splitlines():
        words = line.split("#")[0].lower().split()
        if not words:
            continue
        if words[0].startswith("!"):
            for word in " ".join(words)[1:].split():
                if re.fullmatch(r"level\d*",word):
                    raise no_levels(word.capitalize())
            continue
        if words[0].startswith("%"):
            block,words = words[0][1:],words[1:]
        if block=="caesar" and words and normal(words[0]) in PULLED:
            raise no_levels(f"%Caesar {words[0]}")
        if block=="baboon" and words and words[0] in ("path","version"):
            raise old_baboon(f"%baboon {words[0].capitalize()}")
        if block=="baboon" and words and normal(words[0])=="solvent":
            raise no_solvent()


def value(key, kind, args):
    if key == "contact":
        contact = re.fullmatch(r"B:(\d+)\s*(?:->\s*)?A:(\d+)"," ".join(args),re.I)
        if not contact or min(map(int,contact.groups())) < 1:
            raise ValueError("Contact must be B:i A:j (one-based fragment indices)")
        return f"B:{int(contact[1])} -> A:{int(contact[2])}"
    if kind is tuple:
        if len(args)!=2:
            raise ValueError("Extrapolate requires step length and number of steps")
        return float(args[0]),int(args[1])
    if kind is list:
        if len(args)!=2:
            raise ValueError("Cutoffs requires B-site and A-site radii")
        return list(map(float,args))
    return convert(key,kind,args)


def parse_keyword(text):
    refuse_old(text)
    header,blocks = parse(text,FIELDS,value)

    source = medium = stage = None
    for word in header:
        tag=word.lower()
        sol=re.fullmatch(r"sol\(([^()]+)\)",word,re.I)
        if tag in ("user","baboon","import","archive") and source is None:
            source="import" if tag=="archive" else tag
        elif sol and medium is None:
            medium=sol[1]
        elif tag in (*STAGES,"geometry") and stage is None:
            stage=tag
        else:
            valid=["USER","Baboon","Import",*(s.upper() for s in STAGES),"GEOMETRY","Sol(name)"]
            close=difflib.get_close_matches(word,valid,n=1)
            raise advise(ValueError(f"Unknown or repeated calculation keyword: {word}"),
                         "A spelling mistake, or two words of the same kind.",
                         ([f"Write {close[0]} instead of {word}."] if close else [])+[f"Words: {', '.join(valid)}"],
                         "! "+" ".join(close[0] if w==word else w for w in header) if close else "")
    if source is None:
        raise ValueError("Choose USER, Baboon or Import in the ! line")
    if stage=="geometry" and (source!="import" or medium):
        raise ValueError("GEOMETRY is an import-only stage")
    if medium is None and stage in STAGES:
        raise ValueError("Choose Sol(name) for a solvent calculation")

    cores=blocks.pop("pal",{}).get("nprocs")
    if cores is not None:
        if cores<1:
            raise ValueError("%pal nprocs must be at least 1")
        if source!="baboon" and "caesar" not in blocks:
            raise advise(ValueError("%pal nprocs has no effect in this calculation"),
                         "It sets the cores of Mode Free, Mode Confined and the complex generation of Baboon. OPT, MD and RELAX use 2 threads.",
                         ["Take the %pal line out."])
        if source=="baboon":
            own=blocks.setdefault("baboon",{}).setdefault("ncpu",cores)
            if own!=cores:
                raise ValueError(f"%pal nprocs {cores} and %baboon NCPU {own} differ. Set %pal nprocs only.")
    md=blocks.get("md",{})
    if "md_start_old" in md:
        if "md_start" in md:
            raise ValueError("StartFile and Start, its old name, are both in %md. Keep StartFile.")
        md["md_start"]=md.pop("md_start_old")

    allowed={"output"}
    if source=="import":
        allowed.add("import")
    else:
        allowed.add("molecule")
        if source=="baboon": allowed.add("baboon")
        elif medium is None: allowed.add("fragment")
    if medium is not None:
        allowed.update(("sol","opt","md","caesar"))
    if set(blocks)-allowed:
        raise ValueError("Blocks incompatible with calculation: "+", ".join(sorted(set(blocks)-allowed)))

    result={}
    output=blocks.get("output",{}).copy()
    directory=output.pop("directory",None)
    if directory is not None:
        if source=="import" or (source=="user" and medium is not None):
            raise ValueError("Directory is available for complex-generation calculations")
        result["output"]={"directory":directory}
    imported=blocks.get("import",{})
    if source=="import":
        if not imported.get("baboon_run") or ("pose" in imported and "poses" in imported):
            raise ValueError("%import requires Source and either Pose or Poses")
        if medium is None:
            if output:
                raise ValueError("Trajectory output options require a solvent calculation")
            pattern=imported.get("poses","reactant/RS_*.xyz")
            if "pose" in imported: pattern=f"reactant/{imported['pose']}.xyz"
            return {"pilot":{"stage":"geometry" if stage=="geometry" else "import",
                             "baboon_run":imported["baboon_run"],"poses":pattern}}
        if "pose" not in imported:
            raise ValueError("Choose one Pose in %import for a solvent calculation")
    else:
        molecule=blocks.get("molecule",{}).copy()
        required={"AB"} if source=="user" else {"A","B"}
        if set(molecule)-required:
            raise ValueError("Incorrect %molecule files for selected source")
        for key in required:
            molecule.setdefault(key,"A+B.xyz" if key=="AB" else key+".xyz")
        if source=="baboon" or medium is None:
            result.update(complex={"engine":source.upper()},molecule=molecule)
            if source=="baboon": result["baboon"]=blocks.get("baboon",{}).copy()
            elif "fragment" in blocks:
                fragment=blocks["fragment"].copy()
                fragment["mode"]=fragment.get("mode","auto").lower()
                if set(fragment)!=( {"mode","A","B"} if fragment["mode"]=="manual" else {"mode"}):
                    raise ValueError("Manual %fragment requires A and B ranges")
                result["fragment"]=fragment
        if medium is None:
            if output: raise ValueError("Trajectory output options require a solvent calculation")
            return result

    sol=blocks.get("sol",{}).copy()
    if "extrapolation" in sol:
        if "offset_A" in sol: raise ValueError("Choose Extrapolate or Offset in %sol")
        sol["extrapolation_step_A"],sol["extrapolation_steps"]=sol.pop("extrapolation")
    if "extrapolation_step_A" not in sol: sol.setdefault("offset_A",0.)
    sol.setdefault("seed",42)
    sol["name"]=medium
    if source=="import":
        sol.update(archive=imported["baboon_run"],pose=imported["pose"])
    else:
        sol["xyz"]=molecule["AB"] if source=="user" else "complex/AB_001.xyz"
    workflow={"stage":STAGES[stage or "pack"],**blocks.get("opt",{}),**blocks.get("md",{}),**output}
    if source=="baboon" and workflow.get("md_start"):
        raise ValueError("Reuse optimized coordinates with USER Sol(name) MD")
    result.update(solvent=sol,workflow=workflow)
    if "caesar" in blocks:
        caesar=blocks["caesar"].copy()
        if "mode" not in caesar:
            raise no_levels("%Caesar without Mode")
        if caesar["mode"].lower() not in ("free","confined"):
            raise ValueError("%Caesar Mode must be Free or Confined")
        if workflow["stage"]!="parameters":
            raise ValueError(f"%Caesar Mode {caesar['mode'].capitalize()} uses PARAM")
        if cores is not None:
            caesar["nprocs"]=cores
        result["approach"]=caesar
    return result


def load_settings(raw):
    text=raw.decode("utf-8-sig") if isinstance(raw,bytes) else raw
    return parse_keyword(text) if keyword_style(text) else tomllib.loads(text)


def render_input(settings):
    """Write a replayable keyword input from normalized settings."""
    sol=settings.get("solvent",settings.get("water"))
    workflow=settings.get("workflow",{})
    caesar=settings.get("approach")
    complex_cfg=settings.get("complex")
    pilot=settings.get("pilot")
    if complex_cfg:
        source=complex_cfg["engine"].capitalize()
    elif pilot or (sol and "archive" in sol):
        source="Import"
    else:
        source="USER"
    words=[source]
    if sol is not None:
        words.extend((f"Sol({sol.get('name','Water')})",
                      next(k.upper() for k,v in STAGES.items() if v==workflow.get("stage","pack"))))
    elif pilot and pilot["stage"]=="geometry": words.append("GEOMETRY")
    lines=["! "+" ".join(words)]

    def block(name, values):
        if not values: return
        lines.extend(("", "%"+("Caesar" if name=="caesar" else name)))
        for label,(key,_) in FIELDS[name].items():
            if key in values:
                shown="{"+values[key]+"}" if key=="region_atoms" else quote(values[key])
                lines.append(f"    {label} {shown}")
        lines.append("end")

    if complex_cfg:
        block("molecule",settings["molecule"])
        block("baboon",settings.get("baboon",{}))
        block("fragment",settings.get("fragment",{}))
    elif pilot:
        block("import",pilot)
    elif sol and "archive" in sol:
        block("import",{"baboon_run":sol["archive"],"pose":sol["pose"]})
    elif sol:
        block("molecule",{"AB":sol["xyz"]})
    if sol:
        values=sol.copy()
        if "extrapolation_step_A" in values:
            values["extrapolation"]=(values["extrapolation_step_A"],values["extrapolation_steps"])
        block("sol",values)
        block("opt",{key:workflow[key] for _,(key,_) in FIELDS["opt"].items() if key in workflow})
        block("md",{key:workflow[key] for _,(key,_) in FIELDS["md"].items() if key in workflow})
        if caesar is not None:
            block("caesar",caesar)
            block("pal",{k:v for k,v in caesar.items() if k=="nprocs"})
    output={**settings.get("output",{}),**{key:workflow[key] for _,(key,_) in FIELDS["output"].items() if key in workflow}}
    block("output",output)
    return "\n".join(lines)+"\n"
