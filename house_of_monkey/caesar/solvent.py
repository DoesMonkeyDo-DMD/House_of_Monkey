"""Pack mapped solute complexes in periodic water or organic-solvent boxes."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import numpy as np
from .geometry import ELEMENTS, MASS, pilot, separate
from house_of_monkey.common.messages import advise
from . import DEPS, organic
from .io_baboon import load_run, require
from .shells import shells


from .sizing import dimensions, members, tile, RADII


def template(model):
    if DEPS.is_dir() and str(DEPS) not in sys.path:
        sys.path.insert(0, str(DEPS))
    import openmm
    from openmm import app, unit
    import xml.etree.ElementTree as ET
    folder = Path(app.__file__).parent/"data"
    source = folder/(model+".pdb")
    xml = ET.parse(folder/(model+".xml"))
    oxygen = xml.find(f"./NonbondedForce/Atom[@type='{model}-O']")
    sigma = 10*float(oxygen.attrib["sigma"])
    pdb = app.PDBFile(str(source))
    vectors = pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.angstrom)
    period = float(vectors[0][0])
    require(np.allclose(vectors,period*np.eye(3)), "Expected cubic template")
    require(all([a.element.symbol for a in r.atoms()]==list("OHH")
                for r in pdb.topology.residues()), "Invalid water order")
    water = np.array(pdb.positions.value_in_unit(unit.angstrom)).reshape(-1,3,3)
    return water, period, sigma, openmm.__version__, hashlib.sha256(source.read_bytes()).hexdigest()


def available_bytes():
    if sys.platform == "win32":
        import ctypes
        status = (ctypes.c_ulonglong*8)()
        status[0] = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status[2]
    else:
        import os
        try:
            return os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            pass
    return None


def pack(x, seed, model, legacy, preview=False, cutoffs=(3.5,3.5), direct=None):
    water,period,sigma,version,digest = template(model)
    radii = RADII if direct is None else direct.radii
    if direct is None:
        center,radius,side = dimensions(x,sigma)
    else:
        center = np.average(x,axis=0,weights=direct.mass)
        radius = max(np.linalg.norm(x-center,axis=1)+radii)+sigma
        i,j = direct.sites
        side = float(np.ceil(20*max(radius+2*sigma,np.linalg.norm(x[i-1]-x[j-1])+sigma))/10)
    if legacy:
        side,center = period,x.mean(axis=0)
    require(max(cutoffs)<side/2,"Shell cutoff exceeds periodic half-width")
    # Budget covers tiled coordinates, atom tree, ID dictionaries and export.
    estimated = round(len(water)*(side/period)**3)
    budget = 32*1024**2 + estimated*2048
    print(f"Estimated {estimated:,} waters before exclusions, {budget/1024**2:,.1f} MiB packing budget")
    if preview:
        print(f"{model} cube {side:.1f} A, sphere radius {radius:.3f} A (estimate only)")
        return
    available = available_bytes()
    require(available is None or budget < available*.75,
            "Packing budget exceeds 75% of available RAM. Reduce extrapolation or free memory.")
    x = x-center+side/2
    require(np.all((x>0)&(x<side)), "Solute outside box")
    water += np.random.default_rng(seed).uniform(0,period,3)
    water -= period*np.floor(water[:,:1]/period)
    delta = water[:,1:]-water[:,:1]
    water[:,1:] -= period*np.rint(delta/period)
    if not legacy:
        water = tile(water,period,side,sigma)
    # Packing exclusions in A, independent of force-field parameters.
    limits = radii + np.array([1.52 if legacy else sigma/2,0.65,0.65])[:,None]
    keep = np.empty(len(water),dtype=bool)
    for start in range(0,len(water),1024):
        d = water[start:start+1024,:,None,:]-x
        keep[start:start+1024] = (np.linalg.norm(d-side*np.rint(d/side),axis=-1)>=limits).all(axis=(1,2))
    return x, side, sigma, water[keep], np.flatnonzero(keep)+1, version, digest


def extrapolation(cfg):
    """Return the final additional COM separation in angstroms."""
    keys = {"extrapolation_step_A","extrapolation_steps"}
    if "offset_A" in cfg:
        require(not keys.intersection(cfg), "Choose offset_A or extrapolation settings, not both")
        offset = cfg["offset_A"]
    else:
        require(keys <= set(cfg), "Set extrapolation_step_A and extrapolation_steps")
        step, count = cfg["extrapolation_step_A"], cfg["extrapolation_steps"]
        require(type(step) in (int,float) and step > 0 and np.isfinite(float(step)),
                "extrapolation_step_A must be a positive finite length")
        require(type(count) is int and count >= 0, "extrapolation_steps must be a nonnegative integer")
        offset = step*count
    require(type(offset) in (int,float) and offset >= 0 and np.isfinite(float(offset)),
            "Invalid extrapolation distance")
    return offset


def validate_config(cfg):
    require(isinstance(cfg,dict), "Invalid solvent settings")
    supplied = "xyz" in cfg
    required = {"xyz","seed"} if supplied else {"archive","pose","seed"}
    require(required <= set(cfg) <= required | {"name","model","cutoffs_A","offset_A","extrapolation_step_A","extrapolation_steps","edge_A"}, "Invalid solvent settings")
    medium = organic.name(cfg.get("name","Water"))
    is_water = medium=="Water"
    model = cfg.get("model","TIP3P") if is_water else medium
    if is_water:
        require(isinstance(model,str) and model.lower() in ("tip3p","spce","spc/e"),
                "Water model must be TIP3P or SPC/E")
        model = model.lower().replace("/","")
    else:
        require("model" not in cfg,"Organic solvents use GAFF/AM1-BCC. Remove the water model setting.")
    if "edge_A" in cfg:
        edge = cfg["edge_A"]
        require(not is_water,"Edge currently applies to organic solvents only")
        require(type(edge) in (int,float) and 20<edge<200,"Edge must be between 20 and 200 A (over twice the 10 A cutoff)")
    source = cfg["xyz" if supplied else "archive"]
    require(isinstance(source,str) and source.strip(),"Invalid source path")
    cutoffs = cfg.get("cutoffs_A",[3.5,3.5])
    require(isinstance(cutoffs,list) and len(cutoffs)==2 and all(
        type(c) in (float,int) and 0<c<1e100 for c in cutoffs),"Expected two positive shell cutoffs")
    name = "USER" if supplied else cfg["pose"]
    require(isinstance(name,str) and name.replace("_","").isalnum(), "Invalid pose")
    require(type(cfg["seed"]) is int and cfg["seed"]>=0, "Invalid seed")
    offset = extrapolation(cfg)
    require(offset<1e90,"Distance exceeds numerical range for box volume")
    return supplied, medium, model, source, cutoffs, name, offset


def free_density(count, molar_mass, side, solute, radii, spacing=0.2):
    """Solvent density (g/mL) in the part of the cubic box (A) outside the solute's van der Waals spheres."""
    low, high = (solute-radii[:,None]).min(axis=0), (solute+radii[:,None]).max(axis=0)
    axes = [np.arange(a+spacing/2,b,spacing) for a,b in zip(low,high)]
    occupied = 0
    for z in axes[2]:  # one plane at a time; overlapping atom spheres count once
        points = np.stack(np.meshgrid(axes[0],axes[1],[z],indexing="ij"),axis=-1).reshape(-1,3)
        inside = np.zeros(len(points),dtype=bool)
        for center,radius in zip(solute,radii):
            inside |= ((points-center)**2).sum(axis=1)<radius**2
        occupied += int(inside.sum())
    return count*molar_mass/.602214076/(side**3-occupied*spacing**3)


def density_note(density, reference):
    """The line(s) printed after packing."""
    text = f"Solvent density in the free volume: {density:.3f} g/mL (reference {reference:.3f})"
    if abs(density/reference-1)>.03:
        text += (f"\nWARNING: the density is {100*(density/reference-1):+.1f} % from the reference. "
                 "MD and RELAX keep this density; Free and diffusion adjust it at constant pressure.")
    return text


def prepare(cfg, path, preview, *, generic_archive=False):
    old_record = path.parent/"manifest.json"
    legacy = ("cutoffs_A" in cfg and "model" not in cfg and old_record.is_file()
              and json.loads(old_record.read_text(encoding="utf8")).get("sizing","legacy")=="legacy"
              and path.parent.name.startswith("water_"))
    supplied, medium, model, source, cutoffs, name, offset = validate_config(cfg)
    is_water = medium=="Water"
    print(f"Additional COM separation: {offset:g} A")
    archive = (path.parent/source).resolve()
    direct = None
    if supplied:
        from .direct import read_complex
        direct = read_complex(archive)
        coords = separate(direct.x, offset, direct.mass, direct.split)
        elements,sites = direct.elements,direct.sites
        atom_ids,edges = direct.ids,direct.edges
        hashes = {"A+B.xyz":direct.sha}
    else:
        data = load_run(archive,"reactant/"+name+".xyz")
        require(len(data.poses)==1,"Select one archived pose")
        pose = data.poses[0]
        hashes=data.input_sha256
        if generic_archive:
            from .direct import parse_complex
            n,e=data.atoms[pose.nuc-1].source_id,data.atoms[pose.elec-1].source_id
            if not (n.startswith("B:") and e.startswith("A:")):
                raise advise(ValueError("Solvent preparation requires a mapped B-to-A contact"),
                             "In this pose an atom of A attacks B; the solvent box needs the contact written as B:i -> A:j.",
                             ["Use the RS file of this pose as USER input and write the same two atoms as B:i -> A:j in its second line."],
                             f"{e} -> {n}")
            rows=[str(len(data.atoms)),f"{n} -> {e} | {pose.name}"]
            rows.extend(atom.element+" "+" ".join(map(str,xyz)) for atom,xyz in zip(data.atoms,pose.xyz_A,strict=True))
            direct=parse_complex(("\n".join(rows)+"\n").encode("utf8"),pose.name)
            require(direct.ids==[a.source_id for a in data.atoms] and direct.edges==list(data.connectivity),
                    "Imported pose differs from its archived mapping")
            coords=separate(direct.x,offset,direct.mass,direct.split)
            elements,sites=direct.elements,direct.sites
            atom_ids,edges=direct.ids,direct.edges
        else:
            require(pilot(data)==1,"Select one pilot")
            coords,elements,sites = separate(pose.xyz_A,offset),ELEMENTS,[13,pose.elec]
            atom_ids,edges = [a.source_id for a in data.atoms],data.connectivity
    if is_water:
        result = pack(coords,cfg["seed"],model,legacy,preview,cutoffs,direct)
        if preview:
            return
        x,side,sigma,w,ids,version,digest = result
        solvent_elements = tuple("OHH")
        centers = w[:,0]
        if direct is not None:
            center = np.average(x,axis=0,weights=direct.mass)
            radius = max(np.linalg.norm(x-center,axis=1)+direct.radii)+sigma
            inside = np.linalg.norm(centers-center,axis=1)<=radius
            cage_ids = set(ids[inside].tolist())
        else:
            center,radius,inside,cage_ids = members(x,centers,ids,sigma,side)
    else:
        masses = direct.mass if direct is not None else MASS
        radii = direct.radii if direct is not None else RADII
        result = organic.prepare_pack(coords,elements,masses,radii,sites,medium,cfg["seed"],cutoffs,preview,
                                      None if preview else available_bytes(),cfg.get("edge_A"))
        if preview:
            return
        x,side,radius,w,spec,pack_input,pack_log = result
        solvent_elements = tuple(spec["elements"])
        ids = np.arange(1,len(w)+1)
        center = np.average(x,axis=0,weights=masses)
        centers = np.average(w,axis=1,weights=spec["masses"])
        delta = centers-center
        inside = np.linalg.norm(delta-side*np.rint(delta/side),axis=1)<=radius
        cage_ids = set(ids[inside].tolist())
    label = "waters" if is_water else "solvent molecules"
    solute_radii = direct.radii if direct is not None else RADII
    molar_mass, reference = (18.0153, .997) if is_water else (sum(spec["masses"]), spec["density_g_ml"])
    print(density_note(free_density(len(ids),molar_mass,side,x,solute_radii),reference))
    print(f"{model} cube {side:.1f} A, sphere radius {radius:.3f} A, {len(cage_ids)} cage {label}")
    ids = ids.tolist()
    groups = shells(x[sites[0]-1],x[sites[1]-1],dict(zip(ids,centers)),[side]*3,cutoffs)
    print(name, len(ids), label+". B site, A site, shared, gap:", *map(len,groups))
    parent = path.parent/"Cage_runs"
    require(not parent.resolve().is_relative_to(archive),"Output inside archive")
    parent.mkdir(exist_ok=True)
    target = parent/(("water_" if is_water else "solvent_")+uuid4().hex[:16])
    with TemporaryDirectory(dir=parent) as tmp:
        out = Path(tmp)
        settings = dict(cfg, archive=archive.as_posix()) if not supplied else dict(cfg,xyz="A+B.xyz")
        if direct is not None:
            (out/"A+B.xyz").write_bytes(direct.raw)
        if is_water and not legacy:
            settings["model"] = model.upper()
        if "name" in cfg:
            settings["name"] = medium
        section = "solvent" if "name" in cfg else "water"
        (out/"Cage.inp").write_text(f"[{section}]\n"+"".join(
            f"{k} = {json.dumps(v,ensure_ascii=False)}\n" for k,v in settings.items()),encoding="utf8")
        info = dict(stage="packed",extra_COM_A=offset,equilibrated=False,solute_parameters=None,
                    source_sha256=hashes,settings=settings,box_vectors_A=(np.eye(3)*side).tolist(),
                    cage_center_A=center.tolist(),cage_radius_A=radius,shell_cutoffs_A=cutoffs,
                    site_ids=sites,index_base=1,solute_ids=atom_ids,chemistry=direct.chemistry if direct is not None else None,
                    solute_edges=edges)
        if is_water:
            info.update(openmm=version,template_sha256=digest,packing_version=2,
                        sizing="legacy" if legacy else "auto_v1",oxygen_sigma_A=sigma,
                        cage_water_ids=sorted(cage_ids),water_model=model.upper(),water_order="O H H",
                        water_id_to_oxygen_row={key:len(elements)+1+3*i for i,key in enumerate(ids)})
        else:
            info.update(packing_version=3,sizing="organic_v1",solvent=spec,
                        cage_solvent_ids=sorted(cage_ids),shell_reference="molecule COM",
                        solvent_id_to_first_row={key:len(elements)+1+len(solvent_elements)*i for i,key in enumerate(ids)})
            organic.xyz_file(out/"solute.xyz",elements,x)
            organic.xyz_file(out/"solvent.xyz",solvent_elements,spec["template_xyz_A"])
            (out/"packmol.inp").write_text(pack_input,encoding="utf8")
            (out/"packmol.log").write_text(pack_log,encoding="utf8")
        (out/"manifest.json").write_text(json.dumps(info,indent=2),encoding="utf8")
        for filename,subset in (("packed.xyz",w),("cage.xyz",w[inside])):
            xyz = np.vstack((x,subset.reshape(-1,3)))
            with (out/filename).open("w") as f:
                print(len(xyz),file=f)
                print(name,f"packed only, angstrom, {side} A cube, {filename}",file=f)
                for e,v in zip(elements+solvent_elements*len(subset),xyz,strict=True):
                    print(e,*v,file=f)
        with (out/"shells.csv").open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame","group","count","water_ids" if is_water else "solvent_ids"])
            for label,g in zip((*(elements[i-1]+str(i) for i in sites),"shared","gap","sphere"),(*groups,cage_ids)):
                writer.writerow([0,label,len(g)," ".join(map(str,sorted(g)))])
        out.rename(target)
    print(target)
    return target
