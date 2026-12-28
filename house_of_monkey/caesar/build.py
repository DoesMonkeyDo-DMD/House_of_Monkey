"""Build Cage encounters from validated monomers or supplied XYZ frames."""
import csv
from pathlib import Path
import json
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from rdkit import Chem

from .input_format import no_solvent, old_baboon
from .io_baboon import xyz, bonds, require


def frame_records(text, name):
    """Read coordinates and the comment from the same XYZ frame."""
    lines = text.splitlines()
    pos = 0
    while pos < len(lines):
        if not lines[pos].strip():
            pos += 1
            continue
        count = int(lines[pos])
        require(count > 0, "Invalid atom count")
        end = pos + count + 2
        elements, coords = xyz("\n".join(lines[pos:end]), name)
        coords = np.array(coords)
        for i in range(len(coords)-1):
            require(np.min(np.linalg.norm(coords[i+1:]-coords[i], axis=1)) >= 0.35,
                    f"Overlapping atoms in {name}")
        yield elements, coords, lines[pos+1]
        pos = end


def frames(path):
    for elements, coords, _ in frame_records(path.read_text(encoding="utf-8-sig"), str(path)):
        yield elements, coords


def groups(n, edges):
    parts = [{i} for i in range(1, n+1)]
    for a, b in edges:
        left = next(p for p in parts if a in p)
        right = next(p for p in parts if b in p)
        if left is not right:
            left.update(right)
            parts.remove(right)
    return sorted(parts, key=min)


def fragment_bonds(elements, coords, parts):
    graph = set()
    for label, part in zip(("A", "B"), parts, strict=True):
        rows = sorted(i-1 for i in part)
        local = bonds(tuple(elements[i] for i in rows), coords[rows])
        require(len(groups(len(rows), local)) == 1, f"Fragment {label} is disconnected")
        graph.update((rows[a-1]+1, rows[b-1]+1) for a,b in local)
    return graph


def indices(spec, n):
    ids = []
    for piece in spec.split(","):
        ends = list(map(int, piece.strip().split("-")))
        require(len(ends) in (1, 2) and 1 <= ends[0] <= ends[-1] <= n, "Invalid fragment range")
        ids.extend(range(ends[0], ends[-1]+1))
    require(len(ids) == len(set(ids)) and ids, "Empty or repeated fragment IDs")
    return set(ids)


def build(config, path, preview=False, *, keyword_input=False, chained=False):
    base = path.parent
    engine = config["complex"]["engine"].upper()
    require(engine in {"USER","BABOON"}, "Choose USER or Baboon")
    mol = config["molecule"]
    parent = (base/config.get("output", {}).get("directory","Cage_runs")).resolve()
    source = {key:(base/mol[key]).resolve() for key in (["AB"] if engine=="USER" else ["A","B"])}
    original = path.read_bytes()
    snapshots = {k:f.read_bytes() for k,f in source.items()}
    candidates = []
    if engine == "USER":
        items = list(frame_records(snapshots["AB"].decode("utf-8-sig"), str(source["AB"])))
        require(items, "Empty complex file")
        elements, first, _ = items[0]
        fragment = config.get("fragment", {})
        mode = fragment.get("mode","auto")
        require(mode in {"manual","auto"}, "Unknown fragment mode")
        if mode == "manual":
            parts = [indices(fragment[k],len(elements)) for k in ("A","B")]
            require(not parts[0]&parts[1] and len(parts[0]|parts[1])==len(elements),"Incomplete partition")
            # Infer connectivity independently inside explicitly assigned fragments.
            # A short intermolecular contact can otherwise look like a covalent bond.
            graph = fragment_bonds(elements, first, parts)
        else:
            graph = bonds(elements, first)
            parts = groups(len(elements), graph)
        require(len(parts)==2,"Specify two fragments using [fragment] mode = manual")
        canonical = parts[0] == set(range(1, len(parts[0])+1))
        if not canonical:
            print("WARNING: A does not come first in the file. The atom order is kept and the XYZ comment is not copied.\n"
                  "         For a solvent calculation, write all atoms of A first, then all atoms of B.")
        for i,(el,points,comment) in enumerate(items,1):
            require(el==elements, f"Frame {i}: changed atom order")
            current = fragment_bonds(el, points, parts) if mode == "manual" else bonds(el, points)
            require(current==graph, f"Frame {i}: changed connectivity")
            # Direct water input interprets A/B as contiguous, A-first fragments.
            candidates.append((i,points,None,comment if canonical else ""))
    else:
        opt = config.get("baboon",{})
        if "solvent" in opt:
            raise no_solvent()
        if {"path","version"} & set(opt):
            raise old_baboon("path or version in [baboon]")
        from house_of_monkey.baboon.encounter_search import Scorer, run_stage1
        from house_of_monkey.baboon.molecules import load, qeq_charges, validate, neighbours, descriptors, site_scores
        from house_of_monkey.baboon.path_geometry import stereo_preserved
        mono=[]
        for key in ("A","B"):
            records=list(frames(source[key]))
            require(len(records)==1,"Expected one frame per monomer")
            molecule,_,_=load(source[key])
            mono.append((molecule,*records[0]))
        (ma,a,x),(mb,b,y)=mono
        elements=a+b
        parts=[set(range(1,len(a)+1)),set(range(len(a)+1,len(elements)+1))]
        count=opt.get("conformers",5)
        starts=opt.get("starts",max(8,count*2))
        workers=opt.get("ncpu",1)
        require(all(type(v)==int and v>0 for v in (count,starts,workers)),"Counts must be positive integers")
        require(type(opt.get("seed",1)) is int and opt.get("seed",1)>=0,"Invalid seed")
        selected=opt.get("select_conformer",1)
        require(type(selected) is int and 1<=selected<=count,"SelectConformer must be within Conformers")
        contact=opt.get("contact", "")
        qa,qb=qeq_charges(a,x),qeq_charges(b,y)
        if contact:
            match=re.fullmatch(r"B:(\d+) -> A:(\d+)",contact)
            require(match is not None and 1<=int(match[1])<=len(b) and 1<=int(match[2])<=len(a),
                    "Invalid Baboon Contact; define one-based B:i A:j")
        elif chained:
            # Reuse Baboon's inexpensive site descriptors and retain a mapped B-to-A pair.
            na,nb=neighbours(a,x),neighbours(b,y)
            _,ea=site_scores(a,na,qa,descriptors(a,x,na,qa,None),1.0)
            nb_scores,_=site_scores(b,nb,qb,descriptors(b,y,nb,qb,None),1.0)
            require(ea.max()>0 and nb_scores.max()>0,"No B-to-A site identified; set Contact in %baboon")
            contact=f"B:{int(np.argmax(nb_scores))+1} -> A:{int(np.argmax(ea))+1}"
            print("Baboon heuristic contact:",contact,flush=True)
        if preview:
            print(f"Validated A ({len(a)} atoms) and B ({len(b)} atoms), {starts} Baboon starts")
            return
        scorer=Scorer(list(a),x,qa,list(b),y,qb,None,None,20.,0.,0.35,0.)
        graph=Chem.CombineMols(ma,mb)
        for rank,(energy,pa,pb,_) in enumerate(run_stage1(scorer,starts,workers,opt.get("seed",1),None),1):
            points=np.vstack((pa,pb))
            if validate(graph,points) and stereo_preserved(graph,(),[np.vstack((x,y)),points]):
                candidates.append((rank,points,float(energy),contact))
            if len(candidates)==count:
                break
        require(candidates,"Baboon found no valid encounter complexes")
        if chained:
            require(selected<=len(candidates),"Selected conformer was not generated")
    if preview:
        print(f"Validated {len(candidates)} supplied frames")
        return
    parent.mkdir(parents=True,exist_ok=True)
    target=parent/("complex_"+uuid4().hex[:16])
    with TemporaryDirectory(dir=parent) as tmp:
        out=Path(tmp)
        work=out/"complex"
        work.mkdir()
        (out/"input").mkdir()
        if path.read_bytes()!=original or any(f.read_bytes()!=snapshots[k] for k,f in source.items()):
            raise ValueError("Input changed during build")
        (out/"input"/"original.inp").write_bytes(original)
        replay = ["[complex]", f'engine = "{engine}"', "[molecule]"]
        for key, raw in snapshots.items():
            (out/"input"/(key+".xyz")).write_bytes(raw)
            replay.append(f'{key} = "input/{key}.xyz"')
        if engine == "BABOON":
            replay.extend(["[baboon]", f"starts = {starts}", f"conformers = {count}", f"ncpu = {workers}",
                           f"seed = {opt.get('seed',1)}"])
            if "select_conformer" in opt or chained:
                replay.append(f"select_conformer = {selected}")
            if contact:
                replay.append("contact = "+json.dumps(contact))
        else:
            replay.extend(["[fragment]", f'mode = "{mode}"'])
            if mode == "manual":
                replay.extend(k+" = "+json.dumps(fragment[k]) for k in ("A","B"))
        effective="\n".join(replay)+"\n"
        if keyword_input:
            from .input_format import load_settings, render_input
            effective=render_input(load_settings(effective))
        (out/"Cage.inp").write_text(effective,encoding="utf8")
        def table(name, header, rows):
            with (work/name).open("w",newline="",encoding="utf8") as f:
                writer=csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)
        mapping=[(i,el,"A" if i in parts[0] else "B") for i,el in enumerate(elements,1)]
        table("atom_mapping.csv",["source_row","element","fragment","cage_row"],
              [(*row,row[0]) for row in mapping])
        energies=[]
        summary=[]
        seen=[]
        with (work/"all_conf.xyz").open("w",encoding="utf8") as combined:
            for frame,points,energy,comment in candidates:
                centered=points-points.mean(axis=0)
                duplicate=""
                for oldname,old in seen:
                    u,_,v=np.linalg.svd(centered.T@old)
                    rot=u@np.diag([1,1,np.linalg.det(u@v)])@v
                    if np.sqrt(np.mean(np.sum((centered@rot-old)**2,axis=1)))<1e-5:
                        duplicate=oldname
                        break
                name=f"AB_{len(summary)+1:03d}"
                seen.append((name,centered))
                header = f"{name} {engine} angstrom"
                if comment:
                    header += " | " + comment
                block=f"{len(elements)}\n{header}\n"+"".join(
                    f"{el} {x:.12f} {y:.12f} {z:.12f}\n" for el,(x,y,z) in zip(elements,points))
                (work/(name+".xyz")).write_text(block,encoding="utf8")
                combined.write(block)
                summary.append((name,engine,frame,duplicate))
                energies.append((name,"Baboon encounter score" if energy is not None else "",energy))
        table("summary.csv",["structure","engine","source_frame_or_rank","duplicate_of"],summary)
        table("energies.csv",["structure","method","energy_kJ_mol"],energies)
        (out/"Cage.log").write_text(f"{engine}: {len(summary)} validated complex frames\n",encoding="utf8")
        out.rename(target)
    print(target)
    return target
