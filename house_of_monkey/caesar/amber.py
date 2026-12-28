"""WSL AmberTools adapter for mapped solutes and explicit solvent."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4


def neutralize(path):
    """Preserve raw BCC output and distribute a small residual symmetrically."""
    raw = path.read_text()
    path.with_suffix(".raw.mol2").write_text(raw)
    header,atoms = raw.split("@<TRIPOS>ATOM")
    block,tail = atoms.split("@<TRIPOS>BOND")
    lines = block.strip().splitlines()
    q = [float(line.split()[-1]) for line in lines]
    residual = sum(q)
    limit = .001001
    sqm = path.parent/"sqm.out"
    if sqm.exists():
        lines_sqm = sqm.read_text().splitlines()
        idx = next(i for i,l in enumerate(lines_sqm) if "Mulliken Charge" in l and "Atom" in l)
        printed = [float(l.split()[-1]) for l in lines_sqm[idx+1:idx+1+len(q)]]
        total = lines_sqm[idx+1+len(q)]
        if ("Total Mulliken Charge" not in total or float(total.split()[-1])!=0
                or not any("geometry converged" in l for l in lines_sqm)
                or abs(sum(printed)-residual)>len(q)*0.000001):
            raise ValueError("BCC residual inconsistent with neutral converged SQM output")
        limit = len(q)*0.000501
    if not abs(residual) <= limit:
        raise ValueError(f"Unexpected BCC charge residual in {path.name}: {residual:.8f} e")
    change = -residual/len(q)
    edited = [line.rsplit(None,1)[0]+f" {v+change:.10f}" for line,v in zip(lines,q)]
    path.write_text(header+"@<TRIPOS>ATOM\n"+"\n".join(edited)+"\n@<TRIPOS>BOND"+tail)
    return dict(raw_sum_e=residual,per_atom_adjustment_e=change)


HANDOFF = ("system.prmtop", "system.inpcrd", "leap.in", "leap.txt", "parameters.json")


def publish(folder, out):
    """Validate all files before publishing the completion marker last."""
    for name in HANDOFF:
        if not (folder/name).is_file() or not (folder/name).stat().st_size:
            raise ValueError(f"Missing or empty Amber output: {name}")
    # Extra records of the estimated parameters (parmchk2); a run without them is still valid.
    for extra in sorted(folder.glob("*.frcmod")):
        shutil.copyfile(extra,out/extra.name)
    for name in HANDOFF:
        shutil.copyfile(folder/name,out/name)


def parameterize(run):
    meta = json.loads((run/"manifest.json").read_text())
    raw = (run/"packed.xyz").read_bytes()
    rows = [line.split() for line in raw.decode().splitlines()[2:]]
    elements = "".join(row[0] for row in rows)
    organic = meta.get("solvent")
    chem = meta.get("chemistry")
    n = len(meta["solute_ids"])
    split = chem["split"] if chem else 11
    names = ("LGA","LGB") if chem else ("MVK","MSH")
    if organic:
        solvent_symbols = organic["elements"]
        solvent_count = len(meta["solvent_id_to_first_row"])
        if (meta.get("packing_version")!=3 or [r[0] for r in rows[n:]]!=solvent_symbols*solvent_count
                or len(organic["types"])!=len(solvent_symbols)):
            raise ValueError("Invalid mapped organic solvent inventory")
        model = organic["name"]
    else:
        solvent_symbols = list("OHH")
        solvent_count = len(meta["water_id_to_oxygen_row"])
        if meta.get("packing_version")!=2 or [r[0] for r in rows[n:]]!=solvent_symbols*solvent_count:
            raise ValueError("Expected corrected packing and OHH waters")
        model = {"TIP3P":"tip3p","SPCE":"spce"}[meta["water_model"]]
    side = meta["box_vectors_A"][0][0]
    edges = {tuple(sorted(e)) for e in meta["solute_edges"]}
    if chem:
        orders = {(i,j):v for i,j,v in chem["orders"]}
        if set(orders)!=edges or len(chem["types"])!=n:
            raise ValueError("Invalid mapped solute")
    else:
        if elements[:n]!="CCCOCHHHHHHCSHHHH" or edges != {
            (1,2),(2,3),(3,4),(3,5),(1,6),(1,7),(2,8),(5,9),(5,10),
            (5,11),(12,13),(12,14),(12,15),(12,16),(13,17)}:
            raise ValueError("Unexpected pilot connectivity")
        orders = {e:2 if e in ((1,2),(3,4)) else 1 for e in edges}
    out = run/("amber_"+uuid4().hex[:10])
    out.mkdir()
    print(out,flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        def execute(*cmd):
            logfile = "leap.txt" if cmd[0]=="tleap" else "commands.log"
            with (folder/logfile).open("a") as log:
                print(*cmd,file=log,flush=True)
                subprocess.run(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
        try:
            corrections = {}
            leap = ["source leaprc.gaff"]
            if not organic:
                leap.append(f"source leaprc.water.{model}")

            def parameterize_molecule(name, mol_rows, types, pairs, atom_names):
                lines = ["@<TRIPOS>MOLECULE",name,f"{len(mol_rows)} {len(pairs)} 1 0 0",
                         "SMALL","NO_CHARGES","","@<TRIPOS>ATOM"]
                for k,((el,x,y,z),typ,atom_name) in enumerate(zip(mol_rows,types,atom_names,strict=True),1):
                    lines.append(f"{k} {atom_name} {float(x):.6f} {float(y):.6f} {float(z):.6f} {typ} 1 {name} 0.0")
                lines.append("@<TRIPOS>BOND")
                lines.extend(f"{k} {i} {j} {order}" for k,(i,j,order) in enumerate(pairs,1))
                lines += ["@<TRIPOS>SUBSTRUCTURE", f"1 {name} 1 TEMP 0 **** **** 0 ROOT"]
                (folder/f"{name}.input.mol2").write_text("\n".join(lines)+"\n")
                (folder/"sqm.out").unlink(missing_ok=True)
                execute("antechamber","-i",name+".input.mol2","-fi","mol2","-o",name+".mol2",
                        "-fo","mol2","-at","gaff","-c","bcc","-nc","0","-m","1","-rn",name,"-an","n")
                corrections[name] = neutralize(folder/f"{name}.mol2")
                execute("parmchk2","-i",name+".mol2","-f","mol2","-o",name+".frcmod")
                if "ATTN" in (folder/f"{name}.frcmod").read_text():
                    raise ValueError("Unresolved force-field parameter")
                leap.extend([f"loadamberparams {name}.frcmod",f"{name} = loadmol2 {name}.mol2"])

            for name,start,end in ((names[0],0,split),(names[1],split,n)):
                pairs = [(i-start,j-start,orders[i,j]) for i,j in sorted(edges) if start<i<=end]
                types = chem["types"][start:end] if chem else [
                    {1:"C.2",2:"C.2",3:"C.2",4:"O.2",5:"C.3",12:"C.3",13:"S.3"}.get(k+1,"H")
                    for k in range(start,end)]
                parameterize_molecule(name,rows[start:end],types,pairs,
                                      [rows[k][0]+str(k+1) for k in range(start,end)])
            if organic:
                residue = "SLV"
                atom_names = [el+str(i+1) for i,el in enumerate(solvent_symbols)]
                template = [[el,*xyz] for el,xyz in zip(solvent_symbols,organic["template_xyz_A"],strict=True)]
                parameterize_molecule(residue,template,organic["types"],organic["orders"],atom_names)
                atoms_block=(folder/"SLV.mol2").read_text().split("@<TRIPOS>ATOM")[1].split("@<TRIPOS>BOND")[0].strip().splitlines()
                if [line.split()[1] for line in atoms_block]!=atom_names:
                    raise ValueError("Antechamber changed solvent atom order or names")
                solvent_info = dict(solvent=model,solvent_charges_e=[float(line.split()[-1]) for line in atoms_block],
                                    solvent_forcefield="GAFF",solvent_charge_model="AM1-BCC")
            else:
                residue = "WAT"
                atom_names = ["O","H1","H2"]
                solvent_info = dict(water=model)
            width=len(atom_names)
            with (folder/"solvent.pdb").open("w") as f:
                for i,(el,x,y,z) in enumerate(rows[n:]):
                    atom = atom_names[i%width]
                    print(f"ATOM  {i%99999+1:5} {atom:^4} {residue} W{i//width%9999+1:4}    {float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00  0.00          {el:>2}",file=f)
                    if i%width==width-1:
                        print("TER",file=f)
                print("END",file=f)
            leap += ["solvent = loadpdb solvent.pdb","sys = combine { %s %s solvent }"%names,
                     "set sys box { %f %f %f }"%(side,side,side),
                     "check sys","saveamberparm sys system.prmtop system.inpcrd","quit"]
            (folder/"leap.in").write_text("\n".join(leap)+"\n")
            execute("tleap","-f","leap.in")
            if not (folder/"system.prmtop").stat().st_size:
                raise ValueError("Empty topology")
            (folder/"parameters.json").write_text(json.dumps(dict(
                packed_sha256=hashlib.sha256(raw).hexdigest(),
                amber_sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
                              for name in ("system.prmtop","system.inpcrd")},
                forcefield="GAFF",charges="AM1-BCC",
                charge_corrections=corrections,formal_charges=[0,0],double_bonds=[e for e,v in orders.items() if v==2],
                **solvent_info),indent=2))
            publish(folder,out)
        except Exception:
            for name in ("commands.log","leap.in","leap.txt","sqm.out","sqm.in","LGA.raw.mol2","LGB.raw.mol2","SLV.raw.mol2","SLV.input.mol2","SLV.frcmod"):
                if (folder/name).is_file():
                    shutil.copyfile(folder/name,out/name)
            raise


if __name__=="__main__":
    os.environ["OMP_NUM_THREADS"]="1"
    parameterize(Path(sys.argv[1]))
