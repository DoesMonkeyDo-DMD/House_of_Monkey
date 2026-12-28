"""Baboon, part of House of Monkey. Reactant-first reaction pathway discovery."""

import argparse
import contextlib
import csv
import difflib
import json
import math
import re
import shutil
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

if not __package__:      # started by file name: import the package, not the files beside this one
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from house_of_monkey.baboon.ci_neb import run_kinetics
from house_of_monkey.baboon.molecules import DEFAULT_MAX_FRAGMENT_GAP, load, read_xyz
from house_of_monkey.baboon.neb_conditions import NEB_DEFAULTS, validate_conditions
from house_of_monkey.baboon.path_network import run_mechanism
from house_of_monkey.baboon.helper import check_input
from house_of_monkey.baboon.output_writer import stage_result_summary, write_run_ensemble
from house_of_monkey.baboon.product_complex import FIELDS as PRODUCT_FIELDS
from house_of_monkey.baboon.endpoints import run_endpoints
from house_of_monkey.baboon.keyword_input import FILES, new_names
from house_of_monkey.baboon.reactions import reaction_table, run_reactions
from house_of_monkey.baboon.results_layout import monomer_file, publish_pairs
from house_of_monkey.baboon.review_knowledge import print_knowledge
from house_of_monkey.baboon.solvent import check_medium, solvent_name
from house_of_monkey.common.messages import Problem
from house_of_monkey.common.report import Report, Tee, level_name, problem_lines

STAGES = {
    'reactions': (run_reactions, (), 'reactions.csv'),
    'endpoints': (run_endpoints, ('reactions',), 'summary.csv'),
    'neb': (run_kinetics, ('endpoints',), 'ranking.csv'),
    'mechanism': (run_mechanism, ('endpoints',), 'steps.csv'),
}

DEFAULTS = dict(
    calculate='reactions', A='', B='', output='Baboon_runs', print='medium', only='all', nuc='', elec='', solvent='',
    reactions=dict(mode='plausible',top=100),
    endpoints=dict(starts=40,ncpu=1,seed=1,duplicate_rmsd=0.15,fukui=True,
                   reactant_top=3,hydrogen_variants=2,require_relaxed_nac=True,
                   anchor_force=2.0,anchor_radius=0.2,max_fragment_gap=DEFAULT_MAX_FRAGMENT_GAP),
    neb=NEB_DEFAULTS,
    # run: suggest = survey only, accepted = CI-NEB on accepted paths, all = CI-NEB on every step
    mechanism=dict(run='accepted',poses=2,tries=3,ncpu=1,shuttle_distance=3.5,max_bond_changes=3,
                   byproduct_search=True,confirm=True,time_limit=0.,
                   helper_molecule='',helper_count=1,helper_concentration=0.,helper_guesses=12),
    optimization=dict(initial_hessian=False,monte_carlo=False,
                      hessian_model='GFN2-xTB',shortlist=2,mc_steps=8,modes=6,seed=42,
                      mc_temperature=300.,step_angstrom=0.6,refresh_rmsd=0.4,duplicate_rmsd=0.15),
    reuse=dict(reactions='',sites='',endpoints=''),
)


def settings(data, defaults=DEFAULTS, prefix=''):
    if not isinstance(data, dict):
        raise ValueError('Expected a table for ' + prefix)
    if prefix == 'optimization.':
        data = new_names(data)
    for key in data.keys() - defaults.keys():
        close = difflib.get_close_matches(key, list(defaults), n=1)
        line = f'[{prefix[:-1]}]\n' if prefix else ''
        raise Problem('Unknown input setting ' + prefix + key, 'A spelling mistake, or a setting of another table.',
                      ([f'Write {close[0]} instead of {key}.'] if close else [])
                      + [f"Settings here: {', '.join(defaults)}"],
                      line + f'{close[0]} = {json.dumps(data[key])}' if close else '')
    out = {}
    for key, default in defaults.items():
        value = data.get(key, default)
        name = prefix + key
        if isinstance(default, dict):
            value = settings(value, default, name + '.')
        elif type(default) is float and type(value) in (int, float):
            if not math.isfinite(value) or value < 0:
                raise ValueError('Invalid number for ' + name)
        elif type(value) != type(default):
            raise ValueError('Expected ' + type(default).__name__ + ' for ' + name)
        elif type(value) is int:
            minimum = 5 if name in ('neb.images','neb.max_images') else 1
            if value < minimum:
                raise ValueError(f'{name} must be at least {minimum}')
        elif isinstance(value, str):
            value = value.strip()
        out[key] = value
    return out



def load_input(path):
    """Read TOML, or the ORCA-style form whose first line starts with !"""
    text = path.read_text(encoding='utf-8-sig')
    lines = (line.strip() for line in text.splitlines())
    if next((line for line in lines if line and not line.startswith('#')), '').startswith('!'):
        from house_of_monkey.baboon.keyword_input import parse_keyword
        return parse_keyword(text, DEFAULTS)
    return tomllib.loads(text)


def read_plan(input_file):
    source = Path(input_file).resolve()
    raw = load_input(source)
    switches = raw.get('calculate')
    strict = isinstance(switches,dict)
    if strict:
        unknown = switches.keys()-STAGES.keys()
        if unknown:
            raise ValueError('Unknown calculation switch: '+', '.join(sorted(unknown)))
        if any(type(value) is not bool for value in switches.values()):
            raise ValueError('Calculation switches must be true or false')
        enabled = [stage for stage in STAGES if switches.get(stage,False)]
        if not enabled:
            raise ValueError('Enable at least one calculation stage')
        raw['calculate'] = ','.join(enabled)
    files = {key: raw.pop(key) for key in FILES.values() if key in raw}
    if any(type(value) is not bool for value in files.values()):
        raise ValueError(', '.join(FILES)+' must be true or false')
    cfg = settings(raw)
    cfg['files'] = files
    cfg['print'] = level_name(cfg['print'])
    request = {s.strip() for s in cfg['calculate'].lower().split(',')}
    if request == {'all'}:
        request = {'reactions','endpoints','neb'}
    if request-set(STAGES):
        raise ValueError('Select '+', '.join(STAGES))
    only = None if cfg['only'].lower()=='all' else [s.strip().lower().replace('pd_','rxn_') for s in cfg['only'].split(',')]
    if only and any(not re.fullmatch(r'rxn_[0-9]{2,}',s) for s in only):
        raise ValueError('only must be "all" or reaction IDs such as "rxn_01,rxn_03"')
    if cfg['reactions']['mode'] not in ('standard','plausible','conjugation'):
        raise ValueError('reactions.mode must be standard, plausible or conjugation')
    if cfg['endpoints']['duplicate_rmsd']<=0:
        raise ValueError('endpoints.duplicate_rmsd must be positive')
    if cfg['endpoints']['max_fragment_gap']<=0:
        raise ValueError('endpoints.max_fragment_gap must be positive')
    validate_conditions(cfg['neb'])
    if cfg['mechanism']['run'] not in ('suggest','accepted','all'):
        raise ValueError('mechanism.run must be suggest, accepted or all')
    opt = cfg['optimization']
    if opt['hessian_model'] not in ('GFN1-xTB','GFN2-xTB'):
        raise ValueError('optimization.hessian_model must be GFN1-xTB or GFN2-xTB')
    for key in ('mc_temperature','step_angstrom','refresh_rmsd','duplicate_rmsd'):
        if opt[key]<=0:
            raise ValueError('optimization.'+key+' must be positive')
    solvent = solvent_name(cfg['solvent'])
    def local(name):
        return (source.parent/Path(name).expanduser()).resolve()
    check_input(cfg['mechanism'], raw.get('mechanism', {}))
    if cfg['mechanism']['helper_molecule']:
        cfg['mechanism']['helper_molecule'] = str(local(cfg['mechanism']['helper_molecule']))
        if not Path(cfg['mechanism']['helper_molecule']).is_file():
            raise ValueError('HelperMolecule file not found: '+cfg['mechanism']['helper_molecule'])
    todo,folders = set(),{}

    def require(stage):
        if stage in todo or stage in folders:
            return
        old = cfg['reuse'].get(stage)
        if old:
            if stage in request:
                raise ValueError(f'{stage} is both requested and reused')
            folders[stage] = local(old)
            file = reaction_table(folders[stage]) if stage == 'reactions' else folders[stage]/STAGES[stage][2]
            if not file.is_file():
                raise ValueError(f'Missing prior output {file}')
            return
        if strict and stage not in request:
            folder = 'reactant' if stage == 'reactions' else stage
            raise Problem(f'Enable {stage} = true in [calculate] or set reuse.{stage}',
                          f'A requested stage needs the result of {stage}, which is neither run nor reused.',
                          [f'Add {stage.upper()} to the ! line.', 'Or reuse the result of an earlier run.'],
                          f'%reuse\n    {stage.title()} "<old run>/details/{folder}"\nend')
        todo.add(stage)
        for dep in STAGES[stage][1]:
            require(dep)

    for stage in STAGES:
        if stage in request:
            require(stage)
    plan = [stage for stage in STAGES if stage in todo]
    if 'endpoints' in todo and cfg['reuse']['sites']:
        folders['sites'] = local(cfg['reuse']['sites'])
        if not (folders['sites']/'sites.csv').is_file():
            raise ValueError('Missing prior output '+str(folders['sites']/'sites.csv'))
        check_medium(folders['sites'],solvent)
    paths = {k:local(cfg[k]) for k in ('A','B')}
    for k,path in paths.items():
        if not path.is_file():
            raise Problem(f'Check {k} file: {path}', 'There is no such file. A relative name is read from the '
                          'folder of the input file.', [f'Check the name of {k} and the folder of the file.'],
                          '%molecule\n    A "A.xyz"\n    B "B.xyz"\nend')
        elements,_ = read_xyz(path)
        for site in ('nuc','elec'):
            label = cfg[site].upper()
            if label and (not re.fullmatch('[AB]:[1-9][0-9]*',label) or
                          (label[0]==k and int(label[2:])>len(elements))):
                raise ValueError('Invalid '+site+' label '+label)
    if cfg['nuc'] and cfg['elec'] and cfg['nuc'][0].upper()==cfg['elec'][0].upper():
        raise ValueError('Attack sites must be on different monomers')
    for stage,folder in folders.items():
        for key,path in paths.items():
            original = monomer_file(folder,key)
            # Older Ver3 NAC folders may be nested inside endpoints.
            if not original.is_file() and stage == 'sites' and folder.parent.name == 'endpoints':
                original = folder.parent.parent/(key+'.xyz')
            if original.is_file():
                e0,x0 = read_xyz(original)
                e1,x1 = read_xyz(path)
                if e0!=e1 or not np.allclose(x0,x1,rtol=0,atol=1e-7):
                    raise ValueError(f'Reused {stage} has a different input {key}')
    if 'endpoints' in folders:
        folder = folders['endpoints']
        with (folder/'summary.csv').open() as f:
            if not set(PRODUCT_FIELDS) <= set(csv.DictReader(f).fieldnames or ()):
                raise ValueError('reuse.endpoints requires a Ver3 reactant-derived pair summary')
        if not (folder/'medium.txt').is_file():
            raise ValueError('Reused product endpoints have no solvent marker')
        check_medium(folder,solvent)
    for stage in ('endpoints','reactions'):
        if only and stage in folders:
            table = folders[stage]/'summary.csv' if stage == 'endpoints' else reaction_table(folders[stage])
            # Runs made before the rs/int/pd names call their reactions PD_01, PD_02 ...
            if re.search(r'^PD_[0-9]',table.read_text(),re.M):
                only = [s.replace('rxn_','PD_') for s in only]
            break
    if not cfg['output']:
        raise ValueError('Specify an output folder')
    return source,cfg,solvent,only,plan,folders,paths


def show_plan(report, cfg, solvent, plan, folders, refine):
    """RUN| lines: everything that was chosen for this run."""
    report.section('BABOON')
    line = lambda label, value, unit='': report.value('RUN', label, value, unit)
    line('Date', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    line('Medium', 'ALPB '+solvent if solvent else 'gas')
    line('Stages', ' -> '.join(plan))
    line('Print level', cfg['print'])
    for name, key in FILES.items():
        line(name, str(report.saves(key, 'high' if key == 'print_forces' else 'medium')).lower())
    if 'endpoints' in plan:
        line('NAC poses per site and channel', cfg['endpoints']['reactant_top'])
        line('H mappings per reactant', cfg['endpoints']['hydrogen_variants'])
        if refine:
            line('Endpoint refinement, Hessian seed', cfg['optimization']['initial_hessian'])
            line('Endpoint refinement, low-mode search', cfg['optimization']['monte_carlo'])
    if ('endpoints' in plan or 'neb' in plan) and hessian_note(cfg['optimization']):
        report.warning(hessian_note(cfg['optimization']))
    if 'mechanism' in plan:
        line('Path network, steps to calculate', cfg['mechanism']['run'])
        line('Path network, poses per site', cfg['mechanism']['poses'])
        line('Path network, jobs at a time', cfg['mechanism']['ncpu'])
        line('Path network, time limit', cfg['mechanism']['time_limit'] or 'none', 'min')
    if 'endpoints' in plan or 'neb' in plan:
        line('Maximum gap between fragments', cfg['endpoints']['max_fragment_gap'], 'A')
    if 'neb' in plan or 'mechanism' in plan:
        line('CI-NEB profile', cfg['neb']['profile'])
        line('CI-NEB images', cfg['neb']['images'])
        line('CI-NEB maximum steps', cfg['neb']['maxiter'])
        if cfg['neb']['profile'] == 'orca' and cfg['neb']['max_images'] > cfg['neb']['images']:
            line('CI-NEB adaptive image limit', cfg['neb']['max_images'])
    if 'neb' in plan:
        line('CI-NEB endpoints', 'optimized again' if cfg['neb']['optimize_endpoints'] else 'saved optimized pairs')
    for stage, folder in folders.items():
        report.text('RUN', f'Reuse {stage}: {folder}')


def workflow(input_file, preview=False):
    started = time.time()
    source,cfg,solvent,only,plan,folders,paths = read_plan(input_file)
    opt = cfg['optimization']
    refine = 'endpoints' in plan and (opt['initial_hessian'] or opt['monte_carlo'])
    if preview:
        report = Report(level=cfg['print'])
        report.files = cfg['files']
        show_plan(report, cfg, solvent, plan, folders, refine)
        return
    root = (source.parent/Path(cfg['output']).expanduser()).resolve()/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    details = root/'details'
    details.mkdir(parents=True)
    (root/'input').mkdir()
    shutil.copyfile(source,root/'input'/'Baboon.inp')
    for name,path in paths.items():
        shutil.copyfile(path,root/'input'/(name+'.xyz'))
    # Every stage consumes the same archived monomer coordinates.
    paths = {name: root/'input'/(name+'.xyz') for name in paths}
    for stage in plan:
        folders[stage] = root/'report' if stage == 'mechanism' else details/('reactant' if stage == 'reactions' else stage)
    report, times = Report(level=cfg['print']), []
    report.files = cfg['files']
    with (root/'baboon.out').open('a',encoding='utf-8',newline='\n') as stream, \
            contextlib.redirect_stdout(Tee(sys.stdout,stream)):
        show_plan(report,cfg,solvent,plan,{k:v for k,v in folders.items() if k not in plan},refine)
        report.text('RUN',f'Results: {root}')
        try:
            run_stages(root,details,cfg,solvent,only,plan,folders,paths,refine,started,report,times)
        except (Exception,SystemExit) as error:
            show_times(report,times,started)
            report.problem(error) if isinstance(error,Exception) else report.text('ERROR',error)
            report.banner('PROGRAM STOPPED WITH ERROR')
            raise
        show_times(report,times,started)
        report.text('RUN',f'Results: {root}')
        report.banner('PROGRAM ENDED NORMALLY')


def hessian_note(opt):
    """One job uses one method. A different one for the seed Hessian only when the input names it, and it is said."""
    if opt['hessian_model'] == 'GFN2-xTB' or not (opt['initial_hessian'] or opt['monte_carlo']):
        return ''
    return (f'HessianModel {opt["hessian_model"]}: the seed Hessian uses another method than the job (GFN2-xTB). '
            'Energies, gradients and results stay GFN2-xTB.')


def show_times(report, times, started):
    report.section('TIMING')
    for stage, seconds in [*times,('total',time.time()-started)]:
        report.value('TIMING',stage,f'{seconds:.1f}','s')


def run_stages(root, details, cfg, solvent, only, plan, folders, paths, refine, started, report, times):
    states, opt = None, cfg['optimization']
    with (details/'run.csv').open('w',newline='',encoding='utf-8') as f:
        log = csv.writer(f)
        log.writerow(['stage','status','results'])
        for stage,folder in folders.items():
            if stage not in plan:
                log.writerow([stage,'reused',folder])
        for stage in plan:
            fn,prerequisites,table = STAGES[stage]
            opts = dict(paths,outdir=folders[stage],solvent=solvent,report=report)
            begun = time.time()
            for dep in prerequisites:
                opts[dep] = folders[dep]
            if stage in ('endpoints','neb','mechanism'):
                opts['only'] = only
            if stage == 'endpoints' and 'sites' in folders:
                opts['sites'] = folders['sites']
            if stage == 'neb':
                opts['max_fragment_gap'] = cfg['endpoints']['max_fragment_gap']
            if stage == 'mechanism':
                # The steps use the same CI-NEB and structure-building settings.
                opts.update(cfg['neb'],started=started)
                opts.update({k:cfg['endpoints'][k] for k in ('anchor_force','anchor_radius','max_fragment_gap')})
            if stage == 'reactions':
                opts.update(nuc=cfg['nuc'] or None,elec=cfg['elec'] or None)
            opts.update(cfg[stage])
            if (stage == 'endpoints' and refine) or (stage == 'neb' and cfg['neb']['optimize_endpoints']):
                opts['optimization'] = SimpleNamespace(**opt)
            try:
                report.section(f'STAGE {stage.upper()}')
                result = fn(SimpleNamespace(**opts))
                if stage == 'mechanism':
                    states = result
                result = folders[stage]/table
                state = stage_result_summary(stage,result)
                log.writerow([stage,state,result])
                report.text('RESULT',f'{stage}: {state}')
                report.text('RESULT',result)
                f.flush()
            except (Exception,SystemExit) as exc:
                log.writerow([stage,'failed',str(exc)])
                raise
            finally:
                times.append((stage,time.time()-begun))
    write_run_ensemble(details,folders)
    if 'endpoints' in folders and (states is None or 'neb' in plan):
        a,ea,_ = load(paths['A'])
        b,eb,_ = load(paths['B'])
        publish_pairs(root,folders['endpoints'],Chem.CombineMols(a,b),ea+eb,solvent,only,states,report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='?', default='Baboon.inp')
    parser.add_argument(
        '--plan', action='store_true', help='validate settings and show stages without running'
    )
    parser.add_argument('--knowledge', action='store_true', help='display review-derived reaction knowledge and calculation scope')
    parser.add_argument('--convert', action='store_true', help='print a TOML input in the ORCA-style form')
    cli = parser.parse_args(argv)
    try:
        if cli.knowledge:
            print_knowledge()
        elif cli.convert:
            from house_of_monkey.baboon.keyword_input import render
            print(render(load_input(Path(cli.input)), DEFAULTS), end='')
        else:
            workflow(cli.input, cli.plan)
    except (ValueError, RuntimeError, OSError, IndexError, KeyError) as e:
        parser.exit(1, '\n'.join(problem_lines(e)) + '\n')


if __name__ == '__main__':
    main()
