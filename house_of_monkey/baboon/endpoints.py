"""Generate NAC conformers and their corresponding relaxed RS-PD endpoint pairs."""

import shutil
from types import SimpleNamespace

from .output_writer import stage_result_summary
from .product_complex import run_products
from .reactant_sites import run_sites
from .reactions import reaction_table
from .solvent import check_medium, save_medium


def run_endpoints(args):
    """Use the same reactant count for NAC retention and product construction."""
    options = vars(args).copy()
    reactant = args.outdir.parent / 'reactant'
    reactant.mkdir(parents=True, exist_ok=True)
    source_table = reaction_table(args.reactions)
    target_table = reactant/'reactions.csv'
    if source_table.resolve() != target_table.resolve():
        shutil.copy2(source_table, target_table)
        source_evidence = source_table.parent / 'review_knowledge.csv'
        if source_evidence.is_file():
            shutil.copy2(source_evidence, reactant / source_evidence.name)
    options['reactions'] = reactant
    source = getattr(args, 'sites', None)
    if source is None:
        site_options = dict(options, outdir=reactant, top=args.reactant_top)
        print('Sampling near-attack reactant conformers', flush=True)
        run_sites(SimpleNamespace(**site_options))
        print('NAC search:', stage_result_summary('sites', reactant/'sites.csv'), flush=True)
    else:
        check_medium(source,args.solvent)
        print('Reusing saved NAC conformers:', source, flush=True)
        for name in ('sites.csv', 'energies.csv', 'pose_sources.csv', 'refinement.csv',
                     'medium.txt', 'all_conf.xyz'):
            path = source/name
            if path.is_file():
                shutil.copy2(path, reactant/name)
        for path in sorted(source.glob('RS_*.xyz')):
            if path.is_file():
                shutil.copy2(path, reactant/path.name)
        save_medium(reactant,args.solvent)
        (reactant/'sites_source.txt').write_text(str(source)+'\n', encoding='utf-8')
    print('Building paired product endpoints from the retained reactants', flush=True)
    run_products(SimpleNamespace(**dict(options, sites=reactant)))
