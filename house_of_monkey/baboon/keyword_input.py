"""ORCA-style Baboon input, translated to the same tables as Baboon.inp in TOML."""

from house_of_monkey.common.input_format import hint, parse, quote

STAGES = ('reactions', 'endpoints', 'neb', 'mechanism')
TABLES = ('reactions', 'endpoints', 'neb', 'mechanism', 'optimization', 'reuse')
# XYZ files written step by step: keyword, option. Without the keyword, Print decides.
FILES = {'PrintOptTRJ': 'print_opt_trj', 'PrintImageTRJ': 'print_image_trj', 'PrintTSTRJ': 'print_ts_trj',
         'PrintForces': 'print_forces'}
MOLECULE = {'A': ('A', str), 'B': ('B', str), 'Nuc': ('nuc', str), 'Elec': ('elec', str), 'Only': ('only', str)}


def camel(key):
    return ''.join(part[:1].upper() + part[1:] for part in key.split('_'))


def fields(defaults):
    """Option names and types come from the program defaults, so they cannot drift apart."""
    blocks = {table: {camel(key): (key, type(value)) for key, value in defaults[table].items()} for table in TABLES}
    blocks['optimization']['Temperature'] = ('temperature', float)       # old name of McTemperature
    blocks.update(molecule=MOLECULE, output={'Directory': ('output', str), 'Print': ('print', str),
                                             **{name: (key, bool) for name, key in FILES.items()}}, pal={'nprocs': ('ncpu', int)})
    return blocks


def new_names(optimization):
    """Temperature was the old name of McTemperature, in TOML and in keyword inputs."""
    if 'temperature' not in optimization:
        return optimization
    if 'mc_temperature' in optimization:
        raise ValueError('McTemperature and Temperature, its old name, are both in %optimization. Keep McTemperature.')
    return {'mc_temperature' if key == 'temperature' else key: value for key, value in optimization.items()}


def parse_keyword(text, defaults):
    header, blocks = parse(text, fields(defaults))
    raw, switches, medium = {}, {}, None
    for word in header:
        tag = word.lower()
        if tag in STAGES and tag not in switches:
            switches[tag] = True
        elif medium is None and tag == 'gas':
            medium = ''
        elif medium is None and tag.startswith('alpb(') and tag.endswith(')'):
            medium = word[5:-1]
        elif tag != 'gfn2-xtb':
            raise ValueError(f'Unknown or repeated calculation keyword: {word}'
                             + hint(word.upper(), [s.upper() for s in STAGES] + ['GFN2-xTB', 'GAS']))
    raw['calculate'] = switches
    if medium is not None:
        raw['solvent'] = medium
    raw.update(blocks.pop('molecule', {}))
    raw.update(blocks.pop('output', {}))
    pal = blocks.pop('pal', {})
    raw.update(blocks)
    if 'optimization' in raw:
        raw['optimization'] = new_names(raw['optimization'])
    if 'ncpu' in pal:                                   # one number for both stages; Ncpu stays readable
        for table in ('endpoints', 'mechanism'):
            other = raw.get(table, {}).get('ncpu', pal['ncpu'])
            if other != pal['ncpu']:
                raise ValueError(f'%pal nprocs {pal["ncpu"]} and %{table} Ncpu {other} differ. '
                                 'Set %pal nprocs only.')
            if table == 'endpoints' or table in raw or table in switches:
                raw.setdefault(table, {})['ncpu'] = pal['ncpu']
    return raw


def render(raw, defaults):
    """Write the keyword form of a TOML input. Only settings present in it are written."""
    blocks = fields(defaults)
    switches = raw.get('calculate', 'reactions')
    if isinstance(switches, dict):
        stages = [s for s in STAGES if switches.get(s)]
    else:
        stages = list(STAGES[:3]) if switches.strip().lower() == 'all' else [s.strip().lower() for s in switches.split(',')]
    medium = raw.get('solvent', '').strip()
    words = [s.upper() for s in stages] + ['GFN2-xTB', f'ALPB({medium})' if medium and medium.lower() != 'gas' else 'GAS']
    lines = ['! ' + ' '.join(words)]

    def block(name, values):
        rows = [f'    {label} {quote(values[key])}' for label, (key, _) in blocks[name].items() if key in values]
        if rows:
            lines.extend(['', '%' + name, *rows, 'end'])

    block('molecule', raw)
    for table in TABLES:
        block(table, new_names(raw.get(table, {})) if table == 'optimization' else raw.get(table, {}))
    block('output', raw)
    return '\n'.join(lines) + '\n'
