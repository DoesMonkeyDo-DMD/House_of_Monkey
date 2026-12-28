"""Validate solvent selection, configure ALPB and track the medium used by saved paths."""

import difflib
import re

from tblite.interface import Calculator
import numpy as np

from house_of_monkey.common.messages import Problem

# Names of ALPB models, only to suggest the nearest one to a misspelt name.
ALPB_NAMES = ('acetone', 'acetonitrile', 'aniline', 'benzaldehyde', 'benzene', 'ch2cl2', 'chcl3', 'cs2', 'dioxane',
              'dmf', 'dmso', 'ether', 'ethylacetate', 'furane', 'hexadecane', 'hexane', 'methanol', 'nitromethane',
              'octanol', 'phenol', 'toluene', 'thf', 'water', 'ethanol')


def xtb_calculator(model, z, pos, solvent, **kwargs):
    calc = Calculator(model, z, pos, **kwargs)
    if solvent:
        calc.add('alpb-solvation', solvent)
    return calc


def solvent_name(value):
    name = value.strip().lower()
    if name == 'gas':
        return ''
    if name:
        if not re.fullmatch(r'[a-z0-9][a-z0-9,._ -]*', name) or not re.search('[a-z]', name):
            raise ValueError('Use a named ALPB solvent or an empty string')
        # Check the installed solvent database without running a single point.
        try:
            xtb_calculator('GFN2-xTB', np.array([2]), np.zeros((1, 3)), name)
        except (RuntimeError, ValueError) as exc:
            close = difflib.get_close_matches(name, ALPB_NAMES, n=1)
            raise Problem(f'Unsupported ALPB solvent {name!r}: {exc}', 'This name has no ALPB model.',
                          ([f'Did you mean {close[0]}? Keep your own stage words on the ! line.'] if close else [])
                          + ['Choose the solvent of your experiment.',
                             'If it has no ALPB model, another solvent is an approximation: say so with the result.'],
                          f'! REACTIONS GFN2-xTB ALPB({close[0]})' if close else '') from exc
    return name


def check_medium(folder, solvent):
    marker = folder / 'medium.txt'
    # Prior Baboon paths predate implicit solvent and were gas phase.
    prior = marker.read_text().strip() if marker.exists() else 'gas'
    settings_file = folder / 'settings.txt'
    if settings_file.is_file():
        saved = re.search(r"\bsolvent='([^']*)'", settings_file.read_text())
        if saved:
            recorded = 'ALPB ' + saved[1] if saved[1] else 'gas'
            if marker.exists() and prior != recorded:
                raise ValueError('Conflicting saved solvent in settings.txt and medium.txt')
            prior = recorded
    requested = 'ALPB ' + solvent if solvent else 'gas'
    if prior != requested:
        raise ValueError(f'Saved electronic calculation uses {prior}, requested medium is {requested}')


def save_medium(folder, solvent):
    (folder / 'medium.txt').write_text(('ALPB ' + solvent if solvent else 'gas') + '\n')


def ase_solvation(solvent):
    """Solvation option for the ASE TBLite calculator."""
    return ("alpb", solvent) if solvent else None
