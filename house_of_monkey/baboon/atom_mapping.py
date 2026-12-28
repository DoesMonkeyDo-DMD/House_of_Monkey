"""Match product atoms to reactant numbering and validate product IDs and bond edits."""

import re

from .molecules import advise


def mapped_changes(row):
    edits = []
    seen = set()
    for term in (row.get('final_orders_global') or '').split():
        try:
            ij, v = term.split('=')
            i, j = [int(k) - 1 for k in ij.split('-')]
        except ValueError:
            raise advise(ValueError(f"Invalid product bond edit '{term}' in reaction {row.get('id', '?')}"),
                         "An edit is written as atom-atom=order, for example 3-14=1.",
                         ["Correct final_orders_global of this row in reactions.csv."]) from None
        edge = tuple(sorted((i, j)))
        if min(edge) < 0 or i == j or edge in seen or v not in ('0', '1', '2'):
            raise ValueError('Invalid or duplicate product bond edit')
        seen.add(edge)
        edits.append((i, j, int(v)))
    return edits


def validate_ids(rows, only):
    tags = [row.get('id') for row in rows]
    if not tags or any(not re.fullmatch(r'(?:rxn|PD)_[0-9]{2,}', tag or '') for tag in tags):
        raise ValueError('Expected nonempty reaction IDs such as rxn_01')
    if len(set(tags)) != len(tags):
        raise ValueError('Duplicate reaction ID')
    missing = set(only or ()) - set(tags)
    if missing:
        raise ValueError('Unknown reaction ID ' + ', '.join(sorted(missing)))
