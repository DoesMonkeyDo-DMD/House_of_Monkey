"""Mapped two-reactant graph templates for natural-product and dye conjugation.

These templates enumerate net products, including all transferred atoms and
coproducts. Reaction conditions, catalyst cycles and kinetic accessibility
must be established separately for the corresponding chemistry.
"""

from rdkit import Chem


DONORS = {
    'N': Chem.MolFromSmarts('[N;X3;+0;H1,H2,H3;!$(N-[C,S,P]=[O,N,S]);!$(N-[!#6;!#1])]'),
    'O': Chem.MolFromSmarts('[O;X2;+0;H1;$(O-[#6]);!$(O-[C,S,P]=[O,N,S])]'),
    'S': Chem.MolFromSmarts('[S;X2;+0;H1;$(S-[#6]);!$(S-[C,S,P]=[O,N,S])]'),
}
CARBONYL = Chem.MolFromSmarts('[C;X3]=[O;X1]')
ACYL = Chem.MolFromSmarts('[C;X3](=[O;X1])-[O,F,Cl,Br,I]')
ALKYL_HALIDE = Chem.MolFromSmarts('[C;X4;H1,H2,H3]-[Cl,Br,I]')
ISOCYANATE = Chem.MolFromSmarts('[N;X2;+0]=[C;X2]=[O,S;X1]')
SULFONYL_HALIDE = Chem.MolFromSmarts('[S;X4](=[O;X1])(=[O;X1])-[Cl,Br]')
AMINOOXY = Chem.MolFromSmarts('[N;X3;+0;H2]-[O;X2;+0]')
HYDRAZINE = Chem.MolFromSmarts('[N;X3;+0;H2]-[N;X3;+0]')
MICHAEL = Chem.MolFromSmarts('[C;!a]=[C;!a]-[C;X3]=[O;X1]')
MALEIMIDE = Chem.MolFromSmarts('[C;R]1(=[O])[C;R]=[C;R][C;R](=[O])[N;R]1')

OXIME_O = Chem.MolFromSmarts('[O;X2;H1;+0]-[N;X2;+0]=[C;X3]')
ACID_O = Chem.MolFromSmarts('[O;X2;H1;+0]-[C;X3]=[O;X1]')
CHLOROFORMATE = Chem.MolFromSmarts('[#6]-[O;X2;H0]-[C;X3](=[O;X1])-[Cl,Br]')
PROPIOLATE = Chem.MolFromSmarts('[C;X2]#[C;X2]-[C;X3](=[O;X1])-[O;X2;H0]-[#6]')
DISULFIDE = Chem.MolFromSmarts('[S;X2;+0;$(S-[#6])]-[S;X2;+0;$(S-[#6])]')
WATER = Chem.MolFromSmarts('[O;X2;H2;+0]')
CARBOXYL_ESTER = Chem.MolFromSmarts('[C;X3](=[O;X1])-[O;X2;H0]-[#6]')
HYDRAZONE = Chem.MolFromSmarts('[C;X3]=[N;X2;+0]-[N;X3;+0]')
ARYL_BORONATE = Chem.MolFromSmarts('[c]-[B;X3;+0](-[O;X2;+0])-[O;X2;+0]')
PEROXIDE = Chem.MolFromSmarts('[O;X2;H1;+0]-[O;X2;H1;+0]')

ACTIVE_METHYLENE = (
    Chem.MolFromSmarts('[C;X4;H2]([C](=[O]))[C](=[O])'),
    Chem.MolFromSmarts('[C;X4;H2]([C]#[N])[C]#[N]'),
    Chem.MolFromSmarts('[C;X4;H2]([C](=[O]))[C]#[N]'),
)


def hydrogens(mol, atom):
    return sorted(a.GetIdx() for a in mol.GetAtomWithIdx(atom).GetNeighbors()
                  if a.GetAtomicNum() == 1)


def different_monomers(first, second, cut):
    return (first < cut) != (second < cut)


def aldehyde_or_ketone(mol, center, oxygen):
    return all(a.GetAtomicNum() in (1, 6) for a in mol.GetAtomWithIdx(center).GetNeighbors()
               if a.GetIdx() != oxygen)


def carboxylic_center(mol, center, oxygen, leaving):
    return all(a.GetAtomicNum() in (1, 6) for a in mol.GetAtomWithIdx(center).GetNeighbors()
               if a.GetIdx() not in (oxygen, leaving))


def activated_acyl(mol, center, oxygen, leaving):
    """Carboxylic acids, acyl halides, anhydrides and activated O-esters."""
    if not carboxylic_center(mol, center, oxygen, leaving):
        return False  # ordinary amides, carbonates and carbamates are distinct families
    bond = mol.GetBondBetweenAtoms(center, leaving)
    if bond.IsInRing():
        return False
    group = mol.GetAtomWithIdx(leaving)
    if group.GetAtomicNum() != 8 or hydrogens(mol, leaving):
        return True  # acyl halide or formal carboxylic-acid condensation
    for neighbor in group.GetNeighbors():
        if neighbor.GetIdx() == center:
            continue
        if neighbor.GetAtomicNum() == 7 or neighbor.GetIsAromatic():
            return True  # N-hydroxy esters (e.g. NHS), aryl esters
        if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(neighbor).GetAtomicNum() == 8
               for b in neighbor.GetBonds()):
            return True  # anhydride
    return False


def condensation(nuc, center, oxygen, hs):
    return [(nuc, center, 2), (center, oxygen, 0), (nuc, hs[0], 0),
            (nuc, hs[1], 0), (oxygen, hs[0], 1), (oxygen, hs[1], 1)]


def proposals(mol, cut, aryl_sites=()):
    """Yield reaction names and final bond orders, with principal approach first."""
    donors = [(symbol, i, hydrogens(mol, i)) for symbol, query in DONORS.items()
              for (i,) in mol.GetSubstructMatches(query)]
    aminooxy = {i for i, _ in mol.GetSubstructMatches(AMINOOXY)}
    hydrazine = {i for i, _ in mol.GetSubstructMatches(HYDRAZINE)}
    carbonyls = [(c, o) for c, o in mol.GetSubstructMatches(CARBONYL)
                 if aldehyde_or_ketone(mol, c, o)]
    acyls = [(c, lg) for c, o, lg in mol.GetSubstructMatches(ACYL)
             if activated_acyl(mol, c, o, lg)]
    alkyls = mol.GetSubstructMatches(ALKYL_HALIDE)
    cumulenes = mol.GetSubstructMatches(ISOCYANATE)
    sulfonyls = [(s, lg) for s, _, _, lg in mol.GetSubstructMatches(SULFONYL_HALIDE)]
    michael_sites = {(beta, alpha) for beta, alpha, _, _ in mol.GetSubstructMatches(MICHAEL)}
    maleimides = {frozenset((match[2], match[3])) for match in mol.GetSubstructMatches(MALEIMIDE)}

    active = {match[0] for template in ACTIVE_METHYLENE for match in mol.GetSubstructMatches(template)}

    for symbol, nuc, hs in donors:
        h = hs[0]
        for center, lg in aryl_sites:
            if different_monomers(nuc, center, cut):
                kind = {'N': 'activated_aryl_amination', 'O': 'activated_aryl_etherification',
                        'S': 'activated_aryl_thioetherification'}[symbol]
                yield kind, [(nuc, center, 1), (nuc, h, 0), (center, lg, 0), (lg, h, 1)]
        for center, lg in acyls:
            if different_monomers(nuc, center, cut):
                kind = {'N': 'amidation', 'O': 'esterification', 'S': 'thioesterification'}[symbol]
                yield kind, [(nuc, center, 1), (nuc, h, 0), (center, lg, 0), (lg, h, 1)]
        for center, lg in alkyls:
            if different_monomers(nuc, center, cut):
                kind = {'N': 'N_alkylation', 'O': 'etherification', 'S': 'thioetherification'}[symbol]
                yield kind, [(nuc, center, 1), (nuc, h, 0), (center, lg, 0), (lg, h, 1)]
        for center, oxygen in carbonyls:
            if not different_monomers(nuc, center, cut):
                continue
            yield 'carbonyl_addition', [(nuc, center, 1), (nuc, h, 0),
                                       (center, oxygen, 1), (oxygen, h, 1)]
            if symbol == 'N' and len(hs) >= 2:
                yield 'imine_condensation', condensation(nuc, center, oxygen, hs)
        for nitrogen, center, terminal in cumulenes:
            if not different_monomers(nuc, center, cut):
                continue
            terminal_symbol = mol.GetAtomWithIdx(terminal).GetSymbol()
            kind = {('N','O'): 'urea_formation', ('O','O'): 'carbamate_formation',
                    ('S','O'): 'thiocarbamate_formation', ('N','S'): 'thiourea_formation',
                    ('O','S'): 'thiocarbamate_formation', ('S','S'): 'dithiocarbamate_formation'}[symbol, terminal_symbol]
            yield kind, [(nuc, center, 1), (nuc, h, 0), (nitrogen, center, 1), (nitrogen, h, 1)]
        for center, lg in sulfonyls:
            if symbol in ('N', 'O') and different_monomers(nuc, center, cut):
                kind = 'sulfonamide_formation' if symbol == 'N' else 'sulfonate_ester_formation'
                yield kind, [(nuc, center, 1), (nuc, h, 0), (center, lg, 0), (lg, h, 1)]
        for beta, alpha in sorted(michael_sites):
            if different_monomers(nuc, beta, cut):
                # A leaving group on the beta carbon: the adduct is only an intermediate.
                for bond in mol.GetAtomWithIdx(beta).GetBonds():
                    group = bond.GetOtherAtom(mol.GetAtomWithIdx(beta))
                    if (group.GetSymbol() in ('F', 'Cl', 'Br', 'I', 'O') and not bond.IsInRing()
                            and bond.GetBondType() == Chem.BondType.SINGLE):
                        lg = group.GetIdx()
                        yield 'vinylogous_substitution', [(nuc, beta, 1), (nuc, h, 0), (beta, lg, 0), (lg, h, 1)]
                kind = ('thiol_maleimide_addition' if symbol == 'S' and frozenset((beta, alpha)) in maleimides
                        else 'conjugate_addition')
                yield kind, [(nuc, beta, 1), (nuc, h, 0), (beta, alpha, 1), (alpha, h, 1)]

    yield from review_proposals(mol, cut, donors, acyls, alkyls)

    for center, oxygen in carbonyls:
        for kind, atoms in [('oxime_formation', aminooxy), ('hydrazone_formation', hydrazine)]:
            for nuc in sorted(atoms):
                if different_monomers(nuc, center, cut):
                    yield kind, condensation(nuc, center, oxygen, hydrogens(mol, nuc))
        for nuc in sorted(active):
            if different_monomers(nuc, center, cut) and len(hydrogens(mol, nuc)) == 2:
                yield 'knoevenagel_condensation', condensation(nuc, center, oxygen, hydrogens(mol, nuc))


def review_proposals(mol, cut, donors, acyls, alkyls):
    """Atom-balanced net transformations of review-derived linkers and triggers."""
    chloroformates = [(c, lg) for _, _, c, _, lg in mol.GetSubstructMatches(CHLOROFORMATE)]
    propiolates = {(beta, alpha) for beta, alpha, *_ in mol.GetSubstructMatches(PROPIOLATE)}
    disulfides = [(first, second) for pair in mol.GetSubstructMatches(DISULFIDE)
                  for first, second in (pair, pair[::-1])]

    for symbol, nuc, hs in donors:
        h = hs[0]
        for center, lg in chloroformates:
            if different_monomers(nuc, center, cut):
                kind = {'N': 'carbamate_formation', 'O': 'carbonate_formation',
                        'S': 'thiocarbonate_formation'}[symbol]
                yield kind, [(nuc, center, 1), (nuc, h, 0), (center, lg, 0), (lg, h, 1)]
        if symbol == 'S':
            for beta, alpha in sorted(propiolates):
                if different_monomers(nuc, beta, cut):
                    yield 'thiol_propiolate_addition', [(nuc, beta, 1), (nuc, h, 0),
                                                       (beta, alpha, 2), (alpha, h, 1)]
            for sulfur, leaving in disulfides:
                if different_monomers(nuc, sulfur, cut):
                    yield 'thiol_disulfide_exchange', [(nuc, sulfur, 1), (nuc, h, 0),
                                                       (sulfur, leaving, 0), (leaving, h, 1)]

    for nuc, _, _ in mol.GetSubstructMatches(OXIME_O):
        h = hydrogens(mol, nuc)[0]
        for center, lg in acyls:
            if different_monomers(nuc, center, cut):
                yield 'oxime_ester_formation', [(nuc, center, 1), (nuc, h, 0),
                                                (center, lg, 0), (lg, h, 1)]
    for nuc, carbonyl, oxygen in mol.GetSubstructMatches(ACID_O):
        if not carboxylic_center(mol, carbonyl, oxygen, nuc):
            continue
        h = hydrogens(mol, nuc)[0]
        for center, lg in alkyls:
            if different_monomers(nuc, center, cut):
                yield 'carboxyl_O_alkylation', [(nuc, center, 1), (nuc, h, 0),
                                               (center, lg, 0), (lg, h, 1)]

    for (water,) in mol.GetSubstructMatches(WATER):
        h1, h2 = hydrogens(mol, water)
        for center, oxygen, leaving, _ in mol.GetSubstructMatches(CARBOXYL_ESTER):
            if different_monomers(water, center, cut) and carboxylic_center(mol, center, oxygen, leaving):
                yield 'ester_hydrolysis', [(water, center, 1), (water, h1, 0),
                                            (center, leaving, 0), (leaving, h1, 1)]
        for center, nitrogen, _ in mol.GetSubstructMatches(HYDRAZONE):
            if different_monomers(water, center, cut):
                yield 'hydrazone_hydrolysis', [(water, center, 2), (center, nitrogen, 0),
                                               (water, h1, 0), (water, h2, 0),
                                               (nitrogen, h1, 1), (nitrogen, h2, 1)]

    # Net aryl-to-oxygen migration, retaining the intact boronic/boronate coproduct.
    for aryl, boron, _, _ in mol.GetSubstructMatches(ARYL_BORONATE):
        for oxygen1, oxygen2 in mol.GetSubstructMatches(PEROXIDE):
            if different_monomers(boron, oxygen1, cut):
                yield 'aryl_boronate_oxidation', [(oxygen1, boron, 1), (oxygen2, aryl, 1),
                                                  (aryl, boron, 0), (oxygen1, oxygen2, 0)]
