"""Reaction-design knowledge extracted from two Chemical Reviews articles.

Entries summarize review evidence and explicitly state the computational scope.
The SMARTS searches for unimplemented chemistry are advisory handle matches.
"""

import csv
from dataclasses import dataclass

from rdkit import Chem


PHAM = 'https://doi.org/10.1021/acs.chemrev.1c00381'
WEINSTAIN = 'https://doi.org/10.1021/acs.chemrev.0c00663'


@dataclass(frozen=True)
class Evidence:
    family: str
    reference: str
    pages: str
    example: str
    basis: str
    scope: str
    reaction_names: tuple = ()
    handle_pairs: tuple = ()


EVIDENCE = (
    Evidence('PDT Type I and Type II', PHAM, '13455-13458; 13524-13530', 'Sections 1.1, 4.2',
             'Excited sensitizers may transfer electrons or hydrogen atoms, or sensitize singlet oxygen. ROS identity depends on the sensitizer and its environment.',
             'Photochemical knowledge: excited states, charge/spin and oxygen availability are required.'),
    Evidence('Heavy-atom substitution', PHAM, '13459; 13504-13506', 'Sections 2.2.1, 3.5.1',
             'Brominated or iodinated chromophores can favor intersystem crossing through spin-orbit interactions.',
             'Knowledge only: reagent-specific atom-balanced halogenation and regioselectivity require development.'),
    Evidence('Carbonyl thionation', PHAM, '13459-13460', 'Figure 6; naphthalimides 9b-11b',
             'C=O to C=S substitution can alter excitation energies and increase triplet formation.',
             'Knowledge only: explicit sulfur-transfer reagent, coproducts and photophysical validation are required.'),
    Evidence('Donor-acceptor / energy-transfer design', PHAM, '13460-13468; 13507-13511', 'Sections 2.3, 3.5.3',
             'Donor-acceptor coupling, FRET and altered singlet-triplet splitting can tune sensitization.',
             'Photophysical design: bond formation can be screened separately; state energies, couplings and lifetimes require excited-state calculations.'),
    Evidence('Aggregation-induced emission', PHAM, '13469-13473', 'Section 2.4',
             'The aggregate environment can modify fluorescence and ROS production by changing molecular motion and excited-state relaxation.',
             'Photophysical design: explicit aggregation and environment models are required.'),
    Evidence('pH-responsive protonation and cleavage', PHAM, '13475-13477; 13486; 13559', 'Sections 2.5.1, 2.5.10',
             'Changes in protonation or acid-sensitive linkers can alter emission, quenching and payload release.',
             'Knowledge: explicit protonation microstates, pH and acid/base-mediated pathway models are required.'),
    Evidence('Peroxide activation and quinone-methide trapping', PHAM, '13478', 'Figure 48; compounds 99 and 100a',
             'H2O2-responsive sensitizers can unmask an active dye; released quinone methide may trap cellular glutathione.',
             'Knowledge only for these multistep examples: map the particular masked structure, elimination and nucleophilic trapping separately.'),
    Evidence('Reductive azo/nitro activation under hypoxia', PHAM, '13481-13482', 'Compounds 112 and 116/117; Figures 52-54',
             'Reductive conversion of azo or nitro-containing switches can restore emission or photodynamic activity.',
             'Knowledge only: reducing equivalents, proton balance, intermediates and spin/charge are required.'),
    Evidence('Enzyme and peptide cleavage triggers', PHAM, '13483-13485', 'Sections 2.5.7-2.5.8; gamma-GT, ALP and cathepsin B',
             'Specific enzymes recognize and hydrolyze conjugated peptide or phosphate handles, changing sensitizer activation.',
             'Knowledge only for enzyme mechanisms: water, catalytic residues and proton-transfer geometry are required.'),
    Evidence('Activated disulfide exchange', PHAM, '13478-13481', 'Figure 49; prodrug 102 and sensitizer 103; Figure 50',
             'GSH-responsive S-S connections can release or dequench a payload. Thiol/disulfide exchange is an atom-conserving elementary candidate.',
             'Implemented neutral net graph; physiological exchange involves thiolate formation and can have further steps.', ('thiol_disulfide_exchange',)),
    Evidence('Hydrazone formation / hydrolysis', PHAM, '13486; 13559', 'PS 134 and acid-responsive polymers',
             'Hydrazone linkers provide covalent attachment and can cleave under acidic conditions.',
             'Implemented neutral net graphs; acid catalysis and explicit proton transfer may be needed.', ('hydrazone_formation','hydrazone_hydrolysis')),
    Evidence('Ester hydrolysis', PHAM, '13521', 'Carboxylesterase-responsive nanocluster 318',
             'Ester cleavage can change association and restore photosensitizer activity.',
             'Implemented neutral substrate plus water net graph; enzyme or acid/base catalysis is outside the current model.', ('ester_hydrolysis',)),
    Evidence('Bioorthogonal azide-alkyne cycloaddition', PHAM, '13472; 13485-13486', 'AIE PS 73; Figures 36, 63',
             'Azide and alkyne handles allow selective fluorophore ligation, including CuAAC and strain-promoted variants.',
             'Knowledge only: formal-charge remapping, two forming bonds, regioisomers and catalyst/strain-specific geometry are needed.', (),
             (('[#6]-[N]=[N+]=[N-]', '[C]#[C]'), ('[#6]-[N-]-[N+]#[N]', '[C]#[C]'))),
    Evidence('Bioorthogonal azide-alkyne cycloaddition', WEINSTAIN, '13147; 13168; 13212', 'Compounds 49d, 411',
             'An alkyne handle on a photocage can link it to a targeting component through copper-mediated cycloaddition.',
             'Knowledge only: formal-charge and multi-center pathway support are required.', (),
             (('[#6]-[N]=[N+]=[N-]', '[C]#[C]'), ('[#6]-[N-]-[N+]#[N]', '[C]#[C]'))),
    Evidence('Tetrazine ligation (IEDDA)', PHAM, '13485-13486', 'Figures 62-63; compounds 130 and 131',
             'Tetrazine and strained alkene ligation can remove quenching and activate a photosensitizer.',
             'Knowledge only: multi-center cycloaddition, nitrogen extrusion and strained-alkene stereochemistry.', (),
             (('[n]1[n][c][n][n][c]1', '[C;r8]=[C;r8]'),)),
    Evidence('Tetrazine-modulated photocage', WEINSTAIN, '13151', 'Tetrazine-modulated coumarin',
             'Bioorthogonal conversion of a modulating tetrazine can enable photorelease.',
             'Knowledge only: ligation and ensuing excited-state release are separate steps.', (),
             (('[n]1[n][c][n][n][c]1', '[C;r8]=[C;r8]'),)),
    Evidence('Staudinger ligation/reduction', PHAM, '13485-13487', 'Figure 64; PS 133',
             'A phosphine reacts with an azide to alter or remove a fluorescence-quenching group.',
             'Knowledge only: formal-charge and phosphorus intermediate handling are required.', (),
             (('[#6]-[N]=[N+]=[N-]','[P;X3;+0]'), ('[#6]-[N-]-[N+]#[N]','[P;X3;+0]'))),
    Evidence('Mitochondria-targeting cationic groups', PHAM, '13548-13552', 'Sections 5.2.1-5.2.4; compound 419',
             'Phosphonium, pyridinium, indolium or quaternary ammonium groups can tune localization and charge.',
             'Knowledge only: alkylation creates ionic products and requires explicit formal-charge/counterion handling.', (),
             (('[P;X3;+0]','[C;X4]-[Cl,Br,I]'),('[n;+0;H0]','[C;X4]-[Cl,Br,I]'),
              ('[N;X3;+0;H0;!$(N-[C,S,P]=[O,N,S])]','[C;X4]-[Cl,Br,I]'))),
    Evidence('Boronic-acid interaction with diols', PHAM, '13577-13578', 'Phthalocyanine derivatives 520 and 521',
             'Boronic-acid handles can associate with polyols and saccharide-rich surfaces.',
             'Knowledge only: reversible boronate ester formation involves two B-O bonds and pH-dependent speciation.', (),
             (('[c]-[B](-[O;H1])-[O;H1]','[O;H1]-[C]-[C]-[O;H1]'),)),
    Evidence('Photocage ester attachment', WEINSTAIN, '13142-13145', 'Scheme 4; GA3 conjugate 26; coumarin PPGs 29-35',
             'Carboxylic acids can be attached to a photoactive benzylic handle through an ester linkage.',
             'Implemented net carboxyl O-alkylation and existing acyl substitution; actual synthesis may use base or activation.',
             ('carboxyl_O_alkylation','esterification')),
    Evidence('Carbonate and carbamate attachment', WEINSTAIN, '13142-13145; 13152; 13212', 'Coumarin photocages 29/35/75; compound 411',
             'Carbonate and carbamate linkers incorporate hydroxyl or amine cargos; released carbonic/carbamic acids can decarboxylate.',
             'Implemented net chloroformate coupling for carbonate/carbamate/thiocarbonate and existing isocyanate coupling; photorelease requires its own model.',
             ('carbonate_formation','carbamate_formation','thiocarbonate_formation')),
    Evidence('Oxime ester photocage synthesis', WEINSTAIN, '13154; 13169-13170', 'Figure 6, compound 83; Scheme 52, compounds 159a/b',
             'O-acylated oximes form photoactive linkers. N-O cleavage after excitation can produce radical intermediates.',
             'Implemented neutral oxime O-acylation net graph; radical photolysis requires excited-state or open-shell treatment.', ('oxime_ester_formation',)),
    Evidence('Thiol-propiolate ligation', WEINSTAIN, '13168', 'BODIPY uncaging of methyl 3-mercaptopropionate',
             'A liberated thiol adds to an electron-deficient alkyne, forming a sulfur-substituted alkene.',
             'Implemented single-addition net graph; E/Z selectivity and any further addition require validation.', ('thiol_propiolate_addition',)),
    Evidence('Peroxide-responsive aryl boronate oxidation', WEINSTAIN, '13159; 13183; 13209', 'Compounds 110 and 212; peroxide-sensitized release',
             'H2O2 oxidizes aryl boronates to phenols; subsequent self-immolation may release cargo.',
             'Implemented atom-balanced net phenol plus hydroxyboronate graph; peroxide addition, migration and hydrolysis are distinct mechanistic steps.', ('aryl_boronate_oxidation',)),
    Evidence('Organic chromophore photocleavage', WEINSTAIN, '13137-13170', 'Sections 2.1-2.12; nitroaryl, coumarin, BODIPY, quinone and other PPGs',
             'The chromophore and leaving group determine solvent capture, fragmentation or rearrangement after photoexcitation.',
             'Photochemical knowledge: separate excited-state pathways for each photocage; specify water/proton balance and intermediates.'),
    Evidence('Photosensitized electron/energy transfer', WEINSTAIN, '13206-13209', 'Scheme 83; Sections 6.1-6.2',
             'Energy or electron transfer to a releasable compound can shift the wavelengths usable for release.',
             'Photochemical knowledge: excited-state and redox-state energetics, donor/acceptor states and lifetimes.'),
    Evidence('Singlet-oxygen linker oxidation', WEINSTAIN, '13209-13214', 'Section 6.3; Schemes 93 and 96',
             'Unsaturated linkers, vinyl ethers, thioketals and cyanines can undergo sensitized oxidation; dioxetanes may fragment to carbonyl products.',
             'Knowledge only: explicit singlet oxygen spin state, multiple bond changes and fragmentation intermediates are required.', (),
             (('[O;X1]=[O;X1]', '[C;!a]=[C;!a]'),)),
    Evidence('Photocleavage at a BODIPY boron center', WEINSTAIN, '13168', 'Scheme 47, 4-aryloxy BODIPY 151',
             'Light-induced B-O cleavage releases a phenol in the reported aryloxy BODIPY photocages.',
             'Photochemical knowledge: coordinated boron graph perception, excited-state cleavage and solvent capture are required.'),
    Evidence('Photorelease of metal-bound ligands or gases', WEINSTAIN, '13170-13205', 'Sections 3-4; ligand release and CO/NO/H2S donors',
             'Photoactivation can induce ligand dissociation, redox or coordination changes.',
             'Knowledge only: coordination graphs, charge/spin states and explicit excited-state pathways are required.'),
    Evidence('Photoswitching and material-mediated release', WEINSTAIN, '13214-13221', 'Sections 6.4-9',
             'Upconversion, photothermal effects, E/Z switching and ring opening can alter cargo binding or permeability.',
             'Photophysical knowledge: material/environment or state-specific isomerization models are required.'),
)

FIELDS = ['channel', 'family', 'reference', 'pages', 'example', 'basis', 'scope']


def print_knowledge():
    for entry in EVIDENCE:
        print(f'{entry.family} | {entry.reference} | pp. {entry.pages}')
        print(f'  {entry.basis}')
        print(f'  {entry.scope}')


def matches_handles(entry, a, b):
    for left, right in entry.handle_pairs:
        left_query, right_query = Chem.MolFromSmarts(left), Chem.MolFromSmarts(right)
        if ((a.HasSubstructMatch(left_query) and b.HasSubstructMatch(right_query))
                or (b.HasSubstructMatch(left_query) and a.HasSubstructMatch(right_query))):
            return True
    return False


def reaction_evidence(a, b, channels):
    rows = []
    for entry in EVIDENCE:
        ids = [row['id'] for row in channels if row['reaction'] in entry.reaction_names]
        if not ids and matches_handles(entry, a, b):
            ids = ['handle match only']
        for channel in ids:
            rows.append(dict(channel=channel, family=entry.family, reference=entry.reference,
                             pages=entry.pages, example=entry.example, basis=entry.basis, scope=entry.scope))
    return rows


def write_evidence(folder, rows):
    with (folder / 'review_knowledge.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
