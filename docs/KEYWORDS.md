# House of Monkey 1.1: all keywords

These names stay the same in every 1.x version. New ones may be added. Start with the [user guide](USER_GUIDE.md); most jobs need only a few keywords.

**How an input is written**

- The `!` line says what to do. Blocks start with `%name` and end with `end`. `#` starts a comment.
- Capital letters and `_` do not matter: `nprocs`, `NProcs` and `n_procs` are the same.
- Paths start at the folder of the input file. Put a path with spaces in quotes: `A "my folder/A.xyz"`.
- Yes or no is written `true` or `false`.
- `--plan` checks an input for Baboon or Caesar and calculates nothing.

**Contents:** [Baboon](#baboon), [Caesar](#caesar), [Hanuman](#hanuman)

## Baboon

`monkey baboon 01_Baboon.inp`

| Word in the `!` line | Meaning |
|---|---|
| `REACTIONS` | find possible reactions of A and B |
| `ENDPOINTS` | shapes of A and B together, and of the products |
| `MECHANISM` | find steps between the states and calculate a CI-NEB for each |
| `NEB` | one CI-NEB for each saved pair of reactant and product |
| `GFN2-xTB` | the energy method |
| `GAS` or `ALPB(ethanol)` | gas phase, or a solvent model without solvent molecules |

### Molecules, reactions, cores

| Block | Keyword | Default | Meaning |
|---|---|---|---|
| `%molecule` | `A`, `B` | needed | xyz files with all hydrogen atoms |
| | `Nuc`, `Elec` | all | only this attacking atom, only this attacked atom: `Nuc "B:2"`, `Elec "A:1"` |
| | `Only` | `all` | only these reactions: `Only "rxn_01,rxn_03"` |
| `%reactions` | `Mode` | `plausible` | `plausible` (all rules), `standard` or `conjugation` |
| | `Top` | 100 | number of reactions that are followed |
| `%pal` | `nprocs` | 1 | processor cores. Not more than your computer has |

### Shapes: `%endpoints`

| Keyword | Default | Meaning |
|---|---|---|
| `Starts` | 40 | starting positions for each reaction site |
| `ReactantTop` | 3 | shapes kept for each site |
| `HydrogenVariants` | 2 | choices of the H atom that moves |
| `RequireRelaxedNac` | `true` | drop a shape whose reacting atoms are no longer in place after optimization |
| `MaxFragmentGap` | 8.0 Å | largest gap between the molecules |
| `DuplicateRmsd` | 0.15 Å | shapes closer than this are one shape |
| `Fukui` | `true` | use Fukui indices for the reaction sites |
| `AnchorForce`, `AnchorRadius` | 2.0; 0.2 Å | how strongly, and within which distance, atoms are held in the product guess |
| `Seed` | 1 | random seed |

### Paths: `%mechanism`

| Keyword | Default | Meaning |
|---|---|---|
| `Run` | `accepted` | `suggest` lists the steps, `accepted` calculates the good ones, `all` calculates all |
| `Poses` | 2 | shapes for each site |
| `Tries` | 3 | candidates for each step |
| `TimeLimit` | 0 | **minutes** for the run, 0 = no limit |
| `Confirm` | `true` | check every TS: one imaginary mode, joins both states. Keep it on |
| `ShuttleDistance` | 3.5 Å | longest way of an H that moves directly |
| `MaxBondChanges` | 3 | largest number of bond changes in one step |
| `ByproductSearch` | `true` | also look for the loss of small molecules |
| `HelperMolecule` | none | xyz file of a solvent molecule that carries the H, for example ethanol |
| `HelperCount` | 1 | 1 or 2 helper molecules |
| `HelperConcentration` | needed with a helper | mol/L. Pure ethanol 17.1, methanol 24.7, water 55.3 |
| `HelperGuesses` | 12 | TS guesses for each step with a helper |

### CI-NEB: `%neb`

| Keyword | Default | Meaning |
|---|---|---|
| `Images`, `MaxImages` | 7, 21 | images at the start (5 or more), and the most that are used |
| `MaxIter` | 500 | largest number of steps |
| `OptimizeEndpoints` | `false` | optimize both ends again |

Experts only, normally leave them out: `TolTurnOnCI` 0.02, `TolMaxFCI` 0.0005, `TolRMSFCI` 0.00025 (Eh/bohr), `TolScale` 10, `SpringMin` 0.01, `SpringMax` 0.1, `MaxMoveBohr` 0.1.

### Finer search: `%optimization`

| Keyword | Default | Meaning |
|---|---|---|
| `InitialHessian` | `false` | start the optimization with a calculated Hessian; slower |
| `HessianModel` | `GFN2-xTB` | method of that Hessian: `GFN2-xTB` or `GFN1-xTB` |
| `MonteCarlo` | `false` | random moves along soft modes to find more shapes |
| `Shortlist` | 2 | shapes that get this search |
| `McSteps`, `Modes` | 8, 6 | moves for each shape, soft modes used |
| `McTemperature` | 300 K | temperature of the random search, **not** of the reaction |
| `StepAngstrom`, `RefreshRmsd`, `DuplicateRmsd` | 0.6, 0.4, 0.15 Å | size of a move, new modes after this change, same shape below this |
| `Seed` | 42 | random seed |

### Output and old results

| Block | Keyword | Default | Meaning |
|---|---|---|---|
| `%output` | `Directory` | `Baboon_runs` | folder for the runs |
| | `Print` | `medium` | `low`, `medium` or `high` |
| | `PrintOptTRJ`, `PrintImageTRJ`, `PrintTSTRJ`, `PrintForces` | by `Print` | write these extra files: `true` or `false` |
| `%reuse` | `Reactions`, `Sites`, `Endpoints` | none | folder of an earlier run whose results are used again |

## Caesar

`monkey caesar Cage.inp`. One word from each group in the `!` line:

| Word | Meaning |
|---|---|
| `USER` | read `A+B.xyz`: A first, then B. Its second line names the contact, `B:2 -> A:1` |
| `Baboon` | make the shape from `A.xyz` and `B.xyz` |
| `Import` | take one shape from a finished Baboon run |
| `Sol(Ethanol)` | the solvent: Water, Acetonitrile, Acetone, Ethanol, Methanol, CH2Cl2, CCl4, DMF, DMSO, THF, Chloroform, Hexane, Toluene |
| `PACK` | fill the box only (used if no word is given) |
| `PARAM` | fill the box and make the force field. Needs AmberTools |
| `OPT`, `MD`, `RELAX` | optimize the solvent; move the solvent; first one, then the other. A and B are held |

| Block | Keyword | Default | Meaning |
|---|---|---|---|
| `%molecule` | `AB` | `A+B.xyz` | with `USER` |
| | `A`, `B` | `A.xyz`, `B.xyz` | with `Baboon` |
| `%import` | `Source` | needed | folder of the Baboon run |
| | `Pose` | needed with `Sol` | one shape, for example `RS_B2_A1`. The names are in `details/reactant` of the run |
| | `Poses` | `reactant/RS_*.xyz` | several shapes, only without `Sol` |
| `%baboon` | `Conformers` | 5 | shapes that are made |
| | `Starts` | 8 or more | starting positions, normally 2 × `Conformers` |
| | `SelectConformer` | 1 | the shape that goes into the box |
| | `Contact` | chosen by the program | `Contact B:2 A:1`. Check the choice of the program |
| | `Seed` | 1 | random seed |
| `%fragment` | `Mode` | `auto` | `manual`: give the atoms of `A` and `B`, for example `A "1-11"`, `B "12-17"`. Only with `USER` and without `Sol` |
| `%sol` | `Edge` | by the program | box edge, 20 to 200 Å, not for water |
| | `Offset` | 0 Å | move A and B apart before the box is filled |
| | `Cutoffs` | 3.5 3.5 | Å, solvent shells around B and A in the report |
| | `Model` | `TIP3P` | water only: `TIP3P` or `SPC/E` |
| | `Seed` | 42 | random seed of the packing |
| | `Extrapolate` | none | experts: step in Å and number of steps, instead of `Offset` |
| `%opt` | `MaxIter`, `ForceTol` | 2000, 10 | steps, and largest force in kJ/mol/nm |
| `%md` | `Steps` | 500 | steps of 1 fs |
| | `StartFile` | none | start from this `optimized.xyz` (with `MD`) |

### Free and Confined: `%Caesar`

A and B move freely in the solvent; nothing pulls them. Needs `PARAM` and an organic solvent.

| Keyword | Default | Meaning |
|---|---|---|
| `Mode` | needed | `Free`: how often and in which shape A and B meet. `Confined`: how they arrange while they stay near each other, with a soft wall |
| `Shapes` | needed | folder of **one** finished Baboon run of this pair, or a folder with `01_shapes` |
| `Runs` | Free 200, Confined 8 | independent runs |
| `MaxTime` | Free 200, Confined 500 ps | length of a run |
| `StartDistance` | 8 Å | distance at the start |
| `EscapeDistance` | 14 Å | Free only: the run ends when A and B are this far apart |
| `WallDistance` | 14 Å | Confined only: place of the soft wall |
| `Temperature` | 298.15 K | |
| `SolventMass` | 1 | factor on the solvent masses, 1 or more. Not 1: times are no longer real times |
| `Seed` | 42 | random seed of the runs |

### Cores and output

| Block | Keyword | Default | Meaning |
|---|---|---|---|
| `%pal` | `nprocs` | 8 for Free and Confined | cores. Two for each run, never more runs at once than `Runs`. Also for the `Baboon` word (default 1). `PACK`, `OPT`, `MD`, `RELAX`, and `PARAM` without `%Caesar`, stop with a message: it has no effect there |
| `%output` | `Print` | `medium` | `low`, `medium` or `high` |
| | `XYZInterval` | 50 (MD), 1000 (Free, Confined) | steps between saved frames |
| | `PrintFullTRJ` | `OPT`, `MD`, `RELAX`: `true`. Free and Confined: only with `Print high` | `system-pos.xyz`: everything. Large |
| | `PrintSoluteTRJ`, `SoluteInterval` | by `Print`, 1000 steps | `solute-pos.xyz`: A and B only |
| | `PrintLast` | `true` | `last.xyz`: last frame |
| | `RegionAtoms`, `PrintRegionTRJ` | none | `region-pos.xyz`: chosen atoms, `RegionAtoms {A:1:5 B:2}` |
| | `Directory` | `Cage_runs` | folder for the made complexes. With `Baboon`, or with `USER` without `Sol` |

## Hanuman

`monkey hanuman hanuman.inp`. After a Baboon run you do not need this input: `monkey rates Baboon_runs/<run>` does all steps.

```
! HTST RRHO STRICT

%species
    RS "rs_01.freq.json"
    TS "ts.freq.json"
    PD "pd_01.freq.json"
end

%thermo
    Temperatures 283.15 298.15 313.15
end
```

| Word in the `!` line | Meaning |
|---|---|
| `HTST`, `RRHO` | name the method. They change nothing |
| `STRICT` | stop if the TS does not have exactly one imaginary mode. This is the default |
| `TUNNELING` | Wigner correction |
| `PLOT` | write plots |

| Block | Keyword | Default | Meaning |
|---|---|---|---|
| `%species` | `RS`, `TS`, `PD` | RS and TS needed | `*.freq.json` files of House of Monkey. Without `PD`: forward rate only |
| | `orca_hess_rs`, `orca_dat_rs` | none; the `.dat` file beside the Hessian | ORCA Hessian file, and the file with the energy. The same with `_ts` and `_pd` |
| | `dscf_rs`, `force_rs` | none | TURBOMOLE files. The same with `_ts` and `_pd` |
| `%thermo` | `Temperature` | 298.15 | start, end and step in K: `Temperature 298 598 50` |
| | `Temperatures` | none | a list in K, instead of `Temperature` |
| | `SymmetryRS`, `SymmetryTS`, `SymmetryPD` | 1 | rotational symmetry numbers. The program does not find them |
| | `NZero` | 6 | modes for motion and rotation: 5 for a linear molecule. `NZeroRS`, `NZeroTS`, `NZeroPD` set them one by one. Leave out with `freq.json` files |
| | `Trans_Rot` | `on` | count motion and rotation of the whole molecule. Leave out with `freq.json` files |
| | `Tunneling` | `off` | the same as `TUNNELING` above. Use only one of the two |
| | `Pressure_Effect` | `off` | ideal-gas pressure in the thermochemistry |
| | `PressureAtm`, `Pressure_Step` | 1, 1 atm | one pressure, or start and end. Needs `Pressure_Effect on`: without that line the program stops, with `off` the pressures are not used |
| | `Ref_Temp` | 298.15 K | temperature of the short summary |
| | `Mode_Convention`, `ORCA_Zero_Cutoff` | `dlf`, none | experts: how the zero modes are chosen |
| `%output` | `Thermo`, `Kinetic` | `thermo.dat`, `kinetic.dat` | names of the result files |
| | `Plot`, `Plot_Format`, `Plot_DPI` | `off`, `png`, 300 | plots: `png`, `pdf`, `svg` or `eps` |
