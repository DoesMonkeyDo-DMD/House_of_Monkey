# House of Monkey 1.1: user guide

House of Monkey follows a chemical reaction from two molecules to rates.

| Program | Job | Start |
|---|---|---|
| Baboon | shapes of A and B together, products, reaction paths (CI-NEB) and TS | `monkey baboon 01_Baboon.inp` |
| Rates | frequencies and rate constants for all steps of a finished Baboon run | `monkey rates Baboon_runs/<run>` |
| Caesar | A and B in a box of solvent molecules | `monkey caesar Cage.inp` |
| Hanuman | rate constants and equilibrium from frequency files, also from ORCA or TURBOMOLE | `monkey hanuman hanuman.inp` |

Installation: [install/README.md](../install/README.md). On Linux write `./monkey`, in PowerShell `.\monkey`.
If your job is in another folder, write the full path of `monkey`. All keywords: [KEYWORDS.md](KEYWORDS.md).

## First job, about 5 to 15 minutes

1. Copy the folder `examples/01_MVK_MeSH/input` to a new place and open a terminal there.
2. `monkey baboon 01_Baboon.inp --plan` checks the input. Nothing is calculated.
3. `monkey baboon 01_Baboon.inp` runs it. Every run gets a new folder with date and time in `Baboon_runs`.
4. Read `report/summary.txt` in that folder first.
5. `monkey rates Baboon_runs/<run>` writes the rates into the folder `rates`.
6. Compare with `examples/01_MVK_MeSH/expected_output`.

## Your own molecules

You need `A.xyz` and `B.xyz`: 3D structures in angstrom with all hydrogen atoms, closed shell. Copy `01_Baboon.inp` from an example and
change what you need. `nprocs` is the number of processor cores: do not write more than your computer has.

```
! REACTIONS ENDPOINTS MECHANISM GFN2-xTB ALPB(ethanol)

%molecule
    A "A.xyz"
    B "B.xyz"
end

%pal
    nprocs 8
end
```

- The `!` line says what to do. Leave out `MECHANISM` for structures only. `GAS` instead of `ALPB(ethanol)` gives the gas phase.
- `#` starts a comment. Capital and small letters are the same. Paths start at the folder of the input file.

| Block | Option | Meaning |
|---|---|---|
| `%reactions` | `Mode "plausible"` | which reaction rules are used: `plausible` (all), `standard` or `conjugation` |
| | `Top 3` | number of reactions that are followed |
| `%endpoints` | `Starts 40` | starting positions for each reaction site |
| | `ReactantTop 3` | shapes kept for each site |
| | `HydrogenVariants 1` | choices of the H that moves |
| `%mechanism` | `Run "accepted"` | `"suggest"` only lists the paths, `"accepted"` calculates them |
| | `Poses 3`, `Tries 3` | shapes for each site; candidates for each step |
| | `TimeLimit 120` | minutes for the whole run, 0 = no limit |
| `%neb` | `Images 9`, `MaxImages 21`, `MaxIter 700` | size of the path and largest number of steps |
| `%output` | `Print Medium` | `Low`, `Medium` or `High` |
| `%pal` | `nprocs 8` | processor cores for the whole run |

## Files of a Baboon run

| File | Content |
|---|---|
| `report/summary.txt` | the result: read this first |
| `structures/` | `rs_01.xyz` (A and B together), `int_01.xyz` (intermediate), `pd_01.xyz` (product); 01 has the lowest energy |
| `neb/neb.csv` | every path: status, TS energy, barrier; `note` = a path end more than 10 kJ/mol above the lowest shape of its state, and the barrier from that lowest shape |
| `neb/rs_01-int_01/` | one path: `path.xyz`, `ts.xyz` (confirmed) or `ts_guess.xyz` (not confirmed) |
| `rates/rs_01-int_01/` | after `monkey rates`: frequencies, `thermo.dat`, `kinetic.dat` |
| `baboon.out` | everything that was printed |

Status `confirmed`: the TS has one imaginary mode and joins both states. Use only confirmed steps. A `TS guess` is not a result.
Numbers such as rs_01 can change between runs. Compare the SMILES in `states.csv`.

## Caesar: molecules in a solvent box

`examples/caesar_ethanol_box` holds an input and a finished box.

- `PARAM` builds a new box. It needs AmberTools and Packmol (`install/ambertools.sh`, Linux or Windows with WSL).
- A finished box runs without AmberTools:
  `monkey python -m house_of_monkey.caesar.dynamics ready_box/amber_00407bf049 --steps 500`
- The box must be large enough for the molecules. If not, the program stops and says which `Edge` it needs.

### Free and Confined: how A and B meet

First finish a Baboon run of A and B with `ENDPOINTS`. Then take one of its shapes into a box and let everything move:

```
! Import Sol(Ethanol) PARAM

%import
    Source "Baboon_runs/<run>"
    Pose "RS_B2_A1"             # a file name in details/reactant of the run, without .xyz
end

%Caesar
    Mode Confined               # or Free
    Shapes "Baboon_runs/<run>"  # the same run
end

%pal
    nprocs 8
end
```

- `Free`: many short runs. It tells how often A and B meet and which shape forms.
- `Confined`: a soft wall keeps A and B near each other. It tells how they arrange. The wall sets the concentration, so the times are not
  natural times and give no rate.
- Results are in `04_caesar` beside the input: read `cage.out` there. The Baboon run is only read. If you start a saved copy of the input from
  `Cage_runs`, the results are beside that copy.
- **This takes long.** Confined with the default 8 runs of 500 ps needed about 72 core-hours for a box of about 4000 atoms on slow cores.
  Try it first with `Runs 4` and `MaxTime 1`: that shows only that everything works. Even then a new box is first moved for 100 ps at
  constant pressure, about 2 core-hours for a box of this size.
- `NOT CONVERGED` means: too little simulation for a statement. Use more `Runs` or a longer `MaxTime`. With only 4 runs the test for a
  drift is weak.
- If a job stops, its output shows a command that continues it. Finished runs are kept; a run that was cut starts again from its beginning.
- In a few shapes an atom of A attacks B. `Free` and `Confined` read them, but `PARAM` needs the contact written as `B:2 -> A:1`. The message
  says how to turn it.
- Water is not possible here yet.

| File in `04_caesar/EtOH_298K_confined/r01` | Content |
|---|---|
| `cage.out` | the result: read this first |
| `traj/run_0001-solute-pos.xyz` | path of A and B in run 1. A name with `-pos` is a trajectory |
| `traj/run_0001-last.xyz` | last frame of run 1, with solvent |
| `analysis/runs.csv` | one line for each run |

`Free` writes the same files to `04_caesar/EtOH_298K/r01`. `RS_B2_A1` means: atom 2 of B faces atom 1 of A. It is a start shape, not the
state `rs_01`.

## Limits you must know

- Baboon energies come from GFN2-xTB. Barriers can be wrong by tens of kJ/mol. Use them to compare similar reactions, not as exact values.
- Caesar uses a classical force field: molecules move and meet, but no bond can form or break.
- Baboon can miss the lowest shape of a molecule. In a test with acetaldehyde + methylamine, the best intermediate it saved was about 3 kJ/mol above
  the lowest one. Barriers counted from such a state are too low by the same amount.
- The rate of a step starts from the shape next to its TS, which can lie higher than the lowest shape. Then the rate is too fast.
  `RS_energy_vs_baboon_kJ` in `rates/<step>/report.json` shows how much higher. Above 3 kJ/mol, `monkey rates` prints a warning
  with the barrier from Baboon's start of the step. If `structures/states.csv` has a lower shape of that state, count from the lowest one.
- Baboon finds only reactions that its rules know, plus the loss of small molecules. "Not found" does not mean "impossible".
- Closed-shell molecules only: no radicals.
- A small molecule in ALPB can end with "did not converge". Another start orientation can help.
- ALPB adds one fixed value to each calculation (THF 14, ethanol 9, water 2.8 kJ/mol). A barrier counted from n separate molecules (with helper
  molecules, for example) is (n - 1) times this value lower than without it. Report both numbers. A barrier counted from the complex is not affected.

## If something fails

| Message | What to do |
|---|---|
| `The libraries are missing` | start `install.cmd` or `install.sh` |
| `The folder "library" is not complete` | delete `library` and install again |
| a part is `MISSING` in `monkey check` | delete `library` and install again |
| `no TS` or `TS guess` | more `Tries` or `Poses`, or another start shape |
| `time_limit` | a longer `TimeLimit` or more `nprocs` |
