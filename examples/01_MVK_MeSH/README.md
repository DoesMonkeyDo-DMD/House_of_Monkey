# Example 01: methyl vinyl ketone + methanethiol (Michael addition)

In a copy of the folder `input`:

```
monkey baboon 01_Baboon.inp
monkey rates Baboon_runs/<run>
```

Time: 3 min for Baboon and 1 min for the rates, on 8 cores of a computer cluster (slow cores).
If you have fewer cores, change `nprocs 8` in the input.

## Then: the two molecules in ethanol (needs AmberTools)

`02_Confined.inp` puts one shape of your Baboon run into a box of ethanol and lets everything move for 1 ps. Write the name of your run folder
in the two places marked `<run>`, then:

```
monkey caesar 02_Confined.inp --plan
monkey caesar 02_Confined.inp
```

The new box is first moved for 100 ps at constant pressure; this takes most of the time. The result is in `04_caesar`: read `cage.out`. It will say `NOT CONVERGED`, because 1 ps is only a test. There is no `expected_output` for this input.

## What you should get

GFN2-xTB, ALPB ethanol. Barrier and reaction energy are electronic energies in kJ/mol; k is the rate constant of the step at 298.15 K.

| Step | Barrier | Reaction energy | Imaginary mode (cm-1) | k (1/s) |
|---|---|---|---|---|
| `pd_02-pd_03` | 257.2 | 90.3 | -528 | 2.0e-30 |
| `rs_02-pd_01` | 114.8 | -102.9 | -1322 | 5.3e-11 |
| `rs_05-pd_01` | 134.1 | -101.1 | -337 | 6.3e-13 |

Paths, from `report/summary.txt`:

```
  1. rs_01 -> pd_02: incomplete, no TS for rs_01-pd_02
  2. rs_01 -> pd_02 -> pd_03: incomplete, no TS for rs_01-pd_02
  3. rs_02 -> pd_01: complete, all TS confirmed; highest TS 114.5 kJ/mol in rs_02-pd_01
```

Your numbers will be close to these but not always equal: on another computer the search can find other starting shapes, so numbers such as
rs_02 can change and a step can have a somewhat different barrier. This comparison was not yet made on other computers. Compare the molecules (SMILES in `structures/states.csv`), not the numbers.

`expected_output` is a real run of 28 December 2026 (code: commit 700547c). Only folder and computer names were removed. Large working files
(`details`, the step-by-step files of each path) are left out. These are GFN2-xTB results to test the program, not reference data.
