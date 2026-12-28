# Example 05: phenyl acetate + methylamine (amide + phenol)

In a copy of the folder `input`:

```
monkey baboon 01_Baboon.inp
monkey rates Baboon_runs/<run>
```

Time: 3 min for Baboon and 3 min for the rates, on 8 cores of a computer cluster (slow cores).
If you have fewer cores, change `nprocs 8` in the input.

## What you should get

GFN2-xTB, ALPB ethanol. Barrier and reaction energy are electronic energies in kJ/mol; k is the rate constant of the step at 298.15 K.

| Step | Barrier | Reaction energy | Imaginary mode (cm-1) | k (1/s) |
|---|---|---|---|---|
| `int_01-pd_01` | 113.8 | -27.3 | -110 | 2.4e-04 |
| `int_01-pd_03` | 223.2 | 44.0 | -613 | 7.3e-24 |
| `rs_03-int_01` | 107.2 | -38.7 | -1572 | 1.8e-08 |
| `rs_03-int_01_try2` | 107.2 | -33.6 | -1573 | 6.3e-09 |
| `rs_03-int_01_try3` | 108.1 | -32.7 | -1574 | 4.6e-08 |

Paths, from `report/summary.txt`:

```
  1. rs_03 -> int_01 -> pd_01: complete, all TS confirmed; highest TS 107.0 kJ/mol in rs_03-int_01_try2
  2. rs_03 -> int_01 -> pd_03: complete, all TS confirmed; highest TS 183.7 kJ/mol in int_01-pd_03
```

Your numbers will be close to these but not always equal: on another computer the search can find other starting shapes, so numbers such as
rs_02 can change and a step can have a somewhat different barrier. This comparison was not yet made on other computers. Compare the molecules (SMILES in `structures/states.csv`), not the numbers.

`expected_output` is a real run of 28 December 2026 (code: commit 700547c). Only folder and computer names were removed. Large working files
(`details`, the step-by-step files of each path) are left out. These are GFN2-xTB results to test the program, not reference data.
