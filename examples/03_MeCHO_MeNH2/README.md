# Example 03: acetaldehyde + methylamine (imine + water)

In a copy of the folder `input`:

```
monkey baboon 01_Baboon.inp
monkey rates Baboon_runs/<run>
```

Time: 1 min for Baboon and 1 min for the rates, on 8 cores of a computer cluster (slow cores).
If you have fewer cores, change `nprocs 8` in the input.

## What you should get

GFN2-xTB, ALPB ethanol. Barrier and reaction energy are electronic energies in kJ/mol; k is the rate constant of the step at 298.15 K.

| Step | Barrier | Reaction energy | Imaginary mode (cm-1) | k (1/s) |
|---|---|---|---|---|
| `int_01-pd_01` | 239.8 | 54.1 | -502 | 8.7e-27 |
| `rs_03-int_01` | 70.1 | -94.5 | -1456 | 5.2e+01 |
| `rs_05-int_01` | 63.3 | -94.2 | -1456 | 6.1e+02 |

Paths, from `report/summary.txt`:

```
  1. rs_05 -> int_01 -> pd_01: complete, all TS confirmed; highest TS 141.7 kJ/mol in int_01-pd_01
```

Your numbers will be close to these but not always equal: on another computer the search can find other starting shapes, so numbers such as
rs_02 can change and a step can have a somewhat different barrier. This comparison was not yet made on other computers. Compare the molecules (SMILES in `structures/states.csv`), not the numbers.

`expected_output` is a real run of 28 December 2026 (code: commit 700547c). Only folder and computer names were removed. Large working files
(`details`, the step-by-step files of each path) are left out. These are GFN2-xTB results to test the program, not reference data.
