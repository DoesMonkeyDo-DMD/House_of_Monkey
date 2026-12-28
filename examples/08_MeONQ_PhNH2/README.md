# Example 08: 2-methoxy-1,4-naphthoquinone + aniline (aminoquinone + methanol)

In a copy of the folder `input`:

```
monkey baboon 01_Baboon.inp
monkey rates Baboon_runs/<run>
```

Time: 26 min for Baboon and 11 min for the rates, on 8 cores of a computer cluster (slow cores).
If you have fewer cores, change `nprocs 8` in the input.

## What you should get

GFN2-xTB, ALPB ethanol. Barrier and reaction energy are electronic energies in kJ/mol; k is the rate constant of the step at 298.15 K.

| Step | Barrier | Reaction energy | Imaginary mode (cm-1) | k (1/s) |
|---|---|---|---|---|
| `int_01-pd_02` | 223.4 | 43.7 | -1114 | 1.6e-23 |
| `int_02-int_03` | 262.3 | 16.1 | -2083 | 1.9e-31 |
| `int_02-int_03_try2` | 315.6 | 21.4 | -1326 | 3.2e-40 |
| `int_02-pd_01` | 286.3 | 31.3 | -1692 | 9.1e-35 |
| `int_03-int_04` | 165.2 | 8.5 | -133 | 1.6e-16 |
| `int_04-pd_03` | 187.5 | 28.5 | -308 | 4.8e-19 |
| `rs_03-int_01` | 112.3 | -51.6 | -1571 | 1.1e-05 |
| `rs_04-int_01` | 110.7 | -63.9 | -1514 | 5.5e-06 |
| `rs_07-int_04` | 128.2 | -34.3 | -1627 | 7.0e-10 |
| `rs_08-int_04` | 133.5 | -28.9 | -1622 | 2.2e-09 |
| `rs_12-int_04` | 128.2 | -34.2 | -1625 | 1.6e-09 |

Paths, from `report/summary.txt`:

```
  1. rs_04 -> int_01 -> pd_02: complete, all TS confirmed; highest TS 164.9 kJ/mol in int_01-pd_02
  2. rs_05 -> int_02 -> int_03 -> int_04 -> pd_03: incomplete, no TS for rs_05-int_02
  3. rs_05 -> int_02 -> pd_01: incomplete, no TS for rs_05-int_02
  4. rs_08 -> int_04 -> int_03 -> int_02 -> pd_01: complete, all TS confirmed; highest TS 239.1 kJ/mol in int_02-pd_01
  5. rs_08 -> int_04 -> pd_03: complete, all TS confirmed; highest TS 161.8 kJ/mol in int_04-pd_03
```

`rs_13-int_01` is confirmed by Baboon, which uses a fast check, but it has no rates: the strict check of `monkey rates` found that
its TS leads to another structure. The program refuses such a step. See `02_rates.log`.

Your numbers will be close to these but not always equal: on another computer the search can find other starting shapes, so numbers such as
rs_02 can change and a step can have a somewhat different barrier. This comparison was not yet made on other computers. Compare the molecules (SMILES in `structures/states.csv`), not the numbers.

`expected_output` is a real run of 28 December 2026 (code: commit 700547c). Only folder and computer names were removed. Large working files
(`details`, the step-by-step files of each path) are left out. These are GFN2-xTB results to test the program, not reference data.
