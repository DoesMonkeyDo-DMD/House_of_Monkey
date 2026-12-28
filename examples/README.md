# Examples

Each example has `input` (copy it to a new place first) and `expected_output` (real results). Start with 01.

| Example | Reaction | Baboon time, 8 slow cores |
|---|---|---|
| [`01_MVK_MeSH`](01_MVK_MeSH/README.md) | methyl vinyl ketone + methanethiol (Michael addition) | 3 min |
| [`03_MeCHO_MeNH2`](03_MeCHO_MeNH2/README.md) | acetaldehyde + methylamine (imine + water) | 1 min |
| [`05_PhOAc_MeNH2`](05_PhOAc_MeNH2/README.md) | phenyl acetate + methylamine (amide + phenol) | 3 min |
| [`08_MeONQ_PhNH2`](08_MeONQ_PhNH2/README.md) | 2-methoxy-1,4-naphthoquinone + aniline (aminoquinone + methanol) | 26 min |
| [`caesar_ethanol_box`](caesar_ethanol_box/README.md) | two molecules in ethanol, short test | under 1 min |

| File | Content |
|---|---|
| `report/summary.txt` | all results in words: read this first |
| `report/paths.csv`, `report/steps.csv` | the same as tables |
| `structures/` | all states, 01 = lowest energy |
| `neb/<step>/path.xyz`, `ts.xyz` | the path and the confirmed TS |
| `rates/<step>/kinetic.dat`, `thermo.dat` | rate constants and thermochemistry from Hanuman |
| `rates/<step>/*.freq.json` | frequencies |
| `baboon.out`, `02_rates.log` | everything that was printed |

**Take barriers and reaction energies from `rates`, not from `neb/neb.csv`.** `rates` starts from the relaxed shapes on both sides of the TS.
`neb.csv` uses the two ends of the path, which can be other shapes or not fully relaxed, so its numbers differ. The largest case is
`int_02-pd_01` in example 08: its path ends at a strained shape of `pd_01`, 187 kJ/mol above the relaxed one. `neb.csv` therefore gives a reverse
barrier of 76 kJ/mol, but the relaxed value is 255 kJ/mol. The TS itself is confirmed.
