# Example: solvent box with Caesar

Methyl vinyl ketone + methanethiol in a small box with 276 ethanol molecules. The two molecules are held, the solvent is optimized and
then moves for 500 steps of 1 fs. **A short test, not a scientific result.**

Without AmberTools, with the finished box, in a copy of the folder `input`:

```
monkey python -m house_of_monkey.caesar.dynamics ready_box/amber_00407bf049 --steps 500
```

This took 35 s on 2 cores. The result is a new folder `relax_...` inside `ready_box/amber_00407bf049`. The energies are not exactly the same
in each run, because the threads add numbers in a different order.

With AmberTools (`install/ambertools.sh`) you can build the box yourself: `monkey caesar Cage.inp`.

Left out of `expected_output`, because they are large: `state.xml`, `optimized_state.xml`, `system.xml`, `system-pos.xyz`.
