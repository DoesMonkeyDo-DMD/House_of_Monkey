# House of Monkey

[![Release Status][release-badge]][release-link] [![License][license-badge]](LICENSE)
[![Platform][platform-badge]](install/README.md)

<img src="docs/logo.svg" alt="Cartoon monkey thinking about A + B" width="220" align="right">

House of Monkey is a computational chemistry software package that follows a chemical reaction from two molecules to reaction paths and
rates. It searches for the shapes of A and B together, the products they can form, the reaction paths (CI-NEB) with their transition
states, and the rate constants. Energies come from GFN2-xTB, in the gas phase or with the ALPB solvent model. It can also move A and B in a
box of solvent molecules with a classical force field.

House of Monkey is written in Python and runs on Windows and Linux. It has three programs with one version number:

- **Baboon**: shapes, products, reaction paths and transition states
- **Caesar**: A and B moving in a box of solvent molecules
- **Hanuman**: rate constants and equilibrium, also from ORCA and TURBOMOLE files

## Downloading House of Monkey

For end users, go to [Releases][release-link] and download one of the versioned packages:

- `House_of_Monkey-X.Y_windows.zip`: Windows, libraries included
- `House_of_Monkey-X.Y_linux.tar.gz`: Linux (glibc 2.28 or newer), libraries included
- `House_of_Monkey-X.Y.zip`: small, the installer downloads the libraries

To clone the source code:

```shell
git clone https://github.com/DoesMonkeyReallyNeed/House_of_Monkey.git
```

To clone a release version v*x.y*:

```shell
git clone -b vx.y https://github.com/DoesMonkeyReallyNeed/House_of_Monkey.git
```

## Install House of Monkey

Unpack the package in a short place, for example `C:\House_of_Monkey`. If there is no folder `library`, start `install.cmd` (Windows) or
`bash install.sh` (Linux). Then open a terminal in the folder:

```shell
monkey check
```

It must end with `Ready.` In PowerShell write `.\monkey`, on Linux `./monkey`. More: [installation instructions](install/README.md).

## First job

Copy the folder `examples/01_MVK_MeSH/input` to a new place, open a terminal there and write the full path of `monkey`:

```shell
monkey baboon 01_Baboon.inp
monkey rates Baboon_runs/<run>
```

GFN2-xTB barriers can be wrong by tens of kJ/mol. Read the [limits](docs/USER_GUIDE.md#limits-you-must-know) before you use the results.

## Links

- [User guide](docs/USER_GUIDE.md) with the first job, your own molecules and the result files
- [Keywords](docs/KEYWORDS.md) with descriptions of all the keywords for the input files
- [Examples](examples/README.md) with inputs and real results
- [Issues](https://github.com/DoesMonkeyReallyNeed/House_of_Monkey/issues) to report a problem or ask a question
- [Citation](CITATION.cff) if you use House of Monkey in your work
- [Author and acknowledgements](AUTHORS.md), with the code translated from DL-FIND

## Directory organization

- [`house_of_monkey`](./house_of_monkey): The source code
- [`docs`](./docs): The user guide and the keywords
- [`examples`](./examples): Inputs and expected results
- [`install`](./install): Installation help and lists of libraries

# House of Monkey for Windows: version 1.1

Not built, not published.

## The fixed release
v1.1 is the fixed release for v1.0, which gives a wrong G for linear molecules without a warning (user, 31 December).

## New
- A window (`open_window.cmd`): Baboon, Caesar, rates, structures in 3D, QM/MM NEB boxes, single point, Optimize, QM/MM OPT.
- Box NEB: the reactant and product ends are relaxed to ORCA TightOpt (5e-5 largest gradient with a solvent shell).
- Fixed since v1.0: see `.claude-notes/ACCEPTED_CHANGES.md` 1 to 13.

## Experimental (marked so in the window)
- QM/MM NEB page: no barrier and no rate from the box. Gate: one single point on one pair.
- QM/MM OPT: CHECK NOT YET PROVEN (control C in a 44 A box not finished).

## Not tested
- A real Optimize, NEB or shape check started with the window's buttons.
- Caesar Stop with real AmberTools (tried with `sleep`).
- A fresh install of a Windows package with the window.

House of Monkey is free software under the GNU LGPL, version 3 or later: [LICENSE](LICENSE), [COPYING](COPYING).

[license-badge]: https://img.shields.io/badge/license-LGPL--3.0--or--later-blue
[platform-badge]: https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey
[release-badge]: https://img.shields.io/github/v/release/DoesMonkeyReallyNeed/House_of_Monkey?include_prereleases&label=release&color=brightgreen
[release-link]: https://github.com/DoesMonkeyReallyNeed/House_of_Monkey/releases
