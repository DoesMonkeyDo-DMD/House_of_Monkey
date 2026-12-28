# Install and start House of Monkey

You need internet once, and about 3 GB of free space (3 GB more for AmberTools). No Python or conda is needed, and no administrator rights.

## Windows 10 or 11

1. Put the folder in a short place, for example `C:\House_of_Monkey`.
2. Double-click `install.cmd`. It downloads about 400 MB and makes the folder `library`.
3. At the end it says `Ready.`

```
monkey baboon job.inp --plan     check an input
monkey baboon job.inp            run it
monkey caesar job.inp
monkey hanuman job.inp
monkey check                     are the libraries there, and do they work?
```

Type these in a terminal in this folder (in PowerShell: `.\monkey`). From another folder, write the full path of `monkey`.

## Linux (x86-64, glibc 2.28 or newer)

```
bash install.sh
./monkey baboon job.inp
```

## For some jobs only

| Part | Needed for | How |
|---|---|---|
| AmberTools and Packmol | `PARAM` in Caesar (new boxes) | Linux, or Windows with WSL: `bash install/ambertools.sh`, started inside Linux or WSL |

A box made by `PARAM` can be copied to a computer without AmberTools.

## Good to know

- Everything is in the folder `library`. To remove it, delete the folder. You may move the whole program folder.
- An interrupted installation leaves an incomplete `library`: delete it and start again.
- Computers without internet: install on another one with the same system, then copy the whole folder.
- Old clusters (CentOS 6 or 7) are too old for the folder `library`. If the cluster has another Python with the packages of
  `install/linux.yml`, use that one: `HOM_PYTHON=/path/to/python ./monkey check`. Tested on CentOS 6.6 with a specially built Python.
- House of Monkey itself is free software under the GNU LGPL, version 3 or later (`LICENSE`, `COPYING`).
- The libraries are separate programs with their own licences (for example tblite, xtb and ASE: LGPL; RDKit: BSD).
