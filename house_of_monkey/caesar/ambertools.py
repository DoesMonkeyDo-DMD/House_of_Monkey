"""Where AmberTools and Packmol run: WSL, or this Linux computer. One command for both programs.

No setting is needed for tools in ~/cage-tools of the default WSL distribution and user, or on PATH.
"""
import os
import shutil

MISSING = 127   # exit code of the script when a program is not found
SETTINGS = ("Set CAESAR_AMBER_ENV to the environment that holds AmberTools and Packmol (a name, or its full path), "
            "CAESAR_MICROMAMBA to the micromamba program, and on Windows CAESAR_WSL_DISTRO and CAESAR_WSL_USER "
            "if it is not the default distribution and user.")

# $1 program, $2 folder, $3 micromamba, $4 environment
SCRIPT = r'''set -e
folder=$2
case "$folder" in
  [A-Za-z]:*|\\\\*) folder=$(wslpath -a "$folder");;
esac
mm=${3:-$HOME/cage-tools/mm/bin/micromamba}
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/cage-tools/mamba}"
case ${4:-amber} in
  /*) prefix=$4; pick=(-p "$4");;
  *) prefix=$MAMBA_ROOT_PREFIX/envs/${4:-amber}; pick=(-n "${4:-amber}");;
esac
# exec, not exit: the logout script of a login shell would replace the exit code
missing() { echo "Caesar: $1 not found in $prefix or on PATH" >&2; exec sh -c 'exit 127'; }
if [ "$1" = packmol ]; then
  tool=$prefix/bin/packmol
  [ -x "$tool" ] || tool=$(command -v packmol) || missing packmol
  cd "$folder"
  exec "$tool" < packmol.inp
elif [ "$1" = check ]; then
  [ -x "$prefix/bin/packmol" ] || command -v packmol >/dev/null || missing packmol
  if [ ! -x "$mm" ] || [ ! -x "$prefix/bin/tleap" ]; then
    command -v tleap >/dev/null && command -v antechamber >/dev/null || missing AmberTools
  fi
elif [ -x "$mm" ] && [ -x "$prefix/bin/tleap" ]; then
  exec "$mm" run "${pick[@]}" python house_of_monkey/caesar/amber.py "$folder"
elif command -v tleap >/dev/null && command -v antechamber >/dev/null; then
  exec python3 house_of_monkey/caesar/amber.py "$folder"
else
  missing AmberTools
fi
'''


def command(program, folder):
    """Command line for 'amber' (run it in the project root) or 'packmol' (packmol.inp in `folder`)."""
    start = []
    if shutil.which("wsl"):
        start = ["wsl"]
        for flag, variable in (("-d", "CAESAR_WSL_DISTRO"), ("-u", "CAESAR_WSL_USER")):
            if os.environ.get(variable):
                start += [flag, os.environ[variable]]
        start.append("--exec")
    elif os.name == "nt":
        raise FileNotFoundError("WSL is not installed; AmberTools and Packmol run inside it")
    return start+["bash", "-lc", SCRIPT, "cage", program, str(folder),
                  os.environ.get("CAESAR_MICROMAMBA", ""), os.environ.get("CAESAR_AMBER_ENV", "")]
