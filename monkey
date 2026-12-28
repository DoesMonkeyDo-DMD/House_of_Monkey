#!/bin/bash
# ./monkey baboon job.inp     ./monkey caesar job.inp     ./monkey hanuman job.inp     ./monkey check
# HOM_PYTHON=/path/to/python ./monkey ...     another Python that has the same libraries, for example on an old cluster
here=$(dirname "$(readlink -f "$0")")
python=${HOM_PYTHON:-$here/library/bin/python}
if [ -z "$HOM_PYTHON" ]; then
  glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
  if [ -n "$glibc" ] && [ "$(printf '%s\n' 2.28 "$glibc" | sort -V | head -n 1)" != 2.28 ]; then
    echo "This Linux is too old for the library folder: it has glibc $glibc, and 2.28 or newer is needed."
    echo "Use a newer computer, or a Python with the same libraries: HOM_PYTHON=/path/to/python ./monkey check"
    echo "See install/README.md."
    exit 1
  fi
fi
if [ ! -x "$python" ]; then
  if [ -n "$HOM_PYTHON" ]; then echo "HOM_PYTHON is not a program: $python"; else echo "The libraries are missing. Start install.sh first."; fi
  exit 1
fi
unset PYTHONHOME LD_LIBRARY_PATH
export PATH="$(dirname "$python"):$PATH" PYTHONPATH="$here" PYTHONNOUSERSITE=1
exec "$python" -m house_of_monkey "$@"
