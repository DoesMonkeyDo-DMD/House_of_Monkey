#!/bin/bash
# AmberTools and Packmol for PARAM of Caesar, in ~/cage-tools, where Caesar looks for them. Linux or WSL, x86-64.
set -e
tools=$HOME/cage-tools
mm=$tools/mm/bin/micromamba
if [ -x "$tools/mamba/envs/amber/bin/tleap" ]; then echo "AmberTools is already there: $tools"; exit 0; fi
if [ ! -x "$mm" ]; then
  mkdir -p "$tools/mm/bin"
  curl -fL --retry 3 -o "$mm.new" https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64
  echo "73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d  $mm.new" | sha256sum -c - || { echo "The downloaded file is damaged or was changed. Nothing was installed."; exit 1; }
  chmod +x "$mm.new"
  mv "$mm.new" "$mm"
fi
MAMBA_ROOT_PREFIX=$tools/mamba "$mm" create -y --no-rc -n amber --override-channels -c conda-forge python=3.11 ambertools=26.0
[ -x "$tools/mamba/envs/amber/bin/packmol" ] && [ -x "$tools/mamba/envs/amber/bin/tleap" ] && echo "Ready: $tools"
