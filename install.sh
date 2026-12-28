#!/bin/bash
# Installs the libraries of House of Monkey into the folder "library" beside this file.
# Needs internet once: about 400 MB. Nothing outside this folder is changed. Linux x86-64 only.
set -e
cd "$(dirname "$(readlink -f "$0")")"
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
if [ -n "$HOM_PYTHON" ] || { [ -n "$glibc" ] && [ "$(printf '%s\n' 2.28 "$glibc" | sort -V | head -n 1)" != 2.28 ]; }; then
  exec bash ./monkey check        # nothing to install: checks HOM_PYTHON, or says that this Linux is too old
fi
if [ ! -f library/ready.txt ]; then
  if [ -e library ]; then echo "The folder \"library\" is not complete. Delete it and start install.sh again."; exit 1; fi
  url=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64
  mkdir -p install/download
  echo "Getting the installer micromamba ..."
  curl -fL --retry 3 -o install/download/micromamba "$url"
  echo "73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d  install/download/micromamba" | sha256sum -c - || { echo "The downloaded file is damaged or was changed. Nothing was installed."; exit 1; }
  chmod +x install/download/micromamba
  echo "Installing the libraries, this takes some minutes ..."
  MAMBA_ROOT_PREFIX=$PWD/install/download install/download/micromamba create -y --no-rc -p "$PWD/library" -f install/linux.yml
  echo complete > library/ready.txt
fi
bash ./monkey check
