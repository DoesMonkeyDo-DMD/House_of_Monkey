# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Ananda Thongyu
"""House of Monkey: Baboon (products, CI-NEB), Caesar (explicit solvent), Hanuman (rates)."""
import os
from pathlib import Path
import sys

# OpenMM on Windows remembers the folder it was installed in. This lets the library folder be moved.
_openmm = Path(sys.prefix)/"Library"/"lib"
if sys.platform == "win32" and (_openmm/"OpenMM.dll").is_file():
    os.add_dll_directory(str(_openmm))
    os.environ.setdefault("OPENMM_PLUGIN_DIR", str(_openmm/"plugins"))
