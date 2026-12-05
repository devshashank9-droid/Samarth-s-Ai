"""Trampoline launcher to run Samarth's AI Frontend from inside the frontend/ directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Change working directory to project root
ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure execution with project virtual environment if invoked by system python
venv_python = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
if venv_python.exists() and sys.executable.lower() != str(venv_python).lower():
    import subprocess
    sys.exit(subprocess.call([str(venv_python), str(ROOT_DIR / "run_frontend.py")] + sys.argv[1:]))

import run_frontend

if __name__ == "__main__":
    run_frontend.main()
