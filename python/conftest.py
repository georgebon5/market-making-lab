"""Top-level conftest.py for the market-making-lab project.

Ensures the python/ directory is on sys.path so that test modules
can import scripts directly (e.g. from bootstrap import bootstrap_ci)
without needing explicit sys.path manipulation in every test file.
"""
from __future__ import annotations

import pathlib
import sys

# Add the python/ directory to sys.path for all test modules
_python_dir = pathlib.Path(__file__).parent / "python"
if str(_python_dir) not in sys.path:
    sys.path.insert(0, str(_python_dir))
