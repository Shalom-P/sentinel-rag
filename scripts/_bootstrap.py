"""Put ``src/`` on sys.path so the scripts run straight from a clone, with or
without ``pip install -e .``."""

from __future__ import annotations

import pathlib
import sys

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
