#!/usr/bin/env python
"""Generate the deterministic synthetic video-analytics event corpus."""

from __future__ import annotations

import _bootstrap  # noqa: F401  (sys.path side effect)
from sentinel.cli import main

if __name__ == "__main__":
    main(["generate"])
