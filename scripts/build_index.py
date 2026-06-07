#!/usr/bin/env python
"""Build the index end-to-end and print the active backend configuration."""

from __future__ import annotations

import _bootstrap  # noqa: F401
from sentinel.cli import main

if __name__ == "__main__":
    main(["generate"])
    main(["info"])
