#!/usr/bin/env python
"""Run the evaluation harness and write data/eval/results.{json,md}."""

from __future__ import annotations

import _bootstrap  # noqa: F401
from sentinel.cli import main

if __name__ == "__main__":
    main(["eval"])
