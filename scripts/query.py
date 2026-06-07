#!/usr/bin/env python
"""Ask the pipeline a question from the command line.

    python scripts/query.py "Summarize PPE violations at the loading dock on 2026-06-02"
    python scripts/query.py --agent "How many near-miss events in the forklift lane on 2026-06-03?"
"""

from __future__ import annotations

import sys

import _bootstrap  # noqa: F401
from sentinel.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "--agent":
        main(["agent", "--trace", *argv[1:]])
    else:
        main(["query", *argv])
