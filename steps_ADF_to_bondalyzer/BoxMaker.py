#!/usr/bin/env python3
"""BoxMaker command line entry point.

Fit a padded box, aligned with user-supplied directions ``v1, v2, v3``, around a
subset of the atoms of an ADF/AMS ``.run`` file, and report the box origin in the
native ``xyz`` frame together with the three edge lengths.

Usage::

    python BoxMaker.py <path-to-.run> <path-to-densfsetup> [--output PATH]

Example ``densfsetup``::

    atom list = B23, C26
    v1 = 1 0 0
    v2 = 0 1 0
    v3 = 0 0 1
    pad = 1.0

See ``boxmaker/README.md`` for the token grammar and the output format.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python steps_ADF_to_bondalyzer/BoxMaker.py` from anywhere in the repo.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from boxmaker.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
