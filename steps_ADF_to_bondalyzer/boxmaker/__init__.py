"""BoxMaker -- fit a padded, arbitrarily oriented box around a subset of atoms.

The package is a pure-geometry pipeline:

* :mod:`boxmaker.runfile` -- read atomic coordinates out of an ADF/AMS ``.run``
  input file.
* :mod:`boxmaker.setupfile` -- read the ``densfsetup`` parameter file.
* :mod:`boxmaker.atoms` -- resolve an atom-list expression to atoms.
* :mod:`boxmaker.box` -- project the subset into the user frame ``(v1, v2, v3)``
  and fit the box.
* :mod:`boxmaker.cli` -- command line front end, reporting and file output.

Nothing in this package talks to ADF, ``densf``, or any RKF file; it only
produces the box description that a later step turns into a grid.
"""

from __future__ import annotations

from boxmaker.atoms import AtomSelectionError, resolve_atoms
from boxmaker.box import Box, BoxGeometryError, compute_box, make_frame
from boxmaker.runfile import Atom, RunfileError, parse_runfile
from boxmaker.setupfile import Setup, SetupFileError, parse_setup

__all__ = [
    "Atom",
    "AtomSelectionError",
    "Box",
    "BoxGeometryError",
    "RunfileError",
    "Setup",
    "SetupFileError",
    "compute_box",
    "make_frame",
    "parse_runfile",
    "parse_setup",
    "resolve_atoms",
]
