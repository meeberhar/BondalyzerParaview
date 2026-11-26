"""Shared fixtures for the boxmaker tests.

The ``boxmaker`` package lives in ``steps_ADF_to_bondalyzer``, which is not an
installed distribution, so the directory is put on ``sys.path`` here.

Real ``.run`` decks are git-ignored in this repository, so the primary fixture is
a small synthetic deck written to ``tmp_path`` with a ``.deck`` extension.  The
checked-out ``Arwen_TS.run`` is used for the integration tests when present, and
skipped when it is not.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

STEPS_DIR = Path(__file__).resolve().parent.parent
if str(STEPS_DIR) not in sys.path:
    sys.path.insert(0, str(STEPS_DIR))

__all__ = ["MINI_DECK", "MINI_SETUP", "arwen_deck", "mini_deck", "mini_setup"]

#: A four-atom AMS deck in the shape a real ``.run`` file has.
#:
#: Atom indices (1-based, order of appearance): 1 C (0,0,0), 2 C (1,0,0),
#: 3 O (1,2,0), 4 H (-1,-1,2).
MINI_DECK = """#!/bin/sh

"$AMSBIN/ams" << eor

Task SinglePoint
System
    Atoms
        C 0.0 0.0 0.0
        C 1.0 0.0 0.0
        O 1.0 2.0 0.0
        H -1.0 -1.0 2.0
    End
    BondOrders
        1 2 1.0
        2 3 2.0
    End
End

Engine ADF
    Basis
        Type TZP
        Core None
    End
    XC
        GGA PBE
    End
EndEngine
eor
"""


@pytest.fixture
def mini_deck(tmp_path: Path) -> Path:
    """Write :data:`MINI_DECK` to a temporary file and return its path."""
    path = tmp_path / "mini.deck"
    path.write_text(MINI_DECK, encoding="utf-8")
    return path


#: A densfsetup parameter file selecting the bonded C pair of :data:`MINI_DECK`.
MINI_SETUP = """atom list = C1, C2
v1 = 1 0 0
v2 = 0 1 0
v3 = 0 0 1
pad = 1.0
"""


@pytest.fixture
def mini_setup(tmp_path: Path) -> Path:
    """Write :data:`MINI_SETUP` to a temporary file and return its path."""
    path = tmp_path / "mini.text"
    path.write_text(MINI_SETUP, encoding="utf-8")
    return path


def _find_arwen() -> Path | None:
    """Return the path of the real ``Arwen_TS.run`` deck, or ``None`` if absent.

    ``BOXMAKER_ARWEN_RUN`` overrides the default location.
    """
    override = os.environ.get("BOXMAKER_ARWEN_RUN")
    path = Path(override) if override else STEPS_DIR / "Arwen" / "Arwen_TS.run"
    return path if path.is_file() else None


@pytest.fixture
def arwen_deck() -> Path:
    """The real 33-atom transition-state deck, skipping when it is unavailable.

    The file is git-ignored, so the integration tests are skipped on a fresh
    clone rather than failing.
    """
    path = _find_arwen()
    if path is None:
        pytest.skip(
            "Arwen_TS.run not available (set BOXMAKER_ARWEN_RUN to point at it)"
        )
    return path
