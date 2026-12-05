"""Shared fixtures for the boxmaker tests.

The ``boxmaker`` package lives in ``steps_ADF_to_bondalyzer``, which is not an
installed distribution, so the directory is put on ``sys.path`` here.

Test inputs follow the repository rule: a test depends on files reserved in the
repository, never on the ephemeral research data in ``../Data``. The primary
fixture is therefore a small synthetic deck written to ``tmp_path`` with a
``.deck`` extension.

The real ``Arwen_TS.run`` deck is the one exception, and it is opt-in. It is not
in the repository (``*.run`` is git-ignored and the deck is not in ``../Data``
either), so the integration tests skip when it is absent. To run them, drop the
deck in ``tests/fixtures/`` (the reserved location) or point
``BOXMAKER_ARWEN_RUN`` at it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

STEPS_DIR = Path(__file__).resolve().parent.parent
if str(STEPS_DIR) not in sys.path:
    sys.path.insert(0, str(STEPS_DIR))

__all__ = [
    "MINI_DECK",
    "MINI_SETUP",
    "arwen_deck",
    "find_arwen_deck",
    "mini_deck",
    "mini_setup",
]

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


#: Directory where a real ``.run`` deck is reserved for the opt-in tests.
ARWEN_FIXTURE_DIR = STEPS_DIR / "tests" / "fixtures"

#: Environment variable that overrides the reserved deck location.
ARWEN_RUN_ENV = "BOXMAKER_ARWEN_RUN"


def find_arwen_deck() -> Path | None:
    """Return the path of the real ``Arwen_TS.run`` deck, or ``None`` if absent.

    Search order: the ``BOXMAKER_ARWEN_RUN`` override, then the reserved
    ``tests/fixtures/`` directory, then the historical ``Arwen/`` directory.

    Returns:
        The deck path when one exists, else ``None``.
    """
    override = os.environ.get(ARWEN_RUN_ENV, "").strip()
    if override:
        path = Path(override).expanduser()
        return path if path.is_file() else None

    for candidate in (
        ARWEN_FIXTURE_DIR / "Arwen_TS.run",
        STEPS_DIR / "Arwen" / "Arwen_TS.run",
    ):
        if candidate.is_file():
            return candidate
    return None


@pytest.fixture
def arwen_deck() -> Path:
    """The real 33-atom transition-state deck, skipping when it is unavailable.

    The deck is not stored in the repository, so the integration tests are
    skipped on a fresh clone rather than failing. The skip message names the
    directory to reserve it in and the variable that points at it.
    """
    path = find_arwen_deck()
    if path is None:
        pytest.skip(
            f"Arwen_TS.run not available: reserve it in {ARWEN_FIXTURE_DIR} "
            f"or set {ARWEN_RUN_ENV} to its path"
        )
    return path
