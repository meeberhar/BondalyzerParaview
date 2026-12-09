"""Unit tests for the atom lookup in :mod:`gba_topology2.src.sphere_viewer`.

``extract_atom_sphere_mesh`` is the single place a ``.plt`` is asked for one
atom's sphere. It used to assume every atom of a molecule had a zone, so a
partially analysed dataset died with

    RuntimeError: Could not find AtomSphereData for Atom #1 in .../arwen.plt

and a zone whose ``Aux AtomNumber`` was missing was silently relabelled atom 1.
Both behaviours are pinned here against the committed two-sphere fixture, which
has atoms 4 and 26 and deliberately no atom 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gba_topology2.src.data_paths import fixture_path, require_fixture
from gba_topology2.src.sphere_viewer import (
    _format_available_atoms,
    extract_atom_sphere_mesh,
)

GAP_FIXTURE = fixture_path("plt", "arwen_atoms4_26_spheres.plt")
ATOMS_ONLY_FIXTURE = fixture_path("plt", "arwen_atoms_only.plt")


# ---------------------------------------------------------------------------
# The available-atoms formatter
# ---------------------------------------------------------------------------


def test_available_atoms_sort_by_number_not_alphabetically() -> None:
    """``C10`` must not precede ``C4`` in a list a human reads to pick an atom."""
    found = [(10, "C"), (4, "C"), (26, "H"), (8, "C")]

    assert _format_available_atoms(found) == "C4, C8, C10, H26"


def test_available_atoms_of_an_empty_list_is_explicit() -> None:
    """An empty list says so; a blank string reads as a formatting bug."""
    assert _format_available_atoms([]) == "none"


def test_available_atoms_deduplicates_zones_of_one_atom() -> None:
    """An atom with several sphere zones is listed once."""
    assert _format_available_atoms([(4, "C"), (4, "C")]) == "C4"


# ---------------------------------------------------------------------------
# Extraction against the gap fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _require_gap_fixture() -> None:
    """A missing fixture is a repository bug, not a skipped test."""
    require_fixture("plt", "arwen_atoms4_26_spheres.plt")


def test_extraction_succeeds_for_an_analyzed_atom() -> None:
    """Atoms the file has data for still load, with correct identity."""
    sphere_poly, field_items, atom_info = extract_atom_sphere_mesh(
        str(GAP_FIXTURE), target_atom_num=4
    )

    assert sphere_poly.GetNumberOfPoints() > 0
    assert atom_info["atom_number"] == 4
    assert atom_info["atom_symbol"] == "C"
    assert atom_info["atom_name"] == "C4"
    assert field_items, "a sphere mesh must expose at least one condensed field"


def test_extraction_of_a_second_atom_is_independent() -> None:
    """The H26 sphere is a different atom, not a copy of C4."""
    _, _, h26 = extract_atom_sphere_mesh(str(GAP_FIXTURE), target_atom_num=26)
    _, _, c4 = extract_atom_sphere_mesh(str(GAP_FIXTURE), target_atom_num=4)

    assert h26["atom_name"] == "H26"
    assert h26["atom_symbol"] == "H"
    assert h26["sphere_radius"] != pytest.approx(c4["sphere_radius"])


def test_extraction_of_an_unanalyzed_atom_names_the_available_atoms() -> None:
    """The arwen failure must be self-diagnosing: say what IS available.

    Atom 1 is the exact case that killed the viewer on ``arwen.plt``.
    """
    with pytest.raises(RuntimeError) as excinfo:
        extract_atom_sphere_mesh(str(GAP_FIXTURE), target_atom_num=1)

    message = str(excinfo.value)
    assert "Atom #1 has no AtomSphereData" in message
    assert "C4, H26" in message
    assert "Choose one of those atoms" in message


def test_extraction_of_an_out_of_range_atom_names_the_available_atoms() -> None:
    """An atom number past the end of the molecule gets the same guidance."""
    with pytest.raises(RuntimeError, match="C4, H26"):
        extract_atom_sphere_mesh(str(GAP_FIXTURE), target_atom_num=99)


def test_extraction_of_a_missing_file_raises_file_not_found(
    tmp_path: Path,
) -> None:
    """A typo in the path is reported as a missing file, not a missing atom."""
    with pytest.raises(FileNotFoundError, match="PLT file not found"):
        extract_atom_sphere_mesh(str(tmp_path / "absent.plt"), target_atom_num=1)


def test_extraction_from_an_unanalysed_molecule_says_so() -> None:
    """A file with no sphere zones must not claim atoms are available.

    ``arwen_atoms_only.plt`` declares the full 33-atom molecule and carries no
    ``AtomSphereData``: the message must distinguish "atom 1 is not analysed"
    from "nothing in this file is analysed".
    """
    require_fixture("plt", "arwen_atoms_only.plt")

    with pytest.raises(RuntimeError) as excinfo:
        extract_atom_sphere_mesh(str(ATOMS_ONLY_FIXTURE), target_atom_num=1)

    assert "no AtomSphereData zones at all" in str(excinfo.value)
