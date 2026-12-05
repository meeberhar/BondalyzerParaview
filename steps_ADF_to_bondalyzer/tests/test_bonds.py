"""Tests for :mod:`boxviewer.bonds`."""

from __future__ import annotations

from pathlib import Path

import pytest
from boxmaker.runfile import Atom, parse_runfile
from conftest import find_arwen_deck
from boxviewer.bonds import detect_bonds, parse_bond_orders, resolve_bonds


def make_atom(index: int, symbol: str, x: float, y: float, z: float) -> Atom:
    """Build an atom for the tests."""
    return Atom(index=index, symbol=symbol, xyz=(x, y, z), line=index + 7)


# ------------------------------------------------------------------ file block


def test_mini_deck_bond_block_is_parsed() -> None:
    """The mini deck's BondOrders rows become index pairs."""
    text = (
        "System\n"
        "  Atoms\n"
        "    C 0 0 0\n    C 1 0 0\n    O 1 2 0\n    H -1 -1 2\n"
        "  End\n"
        "  BondOrders\n"
        "    1 2 1.0\n    2 3 2.0\n"
        "  End\n"
        "End\n"
    )
    assert parse_bond_orders(text, atom_count=4) == [(1, 2), (2, 3)]


def test_missing_block_returns_empty() -> None:
    """A deck without a bond block yields no bonds from the file."""
    text = "System\n  Atoms\n    C 0 0 0\n  End\nEnd\n"
    assert parse_bond_orders(text, atom_count=1) == []


def test_out_of_range_and_self_pairs_are_ignored() -> None:
    """Rows referencing atoms the geometry does not have are dropped."""
    text = (
        "BondOrders\n"
        "  1 2 1.0\n"
        "  1 9 1.0\n"  # index 9 beyond a 2-atom file
        "  3 3 1.0\n"  # self pair
        "  x y z\n"  # non-numeric
        "  2 1 1.0\n"  # duplicate of (1, 2), reversed
        "End\n"
    )
    assert parse_bond_orders(text, atom_count=2) == [(1, 2)]


def test_two_field_rows_are_accepted() -> None:
    """Rows without a bond order are valid."""
    text = "Bonds\n  1 2\n  2 3\nEnd\n"
    assert parse_bond_orders(text, atom_count=3) == [(1, 2), (2, 3)]


def test_nested_end_does_not_truncate_block() -> None:
    """A nested block inside BondOrders does not end the scan early."""
    text = "BondOrders\n  1 2 1.0\n  Flags\n    9 9 9\n  End\n  2 3 1.0\nEnd\n"
    assert parse_bond_orders(text, atom_count=3) == [(1, 2), (2, 3)]


# ------------------------------------------------------------------- geometric


def test_geometric_detection_finds_bonded_pair() -> None:
    """A C-H pair at 1.09 A is bonded; a distant pair is not."""
    close = (make_atom(1, "C", 0.0, 0.0, 0.0), make_atom(2, "H", 1.09, 0.0, 0.0))
    assert detect_bonds(close) == [(1, 2)]
    far = (make_atom(1, "C", 0.0, 0.0, 0.0), make_atom(2, "H", 3.0, 0.0, 0.0))
    assert detect_bonds(far) == []


def test_geometric_detection_uses_covalent_radii() -> None:
    """The cutoff scales with the elements: H-H at 1.6 A is not bonded
    (cutoff 1.15*0.62 = 0.713), K-Cs at 5.9 A is bonded
    (cutoff 1.15*(2.03+2.44) = 5.14 -> 5.9 is beyond, so not bonded;
    at 5.0 A it is bonded)."""
    hh = (make_atom(1, "H", 0, 0, 0), make_atom(2, "H", 1.6, 0, 0))
    assert detect_bonds(hh) == []
    heavy_bonded = (make_atom(1, "K", 0, 0, 0), make_atom(2, "Cs", 5.0, 0, 0))
    assert detect_bonds(heavy_bonded) == [(1, 2)]
    heavy_far = (make_atom(1, "K", 0, 0, 0), make_atom(2, "Cs", 5.9, 0, 0))
    assert detect_bonds(heavy_far) == []


def test_geometric_returns_sorted_unique_pairs() -> None:
    """Pairs are (i, j) with i < j, sorted by index."""
    atoms = (
        make_atom(3, "H", 1.09, 0.0, 0.0),
        make_atom(1, "C", 0.0, 0.0, 0.0),
        make_atom(2, "H", 0.0, 1.09, 0.0),
    )
    assert detect_bonds(atoms) == [(1, 2), (1, 3)]


# -------------------------------------------------------------------- resolve


def test_resolve_prefers_file_block(mini_deck: Path) -> None:
    """With a BondOrders block present, its list wins over geometry."""
    geometry = parse_runfile(mini_deck)
    bonds, source = resolve_bonds(geometry)
    assert source == "file"
    assert bonds == [(1, 2), (2, 3)]


def test_resolve_falls_back_to_geometry(tmp_path: Path) -> None:
    """Without a bond block, bonds come from distances."""
    text = "System\n  Atoms\n    C 0 0 0\n    H 1.09 0 0\n  End\nEnd\n"
    path = tmp_path / "nobonds.deck"
    path.write_text(text, encoding="utf-8")
    geometry = parse_runfile(path)
    bonds, source = resolve_bonds(geometry)
    assert source == "geometric"
    assert bonds == [(1, 2)]


def test_resolve_trusts_empty_file_block(tmp_path: Path) -> None:
    """An empty BondOrders block is trusted (no bonds), not overridden."""
    text = "System\n  Atoms\n    C 0 0 0\n    H 1.09 0 0\n  End\n  BondOrders\n  End\nEnd\n"
    path = tmp_path / "emptyblock.deck"
    path.write_text(text, encoding="utf-8")
    geometry = parse_runfile(path)
    bonds, source = resolve_bonds(geometry)
    assert source == "file"
    assert bonds == []


@pytest.mark.skipif(
    find_arwen_deck() is None,
    reason="Arwen_TS.run not available (reserve it in tests/fixtures/ "
    "or set BOXMAKER_ARWEN_RUN)",
)
def test_real_arwen_deck_bonds(arwen_deck: Path) -> None:
    """The real deck's 33 BondOrders rows all resolve in range."""
    geometry = parse_runfile(arwen_deck)
    bonds, source = resolve_bonds(geometry)
    assert source == "file"
    assert len(bonds) == 33
    assert all(1 <= i <= 33 and 1 <= j <= 33 and i < j for i, j in bonds)
    assert (1, 2) in bonds  # C1-C2 from the file
