"""Tests for :mod:`boxmaker.atoms`."""

from __future__ import annotations

from pathlib import Path

import pytest
from boxmaker.atoms import (
    AtomSelection,
    AtomSelectionError,
    parse_atom_list,
    resolve_atoms,
)
from boxmaker.runfile import RunfileGeometry, parse_runfile


@pytest.fixture
def geometry(mini_deck: Path) -> RunfileGeometry:
    """The four-atom mini deck: 1 C, 2 C, 3 O, 4 H."""
    return parse_runfile(mini_deck)


def test_single_index_without_element(geometry: RunfileGeometry) -> None:
    """A bare number addresses one atom and does not check the element."""
    selection = parse_atom_list("2", geometry)
    assert selection.indices == (2,)
    assert selection.labels == ("C2",)


def test_element_and_index_match(geometry: RunfileGeometry) -> None:
    """A matching symbol+index token selects the atom."""
    assert parse_atom_list("O3", geometry).indices == (3,)
    assert parse_atom_list("o3", geometry).indices == (3,)


def test_element_index_mismatch_is_an_error(geometry: RunfileGeometry) -> None:
    """The element symbol is a real cross-check, not decoration."""
    with pytest.raises(AtomSelectionError, match="index 3 is O in mini.deck, not C"):
        parse_atom_list("C3", geometry)


def test_range_is_inclusive_and_ascending(geometry: RunfileGeometry) -> None:
    """``1-3`` selects 1, 2 and 3."""
    assert parse_atom_list("1-3", geometry).indices == (1, 2, 3)


def test_range_may_be_written_in_reverse(geometry: RunfileGeometry) -> None:
    """``3-1`` selects the same atoms as ``1-3``."""
    assert parse_atom_list("3-1", geometry).indices == (1, 2, 3)


def test_symbol_qualified_range_checks_every_member(
    geometry: RunfileGeometry,
) -> None:
    """``C1-2`` is fine, ``C1-3`` fails on the oxygen at index 3."""
    assert parse_atom_list("C1-2", geometry).indices == (1, 2)
    with pytest.raises(AtomSelectionError, match="index 3 is O"):
        parse_atom_list("C1-3", geometry)


def test_bare_element_selects_all_of_that_element(geometry: RunfileGeometry) -> None:
    """``C`` selects both carbons."""
    assert parse_atom_list("C", geometry).indices == (1, 2)


def test_all_selects_every_atom(geometry: RunfileGeometry) -> None:
    """``all`` selects the whole file."""
    assert parse_atom_list("all", geometry).indices == (1, 2, 3, 4)
    assert parse_atom_list("ALL", geometry).indices == (1, 2, 3, 4)


def test_exclusion_removes_atoms(geometry: RunfileGeometry) -> None:
    """``!`` tokens remove atoms from the inclusions."""
    assert parse_atom_list("all !1-3", geometry).indices == (4,)
    assert parse_atom_list("1-4 !2 !4", geometry).indices == (1, 3)


def test_exclusion_of_single_index(geometry: RunfileGeometry) -> None:
    """A single excluded index is honoured."""
    assert parse_atom_list("2-4 !3", geometry).indices == (2, 4)


def test_duplicates_collapse_and_order_is_sorted(geometry: RunfileGeometry) -> None:
    """Repeated indices appear once, and the result is sorted by index."""
    selection = parse_atom_list("4, 2, 2, C2, 1-1", geometry)
    assert selection.indices == (1, 2, 4)


def test_mixed_token_forms(geometry: RunfileGeometry) -> None:
    """Indices, ranges, symbols and element keywords mix freely."""
    assert parse_atom_list("1, O3, 2-2, H", geometry).indices == (1, 2, 3, 4)


def test_separators_may_be_spaces_commas_or_semis(geometry: RunfileGeometry) -> None:
    """Whitespace, commas and semicolons all separate tokens."""
    for expression in ("1 2", "1,2", "1; 2", "1 , 2"):
        assert parse_atom_list(expression, geometry).indices == (1, 2), expression


def test_index_zero_is_rejected(geometry: RunfileGeometry) -> None:
    """Indices are 1-based; 0 is an error, not a wrap-around."""
    with pytest.raises(AtomSelectionError, match="1-based"):
        parse_atom_list("0", geometry)


def test_index_beyond_file_is_rejected(geometry: RunfileGeometry) -> None:
    """An index past the last atom reports the file's atom count."""
    with pytest.raises(AtomSelectionError, match="beyond the last atom"):
        parse_atom_list("5", geometry)


def test_range_beyond_file_is_rejected(geometry: RunfileGeometry) -> None:
    """Ranges are bounds-checked at both ends."""
    with pytest.raises(AtomSelectionError, match="beyond the last atom"):
        parse_atom_list("3-9", geometry)


def test_unknown_element_symbol_is_rejected(geometry: RunfileGeometry) -> None:
    """A token that is not an element and not a number is an error."""
    with pytest.raises(AtomSelectionError, match="not a known element"):
        parse_atom_list("Zz3", geometry)


def test_garbage_token_is_rejected(geometry: RunfileGeometry) -> None:
    """Unparseable tokens name the offending token."""
    with pytest.raises(AtomSelectionError, match="unrecognised atom token"):
        parse_atom_list("x=y", geometry)


def test_empty_expression_is_rejected(geometry: RunfileGeometry) -> None:
    """An empty atom list is an error."""
    for expression in ("", "   ", ",,"):
        with pytest.raises(AtomSelectionError, match="empty"):
            parse_atom_list(expression, geometry)


def test_full_exclusion_is_rejected(geometry: RunfileGeometry) -> None:
    """Selecting nothing is an error, with both lists in the message."""
    with pytest.raises(AtomSelectionError, match="selected no atoms"):
        parse_atom_list("1-2 !1-2", geometry)


def test_element_with_no_match_is_noted(geometry: RunfileGeometry) -> None:
    """An element keyword that matches nothing is a note, not a silent success."""
    with pytest.raises(AtomSelectionError, match="selected no atoms"):
        parse_atom_list("B", geometry)
    # Combined with a real inclusion, the empty element is a note only.
    result = parse_atom_list("2, B", geometry)
    assert result.indices == (2,)
    assert any("matches no atom" in note for note in result.notes)


def test_useless_exclusion_is_noted(geometry: RunfileGeometry) -> None:
    """Excluding an atom that was never selected is reported, not fatal."""
    selection = parse_atom_list("1 !4", geometry)
    assert selection.indices == (1,)
    assert any("did not match any selected atom" in note for note in selection.notes)


def test_selection_metadata(geometry: RunfileGeometry) -> None:
    """The selection keeps the inclusion/exclusion history for reporting."""
    selection = parse_atom_list("all !1", geometry)
    assert isinstance(selection, AtomSelection)
    assert len(selection) == 3
    assert selection.excluded == (1,)
    assert selection.included == (1, 2, 3, 4)
    assert [atom.symbol for atom in selection.atoms] == ["C", "O", "H"]


def test_resolve_atoms_wrapper(geometry: RunfileGeometry) -> None:
    """The convenience wrapper returns the sorted atoms."""
    atoms = resolve_atoms("3, 1", geometry)
    assert [atom.index for atom in atoms] == [1, 3]


def test_real_deck_boron_and_carbons(arwen_deck: Path) -> None:
    """On the real deck, B23 is the boron and the C tokens resolve."""
    real = parse_runfile(arwen_deck)
    assert parse_atom_list("B23", real).labels == ("B23",)
    assert parse_atom_list("B", real).indices == (23,)
    # The request's example "B25" is an H on the real file: rejected.
    with pytest.raises(AtomSelectionError, match="index 25 is H in"):
        parse_atom_list("B25", real)
    assert len(parse_atom_list("all", real).indices) == 33
