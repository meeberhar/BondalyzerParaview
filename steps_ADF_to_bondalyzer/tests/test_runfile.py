"""Tests for :mod:`boxmaker.runfile`."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from boxmaker.runfile import (
    Atom,
    RunfileError,
    parse_atoms,
    parse_runfile,
    strip_comment,
)


def test_mini_deck_reads_all_atoms_in_order(mini_deck: Path) -> None:
    """The four geometry lines become indices 1..4 in file order."""
    geometry = parse_runfile(mini_deck)
    assert [atom.index for atom in geometry.atoms] == [1, 2, 3, 4]
    assert [atom.symbol for atom in geometry.atoms] == ["C", "C", "O", "H"]
    assert geometry.units == "angstrom"


def test_coordinates_are_parsed(mini_deck: Path) -> None:
    """Each atom carries its three coordinates."""
    atoms = parse_atoms(mini_deck)
    assert atoms[0].xyz == (0.0, 0.0, 0.0)
    assert atoms[2].xyz == (1.0, 2.0, 0.0)
    assert atoms[3].xyz == (-1.0, -1.0, 2.0)


def test_heredoc_and_engine_blocks_are_ignored(mini_deck: Path) -> None:
    """Shell lines, Task, Engine ADF and BondOrders do not produce atoms."""
    geometry = parse_runfile(mini_deck)
    assert len(geometry.atoms) == 4
    # BondOrders rows are numeric pairs, not element symbols.
    assert all(atom.symbol in {"C", "O", "H"} for atom in geometry.atoms)


def test_atom_line_numbers_are_reported(mini_deck: Path) -> None:
    """The source line of each atom is recorded for diagnostics."""
    atoms = parse_atoms(mini_deck)
    assert atoms[0].line == 8
    assert atoms[3].line == 11


def test_by_index_and_out_of_range(mini_deck: Path) -> None:
    """``by_index`` is 1-based and rejects indices outside the file."""
    geometry = parse_runfile(mini_deck)
    assert geometry.by_index(1).symbol == "C"
    assert geometry.by_index(4).symbol == "H"
    with pytest.raises(IndexError):
        geometry.by_index(0)
    with pytest.raises(IndexError):
        geometry.by_index(5)


def test_label_property(mini_deck: Path) -> None:
    """``Atom.label`` renders the ``Symbol+Index`` form."""
    assert parse_runfile(mini_deck).by_index(3).label == "O3"


def test_missing_file_raises_runfile_error(tmp_path: Path) -> None:
    """A nonexistent path is reported as a ``RunfileError``, not an ``OSError``."""
    with pytest.raises(RunfileError, match="cannot read"):
        parse_runfile(tmp_path / "nope.run")


def test_file_without_atoms_block_raises(tmp_path: Path) -> None:
    """A deck with no geometry section is rejected with a helpful message."""
    path = tmp_path / "bare.deck"
    path.write_text(
        "Task SinglePoint\nEngine ADF\n  Basis\n    Type TZP\n  End\nEndEngine\n"
    )
    with pytest.raises(RunfileError, match="no 'Atoms'"):
        parse_runfile(path)


def test_empty_atoms_block_raises(tmp_path: Path) -> None:
    """An ``Atoms`` block with no usable lines is an error."""
    path = tmp_path / "empty.deck"
    path.write_text("System\n  Atoms\n  End\nEnd\n")
    with pytest.raises(RunfileError, match="no usable"):
        parse_runfile(path)


def test_malformed_coordinate_raises(tmp_path: Path) -> None:
    """An element symbol with non-numeric coordinates is a hard error."""
    path = tmp_path / "bad.deck"
    path.write_text("System\n Atoms\n  C 1.0 abc 3.0\n End\nEnd\n")
    with pytest.raises(RunfileError, match="expected 'Symbol X Y Z'"):
        parse_runfile(path)


def test_nested_end_does_not_truncate_atoms(tmp_path: Path) -> None:
    """A nested block inside ``Atoms`` cannot close the geometry early."""
    text = (
        "System\n"
        "  Atoms\n"
        "    C 0 0 0\n"
        "    Fragment\n"
        "      H 1 1 1\n"
        "    End\n"
        "    O 2 2 2\n"
        "  End\n"
        "End\n"
    )
    path = tmp_path / "nested.deck"
    path.write_text(text)
    atoms = parse_atoms(path)
    assert [atom.symbol for atom in atoms] == ["C", "H", "O"]


def test_bohr_units_are_refused(tmp_path: Path) -> None:
    """Bohr coordinates are rejected rather than silently mis-scaled."""
    text = "System\n  Units\n    length bohr\n  End\n  Atoms\n    C 0 0 0\n  End\nEnd\n"
    path = tmp_path / "bohr.deck"
    path.write_text(text)
    with pytest.raises(RunfileError, match="bohr"):
        parse_runfile(path)


def test_angstrom_units_block_is_accepted(tmp_path: Path) -> None:
    """An explicit angstrom ``Units`` block is fine and adds no note."""
    text = (
        "System\n"
        "  Units\n"
        "    length Angstrom\n"
        "  End\n"
        "  Atoms\n"
        "    C 0 0 0\n"
        "  End\n"
        "End\n"
    )
    path = tmp_path / "aa.deck"
    path.write_text(text)
    geometry = parse_runfile(path)
    assert geometry.units == "angstrom"
    assert not any("Units block" in note for note in geometry.notes)


def test_multiple_atoms_blocks_use_first_and_note(tmp_path: Path) -> None:
    """A second geometry block is ignored, with a note explaining it."""
    text = "System\n  Atoms\n    C 0 0 0\n  End\n  Atoms\n    H 9 9 9\n  End\nEnd\n"
    path = tmp_path / "two.deck"
    path.write_text(text)
    geometry = parse_runfile(path)
    assert [atom.symbol for atom in geometry.atoms] == ["C"]
    assert any("2 Atoms blocks" in note for note in geometry.notes)


def test_atoms_without_system_is_noted(tmp_path: Path) -> None:
    """A bare ``Atoms`` block parses, and the missing ``System`` is noted."""
    path = tmp_path / "bare_atoms.deck"
    path.write_text("Atoms\n  C 0 0 0\nEnd\n")
    geometry = parse_runfile(path)
    assert len(geometry.atoms) == 1
    assert any("no System block" in note for note in geometry.notes)


def test_comments_and_blank_lines_are_skipped(tmp_path: Path) -> None:
    """``#`` comments and blank lines inside the block do not become atoms."""
    text = "System\n  Atoms\n\n    C 0 0 0   # carbon\n\n    H 1 1 1\n  End\nEnd\n"
    path = tmp_path / "comments.deck"
    path.write_text(text)
    assert [atom.symbol for atom in parse_atoms(path)] == ["C", "H"]


def test_extra_columns_after_z_are_ignored(tmp_path: Path) -> None:
    """Trailing fields (labels, charges) do not disturb the coordinate parse."""
    path = tmp_path / "extra.deck"
    path.write_text("System\n Atoms\n  C 1 2 3 mylabel 0.5\n End\nEnd\n")
    assert parse_atoms(path)[0].xyz == (1.0, 2.0, 3.0)


def test_strip_comment_helper() -> None:
    """``strip_comment`` trims both comment markers and whitespace."""
    assert strip_comment("  C 0 0 0 # note") == "C 0 0 0"
    assert strip_comment("  C 0 0 0 ! note") == "C 0 0 0"
    assert strip_comment("   ") == ""


def test_real_arwen_deck_geometry(arwen_deck: Path) -> None:
    """The real 33-atom transition-state deck parses with the expected numbering."""
    geometry = parse_runfile(arwen_deck)
    assert len(geometry.atoms) == 33
    assert geometry.units == "angstrom"
    counts = {symbol: 0 for symbol in ("C", "H", "B")}
    for atom in geometry.atoms:
        counts[atom.symbol] += 1
    assert counts == {"C": 11, "H": 21, "B": 1}
    # The single boron is index 23, on line 30 (index = line - 7).
    boron = [atom for atom in geometry.atoms if atom.symbol == "B"]
    assert [atom.index for atom in boron] == [23]
    assert boron[0].line == 30
    # Index 26 is the carbon at the origin.
    assert geometry.by_index(26).symbol == "C"
    assert geometry.by_index(26).xyz == (0.0, 0.0, 0.0)


def test_real_arwen_deck_tolerant_number_forms(arwen_deck: Path) -> None:
    """Exponent notation and ``-0.0`` from the real deck parse correctly."""
    geometry = parse_runfile(arwen_deck)
    boron = geometry.by_index(23)
    assert boron.xyz[0] == pytest.approx(-2.220446049250313e-16)
    assert boron.xyz[2] == 0.0  # -0.0 normalises to zero
    assert geometry.by_index(1).xyz[0] == pytest.approx(-2.793851321688326)


def test_atom_is_an_immutable_value_object(mini_deck: Path) -> None:
    """Atoms are frozen, compare by value, and are hashable."""
    atoms = parse_atoms(mini_deck)
    atom = atoms[0]
    assert isinstance(atom, Atom)
    assert atom == atoms[0]
    assert len({atom, atoms[0], atoms[1]}) == 2
    with pytest.raises(FrozenInstanceError):
        atom.index = 99  # type: ignore[misc]
