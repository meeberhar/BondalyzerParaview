"""Tests for :mod:`gba_topology2.src.molecule_model` (the inset's data source).

Two layers:

- **Unit**: :func:`parse_bond_name` and :func:`assign_atom_numbers` on
  synthetic inputs -- the numbering rules (bond-run, anchor, fallback) are
  pure arithmetic and fully enumerable.
- **Fixture**: :func:`read_molecule` on the committed
  ``tests/fixtures/plt/arwen_atoms_only.plt`` (the 33 atoms of arwen.plt,
  header + Atoms zones only). The full research file is NOT a test input;
  the numbering rules the full file exercises (bond-run) are covered by the
  synthetic unit tests with arwen's exact numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from gba_topology2.src.data_paths import require_fixture
from gba_topology2.src.molecule_model import (
    Molecule,
    MoleculeAtom,
    MoleculeBond,
    assign_atom_numbers,
    parse_bond_name,
    read_molecule,
)

ATOMS_ONLY_PLT = str(require_fixture("plt", "arwen_atoms_only.plt"))


def _atom(
    number: int, symbol: str = "C", pos: tuple[float, float, float] = (0, 0, 0)
) -> MoleculeAtom:
    return MoleculeAtom(
        atom_number=number,
        symbol=symbol,
        element_number=6,
        position=np.asarray(pos, dtype=np.float64),
        color_hex="#909090",
        analyzed=False,
    )


class TestParseBondName:
    def test_plain_bond(self) -> None:
        assert parse_bond_name("C9-H28") == (9, 28, True)

    def test_same_element_bond(self) -> None:
        assert parse_bond_name("C9-C10") == (9, 10, True)

    def test_vdw_suffix_marks_noncovalent(self) -> None:
        assert parse_bond_name("C10-C11 (vdW)") == (10, 11, False)

    def test_two_letter_element(self) -> None:
        assert parse_bond_name("Cl3-N14") == (3, 14, True)

    def test_non_bond_name_returns_none(self) -> None:
        assert parse_bond_name("Atoms (C)") is None
        assert parse_bond_name("C9") is None
        assert parse_bond_name("") is None

    def test_vdw_suffix_alone_is_not_a_bond(self) -> None:
        assert parse_bond_name(" (vdW)") is None


class TestAssignAtomNumbers:
    def test_bond_run_rule(self) -> None:
        # arwen's carbon zone: 11 rows, bonds reference C1..C11.
        refs = {"C": set(range(1, 12))}
        out = assign_atom_numbers({"C": 11}, refs, {}, {})
        assert out["C"] == list(range(1, 12))

    def test_bond_run_rule_finds_offset_start(self) -> None:
        # Hydrogens number 12..32: the run starts at 12, not 1.
        refs = {"H": set(range(12, 33))}
        out = assign_atom_numbers({"H": 21}, refs, {}, {})
        assert out["H"] == list(range(12, 33))

    def test_bond_run_rejects_gappy_refs(self) -> None:
        # A run whose span does not match the row count is not trusted;
        # with no anchors the sequential fallback applies.
        refs = {"C": {1, 2, 3}}
        out = assign_atom_numbers({"C": 11}, refs, {}, {})
        assert out["C"] == list(range(1, 12))

    def test_anchor_rule_extends_by_contiguity(self) -> None:
        # 5 rows; anchors name rows 1 and 3 as atoms 7 and 9 -> run 6..10.
        pos = np.array([[float(i), 0.0, 0.0] for i in range(5)])
        anchors = {"C": {7: np.array([1.0, 0.0, 0.0]), 9: np.array([3.0, 0.0, 0.0])}}
        out = assign_atom_numbers({"C": 5}, {}, anchors, {"C": pos})
        assert out["C"] == [6, 7, 8, 9, 10]

    def test_sequential_fallback(self) -> None:
        out = assign_atom_numbers({"O": 3}, {}, {}, {})
        assert out["O"] == [1, 2, 3]

    def test_bond_rule_wins_over_anchors(self) -> None:
        refs = {"C": set(range(4, 8))}
        anchors = {"C": {99: np.zeros(3)}}
        pos = np.zeros((4, 3))
        out = assign_atom_numbers({"C": 4}, refs, anchors, {"C": pos})
        assert out["C"] == [4, 5, 6, 7]


class TestReadMoleculeAtomsOnly:
    """The committed 18 KB fixture: arwen's 33 atoms, no bonds, no spheres."""

    @pytest.fixture(scope="class")
    def molecule(self) -> Molecule:
        return read_molecule(ATOMS_ONLY_PLT)

    def test_atom_count(self, molecule: Molecule) -> None:
        assert molecule.n_atoms == 33

    def test_element_census(self, molecule: Molecule) -> None:
        counts: dict[str, int] = {}
        for atom in molecule.atoms:
            counts[atom.symbol] = counts.get(atom.symbol, 0) + 1
        assert counts == {"B": 1, "C": 11, "H": 21}

    def test_positions_are_finite(self, molecule: Molecule) -> None:
        for atom in molecule.atoms:
            assert atom.position.shape == (3,)
            assert np.all(np.isfinite(atom.position))

    def test_colors_from_aux(self, molecule: Molecule) -> None:
        by_symbol = {a.symbol: a.color_hex for a in molecule.atoms}
        assert by_symbol["C"] == "#909090"
        assert by_symbol["H"] == "#ffffff"
        assert by_symbol["B"] == "#ffb5b5"

    def test_no_bonds_no_analyzed(self, molecule: Molecule) -> None:
        assert molecule.bonds == ()
        assert molecule.analyzed_atoms == ()

    def test_fallback_numbering_is_sequential_per_element(
        self, molecule: Molecule
    ) -> None:
        carbons = sorted(a.atom_number for a in molecule.atoms if a.symbol == "C")
        assert carbons == list(range(1, 12))

    def test_center_and_radius(self, molecule: Molecule) -> None:
        c = molecule.center()
        assert c.shape == (3,)
        assert molecule.radius() > 0.0
        # Every atom lies within radius of the center.
        for atom in molecule.atoms:
            assert float(np.linalg.norm(atom.position - c)) <= molecule.radius() + 1e-9

    def test_empty_molecule_geometry(self) -> None:
        empty = Molecule()
        assert np.allclose(empty.center(), np.zeros(3))
        assert empty.radius() == 0.0
        assert empty.analyzed_atoms == ()
        assert empty.by_number() == {}


class TestMoleculeLookups:
    def test_by_number_and_labels(self) -> None:
        atoms = (_atom(10, "C", (1, 0, 0)), _atom(11, "C", (-1, 0, 0)))
        mol = Molecule(atoms=atoms, bonds=(MoleculeBond(10, 11, True),))
        assert mol.by_number()[10].label == "C10"
        assert mol.center()[0] == pytest.approx(0.0)
        assert mol.radius() == pytest.approx(1.0)

    def test_analyzed_atoms_preserve_order(self) -> None:
        a = _atom(1)
        b = MoleculeAtom(2, "C", 6, np.zeros(3), "#909090", True)
        c = MoleculeAtom(3, "C", 6, np.zeros(3), "#909090", True)
        mol = Molecule(atoms=(a, b, c))
        assert [x.atom_number for x in mol.analyzed_atoms] == [2, 3]
