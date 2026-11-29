"""Tests for the ``.run`` <-> T41 atom correspondence (boxviewer.t41_map)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from boxmaker.runfile import ANGSTROM_PER_BOHR, Atom
from boxviewer.t41_bridge import T41Atoms
from boxviewer.t41_map import (
    DEFAULT_TOLERANCE_ANGSTROM,
    AtomMap,
    AtomMapError,
    build_atom_map,
    format_designations,
    t41_coordinates_angstrom,
)

#: The Arwen pattern: deck order interleaves elements, the T41 groups them.
#: Coordinates are Angstrom; the T41 fixtures below store them as Bohr.
RUN_GEOMETRY: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("C", (0.0, 0.0, 0.0)),
    ("C", (1.4, 0.0, 0.0)),
    ("H", (0.0, 1.0, 0.0)),
    ("H", (1.4, 1.0, 0.0)),
    ("B", (3.0, 0.0, 0.0)),
    ("H", (3.0, 1.0, 0.0)),
)

#: The same nuclei in T41 order: all C, then all H, then B.
T41_ORDER: tuple[int, ...] = (1, 2, 3, 4, 6, 5)


def _run_atoms(
    geometry: Sequence[tuple[str, tuple[float, float, float]]] = RUN_GEOMETRY,
) -> tuple[Atom, ...]:
    """Build ``.run`` atoms in deck order."""
    return tuple(
        Atom(index=index, symbol=symbol, xyz=xyz, line=index + 7)
        for index, (symbol, xyz) in enumerate(geometry, start=1)
    )


def _t41(
    order: Sequence[int] = T41_ORDER,
    geometry: Sequence[tuple[str, tuple[float, float, float]]] = RUN_GEOMETRY,
    unit_of_length: float | None = 1.0,
    source: Path = Path("sample.t41"),
) -> T41Atoms:
    """Build a T41 geometry in ``order``, stored in Bohr by default."""
    scale = 1.0 / ANGSTROM_PER_BOHR if unit_of_length == 1.0 else 1.0
    labels: list[str] = []
    coordinates: list[float] = []
    for run_index in order:
        symbol, xyz = geometry[run_index - 1]
        labels.append(symbol)
        coordinates.extend(value * scale for value in xyz)
    return T41Atoms(tuple(labels), tuple(coordinates), unit_of_length, source)  # type: ignore[arg-type]


def test_t41_coordinates_converts_bohr_to_angstrom() -> None:
    """``unit of length = 1.0`` means the stored unit is the Bohr."""
    t41 = T41Atoms(("C",), (1.0, -2.0, 4.0), 1.0, Path("sample.t41"))

    points = t41_coordinates_angstrom(t41)

    assert points == pytest.approx(
        [(ANGSTROM_PER_BOHR, -2.0 * ANGSTROM_PER_BOHR, 4.0 * ANGSTROM_PER_BOHR)]
    )


def test_t41_coordinates_treats_bohr_valued_unit_as_angstrom() -> None:
    """A file already in Angstrom is not scaled a second time."""
    t41 = T41Atoms(("C",), (1.0, 2.0, 3.0), ANGSTROM_PER_BOHR, Path("sample.t41"))

    assert t41_coordinates_angstrom(t41) == pytest.approx([(1.0, 2.0, 3.0)])


def test_t41_coordinates_treats_missing_unit_as_bohr() -> None:
    """Without a recorded unit the TAPE41 convention (Bohr) applies."""
    t41 = T41Atoms(("C",), (2.0, 0.0, 0.0), None, Path("sample.t41"))

    assert t41_coordinates_angstrom(t41) == pytest.approx(
        [(2.0 * ANGSTROM_PER_BOHR, 0.0, 0.0)]
    )


@pytest.mark.parametrize(
    ("t41", "message"),
    [
        (
            T41Atoms(("C", "H"), (0.0, 0.0, 0.0), 1.0, Path("s.t41")),
            "3 coordinate values",
        ),
        (T41Atoms(("C",), (float("nan"), 0.0, 0.0), 1.0, Path("s.t41")), "not finite"),
        (T41Atoms(("C",), (0.0, 0.0, 0.0), 0.0, Path("s.t41")), "must be positive"),
    ],
)
def test_t41_coordinates_rejects_unusable_records(t41: T41Atoms, message: str) -> None:
    """Malformed geometry stops the mapping rather than mis-pairing atoms."""
    with pytest.raises(AtomMapError, match=message):
        t41_coordinates_angstrom(t41)


def test_build_atom_map_pairs_shuffled_t41_order() -> None:
    """Element-grouped T41 order is recovered by position, not index."""
    atom_map = build_atom_map(_run_atoms(), _t41())

    assert atom_map.run_to_t41 == {
        run_index: t41_position
        for t41_position, run_index in enumerate(T41_ORDER, start=1)
    }
    assert atom_map.t41_to_run == {
        t41_index: run_index for run_index, t41_index in atom_map.run_to_t41.items()
    }
    assert len(atom_map) == len(RUN_GEOMETRY)
    assert atom_map.max_distance == pytest.approx(0.0, abs=1e-9)
    assert [pair.run_index for pair in atom_map.pairs] == [1, 2, 3, 4, 5, 6]


def test_build_atom_map_accepts_angstrom_stored_t41() -> None:
    """The same deck pairs correctly when the T41 is already in Angstrom."""
    atom_map = build_atom_map(_run_atoms(), _t41(unit_of_length=ANGSTROM_PER_BOHR))

    assert atom_map.run_to_t41[5] == T41_ORDER.index(5) + 1


def test_build_atom_map_uses_smallest_separation_first() -> None:
    """A near-degenerate candidate does not steal another atom's partner."""
    # run 1 C is 0.001 A from t41 #2 and 1.4 A from t41 #1; run 2 C is only
    # close to t41 #1, so greedy nearest-first must give t41 #1 to run 2.
    geometry = (("C", (0.0, 0.0, 0.0)), ("C", (1.4, 0.0, 0.0)))
    atoms = _run_atoms(geometry)
    t41 = T41Atoms(
        ("C", "C"),
        (
            1.4 / ANGSTROM_PER_BOHR,
            0.0,
            0.0,
            0.001 / ANGSTROM_PER_BOHR,
            0.0,
            0.0,
        ),
        1.0,
        Path("s.t41"),
    )

    atom_map = build_atom_map(atoms, t41)

    assert atom_map.run_to_t41 == {1: 2, 2: 1}


def test_build_atom_map_refuses_element_mismatch() -> None:
    """A position match with the wrong element is not accepted."""
    atoms = _run_atoms((("C", (0.0, 0.0, 0.0)),))
    t41 = T41Atoms(("N",), (0.0, 0.0, 0.0), 1.0, Path("s.t41"))

    with pytest.raises(AtomMapError, match="no .t41 atom within"):
        build_atom_map(atoms, t41)


def test_build_atom_map_refuses_distance_beyond_tolerance() -> None:
    """A shifted geometry is reported, not matched to the nearest nucleus."""
    atoms = _run_atoms((("C", (0.0, 0.0, 0.0)),))
    shifted = 0.02 / ANGSTROM_PER_BOHR
    t41 = T41Atoms(("C",), (shifted, 0.0, 0.0), 1.0, Path("s.t41"))

    with pytest.raises(AtomMapError, match="no .t41 atom within 0.01"):
        build_atom_map(atoms, t41)

    accepted = build_atom_map(atoms, t41, tolerance=0.05)
    assert accepted.run_to_t41 == {1: 1}


def test_build_atom_map_names_the_unmatched_atoms() -> None:
    """The failure message identifies the atoms that could not be paired."""
    atoms = _run_atoms(
        (
            ("C", (0.0, 0.0, 0.0)),
            ("B", (9.0, 4.0, -2.0)),
        )
    )
    t41 = T41Atoms(
        ("C", "B"),
        (0.0, 0.0, 0.0, 1.0 / ANGSTROM_PER_BOHR, 0.0, 0.0),
        1.0,
        Path("s.t41"),
    )

    with pytest.raises(AtomMapError, match="B2"):
        build_atom_map(atoms, t41)


@pytest.mark.parametrize(
    ("atoms", "t41", "message"),
    [
        (
            (),
            T41Atoms(("C",), (0.0, 0.0, 0.0), 1.0, Path("s.t41")),
            "no atoms to match",
        ),
        (_run_atoms(), T41Atoms((), (), 1.0, Path("s.t41")), "contributes no atoms"),
        (
            _run_atoms((("C", (0.0, 0.0, 0.0)),)),
            T41Atoms(("C", "C"), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 1.0, Path("s.t41")),
            "atom count mismatch",
        ),
    ],
)
def test_build_atom_map_rejects_empty_or_mismatched_inputs(
    atoms: tuple[Atom, ...], t41: T41Atoms, message: str
) -> None:
    """Degenerate inputs fail with a specific reason."""
    with pytest.raises(AtomMapError, match=message):
        build_atom_map(atoms, t41)


def test_build_atom_map_rejects_unknown_symbols() -> None:
    """An unrecognised element stops the mapping."""
    atoms = _run_atoms((("Zz", (0.0, 0.0, 0.0)),))
    t41 = T41Atoms(("C",), (0.0, 0.0, 0.0), 1.0, Path("s.t41"))

    with pytest.raises(AtomMapError, match="unknown element 'Zz'"):
        build_atom_map(atoms, t41)

    atoms = _run_atoms((("C", (0.0, 0.0, 0.0)),))
    with pytest.raises(AtomMapError, match="unknown element 'Zz'"):
        build_atom_map(atoms, T41Atoms(("Zz",), (0.0, 0.0, 0.0), 1.0, Path("s.t41")))


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), float("inf")])
def test_build_atom_map_rejects_invalid_tolerance(tolerance: float) -> None:
    """The tolerance must be a positive finite number."""
    with pytest.raises(AtomMapError, match="tolerance must be finite and positive"):
        build_atom_map(_run_atoms((("C", (0.0, 0.0, 0.0)),)), _t41(), tolerance)


def test_default_tolerance_is_tight() -> None:
    """The default limit is far below any interatomic distance."""
    assert 0.0 < DEFAULT_TOLERANCE_ANGSTROM < 0.1


def test_designation_reports_both_designations() -> None:
    """A paired atom shows its ``.run`` and T41 identities."""
    atom_map = build_atom_map(_run_atoms(), _t41())

    # T41_ORDER groups the nuclei: C, C, H, H, H, B, so deck atom 5 (B) is the
    # sixth T41 nucleus and deck atom 1 (C) is the first.
    assert atom_map.designation(5, "B") == "B5 (.run) = B6 (.t41)"
    assert atom_map.designation(1, "C") == "C1 (.run) = C1 (.t41)"
    assert atom_map.t41_index(2) == T41_ORDER.index(2) + 1
    assert atom_map.t41_index(99) is None


def test_designation_of_unpaired_atom_omits_t41() -> None:
    """An atom outside the map degrades to its ``.run`` label only."""
    atom_map = AtomMap(pairs=(), tolerance=0.01, source="s.t41")

    assert atom_map.designation(3, "H") == "H3 (.run)"
    assert atom_map.max_distance == 0.0
    assert len(atom_map) == 0


def test_format_designations_uses_map_when_present() -> None:
    """The drawer text lists both designations for each selected atom."""
    atoms = _run_atoms()
    atom_map = build_atom_map(atoms, _t41())

    text = format_designations((2, 5), atoms, atom_map)

    assert text == (
        f"C2 (.run) = C{T41_ORDER.index(2) + 1} (.t41), "
        f"B5 (.run) = B{T41_ORDER.index(5) + 1} (.t41)"
    )


def test_format_designations_without_map_lists_run_labels() -> None:
    """With no T41 loaded the drawer keeps the plain ``.run`` labels."""
    atoms = _run_atoms()

    assert format_designations((1, 3), atoms, None) == "C1, H3"


def test_format_designations_empty_selection() -> None:
    """The frozen viewer shows an explicit empty-selection message."""
    atoms = _run_atoms()

    assert format_designations((), atoms, None) == "No atoms selected"
    assert (
        format_designations((), atoms, build_atom_map(atoms, _t41()))
        == "No atoms selected"
    )


def test_format_designations_ignores_unknown_indices() -> None:
    """A stale index from a previous molecule is skipped, not fatal."""
    atoms = _run_atoms()

    assert format_designations((1, 99), atoms, None) == "C1"


def test_real_arwen_deck_pairs_with_real_t41(arwen_deck: Path) -> None:
    """Integration: the real 33-atom deck pairs with the real TAPE41.

    Uses the sidecar cache when present and skips when the git-ignored TAPE41
    is not on disk, so the suite never requires an AMS install.
    """
    from boxmaker.runfile import parse_runfile
    from boxviewer.t41_bridge import T41BridgeError, cache_path, load_t41

    t41_path = arwen_deck.with_name("Arwen.t41")
    if not t41_path.is_file():
        pytest.skip(f"{t41_path.name} not available")
    if not cache_path(t41_path).is_file():
        # Reading a 364 MB TAPE41 needs AMS; the suite uses the cached sidecar.
        pytest.skip(f"no cached {t41_path.name}; open it in BoxViewer once first")
    try:
        t41 = load_t41(t41_path, use_cache=True)
    except T41BridgeError as exc:
        pytest.skip(f"cached T41 geometry unusable: {exc}")

    geometry = parse_runfile(arwen_deck)
    atom_map = build_atom_map(geometry.atoms, t41)

    assert len(atom_map) == len(geometry.atoms) == len(t41)
    # The measured agreement of the Bohr -> Angstrom conversion on this pair.
    assert atom_map.max_distance < 1e-9
    # The boron is deck atom 23, and the T41 lists it last.
    assert atom_map.t41_index(23) == 33
    assert atom_map.designation(23, "B") == "B23 (.run) = B33 (.t41)"
