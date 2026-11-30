"""Tests for building viewer inputs from a TAPE41 (boxviewer.t41_scene).

No AMS interpreter is needed: geometries are built from :class:`T41Atoms`
values written directly in the tests, plus one integration test that uses the
git-ignored Arwen sidecar cache when it exists.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from boxmaker.runfile import ANGSTROM_PER_BOHR
from boxviewer.t41_bridge import T41Atoms, T41BridgeError, T41Grid
from boxviewer.t41_scene import (
    t41_atoms_inside_box,
    t41_bonds,
    t41_box,
    t41_coordinates_angstrom,
    t41_geometry,
)

#: The mesh recorded in ``Arwen/Arwen.t41``, in Bohr.
ARWEN_GRID = T41Grid(
    origin=(0.0566917837387731, 0.0566917837387731, 0.0566917837387731),
    point_counts=(271, 256, 109),
    step_vectors=(
        (0.05690175330817597, 0.0, 0.0),
        (0.0, 0.056914104459317306, 0.0),
        (0.0, 0.0, 0.057216707662280264),
    ),
    side_lengths=(15.363473393207512, 14.513096637125914, 6.1794044275262685),
)


def _atoms(
    tmp_path: Path,
    labels: tuple[str, ...],
    xyznuc: tuple[float, ...],
    unit: float | None = 1.0,
    grid: T41Grid | None = None,
) -> T41Atoms:
    """Build a TAPE41 geometry for the tests."""
    return T41Atoms(
        labels=labels,
        xyznuc=xyznuc,
        unit_of_length=unit,
        source=tmp_path / "sample.t41",
        grid=grid,
    )


def test_bohr_coordinates_are_converted_to_angstrom(tmp_path: Path) -> None:
    """``unit of length = 1.0`` means the stored unit is the Bohr."""
    atoms = _atoms(tmp_path, ("C",), (2.0, 0.0, 0.0))
    assert t41_coordinates_angstrom(atoms)[0] == pytest.approx(
        (2.0 * ANGSTROM_PER_BOHR, 0.0, 0.0)
    )


def test_angstrom_stored_file_is_left_untouched(tmp_path: Path) -> None:
    """A file whose unit is the Bohr value is already in Angstrom."""
    atoms = _atoms(tmp_path, ("C",), (2.0, 0.0, 0.0), unit=ANGSTROM_PER_BOHR)
    assert t41_coordinates_angstrom(atoms)[0] == pytest.approx((2.0, 0.0, 0.0))


def test_missing_unit_is_treated_as_bohr(tmp_path: Path) -> None:
    """A file that omits ``unit of length`` is read as Bohr."""
    atoms = _atoms(tmp_path, ("C",), (2.0, 0.0, 0.0), unit=None)
    assert t41_coordinates_angstrom(atoms)[0] == pytest.approx(
        (2.0 * ANGSTROM_PER_BOHR, 0.0, 0.0)
    )


@pytest.mark.parametrize("unit", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_unit_of_length_is_reported(tmp_path: Path, unit: float) -> None:
    """A non-positive or non-finite unit stops the conversion."""
    atoms = _atoms(tmp_path, ("C",), (0.0, 0.0, 0.0), unit=unit)
    with pytest.raises(T41BridgeError, match="unit of length"):
        t41_coordinates_angstrom(atoms)


def test_coordinate_count_must_match_labels(tmp_path: Path) -> None:
    """A truncated coordinate record is reported, not silently truncated."""
    atoms = _atoms(tmp_path, ("C", "H"), (0.0, 0.0, 0.0))
    with pytest.raises(T41BridgeError, match="coordinate values"):
        t41_coordinates_angstrom(atoms)


def test_non_finite_coordinate_is_reported(tmp_path: Path) -> None:
    """A NaN coordinate is reported before it reaches the scene."""
    atoms = _atoms(tmp_path, ("C",), (float("nan"), 0.0, 0.0))
    with pytest.raises(T41BridgeError, match="not finite"):
        t41_coordinates_angstrom(atoms)


def test_geometry_uses_t41_numbering(tmp_path: Path) -> None:
    """Indices follow the file order, which is the TAPE41 designation."""
    atoms = _atoms(
        tmp_path,
        ("C", "H", "B"),
        (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    )
    geometry = t41_geometry(atoms)
    assert [atom.label for atom in geometry.atoms] == ["C1", "H2", "B3"]
    assert geometry.units == "Angstrom"
    assert geometry.source == atoms.source
    assert geometry.by_index(3).xyz == pytest.approx((0.0, ANGSTROM_PER_BOHR, 0.0))


def test_geometry_canonicalises_label_spelling(tmp_path: Path) -> None:
    """Lower-case labels are normalised to standard element symbols."""
    atoms = _atoms(tmp_path, ("cl",), (0.0, 0.0, 0.0))
    assert t41_geometry(atoms).by_index(1).symbol == "Cl"


def test_geometry_rejects_unknown_label(tmp_path: Path) -> None:
    """An unrecognised label is reported with its atom index."""
    atoms = _atoms(tmp_path, ("Zz",), (0.0, 0.0, 0.0))
    with pytest.raises(T41BridgeError, match="atom 1.*unrecognised"):
        t41_geometry(atoms)


def test_box_reproduces_the_arwen_mesh(tmp_path: Path) -> None:
    """The mesh box matches the grid ``densf`` actually sampled."""
    atoms = _atoms(tmp_path, ("C",), (0.0, 0.0, 0.0), grid=ARWEN_GRID)
    box = t41_box(atoms)
    assert box.origin == pytest.approx(
        tuple(value * ANGSTROM_PER_BOHR for value in ARWEN_GRID.origin)
    )
    assert box.lengths == pytest.approx((8.130, 7.680, 3.270), abs=2e-3)
    assert box.pad == 0.0
    assert box.frame.u1 == pytest.approx((1.0, 0.0, 0.0))
    assert box.frame.u2 == pytest.approx((0.0, 1.0, 0.0))
    assert box.frame.u3 == pytest.approx((0.0, 0.0, 1.0))


def test_box_origin_local_matches_origin(tmp_path: Path) -> None:
    """The box frame's own lower corner is its origin, so the scene draws it."""
    atoms = _atoms(tmp_path, ("C",), (0.0, 0.0, 0.0), grid=ARWEN_GRID)
    box = t41_box(atoms)
    assert box.origin_local == pytest.approx(box.origin)
    assert box.far_local == pytest.approx(
        tuple(box.origin[i] + box.lengths[i] for i in range(3))
    )


def test_box_requires_a_grid(tmp_path: Path) -> None:
    """A TAPE41 without a Grid section reports why there is no box."""
    atoms = _atoms(tmp_path, ("C",), (0.0, 0.0, 0.0), grid=None)
    with pytest.raises(T41BridgeError, match="no Grid section"):
        t41_box(atoms)


def test_box_rejects_non_orthogonal_mesh(tmp_path: Path) -> None:
    """A skewed grid is refused rather than drawn as a slanted box."""
    skewed = T41Grid(
        origin=(0.0, 0.0, 0.0),
        point_counts=(10, 10, 10),
        step_vectors=((0.1, 0.0, 0.0), (0.05, 0.1, 0.0), (0.0, 0.0, 0.1)),
        side_lengths=(1.0, 1.0, 1.0),
    )
    atoms = _atoms(tmp_path, ("C",), (0.0, 0.0, 0.0), grid=skewed)
    with pytest.raises(Exception, match="not orthogonal"):
        t41_box(atoms)


def test_inside_box_lists_only_mesh_atoms(tmp_path: Path) -> None:
    """The mesh is a sub-region, so most atoms fall outside it."""
    low = ARWEN_GRID.origin[0]
    atoms = _atoms(
        tmp_path,
        ("C", "C", "C"),
        (
            low + 1.0,
            low + 1.0,
            low + 1.0,  # inside
            0.0,
            0.0,
            0.0,  # below Start_point
            100.0,
            low,
            low,  # past the far face
        ),
        grid=ARWEN_GRID,
    )
    assert t41_atoms_inside_box(atoms, ARWEN_GRID) == (1,)
    assert t41_box(atoms).atom_indices == (1,)


def test_bonds_come_from_geometry(tmp_path: Path) -> None:
    """A close pair bonds and a distant pair does not."""
    atoms = _atoms(
        tmp_path,
        ("C", "C", "C"),
        (0.0, 0.0, 0.0, 2.645, 0.0, 0.0, 400.0, 0.0, 0.0),
    )
    assert t41_bonds(t41_geometry(atoms)) == [(1, 2)]


def test_bonds_are_empty_for_a_single_atom(tmp_path: Path) -> None:
    """One atom has nothing to bond to."""
    atoms = _atoms(tmp_path, ("C",), (0.0, 0.0, 0.0))
    assert t41_bonds(t41_geometry(atoms)) == []


def _arwen_sidecar() -> Path | None:
    """Return the Arwen TAPE41 sidecar cache, or ``None`` when absent."""
    path = Path(__file__).resolve().parents[1] / "Arwen" / "Arwen.t41.geometry.json"
    return path if path.is_file() else None


def test_real_arwen_mesh_and_atoms() -> None:
    """The real Arwen TAPE41 gives the densf mesh and 4 atoms inside it."""
    from boxviewer.t41_bridge import read_cache

    source = Path(__file__).resolve().parents[1] / "Arwen" / "Arwen.t41"
    sidecar = _arwen_sidecar()
    if sidecar is None:
        pytest.skip("Arwen TAPE41 sidecar cache not available")
    atoms = read_cache(source)
    if atoms is None:
        pytest.skip("Arwen TAPE41 sidecar cache is stale")

    geometry = t41_geometry(atoms)
    box = t41_box(atoms)

    assert len(geometry.atoms) == 33
    assert geometry.atoms[-1].label == "B33"
    assert box.lengths == pytest.approx((8.130, 7.680, 3.270), abs=2e-3)
    assert len(box.atom_indices) == 4
    assert len(t41_bonds(geometry)) > 0
