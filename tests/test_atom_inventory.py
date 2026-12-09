"""Unit tests for :mod:`gba_topology2.src.atom_inventory`.

The defect these tests exist for: a Bondalyzer ``.plt`` describes the whole
molecule but carries ``AtomSphereData`` only for the analysed subset, and
``sphere_viewer`` assumed the two sets were identical. On ``arwen.plt`` -- 33
atoms, 6 analysed (4, 8, 9, 10, 26, 33) -- the default ``--atom 1`` produced

    RuntimeError: Could not find AtomSphereData for Atom #1 in .../arwen.plt

Two sources carry the coverage. The committed fixture
``arwen_atoms4_26_spheres.plt`` reproduces the failure in a file git tracks (two
spheres, a numbering gap, no atom 1). Synthetic zone headers exercise the
labelling rules that no available dataset happens to trigger -- every research
file in ``../Data/PLT`` is single-sphere except arwen, and none of them is a
repository asset.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gba_topology2.src.atom_inventory import (
    AnalyzedAtom,
    analyzed_atom_numbers,
    atoms_from_zone_headers,
    describe_analyzed_atoms,
    discover_analyzed_atoms,
    format_atom_table,
    read_plt_zone_headers,
)
from gba_topology2.src.data_paths import fixture_path, require_fixture

GAP_FIXTURE = fixture_path("plt", "arwen_atoms4_26_spheres.plt")
SINGLE_FIXTURE = fixture_path("plt", "ethene4_atom1_sphere.plt")
ATOMS_ONLY_FIXTURE = fixture_path("plt", "arwen_atoms_only.plt")

#: The AUX pair set a real ``AtomSphereData`` zone carries, used as a base for
#: synthetic zones that override one key at a time.
SPHERE_AUX = {
    "ZoneType": "AtomSphereData",
    "AtomNumber": "1",
    "AtomType": "C",
    "AtomElementNumber": "6",
    "SphereRadius": "0.41",
}


def _sphere_zone(name: str, **aux_overrides: str) -> dict[str, Any]:
    """Build a synthetic parsed zone header for an atom sphere."""
    aux = dict(SPHERE_AUX)
    aux.update({key: str(value) for key, value in aux_overrides.items()})
    return {"name": name, "aux": aux}


# ---------------------------------------------------------------------------
# Discovery from committed fixtures
# ---------------------------------------------------------------------------


def test_discovery_finds_every_analysed_atom_in_numerical_order() -> None:
    """The gap fixture has atoms 4 and 26; both are reported, ascending."""
    require_fixture("plt", "arwen_atoms4_26_spheres.plt")

    atoms = discover_analyzed_atoms(str(GAP_FIXTURE))

    assert analyzed_atom_numbers(atoms) == [4, 26]
    assert [a.label for a in atoms] == ["C4", "H26"]
    assert [a.atom_symbol for a in atoms] == ["C", "H"]
    assert [a.element_number for a in atoms] == [6, 1]
    assert [a.zone_name for a in atoms] == ["C 4 Sphere", "H 26 Sphere"]


def test_discovery_reads_the_sphere_radius_from_metadata() -> None:
    """Radii come from ``Aux SphereRadius``, matching the header exactly."""
    atoms = {a.atom_number: a for a in discover_analyzed_atoms(str(GAP_FIXTURE))}

    assert atoms[4].sphere_radius == pytest.approx(0.4159678521216883)
    assert atoms[26].sphere_radius == pytest.approx(0.23248428701961643)


def test_discovery_of_a_single_atom_fixture_is_one_atom() -> None:
    """The pre-existing single-sphere fixture reports exactly one atom.

    This is the shape that hid the bug: a one-sphere file whose atom happens to
    be numbered 1 makes a hardcoded default look correct.
    """
    require_fixture("plt", "ethene4_atom1_sphere.plt")

    atoms = discover_analyzed_atoms(str(SINGLE_FIXTURE))

    assert analyzed_atom_numbers(atoms) == [1]
    assert atoms[0].atom_symbol == "C"


def test_discovery_is_header_only_and_never_reads_zone_data() -> None:
    """Discovery must not parse zone data: on arwen.plt that is a 2.1 GB read.

    The fixture's data section is truncated to nothing. A header-only reader
    still returns the inventory; a reader that walks zone data cannot.
    """
    require_fixture("plt", "arwen_atoms4_26_spheres.plt")
    data = GAP_FIXTURE.read_bytes()
    marker = struct.pack("<f", 357.0)
    stub = GAP_FIXTURE.with_name("truncated_for_probe.plt")
    stub.write_bytes(data[: data.index(marker) + 4])
    try:
        assert analyzed_atom_numbers(discover_analyzed_atoms(str(stub))) == [4, 26]
    finally:
        stub.unlink(missing_ok=True)


def test_read_plt_zone_headers_returns_headers_in_file_order() -> None:
    """The header reader is the shared cheap path; order must be the file's."""
    require_fixture("plt", "arwen_atoms4_26_spheres.plt")

    zones = read_plt_zone_headers(str(GAP_FIXTURE))

    spheres = [z["name"] for z in zones if z["aux"].get("ZoneType") == "AtomSphereData"]
    assert spheres == ["C 4 Sphere", "H 26 Sphere"]


def test_file_without_sphere_zones_yields_an_empty_inventory() -> None:
    """A molecule-only file (Atoms and critical points) reports nothing."""
    zones = [
        {
            "name": "Atoms (C)",
            "aux": {"ZoneType": "Atoms", "NumAtoms": "11", "AtomType": "C"},
        },
        {"name": "nuclear_cp", "aux": {"ZoneType": "CriticalPoints Nuclear"}},
    ]

    assert atoms_from_zone_headers(zones) == []


def test_unanalysed_molecule_fixture_yields_an_empty_inventory() -> None:
    """A real dataset that was described but never analysed reports no atoms.

    ``arwen_atoms_only.plt`` carries the three ``Atoms`` zones of arwen.plt and
    no sphere zones, which is the state of a dataset before the Bondalyzer
    analysis has run on it.
    """
    require_fixture("plt", "arwen_atoms_only.plt")

    assert discover_analyzed_atoms(str(ATOMS_ONLY_FIXTURE)) == []


def test_unanalysed_fixture_still_declares_the_whole_molecule() -> None:
    """The molecule is 33 atoms while the inventory is empty.

    This gap between "atoms in the file" and "atoms with data" is the whole
    defect: the viewer treated the first number as the second.
    """
    require_fixture("plt", "arwen_atoms_only.plt")

    zones = read_plt_zone_headers(str(ATOMS_ONLY_FIXTURE))
    declared = sum(
        int(z["aux"].get("NumAtoms", "0"))
        for z in zones
        if z["aux"].get("ZoneType") == "Atoms"
    )

    assert declared == 33
    assert atoms_from_zone_headers(zones) == []


# ---------------------------------------------------------------------------
# The atom-1 coercion bug
# ---------------------------------------------------------------------------


def test_zone_without_atom_number_is_never_read_as_atom_one() -> None:
    """A sphere with no ``Aux AtomNumber`` is skipped, not labelled atom 1.

    The legacy lookup coerced an unparsable ``AtomNumber`` to atom 1, so an
    unlabelled sphere was analysed as the first atom of the molecule.
    """
    zones = [
        {"name": "Mystery Sphere", "aux": {"ZoneType": "AtomSphereData"}},
        _sphere_zone("C 7 Sphere", AtomNumber="7"),
    ]

    assert analyzed_atom_numbers(atoms_from_zone_headers(zones)) == [7]


def test_zone_with_garbage_atom_number_is_skipped() -> None:
    """A non-numeric ``AtomNumber`` is skipped rather than coerced to 1."""
    zones = [
        _sphere_zone("Bad Sphere", AtomNumber="not-a-number"),
        _sphere_zone("C 3 Sphere", AtomNumber="3"),
    ]

    assert analyzed_atom_numbers(atoms_from_zone_headers(zones)) == [3]


def test_atom_number_zero_is_kept_not_dropped() -> None:
    """``AtomNumber="0"`` is a real (if odd) label, not a missing one."""
    assert analyzed_atom_numbers(
        atoms_from_zone_headers([_sphere_zone("Odd Sphere", AtomNumber="0")])
    ) == [0]


def test_duplicate_atom_numbers_are_collapsed() -> None:
    """Two zones naming one atom yield one inventory entry."""
    zones = [
        _sphere_zone("C 5 Sphere", AtomNumber="5"),
        _sphere_zone("C 5 Sphere copy", AtomNumber="5"),
    ]

    assert analyzed_atom_numbers(atoms_from_zone_headers(zones)) == [5]


def test_non_positive_or_unparsable_radius_is_reported_as_absent() -> None:
    """A bad ``SphereRadius`` degrades to ``None``; the atom is still listed."""
    zones = [
        _sphere_zone("A", AtomNumber="1", SphereRadius="-1"),
        _sphere_zone("B", AtomNumber="2", SphereRadius="abc"),
        _sphere_zone("C", AtomNumber="3", SphereRadius="0"),
    ]

    atoms = atoms_from_zone_headers(zones)

    assert analyzed_atom_numbers(atoms) == [1, 2, 3]
    assert [a.sphere_radius for a in atoms] == [None, None, None]


def test_missing_atom_type_degrades_to_placeholder_symbol() -> None:
    """A zone with no ``AtomType`` still yields a usable, visible label."""
    zones = [{"name": "S", "aux": {"ZoneType": "AtomSphereData", "AtomNumber": "9"}}]

    atoms = atoms_from_zone_headers(zones)

    assert atoms[0].atom_symbol == "?"
    assert atoms[0].label == "?9"
    assert atoms[0].element_number == 0


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_describe_lists_labels_in_atom_order() -> None:
    """The inline form appears in error messages, so it stays compact."""
    atoms = [
        AnalyzedAtom(4, "C", 6, "C 4 Sphere", 0.41),
        AnalyzedAtom(10, "C", 6, "C 10 Sphere", 0.41),
        AnalyzedAtom(26, "H", 1, "H 26 Sphere", 0.23),
    ]

    assert describe_analyzed_atoms(atoms) == "C4, C10, H26"
    assert describe_analyzed_atoms([]) == "none"


def test_table_lists_every_atom_and_names_the_file() -> None:
    """``--list-atoms`` output is the operator's only view of the dataset."""
    atoms = discover_analyzed_atoms(str(GAP_FIXTURE))

    table = format_atom_table(atoms, "arwen_atoms4_26_spheres.plt")

    assert "arwen_atoms4_26_spheres.plt" in table
    assert "2 atom(s)" in table
    assert "C4" in table and "H26" in table
    assert "C 4 Sphere" in table and "H 26 Sphere" in table


def test_table_explains_an_empty_inventory() -> None:
    """An empty inventory must not read as a silent success."""
    assert "No AtomSphereData zones" in format_atom_table([], "empty.plt")


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """A bare path is not diagnosable, so the exception type says 'file'."""
    with pytest.raises(FileNotFoundError, match="PLT file not found"):
        discover_analyzed_atoms(str(tmp_path / "absent.plt"))


def test_non_tecplot_file_raises_value_error(tmp_path: Path) -> None:
    """A text file must not be mistaken for a Tecplot binary."""
    bogus = tmp_path / "notes.plt"
    bogus.write_text("not a tecplot file", encoding="utf-8")

    with pytest.raises(ValueError, match="Not a valid Tecplot binary"):
        discover_analyzed_atoms(str(bogus))


# ---------------------------------------------------------------------------
# Synthetic binary header round-trip
# ---------------------------------------------------------------------------


def _tdv_string(text: str) -> bytes:
    """Encode a Tecplot UTF-32-LE string with its zero-word terminator."""
    return b"".join(struct.pack("<I", ord(ch)) for ch in text) + struct.pack("<I", 0)


def _binary_zone(name: str, aux: dict[str, str]) -> bytes:
    """Build one minimal FETRIANGLE zone header in Tecplot binary form."""
    out = bytearray()
    out += struct.pack("<f", 299.0)  # zone header marker
    out += _tdv_string(name)
    out += struct.pack("<i", -1)  # parent zone
    out += struct.pack("<i", 0)  # strand id
    out += struct.pack("<d", 0.0)  # solution time
    out += struct.pack("<i", 1)  # colour
    out += struct.pack("<i", 2)  # zone type: FETRIANGLE
    out += struct.pack("<i", 0)  # variable location: nodal
    out += struct.pack("<i", 0)  # user defined
    out += struct.pack("<i", 0)  # misc
    out += struct.pack("<iii", 4, 2, 0)  # nodes, elements, extra dims
    out += struct.pack("<ii", 0, 0)
    for key, value in aux.items():
        out += struct.pack("<i", 1)  # an AUX pair follows
        out += _tdv_string(key)
        out += struct.pack("<i", 0)  # AUX value type
        out += _tdv_string(value)
    out += struct.pack("<i", 0)  # end of AUX
    return bytes(out)


def test_binary_header_reader_parses_a_synthetic_file(tmp_path: Path) -> None:
    """The reader walks a hand-built header, so the format assumptions hold.

    Guards the synthetic-zone idiom used by the rest of this file: if the binary
    layout above ever stops matching what ``parse_tecplot_header`` expects, this
    fails loudly instead of the rule tests silently passing.
    """
    buf = bytearray()
    buf += b"#!TDV112"
    buf += struct.pack("<I", 1)  # little endian
    buf += struct.pack("<I", 101)  # FE data
    buf += _tdv_string("synthetic")
    buf += struct.pack("<I", 3)
    for var in ("X", "Y", "Z"):
        buf += _tdv_string(var)
    buf += _binary_zone("C 4 Sphere", {**SPHERE_AUX, "AtomNumber": "4"})
    buf += _binary_zone(
        "H 26 Sphere", {**SPHERE_AUX, "AtomNumber": "26", "AtomType": "H"}
    )
    buf += struct.pack("<f", 357.0)  # data section marker
    synthetic = tmp_path / "synthetic.plt"
    synthetic.write_bytes(bytes(buf))

    atoms = discover_analyzed_atoms(str(synthetic))

    assert [a.label for a in atoms] == ["C4", "H26"]
