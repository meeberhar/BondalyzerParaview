"""Unit tests for :mod:`tools.make_plt_fixture`.

The generator is the thing that lets the suite depend on committed data instead
of the ephemeral research datasets, so the tests pin the two properties that
matter: the emitted file is a *valid* Tecplot binary, and it is *identical* to
the data in the source it was sliced from.

The full round-trip test needs a research dataset and skips without one; the
format-level tests run everywhere.
"""

from __future__ import annotations

import itertools
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gba_topology2.src.data_paths import fixture_path, plt_dir
from tools.make_plt_fixture import (
    FIXTURES,
    FixtureError,
    FixtureSpec,
    build_fixture_bytes,
    encode_int_str,
    generate,
    list_zones,
    scan_zone_spans,
    verify_fixture,
    zone_point_count,
)

FIXTURE = fixture_path("plt", "ethene4_atom1_sphere.plt")


# ---------------------------------------------------------------------------
# Tecplot string encoding
# ---------------------------------------------------------------------------


def test_strings_are_four_bytes_per_character_with_a_zero_terminator() -> None:
    """The format trap: TDV strings are UTF-32-LE words, not UTF-8 bytes."""
    encoded = encode_int_str("ABC")

    assert encoded == b"".join(
        [
            struct.pack("<I", 0x41),
            struct.pack("<I", 0x42),
            struct.pack("<I", 0x43),
            struct.pack("<I", 0),
        ]
    )
    assert len(encoded) == 16


def test_empty_string_is_just_the_terminator() -> None:
    """A zero-length string is one zero word."""
    assert encode_int_str("") == struct.pack("<I", 0)


def test_non_ascii_survives_the_round_trip() -> None:
    """Field titles carry Greek letters; the word-per-char form keeps them."""
    encoded = encode_int_str("\u03c1 curvedness")
    words = struct.unpack("<5I", encoded[:20])

    assert words[0] == ord("\u03c1")


# ---------------------------------------------------------------------------
# Zone geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "zone, expected",
    [
        ({"zone_type": "ORDERED", "imax": 3, "jmax": 4, "kmax": 5}, 60),
        ({"zone_type": "FETRIANGLE", "imax": 995, "jmax": 1986, "kmax": 1}, 995),
        ({"zone_type": "FELINESEG", "imax": 12, "jmax": 6, "kmax": 1}, 12),
    ],
)
def test_point_count_uses_the_dimensionality_of_the_zone_type(
    zone: dict[str, object], expected: int
) -> None:
    """ORDERED multiplies its dimensions; FE zones store one point per node."""
    assert zone_point_count(zone) == expected  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The committed fixture
# ---------------------------------------------------------------------------


def test_the_committed_fixture_is_registered_in_the_generator() -> None:
    """A fixture on disk with no spec cannot be regenerated, so it must be listed."""
    outputs = {spec.output for spec in FIXTURES}

    assert FIXTURE in outputs


def test_the_committed_fixture_is_byte_reproducible() -> None:
    """Regeneration is deterministic, which is what ``--check`` relies on."""
    spec = next(s for s in FIXTURES if s.output == FIXTURE)
    source = FIXTURES[0]
    if not (plt_dir() / source.source_name).is_file():
        pytest.skip("research dataset not available")

    payload = build_fixture_bytes(plt_dir() / spec.source_name, spec.zone_names)

    assert payload == FIXTURE.read_bytes()


def test_the_committed_fixture_parses_with_the_expected_zone() -> None:
    """The file is a real Tecplot binary, not just bytes with the right magic."""
    if not FIXTURE.is_file():
        pytest.skip("fixture not generated")

    meta = verify_fixture(FIXTURE, ("C 1 Sphere",))

    assert len(meta) == 1
    entry = meta[0]
    assert entry["name"] == "C 1 Sphere"
    assert entry["zone_type"] == "AtomSphereData"
    assert entry["atom_number"] == "1"
    assert entry["num_nodes"] == 995
    assert entry["num_triangles"] == 1986


def test_the_fixture_carries_the_condensed_fields() -> None:
    """The sphere tests need the scalar fields, not only the mesh."""
    from gba_topology2.src.sphere_viewer import extract_atom_sphere_mesh

    if not FIXTURE.is_file():
        pytest.skip("fixture not generated")

    _, field_items, atom_info = extract_atom_sphere_mesh(str(FIXTURE), 1)

    values = [item["value"] for item in field_items]
    assert "Electron Density (condensed)" in values
    assert "V (condensed)" in values
    assert len(values) == 15
    assert atom_info["atom_name"] == "C1"
    assert atom_info["sphere_radius"] == pytest.approx(0.41273252672400623)


def test_the_fixture_is_far_smaller_than_its_source() -> None:
    """The point of slicing: a committable file, not a 854 MB one."""
    if not FIXTURE.is_file():
        pytest.skip("fixture not generated")

    assert FIXTURE.stat().st_size < 512 * 1024


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------


def test_a_missing_source_dataset_names_the_env_var(tmp_path: Path) -> None:
    """The old failure mode was a bare path with no way out."""
    spec = FixtureSpec(
        output=tmp_path / "out.plt",
        source_name="absent.plt",
        zone_names=("anything",),
        description="test",
    )

    with pytest.raises(FixtureError) as excinfo:
        generate(spec, tmp_path)

    assert "BONDALYZER_PLT_DIR" in str(excinfo.value)


def test_a_missing_zone_is_an_error_not_a_silent_empty_fixture(
    tmp_path: Path,
) -> None:
    """Slicing a typo'd zone name must not write a zero-zone file."""
    source = plt_dir() / "ethene4.plt"
    if not source.is_file():
        pytest.skip("research dataset not available")

    with pytest.raises(FixtureError, match="not found"):
        build_fixture_bytes(source, ("no such zone",))


def test_a_non_tecplot_file_is_rejected(tmp_path: Path) -> None:
    """Garbage in, clear error out."""
    junk = tmp_path / "junk.plt"
    junk.write_bytes(b"not a tecplot file at all")

    with pytest.raises(FixtureError, match="not a Tecplot binary"):
        build_fixture_bytes(junk, ("anything",))


def test_check_mode_refuses_a_stale_fixture(tmp_path: Path) -> None:
    """--check is the determinism gate, so a mismatch has to be loud."""
    source = plt_dir() / "ethene4.plt"
    if not source.is_file():
        pytest.skip("research dataset not available")

    spec = FixtureSpec(
        output=tmp_path / "stale.plt",
        source_name="ethene4.plt",
        zone_names=("C 1 Sphere",),
        description="test",
    )
    spec.output.write_bytes(b"stale")

    with pytest.raises(FixtureError, match="stale"):
        generate(spec, plt_dir(), check=True)


def test_zone_listing_reports_the_sphere_zone() -> None:
    """--list is how the next fixture gets chosen, so it must show zone types."""
    source = plt_dir() / "ethene4.plt"
    if not source.is_file():
        pytest.skip("research dataset not available")

    zones = list_zones(source)
    sphere = next(z for z in zones if z["name"] == "C 1 Sphere")

    assert sphere["aux"]["ZoneType"] == "AtomSphereData"
    assert sphere["imax"] == 995


def test_scan_zone_spans_covers_the_stream_in_order() -> None:
    """Spans must be contiguous and ordered, or the slice is corrupt."""
    import io

    from BondalyzerParaView.plt_gba_to_vtm import parse_tecplot_header

    source = plt_dir() / "ethene4.plt"
    if not source.is_file():
        pytest.skip("research dataset not available")

    data = source.read_bytes()
    handle = io.BytesIO(data)
    handle.seek(12)
    _, var_names, zones, _, _ = parse_tecplot_header(handle, "<")
    marker_at = data.find(struct.pack("<f", 357.0), handle.tell() - 4)

    spans = scan_zone_spans(data, marker_at + 4, "<", zones, len(var_names))

    assert len(spans) == len(zones)
    assert spans[0].start == marker_at + 4
    for earlier, later in itertools.pairwise(spans):
        assert earlier.end == later.start
        assert earlier.size > 0


def test_variable_size_fe_zones_are_refused_not_mis_sized() -> None:
    """FEPOLYGON/FEPOLYHEDRON connectivity is variable-length.

    Sizing it with the fixed nodes-per-element table would walk the stream to
    the wrong offset and emit a corrupt fixture that parses as garbage, so the
    scanner refuses it instead. No dataset here uses these zone types; the guard
    exists so that adding one later is a deliberate change.
    """
    data = struct.pack("<f", 299.0) + struct.pack("<iii", 0, 0, -1)
    zone = {
        "index": 0,
        "name": "poly zone",
        "zone_type": "FEPOLYGON",
        "imax": 4,
        "jmax": 2,
        "kmax": 1,
    }

    with pytest.raises(FixtureError, match="FEPOLYGON"):
        scan_zone_spans(data, 0, "<", [zone], 0)


def test_a_supported_fe_zone_is_sized_from_its_element_count() -> None:
    """The positive case for the same arithmetic: FETRIANGLE is fixed-size."""
    data = struct.pack("<f", 299.0) + struct.pack("<iii", 0, 0, -1)
    zone = {
        "index": 0,
        "name": "tri zone",
        "zone_type": "FETRIANGLE",
        "imax": 0,
        "jmax": 2,
        "kmax": 1,
    }

    (span,) = scan_zone_spans(data, 0, "<", [zone], 0)

    # 4 marker + 12 flags + 2 elements * 3 nodes * 4 bytes of connectivity.
    assert span.size == 4 + 12 + 24
