"""Slice selected zones out of a research Tecplot ``.plt`` into a small ``.plt``.

Why this exists
---------------
The research datasets (``ethene4.plt`` and friends, 200 MB - 2 GB each) live in the
external, git-ignored ``../Data/PLT`` directory and are treated as **ephemeral**.
Repository tests must not depend on them, so the tests use small fixtures committed
under ``tests/fixtures/plt/``.

A Tecplot ``.plt`` is a binary stream: the header describes every zone, and the data
section holds one self-contained block per zone (formats, min/max, then the arrays).
A zone block therefore needs no seeking, which means a subset of zones can be copied
out verbatim as long as the header and the data blocks stay in the same order. That
is exactly what this tool does:

1. parse the header,
2. walk the data stream, recording the byte span of every zone,
3. emit a new file with the original header (variables, dataset aux, variable aux)
   restricted to the selected zones, followed by their original bytes.

The selected zones keep their original variable indices, so no variable can be
dropped; the full variable table is copied.

Format notes (learned by byte inspection, easy to get wrong):
* A ``.plt`` string is **four bytes per character** (UTF-32-LE) terminated by a
  zero word -- not UTF-8 bytes.
* The file opens with ``#!TDV112``, an endianness word (1 = little), and a file-type
  word, then the title.
* The header ends immediately after the ``357.0f`` data-section marker.

Usage
-----
    uv run python tools/make_plt_fixture.py            # regenerate the committed set
    uv run python tools/make_plt_fixture.py --check     # verify, write nothing
    uv run python tools/make_plt_fixture.py --list -s ethene4.plt

The source datasets are read from ``$BONDALYZER_PLT_DIR``, defaulting to
``<repo>/../Data/PLT``.
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gba_topology2.src.data_paths import plt_dir as default_plt_dir

FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "plt"

#: Tecplot zone-type codes, as written in the zone header.
ZONE_TYPE_CODES: dict[str, int] = {
    "ORDERED": 0,
    "FELINESEG": 1,
    "FETRIANGLE": 2,
    "FEQUADRILATERAL": 3,
    "FETETRAHEDRON": 4,
    "FEBRICK": 5,
    "FEPOLYGON": 6,
    "FEPOLYHEDRON": 7,
}

#: Nodes per element for the classic FE types, used to size the connectivity array.
NODES_PER_ELEMENT: dict[str, int] = {
    "FELINESEG": 2,
    "FETRIANGLE": 3,
    "FEQUADRILATERAL": 4,
    "FETETRAHEDRON": 4,
    "FEBRICK": 8,
}

#: Variable data formats: 1=Float32, 2=Float64, 3=Int32, 4=Int16, 5=UInt8.
FORMAT_ITEMSIZE: dict[int, int] = {1: 4, 2: 8, 3: 4, 4: 2, 5: 1}

MARKER_ZONE = 299.0
MARKER_DATA_SECTION = 357.0
MARKER_DATASET_AUX = 799.0
MARKER_VARIABLE_AUX = 899.0


class FixtureError(RuntimeError):
    """Raised when a fixture cannot be sliced from the source dataset."""


@dataclass(frozen=True)
class ZoneSpan:
    """Byte span of one zone's data block inside the source file.

    Attributes:
        index: Zero-based zone index in the source file.
        name: Zone name from the zone header.
        start: Offset of the zone's ``299.0f`` data marker.
        end: Offset just past the last byte belonging to the zone.
    """

    index: int
    name: str
    start: int
    end: int

    @property
    def size(self) -> int:
        """Number of bytes in the zone's data block."""
        return self.end - self.start


@dataclass(frozen=True)
class FixtureSpec:
    """One committed fixture: which zones of which source file it contains.

    Attributes:
        output: Path of the ``.plt`` to write.
        source_name: File name (relative to the PLT directory) to slice from.
        zone_names: Zone names to keep, in source order.
        description: Human-readable note printed by ``--list``.
    """

    output: Path
    source_name: str
    zone_names: tuple[str, ...]
    description: str
    extracted_zone_names: tuple[str, ...] | None = None
    """Zone names the converter is expected to *extract*.

    Defaults to ``zone_names``. Set it when the fixture slices zones the GBA
    converter deliberately ignores (an ``Atoms`` zone is not a basin surface),
    so ``verify_fixture`` checks the parse without demanding a block per zone.
    """


#: The fixtures the repository's tests depend on.
FIXTURES: tuple[FixtureSpec, ...] = (
    FixtureSpec(
        output=FIXTURE_ROOT / "ethene4_atom1_sphere.plt",
        source_name="ethene4.plt",
        zone_names=("C 1 Sphere",),
        description=(
            "Atom #1 (C1) scalar-field sphere from ethene4.plt: 995 nodes, "
            "1986 FETRIANGLE elements, 15 condensed fields. Drives the "
            "sphere_viewer parameter load/export tests."
        ),
    ),
    FixtureSpec(
        output=FIXTURE_ROOT / "arwen_atoms4_26_spheres.plt",
        source_name="arwen.plt",
        zone_names=("C 4 Sphere", "H 26 Sphere"),
        description=(
            "Two atom spheres (C4, H26) from arwen.plt, whose 33-atom molecule "
            "has only 6 analysed atoms. The pair reproduces the real defect in "
            "a committed file: a multi-atom dataset with a numbering gap and NO "
            "atom #1, so a viewer that assumes atom 1 exists fails here exactly "
            "as it fails on the full dataset. Drives the atom-inventory tests."
        ),
    ),
    FixtureSpec(
        output=FIXTURE_ROOT / "arwen_atoms_only.plt",
        source_name="arwen.plt",
        zone_names=("Atoms (B)", "Atoms (C)", "Atoms (H)"),
        # The GBA converter deliberately ignores Atoms zones, so the fixture
        # parses to zero extracted blocks while still declaring 33 atoms.
        extracted_zone_names=(),
        description=(
            "The three Atoms zones of arwen.plt (1 B + 11 C + 21 H = the whole "
            "33-atom molecule) and no sphere zones: a molecule that has been "
            "described but never analysed. Drives the 'no AtomSphereData zones "
            "at all' path of the atom inventory and the sphere lookup."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Tecplot primitives
# ---------------------------------------------------------------------------


def encode_int_str(text: str, endian: str = "<") -> bytes:
    """Encode a string in Tecplot's four-bytes-per-character form.

    Args:
        text: The string to encode.
        endian: ``"<"`` for little-endian, ``">"`` for big-endian.

    Returns:
        One 32-bit word per character followed by a zero terminator word.
    """
    words = b"".join(struct.pack(f"{endian}I", ord(ch)) for ch in text)
    return words + struct.pack(f"{endian}I", 0)


def zone_point_count(zone: dict[str, Any]) -> int:
    """Return the number of points whose arrays are stored for one zone.

    Args:
        zone: A zone dictionary from ``parse_tecplot_header``.

    Returns:
        ``imax * jmax * kmax`` for ORDERED zones, else ``imax`` (the node count).
    """
    if zone["zone_type"] == "ORDERED":
        return int(zone["imax"]) * int(zone["jmax"]) * int(zone["kmax"])
    return int(zone["imax"])


def scan_zone_spans(
    data: bytes,
    data_start: int,
    endian: str,
    zones: list[dict[str, Any]],
    num_vars: int,
) -> list[ZoneSpan]:
    """Locate the byte span of every zone's data block.

    Mirrors the reader in ``plt_gba_to_vtm.parse_zone_data`` exactly: the zone
    marker, the per-variable formats, the passive/sharing flags, the min/max
    pairs, one array per non-passive non-shared variable, then the connectivity
    array for classic FE zones.

    Args:
        data: The whole source file.
        data_start: Offset just past the ``357.0f`` data-section marker.
        endian: ``"<"`` or ``">"``.
        zones: Parsed zone headers, in file order.
        num_vars: Number of variables in the file.

    Returns:
        One :class:`ZoneSpan` per zone, in file order.

    Raises:
        FixtureError: If the stream does not line up with the zone headers.
    """
    pos = data_start
    spans: list[ZoneSpan] = []
    for zone in zones:
        start = pos
        marker = struct.unpack_from(f"{endian}f", data, pos)[0]
        if abs(marker - MARKER_ZONE) > 1e-4:
            raise FixtureError(
                f"zone {zone['index']} ({zone['name']!r}): expected data marker "
                f"299.0 at offset {start}, found {marker}"
            )
        pos += 4

        formats = [
            struct.unpack_from(f"{endian}i", data, pos + 4 * i)[0]
            for i in range(num_vars)
        ]
        pos += 4 * num_vars

        has_passive = struct.unpack_from(f"{endian}i", data, pos)[0]
        pos += 4
        passive = (
            [
                struct.unpack_from(f"{endian}i", data, pos + 4 * i)[0]
                for i in range(num_vars)
            ]
            if has_passive
            else [0] * num_vars
        )
        if has_passive:
            pos += 4 * num_vars

        has_sharing = struct.unpack_from(f"{endian}i", data, pos)[0]
        pos += 4
        sharing = (
            [
                struct.unpack_from(f"{endian}i", data, pos + 4 * i)[0]
                for i in range(num_vars)
            ]
            if has_sharing
            else [0] * num_vars
        )
        if has_sharing:
            pos += 4 * num_vars

        conn_share = struct.unpack_from(f"{endian}i", data, pos)[0]
        pos += 4

        for i in range(num_vars):
            if sharing[i] == 0:
                pos += 16  # float64 min and max

        n_points = zone_point_count(zone)
        for i in range(num_vars):
            if passive[i] != 0 or sharing[i] != 0:
                continue
            itemsize = FORMAT_ITEMSIZE.get(formats[i], 4)
            pos += n_points * itemsize

        if zone["zone_type"] in ("FEPOLYGON", "FEPOLYHEDRON"):
            raise FixtureError(
                f"zone {zone['index']} ({zone['name']!r}): {zone['zone_type']} "
                "connectivity is variable-size and this slicer cannot size it; "
                "choose a zone of a supported type (see --list)"
            )

        nodes_per_elem = NODES_PER_ELEMENT.get(zone["zone_type"], 0)
        if nodes_per_elem and conn_share <= 0:
            pos += int(zone["jmax"]) * nodes_per_elem * 4

        spans.append(
            ZoneSpan(index=zone["index"], name=zone["name"], start=start, end=pos)
        )

    return spans


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _append_zone_header(
    out: bytearray, zone: dict[str, Any], endian: str, remap_parent: dict[int, int]
) -> None:
    """Append one zone header (with its aux entries) to ``out``.

    Args:
        out: The output buffer, appended to in place.
        zone: The parsed zone header.
        endian: ``"<"`` or ``">"``.
        remap_parent: Maps source zone index to new index, so parent references
            stay valid when zones are dropped.
    """
    out += struct.pack(f"{endian}f", MARKER_ZONE)
    out += encode_int_str(zone["name"] or "", endian)

    # Tecplot zone references are 1-based (see the sharing flags in
    # parse_zone_data); -1 means "no parent".
    parent = int(zone["parent_zone"])
    if parent >= 1:
        new_parent = remap_parent.get(parent - 1)
        if new_parent is None:
            raise FixtureError(
                f"zone {zone['name']!r}: parent zone {parent} was not selected"
            )
        parent = new_parent + 1
    out += struct.pack(f"{endian}i", parent)
    out += struct.pack(f"{endian}i", int(zone["strand_id"]))
    out += struct.pack(f"{endian}d", float(zone["solution_time"]))
    out += struct.pack(f"{endian}i", int(zone["color"]))

    code = ZONE_TYPE_CODES.get(zone["zone_type"])
    if code is None:
        raise FixtureError(
            f"zone {zone['name']!r}: unsupported zone type {zone['zone_type']}"
        )
    out += struct.pack(f"{endian}i", code)
    out += struct.pack(f"{endian}i", 0)  # variable location: all nodal
    out += struct.pack(f"{endian}i", 0)  # user-defined
    out += struct.pack(f"{endian}i", 0)  # misc flags

    if code == 0:  # ORDERED
        out += struct.pack(
            f"{endian}iii", int(zone["imax"]), int(zone["jmax"]), int(zone["kmax"])
        )
    else:
        out += struct.pack(
            f"{endian}iiiii", int(zone["imax"]), int(zone["jmax"]), 0, 0, 0
        )

    for key, value in zone["aux"].items():
        out += struct.pack(f"{endian}i", 1)
        out += encode_int_str(key, endian)
        out += struct.pack(f"{endian}i", 0)
        out += encode_int_str(value, endian)
    out += struct.pack(f"{endian}i", 0)  # end of zone aux


def build_fixture_bytes(
    source: Path,
    zone_names: tuple[str, ...],
    title: str = "BondalyzerParaview test fixture",
) -> bytes:
    """Slice the named zones out of a Tecplot ``.plt`` into a new ``.plt``.

    Args:
        source: Path of the source ``.plt`` file.
        zone_names: Zone names to keep, matched exactly.
        title: Title recorded in the new file.

    Returns:
        The bytes of a valid Tecplot binary file containing only those zones.

    Raises:
        FixtureError: If the source is not a Tecplot binary, a requested zone is
            missing, or the data stream does not line up with the headers.
    """
    from BondalyzerParaView.plt_gba_to_vtm import parse_tecplot_header

    data = source.read_bytes()
    if not data.startswith(b"#!TDV"):
        raise FixtureError(f"{source}: not a Tecplot binary file")

    endian = "<" if struct.unpack_from("<I", data, 8)[0] == 1 else ">"
    if endian != "<":
        raise FixtureError(f"{source}: big-endian Tecplot files are not supported")

    import io

    handle = io.BytesIO(data)
    handle.seek(12)  # past magic, endianness word, file-type word
    file_info, var_names, zones, dataset_aux, variable_aux = parse_tecplot_header(
        handle, endian
    )
    num_vars = len(var_names)

    marker_bytes = struct.pack(f"{endian}f", MARKER_DATA_SECTION)
    marker_at = data.find(marker_bytes, handle.tell() - 4)
    if marker_at == -1:
        raise FixtureError(f"{source}: no data section marker (357.0) found")
    data_start = marker_at + 4

    spans = scan_zone_spans(data, data_start, endian, zones, num_vars)

    by_name: dict[str, tuple[dict[str, Any], ZoneSpan]] = {}
    for zone, span in zip(zones, spans):
        by_name.setdefault(zone["name"], (zone, span))

    selected: list[tuple[dict[str, Any], ZoneSpan]] = []
    for name in zone_names:
        found = by_name.get(name)
        if found is None:
            raise FixtureError(
                f"{source}: zone {name!r} not found; "
                f"{len(zones)} zones available (use --list to see them)"
            )
        selected.append(found)

    remap_parent = {int(old["index"]): new for new, (old, _) in enumerate(selected)}

    out = bytearray()
    out += b"#!TDV112"
    out += struct.pack(f"{endian}I", 1)  # little endian
    out += struct.pack(f"{endian}I", int(file_info.get("file_type") or 0))
    out += encode_int_str(title, endian)
    out += struct.pack(f"{endian}I", num_vars)
    for name in var_names:
        out += encode_int_str(name or "", endian)

    for key, value in dataset_aux.items():
        out += struct.pack(f"{endian}f", MARKER_DATASET_AUX)
        out += encode_int_str(key, endian)
        out += struct.pack(f"{endian}i", 0)
        out += encode_int_str(value, endian)

    for var_index, name in enumerate(var_names):
        for key, value in variable_aux.get(name, {}).items():
            out += struct.pack(f"{endian}f", MARKER_VARIABLE_AUX)
            out += struct.pack(f"{endian}i", var_index)
            out += encode_int_str(key, endian)
            out += struct.pack(f"{endian}i", 0)
            out += encode_int_str(value, endian)

    for zone, _ in selected:
        _append_zone_header(out, zone, endian, remap_parent)

    out += struct.pack(f"{endian}f", MARKER_DATA_SECTION)
    for _, span in selected:
        out += data[span.start : span.end]

    return bytes(out)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_fixture(path: Path, expected_zones: tuple[str, ...]) -> list[dict[str, Any]]:
    """Read a fixture back and confirm it parses with the expected zones.

    Args:
        path: The fixture file to check.
        expected_zones: Zone names the fixture must contain.

    Returns:
        One metadata dictionary per extracted block, from
        ``extract_gba_zones_from_plt``.

    Raises:
        FixtureError: If the fixture does not parse or is missing a zone.
    """
    from BondalyzerParaView.plt_gba_to_vtm import extract_gba_zones_from_plt
    from gba_topology2.src.sphere_viewer import extract_atom_sphere_mesh  # noqa: F401

    mb, meta = extract_gba_zones_from_plt(
        str(path),
        output_vtm=None,
        include_sphere_patches=True,
        include_surfaces=True,
        include_atom_spheres=True,
    )
    names = {entry.get("name") for entry in meta}
    missing = [name for name in expected_zones if name not in names]
    if missing:
        raise FixtureError(f"{path.name}: parsed without zones {missing}")
    if mb.GetNumberOfBlocks() != len(expected_zones):
        raise FixtureError(
            f"{path.name}: parsed {mb.GetNumberOfBlocks()} blocks, "
            f"expected {len(expected_zones)}"
        )
    return meta


def list_zones(source: Path) -> list[dict[str, Any]]:
    """Return the zone headers of a source dataset (for ``--list``).

    Args:
        source: Path of the ``.plt`` to inspect.

    Returns:
        The parsed zone header dictionaries, in file order.
    """
    import io

    from BondalyzerParaView.plt_gba_to_vtm import parse_tecplot_header

    data = source.read_bytes()
    endian = "<" if struct.unpack_from("<I", data, 8)[0] == 1 else ">"
    handle = io.BytesIO(data)
    handle.seek(12)
    _, _, zones, _, _ = parse_tecplot_header(handle, endian)
    return zones


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def generate(
    spec: FixtureSpec, plt_dir: Path, check: bool = False
) -> tuple[Path, int, int]:
    """Build (and verify) one fixture.

    Args:
        spec: Which zones to slice and where to write them.
        plt_dir: Directory holding the source datasets.
        check: Verify the committed fixture instead of writing it.

    Returns:
        Tuple of (output path, bytes written, bytes on disk).

    Raises:
        FixtureError: If the source is missing or the fixture does not verify.
    """
    source = plt_dir / spec.source_name
    if not source.is_file():
        raise FixtureError(
            f"source dataset not found: {source}\n"
            f"Set BONDALYZER_PLT_DIR to the directory holding the research .plt files "
            f"(default: {default_plt_dir()})"
        )

    payload = build_fixture_bytes(source, spec.zone_names)
    spec.output.parent.mkdir(parents=True, exist_ok=True)

    if check:
        if not spec.output.is_file():
            raise FixtureError(
                f"{spec.output}: missing (run without --check to generate)"
            )
        on_disk = spec.output.read_bytes()
        if on_disk != payload:
            raise FixtureError(
                f"{spec.output} is stale ({len(on_disk)} bytes on disk, "
                f"{len(payload)} bytes generated); regenerate it"
            )
    else:
        spec.output.write_bytes(payload)

    expected = (
        spec.zone_names
        if spec.extracted_zone_names is None
        else spec.extracted_zone_names
    )
    verify_fixture(spec.output, expected)
    return spec.output, len(payload), spec.output.stat().st_size


def main(argv: list[str] | None = None) -> int:
    """Entry point for the fixture generator.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` on success, ``1`` on a :class:`FixtureError`.
    """
    parser = argparse.ArgumentParser(
        description="Slice committed test fixtures out of the research .plt datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-s",
        "--source",
        help="with --list: the .plt to inspect (name or path, e.g. ethene4.plt)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list the zones of --source and exit",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed fixtures are current; write nothing",
    )
    parser.add_argument(
        "--plt-dir",
        type=Path,
        default=default_plt_dir(),
        help="directory of source .plt files (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        if args.list:
            if not args.source:
                raise FixtureError("--list needs --source, e.g. --list -s ethene4.plt")
            source = Path(args.source)
            if not source.is_absolute():
                source = args.plt_dir / args.source
            if not source.is_file():
                raise FixtureError(f"source dataset not found: {source}")
            for zone in list_zones(source):
                aux = zone.get("aux", {})
                print(
                    f"{zone['index']:4d}  {zone['zone_type']:16s} "
                    f"nodes={zone['imax']:<8} elems={zone['jmax']:<8} "
                    f"{aux.get('ZoneType', ''):24s} {zone['name']}"
                )
            return 0

        for spec in FIXTURES:
            path, written, on_disk = generate(spec, args.plt_dir, check=args.check)
            verb = "verified" if args.check else "wrote"
            rel = path.relative_to(REPO_ROOT)
            print(f"{verb} {rel} ({on_disk} bytes, {written} generated)")
            print(f"       {spec.description}")
        return 0
    except FixtureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
