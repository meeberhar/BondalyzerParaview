"""Read and display nuclear geometry from an AMS/ADF T41 (RKF) file.

Run this with AMS's Python interpreter so its ``scm.plams`` RKF reader is
available, for example::

    "$AMSBIN/amspython" steps_ADF_to_bondalyzer/read_t41.py molecule.t41

``--json`` writes the same records as one JSON object, which is the form
BoxViewer's T41 bridge reads.

The reported ``xyznuc`` values are the raw values stored in the file; no unit
conversion or coordinate reordering is performed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol

__all__ = [
    "T41Geometry",
    "T41ReadError",
    "format_geometry",
    "format_json",
    "main",
    "parse_labels",
    "read_geometry",
]


class T41ReadError(Exception):
    """Raised when a T41 file cannot provide the requested geometry records."""


class _KFReader(Protocol):
    """Minimal interface required from the AMS RKF reader."""

    def read(self, section: str, variable: str) -> object:
        """Return one value from an RKF section."""


@dataclass(frozen=True)
class T41Geometry:
    """The Geometry records needed to associate atom labels with coordinates.

    Attributes:
        labels: Atom labels in their original file order.
        xyznuc: Flat ``x, y, z`` coordinate values, three per atom.
        unit_of_length: Optional value of ``Geometry/unit of length``.
    """

    labels: tuple[str, ...]
    xyznuc: tuple[float, ...]
    unit_of_length: float | None


def parse_labels(value: object, count: int) -> tuple[str, ...]:
    """Convert the RKF character record into one label per nucleus.

    PLAMS returns fixed-width character records as one concatenated string.
    Some reader versions may instead return a sequence of strings; both forms
    are accepted.

    Args:
        value: Value returned by ``KFReader.read("Geometry", "labels")``.
        count: Number of nuclei from ``Geometry/nnuc``.

    Returns:
        Atom labels in the order stored in the file.

    Raises:
        T41ReadError: If the value does not contain exactly ``count`` labels.
    """
    if count <= 0:
        raise T41ReadError("Geometry/nnuc must be a positive integer")

    if isinstance(value, bytes):
        value = value.decode("latin-1")

    if isinstance(value, str):
        if len(value) % count != 0:
            raise T41ReadError(
                "Geometry/labels has an unexpected length "
                f"({len(value)} characters for {count} nuclei)"
            )
        width = len(value) // count
        fields = [value[index * width : (index + 1) * width] for index in range(count)]
    elif isinstance(value, Sequence):
        fields = list(value)
        if len(fields) != count:
            raise T41ReadError(
                f"Geometry/labels contains {len(fields)} values; expected {count}"
            )
    else:
        raise T41ReadError("Geometry/labels is not a character record")

    labels = []
    for index, field in enumerate(fields, start=1):
        if isinstance(field, bytes):
            field = field.decode("latin-1")
        if not isinstance(field, str):
            raise T41ReadError(f"Geometry/labels value {index} is not a string")
        label = field.strip(" \x00")
        if not label:
            raise T41ReadError(f"Geometry/labels value {index} is empty")
        labels.append(label)
    return tuple(labels)


def _float_values(value: object, name: str, expected_count: int) -> tuple[float, ...]:
    """Validate and normalize a numeric RKF value or array.

    Args:
        value: Value returned by the RKF reader.
        name: Record name used in any error message.
        expected_count: Required number of values.

    Returns:
        Values converted to Python floats.

    Raises:
        T41ReadError: If the record is not numeric or has the wrong length.
    """
    if isinstance(value, (int, float)):
        values: Sequence[object] = (value,)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = value
    else:
        raise T41ReadError(f"Geometry/{name} is not numeric")

    if len(values) != expected_count:
        raise T41ReadError(
            f"Geometry/{name} contains {len(values)} values; expected {expected_count}"
        )
    result = []
    for item in values:
        if not isinstance(item, (int, float)):
            raise T41ReadError(f"Geometry/{name} contains a non-numeric value")
        result.append(float(item))
    return tuple(result)


def read_geometry(path: str | Path) -> T41Geometry:
    """Read ``nnuc``, ``labels``, and ``xyznuc`` from an AMS/ADF T41 file.

    Args:
        path: Path to the ``.t41`` or other AMS RKF file.

    Returns:
        Parsed geometry. Coordinates remain in the file's stored units.

    Raises:
        T41ReadError: If AMS's RKF reader is unavailable or required records are
            missing or malformed.
    """
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise T41ReadError(f"file does not exist or is not a regular file: {file_path}")

    try:
        plams = import_module("scm.plams")
        reader_type = plams.KFReader
    except (ImportError, AttributeError) as exc:
        raise T41ReadError(
            "AMS's scm.plams KFReader is unavailable. Run this script with "
            'AMS Python, for example: "$AMSBIN/amspython '
            "steps_ADF_to_bondalyzer/read_t41.py <file.t41>"
        ) from exc

    reader: _KFReader = reader_type(str(file_path))
    try:
        count_value = reader.read("Geometry", "nnuc")
        if isinstance(count_value, bool) or not isinstance(count_value, int):
            raise T41ReadError("Geometry/nnuc is not an integer")
        count = count_value
        labels = parse_labels(reader.read("Geometry", "labels"), count)
        coordinates = _float_values(
            reader.read("Geometry", "xyznuc"), "xyznuc", 3 * count
        )
        try:
            unit_value = reader.read("Geometry", "unit of length")
        except KeyError:
            unit = None
        else:
            unit = _float_values(unit_value, "unit of length", 1)[0]
    except KeyError as exc:
        raise T41ReadError(f"required RKF record is missing: {exc}") from exc

    return T41Geometry(labels, coordinates, unit)


def format_geometry(geometry: T41Geometry, source: str | Path) -> str:
    """Render the geometry records as a terminal-readable table.

    Args:
        geometry: Parsed T41 geometry.
        source: Source filename shown in the report.

    Returns:
        Human-readable text with labels and all ``xyznuc`` triples.
    """
    lines = [
        f"File: {source}",
        f"Geometry/nnuc: {len(geometry.labels)}",
        "Geometry/labels:",
    ]
    lines.extend(
        f"  {index:>3}: {label}" for index, label in enumerate(geometry.labels, start=1)
    )
    unit_text = (
        f" (unit of length={geometry.unit_of_length:g})"
        if geometry.unit_of_length is not None
        else ""
    )
    lines.extend(
        [
            f"Geometry/xyznuc (x, y, z triples; values as stored{unit_text}):",
            f"  {'#':>3} {'label':>5} {'x':>16} {'y':>16} {'z':>16}",
        ]
    )
    for index, label in enumerate(geometry.labels):
        x, y, z = geometry.xyznuc[3 * index : 3 * index + 3]
        lines.append(f"  {index + 1:>3} {label:>5} {x:>16.9f} {y:>16.9f} {z:>16.9f}")
    return "\n".join(lines) + "\n"


def format_json(geometry: T41Geometry, source: str | Path) -> str:
    """Render the geometry records as a single JSON object.

    This is the machine-readable form consumed by BoxViewer's T41 bridge, so
    the values are emitted exactly as stored (no unit conversion) and the
    ``xyznuc`` array stays flat, three values per nucleus.

    Args:
        geometry: Parsed T41 geometry.
        source: Source filename recorded in the output.

    Returns:
        A JSON document with ``source``, ``nnuc``, ``labels``, ``xyznuc`` and
        ``unit_of_length`` keys, terminated by a newline.
    """
    payload = {
        "source": str(source),
        "nnuc": len(geometry.labels),
        "labels": list(geometry.labels),
        "xyznuc": list(geometry.xyznuc),
        "unit_of_length": geometry.unit_of_length,
    }
    return json.dumps(payload, sort_keys=True) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Display Geometry/labels and Geometry/xyznuc from a T41/RKF file."
    )
    parser.add_argument("file", type=Path, help="path to the .t41 or RKF file")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print the records as one JSON object instead of a text table",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the T41 reader command-line interface.

    Args:
        argv: Optional arguments, excluding the program name.

    Returns:
        Zero on success, one for a user-facing read error.
    """
    args = build_parser().parse_args(argv)
    try:
        geometry = read_geometry(args.file)
    except T41ReadError as exc:
        print(f"read_t41: error: {exc}", file=sys.stderr)
        return 1
    if args.as_json:
        sys.stdout.write(format_json(geometry, args.file))
    else:
        sys.stdout.write(format_geometry(geometry, args.file))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
