"""CSV export of basin field integrations.

Writes the integrated field values of the whole atom sphere ("Atomic Basin")
and of every maximum and minimum basin to a ``<stem>_Basin_Integrations.csv``
file beside the loaded ``.plt`` dataset.

The file format is::

    Atom Name, Basin Name, Focus X Pos., Focus Y Pos., Focus Z Pos., <pretty field>, ...

with one row for the full sphere (``Basin Name == "Atomic Basin"``) followed
by one row per basin.  Integrated values are written with :func:`repr` of the
float (shortest round-trip representation) so no precision is lost.

Row order is deterministic: the Atomic Basin row first, then maximum basins
sorted by basin id, then minimum basins sorted by basin id.  This module is
pure (no VTK, no trame) so both the viewer and ``diagnose_params.py`` share it.

Append semantics (m03271): if the target file does not exist, or exists but is
empty, the header and rows are written.  If the file exists and its header line
equals the header we would write, the rows are appended.  If the header
differs, the next free counter name (``_2``, ``_3``, ...) is used instead, so
the original file is never rewritten.
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ATOMIC_BASIN_NAME",
    "BASIN_INTEGRATION_CSV_SUFFIX",
    "FOCUS_COLUMNS",
    "BasinIntegrationRow",
    "basin_integration_csv_header",
    "basin_integration_csv_line",
    "basin_integration_csv_path",
    "basin_integration_csv_rows",
    "write_basin_integration_csv",
]

#: Name written in the ``Basin Name`` column for the full-sphere integration.
ATOMIC_BASIN_NAME = "Atomic Basin"

#: Suffix of the export file, appended to the ``.plt`` stem.
BASIN_INTEGRATION_CSV_SUFFIX = "_Basin_Integrations.csv"

#: Fixed leading columns common to every row.
FOCUS_COLUMNS: tuple[str, ...] = (
    "Atom Name",
    "Basin Name",
    "Focus X Pos.",
    "Focus Y Pos.",
    "Focus Z Pos.",
)


@dataclass(frozen=True)
class BasinIntegrationRow:
    """One basin's row for the CSV export.

    Attributes:
        basin_name: Basin identifier (e.g. ``"MIN_793"`` or ``"E-MAX_MC3"``).
        focus: World-frame ``(x, y, z)`` position of the basin's (reduced)
            critical-point focus.
        integrals: Mapping from canonical field name to integrated value.
    """

    basin_name: str
    focus: tuple[float, float, float]
    integrals: Mapping[str, float]


def basin_integration_csv_path(
    plt_path: str | os.PathLike[str],
    counter: int = 1,
) -> str:
    """Return the export CSV path beside the given ``.plt`` file.

    The file lands in the same directory as ``plt_path`` and is named
    ``<plt stem>_Basin_Integrations.csv``; a ``counter`` above ``1`` appends
    ``_<counter>`` before the suffix (``..._Basin_Integrations_2.csv``).

    Args:
        plt_path: Path to the loaded ``.plt`` dataset.
        counter: 1 for the base name, 2+ for the collision fallback names.

    Returns:
        Absolute-or-relative path string in the same directory as ``plt_path``.
    """
    path = os.fspath(plt_path)
    directory = os.path.dirname(os.path.abspath(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    base = f"{stem}{BASIN_INTEGRATION_CSV_SUFFIX}"
    if counter <= 1:
        return os.path.join(directory, base)
    root, ext = os.path.splitext(base)
    return os.path.join(directory, f"{root}_{counter}{ext}")


def basin_integration_csv_header(pretty_names: Sequence[str]) -> list[str]:
    """Return the CSV header row.

    Args:
        pretty_names: Pretty field names (the ``Select Field`` dropdown
            titles) in the order the columns should appear.

    Returns:
        The five fixed focus/name columns followed by ``pretty_names``.
    """
    return [*FOCUS_COLUMNS, *pretty_names]


def basin_integration_csv_line(cells: Sequence[str]) -> str:
    """Render one CSV line (without a trailing newline).

    Args:
        cells: Column strings for the row.

    Returns:
        A CSV-escaped line string; no line terminator is included.
    """
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="").writerow(cells)
    return buffer.getvalue()


def _repr_float(value: float) -> str:
    """Return the full-precision round-trip string for a number.

    Args:
        value: Numeric value.

    Returns:
        ``repr(float(value))``, i.e. the shortest string that round-trips.
    """
    return repr(float(value))


def basin_integration_csv_rows(
    atom_name: str,
    sphere_center: Sequence[float],
    field_names: Sequence[str],
    sphere_integrals: Mapping[str, float],
    basins: Sequence[BasinIntegrationRow],
) -> list[list[str]]:
    """Build the data rows (everything after the header line).

    The first row is the full-sphere (``Atomic Basin``) integration with the
    sphere centre as its focus; the remaining rows are ``basins`` in the given
    order.

    Args:
        atom_name: Atom label as shown by the viewer (e.g. ``"C9"``).
        sphere_center: World-frame ``(x, y, z)`` centre of the atom sphere.
        field_names: Canonical field names in column order.
        sphere_integrals: Full-sphere integrals keyed by canonical field name.
        basins: Basin rows in the order they should appear.

    Returns:
        List of rows, each a list of string cells matching
        :func:`basin_integration_csv_header`.
    """
    rows: list[list[str]] = [
        [
            atom_name,
            ATOMIC_BASIN_NAME,
            _repr_float(sphere_center[0]),
            _repr_float(sphere_center[1]),
            _repr_float(sphere_center[2]),
            *(
                _repr_float(sphere_integrals.get(name, float("nan")))
                for name in field_names
            ),
        ]
    ]
    for basin in basins:
        rows.append(
            [
                atom_name,
                basin.basin_name,
                _repr_float(basin.focus[0]),
                _repr_float(basin.focus[1]),
                _repr_float(basin.focus[2]),
                *(
                    _repr_float(basin.integrals.get(name, float("nan")))
                    for name in field_names
                ),
            ]
        )
    return rows


def _first_line(path: str) -> str:
    """Read the first line of a text file without its terminator.

    Args:
        path: File path to read.

    Returns:
        The first line with trailing ``\\r``/``\\n`` stripped, or ``""`` when
        the file is empty.
    """
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.readline().rstrip("\r\n")


def write_basin_integration_csv(
    plt_path: str | os.PathLike[str],
    atom_name: str,
    sphere_center: Sequence[float],
    field_names: Sequence[str],
    pretty_names: Mapping[str, str],
    sphere_integrals: Mapping[str, float],
    basins: Sequence[BasinIntegrationRow],
) -> str:
    """Write (or append) the basin integration CSV beside ``plt_path``.

    The target file is ``<plt stem>_Basin_Integrations.csv`` in the directory
    of ``plt_path``.  If the file is missing or empty it is created with the
    header and the rows.  If it exists and its first line equals the header
    that would be written, the rows are appended.  Otherwise the next free
    ``_2``, ``_3``, ... file name is used and the original is left untouched.

    Args:
        plt_path: Path to the loaded ``.plt`` dataset.
        atom_name: Atom label for the ``Atom Name`` column.
        sphere_center: World-frame sphere centre for the ``Atomic Basin`` row.
        field_names: Canonical field names in column order.
        pretty_names: Mapping from canonical field name to pretty display name
            (the ``Select Field`` dropdown title); names not present fall back
            to the canonical name.
        sphere_integrals: Full-sphere integrals keyed by canonical field name.
        basins: Basin rows in output order.

    Returns:
        The path of the file actually written.

    Raises:
        OSError: If the target directory is not writable.
    """
    header_pretty = [pretty_names.get(name, name) for name in field_names]
    header_line = basin_integration_csv_line(
        basin_integration_csv_header(header_pretty)
    )
    rows = basin_integration_csv_rows(
        atom_name=atom_name,
        sphere_center=sphere_center,
        field_names=field_names,
        sphere_integrals=sphere_integrals,
        basins=basins,
    )
    body = [basin_integration_csv_line(row) for row in rows]

    counter = 1
    while True:
        candidate = basin_integration_csv_path(plt_path, counter=counter)
        if not os.path.exists(candidate) or os.path.getsize(candidate) == 0:
            with open(candidate, "w", encoding="utf-8", newline="") as handle:
                handle.write(header_line + "\n")
                handle.writelines(line + "\n" for line in body)
            return candidate
        if _first_line(candidate) == header_line:
            with open(candidate, "a", encoding="utf-8", newline="") as handle:
                handle.writelines(line + "\n" for line in body)
            return candidate
        counter += 1
