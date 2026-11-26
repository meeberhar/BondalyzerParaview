"""Render a fitted :class:`~boxmaker.box.Box` as text and as a box file.

Two renderings are produced:

* a human-readable summary for stdout, and
* a machine-readable box file in the style of the ``GRID`` block of
  ``Examp_Densf.run``: an ``ORIGIN`` line followed by one line per box edge
  holding the unit direction and that edge's length.

Numbers are written with a fixed format so that identical inputs give
byte-identical files.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from boxmaker.atoms import AtomSelection
from boxmaker.box import Box
from boxmaker.runfile import Atom, RunfileGeometry
from boxmaker.setupfile import Setup

__all__ = [
    "DEFAULT_BOX_SUFFIX",
    "NUMBER_FORMAT",
    "box_file_text",
    "default_box_path",
    "format_number",
    "summary_text",
    "write_box_file",
]

#: Fixed decimal format for every number that is written out.
NUMBER_FORMAT: Final[str] = "%.8f"

#: Extension of the generated box file (``.grid`` -- the repo ``.gitignore``
#: excludes ``.txt`` and ``.run``).
DEFAULT_BOX_SUFFIX: Final[str] = ".grid"


def format_number(value: float) -> str:
    """Return ``value`` in the fixed output format, normalising ``-0.0`` to ``0.0``."""
    text = NUMBER_FORMAT % value
    if float(text) == 0.0:
        text = NUMBER_FORMAT % 0.0
    return text


def _format_vector(values: Sequence[float]) -> str:
    """Return three numbers on one line, right-padded to a fixed column width."""
    parts = [format_number(float(value)) for value in values]
    return "  ".join(f"{part:>12s}" for part in parts)


def _format_triplet(values: Sequence[float]) -> str:
    """Return three numbers as a compact ``"a, b, c"`` list."""
    return ", ".join(format_number(float(value)) for value in values)


def box_file_text(box: Box, comment: str | None = None) -> str:
    """Return the contents of the box file for ``box``.

    Args:
        box: The fitted box.
        comment: Optional single-line header comment.

    Returns:
        The file text, ending in a newline.  Layout::

            # <comment>
            # origin and lengths in angstrom; each row is "ux uy uz length"
            ORIGIN   o_x   o_y   o_z
              u1x   u1y   u1z   L1
              u2x   u2y   u2z   L2
              u3x   u3y   u3z   L3
    """
    lines: list[str] = []
    if comment:
        lines.append(f"# {comment}")
    lines.append("# BoxMaker box: origin and edge lengths in angstrom.")
    lines.append(
        "# Each direction row is 'ux uy uz length' with (ux, uy, uz) a unit vector."
    )
    lines.append(f"ORIGIN {_format_vector(box.origin)}")
    for unit, length in zip(
        (box.frame.u1, box.frame.u2, box.frame.u3), box.lengths, strict=True
    ):
        lines.append(f"{_format_vector(unit)}  {format_number(float(length)):>12s}")
    return "\n".join(lines) + "\n"


def default_box_path(geometry: RunfileGeometry) -> Path:
    """Return ``<dir of .run>/<stem of .run>_box.grid``."""
    return geometry.source.with_name(f"{geometry.source.stem}_box{DEFAULT_BOX_SUFFIX}")


def write_box_file(
    box: Box,
    path: Path,
    geometry: RunfileGeometry,
    setup: Setup,
    selection: AtomSelection,
) -> Path:
    """Write :func:`box_file_text` to ``path``, creating parent directories.

    Args:
        box: The fitted box.
        path: Destination file.
        geometry: Source geometry, named in the header comment.
        setup: Parameters used, summarised in the header comment.
        selection: The atoms the box was fitted to.

    Returns:
        The path written.

    Raises:
        OSError: If the file cannot be created.
    """
    comment = (
        f"from {geometry.source.name} | atom list = {setup.atom_list} | "
        f"atoms {' '.join(selection.labels)} | pad = {format_number(setup.pad)}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(box_file_text(box, comment=comment), encoding="utf-8")
    return path


def _atom_line(atom: Atom) -> str:
    """Return one table row for ``atom``."""
    return (
        f"  {atom.index:4d}  {atom.symbol:<2s} "
        f"{format_number(float(atom.xyz[0])):>12s} "
        f"{format_number(float(atom.xyz[1])):>12s} "
        f"{format_number(float(atom.xyz[2])):>12s}"
    )


def summary_text(
    geometry: RunfileGeometry,
    setup: Setup,
    selection: AtomSelection,
    box: Box,
    output_path: Path,
) -> str:
    """Return the human-readable report of a completed run.

    Args:
        geometry: The parsed ``.run`` file.
        setup: The parsed parameters.
        selection: The resolved atom subset.
        box: The fitted box.
        output_path: Where the box file was written.

    Returns:
        Multi-line report text ending in a newline.
    """
    axis_names = ("x1", "y1", "z1")
    lines: list[str] = []

    lines.append(f"run file      : {geometry.source}")
    lines.append(f"setup file    : {setup.source if setup.source else '<text>'}")
    lines.append(f"atoms in file : {len(geometry.atoms)} ({geometry.units})")
    for note in (*geometry.notes, *setup.notes):
        lines.append(f"  note        : {note}")

    lines.append("")
    lines.append(
        f"subset        : {len(selection.atoms)} atoms  [{', '.join(selection.labels)}]"
    )
    lines.append("   idx  el           x            y            z")
    for atom in selection.atoms:
        lines.append(_atom_line(atom))
    for note in selection.notes:
        lines.append(f"  note        : {note}")

    lines.append("")
    lines.append("box frame (unit vectors, native xyz components)")
    for name, unit in zip(
        axis_names, (box.frame.u1, box.frame.u2, box.frame.u3), strict=True
    ):
        lines.append(f"   {name} -> {_format_vector(unit)}")
    handed = "right" if box.frame.is_right_handed else "left"
    lines.append(
        f"   orthogonality: max |u_i.u_j| = {format_number(box.frame.max_offdiag_dot)}"
    )
    lines.append(f"   handedness   : {handed}")

    lines.append("")
    lines.append(f"pad           : {format_number(box.pad)} {geometry.units}")
    lines.append("extrema of the subset in the box frame")
    for name, low, high in zip(axis_names, box.local_min, box.local_max, strict=True):
        lines.append(
            f"   {name}min = {format_number(float(low)):>12s}   "
            f"{name}max = {format_number(float(high)):>12s}"
        )
    lines.append(f"   box origin in frame : [{_format_triplet(box.origin_local)}]")
    lines.append(f"   far corner in frame : [{_format_triplet(box.far_local)}]")

    lines.append("")
    lines.append("RESULT")
    lines.append(f"   origin (native xyz) : {_format_vector(box.origin)}")
    edge_names = ("v1", "v2", "v3")
    for edge, length in zip(edge_names, box.lengths, strict=True):
        lines.append(f"   length along {edge}    : {format_number(float(length))}")
    lines.append(f"   volume              : {format_number(box.volume)}")
    lines.append(f"box file        : {output_path}")
    return "\n".join(lines) + "\n"
