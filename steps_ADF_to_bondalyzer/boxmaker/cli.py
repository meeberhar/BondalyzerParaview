"""Command line front end: ``.run`` + ``densfsetup`` -> padded box.

Usage::

    python BoxMaker.py <path-to-.run> <path-to-densfsetup> [--output PATH]

The program reads the geometry, resolves the atom subset, fits the box in the
frame given by ``v1, v2, v3``, prints the result, and writes the box file.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from boxmaker.atoms import AtomSelection, AtomSelectionError, parse_atom_list
from boxmaker.box import Box, BoxGeometryError, compute_box
from boxmaker.report import (
    default_box_path,
    summary_text,
    write_box_file,
)
from boxmaker.runfile import RunfileError, RunfileGeometry, parse_runfile
from boxmaker.setupfile import Setup, SetupFileError, parse_setup

__all__ = ["BoxMakerError", "build_parser", "main", "run"]

#: Process exit code for a successful run.
EXIT_OK: Final[int] = 0

#: Process exit code for any user-facing failure.
EXIT_ERROR: Final[int] = 1

#: Every error type the pipeline is allowed to surface to the user.
USER_ERRORS: Final[tuple[type[Exception], ...]] = (
    RunfileError,
    SetupFileError,
    AtomSelectionError,
    BoxGeometryError,
    OSError,
)


class BoxMakerError(RuntimeError):
    """Raised by :func:`run` so callers can handle one error type."""


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the command line interface."""
    parser = argparse.ArgumentParser(
        prog="BoxMaker",
        description=(
            "Fit a padded box, aligned with user-supplied vectors v1/v2/v3, "
            "around a subset of the atoms of an ADF/AMS .run file."
        ),
    )
    parser.add_argument("runfile", type=Path, help="path to the ADF/AMS .run input")
    parser.add_argument(
        "setupfile",
        type=Path,
        help="path to the densfsetup parameter file (atom list, v1, v2, v3, pad)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "box file to write; defaults to the 'output' key of the setup file, "
            "else <run dir>/<run stem>_box.grid"
        ),
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="do not print the summary to stdout (the box file is still written)",
    )
    return parser


def run(
    runfile_path: Path,
    setupfile_path: Path,
    output_path: Path | None = None,
) -> tuple[RunfileGeometry, Setup, AtomSelection, Box, Path]:
    """Execute the whole pipeline.

    Args:
        runfile_path: Path of the ``.run`` file.
        setupfile_path: Path of the ``densfsetup`` file.
        output_path: Box file destination; ``None`` defers to the setup file and
            then to :func:`~boxmaker.report.default_box_path`.

    Returns:
        ``(geometry, setup, selection, box, written_path)``.

    Raises:
        BoxMakerError: Wrapping any parse, selection, geometry, or I/O failure.
    """
    try:
        geometry = parse_runfile(runfile_path)
        setup = parse_setup(setupfile_path)
        selection = parse_atom_list(setup.atom_list, geometry)
        box = compute_box(
            selection.atoms,
            setup.v1,
            setup.v2,
            setup.v3,
            pad=setup.pad,
            orthotol=setup.orthotol,
        )
        destination = output_path or setup.output or default_box_path(geometry)
        written = write_box_file(box, Path(destination), geometry, setup, selection)
    except USER_ERRORS as exc:
        raise BoxMakerError(str(exc)) from exc
    return geometry, setup, selection, box, written


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: parse arguments, run the pipeline, report the outcome.

    Args:
        argv: Argument list without the program name; ``None`` uses ``sys.argv``.

    Returns:
        ``0`` on success, ``1`` on a user-facing error.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        geometry, setup, selection, box, written = run(
            args.runfile, args.setupfile, args.output
        )
    except BoxMakerError as exc:
        print(f"BoxMaker: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if not args.quiet:
        sys.stdout.write(summary_text(geometry, setup, selection, box, written))
    return EXIT_OK
