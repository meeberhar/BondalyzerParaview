"""Read the ``densfsetup`` parameter file.

The file is deliberately simple: ``key = value`` one per line, ``#`` or ``;``
starts a comment, blank lines are ignored, keys are case-insensitive and the
order is free.  ``!`` is *not* a comment character because the atom list uses it
for exclusions.

.. code-block:: ini

    atom list = B23, C26, C28-30
    v1 = 1 0 0
    v2 = 0 1 0
    v3 = 0 0 1
    pad = 1.0
    # output = ./mybox.grid

Required keys: ``atom list``, ``v1``, ``v2``, ``v3``.  Optional keys: ``pad``
(default 1.0 Angstrom), ``output`` (box file path), ``orthotol`` (orthogonality
tolerance, default 1e-4).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from boxmaker.numeric import Vec3, as_tuple3

__all__ = [
    "DEFAULT_ORTHOTOL",
    "DEFAULT_PAD",
    "KEY_ALIASES",
    "Setup",
    "SetupFileError",
    "parse_setup",
    "parse_setup_text",
]

#: Default padding on every side of the box, in Angstrom.
DEFAULT_PAD: Final[float] = 1.0

#: Default tolerance for the mutual-orthogonality check on ``v1, v2, v3``.
#: Kept in sync with :data:`boxmaker.box.DEFAULT_ORTHOTOL`.
DEFAULT_ORTHOTOL: Final[float] = 1e-4

#: Separator between a key and its value.
_ASSIGNMENT: Final[str] = "="

#: Canonical key names, mapped from every accepted spelling.
KEY_ALIASES: Final[dict[str, str]] = {
    "atomlist": "atom_list",
    "atom_list": "atom_list",
    "atoms": "atom_list",
    "subset": "atom_list",
    "v1": "v1",
    "v2": "v2",
    "v3": "v3",
    "pad": "pad",
    "padding": "pad",
    "output": "output",
    "outputfile": "output",
    "orthotol": "orthotol",
    "orthogonalitytolerance": "orthotol",
}

#: Keys that must appear in the file.
_REQUIRED: Final[tuple[str, ...]] = ("atom_list", "v1", "v2", "v3")

#: Splits a value into numeric fields on whitespace, commas and semicolons.
_FIELD_SPLIT: Final[re.Pattern[str]] = re.compile(r"[,\s;]+")


class SetupFileError(ValueError):
    """Raised when a ``densfsetup`` file is malformed or incomplete."""


@dataclass(frozen=True)
class Setup:
    """Parsed contents of a ``densfsetup`` file.

    Attributes:
        atom_list: Raw atom-list expression, resolved by :mod:`boxmaker.atoms`.
        v1: First box-edge direction, as given (not yet normalised).
        v2: Second box-edge direction, as given.
        v3: Third box-edge direction, as given.
        pad: Padding added on every side, in Angstrom.
        output: Explicit box-file path, or ``None`` to use the default.
        orthotol: Tolerance for the orthogonality check on the frame vectors.
        source: Path the parameters were read from.
        notes: Human-readable record of defaults that were applied.
    """

    atom_list: str
    v1: Vec3
    v2: Vec3
    v3: Vec3
    pad: float = DEFAULT_PAD
    output: Path | None = None
    orthotol: float = DEFAULT_ORTHOTOL
    source: Path | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def vectors(self) -> tuple[Vec3, Vec3, Vec3]:
        """Return ``(v1, v2, v3)`` as a tuple, in order."""
        return (self.v1, self.v2, self.v3)


def _strip_comment(line: str) -> str:
    """Drop a ``#``/``;`` comment from ``line`` and trim whitespace.

    ``!`` is deliberately **not** a comment marker here: in the ``atom list``
    value it introduces an exclusion (``all !1-17``).
    """
    for marker in ("#", ";"):
        pos = line.find(marker)
        if pos >= 0:
            line = line[:pos]
    return line.strip()


def _canonical_key(raw: str) -> str:
    """Return the canonical key name for ``raw``.

    Raises:
        SetupFileError: If the spelling is not recognised.
    """
    squashed = re.sub(r"[\s_\-]+", "", raw).lower()
    try:
        return KEY_ALIASES[squashed]
    except KeyError as exc:
        known = ", ".join(sorted(KEY_ALIASES))
        raise SetupFileError(
            f"unknown key {raw.strip()!r}; known keys are: {known}"
        ) from exc


def _parse_vector(name: str, value: str, line_no: int) -> Vec3:
    """Parse a ``"1 0 0"``-style vector.

    Raises:
        SetupFileError: If the value does not hold exactly three numbers.
    """
    fields = [token for token in _FIELD_SPLIT.split(value.strip()) if token]
    if len(fields) != 3:
        raise SetupFileError(
            f"line {line_no}: {name} needs exactly 3 numbers, got "
            f"{len(fields)} ({value.strip()!r})"
        )
    try:
        return as_tuple3([float(token) for token in fields])
    except ValueError as exc:
        raise SetupFileError(
            f"line {line_no}: {name} is not a vector of numbers ({value.strip()!r})"
        ) from exc


def _parse_float(name: str, value: str, line_no: int) -> float:
    """Parse a single numeric value.

    Raises:
        SetupFileError: If the value is not one number.
    """
    fields = [token for token in _FIELD_SPLIT.split(value.strip()) if token]
    if len(fields) != 1:
        raise SetupFileError(
            f"line {line_no}: {name} needs a single number, got {value.strip()!r}"
        )
    try:
        return float(fields[0])
    except ValueError as exc:
        raise SetupFileError(
            f"line {line_no}: {name} is not a number ({value.strip()!r})"
        ) from exc


def parse_setup_text(text: str, source: Path | None = None) -> Setup:
    """Parse ``densfsetup`` contents from a string.

    Args:
        text: Full file contents.
        source: Path to record on the result (for messages only).

    Returns:
        The parsed :class:`Setup`.

    Raises:
        SetupFileError: If a line has no ``=``, a key is unknown, a required key
            is missing, or a value cannot be parsed.
    """
    found: dict[str, str] = {}
    seen_lines: dict[str, int] = {}

    for offset, raw_line in enumerate(text.splitlines()):
        line_no = offset + 1
        line = _strip_comment(raw_line)
        if not line:
            continue
        if "=" not in line:
            raise SetupFileError(
                f"line {line_no}: expected 'key = value', got {line!r}"
            )
        key_text, _, value_text = line.partition(_ASSIGNMENT)
        key = _canonical_key(key_text)
        if key in found:
            raise SetupFileError(
                f"line {line_no}: key {key_text.strip()!r} given twice "
                f"(first at line {seen_lines[key]})"
            )
        value = value_text.strip()
        if not value:
            raise SetupFileError(
                f"line {line_no}: key {key_text.strip()!r} has no value"
            )
        found[key] = value
        seen_lines[key] = line_no

    missing = [key for key in _REQUIRED if key not in found]
    if missing:
        raise SetupFileError(
            "missing required key(s): "
            + ", ".join(missing)
            + f"; file must define {', '.join(_REQUIRED)}"
        )

    notes: list[str] = []
    pad = DEFAULT_PAD
    if "pad" in found:
        pad = _parse_float("pad", found["pad"], seen_lines["pad"])
        if pad < 0.0:
            raise SetupFileError(
                f"line {seen_lines['pad']}: pad must be >= 0, got {pad}"
            )
    else:
        notes.append(f"pad not given; using default {DEFAULT_PAD} angstrom")

    orthotol = DEFAULT_ORTHOTOL
    if "orthotol" in found:
        orthotol = _parse_float("orthotol", found["orthotol"], seen_lines["orthotol"])
        if orthotol <= 0.0:
            raise SetupFileError(
                f"line {seen_lines['orthotol']}: orthotol must be > 0, got {orthotol}"
            )

    output = Path(found["output"]).expanduser() if "output" in found else None

    return Setup(
        atom_list=found["atom_list"],
        v1=_parse_vector("v1", found["v1"], seen_lines["v1"]),
        v2=_parse_vector("v2", found["v2"], seen_lines["v2"]),
        v3=_parse_vector("v3", found["v3"], seen_lines["v3"]),
        pad=pad,
        output=output,
        orthotol=orthotol,
        source=source,
        notes=tuple(notes),
    )


def parse_setup(path: str | Path) -> Setup:
    """Parse a ``densfsetup`` file from disk.

    Args:
        path: Filesystem path of the parameter file.

    Returns:
        The parsed :class:`Setup`.

    Raises:
        SetupFileError: If the file cannot be read, or fails
            :func:`parse_setup_text`.
    """
    source = Path(path).expanduser()
    try:
        text = source.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SetupFileError(f"cannot read {source}: {exc}") from exc
    return parse_setup_text(text, source=source)
