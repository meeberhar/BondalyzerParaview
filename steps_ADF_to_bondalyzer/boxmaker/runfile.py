"""Read atomic geometry out of an ADF/AMS ``.run`` input file.

The ``.run`` file is a shell script that feeds an AMS deck through a heredoc::

    #!/bin/sh
    "$AMSBIN/ams" << eor
    Task SinglePoint
    System
        Atoms
            C -2.793851321688326 1.441133606821844 -0.01822814
            ...
        End
        BondOrders
            1 2 1.0
        End
    End
    Engine ADF
        ...
    EndEngine
    eor

Only the ``Atoms`` block is needed here.  Atom **indices are 1-based and follow
the order of appearance** in that block -- the same numbering the ``BondOrders``
block uses.  Coordinates are taken to be Angstrom, the AMS default when no
``Units`` block is present.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

from boxmaker.elements import normalise_element
from boxmaker.numeric import Vec3, as_tuple3

__all__ = [
    "ANGSTROM_PER_BOHR",
    "Atom",
    "RunfileError",
    "RunfileGeometry",
    "Units",
    "parse_atoms",
    "parse_runfile",
    "strip_comment",
]

#: Bohr -> Angstrom conversion (CODATA).  Kept for the bohr support a later
#: increment adds; the parser currently refuses bohr input.
ANGSTROM_PER_BOHR: Final[float] = 0.529177210903

#: Keywords that close a block.  ``End`` closes the innermost block; ``EndEngine``
#: and friends close the named one.
_CLOSERS: Final[frozenset[str]] = frozenset(
    {"end", "endengine", "endfragments", "endblock", "endfield"}
)

#: Opening keyword of the geometry block.
_ATOMS_KEYWORD: Final[str] = "atoms"

#: A block body row: ``(1-based source line, whitespace-split tokens)``.
_Row: TypeAlias = tuple[int, list[str]]


class RunfileError(ValueError):
    """Raised when a ``.run`` file has no usable ``Atoms`` block."""


class Units:
    """Recognised length units of an ``Atoms`` block."""

    ANGSTROM: Final[str] = "angstrom"
    BOHR: Final[str] = "bohr"


@dataclass(frozen=True)
class Atom:
    """One atom from the geometry block.

    Attributes:
        index: 1-based position in the ``Atoms`` block.
        symbol: Canonical element symbol (``"C"``, ``"Cl"``).
        xyz: Cartesian coordinates in :attr:`RunfileGeometry.units`.  A plain
            tuple so that atoms compare and hash by value.
        line: 1-based line number of the atom in the source file.
    """

    index: int
    symbol: str
    xyz: Vec3
    line: int

    @property
    def label(self) -> str:
        """Return the ``Symbol+Index`` form used in atom lists, e.g. ``"B23"``."""
        return f"{self.symbol}{self.index}"


@dataclass(frozen=True)
class RunfileGeometry:
    """Geometry plus provenance from one ``.run`` file.

    Attributes:
        atoms: Every atom of the first ``Atoms`` block, in file order.
        units: Length unit the coordinates are expressed in.
        source: Path the geometry was read from.
        notes: Human-readable warnings (extra ``Atoms`` blocks, defaults applied).
    """

    atoms: tuple[Atom, ...]
    units: str
    source: Path
    notes: tuple[str, ...] = ()

    def __len__(self) -> int:
        """Return the number of atoms."""
        return len(self.atoms)

    def by_index(self, index: int) -> Atom:
        """Return the atom with the given 1-based ``index``.

        Raises:
            IndexError: If ``index`` is outside ``1..len(atoms)``.
        """
        if not 1 <= index <= len(self.atoms):
            raise IndexError(
                f"atom index {index} out of range 1..{len(self.atoms)} "
                f"in {self.source.name}"
            )
        return self.atoms[index - 1]


def strip_comment(line: str) -> str:
    """Drop a trailing ``#``/``!`` comment from ``line`` and trim whitespace."""
    for marker in ("#", "!"):
        pos = line.find(marker)
        if pos >= 0:
            line = line[:pos]
    return line.strip()


def _is_closer(token: str) -> bool:
    """Return ``True`` when ``token`` closes a block."""
    return token.lower() in _CLOSERS


def _parse_atom_line(tokens: list[str], line_no: int) -> Atom | None:
    """Build an :class:`Atom` from the ``tokens`` of one geometry line.

    Args:
        tokens: Whitespace-split fields of the line.
        line_no: 1-based source line, recorded on the atom.

    Returns:
        The atom with ``index=0`` (indices are assigned by the caller), or
        ``None`` when the line is not an atom line.

    Raises:
        RunfileError: If the first field is a known element but the next three
            are not numbers -- a malformed geometry line.
    """
    if len(tokens) < 4:
        return None
    symbol = normalise_element(tokens[0])
    if symbol is None:
        return None
    try:
        xyz = as_tuple3([float(token) for token in tokens[1:4]])
    except ValueError as exc:
        raise RunfileError(
            f"line {line_no}: expected 'Symbol X Y Z' in the Atoms block, got "
            f"{' '.join(tokens)!r} ({exc})"
        ) from exc
    return Atom(index=0, symbol=symbol, xyz=xyz, line=line_no)


def _collect_body(lines: list[str], index: int) -> tuple[list[_Row], int]:
    """Collect the content of a block that starts at ``lines[index]``.

    Nested blocks are tracked so that an inner ``End`` cannot be mistaken for the
    end of the block being collected.

    Args:
        lines: All file lines.
        index: 0-based index of the first line inside the block.

    Returns:
        ``(rows, next_index)`` where ``rows`` holds ``(1-based line, tokens)`` for
        each non-blank line up to (and excluding) the closing keyword, and
        ``next_index`` is the 0-based index of the line after the closer.
    """
    rows: list[_Row] = []
    depth = 0
    total = len(lines)
    while index < total:
        tokens = strip_comment(lines[index]).split()
        line_no = index + 1
        index += 1
        if not tokens:
            continue
        if len(tokens) == 1:
            if _is_closer(tokens[0]):
                if depth == 0:
                    break
                depth -= 1
            else:
                # A lone keyword opens a nested block.
                depth += 1
        rows.append((line_no, tokens))
    return rows, index


def _resolve_units(units_tokens: list[str], source: Path) -> str:
    """Map the tokens of a ``Units`` block to a recognised unit name.

    Args:
        units_tokens: Flattened fields of the ``Units`` block body (empty if absent).
        source: File the tokens came from, for the error message.

    Returns:
        :attr:`Units.ANGSTROM`.

    Raises:
        RunfileError: If the block declares bohr, which this version refuses
            rather than silently mis-scaling the box.
    """
    lowered = [token.lower() for token in units_tokens]
    if Units.BOHR in lowered:
        raise RunfileError(
            f"{source.name}: coordinates are declared in bohr; only angstrom "
            "input is supported so far (add the conversion in "
            "boxmaker.runfile before using this file)"
        )
    return Units.ANGSTROM


def _scan(
    lines: list[str],
) -> tuple[list[tuple[int, list[_Row]]], list[str], bool]:
    """Find every ``Atoms`` block, the ``Units`` tokens, and ``System`` presence.

    Nesting is handled by :func:`_collect_body`, which consumes a block through
    its own matching ``End``; the scan loop therefore only ever sees lines that
    are siblings of the blocks it has already consumed.

    Returns:
        ``(blocks, units_tokens, saw_system)`` where each block is
        ``(1-based line of the Atoms keyword, body rows)``.
    """
    blocks: list[tuple[int, list[_Row]]] = []
    units_tokens: list[str] = []
    saw_system = False

    index = 0
    total = len(lines)
    while index < total:
        tokens = strip_comment(lines[index]).split()
        line_no = index + 1
        index += 1
        if not tokens or len(tokens) > 1:
            # Blank lines and keyword-with-arguments lines (`Task SinglePoint`,
            # `Engine ADF`, `Basis Type TZP`, BondOrders rows) carry no geometry.
            continue

        head = tokens[0].lower()
        if head == "system":
            saw_system = True
        elif head == _ATOMS_KEYWORD:
            body, index = _collect_body(lines, index)
            blocks.append((line_no, body))
        elif head == "units":
            rows, index = _collect_body(lines, index)
            units_tokens = [token for _, row in rows for token in row]

    return blocks, units_tokens, saw_system


def parse_runfile(path: str | Path) -> RunfileGeometry:
    """Parse the first ``Atoms`` block of a ``.run`` file.

    Args:
        path: Filesystem path of the ``.run`` (or plain AMS deck) file.

    Returns:
        The geometry, with 1-based atom indices in file order.

    Raises:
        RunfileError: If the file is missing, unreadable, has no ``Atoms`` block,
            contains a malformed atom line, or declares bohr coordinates.
    """
    source = Path(path).expanduser()
    try:
        text = source.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RunfileError(f"cannot read {source}: {exc}") from exc

    lines = text.splitlines()
    blocks, units_tokens, saw_system = _scan(lines)
    if not blocks:
        raise RunfileError(
            f"{source.name}: no 'Atoms' ... 'End' block found; expected an AMS "
            "deck with a System/Atoms section"
        )

    start_line, body = blocks[0]
    atoms: list[Atom] = []
    for line_no, tokens in body:
        atom = _parse_atom_line(tokens, line_no)
        if atom is None:
            continue
        atoms.append(
            Atom(index=len(atoms) + 1, symbol=atom.symbol, xyz=atom.xyz, line=line_no)
        )

    if not atoms:
        raise RunfileError(
            f"{source.name}: the Atoms block at line {start_line} contains no "
            "usable 'Symbol X Y Z' lines"
        )

    units = _resolve_units(units_tokens, source)
    notes: list[str] = []
    if not saw_system:
        notes.append(
            "no System block found; the Atoms block was read as a top-level section"
        )
    if not units_tokens:
        notes.append("no Units block; coordinates read as angstrom (AMS default)")
    if len(blocks) > 1:
        notes.append(
            f"{len(blocks)} Atoms blocks found; using the first (line "
            f"{start_line}) and ignoring the rest"
        )
    return RunfileGeometry(
        atoms=tuple(atoms),
        units=units,
        source=source,
        notes=tuple(notes),
    )


def parse_atoms(path: str | Path) -> list[Atom]:
    """Return just the atom list of a ``.run`` file, discarding provenance."""
    return list(parse_runfile(path).atoms)
