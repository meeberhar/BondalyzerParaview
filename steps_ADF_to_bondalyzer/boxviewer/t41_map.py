"""Correspondence between the atoms of a ``.run`` file and those of a T41.

The two files describe the same nuclei in **different orders**.  ``Arwen_TS.run``
lists the atoms in deck order, while ``Arwen.t41`` groups them by element (all
C, then all H, then B), so index equality would pair the wrong atoms and do it
silently.  The correspondence is therefore established **positionally**: the
T41 coordinates are converted to Angstrom and each ``.run`` atom is paired with
the nearest unused T41 nucleus.

The match is deliberately strict.  A pair is accepted only when the element
symbols agree and the two positions are within ``tolerance`` Angstrom of each
other, and the result is accepted only when every atom of both files is paired
exactly once.  Anything less is a geometry mismatch worth stopping for: a
partially matching map is the kind of error that shows up much later as a
designation that is confidently wrong.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from boxmaker.elements import normalise_element
from boxmaker.numeric import Vec3
from boxmaker.runfile import ANGSTROM_PER_BOHR, Atom

from boxviewer.t41_bridge import T41Atoms

__all__ = [
    "DEFAULT_TOLERANCE_ANGSTROM",
    "AtomMap",
    "AtomMapError",
    "AtomMapPair",
    "build_atom_map",
    "format_designations",
    "t41_coordinates_angstrom",
]

#: Maximum accepted ``.run`` <-> T41 distance for one atom pair, in Angstrom.
#: Measured on ``Arwen``: the Bohr -> Angstrom conversion reproduces the deck
#: coordinates to 5.7e-15 A, so this is many orders of magnitude looser than
#: the real agreement while still far tighter than any interatomic distance.
DEFAULT_TOLERANCE_ANGSTROM: Final[float] = 0.01

#: ``Geometry/unit of length`` value that means the file is already in Angstrom.
BOHR_IN_ANGSTROM: Final[float] = ANGSTROM_PER_BOHR

#: Tolerance for recognising an Angstrom-stored file, absolute.
_UNIT_MATCH_ABS: Final[float] = 1e-9


class AtomMapError(ValueError):
    """Raised when the ``.run`` and T41 geometries cannot be paired exactly."""


@dataclass(frozen=True)
class AtomMapPair:
    """One accepted atom correspondence.

    Attributes:
        run_index: 1-based index in the ``.run`` ``Atoms`` block.
        t41_index: 1-based index in the T41 ``Geometry`` records.
        distance: Separation of the two positions in Angstrom.
    """

    run_index: int
    t41_index: int
    distance: float


@dataclass(frozen=True)
class AtomMap:
    """A complete one-to-one pairing of ``.run`` and T41 atoms.

    Attributes:
        pairs: Accepted pairs, sorted by ``run_index``.
        tolerance: The distance limit the pairs were required to satisfy.
        source: Path of the T41 the map was built from.
    """

    pairs: tuple[AtomMapPair, ...]
    tolerance: float
    source: str = ""

    def __len__(self) -> int:
        """Return the number of paired atoms."""
        return len(self.pairs)

    @property
    def run_to_t41(self) -> dict[int, int]:
        """Map of ``.run`` index to T41 index."""
        return {pair.run_index: pair.t41_index for pair in self.pairs}

    @property
    def t41_to_run(self) -> dict[int, int]:
        """Map of T41 index to ``.run`` index."""
        return {pair.t41_index: pair.run_index for pair in self.pairs}

    @property
    def max_distance(self) -> float:
        """Largest pair separation in the accepted map, in Angstrom."""
        return max((pair.distance for pair in self.pairs), default=0.0)

    def t41_index(self, run_index: int) -> int | None:
        """Return the T41 index paired with ``run_index``, or ``None``."""
        return self.run_to_t41.get(run_index)

    def designation(self, run_index: int, symbol: str) -> str:
        """Return the dual designation text of one ``.run`` atom.

        Args:
            run_index: 1-based index in the ``.run`` ``Atoms`` block.
            symbol: Element symbol as spelled in the ``.run`` file.

        Returns:
            ``"C18 (.run) = C7 (.t41)"`` for a paired atom, or the plain
            ``"C18 (.run)"`` for an atom the map does not cover.
        """
        label = f"{symbol}{run_index}"
        t41_index = self.t41_index(run_index)
        if t41_index is None:
            return f"{label} (.run)"
        return f"{label} (.run) = {symbol}{t41_index} (.t41)"


def t41_coordinates_angstrom(t41: T41Atoms) -> tuple[Vec3, ...]:
    """Return the T41 nuclear positions as Angstrom triples.

    A TAPE41 normally stores ``unit of length = 1.0``, meaning the stored unit
    is the Bohr, so the scale to Angstrom is ``unit_of_length *
    ANGSTROM_PER_BOHR``.  A file that stores ``unit of length`` as the Bohr
    itself (0.5291772109) is already in Angstrom and is left untouched.

    Args:
        t41: Geometry read from a T41/RKF file.

    Returns:
        One ``(x, y, z)`` tuple per atom, in T41 file order.

    Raises:
        AtomMapError: If the coordinate count is not three per atom, a value is
            not finite, or the recorded unit of length is not positive.
    """
    if len(t41.xyznuc) != 3 * len(t41.labels):
        raise AtomMapError(
            f"{t41.source}: {len(t41.xyznuc)} coordinate values for "
            f"{len(t41.labels)} labels"
        )
    if any(not math.isfinite(value) for value in t41.xyznuc):
        raise AtomMapError(f"{t41.source}: a coordinate value is not finite")

    unit = 1.0 if t41.unit_of_length is None else float(t41.unit_of_length)
    if not math.isfinite(unit) or unit <= 0.0:
        raise AtomMapError(
            f"{t41.source}: unit of length must be positive, got {unit:g}"
        )
    if abs(unit - BOHR_IN_ANGSTROM) <= _UNIT_MATCH_ABS:
        scale = 1.0
    else:
        scale = unit * ANGSTROM_PER_BOHR

    return tuple(
        (
            t41.xyznuc[offset] * scale,
            t41.xyznuc[offset + 1] * scale,
            t41.xyznuc[offset + 2] * scale,
        )
        for offset in range(0, len(t41.xyznuc), 3)
    )


def _symbol_of(atom: Atom) -> str:
    """Return the canonical element symbol of a ``.run`` atom.

    Raises:
        AtomMapError: If the symbol is not a known element.
    """
    symbol = normalise_element(atom.symbol)
    if symbol is None:
        raise AtomMapError(f"unknown element {atom.symbol!r} on atom {atom.index}")
    return symbol


def _t41_symbol(label: str, t41_index: int) -> str:
    """Return the canonical element symbol of one T41 label.

    T41 labels are the element symbol padded to a fixed width, which
    :func:`boxviewer.t41_bridge` has already stripped.

    Raises:
        AtomMapError: If the label is not a known element.
    """
    symbol = normalise_element(label)
    if symbol is None:
        raise AtomMapError(f"unknown element {label!r} on .t41 atom {t41_index}")
    return symbol


def _distance(first: Vec3, second: Vec3) -> float:
    """Return the Euclidean distance between two points."""
    return math.sqrt(sum((first[axis] - second[axis]) ** 2 for axis in range(3)))


def build_atom_map(
    atoms: Sequence[Atom],
    t41: T41Atoms,
    tolerance: float = DEFAULT_TOLERANCE_ANGSTROM,
) -> AtomMap:
    """Pair every ``.run`` atom with exactly one T41 nucleus, by position.

    Candidate pairs are the same-element combinations, sorted by increasing
    distance; each is accepted when both atoms are still free and the distance
    is within ``tolerance``.  Greedy acceptance in that order is the natural
    reading of "nearest neighbour with a veto", and on a real TAPE41 the true
    pairs are separated from the next-best candidate by whole Angstroms.

    Args:
        atoms: Atoms of the ``.run`` file, in deck order.
        t41: Geometry read from the T41 file.
        tolerance: Maximum accepted pair distance in Angstrom.

    Returns:
        The complete :class:`AtomMap`.

    Raises:
        AtomMapError: If the inputs are empty, the atom counts differ, an
            element symbol is unknown, a coordinate is unusable, ``tolerance``
            is not positive, or any atom cannot be paired within the rules.
    """
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise AtomMapError("matching tolerance must be finite and positive")
    if not atoms:
        raise AtomMapError("the .run file contributes no atoms to match")
    if len(t41) == 0:
        raise AtomMapError(f"{t41.source}: the .t41 file contributes no atoms")
    if len(atoms) != len(t41):
        raise AtomMapError(
            f"atom count mismatch: {len(atoms)} atoms in the .run file, "
            f"{len(t41)} in {t41.source}"
        )

    t41_points = t41_coordinates_angstrom(t41)
    run_symbols = {atom.index: _symbol_of(atom) for atom in atoms}
    t41_symbols = {
        index: _t41_symbol(label, index)
        for index, label in enumerate(t41.labels, start=1)
    }

    candidates: list[tuple[float, int, int]] = []
    for atom in atoms:
        for t41_index in range(1, len(t41) + 1):
            if run_symbols[atom.index] != t41_symbols[t41_index]:
                continue
            distance = _distance(atom.xyz, t41_points[t41_index - 1])
            if distance <= tolerance:
                candidates.append((distance, atom.index, t41_index))

    candidates.sort()
    paired_run: dict[int, AtomMapPair] = {}
    paired_t41: set[int] = set()
    for distance, run_index, t41_index in candidates:
        if run_index in paired_run or t41_index in paired_t41:
            continue
        paired_run[run_index] = AtomMapPair(run_index, t41_index, distance)
        paired_t41.add(t41_index)

    missing = [
        f"{run_symbols[atom.index]}{atom.index}"
        for atom in atoms
        if atom.index not in paired_run
    ]
    if missing:
        raise AtomMapError(
            f"no .t41 atom within {tolerance:g} A for "
            f"{len(missing)} .run atom(s): {', '.join(missing[:8])}"
            + (" ..." if len(missing) > 8 else "")
            + f" (tolerance exceeded or element mismatch; {t41.source})"
        )

    return AtomMap(
        pairs=tuple(paired_run[index] for index in sorted(paired_run)),
        tolerance=tolerance,
        source=str(t41.source),
    )


def format_designations(
    indices: Sequence[int],
    atoms: Sequence[Atom],
    atom_map: AtomMap | None,
) -> str:
    """Render the selected atoms' designations for the drawer.

    Args:
        indices: Selected 1-based ``.run`` indices, in display order.
        atoms: Atoms of the loaded ``.run`` file.
        atom_map: The T41 correspondence, or ``None`` when no T41 is loaded.

    Returns:
        ``"No atoms selected"`` for an empty selection, else the comma-separated
        designations: ``"C18 (.run) = C7 (.t41)"`` with a map, plain ``"C18"``
        without one.
    """
    if not indices:
        return "No atoms selected"

    by_index = {atom.index: atom for atom in atoms}
    parts: list[str] = []
    for index in indices:
        atom = by_index.get(index)
        if atom is None:
            continue
        if atom_map is None:
            parts.append(atom.label)
        else:
            parts.append(atom_map.designation(atom.index, atom.symbol))
    return ", ".join(parts) if parts else "No atoms selected"
