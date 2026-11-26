"""Resolve a ``densfsetup`` atom-list expression into atoms of a ``.run`` file.

The expression is a comma/space separated list of tokens.  Every token that
carries a number addresses atoms by their **1-based global index** in the
``Atoms`` block; an element symbol in front of the number is a cross-check and a
mismatch is an error, which catches copy-paste slips between files.

=========== ==========================================================
Token       Meaning
=========== ==========================================================
``B23``     atom 23, which must be boron
``23``      atom 23, element unchecked
``C28-30``  atoms 28, 29 and 30, each of which must be carbon
``26-30``   atoms 26 through 30
``B``       every boron atom in the file
``all``     every atom in the file
``!17``     exclude atom 17 (``all !1-17`` = everything except 1..17)
=========== ==========================================================

Ranges are inclusive and may be written in either direction.  Duplicates
collapse; the result is sorted by index and is never empty.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from boxmaker.elements import normalise_element
from boxmaker.runfile import Atom, RunfileGeometry

__all__ = [
    "AtomSelection",
    "AtomSelectionError",
    "parse_atom_list",
    "resolve_atoms",
]

#: Separates tokens in an atom-list expression.
_TOKEN_SPLIT: Final[re.Pattern[str]] = re.compile(r"[,\s;]+")

#: ``Symbol`` / ``Symbol23`` / ``23``, with an optional range tail.
_TOKEN: Final[re.Pattern[str]] = re.compile(
    r"^(?P<symbol>[A-Za-z]{1,2})?(?P<start>\d+)"
    r"(?:\s*-\s*(?P<end>\d+))?$"
)

#: Keyword selecting every atom.
_ALL_KEYWORD: Final[str] = "all"


class AtomSelectionError(ValueError):
    """Raised when an atom-list expression is invalid for a given geometry."""


@dataclass(frozen=True)
class AtomSelection:
    """Result of resolving an atom-list expression.

    Attributes:
        atoms: Selected atoms, sorted by 1-based index, no duplicates.
        included: Indices that the inclusions resolved to, in expression order.
        excluded: Indices removed by ``!`` tokens.
        notes: Human-readable remarks (e.g. an element matching no atom).
    """

    atoms: tuple[Atom, ...]
    included: tuple[int, ...] = ()
    excluded: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()

    def __len__(self) -> int:
        """Return the number of selected atoms."""
        return len(self.atoms)

    @property
    def indices(self) -> tuple[int, ...]:
        """Return the 1-based indices of the selected atoms."""
        return tuple(atom.index for atom in self.atoms)

    @property
    def labels(self) -> tuple[str, ...]:
        """Return the ``Symbol+Index`` labels of the selected atoms."""
        return tuple(atom.label for atom in self.atoms)


def _total(geometry: RunfileGeometry) -> int:
    """Return the atom count of ``geometry`` (for range messages)."""
    return len(geometry.atoms)


def _check_index(index: int, geometry: RunfileGeometry, token: str) -> Atom:
    """Return the atom at ``index``, reporting out-of-range tokens.

    Raises:
        AtomSelectionError: If ``index`` is outside the file.
    """
    if index < 1:
        raise AtomSelectionError(
            f"atom token {token!r}: indices are 1-based, got {index}"
        )
    if index > _total(geometry):
        raise AtomSelectionError(
            f"atom token {token!r}: index {index} is beyond the last atom "
            f"({_total(geometry)} atoms in {geometry.source.name})"
        )
    return geometry.by_index(index)


def _expand(token: str, geometry: RunfileGeometry) -> list[Atom]:
    """Expand one numeric/index-bearing ``token`` into atoms.

    Args:
        token: A token such as ``all``, ``23``, ``B23``, ``26-30`` or ``C28-30``.
        geometry: The parsed geometry to address.

    Returns:
        The addressed atoms, in the order the token names them.

    Raises:
        AtomSelectionError: If the token is unparseable, out of range, or its
            element symbol disagrees with the file.
    """
    if token.lower() == _ALL_KEYWORD:
        return list(geometry.atoms)

    match = _TOKEN.match(token)
    if match is None:
        raise AtomSelectionError(
            f"unrecognised atom token {token!r}; use forms like B23, 23, C28-30, "
            "B, all, !17"
        )

    symbol_text = match.group("symbol")
    symbol = normalise_element(symbol_text) if symbol_text else None
    if symbol_text and symbol is None:
        raise AtomSelectionError(
            f"atom token {token!r}: {symbol_text!r} is not a known element symbol"
        )

    start = int(match.group("start"))
    end_text = match.group("end")
    if end_text is None:
        indices: list[int] = [start]
    else:
        end = int(end_text)
        step = 1 if end >= start else -1
        indices = list(range(start, end + step, step))

    atoms: list[Atom] = []
    for index in indices:
        atom = _check_index(index, geometry, token)
        if symbol is not None and atom.symbol != symbol:
            raise AtomSelectionError(
                f"atom token {token!r}: index {index} is {atom.symbol} in "
                f"{geometry.source.name}, not {symbol}"
            )
        atoms.append(atom)

    return atoms


def _expand_element(symbol: str, geometry: RunfileGeometry, token: str) -> list[Atom]:
    """Return every atom of element ``symbol``.

    Raises:
        AtomSelectionError: If the element is unknown, or the file has none of it.
    """
    normalised = normalise_element(symbol)
    if normalised is None:
        raise AtomSelectionError(
            f"atom token {token!r}: {symbol!r} is not a known element symbol"
        )
    return [atom for atom in geometry.atoms if atom.symbol == normalised]


def parse_atom_list(expression: str, geometry: RunfileGeometry) -> AtomSelection:
    """Resolve ``expression`` against ``geometry``.

    Args:
        expression: The raw ``atom list`` value from ``densfsetup``.
        geometry: The parsed ``.run`` geometry providing the atoms.

    Returns:
        The :class:`AtomSelection`, sorted and de-duplicated.

    Raises:
        AtomSelectionError: On any unparseable, out-of-range, element-mismatched,
            or empty selection.
    """
    tokens = [token for token in _TOKEN_SPLIT.split(expression.strip()) if token]
    if not tokens:
        raise AtomSelectionError("atom list is empty; expected e.g. 'B23, C26-30'")

    included: list[int] = []
    excluded: list[int] = []
    notes: list[str] = []

    for token in tokens:
        bare = token.lstrip("!")
        is_exclusion = token != bare
        if not bare:
            raise AtomSelectionError(f"atom token {token!r}: nothing to exclude")

        if not is_exclusion and len(bare) <= 2 and bare.isalpha():
            # A bare element symbol: every atom of that element.
            matches = _expand_element(bare, geometry, token)
            if not matches:
                notes.append(
                    f"element {bare!r} matches no atom in {geometry.source.name}"
                )
            found = [atom.index for atom in matches]
        else:
            found = [atom.index for atom in _expand(bare, geometry)]

        target = excluded if is_exclusion else included
        for index in found:
            if index not in target:
                target.append(index)

    for index in excluded:
        if index not in included:
            notes.append(f"exclusion {index} did not match any selected atom")

    keep = [index for index in included if index not in set(excluded)]
    if not keep:
        raise AtomSelectionError(
            "atom list selected no atoms; inclusions "
            f"{included or '()'} were fully excluded by {excluded or '()'}"
        )

    ordered = sorted(set(keep))
    return AtomSelection(
        atoms=tuple(geometry.by_index(index) for index in ordered),
        included=tuple(included),
        excluded=tuple(excluded),
        notes=tuple(notes),
    )


def resolve_atoms(expression: str, geometry: RunfileGeometry) -> tuple[Atom, ...]:
    """Convenience wrapper returning just the selected atoms, sorted."""
    return parse_atom_list(expression, geometry).atoms
