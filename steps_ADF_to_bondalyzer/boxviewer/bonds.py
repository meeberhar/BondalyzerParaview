"""Resolve the bond list of a molecule for ball-and-stick rendering.

Two sources, tried in order:

1. The ``BondOrders`` (or ``Bonds``) block of the ``.run`` file, whose rows are
   ``i j [order]`` with 1-based atom indices -- the authoritative list when the
   file carries one.
2. Geometric detection: a pair is bonded when
   ``dist < BOND_CUTOFF_FACTOR * (r_cov(A) + r_cov(B))``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from boxmaker.runfile import Atom, RunfileGeometry, strip_comment

from boxviewer.style import BOND_CUTOFF_FACTOR, get_covalent_radius

__all__ = ["BondSource", "detect_bonds", "parse_bond_orders", "resolve_bonds"]

#: Opening keywords of the bond block in AMS decks.
_BOND_KEYWORDS: Final[frozenset[str]] = frozenset({"bondorders", "bonds"})

#: Keywords that close a block.
_CLOSERS: Final[frozenset[str]] = frozenset({"end", "endengine", "endfragments"})

#: Where a bond list came from, for the status line.
BondSource = str  # "file" | "geometric"


def parse_bond_orders(text: str, atom_count: int) -> list[tuple[int, int]]:
    """Extract bonded index pairs from a ``BondOrders``/``Bonds`` block.

    Rows are ``i j`` or ``i j order`` with 1-based indices.  Rows whose indices
    fall outside ``1..atom_count`` and non-numeric rows are ignored, so a
    partial or malformed block degrades to the bonds it can express.

    Args:
        text: Full text of the ``.run`` file.
        atom_count: Number of atoms in the geometry, for bounds checks.

    Returns:
        Unique ``(i, j)`` pairs with ``i < j``, in file order.  Empty when the
        file has no bond block.
    """
    bonds: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    in_block = False
    depth = 0

    for raw_line in text.splitlines():
        tokens = strip_comment(raw_line).split()
        if not tokens:
            continue
        head = tokens[0].lower()

        if not in_block:
            if len(tokens) == 1 and head in _BOND_KEYWORDS:
                in_block = True
                depth = 0
            continue

        # Inside the block: watch for nested blocks so a nested End does not
        # end the scan early (mirrors boxmaker.runfile._collect_body).
        if len(tokens) == 1:
            if _is_closer(head):
                if depth == 0:
                    break
                depth -= 1
                continue
            depth += 1
            continue

        if len(tokens) < 2:
            continue
        try:
            first, second = int(tokens[0]), int(tokens[1])
        except ValueError:
            continue
        if not (1 <= first <= atom_count and 1 <= second <= atom_count):
            continue
        if first == second:
            continue
        pair = (min(first, second), max(first, second))
        if pair not in seen:
            seen.add(pair)
            bonds.append(pair)
    return bonds


def _is_closer(token: str) -> bool:
    """Return ``True`` when ``token`` closes a block."""
    return token.lower() in _CLOSERS


def detect_bonds(
    atoms: Sequence[Atom],
    cutoff_factor: float = BOND_CUTOFF_FACTOR,
) -> list[tuple[int, int]]:
    """Detect bonds from interatomic distances and covalent radii.

    A pair ``(i, j)`` is bonded when
    ``dist < cutoff_factor * (r_cov(i) + r_cov(j))``.

    Args:
        atoms: The atoms to test, any order.
        cutoff_factor: Multiple of the summed covalent radii.

    Returns:
        ``(i, j)`` pairs with ``i < j``, sorted.
    """
    bonds: list[tuple[int, int]] = []
    ordered = sorted(atoms, key=lambda atom: atom.index)
    for a_pos, atom_a in enumerate(ordered):
        for atom_b in ordered[a_pos + 1 :]:
            limit = cutoff_factor * (
                get_covalent_radius(atom_a.symbol) + get_covalent_radius(atom_b.symbol)
            )
            dx = atom_a.xyz[0] - atom_b.xyz[0]
            dy = atom_a.xyz[1] - atom_b.xyz[1]
            dz = atom_a.xyz[2] - atom_b.xyz[2]
            if math.sqrt(dx * dx + dy * dy + dz * dz) < limit:
                bonds.append((atom_a.index, atom_b.index))
    return bonds


def resolve_bonds(
    geometry: RunfileGeometry, text: str | None = None
) -> tuple[list[tuple[int, int]], BondSource]:
    """Return the bond list for ``geometry`` and the source it came from.

    Args:
        geometry: The parsed geometry.
        text: ``.run`` file text; read from ``geometry.source`` when omitted.

    Returns:
        ``(bonds, source)`` with ``source`` ``"file"`` when the deck carried a
        bond block (even if it yielded no usable rows it is still trusted),
        otherwise ``"geometric"``.
    """
    if text is None:
        try:
            text = geometry.source.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
    has_block = _has_bond_block(text)
    bonds = parse_bond_orders(text, len(geometry.atoms))
    if has_block:
        return bonds, "file"
    return detect_bonds(geometry.atoms), "geometric"


def _has_bond_block(text: str) -> bool:
    """Return ``True`` when the deck contains a bond block keyword."""
    for raw_line in text.splitlines():
        tokens = strip_comment(raw_line).split()
        if len(tokens) == 1 and tokens[0].lower() in _BOND_KEYWORDS:
            return True
    return False
