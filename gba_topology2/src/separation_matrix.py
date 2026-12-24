"""Separation-distance matrix for saddle connection candidates.

Between the occlusion pool (:func:`max_connection.build_connection_pool`) and
the ray walk (:func:`max_connection.connect_seed_to_maxima` /
:func:`max_connection.connect_seed_to_minima`) this module builds a matrix with
saddles as columns and maxima/minima as rows. For each saddle it designates the
``k`` closest maxima and the ``k`` closest minima as likely connection targets,
where ``k`` is the saddle's fold order (at least 2).

The walk still uses the full pool for occlusion -- a ray that flies over a
minimum on its way to a maximum is still blocked -- but an arrival is only
accepted when the target is in the saddle's candidate set. Distance is therefore
the primary filter on which critical points a saddle may connect to.

Frame contract: positions are centred atom-frame coordinates, matching the
connection pool's prepared targets. The matrix is pure and UI-free.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from gba_topology2.src.sphere_frame import angular_distance, to_local, unit

__all__ = [
    "SeparationMatrix",
    "build_separation_matrix",
    "candidate_ids_for",
    "candidate_map",
]


class _SeedLike(Protocol):
    """The seed fields the matrix needs."""

    @property
    def saddle_id(self) -> str: ...

    @property
    def saddle_position(self) -> tuple[float, float, float]: ...

    @property
    def fold_order(self) -> int: ...


class _TargetLike(Protocol):
    """The target fields the matrix needs."""

    @property
    def cp_id(self) -> str: ...

    @property
    def polarity(self) -> str: ...

    @property
    def position(self) -> npt.NDArray[np.float64]: ...


@dataclass(frozen=True)
class SeparationMatrix:
    """Saddle-to-extremum angular distances and the nearest candidates.

    Attributes:
        saddle_ids: Saddle ids, in input order.
        max_ids: Maximum ids, in input order.
        min_ids: Minimum ids, in input order.
        max_distances_deg: ``saddle_id -> max_id -> distance`` in degrees.
        min_distances_deg: ``saddle_id -> min_id -> distance`` in degrees.
        max_candidates: ``saddle_id -> tuple`` of the ``k`` nearest maximum ids.
        min_candidates: ``saddle_id -> tuple`` of the ``k`` nearest minimum ids.
    """

    saddle_ids: tuple[str, ...]
    max_ids: tuple[str, ...]
    min_ids: tuple[str, ...]
    max_distances_deg: dict[str, dict[str, float]]
    min_distances_deg: dict[str, dict[str, float]]
    max_candidates: dict[str, tuple[str, ...]]
    min_candidates: dict[str, tuple[str, ...]]


def _candidate_count(seed: _SeedLike) -> int:
    """Number of nearest extrema to designate per polarity for one saddle."""
    return max(int(seed.fold_order), 2)


def build_separation_matrix(
    seeds: Sequence[_SeedLike],
    targets: Sequence[_TargetLike],
    center: tuple[float, float, float] | None = None,
) -> SeparationMatrix:
    """Build the saddle-to-extremum separation matrix.

    Args:
        seeds: Launch seeds, in the centred atom frame.
        targets: Visible critical points (maxima, minima, saddles). Only maxima
            and minima become rows; saddles are ignored.
        center: World-frame nucleus when ``targets`` carry world positions.
            None means the targets are already centred.

    Returns:
        The :class:`SeparationMatrix`. A saddle with no maxima or minima gets
        empty candidate tuples.
    """
    maxima: list[tuple[str, npt.NDArray[np.float64]]] = []
    minima: list[tuple[str, npt.NDArray[np.float64]]] = []
    for t in targets:
        pos = np.asarray(t.position, dtype=np.float64)
        local = to_local(pos, center) if center is not None else pos
        u = unit(local)
        if u is None:
            continue
        if t.polarity == "maximum":
            maxima.append((str(t.cp_id), u))
        elif t.polarity == "minimum":
            minima.append((str(t.cp_id), u))

    max_ids = tuple(cp_id for cp_id, _ in maxima)
    min_ids = tuple(cp_id for cp_id, _ in minima)

    max_distances: dict[str, dict[str, float]] = {}
    min_distances: dict[str, dict[str, float]] = {}
    max_candidates: dict[str, tuple[str, ...]] = {}
    min_candidates: dict[str, tuple[str, ...]] = {}

    for seed in seeds:
        sid = str(seed.saddle_id)
        centre = np.asarray(seed.saddle_position, dtype=np.float64)
        k = _candidate_count(seed)

        max_row: dict[str, float] = {}
        for cp_id, pos in maxima:
            max_row[cp_id] = math.degrees(angular_distance(centre, pos))
        max_distances[sid] = max_row
        max_candidates[sid] = tuple(
            cp_id
            for cp_id, _ in sorted(max_row.items(), key=lambda kv: (kv[1], kv[0]))[:k]
        )

        min_row: dict[str, float] = {}
        for cp_id, pos in minima:
            min_row[cp_id] = math.degrees(angular_distance(centre, pos))
        min_distances[sid] = min_row
        min_candidates[sid] = tuple(
            cp_id
            for cp_id, _ in sorted(min_row.items(), key=lambda kv: (kv[1], kv[0]))[:k]
        )

    return SeparationMatrix(
        saddle_ids=tuple(str(s.saddle_id) for s in seeds),
        max_ids=max_ids,
        min_ids=min_ids,
        max_distances_deg=max_distances,
        min_distances_deg=min_distances,
        max_candidates=max_candidates,
        min_candidates=min_candidates,
    )


def candidate_ids_for(
    matrix: SeparationMatrix,
    saddle_id: str,
    polarity: str,
) -> frozenset[str]:
    """Return the candidate ids for one saddle and polarity.

    Args:
        matrix: The separation matrix.
        saddle_id: Saddle identifier.
        polarity: ``"maximum"`` or ``"minimum"``.

    Returns:
        The candidate ids as a frozenset; empty when the saddle is unknown or
        the polarity is not an extremum.
    """
    if polarity == "maximum":
        return frozenset(matrix.max_candidates.get(saddle_id, ()))
    if polarity == "minimum":
        return frozenset(matrix.min_candidates.get(saddle_id, ()))
    return frozenset()


def candidate_map(
    matrix: SeparationMatrix,
    polarity: str,
) -> dict[str, frozenset[str]]:
    """Return ``saddle_id -> candidate ids`` for one polarity.

    Args:
        matrix: The separation matrix.
        polarity: ``"maximum"`` or ``"minimum"``.

    Returns:
        A mapping suitable for the ``candidate_ids`` argument of the connection
        walkers.
    """
    if polarity == "maximum":
        return {sid: frozenset(ids) for sid, ids in matrix.max_candidates.items()}
    if polarity == "minimum":
        return {sid: frozenset(ids) for sid, ids in matrix.min_candidates.items()}
    return {}
