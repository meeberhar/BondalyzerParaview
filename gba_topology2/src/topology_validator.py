"""Basin-Boundary Topology Validity Assessment for gba_topology2.

A basin boundary is a closed separatrix cycle, and the separatrix graph of a
Morse function alternates polarities at every vertex: the boundary of a
minimum is bounded by RIDGELINES, so its arc list (the ascent table entries
:func:`gba_topology2.src.basin_boundary.find_minimum_basins` returns) must walk
``saddle -> maximum -> saddle -> maximum -> ...`` and close; the boundary of a
maximum is the dual walk over the descent table, ``saddle -> minimum -> ...``.
:func:`validate_basin_topology` tests exactly that statement, per basin and
globally, over the SAME effective tables the render draws from -- it annotates
the finding, it never repairs it.

Three checks per basin:

1. **Endpoint integrity** -- every boundary arc names its far endpoint.
2. **Alternating closed cycle** -- every cycle vertex (the far endpoints --
   maxima on the minimum side, minima on the maximum side -- and the boundary
   saddles) carries exactly two arcs, and the arcs form a single closed
   cycle.
3. **Cross-table closure at the centre** -- consecutive boundary saddles must
   share a connected branch into one minimum of the opposite table (the actual
   separatrix boundary is made of those branches), and the chain must close
   back at the basin's own centre.

Pure functions over already-computed tables; no rendering, no I/O.
"""

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from gba_topology2.src.basin_boundary import MaximumBasin, MinimumBasin
from gba_topology2.src.max_connection import MaxConnection, MinConnection

_ArcT = TypeVar("_ArcT", MaxConnection, MinConnection)

__all__ = [
    "validate_basin_topology",
    "validate_maximum_basin",
    "validate_minimum_basin",
]


def _drain_map(
    arcs: Sequence[_ArcT],
    target_attr: str,
) -> dict[str, set[str]]:
    """Connected, verified branch targets grouped by source saddle id.

    Args:
        arcs: A connection table (ascent or descent records).
        target_attr: ``"min_id"`` for descent records, ``"max_id"`` for
            ascent records.

    Returns:
        Dict mapping ``saddle_id`` to the set of endpoint ids its connected,
        verified branches reach.
    """
    drains: dict[str, set[str]] = {}
    for arc in arcs:
        target = getattr(arc, target_attr)
        if arc.status == "connected" and arc.verified and target is not None:
            drains.setdefault(arc.saddle_id, set()).add(target)
    return drains


def _validate_cycle(
    center_id: str,
    arcs: Sequence[_ArcT],
    far_attr: str,
    far_name: str,
) -> tuple[list[str], list[str]]:
    """Check the alternation law of one basin's boundary arc list.

    Args:
        center_id: The basin centre's id (used only in messages).
        arcs: The basin's boundary arcs, all directed ``saddle -> far``.
        far_attr: ``"max_id"`` or ``"min_id"`` -- the arc's far endpoint.
        far_name: Human name of the far polarity ("maximum" / "minimum"),
            for messages.

    Returns:
        ``(cycle, reasons)``. ``cycle`` is the ordered vertex sequence
        ``[S1, F1, S2, F2, ...]`` when the arcs close into one alternating
        cycle, else empty. ``reasons`` lists every defect found (empty when
        valid).
    """
    reasons: list[str] = []

    # 1. Endpoint integrity.
    for arc in arcs:
        if getattr(arc, far_attr) is None:
            reasons.append(
                f"{arc.saddle_id}[{arc.branch_index}] is a boundary arc with "
                f"no {far_name} endpoint"
            )
    if reasons:
        return [], reasons

    # 2. Degree law: EVERY cycle vertex -- far endpoints and boundary
    # saddles alike -- carries exactly two arcs of this basin (the polygon
    # S1 -> M1 <- S2 -> M2 <- ... is 2-regular on both sides).
    far_degrees: dict[str, int] = {}
    saddle_degrees: dict[str, int] = {}
    for arc in arcs:
        far = getattr(arc, far_attr)
        assert far is not None  # checked above
        far_degrees[far] = far_degrees.get(far, 0) + 1
        saddle_degrees[arc.saddle_id] = saddle_degrees.get(arc.saddle_id, 0) + 1
    for far, degree in sorted(far_degrees.items()):
        if degree != 2:
            reasons.append(
                f"{far_name} {far} carries {degree} boundary arc(s), a closed "
                "boundary requires exactly 2"
            )
    for saddle, degree in sorted(saddle_degrees.items()):
        if degree != 2:
            reasons.append(
                f"boundary saddle {saddle} carries {degree} boundary arc(s), "
                "a closed boundary requires exactly 2"
            )
    if reasons:
        return [], reasons

    # 3. Single-cycle traversal: walk the bipartite saddle/far graph -- enter
    # an arc at one endpoint, leave through the other, take the arc's other
    # incident edge there -- and require the walk to close after covering
    # every arc.
    arcs_by_saddle: dict[str, list[int]] = {}
    arcs_by_far: dict[str, list[int]] = {}
    for i, arc in enumerate(arcs):
        far = getattr(arc, far_attr)
        assert far is not None
        arcs_by_saddle.setdefault(arc.saddle_id, []).append(i)
        arcs_by_far.setdefault(far, []).append(i)

    def _other(edges: list[int], current: int) -> int:
        siblings = edges
        return siblings[0] if siblings[1] == current else siblings[1]

    cycle: list[str] = []
    visited: set[int] = set()
    current = 0
    vertex = arcs[0].saddle_id
    while current not in visited:
        visited.add(current)
        arc = arcs[current]
        far = getattr(arc, far_attr)
        assert far is not None
        # The vertex we enter `arc` through, then its opposite endpoint.
        if vertex == arc.saddle_id:
            cycle.append(vertex)
            vertex = far
            current = _other(arcs_by_far[far], current)
        else:
            cycle.append(vertex)
            vertex = arc.saddle_id
            current = _other(arcs_by_saddle[arc.saddle_id], current)
    if len(visited) != len(arcs):
        missed = sorted(
            {
                (arcs[i].saddle_id, getattr(arcs[i], far_attr))
                for i in range(len(arcs))
                if i not in visited
            }
        )
        reasons.append(
            f"boundary arcs form more than one cycle; disconnected remnant: {missed}"
        )
        return [], reasons
    return cycle, reasons


def _validate_closure(
    center_id: str,
    cycle: Sequence[str],
    drains: dict[str, set[str]],
    center_name: str,
) -> list[str]:
    """Check the opposite table closes the boundary chain at the centre.

    Args:
        center_id: The basin centre's id.
        cycle: Ordered vertices ``[S1, F1, S2, F2, ...]`` from
            :func:`_validate_cycle`.
        drains: Opposite-table branch targets by saddle id (see
            :func:`_drain_map`).
        center_name: Human name of the centre polarity, for messages.

    Returns:
        List of defect messages (empty when the chain closes).
    """
    reasons: list[str] = []
    saddles = list(cycle[::2])
    for first, second in zip(saddles, saddles[1:] + saddles[:1]):
        shared = drains.get(first, set()) & drains.get(second, set())
        if not shared:
            reasons.append(
                f"{first} and {second} share no common connected branch of "
                "the opposite table: the boundary chain breaks between them"
            )
    if saddles:
        if center_id not in drains.get(saddles[0], set()):
            reasons.append(
                f"boundary does not close at {center_name} {center_id}: "
                f"{saddles[0]} has no connected branch into it"
            )
        if center_id not in drains.get(saddles[-1], set()):
            reasons.append(
                f"boundary does not close at {center_name} {center_id}: "
                f"{saddles[-1]} has no connected branch into it"
            )
    return reasons


def validate_minimum_basin(
    basin: MinimumBasin,
    descent_table: Sequence[MinConnection],
) -> dict[str, Any]:
    """Assess one minimum's basin boundary against the alternation law.

    Args:
        basin: A :class:`~gba_topology2.src.basin_boundary.MinimumBasin`
            (boundary arcs are ascent ``saddle -> maximum`` records).
        descent_table: The effective descent table the boundary was built
            with, used for the closure check.

    Returns:
        JSON-safe verdict: ``valid``, ``reasons`` (per-defect messages), and
        ``cycle`` (ordered alternating vertex ids when the cycle check passes).
    """
    cycle, reasons = _validate_cycle(
        basin.minimum_id, basin.boundary_arcs, "max_id", "maximum"
    )
    reasons += _validate_closure(
        basin.minimum_id, cycle, _drain_map(descent_table, "min_id"), "minimum"
    )
    return {
        "valid": not reasons,
        "reasons": reasons,
        "cycle": cycle,
    }


def validate_maximum_basin(
    basin: MaximumBasin,
    ascent_table: Sequence[MaxConnection],
) -> dict[str, Any]:
    """Assess one maximum's basin boundary -- the dual of the minimum side.

    Args:
        basin: A :class:`~gba_topology2.src.basin_boundary.MaximumBasin`
            (boundary arcs are descent ``saddle -> minimum`` records).
        ascent_table: The effective ascent table, used for the closure check.

    Returns:
        JSON-safe verdict, same shape as :func:`validate_minimum_basin`.
    """
    cycle, reasons = _validate_cycle(
        basin.maximum_id, basin.boundary_arcs, "min_id", "minimum"
    )
    reasons += _validate_closure(
        basin.maximum_id, cycle, _drain_map(ascent_table, "max_id"), "maximum"
    )
    return {
        "valid": not reasons,
        "reasons": reasons,
        "cycle": cycle,
    }


def validate_basin_topology(
    minimum_basins: dict[str, MinimumBasin],
    maximum_basins: dict[str, MaximumBasin],
    ascent_table: Sequence[MaxConnection],
    descent_table: Sequence[MinConnection],
) -> dict[str, Any]:
    """Assess every computed basin boundary on both polarities at once.

    Args:
        minimum_basins: Output of :func:`find_minimum_basins`.
        maximum_basins: Output of :func:`find_maximum_basins`.
        ascent_table: The effective ascent table the render draws from.
        descent_table: The effective descent table the render draws from.

    Returns:
        JSON-safe report: per-polarity ``n_basins``/``n_valid``/``per_basin``
        verdicts, and a global ``valid`` (True only when every basin on both
        polarities passes).
    """

    def _side(
        basins: dict[str, MinimumBasin] | dict[str, MaximumBasin],
        verdict_fn: Callable[[Any, Sequence[Any]], dict[str, Any]],
        table: Sequence[MaxConnection] | Sequence[MinConnection],
    ) -> dict[str, Any]:
        per_basin = {
            basin_id: verdict_fn(basin, table)
            for basin_id, basin in sorted(basins.items())
        }
        return {
            "n_basins": len(per_basin),
            "n_valid": sum(1 for v in per_basin.values() if v["valid"]),
            "per_basin": per_basin,
        }

    report: dict[str, Any] = {
        "minimum": _side(minimum_basins, validate_minimum_basin, descent_table),
        "maximum": _side(maximum_basins, validate_maximum_basin, ascent_table),
    }
    report["valid"] = all(
        side["n_valid"] == side["n_basins"] for side in report.values()
    )
    return report
