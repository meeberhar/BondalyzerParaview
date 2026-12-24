"""Assemble the preliminary basin loops from the distance-only vertex targets.

This is the Step 3 loop assembler, and it is deliberately NOT the Eulerian
chaining of :mod:`gba_topology2.src.connection_loops`. That module walks a graph
whose nodes are saddles AND extrema, so its trails run
``saddle - minimum - saddle - minimum`` and a reader sees lines that appear to
join one minimum to the next. The operator's rule is simpler and is the one
implemented here:

    a connection has a SADDLE at one end.

Every connection is one vertex-target row, ``saddle -> extremum``. A loop is
then ASSEMBLED from those rows, not searched for:

1. For an extremum ``E`` of the enclosed polarity, ``S(E)`` is the set of saddles
   whose branch of the opposite kind targets ``E`` (ascent branches for a
   maximum, descent branches for a minimum).
2. A CP ``B`` of the opposite polarity BRIDGES two saddles of ``S(E)`` when ``B``
   is the target of the ``kind`` branch of both.
3. The loop is the closed walk ``s1 - B1 - s2 - B2 - ... - s1`` over ``S(E)`` and
   the bridging CPs, each saddle and each bridge used once.

The walk is an Eulerian circuit of the bipartite graph ``S(E) x bridges``. When
that graph has an odd-degree node or is not one connected component, the ring
does not close and is reported as an OPEN walk naming the failure. It is never
closed with a synthetic chord: a chord is a connection the field did not supply,
and the whole point of this step is to see which connections the distance rule
actually produced.

Which graph encloses which polarity
-----------------------------------
``kind="descent"``  saddle -> minimum rows. The loop rings ONE maximum.
``kind="ascent"``   saddle -> maximum rows. The loop rings ONE minimum.

The enclosed extremum is not a node of its own loop -- the ring around a maximum
is made of minima and saddles -- so it comes from the other kind's rows: the
saddles on the ring around maximum ``M`` are exactly those whose ASCENT branch
targets ``M``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from gba_topology2.src.connection_loops import KINDS, ConnectionEdge, connection_edges

__all__ = [
    "LoopAssembly",
    "PreliminaryLoop",
    "assemble_preliminary_loops",
    "summarize_preliminary_loops",
]

#: A position on the sphere, world frame, as ``arc_points`` stores it.
Point = tuple[float, float, float]


@dataclass(frozen=True)
class PreliminaryLoop:
    """One assembled ring, or the open walk that failed to close.

    Attributes:
        enclosed_id: The extremum this ring bounds.
        node_ids: Nodes in walk order, alternating saddle and bridging CP. The
            first node is NOT repeated at the end; the ring closes from the last
            node back to the first.
        edge_ids: The vertex-target rows traversed, in order. ``edge_ids[i]``
            runs from ``node_ids[i]`` to ``node_ids[(i + 1) % n]``.
        points: Polyline of the walk, saddle-first arcs joined end to end.
        closed: True when the walk used every edge of the bipartite graph and
            returned to its start.
        reason: Why the walk is open; empty for a closed ring.
    """

    enclosed_id: str
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    points: tuple[Point, ...] = ()
    closed: bool = True
    reason: str = ""

    @property
    def n_edges(self) -> int:
        """Number of connections in the walk."""
        return len(self.edge_ids)


@dataclass(frozen=True)
class LoopAssembly:
    """The assembled rings of one kind, plus the extrema that did not close.

    Attributes:
        kind: ``"descent"`` (rings maxima) or ``"ascent"`` (rings minima).
        loops: The closed rings, one per extremum that closed.
        open_walks: The extrema whose ring did not close, each naming its
            failure.
        n_cps: How many extrema of the enclosed polarity were considered.
        cp_ids_without_loop: Extrema with no closed ring, sorted.
    """

    kind: str
    loops: tuple[PreliminaryLoop, ...]
    open_walks: tuple[PreliminaryLoop, ...]
    n_cps: int
    cp_ids_without_loop: tuple[str, ...]


def _eulerian_circuit(
    start: str,
    adjacency: dict[str, list[tuple[str, str]]],
) -> list[tuple[str, str, str]] | None:
    """Walk every edge of a bipartite multigraph once, returning the order.

    Hierholzer's algorithm. The graph is undirected: an edge is a vertex-target
    row, and it is traversed saddle-first or bridge-first depending on which end
    the walk arrives from.

    Args:
        start: Node to start the circuit at.
        adjacency: ``node -> [(neighbour, edge_id), ...]``.

    Returns:
        ``(from, to, edge_id)`` triples in walk order, or None when the graph
        has an odd-degree node or is not one connected component -- the two
        conditions under which no closed walk uses every edge.
    """
    if not adjacency:
        return None
    for nbrs in adjacency.values():
        if len(nbrs) % 2:
            return None
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for neighbour, _edge_id in adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    if seen != set(adjacency):
        return None

    return _trail(start, adjacency)


def _trail(
    start: str,
    adjacency: dict[str, list[tuple[str, str]]],
) -> list[tuple[str, str, str]]:
    """Walk every edge reachable from ``start`` once, in order.

    Hierholzer's stack algorithm. On an even graph it returns a closed circuit;
    on a graph with odd-degree nodes it returns a trail that still uses every
    edge of the component, which is the evidence an open ring is reported with.
    """
    used: set[str] = set()
    node_stack: list[str] = [start]
    edge_stack: list[str] = []
    nodes: list[str] = []
    edges: list[str] = []
    while node_stack:
        node = node_stack[-1]
        step: tuple[str, str] | None = None
        for neighbour, edge_id in adjacency[node]:
            if edge_id not in used:
                step = (neighbour, edge_id)
                break
        if step is None:
            nodes.append(node_stack.pop())
            if edge_stack:
                edges.append(edge_stack.pop())
        else:
            neighbour, edge_id = step
            used.add(edge_id)
            node_stack.append(neighbour)
            edge_stack.append(edge_id)
    nodes.reverse()
    edges.reverse()
    return [(nodes[i], nodes[i + 1], edges[i]) for i in range(len(edges))]


def _walk_points(
    circuit: Sequence[tuple[str, str, str]],
    by_id: dict[str, ConnectionEdge],
) -> tuple[Point, ...]:
    """Join the arcs of ``circuit`` into one continuous polyline.

    Arcs are stored saddle-first, so a step that leaves a node which is an arc's
    ENDPOINT traverses the arc backwards.
    """
    out: list[Point] = []
    for src, _dst, edge_id in circuit:
        edge = by_id.get(edge_id)
        if edge is None or len(edge.arc_points) < 2:
            continue
        pts = list(edge.arc_points)
        if edge.saddle_id != src:
            pts.reverse()
        out.extend(pts if not out else pts[1:])
    return tuple(out)


def _assemble_one(
    enclosed_id: str,
    saddles: Sequence[str],
    edges_by_saddle: dict[str, list[ConnectionEdge]],
) -> PreliminaryLoop:
    """Assemble the ring around one extremum, or report why it is open.

    Args:
        enclosed_id: The extremum the ring bounds.
        saddles: The saddles whose opposite-kind branch targets it.
        edges_by_saddle: ``saddle -> its ``kind`` edges``.

    Returns:
        The closed ring, or an open walk naming the failure.
    """
    if not saddles:
        return PreliminaryLoop(
            enclosed_id=enclosed_id,
            node_ids=(),
            edge_ids=(),
            closed=False,
            reason="no saddle targets this extremum",
        )

    # A bridge is a `kind` target shared by at least two of the extremum's
    # saddles: it is the CP the two saddles' branches meet at.
    sharers: dict[str, list[str]] = {}
    for saddle in saddles:
        for edge in edges_by_saddle.get(saddle, ()):
            sharers.setdefault(edge.target_id, []).append(saddle)
    bridges = {cp for cp, owners in sharers.items() if len(owners) >= 2}

    adjacency: dict[str, list[tuple[str, str]]] = {}
    by_id: dict[str, ConnectionEdge] = {}
    for saddle in saddles:
        for edge in edges_by_saddle.get(saddle, ()):
            if edge.target_id not in bridges:
                continue
            adjacency.setdefault(saddle, []).append((edge.target_id, edge.edge_id))
            adjacency.setdefault(edge.target_id, []).append((saddle, edge.edge_id))
            by_id[edge.edge_id] = edge

    if not adjacency:
        return PreliminaryLoop(
            enclosed_id=enclosed_id,
            node_ids=(),
            edge_ids=(),
            closed=False,
            reason="no bridging CP joins this extremum's saddles",
        )

    # Start at a saddle so the walk reads saddle-first, and at an odd-degree
    # node when there is one: an Eulerian trail must start there.
    saddles_here = sorted(node for node in adjacency if node in saddles)
    odd = sorted(node for node, nbrs in adjacency.items() if len(nbrs) % 2)
    start = (odd or saddles_here or sorted(adjacency))[0]
    circuit = _eulerian_circuit(start, adjacency)
    if circuit is None:
        reason = (
            f"odd-degree nodes: {', '.join(odd)}"
            if odd
            else "the bridging graph is not one connected component"
        )
        trail = _trail(start, adjacency)
        return PreliminaryLoop(
            enclosed_id=enclosed_id,
            node_ids=tuple([trail[0][0]] + [dst for _src, dst, _eid in trail])
            if trail
            else tuple(sorted(adjacency)),
            edge_ids=tuple(eid for _src, _dst, eid in trail),
            points=_walk_points(trail, by_id),
            closed=False,
            reason=reason,
        )

    node_ids = tuple([circuit[0][0]] + [dst for _src, dst, _eid in circuit])
    return PreliminaryLoop(
        enclosed_id=enclosed_id,
        node_ids=node_ids,
        edge_ids=tuple(eid for _src, _dst, eid in circuit),
        points=_walk_points(circuit, by_id),
        closed=True,
    )


def assemble_preliminary_loops(
    targets: Sequence[Any],
    kind: str,
    *,
    cp_ids: Sequence[str] | None = None,
) -> LoopAssembly:
    """Assemble one kind's preliminary loops from the vertex-target table.

    Args:
        targets: The WHOLE vertex-target table, both kinds. The enclosed
            extremum of a ring is named by the OPPOSITE kind's rows.
        kind: ``"descent"`` (rings maxima) or ``"ascent"`` (rings minima).
        cp_ids: Extrema of the enclosed polarity, for the count check. When
            omitted, the extrema named by the table are used.

    Returns:
        The :class:`LoopAssembly`.

    Raises:
        ValueError: Unknown kind.
    """
    if kind not in KINDS:
        raise ValueError(
            f"unknown connection kind {kind!r}; expected one of {sorted(KINDS)}"
        )
    other_kind = "ascent" if kind == "descent" else "descent"
    edges = connection_edges(targets, kind)
    other_edges = connection_edges(targets, other_kind)

    edges_by_saddle: dict[str, list[ConnectionEdge]] = {}
    for edge in edges:
        edges_by_saddle.setdefault(edge.saddle_id, []).append(edge)

    # The saddles that feed each extremum of the enclosed polarity.
    saddles_of: dict[str, set[str]] = {}
    for edge in other_edges:
        saddles_of.setdefault(edge.target_id, set()).add(edge.saddle_id)

    considered = sorted(set(cp_ids)) if cp_ids is not None else sorted(saddles_of)
    loops: list[PreliminaryLoop] = []
    open_walks: list[PreliminaryLoop] = []
    for enclosed_id in considered:
        ring = _assemble_one(
            enclosed_id,
            sorted(saddles_of.get(enclosed_id, ())),
            edges_by_saddle,
        )
        if ring.closed:
            loops.append(ring)
        else:
            open_walks.append(ring)

    closed_ids = {loop.enclosed_id for loop in loops}
    return LoopAssembly(
        kind=kind,
        loops=tuple(loops),
        open_walks=tuple(open_walks),
        n_cps=len(considered),
        cp_ids_without_loop=tuple(cp for cp in considered if cp not in closed_ids),
    )


def summarize_preliminary_loops(
    assembly: LoopAssembly,
    *,
    n_connections: int | None = None,
) -> dict[str, Any]:
    """Reduce a :class:`LoopAssembly` to counts and named failures for the card.

    Args:
        assembly: The assembly to summarize.
        n_connections: How many connections of this kind the table holds. When
            omitted, the edges used by the rings and the open walks are counted.

    Returns:
        A JSON-serializable dict: the ring count against the extremum count, the
        open walks with their reasons, and the extrema that own no ring.
    """
    used = sum(loop.n_edges for loop in assembly.loops) + sum(
        walk.n_edges for walk in assembly.open_walks
    )
    return {
        "kind": assembly.kind,
        "n_cps": assembly.n_cps,
        "n_loops": len(assembly.loops),
        "n_open_walks": len(assembly.open_walks),
        "n_edges": sum(loop.n_edges for loop in assembly.loops),
        "n_connections": used if n_connections is None else n_connections,
        "cp_ids_without_loop": list(assembly.cp_ids_without_loop),
        "open": [
            {"enclosed_id": walk.enclosed_id, "reason": walk.reason}
            for walk in assembly.open_walks
        ],
    }
