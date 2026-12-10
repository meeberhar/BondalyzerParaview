"""Identify the connection loops of the vertex-target connection graph.

This is the loop finder for Basin Step 3. It is deliberately NOT built from the
Step 3 connector tables: it reads the **vertex targets**, the target-saddle pairs
that the targeting rule designates, one per launch branch. That table is the
operator's settled statement of which extremum each saddle feeds, and it is the
only connection information this module reads.

Why loops exist at all
----------------------
A gradient field's separatrices tile the sphere. The descending separatrix that
leaves a saddle lands on a minimum, and the set of all such arcs is exactly the
1-skeleton of the maximum basins: the ring around one maximum is a closed
alternating cycle ``min - saddle - min - saddle - ...``, and every saddle on it
contributes BOTH of its descent branches. So the descent graph has every node of
even degree -- saddles degree 2, minima degree 4 -- and an even graph decomposes
into closed circuits. Each circuit is one maximum's basin ring, and the number of
circuits is the number of maxima.

The ascent graph is the same statement read from the other end: saddle ->
maximum arcs tile the minimum basins, and their circuits ring the minima.

That is the count check, and it is a theorem rather than a heuristic:
**loops == CPs of the enclosed polarity**. A short count means the graph is not a
tiling, so the report names the CPs that own no loop and the walks that failed to
close.

Which graph encloses which polarity
-----------------------------------
``kind="descent"``  saddle -> minimum arcs. Circuits ring ONE maximum.
``kind="ascent"``   saddle -> maximum arcs. Circuits ring ONE minimum.

Naming the enclosed CP -- and why the rings are unique
------------------------------------------------------
The enclosed extremum is not a node of its own loop -- the ring around a maximum
is made of minima and saddles -- so it comes from the second half of the
vertex-target table. A saddle on the ring around maximum ``M`` has both its
descent branches on that ring, and its ASCENT branches point at ``M``. So:

    the maximum a descent-loop encloses is the ascent target shared by the
    saddles on that loop.

This is why the loop identifier takes the WHOLE vertex-target table rather than
one polarity: the enclosing CP only exists in the other kind's targets.

It is also how the rings are made unique. The cycle decomposition of an even
graph is NOT unique -- two basins that share a valley minimum can be peeled into
one figure-eight circuit that belongs to neither basin. So the module does not
decompose the whole graph. It groups the edges by the CP their saddle feeds (the
opposite kind's target) and walks each group on its own, which is the
decomposition the field itself defines.

Which CPs a branch belongs between -- the cyclic rule
-----------------------------------------------------
A k = 2 saddle lies between TWO extrema of the enclosing polarity, and its two
branches of the opposite kind name both. Its ``kind`` branches are the
separatrices that form the boundary those two extrema share, so they are grouped
under EACH of them: the per-CP edge sets overlap, and that overlap is the
geometry rather than a bug.

That statement is exact only for k = 2. An index -3 saddle is a CROSS: four
ascent ports and four descent ports interleaved 90 deg apart, feeding four
maxima and four minima. Grouping all four of its descent separatrices under all
four maxima gives every maximum the same eight-edge graph, which peels into
2-edge lens loops and open walks -- the rings of a cross saddle are not four
copies of one graph.

The fix is the cyclic order. A saddle's separatrices leave it in a circle, and
the branch at port ``i`` bounds exactly the two sectors between port ``i - 1``
and port ``i + 1``. So a branch's owners are the targets of its two ADJACENT
branches of the opposite kind, read round the circle -- which is what
:func:`_saddle_circles` and :func:`_adjacent_owners` compute from each row's
``port_azimuth_deg``. For k = 2 the two neighbours ARE the two opposite
branches, so the k = 2 behaviour is reproduced exactly, and a row with no port
azimuth (a snapshot saved before the field existed) falls back to it.

A saddle with no target of the opposite kind feeds nothing, and its branches are
reported as unassigned rather than forced into a ring.

Completing a ring that failed to close
--------------------------------------
An open walk is a ring with one connection missing. Its two endpoints are the
odd-degree nodes, and the trail between them is complete: ``min - saddle - min -
saddle - ...`` running all the way round the basin and stopping short of the
start. That shape is what :func:`complete_loops` looks for. When a CP of the
enclosed polarity owns NO ring and owns exactly one open walk, the walk is that
CP's boundary and the missing edge is the chord from the walk's last node back to
its first, so the ring is completed with that one connection.

This is not a repair of the matrix and it does not claim a tiling. The completed
ring is a named, countable finding -- the chord is synthetic, it is drawn as
such, and the CP it encloses is reported as COMPLETED, not as ringed. The
count check keeps its teeth: ``loops == CPs`` is satisfied by the completions,
and the summary says how many of them were needed to get there.

Why the loops are drawn when a crossing gates them
--------------------------------------------------
A crossing vetoes the TILING CLAIM -- the assertion that these rings are the
basins of a field that can exist. It cannot veto the connections themselves,
which are the operator's own settled target table. So :class:`ConnectionReport`
carries :attr:`ConnectionReport.ungated_loops`: the same chaining, without the
claim. ``loops`` stays None when gated, which is what the export and the count
check read; the viewer draws the ungated chaining, because "show me every
connection" is a question about the table, not about planarity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from gba_topology2.src.arc_crossings import (
    DEFAULT_ENDPOINT_TOL_DEG,
    DEFAULT_MIN_ANGLE_DEG,
    Arc,
    Crossing,
    find_crossings,
    summarize_crossings,
)

__all__ = [
    "KINDS",
    "ConnectionEdge",
    "ConnectionLoops",
    "ConnectionReport",
    "LoopCompletion",
    "LoopReport",
    "OpenWalk",
    "check_connections",
    "complete_loops",
    "connection_coverage",
    "connection_edges",
    "feeds_of",
    "find_connection_loops",
    "summarize_connection_loops",
    "summarize_connections",
]

#: The two connection kinds, mapped to the polarity their circuits enclose.
KINDS: dict[str, str] = {"descent": "maximum", "ascent": "minimum"}

#: A position on the sphere, world frame, as ``arc_points`` stores it.
Point = tuple[float, float, float]


@dataclass(frozen=True)
class ConnectionEdge:
    """One target-saddle connection, as the vertex-target table states it.

    Attributes:
        saddle_id: Source saddle's seed id.
        target_id: The extremum the branch designates.
        branch_index: Index of the branch among branches of its own kind.
        arc_points: Polyline, saddle-first; empty when the row carried none.
        status: The targeting rule's verdict, kept so ``ambiguous`` is reportable.
    """

    saddle_id: str
    target_id: str
    branch_index: int
    arc_points: tuple[Point, ...] = ()
    status: str = "unique"

    @property
    def edge_id(self) -> str:
        """Stable identity, unique within one kind."""
        return f"{self.saddle_id}[{self.branch_index}]"

    @property
    def ambiguous(self) -> bool:
        """True when the targeting rule tied and could not separate by aim."""
        return self.status == "ambiguous"


@dataclass(frozen=True)
class OpenWalk:
    """A trail of connections that does not close.

    An open walk is the graph reporting that it is not a tiling: its endpoints
    are odd-degree nodes, which is a saddle whose branch goes nowhere or an
    extremum ringed by an odd number of saddles.

    Attributes:
        node_ids: Nodes in traversal order, endpoints first and last.
        edge_ids: The connections traversed, in order.
        start_id: First node.
        end_id: Last node.
        points: Polyline of the whole walk, for drawing.
        enclosed_id: The CP whose ring failed to close; None when the branch's
            saddle feeds no basin at all.
    """

    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    start_id: str
    end_id: str
    points: tuple[Point, ...] = ()
    enclosed_id: str | None = None

    @property
    def n_edges(self) -> int:
        """Number of connections in the walk."""
        return len(self.edge_ids)


@dataclass(frozen=True)
class ConnectionLoops:
    """One closed circuit of the connection graph: a basin's ring.

    Attributes:
        node_ids: Nodes in traversal order. The first node is NOT repeated at
            the end; the ring closes from the last node back to the first.
        edge_ids: The connections traversed, in order. ``edge_ids[i]`` runs from
            ``node_ids[i]`` to ``node_ids[(i + 1) % n]``.
        enclosed_id: The CP this ring bounds, read from the opposite kind's
            targets. Every saddle on the ring feeds it by construction, since
            the ring is the walk of exactly those saddles' branches.
        points: Polyline of the closed ring, for drawing.
        enclosed_points: Node positions, for the same reason.
    """

    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    enclosed_id: str | None
    points: tuple[Point, ...] = ()
    enclosed_points: tuple[Point, ...] = ()

    @property
    def n_edges(self) -> int:
        """Number of connections in the ring."""
        return len(self.edge_ids)


@dataclass(frozen=True)
class LoopCompletion:
    """A ring that failed to close, closed by the connection it was missing.

    An open walk is a basin boundary that runs all the way round and stops short
    of its start: its endpoints are the two odd-degree nodes. When a CP of the
    enclosed polarity owns NO ring and owns exactly one such walk, the walk is
    that CP's boundary, and the ring is completed by the connection that joins
    the walk's last node back to its first.

    The completion is a finding, not a repair. It is reported separately from
    :attr:`LoopReport.loops` so the count check keeps its teeth -- the summary
    says how many rings had to be completed to reach ``loops == CPs`` -- and the
    viewer draws the closing connection in its own hue, because a synthetic chord
    must never pass for a traced separatrix.

    Attributes:
        enclosed_id: The CP whose ring this completes.
        node_ids: The completed ring's nodes, first node NOT repeated at the end.
        edge_ids: The connections traversed, in order, closing edges last.
        closer_ids: The saddles that supplied the closing connections; empty for
            a purely synthetic chord.
        synthetic: True when a great-circle chord closed the ring, i.e. the field
            supplied no connection for the last step.
        points: Polyline of the completed ring, for drawing.
        walk_edges: The connections the open walk already had.
    """

    enclosed_id: str
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    closer_ids: tuple[str, ...] = ()
    synthetic: bool = False
    points: tuple[Point, ...] = ()
    walk_edges: tuple[str, ...] = ()

    @property
    def n_closing_edges(self) -> int:
        """Connections added to close the ring (1 chord, or 2 through a saddle)."""
        return len(self.edge_ids) - len(self.walk_edges)


@dataclass(frozen=True)
class LoopReport:
    """Loops, open walks, and the counts that make them actionable.

    Attributes:
        kind: ``"descent"`` or ``"ascent"``.
        enclosed_polarity: The polarity the circuits ring.
        loops: The closed circuits.
        open_walks: The trails that failed to close.
        n_edges: Connections in the graph.
        n_nodes: Nodes in the graph.
        n_odd: Odd-degree nodes, summed over the per-CP groups. Always even (the
            handshaking lemma), which is why the odd nodes can always be paired.
        n_unassigned: Connections whose saddle feeds no basin, so they belong to
            no ring. They are reported as open walks, never dropped.
        n_edges: Connections in the table. The per-CP groups OVERLAP -- a
            saddle's branches are the boundary its two extrema share -- so the
            edges summed over loops and walks exceed this by design. The
            invariant is per CP: each CP's own connections are used once.
        enclosed_by_loop: ``loop index -> enclosed CP id``.
        cp_ids_without_loop: CPs of the enclosed polarity that own no loop.
    """

    kind: str
    enclosed_polarity: str
    loops: tuple[ConnectionLoops, ...] = ()
    open_walks: tuple[OpenWalk, ...] = ()
    n_edges: int = 0
    n_nodes: int = 0
    n_odd: int = 0
    n_unassigned: int = 0
    enclosed_by_loop: Mapping[int, str] = field(default_factory=dict)
    cp_ids_without_loop: tuple[str, ...] = ()
    completions: tuple[LoopCompletion, ...] = ()


def connection_edges(
    targets: Sequence[Any],
    kind: str,
) -> list[ConnectionEdge]:
    """Read one kind of connection out of a vertex-target table.

    Accepts JSON rows (``basin_vertex_list``) and objects exposing the same
    attribute names, so the viewer can call it on its runtime table and a CLI on
    a saved snapshot.

    Args:
        targets: The vertex-target rows.
        kind: ``"descent"`` (saddle -> minimum) or ``"ascent"``
            (saddle -> maximum).

    Returns:
        One edge per row of that kind that designates a target, in input order.
        Rows with no target are dropped: a launch direction with nothing in
        front of it connects nothing, and adding it would create a degree-1 node
        that only manufactures an open walk.

    Raises:
        ValueError: Unknown kind.
    """
    if kind not in KINDS:
        raise ValueError(
            f"unknown connection kind {kind!r}; expected one of {sorted(KINDS)}"
        )
    out: list[ConnectionEdge] = []
    for row in targets:
        if _get(row, "kind") != kind:
            continue
        target = _get(row, "target_id")
        if not target:
            continue
        pts = _get(row, "arc_points") or ()
        out.append(
            ConnectionEdge(
                saddle_id=str(_get(row, "saddle_id", "")),
                target_id=str(target),
                branch_index=int(_get(row, "branch_index", 0) or 0),
                arc_points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts),
                status=str(_get(row, "status", "unique") or "unique"),
            )
        )
    return out


@dataclass
class _Graph:
    """Mutable adjacency for the Eulerian pass.

    Attributes:
        edges: The connections; a circuit is a list of indices into this list.
        adjacency: ``node -> [(edge index, other node)]``. Virtual edges carry
            negative indices.
        virtual: The synthetic odd-node pairings, in the order appended.
        virtual_used: Consumption flags for :attr:`virtual`.
        used: Consumption flags for :attr:`edges`.
    """

    edges: list[ConnectionEdge]
    adjacency: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    virtual: list[tuple[str, str]] = field(default_factory=list)
    virtual_used: list[bool] = field(default_factory=list)
    used: list[bool] = field(default_factory=list)

    def build(self) -> None:
        """Fill the adjacency from :attr:`edges` and pair up the odd nodes.

        Odd-degree nodes are joined by virtual edges so ONE Eulerian pass yields
        both the closed circuits and the open trails between the odd nodes: a
        circuit with no virtual edge is a closed ring, and cutting a circuit at
        its virtual edges leaves trails whose endpoints are the real odd nodes.
        """
        for i, e in enumerate(self.edges):
            self.adjacency.setdefault(e.saddle_id, []).append((i, e.target_id))
            self.adjacency.setdefault(e.target_id, []).append((i, e.saddle_id))
        # The handshaking lemma guarantees ``odd`` has even length, so the
        # pairing never leaves a node over.
        odd = sorted(n for n, adj in self.adjacency.items() if len(adj) % 2 == 1)
        self.virtual = list(zip(odd[::2], odd[1::2], strict=False))
        self.virtual_used = [False] * len(self.virtual)
        self.used = [False] * len(self.edges)
        for k, (u, v) in enumerate(self.virtual):
            self.adjacency[u].append((-1 - k, v))
            self.adjacency[v].append((-1 - k, u))

    def has_unused(self, node: str) -> bool:
        """Does ``node`` still have an unconsumed edge?"""
        for eid, _ in self.adjacency[node]:
            if eid >= 0:
                if not self.used[eid]:
                    return True
            elif not self.virtual_used[-1 - eid]:
                return True
        return False

    def circuit(self, start: str) -> list[int]:
        """One Eulerian circuit from ``start``, as edge indices in traversal order.

        Hierholzer's algorithm. Virtual edges keep their negative indices so the
        caller can split the circuit on them.

        Args:
            start: Node to start from.

        Returns:
            Edge indices in traversal order; virtual edges appear as negatives.
        """
        stack: list[tuple[str, int]] = [(start, -2)]
        out: list[int] = []
        while stack:
            node, incoming = stack[-1]
            nxt: tuple[int, str] | None = None
            for eid, other in self.adjacency[node]:
                if eid < 0:
                    if self.virtual_used[-1 - eid]:
                        continue
                    self.virtual_used[-1 - eid] = True
                elif self.used[eid]:
                    continue
                else:
                    self.used[eid] = True
                nxt = (eid, other)
                break
            if nxt is None:
                stack.pop()
                if incoming >= -1:
                    out.append(incoming)
                continue
            stack.append((nxt[1], nxt[0]))
        out.reverse()
        return out

    def decompose(self) -> list[tuple[list[str], list[int]]]:
        """Split the whole graph into trails, virtual edges removed.

        Returns:
            ``(node_ids, edge_indices)`` per trail. Every real edge appears in
            exactly one trail. A trail is NOT yet a loop: call
            :func:`_peel_cycles` to extract the closed circuits from it.
        """
        out: list[tuple[list[str], list[int]]] = []
        for start in sorted(self.adjacency):
            while self.has_unused(start):
                circuit = self.circuit(start)
                # Walk the nodes FIRST. The circuit's start node is the caller's
                # ``start``, not an endpoint of the first edge, and slicing a
                # node sequence keeps the pieces continuous by construction --
                # guessing a start per piece is how a ring comes out self-crossing.
                nodes = self.nodes_of(circuit, start)
                out.extend(self._cut_at_virtual(nodes, circuit))
        return out

    def _cut_at_virtual(
        self,
        nodes: Sequence[str],
        circuit: Sequence[int],
    ) -> list[tuple[list[str], list[int]]]:
        """Cut one Eulerian circuit at its virtual edges.

        Args:
            nodes: The circuit's nodes, ``len(circuit) + 1``, so edge
                ``circuit[i]`` runs ``nodes[i] -> nodes[i + 1]``.
            circuit: Edge indices from :meth:`circuit`.

        Returns:
            ``(node_ids, edge_indices)`` per piece. A circuit with no virtual
            edge is returned whole; each virtual edge is a synthetic bridge
            between two odd nodes, so cutting on it yields trails whose
            endpoints are the real odd nodes.
        """
        cuts = [i for i, eid in enumerate(circuit) if eid < 0]
        if not cuts:
            return [(list(nodes), list(circuit))]
        n = len(circuit)
        out: list[tuple[list[str], list[int]]] = []
        for k, cut in enumerate(cuts):
            stop = cuts[k + 1] if k + 1 < len(cuts) else cuts[0] + n
            # Edge circuit[i] runs nodes[i] -> nodes[i+1]; the piece after the
            # bridge at ``cut`` starts at the node the bridge landed on.
            piece_nodes = [nodes[i % n] for i in range(cut + 1, stop + 1)]
            piece_edges = [
                circuit[i % n] for i in range(cut + 1, stop) if circuit[i % n] >= 0
            ]
            if piece_edges:
                out.append((piece_nodes, piece_edges))
        return out

    def nodes_of(self, edge_ids: Sequence[int], start: str) -> list[str]:
        """Node sequence of the trail starting at ``start`` and taking ``edge_ids``.

        Virtual edges are bridges between two odd nodes, and they carry no entry
        in :attr:`edges` -- a negative index there is Python's wrap-around, which
        silently reads the LAST real edge and reports a step that never happened.
        A saddle whose two descent branches land on two minima that are each
        otherwise alone in the group is exactly that shape: the bridge joins those
        two minima, the wrap invents a self-loop at the saddle, and the report
        shows a one-edge "ring" of a single saddle plus a truncated walk. The
        bridge's endpoints are known exactly, so read them from the pairing.

        Args:
            edge_ids: Consecutive edge indices; virtual edges appear as negatives.
            start: An endpoint of ``edges[edge_ids[0]]``.

        Returns:
            ``len(edge_ids) + 1`` node ids, continuous by construction.
        """
        nodes = [start]
        cur = start
        for eid in edge_ids:
            if eid < 0:
                u, v = self.virtual[-1 - eid]
                nxt = v if cur == u else u
            else:
                e = self.edges[eid]
                nxt = e.target_id if cur == e.saddle_id else e.saddle_id
            nodes.append(nxt)
            cur = nxt
        return nodes

    def polyline(self, nodes: Sequence[str]) -> tuple[Point, ...]:
        """Concatenate the arcs of a trail into one continuous polyline.

        Every stored arc is saddle-first, so a step that leaves a node which is
        an arc ENDPOINT traverses the next arc BACKWARDS to stay continuous.

        Args:
            nodes: Node ids in traversal order.

        Returns:
            The world-frame polyline; empty when no arc carries points.
        """
        out: list[Point] = []
        for src, dst in pairwise(nodes):
            pts = self.arc_between(src, dst)
            if not pts:
                continue
            out.extend(pts if not out else pts[1:])
        return tuple(out)

    def arc_between(self, src: str, dst: str) -> list[Point]:
        """The arc from ``src`` to ``dst``, reversed if it is stored the other way.

        Args:
            src: Node the trail is leaving.
            dst: Node the trail is arriving at.

        Returns:
            The polyline, or an empty list when no arc connects them.
        """
        for e in self.edges:
            if e.saddle_id == src and e.target_id == dst and len(e.arc_points) >= 2:
                return list(e.arc_points)
            if e.saddle_id == dst and e.target_id == src and len(e.arc_points) >= 2:
                return list(reversed(e.arc_points))
        return []

    def node_position(self, node: str) -> Point | None:
        """One endpoint of any arc touching ``node``.

        The graph's nodes are exactly the CP centres its arcs run between, so an
        endpoint of a touching arc IS the node's position, to the precision the
        arc was written at.
        """
        for e in self.edges:
            if e.saddle_id == node and e.arc_points:
                return e.arc_points[0]
            if e.target_id == node and e.arc_points:
                return e.arc_points[-1]
        return None

    def real_degree(self, node: str) -> int:
        """Number of REAL connections at ``node``, virtual bridges excluded.

        The virtual edges added by :meth:`build` make every node even-degree --
        that is the point of adding them -- so a degree check that counts them
        reports zero odd nodes on a graph that is not a tiling at all.
        """
        return sum(1 for eid, _ in self.adjacency[node] if eid >= 0)


def _peel_cycles(
    nodes: Sequence[str],
    edges: Sequence[int],
) -> tuple[list[tuple[list[str], list[int]]], list[tuple[list[str], list[int]]]]:
    """Split one trail into its closed circuits and its open spine.

    Cutting an Eulerian circuit at the virtual bridges is not enough: a bridge
    whose both endpoints are the SAME node (the two odd nodes of a dangling
    branch, one of which is the ring's own node) leaves the ring welded to the
    spine, and reporting the weld as one open walk hides the ring that is
    actually there. Peeling fixes that.

    The walk is the standard cycle decomposition of a trail: extend a path, and
    the moment a node repeats, the segment between the two visits is a closed
    circuit. Splice it out and keep walking. What survives is the maximal open
    trail between the odd nodes.

    Args:
        nodes: Node ids, ``len(edges) + 1``, consecutive nodes joined by the
            corresponding edge.
        edges: Edge indices into the caller's edge list.

    Returns:
        ``(closed, open)``, each a list of ``(node_ids, edge_indices)``. A closed
        circuit repeats its first node at the end; the caller trims it.
    """
    closed: list[tuple[list[str], list[int]]] = []
    path_nodes: list[str] = [nodes[0]] if nodes else []
    path_edges: list[int] = []
    seen: dict[str, int] = {path_nodes[0]: 0} if nodes else {}

    for edge, nxt in zip(edges, nodes[1:], strict=True):
        path_edges.append(edge)
        path_nodes.append(nxt)
        if nxt in seen:
            p = seen[nxt]
            closed.append((path_nodes[p:], path_edges[p:]))
            path_nodes = path_nodes[: p + 1]
            path_edges = path_edges[:p]
            seen = {}
            for j, n in enumerate(path_nodes):
                seen.setdefault(n, j)
        else:
            seen[nxt] = len(path_nodes) - 1

    if path_edges:
        return closed, [(path_nodes, path_edges)]
    return closed, []


def find_connection_loops(
    targets: Sequence[Any],
    kind: str,
    *,
    cp_ids: Sequence[str] | None = None,
) -> LoopReport:
    """Decompose one kind of connection graph into one ring per enclosed CP.

    The rings are NOT found by decomposing the whole graph, because the cycle
    decomposition of an even graph is not unique: two basins sharing a valley
    minimum can be peeled into one figure-eight circuit that belongs to no
    basin. The vertex-target table is what makes the answer unique, and that is
    precisely the new information this module is built on. A saddle's ASCENT
    branches name the maxima it feeds, so the saddles that feed one maximum are
    named by the data, and the ring around that maximum is the walk of THEIR
    descent branches. Group by the opposite kind's targets, then walk each group.

    A saddle between two maxima is grouped under both, so the groups overlap and
    the edges summed over the loops exceed ``n_edges``. The invariant is per CP:
    each CP's own connections are used exactly once.

    Args:
        targets: The vertex-target rows, BOTH kinds. The enclosed CP is read
            from the kind opposite ``kind``, so passing only ``kind``'s rows
            leaves every ring unassigned.
        kind: ``"descent"`` rings a maximum; ``"ascent"`` rings a minimum.
        cp_ids: CP ids of the enclosed polarity, for the count check. None skips
            the ``cp_ids_without_loop`` set.

    Returns:
        The :class:`LoopReport`. Findings are reported, never raised: a graph
        that is not a tiling is a result to display, not an exception.

    Raises:
        ValueError: Unknown kind.
    """
    if kind not in KINDS:
        raise ValueError(
            f"unknown connection kind {kind!r}; expected one of {sorted(KINDS)}"
        )
    edges = connection_edges(targets, kind)
    # saddle id -> the CP it feeds, read from the OPPOSITE kind's targets.
    feeds = _feeds_map(targets, "ascent" if kind == "descent" else "descent")
    # The cyclic order, when the rows carry port azimuths. It refines `feeds`
    # branch by branch; a saddle without azimuths keeps the k = 2 answer.
    circles = _saddle_circles(targets)

    groups: dict[str, list[ConnectionEdge]] = {}
    unassigned: list[ConnectionEdge] = []
    for e in edges:
        saddle_circle = circles.get(e.saddle_id)
        if saddle_circle is not None:
            circle = saddle_circle.get((kind, e.branch_index))
            owners = (
                ()
                if circle is None
                else _adjacent_owners(circle, (kind, e.branch_index), kind)
            )
        else:
            owners = feeds.get(e.saddle_id) or ()
        if not owners:
            unassigned.append(e)
        for owner in owners:
            groups.setdefault(owner, []).append(e)

    loops: list[ConnectionLoops] = []
    walks: list[OpenWalk] = []
    n_odd = 0
    for owner in sorted(groups):
        group_edges = groups[owner]
        graph = _Graph(edges=group_edges)
        graph.build()
        for trail_nodes, seg in graph.decompose():
            closed, opened = _peel_cycles(trail_nodes, seg)
            for ring_nodes, ring_edges in closed:
                loops.append(
                    ConnectionLoops(
                        node_ids=tuple(ring_nodes[:-1]),
                        edge_ids=tuple(group_edges[i].edge_id for i in ring_edges),
                        enclosed_id=owner,
                        points=graph.polyline(ring_nodes),
                        enclosed_points=tuple(
                            p
                            for p in (graph.node_position(n) for n in ring_nodes[:-1])
                            if p is not None
                        ),
                    )
                )
            for walk_nodes, walk_edges in opened:
                walks.append(
                    OpenWalk(
                        node_ids=tuple(walk_nodes),
                        edge_ids=tuple(group_edges[i].edge_id for i in walk_edges),
                        start_id=walk_nodes[0],
                        end_id=walk_nodes[-1],
                        points=graph.polyline(walk_nodes),
                        enclosed_id=owner,
                    )
                )
        n_odd += sum(1 for n in graph.adjacency if graph.real_degree(n) % 2 == 1)

    # A saddle with no target of the enclosing kind feeds no basin, so its
    # branches belong to no ring. They are reported, not silently dropped.
    for e in unassigned:
        walks.append(
            OpenWalk(
                node_ids=(e.saddle_id, e.target_id),
                edge_ids=(e.edge_id,),
                start_id=e.saddle_id,
                end_id=e.target_id,
                points=e.arc_points,
                enclosed_id=None,
            )
        )

    enclosed = {i: l.enclosed_id for i, l in enumerate(loops) if l.enclosed_id}
    missing: tuple[str, ...] = ()
    if cp_ids is not None:
        missing = tuple(sorted(set(cp_ids) - set(enclosed.values())))

    completions = complete_loops(
        edges=edges,
        loops=loops,
        walks=walks,
        owners=feeds_of(targets, kind),
        cp_ids=cp_ids,
    )

    return LoopReport(
        kind=kind,
        enclosed_polarity=KINDS[kind],
        loops=tuple(loops),
        open_walks=tuple(walks),
        n_edges=len(edges),
        n_nodes=len({n for e in edges for n in (e.saddle_id, e.target_id)}),
        n_odd=n_odd,
        n_unassigned=len(unassigned),
        enclosed_by_loop=enclosed,
        cp_ids_without_loop=missing,
        completions=completions,
    )


def feeds_of(targets: Sequence[Any], kind: str) -> dict[str, tuple[str, ...]]:
    """``saddle id -> the CPs of ``kind``'s enclosed polarity it feeds``.

    The public form of :func:`_feeds_map`: it picks the kind from the enclosed
    polarity itself, so a caller holding the vertex table and a ``kind`` can ask
    "which saddles feed this extremum?" without knowing that the answer lives in
    the OPPOSITE kind's targets.

    Args:
        targets: The vertex-target rows, both kinds.
        kind: ``"descent"`` (answers with maxima) or ``"ascent"`` (minima).

    Returns:
        ``saddle id -> sorted target ids``; a saddle with no such target is absent.
    """
    return _feeds_map(targets, "ascent" if kind == "descent" else "descent")


def _chord_points(a: Point, b: Point, n: int = 24) -> tuple[Point, ...]:
    """The great-circle arc from ``a`` to ``b``, for drawing a synthetic chord.

    A completion's closing step has no traced path -- the field offered no
    connection -- so what gets drawn is the shortest arc between the two nodes.
    It is a chord, and it is drawn as one: the caller marks the ring
    :attr:`LoopCompletion.synthetic` so the operator can tell a completed ring
    from a chained one.

    Args:
        a: Start position, world frame.
        b: End position, world frame.
        n: Number of segments.

    Returns:
        ``n + 1`` positions on the sphere through ``a`` and ``b``; the straight
        segment when the two are antipodal (no unique shortest arc) or one is
        degenerate.
    """
    ua = _unit(a)
    ub = _unit(b)
    if ua is None or ub is None:
        return (a, b)
    cos_w = max(-1.0, min(1.0, _dot(ua, ub)))
    if cos_w <= -1.0 + 1e-12:
        return (a, b)
    omega = math.acos(cos_w)
    radius = (_norm(a) + _norm(b)) / 2.0
    if omega <= 1e-9:
        return (a, b)
    sin_w = math.sin(omega)
    out: list[Point] = []
    for k in range(n + 1):
        t = k / n
        s0 = math.sin((1.0 - t) * omega) / sin_w
        s1 = math.sin(t * omega) / sin_w
        out.append(
            (
                radius * (s0 * ua[0] + s1 * ub[0]),
                radius * (s0 * ua[1] + s1 * ub[1]),
                radius * (s0 * ua[2] + s1 * ub[2]),
            )
        )
    return tuple(out)


def _unit(p: Point) -> tuple[float, float, float] | None:
    """Unit radial of ``p``; None when it is degenerate."""
    n = _norm(p)
    if n <= 0.0:
        return None
    return (p[0] / n, p[1] / n, p[2] / n)


def _norm(p: Point) -> float:
    """Euclidean length of ``p``."""
    return math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])


def _dot(a: Point, b: Point) -> float:
    """Dot product of two 3-vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def complete_loops(
    *,
    edges: Sequence[ConnectionEdge],
    loops: Sequence[ConnectionLoops],
    walks: Sequence[OpenWalk],
    owners: Mapping[str, Sequence[str]],
    cp_ids: Sequence[str] | None,
) -> tuple[LoopCompletion, ...]:
    """Close the rings that failed to close, with the connection they were missing.

    The rule is narrow on purpose, because a completion is an assertion about a
    basin and a wrong one is worse than an open walk. A CP is completed only when:

    * it is of the enclosed polarity and owns NO ring, and
    * it owns exactly ONE open walk, and
    * that walk has at least two edges -- a one-edge walk is a dangling branch,
      not a boundary that stopped short, and
    * BOTH endpoints of the walk are extrema of the enclosed polarity.

    That last condition is what separates "the boundary ran round and stopped
    short of its start" from "a saddle's branch designates nothing". A walk that
    ENDS at a saddle ends there because the table has no connection for it -- the
    analysis is incomplete at that saddle -- and a chord drawn there invents a
    separatrix at precisely the point the data says it does not know. A walk
    between two extrema is the boundary of a basin; a walk that trails off into a
    saddle is a hole in the table, and it stays an open walk.

    Given such a walk, the closing step is looked for in the data before it is
    invented. A saddle that feeds this CP and has ``kind`` connections to BOTH
    endpoints of the walk closes the ring through itself, using two real
    connections; that is a genuine ring the grouping merely failed to walk. Only
    when no such saddle exists is the ring closed by a synthetic great-circle
    chord between the endpoints, and then :attr:`LoopCompletion.synthetic` is set.

    Args:
        edges: Every connection of this kind (used to find closing connections
            and to build polylines).
        loops: The rings that chained.
        walks: The trails that did not close.
        owners: ``saddle id -> CPs of the enclosed polarity it feeds``, from
            :func:`feeds_of`.
        cp_ids: CP ids of the enclosed polarity. None completes nothing -- the
            set of CPs with no ring is exactly what this function needs.

    Returns:
        One :class:`LoopCompletion` per completed CP, in CP-id order.
    """
    if not cp_ids:
        return ()
    ringed = {l.enclosed_id for l in loops if l.enclosed_id}
    by_saddle: dict[str, list[ConnectionEdge]] = {}
    for e in edges:
        by_saddle.setdefault(e.saddle_id, []).append(e)
    positions: dict[str, Point] = {}
    for e in edges:
        if e.arc_points:
            positions.setdefault(e.saddle_id, e.arc_points[0])
            positions.setdefault(e.target_id, e.arc_points[-1])
    # The extrema this kind's connections run TO: minima for descent, maxima for
    # ascent. A walk endpoint that is not one of these is a saddle.
    extrema = {e.target_id for e in edges}

    out: list[LoopCompletion] = []
    for cp in sorted(set(cp_ids) - ringed):
        group = [w for w in walks if w.enclosed_id == cp]
        if len(group) != 1:
            continue
        walk = group[0]
        if len(walk.node_ids) < 3 or not walk.edge_ids:
            continue
        start, end = walk.node_ids[0], walk.node_ids[-1]
        if start not in extrema or end not in extrema:
            continue
        closer = _closing_saddle(cp, start, end, owners, by_saddle)
        if closer is not None:
            to_start, to_end = closer
            node_ids = (*walk.node_ids, to_start.saddle_id)
            edge_ids = (*walk.edge_ids, to_end.edge_id, to_start.edge_id)
            # The walk arrives at `end`; the ring leaves it along to_end BACKWARDS
            # (end -> saddle) and returns to `start` along to_start forwards
            # (saddle -> start). Arcs are stored saddle-first, hence the reverse.
            pts = _walk_points(edges, walk.node_ids)
            pts += list(reversed(_arc_of(to_end)))[1:] + _arc_of(to_start)[1:]
            out.append(
                LoopCompletion(
                    enclosed_id=cp,
                    node_ids=node_ids,
                    edge_ids=edge_ids,
                    closer_ids=(to_start.saddle_id,),
                    synthetic=False,
                    points=tuple(pts),
                    walk_edges=tuple(walk.edge_ids),
                )
            )
            continue
        pa, pb = positions.get(end), positions.get(start)
        if pa is None or pb is None:
            continue
        out.append(
            LoopCompletion(
                enclosed_id=cp,
                node_ids=tuple(walk.node_ids),
                edge_ids=(*walk.edge_ids, f"chord:{end}->{start}"),
                synthetic=True,
                points=tuple(
                    _walk_points(edges, walk.node_ids) + list(_chord_points(pa, pb)[1:])
                ),
                walk_edges=tuple(walk.edge_ids),
            )
        )
    return tuple(out)


def _closing_saddle(
    cp: str,
    start: str,
    end: str,
    owners: Mapping[str, Sequence[str]],
    by_saddle: Mapping[str, Sequence[ConnectionEdge]],
) -> tuple[ConnectionEdge, ConnectionEdge] | None:
    """The saddle that closes a walk by connecting to both its endpoints.

    Args:
        cp: The CP whose ring is being completed; the saddle must feed it.
        start: The walk's first node.
        end: The walk's last node.
        owners: ``saddle id -> CPs it feeds``.
        by_saddle: ``saddle id -> its connections of this kind``.

    Returns:
        ``(edge_to_start, edge_to_end)``, or None when no saddle qualifies. A
        saddle whose two connections land on the SAME endpoint does not qualify.
    """
    for _saddle, feeds in sorted(owners.items()):
        if cp not in feeds:
            continue
        group = by_saddle.get(_saddle, ())
        to_start = next((e for e in group if e.target_id == start), None)
        to_end = next((e for e in group if e.target_id == end), None)
        if to_start is not None and to_end is not None:
            return (to_start, to_end)
    return None


def _arc_of(edge: ConnectionEdge) -> list[Point]:
    """``edge``'s polyline, saddle-first; empty when it has none."""
    return list(edge.arc_points)


def _walk_points(edges: Sequence[ConnectionEdge], nodes: Sequence[str]) -> list[Point]:
    """Concatenated polyline of the trail through ``nodes``.

    Arcs are stored saddle-first, so a step that leaves a node which is an arc's
    ENDPOINT traverses the next arc backwards. Mirrors :meth:`_Graph.polyline`
    for the caller that has the edge list rather than the graph.
    """
    out: list[Point] = []
    for src, dst in pairwise(nodes):
        pts: list[Point] = []
        for e in edges:
            if e.saddle_id == src and e.target_id == dst and len(e.arc_points) >= 2:
                pts = list(e.arc_points)
                break
            if e.saddle_id == dst and e.target_id == src and len(e.arc_points) >= 2:
                pts = list(reversed(e.arc_points))
                break
        if not pts:
            continue
        out.extend(pts if not out else pts[1:])
    return out


def connection_coverage(
    targets: Sequence[Any],
    kind: str,
    *,
    report: LoopReport | None = None,
) -> dict[str, Any]:
    """Which connections of one kind are represented in the chained rings.

    "Show all maximum connections" is a question about the operator's target
    table: every saddle's uphill connection should be on screen. The ring
    chaining is a claim about the tiling, and it can leave a connection out --
    it lands in an open walk, or its saddle feeds no basin -- so a viewer that
    draws only ring edges draws a subset and calls it all. This function is the
    check the operator asked for: it names the connections, and the TARGETS,
    that the rings do not carry.

    Args:
        targets: The vertex-target rows, both kinds.
        kind: ``"descent"`` (saddle -> minimum) or ``"ascent"`` (saddle -> maximum).
        report: A precomputed :class:`LoopReport` for this kind; None chains one.

    Returns:
        JSON-safe dict: ``n_connections``, ``n_in_loops``, ``n_in_walks``,
        ``n_unrepresented``, ``unrepresented_edges``, ``targets_total``,
        ``targets_in_loops``, ``targets_unrepresented`` (targets that have a
        connection but appear in no ring edge), ``n_completions``,
        ``completed_ids``, and ``completions``.
    """
    loop_report = report if report is not None else find_connection_loops(targets, kind)
    edges = connection_edges(targets, kind)
    in_loops = {eid for loop in loop_report.loops for eid in loop.edge_ids}
    in_loops |= {eid for c in loop_report.completions for eid in c.edge_ids}
    in_walks = {eid for w in loop_report.open_walks for eid in w.edge_ids}
    by_id = {e.edge_id: e for e in edges}
    missing = sorted(eid for eid in by_id if eid not in in_loops)
    targets_loops = {by_id[eid].target_id for eid in in_loops if eid in by_id}
    targets_all = {e.target_id for e in edges}
    return {
        "kind": kind,
        "n_connections": len(edges),
        "n_in_loops": len([eid for eid in by_id if eid in in_loops]),
        "n_in_walks": len([eid for eid in by_id if eid in in_walks]),
        "n_unrepresented": len(missing),
        "unrepresented_edges": missing,
        "targets_total": len(targets_all),
        "targets_in_loops": len(targets_loops),
        "targets_unrepresented": sorted(targets_all - targets_loops),
        "n_completions": len(loop_report.completions),
        "completed_ids": sorted(c.enclosed_id for c in loop_report.completions),
        "completions": [
            {
                "enclosed_id": c.enclosed_id,
                "synthetic": c.synthetic,
                "n_edges": len(c.edge_ids),
                "n_closing_edges": c.n_closing_edges,
                "closer_ids": list(c.closer_ids),
                "edge_ids": list(c.edge_ids),
            }
            for c in loop_report.completions
        ],
    }


def _feeds_map(targets: Sequence[Any], other_kind: str) -> dict[str, tuple[str, ...]]:
    """``saddle id -> the CPs it feeds``, from one kind's targets.

    A saddle sits on the boundary between TWO extrema of the enclosing polarity
    and its two branches of ``other_kind`` name both of them. Its ``kind``
    branches are the separatrices that form the shared boundary, so they belong
    to BOTH rings -- which is why a saddle's edges are grouped under each owner
    and the per-CP edge sets overlap. That overlap is the geometry, not a bug:
    the descending separatrix of a saddle between maxima M and M' is precisely
    the boundary M and M' share.

    This is the k = 2 rule, and it is the fallback: it is exact when a saddle
    has two branches of each kind, and over-broad for a higher-order saddle,
    which is why :func:`_saddle_circles` supersedes it whenever the port
    azimuths are available.

    A saddle with no target of ``other_kind`` feeds nothing and gets no entry;
    the caller reports its branches as unassigned.
    """
    votes: dict[str, set[str]] = {}
    for row in targets:
        if _get(row, "kind") != other_kind:
            continue
        target = _get(row, "target_id")
        if not target:
            continue
        votes.setdefault(str(_get(row, "saddle_id", "")), set()).add(str(target))
    return {s: tuple(sorted(t)) for s, t in votes.items() if t}


@dataclass(frozen=True)
class _CircleBranch:
    """One targeted branch, positioned on its saddle's circle."""

    branch_index: int
    kind: str
    target_id: str
    azimuth_deg: float


def _saddle_circles(
    targets: Sequence[Any],
) -> dict[str, dict[tuple[str, int], tuple[_CircleBranch, ...]]]:
    """``saddle id -> (branch key -> the saddle's branches in cyclic order)``.

    A saddle's separatrices leave it in CYCLIC order, and the ring a given
    extremum owns is bounded by the branches that leave toward it. So the
    extrema a branch's edge belongs between are named by its two NEIGHBOURS on
    the circle, not by every branch of the opposite kind. For a k = 2 saddle the
    two neighbours ARE the two opposite branches, so this reproduces
    :func:`_feeds_map` exactly; for a k = 4 saddle (an index -3 point, four
    maxima and four minima) it is the difference between each maximum's ring
    taking the two descent separatrices that bound it and taking all four, which
    is what makes the four rings of a cross saddle close.

    The circle is built from BOTH kinds, so ascent and descent azimuths
    interleave on one common reference. Rows without a port azimuth -- a
    snapshot saved before the field existed, a degenerate port -- are skipped,
    and a saddle left with no circle falls back to the k = 2 rule.

    Args:
        targets: The vertex-target rows, BOTH kinds.

    Returns:
        Per saddle id, a mapping from ``(kind, branch_index)`` to that saddle's
        targeted branches sorted by azimuth. Saddles with no positioned branch
        are absent.
    """
    by_saddle: dict[str, list[_CircleBranch]] = {}
    for row in targets:
        row_kind = _get(row, "kind")
        if row_kind not in KINDS:
            continue
        target = _get(row, "target_id")
        if not target:
            continue
        azimuth = _get(row, "port_azimuth_deg")
        if azimuth is None:
            continue
        by_saddle.setdefault(str(_get(row, "saddle_id", "")), []).append(
            _CircleBranch(
                branch_index=int(_get(row, "branch_index", 0) or 0),
                kind=str(row_kind),
                target_id=str(target),
                azimuth_deg=float(azimuth),
            )
        )
    return {
        saddle: {(b.kind, b.branch_index): circle for b in circle}
        for saddle, circle in (
            (s, tuple(sorted(v, key=lambda b: (b.azimuth_deg, b.kind, b.branch_index))))
            for s, v in by_saddle.items()
        )
    }


def _adjacent_owners(
    circle: Sequence[_CircleBranch],
    self_key: tuple[str, int],
    kind: str,
) -> tuple[str, ...]:
    """The CPs named by the opposite-kind branches adjacent to one branch.

    Walking each way round the circle from ``self_key`` and stopping at the
    first branch of the opposite kind is what makes the rule survive a missing
    target: a branch that designates nothing bounds no ring, so the walk passes
    it and takes the next one that does. A saddle whose circle holds only one
    polarity names nothing.

    Args:
        circle: The saddle's targeted branches in cyclic order.
        self_key: ``(kind, branch_index)`` of the branch whose owners are wanted.
        kind: The kind of that branch; owners come from the other kind.

    Returns:
        The adjacent targets, sorted and de-duplicated. Empty when the circle
        has no opposite-kind branch with a target.
    """
    n = len(circle)
    pos = next(
        (i for i, b in enumerate(circle) if (b.kind, b.branch_index) == self_key),
        None,
    )
    if pos is None or n < 2:
        return ()
    owners: set[str] = set()
    for step in (-1, 1):
        j = (pos + step) % n
        for _ in range(n):
            b = circle[j]
            if b.kind != kind:
                owners.add(b.target_id)
                break
            j = (j + step) % n
    return tuple(sorted(owners))


def summarize_connection_loops(
    report: LoopReport,
    *,
    n_cps: int | None = None,
) -> dict[str, Any]:
    """Reduce a :class:`LoopReport` to counts and warnings for the panel.

    The count check is the theorem: an even connection graph tiles the sphere,
    so its circuits ARE the basins and their number is the number of CPs of the
    enclosed polarity. A short count is not a rounding issue -- it means the
    graph is not a tiling -- so the operator gets the names, not just the number.

    Args:
        report: The output of :func:`find_connection_loops`.
        n_cps: Number of CPs of the enclosed polarity. None skips the count check.

    Returns:
        JSON-safe dict: the counts, the per-loop enclosed CP, the open walks, the
        CPs with no loop, and ``warnings`` in report order.
    """
    label = report.enclosed_polarity
    warnings: list[str] = []
    completed = {c.enclosed_id: c for c in report.completions}

    if report.open_walks:
        for w in report.open_walks[:20]:
            owner = (
                f" of {w.enclosed_id}" if w.enclosed_id else " (saddle feeds no basin)"
            )
            done = completed.get(w.enclosed_id or "")
            if done is not None:
                # The walk IS the ring, and the ring was completed: saying "did
                # not close" next to a ring that is on screen is the contradiction
                # the operator has to resolve, so name the completion instead.
                how = (
                    "a great-circle chord"
                    if done.synthetic
                    else "the connection through " + ", ".join(done.closer_ids)
                )
                warnings.append(
                    f"{label} ring of {w.enclosed_id} completed with {how}: "
                    f"{w.start_id} -> {w.end_id} was one connection short of closing"
                )
                continue
            warnings.append(
                f"open {label} connection walk{owner}: "
                f"{w.start_id} -> {w.end_id} ({w.n_edges} connection(s) did not close)"
            )
        if len(report.open_walks) > 20:
            warnings.append(f"... and {len(report.open_walks) - 20} more open walks")
    if report.n_unassigned:
        warnings.append(
            f"{report.n_unassigned} connection(s) whose saddle feeds no {label}: "
            "no target of the enclosing kind, or its targets disagree"
        )

    count_matches: bool | None = None
    if n_cps is not None:
        # A completed ring is a ring the operator can see, so the count that
        # answers "is every extremum ringed?" counts it. `count_matches` is the
        # chained count, which is what the tiling theorem is about; the
        # COMPLETED count is reported next to it, never merged into it silently.
        count_matches = len(report.loops) == n_cps
        # A completed CP is not "without a loop" any more -- it has one, on
        # screen, and naming it in both breaths is the contradiction the operator
        # has to resolve. The completion warning above owns its name.
        unringed = [c for c in report.cp_ids_without_loop if c not in completed]
        if not count_matches:
            tail = (
                f", {len(report.completions)} completed" if report.completions else ""
            )
            warnings.append(
                f"{len(report.loops)} connection loop(s) for {n_cps} {label} CPs "
                f"-- the connections do not tile the sphere{tail}"
            )
            if unringed:
                extra = len(unringed) - 20
                warnings.append(
                    f"no {label} loop for: "
                    + ", ".join(unringed[:20])
                    + (f" (+{extra} more)" if extra > 0 else "")
                )

    return {
        "kind": report.kind,
        "enclosed_polarity": report.enclosed_polarity,
        "n_loops": len(report.loops),
        "n_open_walks": len(report.open_walks),
        "n_edges": report.n_edges,
        "n_nodes": report.n_nodes,
        "n_odd": report.n_odd,
        "n_unassigned": report.n_unassigned,
        "n_cps": n_cps,
        "count_matches": count_matches,
        "n_enclosed_known": len(report.enclosed_by_loop),
        "cp_ids_without_loop": list(report.cp_ids_without_loop),
        "n_completions": len(report.completions),
        "n_loops_completed": len(report.loops) + len(report.completions),
        "completed_ids": sorted(c.enclosed_id for c in report.completions),
        "completions": [
            {
                "enclosed_id": c.enclosed_id,
                "synthetic": c.synthetic,
                "n_edges": len(c.edge_ids),
                "n_closing_edges": c.n_closing_edges,
                "closer_ids": list(c.closer_ids),
                "edge_ids": list(c.edge_ids),
                "node_ids": list(c.node_ids),
            }
            for c in report.completions
        ],
        "open_walks": [
            {
                "start_id": w.start_id,
                "end_id": w.end_id,
                "enclosed_id": w.enclosed_id,
                "n_edges": w.n_edges,
                "edge_ids": list(w.edge_ids),
            }
            for w in report.open_walks
        ],
        "loops": [
            {
                "index": i,
                "enclosed_id": l.enclosed_id,
                "n_edges": l.n_edges,
                "n_nodes": len(l.node_ids),
                "node_ids": list(l.node_ids),
                "edge_ids": list(l.edge_ids),
            }
            for i, l in enumerate(report.loops)
        ],
        "warnings": warnings,
    }


def _get(row: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping row or an object attribute."""
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


@dataclass(frozen=True)
class ConnectionReport:
    """Crossings and loops for one kind, with crossings taking precedence.

    The crossing check runs first and GATES loop discovery. A connection matrix
    whose connectors cross cannot be tiled into rings: a crossing is a claim that
    two separatrices share a point that is not a critical point, which no
    gradient field can do. Reporting rings on top of that matrix would be
    reporting the topology of a field that cannot exist, so the loops are left
    empty and the crossings are the finding.

    Two things lift that gate, and both are judgements about what the meeting
    PROVES rather than exceptions to the rule:

    * Only the ``"crossing"`` category gates. :mod:`arc_crossings` defines three
      categories and says in its own module docstring which are statements about
      planarity: ``grazing`` is counted separately as the likely artifact of
      geodesic approximation, and ``through_vertex`` is explicitly "not a
      crossing of two edges, it is an occlusion failure -- a real finding, and a
      different finding".
    * A connection graph that TILES the sphere is planar by construction -- the
      tiling exhibits the faces -- so no polyline meeting can contradict it. See
      :func:`_is_tiling`.

    Gating on everything the detector returned made one meeting switch off every
    ring on the screen: on ``arwen.plt`` atom 8 the descent matrix carries a
    single 86-degree ``through_vertex`` meeting and the ascent matrix one 14-degree
    geodesic crossing, and in both cases the four rings chained are exactly the
    four extrema of a field whose Euler characteristic is 2. The rings are the
    answer to the operator's question, so they are drawn and the findings travel
    in :attr:`observations`.

    Repairing a crossed matrix is deliberately out of scope: the operator reviews
    the flagged crossings and adjusts the topology parameters.

    Attributes:
        kind: ``"descent"`` or ``"ascent"``.
        crossings: The planarity violations that GATED discovery -- the
            ``"crossing"`` category, empty when a tiling proved the matrix
            planar. Non-empty means :attr:`loops` is None.
        observations: Findings among the RESOLVED arcs that did not gate: the
            non-planarity categories, and every meeting when a tiling proved the
            matrix planar. Reported with the crossings, never gating.
        n_crossings_unresolved: Crossings whose arcs are all unresolved stubs.
        loops: The :class:`LoopReport`, or None when crossings stopped discovery.
        ungated_loops: The SAME chaining as :attr:`loops`, without the tiling
            claim. A crossing vetoes the assertion that these rings are the
            basins of a field that can exist; it cannot veto the connections,
            which are the operator's own target table. So a gated report keeps
            :attr:`loops` None -- the export and the count check read that, and
            they must not publish a topology built on a crossed matrix -- and
            carries the chaining here for the viewer, whose "show me every
            connection" is a question about the table, not about planarity.
            Always set when the chaining ran, gated or not.
    """

    kind: str
    crossings: tuple[Crossing, ...] = ()
    observations: tuple[Crossing, ...] = ()
    n_crossings_unresolved: int = 0
    loops: LoopReport | None = None
    ungated_loops: LoopReport | None = None

    @property
    def blocked(self) -> bool:
        """True when crossings prevented loop discovery."""
        return self.loops is None and bool(self.crossings)

    @property
    def drawable(self) -> LoopReport | None:
        """The chaining to put on screen: the claimed one, else the ungated one.

        The viewer draws rings; it is not the place that decides whether a
        matrix is a valid topology, and a crossed matrix whose connections are
        on screen is more informative than an empty screen. The gate stays in
        force everywhere the tiling is ASSERTED -- :attr:`loops` is what
        ``export_overlay`` and the count check read.
        """
        return self.loops if self.loops is not None else self.ungated_loops


def vertex_arcs(targets: Sequence[Any], kind: str) -> tuple[list[Arc], int]:
    """Build the connectors of one kind from the vertex-target table.

    Args:
        targets: The vertex-target rows.
        kind: ``"descent"`` or ``"ascent"``.

    Returns:
        ``(arcs, n_without_points)``. Rows with no polyline are skipped -- there
        is nothing to test -- and counted, so a silent drop cannot hide arcs from
        the crossing check.
    """
    arcs: list[Arc] = []
    skipped = 0
    for row in targets:
        if _get(row, "kind") != kind:
            continue
        pts = _get(row, "arc_points") or ()
        if len(pts) < 2:
            skipped += 1
            continue
        saddle = str(_get(row, "saddle_id", ""))
        branch = _get(row, "branch_index")
        arcs.append(
            Arc(
                arc_id=f"{saddle}[{branch}]",
                source_id=saddle,
                target_id=_get(row, "target_id"),
                points=tuple(
                    (float(p[0]), float(p[1]), float(p[2]))
                    for p in pts[:_MAX_ARC_POINTS]
                ),
                transited_ids=(),
                method="vertex_target",
            )
        )
    return arcs, skipped


#: Arc polylines are subsampled for the crossing test. The test is projective and
#: needs only enough points to locate each great-circle segment, and the vertex
#: targets carry full mesh-following paths of thousands of points.
_MAX_ARC_POINTS = 120


def _is_tiling(loops: LoopReport, cp_ids: Sequence[str] | None) -> bool:
    """True when the connection graph is a proven tiling of the sphere.

    The proof is combinatorial, and it is the reason a geometric crossing cannot
    veto the rings. A graph in which every node has even degree decomposes into
    edge-disjoint circuits, and when those circuits number exactly the CPs of the
    enclosed polarity -- with no open walk, no odd node, and no edge left
    unassigned -- each CP is ringed by exactly one circuit and the circuits tile
    S^2. A tiling IS a planar embedding: it exhibits the faces. So the matrix is
    planar, and a meeting between two drawn polylines cannot contradict that. It
    can only mean the polylines are not the separatrices, which is exactly what
    they are: :func:`basin_vertex._vertex_arc` samples the SHORTEST GEODESIC
    between a saddle and its target, while a separatrix bows along the field.
    Two geodesics crossing at 14 degrees in the middle of a 3-degree arc is the
    artifact the module docstring warns about, drawn at full width.

    The bar is deliberately total. A short count, an open walk, an odd node, an
    unassigned edge, or a CP with no ring each says "this is not a tiling", and
    then the crossing check keeps its veto.

    Args:
        loops: The loop report to judge.
        cp_ids: CP ids of the enclosed polarity; None means the count cannot be
            checked, so nothing is proven.

    Returns:
        True when the graph is proven to tile the sphere.
    """
    if cp_ids is None or not cp_ids:
        return False
    return (
        len(loops.loops) == len(cp_ids)
        and not loops.open_walks
        and loops.n_odd == 0
        and loops.n_unassigned == 0
        and not loops.cp_ids_without_loop
    )


def check_connections(
    targets: Sequence[Any],
    kind: str,
    *,
    cp_ids: Sequence[str] | None = None,
    endpoint_tol_deg: float = DEFAULT_ENDPOINT_TOL_DEG,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
) -> ConnectionReport:
    """Check one kind's connections: crossings first, then loops.

    A crossing among the RESOLVED arcs gates loop discovery, with one exception
    that is a proof rather than a relaxation: when the connections tile the
    sphere -- every CP of the enclosed polarity ringed, nothing left open, odd,
    or unassigned (:func:`_is_tiling`) -- the matrix is planar by construction,
    and every meeting the polyline test found is a property of the geodesic
    approximation, not of the field. The findings are still reported; they just
    stop vetoing the answer.

    Args:
        targets: The WHOLE vertex-target table, both kinds. The crossing check
            uses ``kind``'s rows; the loop check needs the opposite kind's rows to
            name the enclosed CP.
        kind: ``"descent"`` rings maxima; ``"ascent"`` rings minima.
        cp_ids: CP ids of the enclosed polarity, for the count check. Passing
            them is what makes the tiling proof available; omitting them leaves
            the crossing check with its full veto.
        endpoint_tol_deg: Crossing tolerance around a shared vertex.
        min_angle_deg: Below this, a meeting is grazing, not crossing.

    Returns:
        The :class:`ConnectionReport`.

    Raises:
        ValueError: Unknown kind.
    """
    if kind not in KINDS:
        raise ValueError(
            f"unknown connection kind {kind!r}; expected one of {sorted(KINDS)}"
        )
    arcs, _ = vertex_arcs(targets, kind)
    found = find_crossings(arcs, endpoint_tol_deg, min_angle_deg)
    # A crossing between two unresolved stubs is an artifact of drawing an edge
    # the pipeline refused to commit to. A crossing that involves a RESOLVED arc
    # is a claim about the committed matrix, and that is the finding.
    resolved_ids = {a.arc_id for a in arcs if a.resolved}
    among_resolved = [
        c for c in found if c.a_id in resolved_ids or c.b_id in resolved_ids
    ]
    unresolved = len(found) - len(among_resolved)
    # Split the findings by what they PROVE. Only the "crossing" category is a
    # planarity violation; `through_vertex` is an occlusion failure and
    # `grazing` is the module's own named artifact, so neither may trade away
    # the rings. See ConnectionReport.
    real = [c for c in among_resolved if c.is_crossing]
    observations = [c for c in among_resolved if not c.is_crossing]
    loops = find_connection_loops(targets, kind, cp_ids=cp_ids)
    if _is_tiling(loops, cp_ids):
        # Proven planar: nothing is gating, everything is reported.
        return ConnectionReport(
            kind=kind,
            crossings=(),
            observations=tuple(among_resolved),
            n_crossings_unresolved=unresolved,
            loops=loops,
            ungated_loops=loops,
        )
    if real:
        # Gated: the tiling is NOT claimed, so `loops` stays None. The chaining
        # is still carried, because the connections are the operator's table and
        # a crossing says nothing about which saddle feeds which extremum.
        return ConnectionReport(
            kind=kind,
            crossings=tuple(real),
            observations=tuple(observations),
            n_crossings_unresolved=unresolved,
            loops=None,
            ungated_loops=loops,
        )
    return ConnectionReport(
        kind=kind,
        crossings=(),
        observations=tuple(observations),
        n_crossings_unresolved=unresolved,
        loops=loops,
        ungated_loops=loops,
    )


def summarize_connections(
    report: ConnectionReport,
    *,
    n_cps: int | None = None,
) -> dict[str, Any]:
    """Summarise a :class:`ConnectionReport` with the warnings to display.

    Crossing warnings come first and are the only warnings when the matrix is
    crossed, because the loop findings do not exist in that case. A matrix that
    is NOT crossed still reports its :attr:`ConnectionReport.observations` --
    the findings that were seen, judged, and did not stop the search -- so the
    operator is never shown rings and nothing about the one meeting the detector
    disliked.

    Args:
        report: The report to summarise.
        n_cps: CP count of the enclosed polarity, for the loop count check.

    Returns:
        JSON-safe dict with ``kind``, ``enclosed_polarity``, ``blocked``,
        ``n_crossings`` (planarity violations only), ``n_observations``,
        ``crossings`` (every finding, gating and non-gating, each tagged with
        its ``category``), the loop keys when loops ran, and ``warnings``.
    """
    findings = [*report.crossings, *report.observations]
    out: dict[str, Any] = {
        "kind": report.kind,
        "enclosed_polarity": KINDS[report.kind],
        "blocked": report.blocked,
        "n_crossings": len(report.crossings),
        "n_observations": len(report.observations),
        "n_crossings_unresolved": report.n_crossings_unresolved,
        "crossings": [
            {
                "category": c.category,
                "a_id": c.a_id,
                "b_id": c.b_id,
                "a_source": c.a_source,
                "a_target": c.a_target,
                "b_source": c.b_source,
                "b_target": c.b_target,
                "angle_deg": round(c.angle_deg, 3),
            }
            for c in findings
        ],
        "warnings": [],
    }
    warnings: list[str] = []
    if report.crossings:
        summary = summarize_crossings(report.crossings)
        angles = [c.angle_deg for c in report.crossings]
        warnings.append(
            f"{len(report.crossings)} crossing(s) in the {report.kind} connections: "
            f"{summary['n_arcs_involved']} connection(s) involved, angles "
            f"{min(angles):.1f}-{max(angles):.1f} deg. A crossed connection "
            "matrix cannot be tiled into loops, so loop discovery was stopped. "
            "Adjust the topology parameters."
        )
        for c in report.crossings[:20]:
            warnings.append(
                f"{c.category}: {c.a_id} ({c.a_source} -> {c.a_target}) x "
                f"{c.b_id} ({c.b_source} -> {c.b_target}) at {c.angle_deg:.1f} deg"
            )
        if len(report.crossings) > 20:
            warnings.append(f"... and {len(report.crossings) - 20} more crossings")
    elif report.observations:
        # Named, counted, and explicitly NOT a reason for the rings to be
        # missing. The old wording ("loop discovery was stopped") was emitted for
        # these too, which is what sent operators hunting for a topology
        # parameter to fix when the matrix was planar all along.
        summary = summarize_crossings(report.observations)
        angles = [c.angle_deg for c in report.observations]
        kinds = ", ".join(
            f"{n} {cat}"
            for cat, n in (
                ("crossing", summary["n_crossing"]),
                ("grazing", summary["n_grazing"]),
                ("through_vertex", summary["n_through_vertex"]),
            )
            if n
        )
        reason = (
            "the connections tile the sphere, so the matrix is planar and these "
            "meetings belong to the geodesic polylines the arcs are drawn as, "
            "not to the field"
            if summary["n_crossing"]
            else "these are edges running into a critical point they do not "
            "claim, not crossings of two edges"
        )
        warnings.append(
            f"{len(report.observations)} connection meeting(s) in the "
            f"{report.kind} connections were reported and NOT gated ({kinds}, "
            f"angles {min(angles):.1f}-{max(angles):.1f} deg): {reason}. "
            "The rings were chained anyway."
        )
        for c in report.observations[:20]:
            warnings.append(
                f"{c.category}: {c.a_id} ({c.a_source} -> {c.a_target}) x "
                f"{c.b_id} ({c.b_source} -> {c.b_target}) at {c.angle_deg:.1f} deg"
            )
        if len(report.observations) > 20:
            warnings.append(
                f"... and {len(report.observations) - 20} more reported meetings"
            )
    drawable = report.drawable
    out["gated"] = report.blocked
    out["drawn_from_ungated"] = report.blocked and drawable is not None
    if drawable is not None:
        loop_summary = summarize_connection_loops(drawable, n_cps=n_cps)
        # The loop summary carries its own ``warnings`` key, and the two sets now
        # coexist: a report can hold non-gating findings AND loops, which the
        # original never produced (findings meant no loops). Update() would drop
        # the findings, so the lists are concatenated -- crossings and reported
        # meetings first, then the open walks and the extrema with no ring.
        out.update(loop_summary)
        if report.blocked:
            # The chaining is on screen while the crossings gate the CLAIM. Say
            # exactly that, or the operator reads a ring count next to a warning
            # that says the rings do not exist.
            warnings.append(
                f"{len(drawable.loops)} {report.kind} ring(s) are DRAWN from the "
                "connection table, and the tiling is NOT claimed: the crossings "
                "above say this matrix is not the boundary of a field that can "
                "exist. The connections themselves are the operator's target "
                "table, and they are shown; adjust the topology parameters to "
                "make the tiling a claim worth asserting."
            )
        warnings.extend(loop_summary.get("warnings", []))
    out["warnings"] = warnings
    return out
