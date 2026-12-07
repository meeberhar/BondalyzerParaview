"""Tests for :mod:`gba_topology2.src.connection_loops`.

The graphs are built by hand from the vertex-target row shape, so each case is a
specific claim about the tiling theorem: an even graph closes into circuits, an
odd node opens a walk, and the enclosed CP comes from the OTHER kind's targets.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pytest

from gba_topology2.src.connection_loops import (
    ConnectionEdge,
    check_connections,
    connection_edges,
    find_connection_loops,
    summarize_connection_loops,
    summarize_connections,
    vertex_arcs,
)


def _row(
    saddle: str,
    target: str,
    kind: str,
    branch: int = 0,
    status: str = "unique",
    pts: list[list[float]] | None = None,
) -> dict[str, Any]:
    """One vertex-target row, in the ``basin_vertex_list`` shape."""
    return {
        "saddle_id": saddle,
        "target_id": target,
        "kind": kind,
        "branch_index": branch,
        "status": status,
        "polarity": "maximum" if kind == "ascent" else "minimum",
        "arc_points": pts if pts is not None else [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    }


def _ring(
    saddles: list[str],
    minima: list[str],
    kind: str,
    enclosed: str | None = None,
) -> list[dict[str, Any]]:
    """A closed alternating saddle/endpoint ring, plus the enclosing targets.

    Each saddle contributes TWO branches of ``kind``: one to its predecessor on
    the ring and one to its successor. That is the degree-2 condition the tiling
    theorem needs. When ``enclosed`` is given, each saddle also gets an ascent
    (descent) branch pointing at it, which is how the ring's CP is named.
    """
    n = len(saddles)
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(saddles):
        rows.append(_row(s, minima[i % n], kind, 0))
        rows.append(_row(s, minima[(i + 1) % n], kind, 1))
        if enclosed is not None:
            other = "ascent" if kind == "descent" else "descent"
            rows.append(_row(s, enclosed, other, 0))
    return rows


def _tiling() -> list[dict[str, Any]]:
    """Two maxima sharing a valley minimum: a valid tiling of four saddles.

    MAX_A's ring is MIN_1 - SAD_0 - MIN_2 - SAD_1 - MIN_1; MAX_B's is
    MIN_2 - SAD_2 - MIN_3 - SAD_3 - MIN_2. MIN_2 is shared, which is what makes
    the whole-graph cycle decomposition ambiguous and the per-CP grouping exact.
    """
    return [
        _row("SAD_0", "MIN_1", "descent", 0),
        _row("SAD_0", "MIN_2", "descent", 1),
        _row("SAD_1", "MIN_2", "descent", 0),
        _row("SAD_1", "MIN_1", "descent", 1),
        _row("SAD_2", "MIN_2", "descent", 0),
        _row("SAD_2", "MIN_3", "descent", 1),
        _row("SAD_3", "MIN_3", "descent", 0),
        _row("SAD_3", "MIN_2", "descent", 1),
        _row("SAD_0", "MAX_A", "ascent", 0),
        _row("SAD_1", "MAX_A", "ascent", 0),
        _row("SAD_2", "MAX_B", "ascent", 0),
        _row("SAD_3", "MAX_B", "ascent", 0),
    ]


class TestConnectionEdges:
    def test_rows_of_one_kind_only(self) -> None:
        rows = [
            _row("S1", "MIN_1", "descent", 0),
            _row("S1", "MAX_1", "ascent", 0),
            _row("S2", "MIN_1", "descent", 0),
        ]
        assert [e.edge_id for e in connection_edges(rows, "descent")] == [
            "S1[0]",
            "S2[0]",
        ]
        assert [e.edge_id for e in connection_edges(rows, "ascent")] == ["S1[0]"]

    def test_rows_without_a_target_are_dropped(self) -> None:
        rows = [
            _row("S1", "MIN_1", "descent", 0),
            {
                "saddle_id": "S2",
                "target_id": None,
                "kind": "descent",
                "branch_index": 0,
            },
        ]
        assert [e.edge_id for e in connection_edges(rows, "descent")] == ["S1[0]"]

    def test_objects_work_as_well_as_mappings(self) -> None:
        edge = ConnectionEdge(saddle_id="S1", target_id="MIN_1", branch_index=2)
        assert [e.edge_id for e in connection_edges([edge], "descent")] == []

        # A ConnectionEdge carries no ``kind``, so it is filtered out; a row-like
        # object with one is read.
        class Row:
            kind = "descent"
            saddle_id = "S9"
            target_id = "MIN_9"
            branch_index = 1
            arc_points: tuple[()] = ()
            status = "tie_broken"

        out = connection_edges([Row()], "descent")
        assert [e.edge_id for e in out] == ["S9[1]"]
        assert out[0].arc_points == ()

    def test_unknown_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown connection kind"):
            connection_edges([], "sideways")


class TestClosedRings:
    def test_four_cycle_closes_into_one_loop(self) -> None:
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent", enclosed="MAX_A")
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A"])
        assert len(report.loops) == 1
        loop = report.loops[0]
        assert loop.n_edges == 4
        assert set(loop.node_ids) == {"S1", "S2", "MIN_1", "MIN_2"}
        assert loop.enclosed_id == "MAX_A"
        assert report.open_walks == ()
        assert report.n_odd == 0

    def test_ring_is_continuous_and_closes(self) -> None:
        rows = _ring(
            ["S1", "S2", "S3"], ["MIN_1", "MIN_2", "MIN_3"], "descent", enclosed="MAX_A"
        )
        loop = find_connection_loops(rows, "descent").loops[0]
        assert loop.n_edges == 6
        by_edge = {
            f"{r['saddle_id']}[{r['branch_index']}]": (r["saddle_id"], r["target_id"])
            for r in rows
            if r["kind"] == "descent"
        }
        nodes = list(loop.node_ids)
        for i, eid in enumerate(loop.edge_ids):
            u, v = by_edge[eid]
            a, b = nodes[i], nodes[(i + 1) % len(nodes)]
            assert {u, v} == {a, b}, f"edge {eid} does not run {a} -> {b}"

    def test_six_cycle_gives_one_loop(self) -> None:
        rows = _ring(
            [f"S{i}" for i in range(6)],
            [f"MIN_{i}" for i in range(6)],
            "descent",
            enclosed="MAX_A",
        )
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A"])
        assert len(report.loops) == 1
        assert report.loops[0].n_edges == 12
        assert report.loops[0].enclosed_id == "MAX_A"

    def test_two_disjoint_rings_give_two_loops(self) -> None:
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent", enclosed="MAX_A")
        rows += _ring(["S3", "S4"], ["MIN_3", "MIN_4"], "descent", enclosed="MAX_B")
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert len(report.loops) == 2
        assert set(report.enclosed_by_loop.values()) == {"MAX_A", "MAX_B"}
        assert report.cp_ids_without_loop == ()

    def test_parallel_branches_close_as_one_lens_loop(self) -> None:
        # The LENS: one saddle, both branches to the SAME minimum. The saddle
        # feeds MAX_A, so its out-and-back pair is MAX_A's ring: one closed
        # circuit of two edges, not two open spurs.
        rows = [
            _row("S1", "MIN_1", "descent", 0),
            _row("S1", "MIN_1", "descent", 1),
            _row("S1", "MAX_A", "ascent", 0),
        ]
        report = find_connection_loops(rows, "descent")
        assert report.open_walks == ()
        assert len(report.loops) == 1
        assert report.loops[0].n_edges == 2
        assert report.loops[0].enclosed_id == "MAX_A"

    def test_every_edge_is_used_exactly_once(self) -> None:
        rows = _ring(
            ["S1", "S2", "S3"], ["MIN_1", "MIN_2", "MIN_3"], "descent", enclosed="MAX_A"
        )
        rows += _ring(["S4", "S5"], ["MIN_4", "MIN_5"], "descent", enclosed="MAX_B")
        report = find_connection_loops(rows, "descent")
        used = [e for loop in report.loops for e in loop.edge_ids]
        used += [e for w in report.open_walks for e in w.edge_ids]
        assert sorted(used) == sorted(
            e.edge_id for e in connection_edges(rows, "descent")
        )
        assert len(used) == len(set(used))

    def test_two_basins_sharing_a_valley_stay_separate(self) -> None:
        # The case a whole-graph cycle decomposition gets wrong: two basins
        # sharing MIN_2 can be peeled into one figure-eight circuit that belongs
        # to no basin. Grouping by the fed CP makes the answer unique.
        rows = _tiling()
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert len(report.loops) == 2
        rings = {frozenset(l.node_ids) for l in report.loops}
        assert frozenset({"MIN_1", "MIN_2", "SAD_0", "SAD_1"}) in rings
        assert frozenset({"MIN_2", "MIN_3", "SAD_2", "SAD_3"}) in rings


class TestOpenWalks:
    def test_dangling_branch_opens_the_walk(self) -> None:
        # A ring plus one saddle whose single descent branch lands on MIN_1.
        # S9 feeds no basin, so its branch is reported as unassigned.
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent", enclosed="MAX_A")
        rows.append(_row("S9", "MIN_1", "descent", 0))
        report = find_connection_loops(rows, "descent")
        assert len(report.loops) == 1
        assert set(report.loops[0].node_ids) == {"S1", "S2", "MIN_1", "MIN_2"}
        assert report.n_unassigned == 1
        assert len(report.open_walks) == 1
        walk = report.open_walks[0]
        assert {walk.start_id, walk.end_id} == {"S9", "MIN_1"}
        assert walk.enclosed_id is None

    def test_missing_branch_opens_the_ring_it_belongs_to(self) -> None:
        # SAD_3 feeds MAX_B, so its surviving branch is MAX_B's, and MAX_B's
        # ring is the walk that fails to close.
        rows = [
            r
            for r in _tiling()
            if not (r["saddle_id"] == "SAD_3" and r["branch_index"] == 1)
        ]
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert len(report.loops) == 1
        assert set(report.enclosed_by_loop.values()) == {"MAX_A"}
        assert report.cp_ids_without_loop == ("MAX_B",)
        assert len(report.open_walks) == 1
        assert report.open_walks[0].enclosed_id == "MAX_B"
        assert report.n_odd == 2

    def test_single_edge_feeding_no_basin_is_one_open_walk(self) -> None:
        report = find_connection_loops([_row("S1", "MIN_1", "descent", 0)], "descent")
        assert report.loops == ()
        assert len(report.open_walks) == 1
        assert report.open_walks[0].n_edges == 1
        assert report.n_unassigned == 1

    def test_open_walk_edges_are_continuous(self) -> None:
        rows = [
            r
            for r in _tiling()
            if not (r["saddle_id"] == "SAD_3" and r["branch_index"] == 1)
        ]
        report = find_connection_loops(rows, "descent")
        walk = report.open_walks[0]
        assert len(walk.node_ids) == walk.n_edges + 1
        for a, b in zip(walk.node_ids[:-1], walk.node_ids[1:], strict=True):
            assert a != b

    def test_odd_node_count_is_always_even(self) -> None:
        # The handshaking lemma: a graph has an even number of odd-degree nodes,
        # which is why the Eulerian pass can always pair them.
        rows = [
            _row("S1", "MIN_1", "descent", 0),
            _row("S1", "MIN_2", "descent", 1),
            _row("S1", "MAX_A", "ascent", 0),
        ]
        report = find_connection_loops(rows, "descent")
        assert report.n_odd == 2
        assert report.n_odd % 2 == 0


class TestEnclosedCp:
    def test_enclosed_comes_from_the_opposite_kind(self) -> None:
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent", enclosed="MAX_A")
        assert find_connection_loops(rows, "descent").loops[0].enclosed_id == "MAX_A"
        asc = _ring(["S1", "S2"], ["MAX_1", "MAX_2"], "ascent", enclosed="MIN_A")
        assert find_connection_loops(asc, "ascent").loops[0].enclosed_id == "MIN_A"

    def test_one_kind_alone_produces_no_rings(self) -> None:
        # With no ascent targets, no saddle feeds a maximum, so nothing can be
        # assigned to a ring. The branches are reported, not silently dropped.
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent")
        report = find_connection_loops(rows, "descent")
        assert report.loops == ()
        assert report.n_unassigned == 4
        assert report.enclosed_by_loop == {}

    def test_saddle_between_two_maxima_joins_both_rings(self) -> None:
        # A saddle's two ascent branches name the TWO maxima it lies between, so
        # its descent branches are the boundary those maxima share and belong to
        # both rings. S1 feeds MAX_A and MAX_B; S2 feeds MAX_A only.
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent")
        rows.append(_row("S1", "MAX_A", "ascent", 0))
        rows.append(_row("S1", "MAX_B", "ascent", 1))
        rows.append(_row("S2", "MAX_A", "ascent", 0))
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        enclosed = set(report.enclosed_by_loop.values())
        assert "MAX_A" in enclosed
        # MAX_A owns all four descent edges, so its ring closes.
        max_a = next(l for l in report.loops if l.enclosed_id == "MAX_A")
        assert max_a.n_edges == 4
        # MAX_B owns only S1's pair, which cannot close: it opens into a walk.
        assert report.cp_ids_without_loop == ("MAX_B",)
        assert [w.enclosed_id for w in report.open_walks] == ["MAX_B"]

    def test_ascent_loops_ring_minima(self) -> None:
        rows = _ring(["S1", "S2"], ["MAX_1", "MAX_2"], "ascent", enclosed="MIN_A")
        report = find_connection_loops(rows, "ascent", cp_ids=["MIN_A"])
        assert report.enclosed_polarity == "minimum"
        assert report.loops[0].enclosed_id == "MIN_A"


class TestGeometry:
    def test_loop_polyline_is_continuous_and_closed(self) -> None:
        # Each arc runs saddle -> minimum, sharing endpoints with its neighbours
        # on the ring, so the concatenated polyline must close exactly.
        S1, S2, M1, M2 = (
            [0.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
            [3.0, 0.0, 1.0],
            [3.0, 2.0, 1.0],
        )
        rows = [
            _row("S1", "MIN_1", "descent", 0, pts=[S1, M1]),
            _row("S1", "MIN_2", "descent", 1, pts=[S1, M2]),
            _row("S2", "MIN_1", "descent", 0, pts=[S2, M1]),
            _row("S2", "MIN_2", "descent", 1, pts=[S2, M2]),
            _row("S1", "MAX_A", "ascent", 0),
            _row("S2", "MAX_A", "ascent", 0),
        ]
        loop = find_connection_loops(rows, "descent").loops[0]
        assert loop.points
        assert math.dist(loop.points[0], loop.points[-1]) == pytest.approx(
            0.0, abs=1e-12
        )
        for a, b in zip(loop.points[:-1], loop.points[1:], strict=True):
            assert math.dist(a, b) > 0.0

    def test_enclosed_points_are_one_per_node(self) -> None:
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent", enclosed="MAX_A")
        loop = find_connection_loops(rows, "descent").loops[0]
        assert len(loop.enclosed_points) == len(loop.node_ids)

    def test_rows_without_points_yield_empty_geometry(self) -> None:
        rows = [
            _row(s, m, "descent", b, pts=[])
            for s, m, b in [
                ("S1", "MIN_1", 0),
                ("S1", "MIN_2", 1),
                ("S2", "MIN_1", 0),
                ("S2", "MIN_2", 1),
            ]
        ] + [
            _row("S1", "MAX_A", "ascent", 0, pts=[]),
            _row("S2", "MAX_A", "ascent", 0, pts=[]),
        ]
        loop = find_connection_loops(rows, "descent").loops[0]
        assert loop.points == ()
        assert loop.enclosed_points == ()


class TestSummarize:
    def test_clean_graph_has_no_warnings(self) -> None:
        report = find_connection_loops(_tiling(), "descent", cp_ids=["MAX_A", "MAX_B"])
        summary = summarize_connection_loops(report, n_cps=2)
        assert summary["warnings"] == []
        assert summary["count_matches"] is True
        assert summary["n_loops"] == 2
        assert summary["enclosed_polarity"] == "maximum"

    def test_count_mismatch_names_the_cp_without_a_loop(self) -> None:
        report = find_connection_loops(
            _tiling(), "descent", cp_ids=["MAX_A", "MAX_B", "MAX_C"]
        )
        summary = summarize_connection_loops(report, n_cps=3)
        assert summary["count_matches"] is False
        assert summary["cp_ids_without_loop"] == ["MAX_C"]
        assert any(
            "2 connection loop(s) for 3 maximum CPs" in w for w in summary["warnings"]
        )
        assert any("no maximum loop for: MAX_C" in w for w in summary["warnings"])

    def test_open_walk_is_warned_and_named(self) -> None:
        rows = [
            r
            for r in _tiling()
            if not (r["saddle_id"] == "SAD_3" and r["branch_index"] == 1)
        ]
        summary = summarize_connection_loops(find_connection_loops(rows, "descent"))
        assert any(
            "open maximum connection walk of MAX_B" in w for w in summary["warnings"]
        )
        assert summary["n_open_walks"] == 1

    def test_unassigned_connections_are_warned(self) -> None:
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent")
        summary = summarize_connection_loops(find_connection_loops(rows, "descent"))
        assert any("feeds no maximum" in w for w in summary["warnings"])
        assert summary["n_unassigned"] == 4

    def test_no_count_check_when_n_cps_is_none(self) -> None:
        summary = summarize_connection_loops(
            find_connection_loops(_tiling(), "descent")
        )
        assert summary["count_matches"] is None
        assert summary["n_cps"] is None

    def test_empty_graph_is_clean(self) -> None:
        report = find_connection_loops([], "descent", cp_ids=[])
        assert report.loops == ()
        assert report.open_walks == ()
        assert report.n_edges == 0
        summary = summarize_connection_loops(report, n_cps=0)
        assert summary["n_loops"] == 0
        assert summary["count_matches"] is True
        assert summary["warnings"] == []

    def test_summary_is_json_safe(self) -> None:
        import json

        report = find_connection_loops(_tiling(), "descent", cp_ids=["MAX_A", "MAX_B"])
        summary = summarize_connection_loops(report, n_cps=2)
        assert json.loads(json.dumps(summary)) == summary

    def test_unknown_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown connection kind"):
            find_connection_loops([], "sideways")


class TestTilingTheorem:
    """Two maxima sharing a valley: the tiling, and the same tiling broken.

    Built the way a field builds one. MAX_A and MAX_B sit side by side; minima
    MIN_1, MIN_2, MIN_3 lie in the valley with MIN_2 between the two maxima.
    Four saddles ring them, two per maximum, and MIN_2 is shared:

        MAX_A's ring:  MIN_1 - SAD_0 - MIN_2 - SAD_1 - MIN_1
        MAX_B's ring:  MIN_2 - SAD_2 - MIN_3 - SAD_3 - MIN_2

    Every node is even-degree (saddles 2, MIN_2 four, MIN_1/MIN_3 two), so the
    descent graph must close into exactly two circuits, one per maximum. Each
    saddle's ASCENT branch names the maximum it feeds, which is what names the
    ring.
    """

    def test_a_tiling_closes_into_one_loop_per_maximum(self) -> None:
        report = find_connection_loops(_tiling(), "descent", cp_ids=["MAX_A", "MAX_B"])
        assert report.n_odd == 0
        assert report.open_walks == ()
        assert len(report.loops) == 2
        assert set(report.enclosed_by_loop.values()) == {"MAX_A", "MAX_B"}
        assert report.cp_ids_without_loop == ()
        summary = summarize_connection_loops(report, n_cps=2)
        assert summary["count_matches"] is True
        assert summary["warnings"] == []

    def test_the_shared_valley_node_appears_in_both_rings(self) -> None:
        report = find_connection_loops(_tiling(), "descent")
        rings = [set(l.node_ids) for l in report.loops]
        assert all("MIN_2" in r for r in rings)
        assert all("MIN_1" in r or "MIN_3" in r for r in rings)

    def test_removing_one_branch_breaks_the_tiling(self) -> None:
        """One descent branch missing: MAX_B loses its ring, MAX_A keeps its.

        This is the failure mode the operator sees -- a saddle whose branch
        designates nothing. SAD_3's second branch is gone, so SAD_3 and MIN_3
        are odd, MAX_B's ring opens into a walk, and the count check must name
        the maximum that lost its ring.
        """
        rows = [
            r
            for r in _tiling()
            if not (r["saddle_id"] == "SAD_3" and r["branch_index"] == 1)
        ]
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert report.n_odd == 2
        assert len(report.open_walks) == 1
        assert len(report.loops) == 1
        assert set(report.enclosed_by_loop.values()) == {"MAX_A"}
        assert report.cp_ids_without_loop == ("MAX_B",)
        summary = summarize_connection_loops(report, n_cps=2)
        assert summary["count_matches"] is False
        assert any(
            "1 connection loop(s) for 2 maximum CPs" in w for w in summary["warnings"]
        )
        assert any("no maximum loop for: MAX_B" in w for w in summary["warnings"])
        assert any("open maximum connection walk" in w for w in summary["warnings"])

    def test_ascent_tiling_rings_the_minima(self) -> None:
        """The same theorem from the other end: ascent circuits ring minima."""
        rows = [
            _row("SAD_0", "MAX_A", "ascent", 0),
            _row("SAD_0", "MAX_B", "ascent", 1),
            _row("SAD_1", "MAX_B", "ascent", 0),
            _row("SAD_1", "MAX_A", "ascent", 1),
            _row("SAD_0", "MIN_1", "descent", 0),
            _row("SAD_1", "MIN_1", "descent", 0),
        ]
        report = find_connection_loops(rows, "ascent", cp_ids=["MIN_1"])
        assert report.enclosed_polarity == "minimum"
        assert len(report.loops) == 1
        assert report.loops[0].enclosed_id == "MIN_1"
        assert summarize_connection_loops(report, n_cps=1)["count_matches"] is True


def _arc_row(
    saddle: str,
    target: str,
    kind: str,
    branch: int,
    pts: Sequence[Sequence[float]],
) -> dict[str, Any]:
    row = _row(saddle, target, kind, branch)
    row["arc_points"] = [list(p) for p in pts]
    return row


class TestVertexArcs:
    def test_only_the_requested_kind_is_built(self) -> None:
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent", enclosed="MAX_A")
        arcs, skipped = vertex_arcs(rows, "descent")
        assert len(arcs) == 4
        assert skipped == 0
        assert all(a.method == "vertex_target" for a in arcs)
        assert {a.arc_id for a in arcs} == {"S1[0]", "S1[1]", "S2[0]", "S2[1]"}

    def test_rows_without_points_are_counted_not_dropped_silently(self) -> None:
        rows = [_row("S1", "MIN_1", "descent", 0, pts=[])]
        arcs, skipped = vertex_arcs(rows, "descent")
        assert arcs == []
        assert skipped == 1

    def test_one_point_arc_is_skipped(self) -> None:
        rows = [_arc_row("S1", "MIN_1", "descent", 0, [[1.0, 0.0, 0.0]])]
        arcs, skipped = vertex_arcs(rows, "descent")
        assert arcs == []
        assert skipped == 1

    def test_long_arcs_are_subsampled(self) -> None:
        pts = [[math.cos(i / 400), math.sin(i / 400), 0.0] for i in range(400)]
        arcs, _ = vertex_arcs([_arc_row("S1", "MIN_1", "descent", 0, pts)], "descent")
        assert len(arcs[0].points) < len(pts)
        assert arcs[0].points[0] == pytest.approx(tuple(pts[0]))


class TestCheckConnections:
    def test_clean_graph_runs_the_loops(self) -> None:
        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert not report.blocked
        assert report.crossings == ()
        assert report.loops is not None
        assert len(report.loops.loops) == 2

    def test_crossing_stops_loop_discovery(self) -> None:
        # Two descent arcs on distinct great circles that cross at (0, 1, 0),
        # interior to both and shared by no vertex. The matrix is not planar, so
        # no ring can be trusted and loops must not be reported.
        r3 = 1.0 / math.sqrt(3.0)
        rows = [
            _arc_row(
                "S1",
                "MIN_1",
                "descent",
                0,
                [[1, 0, 0], [0.7071, 0.7071, 0], [0, 1, 0], [-0.7071, 0.7071, 0]],
            ),
            _arc_row(
                "S2", "MIN_2", "descent", 0, [[r3, r3, r3], [0, 1, 0], [-r3, r3, -r3]]
            ),
        ]
        report = check_connections(rows, "descent")
        assert report.blocked
        assert report.loops is None
        # The detector reports per SEGMENT pair, and both arcs pass through the
        # antipodal point, so the same meeting is reported more than once.
        assert report.crossings
        assert {c.a_id for c in report.crossings} == {"S1[0]"}
        summary = summarize_connections(report)
        assert summary["blocked"] is True
        assert any("loop discovery was stopped" in w for w in summary["warnings"])

    def test_crossing_between_unresolved_arcs_does_not_block(self) -> None:
        # An unresolved branch (target_id None) is a stub the pipeline refused to
        # commit to. Its crossings are drawing artifacts, not matrix findings.
        r3 = 1.0 / math.sqrt(3.0)
        rows = [
            _arc_row(
                "S1",
                "MIN_1",
                "descent",
                0,
                [[1, 0, 0], [0.7071, 0.7071, 0], [0, 1, 0], [-0.7071, 0.7071, 0]],
            ),
            _arc_row(
                "S2", "MIN_2", "descent", 0, [[r3, r3, r3], [0, 1, 0], [-r3, r3, -r3]]
            ),
        ]
        for r in rows:
            r["target_id"] = None
        report = check_connections(rows, "descent")
        assert not report.blocked
        assert report.crossings == ()
        assert report.n_crossings_unresolved > 0
        assert report.loops is not None

    def test_shared_vertex_is_not_a_crossing(self) -> None:
        # The tiling's arcs meet at their shared endpoints, which is incidence.
        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert report.crossings == ()
        assert report.loops is not None
        assert len(report.loops.loops) == 2

    def test_summary_carries_loop_keys_when_not_blocked(self) -> None:
        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        summary = summarize_connections(
            check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B", "MAX_C"]),
            n_cps=3,
        )
        assert summary["n_loops"] == 2
        assert summary["count_matches"] is False
        assert summary["cp_ids_without_loop"] == ["MAX_C"]

    def test_summary_is_json_safe(self) -> None:
        import json

        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        summary = summarize_connections(check_connections(rows, "descent"))
        assert json.loads(json.dumps(summary)) == summary

    def test_unknown_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown connection kind"):
            check_connections([], "sideways")

    def test_blocked_property_is_false_for_a_clean_empty_graph(self) -> None:
        report = check_connections([], "descent")
        assert not report.blocked
        assert report.loops is not None
        assert report.loops.loops == ()
