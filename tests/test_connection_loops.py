"""Tests for :mod:`gba_topology2.src.connection_loops`.

The graphs are built by hand from the vertex-target row shape, so each case is a
specific claim about the tiling theorem: an even graph closes into circuits, an
odd node opens a walk, and the enclosed CP comes from the OTHER kind's targets.
"""

from __future__ import annotations

import itertools
import json
import math
import pathlib
from collections.abc import Sequence
from typing import Any

import pytest

from gba_topology2.src.connection_loops import (
    ConnectionEdge,
    ConnectionLoops,
    LoopReport,
    OpenWalk,
    check_connections,
    complete_loops,
    connection_coverage,
    connection_edges,
    feeds_of,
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
    azimuth_deg: float | None = None,
) -> dict[str, Any]:
    """One vertex-target row, in the ``basin_vertex_list`` shape.

    ``azimuth_deg`` is left OUT of the row when not given, which is the shape a
    snapshot saved before the field existed has: the loop finder must fall back
    to the k = 2 rule rather than read a missing azimuth as zero.
    """
    row: dict[str, Any] = {
        "saddle_id": saddle,
        "target_id": target,
        "kind": kind,
        "branch_index": branch,
        "status": status,
        "polarity": "maximum" if kind == "ascent" else "minimum",
        "arc_points": pts if pts is not None else [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    }
    if azimuth_deg is not None:
        row["port_azimuth_deg"] = azimuth_deg
    return row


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


def _sph(az_deg: float, el_deg: float) -> list[float]:
    """Unit vector at azimuth/elevation, for building arc polylines by hand."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    x = math.cos(el) * math.cos(az)
    y = math.cos(el) * math.sin(az)
    z = math.sin(el)
    n = math.sqrt(x * x + y * y + z * z)
    return [x / n, y / n, z / n]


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


# --- the cyclic order of a high-order saddle ----------------------------------


def _cross(
    saddle: str,
    maxima: Sequence[str],
    minima: Sequence[str],
    azimuths: Sequence[tuple[str, float]],
) -> list[dict[str, Any]]:
    """One k = 4 saddle: four ascent and four descent branches, in cyclic order.

    ``azimuths`` are the launch ports' bearings at the saddle centre, so the
    rows carry the geometry the loop finder needs. An index -3 saddle is a
    cross: its ports alternate ascent, descent, ascent, descent round the
    centre, and the maximum between two descent separatrices owns the ring they
    bound.
    """
    rows: list[dict[str, Any]] = []
    for i, (kind, az) in enumerate(azimuths):
        branch = sum(1 for k, _ in azimuths[:i] if k == kind)
        target = maxima[branch] if kind == "ascent" else minima[branch]
        rows.append(_row(saddle, target, kind, branch, azimuth_deg=az))
    return rows


_CROSS_AZIMUTHS = (
    ("ascent", 0.0),
    ("descent", 62.0),
    ("ascent", 90.0),
    ("descent", 118.0),
    ("ascent", 180.0),
    ("descent", 244.0),
    ("ascent", 270.0),
    ("descent", 296.0),
)


def _owners_by_edge(report: LoopReport) -> dict[str, set[str]]:
    """``edge id -> the CPs whose group the edge was placed in``.

    Rings and open walks both come out of the per-CP grouping, so membership has
    to be read from both: a lone saddle cannot close a ring, but the CPs that
    claim its separatrices are the finding under test.
    """
    out: dict[str, set[str]] = {}
    groups: list[tuple[tuple[str, ...], str | None]] = []
    groups.extend((loop.edge_ids, loop.enclosed_id) for loop in report.loops)
    groups.extend((walk.edge_ids, walk.enclosed_id) for walk in report.open_walks)
    for edge_ids, enclosed_id in groups:
        if enclosed_id is None:
            continue
        for eid in edge_ids:
            out.setdefault(eid, set()).add(enclosed_id)
    return out


class TestCyclicGrouping:
    def test_each_descent_branch_belongs_to_the_two_maxima_it_bounds(self) -> None:
        """The cyclic rule: a branch's owners are its neighbours on the circle.

        An index -3 saddle is a cross, and its ports alternate ascent, descent,
        ascent, descent round the centre. The descent separatrix at 62 deg lies
        between the ascent branches at 0 deg and 90 deg, so it is part of
        MAX_0's boundary and of MAX_1's and of nobody else's. Grouping every
        branch under every CP the saddle feeds -- the k = 2 rule applied to a
        k = 4 saddle -- puts all four descent separatrices in all four maxima's
        groups, which is the over-assignment that leaves the operator with
        2-edge lens loops and a graph that does not tile.
        """
        rows = _cross(
            "S1",
            ["MAX_0", "MAX_1", "MAX_2", "MAX_3"],
            ["MIN_0", "MIN_1", "MIN_2", "MIN_3"],
            _CROSS_AZIMUTHS,
        )
        report = find_connection_loops(
            rows, "descent", cp_ids=["MAX_0", "MAX_1", "MAX_2", "MAX_3"]
        )
        owners = _owners_by_edge(report)

        assert owners == {
            "S1[0]": {"MAX_0", "MAX_1"},
            "S1[1]": {"MAX_1", "MAX_2"},
            "S1[2]": {"MAX_2", "MAX_3"},
            "S1[3]": {"MAX_3", "MAX_0"},
        }
        # A lone saddle has no ring to close, so every group is the 2-edge path
        # between the two minima its bounding separatrices land on.
        assert report.loops == ()
        assert {w.enclosed_id for w in report.open_walks} == {
            "MAX_0",
            "MAX_1",
            "MAX_2",
            "MAX_3",
        }
        assert all(w.n_edges == 2 for w in report.open_walks)

    def test_the_ascent_graph_uses_the_same_cyclic_rule(self) -> None:
        """The same cross read from the other end: each ascent branch is bounded
        by the two descent branches beside it, so it feeds two minima."""
        rows = _cross(
            "S1",
            ["MAX_0", "MAX_1", "MAX_2", "MAX_3"],
            ["MIN_0", "MIN_1", "MIN_2", "MIN_3"],
            _CROSS_AZIMUTHS,
        )
        report = find_connection_loops(
            rows, "ascent", cp_ids=["MIN_0", "MIN_1", "MIN_2", "MIN_3"]
        )
        owners = _owners_by_edge(report)

        # Ascent branch 0 (az 0) sits between descent 3 (296) and descent 0 (62),
        # which land on MIN_3 and MIN_0.
        assert owners == {
            "S1[0]": {"MIN_3", "MIN_0"},
            "S1[1]": {"MIN_0", "MIN_1"},
            "S1[2]": {"MIN_1", "MIN_2"},
            "S1[3]": {"MIN_2", "MIN_3"},
        }

    def test_a_cross_saddle_tiles_a_ring_of_four_saddles(self) -> None:
        """Four cross saddles sharing minima: the tiling theorem still holds.

        The count check is the theorem -- one ring per maximum -- and it is the
        check the operator sees. Every saddle feeds every maximum here, so the
        k = 2 grouping gives each maximum the same sixteen-edge graph, which
        peels into rings that belong to no basin.
        """
        rows: list[dict[str, Any]] = []
        maxima = ["MAX_0", "MAX_1", "MAX_2", "MAX_3"]
        for i in range(4):
            rows += _cross(
                f"S{i}",
                maxima,
                [
                    f"MIN_{i}",
                    f"MIN_{(i + 1) % 4}",
                    f"MIN_{(i + 2) % 4}",
                    f"MIN_{(i + 3) % 4}",
                ],
                _CROSS_AZIMUTHS,
            )
        report = find_connection_loops(rows, "descent", cp_ids=maxima)

        assert len(report.loops) == len(maxima)
        assert set(report.enclosed_by_loop.values()) == set(maxima)
        assert report.cp_ids_without_loop == ()
        assert report.open_walks == ()
        assert report.n_odd == 0
        # Each maximum's ring is the eight separatrices that bound it: two
        # descent branches from each of the four saddles.
        assert all(l.n_edges == 8 for l in report.loops)
        assert all(
            len({e.split("[")[0] for e in l.edge_ids}) == 4 for l in report.loops
        )

    def test_a_branch_with_no_target_is_stepped_over(self) -> None:
        """An untargeted branch bounds no ring, so the walk passes through it.

        Dropping a branch from the circle (rather than stepping over it) would
        leave its neighbours with a single owner and open the ring.
        """
        rows = _cross(
            "S1",
            ["MAX_0", "MAX_1", "MAX_2", "MAX_3"],
            ["MIN_0", "MIN_1", "MIN_2", "MIN_3"],
            _CROSS_AZIMUTHS,
        )
        for r in rows:
            if r["kind"] == "ascent" and r["branch_index"] == 1:
                r["target_id"] = None
                r["status"] = "no_target"
        report = find_connection_loops(rows, "descent")
        owners = _owners_by_edge(report)

        # Descent branch 0 (az 62) loses the ascent branch at 90 deg and takes
        # MAX_2, the next targeted ascent branch going round. Descent branch 1
        # (az 118) has that same dead branch as its BACKWARD neighbour, so it
        # steps over it backwards to MAX_0 and keeps MAX_2 forwards.
        assert owners["S1[0]"] == {"MAX_0", "MAX_2"}
        assert owners["S1[1]"] == {"MAX_0", "MAX_2"}
        # The dead branch's own edge is gone, and no group is left with a
        # single edge: every surviving branch still has two owners.
        assert "S1[1]" in owners and len(owners) == 4

    def test_rows_without_azimuths_keep_the_two_branch_rule(self) -> None:
        """A snapshot predating the port azimuth degrades, it does not invent one.

        Every existing fixture is of this shape, which is why the k = 2 answer
        is the fallback: with no geometry to order the branches, a saddle's
        branches go under every CP it feeds.
        """
        rows = _ring(["S1", "S2"], ["MIN_1", "MIN_2"], "descent", enclosed="MAX_A")
        assert all("port_azimuth_deg" not in r for r in rows)
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A"])

        assert len(report.loops) == 1
        assert report.loops[0].n_edges == 4


class TestVirtualBridgeNodes:
    """The bridge between two odd nodes carries no edge, so it has no index.

    Hierholzer's circuit walks real and virtual edges together, and the virtual
    ones are numbered negatively. Indexing the real edge list with a negative
    number is Python's wrap-around: it reads the LAST edge and reports a step
    that never happened.
    """

    def test_a_bridge_never_fabricates_a_self_loop(self) -> None:
        """One saddle, two minima, both minima odd: the answer is one open walk.

        The bridge joins the two minima, so the trail is
        ``MIN_1 - S1 - MIN_2``. Reading the bridge as ``edges[-1]`` invents a
        step from ``S1`` back to ``S1``, which peels into a one-edge "ring" of a
        single saddle plus a truncated one-edge walk -- a ring that names a
        maximum and contains no minimum at all.
        """
        rows = [
            _row("S1", "MIN_1", "descent", 0),
            _row("S1", "MIN_2", "descent", 1),
            _row("S1", "MAX_A", "ascent", 0),
        ]
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A"])

        assert report.loops == ()
        assert len(report.open_walks) == 1
        walk = report.open_walks[0]
        assert walk.node_ids == ("MIN_1", "S1", "MIN_2")
        assert walk.n_edges == 2
        assert report.n_odd == 2

    def test_a_bridge_inside_a_bigger_group_keeps_the_ring(self) -> None:
        """The bridge is a cut, not a ring: a real ring in the group survives.

        MAX_A's group is a closed four-edge ring on MIN_1/MIN_2 through S1/S2,
        plus a dangling saddle S3 whose two minima are odd. The bridge pairs
        those two, so the group yields the ring AND one open walk -- and the
        ring's node list repeats nothing.
        """
        rows = [
            _row("S1", "MIN_1", "descent", 0),
            _row("S1", "MIN_2", "descent", 1),
            _row("S2", "MIN_2", "descent", 0),
            _row("S2", "MIN_1", "descent", 1),
            _row("S3", "MIN_3", "descent", 0),
            _row("S3", "MIN_4", "descent", 1),
            *[_row(s, "MAX_A", "ascent", 0) for s in ("S1", "S2", "S3")],
        ]
        report = find_connection_loops(rows, "descent", cp_ids=["MAX_A"])

        assert len(report.loops) == 1
        loop = report.loops[0]
        assert loop.n_edges == 4
        assert set(loop.node_ids) == {"S1", "S2", "MIN_1", "MIN_2"}
        assert len(set(loop.node_ids)) == len(loop.node_ids)
        assert len(report.open_walks) == 1
        assert report.open_walks[0].node_ids == ("MIN_3", "S3", "MIN_4")


# --------------------------------------------------------------------------
# What a crossing may veto.
#
# The crossing check gates loop discovery, and for a release it gated on
# EVERYTHING the detector returned. On arwen.plt atom 8 that switched off every
# ring on the screen: the descent matrix carries one 86-degree through_vertex
# meeting, the ascent matrix one 14-degree geodesic crossing, and in both cases
# the four rings chained are exactly the four extrema of a field whose Euler
# characteristic is 2. The tests below pin the two rules that lifted the gate --
# only the "crossing" category gates, and a proven tiling overrides even that.
# --------------------------------------------------------------------------

_R3 = 1.0 / math.sqrt(3.0)
# Two arcs on distinct great circles that cross at (0, 1, 0), interior to both.
_CROSS_A: list[list[float]] = [
    [1, 0, 0],
    [0.7071, 0.7071, 0],
    [0, 1, 0],
    [-0.7071, 0.7071, 0],
]
_CROSS_B: list[list[float]] = [[_R3, _R3, _R3], [0, 1, 0], [-_R3, _R3, -_R3]]


def _tiling_with_crossing() -> list[dict[str, Any]]:
    """The two-maximum tiling, with two of its arcs drawn crossing.

    The graph is untouched -- every node even, both maxima ringed -- so the
    tiling is proven. Only the polylines cross, which is the state a real
    dataset lands in when the geodesic approximation bows off the separatrix.
    """
    rows = _tiling()
    for r in rows:
        r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    rows[0]["arc_points"] = [list(p) for p in _CROSS_A]
    rows[2]["arc_points"] = [list(p) for p in _CROSS_B]
    return rows


class TestCrossingsGateOnlyWhatTheyProve:
    def test_tiling_overrides_a_crossing_category_meeting(self) -> None:
        """A proven tiling is a planar embedding, so a crossing cannot veto it.

        The graph tiles the sphere -- both maxima ringed, no open walk, no odd
        node, no unassigned edge -- and two of the drawn polylines cross. The
        tiling exhibits the faces, so the matrix is planar and the meeting is a
        property of the geodesic drawing. The rings are the answer; the meeting
        is reported, not obeyed.
        """
        rows = _tiling_with_crossing()
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert not report.blocked
        assert report.loops is not None
        assert len(report.loops.loops) == 2
        # The meeting is not hidden: it is a finding, just not a gating one.
        assert report.crossings == ()
        assert report.observations
        assert any(c.is_crossing for c in report.observations)

    def test_crossing_still_gates_when_the_tiling_is_incomplete(self) -> None:
        """No tiling, no proof: the crossing keeps its veto.

        The same two crossing arcs, with cp_ids omitted, so the count cannot be
        checked and nothing is proven about planarity.
        """
        rows = _tiling_with_crossing()
        report = check_connections(rows, "descent")
        assert report.blocked
        assert report.loops is None
        assert report.crossings
        assert all(c.is_crossing for c in report.crossings)

    def test_crossing_still_gates_when_a_cp_has_no_ring(self) -> None:
        """A short count is not a tiling, so the proof does not apply."""
        rows = _tiling_with_crossing()
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B", "MAX_C"])
        assert report.blocked
        assert report.loops is None

    def test_empty_cp_ids_never_counts_as_a_tiling(self) -> None:
        """Zero CPs and zero rings is a vacuous match, not a proof."""
        rows = _tiling_with_crossing()
        report = check_connections(rows, "descent", cp_ids=[])
        assert report.blocked
        assert report.loops is None

    def test_through_vertex_never_gates(self) -> None:
        """An occlusion failure is a finding, not a planarity violation.

        ``arc_crossings`` says so in its own docstring: a through_vertex meeting
        is "not a crossing of two edges, it is an occlusion failure -- a real
        finding, and a different finding". This is the arwen descent case: one
        such meeting, no tiling claimed, and the rings must still be chained.
        """
        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        # The az=90 meridian meets the equator at az=90; starting it 1 deg up
        # that meridian puts the meeting 1 deg from its own endpoint, which is
        # the through_vertex geometry.
        rows[0]["arc_points"] = [_sph(20, 0), _sph(160, 0)]
        rows[2]["arc_points"] = [_sph(90, 1.0), _sph(90, -30)]
        report = check_connections(rows, "descent", endpoint_tol_deg=1.0)
        assert report.observations
        assert all(not c.is_crossing for c in report.observations)
        assert not report.blocked
        assert report.crossings == ()
        assert report.loops is not None


class TestSummarizeConnectionsWithFindings:
    def test_non_gating_findings_are_named_and_explained(self) -> None:
        """The summary must not say "loop discovery was stopped" about a ring it drew."""
        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        rows[0]["arc_points"] = [_sph(20, 0), _sph(160, 0)]
        rows[2]["arc_points"] = [_sph(90, 1.0), _sph(90, -30)]
        report = check_connections(
            rows, "descent", cp_ids=["MAX_A", "MAX_B"], endpoint_tol_deg=1.0
        )
        summary = summarize_connections(report, n_cps=2)
        assert summary["blocked"] is False
        assert summary["n_crossings"] == 0
        assert summary["n_observations"] == len(report.observations)
        assert summary["n_loops"] == 2
        text = " ".join(summary["warnings"])
        assert "loop discovery was stopped" not in text
        assert "NOT gated" in text

    def test_findings_and_loop_warnings_are_both_kept(self) -> None:
        """The loop summary carries its own warnings key; neither set is dropped."""
        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        rows[0]["arc_points"] = [_sph(20, 0), _sph(160, 0)]
        rows[2]["arc_points"] = [_sph(90, 1.0), _sph(90, -30)]
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B", "MAX_C"])
        summary = summarize_connections(report, n_cps=3)
        text = " ".join(summary["warnings"])
        # The finding (non-gating: MAX_C has no ring, so no tiling is claimed,
        # and a through_vertex never gates) and the short count are both present.
        assert "NOT gated" in text
        assert "connection loop(s) for 3 maximum CPs" in text

    def test_crossings_key_lists_every_finding_with_its_category(self) -> None:
        rows = _tiling_with_crossing()
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        summary = summarize_connections(report, n_cps=2)
        assert len(summary["crossings"]) == len(report.observations)
        # Every finding carries its category, gating or not, so the drawer can
        # tell an occlusion artifact from a planarity violation.
        assert "crossing" in {c["category"] for c in summary["crossings"]}
        assert all(
            c["category"] in ("crossing", "grazing", "through_vertex")
            for c in summary["crossings"]
        )


#: The vertex-target table from the arwen atom 8 snapshot, loaded once.
_ARWEN_SNAPSHOT: dict[str, Any] | None = None


def _arwen_snapshot() -> dict[str, Any]:
    """The committed arwen atom 8 basin-vertex-target snapshot."""
    global _ARWEN_SNAPSHOT
    if _ARWEN_SNAPSHOT is None:
        path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "tests"
            / "fixtures"
            / "params"
            / "arwen_atom8_basin_vertex_targets.json"
        )
        _ARWEN_SNAPSHOT = json.loads(path.read_text())
    return _ARWEN_SNAPSHOT


class TestArwenAtom8Regression:
    """The reported defect, on the data that produced it.

    ``arwen.plt`` atom 8 (C8) is the snapshot the operator saved when the Step 3
    connection-loop switches "did not produce an image". Both matrices tiled
    perfectly -- four rings for four extrema, no open walk, no odd node, no
    unassigned edge -- and both drew nothing, because a polyline meeting vetoed
    loop discovery. The fixture is the vertex-target table from that snapshot.
    """

    @pytest.mark.parametrize(
        "kind,id_key",
        [("descent", "maximum_basin_ids"), ("ascent", "minimum_basin_ids")],
    )
    def test_rings_number_the_extrema_they_ring(self, kind: str, id_key: str) -> None:
        snapshot = _arwen_snapshot()
        cp_ids = list(snapshot[id_key])
        report = check_connections(snapshot["basin_vertex_list"], kind, cp_ids=cp_ids)
        assert not report.blocked
        assert report.loops is not None
        assert len(report.loops.loops) == len(cp_ids) == 4
        assert {loop.enclosed_id for loop in report.loops.loops} == set(cp_ids)

    @pytest.mark.parametrize(
        "kind,id_key",
        [("descent", "maximum_basin_ids"), ("ascent", "minimum_basin_ids")],
    )
    def test_the_meetings_are_still_reported(self, kind: str, id_key: str) -> None:
        """Nothing was hidden to make the rings appear."""
        snapshot = _arwen_snapshot()
        cp_ids = list(snapshot[id_key])
        report = check_connections(snapshot["basin_vertex_list"], kind, cp_ids=cp_ids)
        summary = summarize_connections(report, n_cps=len(cp_ids))
        assert summary["n_observations"] > 0
        assert summary["n_loops"] == 4
        assert "loop discovery was stopped" not in " ".join(summary["warnings"])


# --------------------------------------------------------------------------
# Completing the rings that failed to close, and drawing the connections the
# rings left out. The operator's report on arwen.plt atom 4: "all maximum
# connection loops is not showing anything" (one crossing gated the whole
# matrix) and a connection that "is missing" from the maximum boundary loops
# (its CP owns no closed ring -- its connections chain into an open walk).
# --------------------------------------------------------------------------


def _unit(az_deg: float, el_deg: float = 0.0) -> list[float]:
    """A node position on the unit sphere, for hand-built arcs."""
    return _sph(az_deg, el_deg)


def _great_arc(a: Sequence[float], b: Sequence[float], n: int = 5) -> list[list[float]]:
    """The shortest arc from ``a`` to ``b`` on the unit sphere."""
    ax, ay, az = a
    bx, by, bz = b
    dot = max(-1.0, min(1.0, ax * bx + ay * by + az * bz))
    omega = math.acos(dot)
    if omega < 1e-9:
        return [list(a), list(b)]
    so = math.sin(omega)
    out: list[list[float]] = []
    for i in range(n):
        t = i / (n - 1)
        s0 = math.sin((1 - t) * omega) / so
        s1 = math.sin(t * omega) / so
        out.append([s0 * ax + s1 * bx, s0 * ay + s1 * by, s0 * az + s1 * bz])
    return out


# Node positions, spread round the equator so no two are antipodal.
_NODE_AZ: dict[str, float] = {
    "A": 0.0,
    "B": 60.0,
    "C": 120.0,
    "D": 180.0,
    "E": 240.0,
    "S1": 30.0,
    "S2": 90.0,
    "S9": 150.0,
    "MAX": 300.0,
}


def _geo_row(saddle: str, target: str, kind: str, branch: int = 0) -> dict[str, Any]:
    """A vertex-target row whose arc is a real great-circle polyline.

    The completion code reads ``arc_points`` for both the closing geometry and
    the node positions, so the completion tests need coordinates on a sphere
    rather than the two-point placeholder the chaining tests use.
    """
    pts = _great_arc(_unit(_NODE_AZ[saddle]), _unit(_NODE_AZ[target]))
    return _arc_row(saddle, target, kind, branch, pts)


def _edges_of(*specs: tuple[str, str, int]) -> list[ConnectionEdge]:
    """Real :class:`ConnectionEdge` objects with spherical arcs."""
    return [
        connection_edges([_geo_row(s, t, "descent", b)], "descent")[0]
        for s, t, b in specs
    ]


def _walk(nodes: Sequence[str], edge_ids: Sequence[str], enclosed: str) -> OpenWalk:
    return OpenWalk(
        node_ids=tuple(nodes),
        edge_ids=tuple(edge_ids),
        start_id=nodes[0],
        end_id=nodes[-1],
        enclosed_id=enclosed,
    )


class TestCompleteLoops:
    """The rule that closes a ring that failed to close.

    A completion asserts a basin, so these are the rule's edges: it fires only
    for a CP of the enclosed polarity that owns no ring and exactly one open
    walk, it prefers a real closure through a saddle over an invented chord, and
    a chord is never allowed to pass for traced data.
    """

    _WALK_NODES = ("A", "S1", "B", "S2", "C")
    _WALK_EDGES = ("S1[0]", "S1[1]", "S2[0]", "S2[1]")

    def _walk(self) -> OpenWalk:
        return _walk(self._WALK_NODES, self._WALK_EDGES, "MAX")

    def _edges(self) -> list[ConnectionEdge]:
        return _edges_of(("S1", "A", 0), ("S1", "B", 1), ("S2", "B", 0), ("S2", "C", 1))

    def test_walk_of_a_ringless_cp_is_completed_with_a_chord(self) -> None:
        """One walk, no ring, no closing saddle -> a synthetic chord."""
        comps = complete_loops(
            edges=self._edges(),
            loops=(),
            walks=(self._walk(),),
            owners={"S1": ("MAX",), "S2": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert len(comps) == 1
        comp = comps[0]
        assert comp.enclosed_id == "MAX"
        assert comp.synthetic is True
        assert comp.closer_ids == ()
        assert comp.n_closing_edges == 1
        assert comp.edge_ids == (*self._WALK_EDGES, "chord:C->A")
        assert comp.walk_edges == self._WALK_EDGES
        assert len(comp.points) > len(self._WALK_EDGES)

    def test_a_cp_that_already_has_a_ring_is_not_completed(self) -> None:
        """The rule is for CPs with NO ring; a ringed CP keeps its open walk."""
        ring = ConnectionLoops(
            node_ids=("D", "E"), edge_ids=("S3[0]", "S3[1]"), enclosed_id="MAX"
        )
        comps = complete_loops(
            edges=self._edges(),
            loops=(ring,),
            walks=(self._walk(),),
            owners={"S1": ("MAX",), "S2": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert comps == ()

    def test_two_walks_for_one_cp_are_not_completed(self) -> None:
        """Two walks do not identify ONE boundary, so nothing is asserted."""
        comps = complete_loops(
            edges=self._edges(),
            loops=(),
            walks=(
                _walk(("A", "S1", "B"), ("S1[0]", "S1[1]"), "MAX"),
                _walk(("B", "S2", "C"), ("S2[0]", "S2[1]"), "MAX"),
            ),
            owners={"S1": ("MAX",), "S2": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert comps == ()

    def test_a_one_edge_walk_is_not_completed(self) -> None:
        """A single connection is a dangling branch, not a boundary."""
        comps = complete_loops(
            edges=self._edges(),
            loops=(),
            walks=(_walk(("S1", "A"), ("S1[0]",), "MAX"),),
            owners={"S1": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert comps == ()

    def test_a_walk_between_two_saddles_is_not_completed(self) -> None:
        """Two nodes, one edge: nothing ran round, so nothing is asserted."""
        comps = complete_loops(
            edges=self._edges(),
            loops=(),
            walks=(_walk(("S1", "S2"), ("S1[0]",), "MAX"),),
            owners={"S1": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert comps == ()

    def test_a_walk_ending_at_a_saddle_is_not_completed(self) -> None:
        """A walk that trails off into a saddle is a hole in the table.

        The endpoint is a saddle whose branch designates nothing, so a chord from
        it would invent a separatrix at exactly the point the analysis is
        incomplete. This is the ``SAD_3`` case: three of four branches present,
        the ring opens at the missing one, and the finding is the missing branch
        -- not a basin boundary.
        """
        edges = _edges_of(("S1", "A", 0), ("S1", "B", 1), ("S2", "B", 0))
        comps = complete_loops(
            edges=edges,
            loops=(),
            walks=(_walk(("A", "S1", "B", "S2"), ("S1[0]", "S1[1]", "S2[0]"), "MAX"),),
            owners={"S1": ("MAX",), "S2": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert comps == ()

    def test_a_real_closing_saddle_is_preferred_over_a_chord(self) -> None:
        """When the field supplies the last connection, use it: two real edges."""
        edges = self._edges() + _edges_of(("S9", "A", 0), ("S9", "C", 1))
        comps = complete_loops(
            edges=edges,
            loops=(),
            walks=(self._walk(),),
            owners={"S1": ("MAX",), "S2": ("MAX",), "S9": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert len(comps) == 1
        comp = comps[0]
        assert comp.synthetic is False
        assert comp.closer_ids == ("S9",)
        assert comp.n_closing_edges == 2
        assert comp.edge_ids[-2:] == ("S9[1]", "S9[0]")
        assert comp.node_ids[-1] == "S9"

    def test_a_saddle_touching_one_endpoint_only_does_not_close(self) -> None:
        """Both endpoints, or it is not a closure."""
        edges = self._edges() + _edges_of(("S9", "A", 0))
        comps = complete_loops(
            edges=edges,
            loops=(),
            walks=(self._walk(),),
            owners={"S1": ("MAX",), "S2": ("MAX",), "S9": ("MAX",)},
            cp_ids=["MAX"],
        )
        assert comps[0].synthetic is True

    def test_a_saddle_that_feeds_another_cp_does_not_close(self) -> None:
        """The closing saddle must feed the CP whose ring is completed."""
        edges = self._edges() + _edges_of(("S9", "A", 0), ("S9", "C", 1))
        comps = complete_loops(
            edges=edges,
            loops=(),
            walks=(self._walk(),),
            owners={"S1": ("MAX",), "S2": ("MAX",), "S9": ("OTHER",)},
            cp_ids=["MAX"],
        )
        assert comps[0].synthetic is True

    def test_no_cp_ids_completes_nothing(self) -> None:
        """Without the enclosed CP set there is no 'CP with no ring' to complete."""
        assert (
            complete_loops(
                edges=self._edges(),
                loops=(),
                walks=(self._walk(),),
                owners={},
                cp_ids=None,
            )
            == ()
        )

    def test_completed_polyline_is_continuous_and_closes(self) -> None:
        """The chord starts where the walk ended and ends where it began."""
        comp = complete_loops(
            edges=self._edges(),
            loops=(),
            walks=(self._walk(),),
            owners={"S1": ("MAX",), "S2": ("MAX",)},
            cp_ids=["MAX"],
        )[0]
        pts = list(comp.points)
        assert len(pts) >= 3
        for a, b in itertools.pairwise(pts):
            assert math.dist(a, b) < 0.25, "polyline jumped between vertices"
        expected = _unit(_NODE_AZ["A"])
        assert math.dist(pts[-1], expected) < 1e-9
        assert math.dist(pts[0], _unit(_NODE_AZ["A"])) < 1e-9

    def test_find_connection_loops_reports_completions(self) -> None:
        """The chaining entry point carries the completions to its callers."""
        targets = [
            _geo_row("S1", "A", "descent", 0),
            _geo_row("S1", "B", "descent", 1),
            _geo_row("S2", "B", "descent", 0),
            _geo_row("S2", "C", "descent", 1),
            _geo_row("S1", "MAX", "ascent", 0),
            _geo_row("S2", "MAX", "ascent", 0),
        ]
        report = find_connection_loops(targets, "descent", cp_ids=["MAX"])
        assert report.loops == ()
        assert len(report.open_walks) == 1
        assert [c.enclosed_id for c in report.completions] == ["MAX"]

    def test_feeds_of_answers_with_the_enclosed_polarity(self) -> None:
        """Descent's answer lives in the ASCENT rows, and vice versa."""
        targets = [
            _row("S1", "MIN_A", "descent"),
            _row("S1", "MAX_B", "ascent"),
        ]
        assert feeds_of(targets, "descent") == {"S1": ("MAX_B",)}
        assert feeds_of(targets, "ascent") == {"S1": ("MIN_A",)}


class TestConnectionCoverage:
    """The check the operator asked for: name what the rings left out."""

    _TARGETS = (
        ("S1", "A", 0),
        ("S1", "B", 1),
        ("S2", "B", 0),
        ("S2", "C", 1),
    )

    def test_a_connection_in_no_ring_is_named(self) -> None:
        targets = [_geo_row(s, t, "descent", b) for s, t, b in self._TARGETS]
        cov = connection_coverage(targets, "descent")
        assert cov["n_connections"] == 4
        assert cov["n_in_loops"] == 0
        assert cov["n_in_walks"] == 4
        assert cov["n_unrepresented"] == 4
        assert set(cov["unrepresented_edges"]) == {"S1[0]", "S1[1]", "S2[0]", "S2[1]"}
        assert sorted(cov["targets_unrepresented"]) == ["A", "B", "C"]

    def test_a_completed_ring_represents_its_connections(self) -> None:
        """Completion is what makes the coverage check come out clean."""
        targets = [
            *[_geo_row(s, t, "descent", b) for s, t, b in self._TARGETS],
            _geo_row("S1", "MAX", "ascent", 0),
            _geo_row("S2", "MAX", "ascent", 0),
        ]
        report = find_connection_loops(targets, "descent", cp_ids=["MAX"])
        cov = connection_coverage(targets, "descent", report=report)
        assert cov["n_unrepresented"] == 0
        assert cov["targets_unrepresented"] == []
        assert cov["n_completions"] == 1
        assert cov["completed_ids"] == ["MAX"]


class TestDrawableWhenGated:
    """A crossed matrix must still put the connections on screen."""

    def test_gated_report_keeps_loops_none_and_carries_ungated(self) -> None:
        """The gate is preserved for the export; the viewer gets the chaining."""
        rows = _tiling_with_crossing()
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B", "MAX_C"])
        assert report.blocked
        assert report.loops is None
        assert report.ungated_loops is not None
        assert report.drawable is report.ungated_loops
        assert len(report.drawable.loops) == 2

    def test_ungated_report_draws_the_claimed_loops(self) -> None:
        rows = _tiling()
        for r in rows:
            r["arc_points"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B"])
        assert not report.blocked
        assert report.drawable is report.loops

    def test_summary_states_what_is_drawn_when_gated(self) -> None:
        rows = _tiling_with_crossing()
        report = check_connections(rows, "descent", cp_ids=["MAX_A", "MAX_B", "MAX_C"])
        summary = summarize_connections(report, n_cps=3)
        assert summary["gated"] is True
        assert summary["drawn_from_ungated"] is True
        assert summary["n_loops"] == 2
        text = " ".join(summary["warnings"])
        assert "DRAWN" in text
        assert "tiling is NOT claimed" in text


def _arwen_atom4_snapshot() -> dict[str, Any]:
    """The committed arwen atom 4 basin-vertex-target snapshot."""
    global _ARWEN_ATOM4
    if _ARWEN_ATOM4 is None:
        path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "tests"
            / "fixtures"
            / "params"
            / "arwen_atom4_connection_loops.json"
        )
        _ARWEN_ATOM4 = json.loads(path.read_text())
    return _ARWEN_ATOM4


_ARWEN_ATOM4: dict[str, Any] | None = None


class TestArwenAtom4Regression:
    """The reported defect, on the data that produced it.

    ``arwen.plt`` atom 4 (C4): "all maximum connection loops is not showing
    anything" and a connection to a maximum that "is missing" from the maximum
    boundary loops. Two causes, both in the fixture:

    * the DESCENT matrix carries one 47.1 deg crossing, which GATED discovery,
      so the switch drew nothing at all;
    * ``MAX_5084`` and ``MIN_1928`` own no closed ring -- their connections
      chain into an open walk -- so their connections, including E-SAD_MC7's,
      appeared in no ring.
    """

    def test_descent_is_still_gated_and_still_draws(self) -> None:
        snap = _arwen_atom4_snapshot()
        cp_ids = list(snap["maximum_basin_ids"])
        report = check_connections(snap["basin_vertex_list"], "descent", cp_ids=cp_ids)
        assert report.blocked, "the fixture must keep the crossing that caused this"
        assert report.loops is None
        drawable = report.drawable
        assert drawable is not None
        assert len(drawable.loops) == 7
        assert len(cp_ids) == 8

    def test_descent_completes_the_ringless_maximum(self) -> None:
        snap = _arwen_atom4_snapshot()
        cp_ids = list(snap["maximum_basin_ids"])
        report = check_connections(snap["basin_vertex_list"], "descent", cp_ids=cp_ids)
        drawable = report.drawable
        assert drawable is not None
        assert [c.enclosed_id for c in drawable.completions] == ["MAX_5084"]
        comp = drawable.completions[0]
        assert comp.synthetic is True
        assert comp.edge_ids[:4] == (
            "E-SAD_MC8[1]",
            "E-SAD_MC8[0]",
            "SAD_6144[1]",
            "SAD_6144[0]",
        )

    def test_ascent_completion_carries_the_mc7_connections(self) -> None:
        """The connections the operator said were missing are in the completed ring."""
        snap = _arwen_atom4_snapshot()
        cp_ids = list(snap["minimum_basin_ids"])
        report = check_connections(snap["basin_vertex_list"], "ascent", cp_ids=cp_ids)
        assert not report.blocked
        drawable = report.drawable
        assert drawable is not None
        assert [c.enclosed_id for c in drawable.completions] == ["MIN_1928"]
        comp = drawable.completions[0]
        assert "E-SAD_MC7[0]" in comp.edge_ids
        assert "E-SAD_MC7[1]" in comp.edge_ids
        assert comp.synthetic is True

    def test_every_connection_of_both_kinds_is_represented(self) -> None:
        """The completeness check the operator asked for, on the real table."""
        snap = _arwen_atom4_snapshot()
        rows = snap["basin_vertex_list"]
        for kind, key in (
            ("descent", "maximum_basin_ids"),
            ("ascent", "minimum_basin_ids"),
        ):
            report = check_connections(rows, kind, cp_ids=list(snap[key]))
            drawable = report.drawable
            assert drawable is not None
            cov = connection_coverage(rows, kind, report=drawable)
            assert cov["n_connections"] == 24
            assert cov["n_unrepresented"] == 0, cov["unrepresented_edges"]
            assert cov["targets_unrepresented"] == []

    def test_completion_polyline_is_on_the_sphere_and_continuous(self) -> None:
        """A chord is drawn on the analysis sphere, not through its interior."""
        snap = _arwen_atom4_snapshot()
        rows = snap["basin_vertex_list"]
        report = check_connections(
            rows, "ascent", cp_ids=list(snap["minimum_basin_ids"])
        )
        drawable = report.drawable
        assert drawable is not None
        comp = drawable.completions[0]
        radii = [math.dist(p, (0.0, 0.0, 0.0)) for p in comp.points]
        assert min(radii) > 0.5, "the chord cut through the sphere's interior"
        pts = list(comp.points)
        for a, b in itertools.pairwise(pts):
            assert math.dist(a, b) < 0.5

    def test_summary_names_the_completed_ring(self) -> None:
        snap = _arwen_atom4_snapshot()
        rows = snap["basin_vertex_list"]
        cp_ids = list(snap["minimum_basin_ids"])
        report = check_connections(rows, "ascent", cp_ids=cp_ids)
        summary = summarize_connections(report, n_cps=len(cp_ids))
        assert summary["n_completions"] == 1
        assert summary["completed_ids"] == ["MIN_1928"]
        assert summary["n_loops_completed"] == summary["n_loops"] + 1
        text = " ".join(summary["warnings"])
        assert "MIN_1928" in text
        assert "one connection short of closing" in text
