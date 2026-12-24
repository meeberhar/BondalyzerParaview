"""Tests for :mod:`gba_topology2.src.preliminary_loops`.

The graphs are built by hand from the vertex-target row shape. Each case is a
claim about the bridging rule: a ring around an extremum is the alternating
cycle of its saddles and the opposite-polarity CPs that bridge them, and a ring
that does not close is reported open rather than closed with a chord.
"""

from __future__ import annotations

from typing import Any

import pytest

from gba_topology2.src.preliminary_loops import (
    assemble_preliminary_loops,
    summarize_preliminary_loops,
)


def _row(
    saddle: str,
    target: str,
    kind: str,
    branch: int = 0,
    pts: list[list[float]] | None = None,
) -> dict[str, Any]:
    """One vertex-target row, in the ``basin_vertex_list`` shape."""
    return {
        "saddle_id": saddle,
        "target_id": target,
        "kind": kind,
        "branch_index": branch,
        "status": "unique",
        "polarity": "maximum" if kind == "ascent" else "minimum",
        "arc_points": pts if pts is not None else [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    }


def _square_maximum() -> list[dict[str, Any]]:
    """A maximum ringed by four saddles and four bridging minima.

    ``S1..S4`` all ascend to ``MAX``; each pair of neighbours shares one descent
    minimum, so the bridging graph is the 8-cycle
    ``S1 - M12 - S2 - M23 - S3 - M34 - S4 - M41 - S1``.
    """
    rows: list[dict[str, Any]] = []
    for saddle in ("S1", "S2", "S3", "S4"):
        rows.append(_row(saddle, "MAX", "ascent", 0))
    for saddle, minima in (
        ("S1", ("M12", "M41")),
        ("S2", ("M12", "M23")),
        ("S3", ("M23", "M34")),
        ("S4", ("M34", "M41")),
    ):
        for branch, minimum in enumerate(minima):
            rows.append(_row(saddle, minimum, "descent", branch))
    return rows


def _two_saddle_minimum() -> list[dict[str, Any]]:
    """A minimum ringed by two saddles and two bridging maxima."""
    rows: list[dict[str, Any]] = []
    for saddle in ("S1", "S2"):
        rows.append(_row(saddle, "MIN", "descent", 0))
    for saddle, maxima in (("S1", ("MAXA", "MAXB")), ("S2", ("MAXA", "MAXB"))):
        for branch, maximum in enumerate(maxima):
            rows.append(_row(saddle, maximum, "ascent", branch))
    return rows


class TestClosedRings:
    def test_a_four_saddle_maximum_closes_one_ring(self) -> None:
        """Four saddles and four bridging minima make one 8-node ring."""
        assembly = assemble_preliminary_loops(_square_maximum(), "descent")
        assert len(assembly.loops) == 1
        assert not assembly.open_walks
        loop = assembly.loops[0]
        assert loop.enclosed_id == "MAX"
        assert loop.closed
        assert loop.n_edges == 8
        # The walk alternates saddle and bridge, and closes on its first node.
        assert loop.node_ids[0] == loop.node_ids[-1]
        assert len(loop.node_ids) == 9
        assert loop.node_ids[0] == "S1"
        assert loop.node_ids[1] == "M12"
        assert loop.node_ids[2] == "S2"

    def test_a_two_saddle_minimum_closes_one_ring(self) -> None:
        """Two saddles and two bridging maxima make one 4-node ring."""
        assembly = assemble_preliminary_loops(_two_saddle_minimum(), "ascent")
        assert len(assembly.loops) == 1
        loop = assembly.loops[0]
        assert loop.enclosed_id == "MIN"
        assert loop.n_edges == 4
        assert loop.node_ids[0] == loop.node_ids[-1]

    def test_the_ring_uses_each_connection_once(self) -> None:
        """Every edge id in the ring is a distinct vertex-target row."""
        assembly = assemble_preliminary_loops(_square_maximum(), "descent")
        loop = assembly.loops[0]
        assert len(set(loop.edge_ids)) == loop.n_edges

    def test_the_ring_polyline_is_continuous(self) -> None:
        """The arcs are joined end to end, so consecutive points are adjacent."""
        assembly = assemble_preliminary_loops(_square_maximum(), "descent")
        loop = assembly.loops[0]
        assert len(loop.points) > 0
        # Every arc in the fixture is the same two-point segment, so the joined
        # polyline has one point per arc plus the shared start.
        assert len(loop.points) == loop.n_edges + 1


class TestOpenRings:
    def test_a_saddle_with_no_bridge_is_reported_open(self) -> None:
        """A saddle whose descent target is shared by nobody bridges nothing."""
        rows = [
            _row("S1", "MAX", "ascent", 0),
            _row("S2", "MAX", "ascent", 0),
            _row("S1", "M1", "descent", 0),
            _row("S2", "M2", "descent", 0),
        ]
        assembly = assemble_preliminary_loops(rows, "descent")
        assert not assembly.loops
        assert len(assembly.open_walks) == 1
        walk = assembly.open_walks[0]
        assert walk.enclosed_id == "MAX"
        assert not walk.closed
        assert "no bridging CP" in walk.reason

    def test_an_odd_degree_saddle_is_named(self) -> None:
        """A bridge shared by three saddles leaves two of them odd-degree."""
        rows = [
            _row("S1", "MAX", "ascent", 0),
            _row("S2", "MAX", "ascent", 0),
            _row("S3", "MAX", "ascent", 0),
            _row("S1", "M1", "descent", 0),
            _row("S2", "M1", "descent", 0),
            _row("S3", "M1", "descent", 0),
        ]
        assembly = assemble_preliminary_loops(rows, "descent")
        assert not assembly.loops
        walk = assembly.open_walks[0]
        assert "odd-degree nodes" in walk.reason
        assert "S1" in walk.reason

    def test_an_extremum_with_no_saddle_is_reported_open(self) -> None:
        """An extremum nobody targets has no ring at all."""
        rows = [_row("S1", "MAX", "ascent", 0)]
        assembly = assemble_preliminary_loops(rows, "descent", cp_ids=["MAX", "MAX2"])
        assert not assembly.loops
        assert assembly.cp_ids_without_loop == ("MAX", "MAX2")
        reasons = {walk.enclosed_id: walk.reason for walk in assembly.open_walks}
        assert "no saddle targets" in reasons["MAX2"]

    def test_an_open_ring_is_never_closed_with_a_chord(self) -> None:
        """The open walk uses the bridging connections and stops; no chord."""
        rows = [
            _row("S1", "MAX", "ascent", 0),
            _row("S2", "MAX", "ascent", 0),
            _row("S1", "M1", "descent", 0),
            _row("S2", "M1", "descent", 0),
            _row("S1", "M2", "descent", 1),
        ]
        assembly = assemble_preliminary_loops(rows, "descent")
        assert not assembly.loops
        walk = assembly.open_walks[0]
        # M1 bridges S1 and S2; M2 is targeted by S1 alone and is not a bridge,
        # so the walk uses the two bridging connections and stops short of a ring.
        assert walk.n_edges == 2
        assert walk.node_ids[0] != walk.node_ids[-1]
        assert "M2" not in walk.node_ids


class TestSummary:
    def test_the_summary_counts_rings_against_extrema(self) -> None:
        """The card's counts are the assembly's, not a tiling claim."""
        assembly = assemble_preliminary_loops(_square_maximum(), "descent")
        summary = summarize_preliminary_loops(assembly)
        assert summary["n_cps"] == 1
        assert summary["n_loops"] == 1
        assert summary["n_open_walks"] == 0
        assert summary["cp_ids_without_loop"] == []
        assert summary["open"] == []

    def test_the_summary_names_the_open_walks(self) -> None:
        """An open ring is named with its reason, not silently dropped."""
        rows = [
            _row("S1", "MAX", "ascent", 0),
            _row("S2", "MAX", "ascent", 0),
            _row("S1", "M1", "descent", 0),
            _row("S2", "M2", "descent", 0),
        ]
        assembly = assemble_preliminary_loops(rows, "descent")
        summary = summarize_preliminary_loops(assembly)
        assert summary["n_loops"] == 0
        assert summary["n_open_walks"] == 1
        assert summary["cp_ids_without_loop"] == ["MAX"]
        assert summary["open"][0]["enclosed_id"] == "MAX"

    def test_the_summary_reports_the_connection_count(self) -> None:
        """The card's connection count is the table's, passed in by the caller."""
        assembly = assemble_preliminary_loops(_square_maximum(), "descent")
        summary = summarize_preliminary_loops(assembly, n_connections=12)
        assert summary["n_connections"] == 12


class TestKindValidation:
    def test_an_unknown_kind_raises(self) -> None:
        with pytest.raises(ValueError):
            assemble_preliminary_loops([], "sideways")
