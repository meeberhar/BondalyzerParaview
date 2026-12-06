"""Tests for :mod:`gba_topology2.src.arc_crossings`.

Every case is analytic: points are exact unit vectors on the unit sphere, so a
crossing's position and angle are known to machine precision and the tolerances
are exercised at their boundaries rather than in the middle.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from gba_topology2.src.arc_crossings import (
    CROSSING_CATEGORIES,
    Arc,
    Crossing,
    arcs_from_connections,
    find_crossings,
    great_circle_intersection,
    summarize_crossings,
)


def _u(*xyz: float) -> list[float]:
    v = np.asarray(xyz, dtype=np.float64)
    return [float(x) for x in v / np.linalg.norm(v)]


def _sph(az_deg: float, el_deg: float) -> list[float]:
    az, el = math.radians(az_deg), math.radians(el_deg)
    return _u(
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    )


def _arc(
    arc_id: str,
    source_id: str,
    target_id: str | None,
    pts: list[list[float]],
    transited: list[str] | None = None,
) -> Arc:
    return Arc(
        arc_id=arc_id,
        source_id=source_id,
        target_id=target_id,
        points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts),
        transited_ids=tuple(transited or ()),
    )


N = _u(0, 0, 1)
S = _u(0, 0, -1)
PX = _u(1, 0, 0)
PY = _u(0, 1, 0)

# An X: the az=45 meridian against the az=135 meridian, both spanning el +30/-20.
X_A = [_sph(45, 30), _sph(225, -20)]
X_B = [_sph(135, 30), _sph(315, -20)]

# An equatorial arc wide enough to contain the +x crossing of a tilted circle.
# Spans 160 deg through az=0, so the geodesic is unambiguous.
EQUATOR = [_sph(-80, 0), _sph(80, 0)]


def _slerp(p: list[float], q: list[float], frac: float) -> list[float]:
    """Point at ``frac`` along the great-circle segment ``p -> q``."""
    a, b = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    omega = math.acos(float(np.clip(a @ b, -1.0, 1.0)))
    out = (math.sin((1.0 - frac) * omega) * a + math.sin(frac * omega) * b) / math.sin(
        omega
    )
    return [float(x) for x in out]


def _tilted_circle(tilt_deg: float) -> list[list[float]]:
    """An arc of the great circle tilted ``tilt_deg`` from the equator.

    The circle meets the equator at +x and the arc straddles that point, so it
    crosses :data:`EQUATOR` at an intersection angle of exactly ``tilt_deg``.
    """
    tilt = math.radians(tilt_deg)
    n = np.asarray(_u(0.0, math.sin(tilt), math.cos(tilt)))
    along = np.array([1.0, 0.0, 0.0])  # the circle passes through +x
    across = np.cross(n, along)
    across /= np.linalg.norm(across)

    def on(theta_deg: float) -> list[float]:
        th = math.radians(theta_deg)
        return [float(x) for x in (math.cos(th) * along + math.sin(th) * across)]

    return [on(-50.0), on(50.0)]


class TestGreatCircleIntersection:
    def test_perpendicular_segments_meet_at_90_degrees(self) -> None:
        # The equator against the az=0 meridian: the circles are perpendicular
        # and the segments straddle their meeting point at (1, 0, 0).
        out = great_circle_intersection(
            _sph(-80, 0), _sph(80, 0), _sph(0, -40), _sph(0, 40)
        )
        assert out is not None
        point, angle = out
        assert angle == pytest.approx(math.pi / 2, abs=1e-9)
        assert point[0] == pytest.approx(1.0, abs=1e-9)

    def test_collinear_segments_have_no_isolated_intersection(self) -> None:
        assert great_circle_intersection(PX, PY, _u(2, 2, 0), _u(3, 1, 0)) is None

    def test_disjoint_segments_on_one_circle_return_none(self) -> None:
        assert (
            great_circle_intersection(
                _sph(0, 0), _sph(10, 0), _sph(180, 0), _sph(190, 0)
            )
            is None
        )

    def test_angle_is_the_dihedral_of_the_two_planes(self) -> None:
        out = great_circle_intersection(*EQUATOR, *_tilted_circle(40.0))
        assert out is not None
        assert out[1] == pytest.approx(math.radians(40.0), abs=1e-6)


class TestFindCrossings:
    def test_x_shaped_arcs_cross_once_at_90_degrees(self) -> None:
        out = find_crossings([_arc("a", "A0", "A1", X_A), _arc("b", "B0", "B1", X_B)])
        assert len(out) == 1
        c = out[0]
        assert c.category == "crossing"
        assert c.is_crossing
        assert c.angle_deg == pytest.approx(90.0, abs=1e-6)
        assert np.linalg.norm(np.asarray(c.point)) == pytest.approx(1.0, abs=1e-9)

    def test_parallel_arcs_do_not_cross(self) -> None:
        a = _arc("a", "A0", "A1", [_sph(90, 20), _sph(270, 20)])
        b = _arc("b", "B0", "B1", [_sph(90, -20), _sph(270, -20)])
        assert find_crossings([a, b]) == []

    def test_disjoint_arcs_on_one_great_circle_do_not_cross(self) -> None:
        # Coincident circles: no isolated intersection exists to report.
        a = _arc("a", "A0", "A1", [_sph(0, 0), _sph(60, 0)])
        b = _arc("b", "B0", "B1", [_sph(120, 0), _sph(170, 0)])
        assert find_crossings([a, b]) == []

    def test_shared_source_fan_is_not_reported(self) -> None:
        fan = [
            _arc(f"a{i}", "SAD", f"MIN{i}", [N, p])
            for i, p in enumerate(
                [_sph(0, -40), _sph(90, -40), _sph(180, -40), _sph(270, -40)]
            )
        ]
        assert [c for c in find_crossings(fan) if c.is_crossing] == []

    def test_shared_target_fan_is_not_reported(self) -> None:
        fan = [
            _arc(f"a{i}", f"SAD{i}", "MIN", [p, N])
            for i, p in enumerate(
                [_sph(0, -40), _sph(90, -40), _sph(180, -40), _sph(270, -40)]
            )
        ]
        assert [c for c in find_crossings(fan) if c.is_crossing] == []

    def test_source_of_one_arc_shared_with_target_of_another_is_not_reported(
        self,
    ) -> None:
        # A general graph on the sphere: a vertex can be one arc's source and
        # another's target. Incidence must be excluded in that pairing too.
        a = _arc("a", "V", "T0", [N, _sph(0, -40)])
        b = _arc("b", "S1", "V", [_sph(90, -40), N])
        assert find_crossings([a, b]) == []

    def test_endpoint_tolerance_is_inclusive(self) -> None:
        # The az=90 meridian meets the equator at az=90; starting it 1 deg up
        # that meridian puts the meeting exactly 1 deg from its own endpoint.
        eq = _arc("a", "A0", "A1", [_sph(20, 0), _sph(160, 0)])
        mer = _arc("b", "B0", "B1", [_sph(90, 1.0), _sph(90, -30)])
        assert [
            c.category for c in find_crossings([eq, mer], endpoint_tol_deg=1.0)
        ] == ["through_vertex"]
        assert [
            c.category for c in find_crossings([eq, mer], endpoint_tol_deg=0.95)
        ] == ["crossing"]

    def test_grazing_is_classified_separately(self) -> None:
        eq = _arc("a", "A0", "A1", EQUATOR)
        tilt = _arc("b", "B0", "B1", _tilted_circle(3.0))
        assert [c.category for c in find_crossings([eq, tilt], min_angle_deg=5.0)] == [
            "grazing"
        ]
        # The same pair, with the threshold below the angle, is a real crossing.
        assert [c.category for c in find_crossings([eq, tilt], min_angle_deg=2.0)] == [
            "crossing"
        ]

    def test_through_vertex_wins_over_grazing(self) -> None:
        # b terminates ON a's path and arrives at 3 degrees. The through-vertex
        # reading -- an edge running into a critical point it does not claim --
        # is the specific, actionable one, so it must not be buried in the
        # grazing bucket.
        eq = _arc("a", "A0", "A1", [_sph(-80, 0), _sph(80, 0)])
        b = _arc("b", "B0", "A_mid", [_sph(90, 40.0), [1.0, 0.0, 0.0]])
        out = find_crossings([eq, b], endpoint_tol_deg=5.0, min_angle_deg=30.0)
        assert [c.category for c in out] == ["through_vertex"]

    def test_parallel_branches_between_same_endpoints_are_skipped(self) -> None:
        # Two branches from one saddle to one target (basin_loop's LENS) share
        # both endpoints and coincide along their length.
        a = _arc("a:0", "SAD", "MIN", [_sph(0, 40), _sph(0, -40)])
        b = _arc("a:1", "SAD", "MIN", [_sph(0, 40), _sph(30, 0), _sph(0, -40)])
        assert find_crossings([a, b]) == []

    def test_arcs_sharing_one_endpoint_with_a_third_are_still_compared(self) -> None:
        a = _arc("a", "S1", "T1", X_A)
        b = _arc("b", "S2", "T2", X_B)
        c = _arc("c", "S1", "T3", [N, _sph(180, -40)])
        pairs = {(x.a_id, x.b_id) for x in find_crossings([a, b, c])}
        assert ("a", "b") in pairs
        assert ("a", "c") not in pairs  # shared source, and they do not meet

    def test_transit_is_flagged_not_excluded(self) -> None:
        a = _arc("a", "A0", "A1", X_A, transited=["MAX_1"])
        b = _arc("b", "B0", "B1", X_B)
        out = [c for c in find_crossings([a, b]) if c.is_crossing]
        assert len(out) == 1
        assert out[0].a_transited
        assert not out[0].b_transited

    def test_degenerate_arcs_are_dropped(self) -> None:
        b = _arc("b", "B0", "B1", X_B)
        assert find_crossings([_arc("a", "A0", "A1", [N, N]), b]) == []  # zero span
        assert find_crossings([_arc("a", "A0", "A1", [N, S]), b]) == []  # antipodal
        assert find_crossings([_arc("a", "A0", "A1", [N])]) == []  # one point
        assert find_crossings([]) == []

    def test_translation_and_scale_of_the_sphere_are_irrelevant(self) -> None:
        # The test is projective: only planes through the centre matter, so no
        # frame conversion is needed between world and centred coordinates.
        arcs = [_arc("a", "A0", "A1", X_A), _arc("b", "B0", "B1", X_B)]
        offset = np.array([12.5, -3.25, 7.0])
        moved = [
            _arc(
                arc.arc_id,
                arc.source_id,
                arc.target_id,
                [list(offset + 2.75 * np.asarray(p)) for p in arc.points],
            )
            for arc in arcs
        ]
        assert len([c for c in find_crossings(moved) if c.is_crossing]) == 1

    def test_result_is_independent_of_arc_order(self) -> None:
        arcs = [
            _arc("a", "A0", "A1", X_A),
            _arc("b", "B0", "B1", X_B),
            _arc("c", "C0", "C1", [_sph(200, 10), _sph(340, 10)]),
        ]

        def key(cs: list[Crossing]) -> list[tuple[str, str, float]]:
            # a_id/b_id follow input order, so the pair is compared unordered.
            return sorted(
                (min(c.a_id, c.b_id), max(c.a_id, c.b_id), round(c.angle_deg, 9))
                for c in cs
            )

        assert key(find_crossings(arcs)) == key(find_crossings(list(reversed(arcs))))

    def test_segment_indices_point_into_the_polyline(self) -> None:
        # A midpoint slerped onto the arc's own great circle, so the crossing
        # lands on segment 1 rather than in the gap a naive midpoint would open.
        start, end = X_A[0], X_A[1]
        mid = _slerp(start, end, 0.25)
        a = _arc("a", "A0", "A1", [start, mid, end])
        b = _arc("b", "B0", "B1", X_B)
        out = find_crossings([a, b])
        assert len(out) == 1
        assert out[0].a_index == 1
        assert 0 <= out[0].b_index < len(b.points) - 1


class TestArcsFromConnections:
    def test_rows_map_to_arcs(self) -> None:
        rows: list[dict[str, Any]] = [
            {
                "saddle_id": "SAD_1",
                "min_id": "MIN_1",
                "branch_index": 0,
                "arc_points": [[0, 0, 1], [1, 0, 0]],
                "transited_ids": ["MAX_9"],
                "status": "connected",
            },
            {
                "saddle_id": "SAD_2",
                "min_id": None,
                "branch_index": 1,
                "arc_points": [[0, 1, 0], [0, -1, 0.2]],
                "status": "occluded",
            },
        ]
        arcs = arcs_from_connections(rows)
        assert [a.arc_id for a in arcs] == ["SAD_1[0]", "SAD_2[1]"]
        assert arcs[0].resolved and not arcs[1].resolved
        assert arcs[0].has_transit and not arcs[1].has_transit
        assert arcs[0].endpoints == ("SAD_1", "MIN_1")
        assert arcs[1].endpoints == ("SAD_2",)

    def test_rows_without_a_polyline_are_skipped(self) -> None:
        rows = [{"saddle_id": "S", "min_id": "M", "arc_points": [[0, 0, 1]]}]
        assert arcs_from_connections(rows) == []

    def test_target_key_selects_the_ascent_table(self) -> None:
        rows = [
            {"saddle_id": "S", "max_id": "MAX_1", "arc_points": [[0, 0, 1], [1, 0, 0]]}
        ]
        assert arcs_from_connections(rows, target_key="max_id")[0].target_id == "MAX_1"
        assert arcs_from_connections(rows)[0].target_id is None


class TestSummarizeCrossings:
    def test_counts_and_angles(self) -> None:
        arcs = [
            _arc("a", "A0", "A1", X_A, transited=["MAX_1"]),
            _arc("b", "B0", "B1", X_B),
            _arc("c", "C0", "C1", [_sph(20, 0), _sph(160, 0)]),
            _arc("d", "D0", "D1", _tilted_circle(3.0)),
        ]
        crossings = find_crossings(arcs)
        summary = summarize_crossings(crossings)
        true = [c for c in crossings if c.is_crossing]
        assert summary["n_total"] == len(crossings)
        assert summary["n_crossing"] == len(true)
        assert summary["n_grazing"] == sum(
            1 for c in crossings if c.category == "grazing"
        )
        assert summary["n_through_vertex"] == sum(
            1 for c in crossings if c.category == "through_vertex"
        )
        assert summary["n_crossing_on_transit"] <= summary["n_crossing"]
        assert summary["n_arcs_involved"] == len(
            {c.a_id for c in true} | {c.b_id for c in true}
        )
        assert summary["min_angle_deg"] <= summary["median_angle_deg"]

    def test_empty_input_is_clean(self) -> None:
        summary = summarize_crossings([])
        assert summary["n_total"] == 0
        assert summary["n_crossing"] == 0
        assert summary["min_angle_deg"] == 0.0
        assert summary["median_angle_deg"] == 0.0
        assert summary["arcs_involved"] == []

    def test_categories_are_exhaustive(self) -> None:
        arcs = [
            _arc("a", "A0", "A1", X_A),
            _arc("b", "B0", "B1", X_B),
            _arc("c", "SAD", "T", [N, _sph(0, -40)]),
            _arc("d", "SAD", "T2", [N, _sph(180, -40)]),
            _arc("e", "E0", "E1", [_sph(20, 0), _sph(160, 0)]),
            _arc("f", "F0", "F1", _tilted_circle(3.0)),
        ]
        crossings = find_crossings(arcs)
        assert crossings
        assert all(c.category in CROSSING_CATEGORIES for c in crossings)


class TestPlanarity:
    def test_octahedral_cell_decomposition_is_planar(self) -> None:
        """The 1-skeleton of an inscribed octahedron has no crossing.

        Six vertices (+/-x, +/-y, +/-z) and the twelve quarter-arcs between
        adjacent ones form a valid cell decomposition of S^2: V - E + F =
        6 - 12 + 8 = 2. This is the theorem the module rests on -- a Morse-Smale
        complex IS a cell decomposition, so a correct connection matrix must be
        silent here.
        """
        v = {
            "+x": PX,
            "-x": _u(-1, 0, 0),
            "+y": PY,
            "-y": _u(0, -1, 0),
            "+z": N,
            "-z": S,
        }
        edges = [
            ("+x", "+y"),
            ("+y", "-x"),
            ("-x", "-y"),
            ("-y", "+x"),
            ("+x", "+z"),
            ("+z", "-x"),
            ("-x", "+z"),
            ("+z", "+y"),
            ("+y", "+z"),
            ("+x", "-z"),
            ("-z", "-x"),
            ("-z", "+y"),
        ]
        assert len(edges) == 12
        arcs = [_arc(f"{s}-{t}", s, t, [v[s], v[t]]) for s, t in edges]
        assert [c for c in find_crossings(arcs) if c.is_crossing] == []

    def test_crossed_pairing_of_the_same_vertices_is_caught(self) -> None:
        """Two edges that cannot both be separatrices of one gradient field."""
        a = _arc("a", "MAX0", "MIN0", X_A)
        b = _arc("b", "MAX1", "MIN1", X_B)
        out = [c for c in find_crossings([a, b]) if c.is_crossing]
        assert len(out) == 1
        assert out[0].angle_deg > 45.0


class TestCrossingRecord:
    def _make(self, category: str) -> Crossing:
        return Crossing(
            category=category,
            a_id="a",
            b_id="b",
            a_source="S1",
            a_target="T1",
            b_source="S2",
            b_target="T2",
            point=(1.0, 0.0, 0.0),
            angle_deg=90.0,
            a_index=0,
            b_index=0,
        )

    def test_is_crossing_is_the_category_test(self) -> None:
        assert self._make("crossing").is_crossing
        assert not self._make("grazing").is_crossing
        assert not self._make("through_vertex").is_crossing

    def test_reported_point_is_on_the_unit_sphere(self) -> None:
        out = find_crossings([_arc("a", "A0", "A1", X_A), _arc("b", "B0", "B1", X_B)])
        assert out
        for c in out:
            assert np.linalg.norm(np.asarray(c.point)) == pytest.approx(1.0, abs=1e-9)
