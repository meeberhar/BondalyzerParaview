"""Tests for boundary refinement level 2: the smoothing.

Level 2 is pure geometry, so every test is a closed-form statement about a
polyline built here. Three properties carry the module's contract:

* the curve **interpolates its nodes** and is smooth between them -- that is what
  "smooth curve through evenly spaced points" means;
* an excision region the path transits contributes a node at its CENTRE and nodes
  OUTSIDE its boundary, and the curve passes through the centre;
* a kink is **bracketed, not honoured** -- nodes land on either side of the turn
  and none at it, so the corner is rounded.

Turning angle is the measure of "smooth": the sum of point-to-point turns. A
sawtooth has a huge value, a great circle has zero, and a genuine bend keeps a
small one.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from gba_topology2.src.connection_smooth import (
    BRACKET_PITCH,
    MIN_INTERVAL_SEGMENTS,
    NODE_PITCH,
    STRAIGHT_TURN_DEG,
    find_kinks,
    smooth_connection,
    smooth_connections,
    summarize_smoothed,
)
from gba_topology2.src.sphere_frame import angular_distance, unit

PITCH = math.radians(4.0)


def arc_at(path: np.ndarray, i: int) -> float:
    """Cumulative arc length from the start to vertex ``i``, in radians."""
    return sum(angular_distance(path[k], path[k + 1]) for k in range(i))


def _latlon(lat_deg: float, lon_deg: float) -> np.ndarray:
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array(
        [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)],
        dtype=np.float64,
    )


def _great_circle(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """``n`` evenly spaced points on the short arc a -> b, endpoints included."""
    span = angular_distance(a, b)
    if span <= 0.0:
        return np.repeat(a[None, :], n, axis=0)
    out = []
    for k in range(n):
        t = k / (n - 1)
        s = math.sin(span)
        p = math.sin((1 - t) * span) / s * a + math.sin(t * span) / s * b
        out.append(unit(p))
    return np.array(out, dtype=np.float64)


def _chatter(a: np.ndarray, b: np.ndarray, amp_deg: float) -> np.ndarray:
    """A great circle sampled one mesh pitch, offset alternately across it.

    This is the geometry the module exists for: a gradient path on a wide flat
    ridge zigzags across the crest with teeth ONE MESH PITCH long and an amplitude
    of a fraction of a pitch. The average direction is straight; the point-to-point
    direction is noise. Amplitude is in degrees, so a test says "half a pitch of
    chatter" and means it at any resolution.
    """
    span = angular_distance(a, b)
    n = max(3, round(span / PITCH) + 1)
    path = _great_circle(a, b, n)
    perp = np.cross(a, b)
    pn = float(np.linalg.norm(perp))
    if pn < 1e-12:
        return path
    perp = perp / pn
    amp = math.radians(amp_deg)
    return np.array(
        [unit(p + (amp if i % 2 == 0 else -amp) * perp) for i, p in enumerate(path)],
        dtype=np.float64,
    )


def _with_kink(
    a: np.ndarray, b: np.ndarray, apex: np.ndarray, n_leg: int
) -> np.ndarray:
    """Two straight legs meeting at ``apex``: a genuine corner, no chatter."""
    l1 = _great_circle(a, apex, n_leg)
    l2 = _great_circle(apex, b, n_leg)
    return np.vstack([l1[:-1], l2])


class TestNodes:
    def test_nodes_are_evenly_spaced_along_the_arc(self) -> None:
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 90.0)
        path = _great_circle(a, b, 121)  # 90 deg at 0.75 deg steps
        res = smooth_connection(path, PITCH, node_pitch=NODE_PITCH)
        idx = res.node_indices
        assert idx[0] == 0 and idx[-1] == len(path) - 1
        gaps = [
            math.degrees(angular_distance(path[idx[i]], path[idx[i + 1]]))
            for i in range(len(idx) - 1)
        ]
        want = math.degrees(NODE_PITCH * PITCH)
        # The last gap is the remainder, so only the interior spacing is checked.
        for g in gaps[:-1]:
            assert g == pytest.approx(want, abs=math.degrees(PITCH))

    def test_spacing_is_arc_length_not_index(self) -> None:
        """The same physical spacing on a finely and a coarsely sampled path."""
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 60.0)
        fine = smooth_connection(_great_circle(a, b, 241), PITCH)
        coarse = smooth_connection(_great_circle(a, b, 31), PITCH)
        assert abs(fine.n_nodes - coarse.n_nodes) <= 1

    def test_endpoints_are_always_nodes(self) -> None:
        a, b = _latlon(10.0, 0.0), _latlon(-10.0, 40.0)
        res = smooth_connection(_great_circle(a, b, 9), PITCH)
        assert res.node_indices[0] == 0
        assert res.node_indices[-1] == 8

    def test_a_short_path_still_carries_enough_nodes(self) -> None:
        """``NODE_PITCH`` is a ceiling: a short path is sampled finer.

        A basin boundary is ~30 mesh pitches long, so a fixed 8-pitch stride gives
        five nodes and the "smooth curve" is a pentagon whose corners are sharper
        than the path it replaces.
        """
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 30.0)
        path = _great_circle(a, b, 61)  # 30 deg at half-pitch steps = 30 pitches
        res = smooth_connection(path, PITCH, node_pitch=NODE_PITCH)
        assert len(res.node_indices) - 1 >= MIN_INTERVAL_SEGMENTS
        stride = math.degrees(NODE_PITCH * PITCH)
        gaps = [
            math.degrees(angular_distance(path[i], path[j]))
            for i, j in pairwise(res.node_indices)
        ]
        assert max(gaps) <= stride + math.degrees(PITCH)

    def test_every_anchor_span_is_noded_on_its_own(self) -> None:
        """A CP centre splits the path; each span must be smooth by itself.

        A global node count would spend them all on the long span and leave the
        short one a straight chord across the disc.
        """
        centre = _latlon(0.0, 40.0)
        radius = math.radians(10.0)
        path = _great_circle(_latlon(0.0, 0.0), _latlon(0.0, 80.0), 161)
        res = smooth_connection(path, PITCH, regions=[(centre, radius)])
        ci = res.centre_indices[0]
        # Anchors: start, entry bracket, centre, exit bracket, end.
        anchors = sorted({0, *res.bracket_indices, ci, len(path) - 1})
        assert len(anchors) == 5
        for a, b in pairwise(anchors):
            inner = [k for k in res.node_indices if a < k < b]
            assert len(inner) + 1 >= MIN_INTERVAL_SEGMENTS, (a, b, inner)

    def test_a_long_path_keeps_the_nominal_stride(self) -> None:
        """The floor must not over-sample a long connection."""
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 160.0)
        path = _great_circle(a, b, 321)  # 160 deg = 40 pitches
        res = smooth_connection(path, PITCH, node_pitch=NODE_PITCH)
        gaps = [
            math.degrees(angular_distance(path[i], path[j]))
            for i, j in pairwise(res.node_indices)
        ]
        assert max(gaps) == pytest.approx(
            math.degrees(NODE_PITCH * PITCH), abs=math.degrees(PITCH)
        )

    def test_smoothing_does_not_sharpen_the_path(self) -> None:
        """The regression the node floor exists to prevent.

        A curve through too few knots keeps the angle of the polygon it
        interpolates, so a coarse node set turns a gently winding path into a
        star with a LARGER peak turn than it started with.
        """
        a, b = _latlon(0.0, 0.0), _latlon(18.0, 40.0)
        path = _chatter(a, b, 6.0)
        res = smooth_connection(path, PITCH)
        assert res.max_turn_after_deg <= res.max_turn_before_deg


class TestCurve:
    def test_the_curve_interpolates_every_node(self) -> None:
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 70.0)
        path = _chatter(a, b, 1.5)
        res = smooth_connection(path, PITCH)
        assert len(res.node_positions) == len(res.node_indices)
        for pos in res.node_positions:
            d = min(angular_distance(p, pos) for p in res.path_unit)
            assert math.degrees(d) < 0.05

    def test_pinned_nodes_are_the_path_vertex_themselves(self) -> None:
        """An excision centre is pinned: the node IS the vertex, not a midline."""
        centre = _latlon(0.0, 40.0)
        path = _great_circle(_latlon(0.0, 0.0), _latlon(0.0, 80.0), 161)
        res = smooth_connection(path, PITCH, regions=[(centre, math.radians(10.0))])
        for i in res.centre_indices:
            pos = res.node_positions[res.node_indices.index(i)]
            assert angular_distance(pos, path[i]) == pytest.approx(0.0, abs=1e-12)

    def test_a_great_circle_is_reproduced(self) -> None:
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 50.0)
        path = _great_circle(a, b, 60)
        res = smooth_connection(path, PITCH)
        assert res.max_deviation_deg < 0.05
        assert res.total_turn_after_deg < 1.0

    def test_a_straight_path_reports_no_smoothing(self) -> None:
        """A path with no turning has nothing to smooth: the reduction is 0.0.

        The ratio's denominator is float noise on a gate-passed great circle (the
        whole ascent boundary on the Pd snapshot carries 6e-6 deg of turning), and
        dividing by it reported a median turn REDUCTION of -29% for a curve that sat
        1e-6 deg from its input.
        """
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 40.0)
        res = smooth_connection(_great_circle(a, b, 60), PITCH)
        assert res.total_turn_before_deg < STRAIGHT_TURN_DEG
        assert res.turn_reduction == 0.0
        assert res.peak_turn_reduction == 0.0

    def test_chatter_is_removed(self) -> None:
        a, b = _latlon(0.0, 0.0), _latlon(0.0, 60.0)
        path = _chatter(a, b, 1.5)
        res = smooth_connection(path, PITCH)
        assert res.total_turn_before_deg > 200.0
        assert res.total_turn_after_deg < 0.05 * res.total_turn_before_deg
        assert res.turn_reduction > 0.95

    def test_a_smooth_bow_survives(self) -> None:
        """Sustained curvature must not be straightened away.

        A small circle -- a line of latitude -- is the clean case: it curves by the
        same amount at every vertex, so it has no kink, and level 2 has to follow
        it. The deviation is the price of fitting a spline through nodes 8 pitches
        apart on an arc that curves; it stays a fraction of a pitch.
        """
        lat, lon0, lon1 = 50.0, 0.0, 80.0
        bow = _great_circle(_latlon(lat, lon0), _latlon(lat, lon1), 120)
        bow = np.array(
            [_latlon(lat, lon0 + (lon1 - lon0) * i / 119) for i in range(120)]
        )
        res = smooth_connection(bow, PITCH)
        assert res.kink_indices == ()
        # The floor is the SAGITTA: a curve through nodes ``node_pitch`` pitches
        # apart on an arc of spherical radius ``r`` cannot follow it closer than
        # r * (1 - cos(node_arc / 2)). At lat 50 with 8-pitch nodes that is 1.55
        # deg, and a SQUAD's tangent overshoot runs to about twice it. Anything
        # beyond that is the fit leaving the connection, not geometry.
        sagitta = (90.0 - lat) * (
            1.0 - math.cos(math.radians(0.5 * NODE_PITCH * math.degrees(PITCH)))
        )
        assert res.max_deviation_deg < 2.5 * sagitta
        # The curve keeps the bow: it is nowhere near the straight chord.
        chord = _great_circle(bow[0], bow[-1], 120)
        bulge = max(math.degrees(angular_distance(p, c)) for p, c in zip(bow, chord))
        assert bulge > 5.0
        kept = max(
            math.degrees(angular_distance(p, c)) for p, c in zip(res.path_unit, chord)
        )
        assert kept > 0.9 * bulge

    def test_a_short_path_is_returned_unchanged(self) -> None:
        path = _great_circle(_latlon(0.0, 0.0), _latlon(0.0, 3.0), 2)
        res = smooth_connection(path, PITCH)
        assert len(res.path_unit) == 2
        assert np.allclose(res.path_unit, path)

    def test_the_result_is_deterministic(self) -> None:
        a, b = _latlon(5.0, 0.0), _latlon(-5.0, 55.0)
        path = _chatter(a, b, 1.5)
        r1 = smooth_connection(path, PITCH)
        r2 = smooth_connection(path, PITCH)
        assert r1.path_unit.shape == r2.path_unit.shape
        assert np.allclose(r1.path_unit, r2.path_unit)

    def test_the_curve_stays_on_the_sphere(self) -> None:
        a, b = _latlon(0.0, 0.0), _latlon(30.0, 70.0)
        res = smooth_connection(_chatter(a, b, 1.5), PITCH)
        norms = np.linalg.norm(res.path_unit, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-12)


class TestExcisionRegions:
    def test_a_transited_region_pins_its_centre(self) -> None:
        """A path that runs through a disc has a node AT the centre."""
        centre = _latlon(0.0, 40.0)
        radius = math.radians(10.0)
        path = _great_circle(_latlon(0.0, 0.0), _latlon(0.0, 80.0), 161)
        res = smooth_connection(path, PITCH, regions=[(centre, radius)])
        assert len(res.centre_indices) == 1
        ci = res.centre_indices[0]
        # The centre node is the path vertex nearest the centre.
        assert angular_distance(path[ci], centre) == min(
            angular_distance(p, centre) for p in path
        )
        # And the curve passes through it.
        d = min(angular_distance(p, centre) for p in res.path_unit)
        assert math.degrees(d) < 0.05

    def test_the_brackets_sit_outside_the_boundary(self) -> None:
        centre = _latlon(0.0, 40.0)
        radius = math.radians(10.0)
        path = _great_circle(_latlon(0.0, 0.0), _latlon(0.0, 80.0), 161)
        res = smooth_connection(path, PITCH, regions=[(centre, radius)])
        assert len(res.bracket_indices) == 2
        for bi in res.bracket_indices:
            d = math.degrees(angular_distance(path[bi], centre))
            assert d >= math.degrees(radius)

    def test_a_region_the_path_avoids_contributes_nothing(self) -> None:
        path = _great_circle(_latlon(40.0, 0.0), _latlon(40.0, 60.0), 100)
        plain = smooth_connection(path, PITCH)
        with_far = smooth_connection(
            path, PITCH, regions=[(_latlon(-40.0, 30.0), math.radians(10.0))]
        )
        assert with_far.centre_indices == ()
        assert with_far.bracket_indices == ()
        assert with_far.n_nodes == plain.n_nodes

    def test_a_path_anchored_at_the_centre_keeps_its_endpoint_bracket(self) -> None:
        """The normal case: a connection starts at a CP's centre."""
        centre = _latlon(0.0, 0.0)
        radius = math.radians(12.0)
        path = _great_circle(centre, _latlon(0.0, 60.0), 121)
        res = smooth_connection(path, PITCH, regions=[(centre, radius)])
        assert 0 in res.bracket_indices
        assert 0 in res.node_indices


class TestKinks:
    def test_a_sharp_turn_is_detected_at_its_apex(self) -> None:
        apex = _latlon(30.0, 40.0)
        path = _with_kink(_latlon(0.0, 0.0), _latlon(0.0, 80.0), apex, 40)
        kinks = find_kinks(path, PITCH)
        assert len(kinks) == 1
        # The apex is vertex 39 of the 79-vertex path.
        assert abs(kinks[0] - 39) <= 1

    def test_a_kink_is_bracketed_and_never_noded(self) -> None:
        apex = _latlon(30.0, 40.0)
        path = _with_kink(_latlon(0.0, 0.0), _latlon(0.0, 80.0), apex, 40)
        res = smooth_connection(path, PITCH)
        assert len(res.kink_indices) == 1
        k = res.kink_indices[0]
        assert k not in res.node_indices
        nodes = list(res.node_indices)
        assert any(n < k for n in nodes) and any(n > k for n in nodes)
        # The brackets sit about one bracket distance of arc from the kink.
        near = sorted(
            n
            for n in nodes
            if abs(arc_at(path, n) - arc_at(path, k)) <= 3.0 * BRACKET_PITCH * PITCH
        )
        assert len(near) >= 2
        assert k not in near

    def test_the_corner_is_rounded_not_reproduced(self) -> None:
        apex = _latlon(30.0, 40.0)
        path = _with_kink(_latlon(0.0, 0.0), _latlon(0.0, 80.0), apex, 40)
        res = smooth_connection(path, PITCH)
        # The input has one enormous turn; the output's largest turn is far smaller.
        assert res.max_turn_before_deg > 60.0
        assert res.max_turn_after_deg < 0.3 * res.max_turn_before_deg
        assert res.peak_turn_reduction > 0.7

    def test_rounding_conserves_the_corner_angle(self) -> None:
        """The documented reason TOTAL turning is not the kink metric.

        A corner is one vertex's worth of angle. Rounding spreads it over the arc
        between the brackets, so the sum is roughly conserved while the peak
        collapses. A test that asserted the sum fell would be asserting something
        false about geometry.
        """
        apex = _latlon(30.0, 40.0)
        path = _with_kink(_latlon(0.0, 0.0), _latlon(0.0, 80.0), apex, 40)
        res = smooth_connection(path, PITCH)
        assert res.max_turn_after_deg < 0.3 * res.max_turn_before_deg
        assert res.total_turn_after_deg > 0.5 * res.total_turn_before_deg

    def test_sustained_curvature_is_not_a_kink(self) -> None:
        """A smooth arc deflects at every vertex by the same amount: no kink."""
        path = _great_circle(_latlon(0.0, 0.0), _latlon(0.0, 80.0), 120)
        assert find_kinks(path, PITCH) == ()

    def test_a_path_too_short_to_carry_a_window_has_no_kinks(self) -> None:
        assert find_kinks(_great_circle(_latlon(0, 0), _latlon(0, 5), 4), PITCH) == ()


class TestBatch:
    def test_world_frame_points_are_centred_and_normalised(self) -> None:
        center = np.array([1.0, 2.0, 3.0])
        a = center + np.array([1.0, 0.0, 0.0])
        b = center + np.array([0.0, 2.0, 0.0])
        path = [tuple(p) for p in np.vstack([a, (a + b) / 2, b])]
        (res,) = smooth_connections(
            [path], {}, {}, PITCH, endpoint_ids=[("s", "t")], center=tuple(center)
        )
        assert np.allclose(np.linalg.norm(res.path_unit, axis=1), 1.0, atol=1e-12)

    def test_endpoint_regions_are_used(self) -> None:
        a = _latlon(0.0, 0.0)
        b = _latlon(0.0, 60.0)
        path = _great_circle(a, b, 121)
        world = [(float(p[0]), float(p[1]), float(p[2])) for p in path]
        res = smooth_connections(
            [world],
            {"s": (float(a[0]), float(a[1]), float(a[2]))},
            {"s": math.radians(10.0)},
            PITCH,
            endpoint_ids=[("s", "t")],
        )
        assert res[0].centre_indices

    def test_a_missing_centre_is_skipped(self) -> None:
        path = _great_circle(_latlon(0, 0), _latlon(0, 40), 60)
        world = [(float(p[0]), float(p[1]), float(p[2])) for p in path]
        (res,) = smooth_connections(
            [world], {}, {}, PITCH, endpoint_ids=[("nope", "also_nope")]
        )
        assert res.centre_indices == ()


class TestSummary:
    def test_empty_summary_is_all_zeros(self) -> None:
        s = summarize_smoothed([])
        assert s["n"] == 0
        assert s["median_turn_reduction"] == 0.0

    def test_summary_counts_nodes_and_kinks(self) -> None:
        apex = _latlon(30.0, 40.0)
        path = _with_kink(_latlon(0.0, 0.0), _latlon(0.0, 80.0), apex, 40)
        items = [smooth_connection(path, PITCH), smooth_connection(path, PITCH)]
        s = summarize_smoothed(items)
        assert s["n"] == 2
        assert s["n_nodes"] == 2 * items[0].n_nodes
        assert s["n_kinks"] == 2
        # A kink is ROUNDED, not deleted: its angle is spread over the arc between
        # the brackets, so the peak falls and the total is conserved.
        assert 0.0 < s["median_peak_turn_reduction"] < 1.0
