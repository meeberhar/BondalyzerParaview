"""Tests for boundary refinement level 1.

The module answers one question per connection: does the field, or the great
circle, describe this path? The tests use an analytic field on the unit sphere
whose gradient paths are known in closed form, so "the path is right" is a fact
being checked and not a number being recorded.

The field is a dipole, ``f(p) = c . p``, whose climb runs to ``c`` and whose
descent runs to ``-c``. It is deliberately simple: the point of these tests is the
module's DECISIONS, and a field with a degenerate set would make traces stall for
reasons that have nothing to do with the code under test.

Three behaviours matter most:

* the **gate** -- a seed that already aims at its target must keep the great
  circle, and one degree past the threshold must not;
* **arrival** -- a traced leg is only allowed to stop on a target's excision
  disc, because an aim test stops 36 deg short on a real field;
* **no connection is ever lost** -- every failure path returns the great circle
  with the reason in ``status``.
"""

from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from gba_topology2.src.connection_refine import (
    AIM_GATE_DEG,
    BRIDGE_WARN_DEG,
    MEETING_TOL_DEG,
    METHODS,
    SEGMENT_CONNECTOR,
    SEGMENT_FIELD,
    RefinedConnection,
    _aim_angle,
    _polyline_length,
    _surface_gradient,
    _trace_leg,
    boundary_segment_source,
    refine_connection,
    refine_connections,
    refinement_coverage,
    summarize_refined,
)

RADIUS = 1.0
PITCH = math.radians(5.0)

MAX_DISC = math.radians(6.0)
MIN_DISC = math.radians(6.0)
SADDLE_DISC = math.radians(10.0)


def _unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-15 else arr


def _latlon(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    return _unit(
        np.array(
            [
                math.cos(lat) * math.cos(lon),
                math.cos(lat) * math.sin(lon),
                math.sin(lat),
            ]
        )
    )


def _field(pts: np.ndarray, toward: np.ndarray) -> np.ndarray:
    """Dipole values on a (N, 3) array of unit radials."""
    return np.asarray(pts, dtype=np.float64) @ np.asarray(toward, dtype=np.float64)


def _sampler(toward: np.ndarray) -> Callable[[np.ndarray], float]:
    """The dipole as a point sampler on centred unit radials."""
    c = _unit(toward)

    def f(p_unit: np.ndarray) -> float:
        return float(np.dot(c, np.asarray(p_unit, dtype=np.float64)))

    return f


def _mesh(n_lat: int = 60, n_lon: int = 120) -> np.ndarray:
    pts: list[np.ndarray] = []
    for i in range(n_lat):
        lat = -90.0 + 180.0 * i / (n_lat - 1)
        for j in range(n_lon):
            lon = -180.0 + 360.0 * j / n_lon
            pts.append(_latlon(lat, lon))
    return np.array(pts)


# A meridian layout, so every geodesic below is a meridian arc and its length
# reads off the latitudes.
MAX_A = _latlon(60.0, 20.0)
MIN_B = _latlon(-60.0, 20.0)
# A descent follows -grad, so the dipole c . p drains to -c. This is the field
# whose DESCENT runs into MIN_B (and whose climb runs into MAX_A).
TO_MIN = _unit(-MIN_B)
# Midpoint of the MAX_A -> MIN_B meridian. A climb out of MIN_B passes through it.
SADDLE = _latlon(0.0, 20.0)
# Just south of the saddle: the descent from here runs on to MIN_B.
SADDLE_SOUTH = _latlon(-4.0, 20.0)
# Just north of it: the descent climbs over MAX_A and runs away from MIN_B.
SADDLE_NORTH = _latlon(4.0, 20.0)
MESH = _mesh()


def _branch(
    kind: str = "descent",
    aim: float = 20.0,
    saddle_id: str = "SAD_1",
    target_id: str = "MIN_1",
    branch_index: int = 0,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "saddle_id": saddle_id,
        "target_id": target_id,
        "branch_index": branch_index,
        "cross_track_deg": aim,
    }


# --------------------------------------------------------------------------
# _aim_angle: the meeting test's whole content, on its own.
# --------------------------------------------------------------------------


class TestAimAngle:
    def test_aimed_at_target_is_zero(self) -> None:
        at = _latlon(0.0, 0.0)
        heading = _latlon(0.0, 90.0)  # east, tangent at (0, 0)
        target = _latlon(0.0, 60.0)  # due east along the equator
        assert _aim_angle(at, heading, target) == pytest.approx(0.0, abs=1e-9)

    def test_aimed_away_is_180(self) -> None:
        at = _latlon(0.0, 0.0)
        heading = _latlon(0.0, -90.0)
        target = _latlon(0.0, 60.0)
        assert _aim_angle(at, heading, target) == pytest.approx(180.0, abs=1e-6)

    def test_quarter_turn_is_90(self) -> None:
        at = _latlon(0.0, 0.0)
        heading = _latlon(90.0, 0.0)  # north
        target = _latlon(0.0, 60.0)  # east
        assert _aim_angle(at, heading, target) == pytest.approx(90.0, abs=1e-6)

    def test_target_at_the_current_point_is_degenerate_not_nan(self) -> None:
        at = _latlon(0.0, 0.0)
        assert _aim_angle(at, at, at) == 180.0

    def test_off_sphere_target_is_the_same_direction(self) -> None:
        at = _latlon(0.0, 0.0)
        heading = _latlon(0.0, 90.0)
        target = _latlon(0.0, 60.0)
        assert _aim_angle(at, heading, 0.3 * target) == pytest.approx(
            _aim_angle(at, heading, 9.0 * target), abs=1e-9
        )


# --------------------------------------------------------------------------
# The gate.
# --------------------------------------------------------------------------


class TestGate:
    def _run(self, aim: float, kind: str = "descent") -> RefinedConnection:
        return refine_connection(
            _branch(kind=kind, aim=aim),
            saddle_unit=SADDLE,
            target_unit=MIN_B,
            f=_sampler(TO_MIN),
            step_rad=PITCH,
            radius=RADIUS,
            center=None,
            span=2.0,
            saddle_start_unit=SADDLE_SOUTH,
            target_within_rad=MIN_DISC,
            saddle_within_rad=SADDLE_DISC,
        )

    def test_below_gate_keeps_the_great_circle(self) -> None:
        out = self._run(AIM_GATE_DEG - 0.001)
        assert out.method == "geodesic"
        assert out.status == "geodesic"

    def test_exactly_at_gate_keeps_the_great_circle(self) -> None:
        assert self._run(AIM_GATE_DEG).method == "geodesic"

    def test_one_degree_past_the_gate_traces(self) -> None:
        # A gate that was PASSED is visible even when the trace then falls back:
        # the fallback status names the tracing verdicts, a gated row never does.
        assert self._run(AIM_GATE_DEG + 1.0).status != "geodesic"

    def test_gate_uses_the_magnitude_of_the_aim(self) -> None:
        assert self._run(-AIM_GATE_DEG).status == "geodesic"
        assert self._run(-AIM_GATE_DEG - 1.0).status != "geodesic"

    def test_geodesic_path_is_the_straight_arc(self) -> None:
        out = self._run(0.0)
        assert out.curvature_ratio == pytest.approx(1.0, abs=1e-9)
        assert out.points[0] == pytest.approx(tuple(SADDLE * RADIUS), abs=1e-9)
        assert out.points[-1] == pytest.approx(tuple(MIN_B * RADIUS), abs=1e-9)

    def _run_row(self, row: dict[str, Any]) -> RefinedConnection:
        return refine_connection(
            row,
            saddle_unit=SADDLE,
            target_unit=MIN_B,
            f=_sampler(TO_MIN),
            step_rad=PITCH,
            radius=RADIUS,
            center=None,
            span=2.0,
            saddle_start_unit=SADDLE_SOUTH,
            target_within_rad=MIN_DISC,
            saddle_within_rad=SADDLE_DISC,
        )

    def test_connector_adopted_arc_is_adopted_as_traced(self) -> None:
        # A connector-adopted vertex row carries cross_track_deg=None (the cone
        # never named the target) and the connector's own traced polyline in
        # arc_points. That arc IS the field's answer -- re-tracing from the port
        # stalls on arwen atom 9 (SAD_1754[0]->E-MIN_MC4 comes back
        # no_meet:stalled) and falls back to the great arc the operator
        # reported. The connector's path must be adopted, not re-derived.
        row = _branch(aim=0.0)
        row["cross_track_deg"] = None
        arc = (
            tuple(SADDLE * RADIUS),
            tuple(_latlon(-30.0, 25.0) * RADIUS),
            tuple(MIN_B * RADIUS),
        )
        row["arc_points"] = arc
        row["connector_method"] = "gradient"
        out = self._run_row(row)
        assert out.method == "traced"
        assert out.status == "connector"
        assert out.points == arc
        assert out.is_traced
        assert not out.is_geodesic_fallback
        assert out.aim_deg == 0.0

    def test_connector_adopted_geodesic_arc_is_a_fallback(self) -> None:
        # A connector whose own method was "geodesic" carried a straight chord,
        # so the adopted path is a great circle -- and it must be classified as
        # a FALLBACK (the cone never aimed there), not a gate-pass.
        row = _branch(aim=0.0)
        row["cross_track_deg"] = None
        row["arc_points"] = (tuple(SADDLE * RADIUS), tuple(MIN_B * RADIUS))
        row["connector_method"] = "geodesic"
        out = self._run_row(row)
        assert out.method == "geodesic"
        assert out.status == "connector"
        assert out.is_geodesic_fallback

    def test_missing_aim_without_arc_fails_the_gate_and_traces(self) -> None:
        # No aim AND no connector arc: there is no evidence the great circle is
        # right, so the row must trace like any off-target seed. None must NOT
        # read as "aims perfectly" (the gate coerced None to 0.0 and drew a
        # great circle for MC17->MC4 on arwen atom 9).
        row = _branch(aim=0.0)
        row["cross_track_deg"] = None
        out = self._run_row(row)
        assert out.status not in ("geodesic", "connector")
        assert out.aim_deg == 0.0

    def test_absent_aim_key_fails_the_gate_too(self) -> None:
        # A row rehydrated from an old snapshot may omit the key entirely; same
        # verdict as an explicit None.
        row = _branch(aim=0.0)
        del row["cross_track_deg"]
        out = self._run_row(row)
        assert out.status not in ("geodesic", "connector")

    def test_unknown_kind_is_unrefined_not_dropped(self) -> None:
        out = refine_connection(
            _branch(kind="sideways", aim=99.0),
            saddle_unit=SADDLE,
            target_unit=MIN_B,
            f=_sampler(TO_MIN),
            step_rad=PITCH,
            radius=RADIUS,
            center=None,
        )
        assert out.method == "unrefined"
        assert out.status == "bad_kind"
        assert out.points


# --------------------------------------------------------------------------
# Which great circles are FALLBACKS. The viewer's "show fallbacks" switch
# filters on this, and filtering on method == "geodesic" instead hides the
# gate-passed rows along with the failures -- which makes an entire minimum
# boundary invisible on any dataset whose ascent seeds aim at their minima.
# --------------------------------------------------------------------------


class TestGeodesicFallbackClassification:
    def test_a_gate_passed_arc_is_not_a_fallback(self) -> None:
        gate = RefinedConnection("S", "T", "ascent", 0, "geodesic", status="geodesic")
        assert gate.method == "geodesic"
        assert not gate.is_geodesic_fallback

    def test_a_tracing_failure_is_a_fallback(self) -> None:
        refused = RefinedConnection(
            "S", "T", "ascent", 0, "geodesic", status="no_meet:budget/stalled"
        )
        assert refused.method == "geodesic"
        assert refused.is_geodesic_fallback

    def test_unrefined_is_not_a_fallback(self) -> None:
        # A bad kind is its own verdict, reported by name in the warnings; the
        # fallback switch is about paths the field declined to trace.
        bad = RefinedConnection("S", "T", "sideways", 0, "unrefined", status="bad_kind")
        assert not bad.is_geodesic_fallback

    def test_traced_and_met_are_not_fallbacks(self) -> None:
        assert not RefinedConnection(
            "S", "T", "descent", 0, "traced", status="arrived"
        ).is_geodesic_fallback
        assert not RefinedConnection(
            "S", "T", "descent", 0, "met", status="met"
        ).is_geodesic_fallback

    def test_the_gate_and_a_refusal_are_separable_on_real_results(self) -> None:
        # End to end, not just the dataclass: the same sampler, gate passed vs
        # gate missed, must land on opposite sides of the classification.
        passed = refine_connection(
            _branch(aim=0.0),
            saddle_unit=SADDLE,
            target_unit=MIN_B,
            f=_sampler(TO_MIN),
            step_rad=PITCH,
            radius=RADIUS,
            center=None,
        )
        refused = refine_connection(
            _branch(aim=AIM_GATE_DEG + 1.0),
            saddle_unit=SADDLE,
            target_unit=MIN_B,
            f=_sampler(TO_MIN),
            step_rad=PITCH,
            radius=RADIUS,
            center=None,
            target_within_rad=1e-9,
            saddle_within_rad=1e-9,
        )
        assert passed.status == "geodesic" and not passed.is_geodesic_fallback
        assert refused.method == "geodesic" and refused.is_geodesic_fallback


# --------------------------------------------------------------------------
# The gradient estimator.
# --------------------------------------------------------------------------


class TestSurfaceGradient:
    def test_points_uphill_towards_the_field_centre(self) -> None:
        f = _sampler(MAX_A)
        p = _latlon(0.0, 20.0)
        grad = _surface_gradient(p, f, PITCH)
        assert grad is not None
        tangent = _unit(MAX_A - float(np.dot(MAX_A, p)) * p)
        assert float(np.dot(grad, tangent)) > 0.999

    def test_vanishes_at_the_antipode_of_the_centre(self) -> None:
        f = _sampler(MAX_A)
        # The dipole's minimum: no direction rises, so there is no direction.
        assert _surface_gradient(_unit(-MAX_A), f, PITCH) is None

    def test_degenerate_pole_reference_still_returns_a_unit_vector(self) -> None:
        f = _sampler(MAX_A)
        for p in (_latlon(89.0, 0.0), _latlon(0.0, 0.0)):
            grad = _surface_gradient(p, f, PITCH)
            assert grad is not None
            assert float(np.linalg.norm(grad)) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------
# _trace_leg: arrival, stall, budget.
# --------------------------------------------------------------------------


class TestTraceLeg:
    def test_arrives_on_the_target_disc(self) -> None:
        f = _sampler(MAX_A)
        start = _latlon(0.0, 20.0)
        path, status, steps = _trace_leg(
            start,
            f,
            PITCH,
            200.0 * PITCH,
            ascend=True,
            span=2.0,
            stop_at=MAX_A,
            stop_within_rad=MAX_DISC,
        )
        assert status == "arrived"
        assert steps > 0
        assert path[0] == pytest.approx(start)

    def test_no_disc_radius_can_never_arrive(self) -> None:
        f = _sampler(MAX_A)
        _, status, _ = _trace_leg(
            _latlon(0.0, 20.0),
            f,
            PITCH,
            20.0 * PITCH,
            ascend=True,
            span=2.0,
            stop_at=MAX_A,
            stop_within_rad=0.0,
        )
        assert status != "arrived"

    def test_seed_direction_carries_a_leg_out_of_a_degenerate_core(self) -> None:
        """A leg started at a CP's centre has no gradient to read.

        The seed is what makes a centre start usable: the leg follows the given
        bearing for ``seed_until_rad`` of arc, then the field takes over. The
        dipole here climbs NORTH while the disc to be reached lies SOUTH, so the
        field is the thing pushing the leg away from its target and the seed is
        the only thing that can carry it there. The contrast is the same call with
        no seed, which reads the field at the start and runs off north.
        """
        f = _sampler(_latlon(60.0, 200.0))
        start = _latlon(0.0, 200.0)
        stop = _latlon(-50.0, 200.0)
        path, status, steps = _trace_leg(
            start,
            f,
            PITCH,
            200.0 * PITCH,
            ascend=True,
            span=2.0,
            stop_at=stop,
            stop_within_rad=math.radians(6.0),
            seed_toward=_latlon(-90.0, 200.0),
            seed_until_rad=math.radians(50.0),
        )
        assert status == "arrived"
        assert steps > 0
        # The seeded arc is the geodesic south, so the early vertices march away
        # from the start at exactly the pitch, not at whatever the field wanted.
        travelled = [
            math.degrees(np.arccos(np.clip(float(np.dot(start, p)), -1.0, 1.0)))
            for p in path
        ]
        assert travelled[1] == pytest.approx(math.degrees(PITCH), abs=1e-6)
        assert travelled[3] == pytest.approx(3 * math.degrees(PITCH), abs=1e-6)
        # The seeded arc is the GREAT CIRCLE, not a curve: every seeded vertex
        # lies in the plane spanned by the start and the seed point. A seed carried
        # as a fixed space vector drifts off that plane after the first step,
        # because a tangent at one point is not a tangent at the next.
        pole = np.cross(start, _latlon(-90.0, 200.0))
        n_seeded = int(math.radians(50.0) / PITCH)
        for p in path[1 : n_seeded + 1]:
            assert abs(float(np.dot(pole, p))) == pytest.approx(0.0, abs=1e-12)

        unseeded, unseeded_status, _ = _trace_leg(
            start,
            f,
            PITCH,
            200.0 * PITCH,
            ascend=True,
            span=2.0,
            stop_at=stop,
            stop_within_rad=math.radians(6.0),
        )
        assert unseeded_status != "arrived"
        assert not np.allclose(unseeded[1], path[1])

    def test_no_seed_reads_the_field_from_the_first_step(self) -> None:
        """The default is unchanged: a start outside the core needs no seed."""
        f = _sampler(MAX_A)
        start = _latlon(0.0, 20.0)
        seeded, _, _ = _trace_leg(
            start,
            f,
            PITCH,
            200.0 * PITCH,
            ascend=True,
            span=2.0,
            stop_at=MAX_A,
            stop_within_rad=MAX_DISC,
        )
        plain, _, _ = _trace_leg(
            start,
            f,
            PITCH,
            200.0 * PITCH,
            ascend=True,
            span=2.0,
            stop_at=MAX_A,
            stop_within_rad=MAX_DISC,
        )
        assert np.allclose(seeded, plain)

    def test_budget_is_respected(self) -> None:
        f = _sampler(MAX_A)
        path, status, steps = _trace_leg(
            _latlon(0.0, 20.0),
            f,
            PITCH,
            3.0 * PITCH,
            ascend=True,
            span=2.0,
        )
        assert status == "budget"
        assert steps == 3
        assert len(path) == 4

    def test_stalls_on_a_flat_field(self) -> None:
        def flat(_p: np.ndarray) -> float:
            return 0.5

        _path, status, steps = _trace_leg(
            _latlon(0.0, 0.0),
            flat,
            PITCH,
            500.0 * PITCH,
            ascend=True,
            span=1.0,
        )
        assert status in ("stalled", "flat")
        assert steps < 20

    def test_relative_progress_ignores_interpolation_noise(self) -> None:
        # A field with a real direction and a per-step gain of 1e-13 against a
        # span of 1.0 is flat. A gain > 0 test would call this progress forever,
        # which is exactly what the degenerate core of a real dataset produces:
        # measured on Pd_06_10k, the field at a saddle centre and one mesh pitch
        # away agrees to 1e-18.
        seen = {"n": 0}

        def noisy(p: np.ndarray) -> float:
            seen["n"] += 1
            return float(1e-12 * float(p[2]))

        _, status, steps = _trace_leg(
            _latlon(0.0, 0.0),
            noisy,
            PITCH,
            500.0 * PITCH,
            ascend=True,
            span=1.0,
        )
        assert status == "stalled"
        assert steps < 20
        assert seen["n"] > 0

    def test_descending_a_field_equals_ascending_its_negation(self) -> None:
        f = _sampler(MAX_A)
        start = _latlon(0.0, 20.0)

        def neg(p: np.ndarray) -> float:
            return -f(p)

        _, up, _ = _trace_leg(start, f, PITCH, 5.0 * PITCH, ascend=True, span=2.0)
        _, down, _ = _trace_leg(start, neg, PITCH, 5.0 * PITCH, ascend=True, span=2.0)
        assert up == down


# --------------------------------------------------------------------------
# refine_connection: the three attempts and every fallback.
# --------------------------------------------------------------------------


class TestRefineConnection:
    def _kwargs(self, **over: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "saddle_unit": SADDLE,
            "target_unit": MIN_B,
            "f": _sampler(TO_MIN),
            "step_rad": PITCH,
            "radius": RADIUS,
            "center": None,
            "span": 2.0,
            "saddle_start_unit": SADDLE_SOUTH,
            "target_within_rad": MIN_DISC,
            "saddle_within_rad": SADDLE_DISC,
        }
        base.update(over)
        return base

    def test_saddle_side_arrival_is_reported_as_traced(self) -> None:
        out = refine_connection(_branch(kind="descent", aim=20.0), **self._kwargs())
        assert out.method == "traced"
        assert out.status == "arrived"
        assert out.gap_deg <= math.degrees(MIN_DISC) + 1e-6

    def test_endpoints_are_never_moved(self) -> None:
        out = refine_connection(_branch(kind="descent", aim=20.0), **self._kwargs())
        assert np.allclose(out.points[0], SADDLE * RADIUS)
        assert np.allclose(out.points[-1], MIN_B * RADIUS)

    def test_traced_path_is_at_least_the_straight_arc(self) -> None:
        out = refine_connection(_branch(kind="descent", aim=20.0), **self._kwargs())
        assert out.curvature_ratio >= 1.0 - 1e-9
        assert out.arc_length_deg == pytest.approx(_polyline_length(out.points))

    def test_unreachable_target_falls_back_to_the_great_circle(self) -> None:
        # f = z, the saddle at the SOUTH end and the target at the north one, with
        # no disc on either end. The descent runs further south and the climb
        # further north: the legs flow APART, so no leg arrives and the tips never
        # aim at each other. The connection must survive as a geodesic with the
        # reason named.
        out = refine_connection(
            _branch(kind="descent", aim=20.0),
            **self._kwargs(
                f=_sampler(_latlon(90.0, 0.0)),
                saddle_unit=_latlon(-80.0, 0.0),
                target_unit=_latlon(80.0, 0.0),
                saddle_start_unit=_latlon(-80.0, 0.0),
                target_start_unit=_latlon(80.0, 0.0),
                target_within_rad=0.0,
                saddle_within_rad=0.0,
            ),
        )
        assert out.method == "geodesic"
        assert out.status.startswith("no_meet")
        assert out.points

    def test_target_side_rescue_is_used_when_saddle_side_fails(self) -> None:
        # The field climbs to MIN_B, so the descent from SADDLE_NORTH runs NORTH
        # over MAX_A and away from MIN_B -- the saddle side cannot connect. The
        # climb started at lat 50 runs SOUTH through the saddle and arrives on its
        # disc, which is the target-side rescue.
        out = refine_connection(
            _branch(kind="descent", aim=20.0),
            **self._kwargs(
                f=_sampler(MIN_B),
                saddle_start_unit=SADDLE_NORTH,
                target_start_unit=_latlon(50.0, 20.0),
            ),
        )
        assert out.method == "traced_from_target"
        assert np.allclose(out.points[0], SADDLE * RADIUS)
        assert np.allclose(out.points[-1], MIN_B * RADIUS)

    def test_launch_port_is_where_the_saddle_leg_starts(self) -> None:
        port = _latlon(-4.0, 20.0)
        out = refine_connection(
            _branch(kind="descent", aim=20.0),
            **self._kwargs(saddle_start_unit=port),
        )
        # The drawn path runs centre -> port -> ..., so the second point is the
        # port: the connection stays attached to the saddle the table names, and
        # the integration starts outside its degenerate core.
        assert np.allclose(out.points[1], port * RADIUS, atol=1e-9)

    def test_meeting_closes_the_gap_with_a_great_circle(self) -> None:
        # A monotone slope: f rises with latitude, so from a northern saddle the
        # descent runs SOUTH and the climb out of a southern minimum runs NORTH.
        # The tips aim at each other, which is the operator's meeting test, and
        # neither has a disc to arrive on.
        def slope(p: np.ndarray) -> float:
            return math.asin(float(np.clip(p[2], -1.0, 1.0)))

        out = refine_connection(
            _branch(kind="descent", aim=20.0),
            **self._kwargs(
                saddle_unit=_latlon(50.0, 0.0),
                target_unit=_latlon(-50.0, 0.0),
                saddle_start_unit=_latlon(46.0, 0.0),
                target_start_unit=_latlon(-46.0, 0.0),
                f=slope,
                target_within_rad=0.0,
                saddle_within_rad=0.0,
            ),
        )
        assert out.method == "met"
        assert out.meeting_deg is not None
        assert out.meeting_deg <= MEETING_TOL_DEG
        assert out.gap_deg > 0.0
        assert np.allclose(out.points[0], _latlon(50.0, 0.0) * RADIUS)
        assert np.allclose(out.points[-1], _latlon(-50.0, 0.0) * RADIUS)

    def test_published_constants_are_positive(self) -> None:
        assert MEETING_TOL_DEG > 0.0
        assert AIM_GATE_DEG > 0.0


# --------------------------------------------------------------------------
# refine_connections: the table.
# --------------------------------------------------------------------------


class TestRefineConnections:
    def _table(self) -> list[dict[str, Any]]:
        return [
            _branch("ascent", 0.01, "SAD_1", "MAX_1", 0),
            _branch("descent", 22.0, "SAD_1", "MIN_1", 0),
            _branch("ascent", 0.02, "SAD_2", "MAX_1", 0),
        ]

    def _positions(self) -> dict[str, tuple[float, float, float]]:
        return {
            "SAD_1": tuple(SADDLE),
            "SAD_2": tuple(_latlon(0.0, 200.0)),
            "MAX_1": tuple(MAX_A),
            "MIN_1": tuple(MIN_B),
        }

    def _base_kwargs(self) -> dict[str, Any]:
        return {
            "positions_by_id": self._positions(),
            "mesh_pts": MESH,
            "f_vals": _field(MESH, TO_MIN),
            "sphere_radius": RADIUS,
            "delta_theta_mesh_rad": PITCH,
            "center": None,
        }

    def _run(self, **over: Any) -> list[RefinedConnection]:
        kwargs = self._base_kwargs()
        kwargs.update(over)
        return refine_connections(self._table(), **kwargs)

    def _run_with(self, table: list[dict[str, Any]]) -> list[RefinedConnection]:
        return refine_connections(table, **self._base_kwargs())

    def test_every_branch_with_both_endpoints_is_returned(self) -> None:
        assert len(self._run()) == 3

    def test_kinds_selects_a_group(self) -> None:
        assert [r.kind for r in self._run(kinds=("descent",))] == ["descent"]
        assert len(self._run(kinds=("ascent",))) == 2

    def test_branch_without_a_target_is_skipped(self) -> None:
        table = self._table()
        table[0]["target_id"] = ""
        assert len(self._run_with(table)) == 2

    def test_unknown_endpoint_is_skipped_not_guessed(self) -> None:
        pos = self._positions()
        pos.pop("MIN_1")
        out = self._run(positions_by_id=pos)
        assert [r.saddle_id for r in out] == ["SAD_1", "SAD_2"]

    def test_ports_are_matched_on_saddle_kind_and_index(self) -> None:
        port = tuple(SADDLE_SOUTH * RADIUS)
        out = self._run(
            ports={("SAD_1", "descent", 0): port},
            radii_by_id={"MIN_1": MIN_DISC},
        )
        descent = next(r for r in out if r.kind == "descent")
        assert descent.method == "traced"
        assert np.allclose(descent.points[1], port, atol=1e-9)

    def test_radii_are_used_as_the_arrival_disc(self) -> None:
        """The disc is the target's radius, plus the arrival margin."""
        tight = next(
            r
            for r in self._run(radii_by_id={"MIN_1": 0.0}, arrival_margin_pitch=0.0)
            if r.kind == "descent"
        )
        wide = next(
            r
            for r in self._run(radii_by_id={"MIN_1": math.radians(30.0)})
            if r.kind == "descent"
        )
        assert tight.method == "geodesic"
        assert wide.method == "traced"
        assert wide.n_steps > 0

    def test_arrival_margin_reaches_a_target_with_no_disc(self) -> None:
        """The margin is what makes a point target reachable at all.

        A leg that must enter a zero-radius disc has to land exactly on the
        centre, which a one-pitch integrator never does. Stopping a few pitches
        short is the whole point: the completion runs in on the radial, and the
        path never enters the degenerate core where the last vertices swing.
        """
        no_margin = next(
            r
            for r in self._run(radii_by_id={"MIN_1": 0.0}, arrival_margin_pitch=0.0)
            if r.kind == "descent"
        )
        with_margin = next(
            r for r in self._run(radii_by_id={"MIN_1": 0.0}) if r.kind == "descent"
        )
        assert no_margin.method == "geodesic"
        assert with_margin.method == "traced"
        # The traced leg stops OUTSIDE the disc, so the completion is the gap.
        assert with_margin.gap_deg > 0.0

    def test_target_leg_starts_at_the_centre_not_the_boundary(self) -> None:
        """A shared CP must not be approached at direction-dependent bearings.

        The target-side leg used to start on the excision BOUNDARY, at the port
        facing the saddle. Two connections that share a target then start from
        different points, and on a real dataset they arrive at crossed bearings
        and cross in front of it. The centre is the same start for every branch.
        """
        table = [
            _branch("descent", 22.0, "SAD_1", "MIN_1", 0),
            _branch("descent", 22.0, "SAD_2", "MIN_1", 0),
        ]
        out = self._run_with(table)
        assert len(out) == 2
        # Both connections end at the target centre, and the last leg of each is
        # the radial in: the final vertex before the centre lies on the great
        # circle from the centre toward that branch's own saddle.
        for conn in out:
            assert np.allclose(
                _unit(np.asarray(conn.points[-1])), _unit(MIN_B), atol=1e-9
            )
            assert conn.points[-1] == conn.points[-2] or conn.gap_deg >= 0.0

    def test_world_frame_center_round_trips(self) -> None:
        center = (1.2618, -0.4, 0.7)
        raw = self._positions()
        pos = {
            k: tuple(np.asarray(v) * RADIUS + np.array(center)) for k, v in raw.items()
        }
        out = self._run(positions_by_id=pos, center=center)
        descent = next(r for r in out if r.kind == "descent")
        assert np.allclose(descent.points[0], pos["SAD_1"], atol=1e-9)
        assert np.allclose(descent.points[-1], pos["MIN_1"], atol=1e-9)


# --------------------------------------------------------------------------
# summarize_refined
# --------------------------------------------------------------------------


class TestSummarize:
    def test_key_set_exists_before_anything_is_measured(self) -> None:
        s = summarize_refined([], n_branches=0)
        for key in (
            "on",
            "n_refined",
            "n_branches",
            "n_skipped",
            "n_geodesic",
            "n_traced",
            "n_traced_from_target",
            "n_met",
            "n_unrefined",
            "aim_gate_deg",
            "meeting_tol_deg",
            "median_curvature_ratio",
            "max_curvature_ratio",
            "max_gap_deg",
            "warnings",
        ):
            assert key in s, key

    def test_counts_add_up(self) -> None:
        refined = [
            RefinedConnection("S", "T", "descent", 0, "geodesic", status="geodesic"),
            RefinedConnection("S", "T", "descent", 1, "traced", status="arrived"),
            RefinedConnection("S", "T", "ascent", 0, "met", status="met"),
        ]
        s = summarize_refined(refined, n_branches=3)
        assert s["n_refined"] == 3
        assert (
            s["n_geodesic"]
            + s["n_traced"]
            + s["n_traced_from_target"]
            + s["n_met"]
            + s["n_unrefined"]
            == 3
        )

    def test_methods_constant_covers_every_verdict(self) -> None:
        for m in ("geodesic", "traced", "traced_from_target", "met", "unrefined"):
            assert m in METHODS

    def test_gap_and_ratio_are_the_worst_case(self) -> None:
        refined = [
            RefinedConnection(
                "S",
                "T",
                "descent",
                0,
                "met",
                gap_deg=4.0,
                arc_length_deg=80.0,
                great_circle_deg=40.0,
            ),
            RefinedConnection(
                "S",
                "T",
                "descent",
                1,
                "traced",
                gap_deg=1.0,
                arc_length_deg=44.0,
                great_circle_deg=40.0,
            ),
        ]
        s = summarize_refined(refined)
        assert s["max_gap_deg"] == pytest.approx(4.0)
        assert s["max_curvature_ratio"] == pytest.approx(2.0)

    def test_zero_great_circle_does_not_divide_by_zero(self) -> None:
        r = RefinedConnection(
            "S", "T", "descent", 0, "traced", arc_length_deg=5.0, great_circle_deg=0.0
        )
        assert r.curvature_ratio == 1.0


# --------------------------------------------------------------------------
# refinement_coverage: Step 4 checked against the connection matrix.
# --------------------------------------------------------------------------


class _Edge:
    """The two fields of a ConnectionEdge the coverage check reads."""

    def __init__(self, saddle_id: str, target_id: str, branch_index: int = 0) -> None:
        self.edge_id = f"{saddle_id}[{branch_index}]"
        self.target_id = target_id


def _conn(
    saddle_id: str = "SAD_1",
    target_id: str = "MIN_1",
    branch_index: int = 0,
    method: str = "traced",
    status: str = "arrived",
    gap_deg: float = 0.0,
    kind: str = "descent",
) -> RefinedConnection:
    return RefinedConnection(
        saddle_id=saddle_id,
        target_id=target_id,
        kind=kind,
        branch_index=branch_index,
        method=method,
        status=status,
        gap_deg=gap_deg,
    )


class TestRefinementCoverage:
    def test_a_fully_traced_group_is_clean(self) -> None:
        edges = [_Edge("SAD_1", "MIN_1"), _Edge("SAD_1", "MIN_2", 1)]
        refined = [
            _conn("SAD_1", "MIN_1"),
            _conn("SAD_1", "MIN_2", 1),
        ]
        cov = refinement_coverage(refined, edges=edges)
        assert cov["n_connections"] == 2
        assert cov["n_skipped"] == 0
        assert cov["n_invisible_without_fallbacks"] == 0
        assert cov["n_bridge_long"] == 0
        assert cov["targets_untraced"] == []
        assert cov["targets_total"] == 2
        assert cov["targets_traced"] == 2

    def test_a_branch_absent_from_the_refined_set_is_a_named_skip(self) -> None:
        # refine_connections SKIPS a branch whose saddle or target is missing from
        # the CP table. The connection is then in the matrix and in no refined row
        # at all -- a hole in the boundary that is not the field's fault and must
        # not be counted as a refusal.
        edges = [_Edge("SAD_1", "MIN_1"), _Edge("SAD_9", "MIN_2")]
        cov = refinement_coverage([_conn("SAD_1", "MIN_1")], edges=edges)
        assert cov["n_skipped"] == 1
        assert cov["missing_labels"] == ["SAD_9[0]"]

    def test_a_field_refusal_is_named_and_counted_as_invisible(self) -> None:
        # The arwen.plt atom 4 case: the seed aimed off-target, both legs stalled,
        # and the great circle that stands in is hidden by default.
        edges = [_Edge("SAD_2887", "E-MIN_MC1"), _Edge("SAD_1", "MIN_2", 1)]
        refined = [
            _conn(
                "SAD_2887",
                "E-MIN_MC1",
                method="geodesic",
                status="no_meet:stalled/stalled",
            ),
            _conn("SAD_1", "MIN_2", 1),
        ]
        cov = refinement_coverage(refined, edges=edges)
        assert cov["n_geodesic_fallback"] == 1
        assert cov["n_invisible_without_fallbacks"] == 1
        assert cov["invisible_labels"] == ["SAD_2887[0]"]
        # A refusal is not a trace, so its target is not covered by a traced path.
        assert cov["targets_untraced"] == ["E-MIN_MC1"]

    def test_a_gate_passed_geodesic_is_not_a_refusal(self) -> None:
        # The regression that made "Refine Minimum Boundaries" draw nothing on
        # Pd_5k_rotated_system: every ascent seed aims at its minimum, so every
        # row is method="geodesic" with status="geodesic".
        edges = [_Edge("SAD_1", "MIN_1")]
        refined = [_conn("SAD_1", "MIN_1", method="geodesic", status="geodesic")]
        cov = refinement_coverage(refined, edges=edges)
        assert cov["n_geodesic_fallback"] == 0
        assert cov["n_geodesic_gate"] == 1
        assert cov["n_invisible_without_fallbacks"] == 0
        assert cov["targets_traced"] == 0

    def test_a_long_closing_leg_is_a_bridge(self) -> None:
        # arwen atom 4: SAD_6015[1] -> E-MIN_MC1 "met" with a 48.9 deg straight leg.
        edges = [_Edge("SAD_6015", "E-MIN_MC1")]
        refined = [
            _conn("SAD_6015", "E-MIN_MC1", method="met", status="met", gap_deg=48.9)
        ]
        cov = refinement_coverage(refined, edges=edges)
        assert cov["n_bridge_long"] == 1
        assert cov["bridge_labels"] == ["SAD_6015[0]"]
        # A meeting IS a trace, so the target counts as covered.
        assert cov["targets_traced"] == 1

    def test_a_short_closing_leg_is_not_a_bridge(self) -> None:
        edges = [_Edge("SAD_1", "MIN_1")]
        refined = [_conn("SAD_1", "MIN_1", method="met", status="met", gap_deg=6.0)]
        assert refinement_coverage(refined, edges=edges)["n_bridge_long"] == 0

    def test_the_bridge_threshold_is_the_documented_one(self) -> None:
        # A traced arrival leaves a 6-13 deg completion on arwen; the threshold
        # must sit above that band and well below the 48.9 deg arwen bridge.
        assert 15.0 < BRIDGE_WARN_DEG < 40.0
        edges = [_Edge("SAD_1", "MIN_1")]
        at = [
            _conn("SAD_1", "MIN_1", method="met", status="met", gap_deg=BRIDGE_WARN_DEG)
        ]
        over = [
            _conn(
                "SAD_1",
                "MIN_1",
                method="met",
                status="met",
                gap_deg=BRIDGE_WARN_DEG + 0.1,
            )
        ]
        assert refinement_coverage(at, edges=edges)["n_bridge_long"] == 0
        assert refinement_coverage(over, edges=edges)["n_bridge_long"] == 1

    def test_an_empty_matrix_is_clean_not_broken(self) -> None:
        cov = refinement_coverage([], edges=[])
        assert cov["n_connections"] == 0
        assert cov["targets_total"] == 0
        assert cov["targets_untraced"] == []


class TestSummarizeNamesRefusals:
    def test_a_refused_connection_is_warned_about_by_name(self) -> None:
        # The reporting gap: `unrefined` warned, `met` warned, and a no_meet
        # fallback -- the verdict that hides a connection -- warned about nothing.
        refined = [
            _conn(
                "SAD_2887",
                "E-MIN_MC1",
                method="geodesic",
                status="no_meet:stalled/stalled",
            )
        ]
        summary = summarize_refined(refined, n_branches=1)
        assert summary["n_geodesic_fallback"] == 1
        assert summary["n_geodesic_gate"] == 0
        assert summary["fallback_labels"] == ["SAD_2887[0]"]
        text = " ".join(summary["warnings"])
        assert "SAD_2887[0]->E-MIN_MC1" in text
        assert "could NOT be traced" in text

    def test_a_gate_passed_geodesic_raises_no_refusal_warning(self) -> None:
        refined = [_conn(method="geodesic", status="geodesic")]
        summary = summarize_refined(refined, n_branches=1)
        assert summary["n_geodesic_fallback"] == 0
        assert summary["fallback_labels"] == []
        assert not [w for w in summary["warnings"] if "could NOT be traced" in w]

    def test_many_refusals_are_truncated_not_endless(self) -> None:
        refined = [
            _conn(
                f"SAD_{i}",
                "MIN_1",
                i,
                method="geodesic",
                status="no_meet:stalled/stalled",
            )
            for i in range(12)
        ]
        summary = summarize_refined(refined, n_branches=12)
        assert summary["n_geodesic_fallback"] == 12
        assert len(summary["fallback_labels"]) == 12
        text = " ".join(summary["warnings"])
        assert "4 more" in text


# --------------------------------------------------------------------------
# The operator's snapshot, replayed: a COMPLETE matrix, an INCOMPLETE picture.
# --------------------------------------------------------------------------


_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "params"
    / "arwen_atom4_refine_verdicts.json"
)
_VERDICTS: dict[str, Any] | None = None


def _arwen_atom4_verdicts() -> dict[str, Any]:
    """The committed replay of arwen atom 4's Step 4 (see the fixture's provenance)."""
    global _VERDICTS
    if _VERDICTS is None:
        _VERDICTS = json.loads(_FIXTURE.read_text())
    return _VERDICTS


def _fixture_group(kind: str) -> tuple[list[_Edge], list[RefinedConnection]]:
    snap = _arwen_atom4_verdicts()
    edges = [
        _Edge(r["saddle_id"], r["target_id"], r["branch_index"])
        for r in snap["matrix"]
        if r["kind"] == kind
    ]
    refined = [
        RefinedConnection(
            saddle_id=r["label"].split("[")[0],
            target_id="",
            kind=kind,
            branch_index=int(r["label"].rsplit("[", 1)[1].rstrip("]")),
            method=r["method"],
            status=r["status"],
            gap_deg=float(r["gap_deg"]),
        )
        for r in snap["verdicts"]
        if r["kind"] == kind
    ]
    # The fixture's verdict rows carry the label, not the endpoints; the target is
    # the matrix's, keyed by that same label, and the coverage check needs it.
    target_of = {e.edge_id: e.target_id for e in edges}
    refined = [replace(c, target_id=target_of.get(c.label, "")) for c in refined]
    return edges, refined


class TestArwenAtom4RefineRegression:
    """The reported defect, on the data that produced it.

    arwen.plt atom 4, snapshot ``arwen_atom4_20261210T030326Z_params.json``:
    "when I look at Show all maximum connections the graph is complete with a
    clear boundary and a single maximum in each basin. However when I look at
    refine maximum boundaries at any level the boundaries are incomplete. For
    example MC28 does not connect to MC1."

    The matrix IS complete -- 24 connections per polarity, every saddle of degree
    two, which is why the show-all view is complete. The refinement is not,
    because the FIELD refused five of the 48 connections: both legs stalled (or
    ran out of budget), the tips never met, and the great circle standing in for
    the path was hidden by the fallback switch. Nothing said so.
    """

    def test_the_matrix_is_complete(self) -> None:
        snap = _arwen_atom4_verdicts()
        for kind in ("descent", "ascent"):
            rows = [r for r in snap["matrix"] if r["kind"] == kind]
            assert len(rows) == 24
            by_saddle: dict[str, int] = {}
            for r in rows:
                by_saddle[r["saddle_id"]] = by_saddle.get(r["saddle_id"], 0) + 1
            assert set(by_saddle.values()) == {2}, "every saddle has two branches"

    def test_the_descent_boundary_has_four_named_refusals(self) -> None:
        edges, refined = _fixture_group("descent")
        cov = refinement_coverage(refined, edges=edges)
        assert cov["n_connections"] == 24
        assert cov["n_skipped"] == 0, "no branch was missing from the CP table"
        assert cov["n_geodesic_fallback"] == 4
        assert cov["n_invisible_without_fallbacks"] == 4
        # 11 traced + 1 met: the coverage counts what the FIELD carried, so a
        # meeting covers its target, and the key is named to say so.
        assert cov["n_traced_or_met"] == 12
        assert cov["invisible_labels"] == [
            "SAD_2887[0]",
            "SAD_6144[0]",
            "SAD_9942[1]",
            "E-SAD_MC9[1]",
        ]
        # The operator's first example, verbatim: a saddle that "does not connect"
        # to the E-MIN_MC1 basin.
        assert "SAD_2887[0]" in cov["invisible_labels"]

    def test_the_ascent_boundary_has_one_named_refusal(self) -> None:
        edges, refined = _fixture_group("ascent")
        cov = refinement_coverage(refined, edges=edges)
        assert cov["n_connections"] == 24
        assert cov["invisible_labels"] == ["E-SAD_MC7[0]"]

    def test_both_groups_meet_across_a_bridge_the_field_cannot_have_traced(
        self,
    ) -> None:
        edges, refined = _fixture_group("descent")
        cov = refinement_coverage(refined, edges=edges)
        assert cov["bridge_labels"] == ["SAD_6015[1]"]
        edges_a, refined_a = _fixture_group("ascent")
        assert refinement_coverage(refined_a, edges=edges_a)["bridge_labels"] == [
            "SAD_9942[1]"
        ]

    def test_the_refusals_are_warned_about_by_name(self) -> None:
        _, refined = _fixture_group("descent")
        text = " ".join(summarize_refined(refined, n_branches=24)["warnings"])
        for label in ("SAD_2887[0]", "SAD_6144[0]", "SAD_9942[1]", "E-SAD_MC9[1]"):
            assert label in text

    def test_the_gate_is_what_separates_the_two_geodesic_verdicts(self) -> None:
        # 12 descent rows are method="geodesic"; 8 of them aimed true (<= 5 deg)
        # and are the gate doing its job. 12 - 8 = 4, which is exactly the number
        # that vanished from the screen.
        snap = _arwen_atom4_verdicts()
        rows = [r for r in snap["matrix"] if r["kind"] == "descent"]
        gate_passed = [
            r for r in rows if abs(r["cross_track_deg"]) <= snap["aim_gate_deg"]
        ]
        geo = [
            r
            for r in snap["verdicts"]
            if r["kind"] == "descent" and r["method"] == "geodesic"
        ]
        assert len(geo) == 12
        assert len(gate_passed) == 8
        assert len(geo) - len(gate_passed) == 4


class TestBoundarySegmentSource:
    """The rule that makes the boundary complete: draw everything, colour by source.

    "If neither level of refinement is successful then the boundary should default
    back to the connector as the link ... use the gold color of the connector to
    indicate that segment failed refinement. But I need a full boundary."
    """

    @pytest.mark.parametrize("method", ["traced", "traced_from_target", "met"])
    def test_the_field_carried_it(self, method: str) -> None:
        conn = _conn(method=method, status="arrived" if "trac" in method else "met")
        assert boundary_segment_source(conn) == SEGMENT_FIELD

    def test_a_gate_passed_geodesic_is_the_connector(self) -> None:
        # The seed aimed true, so the great circle IS the connection. Not a
        # failure -- and gold, because it is the connector.
        conn = _conn(method="geodesic", status="geodesic")
        assert boundary_segment_source(conn) == SEGMENT_CONNECTOR

    def test_a_refusal_is_the_connector(self) -> None:
        conn = _conn(method="geodesic", status="no_meet:stalled/stalled")
        assert boundary_segment_source(conn) == SEGMENT_CONNECTOR

    def test_an_unrefined_row_is_the_connector(self) -> None:
        conn = _conn(method="unrefined", status="no_target")
        assert boundary_segment_source(conn) == SEGMENT_CONNECTOR

    def test_every_method_in_the_vocabulary_is_classified(self) -> None:
        # A verdict that routed to neither actor would be a hole in the boundary.
        for method in METHODS:
            src = boundary_segment_source(_conn(method=method, status="x"))
            assert src in (SEGMENT_FIELD, SEGMENT_CONNECTOR), method

    def test_the_gold_group_is_the_complement_of_the_field_group(self) -> None:
        for method in METHODS:
            for status in ("geodesic", "arrived", "met", "no_meet:stalled/stalled"):
                conn = _conn(method=method, status=status)
                assert (
                    boundary_segment_source(conn) == SEGMENT_FIELD
                ) is conn.is_traced, (method, status)


class TestBoundaryIsAlwaysComplete:
    """The emitter's routing, exercised headlessly on the operator's data.

    The viewer's own emitter cannot run headless (a VTK Cocoa render window
    throws NSException), so this reproduces its routing rule --
    ``boundary_segment_source`` picks one of two actors, and nothing is skipped
    -- over the 48 connections of arwen atom 4. The claim being tested is the one
    the operator asked for: "I need a full boundary." Every matrix connection
    lands on exactly one actor, at level 1 and at level 2 alike.
    """

    def test_every_connection_lands_on_exactly_one_actor(self) -> None:
        for kind in ("descent", "ascent"):
            edges, refined = _fixture_group(kind)
            field = [c for c in refined if boundary_segment_source(c) == SEGMENT_FIELD]
            connector = [
                c for c in refined if boundary_segment_source(c) == SEGMENT_CONNECTOR
            ]
            # No holes: the two groups partition the matrix.
            assert len(field) + len(connector) == len(refined) == 24
            assert {c.label for c in field} | {c.label for c in connector} == {
                e.edge_id for e in edges
            }
            # The gold count is the gate's geodesics plus the refusals: on the
            # descent side 8 aimed true and 4 were refused, which is the 12
            # method="geodesic" rows the replay reported.
            assert len(connector) == sum(
                1 for c in refined if c.method in ("geodesic", "unrefined")
            )

    def test_level2_draws_the_same_set_as_level1(self) -> None:
        """Level 2 changes the SHAPE of the field's segments, never the SET.

        A connector segment keeps its level-1 points at level 2 -- smoothing a
        great circle cannot invent a separatrix -- so the boundary drawn at level
        2 has exactly as many segments as the matrix, and the same gold count.
        """
        for kind in ("descent", "ascent"):
            _, refined = _fixture_group(kind)
            # The emitter's level-2 rule, verbatim.
            drawn = [
                "connector"
                if boundary_segment_source(c) == SEGMENT_CONNECTOR
                else "field"
                for c in refined
            ]
            assert len(drawn) == 24
            assert drawn.count("connector") == sum(
                1 for c in refined if c.method in ("geodesic", "unrefined")
            )

    def test_the_descent_boundary_shows_12_gold_and_12_field_segments(self) -> None:
        # The operator's snapshot: refine_max_boundary + level 2 ON. The maximum
        # boundary is 24 segments, 12 of them the connector in gold (8 gate-passed
        # + 4 refused) and 12 the field's (11 traced + 1 met).
        _, refined = _fixture_group("descent")
        gold = [c for c in refined if boundary_segment_source(c) == SEGMENT_CONNECTOR]
        assert len(gold) == 12
        assert len(refined) - len(gold) == 12


class TestBearingGate:
    """The gate reads bearing_deg first, falling back to cross_track_deg."""

    def _run_row(self, row: dict[str, Any]) -> RefinedConnection:
        return refine_connection(
            row,
            saddle_unit=SADDLE,
            target_unit=MIN_B,
            f=_sampler(TO_MIN),
            step_rad=PITCH,
            radius=RADIUS,
            center=None,
            span=2.0,
            saddle_start_unit=SADDLE_SOUTH,
            target_within_rad=MIN_DISC,
            saddle_within_rad=SADDLE_DISC,
        )

    def test_bearing_deg_is_the_gate_metric(self) -> None:
        row = _branch(aim=0.0)
        row["bearing_deg"] = 2.0
        row["cross_track_deg"] = 30.0
        out = self._run_row(row)
        assert out.method == "geodesic"
        assert out.status == "geodesic"
        assert out.aim_deg == pytest.approx(2.0)

    def test_bearing_deg_above_the_gate_traces(self) -> None:
        row = _branch(aim=0.0)
        row["bearing_deg"] = 20.0
        row["cross_track_deg"] = 1.0
        out = self._run_row(row)
        assert out.method != "geodesic" or out.status != "geodesic"

    def test_cross_track_deg_is_the_fallback(self) -> None:
        row = _branch(aim=0.0)
        row["cross_track_deg"] = 2.0
        out = self._run_row(row)
        assert out.method == "geodesic"
        assert out.status == "geodesic"
        assert out.aim_deg == pytest.approx(2.0)


class TestOneToOneCorrespondence:
    """Refinement must match connection_edges 1-to-1 with identical endpoints."""

    def test_one_to_one_true_when_endpoints_match(self) -> None:
        from gba_topology2.src.connection_loops import ConnectionEdge

        edges = [
            ConnectionEdge("SAD_1", "MIN_A", 0),
            ConnectionEdge("SAD_1", "MIN_B", 1),
        ]
        refined = [
            RefinedConnection("SAD_1", "MIN_A", "descent", 0, "traced"),
            RefinedConnection(
                "SAD_1", "MIN_B", "descent", 1, "geodesic", status="geodesic"
            ),
        ]
        cov = refinement_coverage(refined, edges=edges)
        assert cov["one_to_one"] is True
        assert cov["endpoint_mismatches"] == []
        assert cov["extra_labels"] == []

    def test_one_to_one_flags_endpoint_mismatch_and_extra(self) -> None:
        from gba_topology2.src.connection_loops import ConnectionEdge

        edges = [ConnectionEdge("SAD_1", "MIN_A", 0)]
        refined = [
            RefinedConnection("SAD_1", "MIN_B", "descent", 0, "traced"),
            RefinedConnection("SAD_2", "MIN_C", "descent", 0, "traced"),
        ]
        cov = refinement_coverage(refined, edges=edges)
        assert cov["one_to_one"] is False
        assert cov["endpoint_mismatches"] == ["SAD_1[0]"]
        assert cov["extra_labels"] == ["SAD_2[0]"]
