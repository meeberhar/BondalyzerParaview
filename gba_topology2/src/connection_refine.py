"""Boundary refinement LEVEL 1: make each connection follow the field.

A connection from the vertex-target table is a **great circle** from saddle to
extremum. That is the right first answer -- it is the straight line the targeting
rule aimed along -- but on a curved field it is not a gradient path, and the
operator can see the difference. This module replaces the great circle with the
path the field actually carries, one connection at a time, and it is deliberately
the FIRST refinement level: the result is piecewise (a traced leg, a straight
closing leg) and it is not smooth. Smoothing is level 2.

The gate: is the great circle already good enough?
--------------------------------------------------
``bearing_deg`` on a vertex-target row is the angle at the saddle centre between
the launch seed's ray and the great circle to the target. It is measured, not
guessed, and it is exactly the question "does the seed already point at the
target?":

    |bearing_deg| <= AIM_GATE_DEG   the great circle IS the connection
    |bearing_deg| >  AIM_GATE_DEG   follow the gradient

``cross_track_deg`` (the latitude out of the arc) is the fallback for rows that
predate the bearing field.

On ``Pd_06_10k_rotated_system`` atom 1 the split is total: every ASCENT branch is
0.00-0.02 deg (the minimum basin boundary is genuinely straight) and every
DESCENT branch is 21.8-22.7 deg (the maximum basin boundary is genuinely curved).
A 5 deg gate separates them with a factor of four to spare on both sides, so the
threshold is not tuning the answer -- the dataset has an opinion and it is loud.

Tracing from both ends
----------------------
The existing tracer launches from the saddle's port. That is the natural end, and
it is tried first. But the field is not equally prominent from both ends: a
descent from a saddle can flatten into a plateau that the ASCENT from the minimum
below crosses cleanly, because the well is where that gradient is strongest. So
when the saddle-side trace fails to arrive, the same connection is traced from
the TARGET side -- climbing ``+f`` from a minimum, descending ``-f`` from a
maximum -- and the two paths are stepped TOGETHER.

The meeting test is the operator's: the two tips must POINT AT EACH OTHER. At the
saddle-side tip the direction of travel must aim at the target-side tip, and at
the target-side tip the direction of travel must aim at the saddle-side tip, both
within ``MEETING_TOL_DEG``. Two paths that merely pass near each other while
flowing apart are not meeting; two paths that aim at each other have found the
same separatrix from opposite ends, which is a much stronger statement.

The gap between the two tips is closed with a great circle. That closing leg is a
completion, not a measurement -- the field between the tips is not integrated --
and its length is published as ``gap_deg`` so a connection carried mostly by a
straight leg is visible as exactly that.

What a refusal looks like
-------------------------
Five verdicts come back from :func:`refine_connection`, and one of them is easy
to mistake for success. When the seed aims off-target, both legs are traced,
neither arrives, and the tips never aim at each other, the connection is NOT
lost: a great circle is drawn in the field's place, with
``method="geodesic"`` and ``status="no_meet:<a>/<b>"``. That is a REFUSAL, and
it is the field saying it could not find the separatrix -- typically
``stalled`` (the gradient flattened) or ``budget`` (the leg ran out of pitches).

It shares ``method`` with the gate's geodesics, which aimed true and are drawn
on purpose, so the two are told apart by :attr:`RefinedConnection.is_geodesic_fallback`.
For a while the viewer used that flag to HIDE refusals, and that is precisely how
a complete connection matrix came to look like an incomplete boundary: on
``arwen.plt`` atom 4 the field refused 4 of 24 descent connections and 1 of 24
ascent ones, and with the switch off those connections were simply absent, with
no warning in the summary. They are now drawn in grey and named by
:func:`refinement_coverage` and by :func:`summarize_refined`.

The other quiet verdict is ``met`` with a long closing leg. The meeting test asks
the tips to AIM at each other; it says nothing about distance. A 48.9 deg closing
leg (``SAD_6015[1] -> E-MIN_MC1``) is a straight line, not a traced path, and
:func:`refinement_coverage` reports it as a BRIDGE above ``BRIDGE_WARN_DEG``.

What this module deliberately is not
------------------------------------
Not a smoother (level 2). Not a repairer of a crossed connection matrix --
``connection_loops.check_connections`` owns that, and a refinement applied to a
matrix that is not planar refines a topology that cannot exist. Not a re-decider
of the connection: the endpoints come from the vertex-target table and are never
moved, so the basin adjacency is untouched and only the drawn path changes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt

from gba_topology2.src.excision_boundary import (
    interpolate_scalar_at_points,
    interpolate_scalar_at_points_local,
)
from gba_topology2.src.sphere_frame import (
    angular_distance,
    rotate_towards,
    slerp,
    tangent_project,
    to_global,
    to_local,
    unit,
)

__all__ = [
    "AIM_GATE_DEG",
    "ARRIVAL_MARGIN_PITCH",
    "BRIDGE_WARN_DEG",
    "MEETING_TOL_DEG",
    "METHODS",
    "SEGMENT_CONNECTOR",
    "SEGMENT_FIELD",
    "RefinedConnection",
    "boundary_segment_source",
    "refine_connection",
    "refine_connections",
    "refinement_coverage",
    "summarize_refined",
]

#: Launch-to-target deviation at or below which the great circle is kept.
#:
#: Measured, not tuned: on the Pd_06_10k test dataset the ascent branches sit at
#: 0.01 deg and the descent branches at 22 deg, so any value in roughly the 2-15
#: deg band gives the same answer. 5 deg is a little over two mesh pitches on
#: that mesh, which is the natural scale: a target that far off the seed's great
#: circle is not the one the seed is describing.
AIM_GATE_DEG = 5.0

#: How closely the two traced tips must aim at each other to be MEETING.
#:
#: Slightly over one mesh pitch (2.33 deg on the test mesh). Below a pitch the
#: test asks the integrator for agreement finer than the data can express, and
#: the paths stop meeting on fields that are perfectly well behaved.
MEETING_TOL_DEG = 3.0

#: Consecutive non-advancing steps before a leg is called stalled. The tracer's
#: own patience, restated: a single flat step is normal on a discretised ridge.
_STALL_PATIENCE = 6

#: Field gain, as a fraction of the field's global span, that counts as advancing.
#:
#: The tracer uses the same relative measure and for the same reason. A test of
#: ``gain > 0`` is not usable: these fields span ~1e-3 and the interpolation
#: noise is ~1e-18, so a leg sitting in a degenerate core sees a "rise" of 1e-18
#: forever and never stalls. Measured on the Pd_06_10k descent branches, where the
#: field at a saddle centre and 2.33 deg away agree to 1e-18.
_MIN_PROGRESS_FRACTION = 1e-9

#: How far a leg may return to a point it has already visited, in radians of arc.
#:
#: A one-pitch step on a discretised peak overshoots: the sample lands on the far
#: side, the gradient there points back over the top, and the path settles into a
#: two-point orbit that never advances. The tracer meets this too and resolves it
#: by capturing onto the maximum's disc; a refinement leg has no disc to be
#: captured by, so the orbit is detected and the leg is called stalled.
_ORBIT_TOLERANCE_RAD = 1e-9

#: Arc-length budget per leg, in mesh pitches. Half the tracer's, because this is
#: TWO legs meeting in the middle, not one path running the whole way.
_LEG_BUDGET_PITCH = 200.0

#: How far OUTSIDE a target's excision boundary a leg stops, in mesh pitches.
#:
#: A leg used to run until it entered the boundary, and the boundary is the edge of
#: the region the reduction declared degenerate -- so the last few vertices are
#: chased by interpolation noise, not by a gradient. Measured on Pd_06_10k atom 1,
#: descent branch E-SAD_MC12[1] -> E-MIN_MC10 (pitch 2.33 deg, boundary 13.64 deg):
#: the heading sits 0.5 deg off the inward radial at 18.6 deg from the centre, then
#: swings 15.6, 39.4, 54.8 deg as it closes on the boundary. Two descent branches
#: that share a valley therefore arrive at crossed bearings and CROSS: 42 crossings
#: on that dataset, every one of them between connections to the SAME minimum
#: (zero cross-target, so the basin topology was never wrong -- the drawing was),
#: at angles up to 90 deg.
#:
#: Stopping outside the degenerate region and completing the last stretch with the
#: straight radial to the CENTRE removes the swing. Measured over all 16 descent
#: branches, junction kink (the turn where the completion begins):
#:
#:   margin 0 pitches -> median 43.8 deg, max 130.2 deg; 42 crossings (33 over 5 deg)
#:   margin 1           -> median 40.0,      max 131.5;      33 crossings
#:   margin 2           -> median 14.0,      max  52.4;      24 crossings
#:   margin 3           -> median  0.1,      max  11.1;      16 crossings  (9 over 5 deg)
#:   margin 4           -> median  0.5,      max   2.2;        --
#:
#: 3 pitches is where the kink collapses; past it the cost is only a longer
#: completion (median gap 12.0 -> 18.6 deg), which is published, not hidden. The
#: crossings that survive are two branches descending into one shared minimum
#: through the same inflow channel: measured on the same dataset, the field's
#: descent heading around a minimum sits ~140 deg from the inward radial at every
#: radius -- flow into a well is a channel, not a radial -- so two legs that share
#: a target converge by construction. That is the field, not the tracer, and it
#: is level 2's to smooth.
ARRIVAL_MARGIN_PITCH = 3.0

#: Closing-leg length above which a ``met`` connection is a bridge, not a meeting.
#:
#: The meeting test asks the two tips to AIM at each other; it says nothing about
#: how far apart they are. On arwen.plt atom 4 the two legs met with a 48.9 deg
#: straight leg between them (SAD_6015[1] -> E-MIN_MC1) and a 50.8 deg one on the
#: ascent side -- a path that is nearly half great circle, drawn in the field's
#: colours, on a basin the operator then reads as "does not connect". A traced
#: arrival leaves a completion of 6-13 deg on that dataset, so a gap of twice that
#: is the field reporting that it never found the separatrix.
BRIDGE_WARN_DEG = 25.0

#: The five verdicts a connection can come back with.
METHODS: tuple[str, ...] = (
    "geodesic",
    "traced",
    "traced_from_target",
    "met",
    "unrefined",
)

Point = tuple[float, float, float]
KNearestFinder = Any


@dataclass(frozen=True)
class RefinedConnection:
    """One connection after refinement, with the evidence for its verdict.

    Attributes:
        saddle_id: The launching saddle.
        target_id: The extremum the vertex-target table designates. Never moved.
        kind: ``"descent"`` (saddle -> minimum) or ``"ascent"`` (saddle -> maximum).
        branch_index: Which of the saddle's two branches of this kind.
        method: One of :data:`METHODS`.

            ``geodesic`` the seed already aims at the target; the great circle is
            kept untouched, which is the gate doing its job, not a fallback.
            ``traced`` the saddle-side gradient path arrived at the target.
            ``traced_from_target`` the saddle side failed and the target side
            reached the saddle's neighbourhood on its own.
            ``met`` both sides were stepped and their tips aimed at each other;
            the gap between them is closed by a great circle.
            ``unrefined`` nothing worked. The great circle is kept, so a
            connection is never lost to refinement, and the reason is in ``status``.
        points: World-frame polyline of the refined connection, saddle first.
        aim_deg: The aim angle the gate was applied to: ``bearing_deg`` (the
            saddle-centre angle between the launch seed and the connector great
            circle), falling back to ``cross_track_deg`` for legacy rows. 0.0
            when the row carried no measurement (a connector-adopted vertex),
            which skips the gate and adopts the connector's traced arc -- see
            :func:`refine_connection`.
        meeting_deg: The aim angle at the moment of meeting; None when the legs
            never met. It is the measurement behind ``met``, so a meeting at 2.9
            deg (just inside tolerance) is distinguishable from one at 0.1 deg.
        gap_deg: Length of the straight closing leg. Zero for a geodesic and for a
            clean arrival. This is the honest cost of the association, published
            rather than hidden.
        n_steps: Integration steps taken across both legs.
        status: The tracer's own verdict, for diagnosis: ``arrived``, ``stalled``,
            ``budget``, ``no_start``, ``met``, ``geodesic``, ``no_target``, ...
        arc_length_deg: Total length of the drawn path.
        great_circle_deg: The straight saddle-to-target arc, for the ratio that
            says how much curlier the field's path is than the chord.
    """

    saddle_id: str
    target_id: str
    kind: str
    branch_index: int
    method: str
    points: tuple[Point, ...] = ()
    aim_deg: float = 0.0
    meeting_deg: float | None = None
    gap_deg: float = 0.0
    n_steps: int = 0
    status: str = ""
    arc_length_deg: float = 0.0
    great_circle_deg: float = 0.0

    @property
    def label(self) -> str:
        """Stable identity, unique within one kind.

        Deliberately the same string :meth:`connection_loops.ConnectionEdge.edge_id`
        builds, because the Step 3 rings are keyed by it: a viewer that has a
        ring's ``edge_ids`` can select exactly the refined paths that ring is made
        of, which is how "show the refined boundary of the CP on screen" finds its
        connections. A descent connection's TARGET is a minimum, so the connection
        cannot be found by matching the maximum whose boundary it bounds.
        """
        return f"{self.saddle_id}[{self.branch_index}]"

    @property
    def is_traced(self) -> bool:
        """True when the field, not the great circle, drew any part of this path."""
        return self.method in ("traced", "traced_from_target", "met")

    @property
    def is_geodesic_fallback(self) -> bool:
        """True when the great circle was drawn because the FIELD refused.

        The distinction the "show fallbacks" switch needs, and it is not the same
        as ``method == "geodesic"``. A connection whose launch seed already aims
        at its target passes the gate and is drawn as a great circle on purpose:
        that is the gate doing its job, and it is not a fallback. A connection
        whose seed aimed off-target, was traced, and whose legs never met is also
        drawn as a great circle -- and THAT is the fallback the operator wants to
        be able to hide.

        Both carry ``method == "geodesic"``, so filtering on the method hides the
        gate-passed rows along with the failures. On a dataset whose minimum
        boundaries are all gate-passed -- every ascent seed aims at its minimum,
        which is the normal case for a well-tuned topology -- that bug makes the
        whole boundary invisible.

        ``status`` separates them: the gate writes ``"geodesic"`` and every
        tracing failure writes its own verdict, so a fallback is a great circle
        whose status is not the gate's.
        """
        return self.method == "geodesic" and self.status != "geodesic"

    @property
    def curvature_ratio(self) -> float:
        """Path length over the straight arc. 1.0 is a great circle.

        The number that says how badly the straight connector misrepresents the
        field, which is the quantity the operator is judging by eye.
        """
        if self.great_circle_deg <= 1e-9:
            return 1.0
        return self.arc_length_deg / self.great_circle_deg


def _polyline_length(points: Sequence[Point]) -> float:
    """Sum of great-circle segments, in degrees."""
    return sum(math.degrees(angular_distance(a, b)) for a, b in pairwise(points))


def _geodesic_points(
    a_unit: npt.NDArray[np.float64],
    b_unit: npt.NDArray[np.float64],
    step_rad: float,
    radius: float,
    center: tuple[float, float, float] | None,
) -> tuple[Point, ...]:
    """The great circle from ``a_unit`` to ``b_unit``, sampled at ``step_rad``.

    Both endpoints are centred unit radials; the result is world frame, which is
    what every arc in this project is drawn in.
    """
    dist = angular_distance(a_unit, b_unit)
    n = max(1, math.ceil(dist / step_rad)) if step_rad > 0 else 1
    out: list[Point] = []
    for k in range(n + 1):
        p = slerp(a_unit, b_unit, k / n)
        if p is None:
            return ()
        out.append(_emit(p, radius, center))
    return tuple(out)


def _emit(
    p_unit: npt.NDArray[np.float64],
    radius: float,
    center: tuple[float, float, float] | None,
) -> Point:
    """Centred unit radial -> world-frame point on the sphere."""
    pos = (
        float(p_unit[0]) * radius,
        float(p_unit[1]) * radius,
        float(p_unit[2]) * radius,
    )
    return pos if center is None else to_global(pos, center)


def _aim_angle(
    at_unit: npt.NDArray[np.float64],
    heading: npt.NDArray[np.float64],
    toward_unit: npt.NDArray[np.float64],
) -> float:
    """Angle between a direction of travel and the great circle to a point.

    Both vectors are tangent at ``at_unit``: ``heading`` is where the path is
    going, the other is where the target lies. Zero means the path is aimed
    exactly at it. This is the meeting test's whole content, so it is one
    function, tested on its own.

    Returns:
        Degrees in [0, 180]. 180 when the geometry is degenerate, which reads as
        "not aimed", the safe answer.
    """
    tangent = unit(toward_unit - float(np.dot(toward_unit, at_unit)) * at_unit)
    if tangent is None:
        return 180.0
    cos = float(np.clip(float(np.dot(heading, tangent)), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _surface_gradient(
    p_unit: npt.NDArray[np.float64],
    f: Any,
    step_rad: float,
) -> npt.NDArray[np.float64] | None:
    """Steepest-ASCENT unit tangent at ``p_unit``, by surface central differences.

    The same estimator the tracer uses, restated here because the meeting test
    needs the gradient at a point the tracer has already finished with. The
    positive factor 1 / (2 R h) is dropped: only the direction is used.
    """
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(p_unit[2])) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t1 = unit(np.cross(ref, p_unit))
    if t1 is None:
        return None
    t2 = unit(np.cross(p_unit, t1))
    if t2 is None:
        return None

    def move(t: npt.NDArray[np.float64], sign: float) -> npt.NDArray[np.float64]:
        moved = unit(math.cos(sign * step_rad) * p_unit + math.sin(sign * step_rad) * t)
        return p_unit if moved is None else moved

    g1 = f(move(t1, 1.0)) - f(move(t1, -1.0))
    g2 = f(move(t2, 1.0)) - f(move(t2, -1.0))
    return unit(g1 * t1 + g2 * t2)


def _step(
    p_unit: npt.NDArray[np.float64], direction: npt.NDArray[np.float64], step_rad: float
) -> npt.NDArray[np.float64]:
    """Advance one step along the great circle through ``direction``."""
    moved = unit(rotate_towards(p_unit, direction, step_rad, 1.0))
    return moved if moved is not None else p_unit


def _trace_leg(
    start_unit: npt.NDArray[np.float64],
    f: Any,
    step_rad: float,
    budget_rad: float,
    *,
    ascend: bool,
    span: float,
    stop_at: npt.NDArray[np.float64] | None = None,
    stop_within_rad: float = 0.0,
    seed_toward: npt.NDArray[np.float64] | None = None,
    seed_until_rad: float = 0.0,
) -> tuple[list[npt.NDArray[np.float64]], str, int]:
    """Follow the field from one point, stopping when it reaches a point's disc.

    Args:
        start_unit: Centred unit radial to start from.
        f: Field sampler, taking a centred unit radial and returning a value.
        step_rad: Step in radians.
        budget_rad: Arc-length budget.
        ascend: Follow ``+grad`` (climbing to a maximum) or ``-grad`` (draining to
            a minimum).
        span: The field's global max-minus-min, for the relative progress test.
        stop_at: The endpoint whose disc ends the leg.
        stop_within_rad: Angular radius of that disc. The success test is
            ARRIVAL, the tracer's own: the leg has connected when it enters the
            region the reduction declared to be that CP. An AIM test is not usable
            here -- measured on the Pd_06_10k descent branches, the path aims
            within 3 deg of the minimum while still 36 deg away from it, and the
            closing leg that produces is longer than the tracing saved.
        seed_toward: A point whose geodesic from ``start_unit`` to follow for the
            first ``seed_until_rad`` of arc, INSTEAD of the field. A leg started at
            a CP's CENTRE is inside the degenerate core, where there is no gradient
            to read; the geodesic out of the centre is the honest stand-in, and it
            is what makes a leg started at a centre leave it. The bearing is
            re-projected at every step, so the seeded arc IS the great circle -- a
            fixed vector in space stops being tangent after one step and the path
            curves off it. None reads the field from the first step, which is right
            for a start already outside the core.
        seed_until_rad: Arc length over which ``seed_toward`` is followed.
            Normally the start's excision radius, so the field takes over exactly
            where it stops being degenerate.

    Returns:
        ``(path, status, n_steps)``. ``path`` includes ``start_unit`` and is in
        centred unit radials. ``status`` is ``"arrived"`` when the disc was
        entered, ``"stalled"`` on a plateau, ``"budget"`` when the arc cap ran
        out, ``"flat"`` when the gradient vanished.
    """
    path: list[npt.NDArray[np.float64]] = [start_unit]
    travelled = 0.0
    steps = 0
    flat_run = 0
    min_gain = _MIN_PROGRESS_FRACTION * span
    here = f(start_unit)
    while travelled < budget_rad:
        seed_target = seed_toward if travelled < seed_until_rad else None
        grad = (
            None
            if seed_target is not None
            else _surface_gradient(path[-1], f, step_rad)
        )
        if seed_target is not None:
            heading = unit(tangent_project(seed_target - path[-1], path[-1]))
        else:
            heading = grad
        if heading is None:
            return path, "flat", steps
        if seed_target is None:
            heading = heading if ascend else -heading
        if (
            stop_at is not None
            and stop_within_rad > 0.0
            and angular_distance(path[-1], stop_at) <= stop_within_rad
        ):
            return path, "arrived", steps
        nxt = _step(path[-1], heading, step_rad)
        # Orbit guard: a step that lands where an earlier step already stood is a
        # path going round in circles, not a path making progress.
        if any(
            angular_distance(nxt, seen) <= _ORBIT_TOLERANCE_RAD for seen in path[:-1]
        ):
            return path, "stalled", steps
        path.append(nxt)
        travelled += step_rad
        steps += 1
        there = f(nxt)
        # Progress is measured along the direction being followed, so one rule
        # serves both legs: a descent is an ascent of the negated field. A SEEDED
        # step is exempt: the leg is following a prescribed bearing out of a region
        # the reduction declared degenerate, so the field there is flat by
        # construction and a stall test on it fires immediately. The value is still
        # carried, so the first unseeded step measures its gain from the last
        # seeded one.
        gain = (there - here) if ascend else (here - there)
        flat_run = (
            0 if seed_target is not None else (flat_run + 1 if gain <= min_gain else 0)
        )
        here = there
        if flat_run >= _STALL_PATIENCE:
            return path, "stalled", steps
    return path, "budget", steps


def refine_connection(
    branch: Any,
    *,
    saddle_unit: npt.NDArray[np.float64],
    target_unit: npt.NDArray[np.float64],
    f: Any,
    step_rad: float,
    radius: float,
    center: tuple[float, float, float] | None,
    aim_gate_deg: float = AIM_GATE_DEG,
    meeting_tol_deg: float = MEETING_TOL_DEG,
    span: float = 0.0,
    saddle_start_unit: npt.NDArray[np.float64] | None = None,
    target_start_unit: npt.NDArray[np.float64] | None = None,
    saddle_within_rad: float = 0.0,
    target_within_rad: float = 0.0,
    arrival_margin_rad: float = 0.0,
    target_seed_rad: float = 0.0,
) -> RefinedConnection:
    """Refine one connection: keep the great circle, or follow the field.

    The three attempts, in the order the operator asked for them:

    0. **Connector.** A row with no aim measurement (``cross_track_deg`` is
       None) is a connector-adopted vertex: the field, not the cone, named its
       target, and the row carries that connector's traced ``arc_points``. The
       connector's path is adopted as the refined path.
    1. **Gate.** ``|cross_track_deg| <= aim_gate_deg`` keeps the great circle.
    2. **Saddle side.** Follow the field from the saddle's port -- down for a
       descent, up for an ascent -- and stop when it aims at the target.
    3. **Target side.** Follow the field from the target -- up from a minimum,
       down from a maximum, the opposite polarity to step 2 -- and stop when it
       aims at the saddle. If that fails too, step BOTH legs and stop when their
       tips aim at each other within ``meeting_tol_deg``.

    Both ends are anchored at the CP's CENTRE, never at its excision boundary.
    The boundary is a fitted circle around a degenerate region; treating a point
    on it as the target makes the drawn path depend on the direction of arrival,
    and two connections that share a CP then arrive at crossed bearings and cross
    in front of it. The centre is the one point every direction agrees on, so the
    leg starts there, is SEEDDED along the geodesic out of the core while the
    field is degenerate, and the completion runs in on the radial.

    Args:
        branch: The vertex-target row (object or dict). ``saddle_id``,
            ``target_id``, ``kind``, ``branch_index`` and ``cross_track_deg``
            are always read; ``arc_points`` and ``connector_method`` are read
            when the aim is missing (a connector-adopted row).
        saddle_unit: Saddle centre, centred unit radial.
        target_unit: Target centre, centred unit radial.
        f: Field sampler on centred unit radials.
        step_rad: Integration step in radians (one mesh pitch).
        radius: Sphere radius, for emitting world-frame points.
        center: World-frame nucleus. None means the frames coincide.
        aim_gate_deg: The gate threshold.
        meeting_tol_deg: The mutual-aim tolerance.
        span: The field's global max-minus-min, for the relative progress test.
            0.0 disables the test, which makes every step count as progress.
        saddle_start_unit: Where the saddle-side leg starts: the branch's LAUNCH
            PORT, not the saddle centre. Inside a CP's excision boundary the field
            is the degenerate core the reduction exists to remove -- measured on
            the Pd_06_10k descent branches, the field at a saddle centre and one
            mesh pitch away agree to 1e-18, so a leg started there has no gradient
            to follow. None falls back to the centre.
        target_start_unit: Where the target-side leg starts. Pass the target's
            CENTRE: the leg is seeded out of the degenerate core (see
            ``target_seed_rad``), so a centre start is now the right answer and the
            boundary port is not. None falls back to the centre.
        saddle_within_rad: Angular radius of the saddle's excision disc, the
            target-side leg's arrival test. 0.0 means the leg can only reach the
            centre point, which on a degenerate core it never will.
        target_within_rad: The target's disc radius, the saddle-side leg's
            arrival test.
        arrival_margin_rad: Extra radius added to that arrival disc, so the leg
            stops OUTSIDE the degenerate region instead of running through it.
            See :data:`ARRIVAL_MARGIN_PITCH` for the measurement that sets it.
        target_seed_rad: Arc length over which the target-side leg follows the
            geodesic from the target centre toward the saddle instead of the
            field. Its excision radius is the natural value: that is exactly where
            the field stops being degenerate. 0.0 reads the field from step one,
            which is right for a start already outside the core.

    Returns:
        A :class:`RefinedConnection`. Endpoints are never moved, so the basin
        adjacency the connection encodes is preserved by construction.
    """
    saddle_id = str(_get(branch, "saddle_id", ""))
    target_id = str(_get(branch, "target_id", "") or "")
    kind = str(_get(branch, "kind", ""))
    branch_index = int(_get(branch, "branch_index", 0) or 0)
    # A MISSING aim is not a perfect aim. The cone measures the aim for every
    # target it finds, so None means the cone never answered this branch -- a
    # connector-adopted row, whose target came from the field, not the cone.
    # Coercing None to 0.0 reads as "the seed aims perfectly", passes the gate,
    # and draws a great circle for exactly the connections the connector proved
    # are NOT great circles (arwen atom 9: MC17->MC4 and MC15->MC4). A row with
    # no measurement must trace.
    #
    # The gate metric is the BEARING at the saddle centre (``bearing_deg``):
    # the angle between the launch seed's ray and the great circle to the
    # target. ``cross_track_deg`` is the older latitude-out-of-the-arc metric,
    # kept as the fallback for rows that predate the bearing field.
    aim_raw = _get(branch, "bearing_deg", None)
    if aim_raw is None:
        aim_raw = _get(branch, "cross_track_deg", None)
    aim = 0.0 if aim_raw is None else float(aim_raw)
    aim_measured = aim_raw is not None
    gc = math.degrees(angular_distance(saddle_unit, target_unit))

    def result(**kw: Any) -> RefinedConnection:
        pts: tuple[Point, ...] = kw.pop("points", ())
        return RefinedConnection(
            saddle_id=saddle_id,
            target_id=target_id,
            kind=kind,
            branch_index=branch_index,
            aim_deg=aim,
            great_circle_deg=gc,
            arc_length_deg=_polyline_length(pts),
            points=pts,
            **kw,
        )

    geodesic = _geodesic_points(saddle_unit, target_unit, step_rad, radius, center)

    def geodesic_result(status: str) -> RefinedConnection:
        return result(method="geodesic", points=geodesic, status=status)

    if kind not in ("ascent", "descent"):
        return result(method="unrefined", points=geodesic, status="bad_kind")
    # A row with NO aim measurement (``cross_track_deg`` is None) is a
    # connector-adopted vertex: the cone never named the target, the FIELD did,
    # and the row already carries the connector's own traced polyline in
    # ``arc_points``. That arc IS the refinement -- Step 3 walked it on the
    # gradient, which is exactly what level 1 is trying to find here, and
    # re-tracing from the port stalls on this dataset (measured on arwen atom 9:
    # SAD_1754[0]->E-MIN_MC4 and SAD_8294[1]->E-MIN_MC4 both come back
    # ``no_meet:stalled`` and fall back to the great circle the operator
    # reported as "a great arc"). Adopt the connector's path. A connector whose
    # own method was ``geodesic`` carried a straight chord, so it keeps
    # ``method="geodesic"`` with a status that marks it a fallback, not a
    # gate-pass.
    if not aim_measured:
        arc = _get(branch, "arc_points", ()) or ()
        if len(arc) >= 2:
            connector_method = str(_get(branch, "connector_method", "") or "")
            return result(
                method="traced" if connector_method == "gradient" else "geodesic",
                points=tuple(tuple(float(c) for c in p) for p in arc),
                status="connector",
            )
    # The gate. A seed that already aims at its target needs no field at all, and
    # saying so is the finding: on the test dataset this is every ascent branch.
    # An unmeasured aim with no connector arc to adopt falls through it: there is
    # no evidence the great circle is right, so the row traces like any
    # off-target seed.
    if aim_measured and abs(aim) <= aim_gate_deg:
        return geodesic_result("geodesic")

    # A descent drains to a minimum, so it follows -grad from the saddle; an
    # ascent climbs, so it follows +grad.
    saddle_ascends = kind == "ascent"
    start_a = saddle_start_unit if saddle_start_unit is not None else saddle_unit
    start_b = target_start_unit if target_start_unit is not None else target_unit
    # The target-side leg is seeded out of the core: a leg started at a CP's
    # centre has no gradient to read there, so it follows the geodesic toward the
    # saddle until the field stops being degenerate. The seed is the SADDLE itself
    # -- the leg re-aims at it every step, so the seeded arc is the great circle
    # out of the centre.
    leg, status, steps = _trace_leg(
        start_a,
        f,
        step_rad,
        _LEG_BUDGET_PITCH * step_rad,
        ascend=saddle_ascends,
        span=span,
        stop_at=target_unit,
        stop_within_rad=target_within_rad + arrival_margin_rad,
    )
    if status == "arrived":
        pts = tuple(_emit(p, radius, center) for p in leg)
        close = _geodesic_points(leg[-1], target_unit, step_rad, radius, center)
        # The drawn path runs centre -> port -> ... -> port -> centre, so the
        # connection stays attached to the CP the table names.
        head = _geodesic_points(saddle_unit, start_a, step_rad, radius, center)
        pts = head[:-1] + pts + close[1:]
        return result(
            method="traced",
            points=pts,
            status="arrived",
            n_steps=steps,
            gap_deg=math.degrees(angular_distance(leg[-1], target_unit)),
        )

    # The target side: the OPPOSITE polarity, because that is where this
    # connection's gradient is prominent. A minimum's well drains uphill toward
    # the saddle; a maximum's slope descends downhill toward it.
    leg_b, status_b, steps_b = _trace_leg(
        start_b,
        f,
        step_rad,
        _LEG_BUDGET_PITCH * step_rad,
        ascend=not saddle_ascends,
        span=span,
        stop_at=saddle_unit,
        stop_within_rad=saddle_within_rad,
        seed_toward=saddle_unit,
        seed_until_rad=target_seed_rad,
    )
    if status_b == "arrived":
        pts_a = tuple(_emit(p, radius, center) for p in leg)
        pts_b = tuple(_emit(p, radius, center) for p in reversed(leg_b))
        head = _geodesic_points(saddle_unit, start_a, step_rad, radius, center)
        tail = _geodesic_points(start_b, target_unit, step_rad, radius, center)
        return result(
            method="traced_from_target",
            points=head[:-1] + pts_a + pts_b[1:] + tail[1:],
            status="arrived",
            n_steps=steps + steps_b,
            gap_deg=math.degrees(angular_distance(leg[-1], leg_b[-1])),
        )

    # Neither side reached the other. Step both together and look for the
    # operator's condition: the tips AIMING AT EACH OTHER, which is stronger than
    # proximity -- two paths can pass close while flowing apart.
    a = start_a
    b = start_b
    path_a: list[npt.NDArray[np.float64]] = [a]
    path_b: list[npt.NDArray[np.float64]] = [b]
    travelled = 0.0
    steps = 0
    budget = _LEG_BUDGET_PITCH * step_rad
    while travelled < budget:
        ga = _surface_gradient(a, f, step_rad)
        # The target tip is seeded out of the core exactly as its solo leg is: it
        # follows the geodesic from the target centre toward the saddle, and the
        # polarity flip does not apply to a seeded heading because a seed is a
        # direction of travel, not a gradient. The SADDLE tip starts on its port,
        # outside the core, so it reads the field from the first step.
        seeded_b = travelled < target_seed_rad
        gb = None if seeded_b else _surface_gradient(b, f, step_rad)
        hb = (
            unit(tangent_project(saddle_unit - b, b))
            if seeded_b
            else (None if gb is None else (gb if not saddle_ascends else -gb))
        )
        if ga is None or hb is None:
            break
        ha = ga if saddle_ascends else -ga
        aim_ab = _aim_angle(a, ha, b)
        aim_ba = _aim_angle(b, hb, a)
        if aim_ab <= meeting_tol_deg and aim_ba <= meeting_tol_deg:
            pts_a = tuple(_emit(p, radius, center) for p in path_a)
            pts_b = tuple(_emit(p, radius, center) for p in reversed(path_b))
            bridge = _geodesic_points(a, b, step_rad, radius, center)
            head = _geodesic_points(saddle_unit, start_a, step_rad, radius, center)
            tail = _geodesic_points(start_b, target_unit, step_rad, radius, center)
            return result(
                method="met",
                points=head[:-1] + pts_a + bridge[1:-1] + pts_b[1:] + tail[1:],
                status="met",
                meeting_deg=max(aim_ab, aim_ba),
                gap_deg=math.degrees(angular_distance(a, b)),
                n_steps=steps,
            )
        na = _step(a, ha, step_rad)
        nb = _step(b, hb, step_rad)
        # Same orbit guard as a single leg: a tip that returns to ground it has
        # already covered will never meet the other one.
        if any(angular_distance(na, s) <= _ORBIT_TOLERANCE_RAD for s in path_a[:-1]):
            break
        if any(angular_distance(nb, s) <= _ORBIT_TOLERANCE_RAD for s in path_b[:-1]):
            break
        a, b = na, nb
        path_a.append(a)
        path_b.append(b)
        travelled += 2.0 * step_rad
        steps += 2

    # Nothing met. The great circle is kept: refinement must never LOSE a
    # connection, and the reason is in ``status`` for the card to name.
    return geodesic_result(f"no_meet:{status}/{status_b}")


def _get(row: Any, key: str, default: Any = None) -> Any:
    """Read a field from an object or a dict, so both row shapes work."""
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def refine_connections(
    branches: Sequence[Any],
    *,
    positions_by_id: Mapping[str, Sequence[float]],
    mesh_pts: npt.NDArray[np.float64],
    f_vals: npt.NDArray[np.float64],
    sphere_radius: float,
    delta_theta_mesh_rad: float,
    center: tuple[float, float, float] | None = None,
    find_k_nearest: KNearestFinder = None,
    aim_gate_deg: float = AIM_GATE_DEG,
    meeting_tol_deg: float = MEETING_TOL_DEG,
    kinds: Sequence[str] = ("ascent", "descent"),
    ports: Mapping[tuple[str, str, int], Sequence[float]] | None = None,
    radii_by_id: Mapping[str, float] | None = None,
    arrival_margin_pitch: float = ARRIVAL_MARGIN_PITCH,
) -> list[RefinedConnection]:
    """Refine a whole vertex-target table, one connection at a time.

    Args:
        branches: The vertex-target rows, in any order.
        positions_by_id: ``id -> world-frame position`` for every saddle and
            target named by ``branches``. The caller already has this -- it is the
            CP table the viewer draws -- and taking it as a map keeps this module
            free of the data model.
        mesh_pts: (N, 3) mesh vertices, centred frame.
        f_vals: (N,) field values on those vertices.
        sphere_radius: Atom sphere radius.
        delta_theta_mesh_rad: Intrinsic angular mesh pitch, used as the step.
        center: World-frame nucleus. None means the frames coincide.
        find_k_nearest: Spatial index over ``mesh_pts``. Strongly recommended:
            without it every sample scans all N vertices.
        aim_gate_deg: The gate threshold.
        meeting_tol_deg: The mutual-aim tolerance.
        kinds: Refine only these kinds. The two groups the operator asked for --
            maximum boundaries (``"descent"``) and minimum boundaries
            (``"ascent"``) -- are independent calls.
        ports: ``(saddle_id, kind, branch_index) -> world-frame launch position``,
            the Step 2 launch seeds. A saddle-side leg starts HERE, outside the
            saddle's degenerate core; without it the leg starts at the centre and
            has no gradient to follow.
        radii_by_id: ``id -> excision-boundary angular radius`` in radians. It is
            the arrival disc for both legs and the arc over which the target-side
            leg is seeded out of its centre's degenerate core. A missing id means a
            point target.
        arrival_margin_pitch: How far outside a target's excision boundary the
            saddle-side leg stops, in mesh pitches. See
            :data:`ARRIVAL_MARGIN_PITCH`, whose measurement is the whole argument.

    Returns:
        One :class:`RefinedConnection` per branch that has both endpoints, in
        input order. A branch whose saddle or target is not in
        ``positions_by_id`` is SKIPPED, not guessed at, and the count is in the
        summary as ``n_skipped``.
    """
    step_rad = delta_theta_mesh_rad
    wanted = set(kinds)
    field_span = float(np.max(f_vals) - np.min(f_vals)) if len(f_vals) else 0.0

    def sampler(p_unit: npt.NDArray[np.float64]) -> float:
        q = np.array(
            [
                [
                    p_unit[0] * sphere_radius,
                    p_unit[1] * sphere_radius,
                    p_unit[2] * sphere_radius,
                ]
            ],
            dtype=np.float64,
        )
        if find_k_nearest is not None:
            return float(
                interpolate_scalar_at_points_local(q, mesh_pts, f_vals, find_k_nearest)[
                    0
                ]
            )
        return float(interpolate_scalar_at_points(q, mesh_pts, f_vals)[0])

    def to_local_opt(arr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return arr if center is None else np.asarray(to_local(arr, center))

    def centred(id_: str) -> npt.NDArray[np.float64] | None:
        pos = positions_by_id.get(id_)
        if pos is None:
            return None
        return unit(to_local_opt(_arr_of(pos)))

    def port_of(
        saddle_id: str, kind: str, branch_index: int
    ) -> npt.NDArray[np.float64] | None:
        if ports is None:
            return None
        pos = ports.get((saddle_id, kind, branch_index))
        return unit(to_local_opt(_arr_of(pos))) if pos is not None else None

    out: list[RefinedConnection] = []
    for branch in branches:
        kind = str(_get(branch, "kind", ""))
        if kind not in wanted:
            continue
        saddle_id = str(_get(branch, "saddle_id", ""))
        target_id = str(_get(branch, "target_id", "") or "")
        if not target_id:
            continue
        saddle_unit = centred(saddle_id)
        target_unit = centred(target_id)
        if saddle_unit is None or target_unit is None:
            continue
        branch_index = int(_get(branch, "branch_index", 0) or 0)
        target_radius = float((radii_by_id or {}).get(target_id, 0.0))
        out.append(
            refine_connection(
                branch,
                saddle_unit=saddle_unit,
                target_unit=target_unit,
                f=sampler,
                step_rad=step_rad,
                radius=sphere_radius,
                center=center,
                aim_gate_deg=aim_gate_deg,
                meeting_tol_deg=meeting_tol_deg,
                span=field_span,
                saddle_start_unit=port_of(saddle_id, kind, branch_index),
                # The target-side leg starts at the target's CENTRE, not a point on
                # its excision boundary: the boundary is a fitted circle, so a port
                # depends on the direction of arrival and two connections sharing a
                # CP arrive at crossed bearings. The centre is the one point every
                # direction agrees on, and the leg is seeded out of the core.
                target_start_unit=target_unit,
                saddle_within_rad=float((radii_by_id or {}).get(saddle_id, 0.0)),
                target_within_rad=target_radius,
                arrival_margin_rad=arrival_margin_pitch * step_rad,
                # Seed for the whole excision radius: the field is degenerate
                # inside it, so the leg follows the geodesic out of the centre
                # until there is a gradient worth reading.
                target_seed_rad=target_radius,
            )
        )
    return out


def _arr_of(pos: Sequence[float]) -> npt.NDArray[np.float64]:
    """A position as a float64 (3,) array."""
    return np.asarray(pos, dtype=np.float64)


def summarize_refined(
    refined: Sequence[RefinedConnection],
    *,
    n_branches: int | None = None,
) -> dict[str, Any]:
    """Summarise a refinement pass, with the warnings the card shows.

    The key set exists BEFORE anything is measured, so a template can bind to
    every field on a snapshot where the pass never ran -- the failure the
    template-state guards exist to catch.

    Args:
        refined: The refined connections.
        n_branches: Branches offered, for ``n_skipped``. None uses the result
            count, which makes the skip count zero.

    Returns:
        JSON-safe dict: the per-method counts, the curvature statistics, the
        worst closing leg, and ``warnings``.
    """
    by_method = {m: 0 for m in METHODS}
    for r in refined:
        by_method[r.method] = by_method.get(r.method, 0) + 1
    traced = [r for r in refined if r.is_traced]
    ratios = sorted(r.curvature_ratio for r in traced)
    gaps = sorted((r.gap_deg for r in refined), reverse=True)
    unrefined = [r for r in refined if r.method == "unrefined"]
    warnings: list[str] = []
    if unrefined:
        warnings.append(
            f"{len(unrefined)} connection(s) could not be refined and are drawn "
            "as great circles: "
            + ", ".join(
                f"{r.saddle_id}[{r.branch_index}]->{r.target_id} ({r.status})"
                for r in unrefined[:8]
            )
            + (f" ... {len(unrefined) - 8} more" if len(unrefined) > 8 else "")
        )
    met = [r for r in refined if r.method == "met"]
    if met:
        worst = max(met, key=lambda r: r.gap_deg)
        warnings.append(
            f"{len(met)} connection(s) met between the two ends and are closed "
            f"with a great circle; the longest closing leg is "
            f"{worst.gap_deg:.1f} deg ({worst.saddle_id}[{worst.branch_index}]"
            f"->{worst.target_id})"
        )
    # The fallbacks. These are the connections the FIELD refused: the seed aimed
    # off-target, both legs were traced, neither arrived and the tips never met,
    # so a great circle is drawn in the field's place. They are NOT the gate's
    # geodesics (those aimed true and are drawn on purpose), and until now they
    # were the one verdict with no warning -- `unrefined` warns, `met` warns, and
    # a no_meet connection simply vanished from the screen when the fallback
    # switch was off. On arwen.plt atom 4 that hid 4 of 24 descent connections,
    # and the operator's words were "the boundaries are incomplete".
    fallbacks = [r for r in refined if r.is_geodesic_fallback]
    if fallbacks:
        warnings.append(
            f"{len(fallbacks)} connection(s) could NOT be traced and are drawn as "
            "great circles ONLY (hidden when great-circle fallbacks are off): "
            + ", ".join(
                f"{r.saddle_id}[{r.branch_index}]->{r.target_id} ({r.status})"
                for r in fallbacks[:8]
            )
            + (f" ... {len(fallbacks) - 8} more" if len(fallbacks) > 8 else "")
        )
    return {
        "on": True,
        "n_refined": len(refined),
        "n_branches": len(refined) if n_branches is None else n_branches,
        "n_skipped": (0 if n_branches is None else n_branches - len(refined)),
        **{f"n_{m}": c for m, c in by_method.items()},
        "aim_gate_deg": AIM_GATE_DEG,
        "meeting_tol_deg": MEETING_TOL_DEG,
        "median_curvature_ratio": ratios[len(ratios) // 2] if ratios else 1.0,
        "max_curvature_ratio": ratios[-1] if ratios else 1.0,
        "max_gap_deg": gaps[0] if gaps else 0.0,
        "n_geodesic_gate": sum(
            1 for r in refined if r.method == "geodesic" and not r.is_geodesic_fallback
        ),
        "n_geodesic_fallback": len([r for r in refined if r.is_geodesic_fallback]),
        "fallback_labels": [r.label for r in refined if r.is_geodesic_fallback],
        "warnings": warnings,
    }


#: The two sources a drawn boundary segment can come from.
SEGMENT_FIELD = "field"
SEGMENT_CONNECTOR = "connector"


def boundary_segment_source(conn: RefinedConnection) -> str:
    """Who drew this segment: the field, or the connector?

    The rule the operator asked for, verbatim: "the purpose of refining is to
    improve on the basic connectors. If neither level of refinement is successful
    then the boundary should default back to the connector as the link ... use the
    gold color of the connector to indicate that segment failed refinement. But I
    need a full boundary."

    So the boundary is ALWAYS complete -- every matrix connection is drawn, at
    every level -- and the hue carries the verdict:

    * :data:`SEGMENT_FIELD` -- the field carried it: ``traced``,
      ``traced_from_target``, or ``met``. Drawn in the group's own colour.
    * :data:`SEGMENT_CONNECTOR` -- the CONNECTOR is the link: the seed aimed true
      and the great circle IS the connection (``geodesic`` with the gate's status),
      the field refused (``geodesic`` with any other status), or nothing worked
      (``unrefined``). Drawn in the connector's gold.

    Note that this is NOT ``is_geodesic_fallback``. A gate-passed geodesic is not
    a failure -- it is the best answer available, and it is the connector -- so it
    is gold too, and the group's hue comes to mean exactly one thing: the field
    carried this segment.

    Args:
        conn: One refined connection.

    Returns:
        :data:`SEGMENT_FIELD` or :data:`SEGMENT_CONNECTOR`.
    """
    return SEGMENT_FIELD if conn.is_traced else SEGMENT_CONNECTOR


def refinement_coverage(
    refined: Sequence[RefinedConnection],
    *,
    edges: Sequence[Any],
) -> dict[str, Any]:
    """Check the refined paths against the CONNECTION MATRIX.

    Step 3's ring chaining is checked against the matrix: every connection must
    appear in a ring, and the ones that do not are named. Step 4 had no such
    check, and that is the asymmetry the operator found -- "when I look at Show
    all maximum connections the graph is complete ... however when I look at
    refine maximum boundaries the boundaries are incomplete".

    The two views are complete in different senses, and only one of them is
    checked. "Show all connections" draws the matrix, so it is complete by
    construction. Refinement takes each matrix ``1`` as given and asks the FIELD
    where the separatrix goes; when the field refuses, the connection is drawn as
    a great circle, and with the fallback switch off it is drawn at all. So the
    refined view can be a strict subset of a matrix that the other switch just
    showed in full, and nothing said so.

    This is that check. It answers, for one polarity:

    * how many matrix connections have NO refined row at all (a branch whose
      saddle or target was missing from the CP table -- a skip, not a failure);
    * how many are drawn only as a great circle because the field refused, i.e.
      are INVISIBLE while great-circle fallbacks are off;
    * how many are closed by a straight bridge longer than ``bridge_warn_deg``,
      which is a connection the field met in name and not in fact;
    * which TARGETS have no connection that the field actually traced.

    Args:
        refined: The refined connections of one kind.
        edges: The matrix for that kind, as
            :func:`connection_loops.connection_edges` returns it.

    Returns:
        JSON-safe dict: ``n_connections``, ``n_refined``, ``n_skipped``,
        ``missing_labels``, ``n_traced_or_met``, ``n_geodesic_gate``,
        ``n_geodesic_fallback``, ``n_bridge_long``, ``bridge_labels``,
        ``n_connector_segments``, ``n_invisible_without_fallbacks``,
        ``invisible_labels``,
        ``targets_total``, ``targets_traced``, ``targets_untraced``.
    """
    by_label = {c.label: c for c in refined}
    edge_labels = {getattr(e, "edge_id", "") for e in edges}
    missing: list[str] = []
    endpoint_mismatches: list[str] = []
    traced_targets: set[str] = set()
    fallback: list[str] = []
    long_bridge: list[str] = []
    targets: set[str] = set()
    n_gate = 0
    for e in edges:
        label = getattr(e, "edge_id", "")
        saddle = str(getattr(e, "saddle_id", ""))
        target = str(getattr(e, "target_id", ""))
        targets.add(target)
        conn = by_label.get(label)
        if conn is None:
            missing.append(label)
            continue
        if conn.saddle_id != saddle or conn.target_id != target:
            endpoint_mismatches.append(label)
        if conn.is_traced:
            traced_targets.add(target)
        if conn.is_geodesic_fallback:
            fallback.append(label)
        elif conn.method == "geodesic":
            n_gate += 1
        if conn.method == "met" and conn.gap_deg > BRIDGE_WARN_DEG:
            long_bridge.append(label)
    extra_labels = sorted(c.label for c in refined if c.label not in edge_labels)
    one_to_one = (
        len(edges) == len(refined)
        and not missing
        and not extra_labels
        and not endpoint_mismatches
    )
    return {
        "n_connections": len(edges),
        "n_refined": len(refined),
        "n_skipped": len(missing),
        "missing_labels": missing,
        "extra_labels": extra_labels,
        "endpoint_mismatches": endpoint_mismatches,
        "one_to_one": one_to_one,
        # NOT the same as summarize_refined's ``n_traced``, which counts the
        # ``traced`` method only. This counts is_traced -- anything the field drew
        # any part of, ``met`` included -- because the question here is "is this
        # target covered by a path the field carried", and a meeting covers it.
        "n_traced_or_met": sum(1 for c in refined if c.is_traced),
        "n_geodesic_gate": n_gate,
        "n_geodesic_fallback": len(fallback),
        "n_bridge_long": len(long_bridge),
        "bridge_labels": long_bridge,
        # What the DRAWN boundary is made of. Every matrix connection is drawn, so
        # this is the gold/field split the operator reads on screen: a segment is
        # the CONNECTOR (gate-passed or refused) or the field carried it.
        "n_connector_segments": n_gate + len(fallback),
        "n_invisible_without_fallbacks": len(fallback),
        "invisible_labels": fallback,
        "targets_total": len(targets),
        "targets_traced": len(traced_targets),
        "targets_untraced": sorted(targets - traced_targets),
    }
