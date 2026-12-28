"""Basin Vertex Targeting Subroutine for gba_topology2 (Basin Locator Step 4).

What this decides
-----------------
A saddle's launch seeds (Step 2) each point somewhere: an ascent branch points
at a hill, a descent branch at a valley. Step 3 asks a question about the
*ray* -- which critical point's excision disc the great circle enters first --
and it is happy to answer "none" (``occluded`` / ``no_target``). This step asks
the question the operator asks when they click a saddle: **which extremum is
this branch a vertex of?** For every launch branch it designates the nearest
same-polarity extremum lying in the general direction the seed specifies: a
MAXIMUM for each ascent branch, a MINIMUM for each descent branch. A simple
saddle (k = 2) therefore gets two maximum targets and two minimum targets, a
monkey saddle (k = 3) three and three.

The two parameters
------------------
Two numbers describe every candidate, and the request is explicit that the
first is the principal determinant:

``distance_deg``
    The great-circle distance from the SADDLE to the candidate. The candidates
    are pooled by this: the ``POOL_SIZE`` nearest minima (for a descent branch)
    or maxima (for an ascent branch).

``cross_track_deg``
    The closest approach of the candidate to the GREAT ARC the launch seed
    defines -- the latitude out of the branch's own great circle, from
    :func:`gba_topology2.src.max_connection.target_frame_angles`. Zero means
    the seed points straight at it.

The rule, in order
------------------
1. Pool the ``POOL_SIZE`` nearest same-polarity extrema that lie OUTSIDE the
   saddle's own excision boundary and inside the branch's forward cone
   (``DIRECTION_CONE_DEG``), the cone being measured at the SADDLE CENTRE. The
   direction gate is what makes this "the nearest minimum IN THAT DIRECTION"
   rather than "the nearest minimum".
2. **Distance decides.** If the nearest candidate beats the runner-up by at
   least ``TIE_MARGIN_DEG``, it is the target: ``status="unique"``,
   ``decider="distance"``. On a clean field this is the whole rule -- the
   expectation is two close minima (maxima) and a clear gap to the rest.
3. **Separation decides the tie.** When the two nearest are within
   ``TIE_MARGIN_DEG`` of each other, the pool tied on distance is re-ranked by
   ``abs(cross_track_deg)``: the candidate the seed actually points at wins.
   ``status="tie_broken"``.
4. If the tied candidates are ALSO indistinguishable in separation (within
   ``SEPARATION_EPS_DEG``), the winner is still returned -- deterministically,
   by id -- but flagged ``status="ambiguous"``, because a target the rule had
   to break a tie on is a target the field did not resolve. The viewer draws
   those dim and the card counts them.
5. CONNECTOR ADOPTION (optional, when ``connectors`` is supplied). A branch the
   cone leaves ``"no_target"`` adopts the target of the Step 3 connector for the
   SAME ``(saddle_id, branch_index, kind)`` when that connector is
   ``"connected"``: ``status="connector"``, ``decider="connector"``. The
   connector is the field's own verdict -- a gradient path that arrived -- and
   the cone around the straight seed ray is the weaker evidence. Measured on
   ``arwen_atom9_20261214T042508Z_params.json``: ``SAD_8294`` descent branch 1
   was ``gate="behind"`` for the ray, the Step 3 gradient fall reached
   ``E-MIN_MC4``, and the vertex table -- reading nothing from Step 3 -- drew
   nothing. The adoption is recorded under its own status so the card can show
   which vertices the cone designated and which the field did.

The alternation check
---------------------
Distance alone can hand a saddle two branches of the same kind next to each
other around the saddle. The separatrices leave a saddle in cyclic order, so
walking around it the paths must read ascent, descent, ascent, descent. After
the distance-only assignment each saddle is tested: order its branches by the
bearing of their TARGET from the saddle centre and check that no two neighbours
share a kind. A saddle that passes is left alone.

A saddle that fails is repaired in three steps. First, the branch whose target
deviates most from its own launch port is dropped -- the deviation is the angle
at the saddle centre between the port's bearing and the target's bearing.
Second, the remaining targets are re-paired to the remaining ports of their own
kind by closest alignment, which leaves exactly one port unpaired. Third, a
cone centred on that unpaired port is searched for the nearest extremum of the
right polarity. The search is not restricted to the separation matrix's
candidate set and does not enforce uniqueness: a target may already belong to
another saddle, and in the rare case where both branches of a kind wrap the
sphere it may be the target of the saddle's own other branch. A repaired row
carries ``status="repaired"`` and ``decider="alternation"``.

Measured on ``CH3Cl_Oh_5K_atom5_20261224T190834Z_params.json``: 1 of 12 saddles
fails (``SAD_4138``, whose descent branches both pointed at minima on the same
side); the repair drops ``E-MIN_MC7`` and recovers ``MIN_4704`` for descent 1.

Why the cone is an angle in the tangent plane, not a latitude
-------------------------------------------------------------
The gate is :func:`gba_topology2.src.max_connection.bearing_angle`: the angle AT
THE SADDLE CENTRE between the branch's initial direction and the great circle
that runs to the candidate. The obvious quantity -- the cross-track, the
candidate's latitude out of the branch's great circle -- is not that angle, and
the difference is what broke the index -3 saddle.

A latitude gate is a slab around the branch's great circle, and a slab has no
opinion about how far along the circle a candidate sits. In the centred frame a
target at distance ``d`` and bearing ``b`` has ``sin(latitude) = sin(d) sin(b)``,
so the latitude of a fixed bearing GROWS with distance and saturates at 90 deg.
At a k = 4 saddle (index -3, a monkey saddle merged with a regular one) the four
ascent ports are 90 deg apart and the four maxima ahead of them are equidistant
by symmetry. The maximum straight ahead of port ``i + 1`` is 90 deg of bearing
from port ``i`` and 45 deg of distance from the centre, so its latitude is
exactly 45 deg: it walks through a 45 deg latitude gate, ties with that port's
own maximum on distance (inside the 2 deg tie margin), and the separation
tie-break is a mirror-symmetric tie that the id order decides. Two branches end
up naming the same maximum, two name nothing, and the basin ring that needs all
four separatrices loses them.

Measured on ``Pd_06_10k_-3saddle_params.json``, ``E-SAD_MS25`` ascent branch 1:
the chosen candidate ``MAX_440`` had cross-track 44.98 deg and a bearing of
87.89 deg -- dead abeam -- while the correct target ``E-MAX_MC31`` sat at
cross-track -0.33 deg and bearing 0.45 deg, in the pool and beaten on distance
by 2.2 deg. The bearing gate refuses the abeam candidate, every branch of every
cross saddle designates its own extremum, and the descent graph tiles all 12
maxima with no open walks.

The latitude is still recorded (``cross_track_deg``) and is still the tie-break
metric, because on a tie the two candidates are at the same distance and there
latitude and bearing rank them the same way.

Why the cone is measured at the centre, not at the port
-------------------------------------------------------
Step 3 must launch from the port: it walks a ray OUTWARD and may not re-enter
the saddle's own degenerate core, so its origin has to sit on the boundary.
This step measures proximity and aim FROM THE SADDLE, so the bearing the seed
"specifies" is the bearing of the launch arc read at the centre. Anchoring the
cone at the port puts its origin as far out as the excision ring -- 20.5 deg
for the 17-member Saddle Corridor that reduces to ``E-SAD_MS7`` in
``Pd_06_10K_atom1_params.json`` -- and then ``along > 0`` rejects every
neighbour nearer than that, which is exactly how MC71 (pool id ``MIN_489``,
16.48 deg away and dead on the arc at -0.68 deg cross-track) lost to MC35
(58.57 deg away, 37.42 deg off the arc). The two gates are the same great
circle re-anchored: cross-track is IDENTICAL under both origins, so only the
forward test changes. The bearing is NOT identical under both origins -- it is
the angle at the origin, and re-anchoring moves the origin -- which is the
point: the direction the seed specifies is the direction the branch leaves the
SADDLE, so the angle belongs at the centre.

The core exclusion that ``along > 0`` was also providing is kept, and made
honest: a candidate is excluded when it lies inside the saddle's excision
boundary IN THE DIRECTION OF THAT CANDIDATE. The directional radius is the
point -- ``E-SAD_MS7`` has a circumscribed ring radius of 20.52 deg but a
boundary only 4.41 deg wide toward MC71, because the corridor is a 20.52 x 3.32
deg ellipse. A bounding circle over-rejects by 16 deg; the fitted ellipse
admits the legitimate neighbour and still rejects the degenerate core. That
radius is clamped to the seed's ring radius, because the port lies exactly on
that ring: a candidate at or beyond it is outside the saddle's own substrate by
construction, and the clamp is a ``min``, so it can only shrink the exclusion.

Why the ray is the branch's, not a fresh one
--------------------------------------------
The great arc is :func:`gba_topology2.src.max_connection.connection_ray` in
``"chord"`` mode: the geodesic that leaves the saddle centre through the branch's
port on the excision boundary, i.e. the SAME great circle Step 3 walks in
``"port_tangent"`` mode, re-anchored at the centre. Two steps measuring the same
seed must measure it in the same direction, or a branch can be "pointing at" one
minimum for the boundary and a different one for the vertex -- and because the
circle is shared, ``cross_track_deg`` is identical under both modes.
``"chord"`` is the same function, the same port and the same tangent convention,
so the direction is not a new invention; only the origin is.

Why there is no occlusion test
------------------------------
Step 3 owns occlusion, and occlusion is the wrong filter here: a minimum
sitting between a descent branch and a distant maximum is not an obstacle to a
vertex, it is the nearer vertex. This step answers "what is the nearest
extremum this seed points at", so it measures and does not block.

Frame contract
--------------
Seeds are in the CENTRED atom frame (see :mod:`gba_topology2.src.saddle_launch`);
the target pool is in whatever frame the caller's positions are in (the viewer
passes world-frame basin centers, exactly as it does to Step 3). ``center``
maps the pool into the centred frame, and the emitted arcs come back in the
caller's frame on the sphere -- ready for
:func:`gba_topology2.src.sphere_viewer._append_lifted_arc`.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from gba_topology2.src.arc_crossings import Arc, find_crossings
from gba_topology2.src.excision_boundary import KNearestFinder
from gba_topology2.src.max_connection import (
    ARC_SAMPLES,
    ConnectionRay,
    ConnectionTarget,
    MaxConnection,
    MinConnection,
    bearing_angle,
    connection_ray,
    directional_support_radius,
    disc_entry_angle,
    target_frame_angles,
)
from gba_topology2.src.saddle_launch import LaunchBranch, SaddleLaunchSeed
from gba_topology2.src.separation_matrix import (
    SeparationMatrix,
    build_separation_matrix,
)
from gba_topology2.src.separatrix_tracer import (
    ExcisionRegion,
    trace_downhill,
    trace_uphill,
)
from gba_topology2.src.sphere_frame import (
    angular_distance,
    radial_offset,
    rotate_towards,
    tangent_project,
    to_global,
    to_local,
    unit,
)

__all__ = [
    "BAD_ANGLE_DEG",
    "DIRECTION_CONE_DEG",
    "POOL_SIZE",
    "SEPARATION_EPS_DEG",
    "TIE_MARGIN_DEG",
    "VERTEX_STATUSES",
    "VertexCandidate",
    "VertexTarget",
    "branch_port_azimuth_deg",
    "connection_direction",
    "designate_basin_vertices",
    "prepare_vertex_pool",
    "rank_branch_targets",
    "summarize_vertex_targets",
    "vertex_target_from_state_dict",
    "vertex_target_to_state_dict",
]

# How many of the nearest same-polarity extrema are pooled per branch. The
# operator's number ("the first four or so"), and deliberately a module
# constant rather than a slider: the basin's vertices are a property of the
# field, and a topology that moves when a slider moves cannot be diagnosed
# from a saved snapshot. Same reasoning as the excision ring geometry in
# ``excision_launch_seeds`` and the arc cap in ``max_connection.MAX_ARC_DEG``.
POOL_SIZE = 4

# The gap, in degrees of saddle-to-candidate distance, that makes a nearest
# candidate a DECISION rather than a coin flip. Deliberately small: the clean
# cases on a real field separate by tens of degrees, so this only fires on a
# genuine tie.
TIE_MARGIN_DEG = 2.0

# Two tied candidates whose separations from the launch great arc differ by
# less than this are not separable by separation either, and the target is
# reported ambiguous.
SEPARATION_EPS_DEG = 0.05

# "In the general direction specified by the launch seed." Generous on purpose:
# the cone is measured at the saddle centre, and a legitimate branch whose
# target sits well off the great circle is exactly the case the operator wants
# resolved. The gate exists to stop a branch claiming the nearest extremum
# BEHIND it, not to reject wide angles.
#
# The half-angle is a BEARING (the angle in the tangent plane at the saddle),
# not a cross-track latitude. See :func:`_score_candidates` for why the
# latitude version collapses a k = 4 saddle's basin ring.
#
# 45 deg is not a number chosen for comfort. On Pd_06 the MS7 corridor's
# descent#0 admits MC71 at -0.68 deg cross-track (16.48 deg, the target) and
# MC35 at +37.42 (58.57 deg, pooled and beaten on distance by 42 deg); the
# widest candidate the gate keeps anywhere on that branch is MIN_9588 at
# -42.06. Tightening this constant below ~37.5 deg drops MC35 from the pool
# entirely -- defensible, and it does not change the target -- while widening
# it past 42 deg starts admitting extrema the branch does not point at.
#
# The bearing version has its own floor, and it is set by the geometry of a
# high-order saddle rather than by one dataset: a k-fold saddle's ports are
# 360/k deg apart, so the gate must stay at least 180/k deg wide for the branch
# at port i to see the extremum straight ahead of port i+1. At k = 4 that floor
# is 45 deg, at k = 3 it is 60 deg. A cone narrower than the floor is not
# "stricter", it is blind: the branch keeps only the extrema on its own
# meridian, and a saddle whose neighbours sit between the ports designates
# nothing. Re-measure both Pd systems before changing it.
DIRECTION_CONE_DEG = 45.0

# Maximum allowed saddle-centre bearing (degrees) between a launch seed's
# direction and the great circle to its distance-only target before the target
# is rejected as off-angle and resolved by gradient tracing.
BAD_ANGLE_DEG = 45.0


# The verdicts a branch can receive, in decreasing order of confidence.
# "connector" sits above "no_target" because it is a target the FIELD resolved
# (the Step 3 gradient path arrived); the cone's silence is the absence of the
# cone's own evidence, not a finding against the connector.
VERTEX_STATUSES: tuple[str, ...] = (
    "unique",
    "tie_broken",
    "ambiguous",
    "repaired",
    "gradient",
    "connector",
    "no_target",
)

# Branch kind -> the polarity of the extremum it targets. Ascent climbs to a
# maximum, descent drains to a minimum; there is no third case.
_TARGET_POLARITY: dict[str, str] = {"ascent": "maximum", "descent": "minimum"}

# Which determinant named the target.
_DECIDER_DISTANCE = "distance"
_DECIDER_SEPARATION = "separation"
_DECIDER_CONNECTOR = "connector"
_DECIDER_ALTERNATION = "alternation"
_DECIDER_GRADIENT = "gradient"


@dataclass(frozen=True)
class VertexCandidate:
    """One same-polarity extremum scored against one launch branch.

    Attributes:
        cp_id: Identifier of the candidate critical point.
        polarity: ``"maximum"`` or ``"minimum"``.
        distance_deg: Great-circle distance saddle-centre to candidate; the
            distance parameter and the pooling key.
        cross_track_deg: Signed latitude of the candidate out of the branch's
            great arc; its absolute value is the separation parameter.
        along_deg: Arc-length along the great arc from the SADDLE CENTRE to the
            candidate's closest point. Always positive -- a candidate behind
            the centre is rejected.
        bearing_deg: Angle at the saddle centre between the branch's initial
            bearing and the great circle to the candidate. This is what the
            direction gate tests, and it is recorded because it is the evidence
            behind a candidate being pooled at all: a candidate abeam the
            saddle has a large bearing and a cross-track that grows with its
            distance, so the two numbers disagree and only the bearing measures
            aim.
        value: Representative scalar field value.
        position_unit: Candidate's unit radial in the CENTRED frame. A row
            rehydrated from a saved snapshot carries the zero vector, because
            the snapshot stores the arc, not the pool geometry.
    """

    cp_id: str
    polarity: str
    distance_deg: float
    cross_track_deg: float
    along_deg: float
    value: float
    position_unit: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bearing_deg: float = 0.0


@dataclass(frozen=True)
class VertexTarget:
    """The extremum one launch branch designates as a basin vertex.

    Attributes:
        saddle_id: Source saddle's seed id.
        branch_index: Index of the branch among branches of its own kind.
        kind: ``"ascent"`` or ``"descent"``.
        polarity: Polarity the branch targets (``"maximum"`` / ``"minimum"``).
        target_id: Designated extremum's id; None when ``status`` is
            ``"no_target"``.
        status: One of :data:`VERTEX_STATUSES`.
        decider: ``"distance"`` / ``"separation"`` / ``"connector"`` -- which
            determinant named the target; empty string when there is no target.
        distance_deg: Saddle-to-target great-circle distance.
        separation_deg: The same angle under the name the basin tables use, so
            a vertex row and a Step 3 connector row read alike.
        cross_track_deg: Target's separation from the launch great arc.
        bearing_deg: The target's BEARING at the saddle centre -- the angle in
            the tangent plane, which is what the direction gate tested. Kept
            beside the cross-track because the two disagree for a candidate that
            is far and abeam, and the card must show which of them decided.
        target_value: Field value at the target.
        runner_up_id: Nearest pooled candidate that was NOT chosen.
        runner_up_distance_deg: Its distance.
        tie_margin_deg: ``runner_up_distance - distance``; the evidence behind
            the ``"unique"`` verdict.
        n_candidates: Size of the pooled set the decision was made from.
        pool: The pooled candidates, ordered by (distance, |cross|, id).
        arc_points: Caller-frame polyline saddle-centre to target-centre; empty
            when there is no target.
        port_azimuth_deg: The branch's launch port bearing at the saddle centre,
            degrees in ``[0, 360)``, measured in the tangent plane from a fixed
            reference. A saddle's branches are the separatrices that leave it in
            cyclic order, and this is the number that records that order: the
            branch index is an enumeration, not a geometry, and the loop finder
            needs the geometry to know which branches are ADJACENT. Empty
            (``None``) for a row rehydrated from a snapshot that predates the
            field, and for a seed whose port is degenerate.
        verified: True when the source seed's ring converged on the fold order
            the reduction reports.
        connector_method: For a ``"connector"`` row, the Step 3 connector's
            method (``"geodesic"`` / ``"gradient"``) -- the evidence behind the
            adoption. Empty on every row the cone decided.
        seed_direction: The launch seed's unit tangent at the saddle
            (``LaunchBranch.tangent_direction``), centred frame. None when the
            row has no target or the seed is degenerate.
        connection_direction: Unit tangent at the saddle along the great circle
            to the target, centred frame. None when the row has no target or
            the geometry is degenerate.
    """

    saddle_id: str
    branch_index: int
    kind: str
    polarity: str
    target_id: str | None
    status: str
    decider: str = ""
    distance_deg: float | None = None
    separation_deg: float | None = None
    cross_track_deg: float | None = None
    bearing_deg: float | None = None
    target_value: float | None = None
    runner_up_id: str | None = None
    runner_up_distance_deg: float | None = None
    tie_margin_deg: float | None = None
    n_candidates: int = 0
    pool: tuple[VertexCandidate, ...] = ()
    arc_points: tuple[tuple[float, float, float], ...] = ()
    port_azimuth_deg: float | None = None
    verified: bool = True
    connector_method: str = ""
    seed_direction: tuple[float, float, float] | None = None
    connection_direction: tuple[float, float, float] | None = None

    @property
    def has_target(self) -> bool:
        """True when a target was designated."""
        return self.target_id is not None


@dataclass(frozen=True)
class _PreparedTarget:
    """A pool entry mapped into the centred unit frame.

    Carries the entry's fitted excision boundary for the same reason
    ``max_connection._prepare_targets`` does: the source saddle's boundary is
    what a candidate must lie outside, and that boundary is an ellipse whose
    width depends on the direction it is read in.

    Attributes:
        cp_id: Identifier.
        polarity: ``"maximum"`` / ``"minimum"`` / ``"saddle"``.
        value: Representative field value.
        position_unit: Unit radial in the centred frame.
        angular_radius_rad: Isotropic boundary radius, the fallback when the
            fitted ellipse has no axis.
        semi_major_rad: Semi-major angular radius of the fitted ellipse.
        semi_minor_rad: Semi-minor angular radius of the fitted ellipse.
        principal_axis_unit: Major-axis direction, centred frame; a zero vector
            means "no axis" and the radius is taken isotropically.
    """

    cp_id: str
    polarity: str
    value: float
    position_unit: npt.NDArray[np.float64]
    angular_radius_rad: float = 0.0
    semi_major_rad: float = 0.0
    semi_minor_rad: float = 0.0
    principal_axis_unit: npt.NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )

    def radius_toward(self, target_unit: npt.NDArray[np.float64]) -> float:
        """Excision-boundary radius in the direction of ``target_unit``.

        Mirrors :meth:`gba_topology2.src.max_connection.ConnectionTarget.radius_toward`:
        isotropic when no axis was fitted, the ellipse's polar radius otherwise.
        """
        if float(np.linalg.norm(self.principal_axis_unit)) <= 1e-12:
            return float(self.angular_radius_rad)
        return directional_support_radius(
            self.position_unit,
            self.semi_major_rad,
            self.semi_minor_rad,
            self.principal_axis_unit,
            target_unit,
        )


def prepare_vertex_pool(
    targets: Sequence[ConnectionTarget],
    center: tuple[float, float, float] | None,
) -> list[_PreparedTarget]:
    """Map the pool into the centred unit frame and order it deterministically.

    Mirrors ``max_connection._prepare_targets``: the same frame convention and
    the same sort by id, so a tie in this step's metrics resolves exactly the
    way Step 3 resolves one.

    Args:
        targets: The pool, in the caller's frame.
        center: World-frame nucleus (None = already centred).

    Returns:
        Entries with unit centred positions, degenerate entries dropped, sorted
        by id.
    """
    prepared: list[_PreparedTarget] = []
    for t in targets:
        pos = np.asarray(t.position, dtype=np.float64)
        local = to_local(pos, center) if center is not None else pos
        u = unit(local)
        if u is None:
            continue
        # A principal axis is a DIRECTION, so it is translation invariant and
        # needs no to_local; it is normalised because radius_toward only tests
        # it for zero length and then projects it.
        axis_unit = unit(np.asarray(t.principal_axis_unit, dtype=np.float64))
        prepared.append(
            _PreparedTarget(
                cp_id=str(t.cp_id),
                polarity=t.polarity,
                value=float(t.value),
                position_unit=u,
                angular_radius_rad=float(t.angular_radius_rad),
                semi_major_rad=float(t.semi_major_rad),
                semi_minor_rad=float(t.semi_minor_rad),
                principal_axis_unit=(
                    np.zeros(3, dtype=np.float64) if axis_unit is None else axis_unit
                ),
            )
        )
    prepared.sort(key=lambda t: t.cp_id)
    return prepared


def _saddle_boundary(
    saddle_id: str,
    seed: SaddleLaunchSeed,
    prepared: Sequence[_PreparedTarget],
    core_radius_deg: float | None = None,
) -> _PreparedTarget:
    """The source saddle's own excision boundary, for the core exclusion.

    Resolution order, most to least trusted:

    1. ``core_radius_deg``, when the caller supplies one. It is isotropic, which
       is the conservative choice -- it can only shrink the reach, never widen
       it, so a caller can never admit a candidate the pool's fitted ellipse
       would have excluded.
    2. The saddle's pool entry, which carries the fitted ellipse Step 3 tests
       (``build_connection_pool`` fills it from ``disc_by_vertex`` /
       ``disc_by_id``).
    3. The isotropic ring radius the seed itself records -- the substrate its
       branches were read from. This is what a raw seed hidden by the reduction
       has, since it never entered the pool.

    Whatever the source, the radius is clamped to ``seed.ring_radius_rad``: the
    port sits exactly ON that ring, so a candidate at or beyond it is outside
    the saddle's own substrate by construction and can never be its degenerate
    core. The clamp is a ``min``, so it only ever SHRINKS the exclusion -- the
    MS7 fix (directional 4.41 deg against a 20.52 deg ring) is untouched -- and
    it is what keeps a degenerate fit (a toy mesh whose micro-cluster radius
    exceeds a hemisphere) from swallowing the whole sphere.

    Args:
        saddle_id: The seed's id, used to find its pool entry.
        seed: The seed, for the fallback ring radius and the clamp.
        prepared: The pool, centred unit positions, sorted by id.
        core_radius_deg: Caller-supplied isotropic boundary radius, degrees.

    Returns:
        A pool entry standing in for the saddle; only its radii and axis are
        read, and its position is the saddle's own.
    """
    centre = np.asarray(seed.saddle_position, dtype=np.float64)
    ring = max(0.0, float(seed.ring_radius_rad))

    def _clamp(r: float) -> float:
        return min(r, ring) if ring > 0.0 else r

    if core_radius_deg is not None:
        rad = _clamp(math.radians(max(0.0, float(core_radius_deg))))
        return _PreparedTarget(
            cp_id=saddle_id,
            polarity="saddle",
            value=float(seed.saddle_value),
            position_unit=centre,
            angular_radius_rad=rad,
            semi_major_rad=rad,
            semi_minor_rad=rad,
        )
    for t in prepared:
        if t.cp_id == saddle_id:
            return replace(
                t,
                angular_radius_rad=_clamp(t.angular_radius_rad),
                semi_major_rad=_clamp(t.semi_major_rad),
                semi_minor_rad=_clamp(t.semi_minor_rad),
            )
    return _PreparedTarget(
        cp_id=saddle_id,
        polarity="saddle",
        value=float(seed.saddle_value),
        position_unit=centre,
        angular_radius_rad=ring,
        semi_major_rad=ring,
        semi_minor_rad=ring,
    )


def _score_candidates(
    seed: SaddleLaunchSeed,
    ray: ConnectionRay,
    polarity: str,
    centre_unit: npt.NDArray[np.float64],
    prepared: Sequence[_PreparedTarget],
    cone_rad: float,
    core: _PreparedTarget,
) -> list[VertexCandidate]:
    """Score every same-polarity extremum against one branch's great arc.

    Three gates, in the order the request states them. The candidate must be
    AHEAD of the saddle (``along > 0``, measured at the centre), INSIDE the
    branch's forward cone, and OUTSIDE the saddle's own excision boundary read
    in the candidate's direction. The last one replaces the forward test's
    side-effect of hiding the degenerate core, which is why the forward test
    can afford to be anchored at the centre.

    The cone is the BEARING at the saddle centre, not the cross-track latitude.
    A latitude gate is a slab around the branch's great circle, and a slab has
    no opinion about how far along the circle a candidate sits: at a k = 4
    saddle (index -3) the ascent ports are 90 deg apart, the four maxima ahead
    of them are equidistant, and each is 45 deg of latitude from the branch on
    either side of it. Every branch then pools two maxima at the same distance,
    the tie is broken by id, and the four branches name two maxima between them.
    The ring around each of those maxima is missing the separatrix the other
    two branches should have drawn, so the connection loops cannot close. The
    bearing measures the direction, so a branch keeps what it points at.

    Args:
        seed: The source saddle, whose own id is excluded from the candidates.
        ray: The branch's great-circle ray, origin at the saddle centre.
        polarity: Polarity a candidate must have to be eligible.
        centre_unit: Unit radial of the saddle, for the distance parameter.
        prepared: The pool, centred unit positions, sorted by id.
        cone_rad: Forward-cone half-angle, radians.
        core: The saddle's own boundary, from :func:`_saddle_boundary`.

    Returns:
        Every candidate ahead of the centre, inside the cone and outside the
        saddle's boundary, ordered by (distance, |cross|, id). Deterministic:
        the order depends only on the candidate SET, never on the caller's list
        order.
    """
    scored: list[VertexCandidate] = []
    for t in prepared:
        if t.polarity != polarity or t.cp_id == seed.saddle_id:
            continue
        along, cross = target_frame_angles(t.position_unit, ray)
        # The gate is the BEARING, not the cross-track. Cross-track is the
        # latitude out of the branch's great circle, and a target abeam the
        # saddle has a latitude that grows with its distance: at 45 deg from a
        # k = 4 saddle (index -3), whose ascent ports are 90 deg apart, the
        # maximum straight ahead of the NEXT port sits at latitude 45 deg and
        # sails through a 45 deg latitude gate. It then ties with that port's
        # own maximum on distance -- the four neighbours of a cross saddle are
        # equidistant by symmetry -- and the tie is broken by id, so two
        # branches name the same maximum, two name nothing, and the basin ring
        # that needs all four loses every separatrix of the -3 saddle. The
        # bearing is the angle in the tangent plane, so it measures aim.
        aim = bearing_angle(t.position_unit, ray)
        if along <= 0.0 or aim > cone_rad:
            continue
        # Inside the saddle's own boundary: the field there is the degenerate
        # core the boundary exists to exclude, not a neighbouring vertex.
        # Directional, because a corridor's boundary is an ellipse -- the
        # circumscribed radius would reject legitimate neighbours. Strict,
        # because the port lies exactly ON the boundary: a candidate at that
        # distance is on the saddle's own circle, not inside it.
        if angular_distance(centre_unit, t.position_unit) < core.radius_toward(
            t.position_unit
        ):
            continue
        scored.append(
            VertexCandidate(
                cp_id=t.cp_id,
                polarity=t.polarity,
                distance_deg=math.degrees(
                    angular_distance(centre_unit, t.position_unit)
                ),
                cross_track_deg=math.degrees(cross),
                along_deg=math.degrees(along),
                value=t.value,
                position_unit=(
                    float(t.position_unit[0]),
                    float(t.position_unit[1]),
                    float(t.position_unit[2]),
                ),
                bearing_deg=math.degrees(aim),
            )
        )
    scored.sort(key=lambda c: (c.distance_deg, abs(c.cross_track_deg), c.cp_id))
    return scored


def _vertex_arc(
    centre_unit: npt.NDArray[np.float64],
    target_unit: npt.NDArray[np.float64],
    sphere_radius: float,
    center: tuple[float, float, float] | None,
) -> tuple[tuple[float, float, float], ...]:
    """Sample the great-circle arc from the saddle centre to a target.

    The vertex arc is the shortest geodesic between the two, built with the
    exponential map so every sample lies exactly on the sphere -- the same
    construction as ``max_connection._arc_between``, and the same antipodal
    degeneracy: with no unique geodesic the endpoints are joined by the chord,
    which is the honest drawing.

    Args:
        centre_unit: Unit radial of the saddle, centred frame.
        target_unit: Unit radial of the target, centred frame.
        sphere_radius: Atom sphere radius.
        center: World-frame nucleus, or None for an origin-centred mesh.

    Returns:
        ``ARC_SAMPLES + 1`` points in the caller's frame, endpoints included.
    """
    span = angular_distance(centre_unit, target_unit)
    direction = unit(tangent_project(target_unit, centre_unit))

    def _emit(local: tuple[float, float, float]) -> tuple[float, float, float]:
        return to_global(local, center) if center is not None else local

    if direction is None or span <= 1e-12:
        return (
            _emit(radial_offset(centre_unit, sphere_radius)),
            _emit(radial_offset(target_unit, sphere_radius)),
        )

    return tuple(
        _emit(
            rotate_towards(
                centre_unit, direction, span * i / ARC_SAMPLES, sphere_radius
            )
        )
        for i in range(ARC_SAMPLES + 1)
    )


def connection_direction(
    centre_unit: npt.NDArray[np.float64],
    target_unit: npt.NDArray[np.float64],
) -> tuple[float, float, float] | None:
    """Unit tangent at the saddle along the great circle to the target.

    The direction the connector leaves the saddle centre in: the projection of
    the target's radial onto the saddle's tangent plane, normalised. It is the
    vector the aim angle is measured against the launch seed's own
    ``tangent_direction``, and it is the initial heading of the great-circle
    connector.

    Args:
        centre_unit: Unit radial of the saddle, centred frame.
        target_unit: Unit radial of the target, centred frame.

    Returns:
        The unit tangent as a 3-tuple, or None when the geometry is degenerate
        (coincident or antipodal, where no unique great circle exists).
    """
    direction = unit(tangent_project(target_unit, centre_unit))
    if direction is None:
        return None
    return (float(direction[0]), float(direction[1]), float(direction[2]))


def branch_port_azimuth_deg(
    seed: SaddleLaunchSeed,
    branch: LaunchBranch,
) -> float | None:
    """The branch's launch-port bearing at the saddle centre, degrees in [0, 360).

    The saddle's branches are the separatrices that leave it, and on the sphere
    they leave in CYCLIC order: between two adjacent branches lies one sector of
    the basin, and nothing lies between the first and the last. ``branch_index``
    enumerates them but carries no geometry, so a consumer that needs adjacency
    -- the loop finder, which must know which of a saddle's descent branches
    bound the ring it is walking -- has to recover the order from the port.
    Measuring the port (not the tangent) keeps the number independent of the
    branch's kind, so an ascent branch and a descent branch of the same saddle
    land on one common circle and their azimuths interleave.

    Args:
        seed: The source saddle, for its centre.
        branch: The branch whose port is read.

    Returns:
        The bearing in degrees, or None when the saddle centre is degenerate or
        the port carries no direction from it (a port at the centre, or at the
        antipode, has no bearing).
    """
    centre = np.asarray(seed.saddle_position, dtype=np.float64)
    centre_unit = unit(centre)
    port_unit = unit(np.asarray(branch.launch_position, dtype=np.float64))
    if centre_unit is None or port_unit is None:
        return None
    return _tangent_azimuth_deg(centre_unit, port_unit)


def _tangent_azimuth_deg(
    centre_unit: npt.NDArray[np.float64],
    point_unit: npt.NDArray[np.float64],
) -> float | None:
    """Bearing of ``point_unit`` seen from ``centre_unit``, degrees in [0, 360).

    The reference meridian: the projection of a fixed axis onto the tangent
    plane is "north", and centre x north is "east", so the azimuth is measured
    the way a spherical azimuth is -- from the reference axis, increasing
    counter-clockwise about the outward normal. The axis is swapped when the
    centre lies near it, which would flatten the projection.

    Args:
        centre_unit: Unit radial of the observer.
        point_unit: Unit radial of the point whose bearing is read.

    Returns:
        The bearing in degrees, or None when the point carries no direction
        from the centre (coincident, or at the antipode).
    """
    tangent = point_unit - float(np.dot(point_unit, centre_unit)) * centre_unit
    norm = float(np.linalg.norm(tangent))
    if norm <= 1e-12:
        return None
    tangent /= norm
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(ref, centre_unit))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    north = ref - float(np.dot(ref, centre_unit)) * centre_unit
    north_norm = float(np.linalg.norm(north))
    if north_norm <= 1e-12:  # pragma: no cover - ref is never parallel to centre
        return None
    north /= north_norm
    east = np.cross(centre_unit, north)
    return (
        math.degrees(
            math.atan2(float(np.dot(tangent, east)), float(np.dot(tangent, north)))
        )
        % 360.0
    )


def _azimuth_gap_deg(a: float, b: float) -> float:
    """Smallest absolute difference between two bearings, degrees in [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _branch_deviation_deg(
    seed: SaddleLaunchSeed,
    branch: LaunchBranch,
    target_unit: npt.NDArray[np.float64],
) -> float | None:
    """How far a branch's target sits off the direction its launch port points.

    The deviation is the angle at the saddle centre between the port's bearing
    and the bearing of the target. Zero means the branch points straight at its
    target; 180 means the target is behind the port.

    Args:
        seed: The source saddle.
        branch: The branch whose port is read.
        target_unit: Unit radial of the branch's designated target.

    Returns:
        The deviation in degrees, or None when either bearing is undefined.
    """
    centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
    if centre_unit is None:
        return None
    port_azimuth = branch_port_azimuth_deg(seed, branch)
    target_azimuth = _tangent_azimuth_deg(centre_unit, target_unit)
    if port_azimuth is None or target_azimuth is None:
        return None
    return _azimuth_gap_deg(port_azimuth, target_azimuth)


def _alternates(
    rows: Sequence[VertexTarget],
    centre_unit: npt.NDArray[np.float64],
    by_id: Mapping[str, _PreparedTarget],
) -> bool:
    """True when a saddle's target kinds alternate around the saddle.

    The branches are ordered by the BEARING OF THEIR TARGET from the saddle
    centre, cyclically. A saddle passes when no two neighbours in that cyclic
    order share a ``kind``: walking around the saddle the paths read ascent,
    descent, ascent, descent.

    Args:
        rows: The vertex rows of ONE saddle.
        centre_unit: Unit radial of the saddle.
        by_id: The centred pool, for target positions.

    Returns:
        True when the kinds alternate. Rows without a target or without a
        bearing are skipped; a saddle with fewer than two placed branches
        passes trivially.
    """
    placed: list[tuple[float, str]] = []
    for row in rows:
        if row.target_id is None or row.target_id not in by_id:
            continue
        azimuth = _tangent_azimuth_deg(centre_unit, by_id[row.target_id].position_unit)
        if azimuth is None:
            continue
        placed.append((azimuth, row.kind))
    if len(placed) < 2:
        return True
    placed.sort(key=lambda item: item[0])
    kinds = [kind for _az, kind in placed]
    return all(kinds[i] != kinds[(i + 1) % len(kinds)] for i in range(len(kinds)))


def rank_branch_targets(
    seed: SaddleLaunchSeed,
    branch: LaunchBranch,
    branch_index: int,
    prepared: Sequence[_PreparedTarget],
    pool_size: int = POOL_SIZE,
    tie_margin_deg: float = TIE_MARGIN_DEG,
    cone_deg: float = DIRECTION_CONE_DEG,
    sphere_radius: float = 1.0,
    center: tuple[float, float, float] | None = None,
    core_radius_deg: float | None = None,
) -> VertexTarget:
    """Designate the basin vertex one launch branch points at.

    Args:
        seed: The source saddle.
        branch: One branch of the seed.
        branch_index: Index of ``branch`` among the seed's branches of the same
            kind, recorded on the output so a row joins back to the Step 2 seed
            and the Step 3 connector.
        prepared: The centred pool from :func:`prepare_vertex_pool`.
        pool_size: How many nearest same-polarity extrema to pool.
        tie_margin_deg: Distance gap that makes the nearest candidate a decision.
        cone_deg: Forward-cone half-angle of "the general direction", measured
            at the saddle centre.
        sphere_radius: Atom sphere radius, for the emitted arc.
        center: World-frame nucleus; the arc is emitted in the caller's frame.
        core_radius_deg: Caller's radius for the saddle's own excision boundary,
            degrees. It overrides the pool's, which is what lets a caller whose
            pool carries no saddle entry (the viewer's minimal test pool, a
            reduced system's raw seed) still exclude its degenerate core. None
            uses the pool entry, then the seed's own ring radius.

    Returns:
        A :class:`VertexTarget`. ``status`` is ``"no_target"`` with a null
        ``target_id`` when the cone holds no candidate of the right polarity,
        which includes a degenerate seed whose ray cannot be built.
    """
    polarity = _TARGET_POLARITY.get(branch.kind, "")
    centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
    ray = connection_ray(seed, branch, "chord", 1.0)
    verified = bool(seed.index_agrees)
    port_azimuth = branch_port_azimuth_deg(seed, branch)

    def _no_target(pool: tuple[VertexCandidate, ...] = ()) -> VertexTarget:
        return VertexTarget(
            saddle_id=seed.saddle_id,
            branch_index=int(branch_index),
            kind=branch.kind,
            polarity=polarity,
            target_id=None,
            status="no_target",
            n_candidates=len(pool),
            pool=pool,
            port_azimuth_deg=port_azimuth,
            verified=verified,
        )

    if centre_unit is None or ray is None or not polarity:
        return _no_target()

    scored = _score_candidates(
        seed,
        ray,
        polarity,
        centre_unit,
        prepared,
        math.radians(cone_deg),
        _saddle_boundary(seed.saddle_id, seed, prepared, core_radius_deg),
    )
    pool = tuple(scored[: max(0, int(pool_size))])
    if not pool:
        return _no_target(pool)

    best = pool[0]
    runner_up = pool[1] if len(pool) > 1 else None
    margin = None if runner_up is None else runner_up.distance_deg - best.distance_deg

    def _emit(
        chosen: VertexCandidate,
        status: str,
        decider: str,
    ) -> VertexTarget:
        return VertexTarget(
            saddle_id=seed.saddle_id,
            branch_index=int(branch_index),
            kind=branch.kind,
            polarity=polarity,
            target_id=chosen.cp_id,
            status=status,
            decider=decider,
            distance_deg=chosen.distance_deg,
            separation_deg=chosen.distance_deg,
            cross_track_deg=chosen.cross_track_deg,
            bearing_deg=chosen.bearing_deg,
            target_value=chosen.value,
            runner_up_id=None if runner_up is None else runner_up.cp_id,
            runner_up_distance_deg=(
                None if runner_up is None else runner_up.distance_deg
            ),
            tie_margin_deg=margin,
            n_candidates=len(pool),
            pool=pool,
            arc_points=_vertex_arc(
                centre_unit,
                np.asarray(chosen.position_unit, dtype=np.float64),
                sphere_radius,
                center,
            ),
            port_azimuth_deg=port_azimuth,
            verified=verified,
            seed_direction=(
                float(branch.tangent_direction[0]),
                float(branch.tangent_direction[1]),
                float(branch.tangent_direction[2]),
            ),
            connection_direction=connection_direction(
                centre_unit, np.asarray(chosen.position_unit, dtype=np.float64)
            ),
        )

    # 1. DISTANCE IS PRINCIPAL. A clear nearest wins outright, and the margin
    # that made it clear is recorded so the card can show the evidence.
    if runner_up is None or (margin is not None and margin >= tie_margin_deg):
        return _emit(best, "unique", _DECIDER_DISTANCE)

    # 2. SEPARATION DECIDES THE TIE. Restrict to the candidates tied with the
    # leader on distance and take the one the seed actually points at.
    tied = [c for c in pool if c.distance_deg <= best.distance_deg + tie_margin_deg]
    tied.sort(key=lambda c: (abs(c.cross_track_deg), c.cp_id))
    winner = tied[0]
    second = tied[1] if len(tied) > 1 else None
    if second is None:
        return _emit(winner, "tie_broken", _DECIDER_SEPARATION)
    if abs(winner.cross_track_deg) + SEPARATION_EPS_DEG < abs(second.cross_track_deg):
        return _emit(winner, "tie_broken", _DECIDER_SEPARATION)

    # 3. Neither parameter separates them. Keep a deterministic winner and say
    # so: a target chosen by id order is not a target the field resolved.
    return _emit(winner, "ambiguous", _DECIDER_SEPARATION)


def _connector_lookup(
    connectors: Sequence[MaxConnection | MinConnection],
) -> dict[
    tuple[str, int, str],
    tuple[str, tuple[tuple[float, float, float], ...], float | None, str],
]:
    """Index the Step 3 connectors a ``no_target`` branch can adopt.

    Keyed by ``(saddle_id, branch_index, kind)`` -- the same join the vertex
    table already uses against Step 3. Only ``"connected"`` records with a
    target id are indexed: an occluded or no-target connector names nothing, so
    it cannot rescue a branch. The record type supplies the kind, because a
    :class:`~gba_topology2.src.max_connection.MaxConnection` is an ascent and a
    :class:`~gba_topology2.src.max_connection.MinConnection` a descent.

    Args:
        connectors: The ascent and descent connector tables, concatenated.

    Returns:
        ``(target_id, arc_points, target_value, method)`` per branch key. A
        duplicate key keeps the FIRST record, so the caller's table order
        (verified seeds before provisional) decides.
    """
    lookup: dict[
        tuple[str, int, str],
        tuple[str, tuple[tuple[float, float, float], ...], float | None, str],
    ] = {}
    for conn in connectors:
        # isinstance on the loop variable (not a stored flag) is what lets the
        # type checker see max_id on one arm and min_id on the other.
        if isinstance(conn, MaxConnection):
            kind, target_id, value = "ascent", conn.max_id, conn.max_value
        else:
            kind, target_id, value = "descent", conn.min_id, conn.min_value
        if conn.status != "connected" or not target_id:
            continue
        lookup.setdefault(
            (conn.saddle_id, int(conn.branch_index), kind),
            (str(target_id), tuple(conn.arc_points), value, conn.method),
        )
    return lookup


def _distance_only_targets(
    seed: SaddleLaunchSeed,
    prepared: Sequence[_PreparedTarget],
    matrix: SeparationMatrix,
    sphere_radius: float,
    center: tuple[float, float, float] | None,
) -> list[VertexTarget]:
    """Designate one-to-one distance-only targets for every branch of a seed.

    The candidate set is the separation matrix's ``k`` nearest maxima and ``k``
    nearest minima for this saddle. Branches of each polarity are matched to
    candidates greedily: the branch with the smallest distance to any remaining
    candidate takes it, and the candidate is removed. Ties break by branch index
    then candidate id, so the result is deterministic.

    Args:
        seed: The source saddle.
        prepared: The centred pool, for candidate positions and values.
        matrix: The separation matrix built from the seeds and the pool.
        sphere_radius: Atom sphere radius, for the emitted arc.
        center: World-frame nucleus; the arc is emitted in the caller's frame.

    Returns:
        One :class:`VertexTarget` per branch, ascent branches first then
        descent, matching the historical row order.
    """
    by_id = {t.cp_id: t for t in prepared}
    centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
    verified = bool(seed.index_agrees)
    out: list[VertexTarget] = []

    for kind, polarity, branches, candidate_ids in (
        (
            "ascent",
            "maximum",
            seed.ascent_branches,
            matrix.max_candidates.get(seed.saddle_id, ()),
        ),
        (
            "descent",
            "minimum",
            seed.descent_branches,
            matrix.min_candidates.get(seed.saddle_id, ()),
        ),
    ):
        remaining = [cid for cid in candidate_ids if cid in by_id]
        if centre_unit is None or not remaining:
            for branch_index, branch in enumerate(branches):
                out.append(
                    VertexTarget(
                        saddle_id=seed.saddle_id,
                        branch_index=int(branch_index),
                        kind=kind,
                        polarity=polarity,
                        target_id=None,
                        status="no_target",
                        n_candidates=len(remaining),
                        port_azimuth_deg=branch_port_azimuth_deg(seed, branch),
                        verified=verified,
                    )
                )
            continue

        # 1. Select the up-to-k nearest candidates by distance (the distance-only
        #    target set). Ties break by candidate id.
        scored_pool = sorted(
            (
                (
                    math.degrees(
                        angular_distance(centre_unit, by_id[cid].position_unit)
                    ),
                    cid,
                )
                for cid in remaining
            ),
            key=lambda item: (item[0], item[1]),
        )
        chosen_entries = scored_pool[: len(branches)]

        # 2. Pair the chosen targets to the branches of this kind by closest
        #    angular alignment at the saddle centre (port azimuth vs target
        #    azimuth). Distance chooses WHICH extrema are connected; alignment
        #    chooses WHICH launch port each connection belongs to, so branch 0
        #    and branch 1 are never swapped 180 deg across the saddle.
        port_azimuths = [branch_port_azimuth_deg(seed, b) for b in branches]
        target_azimuths = [
            _tangent_azimuth_deg(centre_unit, by_id[cid].position_unit)
            for _d, cid in chosen_entries
        ]
        pairs: list[tuple[float, int, int]] = []
        for bi in range(len(branches)):
            paz = port_azimuths[bi]
            for ti in range(len(chosen_entries)):
                taz = target_azimuths[ti]
                gap = (
                    _azimuth_gap_deg(paz, taz)
                    if paz is not None and taz is not None
                    else float("inf")
                )
                pairs.append((gap, bi, ti))
        pairs.sort(key=lambda item: (item[0], item[1], item[2]))
        used_branches: set[int] = set()
        used_targets: set[int] = set()
        branch_to_target: dict[int, int] = {}
        for _gap, bi, ti in pairs:
            if bi in used_branches or ti in used_targets:
                continue
            used_branches.add(bi)
            used_targets.add(ti)
            branch_to_target[bi] = ti

        for branch_index, branch in enumerate(branches):
            port_azimuth = port_azimuths[branch_index]
            ti_opt = branch_to_target.get(branch_index)
            if ti_opt is None:
                out.append(
                    VertexTarget(
                        saddle_id=seed.saddle_id,
                        branch_index=int(branch_index),
                        kind=kind,
                        polarity=polarity,
                        target_id=None,
                        status="no_target",
                        n_candidates=0,
                        port_azimuth_deg=port_azimuth,
                        verified=verified,
                    )
                )
                continue
            distance_deg, chosen_id = chosen_entries[ti_opt]
            chosen = by_id[chosen_id]
            runner_up = next(
                ((d, cid) for d, cid in scored_pool if cid != chosen_id),
                None,
            )
            # The aim angle at the saddle centre: the angle between the launch
            # seed's ray and the great circle to the target. This is the gate
            # metric Step 4 refinement reads (bearing_deg), and the latitude
            # out of the arc (cross_track_deg) is kept beside it as the
            # diagnostic and tie-break.
            ray = connection_ray(seed, branch, "chord", 1.0)
            bearing_deg: float | None = None
            cross_track_deg: float | None = None
            if ray is not None:
                bearing_deg = math.degrees(bearing_angle(chosen.position_unit, ray))
                cross_track_deg = math.degrees(
                    target_frame_angles(chosen.position_unit, ray)[1]
                )
            out.append(
                VertexTarget(
                    saddle_id=seed.saddle_id,
                    branch_index=int(branch_index),
                    kind=kind,
                    polarity=polarity,
                    target_id=chosen_id,
                    status="unique",
                    decider=_DECIDER_DISTANCE,
                    distance_deg=distance_deg,
                    separation_deg=distance_deg,
                    cross_track_deg=cross_track_deg,
                    bearing_deg=bearing_deg,
                    target_value=chosen.value,
                    runner_up_id=None if runner_up is None else runner_up[1],
                    runner_up_distance_deg=(
                        None if runner_up is None else runner_up[0]
                    ),
                    tie_margin_deg=(
                        None if runner_up is None else runner_up[0] - distance_deg
                    ),
                    n_candidates=len(scored_pool),
                    arc_points=_vertex_arc(
                        centre_unit,
                        chosen.position_unit,
                        sphere_radius,
                        center,
                    ),
                    port_azimuth_deg=port_azimuth,
                    verified=verified,
                    seed_direction=(
                        float(branch.tangent_direction[0]),
                        float(branch.tangent_direction[1]),
                        float(branch.tangent_direction[2]),
                    ),
                    connection_direction=connection_direction(
                        centre_unit, chosen.position_unit
                    ),
                )
            )
    return out


def _branch_for_row(seed: SaddleLaunchSeed, row: VertexTarget) -> LaunchBranch | None:
    """The launch branch a vertex row was built from."""
    branches = seed.ascent_branches if row.kind == "ascent" else seed.descent_branches
    if 0 <= row.branch_index < len(branches):
        return branches[row.branch_index]
    return None


def _cone_target(
    seed: SaddleLaunchSeed,
    branch: LaunchBranch,
    prepared: Sequence[_PreparedTarget],
    cone_deg: float,
    sphere_radius: float,
    center: tuple[float, float, float] | None,
) -> VertexTarget | None:
    """Nearest extremum of the branch's polarity inside a cone on its port.

    The cone is centred on the launch seed's own direction (the ray from the
    saddle centre through the port), and the search is NOT restricted to the
    separation matrix's candidate set: a target already claimed by another
    saddle, or by the saddle's own other branch, is allowed.

    Args:
        seed: The source saddle.
        branch: The unpaired branch whose port defines the cone.
        prepared: The centred pool.
        cone_deg: Cone half-angle, degrees.
        sphere_radius: Atom sphere radius, for the emitted arc.
        center: World-frame nucleus.

    Returns:
        A ``"repaired"`` target, or None when the cone holds no candidate.
    """
    polarity = _TARGET_POLARITY.get(branch.kind, "")
    centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
    ray = connection_ray(seed, branch, "chord", 1.0)
    if centre_unit is None or ray is None or not polarity:
        return None
    scored = _score_candidates(
        seed,
        ray,
        polarity,
        centre_unit,
        prepared,
        math.radians(cone_deg),
        _saddle_boundary(seed.saddle_id, seed, prepared, None),
    )
    if not scored:
        return None
    chosen = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None
    distance_deg = chosen.distance_deg
    return VertexTarget(
        saddle_id=seed.saddle_id,
        branch_index=int(branch.sector_index),
        kind=branch.kind,
        polarity=polarity,
        target_id=chosen.cp_id,
        status="repaired",
        decider=_DECIDER_ALTERNATION,
        distance_deg=distance_deg,
        separation_deg=distance_deg,
        cross_track_deg=chosen.cross_track_deg,
        bearing_deg=chosen.bearing_deg,
        target_value=chosen.value,
        runner_up_id=None if runner_up is None else runner_up.cp_id,
        runner_up_distance_deg=(None if runner_up is None else runner_up.distance_deg),
        tie_margin_deg=(
            None if runner_up is None else runner_up.distance_deg - distance_deg
        ),
        n_candidates=len(scored),
        arc_points=_vertex_arc(
            centre_unit,
            np.asarray(chosen.position_unit, dtype=np.float64),
            sphere_radius,
            center,
        ),
        port_azimuth_deg=branch_port_azimuth_deg(seed, branch),
        verified=bool(seed.index_agrees),
        seed_direction=(
            float(branch.tangent_direction[0]),
            float(branch.tangent_direction[1]),
            float(branch.tangent_direction[2]),
        ),
        connection_direction=connection_direction(
            centre_unit, np.asarray(chosen.position_unit, dtype=np.float64)
        ),
    )


def _repair_alternation(
    seed: SaddleLaunchSeed,
    rows: list[VertexTarget],
    prepared: Sequence[_PreparedTarget],
    sphere_radius: float,
    center: tuple[float, float, float] | None,
    cone_deg: float = DIRECTION_CONE_DEG,
) -> tuple[list[VertexTarget], dict[str, Any] | None]:
    """Repair a saddle whose branch kinds do not alternate around it.

    Three steps, in order:

    1. Order the branches by port azimuth and test that the kinds alternate.
       A passing saddle is returned untouched.
    2. On failure, drop the target of the branch whose port-to-target bearing
       deviates most from its launch port. That branch's port is the unpaired
       launch seed.
    3. Re-pair the remaining targets to the remaining ports of their own kind
       by closest alignment, then search a cone centred on the unpaired port
       for the nearest extremum of the right polarity.

    Args:
        seed: The source saddle.
        rows: The saddle's distance-only rows.
        prepared: The centred pool.
        sphere_radius: Atom sphere radius.
        center: World-frame nucleus.
        cone_deg: Cone half-angle for the replacement search.

    Returns:
        ``(rows, record)``. ``record`` is None when the saddle passed; otherwise
        it names the dropped target, the unpaired port and the replacement.
    """
    by_id = {t.cp_id: t for t in prepared}
    centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
    if centre_unit is None:
        return rows, None
    if _alternates(rows, centre_unit, by_id):
        return rows, None

    # Deviation of every targeted branch from its own port direction.
    deviations: dict[tuple[str, int], float] = {}
    for row in rows:
        if row.target_id is None or row.target_id not in by_id:
            continue
        branch = _branch_for_row(seed, row)
        if branch is None:
            continue
        dev = _branch_deviation_deg(seed, branch, by_id[row.target_id].position_unit)
        if dev is not None:
            deviations[(row.kind, row.branch_index)] = dev
    if not deviations:
        return rows, None

    worst_key = max(deviations, key=lambda k: (deviations[k], k))
    worst_row = next(r for r in rows if (r.kind, r.branch_index) == worst_key)
    dropped_target = worst_row.target_id
    dropped_deviation = deviations[worst_key]

    # Drop the worst target; the row becomes the unpaired port.
    repaired = [
        replace(r, target_id=None, status="no_target", decider="")
        if (r.kind, r.branch_index) == worst_key
        else r
        for r in rows
    ]

    # Re-pair the remaining targets to the remaining ports of their own kind by
    # closest alignment. Each target keeps its own bearing; each port its own
    # azimuth. The dropped row is a port with no target, so the counts differ
    # by one and exactly one port is left unpaired.
    by_key = {(r.kind, r.branch_index): r for r in repaired}
    for kind in ("ascent", "descent"):
        kind_rows = [r for r in repaired if r.kind == kind]
        ports = [r for r in kind_rows if r.port_azimuth_deg is not None]
        targets = [r for r in kind_rows if r.target_id is not None]
        if not ports or not targets:
            continue
        pairs: list[tuple[float, int, int]] = []
        for pi, port in enumerate(ports):
            for ti, tgt in enumerate(targets):
                tgt_unit = by_id[tgt.target_id].position_unit  # type: ignore[index]
                tgt_az = _tangent_azimuth_deg(centre_unit, tgt_unit)
                if tgt_az is None:
                    continue
                pairs.append(
                    (
                        _azimuth_gap_deg(float(port.port_azimuth_deg or 0.0), tgt_az),
                        pi,
                        ti,
                    )
                )
        pairs.sort()
        used_ports: set[int] = set()
        used_targets: set[int] = set()
        assignment: dict[int, int] = {}
        for _dev, pi, ti in pairs:
            if pi in used_ports or ti in used_targets:
                continue
            used_ports.add(pi)
            used_targets.add(ti)
            assignment[pi] = ti
        for pi, port in enumerate(ports):
            key = (port.kind, port.branch_index)
            if pi in assignment:
                tgt = targets[assignment[pi]]
                by_key[key] = replace(
                    port,
                    target_id=tgt.target_id,
                    status=tgt.status,
                    decider=tgt.decider,
                    distance_deg=tgt.distance_deg,
                    separation_deg=tgt.separation_deg,
                    cross_track_deg=tgt.cross_track_deg,
                    bearing_deg=tgt.bearing_deg,
                    target_value=tgt.target_value,
                    runner_up_id=tgt.runner_up_id,
                    runner_up_distance_deg=tgt.runner_up_distance_deg,
                    tie_margin_deg=tgt.tie_margin_deg,
                    n_candidates=tgt.n_candidates,
                    arc_points=tgt.arc_points,
                    seed_direction=tgt.seed_direction,
                    connection_direction=tgt.connection_direction,
                )
            else:
                by_key[key] = port
    repaired = [by_key[(r.kind, r.branch_index)] for r in repaired]

    # The unpaired port is the row with no target.
    unpaired = next(
        (r for r in repaired if r.target_id is None and r.port_azimuth_deg is not None),
        None,
    )
    replacement: VertexTarget | None = None
    if unpaired is not None:
        branch = _branch_for_row(seed, unpaired)
        if branch is not None:
            replacement = _cone_target(
                seed, branch, prepared, cone_deg, sphere_radius, center
            )
            if replacement is not None:
                key = (unpaired.kind, unpaired.branch_index)
                by_key[key] = replace(
                    unpaired,
                    target_id=replacement.target_id,
                    status=replacement.status,
                    decider=replacement.decider,
                    distance_deg=replacement.distance_deg,
                    separation_deg=replacement.separation_deg,
                    cross_track_deg=replacement.cross_track_deg,
                    bearing_deg=replacement.bearing_deg,
                    target_value=replacement.target_value,
                    runner_up_id=replacement.runner_up_id,
                    runner_up_distance_deg=replacement.runner_up_distance_deg,
                    tie_margin_deg=replacement.tie_margin_deg,
                    n_candidates=replacement.n_candidates,
                    arc_points=replacement.arc_points,
                    seed_direction=replacement.seed_direction,
                    connection_direction=replacement.connection_direction,
                )
                repaired = [by_key[(r.kind, r.branch_index)] for r in repaired]

    record = {
        "saddle_id": seed.saddle_id,
        "dropped_target_id": dropped_target,
        "dropped_deviation_deg": dropped_deviation,
        "unpaired_kind": unpaired.kind if unpaired is not None else None,
        "unpaired_branch_index": (
            unpaired.branch_index if unpaired is not None else None
        ),
        "unpaired_port_azimuth_deg": (
            unpaired.port_azimuth_deg if unpaired is not None else None
        ),
        "replacement_target_id": (
            replacement.target_id if replacement is not None else None
        ),
        "replacement_distance_deg": (
            replacement.distance_deg if replacement is not None else None
        ),
    }
    return repaired, record


def _is_great_circle_occluded(
    centre_unit: npt.NDArray[np.float64],
    target_unit: npt.NDArray[np.float64],
    target_id: str,
    saddle_id: str,
    prepared: Sequence[_PreparedTarget],
) -> str | None:
    """Return the id of the first CP occluding the saddle-to-target great circle.

    Tests every other CP in ``prepared`` (excluding ``saddle_id`` and
    ``target_id``) against the great-circle segment from ``centre_unit`` to
    ``target_unit``. A CP occludes the path when its centre lies strictly
    between the saddle and target along the arc (``0 < along < span``) and the
    great circle enters its directional excision disc.

    Args:
        centre_unit: Unit radial of the saddle centre, centred frame.
        target_unit: Unit radial of the designated target, centred frame.
        target_id: Identifier of the designated target (excluded).
        saddle_id: Identifier of the source saddle (excluded).
        prepared: Centred pool of all visible CPs.

    Returns:
        The ``cp_id`` of the closest occluding CP along the arc, or ``None``
        when the great circle is clear.
    """
    span = angular_distance(centre_unit, target_unit)
    if span <= 1e-12:
        return None
    direction = unit(tangent_project(target_unit, centre_unit))
    if direction is None:
        return None
    pole = unit(np.cross(centre_unit, direction))
    if pole is None:
        return None
    ray = ConnectionRay(
        origin_unit=centre_unit,
        direction_unit=direction,
        pole_unit=pole,
    )
    blockers: list[tuple[float, str]] = []
    for cand in prepared:
        if cand.cp_id == saddle_id or cand.cp_id == target_id:
            continue
        along, cross = target_frame_angles(cand.position_unit, ray)
        if along <= 0.0 or along >= span:
            continue
        rho = cand.radius_toward(direction)
        if rho <= 0.0:
            continue
        entry = disc_entry_angle(along, cross, rho)
        if entry is not None and 0.0 < entry < span:
            blockers.append((entry, cand.cp_id))
    if not blockers:
        return None
    blockers.sort(key=lambda item: (item[0], item[1]))
    return blockers[0][1]


def _trace_flagged_target(
    seed: SaddleLaunchSeed,
    branch: LaunchBranch,
    row: VertexTarget,
    prepared: Sequence[_PreparedTarget],
    raw_targets: Sequence[ConnectionTarget],
    mesh_pts: npt.NDArray[np.float64] | None,
    f_vals: npt.NDArray[np.float64] | None,
    sphere_radius: float,
    delta_theta_mesh_rad: float | None,
    center: tuple[float, float, float] | None,
    find_k_nearest: KNearestFinder | None,
    excision_regions: Sequence[ExcisionRegion],
    cone_deg: float,
) -> VertexTarget:
    """Resolve a flagged branch via gradient tracing, or cone search if no field.

    When ``mesh_pts``, ``f_vals``, and ``delta_theta_mesh_rad`` are supplied,
    traces uphill (``ascent``) or downhill (``descent``) from the launch port
    across the full ``raw_targets`` pool. If the trace arrives at a matching-
    polarity CP in ``prepared``, returns a ``status="gradient"`` row with the
    traced polyline (bridged from the saddle centre through the port). When no
    field is provided or the trace does not arrive, falls back to
    :func:`_cone_target` and returns the cone hit if found, or the original
    ``row`` otherwise.
    """
    centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
    by_id = {t.cp_id: t for t in prepared}

    if (
        centre_unit is not None
        and mesh_pts is not None
        and f_vals is not None
        and delta_theta_mesh_rad is not None
    ):
        centred_targets = [
            replace(t, position=by_id[t.cp_id].position_unit)
            for t in raw_targets
            if t.cp_id in by_id
        ]
        outcome = (
            trace_uphill(
                start_position=branch.launch_position,
                targets=centred_targets,
                mesh_pts=mesh_pts,
                f_vals=f_vals,
                sphere_radius=sphere_radius,
                delta_theta_mesh_rad=delta_theta_mesh_rad,
                center=center,
                find_k_nearest=find_k_nearest,
                excision_regions=excision_regions,
            )
            if row.kind == "ascent"
            else trace_downhill(
                start_position=branch.launch_position,
                targets=centred_targets,
                mesh_pts=mesh_pts,
                f_vals=f_vals,
                sphere_radius=sphere_radius,
                delta_theta_mesh_rad=delta_theta_mesh_rad,
                center=center,
                find_k_nearest=find_k_nearest,
                excision_regions=excision_regions,
            )
        )
        if (
            outcome.status == "arrived"
            and outcome.max_id is not None
            and outcome.max_id in by_id
        ):
            chosen = by_id[outcome.max_id]
            if chosen.polarity == row.polarity:
                distance_deg = math.degrees(
                    angular_distance(centre_unit, chosen.position_unit)
                )
                ray = connection_ray(seed, branch, "chord", 1.0)
                bearing_deg: float | None = None
                cross_track_deg: float | None = None
                if ray is not None:
                    bearing_deg = math.degrees(bearing_angle(chosen.position_unit, ray))
                    cross_track_deg = math.degrees(
                        target_frame_angles(chosen.position_unit, ray)[1]
                    )
                port_unit = unit(np.asarray(branch.launch_position, dtype=np.float64))
                if port_unit is not None and outcome.path:
                    bridge = _vertex_arc(centre_unit, port_unit, sphere_radius, center)
                    arc_points = bridge[:-1] + outcome.path
                else:
                    arc_points = (
                        outcome.path
                        if outcome.path
                        else _vertex_arc(
                            centre_unit, chosen.position_unit, sphere_radius, center
                        )
                    )
                return replace(
                    row,
                    target_id=chosen.cp_id,
                    status="gradient",
                    decider=_DECIDER_GRADIENT,
                    distance_deg=distance_deg,
                    separation_deg=distance_deg,
                    cross_track_deg=cross_track_deg,
                    bearing_deg=bearing_deg,
                    target_value=chosen.value,
                    arc_points=arc_points,
                    seed_direction=(
                        float(branch.tangent_direction[0]),
                        float(branch.tangent_direction[1]),
                        float(branch.tangent_direction[2]),
                    ),
                    connection_direction=connection_direction(
                        centre_unit, chosen.position_unit
                    ),
                )

    cone_hit = _cone_target(seed, branch, prepared, cone_deg, sphere_radius, center)
    if cone_hit is not None:
        return replace(
            cone_hit,
            branch_index=row.branch_index,
            port_azimuth_deg=row.port_azimuth_deg,
        )
    return row


def _crossing_branch_keys(
    rows: Sequence[VertexTarget],
    center: tuple[float, float, float] | None,
) -> set[tuple[str, int, str]]:
    """Return ``(saddle_id, branch_index, kind)`` for every crossing same-polarity arc.

    Separatrices of the same polarity (ascent-ascent or descent-descent) cannot
    cross on a planar sphere. Any pair flagged as ``category == "crossing"`` by
    :func:`gba_topology2.src.arc_crossings.find_crossings` is returned so both
    branches can be re-resolved by gradient tracing.
    """
    flagged: set[tuple[str, int, str]] = set()
    for kind in ("ascent", "descent"):
        arcs: list[Arc] = []
        key_by_id: dict[str, tuple[str, int, str]] = {}
        for row in rows:
            if row.kind != kind or not row.has_target or len(row.arc_points) < 2:
                continue
            pts = (
                tuple(to_local(pt, center) for pt in row.arc_points)
                if center is not None
                else row.arc_points
            )
            arc_id = f"{row.saddle_id}[{row.branch_index}]"
            key_by_id[arc_id] = (row.saddle_id, row.branch_index, row.kind)
            arcs.append(
                Arc(
                    arc_id=arc_id,
                    source_id=row.saddle_id,
                    target_id=row.target_id,
                    points=pts,
                )
            )
        for crossing in find_crossings(arcs):
            if not crossing.is_crossing:
                continue
            if crossing.a_id in key_by_id:
                flagged.add(key_by_id[crossing.a_id])
            if crossing.b_id in key_by_id:
                flagged.add(key_by_id[crossing.b_id])
    return flagged


def designate_basin_vertices(
    seeds: Sequence[SaddleLaunchSeed],
    targets: Sequence[ConnectionTarget],
    sphere_radius: float,
    center: tuple[float, float, float] | None = None,
    pool_size: int = POOL_SIZE,
    tie_margin_deg: float = TIE_MARGIN_DEG,
    cone_deg: float = DIRECTION_CONE_DEG,
    connectors: Sequence[MaxConnection | MinConnection] | None = None,
    *,
    bad_angle_deg: float = BAD_ANGLE_DEG,
    mesh_pts: npt.NDArray[np.float64] | None = None,
    f_vals: npt.NDArray[np.float64] | None = None,
    delta_theta_mesh_rad: float | None = None,
    find_k_nearest: KNearestFinder | None = None,
    excision_regions: Sequence[ExcisionRegion] = (),
) -> list[VertexTarget]:
    """Designate the basin vertex of every launch branch of every saddle.

    The primary designation is DISTANCE-ONLY: the separation matrix supplies the
    ``k`` nearest maxima and ``k`` nearest minima for each saddle (``k`` = fold
    order), and the branches of each polarity are paired to those candidates by
    azimuthal port alignment. Any assigned branch whose great circle is occluded
    by another CP in ``targets`` or whose saddle-centre ``bearing_deg`` exceeds
    ``bad_angle_deg`` is resolved by gradient tracing from its launch port (or
    forward-cone search when no field is supplied).

    Every branch of every seed is answered, ascent and descent alike, in seed
    order and then branch order, so the table is stable across rebuilds and a
    row joins the Step 2 seed and the Step 3 connector by
    ``(saddle_id, branch_index, kind)``.

    Args:
        seeds: Saddle launch seeds, centred frame (verified and provisional
            sets together, matching what the scene draws).
        targets: The visible critical points -- maxima, minima and saddles --
            as built by
            :func:`gba_topology2.src.max_connection.build_connection_pool`.
            Extrema of the matching polarity are candidates; all CPs in the
            pool participate in the great-circle occlusion check.
        sphere_radius: Atom sphere radius.
        center: World-frame nucleus when ``targets`` carry world positions.
        pool_size: How many nearest same-polarity extrema to pool per branch.
        tie_margin_deg: Distance gap that makes a nearest candidate a decision.
        cone_deg: Forward-cone half-angle of "the general direction".
        connectors: The Step 3 connector tables (ascent and descent
            concatenated). When supplied, a branch left ``"no_target"`` adopts
            that branch's connected connector target as ``status="connector"``.
        bad_angle_deg: Maximum allowed ``bearing_deg`` before a distance-only
            target is rejected as off-angle and resolved by gradient tracing.
        mesh_pts: (N, 3) mesh vertices in centred frame for gradient tracing.
        f_vals: (N,) field values on ``mesh_pts`` for gradient tracing.
        delta_theta_mesh_rad: Intrinsic mesh pitch (radians) for gradient tracing.
        find_k_nearest: Spatial index over ``mesh_pts`` for gradient tracing.
        excision_regions: Excision regions the gradient tracer may transit
            without terminating inside.

    Returns:
        One :class:`VertexTarget` per (seed, branch), in input order.
        Deterministic: the target depends only on the candidate SET and, when
        supplied, the field / connector table.
    """
    prepared = prepare_vertex_pool(targets, center)
    by_id = {t.cp_id: t for t in prepared}
    seed_by_id = {s.saddle_id: s for s in seeds}
    matrix = build_separation_matrix(seeds, targets, center=center)
    adopted = _connector_lookup(connectors) if connectors is not None else {}
    out: list[VertexTarget] = []
    for seed in seeds:
        rows = _distance_only_targets(seed, prepared, matrix, sphere_radius, center)
        rows, _record = _repair_alternation(
            seed, rows, prepared, sphere_radius, center, cone_deg
        )
        centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
        for target in rows:
            if (
                target.target_id is not None
                and target.target_id in by_id
                and centre_unit is not None
            ):
                bad_angle = (
                    target.bearing_deg is not None
                    and target.bearing_deg > bad_angle_deg
                )
                occluded = (
                    _is_great_circle_occluded(
                        centre_unit,
                        by_id[target.target_id].position_unit,
                        target.target_id,
                        seed.saddle_id,
                        prepared,
                    )
                    is not None
                )
                if bad_angle or occluded:
                    branch = _branch_for_row(seed, target)
                    if branch is not None:
                        target = _trace_flagged_target(
                            seed,
                            branch,
                            target,
                            prepared,
                            targets,
                            mesh_pts,
                            f_vals,
                            sphere_radius,
                            delta_theta_mesh_rad,
                            center,
                            find_k_nearest,
                            excision_regions,
                            cone_deg,
                        )
            out.append(target)

    # Same-polarity arcs cannot cross on a planar sphere. When a field is
    # available, re-resolve every branch involved in a same-polarity crossing
    # via gradient tracing from its launch port.
    if mesh_pts is not None and f_vals is not None and delta_theta_mesh_rad is not None:
        crossing_keys = _crossing_branch_keys(out, center)
        if crossing_keys:
            resolved: list[VertexTarget] = []
            for target in out:
                key = (target.saddle_id, target.branch_index, target.kind)
                if key in crossing_keys and target.status != "gradient":
                    seed_opt = seed_by_id.get(target.saddle_id)
                    branch = (
                        _branch_for_row(seed_opt, target)
                        if seed_opt is not None
                        else None
                    )
                    if seed_opt is not None and branch is not None:
                        target = _trace_flagged_target(
                            seed_opt,
                            branch,
                            target,
                            prepared,
                            targets,
                            mesh_pts,
                            f_vals,
                            sphere_radius,
                            delta_theta_mesh_rad,
                            center,
                            find_k_nearest,
                            excision_regions,
                            cone_deg,
                        )
                resolved.append(target)
            out = resolved

    for idx, target in enumerate(out):
        if target.status == "no_target":
            seed_opt = seed_by_id.get(target.saddle_id)
            if seed_opt is not None:
                out[idx] = _adopt_connector(target, seed_opt, prepared, center, adopted)
    return out


def _adopt_connector(
    target: VertexTarget,
    seed: SaddleLaunchSeed,
    prepared: Sequence[_PreparedTarget],
    center: tuple[float, float, float] | None,
    adopted: Mapping[
        tuple[str, int, str],
        tuple[str, tuple[tuple[float, float, float], ...], float | None, str],
    ],
) -> VertexTarget:
    """Answer a ``no_target`` branch with its Step 3 connector's target.

    The connector's own traced polyline is carried over as the vertex arc, so
    the drawing shows the path the field walked rather than a straight chord
    the cone rejected. The distance is the great-circle saddle-to-target angle
    when the target is in the pool; a connector to a CP the vertex pool does not
    carry leaves it ``None`` rather than inventing a number.

    Args:
        target: The branch's ``"no_target"`` record.
        seed: The source saddle, for the saddle-centre unit radial.
        prepared: The centred pool, for the target's position and value.
        center: World-frame nucleus.
        adopted: The connector index from :func:`_connector_lookup`.

    Returns:
        The connector-backed record, or ``target`` unchanged when the branch has
        no connected connector.
    """
    key = (target.saddle_id, target.branch_index, target.kind)
    found = adopted.get(key)
    if found is None:
        return target
    target_id, arc_points, target_value, method = found
    entry = next((t for t in prepared if t.cp_id == target_id), None)
    if entry is None:
        distance_deg: float | None = None
    else:
        centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
        distance_deg = (
            None
            if centre_unit is None
            else math.degrees(angular_distance(centre_unit, entry.position_unit))
        )
    return replace(
        target,
        target_id=target_id,
        status="connector",
        decider=_DECIDER_CONNECTOR,
        distance_deg=distance_deg,
        separation_deg=distance_deg,
        target_value=target_value
        if target_value is not None
        else (None if entry is None else entry.value),
        arc_points=arc_points,
        connector_method=method,
    )


def summarize_vertex_targets(targets: Sequence[VertexTarget]) -> dict[str, Any]:
    """Aggregate a vertex-target table into the numbers a card reports.

    Args:
        targets: The table from :func:`designate_basin_vertices`.

    Returns:
        Counts by status and polarity, the distance, separation and bearing
        statistics that say how clean the field is, and an entry for every branch
        the rule could not resolve, so an ambiguous vertex is attributable rather
        than buried.
    """
    distances = [t.distance_deg for t in targets if t.distance_deg is not None]
    separations = [
        abs(t.cross_track_deg) for t in targets if t.cross_track_deg is not None
    ]
    bearings = [t.bearing_deg for t in targets if t.bearing_deg is not None]
    margins = [t.tie_margin_deg for t in targets if t.tie_margin_deg is not None]
    unresolved = [
        {
            "id": f"{t.saddle_id}/{t.branch_index}",
            "kind": t.kind,
            "status": t.status,
            "distance_deg": t.distance_deg,
            "cross_track_deg": t.cross_track_deg,
            "bearing_deg": t.bearing_deg,
            "runner_up_id": t.runner_up_id,
        }
        for t in targets
        if t.status in ("ambiguous", "no_target")
    ]
    return {
        "n_branches": len(targets),
        "n_ascent": sum(1 for t in targets if t.kind == "ascent"),
        "n_descent": sum(1 for t in targets if t.kind == "descent"),
        "n_saddles": len({t.saddle_id for t in targets}),
        "n_targeted": sum(1 for t in targets if t.has_target),
        "n_unique": sum(1 for t in targets if t.status == "unique"),
        "n_tie_broken": sum(1 for t in targets if t.status == "tie_broken"),
        "n_ambiguous": sum(1 for t in targets if t.status == "ambiguous"),
        "n_repaired": sum(1 for t in targets if t.status == "repaired"),
        "n_connector": sum(1 for t in targets if t.status == "connector"),
        "n_no_target": sum(1 for t in targets if t.status == "no_target"),
        "n_by_distance": sum(1 for t in targets if t.decider == _DECIDER_DISTANCE),
        "n_by_separation": sum(1 for t in targets if t.decider == _DECIDER_SEPARATION),
        "n_by_connector": sum(1 for t in targets if t.decider == _DECIDER_CONNECTOR),
        "n_by_alternation": sum(
            1 for t in targets if t.decider == _DECIDER_ALTERNATION
        ),
        "n_alternation_failed": len(
            {t.saddle_id for t in targets if t.decider == _DECIDER_ALTERNATION}
        ),
        "mean_distance_deg": float(np.mean(distances)) if distances else 0.0,
        "max_distance_deg": float(max(distances)) if distances else 0.0,
        "mean_separation_deg": float(np.mean(separations)) if separations else 0.0,
        "max_separation_deg": float(max(separations)) if separations else 0.0,
        # The bearing is what the cone gate tested, so its maximum is the
        # tightest margin in the table: a field whose worst target sits at 44.9
        # deg is one parameter change away from designating nothing.
        "mean_bearing_deg": float(np.mean(bearings)) if bearings else 0.0,
        "max_bearing_deg": float(max(bearings)) if bearings else 0.0,
        "min_tie_margin_deg": float(min(margins)) if margins else 0.0,
        "unresolved": unresolved,
    }


def vertex_target_to_state_dict(target: VertexTarget) -> dict[str, Any]:
    """Flatten one target into a JSON-safe row for the viewer state.

    The arc geometry travels with the row, exactly as ``max_connections_list``
    carries ``arc_points``, so a saved snapshot records the arcs that were on
    screen and a headless replay can redraw them.

    Args:
        target: The record to flatten.

    Returns:
        A dict of JSON scalars and lists.
    """
    return {
        "saddle_id": target.saddle_id,
        "branch_index": target.branch_index,
        "kind": target.kind,
        "polarity": target.polarity,
        "target_id": target.target_id,
        "status": target.status,
        "decider": target.decider,
        "distance_deg": target.distance_deg,
        "separation_deg": target.separation_deg,
        "cross_track_deg": target.cross_track_deg,
        "bearing_deg": target.bearing_deg,
        "target_value": target.target_value,
        "runner_up_id": target.runner_up_id,
        "runner_up_distance_deg": target.runner_up_distance_deg,
        "tie_margin_deg": target.tie_margin_deg,
        "n_candidates": target.n_candidates,
        "verified": target.verified,
        "connector_method": target.connector_method,
        "port_azimuth_deg": target.port_azimuth_deg,
        "seed_direction": (
            list(target.seed_direction) if target.seed_direction is not None else None
        ),
        "connection_direction": (
            list(target.connection_direction)
            if target.connection_direction is not None
            else None
        ),
        "arc_points": [list(p) for p in target.arc_points],
        "pool": [
            {
                "cp_id": c.cp_id,
                "polarity": c.polarity,
                "distance_deg": c.distance_deg,
                "cross_track_deg": c.cross_track_deg,
                "along_deg": c.along_deg,
                "bearing_deg": c.bearing_deg,
                "value": c.value,
            }
            for c in target.pool
        ],
    }


def vertex_target_from_state_dict(row: dict[str, Any]) -> VertexTarget:
    """Rebuild a :class:`VertexTarget` from a row written by the exporter.

    Dataclass-driven and None-safe, the way the connection rehydrator is: a
    stored null on an Optional field is a legitimate value ("no target"), not a
    row to drop.

    Args:
        row: The flattened row.

    Returns:
        The reconstructed record. Its pool carries no positions, because the
        snapshot stores the arc, not the pool geometry.

    Raises:
        KeyError: If a required (non-Optional) field is absent.
        TypeError, ValueError: If a stored scalar is not a number.
    """
    pool = tuple(
        VertexCandidate(
            cp_id=str(p["cp_id"]),
            polarity=str(p.get("polarity", "")),
            distance_deg=float(p["distance_deg"]),
            cross_track_deg=float(p["cross_track_deg"]),
            along_deg=float(p.get("along_deg", 0.0)),
            value=float(p.get("value", 0.0)),
            bearing_deg=float(p.get("bearing_deg", 0.0)),
        )
        for p in (row.get("pool") or [])
    )
    return VertexTarget(
        saddle_id=str(row["saddle_id"]),
        branch_index=int(row["branch_index"]),
        kind=str(row["kind"]),
        polarity=str(row["polarity"]),
        target_id=row.get("target_id"),
        status=str(row["status"]),
        decider=str(row.get("decider", "")),
        distance_deg=_opt_float(row.get("distance_deg")),
        separation_deg=_opt_float(row.get("separation_deg")),
        cross_track_deg=_opt_float(row.get("cross_track_deg")),
        bearing_deg=_opt_float(row.get("bearing_deg")),
        target_value=_opt_float(row.get("target_value")),
        runner_up_id=row.get("runner_up_id"),
        runner_up_distance_deg=_opt_float(row.get("runner_up_distance_deg")),
        tie_margin_deg=_opt_float(row.get("tie_margin_deg")),
        n_candidates=int(row.get("n_candidates", len(pool))),
        pool=pool,
        arc_points=tuple(
            (float(p[0]), float(p[1]), float(p[2]))
            for p in (row.get("arc_points") or [])
        ),
        # Absent is None, never 0.0: zero is a real azimuth, and defaulting to
        # it would tell the loop finder every branch leaves at the same place.
        port_azimuth_deg=_opt_float(row.get("port_azimuth_deg")),
        verified=bool(row.get("verified", True)),
        connector_method=str(row.get("connector_method", "")),
        seed_direction=_opt_vec3(row.get("seed_direction")),
        connection_direction=_opt_vec3(row.get("connection_direction")),
    )


def _opt_float(value: Any) -> float | None:
    """Coerce a JSON scalar to float, passing None through.

    Args:
        value: The stored scalar.

    Returns:
        The float, or None.
    """
    return None if value is None else float(value)


def _opt_vec3(value: Any) -> tuple[float, float, float] | None:
    """Coerce a stored 3-vector to a float tuple, passing None through.

    Args:
        value: The stored list or tuple of three numbers.

    Returns:
        The 3-tuple, or None when absent.
    """
    if value is None:
        return None
    return (float(value[0]), float(value[1]), float(value[2]))
