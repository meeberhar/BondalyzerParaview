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
1. Pool the ``POOL_SIZE`` nearest same-polarity extrema that lie ahead of the
   port and inside the branch's forward cone (``DIRECTION_CONE_DEG``). The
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

Why the ray is the branch's, not a fresh one
--------------------------------------------
The great arc is built with :func:`gba_topology2.src.max_connection.connection_ray`
in ``"port_tangent"`` mode: the same port on the excision boundary and the same
outward bearing Step 3 uses. Two steps measuring the same seed must measure it
in the same direction, or a branch can be "pointing at" one minimum for the
boundary and a different one for the vertex.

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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from gba_topology2.src.max_connection import (
    ARC_SAMPLES,
    ConnectionRay,
    ConnectionTarget,
    connection_ray,
    target_frame_angles,
)
from gba_topology2.src.saddle_launch import LaunchBranch, SaddleLaunchSeed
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
    "DIRECTION_CONE_DEG",
    "POOL_SIZE",
    "SEPARATION_EPS_DEG",
    "TIE_MARGIN_DEG",
    "VERTEX_STATUSES",
    "VertexCandidate",
    "VertexTarget",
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
# the seed's bearing is measured on the excision ring, and a legitimate branch
# whose target sits well off the great circle is exactly the case the operator
# wants resolved. The gate exists to stop a branch claiming the nearest
# extremum BEHIND it, not to reject wide angles.
DIRECTION_CONE_DEG = 45.0

# The four verdicts a branch can receive, in decreasing order of confidence.
VERTEX_STATUSES: tuple[str, ...] = (
    "unique",
    "tie_broken",
    "ambiguous",
    "no_target",
)

# Branch kind -> the polarity of the extremum it targets. Ascent climbs to a
# maximum, descent drains to a minimum; there is no third case.
_TARGET_POLARITY: dict[str, str] = {"ascent": "maximum", "descent": "minimum"}

# Which determinant named the target.
_DECIDER_DISTANCE = "distance"
_DECIDER_SEPARATION = "separation"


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
        along_deg: Arc-length along the great arc from the launch port to the
            candidate's closest point. Always positive -- a candidate behind
            the port is rejected.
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
        decider: ``"distance"`` / ``"separation"`` -- which parameter named the
            target; empty string when there is no target.
        distance_deg: Saddle-to-target great-circle distance.
        separation_deg: The same angle under the name the basin tables use, so
            a vertex row and a Step 3 connector row read alike.
        cross_track_deg: Target's separation from the launch great arc.
        target_value: Field value at the target.
        runner_up_id: Nearest pooled candidate that was NOT chosen.
        runner_up_distance_deg: Its distance.
        tie_margin_deg: ``runner_up_distance - distance``; the evidence behind
            the ``"unique"`` verdict.
        n_candidates: Size of the pooled set the decision was made from.
        pool: The pooled candidates, ordered by (distance, |cross|, id).
        arc_points: Caller-frame polyline saddle-centre to target-centre; empty
            when there is no target.
        verified: True when the source seed's ring converged on the fold order
            the reduction reports.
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
    target_value: float | None = None
    runner_up_id: str | None = None
    runner_up_distance_deg: float | None = None
    tie_margin_deg: float | None = None
    n_candidates: int = 0
    pool: tuple[VertexCandidate, ...] = ()
    arc_points: tuple[tuple[float, float, float], ...] = ()
    verified: bool = True

    @property
    def has_target(self) -> bool:
        """True when a target was designated."""
        return self.target_id is not None


@dataclass(frozen=True)
class _PreparedTarget:
    """A pool entry mapped into the centred unit frame.

    Attributes:
        cp_id: Identifier.
        polarity: ``"maximum"`` / ``"minimum"`` / ``"saddle"``.
        value: Representative field value.
        position_unit: Unit radial in the centred frame.
    """

    cp_id: str
    polarity: str
    value: float
    position_unit: npt.NDArray[np.float64]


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
        prepared.append(
            _PreparedTarget(
                cp_id=str(t.cp_id),
                polarity=t.polarity,
                value=float(t.value),
                position_unit=u,
            )
        )
    prepared.sort(key=lambda t: t.cp_id)
    return prepared


def _score_candidates(
    seed: SaddleLaunchSeed,
    ray: ConnectionRay,
    polarity: str,
    centre_unit: npt.NDArray[np.float64],
    prepared: Sequence[_PreparedTarget],
    cone_rad: float,
) -> list[VertexCandidate]:
    """Score every same-polarity extremum against one branch's great arc.

    Args:
        seed: The source saddle, whose own id is excluded from the candidates.
        ray: The branch's great-circle ray.
        polarity: Polarity a candidate must have to be eligible.
        centre_unit: Unit radial of the saddle, for the distance parameter.
        prepared: The pool, centred unit positions, sorted by id.
        cone_rad: Forward-cone half-angle, radians.

    Returns:
        Every candidate ahead of the port and inside the cone, ordered by
        (distance, |cross|, id). Deterministic: the order depends only on the
        candidate SET, never on the caller's list order.
    """
    scored: list[VertexCandidate] = []
    for t in prepared:
        if t.polarity != polarity or t.cp_id == seed.saddle_id:
            continue
        along, cross = target_frame_angles(t.position_unit, ray)
        if along <= 0.0 or abs(cross) > cone_rad:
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
        cone_deg: Forward-cone half-angle of "the general direction".
        sphere_radius: Atom sphere radius, for the emitted arc.
        center: World-frame nucleus; the arc is emitted in the caller's frame.

    Returns:
        A :class:`VertexTarget`. ``status`` is ``"no_target"`` with a null
        ``target_id`` when the cone holds no candidate of the right polarity,
        which includes a degenerate seed whose ray cannot be built.
    """
    polarity = _TARGET_POLARITY.get(branch.kind, "")
    centre_unit = unit(np.asarray(seed.saddle_position, dtype=np.float64))
    ray = connection_ray(seed, branch, "port_tangent", 1.0)
    verified = bool(seed.index_agrees)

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
            verified=verified,
        )

    if centre_unit is None or ray is None or not polarity:
        return _no_target()

    scored = _score_candidates(
        seed, ray, polarity, centre_unit, prepared, math.radians(cone_deg)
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
            verified=verified,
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


def designate_basin_vertices(
    seeds: Sequence[SaddleLaunchSeed],
    targets: Sequence[ConnectionTarget],
    sphere_radius: float,
    center: tuple[float, float, float] | None = None,
    pool_size: int = POOL_SIZE,
    tie_margin_deg: float = TIE_MARGIN_DEG,
    cone_deg: float = DIRECTION_CONE_DEG,
) -> list[VertexTarget]:
    """Designate the basin vertex of every launch branch of every saddle.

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
            Only the extrema of the matching polarity are candidates; saddles
            in the pool are ignored, because a vertex is an extremum.
        sphere_radius: Atom sphere radius.
        center: World-frame nucleus when ``targets`` carry world positions.
        pool_size: How many nearest same-polarity extrema to pool per branch.
        tie_margin_deg: Distance gap that makes a nearest candidate a decision.
        cone_deg: Forward-cone half-angle of "the general direction".

    Returns:
        One :class:`VertexTarget` per (seed, branch), in input order.
        Deterministic: the target depends only on the candidate SET.
    """
    prepared = prepare_vertex_pool(targets, center)
    out: list[VertexTarget] = []
    for seed in seeds:
        for branches in (seed.ascent_branches, seed.descent_branches):
            for i, branch in enumerate(branches):
                out.append(
                    rank_branch_targets(
                        seed=seed,
                        branch=branch,
                        branch_index=i,
                        prepared=prepared,
                        pool_size=pool_size,
                        tie_margin_deg=tie_margin_deg,
                        cone_deg=cone_deg,
                        sphere_radius=sphere_radius,
                        center=center,
                    )
                )
    return out


def summarize_vertex_targets(targets: Sequence[VertexTarget]) -> dict[str, Any]:
    """Aggregate a vertex-target table into the numbers a card reports.

    Args:
        targets: The table from :func:`designate_basin_vertices`.

    Returns:
        Counts by status and polarity, the distance and separation statistics
        that say how clean the field is, and an entry for every branch the rule
        could not resolve, so an ambiguous vertex is attributable rather than
        buried.
    """
    distances = [t.distance_deg for t in targets if t.distance_deg is not None]
    separations = [
        abs(t.cross_track_deg) for t in targets if t.cross_track_deg is not None
    ]
    margins = [t.tie_margin_deg for t in targets if t.tie_margin_deg is not None]
    unresolved = [
        {
            "id": f"{t.saddle_id}/{t.branch_index}",
            "kind": t.kind,
            "status": t.status,
            "distance_deg": t.distance_deg,
            "cross_track_deg": t.cross_track_deg,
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
        "n_no_target": sum(1 for t in targets if t.status == "no_target"),
        "n_by_distance": sum(1 for t in targets if t.decider == _DECIDER_DISTANCE),
        "n_by_separation": sum(1 for t in targets if t.decider == _DECIDER_SEPARATION),
        "mean_distance_deg": float(np.mean(distances)) if distances else 0.0,
        "max_distance_deg": float(max(distances)) if distances else 0.0,
        "mean_separation_deg": float(np.mean(separations)) if separations else 0.0,
        "max_separation_deg": float(max(separations)) if separations else 0.0,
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
        "target_value": target.target_value,
        "runner_up_id": target.runner_up_id,
        "runner_up_distance_deg": target.runner_up_distance_deg,
        "tie_margin_deg": target.tie_margin_deg,
        "n_candidates": target.n_candidates,
        "verified": target.verified,
        "arc_points": [list(p) for p in target.arc_points],
        "pool": [
            {
                "cp_id": c.cp_id,
                "polarity": c.polarity,
                "distance_deg": c.distance_deg,
                "cross_track_deg": c.cross_track_deg,
                "along_deg": c.along_deg,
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
        verified=bool(row.get("verified", True)),
    )


def _opt_float(value: Any) -> float | None:
    """Coerce a JSON scalar to float, passing None through.

    Args:
        value: The stored scalar.

    Returns:
        The float, or None.
    """
    return None if value is None else float(value)
