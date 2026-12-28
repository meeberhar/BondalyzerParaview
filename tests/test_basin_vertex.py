"""Unit tests for the Basin Vertex Targeting subroutine (Basin Locator Step 4).

The rule under test: every launch branch designates the nearest same-polarity
extremum lying in the direction the seed points at. Distance from the saddle is
the PRINCIPAL determinant; when the two nearest are tied on distance, the
separation from the launch great arc decides; when neither separates them, the
target is reported ambiguous.

Every fixture is a unit sphere with the saddle at the north pole, so a branch
at azimuth phi is the meridian phi and a target at colatitude t on that meridian
has distance t from the saddle, along-track (t - RING_DEG) from the port, and
cross-track 0. The frame tests run the same geometry offset from the origin and
require identical answers, because Pd_20K sits at the origin and hides any
centred/world mixup.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from gba_topology2.src.basin_vertex import (
    DIRECTION_CONE_DEG,
    POOL_SIZE,
    TIE_MARGIN_DEG,
    VERTEX_STATUSES,
    VertexTarget,
    designate_basin_vertices,
    prepare_vertex_pool,
    rank_branch_targets,
    summarize_vertex_targets,
    vertex_target_from_state_dict,
    vertex_target_to_state_dict,
)
from gba_topology2.src.max_connection import (
    ARC_SAMPLES,
    ConnectionTarget,
    MaxConnection,
    MinConnection,
)
from gba_topology2.src.saddle_launch import LaunchBranch, SaddleLaunchSeed
from gba_topology2.src.sphere_frame import angular_distance, to_global, unit

R = 1.0
CENTER = (2.0, -1.5, 0.8)
# Excision ring radius used by the fixtures: small, so a target on the branch's
# own meridian at colatitude t has along-track (t - RING_DEG) from the port.
RING_DEG = 3.0


def _pt(
    colat_deg: float, az_deg: float, radius: float = R
) -> tuple[float, float, float]:
    """Point on the sphere at a colatitude from +z and an azimuth from +x."""
    t = math.radians(colat_deg)
    p = math.radians(az_deg)
    return (
        radius * math.sin(t) * math.cos(p),
        radius * math.sin(t) * math.sin(p),
        radius * math.cos(t),
    )


def _branch(
    index: int,
    az_deg: float,
    kind: str = "ascent",
    ring_deg: float = RING_DEG,
) -> LaunchBranch:
    """A branch whose port sits at (ring_deg, az_deg) from the pole."""
    pos = np.array(_pt(ring_deg, az_deg), dtype=np.float64)
    origin = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tangent = pos - float(np.dot(pos, origin)) * origin
    tangent /= float(np.linalg.norm(tangent))
    return LaunchBranch(
        kind=kind,
        sector_index=index,
        tangent_direction=(float(tangent[0]), float(tangent[1]), float(tangent[2])),
        launch_position=(float(pos[0]), float(pos[1]), float(pos[2])),
        sector_width_rad=math.radians(60.0),
        sector_centroid_value=1.0,
    )


def _seed(
    saddle_id: str = "SAD_1",
    n_ascent: int = 2,
    n_descent: int = 2,
    position: tuple[float, float, float] = (0.0, 0.0, 1.0),
    index_agrees: bool = True,
) -> SaddleLaunchSeed:
    """A k-gon saddle with branches evenly spaced in azimuth.

    Ascent branches land at azimuths 0, 180 (k=2) or 0, 120, 240 (k=3); the
    descent branches interleave them, exactly as the cyclic-link sector scan
    produces them.
    """
    ascent = [_branch(i, 360.0 * i / n_ascent, "ascent") for i in range(n_ascent)]
    descent = [
        _branch(i, 360.0 * (i + 0.5) / n_descent, "descent") for i in range(n_descent)
    ]
    return SaddleLaunchSeed(
        saddle_id=saddle_id,
        saddle_position=position,
        saddle_value=0.5,
        vertex_id=-1,
        multiplicity=max(n_ascent, n_descent) - 1,
        fold_order=max(n_ascent, n_descent),
        index_agrees=index_agrees,
        ascent_branches=ascent,
        descent_branches=descent,
        ring_radius_rad=math.radians(RING_DEG),
    )


def _target(
    cp_id: str,
    polarity: str,
    colat_deg: float,
    az_deg: float = 0.0,
    value: float = 0.0,
) -> ConnectionTarget:
    """A pool entry at a spherical position (a point target; no disc needed)."""
    return ConnectionTarget(
        cp_id=cp_id,
        polarity=polarity,
        position=np.array(_pt(colat_deg, az_deg), dtype=np.float64),
        value=value,
    )


def _max(cp_id: str, colat_deg: float, az_deg: float = 0.0) -> ConnectionTarget:
    return _target(cp_id, "maximum", colat_deg, az_deg, value=2.0)


def _min(cp_id: str, colat_deg: float, az_deg: float = 0.0) -> ConnectionTarget:
    return _target(cp_id, "minimum", colat_deg, az_deg, value=-2.0)


def _rank(
    pool: list[ConnectionTarget],
    branch_index: int = 0,
    kind: str = "ascent",
    az_deg: float = 0.0,
    **kwargs: object,
) -> VertexTarget:
    """Rank one ascent (or descent) branch at azimuth ``az_deg`` against a pool."""
    seed = _seed()
    branch = _branch(branch_index, az_deg, kind)
    prepared = prepare_vertex_pool(pool, None)
    return rank_branch_targets(
        seed=seed,
        branch=branch,
        branch_index=branch_index,
        prepared=prepared,
        sphere_radius=R,
        **kwargs,  # type: ignore[arg-type]
    )


# --- the distance parameter is principal --------------------------------------


def test_clear_nearest_wins_on_distance_alone() -> None:
    """A 40 deg gap is a decision, not a coin flip: distance names the target."""
    target = _rank([_max("MAX_NEAR", 20.0), _max("MAX_FAR", 60.0)])

    assert target.target_id == "MAX_NEAR"
    assert target.status == "unique"
    assert target.decider == "distance"
    assert target.distance_deg == pytest.approx(20.0, abs=1e-6)
    assert target.runner_up_id == "MAX_FAR"
    assert target.tie_margin_deg == pytest.approx(40.0, abs=1e-6)


def test_distance_beats_a_target_the_seed_points_at_more_directly() -> None:
    """The nearer extremum wins even when the seed aims harder at the far one.

    This is the request's ordering made explicit: distance is principal, and
    separation is only consulted on a tie. MAX_WIDE is 10 deg away and 10 deg
    off the arc; MAX_STRAIGHT is 40 deg away and dead on the arc.
    """
    target = _rank(
        [
            _max("MAX_WIDE", 10.0, 10.0),
            _max("MAX_STRAIGHT", 40.0, 0.0),
        ]
    )

    assert target.target_id == "MAX_WIDE"
    assert target.status == "unique"
    assert target.cross_track_deg == pytest.approx(
        math.degrees(
            math.asin(math.sin(math.radians(10.0)) * math.sin(math.radians(10.0)))
        ),
        abs=1e-6,
    )


def test_only_the_nearest_pool_size_candidates_are_pooled() -> None:
    """The pool is the first POOL_SIZE, and the record says how big it was."""
    pool = [_max(f"MAX_{i:02d}", 10.0 + 5.0 * i) for i in range(POOL_SIZE + 2)]
    target = _rank(pool)

    assert target.n_candidates == POOL_SIZE
    assert len(target.pool) == POOL_SIZE
    assert [c.cp_id for c in target.pool] == ["MAX_00", "MAX_01", "MAX_02", "MAX_03"]


# --- separation decides the tie ----------------------------------------------


def test_tie_on_distance_is_broken_by_separation_from_the_great_arc() -> None:
    """Two minima 0.5 deg apart in distance: the one the seed aims at wins."""
    target = _rank(
        [
            _max("MAX_ON_AXIS", 20.5, 10.0),
            _max("MAX_AIMED", 20.0, 0.0),
        ]
    )

    assert target.tie_margin_deg is not None
    assert target.tie_margin_deg < TIE_MARGIN_DEG
    assert target.target_id == "MAX_AIMED"
    assert target.status == "tie_broken"
    assert target.decider == "separation"
    assert target.cross_track_deg == pytest.approx(0.0, abs=1e-9)


def test_tie_broken_by_separation_survives_pool_order() -> None:
    """The winner depends on the candidate SET, not the caller's list order."""
    pool = [_max("MAX_ON_AXIS", 20.5, 10.0), _max("MAX_AIMED", 20.0, 0.0)]
    forward = _rank(pool)
    backward = _rank(list(reversed(pool)))

    assert forward.target_id == backward.target_id
    assert forward.status == backward.status


def test_indistinguishable_on_both_parameters_is_ambiguous() -> None:
    """Mirror-symmetric candidates: neither distance nor separation separates them."""
    target = _rank([_max("MAX_A", 20.0, 12.0), _max("MAX_B", 20.0, -12.0)])

    assert target.status == "ambiguous"
    assert target.decider == "separation"
    # Deterministic: the id order decides, and it decides the same way twice.
    assert target.target_id == "MAX_A"
    assert _rank([_max("MAX_B", 20.0, -12.0), _max("MAX_A", 20.0, 12.0)]).target_id == (
        "MAX_A"
    )


def test_status_set_is_the_documented_seven() -> None:
    """The card and the export both switch on this tuple; it must not drift.

    "repaired" is the alternation verdict: the distance-only assignment broke
    the ascent/descent alternation around the saddle and the cone search
    replaced the worst-aligned target. "gradient" is the gate-rejection
    verdict: the distance-only target was occluded or off-angle (> 45 deg) and
    the gradient tracer resolved it. "connector" is the adoption verdict: the
    cone saw nothing and the Step 3 connector's field-resolved target stood in.
    All three rank above "no_target" because they ARE targets.
    """
    assert VERTEX_STATUSES == (
        "unique",
        "tie_broken",
        "ambiguous",
        "repaired",
        "gradient",
        "connector",
        "no_target",
    )


# --- the direction gate -------------------------------------------------------


def test_extremum_behind_the_centre_is_not_a_candidate() -> None:
    """The nearest minimum is not the target when the seed points away from it.

    MIN_BEHIND sits at colatitude 30 deg on the OPPOSITE meridian (azimuth 180)
    from the az-0 branch, so its along-track from the centre is -30 deg: it is
    behind the saddle, outside the ring, and the closest minimum on the sphere.
    It is not in the general direction of the seed, so the forward test drops it.
    """
    target = _rank(
        [_min("MIN_BEHIND", 30.0, 180.0), _min("MIN_AHEAD", 40.0, 0.0)],
        kind="descent",
    )

    assert target.target_id == "MIN_AHEAD"
    assert [c.cp_id for c in target.pool] == ["MIN_AHEAD"]


def test_extremum_outside_the_forward_cone_is_not_a_candidate() -> None:
    """The cone gate is what makes this "in that direction", not "nearest"."""
    # cross-track = asin(sin(60) * sin(60)) = 48.6 deg, outside the 45 deg cone.
    wide = _max("MAX_WIDE", 60.0, 60.0)
    assert (
        math.degrees(
            math.asin(math.sin(math.radians(60.0)) * math.sin(math.radians(60.0)))
        )
        > DIRECTION_CONE_DEG
    )

    target = _rank([wide])
    assert target.status == "no_target"
    assert target.target_id is None
    assert target.n_candidates == 0


def test_cone_gate_is_configurable() -> None:
    """Widening the cone admits the wide candidate; the rule itself is unchanged."""
    wide = _max("MAX_WIDE", 60.0, 60.0)
    assert _rank([wide], cone_deg=60.0).target_id == "MAX_WIDE"


# --- the cone is a bearing, not a latitude ------------------------------------


def abeam_cross_track(target: ConnectionTarget) -> float:
    """The latitude (cross-track) of a fixture target from the az-0 meridian."""
    pos = np.asarray(target.position, dtype=np.float64)
    return math.degrees(math.asin(float(pos[1])))


def test_the_cone_measures_bearing_not_latitude() -> None:
    """A candidate abeam the branch is out, however small its cross-track is.

    MAX_ABEAM is 45 deg from the pole on the meridian 90 deg round from the
    az-0 branch, so its latitude out of the branch's great circle is exactly
    45 deg -- inside a 45 deg LATITUDE gate -- while its bearing is 90 deg:
    the branch points nowhere near it. The latitude version of the gate admits
    it, which is the bug; the bearing version refuses it.
    """
    abeam = _max("MAX_ABEAM", 45.0, 90.0)
    assert abs(abeam_cross_track(abeam)) == pytest.approx(45.0, abs=1e-9)

    target = _rank([abeam])
    assert target.status == "no_target"
    assert target.n_candidates == 0


def test_a_cross_saddle_designates_four_distinct_maxima() -> None:
    """The index -3 regression: a k = 4 saddle feeds FOUR maxima, not two.

    A monkey saddle that has merged with a regular saddle has four ascent ports
    90 deg apart, and by symmetry the maximum ahead of each is the same distance
    from the centre. A latitude cone admits the maxima ahead of the NEIGHBOURING
    ports at 45 deg of latitude, every branch pools two maxima at the same
    distance, the separation tie-break is a mirror-symmetric tie, and the id
    order hands two branches the same maximum. The basin ring that needs all
    four then has two separatrices missing and cannot close.

    This is ``E-SAD_MS25`` in Pd_06_10k_-3saddle: the maxima sit at 45 deg and
    47 deg, and the abeam ones are the CLOSER pair.
    """
    seed = _seed("SAD_X", n_ascent=4, n_descent=4)
    prepared = prepare_vertex_pool(
        [
            _max("MAX_0", 45.0, 0.0),
            _max("MAX_1", 45.0, 90.0),
            _max("MAX_2", 45.0, 180.0),
            _max("MAX_3", 45.0, 270.0),
        ],
        None,
    )
    targets = [
        rank_branch_targets(
            seed=seed,
            branch=seed.ascent_branches[i],
            branch_index=i,
            prepared=prepared,
            sphere_radius=R,
        )
        for i in range(4)
    ]

    assert [t.target_id for t in targets] == [
        "MAX_0",
        "MAX_1",
        "MAX_2",
        "MAX_3",
    ]
    assert all(t.status == "unique" for t in targets)
    assert all(t.cross_track_deg == pytest.approx(0.0, abs=1e-9) for t in targets)
    # The evidence the gate used: each chosen maximum is dead on its own branch.
    assert all(t.bearing_deg == pytest.approx(0.0, abs=1e-9) for t in targets)
    assert all(t.n_candidates == 1 for t in targets)


def test_a_cross_saddle_designates_four_distinct_minima() -> None:
    """The descent half of the same geometry: four minima, four branches."""
    seed = _seed("SAD_X", n_ascent=4, n_descent=4)
    prepared = prepare_vertex_pool(
        [
            _min("MIN_0", 16.0, 45.0),
            _min("MIN_1", 16.0, 135.0),
            _min("MIN_2", 16.0, 225.0),
            _min("MIN_3", 16.0, 315.0),
        ],
        None,
    )
    targets = [
        rank_branch_targets(
            seed=seed,
            branch=seed.descent_branches[i],
            branch_index=i,
            prepared=prepared,
            sphere_radius=R,
        )
        for i in range(4)
    ]

    # Descent ports interleave the ascent ports, at 45, 135, 225, 315.
    assert [t.target_id for t in targets] == ["MIN_0", "MIN_1", "MIN_2", "MIN_3"]
    assert all(t.status == "unique" for t in targets)


def test_a_three_fold_saddle_designates_three_distinct_maxima() -> None:
    """The monkey saddle on its own: k = 3, ports 120 deg apart.

    The latitude floor for a k-fold saddle is 180/k deg, so a 45 deg cone is
    wide enough for k = 4 and k = 3 and blind for k >= 5. The three-fold case is
    the one the dissociated snapshot shows (``E-SAD_MC27``), where the abeam
    maxima are more than twice as far as the aimed one, so distance alone hides
    the defect -- the assertion is that the cone never pools them at all.
    """
    seed = _seed("SAD_X", n_ascent=3, n_descent=3)
    prepared = prepare_vertex_pool(
        [
            _max("MAX_0", 21.0, 0.0),
            _max("MAX_1", 21.0, 120.0),
            _max("MAX_2", 21.0, 240.0),
        ],
        None,
    )
    targets = [
        rank_branch_targets(
            seed=seed,
            branch=seed.ascent_branches[i],
            branch_index=i,
            prepared=prepared,
            sphere_radius=R,
        )
        for i in range(3)
    ]

    assert [t.target_id for t in targets] == ["MAX_0", "MAX_1", "MAX_2"]
    # Each branch pools ONLY its own maximum: the neighbours are 120 deg of
    # bearing away, so the cone refuses them and the pool has no runner-up.
    assert all(t.n_candidates == 1 for t in targets)


def test_port_azimuth_is_the_cyclic_order_of_the_ports() -> None:
    """The recorded azimuth sorts a saddle's branches into the order they leave it.

    The loop finder needs adjacency, and ``branch_index`` is an enumeration, not
    a geometry. The azimuth is measured from the centre in a frame built from
    the centre's own normal, so it is independent of the branch's kind and the
    ascent and descent azimuths interleave.
    """
    seed = _seed("SAD_X", n_ascent=4, n_descent=4)
    rows = [
        rank_branch_targets(
            seed=seed,
            branch=branch,
            branch_index=i,
            prepared=prepare_vertex_pool([_max("MAX_0", 20.0, 0.0)], None),
            sphere_radius=R,
        )
        for i, branch in enumerate(seed.ascent_branches)
    ]
    azimuths = [r.port_azimuth_deg for r in rows]

    assert azimuths == [
        pytest.approx(0.0, abs=1e-6),
        pytest.approx(90.0, abs=1e-6),
        pytest.approx(180.0, abs=1e-6),
        pytest.approx(270.0, abs=1e-6),
    ]
    descent = [
        rank_branch_targets(
            seed=seed,
            branch=branch,
            branch_index=i,
            prepared=prepare_vertex_pool([_min("MIN_0", 20.0, 45.0)], None),
            sphere_radius=R,
        )
        for i, branch in enumerate(seed.descent_branches)
    ]
    assert [r.port_azimuth_deg for r in descent] == [
        pytest.approx(45.0, abs=1e-6),
        pytest.approx(135.0, abs=1e-6),
        pytest.approx(225.0, abs=1e-6),
        pytest.approx(315.0, abs=1e-6),
    ]


def test_port_azimuth_is_none_for_a_degenerate_saddle() -> None:
    """A saddle with no centre has no tangent plane, so it has no azimuth."""
    row = _rank([_max("MAX_1", 20.0)], kind="ascent")
    assert row.port_azimuth_deg == pytest.approx(0.0, abs=1e-6)

    seed = _seed(position=(0.0, 0.0, 0.0))
    degenerate = rank_branch_targets(
        seed=seed,
        branch=seed.ascent_branches[0],
        branch_index=0,
        prepared=prepare_vertex_pool([_max("MAX_1", 20.0)], None),
        sphere_radius=R,
    )
    assert degenerate.port_azimuth_deg is None


# --- the corridor case: a ring bigger than the nearest neighbour ---------------


# Geometry of the Saddle Corridor that reduces to ``E-SAD_MS7`` in
# Pd_06_10K_atom1_params.json: a 20.52 x 3.32 deg ellipse, a descent branch
# running 90 deg off the principal axis, MC71 (pool id MIN_489) dead on that
# branch at 16.48 deg, and MC35 at 58.57 deg / 37.42 deg off the arc.
CORRIDOR_MAJOR_DEG = 20.52
CORRIDOR_MINOR_DEG = 3.32


def _corridor_pool() -> list[ConnectionTarget]:
    """The corridor saddle (with its fitted ellipse) plus its two minima."""
    corridor = ConnectionTarget(
        cp_id="SAD_1",
        polarity="saddle",
        position=np.array(_pt(0.0, 0.0), dtype=np.float64),
        value=0.5,
        angular_radius_rad=math.radians(CORRIDOR_MAJOR_DEG),
        semi_major_rad=math.radians(CORRIDOR_MAJOR_DEG),
        semi_minor_rad=math.radians(CORRIDOR_MINOR_DEG),
        # 90 deg off the az-0 branch, as MS7's axis is off its MC71 branch.
        principal_axis_unit=np.array(_pt(90.0, 90.0), dtype=np.float64),
    )
    return [
        corridor,
        _min("MIN_ON_AXIS", 16.48, 0.0),
        _min("MIN_WIDE", 58.57, 45.4),
    ]


def _rank_corridor(**kwargs: object) -> VertexTarget:
    """Rank the az-0 descent branch of a corridor saddle with a 20.52 deg ring."""
    seed = replace(_seed(), ring_radius_rad=math.radians(CORRIDOR_MAJOR_DEG))
    return rank_branch_targets(
        seed=seed,
        branch=_branch(0, 0.0, "descent", ring_deg=CORRIDOR_MAJOR_DEG),
        branch_index=0,
        prepared=prepare_vertex_pool(_corridor_pool(), None),
        sphere_radius=R,
        **kwargs,  # type: ignore[arg-type]
    )


def test_corridor_neighbour_inside_the_ring_radius_is_still_the_target() -> None:
    """A corridor's ring is bigger than its neighbours, and must not gate them out.

    This is MS7: MC71 sits 16.48 deg away, INSIDE the 20.52 deg circumscribed
    ring radius, dead on the branch (-0.68 deg cross-track). Measuring the cone
    from the port puts the origin 20.52 deg out, so MC71's along-track is
    negative and MC35 -- 3.6x farther and 37 deg off the arc -- wins. Measuring
    it from the centre designates MC71, which is what the field says.
    """
    target = _rank_corridor()

    assert target.target_id == "MIN_ON_AXIS"
    assert target.status == "unique"
    assert target.decider == "distance"
    assert target.distance_deg == pytest.approx(16.48, abs=1e-6)
    assert target.cross_track_deg == pytest.approx(0.0, abs=1e-9)
    # MC35's bearing is 45.41 deg, so the bearing cone drops it from the pool:
    # a pool of one has no runner-up, and distance decides it outright.
    assert target.runner_up_id is None
    assert [c.cp_id for c in target.pool] == ["MIN_ON_AXIS"]


def test_corridor_widening_the_cone_admits_the_abeam_neighbour() -> None:
    """The corridor's abeam minimum is excluded by the CONE, not by the core.

    The companion to the test above: widening the cone by a fraction of a
    degree brings MC35 back into the pool, which proves the 45.41 deg bearing is
    what excluded it and that the directional core was never in the way.
    """
    wide = _rank_corridor(cone_deg=46.0)

    assert wide.target_id == "MIN_ON_AXIS"
    assert [c.cp_id for c in wide.pool] == ["MIN_ON_AXIS", "MIN_WIDE"]
    assert wide.runner_up_id == "MIN_WIDE"


def test_corridor_core_exclusion_uses_the_fitted_ellipse_not_the_ring() -> None:
    """The boundary is directional: the ellipse admits what the circle rejects.

    Same geometry, isotropic boundary. A 20.52 deg circle around the saddle
    covers MC71, so the honest fitted ellipse -- 3.32 deg wide transverse to a
    corridor -- is what lets the neighbour through. Forcing the isotropic radius
    back in reproduces the bug, which is the evidence that the directional
    radius is load-bearing and not decoration.
    """
    isotropic = _rank_corridor(core_radius_deg=CORRIDOR_MAJOR_DEG)

    # The core swallows MC71 and the cone already refuses MC35, so the branch
    # designates nothing: the neighbour is reachable ONLY through the ellipse.
    assert isotropic.target_id is None
    assert isotropic.status == "no_target"
    assert isotropic.pool == ()
    assert (
        _rank_corridor(core_radius_deg=CORRIDOR_MAJOR_DEG, cone_deg=46.0).target_id
        == "MIN_WIDE"
    )


# --- polarity -----------------------------------------------------------------


def test_ascent_targets_maxima_and_descent_targets_minima() -> None:
    """Every launch seed is associated with either a maximum or a minimum."""
    pool = [_max("MAX_1", 25.0), _min("MIN_1", 25.0), _target("SAD_9", "saddle", 25.0)]

    up = _rank(pool, kind="ascent")
    down = _rank(pool, kind="descent")

    assert up.target_id == "MAX_1"
    assert up.polarity == "maximum"
    assert down.target_id == "MIN_1"
    assert down.polarity == "minimum"


def test_branch_with_no_candidate_of_its_polarity_has_no_target() -> None:
    """A saddle ringed only by minima has no maximum vertices; say so, don't guess."""
    target = _rank([_min("MIN_1", 20.0), _min("MIN_2", 25.0)], kind="ascent")

    assert target.status == "no_target"
    assert target.target_id is None
    assert target.arc_points == ()
    assert not target.has_target


def test_the_saddle_itself_is_never_its_own_target() -> None:
    """A saddle in the pool with the seed's id is excluded, not ranked."""
    pool = [_target("SAD_1", "maximum", 5.0, 0.0, value=0.5), _max("MAX_1", 25.0)]
    assert _rank(pool).target_id == "MAX_1"


def test_degenerate_saddle_at_the_centre_has_no_target() -> None:
    """A saddle at the nucleus has no radial, so no arc and no verdict."""
    seed = replace(_seed(), saddle_position=(0.0, 0.0, 0.0))
    target = rank_branch_targets(
        seed=seed,
        branch=_branch(0, 0.0),
        branch_index=0,
        prepared=prepare_vertex_pool([_max("MAX_1", 25.0)], None),
        sphere_radius=R,
    )
    assert target.status == "no_target"


# --- the arc ------------------------------------------------------------------


def test_arc_is_a_great_circle_on_the_sphere_from_saddle_to_target() -> None:
    """The drawn vertex arc starts at the saddle, ends at the target, stays on R."""
    target = _rank([_max("MAX_1", 40.0)])
    pts = np.asarray(target.arc_points, dtype=np.float64)

    assert len(pts) == ARC_SAMPLES + 1
    assert np.linalg.norm(pts, axis=1) == pytest.approx(R, abs=1e-9)
    assert pts[0] == pytest.approx(np.array([0.0, 0.0, 1.0]), abs=1e-9)
    assert pts[-1] == pytest.approx(np.asarray(_pt(40.0, 0.0)), abs=1e-9)
    # Every sample lies on the meridian the target is on: a great circle, not a
    # chord sagging through the sphere.
    assert np.allclose(pts[:, 1], 0.0, atol=1e-12)


def test_antipodal_target_degenerates_to_the_chord() -> None:
    """No unique geodesic to the antipode, so the honest two-point drawing."""
    target = _rank([_max("MAX_ANTIPODE", 180.0)])
    assert len(target.arc_points) == 2


def test_extremum_inside_the_excision_ring_is_not_a_candidate() -> None:
    """The degenerate core is not a vertex: a candidate must clear the boundary.

    MAX_CORE sits at colatitude 0.0001, deep inside the 3 deg ring. Under the
    centre-anchored cone its along-track is positive, so the forward test alone
    would admit it; it is the DIRECTIONAL core exclusion that rejects it, the
    saddle's own boundary read toward the candidate. It is the closest maximum
    on the sphere and it is not a candidate -- the same region Step 3 excises,
    for the same reason: the field inside the boundary is the noise the boundary
    exists to exclude.
    """
    target = _rank([_max("MAX_CORE", 0.0001), _max("MAX_OUTSIDE", 12.0)])

    assert [c.cp_id for c in target.pool] == ["MAX_OUTSIDE"]
    assert target.target_id == "MAX_OUTSIDE"


# --- frame invariance ---------------------------------------------------------


def test_offset_nucleus_gives_identical_verdicts_and_world_arcs() -> None:
    """The rule is frame-independent, and the arcs come back in the caller's frame.

    The frame contract is Step 3's: the SEEDS are centred (the ray normalises
    raw positions, which is only a radial in the centred frame) and the POOL
    carries the caller's world positions, mapped in by ``center``. The arcs are
    emitted back out into the caller's frame.
    """
    pool_centred = [_max("MAX_NEAR", 20.0), _max("MAX_FAR", 60.0)]
    pool_world = [
        ConnectionTarget(
            cp_id=t.cp_id,
            polarity=t.polarity,
            position=np.array(
                to_global(np.asarray(t.position), CENTER), dtype=np.float64
            ),
            value=t.value,
        )
        for t in pool_centred
    ]

    in_world = rank_branch_targets(
        seed=_seed(),
        branch=_branch(0, 0.0),
        branch_index=0,
        prepared=prepare_vertex_pool(pool_world, CENTER),
        sphere_radius=R,
        center=CENTER,
    )
    in_centred = _rank(pool_centred)

    assert in_world.target_id == in_centred.target_id
    assert in_world.distance_deg == pytest.approx(in_centred.distance_deg, abs=1e-9)
    assert in_world.cross_track_deg == pytest.approx(
        in_centred.cross_track_deg, abs=1e-9
    )
    # The arc is emitted in the caller's (world) frame: the endpoint is the
    # target's world position, on the sphere of radius R about CENTER.
    end = np.asarray(in_world.arc_points[-1], dtype=np.float64)
    assert end == pytest.approx(np.asarray(_pt(20.0, 0.0)) + np.array(CENTER), abs=1e-9)
    start = np.asarray(in_world.arc_points[0], dtype=np.float64)
    assert start == pytest.approx(
        np.array([0.0, 0.0, 1.0]) + np.array(CENTER), abs=1e-9
    )


# --- the batch API ------------------------------------------------------------


def test_simple_saddle_designates_two_maxima_and_two_minima() -> None:
    """k=2: two ascent vertices and two descent vertices, one per branch."""
    pool = [
        _max("MAX_E", 25.0, 0.0),
        _max("MAX_W", 25.0, 180.0),
        _min("MIN_N", 25.0, 90.0),
        _min("MIN_S", 25.0, 270.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)

    assert len(rows) == 4
    assert [r.kind for r in rows] == ["ascent", "ascent", "descent", "descent"]
    assert [r.branch_index for r in rows] == [0, 1, 0, 1]
    assert sorted(r.target_id or "" for r in rows if r.kind == "ascent") == [
        "MAX_E",
        "MAX_W",
    ]
    assert sorted(r.target_id or "" for r in rows if r.kind == "descent") == [
        "MIN_N",
        "MIN_S",
    ]
    assert all(r.status == "unique" for r in rows)


def test_monkey_saddle_designates_three_and_three() -> None:
    """k=3: the same rule, three ascent vertices and three descent vertices."""
    pool = [_max(f"MAX_{i}", 25.0, 360.0 * i / 3) for i in range(3)] + [
        _min(f"MIN_{i}", 25.0, 360.0 * (i + 0.5) / 3) for i in range(3)
    ]
    rows = designate_basin_vertices(
        [_seed(n_ascent=3, n_descent=3)], pool, sphere_radius=R
    )

    assert len(rows) == 6
    assert sum(1 for r in rows if r.kind == "ascent") == 3
    assert sum(1 for r in rows if r.kind == "descent") == 3
    assert all(r.has_target for r in rows)


def test_rows_are_ordered_by_seed_then_branch() -> None:
    """The join key (saddle_id, branch_index, kind) is stable across rebuilds."""
    seeds = [_seed("SAD_A"), _seed("SAD_B")]
    rows = designate_basin_vertices(seeds, [_max("MAX_1", 25.0)], sphere_radius=R)

    assert [(r.saddle_id, r.kind, r.branch_index) for r in rows] == [
        ("SAD_A", "ascent", 0),
        ("SAD_A", "ascent", 1),
        ("SAD_A", "descent", 0),
        ("SAD_A", "descent", 1),
        ("SAD_B", "ascent", 0),
        ("SAD_B", "ascent", 1),
        ("SAD_B", "descent", 0),
        ("SAD_B", "descent", 1),
    ]


def test_provisional_seed_marks_its_rows_unverified() -> None:
    """The ring's verdict travels with the vertex, as it does on Step 3."""
    rows = designate_basin_vertices(
        [_seed(index_agrees=False)], [_max("MAX_1", 25.0)], sphere_radius=R
    )
    assert all(not r.verified for r in rows)


def test_pool_order_does_not_change_the_table() -> None:
    """Determinism: shuffling the pool cannot move a vertex."""
    pool = [
        _max("MAX_A", 20.0, 8.0),
        _max("MAX_B", 20.4, 1.0),
        _min("MIN_C", 22.0, 180.0),
    ]
    forward = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    backward = designate_basin_vertices(
        [_seed()], list(reversed(pool)), sphere_radius=R
    )

    assert [r.target_id for r in forward] == [r.target_id for r in backward]
    assert [r.status for r in forward] == [r.status for r in backward]


# --- the summary --------------------------------------------------------------


def test_summary_counts_statuses_deciders_and_unresolved_rows() -> None:
    """The card reads counts, not the table; every branch must be counted once."""
    rows = [
        _rank([_max("MAX_NEAR", 20.0), _max("MAX_FAR", 60.0)]),
        _rank(
            [_max("MAX_ON_AXIS", 20.5, 10.0), _max("MAX_AIMED", 20.0, 0.0)],
            branch_index=1,
        ),
        _rank([_max("MAX_A", 20.0, 12.0), _max("MAX_B", 20.0, -12.0)]),
        _rank([_min("MIN_1", 20.0)], kind="descent"),
        _rank([], kind="ascent"),
    ]
    stats = summarize_vertex_targets(rows)

    assert stats["n_branches"] == 5
    # Row 1 (clear nearest) and row 4 (the only minimum in the cone -- a pool
    # of one has no runner-up, so distance decides it outright) are unique.
    assert stats["n_unique"] == 2
    assert stats["n_tie_broken"] == 1
    assert stats["n_ambiguous"] == 1
    assert stats["n_no_target"] == 1
    assert stats["n_targeted"] == 4
    assert stats["n_by_distance"] == 2
    assert stats["n_by_separation"] == 2
    assert stats["n_ascent"] == 4
    assert stats["n_descent"] == 1
    assert stats["n_saddles"] == 1
    assert stats["mean_distance_deg"] == pytest.approx(20.0, abs=1e-6)
    assert stats["max_distance_deg"] == pytest.approx(20.0, abs=1e-6)
    # The mirror-symmetric row has two candidates at the SAME distance, so the
    # smallest margin in the table is exactly zero -- the number that says the
    # field did not separate them.
    assert stats["min_tie_margin_deg"] == pytest.approx(0.0, abs=1e-12)
    # Every unresolved branch is attributable by (saddle, branch) id.
    assert {u["status"] for u in stats["unresolved"]} == {"ambiguous", "no_target"}
    assert all(u["id"].startswith("SAD_1/") for u in stats["unresolved"])


def test_summary_of_an_empty_table_is_zeros_not_nan() -> None:
    """A field with no seeded saddles must not divide by zero."""
    stats = summarize_vertex_targets([])
    assert stats["n_branches"] == 0
    assert stats["mean_distance_deg"] == 0.0
    assert stats["max_separation_deg"] == 0.0
    assert stats["max_bearing_deg"] == 0.0
    assert stats["unresolved"] == []


def test_summary_reports_the_worst_bearing_the_cone_admitted() -> None:
    """The bearing maximum is the tightest margin in the table.

    A cone is a gate, so the number that matters is the widest angle it let
    through: a field whose worst target sits at 44.9 deg of a 45 deg cone is one
    parameter change away from designating nothing.
    """
    stats = summarize_vertex_targets(
        [
            _rank([_max("MAX_NEAR", 20.0), _max("MAX_FAR", 60.0)]),
            _rank([_max("MAX_WIDE", 20.0, 30.0)]),
        ]
    )

    assert stats["max_bearing_deg"] == pytest.approx(30.0, abs=1e-6)
    assert stats["mean_bearing_deg"] == pytest.approx(15.0, abs=1e-6)


# --- the export round trip ----------------------------------------------------


def test_state_dict_round_trips_a_targeted_row() -> None:
    """A saved snapshot redraws the same arcs and reports the same numbers."""
    row = _rank([_max("MAX_NEAR", 20.0), _max("MAX_FAR", 60.0)])
    back = vertex_target_from_state_dict(vertex_target_to_state_dict(row))

    assert back.target_id == row.target_id
    assert back.status == row.status
    assert back.decider == row.decider
    assert back.distance_deg == pytest.approx(row.distance_deg or 0.0, abs=1e-12)
    assert back.tie_margin_deg == pytest.approx(row.tie_margin_deg or 0.0, abs=1e-12)
    assert np.asarray(back.arc_points) == pytest.approx(
        np.asarray(row.arc_points), abs=1e-12
    )
    assert [c.cp_id for c in back.pool] == [c.cp_id for c in row.pool]
    assert back.verified == row.verified
    # The port azimuth is what the loop finder uses for cyclic adjacency, so a
    # snapshot that loses it silently degrades the rings of a high-order saddle.
    assert back.port_azimuth_deg == pytest.approx(
        row.port_azimuth_deg or 0.0, abs=1e-12
    )
    assert [c.bearing_deg for c in back.pool] == [c.bearing_deg for c in row.pool]


def test_state_dict_of_a_pre_azimuth_snapshot_has_no_port_azimuth() -> None:
    """A row saved before the field existed rehydrates as None, not 0.0.

    Zero is a real azimuth, so defaulting a missing field to it would make the
    loop finder believe every branch of a saddle leaves at the same place.
    """
    row = _rank([_max("MAX_NEAR", 20.0)])
    stored = vertex_target_to_state_dict(row)
    del stored["port_azimuth_deg"]
    back = vertex_target_from_state_dict(stored)

    assert back.port_azimuth_deg is None


def test_state_dict_round_trips_a_no_target_row() -> None:
    """A null target is a legitimate stored value, not a row to drop."""
    row = _rank([_min("MIN_1", 20.0)], kind="ascent")
    back = vertex_target_from_state_dict(vertex_target_to_state_dict(row))

    assert back.target_id is None
    assert back.status == "no_target"
    assert back.distance_deg is None
    assert back.arc_points == ()


def test_state_dict_is_json_safe() -> None:
    """The exporter json.dumps()s the metrics, so no numpy scalars may survive."""
    import json

    row = _rank([_max("MAX_NEAR", 20.0), _max("MAX_FAR", 60.0)])
    json.dumps(vertex_target_to_state_dict(row))


def test_arc_endpoints_are_the_saddle_and_the_target_unit_radials() -> None:
    """The arc's own geometry is the record's claim; check it, not a constant."""
    row = _rank([_max("MAX_1", 37.0, 15.0)])
    start = unit(np.asarray(row.arc_points[0], dtype=np.float64))
    end = unit(np.asarray(row.arc_points[-1], dtype=np.float64))
    assert start is not None and end is not None
    assert math.degrees(angular_distance(start, end)) == pytest.approx(
        row.distance_deg or 0.0, abs=1e-6
    )


# --- connector adoption (the arwen atom 9 fix) --------------------------------
#
# SAD_8294's descent branch 1 was gate "behind" for the straight ray, the Step
# 3 gradient fall reached E-MIN_MC4, and the vertex table -- reading nothing
# from Step 3 -- drew nothing. The adoption rule lets a "no_target" branch take
# the connector's field-resolved target, recorded under its own status.


def _descent_conn(
    saddle_id: str = "SAD_1",
    branch_index: int = 0,
    min_id: str | None = "MIN_BEHIND",
    status: str = "connected",
    method: str = "gradient",
) -> MinConnection:
    """A Step 3 descent record; the arc is the traced valley."""
    return MinConnection(
        saddle_id=saddle_id,
        branch_index=branch_index,
        min_id=min_id,
        status=status,
        direction_mode="port_tangent",
        cross_track_deg=None,
        along_track_deg=120.0,
        separation_deg=120.0,
        arc_points=((0.0, 0.0, 1.0), (0.5, 0.5, 0.7), _pt(120.0, 90.0)),
        saddle_value=0.5,
        min_value=-2.0 if min_id else None,
        verified=True,
        method=method,
    )


def _ascent_conn(
    saddle_id: str = "SAD_1",
    branch_index: int = 0,
    max_id: str | None = "MAX_BEHIND",
    status: str = "connected",
) -> MaxConnection:
    """A Step 3 ascent record."""
    return MaxConnection(
        saddle_id=saddle_id,
        branch_index=branch_index,
        max_id=max_id,
        status=status,
        direction_mode="port_tangent",
        cross_track_deg=0.0,
        along_track_deg=100.0,
        separation_deg=100.0,
        mutual=False,
        arc_points=((0.0, 0.0, 1.0), _pt(100.0, 0.0)),
        saddle_value=0.5,
        max_value=2.0 if max_id else None,
        verified=True,
    )


def test_no_target_branch_adopts_its_connected_connector() -> None:
    """A branch with no remaining candidate adopts its connected connector."""
    rows = designate_basin_vertices(
        [_seed()],
        [_min("MIN_BEHIND", 120.0, 90.0)],
        sphere_radius=R,
        connectors=[_descent_conn(branch_index=1)],
    )
    descent1 = next(r for r in rows if r.kind == "descent" and r.branch_index == 1)

    assert descent1.status == "connector"
    assert descent1.decider == "connector"
    assert descent1.target_id == "MIN_BEHIND"
    assert descent1.connector_method == "gradient"
    assert descent1.distance_deg == pytest.approx(120.0, abs=1e-6)
    assert descent1.has_target


def test_adoption_carries_the_connector_arc() -> None:
    """The drawing shows the path the field walked, not a chord."""
    rows = designate_basin_vertices(
        [_seed()],
        [_min("MIN_BEHIND", 120.0, 90.0)],
        sphere_radius=R,
        connectors=[_descent_conn(branch_index=1)],
    )
    descent1 = next(r for r in rows if r.kind == "descent" and r.branch_index == 1)

    assert descent1.arc_points == ((0.0, 0.0, 1.0), (0.5, 0.5, 0.7), _pt(120.0, 90.0))


def test_a_distance_resolved_branch_never_adopts() -> None:
    """Adoption is for no_target only; a distance target stands."""
    rows = designate_basin_vertices(
        [_seed()],
        [_min("MIN_NEAR", 25.0, 90.0), _min("MIN_S", 25.0, 270.0)],
        sphere_radius=R,
        connectors=[_descent_conn(min_id="MIN_FAR_AWAY")],
    )
    descent0 = next(r for r in rows if r.kind == "descent" and r.branch_index == 0)

    assert descent0.status == "unique"
    assert descent0.target_id == "MIN_NEAR"
    assert descent0.connector_method == ""


def test_occluded_connector_names_nothing_and_is_not_adopted() -> None:
    """An occluded connector carries no target, so it cannot rescue a branch."""
    rows = designate_basin_vertices(
        [_seed()],
        [_min("MIN_BEHIND", 120.0, 90.0)],
        sphere_radius=R,
        connectors=[_descent_conn(branch_index=1, status="occluded", min_id=None)],
    )
    descent1 = next(r for r in rows if r.kind == "descent" and r.branch_index == 1)

    assert descent1.status == "no_target"
    assert descent1.target_id is None


def test_ascent_connector_feeds_only_ascent_branches() -> None:
    """The join is (saddle_id, branch_index, kind); polarity cannot cross."""
    rows = designate_basin_vertices(
        [_seed()],
        [_max("MAX_BEHIND", 100.0, 0.0)],
        sphere_radius=R,
        connectors=[_ascent_conn(branch_index=1)],
    )
    ascent1 = next(r for r in rows if r.kind == "ascent" and r.branch_index == 1)
    descent0 = next(r for r in rows if r.kind == "descent" and r.branch_index == 0)

    assert ascent1.status == "connector"
    assert ascent1.target_id == "MAX_BEHIND"
    assert descent0.status == "no_target"


def test_adoption_leaves_distance_null_for_a_target_outside_the_pool() -> None:
    """A connector to a CP the vertex pool does not carry gets no invented number."""
    rows = designate_basin_vertices(
        [_seed()],
        [],
        sphere_radius=R,
        connectors=[_descent_conn(branch_index=1)],
    )
    descent1 = next(r for r in rows if r.kind == "descent" and r.branch_index == 1)

    assert descent1.status == "connector"
    assert descent1.target_id == "MIN_BEHIND"
    assert descent1.distance_deg is None


def test_connector_rows_round_trip_through_the_state_dict() -> None:
    """The method that justified the adoption survives the snapshot."""
    rows = designate_basin_vertices(
        [_seed()],
        [_min("MIN_BEHIND", 120.0, 90.0)],
        sphere_radius=R,
        connectors=[_descent_conn(branch_index=1)],
    )
    descent1 = next(r for r in rows if r.kind == "descent" and r.branch_index == 1)
    back = vertex_target_from_state_dict(vertex_target_to_state_dict(descent1))

    assert back.status == "connector"
    assert back.connector_method == "gradient"
    assert back.arc_points == descent1.arc_points


def test_summary_counts_connector_verdicts() -> None:
    """The card must be able to show which vertices the field resolved."""
    rows = designate_basin_vertices(
        [_seed()],
        [_min("MIN_BEHIND", 120.0, 90.0)],
        sphere_radius=R,
        connectors=[_descent_conn(branch_index=1)],
    )
    stats = summarize_vertex_targets(rows)

    assert stats["n_connector"] == 1
    assert stats["n_by_connector"] == 1


# --- distance-only designation -------------------------------------------------


def test_distance_only_assigns_one_to_one_without_duplicates() -> None:
    """Each branch gets a distinct candidate; no candidate is assigned twice."""
    pool = [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 25.0, 180.0),
        _max("MAX_C", 30.0, 0.0),
        _min("MIN_A", 20.0, 90.0),
        _min("MIN_B", 25.0, 270.0),
        _min("MIN_C", 30.0, 90.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    ascent = [r.target_id for r in rows if r.kind == "ascent"]
    descent = [r.target_id for r in rows if r.kind == "descent"]
    assert len(set(ascent)) == 2
    assert len(set(descent)) == 2
    assert set(ascent) == {"MAX_A", "MAX_B"}
    assert set(descent) == {"MIN_A", "MIN_B"}


def test_distance_only_accepts_an_off_axis_nearest_candidate() -> None:
    """The old 45 deg cone no longer rejects a nearest candidate."""
    pool = [
        _max("MAX_OFF", 20.0, 60.0),
        _max("MAX_ON", 30.0, 180.0),
        _min("MIN_A", 20.0, 90.0),
        _min("MIN_B", 20.0, 270.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    ascent = [r for r in rows if r.kind == "ascent"]
    assert any(r.target_id == "MAX_OFF" for r in ascent)


def test_distance_only_branch_with_no_remaining_candidate_is_no_target() -> None:
    """When the candidate set is smaller than the branch count, the extra branch fails."""
    pool = [_max("MAX_ONLY", 20.0, 0.0)]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    ascent = [r for r in rows if r.kind == "ascent"]
    assert sum(1 for r in ascent if r.status == "no_target") == 1
    assert sum(1 for r in ascent if r.status == "unique") == 1


# --- alternation repair -------------------------------------------------------


def _alternating_pool() -> list[ConnectionTarget]:
    """A pool whose nearest targets alternate around the saddle."""
    return [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 20.0, 180.0),
        _min("MIN_A", 20.0, 90.0),
        _min("MIN_B", 20.0, 270.0),
    ]


def test_alternating_saddle_is_left_untouched() -> None:
    """A saddle whose kinds alternate passes and keeps its distance targets."""
    rows = designate_basin_vertices([_seed()], _alternating_pool(), sphere_radius=R)

    assert all(r.status == "unique" for r in rows)
    assert all(r.decider == "distance" for r in rows)
    assert {r.target_id for r in rows} == {"MAX_A", "MAX_B", "MIN_A", "MIN_B"}


def test_non_alternating_saddle_drops_the_worst_aligned_target() -> None:
    """Two descent targets on the same side: the far-off one is dropped."""
    pool = [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 20.0, 180.0),
        _min("MIN_A", 20.0, 80.0),
        _min("MIN_B", 25.0, 100.0),
        _min("MIN_C", 40.0, 270.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    descent = {r.branch_index: r for r in rows if r.kind == "descent"}

    # Descent 1 (port 270) was handed MIN_B at 100 deg: 170 deg off its port.
    assert descent[1].status == "repaired"
    assert descent[1].decider == "alternation"
    assert descent[1].target_id == "MIN_C"
    # Descent 0 keeps the target it was already aligned with.
    assert descent[0].target_id == "MIN_A"


def test_repair_leaves_no_target_when_the_cone_is_empty() -> None:
    """A cone with no candidate leaves the branch no_target, not invented."""
    pool = [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 20.0, 180.0),
        _min("MIN_A", 20.0, 80.0),
        _min("MIN_B", 25.0, 100.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    descent = {r.branch_index: r for r in rows if r.kind == "descent"}

    assert descent[1].status == "no_target"
    assert descent[1].target_id is None


def test_repair_may_reuse_a_target_already_claimed_by_another_saddle() -> None:
    """The cone search does not enforce uniqueness across saddles."""
    pool = [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 20.0, 180.0),
        _min("MIN_A", 20.0, 80.0),
        _min("MIN_B", 25.0, 100.0),
        _min("MIN_C", 40.0, 270.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    descent = {r.branch_index: r for r in rows if r.kind == "descent"}

    assert descent[1].target_id == "MIN_C"
    assert descent[0].target_id == "MIN_A"


def test_repair_allows_both_branches_of_a_kind_to_share_a_target() -> None:
    """A target may serve both branches of a kind when the cone finds only it."""
    pool = [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 20.0, 180.0),
        _min("MIN_A", 20.0, 80.0),
        _min("MIN_B", 25.0, 100.0),
        _min("MIN_C", 40.0, 270.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    descent = {r.branch_index: r for r in rows if r.kind == "descent"}

    assert descent[1].target_id == "MIN_C"
    assert descent[0].target_id == "MIN_A"


def test_repair_is_deterministic() -> None:
    """Two runs on the same pool produce the same rows."""
    pool = [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 20.0, 180.0),
        _min("MIN_A", 20.0, 80.0),
        _min("MIN_B", 25.0, 100.0),
        _min("MIN_C", 40.0, 270.0),
    ]
    first = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    second = designate_basin_vertices([_seed()], pool, sphere_radius=R)

    assert [(r.kind, r.branch_index, r.target_id, r.status) for r in first] == [
        (r.kind, r.branch_index, r.target_id, r.status) for r in second
    ]


def test_summary_counts_repaired_rows() -> None:
    """The card can count the alternation repairs."""
    pool = [
        _max("MAX_A", 20.0, 0.0),
        _max("MAX_B", 20.0, 180.0),
        _min("MIN_A", 20.0, 80.0),
        _min("MIN_B", 25.0, 100.0),
        _min("MIN_C", 40.0, 270.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    stats = summarize_vertex_targets(rows)

    assert stats["n_repaired"] == 1
    assert stats["n_by_alternation"] == 1
    assert stats["n_alternation_failed"] == 1


# --- connection direction and the aim angle ----------------------------------


def test_connection_direction_points_along_the_great_circle() -> None:
    """The tangent at the saddle toward a target on its own meridian."""
    from gba_topology2.src.basin_vertex import connection_direction

    centre = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    target = np.array(_pt(20.0, 0.0), dtype=np.float64)
    direction = connection_direction(centre, target)

    assert direction is not None
    assert direction[0] == pytest.approx(1.0, abs=1e-9)
    assert direction[1] == pytest.approx(0.0, abs=1e-9)
    assert direction[2] == pytest.approx(0.0, abs=1e-9)


def test_connection_direction_is_none_for_degenerate_geometry() -> None:
    """Coincident and antipodal targets have no unique great circle."""
    from gba_topology2.src.basin_vertex import connection_direction

    centre = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert connection_direction(centre, centre) is None
    assert connection_direction(centre, -centre) is None


def test_distance_only_rows_carry_the_aim_angle_and_directions() -> None:
    """The gate metric and both direction vectors are populated."""
    pool = [_max("MAX_A", 20.0, 0.0), _max("MAX_B", 20.0, 180.0)]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    ascent = [r for r in rows if r.kind == "ascent"]

    assert all(r.bearing_deg is not None for r in ascent)
    assert all(r.cross_track_deg is not None for r in ascent)
    assert all(r.seed_direction is not None for r in ascent)
    assert all(r.connection_direction is not None for r in ascent)
    # A target on the branch's own meridian is aimed at exactly.
    assert all(r.bearing_deg == pytest.approx(0.0, abs=1e-6) for r in ascent)


def test_aim_angle_is_the_angle_between_seed_and_connection() -> None:
    """The bearing equals the angle between the two stored unit vectors."""
    pool = [_max("MAX_A", 20.0, 0.0), _max("MAX_B", 20.0, 180.0)]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    row = next(r for r in rows if r.kind == "ascent" and r.target_id == "MAX_A")

    assert row.seed_direction is not None
    assert row.connection_direction is not None
    dot = sum(a * b for a, b in zip(row.seed_direction, row.connection_direction))
    assert math.degrees(math.acos(max(-1.0, min(1.0, dot)))) == pytest.approx(
        row.bearing_deg or 0.0, abs=1e-6
    )


def test_direction_fields_round_trip_through_the_state_dict() -> None:
    """The new fields survive export and rehydration."""
    pool = [_max("MAX_A", 20.0, 0.0), _max("MAX_B", 20.0, 180.0)]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    row = next(r for r in rows if r.kind == "ascent")

    restored = vertex_target_from_state_dict(vertex_target_to_state_dict(row))

    assert restored.seed_direction == row.seed_direction
    assert restored.connection_direction == row.connection_direction
    assert restored.bearing_deg == row.bearing_deg
    assert restored.cross_track_deg == row.cross_track_deg


def test_legacy_state_dict_without_directions_reads_none() -> None:
    """A snapshot predating the fields rehydrates with None, not a crash."""
    pool = [_max("MAX_A", 20.0, 0.0), _max("MAX_B", 20.0, 180.0)]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    row = next(r for r in rows if r.kind == "ascent")
    legacy = vertex_target_to_state_dict(row)
    legacy.pop("seed_direction")
    legacy.pop("connection_direction")

    restored = vertex_target_from_state_dict(legacy)

    assert restored.seed_direction is None
    assert restored.connection_direction is None


def test_distance_only_pairs_targets_to_aligned_ports() -> None:
    """Distance chooses the targets; alignment chooses which port gets which.

    MAX_0 is nearer than MAX_180, and sits at 180 deg (branch 1's port),
    while MAX_180 sits at 0 deg (branch 0's port). Branch 0 must get MAX_180
    and branch 1 must get MAX_0 -- never swapped 180 deg across the saddle.
    """
    pool = [
        _max("MAX_0", 20.0, 180.0),
        _max("MAX_180", 25.0, 0.0),
        _min("MIN_A", 20.0, 90.0),
        _min("MIN_B", 20.0, 270.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    ascent = {r.branch_index: r for r in rows if r.kind == "ascent"}

    assert ascent[0].target_id == "MAX_180"
    assert ascent[1].target_id == "MAX_0"


# --- occlusion and bad-angle gates with gradient fallback --------------------


def test_is_great_circle_occluded_detects_intervening_cp() -> None:
    """A CP sitting on the saddle-to-target great circle occludes it."""
    from gba_topology2.src.basin_vertex import _is_great_circle_occluded

    pool = [
        _max("MAX_FAR", 40.0, 0.0),
        ConnectionTarget(
            cp_id="SAD_MID",
            polarity="saddle",
            position=np.array(_pt(20.0, 0.0), dtype=np.float64),
            value=0.2,
            angular_radius_rad=math.radians(3.0),
        ),
    ]
    prepared = prepare_vertex_pool(pool, None)
    by_id = {t.cp_id: t for t in prepared}
    centre = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    assert (
        _is_great_circle_occluded(
            centre, by_id["MAX_FAR"].position_unit, "MAX_FAR", "SAD_1", prepared
        )
        == "SAD_MID"
    )
    off_pool = [
        _max("MAX_FAR", 40.0, 0.0),
        ConnectionTarget(
            cp_id="SAD_OFF",
            polarity="saddle",
            position=np.array(_pt(20.0, 90.0), dtype=np.float64),
            value=0.2,
            angular_radius_rad=math.radians(3.0),
        ),
    ]
    off_prepared = prepare_vertex_pool(off_pool, None)
    off_by_id = {t.cp_id: t for t in off_prepared}
    assert (
        _is_great_circle_occluded(
            centre, off_by_id["MAX_FAR"].position_unit, "MAX_FAR", "SAD_1", off_prepared
        )
        is None
    )


def test_bad_angle_distance_target_replaced_by_gradient_trace() -> None:
    """A distance-only target with bearing_deg > 45 deg is replaced via gradient trace."""
    pool = [
        ConnectionTarget(
            cp_id="MAX_NEAR_W",
            polarity="maximum",
            position=np.array(_pt(15.0, 170.0), dtype=np.float64),
            value=2.0,
            angular_radius_rad=math.radians(5.0),
        ),
        ConnectionTarget(
            cp_id="MAX_SECOND_W",
            polarity="maximum",
            position=np.array(_pt(25.0, 200.0), dtype=np.float64),
            value=2.0,
            angular_radius_rad=math.radians(5.0),
        ),
        ConnectionTarget(
            cp_id="MAX_TRUE_E",
            polarity="maximum",
            position=np.array(_pt(60.0, 0.0), dtype=np.float64),
            value=2.0,
            angular_radius_rad=math.radians(8.0),
        ),
        _min("MIN_N", 20.0, 185.0),
        _min("MIN_S", 20.0, 270.0),
    ]
    pts_list: list[tuple[float, float, float]] = []
    for colat in range(0, 181, 4):
        n_az = 1 if colat in (0, 180) else 72
        for j in range(n_az):
            pts_list.append(_pt(float(colat), 360.0 * j / n_az))
    mesh_pts = np.asarray(pts_list, dtype=np.float64)
    target_e = np.array(_pt(60.0, 0.0), dtype=np.float64)
    f_vals = np.asarray(mesh_pts @ target_e, dtype=np.float64)

    rows = designate_basin_vertices(
        [_seed()],
        pool,
        sphere_radius=R,
        mesh_pts=mesh_pts,
        f_vals=f_vals,
        delta_theta_mesh_rad=math.radians(4.0),
    )
    ascent_0 = next(r for r in rows if r.kind == "ascent" and r.branch_index == 0)
    assert ascent_0.target_id == "MAX_TRUE_E"
    assert ascent_0.status == "gradient"
    assert ascent_0.decider == "gradient"
    assert ascent_0.bearing_deg is not None
    assert ascent_0.bearing_deg <= 45.0


def test_bad_angle_falls_back_to_cone_when_no_field_supplied() -> None:
    """Without a field, a flagged branch falls back to forward-cone search."""
    pool = [
        _max("MAX_NEAR_W", 15.0, 180.0),
        _max("MAX_SECOND_W", 25.0, 180.0),
        _max("MAX_TRUE_E", 60.0, 0.0),
    ]
    rows = designate_basin_vertices([_seed()], pool, sphere_radius=R)
    ascent_0 = next(r for r in rows if r.kind == "ascent" and r.branch_index == 0)
    assert ascent_0.target_id == "MAX_TRUE_E"
    assert ascent_0.status == "repaired"
    assert ascent_0.bearing_deg is not None
    assert ascent_0.bearing_deg <= 45.0


def test_crossing_branch_keys_flags_same_polarity_crossings() -> None:
    """Two crossing same-polarity arcs are flagged; non-crossing/opposite-polarity are not."""
    from gba_topology2.src.basin_vertex import _crossing_branch_keys

    # Two ascent arcs crossing at the pole (0, 0, 1):
    #   SAD_A[0]: (-10, 0) -> (+10, 0)
    #   SAD_B[0]: (0, -10) -> (0, +10)
    # One descent arc crossing both, which must NOT trigger a crossing with ascent.
    rows = [
        VertexTarget(
            saddle_id="SAD_A",
            branch_index=0,
            kind="ascent",
            polarity="maximum",
            target_id="MAX_A",
            status="unique",
            arc_points=(_pt(10.0, 180.0), _pt(10.0, 0.0)),
        ),
        VertexTarget(
            saddle_id="SAD_B",
            branch_index=0,
            kind="ascent",
            polarity="maximum",
            target_id="MAX_B",
            status="unique",
            arc_points=(_pt(10.0, 270.0), _pt(10.0, 90.0)),
        ),
        VertexTarget(
            saddle_id="SAD_C",
            branch_index=0,
            kind="descent",
            polarity="minimum",
            target_id="MIN_C",
            status="unique",
            arc_points=(_pt(10.0, 225.0), _pt(10.0, 45.0)),
        ),
    ]
    flagged = _crossing_branch_keys(rows, center=None)
    assert flagged == {("SAD_A", 0, "ascent"), ("SAD_B", 0, "ascent")}


def test_crossing_same_polarity_arcs_resolved_by_gradient_trace() -> None:
    """Crossing same-polarity distance-only arcs are re-resolved via gradient trace."""

    def _north_seed(sid: str, pos: tuple[float, float, float]) -> SaddleLaunchSeed:
        p = np.array(pos, dtype=np.float64)
        north = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        t_n = north - float(np.dot(north, p)) * p
        t_n /= float(np.linalg.norm(t_n))
        t_e = np.cross(p, t_n)
        t_e /= float(np.linalg.norm(t_e))
        ring = math.radians(RING_DEG)

        def _mk(idx: int, d: np.ndarray, kind: str) -> LaunchBranch:
            lp = math.cos(ring) * p + math.sin(ring) * d
            return LaunchBranch(
                kind=kind,
                sector_index=idx,
                tangent_direction=(float(d[0]), float(d[1]), float(d[2])),
                launch_position=(float(lp[0]), float(lp[1]), float(lp[2])),
                sector_width_rad=math.radians(60.0),
                sector_centroid_value=1.0,
            )

        return SaddleLaunchSeed(
            saddle_id=sid,
            saddle_position=pos,
            saddle_value=0.5,
            vertex_id=-1,
            multiplicity=1,
            fold_order=2,
            index_agrees=True,
            ascent_branches=[_mk(0, t_n, "ascent"), _mk(1, -t_n, "ascent")],
            descent_branches=[_mk(0, t_e, "descent"), _mk(1, -t_e, "descent")],
            ring_radius_rad=ring,
        )

    # SAD_A at (35, 340) and SAD_B at (35, 20):
    # MAX_1 at (18, 25) is ~24 deg from SAD_A and ~18 deg from SAD_B.
    # MAX_2 at (18, 335) is ~18 deg from SAD_A and ~24 deg from SAD_B.
    # Wait: if MAX_1 is closer to SAD_B, and MAX_2 is closer to SAD_A, they wouldn't cross!
    # To make them CROSS: SAD_A (at 35, 340) must get MAX_1 (at 18, 25), and SAD_B (at 35, 20)
    # must get MAX_2 (at 18, 335). That happens when MAX_1 and MAX_2 are the ONLY two
    # maxima within ~40 deg, and SAD_A's port 0 points toward MAX_1? No, both ports point north.
    # Wait: if SAD_A has ONLY MAX_1 (24 deg) and MAX_S (140 deg) and MAX_NORTH (50 deg)? No, MAX_2 is 18 deg.
    # Simpler: put SAD_A at (30, 340) with MAX_1 at (15, 20) and MAX_2 at (15, 340) —
    # NO, SAD_A at (30, 340) is closer to MAX_2 (15 deg) than MAX_1 (32 deg).
    # Instead, give SAD_A a second saddle? No, just make MAX_B_ONLY at (10, 340) and MAX_A_ONLY at (10, 20)?
    # Even simpler: MAX_CROSS_E at (30, 30) and MAX_CROSS_W at (30, 330) are closer to SAD_B and SAD_A,
    # UNLESS SAD_A's port 0 points to (30, 30) and SAD_B's port 0 points to (30, 330), while
    # MAX_NORTH at (0, 0) is further (35 deg)!
    # Let's check: SAD_A at (30, 350), port 0 points to az=10 -> toward (15, 30) where MAX_1 sits (21 deg).
    # SAD_B at (30, 10), port 0 points to az=350 -> toward (15, 330) where MAX_2 sits (21 deg).
    # Wait: if MAX_1 is at (15, 30) and MAX_2 is at (15, 330), distance from SAD_A(30,350) to MAX_2(15,330)
    # is ~21 deg and to MAX_1(15,30) is ~29 deg! So distance-only picks both MAX_1 and MAX_2 for SAD_A
    # (k=2), and pairs them by port azimuth! If SAD_A's port 0 points toward MAX_1 (az_gap small) and
    # port 1 points south (180 deg), port 0 takes MAX_1 (crossed) and port 1 takes MAX_2!
    # Yes! Put MAX_1 at (15, 30) and MAX_2 at (15, 330), with MAX_SOUTH at (120, 0) far away.
    # For SAD_A(30, 350): port 0 points NE (toward MAX_1, bearing ~20 deg), port 1 points SW.
    # For SAD_B(30, 10): port 0 points NW (toward MAX_2, bearing ~20 deg), port 1 points SE.
    # Both saddles pick {MAX_1, MAX_2} as their 2 nearest maxima, and port 0 of SAD_A pairs with MAX_1,
    # port 0 of SAD_B pairs with MAX_2 — so SAD_A[0]->MAX_1 and SAD_B[0]->MAX_2 CROSS at (22, 0)!
    def _aimed_seed(
        sid: str, pos: tuple[float, float, float], aim_pos: tuple[float, float, float]
    ) -> SaddleLaunchSeed:
        p = np.array(pos, dtype=np.float64)
        a = np.array(aim_pos, dtype=np.float64)
        t_a = a - float(np.dot(a, p)) * p
        t_a /= float(np.linalg.norm(t_a))
        t_e = np.cross(p, t_a)
        t_e /= float(np.linalg.norm(t_e))
        ring = math.radians(RING_DEG)

        def _mk(idx: int, d: np.ndarray, kind: str) -> LaunchBranch:
            lp = math.cos(ring) * p + math.sin(ring) * d
            return LaunchBranch(
                kind=kind,
                sector_index=idx,
                tangent_direction=(float(d[0]), float(d[1]), float(d[2])),
                launch_position=(float(lp[0]), float(lp[1]), float(lp[2])),
                sector_width_rad=math.radians(60.0),
                sector_centroid_value=1.0,
            )

        return SaddleLaunchSeed(
            saddle_id=sid,
            saddle_position=pos,
            saddle_value=0.5,
            vertex_id=-1,
            multiplicity=1,
            fold_order=2,
            index_agrees=True,
            ascent_branches=[_mk(0, t_a, "ascent"), _mk(1, -t_a, "ascent")],
            descent_branches=[_mk(0, t_e, "descent"), _mk(1, -t_e, "descent")],
            ring_radius_rad=ring,
        )

    pool = [
        ConnectionTarget(
            cp_id="MAX_1",
            polarity="maximum",
            position=np.array(_pt(15.0, 30.0), dtype=np.float64),
            value=2.0,
            angular_radius_rad=math.radians(5.0),
        ),
        ConnectionTarget(
            cp_id="MAX_2",
            polarity="maximum",
            position=np.array(_pt(15.0, 330.0), dtype=np.float64),
            value=2.0,
            angular_radius_rad=math.radians(5.0),
        ),
        ConnectionTarget(
            cp_id="MAX_NORTH",
            polarity="maximum",
            position=np.array(_pt(0.0, 0.0), dtype=np.float64),
            value=3.0,
            angular_radius_rad=math.radians(8.0),
        ),
    ]
    pts_list: list[tuple[float, float, float]] = []
    for colat in range(0, 181, 4):
        n_az = 1 if colat in (0, 180) else 72
        for j in range(n_az):
            pts_list.append(_pt(float(colat), 360.0 * j / n_az))
    mesh_pts = np.asarray(pts_list, dtype=np.float64)
    # Field peaks at +z (MAX_NORTH) so +grad from both ascent[0] ports climbs to MAX_NORTH.
    f_vals = np.asarray(mesh_pts[:, 2], dtype=np.float64)

    rows = designate_basin_vertices(
        [
            _aimed_seed("SAD_A", _pt(30.0, 350.0), _pt(15.0, 30.0)),
            _aimed_seed("SAD_B", _pt(30.0, 10.0), _pt(15.0, 330.0)),
        ],
        pool,
        sphere_radius=R,
        mesh_pts=mesh_pts,
        f_vals=f_vals,
        delta_theta_mesh_rad=math.radians(4.0),
    )
    a0 = next(
        r
        for r in rows
        if r.saddle_id == "SAD_A" and r.kind == "ascent" and r.branch_index == 0
    )
    b0 = next(
        r
        for r in rows
        if r.saddle_id == "SAD_B" and r.kind == "ascent" and r.branch_index == 0
    )
    # Both crossing branches are re-resolved by gradient tracing (status == "gradient"),
    # and neither keeps its crossed distance-only assignment (SAD_A -> MAX_1, SAD_B -> MAX_2).
    assert a0.status == "gradient"
    assert b0.status == "gradient"
    assert a0.target_id != "MAX_1"
    assert b0.target_id != "MAX_2"
