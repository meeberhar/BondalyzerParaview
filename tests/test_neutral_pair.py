"""Unit tests for the neutral-pair annihilation stage.

A neutral pair is two nearby reduction units whose net Euler indices cancel
(``chi = +1`` beside ``chi = -1``) and whose combined scalar range is small.
Their union carries ``chi = 0``, so the existing Step 6 reduction annihilates
it through ``effective_reduction_decision``.

The stage exists because corridor bridging is a *shape* rule: it joins
collinear elongated fragments and rejects a two-cluster component as
degenerate for the pooled PCA gate.  A compact extremum beside a compact
saddle cluster is not a corridor, so it needs a proximity + index + barrier
rule instead.  These tests pin that separation of concerns:

* the pairing rule itself (index, separation, barrier, disjointness);
* the exclusion of bridged corridors and catastrophe-claimed origins;
* the viewer wrapper that substitutes a pair for its two units.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gba_topology2.src.micro_cluster import (
    BoundaryRingPoint,
    MicroCluster,
    generate_boundary_ring,
)
from gba_topology2.src.morse_detector import CriticalPoint
from gba_topology2.src.neutral_pair import (
    NeutralPair,
    find_neutral_pairs,
)
from gba_topology2.src.sphere_viewer import (
    ReductionUnit,
    apply_neutral_pairs,
    neutral_pair_to_unit,
)

DELTA_THETA = 0.025
RADIUS = 1.0
FIELD_SPAN = 1.0


def _unit(
    unit_id: str,
    centroid_unit: tuple[float, float, float],
    cp_type: str,
    value: float,
    vid: int,
    *,
    is_string: bool = False,
    origin_ids: tuple[str, ...] | None = None,
    multiplicity: int = 1,
) -> ReductionUnit:
    """Build a single-CP reduction unit at a unit direction.

    Args:
        unit_id: Display identifier.
        centroid_unit: Unit centroid direction.
        cp_type: ``"maximum"``, ``"minimum"`` or ``"saddle"``.
        value: Scalar field value of the member.
        vid: Vertex id for the member.
        is_string: Whether the unit is a bridged corridor.
        origin_ids: Cluster IDs folded into the unit; defaults to ``(unit_id,)``.
        multiplicity: Saddle multiplicity.

    Returns:
        A ReductionUnit carrying one critical point.
    """
    c = np.array(centroid_unit, dtype=np.float64)
    c = c / np.linalg.norm(c)
    chi = 1 if cp_type in ("maximum", "minimum") else -multiplicity
    cp = CriticalPoint(
        vertex_id=vid,
        cp_type=cp_type,
        value=value,
        position=(float(c[0]), float(c[1]), float(c[2])),
        multiplicity=multiplicity,
    )
    centroid = (float(c[0] * RADIUS), float(c[1] * RADIUS), float(c[2] * RADIUS))
    ring = generate_boundary_ring(
        centroid=centroid,
        sphere_radius=RADIUS,
        angular_radius_rad=0.02,
        num_samples=16,
    )
    cluster = MicroCluster(
        cluster_id=unit_id,
        members=[cp],
        centroid=centroid,
        centroid_unit=(float(c[0]), float(c[1]), float(c[2])),
        angular_radius_rad=0.02,
        angular_radius_deg=math.degrees(0.02),
        angular_diameter_rad=0.04,
        angular_diameter_deg=math.degrees(0.04),
        spatial_diameter=0.04,
        n_maxima=1 if cp_type == "maximum" else 0,
        n_minima=1 if cp_type == "minimum" else 0,
        n_saddles=1 if cp_type == "saddle" else 0,
        total_saddle_index=multiplicity if cp_type == "saddle" else 0,
        local_euler_index=chi,
        is_multi_cp=False,
        boundary_ring=ring,
        morphology="compact",
        aspect_ratio=1.0,
        semi_major_rad=0.02,
        semi_minor_rad=0.02,
    )
    return ReductionUnit(
        unit_id=unit_id,
        origin_ids=origin_ids if origin_ids is not None else (unit_id,),
        members=[cp],
        centroid=centroid,
        centroid_unit=(float(c[0]), float(c[1]), float(c[2])),
        local_euler_index=chi,
        n_maxima=cluster.n_maxima,
        n_minima=cluster.n_minima,
        n_saddles=cluster.n_saddles,
        total_saddle_index=cluster.total_saddle_index,
        boundary_ring=ring,
        is_string=is_string,
        morphology="string" if is_string else "compact",
        aspect_ratio=1.0,
        spatial_diameter=0.04,
        as_cluster=cluster,
    )


def _offset(angle_rad: float, axis: str = "x") -> tuple[float, float, float]:
    """Return a unit direction offset from +z by ``angle_rad``.

    Args:
        angle_rad: Angular offset from the +z pole.
        axis: ``"x"`` or ``"y"`` offset direction.

    Returns:
        A (3,) unit vector.
    """
    if axis == "x":
        return (math.sin(angle_rad), 0.0, math.cos(angle_rad))
    return (0.0, math.sin(angle_rad), math.cos(angle_rad))


# ---------------------------------------------------------------------------
# find_neutral_pairs
# ---------------------------------------------------------------------------


def test_opposite_index_units_within_radius_pair_up() -> None:
    """A maximum and a nearby saddle with a low barrier form one pair."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(2.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    pairs = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
        k_pair=2.5,
        barrier_tol=0.005,
    )
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.pair_id == "NP1"
    assert {pair.unit_a_id, pair.unit_b_id} == {"MC1", "MC2"}
    assert pair.local_euler_index == 0
    assert pair.n_maxima == 1
    assert pair.n_saddles == 1
    assert pair.separation_deg == pytest.approx(math.degrees(2.0 * DELTA_THETA))


def test_same_index_units_never_pair() -> None:
    """Two maxima are not neutral, however close they sit."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "maximum", 0.500, 2),
    ]
    assert (
        find_neutral_pairs(
            units=units,
            delta_theta_mesh_rad=DELTA_THETA,
            field_span=FIELD_SPAN,
        )
        == []
    )


def test_separation_gate_rejects_distant_pair() -> None:
    """A pair beyond ``k_pair * delta_theta`` is left alone."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(4.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    assert (
        find_neutral_pairs(
            units=units,
            delta_theta_mesh_rad=DELTA_THETA,
            field_span=FIELD_SPAN,
            k_pair=2.5,
        )
        == []
    )


def test_barrier_gate_rejects_high_relief_pair() -> None:
    """A genuine extremum beside a saddle is not annihilated on proximity."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.900, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.100, 2),
    ]
    assert (
        find_neutral_pairs(
            units=units,
            delta_theta_mesh_rad=DELTA_THETA,
            field_span=FIELD_SPAN,
            barrier_tol=0.005,
        )
        == []
    )


def test_barrier_gate_accepts_pair_at_the_tolerance() -> None:
    """The barrier gate is inclusive at ``barrier_tol * field_span``."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.750, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.500, 2),
    ]
    pairs = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
        barrier_tol=0.25,
    )
    assert len(pairs) == 1
    assert pairs[0].relative_barrier == pytest.approx(0.25)


def test_bridged_corridor_is_never_consumed() -> None:
    """Bridging owns every ``MS`` corridor; neutral pairing must not split it."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit(
            "MS1",
            _offset(1.0 * DELTA_THETA),
            "saddle",
            0.499,
            2,
            is_string=True,
            origin_ids=("MC2", "MC3"),
        ),
    ]
    assert (
        find_neutral_pairs(
            units=units,
            delta_theta_mesh_rad=DELTA_THETA,
            field_span=FIELD_SPAN,
        )
        == []
    )


def test_catastrophe_claimed_origin_is_excluded() -> None:
    """A claimed cluster cannot be paired, or Step 6 would strand the pair."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    assert (
        find_neutral_pairs(
            units=units,
            delta_theta_mesh_rad=DELTA_THETA,
            field_span=FIELD_SPAN,
            excluded_origin_ids={"MC2"},
        )
        == []
    )


def test_matching_is_disjoint_and_prefers_the_closest_pair() -> None:
    """One unit joins at most one pair, and the closest candidate wins."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
        _unit("MC3", _offset(2.0 * DELTA_THETA), "saddle", 0.499, 3),
    ]
    pairs = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
        k_pair=3.0,
    )
    assert len(pairs) == 1
    assert {pairs[0].unit_a_id, pairs[0].unit_b_id} == {"MC1", "MC2"}


def test_two_independent_pairs_are_both_reported() -> None:
    """Disjoint candidates on opposite sides of the sphere both pair up."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
        _unit("MC3", (0.0, 0.0, -1.0), "minimum", 0.500, 3),
        _unit("MC4", _offset(1.0 * DELTA_THETA, "y"), "saddle", 0.499, 4),
    ]
    # MC4 sits near +z, not -z, so move it beside MC3 explicitly.
    units[3] = _unit(
        "MC4",
        (math.sin(DELTA_THETA), 0.0, -math.cos(DELTA_THETA)),
        "saddle",
        0.499,
        4,
    )
    pairs = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
        k_pair=2.5,
    )
    assert len(pairs) == 2
    assert {p.pair_id for p in pairs} == {"NP1", "NP2"}


def test_pair_ring_encloses_both_members() -> None:
    """The pair's boundary ring must cover every member direction."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(2.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    pair = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
    )[0]
    assert len(pair.boundary_ring) == 48
    assert pair.as_cluster.morphology == "neutral_pair"
    assert pair.as_cluster.local_euler_index == 0
    assert pair.as_cluster.is_multi_cp is True
    # The ring radius must reach the farther member plus the 1.5 deg margin.
    assert pair.as_cluster.angular_radius_rad >= 2.0 * DELTA_THETA


def test_pair_members_are_deduplicated_by_vertex_id() -> None:
    """A shared vertex id is counted once, so the index cannot double-count."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 7),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 7),
    ]
    pairs = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
    )
    # The de-duplicated member set is a single maximum, so chi = +1 and the
    # pair is rejected rather than emitted with a fabricated zero index.
    assert pairs == []


def test_pair_to_dict_is_json_safe() -> None:
    """The diagnostic dump must serialise without numpy scalars."""
    import json

    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    pair = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
    )[0]
    payload = json.dumps(pair.to_dict())
    assert "NP1" in payload


def test_invalid_arguments_raise() -> None:
    """Non-positive geometry and a negative tolerance are rejected."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    with pytest.raises(ValueError, match="delta_theta_mesh_rad"):
        find_neutral_pairs(units, 0.0, FIELD_SPAN)
    with pytest.raises(ValueError, match="k_pair"):
        find_neutral_pairs(units, DELTA_THETA, FIELD_SPAN, k_pair=0.0)
    with pytest.raises(ValueError, match="barrier_tol"):
        find_neutral_pairs(units, DELTA_THETA, FIELD_SPAN, barrier_tol=-0.1)


def test_fewer_than_two_eligible_units_returns_empty() -> None:
    """A lone unit cannot pair."""
    units = [_unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1)]
    assert find_neutral_pairs(units, DELTA_THETA, FIELD_SPAN) == []


# ---------------------------------------------------------------------------
# Viewer wrapper
# ---------------------------------------------------------------------------


def test_apply_neutral_pairs_substitutes_one_unit_for_two() -> None:
    """The pair replaces both members in the unit list."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
        _unit("MC3", (0.0, 0.0, -1.0), "minimum", 0.500, 3),
    ]
    result, pairs = apply_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
        k_pair=2.5,
        barrier_tol=0.005,
    )
    assert len(pairs) == 1
    assert len(result) == 2
    ids = {u.unit_id for u in result}
    assert ids == {"NP1", "MC3"}
    pair_unit = next(u for u in result if u.unit_id == "NP1")
    assert pair_unit.local_euler_index == 0
    assert pair_unit.origin_ids == ("MC1", "MC2")
    assert pair_unit.is_string is False
    assert pair_unit.morphology == "neutral_pair"


def test_apply_neutral_pairs_is_a_no_op_when_nothing_pairs() -> None:
    """With no candidates the unit list is returned unchanged."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.900, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.100, 2),
    ]
    result, pairs = apply_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
        k_pair=2.5,
        barrier_tol=0.005,
    )
    assert pairs == []
    assert [u.unit_id for u in result] == ["MC1", "MC2"]


def test_neutral_pair_to_unit_round_trips_the_pair() -> None:
    """The wrapper preserves the pair's index, members and ring."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    pair: NeutralPair = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
    )[0]
    unit = neutral_pair_to_unit(pair)
    assert unit.unit_id == pair.pair_id
    assert unit.origin_ids == pair.origin_ids
    assert unit.local_euler_index == 0
    assert unit.members == pair.members
    assert unit.boundary_ring == pair.boundary_ring
    assert unit.as_cluster is pair.as_cluster


def test_pair_ring_points_are_on_the_sphere() -> None:
    """Every ring sample sits at the sphere radius, so the ring is drawable."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    pair = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=DELTA_THETA,
        field_span=FIELD_SPAN,
    )[0]
    for point in pair.boundary_ring:
        assert isinstance(point, BoundaryRingPoint)
        assert float(np.linalg.norm(point.position)) == pytest.approx(RADIUS)
