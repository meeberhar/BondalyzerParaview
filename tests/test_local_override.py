"""Unit tests for the local-override stage (manual combine / move layer).

The manual layer is deliberately separate from the automatic topology:

* local combines fuse designated units into an ``LC#`` union whose index is the
  sum of its parts, through the same ``effective_reduction_decision`` rule;
* local CP moves replace a raw or effective CP's position on the atom sphere
  AFTER automatic reduction, producing new instances so the automatic
  clustering, units and rings never see a manual position.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gba_topology2.src.local_override import (
    apply_effective_cp_moves,
    apply_local_combines,
    apply_raw_cp_moves,
    effective_move_position,
    local_move_map,
    raw_cp_id,
    ray_sphere_intersection,
    rescale_to_sphere,
)
from gba_topology2.src.micro_cluster import (
    BoundaryRingPoint,
    MicroCluster,
    generate_boundary_ring,
)
from gba_topology2.src.morse_detector import (
    CriticalPoint,
    MorseDetectionResult,
)
from gba_topology2.src.sphere_viewer import ReductionUnit, local_union_to_unit

DELTA_THETA = 0.025
RADIUS = 1.0


def _unit(
    unit_id: str,
    centroid_unit: tuple[float, float, float],
    cp_type: str,
    value: float,
    vid: int,
    *,
    multiplicity: int = 1,
) -> ReductionUnit:
    """Build a single-CP reduction unit at a unit direction.

    Args:
        unit_id: Display identifier.
        centroid_unit: Unit centroid direction.
        cp_type: ``"maximum"``, ``"minimum"`` or ``"saddle"``.
        value: Scalar field value of the member.
        vid: Vertex id for the member.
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
        origin_ids=(unit_id,),
        members=[cp],
        centroid=centroid,
        centroid_unit=(float(c[0]), float(c[1]), float(c[2])),
        local_euler_index=chi,
        n_maxima=cluster.n_maxima,
        n_minima=cluster.n_minima,
        n_saddles=cluster.n_saddles,
        total_saddle_index=cluster.total_saddle_index,
        boundary_ring=ring,
        is_string=False,
        morphology="compact",
        aspect_ratio=1.0,
        spatial_diameter=0.04,
        as_cluster=cluster,
    )


def _offset(angle_rad: float, axis: str = "x") -> tuple[float, float, float]:
    """Return a unit direction offset from +z by ``angle_rad``."""
    if axis == "x":
        return (math.sin(angle_rad), 0.0, math.cos(angle_rad))
    return (0.0, math.sin(angle_rad), math.cos(angle_rad))


def _combine(
    units: list[ReductionUnit],
    combines: list[dict[str, object]],
    *,
    field_span: float = 1.0,
) -> tuple[list[ReductionUnit], list]:
    """Apply local combines through the viewer's unit builder."""
    return apply_local_combines(
        units=units,
        combines=combines,
        delta_theta_mesh_rad=DELTA_THETA,
        sphere_radius=RADIUS,
        field_span=field_span,
        build=local_union_to_unit,
    )


# ---------------------------------------------------------------------------
# Local combines
# ---------------------------------------------------------------------------


def test_neutral_combine_forms_an_annihilating_unit() -> None:
    """A maximum + saddle pair combines into one chi = 0 LC unit."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(2.0 * DELTA_THETA), "saddle", 0.499, 2),
        _unit("MC3", (0.0, 0.0, -1.0), "minimum", 0.500, 3),
    ]
    result, results = _combine(units, [{"id": "LC1", "unit_ids": ["MC1", "MC2"]}])

    assert [r.union_id for r in results] == ["LC1"]
    assert results[0].applied is True
    assert results[0].local_euler_index == 0
    assert results[0].warning == ""
    assert [u.unit_id for u in result] == ["LC1", "MC3"]
    union = next(u for u in result if u.unit_id == "LC1")
    assert union.local_euler_index == 0
    assert union.morphology == "local_combine"
    assert union.origin_ids == ("MC1", "MC2")
    assert union.is_string is False
    # Members come from both units, in the unit order.
    assert {m.vertex_id for m in union.members} == {1, 2}
    assert isinstance(union.as_cluster, MicroCluster)


def test_combine_sums_saddle_multiplicity() -> None:
    """A saddle with multiplicity 2 contributes -2 to the union index."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "minimum", 0.100, 1),
        _unit("MC2", _offset(DELTA_THETA), "saddle", 0.500, 2, multiplicity=2),
    ]
    _, results = _combine(units, [{"id": "LC1", "unit_ids": ["MC1", "MC2"]}])

    assert results[0].applied is True
    assert results[0].local_euler_index == 1 - 2


def test_non_neutral_combine_is_allowed_with_a_warning() -> None:
    """Two maxima combine to chi = +2, allowed locally but flagged."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(1.0 * DELTA_THETA), "maximum", 0.600, 2),
    ]
    result, results = _combine(units, [{"id": "LC1", "unit_ids": ["MC1", "MC2"]}])

    assert results[0].applied is True
    assert results[0].local_euler_index == 2
    assert "net index +2" in results[0].warning
    union = next(u for u in result if u.unit_id == "LC1")
    assert union.local_euler_index == 2
    assert sum(1 for m in union.members if m.cp_type == "maximum") == 2


def test_combine_with_fewer_than_two_ids_is_refused() -> None:
    """A combine spec naming one unit is reported and changes nothing."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(DELTA_THETA), "saddle", 0.499, 2),
    ]
    result, results = _combine(units, [{"id": "LC1", "unit_ids": ["MC1"]}])

    assert results[0].applied is False
    assert results[0].local_euler_index is None
    assert "at least two" in results[0].warning
    assert [u.unit_id for u in result] == ["MC1", "MC2"]


def test_combine_with_missing_unit_is_refused_or_reported() -> None:
    """A missing id refuses a two-id spec, and is noted when two still resolve."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(DELTA_THETA), "saddle", 0.499, 2),
        _unit("MC3", (0.0, 0.0, -1.0), "minimum", 0.500, 3),
    ]
    _, refused = _combine(units, [{"id": "LC1", "unit_ids": ["MC1", "MC9"]}])
    assert refused[0].applied is False
    assert "missing" in refused[0].warning

    result, partial = _combine(
        units, [{"id": "LC1", "unit_ids": ["MC1", "MC2", "MC9"]}]
    )
    assert partial[0].applied is True
    assert "ignored missing" in partial[0].warning
    assert [u.unit_id for u in result] == ["LC1", "MC3"]


def test_combine_specs_chain_on_earlier_lc() -> None:
    """A later spec may combine an earlier LC unit with another unit."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(DELTA_THETA), "saddle", 0.499, 2),
        _unit("MC3", (0.0, 0.0, -1.0), "minimum", 0.500, 3),
    ]
    result, results = _combine(
        units,
        [
            {"id": "LC1", "unit_ids": ["MC1", "MC2"]},
            {"id": "LC2", "unit_ids": ["LC1", "MC3"]},
        ],
    )
    assert [r.applied for r in results] == [True, True]
    assert results[1].local_euler_index == 1
    assert [u.unit_id for u in result] == ["LC2"]
    union = result[0]
    assert {m.vertex_id for m in union.members} == {1, 2, 3}


def test_combine_does_not_mutate_the_input_list() -> None:
    """The caller's unit list is untouched; a new list is returned."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(DELTA_THETA), "saddle", 0.499, 2),
    ]
    snapshot = list(units)
    result, _ = _combine(units, [{"id": "LC1", "unit_ids": ["MC1", "MC2"]}])

    assert units == snapshot
    assert result is not units


def test_combine_union_ring_encloses_members() -> None:
    """The union's boundary ring is generated and encloses both members."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(2.0 * DELTA_THETA), "saddle", 0.499, 2),
    ]
    result, _ = _combine(units, [{"id": "LC1", "unit_ids": ["MC1", "MC2"]}])

    union = result[0]
    assert len(union.boundary_ring) == 48
    assert all(isinstance(p, BoundaryRingPoint) for p in union.boundary_ring)
    for point in union.boundary_ring:
        assert float(np.linalg.norm(point.position)) == pytest.approx(RADIUS)
    assert union.as_cluster.angular_radius_rad >= 2.0 * DELTA_THETA


def test_local_union_defaults() -> None:
    """A LocalUnion exposes the reduction-unit view used downstream."""
    units = [
        _unit("MC1", (0.0, 0.0, 1.0), "maximum", 0.500, 1),
        _unit("MC2", _offset(DELTA_THETA), "saddle", 0.499, 2),
    ]
    result, _ = _combine(units, [{"id": "LC1", "unit_ids": ["MC1", "MC2"]}])
    union = result[0]
    assert isinstance(union, ReductionUnit)
    assert union.composition_summary == "1 Max, 1 Sad"


# ---------------------------------------------------------------------------
# Local moves
# ---------------------------------------------------------------------------


def _morse() -> MorseDetectionResult:
    """Build a tiny MorseDetectionResult with one CP of each type."""
    return MorseDetectionResult(
        minima=[
            CriticalPoint(
                vertex_id=1, cp_type="minimum", value=0.1, position=(0.0, 0.0, 1.0)
            )
        ],
        maxima=[
            CriticalPoint(
                vertex_id=2, cp_type="maximum", value=0.9, position=(0.0, 0.0, -1.0)
            )
        ],
        saddles=[
            CriticalPoint(
                vertex_id=3,
                cp_type="saddle",
                value=0.5,
                position=(1.0, 0.0, 0.0),
                multiplicity=2,
            )
        ],
        euler_characteristic=2,
        is_valid_euler=True,
    )


def test_raw_cp_id_format() -> None:
    """Raw CP ids use the MAX_/MIN_/SAD_<vertex> convention."""
    morse = _morse()
    assert raw_cp_id(morse.minima[0]) == "MIN_1"
    assert raw_cp_id(morse.maxima[0]) == "MAX_2"
    assert raw_cp_id(morse.saddles[0]) == "SAD_3"


def test_apply_raw_cp_moves_replaces_only_the_target() -> None:
    """A move replaces the target's position and preserves its other fields."""
    morse = _morse()
    moved = apply_raw_cp_moves(
        morse, [{"target_id": "SAD_3", "position": [0.0, 2.0, 0.0]}], RADIUS
    )
    assert moved.saddles[0].position == pytest.approx((0.0, 1.0, 0.0))
    assert moved.saddles[0].value == 0.5
    assert moved.saddles[0].multiplicity == 2
    assert moved.maxima[0].position == pytest.approx((0.0, 0.0, -1.0))
    # The original result is unmodified (frozen instances are replaced).
    assert morse.saddles[0].position == pytest.approx((1.0, 0.0, 0.0))


def test_apply_raw_cp_moves_rescales_to_the_sphere() -> None:
    """A move position off the sphere is projected radially onto it."""
    morse = _morse()
    moved = apply_raw_cp_moves(
        morse, [{"target_id": "MAX_2", "position": [0.0, 3.0, 0.0]}], RADIUS
    )
    assert moved.maxima[0].position == pytest.approx((0.0, 1.0, 0.0))


def test_apply_raw_cp_moves_with_no_matching_target_is_identity() -> None:
    """An unknown target leaves the Morse result unchanged."""
    morse = _morse()
    moved = apply_raw_cp_moves(
        morse, [{"target_id": "SAD_99", "position": [1.0, 0.0, 0.0]}], RADIUS
    )
    assert moved.saddles[0].position == morse.saddles[0].position
    assert apply_raw_cp_moves(morse, [], RADIUS) == morse


def test_effective_move_position_and_map() -> None:
    """Moves are looked up by effective id and rescaled to the sphere."""
    moves = [
        {"target_id": "E-SAD_MC8", "position": [0.0, 2.0, 0.0]},
        {"target_id": "E-MAX_MC26", "position": [0.0, 0.0, -3.0]},
    ]
    assert local_move_map(moves)["E-SAD_MC8"] == pytest.approx((0.0, 2.0, 0.0))
    assert effective_move_position(moves, "E-SAD_MC8", RADIUS) == pytest.approx(
        (0.0, 1.0, 0.0)
    )
    assert effective_move_position(moves, "E-MAX_MC99", RADIUS) is None


def test_apply_effective_cp_moves_marks_and_repositions() -> None:
    """Effective CP dicts gain a moved flag and a world-frame move."""
    effs = [
        {"id_label": "E-SAD_MC8", "position": [1.0, 2.0, 3.0]},
        {"id_label": "E-MAX_MC26", "position": [4.0, 5.0, 6.0]},
    ]
    center = (1.0, 1.0, 1.0)
    moved = apply_effective_cp_moves(
        effs,
        [{"target_id": "E-SAD_MC8", "position": [0.0, 0.0, 1.0]}],
        center,
        RADIUS,
    )
    assert moved[0]["moved_locally"] is True
    assert moved[0]["position"] == pytest.approx([1.0, 1.0, 2.0])
    assert moved[1]["moved_locally"] is False
    assert moved[1]["position"] == pytest.approx([4.0, 5.0, 6.0])
    # Input dicts are not mutated.
    assert "moved_locally" not in effs[0]


def test_rescale_to_sphere_handles_degenerate_point() -> None:
    """A zero-length point maps to the +z pole."""
    assert rescale_to_sphere([0.0, 0.0, 0.0], 2.0) == pytest.approx((0.0, 0.0, 2.0))
    assert rescale_to_sphere([2.0, 0.0, 0.0], 2.0) == pytest.approx((2.0, 0.0, 0.0))


def test_ray_sphere_intersection_hits_front_point() -> None:
    """A ray aimed at the sphere centre hits the near intersection."""
    hit = ray_sphere_intersection(
        [0.0, 0.0, 10.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], 1.0
    )
    assert hit == pytest.approx((0.0, 0.0, 1.0))


def test_ray_sphere_intersection_misses_and_edge_cases() -> None:
    """A ray that misses the sphere, or a degenerate one, returns None."""
    assert (
        ray_sphere_intersection(
            [5.0, 5.0, 10.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], 1.0
        )
        is None
    )
    assert (
        ray_sphere_intersection([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0)
        is None
    )
    assert (
        ray_sphere_intersection(
            [0.0, 0.0, 10.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], 0.0
        )
        is None
    )
    # A ray starting at the centre leaves through the far side.
    hit = ray_sphere_intersection(
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1.0
    )
    assert hit == pytest.approx((1.0, 0.0, 0.0))
