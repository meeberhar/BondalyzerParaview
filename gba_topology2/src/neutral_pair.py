"""Neutral-Pair Annihilation Subroutine for gba_topology2.

A neutral pair is two nearby reduction units whose net Euler indices cancel:
one carries ``chi = +1`` (an extremum) and the other ``chi = -1`` (a saddle
set).  Their union is topologically neutral (``chi = 0``), so the existing
Step 6 reduction annihilates it through ``effective_reduction_decision``.

Why this is separate from corridor bridging
-------------------------------------------
Corridor bridging (:mod:`gba_topology2.src.string_aggregator`) is a *shape*
rule: it joins collinear, elongated fragments whose uncovered tip-to-tip gap
is within ``k_bridge`` and whose pooled aspect ratio reaches the corridor
threshold.  A compact extremum sitting beside a compact saddle cluster is not
a corridor, and a two-cluster component is degenerate for the pooled PCA gate.
Neutral pairing is therefore a *proximity + index* rule, applied only to
single-cluster units that bridging left standalone.  Bridged ``MS`` units are
never split or consumed by this stage.

The pairing gate is distance only: two opposite-index standalone units within
``k_pair * delta_theta`` form a neutral pair.  The scalar range across the
pair is still measured and reported (``relative_barrier``), but it does not
gate the pair.  A high-relief extremum beside a saddle is exactly the case
the operator sees on the contours as a single feature; CH3Cl atom 5 MC8
(``min_562``, ``sad_561``, ``sad_563``) and MC26 (``max_410``) sit 1.79 mesh
pitches apart with a relative barrier of 0.146, and the topology is an
approximation: distance is the criterion.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from gba_topology2.src.micro_cluster import (
    BoundaryRingPoint,
    MicroCluster,
    generate_boundary_ring,
)
from gba_topology2.src.morse_detector import CriticalPoint
from gba_topology2.src.sphere_frame import angular_distance

__all__ = [
    "NeutralPair",
    "NeutralUnit",
    "find_neutral_pairs",
]


class NeutralUnit(Protocol):
    """Structural view of a reduction unit consumed by neutral pairing.

    ``ReductionUnit`` in :mod:`gba_topology2.src.sphere_viewer` satisfies this
    protocol, so the pure pairing module does not import the viewer.  The
    members are declared as read-only properties because the concrete unit is
    a frozen dataclass: a settable attribute in the protocol would reject it.
    """

    @property
    def unit_id(self) -> str: ...

    @property
    def origin_ids(self) -> tuple[str, ...]: ...

    @property
    def is_string(self) -> bool: ...

    @property
    def local_euler_index(self) -> int: ...

    @property
    def members(self) -> list[CriticalPoint]: ...

    @property
    def as_cluster(self) -> MicroCluster: ...


@dataclass(frozen=True)
class NeutralPair:
    """Two nearby opposite-index units whose union is topologically neutral.

    Attributes:
        pair_id: Display identifier (``NP1``, ``NP2``, ...).
        unit_a_id: Identifier of the first paired unit.
        unit_b_id: Identifier of the second paired unit.
        origin_ids: Cluster IDs folded into the pair.
        members: Every critical point in the pair, de-duplicated by vertex id.
        centroid: (3,) Euclidean centroid on the sphere, centred frame.
        centroid_unit: (3,) unit centroid direction.
        local_euler_index: Net index of the pair (always 0).
        n_maxima: Count of maximum members.
        n_minima: Count of minimum members.
        n_saddles: Count of saddle members.
        total_saddle_index: Multiplicity-weighted saddle index.
        boundary_ring: Circular ring enclosing both units.
        separation_rad: Centroid separation in radians.
        separation_deg: Centroid separation in degrees.
        relative_barrier: Scalar range across both units divided by the field
            span.
        as_cluster: MicroCluster view of the pair, so Step 6 consumes it
            through the same interface as any other reduction unit.
    """

    pair_id: str
    unit_a_id: str
    unit_b_id: str
    origin_ids: tuple[str, ...]
    members: list[CriticalPoint]
    centroid: tuple[float, float, float]
    centroid_unit: tuple[float, float, float]
    local_euler_index: int
    n_maxima: int
    n_minima: int
    n_saddles: int
    total_saddle_index: int
    boundary_ring: list[BoundaryRingPoint]
    separation_rad: float
    separation_deg: float
    relative_barrier: float
    as_cluster: MicroCluster

    @property
    def composition_summary(self) -> str:
        """Human-readable composition string for the sidebar table."""
        parts: list[str] = []
        if self.n_maxima > 0:
            parts.append(f"{self.n_maxima} Max")
        if self.n_saddles > 0:
            if self.total_saddle_index > self.n_saddles:
                parts.append(f"{self.n_saddles} Sad (mult {self.total_saddle_index})")
            else:
                parts.append(f"{self.n_saddles} Sad")
        if self.n_minima > 0:
            parts.append(f"{self.n_minima} Min")
        return ", ".join(parts) if parts else "0 CPs"

    def to_dict(
        self, center: tuple[float, float, float] | None = None
    ) -> dict[str, Any]:
        """Return a JSON-safe summary for the headless diagnostic dump.

        Args:
            center: World-frame nucleus. When given, the emitted centroid is
                mapped into world coordinates so it agrees with the other dump
                sections (clusters, catastrophes, effective CPs).

        Returns:
            Dict with the pair identity, geometry and barrier measurement.
        """
        cx, cy, cz = self.centroid
        if center is not None:
            cx, cy, cz = cx + center[0], cy + center[1], cz + center[2]
        return {
            "pair_id": self.pair_id,
            "unit_a_id": self.unit_a_id,
            "unit_b_id": self.unit_b_id,
            "origin_ids": list(self.origin_ids),
            "separation_deg": self.separation_deg,
            "relative_barrier": self.relative_barrier,
            "centroid": [cx, cy, cz],
            "member_count": len(self.members),
            "local_euler_index": self.local_euler_index,
            "n_maxima": self.n_maxima,
            "n_minima": self.n_minima,
            "n_saddles": self.n_saddles,
        }


def _unit_vector(position: tuple[float, float, float]) -> np.ndarray:
    """Return a normalised direction for a centred-frame position.

    Args:
        position: (3,) point in the centred atom frame.

    Returns:
        A (3,) unit vector; falls back to +z for a degenerate point.
    """
    arr = np.asarray(position, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return arr / norm


def union_geometry(
    members: list[CriticalPoint],
    sphere_radius: float,
    delta_theta_mesh_rad: float,
    min_boundary_margin_deg: float,
    num_boundary_points: int,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    float,
    float,
    list[BoundaryRingPoint],
]:
    """Compute the pair centroid, enclosing ring and angular extent.

    Args:
        members: Critical points in the pair.
        sphere_radius: Sphere radius R.
        delta_theta_mesh_rad: Mesh pitch in radians.
        min_boundary_margin_deg: Angular margin added to the ring.
        num_boundary_points: Number of ring samples.

    Returns:
        Tuple of (centroid, centroid_unit, ring_radius_rad, max_ang_rad, ring).
    """
    unit_positions = np.array(
        [_unit_vector(m.position) for m in members], dtype=np.float64
    )
    mean_unit = np.mean(unit_positions, axis=0)
    norm_mean = float(np.linalg.norm(mean_unit))
    if norm_mean > 1e-12:
        centroid_unit_arr = mean_unit / norm_mean
    else:
        centroid_unit_arr = unit_positions[0]
    centroid_unit = (
        float(centroid_unit_arr[0]),
        float(centroid_unit_arr[1]),
        float(centroid_unit_arr[2]),
    )
    centroid = (
        float(centroid_unit_arr[0] * sphere_radius),
        float(centroid_unit_arr[1] * sphere_radius),
        float(centroid_unit_arr[2] * sphere_radius),
    )

    max_ang = 0.0
    for u in unit_positions:
        cos_v = float(np.clip(np.dot(centroid_unit_arr, u), -1.0, 1.0))
        max_ang = max(max_ang, math.acos(cos_v))

    margin_rad = math.radians(min_boundary_margin_deg)
    ring_radius = max(max_ang + margin_rad, delta_theta_mesh_rad)
    ring = generate_boundary_ring(
        centroid=centroid,
        sphere_radius=sphere_radius,
        angular_radius_rad=ring_radius,
        num_samples=num_boundary_points,
    )
    return centroid, centroid_unit, ring_radius, max_ang, ring


def union_spatial_diameter(
    members: list[CriticalPoint], centroid: tuple[float, float, float]
) -> float:
    """Return twice the largest member-to-centroid distance.

    Args:
        members: Critical points in the pair.
        centroid: Pair centroid in the centred frame.

    Returns:
        Twice the maximum member-to-centroid distance, in Angstrom.
    """
    if not members:
        return 0.0
    cx, cy, cz = centroid
    far = max(
        math.sqrt(
            (m.position[0] - cx) ** 2
            + (m.position[1] - cy) ** 2
            + (m.position[2] - cz) ** 2
        )
        for m in members
    )
    return 2.0 * far


def _build_pair(
    pair_id: str,
    unit_a: NeutralUnit,
    unit_b: NeutralUnit,
    separation_rad: float,
    relative_barrier: float,
    sphere_radius: float,
    delta_theta_mesh_rad: float,
    min_boundary_margin_deg: float,
    num_boundary_points: int,
) -> NeutralPair | None:
    """Assemble one NeutralPair, or None when its member index is not zero.

    Args:
        pair_id: Identifier to assign.
        unit_a: First paired unit.
        unit_b: Second paired unit.
        separation_rad: Centroid separation in radians.
        relative_barrier: Scalar range divided by the field span.
        sphere_radius: Sphere radius R.
        delta_theta_mesh_rad: Mesh pitch in radians.
        min_boundary_margin_deg: Angular margin added to the ring.
        num_boundary_points: Number of ring samples.

    Returns:
        The populated NeutralPair, or None when the member counts do not sum
        to a neutral index.
    """
    members: list[CriticalPoint] = []
    seen: set[int] = set()
    for unit in (unit_a, unit_b):
        for m in unit.members:
            if m.vertex_id in seen:
                continue
            seen.add(m.vertex_id)
            members.append(m)
    if not members:
        return None

    n_max = sum(1 for m in members if m.cp_type == "maximum")
    n_min = sum(1 for m in members if m.cp_type == "minimum")
    n_sad = sum(1 for m in members if m.cp_type == "saddle")
    total_saddle_index = sum(m.multiplicity for m in members if m.cp_type == "saddle")
    local_chi = n_max + n_min - total_saddle_index
    if local_chi != 0:
        return None

    centroid, centroid_unit, ring_radius, max_ang, ring = union_geometry(
        members=members,
        sphere_radius=sphere_radius,
        delta_theta_mesh_rad=delta_theta_mesh_rad,
        min_boundary_margin_deg=min_boundary_margin_deg,
        num_boundary_points=num_boundary_points,
    )
    spatial_diameter = union_spatial_diameter(members, centroid)
    as_cluster = MicroCluster(
        cluster_id=pair_id,
        members=list(members),
        centroid=centroid,
        centroid_unit=centroid_unit,
        angular_radius_rad=ring_radius,
        angular_radius_deg=math.degrees(ring_radius),
        angular_diameter_rad=2.0 * max_ang,
        angular_diameter_deg=math.degrees(2.0 * max_ang),
        spatial_diameter=spatial_diameter,
        n_maxima=n_max,
        n_minima=n_min,
        n_saddles=n_sad,
        total_saddle_index=total_saddle_index,
        local_euler_index=local_chi,
        is_multi_cp=len(members) > 1,
        boundary_ring=list(ring),
        morphology="neutral_pair",
        aspect_ratio=1.0,
        principal_axis_unit=(0.0, 0.0, 0.0),
        semi_major_rad=ring_radius,
        semi_minor_rad=ring_radius,
    )
    return NeutralPair(
        pair_id=pair_id,
        unit_a_id=unit_a.unit_id,
        unit_b_id=unit_b.unit_id,
        origin_ids=tuple(unit_a.origin_ids) + tuple(unit_b.origin_ids),
        members=members,
        centroid=centroid,
        centroid_unit=centroid_unit,
        local_euler_index=local_chi,
        n_maxima=n_max,
        n_minima=n_min,
        n_saddles=n_sad,
        total_saddle_index=total_saddle_index,
        boundary_ring=list(ring),
        separation_rad=separation_rad,
        separation_deg=math.degrees(separation_rad),
        relative_barrier=relative_barrier,
        as_cluster=as_cluster,
    )


def find_neutral_pairs(
    units: Sequence[NeutralUnit],
    delta_theta_mesh_rad: float,
    field_span: float = 1.0,
    k_pair: float = 2.5,
    excluded_origin_ids: Iterable[str] = (),
    sphere_radius: float = 1.0,
    min_boundary_margin_deg: float = 1.5,
    num_boundary_points: int = 48,
) -> list[NeutralPair]:
    """Find disjoint nearby opposite-index unit pairs (distance gate only).

    Only single-cluster units are eligible: a bridged corridor (``is_string``)
    is owned by the bridging stage and is never split or consumed here.  A
    unit whose origin is in ``excluded_origin_ids`` (for example a cluster
    claimed by a fused catastrophe) is also skipped, so the pair cannot be
    stranded by the Step 6 claim-skip rule.  The separation gate is the only
    gate: two opposite-index units whose centroids are within
    ``k_pair * delta_theta`` pair up regardless of the scalar relief between
    them.  The relief is still measured and reported on ``relative_barrier``.

    Args:
        units: Post-bridge reduction units.
        delta_theta_mesh_rad: Mesh pitch in radians.
        field_span: Scalar field span ``ptp(f)`` used to normalise the
            reported barrier.
        k_pair: Maximum centroid separation in mesh-pitch units.
        excluded_origin_ids: Cluster IDs owned by another reduction stage.
        sphere_radius: Sphere radius R.
        min_boundary_margin_deg: Angular margin added to the pair ring.
        num_boundary_points: Number of ring samples.

    Returns:
        Disjoint neutral pairs, greedily matched by increasing separation.

    Raises:
        ValueError: If ``delta_theta_mesh_rad`` or ``k_pair`` is not positive.
    """
    if delta_theta_mesh_rad <= 0:
        raise ValueError(
            f"delta_theta_mesh_rad must be positive, got {delta_theta_mesh_rad}"
        )
    if k_pair <= 0:
        raise ValueError(f"k_pair must be positive, got {k_pair}")

    excluded = set(excluded_origin_ids)
    eligible = [
        u
        for u in units
        if not u.is_string
        and len(u.origin_ids) == 1
        and u.origin_ids[0] not in excluded
        and abs(u.local_euler_index) == 1
        and len(u.members) > 0
    ]
    if len(eligible) < 2:
        return []

    max_sep_rad = k_pair * delta_theta_mesh_rad
    span = max(float(field_span), 1e-12)

    candidates: list[tuple[float, float, str, str, int, int]] = []
    for i in range(len(eligible)):
        a = eligible[i]
        for j in range(i + 1, len(eligible)):
            b = eligible[j]
            if a.local_euler_index + b.local_euler_index != 0:
                continue
            sep = angular_distance(a.as_cluster.centroid, b.as_cluster.centroid)
            if sep > max_sep_rad:
                continue
            values = [m.value for m in a.members] + [m.value for m in b.members]
            rel_barrier = (max(values) - min(values)) / span
            candidates.append((sep, rel_barrier, a.unit_id, b.unit_id, i, j))

    candidates.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
    used: set[str] = set()
    pairs: list[NeutralPair] = []
    for sep, rel_barrier, _id_a, _id_b, i, j in candidates:
        a = eligible[i]
        b = eligible[j]
        if a.unit_id in used or b.unit_id in used:
            continue
        pair = _build_pair(
            pair_id=f"NP{len(pairs) + 1}",
            unit_a=a,
            unit_b=b,
            separation_rad=sep,
            relative_barrier=rel_barrier,
            sphere_radius=sphere_radius,
            delta_theta_mesh_rad=delta_theta_mesh_rad,
            min_boundary_margin_deg=min_boundary_margin_deg,
            num_boundary_points=num_boundary_points,
        )
        if pair is None:
            continue
        pairs.append(pair)
        used.add(a.unit_id)
        used.add(b.unit_id)
    return pairs
