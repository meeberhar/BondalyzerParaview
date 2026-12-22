"""Local-Override Subroutine for gba_topology2.

The automatic topology produced by corridor bridging, catastrophe classification,
neutral pairing and the Step 6 reduction is a *global* description of the field.
Two families of manual, per-object adjustments sit beside it and never enter the
automatic stages:

* **Local combines**: the operator designates two or more current reduction units
  (``MC#``, ``MS#``, ``NP#`` or an earlier ``LC#``) and fuses them into one
  synthetic unit ``LC#`` carrying the summed Euler index.  The union is handed to
  the same :func:`effective_reduction_decision` rule as every other unit, so
  ``chi = 0`` annihilates, ``chi = -1`` becomes an effective saddle, ``chi = +1``
  an effective extremum, and ``chi >= +2`` is reported irreducible.  A non-neutral
  result is allowed and carries a warning string -- the operator's local judgement
  is recorded rather than second-guessed.
* **Local CP moves**: the operator places a raw or effective critical point at a
  clicked point on the atom sphere.  Moves are applied *after* the automatic
  reduction to copies of the CPs, so the automatic clustering, units and rings
  never see them; the adjusted CPs are what glyphs, basin centers, launch seeds,
  connection pools and basin boundaries receive.

The module is pure and UI-free: the viewer and ``diagnose_params.py`` both build
on it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, TypeVar

import numpy as np
import numpy.typing as npt

from gba_topology2.src.catastrophe_classifier import EffectiveCatastrophe
from gba_topology2.src.max_connection import DiscGeometry
from gba_topology2.src.micro_cluster import BoundaryRingPoint, MicroCluster
from gba_topology2.src.morse_detector import CriticalPoint, MorseDetectionResult
from gba_topology2.src.neutral_pair import union_geometry, union_spatial_diameter
from gba_topology2.src.sphere_frame import to_global
from gba_topology2.src.sphere_frame import unit as unit_vector

__all__ = [
    "CombineUnit",
    "LocalCombineResult",
    "LocalUnion",
    "apply_effective_cp_moves",
    "apply_local_combines",
    "apply_raw_cp_moves",
    "catastrophe_boundary_rotation",
    "cluster_boundary_rotation",
    "effective_move_position",
    "entity_owner_id",
    "local_move_map",
    "raw_cp_id",
    "raw_target_vertex",
    "ray_sphere_intersection",
    "rescale_to_sphere",
    "rotate_catastrophe_boundary",
    "rotate_cluster_boundary",
    "rotate_disc_geometry",
    "rotate_ring_points",
    "rotate_unit_boundary",
    "rotate_vector",
    "sphere_rotation",
    "unit_boundary_rotation",
]


class CombineUnit(Protocol):
    """Structural view of a reduction unit consumed by local combining.

    ``ReductionUnit`` in :mod:`gba_topology2.src.sphere_viewer` and
    :class:`LocalUnion` both satisfy this protocol.  Members are read-only
    properties because ``ReductionUnit`` is a frozen dataclass.
    """

    @property
    def unit_id(self) -> str: ...

    @property
    def origin_ids(self) -> tuple[str, ...]: ...

    @property
    def local_euler_index(self) -> int: ...

    @property
    def members(self) -> list[CriticalPoint]: ...

    @property
    def as_cluster(self) -> MicroCluster: ...


@dataclass(frozen=True)
class LocalUnion:
    """One operator-designated union of two or more reduction units.

    Attributes:
        union_id: Display identifier (``LC1``, ``LC2``, ...).
        unit_ids: Identifiers of the units folded into the union.
        origin_ids: Underlying cluster/corridor ids of the folded units.
        members: Every critical point in the union, de-duplicated by vertex id.
        centroid: (3,) Euclidean centroid on the sphere, centred frame.
        centroid_unit: (3,) unit centroid direction.
        local_euler_index: Net Euler index of the union.
        n_maxima: Count of maximum members.
        n_minima: Count of minimum members.
        n_saddles: Count of saddle members.
        total_saddle_index: Multiplicity-weighted saddle index.
        boundary_ring: Circular ring enclosing every member.
        warning: Empty when the union is neutral or index -1/+1; otherwise a
            sentence naming the non-neutral index.
        as_cluster: MicroCluster view of the union, so Step 6 consumes it
            through the same interface as any other reduction unit.
    """

    union_id: str
    unit_ids: tuple[str, ...]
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
    warning: str
    as_cluster: MicroCluster

    @property
    def unit_id(self) -> str:
        """The union's identifier (its ``CombUnit`` unit id)."""
        return self.union_id

    @property
    def is_string(self) -> bool:
        """A local union never takes ownership of a bridged corridor."""
        return False

    @property
    def morphology(self) -> str:
        """Morphology tag carried by the union's adapted cluster."""
        return self.as_cluster.morphology

    @property
    def aspect_ratio(self) -> float:
        """Tangent-plane anisotropy of the union."""
        return float(self.as_cluster.aspect_ratio)

    @property
    def spatial_diameter(self) -> float:
        """Extent of the union across its members (Angstrom)."""
        return float(self.as_cluster.spatial_diameter)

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


@dataclass(frozen=True)
class LocalCombineResult:
    """Outcome of one local-combine spec.

    Attributes:
        union_id: Identifier the spec asked for (``LC1`` ...).
        requested_unit_ids: Unit ids the spec listed, in order.
        resolved_unit_ids: Unit ids that actually resolved against the current
            unit list.
        applied: True when a union unit replaced the listed units.
        local_euler_index: Net index of the formed union, or None when the
            spec could not be formed.
        warning: Empty when the spec applied cleanly, otherwise the reason it
            was refused or the non-neutral warning.
    """

    union_id: str
    requested_unit_ids: tuple[str, ...]
    resolved_unit_ids: tuple[str, ...]
    applied: bool
    local_euler_index: int | None
    warning: str

    def to_dict(
        self, center: tuple[float, float, float] | None = None
    ) -> dict[str, Any]:
        """Return a JSON-safe summary for the diagnostic dump.

        Args:
            center: Unused world-frame nucleus, accepted for symmetry with the
                other dump sections.

        Returns:
            Dict with the spec identity, outcome and warning.
        """
        del center
        return {
            "id": self.union_id,
            "unit_ids": list(self.requested_unit_ids),
            "resolved_unit_ids": list(self.resolved_unit_ids),
            "applied": self.applied,
            "local_euler_index": self.local_euler_index,
            "warning": self.warning,
        }


T = TypeVar("T", bound=CombineUnit)


def apply_local_combines(
    units: Sequence[T],
    combines: Sequence[Mapping[str, Any]],
    *,
    delta_theta_mesh_rad: float,
    sphere_radius: float = 1.0,
    field_span: float = 1.0,
    build: Callable[[LocalUnion], T],
    min_boundary_margin_deg: float = 1.5,
    num_boundary_points: int = 48,
) -> tuple[list[T], list[LocalCombineResult]]:
    """Apply local-combine specs to a unit list, in order.

    Each spec names two or more unit ids from the *running* list, so a later
    spec may combine an earlier ``LC#`` with another unit.  A spec that names a
    missing or already-consumed unit, or resolves fewer than two units, is
    reported in the returned results and leaves the list unchanged.  A union
    whose net index is zero, -1 or +1 is formed silently; any other net index
    (including ``chi >= +2``) is still formed, because the operator asked for
    it, and carries a warning.

    Args:
        units: Post-bridge / post-neutral-pair reduction units.
        combines: Spec dicts of the form ``{"id": "LC1", "unit_ids": [...]}``.
        delta_theta_mesh_rad: Mesh pitch in radians.
        sphere_radius: Sphere radius R.
        field_span: Scalar field span ``ptp(f)``, used only for the warning
            text (the relative relief across the union).
        build: Converts a :class:`LocalUnion` into the caller's unit type
            (``local_union_to_unit`` in the viewer / diagnose).
        min_boundary_margin_deg: Angular margin added to the union ring.
        num_boundary_points: Number of ring samples.

    Returns:
        Tuple of (adjusted unit list, one result per spec).
    """
    current: list[T] = list(units)
    results: list[LocalCombineResult] = []
    span = max(float(field_span), 1e-12)

    for spec in combines:
        raw_id = spec.get("id")
        union_id = raw_id if isinstance(raw_id, str) and raw_id else "LC?"
        raw_ids = spec.get("unit_ids")
        requested = (
            tuple(str(u) for u in raw_ids) if isinstance(raw_ids, (list, tuple)) else ()
        )
        by_id = {u.unit_id: u for u in current}
        resolved: list[T] = []
        missing: list[str] = []
        for uid in requested:
            if uid in by_id and all(u.unit_id != uid for u in resolved):
                resolved.append(by_id[uid])
            else:
                missing.append(uid)

        if len(resolved) < 2:
            reason = (
                "combine needs at least two distinct existing units; "
                f"resolved {[u.unit_id for u in resolved]}"
                + (f", missing {missing}" if missing else "")
            )
            results.append(
                LocalCombineResult(
                    union_id=union_id,
                    requested_unit_ids=requested,
                    resolved_unit_ids=tuple(u.unit_id for u in resolved),
                    applied=False,
                    local_euler_index=None,
                    warning=reason,
                )
            )
            continue

        union = _build_local_union(
            union_id=union_id,
            unit_ids=tuple(u.unit_id for u in resolved),
            units=resolved,
            delta_theta_mesh_rad=delta_theta_mesh_rad,
            sphere_radius=sphere_radius,
            min_boundary_margin_deg=min_boundary_margin_deg,
            num_boundary_points=num_boundary_points,
        )
        member_values = [m.value for m in union.members]
        rel_relief = (
            (max(member_values) - min(member_values)) / span if member_values else 0.0
        )
        warning = ""
        if union.local_euler_index not in (0, -1, 1):
            warning = (
                f"{union_id} is not a single effective CP: net index "
                f"{union.local_euler_index:+d} (relative relief {rel_relief:.4f}); "
                "allowed locally, automatic reduction would call it irreducible"
                if union.local_euler_index >= 2
                else f"{union_id} has net index {union.local_euler_index:+d}"
            )
        if missing:
            extra = f" (ignored missing {missing})"
            warning = (
                (warning + extra)
                if warning
                else f"{union_id}: ignored missing {missing}"
            )

        consumed = {u.unit_id for u in resolved}
        next_units: list[T] = []
        inserted = False
        for unit in current:
            if unit.unit_id in consumed:
                if not inserted:
                    next_units.append(build(union))
                    inserted = True
                continue
            next_units.append(unit)
        current = next_units
        results.append(
            LocalCombineResult(
                union_id=union_id,
                requested_unit_ids=requested,
                resolved_unit_ids=tuple(u.unit_id for u in resolved),
                applied=True,
                local_euler_index=union.local_euler_index,
                warning=warning,
            )
        )

    return current, results


def _build_local_union(
    union_id: str,
    unit_ids: tuple[str, ...],
    units: Sequence[CombineUnit],
    *,
    delta_theta_mesh_rad: float,
    sphere_radius: float,
    min_boundary_margin_deg: float,
    num_boundary_points: int,
) -> LocalUnion:
    """Assemble one :class:`LocalUnion` from the units being combined.

    Args:
        union_id: Identifier to assign.
        unit_ids: Identifiers of the units folded in.
        units: The units themselves.
        delta_theta_mesh_rad: Mesh pitch in radians.
        sphere_radius: Sphere radius R.
        min_boundary_margin_deg: Angular margin added to the union ring.
        num_boundary_points: Number of ring samples.

    Returns:
        The populated LocalUnion.

    Raises:
        ValueError: If the units carry no members at all.
    """
    members: list[CriticalPoint] = []
    seen: set[int] = set()
    origin_ids: list[str] = []
    for unit in units:
        for oid in unit.origin_ids:
            if oid not in origin_ids:
                origin_ids.append(oid)
        for m in unit.members:
            if m.vertex_id in seen:
                continue
            seen.add(m.vertex_id)
            members.append(m)
    if not members:
        raise ValueError(f"local union {union_id} has no critical-point members")

    n_max = sum(1 for m in members if m.cp_type == "maximum")
    n_min = sum(1 for m in members if m.cp_type == "minimum")
    n_sad = sum(1 for m in members if m.cp_type == "saddle")
    total_saddle_index = sum(m.multiplicity for m in members if m.cp_type == "saddle")
    local_chi = n_max + n_min - total_saddle_index

    centroid, centroid_unit, ring_radius, max_ang, ring = union_geometry(
        members=members,
        sphere_radius=sphere_radius,
        delta_theta_mesh_rad=delta_theta_mesh_rad,
        min_boundary_margin_deg=min_boundary_margin_deg,
        num_boundary_points=num_boundary_points,
    )
    spatial_diameter = union_spatial_diameter(members, centroid)
    as_cluster = MicroCluster(
        cluster_id=union_id,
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
        morphology="local_combine",
        aspect_ratio=1.0,
        principal_axis_unit=(0.0, 0.0, 0.0),
        semi_major_rad=ring_radius,
        semi_minor_rad=ring_radius,
    )
    return LocalUnion(
        union_id=union_id,
        unit_ids=unit_ids,
        origin_ids=tuple(origin_ids),
        members=members,
        centroid=centroid,
        centroid_unit=centroid_unit,
        local_euler_index=local_chi,
        n_maxima=n_max,
        n_minima=n_min,
        n_saddles=n_sad,
        total_saddle_index=total_saddle_index,
        boundary_ring=list(ring),
        warning="",
        as_cluster=as_cluster,
    )


# ---------------------------------------------------------------------------
# Local CP moves
# ---------------------------------------------------------------------------


def raw_cp_id(cp: CriticalPoint) -> str:
    """Return the display id of a raw critical point (``MAX_/MIN_/SAD_<vid>``).

    Args:
        cp: The raw critical point.

    Returns:
        The id string used by the viewer tables and the overrides list.
    """
    return f"{cp.cp_type[:3].upper()}_{cp.vertex_id}"


def local_move_map(
    moves: Iterable[Mapping[str, Any]],
) -> dict[str, tuple[float, float, float]]:
    """Index the move list by target id, last entry wins.

    Args:
        moves: Move specs ``{"target_id": str, "position": [x, y, z]}``.

    Returns:
        Mapping of target id to centred-frame position.
    """
    out: dict[str, tuple[float, float, float]] = {}
    for entry in moves:
        target = entry.get("target_id")
        pos = entry.get("position")
        if not isinstance(target, str) or not target:
            continue
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            continue
        try:
            out[target] = (float(pos[0]), float(pos[1]), float(pos[2]))
        except (TypeError, ValueError):
            continue
    return out


def rescale_to_sphere(
    position: npt.ArrayLike, radius: float
) -> tuple[float, float, float]:
    """Rescale a centred-frame point radially onto the sphere of ``radius``.

    Args:
        position: (3,) point in the centred frame.
        radius: Sphere radius R.

    Returns:
        The point on the sphere along the same direction.  A degenerate point
        (zero length) maps to the +z pole.
    """
    arr = np.asarray(position, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return (0.0, 0.0, float(radius))
    scaled = arr * (float(radius) / norm)
    return (float(scaled[0]), float(scaled[1]), float(scaled[2]))


def apply_raw_cp_moves(
    morse: MorseDetectionResult,
    moves: Iterable[Mapping[str, Any]],
    sphere_radius: float,
) -> MorseDetectionResult:
    """Return a copy of the Morse result with local raw-CP moves applied.

    The original :class:`CriticalPoint` instances are frozen and shared with the
    automatic stages; moved copies are produced with ``dataclasses.replace`` so
    the automatic clustering and unit geometry never see a manual position.

    Args:
        morse: Raw Morse detection result.
        moves: Move specs (centred-frame positions; rescaled to the sphere).
        sphere_radius: Sphere radius R.

    Returns:
        A new :class:`MorseDetectionResult` carrying the moved raw CPs.
    """
    by_id = local_move_map(moves)
    if not by_id:
        return morse

    def _moved(cps: list[CriticalPoint]) -> list[CriticalPoint]:
        out: list[CriticalPoint] = []
        for cp in cps:
            target = raw_cp_id(cp)
            if target in by_id:
                pos = rescale_to_sphere(by_id[target], sphere_radius)
                out.append(replace(cp, position=pos))
            else:
                out.append(cp)
        return out

    return MorseDetectionResult(
        minima=_moved(morse.minima),
        maxima=_moved(morse.maxima),
        saddles=_moved(morse.saddles),
        euler_characteristic=morse.euler_characteristic,
        is_valid_euler=morse.is_valid_euler,
    )


def effective_move_position(
    moves: Iterable[Mapping[str, Any]],
    entity_id: str,
    sphere_radius: float,
) -> tuple[float, float, float] | None:
    """Look up a local move for one effective CP id, in the centred frame.

    Args:
        moves: Move specs, keyed by ``target_id`` (e.g. ``E-SAD_MC8``).
        entity_id: The effective CP's ``id_label``.
        sphere_radius: Sphere radius R.

    Returns:
        The centred-frame position on the sphere, or None when unmoved.
    """
    by_id = local_move_map(moves)
    raw_pos = by_id.get(entity_id)
    if raw_pos is None:
        return None
    return rescale_to_sphere(raw_pos, sphere_radius)


def apply_effective_cp_moves(
    effective_cps: Sequence[Mapping[str, Any]],
    moves: Iterable[Mapping[str, Any]],
    center: tuple[float, float, float] | None,
    sphere_radius: float,
) -> list[dict[str, Any]]:
    """Return effective-CP UI dicts with local moves applied.

    Each entry gets a ``moved_locally`` flag; an entry whose ``id_label`` has a
    move spec has its world-frame ``position`` replaced.

    Args:
        effective_cps: Effective CP UI dicts (world-frame positions).
        moves: Move specs, keyed by ``target_id``.
        center: World-frame nucleus used to map the centred-frame move out.
        sphere_radius: Sphere radius R.

    Returns:
        New list of dicts; the input dicts are not mutated.
    """
    by_id = local_move_map(moves)
    out: list[dict[str, Any]] = []
    for eff in effective_cps:
        item = dict(eff)
        label = str(item.get("id_label", ""))
        moved = label in by_id
        item["moved_locally"] = moved
        if moved:
            pos = rescale_to_sphere(by_id[label], sphere_radius)
            item["position"] = list(
                to_global(pos, center) if center is not None else pos
            )
        out.append(item)
    return out


def _effective_prefixes() -> tuple[str, ...]:
    """Return the effective-critical-point id prefixes.

    Returns:
        The three effective id prefixes in display order.
    """
    return ("E-SAD_", "E-MAX_", "E-MIN_")


def entity_owner_id(target_id: str) -> str | None:
    """Return the owning unit or catastrophe id of an effective target id.

    Args:
        target_id: A move target id such as ``E-SAD_MC8`` or ``E-MAX_LC1``.

    Returns:
        The suffix after the effective prefix (``MC8``, ``LC1``, ``CAT_1``),
        or None when ``target_id`` is not an effective id.
    """
    for prefix in _effective_prefixes():
        if target_id.startswith(prefix):
            return target_id[len(prefix) :]
    return None


def raw_target_vertex(target_id: str) -> int | None:
    """Return the mesh vertex id of a raw CP target id.

    Args:
        target_id: A move target id such as ``SAD_561`` or ``MAX_410``.

    Returns:
        The integer vertex id, or None when ``target_id`` is not a raw id.
    """
    for prefix in ("MAX_", "MIN_", "SAD_"):
        if target_id.startswith(prefix):
            tail = target_id[len(prefix) :]
            if tail.lstrip("-").isdigit():
                return int(tail)
    return None


def sphere_rotation(
    from_position: npt.ArrayLike,
    to_position: npt.ArrayLike,
    sphere_radius: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Return the minimal rotation taking one sphere point to another.

    The two positions are reduced to their radial directions, so the angle is
    the great-circle angle between them and the rotation axis is perpendicular
    to both.  Coincident directions give the identity; antipodal directions
    rotate by pi about a deterministic perpendicular axis.

    Args:
        from_position: Starting point, centred frame.
        to_position: Target point, centred frame.
        sphere_radius: Sphere radius (unused beyond API symmetry; directions
            are normalised).

    Returns:
        A (3, 3) proper rotation matrix.
    """
    a = unit_vector(from_position)
    b = unit_vector(to_position)
    if a is None or b is None:
        return np.eye(3, dtype=np.float64)
    cross = np.cross(a, b)
    sin_angle = float(np.linalg.norm(cross))
    cos_angle = float(np.dot(a, b))
    if sin_angle < 1e-12:
        if cos_angle > 0.0:
            return np.eye(3, dtype=np.float64)
        # Antipodal: pick a deterministic axis perpendicular to ``a``.
        helper = (
            np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        )
        axis = np.cross(a, helper)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            return np.eye(3, dtype=np.float64)
        axis = axis / norm
        angle = math.pi
    else:
        axis = cross / sin_angle
        angle = math.atan2(sin_angle, cos_angle)
    x, y, z = (float(axis[0]), float(axis[1]), float(axis[2]))
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    return identity + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def rotate_vector(
    vector: npt.ArrayLike, rotation: npt.ArrayLike
) -> tuple[float, float, float]:
    """Apply a rotation matrix to a centred-frame vector.

    Args:
        vector: (3,) vector.
        rotation: (3, 3) rotation matrix.

    Returns:
        The rotated vector as a float tuple.
    """
    mat = np.asarray(rotation, dtype=np.float64)
    vec = np.asarray(vector, dtype=np.float64)
    out = mat @ vec
    return (float(out[0]), float(out[1]), float(out[2]))


def rotate_ring_points(
    ring: Sequence[BoundaryRingPoint], rotation: npt.ArrayLike
) -> list[BoundaryRingPoint]:
    """Rotate every point of a boundary ring, preserving its sample angles.

    Args:
        ring: Ring points in the centred frame.
        rotation: (3, 3) rotation matrix (see :func:`sphere_rotation`).

    Returns:
        New ring points with rotated positions and unchanged ``phi_rad``.
    """
    return [
        BoundaryRingPoint(
            phi_rad=rp.phi_rad, position=rotate_vector(rp.position, rotation)
        )
        for rp in ring
    ]


def rotate_cluster_boundary(
    cluster: MicroCluster, rotation: npt.ArrayLike
) -> MicroCluster:
    """Rotate a micro-cluster boundary rigidly on the sphere.

    The centroid, unit radial, boundary ring and principal axis move; every
    radius and extent field is unchanged, so the excision boundary keeps its
    shape and angular size and simply follows the rotated centre.

    Args:
        cluster: The micro-cluster (or unit's ``as_cluster`` view).
        rotation: (3, 3) rotation matrix.

    Returns:
        A new MicroCluster with rotated geometry.
    """
    new_centroid = rotate_vector(cluster.centroid, rotation)
    new_centroid_unit = unit_vector(new_centroid)
    axis = cluster.principal_axis_unit
    has_axis = float(np.linalg.norm(np.asarray(axis, dtype=np.float64))) > 1e-12
    new_axis = rotate_vector(axis, rotation) if has_axis else (0.0, 0.0, 0.0)
    return replace(
        cluster,
        centroid=new_centroid,
        centroid_unit=(
            (
                float(new_centroid_unit[0]),
                float(new_centroid_unit[1]),
                float(new_centroid_unit[2]),
            )
            if new_centroid_unit is not None
            else cluster.centroid_unit
        ),
        boundary_ring=rotate_ring_points(cluster.boundary_ring, rotation),
        principal_axis_unit=new_axis,
    )


def rotate_catastrophe_boundary(
    catastrophe: EffectiveCatastrophe, rotation: npt.ArrayLike
) -> EffectiveCatastrophe:
    """Rotate a catastrophe boundary ring rigidly on the sphere.

    Args:
        catastrophe: The catastrophe constellation.
        rotation: (3, 3) rotation matrix.

    Returns:
        A new EffectiveCatastrophe with rotated centroid and ring.
    """
    new_centroid = rotate_vector(catastrophe.centroid, rotation)
    new_unit = unit_vector(new_centroid)
    return replace(
        catastrophe,
        centroid=new_centroid,
        centroid_unit=(
            (float(new_unit[0]), float(new_unit[1]), float(new_unit[2]))
            if new_unit is not None
            else catastrophe.centroid_unit
        ),
        boundary_ring=rotate_ring_points(catastrophe.boundary_ring, rotation),
    )


def rotate_disc_geometry(disc: DiscGeometry, rotation: npt.ArrayLike) -> DiscGeometry:
    """Rotate the fitted major axis of an excision disc geometry.

    Radii are invariant under the rigid sphere rotation; only the principal
    axis direction changes.

    Args:
        disc: The fitted disc geometry.
        rotation: (3, 3) rotation matrix.

    Returns:
        A new DiscGeometry with the rotated principal axis.
    """
    axis = disc.principal_axis_unit
    if float(np.linalg.norm(np.asarray(axis, dtype=np.float64))) <= 1e-12:
        return disc
    return replace(disc, principal_axis_unit=rotate_vector(axis, rotation))


def _compose_rotation(
    overall: npt.NDArray[np.float64], step: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Compose a step rotation on the left of an accumulated rotation.

    Args:
        overall: Accumulated rotation matrix.
        step: Next rotation matrix applied in the parent frame.

    Returns:
        ``step @ overall``.
    """
    return step @ overall


def unit_boundary_rotation(
    unit_obj: CombineUnit,
    moves: Iterable[Mapping[str, Any]],
    sphere_radius: float = 1.0,
) -> npt.NDArray[np.float64] | None:
    """Compute the boundary rotation a unit's local moves imply.

    A move whose target is the unit's effective id rotates the unit from its
    centroid to the stored position.  A raw target that is a member of the unit
    rotates it from that member's automatic position to the stored position.
    Multiple moves compose in move-list order (last entry per target wins via
    :func:`local_move_map`).

    Args:
        unit_obj: The reduction unit (or a local union).
        moves: Move specs from ``local_overrides.moves``.
        sphere_radius: Sphere radius R.

    Returns:
        The composed (3, 3) rotation, or None when the unit is not targeted.
    """
    by_id = local_move_map(moves)
    if not by_id:
        return None
    overall = np.eye(3, dtype=np.float64)
    applied = False
    members_by_vertex = {m.vertex_id: m for m in unit_obj.members}
    for target, pos in by_id.items():
        dest = rescale_to_sphere(pos, sphere_radius)
        owner = entity_owner_id(target)
        if owner is not None and owner == unit_obj.unit_id:
            centre = overall @ np.asarray(
                unit_obj.as_cluster.centroid, dtype=np.float64
            )
            step = sphere_rotation(centre, dest, sphere_radius)
            overall = _compose_rotation(overall, step)
            applied = True
            continue
        vertex = raw_target_vertex(target)
        if vertex is not None and vertex in members_by_vertex:
            member = members_by_vertex[vertex]
            current = overall @ np.asarray(member.position, dtype=np.float64)
            step = sphere_rotation(current, dest, sphere_radius)
            overall = _compose_rotation(overall, step)
            applied = True
    return overall if applied else None


def rotate_unit_boundary(unit_obj: Any, rotation: npt.ArrayLike) -> Any:
    """Return a copy of a reduction unit with its boundary rotated.

    The unit's centroid, centroid radial, boundary ring and ``as_cluster`` view
    rotate rigidly; member CPs and all index counts are untouched.

    Args:
        unit_obj: A dataclass reduction unit (``ReductionUnit`` / local union).
        rotation: (3, 3) rotation matrix.

    Returns:
        A replaced copy of the unit.
    """
    mat = np.asarray(rotation, dtype=np.float64)
    new_centroid = rotate_vector(unit_obj.as_cluster.centroid, mat)
    new_unit = unit_vector(new_centroid)
    new_cluster = rotate_cluster_boundary(unit_obj.as_cluster, mat)
    return replace(
        unit_obj,
        centroid=new_centroid,
        centroid_unit=(
            (float(new_unit[0]), float(new_unit[1]), float(new_unit[2]))
            if new_unit is not None
            else unit_obj.as_cluster.centroid_unit
        ),
        boundary_ring=rotate_ring_points(unit_obj.as_cluster.boundary_ring, mat),
        as_cluster=new_cluster,
    )


def cluster_boundary_rotation(
    cluster: MicroCluster,
    moves: Iterable[Mapping[str, Any]],
    sphere_radius: float = 1.0,
) -> npt.NDArray[np.float64] | None:
    """Compute the boundary rotation a micro-cluster's raw moves imply.

    Only raw targets that are members of the cluster rotate it; effective
    targets belong to the owning reduction unit and are handled by
    :func:`unit_boundary_rotation`.

    Args:
        cluster: The micro-cluster.
        moves: Move specs.
        sphere_radius: Sphere radius R.

    Returns:
        The composed (3, 3) rotation, or None when the cluster is not targeted.
    """
    return unit_boundary_rotation(_ClusterUnitView(cluster), moves, sphere_radius)


class _ClusterUnitView:
    """Minimal CombineUnit view over a lone micro-cluster for rotation lookup.

    Args:
        cluster: The cluster to adapt.
    """

    def __init__(self, cluster: MicroCluster) -> None:
        self._cluster = cluster

    @property
    def unit_id(self) -> str:
        """The cluster id."""
        return self._cluster.cluster_id

    @property
    def origin_ids(self) -> tuple[str, ...]:
        """The single origin id."""
        return (self._cluster.cluster_id,)

    @property
    def local_euler_index(self) -> int:
        """The cluster net index."""
        return self._cluster.local_euler_index

    @property
    def members(self) -> list[CriticalPoint]:
        """The cluster members."""
        return self._cluster.members

    @property
    def as_cluster(self) -> MicroCluster:
        """The underlying cluster."""
        return self._cluster


def catastrophe_boundary_rotation(
    catastrophe: EffectiveCatastrophe,
    moves: Iterable[Mapping[str, Any]],
    sphere_radius: float = 1.0,
) -> npt.NDArray[np.float64] | None:
    """Compute the boundary rotation a catastrophe's local moves imply.

    The catastrophe's effective id is ``E-SAD_<entity_id>``; raw members can
    also be targeted.

    Args:
        catastrophe: The catastrophe constellation.
        moves: Move specs.
        sphere_radius: Sphere radius R.

    Returns:
        The composed (3, 3) rotation, or None when not targeted.
    """
    by_id = local_move_map(moves)
    if not by_id:
        return None
    overall = np.eye(3, dtype=np.float64)
    applied = False
    members_by_vertex = {m.vertex_id: m for m in catastrophe.all_members}
    target_entity = f"E-SAD_{catastrophe.entity_id}"
    for target, pos in by_id.items():
        dest = rescale_to_sphere(pos, sphere_radius)
        if target == target_entity:
            current = overall @ np.asarray(catastrophe.centroid, dtype=np.float64)
            step = sphere_rotation(current, dest, sphere_radius)
            overall = _compose_rotation(overall, step)
            applied = True
            continue
        vertex = raw_target_vertex(target)
        if vertex is not None and vertex in members_by_vertex:
            member = members_by_vertex[vertex]
            current = overall @ np.asarray(member.position, dtype=np.float64)
            step = sphere_rotation(current, dest, sphere_radius)
            overall = _compose_rotation(overall, step)
            applied = True
    return overall if applied else None


def ray_sphere_intersection(
    origin: npt.ArrayLike,
    direction: npt.ArrayLike,
    center: npt.ArrayLike,
    radius: float,
) -> tuple[float, float, float] | None:
    """Intersect a ray with the atom sphere, returning the nearest hit.

    Args:
        origin: (3,) world-frame ray origin (the click's near point).
        direction: (3,) ray direction (need not be normalised).
        center: (3,) world-frame nucleus.
        radius: Sphere radius R.

    Returns:
        The nearest intersection point in the world frame, or None when the
        ray misses the sphere or ``radius`` is not positive.
    """
    if radius <= 0:
        return None
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-12:
        return None
    d = d / d_norm
    oc = o - c
    b = float(np.dot(oc, d))
    cc = float(np.dot(oc, oc)) - float(radius) ** 2
    disc = b * b - cc
    if disc < 0.0:
        return None
    sqrt_disc = math.sqrt(disc)
    t1 = -b - sqrt_disc
    t2 = -b + sqrt_disc
    t = t1 if t1 >= 0.0 else (t2 if t2 >= 0.0 else None)
    if t is None:
        return None
    hit = o + t * d
    return (float(hit[0]), float(hit[1]), float(hit[2]))
