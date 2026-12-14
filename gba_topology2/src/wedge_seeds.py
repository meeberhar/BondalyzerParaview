"""Wedge Seeds: turn one basin boundary into an inner, smoothed seed ring.

Why this module exists
----------------------
The basin boundary IS the separatrix. A gradient path started exactly on a
separatrix terminates at the saddle the separatrix passes through -- that is
what a separatrix is -- so seeds placed ON the boundary are degenerate: every
one of them runs to a saddle and none of them enters the basin. To build the
3D wedge out of gradient paths, the paths must start just INSIDE the boundary,
off the separatrix, where they fall into the basin's own attractor.

So this module does exactly one job: take the closed ring of one basin and
produce the seed points for the 3D gradient integration,

1. resampled to uniform arc length (the ring is a concatenation of arcs with
   kinks at the nodes, and offsetting a kinked curve inherits the kinks),
2. stepped inward by ``k`` grid spacings, in the sphere's tangent plane,
   toward the extremum the ring encloses,
3. smoothed, so the inner seeded boundary is as smooth as the geometry allows.

The offset is a great-circle step, not a translation: a point rotated toward
the interior by ``distance / radius`` radians stays exactly on the sphere, so
the seeds sit on the same surface the boundary was drawn on. A tangent-plane
translation would push them off it by ``distance**2 / (2 * radius)``.

The frame contract is inherited from :mod:`gba_topology2.src.basin_overlay`:
ring geometry is **unit radials in the centred atom frame**, and world points
are ``unit * radius + center``. This module works in unit radials and converts
at the edges, so a seed can be placed on any sphere the reader names.

Pure module: numpy and the standard library only. No VTK, no trame, no file
reads at import time, so the geometry is testable in isolation.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Point input accepted by every geometry function: a sequence of 3-sequences
#: (JSON-safe, what an overlay file carries) or an ``(N, 3)`` array (what the
#: module itself produces between steps).
PointLike = Sequence[Sequence[float]] | NDArray[np.float64]

#: A single direction: a 3-sequence or a length-3 array.
VecLike = Sequence[float] | NDArray[np.float64]

__all__ = [
    "DEFAULT_N_SEEDS_PER_SEGMENT",
    "DEFAULT_OFFSET_SPACINGS",
    "DEFAULT_PINCH_SPACINGS",
    "DEFAULT_PINCH_WINDOW_SPACINGS",
    "DEFAULT_SMOOTH_CAP_SPACINGS",
    "DEFAULT_SMOOTH_ITERATIONS",
    "SEED_SCHEMA_VERSION",
    "SeedPoint",
    "SeedSet",
    "boundary_pinch_gaps",
    "enclosed_target_unit",
    "generate_seeds",
    "generate_seeds_by_angle",
    "inside_ring",
    "inward_unit_normals",
    "offset_ring_inward",
    "resample_ring",
    "ring_tangents",
    "seed_set_from_dict",
    "seed_set_to_dict",
    "seeds_from_overlay",
    "smooth_ring",
    "smooth_ring_capped",
    "unit_arc_lengths",
]

#: A unit radial, as a plain tuple so it is JSON-safe without a converter.
Point = tuple[float, float, float]

#: Seeds per boundary segment. Ten per segment is the operator's opening
#: number: enough to see the structure of the wedge wall, few enough that the
#: paths stay individually legible on screen.
DEFAULT_N_SEEDS_PER_SEGMENT = 10

#: Offset from the boundary, in grid spacings. One spacing is the smallest step
#: the data can express; it is a control, not a constant, because one Pd
#: spacing is ~27% of a typical atomic sphere radius while a fine molecular
#: mesh is far smaller.
DEFAULT_OFFSET_SPACINGS = 1.0

#: Laplacian passes on the inner ring. Light on purpose: the point is to remove
#: the resampling's polygonal wobble, not to shrink the basin.
DEFAULT_SMOOTH_ITERATIONS = 3

#: Smoothing strength per pass, in ``(0, 0.5]``. Above 0.5 the Laplacian
#: over-relaxes and a closed ring can invert.
SMOOTH_LAMBDA = 0.25

#: Largest distance a smoothing pass may carry a seed from its boundary point,
#: in mesh spacings. Half a spacing is the operator's cap: the smoothing is
#: there to remove the boundary's little wiggles, not to move seeds onto a
#: different part of the sphere.
DEFAULT_SMOOTH_CAP_SPACINGS = 0.5

#: Tolerance on the unit-norm check of an input ring, shared with the overlay
#: reader so both modules accept the same files.
UNIT_NORM_TOL = 1e-6

#: Pinch threshold, in mesh spacings. Where two boundary segments run closer
#: together than this, the corridor between them is narrower than the seed
#: ring's own offset can express: an inward step from one wall crosses into
#: (or past) the other, the seed has no "inside" to fall into, and the
#: gradient path it feeds is a leak, not a wedge wall. Measured on arwen
#: atom 9, basin E-MAX_MC5: the boundary pinches to 0.3-1.2 spacings where
#: two sphere gradient paths merge near E-MIN_MC4, and 34 of 63 seeds landed
#: OUTSIDE the boundary along that stretch. The operator's rule: below two
#: spacings, seed nothing there. 0.0 disables the drop (the pre-pinch
#: behaviour).
DEFAULT_PINCH_SPACINGS = 2.0

#: Arc-length window, in mesh spacings, of the LOCAL boundary neighbourhood
#: the pinch metric ignores. A pinch is where the boundary comes BACK to
#: itself, so the opposing wall is far along the curve and close in space;
#: without a window, a densely sampled ring's second-neighbour edge sits a
#: hair from every point and the gap measures the sampling, not the geometry.
#: Eight spacings is comfortably wider than any real pinch (the MC5 pinch
#: measures 0-1.5 spacings) and far narrower than the smallest open basin
#: (5+ spacings on the same boundary), so the two regimes never mix.
DEFAULT_PINCH_WINDOW_SPACINGS = 8.0

#: Schema of a seed document. Independent of the overlay's schema version: a
#: seed set is a derived artifact with a different lifetime.
SEED_SCHEMA_VERSION = 2

#: Below this, two consecutive ring points are the same point and the arc
#: between them carries no direction.
_DEGENERATE_ARC = 1e-12


def _pt(vec: Sequence[float] | NDArray[np.float64]) -> Point:
    """Return a 3-vector as a plain float tuple, for JSON and dataclass fields.

    Args:
        vec: A length-3 sequence or array.

    Returns:
        ``(float(vec[0]), float(vec[1]), float(vec[2]))``.
    """
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _as_unit_array(unit_points: PointLike, what: str) -> NDArray[np.float64]:
    """Validate a sequence of unit radials and return it as ``(N, 3)`` floats.

    Args:
        unit_points: The points to validate, each a 3-sequence.
        what: Description used in the error messages.

    Returns:
        An ``(N, 3)`` float64 array of the points, unmodified.

    Raises:
        ValueError: Fewer than three points, a non-3-coordinate point, a
            non-finite coordinate, a zero vector, or a point whose norm is not
            one. The norm check is the same guard the overlay reader applies:
            a ring of world coordinates read as unit radials produces a
            plausible picture of the wrong geometry, which is the failure mode
            that must not announce itself by looking fine.
    """
    pts: NDArray[np.float64] = np.asarray(unit_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{what}: expected (N, 3) points, got shape {pts.shape}")
    if len(pts) < 3:
        raise ValueError(
            f"{what}: a closed ring needs at least 3 points, got {len(pts)}"
        )
    if not bool(np.all(np.isfinite(pts))):
        raise ValueError(f"{what}: non-finite coordinate")
    norms = np.linalg.norm(pts, axis=1)
    if bool(np.any(norms <= 0.0)):
        raise ValueError(f"{what}: a point coincides with the centre; no radial")
    if bool(np.any(np.abs(norms - 1.0) > UNIT_NORM_TOL)):
        bad = int(np.argmax(np.abs(norms - 1.0)))
        raise ValueError(
            f"{what}: point {tuple(pts[bad])} has norm {norms[bad]:.9f}, not 1. "
            "Ring geometry is UNIT radials in the centred atom frame."
        )
    return pts


def unit_arc_lengths(unit_points: PointLike) -> NDArray[np.float64]:
    """Angular length of each arc of a closed ring, in radians.

    The ring closes from the last point back to the first, the same convention
    as :attr:`basin_overlay.OverlayRing.unit_points`, so the result has one
    entry per point and the last entry is the closing arc.

    Args:
        unit_points: The ring as unit radials.

    Returns:
        ``(N,)`` array of arc angles in radians. Multiply by the sphere radius
        to get Angstrom.
    """
    pts = _as_unit_array(unit_points, "unit_arc_lengths")
    nxt = np.roll(pts, -1, axis=0)
    dots: NDArray[np.float64] = np.clip(np.einsum("ij,ij->i", pts, nxt), -1.0, 1.0)
    angles: NDArray[np.float64] = np.arccos(dots)
    return angles


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Interpolate along the great circle from ``a`` to ``b``.

    Args:
        a: Start unit radial.
        b: End unit radial.
        t: Fraction of the arc, in ``[0, 1]``.

    Returns:
        The interpolated unit radial. Falls back to normalised linear
        interpolation when the arc is too small for the spherical formula to
        be numerically meaningful.
    """
    omega = float(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0)))
    if omega < _DEGENERATE_ARC:
        out = a + t * (b - a)
    else:
        s = math.sin(omega)
        out = (math.sin((1.0 - t) * omega) * a + math.sin(t * omega) * b) / s
    n = float(np.linalg.norm(out))
    return out / n if n > 0.0 else a


def resample_ring(unit_points: PointLike, n_points: int) -> tuple[Point, ...]:
    """Resample a closed ring to uniform arc length.

    This is what makes the inner boundary smooth. A basin ring is the
    concatenation of one arc per connection, so it has a direction kink at
    every node; resampling first means the offset is applied to a curve whose
    tangent is well defined at every seed, instead of inheriting the kinks.

    Args:
        unit_points: The ring as unit radials, endpoints NOT repeated.
        n_points: Number of output points. Must be at least 3.

    Returns:
        ``n_points`` unit radials, equally spaced in angle along the ring,
        starting at the ring's own first point.

    Raises:
        ValueError: The ring is invalid (see :func:`_as_unit_array`), the ring
            has zero total length, or ``n_points`` is below 3.
    """
    if n_points < 3:
        raise ValueError(f"n_points must be at least 3, got {n_points}")
    pts = _as_unit_array(unit_points, "resample_ring")
    arcs = unit_arc_lengths(pts)
    total = float(arcs.sum())
    if total <= _DEGENERATE_ARC:
        raise ValueError("resample_ring: ring has zero total arc length")
    starts = np.concatenate(([0.0], np.cumsum(arcs)[:-1]))
    out: list[Point] = []
    for j in range(n_points):
        target = j * total / n_points
        i = int(np.searchsorted(starts, target, side="right") - 1)
        i = min(max(i, 0), len(pts) - 1)
        arc = float(arcs[i])
        t = 0.0 if arc <= _DEGENERATE_ARC else (target - float(starts[i])) / arc
        nxt = pts[(i + 1) % len(pts)]
        out.append(_pt(_slerp(pts[i], nxt, min(max(t, 0.0), 1.0))))
    return tuple(out)


def ring_tangents(unit_points: PointLike) -> NDArray[np.float64]:
    """Unit tangent of a closed ring at every point, in traversal order.

    Central differences over the neighbours, with the radial component
    projected out: the raw difference of two points on a sphere is a chord, and
    the chord is only tangent to first order. Projecting makes the frame exact,
    which matters because the inward direction is built from the cross product
    with this vector.

    Args:
        unit_points: The ring as unit radials.

    Returns:
        ``(N, 3)`` unit tangents, perpendicular to the corresponding radial.

    Raises:
        ValueError: The ring is invalid, or a point has no direction (its two
            neighbours coincide, e.g. a duplicated vertex in the input).
    """
    pts = _as_unit_array(unit_points, "ring_tangents")
    raw = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    tangents = raw - np.einsum("ij,ij->i", raw, pts)[:, None] * pts
    norms = np.linalg.norm(tangents, axis=1)
    if bool(np.any(norms <= _DEGENERATE_ARC)):
        bad = [i for i, n in enumerate(norms) if n <= _DEGENERATE_ARC]
        raise ValueError(
            f"ring_tangents: point(s) {bad} have no tangent; the ring carries a "
            "duplicated or antipodal vertex"
        )
    out: NDArray[np.float64] = tangents / norms[:, None]
    return out


def inward_unit_normals(
    unit_points: PointLike,
    tangents: PointLike,
    target_unit: VecLike,
) -> NDArray[np.float64]:
    """Unit normals in the sphere's tangent plane, pointing at the basin interior.

    At every ring point there are exactly two directions perpendicular to the
    ring and tangent to the sphere. The enclosed extremum picks the right one:
    the normal is signed so it has a positive component toward the point the
    ring encloses. Getting this sign backwards offsets the seeds OUT of the
    basin, which is why the sign is asserted in a test for both polarities.

    Args:
        unit_points: The ring as unit radials.
        tangents: The ring's unit tangents, same order (see
            :func:`ring_tangents`).
        target_unit: Unit radial of the extremum the ring encloses.

    Returns:
        ``(N, 3)`` unit normals, perpendicular to both the radial and the
        tangent, signed toward ``target_unit``.

    Raises:
        ValueError: The ring, tangents or target are invalid, the counts
            disagree, the target is not a unit radial, or the target is
            coincident with a ring point so "toward it" has no meaning.
    """
    pts = _as_unit_array(unit_points, "inward_unit_normals")
    tgts: NDArray[np.float64] = np.asarray(tangents, dtype=np.float64)
    if tgts.shape != pts.shape:
        raise ValueError(
            f"inward_unit_normals: {len(tgts)} tangents for {len(pts)} points"
        )
    t: NDArray[np.float64] = np.asarray(target_unit, dtype=np.float64)
    if t.shape != (3,) or not bool(np.all(np.isfinite(t))):
        raise ValueError(f"inward_unit_normals: bad target {target_unit!r}")
    if abs(float(np.linalg.norm(t)) - 1.0) > UNIT_NORM_TOL:
        raise ValueError("inward_unit_normals: target must be a unit radial")
    normals = np.cross(pts, tgts)
    norms = np.linalg.norm(normals, axis=1)
    if bool(np.any(norms <= _DEGENERATE_ARC)):
        raise ValueError("inward_unit_normals: degenerate frame at a ring point")
    normals = normals / norms[:, None]
    toward = t[None, :] - pts
    # normals are perpendicular to pts, so (t - pts) . n == t . n: the
    # projection onto the tangent plane needs no extra term.
    side = np.einsum("ij,ij->i", normals, toward)
    if bool(np.any(np.abs(side) <= _DEGENERATE_ARC)):
        bad = [i for i, s in enumerate(side) if abs(s) <= _DEGENERATE_ARC]
        raise ValueError(
            f"inward_unit_normals: enclosed target is on the ring's great circle "
            f"at point(s) {bad}; the interior direction is undefined there"
        )
    return np.where((side > 0.0)[:, None], normals, -normals)


def offset_ring_inward(
    unit_points: PointLike,
    target_unit: VecLike,
    distance: float,
    radius: float,
    tangents: PointLike | None = None,
) -> tuple[Point, ...]:
    """Step a ring inward along the sphere by ``distance``.

    Each point is rotated toward the interior by ``distance / radius`` radians
    about the axis perpendicular to both its radial and its inward normal. That
    is a great-circle step, so the result is exactly on the sphere: the seeds
    live on the same surface the boundary was drawn on.

    Args:
        unit_points: The ring as unit radials.
        target_unit: Unit radial of the extremum the ring encloses.
        distance: Inward step, same units as ``radius`` (Angstrom). Must be
            positive; zero is allowed and returns the ring unchanged, which is
            the "seed on the separatrix" case the tests use to show the offset
            is what saves the paths.
        radius: Sphere radius. Must be positive.
        tangents: Precomputed tangents; computed if omitted.

    Returns:
        The offset ring as unit radials, same length and order as the input.

    Raises:
        ValueError: Invalid ring/target (see :func:`inward_unit_normals`),
            ``radius`` not positive, or ``distance`` negative.
    """
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    if distance < 0.0:
        raise ValueError(f"distance must not be negative, got {distance}")
    pts = _as_unit_array(unit_points, "offset_ring_inward")
    if distance == 0.0:
        return tuple(_pt(p) for p in pts)
    tgts: NDArray[np.float64] = (
        ring_tangents(pts) if tangents is None else np.asarray(tangents, np.float64)
    )
    normals = inward_unit_normals(pts, tgts, target_unit)
    theta = distance / radius
    out = math.cos(theta) * pts + math.sin(theta) * normals
    norms = np.linalg.norm(out, axis=1)
    out = out / norms[:, None]
    return tuple(_pt(p) for p in out)


def smooth_ring(
    unit_points: PointLike,
    iterations: int = DEFAULT_SMOOTH_ITERATIONS,
    lam: float = SMOOTH_LAMBDA,
) -> tuple[Point, ...]:
    """Laplacian-smooth a closed ring on the sphere.

    Each pass moves every point a fraction ``lam`` of the way toward the
    midpoint of its two neighbours and renormalises, which keeps the ring on
    the sphere and keeps it closed -- there are no endpoints to pin, because
    the ring has none. The smoothing is deliberately light: it removes the
    polygonal wobble a resampled curve leaves, not the basin's shape.

    Args:
        unit_points: The ring as unit radials.
        iterations: Number of passes; 0 returns the ring unchanged.
        lam: Strength per pass, in ``(0, 0.5]``.

    Returns:
        The smoothed ring as unit radials.

    Raises:
        ValueError: Invalid ring, negative ``iterations``, or ``lam`` outside
            ``(0, 0.5]``.
    """
    if iterations < 0:
        raise ValueError(f"iterations must not be negative, got {iterations}")
    if not 0.0 < lam <= 0.5:
        raise ValueError(f"lam must be in (0, 0.5], got {lam}")
    pts = _as_unit_array(unit_points, "smooth_ring")
    for _ in range(iterations):
        neighbours = 0.5 * (np.roll(pts, 1, axis=0) + np.roll(pts, -1, axis=0))
        pts = pts + lam * (neighbours - pts)
        pts = pts / np.linalg.norm(pts, axis=1)[:, None]
    return tuple(_pt(p) for p in pts)


def smooth_ring_capped(
    unit_points: PointLike,
    max_displacement: float,
    radius: float,
    iterations: int = DEFAULT_SMOOTH_ITERATIONS,
    lam: float = SMOOTH_LAMBDA,
) -> tuple[Point, ...]:
    """Laplacian-smooth a ring, clamping every point's travel to a cap.

    The operator's rule for the seed ring: smooth as much as the geometry
    wants, but a seed may not wander far from the boundary point it came
    from -- the seeds must stay "just inside" the boundary, and an uncapped
    Laplacian on a coarse ring shrinks the polygon measurably (the flow is
    curve shortening). So after every pass each point is pulled back along
    the great circle to its ORIGINAL position if it has travelled further
    than ``max_displacement``. The cap is a ceiling, not a target: a point
    the smoothing leaves alone is left alone.

    Args:
        unit_points: The ring as unit radials.
        max_displacement: Largest allowed travel per point, same units as
            ``radius`` (Angstrom). Must be positive.
        radius: Sphere radius, so the cap becomes the angle
            ``max_displacement / radius`` on the unit sphere. Must be positive.
        iterations: Number of smoothing passes; 0 returns the ring unchanged.
        lam: Smoothing strength per pass, in ``(0, 0.5]``.

    Returns:
        The smoothed, capped ring as unit radials.

    Raises:
        ValueError: Invalid ring, non-positive cap/radius, negative
            ``iterations``, or ``lam`` outside ``(0, 0.5]``.
    """
    if max_displacement <= 0.0:
        raise ValueError(f"max_displacement must be positive, got {max_displacement}")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    pts = _as_unit_array(unit_points, "smooth_ring_capped")
    origin = pts.copy()
    max_angle = min(max_displacement / radius, math.pi)
    smoothed = smooth_ring(pts, iterations=iterations, lam=lam)
    out = np.asarray(smoothed, dtype=np.float64)
    # Clamp each point's angular distance from its origin to max_angle.
    dots = np.clip(np.einsum("ij,ij->i", out, origin), -1.0, 1.0)
    angles = np.arccos(dots)
    over = angles > max_angle
    if bool(np.any(over)):
        # slerp(origin, out, max_angle / angle) per over-cap point.
        t = np.where(over, max_angle / np.where(angles > 0.0, angles, 1.0), 1.0)
        sin_a = np.sin(angles)
        safe = np.where(sin_a > _DEGENERATE_ARC, sin_a, 1.0)
        w0 = np.sin((1.0 - t) * angles) / safe
        w1 = np.sin(t * angles) / safe
        clamped = w0[:, None] * origin + w1[:, None] * out
        # Degenerate arcs (angle ~ 0) cannot slerp; the point is at its origin.
        clamped = np.where((sin_a > _DEGENERATE_ARC)[:, None], clamped, origin)
        out = np.where(over[:, None], clamped, out)
        out = out / np.linalg.norm(out, axis=1)[:, None]
    return tuple(_pt(p) for p in out)


def boundary_pinch_gaps(
    unit_points: PointLike, window: float = math.inf
) -> NDArray[np.float64]:
    """Angular distance from each ring point to the ring's FAR-AWAY edges.

    An edge is "far away" from point ``i`` when its midpoint is more than
    ``window`` radians of arc length away from ``i`` along the ring (cyclic
    distance). Excluding the local neighbourhood is what makes the metric
    meaningful on a densely sampled ring: with only the two incident edges
    excluded, the second-neighbour edge of a fine polyline sits a hair away
    from every point and the gap measures the sampling, not the geometry.
    With a window, the gap at a point is the distance to the part of the
    boundary that has come back around -- the OPPOSING wall of a pinch,
    which is far along the curve and close in space. The default (an
    infinite window, i.e. only the two incident edges excluded) matches the
    coarse-ring convention and keeps small test rings working.

    Distance is to the edge's great-circle ARC, not its supporting circle: a
    point beyond the arc's end is measured to the nearer endpoint, so the
    number is a true point-to-polyline distance.

    Args:
        unit_points: The ring as unit radials, endpoints not repeated.
        window: Arc-length half-width, radians, of the local neighbourhood
            excluded from the measurement.

    Returns:
        ``(N,)`` array of angular gaps in radians. ``inf`` where no edge is
        far enough away (a ring shorter than the window has none).
    """
    pts = _as_unit_array(unit_points, "boundary_pinch_gaps")
    n = len(pts)
    if n < 4:
        return np.full(n, math.inf)
    a = pts
    b = np.roll(pts, -1, axis=0)
    # (N samples, N edges) point-to-arc distances, computed in one broadcast.
    ab = np.cross(a, b)
    nab = np.linalg.norm(ab, axis=1)
    degenerate = nab <= _DEGENERATE_ARC
    ab = ab / np.where(degenerate[:, None], 1.0, nab[:, None])
    dot_pa = np.clip(pts @ a.T, -1.0, 1.0)
    dot_pb = np.clip(pts @ b.T, -1.0, 1.0)
    dot_pab = np.clip(pts @ ab.T, -1.0, 1.0)
    dot_ab = np.clip(a @ b.T, -1.0, 1.0)
    d_a = np.arccos(dot_pa)
    d_b = np.arccos(dot_pb)
    d_arc = np.arccos(dot_ab)
    # Perpendicular distance to the supporting great circle, valid only when
    # the point lies inside the arc's lune (d_a + d_b == d_arc).
    d_plane = np.arcsin(np.clip(np.abs(dot_pab), -1.0, 1.0))
    in_lune = d_a + d_b <= d_arc + 1e-9
    d = np.where(in_lune, d_plane, np.minimum(d_a, d_b))
    d = np.where(degenerate[None, :], d_a, d)
    # Mask the edges whose midpoint is within ``window`` of the sample along
    # the ring (cyclic). The incident edges are always inside any positive
    # window, so this subsumes the two-edge exclusion.
    seg = unit_arc_lengths(pts)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    mid = 0.5 * (cum[:-1] + cum[1:])
    total = cum[-1]
    ds = np.abs(mid[None, :] - cum[:-1][:, None])
    ds = np.minimum(ds, total - ds)
    # An infinite window means "exclude the incident edges only": the incident
    # edge midpoints sit half a segment away, the next edge's a segment and a
    # half, so one segment length separates them.
    limit = window if math.isfinite(window) else float(seg.max())
    d = np.where(ds <= limit, math.inf, d)
    return d.min(axis=1)


@dataclass(frozen=True)
class SeedPoint:
    """One 3D seed for the gradient integration.

    Attributes:
        unit_position: The seed as a unit radial in the centred atom frame.
        position: The seed in world coordinates, ``unit * radius + center``.
        segment_index: Which boundary segment the seed belongs to, in the
            ring's traversal order.
        index_in_segment: Position within the segment, ``0 .. n-1``.
        arc_length: Arc length along the ORIGINAL boundary at the seed's
            parent point, Angstrom.
        offset_distance: How far inward the seed sits, Angstrom.
    """

    unit_position: Point
    position: Point
    segment_index: int
    index_in_segment: int
    arc_length: float
    offset_distance: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form of the seed."""
        return {
            "unit_position": list(self.unit_position),
            "position": list(self.position),
            "segment_index": self.segment_index,
            "index_in_segment": self.index_in_segment,
            "arc_length": self.arc_length,
            "offset_distance": self.offset_distance,
        }


@dataclass(frozen=True)
class SeedSet:
    """The seeds for one basin, plus the geometry they were derived from.

    Carries the boundary it came from on purpose: the operator's Step 2
    checkpoint is "the seed locations RELATIVE TO the selected boundary", so
    the original ring and the inner ring travel with the seeds and a viewer can
    draw all three without re-deriving anything.

    Attributes:
        enclosed_id: The extremum the boundary encloses.
        enclosed_polarity: ``"maximum"`` or ``"minimum"``.
        center: Nucleus the geometry is centred on, world frame.
        radius: Sphere radius, Angstrom.
        spacing: Grid spacing the offset was measured in, Angstrom.
        offset_spacings: Offset in grid spacings.
        offset_distance: ``spacing * offset_spacings``, Angstrom.
        n_seeds_per_segment: Seeds placed per boundary segment.
        n_segments: Boundary segments the ring was divided into.
        boundary_unit_points: The ORIGINAL ring, resampled to uniform arc
            length, as unit radials. The reference curve.
        inner_unit_points: The offset, smoothed ring the seeds sit on. The
            FULL ring, including the points at a pinch that seed nothing;
            ``inner_arcs`` is the seeded subset.
        seeds: The seed points, in traversal order. A pinch region contributes
            no seeds (see :data:`DEFAULT_PINCH_SPACINGS`).
        target_unit: Unit radial of the enclosed extremum, the interior
            reference the offset was signed against.
        n_seeds_dropped: Seeds the pinch rule removed. 0 when nothing was
            dropped (the common case, and every pre-pinch document).
        inner_arcs: ``inner_unit_points`` split into the maximal cyclic runs
            of seeded points -- the inner curve to DRAW, open at every pinch.
            Empty for a pre-pinch set; a full ring yields one run.
        inner_arcs_closed: True when the runs form the complete ring (nothing
            was dropped), so a renderer should close each arc; False when the
            arcs are open at a pinch.
    """

    enclosed_id: str
    enclosed_polarity: str
    center: Point
    radius: float
    spacing: float
    offset_spacings: float
    offset_distance: float
    n_seeds_per_segment: int
    n_segments: int
    boundary_unit_points: tuple[Point, ...] = ()
    inner_unit_points: tuple[Point, ...] = ()
    seeds: tuple[SeedPoint, ...] = ()
    target_unit: Point = (0.0, 0.0, 1.0)
    warnings: tuple[str, ...] = ()
    n_seeds_dropped: int = 0
    inner_arcs: tuple[tuple[Point, ...], ...] = ()
    inner_arcs_closed: bool = True

    @property
    def n_seeds(self) -> int:
        """Total seed count."""
        return len(self.seeds)

    def positions(self) -> np.ndarray:
        """Seeds as an ``(N, 3)`` world-coordinate array, for the integrator."""
        if not self.seeds:
            return np.zeros((0, 3), dtype=np.float64)
        return np.array([s.position for s in self.seeds], dtype=np.float64)

    def boundary_positions(self) -> np.ndarray:
        """The original boundary as an ``(N, 3)`` world-coordinate array."""
        return _world(self.boundary_unit_points, self.center, self.radius)

    def inner_positions(self) -> np.ndarray:
        """The inner ring as an ``(N, 3)`` world-coordinate array."""
        return _world(self.inner_unit_points, self.center, self.radius)

    def inner_arc_positions(self) -> tuple[np.ndarray, ...]:
        """The seeded inner curve as world-coordinate arcs, one array per run.

        The arcs to DRAW: the full ring when nothing was dropped (draw it
        closed when :attr:`inner_arcs_closed`), open at every pinch otherwise.
        Falls back to the single full ring when the set predates the pinch
        fields.
        """
        if not self.inner_arcs:
            full = self.inner_positions()
            return (full,) if full.shape[0] else ()
        return tuple(_world(arc, self.center, self.radius) for arc in self.inner_arcs)


def _world(
    unit_points: PointLike, center: Sequence[float], radius: float
) -> NDArray[np.float64]:
    """Place unit radials on ``(center, radius)`` as an ``(N, 3)`` array."""
    if len(unit_points) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    pts: NDArray[np.float64] = np.asarray(unit_points, dtype=np.float64)
    out: NDArray[np.float64] = (
        pts * float(radius) + np.asarray(center, np.float64)[None, :]
    )
    return out


def _to_world(
    unit_points: PointLike, center: Sequence[float], radius: float
) -> tuple[Point, ...]:
    """Place unit radials on ``(center, radius)`` as float tuples."""
    return tuple(_pt(p) for p in _world(unit_points, center, radius))


def _ring_winding(
    unit_points: NDArray[np.float64], samples: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Winding number of a closed ring of great-circle arcs about each sample.

    Each edge contributes the signed angle its endpoints sweep in the plane
    perpendicular to the sample direction, so a ring that loops once about the
    sample accumulates 2*pi. This is the point-in-polygon test on the sphere:
    unlike a half-plane (edge-side) test it is exact for a NON-CONVEX ring,
    which a real basin boundary is -- its vertices are minima and saddles at
    different colatitudes, so it zig-zags as it goes round.

    Args:
        unit_points: ``(N, 3)`` unit radials, endpoints not repeated.
        samples: ``(M, 3)`` unit radials to wind about.

    Returns:
        ``(winding, degenerate)``. ``winding`` is in turns; ``degenerate[k]`` is
        True when some vertex is parallel or antiparallel to sample ``k``, which
        makes that sample's winding undefined (it sits on a vertex).
    """
    closed = np.vstack([unit_points, unit_points[:1]])
    total = np.zeros(len(samples), dtype=np.float64)
    degenerate = np.zeros(len(samples), dtype=bool)
    for a, b in itertools.pairwise(closed):
        av = a[None, :] - np.einsum("i,ij->ij", samples @ a, samples)
        bv = b[None, :] - np.einsum("i,ij->ij", samples @ b, samples)
        na = np.linalg.norm(av, axis=1)
        nb = np.linalg.norm(bv, axis=1)
        ok = (na > _DEGENERATE_ARC) & (nb > _DEGENERATE_ARC)
        degenerate |= ~ok
        av = av / np.where(na[:, None] == 0.0, 1.0, na[:, None])
        bv = bv / np.where(nb[:, None] == 0.0, 1.0, nb[:, None])
        sweep = np.arctan2(
            np.einsum("ij,ij->i", np.cross(av, bv), samples),
            np.einsum("ij,ij->i", av, bv),
        )
        total += np.where(ok, sweep, 0.0)
    return total / (2.0 * math.pi), degenerate


def _on_ring(
    unit_points: NDArray[np.float64], samples: NDArray[np.float64], tol: float
) -> NDArray[np.bool_]:
    """True for samples lying on the ring's arcs.

    Args:
        unit_points: ``(N, 3)`` unit radials, endpoints not repeated.
        samples: ``(M, 3)`` unit radials.
        tol: Distance from the edge's great circle plane that counts as on it.

    Returns:
        ``(M,)`` booleans.
    """
    closed = np.vstack([unit_points, unit_points[:1]])
    on = np.zeros(len(samples), dtype=bool)
    for a, b in itertools.pairwise(closed):
        normal = np.cross(a, b)
        if float(np.linalg.norm(normal)) <= _DEGENERATE_ARC:
            on |= np.linalg.norm(samples - a[None, :], axis=1) <= tol
            continue
        normal = normal / float(np.linalg.norm(normal))
        on |= (
            (np.abs(samples @ normal) <= tol)
            & (samples @ a > 0.0)
            & (samples @ b > 0.0)
        )
    return on


def inside_ring(
    unit_points: PointLike,
    target_unit: VecLike,
    samples: PointLike,
    tol: float = 1e-9,
) -> np.ndarray:
    """Strict inside/outside test for a ring of great-circle arcs.

    The ring is the boundary AS DRAWN: one geodesic per edge, closing from the
    last vertex to the first. A sample is inside when it lies in the same region
    of the sphere as ``target_unit`` -- the extremum the ring encloses -- decided
    by the winding number of the ring about each point. Tying the answer to the
    enclosed extremum is what makes the test agree with the inward offset by
    construction: both define "in" as "where the basin's own extremum is".

    Winding, not edge-sides: a half-plane test is the geodesic CONVEX HULL, and a
    real basin boundary is not convex -- its vertices are minima and saddles at
    different colatitudes, and it can swing 44 deg to 81 deg in radius as it goes
    round. The hull cuts across every concavity, so it is not the basin. See
    ``tests/test_wedge_seeds.py::TestInsideRing`` for the two analytic cases where
    the predicates disagree.

    Args:
        unit_points: The ring as unit radials, endpoints not repeated.
        target_unit: Unit radial of the extremum the ring encloses.
        samples: The points to classify, as unit radials.
        tol: Distance from an edge's great circle that counts as ON the ring,
            hence not strictly inside.

    Returns:
        ``(M,)`` booleans, True when the sample is strictly inside.

    Raises:
        ValueError: The ring, target or samples are not unit radials, or the
            target lies on the ring (its winding is undefined, so it cannot
            define the interior).
    """
    pts = _as_unit_array(unit_points, "inside_ring ring")
    samples_arr: NDArray[np.float64] = np.asarray(samples, dtype=np.float64)
    if samples_arr.size == 0:
        return np.zeros((0,), dtype=bool)
    if samples_arr.ndim != 2 or samples_arr.shape[1] != 3:
        raise ValueError(
            f"inside_ring samples: expected (M, 3), got shape {samples_arr.shape}"
        )
    t: NDArray[np.float64] = np.asarray(target_unit, dtype=np.float64)
    if t.shape != (3,) or abs(float(np.linalg.norm(t)) - 1.0) > UNIT_NORM_TOL:
        raise ValueError("inside_ring: target_unit must be a unit radial")
    w_target, target_degenerate = _ring_winding(pts, t[None, :])
    if bool(target_degenerate.any()) or bool(_on_ring(pts, t[None, :], tol).any()):
        raise ValueError(
            "inside_ring: enclosed target lies on the ring; the interior of the "
            "boundary is defined by the extremum it encloses, so that point "
            "cannot be on the boundary itself"
        )
    w_samples, degenerate = _ring_winding(pts, samples_arr)
    inside = np.abs(w_samples - float(w_target[0])) < 0.5
    inside &= ~degenerate
    inside &= ~_on_ring(pts, samples_arr, tol)
    return inside


def enclosed_target_unit(cps: Sequence[Any], enclosed_id: str) -> Point:
    """Find the unit radial of an enclosed extremum among overlay CPs.

    Args:
        cps: The overlay's CP records, each with ``cp_id`` and
            ``unit_position`` (duck-typed so a test can pass a simple record).
        enclosed_id: The CP id the ring encloses.

    Returns:
        The CP's unit radial.

    Raises:
        ValueError: No CP carries ``enclosed_id``. A ring whose extremum is
            absent from the file cannot be offset inward, because the interior
            direction is defined by that point.
    """
    for cp in cps:
        if str(cp.cp_id) == str(enclosed_id):
            pos = cp.unit_position
            return _pt(pos)
    raise ValueError(
        f"No overlay CP with id {enclosed_id!r}; the interior direction of the "
        "boundary is defined by the extremum it encloses"
    )


def _pinch_keep_flags(
    boundary_unit: NDArray[np.float64],
    parents: Sequence[int],
    radius: float,
    spacing: float,
    pinch_spacings: float,
) -> tuple[list[bool], str | None]:
    """Per-seed keep flags from the pinch rule.

    A seed is dropped when its PARENT point on the boundary has a gap to the
    boundary's opposing edge smaller than ``pinch_spacings`` mesh spacings
    (arc length), i.e. when the angular gap is below
    ``pinch_spacings * spacing / radius`` radians. The gaps are measured on
    the boundary's ORIGINAL (fine) ring, not the resampled one: resampling to
    seed spacing is coarser than a real pinch, and the resampled polyline
    cuts straight across the narrow inlet and hides it. A non-positive
    ``pinch_spacings`` disables the rule entirely.

    Args:
        boundary_unit: The original boundary ring as unit radials.
        parents: Parent boundary index for each seed slot (the resampled
            ring's node map), one per seed.
        radius: Sphere radius in Angstrom.
        spacing: Mesh spacing in Angstrom.
        pinch_spacings: Drop threshold in mesh spacings.

    Returns:
        ``(keep, note)``: the per-seed keep flags (all True when the rule is
        disabled or nothing is inside the threshold) and a human-readable
        note naming the dropped count, or ``None`` when nothing was dropped.
    """
    n = len(parents)
    keep = [True] * n
    if pinch_spacings <= 0.0 or spacing <= 0.0 or radius <= 0.0 or n == 0:
        return keep, None
    threshold = pinch_spacings * spacing / radius
    window = DEFAULT_PINCH_WINDOW_SPACINGS * spacing / radius
    gaps = boundary_pinch_gaps(boundary_unit, window=window)
    if not np.isfinite(gaps).any():
        return keep, None
    seed_gaps = gaps[np.asarray(parents, dtype=int)]
    dropped = seed_gaps < threshold
    if not dropped.any():
        return keep, None
    flags = [not bool(d) for d in dropped]
    if not any(flags):
        # The whole ring is inside the threshold: seeding nothing is never the
        # intent, so keep everything and let the outside-seed warning speak.
        return keep, None
    return flags, (
        f"{int(dropped.sum())} of {n} seeds are within {pinch_spacings:g} mesh "
        "spacings of an opposing boundary segment (a pinch where two gradient "
        "paths merged); no seeds are launched there and the inner curve is "
        "opened at the pinch."
    )


def _inner_arcs(
    inner: PointLike,
    keep: Sequence[bool],
) -> tuple[tuple[Point, ...], ...]:
    """Split the inner ring into the maximal cyclic runs of kept points.

    Args:
        inner: The inner ring as unit radials.
        keep: Per-point keep flags from :func:`_pinch_keep_flags`.

    Returns:
        Unit-radial arcs, matching ``inner_unit_points``' frame. One
        full-length arc when nothing was dropped; empty when nothing is kept.
    """
    arr = np.asarray(inner, dtype=np.float64)
    arcs: list[tuple[Point, ...]] = []
    for run in _cyclic_runs(keep):
        pts = arr[np.array(run, dtype=int)]
        arcs.append(tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts))
    return tuple(arcs)


def _cyclic_runs(keep: Sequence[bool]) -> list[list[int]]:
    """Maximal cyclic runs of True in a closed boolean sequence.

    The inner ring is a cycle, so a run that wraps the seam is ONE run, not
    two: the seeded arcs of a ring with one pinch form a single open curve
    whose ends are the two sides of that pinch. A run is reported in traversal
    order starting at its lowest index; an all-True sequence yields one run of
    every index.

    Args:
        keep: The per-point keep flags, ring order.

    Returns:
        Index lists, in traversal order, empty when nothing is kept.
    """
    n = len(keep)
    if n == 0 or not any(keep):
        return []
    if all(keep):
        return [list(range(n))]
    # Start each run at a False->True transition; walking n steps from there
    # visits the whole cycle exactly once, seam included.
    starts = [i for i in range(n) if keep[i] and not keep[(i - 1) % n]]
    runs: list[list[int]] = []
    for s in starts:
        run = [s]
        j = (s + 1) % n
        while j != s and keep[j]:
            run.append(j)
            j = (j + 1) % n
        runs.append(run)
    return runs


def generate_seeds(
    unit_points: PointLike,
    target_unit: VecLike,
    center: Sequence[float],
    radius: float,
    spacing: float,
    *,
    enclosed_id: str = "",
    enclosed_polarity: str = "maximum",
    n_seeds_per_segment: int = DEFAULT_N_SEEDS_PER_SEGMENT,
    offset_spacings: float = DEFAULT_OFFSET_SPACINGS,
    n_segments: int | None = None,
    smooth_iterations: int = DEFAULT_SMOOTH_ITERATIONS,
    pinch_spacings: float = DEFAULT_PINCH_SPACINGS,
) -> SeedSet:
    """Build the inner seed ring for one basin boundary.

    The pipeline, in the order that matters:

    1. **resample** the ring to uniform arc length, so the spacing is uniform
       and the central-difference tangent is defined at every seed. Resampling
       alone does NOT remove the kinks at the ring's nodes -- a corner stays a
       corner -- which is why step 3 exists;
    2. **offset** every point inward by ``spacing * offset_spacings`` along the
       great circle toward the enclosed extremum, off the separatrix;
    3. **smooth** the inner ring;
    4. **label** each point with its segment, ``n_seeds_per_segment`` per
       segment, so the per-segment structure is visible and the count is exact.

    Resampling density is chosen so that every seed lands on a resampled point:
    ``n_segments * n_seeds_per_segment`` points, one per seed. That is what
    makes ``segment_index`` exact rather than a nearest-point guess.

    Args:
        unit_points: The boundary as unit radials (an
            :class:`basin_overlay.OverlayRing`'s ``unit_points``).
        target_unit: Unit radial of the extremum the boundary encloses.
        center: Nucleus, world frame.
        radius: Sphere radius, Angstrom.
        spacing: Grid spacing of the 3D volume the paths will be traced in,
            Angstrom. Never hardcoded -- Pd's Zone 0 is 0.1131 A and a fine
            molecular mesh is much smaller.
        enclosed_id: Label for the enclosed extremum.
        enclosed_polarity: ``"maximum"`` or ``"minimum"``.
        n_seeds_per_segment: Seeds per boundary segment.
        offset_spacings: Inward step in grid spacings.
        n_segments: Segments to divide the ring into. Defaults to the number of
            arcs implied by the ring's node count when the caller passes it;
            here it defaults to the resampled point count divided by the seeds
            per segment, and must divide it exactly.
        smooth_iterations: Laplacian passes on the inner ring.

    Returns:
        The :class:`SeedSet`, carrying the original boundary, the inner ring
        and the seeds.

    Raises:
        ValueError: Invalid ring/target/radius/spacing, a non-positive seed
            count, a negative offset, or a ring too short to offset (its total
            arc length is below the offset, which would carry a seed past the
            far side of the basin).
    """
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    if n_seeds_per_segment < 1:
        raise ValueError(
            f"n_seeds_per_segment must be at least 1, got {n_seeds_per_segment}"
        )
    if offset_spacings < 0.0:
        raise ValueError(f"offset_spacings must not be negative, got {offset_spacings}")
    pts = _as_unit_array(unit_points, "generate_seeds")
    t_unit: NDArray[np.float64] = np.asarray(target_unit, dtype=np.float64)
    if t_unit.shape != (3,) or abs(float(np.linalg.norm(t_unit)) - 1.0) > UNIT_NORM_TOL:
        raise ValueError("generate_seeds: target_unit must be a unit radial")

    segments = int(n_segments) if n_segments is not None else max(len(pts), 3)
    if segments < 1:
        raise ValueError(f"n_segments must be at least 1, got {segments}")
    n_points = max(segments * n_seeds_per_segment, 3)

    distance = float(spacing) * float(offset_spacings)
    arcs = unit_arc_lengths(pts)
    total_angle = float(arcs.sum())
    if distance > 0.0 and total_angle <= distance / radius:
        raise ValueError(
            f"generate_seeds: ring arc length {total_angle * radius:.4f} A is not "
            f"greater than the inward offset {distance:.4f} A; the seeds would be "
            "carried past the far side of the basin"
        )

    resampled = resample_ring(pts, n_points)
    inner = offset_ring_inward(resampled, t_unit, distance, radius)
    inner = smooth_ring(inner, iterations=smooth_iterations)

    # The separatrix is the ring's GEODESIC arcs, not the resampled chord
    # polyline, and a geodesic bulges toward the enclosed pole. An offset
    # smaller than that bulge can leave a seed outside the boundary as drawn,
    # which is the one failure of this module that would not announce itself --
    # the path simply runs to the neighbouring basin. Tested with the exact
    # predicate and reported rather than silently accepted.
    #
    # A real boundary is deeply concave (the Pd basins swing 44 deg to 81 deg in
    # radius as they go round), so a seed can also cross a NEARBY concavity --
    # the perpendicular normal wraps around the tip of a petal. Raising
    # offset_spacings does not fix that case, hence the wording.
    # Arc length along the ORIGINAL ring at each seed's parent point, so the
    # table can say where on the boundary a seed came from. The parent index is
    # clamped, not wrapped: the last seeds sit on the closing arc, whose start
    # is the ring's final vertex, and wrapping them to vertex 0 would report an
    # arc length of zero at the end of the ring.
    cum = np.concatenate(([0.0], np.cumsum(arcs))) * radius
    parent = [
        min(round(j * len(pts) / n_points), len(pts) - 1) for j in range(n_points)
    ]
    # The pinch rule: a boundary point whose OPPOSING edge is closer than
    # pinch_spacings mesh spacings has no interior to seed -- the inward step
    # crosses the far wall. Drop those seeds and open the inner curve there.
    keep, pinch_note = _pinch_keep_flags(pts, parent, radius, spacing, pinch_spacings)
    kept_idx = np.array([j for j, k in enumerate(keep) if k], dtype=int)

    # The inside check runs on the KEPT seeds only: a dropped seed is not
    # reported as "outside", it seeds nothing at all.
    warnings: tuple[str, ...] = ()
    if pinch_note:
        warnings = (pinch_note,)
    inside = inside_ring(pts, t_unit, np.asarray(inner, dtype=np.float64))
    n_outside = int((~inside[kept_idx]).sum())
    if n_outside:
        message = (
            f"{n_outside} of {len(kept_idx)} seeds fall outside the boundary's "
            f"geodesic arcs: the inward offset {distance:.6f} A crosses the "
            "boundary, either because it does not clear the arcs' bulge toward "
            "the enclosed extremum or because it wraps around a concavity. "
            "Adjust offset_spacings."
        )
        warnings = (*warnings, message)

    seeds: list[SeedPoint] = []
    for j, unit in enumerate(inner):
        if not keep[j]:
            continue
        seeds.append(
            SeedPoint(
                unit_position=unit,
                position=_to_world([unit], center, radius)[0],
                segment_index=j // n_seeds_per_segment,
                index_in_segment=j % n_seeds_per_segment,
                arc_length=float(cum[parent[j]]),
                offset_distance=distance,
            )
        )

    if pinch_note:
        warnings = (*warnings, pinch_note)

    return SeedSet(
        enclosed_id=str(enclosed_id),
        enclosed_polarity=str(enclosed_polarity),
        center=_pt(center),
        radius=float(radius),
        spacing=float(spacing),
        offset_spacings=float(offset_spacings),
        offset_distance=distance,
        n_seeds_per_segment=int(n_seeds_per_segment),
        n_segments=int(segments),
        boundary_unit_points=_to_world(resampled, (0.0, 0.0, 0.0), 1.0),
        inner_unit_points=_to_world(inner, (0.0, 0.0, 0.0), 1.0),
        seeds=tuple(seeds),
        target_unit=_pt(t_unit),
        warnings=warnings,
        n_seeds_dropped=len(inner) - len(seeds),
        inner_arcs=_inner_arcs(inner, keep),
        inner_arcs_closed=not any(not k for k in keep),
    )


def generate_seeds_by_angle(
    unit_points: PointLike,
    target_unit: VecLike,
    center: Sequence[float],
    radius: float,
    spacing: float,
    *,
    spacing_deg: float,
    enclosed_id: str = "",
    enclosed_polarity: str = "maximum",
    offset_spacings: float = DEFAULT_OFFSET_SPACINGS,
    smooth_cap_spacings: float = DEFAULT_SMOOTH_CAP_SPACINGS,
    smooth_iterations: int = DEFAULT_SMOOTH_ITERATIONS,
    pinch_spacings: float = DEFAULT_PINCH_SPACINGS,
) -> SeedSet:
    """Build the inner seed ring with seeds spaced by ANGLE, not per segment.

    The operator's Step 2 rule: the seed skeleton is uniform in angle --
    ``spacing_deg`` apart along the boundary -- because the wedge wall wants
    an even picket fence, and a per-segment count makes the density follow
    whatever segmentation the boundary's chaining happens to have. The count
    follows from the ring's own total angle: ``n = round(total / spacing)``,
    at least 3.

    The pipeline matches :func:`generate_seeds` (resample, offset inward,
    smooth) with one change: smoothing is CAPPED. Each seed may travel at
    most ``smooth_cap_spacings`` mesh spacings from its boundary point, so
    the smoothing removes the boundary's little wiggles without letting a
    seed drift off the "just inside" shell the offset defines.

    Args:
        unit_points: The boundary as unit radials, endpoints not repeated.
        target_unit: Unit radial of the extremum the boundary encloses.
        center: Nucleus, world frame.
        radius: Sphere radius, Angstrom.
        spacing: Mesh spacing of the 3D volume, Angstrom.
        spacing_deg: Angular spacing between seeds, degrees. Must be in
            ``(0, 120]``; the count is clamped to at least 3 seeds.
        enclosed_id: Label for the enclosed extremum.
        enclosed_polarity: ``"maximum"`` or ``"minimum"``.
        offset_spacings: Inward step in mesh spacings.
        smooth_cap_spacings: Largest smoothing travel, in mesh spacings.
        smooth_iterations: Laplacian passes on the inner ring.
        pinch_spacings: Drop threshold, mesh spacings. A boundary point whose
            opposing edge is closer than this seeds nothing (see
            :data:`DEFAULT_PINCH_SPACINGS`); 0.0 disables the rule.

    Returns:
        The :class:`SeedSet`. ``n_segments`` is 1 and
        ``n_seeds_per_segment`` is the seed count: angular spacing has no
        segment structure, and the fields stay for the document schema.

    Raises:
        ValueError: Invalid ring/target/radius/spacing, ``spacing_deg``
            outside ``(0, 120]``, a negative offset, or a ring too short to
            offset (see :func:`generate_seeds`).
    """
    if not 0.0 < spacing_deg <= 120.0:
        raise ValueError(f"spacing_deg must be in (0, 120], got {spacing_deg}")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    if offset_spacings < 0.0:
        raise ValueError(f"offset_spacings must not be negative, got {offset_spacings}")
    pts = _as_unit_array(unit_points, "generate_seeds_by_angle")
    t_unit: NDArray[np.float64] = np.asarray(target_unit, dtype=np.float64)
    if t_unit.shape != (3,) or abs(float(np.linalg.norm(t_unit)) - 1.0) > UNIT_NORM_TOL:
        raise ValueError("generate_seeds_by_angle: target_unit must be a unit radial")

    arcs = unit_arc_lengths(pts)
    total_angle = float(arcs.sum())
    if total_angle <= _DEGENERATE_ARC:
        raise ValueError("generate_seeds_by_angle: ring has zero total arc length")
    spacing_rad = math.radians(spacing_deg)
    n_points = max(round(total_angle / spacing_rad), 3)

    distance = float(spacing) * float(offset_spacings)
    if distance > 0.0 and total_angle <= distance / radius:
        raise ValueError(
            f"generate_seeds_by_angle: ring arc length {total_angle * radius:.4f} A "
            f"is not greater than the inward offset {distance:.4f} A; the seeds "
            "would be carried past the far side of the basin"
        )

    resampled = resample_ring(pts, n_points)
    inner = offset_ring_inward(resampled, t_unit, distance, radius)
    cap = float(spacing) * float(smooth_cap_spacings)
    inner = smooth_ring_capped(
        inner, max_displacement=cap, radius=radius, iterations=smooth_iterations
    )

    # The pinch rule runs BEFORE the inside check: a dropped seed is not
    # reported as "outside", it seeds nothing at all.
    parent = [
        min(round(j * len(pts) / n_points), len(pts) - 1) for j in range(n_points)
    ]
    keep, pinch_note = _pinch_keep_flags(pts, parent, radius, spacing, pinch_spacings)
    kept_idx = np.array([j for j, k in enumerate(keep) if k], dtype=int)

    warnings: tuple[str, ...] = ()
    if pinch_note:
        warnings = (pinch_note,)
    inside = inside_ring(pts, t_unit, np.asarray(inner, dtype=np.float64))
    n_outside = int((~inside[kept_idx]).sum())
    if n_outside:
        warnings = (
            *warnings,
            (
                f"{n_outside} of {len(kept_idx)} seeds fall outside the boundary's "
                f"geodesic arcs: the inward offset {distance:.6f} A crosses the "
                "boundary, either because it does not clear the arcs' bulge toward "
                "the enclosed extremum or because it wraps around a concavity. "
                "Adjust offset_spacings."
            ),
        )

    cum = np.concatenate(([0.0], np.cumsum(arcs))) * radius
    seeds: list[SeedPoint] = []
    for j, unit in enumerate(inner):
        if not keep[j]:
            continue
        seeds.append(
            SeedPoint(
                unit_position=unit,
                position=_to_world([unit], center, radius)[0],
                segment_index=0,
                index_in_segment=j,
                arc_length=float(cum[parent[j]]),
                offset_distance=distance,
            )
        )

    return SeedSet(
        enclosed_id=str(enclosed_id),
        enclosed_polarity=str(enclosed_polarity),
        center=_pt(center),
        radius=float(radius),
        spacing=float(spacing),
        offset_spacings=float(offset_spacings),
        offset_distance=distance,
        n_seeds_per_segment=n_points,
        n_segments=1,
        boundary_unit_points=_to_world(resampled, (0.0, 0.0, 0.0), 1.0),
        inner_unit_points=_to_world(inner, (0.0, 0.0, 0.0), 1.0),
        seeds=tuple(seeds),
        target_unit=_pt(t_unit),
        warnings=warnings,
        n_seeds_dropped=len(inner) - len(seeds),
        inner_arcs=_inner_arcs(inner, keep),
        inner_arcs_closed=not any(not k for k in keep),
    )


def seeds_from_overlay(
    overlay: Any,
    ring_index: int = 0,
    *,
    center: Sequence[float] | None = None,
    radius: float | None = None,
    spacing: float,
    n_seeds_per_segment: int = DEFAULT_N_SEEDS_PER_SEGMENT,
    offset_spacings: float = DEFAULT_OFFSET_SPACINGS,
    smooth_iterations: int = DEFAULT_SMOOTH_ITERATIONS,
) -> SeedSet:
    """Build the seeds for one ring of a :class:`basin_overlay.BoundaryOverlay`.

    The handoff seam: an overlay is what the sphere viewer hands over, and this
    is the one call that turns it into seeds. Centre and radius default to the
    overlay's recorded source values, and a caller rendering on a different
    sphere passes its own -- the overlay's frame contract is that placement
    always uses the sphere BEING DRAWN.

    Args:
        overlay: The overlay handed over from the basin locator.
        ring_index: Which ring of the overlay to seed.
        center: Target nucleus; defaults to the overlay's source centre.
        radius: Target sphere radius; defaults to the overlay's source radius.
        spacing: Grid spacing of the 3D volume, Angstrom.
        n_seeds_per_segment: Seeds per boundary segment.
        offset_spacings: Inward step in grid spacings.
        smooth_iterations: Laplacian passes on the inner ring.

    Returns:
        The :class:`SeedSet` for that ring.

    Raises:
        IndexError: ``ring_index`` is outside the overlay's rings.
        ValueError: The ring's enclosed extremum is not among the overlay's
            CPs (see :func:`enclosed_target_unit`), or the overlay carries no
            rings, or :func:`generate_seeds` rejects its arguments.
    """
    rings = tuple(getattr(overlay, "rings", ()))
    if not rings:
        raise ValueError("Overlay carries no rings")
    if not 0 <= ring_index < len(rings):
        raise IndexError(
            f"ring_index {ring_index} outside overlay rings 0..{len(rings) - 1}"
        )
    ring = rings[ring_index]
    c: Point = (
        _pt(getattr(overlay, "source_center", (0.0, 0.0, 0.0)))
        if center is None
        else _pt(center)
    )
    r = (
        float(getattr(overlay, "source_radius", 1.0))
        if radius is None
        else float(radius)
    )
    target = enclosed_target_unit(tuple(getattr(overlay, "cps", ())), ring.enclosed_id)
    return generate_seeds(
        ring.unit_points,
        target,
        c,
        r,
        spacing,
        enclosed_id=ring.enclosed_id,
        enclosed_polarity=ring.enclosed_polarity,
        n_seeds_per_segment=n_seeds_per_segment,
        offset_spacings=offset_spacings,
        n_segments=max(len(ring.node_ids), 3),
        smooth_iterations=smooth_iterations,
    )


def seed_set_to_dict(seed_set: SeedSet) -> dict[str, Any]:
    """Convert a seed set to its JSON-safe document.

    Args:
        seed_set: The seeds to serialize.

    Returns:
        A dict ready for ``json.dump``, carrying the boundary, the inner ring
        and the seeds, so a viewer can draw all three from the file alone.
    """
    return {
        "seed_schema_version": SEED_SCHEMA_VERSION,
        "tool": "gba_topology2.wedge_seeds",
        "enclosed_id": seed_set.enclosed_id,
        "enclosed_polarity": seed_set.enclosed_polarity,
        "center": list(seed_set.center),
        "radius": seed_set.radius,
        "spacing": seed_set.spacing,
        "offset_spacings": seed_set.offset_spacings,
        "offset_distance": seed_set.offset_distance,
        "n_seeds_per_segment": seed_set.n_seeds_per_segment,
        "n_segments": seed_set.n_segments,
        "target_unit": list(seed_set.target_unit),
        "boundary_unit_points": [list(p) for p in seed_set.boundary_unit_points],
        "inner_unit_points": [list(p) for p in seed_set.inner_unit_points],
        "seeds": [s.to_dict() for s in seed_set.seeds],
        "warnings": list(seed_set.warnings),
        "n_seeds_dropped": seed_set.n_seeds_dropped,
        "inner_arcs": [[list(p) for p in arc] for arc in seed_set.inner_arcs],
    }


def seed_set_from_dict(doc: Any) -> SeedSet:
    """Rebuild a seed set from its document, validating the geometry.

    Args:
        doc: The document produced by :func:`seed_set_to_dict`.

    Returns:
        The seed set.

    Raises:
        KeyError: A required field is absent.
        TypeError: The document is not an object.
        ValueError: A field has an unusable value, or a stored ring point is
            not a unit radial.
    """
    if not isinstance(doc, dict):
        raise TypeError(f"Seed document must be an object, got {type(doc).__name__}")
    version = int(doc.get("seed_schema_version", 0))
    if version not in (1, SEED_SCHEMA_VERSION):
        raise ValueError(
            f"Unsupported seed_schema_version {version}; this build reads "
            f"1-{SEED_SCHEMA_VERSION}"
        )
    center = _point(doc["center"], "center")
    radius = float(doc["radius"])
    seeds = tuple(
        SeedPoint(
            unit_position=_point(s["unit_position"], "seed unit_position"),
            position=_point(s["position"], "seed position"),
            segment_index=int(s["segment_index"]),
            index_in_segment=int(s["index_in_segment"]),
            arc_length=float(s["arc_length"]),
            offset_distance=float(s["offset_distance"]),
        )
        for s in doc.get("seeds", ())
    )
    return SeedSet(
        enclosed_id=str(doc.get("enclosed_id", "")),
        enclosed_polarity=str(doc.get("enclosed_polarity", "maximum")),
        center=center,
        radius=radius,
        spacing=float(doc["spacing"]),
        offset_spacings=float(doc["offset_spacings"]),
        offset_distance=float(doc["offset_distance"]),
        n_seeds_per_segment=int(doc["n_seeds_per_segment"]),
        n_segments=int(doc["n_segments"]),
        boundary_unit_points=tuple(
            _point(p, "boundary point") for p in doc.get("boundary_unit_points", ())
        ),
        inner_unit_points=tuple(
            _point(p, "inner point") for p in doc.get("inner_unit_points", ())
        ),
        seeds=seeds,
        target_unit=_point(doc.get("target_unit", (0.0, 0.0, 1.0)), "target_unit"),
        warnings=tuple(str(w) for w in doc.get("warnings", ())),
        n_seeds_dropped=int(doc.get("n_seeds_dropped", 0)),
        inner_arcs=tuple(
            tuple(_point(p, "inner arc point") for p in arc)
            for arc in doc.get("inner_arcs", ())
        ),
        # Closed iff the pinch rule dropped nothing; a v1 document has no
        # pinch fields, so its inner ring is the whole (unbroken) curve.
        inner_arcs_closed=int(doc.get("n_seeds_dropped", 0)) == 0,
    )


def _point(raw: Any, what: str) -> Point:
    """Validate a stored 3-coordinate point and return it as a float tuple.

    Args:
        raw: The stored coordinate list.
        what: Description used in the error message.

    Returns:
        The point as a float tuple.

    Raises:
        ValueError: Not 3 coordinates, or a non-finite coordinate.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{what}: expected 3 coordinates, got {raw!r}")
    out = (float(raw[0]), float(raw[1]), float(raw[2]))
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what}: non-finite coordinate {raw!r}")
    return out
