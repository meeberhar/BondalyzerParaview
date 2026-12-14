"""Tests for :mod:`gba_topology2.src.wedge_seeds`.

The module's whole job is to get seeds OFF the separatrix and ON to the sphere,
so the tests are about those two facts plus the counts the operator reads on
screen:

* the seed count is exactly ``n_segments * n_seeds_per_segment``;
* every seed is strictly inside the ring, and the sign of "inside" is checked
  for BOTH polarities, because the offset direction is defined by the enclosed
  extremum and getting it backwards seeds the neighbouring basin;
* the offset distance is ``spacing * offset_spacings`` of great-circle arc;
* every seed stays on the sphere (a tangent-plane translation would not);
* smoothing reduces the ring's total turning and keeps it closed;
* the document round-trips.

All geometry is analytic: rings are small circles about a pole, whose interior
and arc lengths are known in closed form. No ``.plt`` is involved.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from gba_topology2.src.wedge_seeds import (
    DEFAULT_N_SEEDS_PER_SEGMENT,
    DEFAULT_OFFSET_SPACINGS,
    SEED_SCHEMA_VERSION,
    SeedPoint,
    SeedSet,
    boundary_pinch_gaps,
    enclosed_target_unit,
    generate_seeds,
    generate_seeds_by_angle,
    inside_ring,
    inward_unit_normals,
    offset_ring_inward,
    resample_ring,
    ring_tangents,
    seed_set_from_dict,
    seed_set_to_dict,
    seeds_from_overlay,
    smooth_ring,
    smooth_ring_capped,
    unit_arc_lengths,
)

CENTER = (0.0, 0.0, 0.0)
RADIUS = 0.5
SPACING = 0.02
POLE = (0.0, 0.0, 1.0)


def small_circle(colatitude: float, n: int = 12) -> list[tuple[float, float, float]]:
    """A closed ring of constant colatitude about +z, as unit radials.

    Args:
        colatitude: Angle from +z in radians; the ring's interior is the cap
            containing +z.
        n: Number of vertices.

    Returns:
        ``n`` unit radials, endpoints not repeated.
    """
    return [
        (
            math.sin(colatitude) * math.cos(2.0 * math.pi * i / n),
            math.sin(colatitude) * math.sin(2.0 * math.pi * i / n),
            math.cos(colatitude),
        )
        for i in range(n)
    ]


def is_inside_cap(unit: tuple[float, float, float], colatitude: float) -> bool:
    """True when a unit radial lies in the cap bounded by ``colatitude``."""
    return math.acos(max(-1.0, min(1.0, unit[2]))) < colatitude - 1e-9


# ---------------------------------------------------------------- arc length


class TestUnitArcLengths:
    def test_equator_ring_sums_to_full_circle(self) -> None:
        arcs = unit_arc_lengths(small_circle(math.pi / 2, n=8))
        assert arcs.sum() == pytest.approx(2.0 * math.pi, abs=1e-12)

    def test_closing_arc_is_included(self) -> None:
        arcs = unit_arc_lengths(small_circle(1.0, n=6))
        assert len(arcs) == 6
        assert arcs.min() == pytest.approx(arcs.max(), rel=1e-12)

    def test_rejects_world_coordinates(self) -> None:
        """The overlay's frame contract is unit radials; a world ring must fail."""
        with pytest.raises(ValueError, match="not 1"):
            unit_arc_lengths([(1.0, 0.0, 5.0), (0.0, 1.0, 5.0), (1.0, 1.0, 5.0)])

    def test_rejects_two_point_ring(self) -> None:
        with pytest.raises(ValueError, match="at least 3"):
            unit_arc_lengths([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])


# ----------------------------------------------------------------- resampling


class TestResampleRing:
    def test_returns_requested_count(self) -> None:
        assert len(resample_ring(small_circle(1.0, n=7), 40)) == 40

    def test_uniform_spacing_on_a_small_circle(self) -> None:
        out = resample_ring(small_circle(1.0, n=5), 60)
        arcs = unit_arc_lengths(out)
        assert arcs.min() == pytest.approx(arcs.max(), rel=1e-9)

    def test_starts_at_the_rings_first_point(self) -> None:
        ring = small_circle(1.0, n=9)
        out = resample_ring(ring, 27)
        assert out[0] == pytest.approx(ring[0], abs=1e-12)

    def test_stays_on_the_sphere(self) -> None:
        for p in resample_ring(small_circle(1.1, n=6), 33):
            assert float(np.linalg.norm(p)) == pytest.approx(1.0, abs=1e-12)

    def test_resampling_preserves_the_rings_corners(self) -> None:
        """Resampling spaces points evenly; it does NOT round a corner.

        A ring's nodes are genuine direction kinks and resampling keeps them,
        which is exactly why :func:`smooth_ring` is a separate step.
        """
        coarse = small_circle(1.0, n=5)
        fine = resample_ring(coarse, 100)
        assert _total_turning(fine) > _total_turning(coarse)

    def test_rejects_too_few_output_points(self) -> None:
        with pytest.raises(ValueError, match="at least 3"):
            resample_ring(small_circle(1.0, n=6), 2)

    def test_rejects_a_zero_length_ring(self) -> None:
        p = (1.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="zero total arc length"):
            resample_ring([p, p, p], 9)


def _total_turning(ring: list[tuple[float, float, float]] | tuple) -> float:
    """Sum of exterior angles of a ring, a direct measure of its kinks."""
    pts = np.asarray(ring, dtype=np.float64)
    fwd = np.roll(pts, -1, axis=0) - pts
    fwd = fwd / np.linalg.norm(fwd, axis=1)[:, None]
    dots = np.clip(np.einsum("ij,ij->i", fwd, np.roll(fwd, -1, axis=0)), -1.0, 1.0)
    return float(np.arccos(dots).sum())


def wiggly_circle(n: int = 12) -> list[tuple[float, float, float]]:
    """A small circle whose colatitude alternates +/-3 deg: the test wiggles.

    The operator's worry in one ring: a boundary with little wiggles must not
    hand its wiggles to the seed ring, and the capped smoother is the answer.
    """
    return small_circle_wobbled(math.radians(40), math.radians(3.0), n)


def small_circle_wobbled(
    colatitude: float, wiggle: float, n: int
) -> list[tuple[float, float, float]]:
    """Small circle at ``colatitude``, alternating +/- ``wiggle`` per vertex."""
    return [
        (
            math.sin(colatitude + (wiggle if i % 2 else -wiggle))
            * math.cos(2.0 * math.pi * i / n),
            math.sin(colatitude + (wiggle if i % 2 else -wiggle))
            * math.sin(2.0 * math.pi * i / n),
            math.cos(colatitude + (wiggle if i % 2 else -wiggle)),
        )
        for i in range(n)
    ]


# ------------------------------------------------------------------ tangents


class TestRingTangents:
    def test_perpendicular_to_the_radial(self) -> None:
        ring = small_circle(1.0, n=10)
        pts = np.asarray(ring)
        for p, t in zip(pts, ring_tangents(ring)):
            assert float(np.dot(p, t)) == pytest.approx(0.0, abs=1e-12)
            assert float(np.linalg.norm(t)) == pytest.approx(1.0, abs=1e-12)

    def test_points_in_traversal_order_on_the_equator(self) -> None:
        ring = small_circle(math.pi / 2, n=8)
        t = ring_tangents(ring)[0]
        # First vertex is at +x; traversal is counter-clockwise about +z.
        assert t[0] == pytest.approx(0.0, abs=1e-9)
        assert t[1] > 0.0

    def test_rejects_a_repeated_vertex(self) -> None:
        """A vertex whose two neighbours coincide has no traversal direction."""
        a, b, c = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        with pytest.raises(ValueError, match="no tangent"):
            ring_tangents([a, b, a, c])


# ------------------------------------------------------------- inward normals


class TestInwardUnitNormals:
    def test_points_into_the_cap_containing_the_target(self) -> None:
        colat = 1.0
        ring = small_circle(colat, n=10)
        normals = inward_unit_normals(ring, ring_tangents(ring), (0.0, 0.0, 1.0))
        for n in normals:
            # Moving along n from the ring decreases colatitude: into the cap.
            assert n[2] > 0.0

    def test_sign_flips_when_the_target_is_the_opposite_pole(self) -> None:
        ring = small_circle(1.0, n=10)
        up = inward_unit_normals(ring, ring_tangents(ring), (0.0, 0.0, 1.0))
        down = inward_unit_normals(ring, ring_tangents(ring), (0.0, 0.0, -1.0))
        np.testing.assert_allclose(up, -down, atol=1e-12)

    def test_perpendicular_to_radial_and_tangent(self) -> None:
        ring = small_circle(1.2, n=9)
        pts = np.asarray(ring)
        tg = ring_tangents(ring)
        for p, t, n in zip(pts, tg, inward_unit_normals(ring, tg, (0.0, 0.0, 1.0))):
            assert float(np.dot(p, n)) == pytest.approx(0.0, abs=1e-12)
            assert float(np.dot(t, n)) == pytest.approx(0.0, abs=1e-12)

    def test_rejects_mismatched_counts(self) -> None:
        ring = small_circle(1.0, n=8)
        with pytest.raises(ValueError, match="tangents for"):
            inward_unit_normals(ring, ring_tangents(ring)[:4], (0.0, 0.0, 1.0))

    def test_rejects_a_non_unit_target(self) -> None:
        ring = small_circle(1.0, n=8)
        with pytest.raises(ValueError, match="target must be a unit radial"):
            inward_unit_normals(ring, ring_tangents(ring), (0.0, 0.0, 3.0))


# ------------------------------------------------------------------- offset


class TestOffsetRingInward:
    def test_moves_every_point_into_the_basin(self) -> None:
        colat = 1.0
        ring = small_circle(colat, n=12)
        out = offset_ring_inward(ring, (0.0, 0.0, 1.0), SPACING, RADIUS)
        assert all(is_inside_cap(p, colat) for p in out)

    def test_arc_distance_is_the_requested_offset(self) -> None:
        colat = 1.0
        ring = small_circle(colat, n=12)
        out = offset_ring_inward(ring, (0.0, 0.0, 1.0), SPACING, RADIUS)
        for a, b in zip(ring, out):
            ang = math.acos(max(-1.0, min(1.0, float(np.dot(a, b)))))
            assert ang * RADIUS == pytest.approx(SPACING, abs=1e-12)

    def test_zero_offset_is_the_identity(self) -> None:
        ring = small_circle(1.0, n=12)
        out = offset_ring_inward(ring, (0.0, 0.0, 1.0), 0.0, RADIUS)
        for a, b in zip(ring, out):
            assert a == pytest.approx(b, abs=1e-12)

    def test_stays_on_the_sphere(self) -> None:
        out = offset_ring_inward(
            small_circle(1.0, n=12), (0.0, 0.0, 1.0), SPACING * 3, RADIUS
        )
        for p in out:
            assert float(np.linalg.norm(p)) == pytest.approx(1.0, abs=1e-12)

    def test_rejects_negative_distance(self) -> None:
        with pytest.raises(ValueError, match="must not be negative"):
            offset_ring_inward(small_circle(1.0, n=8), (0.0, 0.0, 1.0), -0.1, RADIUS)

    def test_rejects_non_positive_radius(self) -> None:
        with pytest.raises(ValueError, match="radius must be positive"):
            offset_ring_inward(small_circle(1.0, n=8), (0.0, 0.0, 1.0), SPACING, 0.0)


# ----------------------------------------------------------------- smoothing


class TestSmoothRing:
    def test_reduces_turning(self) -> None:
        ring = resample_ring(small_circle(1.0, n=5), 40)
        assert _total_turning(smooth_ring(ring, iterations=6)) < _total_turning(ring)

    def test_keeps_the_ring_on_the_sphere_and_closed(self) -> None:
        ring = resample_ring(small_circle(1.0, n=6), 30)
        out = smooth_ring(ring, iterations=5)
        assert len(out) == len(ring)
        for p in out:
            assert float(np.linalg.norm(p)) == pytest.approx(1.0, abs=1e-12)
        arcs = unit_arc_lengths(out)
        mean = float(arcs.mean())
        assert arcs.max() - arcs.min() < 0.05 * mean

    def test_zero_iterations_is_the_identity(self) -> None:
        ring = resample_ring(small_circle(1.0, n=6), 20)
        np.testing.assert_allclose(np.asarray(smooth_ring(ring, iterations=0)), ring)

    def test_shrinkage_is_small_and_vanishes_with_resolution(self) -> None:
        """Laplacian smoothing is a curve-shortening flow; the shrink is bounded.

        A ring of chords relaxes toward its centre of curvature, which here is
        the enclosed extremum, so smoothing moves it slightly INSIDE the basin.
        That direction is benign for seeds (inward is where they belong) and the
        displacement scales with the square of the point spacing, so a finer
        ring shrinks less. Measured on the analytic circle directly: resampling
        first would fold in the resampling's own corner-cutting.
        """
        assert 0.0 < _cap_shrink(small_circle(1.0, n=48))
        assert _cap_shrink(small_circle(1.0, n=192)) < _cap_shrink(
            small_circle(1.0, n=48)
        )
        assert _cap_shrink(small_circle(1.0, n=192)) < 1e-3


def _penetration(seed_set: SeedSet) -> list[float]:
    """Colatitude reduction of each seed, in radians, about the +z pole."""
    return _penetration_points(s.unit_position for s in seed_set.seeds)


def _penetration_points(units: Iterable[Sequence[float]]) -> list[float]:
    """Colatitude reduction of each unit radial, in radians, about +z."""
    return [1.0 - math.acos(max(-1.0, min(1.0, float(u[2])))) for u in units]


def _cap_shrink(ring: Sequence[Sequence[float]]) -> float:
    """How far a smoothed ring moves inside the colatitude it started on."""
    out = smooth_ring(ring, iterations=3)
    return 1.0 - min(math.acos(p[2]) for p in out)

    def test_rejects_out_of_range_lambda(self) -> None:
        ring = resample_ring(small_circle(1.0, n=6), 20)
        with pytest.raises(ValueError, match=r"lam must be in"):
            smooth_ring(ring, lam=0.9)


# -------------------------------------------------------------- generate_seeds


class TestGenerateSeeds:
    def seeds(
        self,
        n_segments: int = 6,
        n_seeds_per_segment: int = DEFAULT_N_SEEDS_PER_SEGMENT,
        offset_spacings: float = DEFAULT_OFFSET_SPACINGS,
        smooth_iterations: int = 3,
    ) -> SeedSet:
        return generate_seeds(
            small_circle(1.0, n=6),
            (0.0, 0.0, 1.0),
            CENTER,
            RADIUS,
            SPACING,
            enclosed_id="E-MAX_MC1",
            enclosed_polarity="maximum",
            n_segments=n_segments,
            n_seeds_per_segment=n_seeds_per_segment,
            offset_spacings=offset_spacings,
            smooth_iterations=smooth_iterations,
        )

    def test_count_is_exactly_segments_times_seeds_per_segment(self) -> None:
        ss = self.seeds()
        assert ss.n_seeds == 6 * DEFAULT_N_SEEDS_PER_SEGMENT
        assert len(ss.seeds) == ss.n_seeds

    def test_custom_counts_are_honoured(self) -> None:
        ss = self.seeds(n_segments=4, n_seeds_per_segment=3)
        assert ss.n_seeds == 12
        assert ss.n_seeds_per_segment == 3
        assert ss.n_segments == 4

    def test_segment_labels_are_complete_and_ordered(self) -> None:
        ss = self.seeds(n_segments=5, n_seeds_per_segment=4)
        assert [s.segment_index for s in ss.seeds] == [i // 4 for i in range(20)]
        assert [s.index_in_segment for s in ss.seeds] == [i % 4 for i in range(20)]

    def test_every_seed_is_strictly_inside_for_a_maximum(self) -> None:
        """Interior is the cap about +z, the enclosed maximum's side."""
        ss = self.seeds()
        assert all(is_inside_cap(s.unit_position, 1.0) for s in ss.seeds)

    def test_every_seed_is_strictly_inside_for_a_minimum(self) -> None:
        """Same ring, enclosed minimum at the opposite pole: interior flips."""
        ss = generate_seeds(
            small_circle(math.pi - 1.0, n=6),
            (0.0, 0.0, -1.0),
            CENTER,
            RADIUS,
            SPACING,
            enclosed_id="E-MIN_MC2",
            enclosed_polarity="minimum",
            n_segments=6,
        )
        # Interior of a ring at colatitude pi-1 enclosing the -z pole is the
        # cap AROUND -z, i.e. colatitude GREATER than the boundary's.
        assert all(
            math.acos(max(-1.0, min(1.0, s.unit_position[2]))) > math.pi - 1.0 + 1e-9
            for s in ss.seeds
        )

    def test_offset_distance_is_k_grid_spacings(self) -> None:
        ss = self.seeds(offset_spacings=2.5)
        assert ss.offset_distance == pytest.approx(2.5 * SPACING)
        assert all(s.offset_distance == ss.offset_distance for s in ss.seeds)

    def test_seed_stays_near_its_parent_by_about_the_offset(self) -> None:
        """The offset sets the step; smoothing only perturbs it slightly.

        The exact great-circle distance is asserted on
        :func:`offset_ring_inward` itself. Here the inner ring has also been
        smoothed, so the honest claim is that each seed sits within a small
        band of one offset from the boundary point it grew from.
        """
        ss = self.seeds(offset_spacings=DEFAULT_OFFSET_SPACINGS)
        for seed, parent in zip(ss.seeds, ss.boundary_unit_points):
            ang = math.acos(
                max(-1.0, min(1.0, float(np.dot(seed.unit_position, parent))))
            )
            assert 0.5 * ss.offset_distance < ang * RADIUS < 1.5 * ss.offset_distance

    def test_seeds_are_in_world_coordinates(self) -> None:
        center = (1.0, 2.0, 3.0)
        ss = generate_seeds(
            small_circle(1.0, n=6),
            (0.0, 0.0, 1.0),
            center,
            RADIUS,
            SPACING,
            n_segments=6,
        )
        for s in ss.seeds:
            v = np.asarray(s.position) - np.asarray(center)
            assert float(np.linalg.norm(v)) == pytest.approx(RADIUS, abs=1e-9)

    def test_positions_array_shape(self) -> None:
        ss = self.seeds()
        assert ss.positions().shape == (ss.n_seeds, 3)
        assert ss.boundary_positions().shape == (ss.n_seeds, 3)
        assert ss.inner_positions().shape == (ss.n_seeds, 3)

    def test_inner_ring_is_smoother_than_the_boundary(self) -> None:
        ss = self.seeds(n_segments=5, n_seeds_per_segment=8)
        assert _total_turning(ss.inner_unit_points) < _total_turning(
            ss.boundary_unit_points
        )

    def test_arc_lengths_increase_along_the_ring(self) -> None:
        ss = self.seeds()
        arcs = [s.arc_length for s in ss.seeds]
        assert arcs == sorted(arcs)
        assert arcs[0] == pytest.approx(0.0, abs=1e-12)

    def test_seeds_are_strictly_inside_the_geodesic_boundary(self) -> None:
        """The Step 2 guarantee, checked with the exact predicate.

        The boundary as drawn is a ring of GREAT-circle arcs, not the resampled
        chord polyline, and a geodesic bulges toward the enclosed extremum.
        ``inside_ring`` tests the arcs, so this is the statement that no seed's
        gradient path can leave the basin.
        """
        for offset in (0.5, 1.0, 2.0, 5.0):
            ss = self.seeds(offset_spacings=offset)
            inside = inside_ring(
                small_circle(1.0, n=6), (0.0, 0.0, 1.0), ss.inner_unit_points
            )
            assert inside.all(), f"offset {offset}: seeds outside the separatrix"

    def test_zero_offset_leaves_seeds_on_the_separatrix(self) -> None:
        """The degenerate case the offset exists to avoid: seeds ON the ring.

        Smoothing is off so this is about the offset alone. Half the seeds sit
        on the chords between vertices, which the geodesic arcs put OUTSIDE the
        separatrix, and the module says so in ``warnings``.
        """
        ss = self.seeds(offset_spacings=0.0, smooth_iterations=0)
        for seed, parent in zip(ss.seeds, ss.boundary_unit_points):
            np.testing.assert_allclose(seed.unit_position, parent, atol=1e-12)
        inside = inside_ring(
            small_circle(1.0, n=6), (0.0, 0.0, 1.0), ss.inner_unit_points
        )
        assert not inside.all()
        assert len(ss.warnings) == 1
        assert "outside the boundary" in ss.warnings[0]

    def test_a_real_offset_produces_no_warning(self) -> None:
        assert self.seeds(offset_spacings=1.0).warnings == ()

    def test_offset_clears_the_arcs_bulge(self) -> None:
        """Every seed is at least one offset inside the shallowest boundary point.

        The boundary's own vertices are the shallowest points of the separatrix;
        with the offset on, even the least-deep seed is a full offset angle
        past them.
        """
        bare = self.seeds(offset_spacings=0.0, smooth_iterations=0)
        off = self.seeds(offset_spacings=1.0, smooth_iterations=0)
        boundary_shallow = min(_penetration_points(bare.boundary_unit_points))
        assert min(_penetration(off)) == pytest.approx(
            boundary_shallow + off.offset_distance / RADIUS, abs=1e-9
        )

    def test_rejects_a_ring_shorter_than_the_offset(self) -> None:
        with pytest.raises(ValueError, match="not greater than the inward offset"):
            self.seeds(offset_spacings=400.0)

    def test_rejects_non_positive_spacing(self) -> None:
        with pytest.raises(ValueError, match="spacing must be positive"):
            generate_seeds(small_circle(1.0, n=6), (0.0, 0.0, 1.0), CENTER, RADIUS, 0.0)

    def test_rejects_non_positive_radius(self) -> None:
        with pytest.raises(ValueError, match="radius must be positive"):
            generate_seeds(
                small_circle(1.0, n=6), (0.0, 0.0, 1.0), CENTER, 0.0, SPACING
            )

    def test_rejects_zero_seeds_per_segment(self) -> None:
        with pytest.raises(ValueError, match="n_seeds_per_segment"):
            self.seeds(n_seeds_per_segment=0)

    def test_rejects_a_negative_offset(self) -> None:
        with pytest.raises(ValueError, match="offset_spacings must not be negative"):
            self.seeds(offset_spacings=-1.0)

    def test_rejects_a_non_unit_target(self) -> None:
        with pytest.raises(ValueError, match="target_unit must be a unit radial"):
            generate_seeds(
                small_circle(1.0, n=6), (0.0, 0.0, 5.0), CENTER, RADIUS, SPACING
            )


def _at_colatitude(
    colatitude: float, azimuth: float = 0.0
) -> tuple[float, float, float]:
    """A unit radial at a colatitude and azimuth about +z."""
    return (
        math.sin(colatitude) * math.cos(azimuth),
        math.sin(colatitude) * math.sin(azimuth),
        math.cos(colatitude),
    )


def _notched_cap(
    colatitude: float, n: int, notch: float
) -> list[tuple[float, float, float]]:
    """A constant-colatitude ring with one inward notch, so it is non-convex.

    Args:
        colatitude: Ring colatitude about +z, radians.
        n: Number of vertices.
        notch: How far inward (radians) vertex 0 is pulled.

    Returns:
        ``n`` unit radials, endpoints not repeated.
    """
    pts = []
    for i in range(n):
        az = 2.0 * math.pi * i / n
        col = colatitude - notch if i == 0 else colatitude
        pts.append(_at_colatitude(col, az))
    return pts


def _zigzag_ring(n: int, amplitude: float) -> list[tuple[float, float, float]]:
    """A ring whose vertices alternate in colatitude, like a real basin boundary.

    The vertices of an exported ring are minima and saddles at DIFFERENT
    distances from the enclosed extremum, so the boundary zig-zags in
    colatitude as it goes round. That is what makes the geodesic convex hull
    test collapse: consecutive edges' half-planes point in alternating
    directions and their intersection shrinks to nothing.

    Args:
        n: Number of vertices (even).
        amplitude: Half the colatitude swing, radians.

    Returns:
        ``n`` unit radials about +z, endpoints not repeated.
    """
    return [
        _at_colatitude(
            1.0 + (amplitude if i % 2 else -amplitude), 2.0 * math.pi * i / n
        )
        for i in range(n)
    ]


def _convex_hull_inside(
    ring: Sequence[tuple[float, float, float]],
    target: tuple[float, float, float],
    samples: Sequence[tuple[float, float, float]],
) -> NDArray[np.bool_]:
    """The edge-side (geodesic convex hull) predicate that ``inside_ring`` replaced.

    Kept in the test file so the tests can show the two predicates disagreeing.
    A point is "inside" when it is on the same side of every edge's great circle
    as the target -- the intersection of ``n`` half-planes, which is a convex
    polygon no matter how concave the ring is.
    """
    pts = np.asarray(ring, dtype=np.float64)
    S = np.asarray(samples, dtype=np.float64)
    inside = np.ones(len(S), dtype=bool)
    tgt = np.asarray(target, dtype=np.float64)
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        normal = np.cross(a, b)
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-12:
            continue
        normal /= norm
        side = S @ normal
        inside &= np.sign(side) == np.sign(float(np.dot(tgt, normal)))
    return inside


class TestInsideRing:
    def test_center_of_the_cap_is_inside(self) -> None:
        ring = small_circle(1.0, n=8)
        assert inside_ring(ring, (0.0, 0.0, 1.0), [(0.0, 0.0, 1.0)])[0]

    def test_the_pole_on_the_far_side_is_outside(self) -> None:
        ring = small_circle(1.0, n=8)
        assert not inside_ring(ring, (0.0, 0.0, 1.0), [(0.0, 0.0, -1.0)])[0]

    def test_a_point_on_the_ring_is_not_strictly_inside(self) -> None:
        ring = small_circle(1.0, n=8)
        assert not inside_ring(ring, (0.0, 0.0, 1.0), [ring[0]])[0]

    def test_midpoint_of_an_arc_is_outside_the_geodesic_boundary(self) -> None:
        """The chord dip, made explicit.

        The midpoint of the chord between two vertices lies inside the small
        circle's colatitude, but the separatrix is the GEODESIC through those
        vertices, which bulges past the chord. So the chord midpoint is outside
        the boundary as drawn -- the reason an offset must clear the dip.
        """
        ring = small_circle(1.0, n=6)
        a, b = np.asarray(ring[0]), np.asarray(ring[1])
        mid = (a + b) / 2.0
        mid = mid / float(np.linalg.norm(mid))
        assert math.acos(mid[2]) < 1.0  # inside the colatitude of the vertices
        assert not inside_ring(ring, (0.0, 0.0, 1.0), [tuple(mid)])[0]

    def test_all_ring_vertices_are_outside_by_definition(self) -> None:
        ring = small_circle(1.0, n=8)
        assert not inside_ring(ring, (0.0, 0.0, 1.0), ring).any()

    def test_a_non_convex_ring_encloses_its_own_extremum(self) -> None:
        """The reason the predicate is a winding number, not an edge-side test.

        A half-plane (edge-side) test is the intersection of the edges'
        half-planes, so it computes the geodesic CONVEX HULL. Where a ring is
        concave the hull is SMALLER than the ring in the notch: the hull cuts
        across the mouth of the concavity and drops everything in the dip. A
        basin boundary is concave exactly there -- it dips toward the enclosed
        extremum between saddles -- so seeds offset inward from that dip are
        legal and the hull test rejects them. That is the warning the preview
        tool printed for the eight-segment Pd rings.
        """
        ring = _notched_cap(colatitude=1.0, n=6, notch=0.7)
        target = (0.0, 0.0, 1.0)
        antipode = (0.0, 0.0, -1.0)
        # The extremum itself, and a point well inside the cap: inside for both.
        for p in (target, _at_colatitude(0.2, azimuth=math.pi)):
            assert inside_ring(ring, target, [p])[0]
            assert _convex_hull_inside(ring, target, [p])[0]
        # The antipode: outside for both.
        assert not inside_ring(ring, target, [antipode])[0]
        assert not _convex_hull_inside(ring, target, [antipode])[0]
        # The vertex of the notch is ON the ring, so it is not strictly inside
        # it; the hull test agrees here, so this is not the disagreement.
        assert not inside_ring(ring, target, [ring[0]])[0]
        assert not _convex_hull_inside(ring, target, [ring[0]])[0]
        # THE DISAGREEMENT. A point in the dip, shallower than the notched
        # vertex (.3) at the notch's own azimuth: the hull, which cuts straight
        # across the mouth of the notch, calls it outside. The ring's geodesic
        # bulges past it, so it is inside -- and it is where an inward offset
        # from that arc puts a seed.
        dip = _at_colatitude(0.336, azimuth=math.pi / 12.0)
        assert not _convex_hull_inside(ring, target, [dip])[0]
        assert inside_ring(ring, target, [dip])[0]

    def test_a_zigzag_ring_keeps_the_seed_region_inside(self) -> None:
        """A second failure mode of the edge-side test, reproduced analytically.

        A boundary's vertices are minima and saddles at different colatitudes,
        so it zig-zags as it goes round. The edge-side test intersects one
        half-plane per edge and alternating edges pull in alternating
        directions, so near the ring -- the thin tube the inward offset puts
        seeds in -- the intersection goes EMPTY: for a 16-vertex ring swinging
        0.2 rad the hull test calls every point in that tube outside. The
        winding number is unaffected.
        """
        ring = _zigzag_ring(n=16, amplitude=0.2)
        target = (0.0, 0.0, 1.0)
        # The tube just inside the ring, at the fractions an offset produces.
        tube: list[tuple[float, float, float]] = []
        for fraction in (0.02, 0.05, 0.10, 0.20):
            v = np.asarray(ring) * (1.0 - fraction) + np.asarray(target) * fraction
            tube.extend(
                (float(x), float(y), float(z))
                for x, y, z in v / np.linalg.norm(v, axis=1, keepdims=True)
            )
        assert _convex_hull_inside(ring, target, tube).sum() == 0
        assert inside_ring(ring, target, tube).all()
        # And it still says no to a point outside the ring.
        assert not inside_ring(ring, target, [(0.0, 0.0, -1.0)])[0]

    def test_rejects_a_target_sitting_on_the_ring(self) -> None:
        """The interior is DEFINED by the target, so it cannot be on the edge."""
        ring = small_circle(1.0, n=8)
        with pytest.raises(ValueError, match="target lies on the ring"):
            inside_ring(ring, ring[3], [(0.0, 0.0, 1.0)])

    def test_empty_sample_set(self) -> None:
        assert inside_ring(small_circle(1.0, n=6), (0.0, 0.0, 1.0), []).shape == (0,)

    def test_rejects_a_non_unit_target(self) -> None:
        with pytest.raises(ValueError, match="target_unit must be a unit radial"):
            inside_ring(small_circle(1.0, n=6), (0.0, 0.0, 2.0), [(0.0, 0.0, 1.0)])

    def test_rejects_bad_sample_shape(self) -> None:
        with pytest.raises(ValueError, match=r"expected \(M, 3\)"):
            inside_ring(small_circle(1.0, n=6), (0.0, 0.0, 1.0), [[1.0, 0.0]])


# ------------------------------------------------------------------- overlay


@dataclass(frozen=True)
class FakeRing:
    enclosed_id: str
    enclosed_polarity: str
    unit_points: tuple[tuple[float, float, float], ...]
    node_ids: tuple[str, ...]


@dataclass(frozen=True)
class FakeCP:
    cp_id: str
    unit_position: tuple[float, float, float]


@dataclass(frozen=True)
class FakeOverlay:
    rings: tuple[FakeRing, ...]
    cps: tuple[FakeCP, ...]
    source_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    source_radius: float = 0.5


def fake_overlay() -> FakeOverlay:
    ring = tuple(small_circle(1.0, n=8))
    return FakeOverlay(
        rings=(
            FakeRing("E-MAX_MC1", "maximum", ring, tuple(f"V{i}" for i in range(8))),
        ),
        cps=(FakeCP("E-MAX_MC1", (0.0, 0.0, 1.0)),),
    )


class TestSeedsFromOverlay:
    def test_uses_the_rings_enclosed_cp_and_node_count(self) -> None:
        ss = seeds_from_overlay(fake_overlay(), spacing=SPACING)
        assert ss.enclosed_id == "E-MAX_MC1"
        assert ss.enclosed_polarity == "maximum"
        assert ss.n_segments == 8
        assert ss.n_seeds == 8 * DEFAULT_N_SEEDS_PER_SEGMENT
        assert ss.radius == pytest.approx(0.5)

    def test_target_unit_is_the_enclosed_cp(self) -> None:
        assert seeds_from_overlay(fake_overlay(), spacing=SPACING).target_unit == (
            0.0,
            0.0,
            1.0,
        )

    def test_target_center_and_radius_can_be_overridden(self) -> None:
        ss = seeds_from_overlay(
            fake_overlay(), spacing=SPACING, center=(1.0, 1.0, 1.0), radius=0.9
        )
        assert ss.center == (1.0, 1.0, 1.0)
        assert ss.radius == pytest.approx(0.9)
        for s in ss.seeds:
            v = np.asarray(s.position) - np.ones(3)
            assert float(np.linalg.norm(v)) == pytest.approx(0.9, abs=1e-9)

    def test_rejects_a_ring_whose_cp_is_missing(self) -> None:
        overlay = FakeOverlay(
            rings=fake_overlay().rings, cps=(FakeCP("E-MAX_OTHER", (0.0, 0.0, 1.0)),)
        )
        with pytest.raises(ValueError, match="No overlay CP with id 'E-MAX_MC1'"):
            seeds_from_overlay(overlay, spacing=SPACING)

    def test_rejects_an_empty_overlay(self) -> None:
        with pytest.raises(ValueError, match="no rings"):
            seeds_from_overlay(FakeOverlay(rings=(), cps=()), spacing=SPACING)

    def test_rejects_an_out_of_range_ring_index(self) -> None:
        with pytest.raises(IndexError, match="outside overlay rings"):
            seeds_from_overlay(fake_overlay(), 3, spacing=SPACING)

    def test_enclosed_target_unit_returns_the_match(self) -> None:
        cps = (FakeCP("A", (1.0, 0.0, 0.0)), FakeCP("B", (0.0, 1.0, 0.0)))
        assert enclosed_target_unit(cps, "B") == (0.0, 1.0, 0.0)


# ------------------------------------------------------------------ document


class TestSeedDocument:
    def test_round_trip_is_lossless(self) -> None:
        ss = generate_seeds(
            small_circle(1.0, n=6),
            (0.0, 0.0, 1.0),
            (0.5, 0.5, 0.5),
            RADIUS,
            SPACING,
            enclosed_id="E-MAX_MC1",
            n_segments=6,
        )
        back = seed_set_from_dict(seed_set_to_dict(ss))
        assert back.enclosed_id == ss.enclosed_id
        assert back.center == ss.center
        assert back.radius == pytest.approx(ss.radius)
        assert back.spacing == pytest.approx(ss.spacing)
        assert back.offset_distance == pytest.approx(ss.offset_distance)
        assert back.n_seeds == ss.n_seeds
        np.testing.assert_allclose(back.seeds[0].position, ss.seeds[0].position)
        np.testing.assert_allclose(
            np.asarray(back.inner_unit_points), np.asarray(ss.inner_unit_points)
        )

    def test_document_is_json_safe(self) -> None:
        import json

        ss = seeds_from_overlay(fake_overlay(), spacing=SPACING)
        text = json.dumps(seed_set_to_dict(ss))
        assert json.loads(text)["seed_schema_version"] == SEED_SCHEMA_VERSION

    def test_rejects_an_unknown_schema_version(self) -> None:
        doc = seed_set_to_dict(seeds_from_overlay(fake_overlay(), spacing=SPACING))
        doc["seed_schema_version"] = SEED_SCHEMA_VERSION + 1
        with pytest.raises(ValueError, match="Unsupported seed_schema_version"):
            seed_set_from_dict(doc)

    def test_rejects_a_non_object_document(self) -> None:
        with pytest.raises(TypeError, match="must be an object"):
            seed_set_from_dict([1, 2, 3])

    def test_seed_point_to_dict_carries_its_labels(self) -> None:
        s = SeedPoint(
            unit_position=(0.0, 0.0, 1.0),
            position=(0.0, 0.0, 0.5),
            segment_index=2,
            index_in_segment=1,
            arc_length=0.25,
            offset_distance=0.02,
        )
        assert s.to_dict()["segment_index"] == 2
        assert s.to_dict()["arc_length"] == pytest.approx(0.25)


class TestSmoothRingCapped:
    """The operator's cap: smooth freely, travel at most the cap."""

    def test_zero_iterations_returns_the_ring_unchanged(self) -> None:
        ring = small_circle(math.radians(40))
        out = smooth_ring_capped(
            ring, max_displacement=0.05, radius=RADIUS, iterations=0
        )
        assert np.allclose(np.asarray(out), np.asarray(ring), atol=1e-12)

    def test_travel_never_exceeds_the_cap(self) -> None:
        ring = np.asarray(small_circle(math.radians(40), n=8))
        cap = 0.02
        out = np.asarray(
            smooth_ring_capped(ring, max_displacement=cap, radius=RADIUS, iterations=30)
        )
        travel = (
            np.arccos(np.clip(np.einsum("ij,ij->i", out, ring), -1.0, 1.0)) * RADIUS
        )
        assert float(travel.max()) <= cap + 1e-12

    def test_points_the_smoothing_leaves_alone_stay_put(self) -> None:
        """A perfect small circle: the cap keeps travel under the cap."""
        ring = small_circle(math.radians(40), n=24)
        cap = 0.05
        out = np.asarray(
            smooth_ring_capped(ring, max_displacement=cap, radius=RADIUS, iterations=3)
        )
        pts = np.asarray(ring)
        travel = np.arccos(np.clip(np.einsum("ij,ij->i", out, pts), -1.0, 1.0)) * RADIUS
        assert float(travel.max()) <= cap + 1e-12

    def test_wiggles_are_reduced(self) -> None:
        """A wiggly ring comes out smoother: the colatitude scatter shrinks."""
        ring = np.asarray(wiggly_circle())
        out = np.asarray(
            smooth_ring_capped(
                ring, max_displacement=0.05, radius=RADIUS, iterations=10
            )
        )
        scatter_in = float(np.std(np.arccos(np.clip(ring[:, 2], -1.0, 1.0))))
        scatter_out = float(np.std(np.arccos(np.clip(out[:, 2], -1.0, 1.0))))
        assert scatter_out < scatter_in

    def test_output_stays_on_the_sphere(self) -> None:
        ring = wiggly_circle()
        out = np.asarray(
            smooth_ring_capped(
                ring, max_displacement=0.05, radius=RADIUS, iterations=10
            )
        )
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-12)

    @pytest.mark.parametrize(
        ("cap", "radius"),
        [(0.0, RADIUS), (-1.0, RADIUS), (0.05, 0.0), (0.05, -2.0)],
    )
    def test_bad_cap_or_radius_rejected(self, cap: float, radius: float) -> None:
        ring = small_circle(math.radians(40))
        with pytest.raises(ValueError):
            smooth_ring_capped(ring, max_displacement=cap, radius=radius)


class TestGenerateSeedsByAngle:
    """Angular spacing: the count follows the ring, not the segmentation."""

    def test_seed_count_follows_the_ring_angle(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        total_deg = math.degrees(float(unit_arc_lengths(ring).sum()))
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=15.0
        )
        assert ss.n_seeds == max(round(total_deg / 15.0), 3)

    def test_halving_the_spacing_doubles_the_seeds(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        coarse = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=20.0
        )
        fine = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=10.0
        )
        assert fine.n_seeds == pytest.approx(coarse.n_seeds * 2, abs=1)

    def test_seeds_are_uniformly_spaced_in_angle(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=10.0
        )
        inner = np.asarray(ss.inner_unit_points)
        nxt = np.roll(inner, -1, axis=0)
        gaps = np.arccos(np.clip(np.einsum("ij,ij->i", inner, nxt), -1.0, 1.0))
        assert float(gaps.max() / gaps.min()) < 1.05

    def test_every_seed_is_strictly_inside(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=12.0
        )
        inner = np.asarray(ss.inner_unit_points)
        assert bool(inside_ring(ring, POLE, inner).all())
        assert ss.warnings == ()

    def test_minimum_polarity_seeds_the_cap_it_encloses(self) -> None:
        """The interior is the SMALL cap about -z when the target is -z."""
        ring = small_circle(math.radians(140), n=12)
        south = (0.0, 0.0, -1.0)
        ss = generate_seeds_by_angle(
            ring,
            south,
            CENTER,
            RADIUS,
            SPACING,
            spacing_deg=12.0,
            enclosed_polarity="minimum",
        )
        inner = np.asarray(ss.inner_unit_points)
        assert bool(inside_ring(ring, south, inner).all())
        # The seeds sit in the south polar cap: z < cos(140 deg) for all.
        assert bool(np.all(inner[:, 2] < math.cos(math.radians(140))))

    def test_smoothing_travel_is_capped(self) -> None:
        ring = wiggly_circle()
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=8.0
        )
        offset = np.asarray(
            offset_ring_inward(
                resample_ring(ring, ss.n_seeds), POLE, ss.offset_distance, RADIUS
            )
        )
        inner = np.asarray(ss.inner_unit_points)
        travel = (
            np.arccos(np.clip(np.einsum("ij,ij->i", inner, offset), -1.0, 1.0)) * RADIUS
        )
        assert float(travel.max()) <= 0.5 * SPACING + 1e-12

    def test_offset_is_one_mesh_spacing(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=15.0
        )
        assert ss.offset_distance == pytest.approx(SPACING)
        assert all(s.offset_distance == pytest.approx(SPACING) for s in ss.seeds)

    def test_seeds_land_on_the_sphere(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=15.0
        )
        pos = ss.positions()
        norms = np.linalg.norm(pos - np.asarray(CENTER), axis=1)
        assert np.allclose(norms, RADIUS, atol=1e-9)

    def test_segment_fields_collapse_to_one_segment(self) -> None:
        """Angular spacing has no segments; the schema fields stay honest."""
        ring = small_circle(math.radians(40), n=12)
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=15.0
        )
        assert ss.n_segments == 1
        assert ss.n_seeds_per_segment == ss.n_seeds
        assert {s.segment_index for s in ss.seeds} == {0}
        assert [s.index_in_segment for s in ss.seeds] == list(range(ss.n_seeds))

    def test_arc_lengths_increase_along_the_ring(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        ss = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=15.0
        )
        arcs = [s.arc_length for s in ss.seeds]
        assert arcs == sorted(arcs)

    def test_deterministic(self) -> None:
        ring = wiggly_circle()
        a = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=9.0
        )
        b = generate_seeds_by_angle(
            ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=9.0
        )
        assert a.inner_unit_points == b.inner_unit_points

    def test_document_round_trip(self) -> None:
        ring = small_circle(math.radians(40), n=12)
        ss = generate_seeds_by_angle(
            ring,
            POLE,
            CENTER,
            RADIUS,
            SPACING,
            spacing_deg=15.0,
            enclosed_id="E-MAX_MC5",
        )
        back = seed_set_from_dict(seed_set_to_dict(ss))
        assert back.enclosed_id == "E-MAX_MC5"
        assert back.inner_unit_points == ss.inner_unit_points
        assert back.n_seeds == ss.n_seeds

    @pytest.mark.parametrize("spacing_deg", [0.0, -5.0, 121.0, 360.0])
    def test_bad_spacing_deg_rejected(self, spacing_deg: float) -> None:
        ring = small_circle(math.radians(40))
        with pytest.raises(ValueError):
            generate_seeds_by_angle(
                ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=spacing_deg
            )

    def test_tiny_ring_rejects_the_offset(self) -> None:
        """A ring shorter than the offset would carry seeds past the far side."""
        ring = small_circle(math.radians(0.05), n=6)
        with pytest.raises(ValueError, match="far side"):
            generate_seeds_by_angle(
                ring, POLE, CENTER, RADIUS, SPACING, spacing_deg=15.0
            )


# ------------------------------------------------------------------- pinching


def pinch_ring(n_main: int = 90, n_wall: int = 12) -> list[tuple[float, float, float]]:
    """A cap ring with a narrow inlet: the classic pinch.

    The boundary is the cap of colatitude 1.0 rad about +z with a slot cut
    into it: the ring runs the main circle from azimuth 15 deg to 345 deg,
    dives in along azimuth 345 deg to colatitude 0.55, crosses a tiny bottom,
    and comes back out along azimuth 349 deg. The slot's two walls are 4 deg
    of azimuth apart, so the corridor is 4 deg * sin(colatitude) wide: under
    two mesh spacings (0.08 rad at the module test's RADIUS/SPACING) for the
    WHOLE slot, while the walls are far apart ALONG the curve -- which is what
    makes it a pinch and not a corner.

    Args:
        n_main: Samples along the main circle.
        n_wall: Samples along each inlet wall.

    Returns:
        Unit radials in traversal order, endpoints not repeated.
    """

    def pt(az_deg: float, col: float) -> tuple[float, float, float]:
        az, c = math.radians(az_deg), col
        return (math.sin(c) * math.cos(az), math.sin(c) * math.sin(az), math.cos(c))

    # One traversal of the main circle, azimuth 349 -> 705 (= 345 + 360),
    # then the slot: down wall 345, bottom, up wall 349. The ring closes from
    # the top of wall 349 back to the main circle's start at the same azimuth.
    ring: list[tuple[float, float, float]] = [
        pt(349.0 + 356.0 * i / n_main, 1.0) for i in range(n_main)
    ]
    # The walls are SLANTED (azimuth drifts as colatitude drops): a wall on a
    # meridian would put the pole -- the enclosed target -- on the wall's
    # great circle, where "inward" is undefined.
    ring += [
        pt(
            345.0 - 6.0 * (i + 1) / (n_wall + 1),
            1.0 + (0.55 - 1.0) * (i + 1) / (n_wall + 1),
        )
        for i in range(n_wall)
    ]
    ring.append(pt(341.0, 0.55))
    ring += [
        pt(
            349.0 - 6.0 * (i + 1) / (n_wall + 1),
            0.55 + (1.0 - 0.55) * (i + 1) / (n_wall + 1),
        )
        for i in range(n_wall)
    ]
    return ring


class TestBoundaryPinchGaps:
    def test_a_plain_circle_has_a_wide_gap_everywhere(self) -> None:
        """The windowed gap on a plain circle is the window's chord, not the
        local sampling: the nearest edge OUTSIDE the window, at ~window *
        sin(colatitude). With the pinch threshold (2 spacings = 0.08 rad) far
        below it, an open circle never trips the rule."""
        ring = small_circle(math.radians(40), n=48)
        gaps = boundary_pinch_gaps(ring, window=0.32)
        assert np.isfinite(gaps).all()
        assert gaps.min() > 0.15

    def test_the_inlet_walls_have_a_narrow_gap(self) -> None:
        """The slot is 4 deg of azimuth wide, so the corridor is
        4 deg * sin(colatitude): below the 2-spacing threshold (0.08 rad)
        along the walls. The TIP reads wide because the window excludes the
        walls' own near-tip edges -- the pinch the rule must catch is the
        parallel stretch of walls, and it does."""
        ring = pinch_ring()
        gaps = boundary_pinch_gaps(ring, window=0.32)
        wall_mid = 90 + 6  # mid of wall 1, colatitude ~0.76
        assert gaps[wall_mid] < 0.08
        # The main circle beside the slot mouth is pinched too: the mouth is
        # 4 deg wide, so a point a few degrees from it sees the far wall.
        assert gaps[len(ring) - 1] < 0.08
        # And the open main circle, far from the mouth, is wide.
        assert gaps[45] > 0.2

    def test_a_tiny_ring_has_no_far_edge(self) -> None:
        gaps = boundary_pinch_gaps(small_circle(1.0, n=3))
        assert not np.isfinite(gaps).any()

    def test_no_window_measures_the_local_sampling(self) -> None:
        """With the default (infinite-window) convention only the incident
        edges are excluded, so a fine ring's gap is its own sampling."""
        ring = small_circle(math.radians(40), n=200)
        gaps = boundary_pinch_gaps(ring)
        seg = 2.0 * math.pi * math.sin(math.radians(40)) / 200.0
        assert gaps.min() == pytest.approx(seg, rel=0.2)


class TestPinchSeedDrop:
    def _seeds(self, **kw: object) -> SeedSet:
        return generate_seeds_by_angle(
            pinch_ring(),
            POLE,
            CENTER,
            RADIUS,
            SPACING,
            spacing_deg=6.0,
            enclosed_id="E-MAX_PINCH",
            **kw,  # type: ignore[arg-type]
        )

    def test_the_inlet_seeds_are_dropped(self) -> None:
        ss = self._seeds()
        assert ss.n_seeds_dropped > 0
        assert any("pinch" in w for w in ss.warnings)
        # No kept seed sits in the inlet: every seed is at colatitude > 0.4.
        for s in ss.seeds:
            assert math.acos(s.unit_position[2]) > 0.4

    def test_disabling_the_rule_restores_every_seed(self) -> None:
        ss = self._seeds(pinch_spacings=0.0)
        assert ss.n_seeds_dropped == 0
        assert ss.inner_arcs_closed
        assert len(ss.inner_arcs) == 1
        assert len(ss.inner_arcs[0]) == ss.n_seeds

    def test_a_plain_circle_drops_nothing(self) -> None:
        ss = generate_seeds_by_angle(
            small_circle(math.radians(40), n=48),
            POLE,
            CENTER,
            RADIUS,
            SPACING,
            spacing_deg=6.0,
        )
        assert ss.n_seeds_dropped == 0
        assert ss.inner_arcs_closed
        assert not any("pinch" in w for w in ss.warnings)

    def test_the_inner_curve_opens_at_the_pinch(self) -> None:
        ss = self._seeds()
        assert not ss.inner_arcs_closed
        # The slot walls AND the main circle beside the slot mouth are inside
        # the threshold, so the ring opens into runs; the seeds of every run
        # are contiguous seed slots of the ring.
        assert len(ss.inner_arcs) >= 2
        assert sum(len(a) for a in ss.inner_arcs) == ss.n_seeds
        for arc in ss.inner_arcs:
            assert len(arc) >= 2

    def test_arc_positions_land_on_the_sphere(self) -> None:
        ss = self._seeds()
        for arc in ss.inner_arc_positions():
            r = np.linalg.norm(arc - np.asarray(CENTER), axis=1)
            assert np.allclose(r, RADIUS)

    def test_document_round_trip_carries_the_pinch(self) -> None:
        ss = self._seeds()
        back = seed_set_from_dict(seed_set_to_dict(ss))
        assert back.n_seeds_dropped == ss.n_seeds_dropped
        assert back.inner_arcs_closed == ss.inner_arcs_closed
        assert len(back.inner_arcs) == len(ss.inner_arcs)
        for a, b in zip(back.inner_arcs, ss.inner_arcs):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b))

    def test_a_v1_document_still_reads(self) -> None:
        doc = seed_set_to_dict(self._seeds())
        for key in ("n_seeds_dropped", "inner_arcs"):
            doc.pop(key)
        doc["seed_schema_version"] = 1
        back = seed_set_from_dict(doc)
        assert back.n_seeds_dropped == 0
        assert back.inner_arcs_closed
        assert back.inner_arcs == ()

    def test_generate_seeds_drops_the_inlet_too(self) -> None:
        """The per-segment generator obeys the same rule."""
        ss = generate_seeds(
            pinch_ring(),
            POLE,
            CENTER,
            RADIUS,
            SPACING,
            n_segments=12,
            n_seeds_per_segment=5,
        )
        assert ss.n_seeds_dropped > 0
        assert ss.n_seeds + ss.n_seeds_dropped == 60
        for s in ss.seeds:
            assert math.acos(s.unit_position[2]) > 0.4
