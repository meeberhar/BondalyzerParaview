"""Tests for :mod:`gba_topology2.src.gradient_paths`.

The physics is the point, and it is testable without a dataset.

* An isotropic Gaussian has the radial line as its analytic gradient path, so
  a path must terminate at the centre.
* A two-maxima density has a separatrix through its saddle. A seed ON the
  separatrix must terminate at the SADDLE -- the degeneracy that makes
  on-boundary seeds useless. A seed offset inward from it must terminate at the
  MAXIMUM. Those two tests together are the justification for the whole inward
  offset in :mod:`gba_topology2.src.wedge_seeds`.

Plus the machinery: trilinear interpolation exactness, the terminus reasons,
the budget's field-relative scaling, and the document round trip.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from gba_topology2.src.gradient_paths import (
    DEFAULT_STEP_FRACTION,
    PATH_SCHEMA_VERSION,
    TERMINUS_CRITICAL_POINT,
    TERMINUS_DEGENERATE,
    TERMINUS_MAX_LENGTH,
    TERMINUS_MAX_STEPS,
    TERMINUS_OUT_OF_BOUNDS,
    TERMINUS_REASONS,
    GradientPath,
    PathSet,
    RegularGridField,
    RotatedGridField,
    TraceBudget,
    nearest_critical_point,
    path_set_from_dict,
    path_set_to_dict,
    resolve_zone0_field,
    trace_gradient_path,
    trace_gradient_paths,
)

Point = tuple[float, float, float]


# ----------------------------------------------------------- analytic fields


class Gaussian:
    """``exp(-r^2 / 2 sigma^2)``: its gradient path is the radial line."""

    def __init__(self, center: Point = (0.0, 0.0, 0.0), sigma: float = 1.0) -> None:
        self.center = np.asarray(center, dtype=np.float64)
        self.sigma = sigma

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        p = np.asarray(point, dtype=np.float64) - self.center
        v = math.exp(-float(p @ p) / (2.0 * self.sigma**2))
        return v, -p / self.sigma**2 * v


class TwoBasins:
    """``-((x^2-1)^2 + y^2)``: maxima at (+-1, 0), a saddle at the origin.

    The separatrix is the plane ``x = 0``. The field is invariant in ``z``, so
    the 3D integrator sees a 2D flow and the test stays checkable by hand.
    """

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        x, y = float(point[0]), float(point[1])
        v = -((x * x - 1.0) ** 2 + y * y)
        return v, np.array([-4.0 * x * (x * x - 1.0), -2.0 * y, 0.0])


class ConstantField:
    """A field with no gradient anywhere: nothing can move."""

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        return 1.0, np.zeros(3)


class NaNField:
    """A field that is unusable from the start."""

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        return math.nan, np.full(3, math.nan)


def analytic_budget(step: float = 0.02, max_length: float = 20.0) -> TraceBudget:
    """A budget for the analytic fields, whose gradient scale is O(1)."""
    return TraceBudget(step=step, max_length=max_length, gradient_scale=1.0)


# ------------------------------------------------------- the Gaussian physics


class TestGaussianPaths:
    def test_path_terminates_at_the_centre(self) -> None:
        field = Gaussian(center=(0.0, 0.0, 0.0), sigma=1.0)
        path = trace_gradient_path(field, (0.7, -0.4, 0.3), analytic_budget())
        assert path.reason == TERMINUS_CRITICAL_POINT
        assert np.linalg.norm(np.asarray(path.terminus)) < 1e-2

    def test_path_is_monotone_inward(self) -> None:
        field = Gaussian()
        path = trace_gradient_path(field, (0.9, 0.1, -0.2), analytic_budget())
        radii = [float(np.linalg.norm(p)) for p in path.points]
        assert all(b <= a + 1e-12 for a, b in itertools.pairwise(radii))

    def test_density_increases_along_the_path(self) -> None:
        field = Gaussian()
        path = trace_gradient_path(field, (0.5, 0.5, 0.5), analytic_budget())
        assert path.end_value > path.start_value

    def test_path_starts_at_the_seed(self) -> None:
        field = Gaussian()
        seed = (0.3, 0.4, -0.5)
        assert trace_gradient_path(field, seed, analytic_budget()).points[0] == seed

    def test_length_is_the_polyline_length(self) -> None:
        field = Gaussian()
        path = trace_gradient_path(field, (0.6, 0.0, 0.0), analytic_budget(step=0.05))
        pts = np.asarray(path.points)
        polyline = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        assert path.length == pytest.approx(polyline, rel=1e-3)

    def test_constant_field_stops_immediately(self) -> None:
        path = trace_gradient_path(ConstantField(), (0.1, 0.2, 0.3), analytic_budget())
        assert path.reason == TERMINUS_CRITICAL_POINT
        assert path.n_steps == 0
        assert path.length == 0.0

    def test_nan_field_is_degenerate(self) -> None:
        path = trace_gradient_path(NaNField(), (0.0, 0.0, 0.0), analytic_budget())
        assert path.reason == TERMINUS_DEGENERATE
        assert path.n_points == 1

    def test_max_length_budget_is_honoured(self) -> None:
        field = Gaussian(sigma=50.0)  # shallow: the centre is far away
        path = trace_gradient_path(
            field,
            (5.0, 0.0, 0.0),
            TraceBudget(step=0.1, max_length=1.0, gradient_scale=0.01),
        )
        assert path.reason == TERMINUS_MAX_LENGTH
        # The budget is crossed on the step that ends the path, never by more
        # than one full step.
        assert 1.0 <= path.length <= 1.0 + 0.1

    def test_max_steps_budget_is_honoured(self) -> None:
        field = Gaussian(sigma=50.0)
        path = trace_gradient_path(
            field,
            (5.0, 0.0, 0.0),
            TraceBudget(step=0.1, max_length=1e6, max_steps=7, gradient_scale=0.01),
        )
        assert path.reason == TERMINUS_MAX_STEPS
        assert path.n_steps == 7

    def test_descending_leaves_the_centre(self) -> None:
        field = Gaussian()
        path = trace_gradient_path(
            field,
            (0.2, 0.0, 0.0),
            TraceBudget(step=0.05, max_length=1.0, direction=-1, gradient_scale=0.2),
        )
        radii = [float(np.linalg.norm(p)) for p in path.points]
        assert radii[-1] > radii[0]


# ------------------------------------------------- the separatrix, the point


class TestSeparatrixPhysics:
    """The claim the inward offset exists to satisfy.

    The basin boundary IS the separatrix. A gradient path started on it lands
    on the saddle, not in the basin. Stepping inward fixes exactly that, and
    these two tests are the physics behind Step 2.
    """

    def test_seed_on_the_separatrix_lands_on_the_saddle(self) -> None:
        field = TwoBasins()
        path = trace_gradient_path(field, (0.0, 0.6, 0.0), analytic_budget())
        assert path.reason == TERMINUS_CRITICAL_POINT
        assert np.linalg.norm(np.asarray(path.terminus)) < 1e-3

    def test_seed_offset_inward_lands_on_the_maximum(self) -> None:
        field = TwoBasins()
        path = trace_gradient_path(field, (0.05, 0.6, 0.0), analytic_budget())
        assert path.reason == TERMINUS_CRITICAL_POINT
        terminus = np.asarray(path.terminus)
        assert np.linalg.norm(terminus - np.array([1.0, 0.0, 0.0])) < 1e-2
        assert np.linalg.norm(terminus) > 1e-1  # emphatically not the saddle

    def test_the_two_seeds_differ_only_by_the_inward_step(self) -> None:
        """One seed on the separatrix, one a step inside: different termini.

        This is the whole argument in three lines: same y, same field, same
        budget; the only difference is the offset, and it decides which critical
        point the path finds.
        """
        field = TwoBasins()
        on = trace_gradient_path(field, (0.0, 0.6, 0.0), analytic_budget())
        inside = trace_gradient_path(field, (0.05, 0.6, 0.0), analytic_budget())
        assert on.terminus != inside.terminus

    def test_the_far_basin_is_not_reached_from_inside_this_one(self) -> None:
        field = TwoBasins()
        path = trace_gradient_path(field, (0.05, 0.6, 0.0), analytic_budget())
        assert (
            np.linalg.norm(np.asarray(path.terminus) - np.array([-1.0, 0.0, 0.0])) > 1.0
        )

    def test_offset_to_the_other_side_lands_on_the_other_maximum(self) -> None:
        field = TwoBasins()
        path = trace_gradient_path(field, (-0.05, 0.6, 0.0), analytic_budget())
        assert (
            np.linalg.norm(np.asarray(path.terminus) - np.array([-1.0, 0.0, 0.0]))
            < 1e-2
        )


# --------------------------------------------------------- the grid field


def gaussian_grid(
    n: int = 41, half: float = 3.0, sigma: float = 1.0
) -> RegularGridField:
    """A uniform grid sampling an isotropic Gaussian about the origin."""
    axis = np.linspace(-half, half, n)
    dx = axis[1] - axis[0]
    # values are indexed [k, j, i] = (z, y, x), so the meshgrid must be built
    # in that axis order: 'ij' with (z, y, x) puts x on the fastest axis.
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    values = np.exp(-(x * x + y * y + z * z) / (2.0 * sigma**2))
    return RegularGridField.from_grid(
        (-half, -half, -half), (dx, dx, dx), values, name="Electron Density"
    )


class TestRegularGridField:
    def test_shape_and_dims(self) -> None:
        f = gaussian_grid(n=11, half=1.0)
        assert f.dims == (11, 11, 11)
        assert f.values.shape == (11, 11, 11)
        assert f.gradient.shape == (11, 11, 11, 3)

    def test_bounds_and_min_spacing(self) -> None:
        f = gaussian_grid(n=11, half=2.0)
        lo, hi = f.bounds
        assert lo == pytest.approx((-2.0, -2.0, -2.0))
        assert hi == pytest.approx((2.0, 2.0, 2.0))
        assert f.min_spacing == pytest.approx(4.0 / 10)

    def test_value_is_exact_at_nodes(self) -> None:
        f = gaussian_grid(n=11, half=1.0)
        for i, j, k in [(0, 0, 0), (5, 5, 5), (10, 3, 7)]:
            p = (
                f.origin[0] + i * f.spacing[0],
                f.origin[1] + j * f.spacing[1],
                f.origin[2] + k * f.spacing[2],
            )
            v, _ = f.value_and_gradient(p)
            assert v == pytest.approx(f.values[k, j, i], abs=1e-12)

    def test_trilinear_midpoint_of_a_linear_field_is_exact(self) -> None:
        axis = np.linspace(0.0, 1.0, 5)
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
        values = 2.0 * x + 3.0 * y - z
        f = RegularGridField.from_grid((0.0, 0.0, 0.0), (0.25, 0.25, 0.25), values)
        p = (0.37, 0.62, 0.11)
        v, _ = f.value_and_gradient(p)
        assert v == pytest.approx(2.0 * p[0] + 3.0 * p[1] - p[2], abs=1e-12)

    def test_gradient_of_a_linear_field_is_constant(self) -> None:
        axis = np.linspace(0.0, 1.0, 6)
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
        f = RegularGridField.from_grid(
            (0.0, 0.0, 0.0), (0.2, 0.2, 0.2), 2.0 * x + 3.0 * y - z
        )
        for p in [(0.1, 0.1, 0.1), (0.55, 0.9, 0.3), (0.0, 0.0, 0.0)]:
            _, g = f.value_and_gradient(p)
            np.testing.assert_allclose(g, [2.0, 3.0, -1.0], atol=1e-9)

    def test_outside_point_returns_nan(self) -> None:
        f = gaussian_grid(n=9, half=1.0)
        v, g = f.value_and_gradient((5.0, 0.0, 0.0))
        assert math.isnan(v)
        assert not bool(np.all(np.isfinite(g)))

    def test_contains_is_inclusive_of_faces(self) -> None:
        f = gaussian_grid(n=9, half=1.0)
        assert f.contains((0.0, 0.0, 0.0))
        assert f.contains((-1.0, 1.0, -1.0))
        assert not f.contains((1.5, 0.0, 0.0))

    def test_rejects_non_3d_values(self) -> None:
        with pytest.raises(ValueError, match=r"must be \(nz, ny, nx\)"):
            RegularGridField.from_grid(
                (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), np.zeros((4, 4))
            )

    def test_rejects_a_flat_axis(self) -> None:
        with pytest.raises(ValueError, match="at least 2 nodes"):
            RegularGridField.from_grid(
                (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), np.zeros((5, 5, 1))
            )

    def test_rejects_non_positive_spacing(self) -> None:
        with pytest.raises(ValueError, match="spacing must be 3 positive"):
            RegularGridField.from_grid(
                (0.0, 0.0, 0.0), (1.0, 0.0, 1.0), np.zeros((3, 3, 3))
            )

    def test_rejects_a_bad_origin(self) -> None:
        with pytest.raises(ValueError, match="origin must be 3 numbers"):
            RegularGridField.from_grid((0.0, 0.0), (1.0, 1.0, 1.0), np.zeros((3, 3, 3)))


class TestGridPaths:
    def test_grid_path_terminates_near_the_centre(self) -> None:
        f = gaussian_grid(n=41, half=3.0, sigma=1.0)
        budget = TraceBudget.for_field(f, gradient_floor=1e-4)
        path = trace_gradient_path(f, (1.4, -0.9, 0.6), budget)
        assert path.reason == TERMINUS_CRITICAL_POINT
        assert np.linalg.norm(np.asarray(path.terminus)) < 3.0 * f.min_spacing

    def test_a_path_with_no_critical_point_in_budget_ends_on_max_length(
        self,
    ) -> None:
        """A monotone field with no sink inside the budget: the length ends it."""

        class Tilt:
            def value_and_gradient(
                self, point: Sequence[float]
            ) -> tuple[float, NDArray[np.float64]]:
                return float(point[0]), np.array([1.0, 0.0, 0.0])

        path = trace_gradient_path(
            Tilt(),
            (0.0, 0.0, 0.0),
            TraceBudget(step=0.1, max_length=1.5, gradient_scale=1.0),
        )
        assert path.reason == TERMINUS_MAX_LENGTH
        assert path.terminus[0] == pytest.approx(1.5, abs=0.1)

    def test_out_of_bounds_reason_from_a_real_grid(self) -> None:
        f = gaussian_grid(n=9, half=1.0, sigma=1.0)
        # Descend from near the centre: the flow runs out through a face.
        budget = TraceBudget.for_field(f, gradient_floor=1e-6, direction=-1)
        path = trace_gradient_path(f, (0.05, 0.0, 0.0), budget)
        assert path.reason == TERMINUS_OUT_OF_BOUNDS
        assert f.contains(path.terminus)

    def test_trace_gradient_paths_labels_and_orders(self) -> None:
        f = gaussian_grid(n=31, half=2.0, sigma=1.0)
        seeds = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)]
        budget = TraceBudget.for_field(f, gradient_floor=1e-4)
        ps = trace_gradient_paths(
            f, seeds, budget, enclosed_id="E-MAX_MC31", field_name="Electron Density"
        )
        assert ps.n_paths == 3
        assert [p.seed_index for p in ps.paths] == [0, 1, 2]
        assert ps.enclosed_id == "E-MAX_MC31"
        assert ps.field_name == "Electron Density"

    def test_polyline_shape(self) -> None:
        f = gaussian_grid(n=21, half=2.0)
        budget = TraceBudget.for_field(f, gradient_floor=1e-3)
        ps = trace_gradient_paths(f, [(0.8, 0.0, 0.0)], budget)
        assert len(ps.polyline()) == 1
        assert ps.polyline()[0][0] == (0.8, 0.0, 0.0)


# ---------------------------------------------------------------- the budget


class TestTraceBudget:
    def test_rejects_non_positive_step(self) -> None:
        with pytest.raises(ValueError, match="step must be positive"):
            TraceBudget(step=0.0)

    def test_rejects_non_positive_length(self) -> None:
        with pytest.raises(ValueError, match="max_length must be positive"):
            TraceBudget(step=0.1, max_length=0.0)

    def test_rejects_zero_steps(self) -> None:
        with pytest.raises(ValueError, match="max_steps must be at least 1"):
            TraceBudget(step=0.1, max_length=1.0, max_steps=0)

    def test_rejects_negative_floor(self) -> None:
        with pytest.raises(ValueError, match="gradient_floor must not be negative"):
            TraceBudget(step=0.1, max_length=1.0, gradient_floor=-1.0)

    def test_rejects_a_bad_direction(self) -> None:
        with pytest.raises(ValueError, match="direction must be"):
            TraceBudget(step=0.1, max_length=1.0, direction=0)

    def test_for_field_scales_step_to_the_grid(self) -> None:
        f = gaussian_grid(n=11, half=1.0)
        b = TraceBudget.for_field(f, step_fraction=0.5)
        assert b.step == pytest.approx(0.5 * f.min_spacing)

    def test_for_field_default_length_is_the_space_diagonal(self) -> None:
        f = gaussian_grid(n=11, half=2.0)
        b = TraceBudget.for_field(f)
        assert b.max_length == pytest.approx(math.sqrt(3) * 4.0)

    def test_for_field_floor_is_relative_to_the_field(self) -> None:
        """A density and a shape index need different absolute thresholds."""
        dense = gaussian_grid(n=21, half=1.0)
        b = TraceBudget.for_field(dense, gradient_floor=1e-6)
        assert b.gradient_floor > 0.0
        assert b.gradient_floor == pytest.approx(1e-6 * _median_gradient(dense))
        assert b.gradient_scale == pytest.approx(_median_gradient(dense))

    def test_rejects_a_non_positive_gradient_scale(self) -> None:
        with pytest.raises(ValueError, match="gradient_scale must be positive"):
            TraceBudget(step=0.1, max_length=1.0, gradient_scale=0.0)

    def test_rejects_an_out_of_range_min_step_fraction(self) -> None:
        with pytest.raises(ValueError, match="min_step_fraction must be in"):
            TraceBudget(step=0.1, max_length=1.0, min_step_fraction=0.0)

    def test_for_field_constant_field_floor_is_finite(self) -> None:
        flat = RegularGridField.from_grid(
            (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), np.ones((4, 4, 4))
        )
        b = TraceBudget.for_field(flat)
        assert b.gradient_floor == pytest.approx(1e-6)

    def test_for_field_rejects_a_bad_fraction(self) -> None:
        f = gaussian_grid(n=9, half=1.0)
        with pytest.raises(ValueError, match="step_fraction must be positive"):
            TraceBudget.for_field(f, step_fraction=0.0)


def _median_gradient(f: RegularGridField) -> float:
    mags = np.linalg.norm(f.gradient, axis=-1)
    flat = mags[np.isfinite(mags) & (mags > 0.0)]
    return float(np.median(flat))


# ------------------------------------------------------ terminus attribution


@dataclass(frozen=True)
class FakeCP:
    cp_id: str
    position: tuple[float, float, float]


class TestNearestCriticalPoint:
    def test_names_the_closest_cp(self) -> None:
        cps = [
            FakeCP("N-MAX_1", (1.0, 0.0, 0.0)),
            FakeCP("S-SADDLE_7", (0.0, 0.0, 0.0)),
        ]
        found = nearest_critical_point((0.95, 0.0, 0.0), cps)
        assert found is not None
        cid, d = found
        assert cid == "N-MAX_1"
        assert d == pytest.approx(0.05)

    def test_reports_the_saddle_for_a_leaked_path(self) -> None:
        cps = [
            FakeCP("N-MAX_1", (1.0, 0.0, 0.0)),
            FakeCP("S-SADDLE_7", (0.0, 0.0, 0.0)),
        ]
        found = nearest_critical_point((0.01, 0.0, 0.0), cps)
        assert found is not None
        assert found[0] == "S-SADDLE_7"

    def test_empty_cp_list_returns_none(self) -> None:
        assert nearest_critical_point((0.0, 0.0, 0.0), []) is None

    def test_records_without_positions_are_skipped(self) -> None:
        assert nearest_critical_point((0.0, 0.0, 0.0), [object()]) is None


# ------------------------------------------------------------------ documents


class TestPathDocuments:
    def set(self) -> PathSet:
        f = gaussian_grid(n=21, half=2.0)
        budget = TraceBudget.for_field(f, gradient_floor=1e-3)
        return trace_gradient_paths(
            f,
            [(0.9, 0.1, 0.0), (0.0, 1.1, 0.2)],
            budget,
            enclosed_id="E-MAX_MC31",
            field_name="Electron Density",
        )

    def test_reason_counts_cover_every_reason(self) -> None:
        counts = self.set().reason_counts()
        assert set(counts) == set(TERMINUS_REASONS)
        assert sum(counts.values()) == 2

    def test_round_trip_is_lossless(self) -> None:
        ps = self.set()
        back = path_set_from_dict(path_set_to_dict(ps))
        assert back.n_paths == ps.n_paths
        assert back.enclosed_id == ps.enclosed_id
        assert back.field_name == ps.field_name
        assert back.budget is not None and ps.budget is not None
        assert back.budget.step == pytest.approx(ps.budget.step)
        assert back.budget.direction == ps.budget.direction
        for a, b in zip(back.paths, ps.paths):
            assert a.reason == b.reason
            assert a.seed_index == b.seed_index
            np.testing.assert_allclose(a.points, np.asarray(b.points))

    def test_document_is_json_safe(self) -> None:
        doc = json.dumps(path_set_to_dict(self.set()))
        assert json.loads(doc)["path_schema_version"] == PATH_SCHEMA_VERSION

    def test_rejects_an_unknown_schema(self) -> None:
        doc = path_set_to_dict(self.set())
        doc["path_schema_version"] = PATH_SCHEMA_VERSION + 1
        with pytest.raises(ValueError, match="Unsupported path_schema_version"):
            path_set_from_dict(doc)

    def test_rejects_a_non_object_document(self) -> None:
        with pytest.raises(TypeError, match="must be an object"):
            path_set_from_dict([1, 2])

    def test_rejects_a_path_with_no_points(self) -> None:
        with pytest.raises(ValueError, match="no points"):
            path_set_from_dict(
                {"path_schema_version": PATH_SCHEMA_VERSION, "paths": [{"points": []}]}
            )

    def test_rejects_an_unknown_reason(self) -> None:
        with pytest.raises(ValueError, match="Unknown terminus reason"):
            path_set_from_dict(
                {
                    "path_schema_version": PATH_SCHEMA_VERSION,
                    "paths": [{"points": [[0.0, 0.0, 0.0]], "reason": "exploded"}],
                }
            )

    def test_empty_set_serialises(self) -> None:
        assert path_set_from_dict(path_set_to_dict(PathSet())).n_paths == 0

    def test_path_helpers_report_their_own_facts(self) -> None:
        p = GradientPath(
            seed_index=0,
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            terminus=(1.0, 0.0, 0.0),
            reason=TERMINUS_CRITICAL_POINT,
            length=1.0,
            n_steps=2,
            start_value=0.0,
            end_value=1.0,
        )
        assert p.n_points == 2
        assert p.reached_critical_point


def rotated_gaussian_grid(
    n: int = 41, half: float = 3.0, sigma: float = 1.0, angle: float = math.pi / 4
) -> RotatedGridField:
    """An isotropic Gaussian on a lattice rotated ``angle`` about z.

    The lattice is the same uniform grid as :func:`gaussian_grid`, spun about
    the origin. Because the Gaussian is isotropic, its peak stays at the origin
    and its gradient paths stay radial, so the rotated field must reproduce the
    axis-aligned results exactly -- which is what the tests below assert.
    """
    axis = np.linspace(-half, half, n)
    dx = axis[1] - axis[0]
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    values = np.exp(-(x * x + y * y + z * z) / (2.0 * sigma**2))
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array([[c * dx, s * dx, 0.0], [-s * dx, c * dx, 0.0], [0.0, 0.0, dx]])
    # The Gaussian's peak is the centre node, so put THAT node at the world
    # origin: the rotated field must then reproduce the axis-aligned results.
    mid = n // 2
    origin = -(mid * axes[0] + mid * axes[1] + mid * axes[2])
    return RotatedGridField.from_lattice(origin, axes, values, name="rho")


class TestRotatedGridField:
    def test_node_values_match_the_axis_aligned_grid(self) -> None:
        """The lattice nodes sample the same Gaussian, just rotated."""
        rot = rotated_gaussian_grid(n=11, half=1.0)
        straight = gaussian_grid(n=11, half=1.0)
        assert rot.dims == straight.dims
        np.testing.assert_allclose(rot.values, straight.values, atol=1e-12)

    def test_value_is_exact_at_nodes(self) -> None:
        f = rotated_gaussian_grid(n=11, half=1.0)
        A = np.array(f.axes)
        for i, j, k in [(0, 0, 0), (5, 5, 5), (10, 3, 7)]:
            p = np.array(f.origin) + i * A[0] + j * A[1] + k * A[2]
            v, _ = f.value_and_gradient(tuple(p))
            assert v == pytest.approx(f.values[k, j, i], abs=1e-12)

    def test_gradient_of_a_linear_field_is_rotated_into_world_frame(self) -> None:
        """The world gradient of ``2x + 3y - z`` is the same on any lattice.

        Sampling a linear field on a rotated lattice and differentiating along
        the lattice axes must give the WORLD gradient, not the lattice-frame
        one. This is the test that catches a missing rotation.
        """
        a = math.pi / 5.0
        c, s = math.cos(a), math.sin(a)
        dx = 0.2
        A = np.array([[c * dx, s * dx, 0.0], [-s * dx, c * dx, 0.0], [0.0, 0.0, dx]])
        # Sample the linear function at the NODES' world positions, so the
        # values really do belong to this lattice.
        n = 6
        ii = np.arange(n)[None, None, :, None]
        jj = np.arange(n)[None, :, None, None]
        kk = np.arange(n)[:, None, None, None]
        nodes = ii * A[0] + jj * A[1] + kk * A[2]
        values = 2.0 * nodes[..., 0] + 3.0 * nodes[..., 1] - nodes[..., 2]
        f = RotatedGridField.from_lattice((0.0, 0.0, 0.0), A, values)
        for q in [(0.1, 0.1, 0.1), (0.55, 0.9, 0.3), (0.0, 0.0, 0.0)]:
            _, g = f.value_and_gradient(q)
            np.testing.assert_allclose(g, [2.0, 3.0, -1.0], atol=1e-9)

    def test_trilinear_midpoint_of_a_linear_field_is_exact(self) -> None:
        axis = np.linspace(0.0, 1.0, 5)
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
        values = 2.0 * x + 3.0 * y - z
        dx = axis[1] - axis[0]
        A = np.array([[dx, 0.0, 0.0], [0.0, dx, 0.0], [0.0, 0.0, dx]])
        f = RotatedGridField.from_lattice((0.0, 0.0, 0.0), A, values)
        p = (0.37, 0.62, 0.11)
        v, _ = f.value_and_gradient(p)
        assert v == pytest.approx(2.0 * p[0] + 3.0 * p[1] - p[2], abs=1e-12)

    def test_min_spacing_is_the_smallest_lattice_step(self) -> None:
        f = rotated_gaussian_grid(n=11, half=1.0)
        assert f.min_spacing == pytest.approx(2.0 / 10)

    def test_bounds_cover_the_rotated_lattice(self) -> None:
        """A 45 deg rotation widens the box; the corners must all be inside."""
        f = rotated_gaussian_grid(n=11, half=1.0, angle=math.pi / 4)
        lo, hi = f.bounds
        A = np.array(f.axes)
        for i in (0, 10):
            for j in (0, 10):
                for k in (0, 10):
                    p = np.array(f.origin) + i * A[0] + j * A[1] + k * A[2]
                    for a in range(3):
                        assert lo[a] - 1e-12 <= p[a] <= hi[a] + 1e-12

    def test_contains_is_inclusive_of_faces(self) -> None:
        f = rotated_gaussian_grid(n=11, half=1.0)
        A = np.array(f.axes)
        assert f.contains((0.0, 0.0, 0.0))
        o = np.array(f.origin)
        assert f.contains(tuple(o + 10 * (A[0] + A[1] + A[2])))
        assert not f.contains(tuple(o + 20.0 * A[0]))

    def test_outside_point_returns_nan(self) -> None:
        f = rotated_gaussian_grid(n=9, half=1.0)
        v, g = f.value_and_gradient((50.0, 0.0, 0.0))
        assert math.isnan(v)
        assert not bool(np.all(np.isfinite(g)))

    def test_non_finite_point_returns_nan(self) -> None:
        f = rotated_gaussian_grid(n=9, half=1.0)
        v, g = f.value_and_gradient((math.nan, 0.0, 0.0))
        assert math.isnan(v)
        assert not bool(np.all(np.isfinite(g)))

    def test_an_axis_aligned_lattice_agrees_with_the_regular_field(self) -> None:
        """With identity axes the two readers must be identical."""
        axis = np.linspace(-1.0, 1.0, 9)
        z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
        values = np.exp(-(x * x + y * y + z * z))
        dx = axis[1] - axis[0]
        A = np.array([[dx, 0.0, 0.0], [0.0, dx, 0.0], [0.0, 0.0, dx]])
        rot = RotatedGridField.from_lattice((-1.0, -1.0, -1.0), A, values)
        reg = RegularGridField.from_grid((-1.0, -1.0, -1.0), (dx, dx, dx), values)
        for p in [(0.13, -0.42, 0.77), (0.0, 0.0, 0.0), (-0.9, 0.9, -0.9)]:
            vr, gr = rot.value_and_gradient(p)
            vg, gg = reg.value_and_gradient(p)
            assert vr == pytest.approx(vg, abs=1e-12)
            np.testing.assert_allclose(gr, gg, atol=1e-12)

    def test_rejects_a_skewed_lattice(self) -> None:
        """A non-orthogonal lattice needs a different interpolation."""
        values = np.zeros((4, 4, 4))
        A = np.array([[1.0, 0.0, 0.0], [0.9, 0.43589, 0.0], [0.0, 0.0, 1.0]])
        with pytest.raises(ValueError, match="not orthogonal"):
            RotatedGridField.from_lattice((0.0, 0.0, 0.0), A, values)

    def test_rejects_a_degenerate_axis(self) -> None:
        with pytest.raises(ValueError, match="non-degenerate"):
            RotatedGridField.from_lattice(
                (0.0, 0.0, 0.0),
                np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
                np.zeros((3, 3, 3)),
            )

    def test_rejects_non_3d_values(self) -> None:
        with pytest.raises(ValueError, match=r"must be \(nz, ny, nx\)"):
            RotatedGridField.from_lattice((0.0, 0.0, 0.0), np.eye(3), np.zeros((4, 4)))

    def test_rejects_a_flat_axis(self) -> None:
        with pytest.raises(ValueError, match="at least 2 nodes"):
            RotatedGridField.from_lattice(
                (0.0, 0.0, 0.0), np.eye(3), np.zeros((5, 5, 1))
            )

    def test_rejects_a_bad_origin(self) -> None:
        with pytest.raises(ValueError, match="origin must be 3 numbers"):
            RotatedGridField.from_lattice((0.0, 0.0), np.eye(3), np.zeros((3, 3, 3)))

    def test_rejects_bad_axes_shape(self) -> None:
        with pytest.raises(ValueError, match="3 finite vectors"):
            RotatedGridField.from_lattice(
                (0.0, 0.0, 0.0), np.eye(2), np.zeros((3, 3, 3))
            )


class TestRotatedGridPaths:
    def test_path_on_a_rotated_lattice_terminates_near_the_centre(self) -> None:
        """The isotropic Gaussian is rotation-invariant, so the path is radial."""
        f = rotated_gaussian_grid(n=41, half=3.0, sigma=1.0)
        budget = TraceBudget.for_field(f, gradient_floor=1e-4)
        path = trace_gradient_path(f, (1.4, -0.9, 0.6), budget)
        assert path.reason == TERMINUS_CRITICAL_POINT
        assert np.linalg.norm(np.asarray(path.terminus)) < 3.0 * f.min_spacing

    def test_rotated_and_axis_aligned_paths_agree(self) -> None:
        """Same field, two lattices: the path must be the same curve."""
        rot = rotated_gaussian_grid(n=41, half=3.0, sigma=1.0)
        straight = gaussian_grid(n=41, half=3.0, sigma=1.0)
        seed = (1.2, 0.7, -0.4)
        pr = trace_gradient_path(
            rot, seed, TraceBudget.for_field(rot, gradient_floor=1e-4)
        )
        ps = trace_gradient_path(
            straight, seed, TraceBudget.for_field(straight, gradient_floor=1e-4)
        )
        assert pr.reason == ps.reason == TERMINUS_CRITICAL_POINT
        # Both lattices sample the same continuous Gaussian, so the paths
        # agree to within the trilinear interpolation error -- a fraction of
        # the spacing, not to machine precision.
        assert np.linalg.norm(np.asarray(pr.terminus) - np.asarray(ps.terminus)) < (
            0.2 * rot.min_spacing
        )

    def test_budget_is_scaled_by_the_lattice_spacing(self) -> None:
        f = rotated_gaussian_grid(n=21, half=2.0)
        budget = TraceBudget.for_field(f)
        assert budget.step == pytest.approx(DEFAULT_STEP_FRACTION * f.min_spacing)
        lo, hi = f.bounds
        assert budget.max_length == pytest.approx(
            math.sqrt(sum((hi[a] - lo[a]) ** 2 for a in range(3)))
        )

    def test_a_path_off_the_lattice_is_out_of_bounds(self) -> None:
        f = rotated_gaussian_grid(n=11, half=1.0)
        budget = TraceBudget.for_field(f, gradient_floor=1e-4, max_length=1e6)
        A = np.array(f.axes)
        path = trace_gradient_path(f, tuple(30.0 * A[0]), budget)
        assert path.reason == TERMINUS_OUT_OF_BOUNDS


class TestSeedOutsideTheVolume:
    """A seed off the grid is a normal end, not broken data.

    The sphere a basin is drawn on need not sit inside Zone 0, so a seed can
    start outside the volume. Classifying that as ``degenerate`` hides the real
    cause -- the seeds are off the data -- inside the reason that means "the
    density array contains a NaN".
    """

    def test_a_seed_outside_a_regular_grid_is_out_of_bounds(self) -> None:
        f = gaussian_grid(n=11, half=1.0)
        budget = TraceBudget.for_field(f, gradient_floor=1e-4)
        path = trace_gradient_path(f, (9.0, 0.0, 0.0), budget)
        assert path.reason == TERMINUS_OUT_OF_BOUNDS
        assert path.n_points == 1

    def test_a_seed_outside_a_rotated_lattice_is_out_of_bounds(self) -> None:
        f = rotated_gaussian_grid(n=11, half=1.0)
        budget = TraceBudget.for_field(f, gradient_floor=1e-4)
        A = np.array(f.axes)
        path = trace_gradient_path(f, tuple(np.array(f.origin) + 20.0 * A[0]), budget)
        assert path.reason == TERMINUS_OUT_OF_BOUNDS
        assert path.n_points == 1

    def test_a_non_grid_field_still_reports_degenerate(self) -> None:
        """A field with no geometry cannot be "outside", so the data is at fault."""
        path = trace_gradient_path(NaNField(), (0.0, 0.0, 0.0), analytic_budget())
        assert path.reason == TERMINUS_DEGENERATE


# ------------------------------------------------------- Zone 0 field loading


class TestResolveZone0Field:
    """The wedge always traces Electron Density, regardless of selected_field."""

    def test_always_selects_electron_density_even_when_volume_carries_selected(
        self,
    ) -> None:
        names = ("Electron Density", "V (condensed)")
        assert resolve_zone0_field("V (condensed)", names) == "Electron Density"

    def test_density_is_selected_when_selection_is_surface_only(self) -> None:
        """A sphere-surface field like shape index has no Zone 0 meaning."""
        names = ("Electron Density", "Kinetic Energy Density")
        assert resolve_zone0_field("shape index", names) == "Electron Density"

    def test_empty_selection_selects_density(self) -> None:
        names = ("Kinetic Energy Density", "Electron Density")
        assert resolve_zone0_field("", names) == "Electron Density"

    def test_condensed_density_is_used_when_uncondensed_absent(self) -> None:
        names = ("V (condensed)", "Electron Density (condensed)")
        assert (
            resolve_zone0_field("V (condensed)", names)
            == "Electron Density (condensed)"
        )

    def test_uncondensed_density_preferred_over_condensed(self) -> None:
        names = ("Electron Density", "Electron Density (condensed)")
        assert (
            resolve_zone0_field("Electron Density (condensed)", names)
            == "Electron Density"
        )

    def test_first_array_when_no_density_exists(self) -> None:
        names = ("Kinetic Energy Density", "V (condensed)")
        assert resolve_zone0_field("V (condensed)", names) == "Kinetic Energy Density"

    def test_empty_volume_raises(self) -> None:
        with pytest.raises(ValueError, match="no point-data arrays"):
            resolve_zone0_field("x", ())
