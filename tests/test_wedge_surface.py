"""Tests for :mod:`gba_topology2.src.wedge_surface`.

The module's whole job is to turn a fan of independently-integrated polylines
into ONE sheet, so the tests are about the three facts that make a sheet:

* trimming cuts at the requested arc length and leaves short paths alone;
* resampling is uniform in arc length and keeps the endpoints exact;
* the knit is a closed cylinder: the seam quad joins the LAST path to the
  FIRST, the cell count is ``n_cols * (n_rows - 1)`` minus dropped slivers,
  and a repeated early terminus produces a dropped sliver, not a degenerate
  quad.

All geometry is analytic: straight paths along z on a circle of radius 1,
whose arc lengths and midpoints are known exactly. No ``.plt`` is involved.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gba_topology2.src.gradient_paths import (
    TERMINUS_OUT_OF_BOUNDS,
    GradientPath,
)
from gba_topology2.src.wedge_surface import (
    SURFACE_COLOR,
    WedgeSurface,
    knit_surface,
    resample_path,
    trim_path,
)


def _path(points: list[tuple[float, float, float]], index: int = 0) -> GradientPath:
    """A minimal GradientPath over an explicit polyline."""
    pts = tuple(points)
    return GradientPath(
        seed_index=index,
        points=pts,
        terminus=pts[-1],
        reason=TERMINUS_OUT_OF_BOUNDS,
        length=sum(
            float(np.linalg.norm(np.array(pts[k + 1]) - np.array(pts[k])))
            for k in range(len(pts) - 1)
        ),
        n_steps=len(pts) - 1,
        start_value=1.0,
        end_value=0.0,
    )


def _fan(n_cols: int = 6, length: float = 2.0, n_pts: int = 5) -> list[GradientPath]:
    """``n_cols`` straight paths of ``length``, radial along z from a unit circle.

    Path ``i`` starts at ``(cos t, sin t, 0)`` and runs to
    ``(cos t, sin t, length)``: a clean cylinder, so the knitted surface has
    a known cell count and no slivers.
    """
    out = []
    for i in range(n_cols):
        t = 2.0 * math.pi * i / n_cols
        x, y = math.cos(t), math.sin(t)
        pts = [(x, y, length * k / (n_pts - 1)) for k in range(n_pts)]
        out.append(_path(pts, index=i))
    return out


class TestTrimPath:
    def test_cuts_at_requested_arc_length(self) -> None:
        pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        out = trim_path(pts, 1.5)
        assert len(out) == 3
        np.testing.assert_allclose(out[-1], [1.5, 0.0, 0.0])

    def test_shorter_than_trim_returns_whole_path(self) -> None:
        pts = [(0.0, 0.0, 0.0), (0.4, 0.0, 0.0)]
        out = trim_path(pts, 10.0)
        assert len(out) == 2
        np.testing.assert_allclose(out, np.asarray(pts))

    def test_exact_boundary_keeps_endpoint(self) -> None:
        pts = [(0.0, 0.0, 0.0), (0.0, 0.0, 3.0)]
        out = trim_path(pts, 3.0)
        np.testing.assert_allclose(out[-1], [0.0, 0.0, 3.0])

    def test_zero_and_negative_trim_are_no_ops(self) -> None:
        pts = [(0.0, 0.0, 0.0), (0.0, 0.0, 3.0)]
        for trim in (0.0, -1.0):
            np.testing.assert_allclose(trim_path(pts, trim), np.asarray(pts))

    def test_cut_interpolates_on_a_diagonal_segment(self) -> None:
        pts = [(0.0, 0.0, 0.0), (2.0, 2.0, 0.0)]
        out = trim_path(pts, math.sqrt(8.0) / 2.0)
        np.testing.assert_allclose(out[-1], [1.0, 1.0, 0.0], atol=1e-12)

    def test_rejects_degenerate_input(self) -> None:
        with pytest.raises(ValueError, match="at least two"):
            trim_path([(0.0, 0.0, 0.0)], 1.0)


class TestResamplePath:
    def test_uniform_spacing_on_a_straight_path(self) -> None:
        pts = [(0.0, 0.0, 0.0), (0.0, 0.0, 4.0)]
        out = resample_path(pts, 5)
        assert out.shape == (5, 3)
        np.testing.assert_allclose(out[:, 2], [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_endpoints_are_exact_on_a_kinked_path(self) -> None:
        pts = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 1.0, 0.0)]
        out = resample_path(pts, 11)
        np.testing.assert_allclose(out[0], pts[0])
        np.testing.assert_allclose(out[-1], pts[-1])

    def test_spacing_is_uniform_in_arc_length(self) -> None:
        pts = [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.0, 4.0, 0.0)]
        out = resample_path(pts, 41)
        steps = np.linalg.norm(np.diff(out, axis=0), axis=1)
        # Uniform along the PATH; the one step that straddles the kink is a
        # chord and is legitimately shorter than the arc step.
        nominal = 7.0 / 40.0
        assert np.all(steps <= nominal + 1e-12)
        assert np.sum(steps < nominal - 1e-9) == 1
        np.testing.assert_allclose(steps[steps > nominal - 1e-9], nominal, rtol=1e-9)

    def test_uneven_input_points_do_not_bias_the_rows(self) -> None:
        """A path with clustered points resamples like its uniform twin."""
        uneven = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (5.0, 0.0, 0.0)]
        out = resample_path(uneven, 6)
        np.testing.assert_allclose(out[:, 0], np.linspace(0.0, 5.0, 6))

    def test_rejects_small_row_counts_and_short_paths(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            resample_path([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 1)
        with pytest.raises(ValueError, match="zero length"):
            resample_path([(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)], 4)


class TestKnitSurface:
    def test_cell_count_is_the_closed_cylinder(self) -> None:
        """n_cols quads per row gap, the seam included, nothing dropped."""
        surface = knit_surface(_fan(6, n_pts=5), trim_length=0.0, n_rows=4)
        assert surface.n_cols == 6
        assert surface.n_rows == 4
        assert surface.n_cells == 6 * (4 - 1)
        assert surface.n_dropped == 0

    def test_seam_quad_joins_last_path_to_first(self) -> None:
        """The sheet is CLOSED: a cell contains a corner from path n-1 and path 0."""
        surface = knit_surface(_fan(4, n_pts=3), trim_length=0.0, n_rows=3)
        pts = surface.polydata.GetPoints()
        seam = []
        for c in range(surface.n_cells):
            cell = surface.polydata.GetCell(c)
            ids = [cell.GetPointId(k) for k in range(cell.GetNumberOfPoints())]
            cols = {i // surface.n_rows for i in ids}
            if cols == {0, 3}:
                seam.append(ids)
        assert seam, "no quad joins the first and last path"
        # The seam quads sit at x = 1 (path 0) and x = cos(3pi/2) = 0 (path 3).
        for ids in seam:
            xs = {round(pts.GetPoint(i)[0], 6) for i in ids}
            assert xs == {0.0, 1.0}

    def test_trim_cuts_the_fringe(self) -> None:
        surface = knit_surface(_fan(4, length=2.0, n_pts=5), trim_length=1.0, n_rows=3)
        pts = surface.polydata.GetPoints()
        zs = [pts.GetPoint(i)[2] for i in range(pts.GetNumberOfPoints())]
        assert max(zs) == pytest.approx(1.0)

    def test_early_terminus_repeats_and_drops_slivers(self) -> None:
        """Two ADJACENT paths shorter than the trim collapse the quad between them.

        Rows past a terminus are clamped onto it. One short path next to a
        full-length neighbour yields triangles (two coinciding corners, real
        area) -- those stay. Two adjacent short paths collapse the quads
        between their columns to a line segment: zero area, shading noise,
        and they must be DROPPED.
        """
        fan = _fan(4, length=2.0, n_pts=5)
        fan[0] = _path([(1.0, 0.0, 0.0), (1.0, 0.0, 0.5)], index=0)
        fan[1] = _path([(0.0, 1.0, 0.0), (0.0, 1.0, 0.5)], index=1)
        surface = knit_surface(fan, trim_length=2.0, n_rows=5)
        # Rows land at z = 0, 0.5, 1.0, 1.5, 2.0; both short paths end at
        # 0.5, so rows 1..4 of both columns are terminus: 3 collapsed gaps
        # between them, and only between them.
        assert surface.n_dropped == 3
        assert surface.n_cells == 4 * (5 - 1) - 3

    def test_row_count_controls_mesh_density(self) -> None:
        fan = _fan(5, n_pts=3)
        for rows in (2, 8, 32):
            assert knit_surface(fan, trim_length=0.0, n_rows=rows).n_cells == 5 * (
                rows - 1
            )

    def test_deterministic(self) -> None:
        fan = _fan(6, n_pts=5)
        a = knit_surface(fan, trim_length=1.0, n_rows=6)
        b = knit_surface(fan, trim_length=1.0, n_rows=6)
        pa = np.array(
            [
                a.polydata.GetPoints().GetPoint(i)
                for i in range(a.polydata.GetNumberOfPoints())
            ]
        )
        pb = np.array(
            [
                b.polydata.GetPoints().GetPoint(i)
                for i in range(b.polydata.GetNumberOfPoints())
            ]
        )
        np.testing.assert_array_equal(pa, pb)
        assert a.n_cells == b.n_cells

    def test_summary_names_the_grid(self) -> None:
        surface = knit_surface(_fan(4, n_pts=3), trim_length=1.25, n_rows=3)
        assert "4x3" in surface.summary()
        assert "1.25" in surface.summary()

    def test_rejects_fewer_than_two_paths(self) -> None:
        with pytest.raises(ValueError, match="at least two paths"):
            knit_surface(_fan(1), trim_length=0.0)

    def test_rejects_a_path_with_one_point(self) -> None:
        fan = _fan(3, n_pts=3)
        fan[1] = _path([(0.0, 1.0, 0.0)], index=1)
        with pytest.raises(ValueError, match="path 1"):
            knit_surface(fan, trim_length=0.0)

    def test_surface_is_a_dataclass_with_a_polydata(self) -> None:
        surface = knit_surface(_fan(3, n_pts=3), trim_length=0.0, n_rows=2)
        assert isinstance(surface, WedgeSurface)
        assert surface.polydata.GetNumberOfPolys() == surface.n_cells
        assert surface.polydata.GetNumberOfLines() == 0


def test_surface_color_is_a_sane_suggestion() -> None:
    assert len(SURFACE_COLOR) == 3
    assert all(0.0 <= c <= 1.0 for c in SURFACE_COLOR)
