"""Tests for :mod:`gba_topology2.src.wedge_scene`.

The scene module is the last thing between the maths and the operator's eyes,
so the tests check what the operator would notice is wrong: a boundary drawn
with a gap where the ring should close, an offset vector that points outward, a
path bundle in which one path's colour belongs to another path, a table row
counted against the wrong seed.

VTK datasets are inspected through their API (cell counts, point ids, array
values), not through a renderer -- no window, no trame.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray
from vtkmodules.vtkCommonDataModel import vtkPolyData

from gba_topology2.src.gradient_paths import (
    TERMINUS_CRITICAL_POINT,
    TERMINUS_MAX_LENGTH,
    TERMINUS_MAX_STEPS,
    TERMINUS_OUT_OF_BOUNDS,
    GradientPath,
    PathSet,
    TraceBudget,
    trace_gradient_paths,
)
from gba_topology2.src.wedge_scene import (
    REASON_ARRAY,
    REASON_COLORS,
    REASON_INDEX_ARRAY,
    SEED_INDEX_ARRAY,
    PathsScene,
    SeedsScene,
    build_paths_scene,
    build_seeds_scene,
    closed_polyline,
    path_table,
    point_labels,
    point_values,
    polyline_cells,
    reason_index_of,
    summary_lines,
)
from gba_topology2.src.wedge_seeds import (
    SeedSet,
    generate_seeds,
    generate_seeds_by_angle,
)

RADIUS = 2.0
CENTER = (0.1, -0.2, 0.3)
SPACING = 0.1


def small_circle(colatitude: float, n: int = 12) -> list[tuple[float, float, float]]:
    """A closed ring of constant colatitude about +z, as unit radials."""
    return [
        (
            math.sin(colatitude) * math.cos(2.0 * math.pi * i / n),
            math.sin(colatitude) * math.sin(2.0 * math.pi * i / n),
            math.cos(colatitude),
        )
        for i in range(n)
    ]


def make_seeds(n_segments: int = 6, per_segment: int = 4) -> SeedSet:
    """A seed set on a small circle about +z, enclosing the pole."""
    return generate_seeds(
        small_circle(math.radians(50.0), n=12),
        (0.0, 0.0, 1.0),
        CENTER,
        RADIUS,
        SPACING,
        enclosed_id="N-MAX_1",
        n_seeds_per_segment=per_segment,
        n_segments=n_segments,
    )


def pinch_ring() -> list[tuple[float, float, float]]:
    """A cap ring with a narrow slot: the pinch fixture (see the seeds tests).

    Duplicated from ``tests/test_wedge_seeds.py`` rather than imported: the
    test tree has no package, so cross-test imports break mypy's module map.
    """
    n_main, n_wall = 90, 12

    def pt(az_deg: float, col: float) -> tuple[float, float, float]:
        az, c = math.radians(az_deg), col
        return (
            math.sin(c) * math.cos(az),
            math.sin(c) * math.sin(az),
            math.cos(c),
        )

    ring: list[tuple[float, float, float]] = [
        pt(349.0 + 356.0 * i / n_main, 1.0) for i in range(n_main)
    ]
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


def _new_poly() -> vtkPolyData:
    """A fresh empty polydata."""
    return vtkPolyData()


def cell_sizes(poly: vtkPolyData) -> list[int]:
    """Number of points in each cell of a polydata."""
    return [len(ids) for ids in _cell_point_ids(poly)]


def point_at(poly: vtkPolyData, index: int) -> NDArray[np.float64]:
    """World point ``index`` of a polydata."""
    return np.array(poly.GetPoints().GetPoint(index), dtype=np.float64)


class TestClosedPolyline:
    def test_appends_the_first_vertex(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        out = closed_polyline(pts)
        assert out.shape == (4, 3)
        assert np.allclose(out[0], out[-1])

    def test_empty_input_is_empty(self) -> None:
        assert closed_polyline(np.zeros((0, 3))).shape == (0, 3)

    def test_single_vertex_doubles(self) -> None:
        out = closed_polyline(np.array([[1.0, 2.0, 3.0]]))
        assert out.shape == (2, 3)
        assert np.allclose(out[0], out[1])


class TestPolylineCells:
    def test_cell_count_and_sizes(self) -> None:
        poly = polyline_cells(
            _new_poly(),
            [np.zeros((3, 3)), np.zeros((5, 3))],
        )
        assert poly.GetNumberOfLines() == 2
        assert sorted(cell_sizes(poly)) == [3, 5]
        assert poly.GetNumberOfPoints() == 8

    def test_close_adds_one_point_per_chain(self) -> None:
        poly = polyline_cells(
            _new_poly(), [np.zeros((3, 3)), np.zeros((5, 3))], close=True
        )
        assert sorted(cell_sizes(poly)) == [4, 6]
        assert poly.GetNumberOfPoints() == 10

    def test_empty_chains_give_empty_polydata(self) -> None:
        poly = polyline_cells(_new_poly(), [])
        assert poly.GetNumberOfPoints() == 0
        assert poly.GetNumberOfLines() == 0

    def test_empty_chains_are_skipped(self) -> None:
        poly = polyline_cells(_new_poly(), [np.zeros((0, 3)), np.zeros((2, 3))])
        assert poly.GetNumberOfLines() == 1

    def test_point_ids_are_contiguous_per_chain(self) -> None:
        a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        b = np.array([[9.0, 9.0, 9.0], [8.0, 9.0, 9.0]])
        poly = polyline_cells(_new_poly(), [a, b])
        ids = _cell_point_ids(poly)
        first = [point_at(poly, i) for i in ids[0]]
        second = [point_at(poly, i) for i in ids[1]]
        assert first[1][0] == pytest.approx(1.0)
        assert second[0][0] == pytest.approx(9.0)


def _cell_point_ids(poly: vtkPolyData) -> list[list[int]]:
    """Point ids of every cell, in cell order."""
    out: list[list[int]] = []
    for k in range(poly.GetNumberOfCells()):
        ids = poly.GetCell(k).GetPointIds()
        out.append([ids.GetId(j) for j in range(ids.GetNumberOfIds())])
    return out


class TestBuildSeedsScene:
    def test_boundary_and_inner_are_closed_single_cells(self) -> None:
        scene = build_seeds_scene(make_seeds())
        assert isinstance(scene, SeedsScene)
        assert scene.boundary.GetNumberOfLines() == 1
        assert scene.inner.GetNumberOfLines() == 1
        b = cell_sizes(scene.boundary)[0]
        i = cell_sizes(scene.inner)[0]
        assert b == scene.boundary.GetNumberOfPoints()
        assert i == scene.inner.GetNumberOfPoints()

    def test_boundary_is_the_reference_ring_at_the_sphere_radius(self) -> None:
        """Every drawn boundary point sits on the sphere.

        Tolerance is float32, not float64: ``vtkPoints`` is single precision by
        default, so a world coordinate carries ~7 digits. The unit radials are
        exact to 2.2e-16; the precision is lost on the way INTO VTK, which is
        the same precision every other actor in the viewer already has.
        """
        scene = build_seeds_scene(make_seeds())
        ids = _cell_point_ids(scene.boundary)[0]
        centre = np.array(CENTER)
        radii = [np.linalg.norm(point_at(scene.boundary, k) - centre) for k in ids]
        assert max(radii) == pytest.approx(RADIUS, rel=1e-6)
        assert min(radii) == pytest.approx(RADIUS, rel=1e-6)

    def test_seed_count_matches_the_seed_set(self) -> None:
        seeds = make_seeds(n_segments=6, per_segment=4)
        scene = build_seeds_scene(seeds)
        assert scene.n_seeds == 24
        assert scene.seeds.GetNumberOfPoints() == 24
        assert scene.seeds.GetNumberOfVerts() == 24

    def test_one_offset_line_per_seed(self) -> None:
        seeds = make_seeds(n_segments=5, per_segment=3)
        scene = build_seeds_scene(seeds)
        assert scene.offsets.GetNumberOfLines() == 15
        assert all(size == 2 for size in cell_sizes(scene.offsets))

    def test_offset_vectors_point_inward(self) -> None:
        """The endpoint (the seed) must be closer to the enclosed pole."""
        scene = build_seeds_scene(make_seeds())
        ids = _cell_point_ids(scene.offsets)
        pole = np.array((0.0, 0.0, 1.0))
        for start_id, end_id in ids:
            start = point_at(scene.offsets, start_id)
            end = point_at(scene.offsets, end_id)
            a = math.acos(
                float(np.clip(np.dot(start / np.linalg.norm(start), pole), -1, 1))
            )
            b = math.acos(
                float(np.clip(np.dot(end / np.linalg.norm(end), pole), -1, 1))
            )
            assert b < a

    def test_offset_length_is_the_reported_offset_distance(self) -> None:
        seeds = make_seeds()
        scene = build_seeds_scene(seeds)
        ids = _cell_point_ids(scene.offsets)
        lengths = [
            float(
                np.linalg.norm(point_at(scene.offsets, e) - point_at(scene.offsets, s))
            )
            for s, e in ids
        ]
        # The drawn vector is boundary -> SMOOTHED seed, and Laplacian smoothing
        # is a curve-shortening flow, so it is at least the offset and a little
        # more (measured 1.1x-1.4x at 24 points on a 50 deg ring). The bound
        # that matters is the one a viewer can see: every vector is a short step
        # inward, not a chord across the basin.
        assert min(lengths) >= seeds.offset_distance * 0.9
        assert max(lengths) < 2.0 * seeds.offset_distance

    def test_seed_segment_index_array_is_per_seed(self) -> None:
        seeds = make_seeds(n_segments=4, per_segment=3)
        scene = build_seeds_scene(seeds)
        values = [int(v) for v in point_values(scene.seeds, "segment_index")]
        assert len(values) == 12
        assert sorted(set(values)) == [0, 1, 2, 3]

    def test_a_pinched_ring_draws_open_inner_arcs(self) -> None:
        """The inner curve is the seeded runs, not the full ring: a set with a
        dropped pinch draws one open polyline per run, and the offset vectors
        still number one per seed."""
        ring = pinch_ring()
        seeds = generate_seeds_by_angle(
            ring,
            (0.0, 0.0, 1.0),
            CENTER,
            RADIUS,
            SPACING,
            spacing_deg=6.0,
            enclosed_id="E-MAX_PINCH",
        )
        assert seeds.n_seeds_dropped > 0
        scene = build_seeds_scene(seeds)
        assert scene.inner.GetNumberOfLines() == len(seeds.inner_arcs)
        assert sum(cell_sizes(scene.inner)) == seeds.n_seeds
        assert scene.offsets.GetNumberOfLines() == seeds.n_seeds

    def test_summary_names_counts_and_offset(self) -> None:
        seeds = make_seeds(n_segments=6, per_segment=4)
        line = build_seeds_scene(seeds).summary()
        assert "24 seeds" in line
        assert "6 segments" in line
        assert "spacings" in line

    def test_empty_seed_set_builds_empty_datasets(self) -> None:
        scene = build_seeds_scene(
            SeedSet(
                enclosed_id="X",
                enclosed_polarity="maximum",
                center=CENTER,
                radius=RADIUS,
                spacing=SPACING,
                offset_spacings=1.0,
                offset_distance=SPACING,
                n_seeds_per_segment=0,
                n_segments=0,
            )
        )
        assert scene.seeds.GetNumberOfPoints() == 0
        assert scene.offsets.GetNumberOfLines() == 0
        assert scene.boundary.GetNumberOfPoints() == 0


class Gaussian:
    """``exp(-r^2 / 2 sigma^2)``: its gradient path is the radial line."""

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        p = np.asarray(point, dtype=np.float64)
        v = math.exp(-float(p @ p) / 2.0)
        return v, -p * v


def _fake_path(
    seed_index: int, reason: str, n_points: int, terminus: tuple[float, float, float]
) -> GradientPath:
    """A path with a known point count, for scene-shape assertions."""
    pts = [(float(k), 0.0, 0.0) for k in range(n_points)]
    return GradientPath(
        seed_index=seed_index,
        points=tuple(pts) if pts else (terminus,),
        terminus=terminus,
        reason=reason,
        length=float(n_points),
        n_steps=n_points,
        start_value=0.1,
        end_value=0.9,
    )


class TestReasonIndex:
    def test_reasons_map_to_distinct_indices(self) -> None:
        idx = [reason_index_of(r) for r in REASON_COLORS]
        assert len(set(idx)) == len(idx)

    def test_unknown_reason_maps_to_the_last_index(self) -> None:
        from gba_topology2.src.gradient_paths import TERMINUS_REASONS

        assert reason_index_of("not_a_reason") == len(TERMINUS_REASONS) - 1

    def test_every_reason_has_a_colour(self) -> None:
        from gba_topology2.src.gradient_paths import TERMINUS_REASONS

        assert set(TERMINUS_REASONS) == set(REASON_COLORS)


class TestBuildPathsScene:
    def test_one_cell_per_path_with_matching_arrays(self) -> None:
        ps = PathSet(
            paths=(
                _fake_path(0, TERMINUS_CRITICAL_POINT, 4, (0.0, 0.0, 0.0)),
                _fake_path(1, TERMINUS_MAX_LENGTH, 3, (1.0, 0.0, 0.0)),
                _fake_path(2, TERMINUS_OUT_OF_BOUNDS, 2, (2.0, 0.0, 0.0)),
            ),
            enclosed_id="N-MAX_1",
            field_name="Electron Density",
        )
        scene = build_paths_scene(ps)
        assert isinstance(scene, PathsScene)
        assert scene.paths.GetNumberOfLines() == 3
        assert scene.paths.GetNumberOfPoints() == 9
        assert point_values(scene.paths, REASON_INDEX_ARRAY) != []
        assert len(point_values(scene.paths, REASON_INDEX_ARRAY)) == 9
        assert len(point_labels(scene.paths, REASON_ARRAY)) == 9
        assert len(point_values(scene.paths, SEED_INDEX_ARRAY)) == 9

    def test_reason_label_is_constant_along_its_own_path(self) -> None:
        ps = PathSet(
            paths=(
                _fake_path(0, TERMINUS_CRITICAL_POINT, 4, (0.0, 0.0, 0.0)),
                _fake_path(1, TERMINUS_MAX_LENGTH, 3, (1.0, 0.0, 0.0)),
            )
        )
        scene = build_paths_scene(ps)
        labels = point_labels(scene.paths, REASON_ARRAY)
        ids = _cell_point_ids(scene.paths)
        assert {labels[k] for k in ids[0]} == {TERMINUS_CRITICAL_POINT}
        assert {labels[k] for k in ids[1]} == {TERMINUS_MAX_LENGTH}

    def test_seed_index_array_is_constant_along_its_own_path(self) -> None:
        ps = PathSet(
            paths=(
                _fake_path(5, TERMINUS_CRITICAL_POINT, 3, (0.0, 0.0, 0.0)),
                _fake_path(9, TERMINUS_CRITICAL_POINT, 2, (1.0, 0.0, 0.0)),
            )
        )
        scene = build_paths_scene(ps)
        seed = point_values(scene.paths, SEED_INDEX_ARRAY)
        ids = _cell_point_ids(scene.paths)
        assert {int(seed[k]) for k in ids[0]} == {5}
        assert {int(seed[k]) for k in ids[1]} == {9}

    def test_all_three_arrays_survive_and_index_is_the_scalar(self) -> None:
        """``SetScalars`` takes OWNERSHIP and removes the array from the list.

        Setting the active scalars after every add therefore drops the previous
        array, which is invisible in a scene with one array and catastrophic in
        one with three: the bundle draws, the reason text is simply gone.
        """
        ps = PathSet(
            paths=(_fake_path(0, TERMINUS_CRITICAL_POINT, 3, (0.0, 0.0, 0.0)),)
        )
        scene = build_paths_scene(ps)
        names = {
            scene.paths.GetPointData().GetArrayName(k)
            for k in range(scene.paths.GetPointData().GetNumberOfArrays())
        }
        assert names == {REASON_ARRAY, REASON_INDEX_ARRAY, SEED_INDEX_ARRAY}
        scalars = scene.paths.GetPointData().GetScalars()
        assert scalars is not None
        assert scalars.GetName() == REASON_INDEX_ARRAY

    def test_terminus_cloud_has_one_point_per_path(self) -> None:
        ps = PathSet(
            paths=(
                _fake_path(0, TERMINUS_CRITICAL_POINT, 3, (0.5, 0.25, -0.125)),
                _fake_path(1, TERMINUS_MAX_LENGTH, 2, (1.0, 0.0, 0.0)),
            )
        )
        scene = build_paths_scene(ps)
        assert scene.terminus.GetNumberOfPoints() == 2
        assert scene.terminus.GetNumberOfVerts() == 2
        assert point_at(scene.terminus, 0) == pytest.approx((0.5, 0.25, -0.125))

    def test_reason_counts_include_zero_reasons(self) -> None:
        ps = PathSet(
            paths=(_fake_path(0, TERMINUS_CRITICAL_POINT, 2, (0.0, 0.0, 0.0)),)
        )
        scene = build_paths_scene(ps)
        assert scene.reason_counts[TERMINUS_CRITICAL_POINT] == 1
        assert scene.reason_counts[TERMINUS_MAX_STEPS] == 0

    def test_empty_path_set(self) -> None:
        scene = build_paths_scene(PathSet(paths=()))
        assert scene.paths.GetNumberOfPoints() == 0
        assert scene.terminus.GetNumberOfPoints() == 0
        assert scene.n_paths == 0
        assert "no paths" in scene.summary()

    def test_summary_lists_only_nonzero_reasons(self) -> None:
        ps = PathSet(
            paths=(
                _fake_path(0, TERMINUS_CRITICAL_POINT, 2, (0.0, 0.0, 0.0)),
                _fake_path(1, TERMINUS_CRITICAL_POINT, 2, (0.0, 0.0, 0.0)),
                _fake_path(2, TERMINUS_OUT_OF_BOUNDS, 2, (3.0, 0.0, 0.0)),
            )
        )
        line = build_paths_scene(ps).summary()
        assert "3 paths" in line
        assert f"{TERMINUS_CRITICAL_POINT}: 2" in line
        assert f"{TERMINUS_OUT_OF_BOUNDS}: 1" in line
        assert TERMINUS_MAX_STEPS not in line


class TestPathTable:
    def test_one_row_per_path_with_all_columns(self) -> None:
        ps = PathSet(
            paths=(
                _fake_path(0, TERMINUS_CRITICAL_POINT, 3, (0.3, 0.4, 0.0)),
                _fake_path(1, TERMINUS_MAX_LENGTH, 2, (0.0, 0.0, 0.0)),
            )
        )
        rows = path_table(ps, nucleus=(0.0, 0.0, 0.0))
        assert len(rows) == 2
        assert rows[0]["distance_from_nucleus"] == pytest.approx(0.5)
        assert rows[1]["distance_from_nucleus"] == pytest.approx(0.0)
        assert rows[0]["reason"] == TERMINUS_CRITICAL_POINT
        assert rows[0]["seed_index"] == 0
        assert rows[0]["terminus"] == (0.3, 0.4, 0.0)
        assert rows[0]["length"] == pytest.approx(3.0)
        assert rows[0]["n_steps"] == 3

    def test_nucleus_offset_is_applied(self) -> None:
        ps = PathSet(
            paths=(_fake_path(0, TERMINUS_CRITICAL_POINT, 2, (1.0, 0.0, 0.0)),)
        )
        rows = path_table(ps, nucleus=(1.0, 0.0, 0.0))
        assert rows[0]["distance_from_nucleus"] == pytest.approx(0.0)

    def test_paths_argument_filters_the_subset(self) -> None:
        ps = PathSet(
            paths=(
                _fake_path(0, TERMINUS_CRITICAL_POINT, 2, (0.0, 0.0, 0.0)),
                _fake_path(1, TERMINUS_MAX_LENGTH, 2, (1.0, 0.0, 0.0)),
            )
        )
        rows = path_table(ps, paths=ps.paths[1:])
        assert len(rows) == 1
        assert rows[0]["seed_index"] == 1


class TestRealTracingEndToEnd:
    """Seeds -> field -> paths -> scene, the whole Step 2 + 3 chain."""

    def test_scene_colours_every_path_that_arrived(self) -> None:
        seeds = make_seeds(n_segments=4, per_segment=3)
        budget = TraceBudget(step=0.2, max_length=20.0, gradient_floor=1e-3)
        ps = trace_gradient_paths(Gaussian(), seeds.positions(), budget)
        scene = build_paths_scene(ps, nucleus=CENTER)
        assert scene.paths.GetNumberOfLines() == 12
        assert len(point_labels(scene.paths, REASON_ARRAY)) == (
            scene.paths.GetNumberOfPoints()
        )
        assert sum(scene.reason_counts.values()) == 12

    def test_table_rows_align_with_paths_by_seed_index(self) -> None:
        seeds = make_seeds(n_segments=3, per_segment=2)
        budget = TraceBudget(step=0.2, max_length=20.0, gradient_floor=1e-3)
        ps = trace_gradient_paths(Gaussian(), seeds.positions(), budget)
        rows = path_table(ps, nucleus=CENTER)
        assert [r["seed_index"] for r in rows] == list(range(6))
        for row, path in zip(rows, ps.paths, strict=True):
            assert row["reason"] == path.reason
            assert row["length"] == pytest.approx(path.length)


class TestSummaryLines:
    def test_accepts_either_scene(self) -> None:
        seeds = build_seeds_scene(make_seeds())
        paths = build_paths_scene(PathSet(paths=()))
        assert summary_lines(seeds)[0].startswith("24 seeds")
        assert summary_lines(paths)[0].endswith("no paths)")
