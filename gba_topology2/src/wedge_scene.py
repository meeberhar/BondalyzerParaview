"""Wedge Scene: assemble the Step 2 and Step 3 verification geometry.

The plan's Step 2 checkpoint is "the seed locations RELATIVE TO the selected
boundary", and the Step 3 checkpoint is "the gradient paths". Both are scenes,
not numbers, so this module turns the pure products of
:mod:`gba_topology2.src.wedge_seeds` and
:mod:`gba_topology2.src.gradient_paths` into VTK datasets a viewer can show.

Why a separate module instead of code in the viewer
---------------------------------------------------
The checkpoints have to be verifiable, and the viewer is currently unimportable
(it sits behind an in-flight repair of the atom-inventory removal). More
importantly, the geometry a checkpoint depends on is worth testing: a seed ring
whose offset vectors point outward, or a path bundle whose terminus colours are
missing, passes every unit test of the maths and shows the operator a lie.

So this module builds ``vtkPolyData`` and nothing else. No renderer, no actor,
no trame, no colour -- the viewer owns appearance (see the ``*_COLOR``
constants, which are suggestions, not decisions). Every builder here is a pure
function of its input, so a test can count cells, check that a line's endpoints
are the boundary point and its seed, and confirm the terminus array carries one
value per path.

Frame contract
--------------
Inherited unchanged from :mod:`gba_topology2.src.basin_overlay`: rings are unit
radials in the centred atom frame, and world points are ``unit * radius +
center``. Everything built here is in WORLD coordinates, because that is what
the rest of the scene uses; the conversion happens in the ``SeedSet`` accessors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from vtkmodules.util import numpy_support
from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

from gba_topology2.src.gradient_paths import (
    TERMINUS_REASONS,
    GradientPath,
    PathSet,
)
from gba_topology2.src.wedge_seeds import SeedSet

__all__ = [
    "BOUNDARY_COLOR",
    "INNER_COLOR",
    "OFFSET_COLOR",
    "REASON_ARRAY",
    "REASON_COLORS",
    "REASON_INDEX_ARRAY",
    "SEED_COLOR",
    "SEED_INDEX_ARRAY",
    "PathsScene",
    "SeedsScene",
    "build_paths_scene",
    "build_seeds_scene",
    "closed_polyline",
    "path_table",
    "point_labels",
    "point_values",
    "polyline_cells",
    "reason_index_of",
    "summary_lines",
]

#: Suggested colours (r, g, b) in 0..1. The viewer may override; these exist so
#: the reference boundary, the inner ring and the seeds are never the same hue.
BOUNDARY_COLOR = (0.90, 0.35, 0.10)
INNER_COLOR = (0.10, 0.65, 0.95)
SEED_COLOR = (0.95, 0.85, 0.20)
OFFSET_COLOR = (0.55, 0.55, 0.55)

#: One colour per terminus reason. The scalar index used by the lookup table is
#: :func:`reason_index_of`, i.e. the position in
#: :data:`gradient_paths.TERMINUS_REASONS`, so the viewer's table and this
#: palette cannot drift apart.
REASON_COLORS: dict[str, tuple[float, float, float]] = {
    "critical_point": (0.15, 0.75, 0.30),
    "max_length": (0.95, 0.55, 0.10),
    "max_steps": (0.95, 0.25, 0.25),
    "out_of_bounds": (0.55, 0.35, 0.85),
    "degenerate": (0.45, 0.45, 0.45),
}

#: Name of the point-data array holding each path's terminus reason as text.
REASON_ARRAY = "terminus_reason"

#: Name of the point-data array holding the numeric terminus index.
REASON_INDEX_ARRAY = "terminus_index"

#: Name of the point-data array holding each path's seed index.
SEED_INDEX_ARRAY = "seed_index"


def _vert_cells(n: int) -> vtkCellArray:
    """A ``vtkCellArray`` of ``n`` single-vertex cells.

    VTK's two-argument ``InsertNextCell(n, id)`` wants a sequence of ids, not a
    count and an index, so single-point cells are built the explicit way.

    Args:
        n: Number of points, each becoming its own vertex cell.

    Returns:
        A populated :class:`vtkCellArray`.
    """
    cells = vtkCellArray()
    for k in range(n):
        cells.InsertNextCell(1)
        cells.InsertCellPoint(k)
    return cells


def _points_from(points: NDArray[np.float64]) -> vtkPoints:
    """VTK points from an ``(N, 3)`` array.

    Args:
        points: World coordinates, shape ``(N, 3)``.

    Returns:
        A populated :class:`vtkPoints`. Note that ``vtkPoints`` is single
        precision by default, so a world coordinate carries ~7 digits; that is
        the precision of every actor in the viewer, not a loss introduced here.
    """
    pts = vtkPoints()
    arr = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    for x, y, z in arr:
        pts.InsertNextPoint(float(x), float(y), float(z))
    return pts


def closed_polyline(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Close a ring by repeating its first vertex at the end.

    VTK draws a ``vtkPolyLine`` cell as an open chain, so a ring stored as N
    vertices is missing the N -> 0 edge. Appending the first vertex makes the
    drawn curve closed without changing the stored geometry.

    Args:
        points: ``(N, 3)`` ring vertices in traversal order.

    Returns:
        ``(N + 1, 3)`` with the first vertex repeated, or an empty ``(0, 3)``
        array when there is nothing to close.
    """
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if arr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack([arr, arr[:1]])


def polyline_cells(
    poly: vtkPolyData,
    polylines: Sequence[NDArray[np.float64]],
    close: bool = False,
) -> vtkPolyData:
    """Fill a polydata with polyline cells.

    Args:
        poly: Target polydata (mutated and returned).
        polylines: Each entry is an ``(N, 3)`` world-coordinate chain.
        close: Close every chain by repeating its first vertex.

    Returns:
        ``poly``, with points and lines populated.
    """
    chunks = [
        np.asarray(p, dtype=np.float64).reshape(-1, 3)
        for p in (closed_polyline(c) if close else c for c in polylines)
    ]
    chunks = [c for c in chunks if c.shape[0] > 0]
    if not chunks:
        poly.SetPoints(vtkPoints())
        poly.SetLines(vtkCellArray())
        poly.Modified()
        return poly
    poly.SetPoints(_points_from(np.vstack(chunks)))
    cells = vtkCellArray()
    offset = 0
    for chunk in chunks:
        n = int(chunk.shape[0])
        cells.InsertNextCell(n)
        for k in range(n):
            cells.InsertCellPoint(offset + k)
        offset += n
    poly.SetLines(cells)
    poly.Modified()
    return poly


def _point_array(poly: vtkPolyData, name: str, values: NDArray[np.float64]) -> None:
    """Attach a float point-data array, sized to the polydata's points.

    Deliberately does NOT call ``SetScalars``: VTK's ``SetScalars`` takes
    ownership of the array it is given and REMOVES it from the array list, so
    setting it per array silently drops the previous one. Callers add every
    array first and designate the active scalars once, at the end.

    Args:
        poly: The polydata carrying the points.
        name: Array name.
        values: One value per point.

    Raises:
        ValueError: If ``values`` length differs from the point count.
    """
    n = int(poly.GetNumberOfPoints())
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != n:
        raise ValueError(f"array {name!r} has {arr.size} values for {n} points")
    vtk_arr = numpy_support.numpy_to_vtk(arr, deep=True)
    vtk_arr.SetName(name)
    poly.GetPointData().AddArray(vtk_arr)


def _set_active_scalars(poly: vtkPolyData, name: str) -> None:
    """Make a numeric point-data array the active scalars.

    Args:
        poly: The polydata carrying the array.
        name: Name of a numeric array already added to ``poly``.
    """
    arr = poly.GetPointData().GetArray(name)
    if arr is not None:
        poly.GetPointData().SetScalars(arr)


def _string_array(poly: vtkPolyData, name: str, values: Sequence[str]) -> None:
    """Attach a string point-data array (human-readable reason per point).

    Args:
        poly: The polydata carrying the points.
        name: Array name.
        values: One value per point.

    Raises:
        ValueError: If ``values`` length differs from the point count.
    """
    n = int(poly.GetNumberOfPoints())
    if len(values) != n:
        raise ValueError(f"array {name!r} has {len(values)} values for {n} points")
    arr = vtkStringArray()
    arr.SetName(name)
    for v in values:
        arr.InsertNextValue(v)
    poly.GetPointData().AddArray(arr)


def point_labels(poly: vtkPolyData, name: str) -> list[str]:
    """Read a string point-data array by name.

    ``vtkPointData.GetArray`` returns ``None`` for a :class:`vtkStringArray` --
    it only returns numeric arrays -- so the terminus reason a path carries has
    to be fetched through ``GetAbstractArray``. The viewer will want the reason
    as text for its readout, and hitting this trap there is worse than hitting
    it here.

    Args:
        poly: The polydata carrying the array.
        name: Array name.

    Returns:
        One string per point, in point order. Empty when the array is absent.
    """
    arr = poly.GetPointData().GetAbstractArray(name)
    if arr is None:
        return []
    return [str(arr.GetValue(k)) for k in range(arr.GetNumberOfValues())]


def point_values(poly: vtkPolyData, name: str) -> list[float]:
    """Read a numeric point-data array by name, per point.

    Args:
        poly: The polydata carrying the array.
        name: Array name.

    Returns:
        One float per point, in point order. Empty when the array is absent.
    """
    arr = poly.GetPointData().GetArray(name)
    if arr is None:
        return []
    return [float(arr.GetValue(k)) for k in range(arr.GetNumberOfValues())]


def reason_index_of(reason: str) -> int:
    """Scalar index of a terminus reason in :data:`TERMINUS_REASONS`.

    An unknown reason maps to the last index rather than raising: a reason added
    to the tracer must not crash the viewer, it must show up as a colour the
    operator notices.

    Args:
        reason: One of :data:`TERMINUS_REASONS`.

    Returns:
        Index into :data:`TERMINUS_REASONS`.
    """
    try:
        return TERMINUS_REASONS.index(reason)
    except ValueError:
        return len(TERMINUS_REASONS) - 1


@dataclass(frozen=True)
class SeedsScene:
    """The Step 2 checkpoint scene: boundary, inner ring, seeds, offsets.

    Attributes:
        boundary: The original boundary as a closed polyline.
        inner: The offset, smoothed ring as a closed polyline.
        seeds: The seed points as a point cloud (glyph them in the viewer).
        offsets: One line per seed, from its parent boundary point to the seed,
            so the inward step is visible as a direction, not inferred.
        n_seeds: Seed count, for the summary line.
        n_segments: Boundary segments, for the summary line.
        offset_text: The offset in words, for the summary line.
    """

    boundary: vtkPolyData
    inner: vtkPolyData
    seeds: vtkPolyData
    offsets: vtkPolyData
    n_seeds: int = 0
    n_segments: int = 0
    offset_text: str = ""

    def summary(self) -> str:
        """One-line description for the viewer's card."""
        return (
            f"{self.n_seeds} seeds on {self.n_segments} segments "
            f"(offset {self.offset_text})"
        )


@dataclass(frozen=True)
class PathsScene:
    """The Step 3 checkpoint scene: the gradient-path bundle.

    Attributes:
        paths: All paths in one polydata, with the terminus reason and seed
            index as point-data arrays so the viewer can colour by reason.
        terminus: The terminus points as a point cloud, one per path.
        table: Per-path rows (terminus position, reason, length, distance from
            the nucleus) for the viewer's table.
        reason_counts: Paths per terminus reason, all reasons present.
        n_paths: Path count.
    """

    paths: vtkPolyData
    terminus: vtkPolyData
    table: tuple[dict[str, Any], ...] = ()
    reason_counts: Mapping[str, int] = field(default_factory=dict)
    n_paths: int = 0

    def summary(self) -> str:
        """One-line description for the viewer's card."""
        parts = [f"{k}: {v}" for k, v in self.reason_counts.items() if v]
        joined = ", ".join(parts) if parts else "no paths"
        return f"{self.n_paths} paths ({joined})"


def build_seeds_scene(seed_set: SeedSet) -> SeedsScene:
    """Build the Step 2 scene from a :class:`SeedSet`.

    Four datasets, all in world coordinates:

    * the ORIGINAL boundary (the reference the operator asked to compare
      against),
    * the inner smoothed ring the seeds sit on,
    * the seeds as a point cloud,
    * one offset vector per seed, from the boundary point it came from to the
      seed itself. The vector is what makes the inward step legible; a ring of
      dots next to a ring of dots is not.

    Args:
        seed_set: The seeds, with their boundary geometry attached.

    Returns:
        The :class:`SeedsScene`.
    """
    boundary = polyline_cells(
        vtkPolyData(), [seed_set.boundary_positions()], close=True
    )
    # The inner curve is drawn as arcs: the full closed ring when the pinch
    # rule dropped nothing, open runs at each pinch otherwise.
    inner = polyline_cells(
        vtkPolyData(),
        list(seed_set.inner_arc_positions()),
        close=seed_set.inner_arcs_closed,
    )

    seeds = vtkPolyData()
    positions = seed_set.positions()
    seeds.SetPoints(_points_from(positions))
    seeds.SetVerts(_vert_cells(int(positions.shape[0])))
    seg = np.array([s.segment_index for s in seed_set.seeds], dtype=np.float64)
    if seg.size:
        _point_array(seeds, "segment_index", seg)
        _set_active_scalars(seeds, "segment_index")

    # Offset vectors: boundary sample -> seed. A seed's parent is the resampled
    # boundary point it was offset from, which its (segment, index-in-segment)
    # pair names exactly: the generators lay seeds out in ring order, so
    # parent = segment_index * n_seeds_per_segment + index_in_segment. The
    # plain index-alignment seed j <-> boundary[j] broke when the pinch rule
    # started dropping seeds -- a dropped seed shifts every later seed's
    # parent by one. Deriving the parent from arc_length would be lossy: it is
    # recorded at the ring's ORIGINAL node, so several consecutive seeds share
    # one value and their vectors would all start at the same point.
    boundary_pts = np.asarray(seed_set.boundary_positions(), dtype=np.float64).reshape(
        -1, 3
    )
    pairs: list[NDArray[np.float64]] = []
    for seed in seed_set.seeds:
        parent_idx = (
            seed.segment_index * seed_set.n_seeds_per_segment + seed.index_in_segment
        )
        parent = (
            boundary_pts[parent_idx]
            if 0 <= parent_idx < boundary_pts.shape[0]
            else np.asarray(seed.position, dtype=np.float64)
        )
        pairs.append(np.vstack([parent, np.asarray(seed.position, dtype=np.float64)]))
    offsets = polyline_cells(vtkPolyData(), pairs)

    return SeedsScene(
        boundary=boundary,
        inner=inner,
        seeds=seeds,
        offsets=offsets,
        n_seeds=seed_set.n_seeds,
        n_segments=seed_set.n_segments,
        offset_text=(
            f"{seed_set.offset_spacings:g} spacings = {seed_set.offset_distance:.4f} A"
        ),
    )


def build_paths_scene(
    path_set: PathSet,
    nucleus: Sequence[float] = (0.0, 0.0, 0.0),
) -> PathsScene:
    """Build the Step 3 scene: every path in one polydata, coloured by reason.

    All paths share a single ``vtkPolyData`` with one polyline cell per path,
    which keeps the actor count at one regardless of seed count. The terminus
    reason is carried as point data (numeric index for the lookup table, string
    for the readout) repeated along each path, so the viewer colours a whole
    path by how it ended.

    Args:
        path_set: The traced paths.
        nucleus: Atom centre, used for the table's distance column.

    Returns:
        The :class:`PathsScene`.
    """
    chains: list[NDArray[np.float64]] = []
    indices: list[float] = []
    labels: list[str] = []
    seed_ids: list[float] = []
    terminus_rows: list[tuple[float, float, float]] = []
    terminus_indices: list[float] = []
    for path in path_set.paths:
        pts = np.asarray(path.points, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            continue
        chains.append(pts)
        indices.extend([float(reason_index_of(path.reason))] * pts.shape[0])
        labels.extend([path.reason] * pts.shape[0])
        seed_ids.extend([float(path.seed_index)] * pts.shape[0])
        term = np.asarray(path.terminus, dtype=np.float64)
        terminus_rows.append((float(term[0]), float(term[1]), float(term[2])))
        terminus_indices.append(float(reason_index_of(path.reason)))

    poly = polyline_cells(vtkPolyData(), chains)
    if chains:
        _point_array(poly, REASON_INDEX_ARRAY, np.asarray(indices))
        _string_array(poly, REASON_ARRAY, labels)
        _point_array(poly, SEED_INDEX_ARRAY, np.asarray(seed_ids))
        # Colour by terminus: the index is the active scalar, so a viewer with
        # a lookup table on "automatic" colours the bundle by how each path
        # ended without being told which array to use.
        _set_active_scalars(poly, REASON_INDEX_ARRAY)

    terms = np.asarray(terminus_rows, dtype=np.float64).reshape(-1, 3)
    term_poly = vtkPolyData()
    term_poly.SetPoints(_points_from(terms))
    term_poly.SetVerts(_vert_cells(int(terms.shape[0])))
    if terms.shape[0]:
        _point_array(
            term_poly,
            REASON_INDEX_ARRAY,
            np.asarray(terminus_indices, dtype=np.float64),
        )
        _set_active_scalars(term_poly, REASON_INDEX_ARRAY)

    return PathsScene(
        paths=poly,
        terminus=term_poly,
        table=path_table(path_set, nucleus=nucleus),
        reason_counts=path_set.reason_counts(),
        n_paths=path_set.n_paths,
    )


def path_table(
    path_set: PathSet,
    nucleus: Sequence[float] = (0.0, 0.0, 0.0),
    paths: tuple[GradientPath, ...] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Per-path rows for the viewer's table.

    The plan asks for "terminus position, reason, length, distance from
    nucleus". Distance from the nucleus is the number that tells the operator
    whether a path stopped at the atom (a good wedge wall) or leaked out to a
    neighbour, so it is computed here rather than left to the viewer.

    Args:
        path_set: The paths (used when ``paths`` is None).
        nucleus: Atom centre, world units.
        paths: Override the set's paths, for a filtered subset.

    Returns:
        One dict per path with ``seed_index``, ``reason``, ``length``,
        ``n_steps``, ``start_value``, ``end_value``, ``terminus`` and
        ``distance_from_nucleus``.
    """
    rows: list[dict[str, Any]] = []
    centre = np.asarray(nucleus, dtype=np.float64)
    for path in paths if paths is not None else path_set.paths:
        term = np.asarray(path.terminus, dtype=np.float64)
        rows.append(
            {
                "seed_index": path.seed_index,
                "reason": path.reason,
                "length": float(path.length),
                "n_steps": int(path.n_steps),
                "start_value": float(path.start_value),
                "end_value": float(path.end_value),
                "terminus": (float(term[0]), float(term[1]), float(term[2])),
                "distance_from_nucleus": float(np.linalg.norm(term - centre)),
            }
        )
    return tuple(rows)


def summary_lines(scene: SeedsScene | PathsScene) -> tuple[str, ...]:
    """Human-readable summary lines for either scene.

    Kept as a function of the scene (not of the seed set / path set) so the
    viewer's card has one call for both modes.

    Args:
        scene: Either scene.

    Returns:
        One line per fact, ending with the scene's own summary.
    """
    return (scene.summary(),)
