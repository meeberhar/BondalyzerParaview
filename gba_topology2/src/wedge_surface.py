"""Wedge Surface: knit adjacent gradient paths into one translucent sheet.

Why this module exists
----------------------
Step 3 draws the outward gradient-path bundle as tubes, and the tubes are the
wedge's SKELETON. The wedge itself is the surface swept between neighbouring
paths: the seeds form a closed ring, so knitting path ``i`` to path ``i+1``
(cyclically) yields a closed cylinder -- the petal wall -- open at the seed
ring and at the trimmed fringe.

Adjacent paths cannot be stitched directly. Each is a polyline integrated
with an ADAPTIVE step, so paths have different point counts, different
lengths, and (once trimmed is not applied) different termini. The knitting is
therefore a common parameterization first:

1. TRIM every path at a fixed arc length from its seed, so the fringe is a
   clean edge at a chosen petal height. A path shorter than the trim keeps
   its own terminus -- the fringe is locally ragged only where a path
   genuinely ended early, which is information, not a defect.
2. RESAMPLE every trimmed path to the same number of rows by arc length, so
   row ``j`` of every path sits at the same fraction of the trim.
3. QUAD-MESH the (n_paths x n_rows) grid: one quad per (adjacent path pair,
   adjacent row pair), cyclic in the path direction, open in the row
   direction. Degenerate quads (zero area, from a repeated early terminus)
   are dropped so the sheet has no slivers.

Pure module: numpy and VTK data objects only -- no renderer, no actor, no
trame -- matching :mod:`gba_topology2.src.wedge_scene`. The viewer owns
appearance; a test counts cells and checks the seam.

Frame contract
--------------
Inherited unchanged: every point is a WORLD coordinate, because the paths
arrive in world coordinates from :mod:`gradient_paths`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

from gba_topology2.src.gradient_paths import GradientPath

__all__ = [
    "DEFAULT_TRIM_FRACTION",
    "SURFACE_COLOR",
    "WedgeSurface",
    "knit_surface",
    "resample_path",
    "trim_path",
]

#: Suggested surface colour for the viewer: a teal that reads as a membrane,
#: not as data. A suggestion, not a decision -- the viewer owns appearance.
SURFACE_COLOR: tuple[float, float, float] = (0.0, 0.65, 0.65)

#: Default trim as a fraction of the shortest path, so the default surface
#: cuts nothing: every path reaches the fringe at its full length.
DEFAULT_TRIM_FRACTION = 1.0

#: Squared edge length below which a quad is a sliver, in world units squared.
_DEGENERATE_EDGE2 = 1e-20


def _polyline_arcs(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Segment lengths of an open polyline, one per segment.

    Args:
        points: ``(n, 3)`` array of world points, ``n >= 2``.

    Returns:
        ``(n - 1,)`` array of segment lengths.
    """
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def trim_path(
    points: Sequence[Sequence[float]] | NDArray[np.float64], trim_length: float
) -> NDArray[np.float64]:
    """Truncate a polyline at an arc length from its first point.

    Args:
        points: The polyline, ``(n, 3)``-compatible, ``n >= 2``.
        trim_length: Arc length from the start to keep. A path shorter than
            the trim (or a non-positive trim) is returned whole.

    Returns:
        The trimmed polyline as an ``(m, 3)`` array; the cut point is
        interpolated on the segment that crosses the trim.

    Raises:
        ValueError: Fewer than two points.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("trim_path: need at least two 3D points")
    if trim_length <= 0.0:
        return pts
    arcs = _polyline_arcs(pts)
    total = float(arcs.sum())
    if total <= trim_length:
        return pts
    starts = np.concatenate(([0.0], np.cumsum(arcs)))
    i = int(np.searchsorted(starts, trim_length, side="right") - 1)
    i = min(max(i, 0), len(pts) - 2)
    frac = 0.0 if arcs[i] <= 0.0 else (trim_length - starts[i]) / arcs[i]
    cut = pts[i] + frac * (pts[i + 1] - pts[i])
    return np.vstack([pts[: i + 1], cut])


def resample_path(
    points: Sequence[Sequence[float]] | NDArray[np.float64],
    n_rows: int,
    span: float | None = None,
) -> NDArray[np.float64]:
    """Resample an open polyline to uniform arc length.

    The row parameterization of the knit: row ``j`` of every path sits at
    ``j / (n_rows - 1)`` of the SPAN, which is what lets a quad between two
    paths be a quad and not a shear. With ``span`` given (the trim length),
    a path shorter than the span has every row past its end clamped ONTO
    its terminus -- the ragged fringe, as repeated rows, which the quad
    builder then drops as slivers.

    Args:
        points: The polyline, ``(n, 3)``-compatible, ``n >= 2``.
        n_rows: Number of output points. Must be at least 2.
        span: Parameterization length. ``None`` means the path's own length
            (a pure uniform resample, endpoints exact).

    Returns:
        ``(n_rows, 3)`` array, equally spaced in arc length up to the path's
        length, then clamped to its terminus.

    Raises:
        ValueError: Fewer than two points, a zero-length path, or
            ``n_rows < 2``.
    """
    if n_rows < 2:
        raise ValueError(f"resample_path: n_rows must be at least 2, got {n_rows}")
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("resample_path: need at least two 3D points")
    arcs = _polyline_arcs(pts)
    total = float(arcs.sum())
    if total <= 0.0:
        raise ValueError("resample_path: path has zero length")
    starts = np.concatenate(([0.0], np.cumsum(arcs)))
    targets = np.linspace(0.0, total if span is None else span, n_rows)
    targets = np.minimum(targets, total)
    idx = np.clip(np.searchsorted(starts, targets, side="right") - 1, 0, len(pts) - 2)
    seg = arcs[idx]
    frac = np.where(
        seg > 0.0, (targets - starts[idx]) / np.where(seg > 0.0, seg, 1.0), 0.0
    )
    frac = np.clip(frac, 0.0, 1.0)
    out = pts[idx] + frac[:, None] * (pts[idx + 1] - pts[idx])
    out[0] = pts[0]
    if span is None:
        out[-1] = pts[-1]
    return out


@dataclass(frozen=True)
class WedgeSurface:
    """The knitted sheet and the parameters that produced it.

    Attributes:
        polydata: The surface: one quad mesh, ``n_cols * (n_rows - 1)``
            cells (minus any dropped slivers), in world coordinates.
        n_rows: Rows per path (the arc-length parameterization).
        n_cols: Paths knitted (the columns of the grid).
        trim_length: The trim that was applied, world units.
        n_dropped: Degenerate quads dropped from the mesh.
    """

    polydata: vtkPolyData
    n_rows: int
    n_cols: int
    trim_length: float
    n_dropped: int = 0

    @property
    def n_cells(self) -> int:
        """Cells actually in the mesh."""
        return int(self.polydata.GetNumberOfCells())

    def summary(self) -> str:
        """One-line description for the viewer's card."""
        dropped = f", {self.n_dropped} sliver(s) dropped" if self.n_dropped else ""
        return (
            f"{self.n_cols}x{self.n_rows} surface, "
            f"trim {self.trim_length:.2f} A{dropped}"
        )


def knit_surface(
    paths: Sequence[GradientPath],
    *,
    trim_length: float,
    n_rows: int = 24,
) -> WedgeSurface:
    """Knit adjacent gradient paths into one closed-sheet polydata.

    Paths are knitted in the order given, cyclically: the last path joins
    the first, because the seeds form a closed ring. The row direction is
    open -- the sheet has a seed-ring edge and a fringe edge.

    Args:
        paths: The paths, in seed order, at least two. Each must carry at
            least two points.
        trim_length: Arc length from each seed to cut at. ``0`` (or a
            negative value) means "no trim": each path runs to its own
            terminus.
        n_rows: Rows per path after resampling.

    Returns:
        The :class:`WedgeSurface`.

    Raises:
        ValueError: Fewer than two paths, a path with fewer than two
            points, ``n_rows < 2``, or a path of zero length.
    """
    if len(paths) < 2:
        raise ValueError(f"knit_surface: need at least two paths, got {len(paths)}")
    grids: list[NDArray[np.float64]] = []
    for k, path in enumerate(paths):
        pts = np.asarray(path.points, dtype=np.float64)
        try:
            trimmed = trim_path(pts, trim_length)
            # Rows are parameterized over the TRIM span, not each path's own
            # length: a path shorter than the trim has every row past its end
            # clamped ONTO its terminus (the ragged fringe as repeated rows),
            # which the quad builder drops as slivers. Parameterizing over
            # each path's own length would spread the short path's rows over
            # its length and shear the sheet: row j would sit at a different
            # height in this column than in its neighbours.
            span = trim_length if trim_length > 0.0 else None
            grids.append(resample_path(trimmed, n_rows, span=span))
        except ValueError as exc:
            raise ValueError(f"knit_surface: path {k}: {exc}") from exc
    grid = np.stack(grids)  # (n_cols, n_rows, 3)
    n_cols, rows = grid.shape[0], grid.shape[1]

    pts_v = vtkPoints()
    flat = grid.reshape(-1, 3)
    for p in flat:
        pts_v.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))

    cells = vtkCellArray()
    n_dropped = 0

    def _quad(a: int, b: int, c: int, d: int) -> None:
        """Insert one quad, dropping zero-area slivers.

        A quad's area is half the cross product of its diagonals, so the
        test drops every zero-area shape: a point quad (both diagonals
        collapse) and a quad collapsed to a line segment (parallel
        diagonals). The line case is the common one: an early terminus
        repeats consecutive ROWS, and the quad between two identical rows
        is a segment. Slivers shade as noise, so they are dropped.
        """
        nonlocal n_dropped
        pa, pb, pc, pd = flat[a], flat[b], flat[c], flat[d]
        d1, d2 = pc - pa, pd - pb
        if float(np.linalg.norm(np.cross(d1, d2))) <= _DEGENERATE_EDGE2:
            n_dropped += 1
            return
        cells.InsertNextCell(4)
        cells.InsertCellPoint(a)
        cells.InsertCellPoint(b)
        cells.InsertCellPoint(c)
        cells.InsertCellPoint(d)

    for i in range(n_cols):
        j = (i + 1) % n_cols
        for r in range(rows - 1):
            base_i, base_j = i * rows, j * rows
            # Winding: (i,r) -> (j,r) -> (j,r+1) -> (i,r+1). Consistent for
            # every cell, so the viewer's normals filter can orient the
            # whole sheet from one pass.
            _quad(base_i + r, base_j + r, base_j + r + 1, base_i + r + 1)

    poly = vtkPolyData()
    poly.SetPoints(pts_v)
    poly.SetPolys(cells)
    poly.Modified()
    return WedgeSurface(
        polydata=poly,
        n_rows=rows,
        n_cols=n_cols,
        trim_length=trim_length,
        n_dropped=n_dropped,
    )
