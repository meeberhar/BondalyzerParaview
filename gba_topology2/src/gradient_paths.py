"""Gradient Paths: integrate the 3D density gradient from basin seeds to their termini.

Why this module exists
----------------------
A basin's true 3D wedge is the bundle of gradient paths that fills it: every
point of the basin flows, uphill in the density, to the nucleus the basin
belongs to. The legacy
``BondalyzerParaView.plt_gba_to_vtm.build_pyramidal_wedge_polydata`` builds the
straight-sided approximation of that bundle -- a triangle fan from the patch
boundary to the nucleus. This module computes the real thing, by integrating
``+grad rho`` through the 3D density captured in the ``.plt``.

The seeds come from :mod:`gba_topology2.src.wedge_seeds`, which steps them
INSIDE the basin boundary. That step is not cosmetic: the boundary is the
separatrix, and a path started on a separatrix ends at the saddle the
separatrix passes through. The tests in ``tests/test_gradient_paths.py`` prove
both halves of that claim on analytic fields, with no ``.plt`` involved.

What a path records, and why
----------------------------
Every path carries its **terminus reason**. The reason is the verification data
the operator reads at the Step 3 checkpoint -- geometry alone cannot tell a
path that found its nucleus from one that ran off the edge of the grid:

``critical_point``
  ``|grad|`` fell below the floor. The path found a critical point. Which one
  -- the basin's own attractor, or a saddle it leaked to -- is a question of
  WHERE it stopped, answered by :func:`nearest_critical_point`.
``max_length`` / ``max_steps``
  The budget ran out. The path is unfinished, not wrong.
``out_of_bounds``
  The path left the volume. Almost always a sign the seeds are on the far side
  of the basin, so the flow carried them out.
``degenerate``
  A non-finite value appeared. The integrator stopped rather than propagate a
  NaN into the scene.

Pure module: numpy and the standard library only. The Tecplot reader is
imported lazily inside :func:`load_zone0_field`, so the integrator, the grid
field and every test run without VTK and without a dataset.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DEFAULT_GRADIENT_FLOOR",
    "DEFAULT_MAX_STEPS",
    "MAX_STEP_HALVINGS",
    "TERMINUS_CRITICAL_POINT",
    "TERMINUS_DEGENERATE",
    "TERMINUS_MAX_LENGTH",
    "TERMINUS_MAX_STEPS",
    "TERMINUS_OUT_OF_BOUNDS",
    "TERMINUS_REASONS",
    "GradientPath",
    "GriddedField",
    "PathSet",
    "RegularGridField",
    "RotatedGridField",
    "ScalarField",
    "load_zone0_field",
    "nearest_critical_point",
    "path_set_from_dict",
    "path_set_to_dict",
    "path_to_dict",
    "resolve_zone0_field",
    "trace_gradient_path",
    "trace_gradient_paths",
]

#: A point in 3D, as a plain tuple so it is JSON-safe without a converter.
Point = tuple[float, float, float]

#: The path stopped because the gradient vanished: it reached a critical point.
TERMINUS_CRITICAL_POINT = "critical_point"

#: The path stopped because its arc-length budget ran out.
TERMINUS_MAX_LENGTH = "max_length"

#: The path stopped because its step budget ran out.
TERMINUS_MAX_STEPS = "max_steps"

#: The path stopped because it left the volume.
TERMINUS_OUT_OF_BOUNDS = "out_of_bounds"

#: The path stopped because the field returned a non-finite value.
TERMINUS_DEGENERATE = "degenerate"

#: Every reason a path can end, for the viewer's colour-by-reason mapping.
TERMINUS_REASONS: tuple[str, ...] = (
    TERMINUS_CRITICAL_POINT,
    TERMINUS_MAX_LENGTH,
    TERMINUS_MAX_STEPS,
    TERMINUS_OUT_OF_BOUNDS,
    TERMINUS_DEGENERATE,
)

#: Fraction of the grid spacing a single RK4 step covers. One step per pitch
#: resolves the field's own resolution and no finer: the data cannot express
#: structure below a cell, and a smaller step buys cost, not detail.
DEFAULT_STEP_FRACTION = 1.0

#: ``|grad|`` below which a path is declared to have reached a critical point.
#: Relative to the field's own gradient scale -- see
#: :attr:`TraceBudget.gradient_floor`.
DEFAULT_GRADIENT_FLOOR = 1e-6

#: Hard ceiling on steps per path, so a pathological field cannot hang the
#: viewer. Generous: a path that needs this many steps has already failed.
DEFAULT_MAX_STEPS = 100_000

#: Times a step may be halved before the path is declared to have arrived. 60
#: halvings is 2**-60 of the nominal step, far below double precision, so
#: reaching the ceiling means the point cannot move at all.
MAX_STEP_HALVINGS = 60


class ScalarField(Protocol):
    """A scalar field with an analytic-quality gradient.

    The integrator's only requirement on a field. Keeping it a protocol means
    the physics tests supply a closed-form Gaussian and never touch a file,
    while the viewer supplies a :class:`RegularGridField` built from Zone 0.
    """

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        """Density and its gradient at one point.

        Args:
            point: The query point, 3 coordinates, world units.

        Returns:
            ``(value, gradient)``, the gradient a length-3 array in the same
            units as ``value`` per unit length.
        """
        ...


class GriddedField(Protocol):
    """:class:`ScalarField` plus the grid geometry a budget is scaled from.

    The extra members exist only so :meth:`TraceBudget.for_field` can size a
    step from the spacing, a max length from the bounds, and a gradient floor
    from the field's own gradient magnitudes. Both grid fields satisfy it.
    They are declared as properties because both implement them that way.
    """

    @property
    def name(self) -> str:
        """The array's name, for the viewer's provenance line."""
        ...

    @property
    def min_spacing(self) -> float:
        """Smallest grid spacing, the step the integrator scales from."""
        ...

    @property
    def bounds(self) -> tuple[Point, Point]:
        """``(min_corner, max_corner)`` of the grid, world units."""
        ...

    @property
    def gradient(self) -> NDArray[np.float64]:
        """Node gradients, for measuring the field's own gradient scale."""
        ...

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        """Density and its gradient at one point."""
        ...


@dataclass(frozen=True)
class RegularGridField:
    """A uniform 3D grid of scalar values, interpolated trilinearly.

    The gradient is computed ONCE at the nodes by central differences and then
    interpolated with the same weights as the value. That matters: taking the
    gradient of the interpolated value would make it piecewise-constant per
    cell, and an integrator stepping across a cell boundary would see the
    direction jump discontinuously -- the classic source of zig-zag streamlines.

    Attributes:
        origin: Grid corner at index ``(0, 0, 0)``, world units.
        spacing: ``(dx, dy, dz)``, world units per cell. All positive.
        dims: ``(nx, ny, nz)``, node counts per axis. Each at least 2.
        values: ``(nz, ny, nx)`` node values, Tecplot's ``[k, j, i]`` order.
        gradient: ``(nz, ny, nx, 3)`` node gradients, ``[..., i]`` axis order.
        name: The array's name, for the viewer's provenance line.
    """

    origin: Point
    spacing: tuple[float, float, float]
    dims: tuple[int, int, int]
    values: NDArray[np.float64]
    gradient: NDArray[np.float64]
    name: str = ""

    @classmethod
    def from_grid(
        cls,
        origin: Sequence[float],
        spacing: Sequence[float],
        values: NDArray[np.float64],
        name: str = "",
    ) -> RegularGridField:
        """Build a field from a uniform grid of node values.

        Args:
            origin: ``(x0, y0, z0)`` of node ``(0, 0, 0)``.
            spacing: ``(dx, dy, dz)``; each must be positive.
            values: ``(nz, ny, nx)`` node values.
            name: Label for the field.

        Returns:
            The field, with the node gradients computed.

        Raises:
            ValueError: ``values`` is not 3D with at least 2 nodes per axis,
                a spacing is not positive, or the shapes do not agree.
        """
        vals = np.asarray(values, dtype=np.float64)
        if vals.ndim != 3:
            raise ValueError(f"values must be (nz, ny, nx), got shape {vals.shape}")
        if min(vals.shape) < 2:
            raise ValueError(
                f"every axis needs at least 2 nodes, got shape {vals.shape}"
            )
        sp = tuple(float(s) for s in spacing)
        if len(sp) != 3 or any(s <= 0.0 for s in sp):
            raise ValueError(f"spacing must be 3 positive numbers, got {spacing!r}")
        org = tuple(float(v) for v in origin)
        if len(org) != 3:
            raise ValueError(f"origin must be 3 numbers, got {origin!r}")
        nz, ny, nx = vals.shape
        # np.gradient takes (z, y, x) spacings in axis order and returns the
        # derivatives in that same order.
        gz, gy, gx = np.gradient(vals, sp[2], sp[1], sp[0], edge_order=2)
        grad = np.stack((gx, gy, gz), axis=-1)
        return cls(
            origin=(org[0], org[1], org[2]),
            spacing=(sp[0], sp[1], sp[2]),
            dims=(nx, ny, nz),
            values=vals,
            gradient=grad,
            name=name,
        )

    @property
    def bounds(self) -> tuple[Point, Point]:
        """``(min_corner, max_corner)`` of the grid, world units."""
        nx, ny, nz = self.dims
        dx, dy, dz = self.spacing
        lo = self.origin
        hi = (
            lo[0] + (nx - 1) * dx,
            lo[1] + (ny - 1) * dy,
            lo[2] + (nz - 1) * dz,
        )
        return lo, hi

    @property
    def min_spacing(self) -> float:
        """Smallest axis spacing, the step the integrator scales from."""
        return min(self.spacing)

    def contains(self, point: Sequence[float]) -> bool:
        """True when ``point`` is inside the grid, inclusive of the faces."""
        lo, hi = self.bounds
        return all(lo[a] - 1e-12 <= float(point[a]) <= hi[a] + 1e-12 for a in range(3))

    def _weights(
        self, point: Sequence[float]
    ) -> tuple[tuple[int, int, int], NDArray[np.float64]] | None:
        """Lower cell index and the trilinear weights for one point.

        Args:
            point: The query point, world units.

        Returns:
            ``((i0, j0, k0), (tx, ty, tz))``, or ``None`` when the point is
            outside the grid or has a non-finite coordinate. A NaN is reported
            as "outside" rather than raised: an integrator that has run off the
            end of a volume produces NaN, and the caller's job is to turn that
            into a terminus reason.
        """
        nx, ny, nz = self.dims
        lo, hi = self.bounds
        idx: list[int] = []
        frac: list[float] = []
        for a, (n, axis_hi) in enumerate(zip((nx, ny, nz), (hi[0], hi[1], hi[2]))):
            x = float(point[a])
            if not math.isfinite(x):
                return None
            if x < lo[a] - 1e-12 or x > axis_hi + 1e-12:
                return None
            f = (x - lo[a]) / self.spacing[a]
            i = min(int(f), n - 2)
            t = min(max(f - i, 0.0), 1.0)
            idx.append(i)
            frac.append(t)
        return (idx[0], idx[1], idx[2]), np.array(frac, dtype=np.float64)

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        """Trilinear value and interpolated node gradient at one point.

        Args:
            point: The query point, world units.

        Returns:
            ``(value, gradient)``. Both are ``nan`` when the point is outside
            the grid, which the integrator turns into
            :data:`TERMINUS_OUT_OF_BOUNDS`.
        """
        got = self._weights(point)
        if got is None:
            return math.nan, np.full(3, math.nan)
        (i0, j0, k0), (tx, ty, tz) = got
        nx, ny, nz = self.dims
        i1, j1, k1 = min(i0 + 1, nx - 1), min(j0 + 1, ny - 1), min(k0 + 1, nz - 1)
        value = 0.0
        grad = np.zeros(3, dtype=np.float64)
        for di, wx in ((0, 1.0 - tx), (1, tx)):
            for dj, wy in ((0, 1.0 - ty), (1, ty)):
                for dk, wz in ((0, 1.0 - tz), (1, tz)):
                    ww = wx * wy * wz
                    if ww == 0.0:
                        continue
                    i = i0 if di == 0 else i1
                    j = j0 if dj == 0 else j1
                    k = k0 if dk == 0 else k1
                    value += ww * self.values[k, j, i]
                    grad += ww * self.gradient[k, j, i]
        return float(value), grad

    @classmethod
    def from_zone0(
        cls,
        plt_path: str,
        array_name: str,
        *,
        tolerance: float = 1e-4,
    ) -> RegularGridField:
        """Build a field from Zone 0 of a Tecplot binary ``.plt``.

        Zone 0 is the full 3D volume (``ZoneType: FullVolumeZone``), the same
        zone ``BondalyzerParaView/plt_zone0_to_vtk.py`` converts to ``.vts``.
        Reading it directly yields numpy arrays and skips VTK entirely, which
        keeps the integrator's data path dependency-free.

        Args:
            plt_path: Path to the ``.plt``.
            array_name: The point-data array to trace, e.g.
                ``"Electron Density"``.
            tolerance: How much the grid may deviate from axis-aligned and
                uniformly spaced before it is refused.

        Returns:
            The field.

        Raises:
            FileNotFoundError: The ``.plt`` is absent.
            KeyError: The file has no such array.
            ValueError: Zone 0 is not an ordered, axis-aligned, uniformly
                spaced grid. A curvilinear volume needs a different
                interpolation and is refused rather than silently mangled.
        """
        data = _parse_zone0(plt_path)
        zone = data["zone"]
        nx, ny, nz = int(zone["imax"]), int(zone["jmax"]), int(zone["kmax"])
        if nx < 2 or ny < 2 or nz < 2:
            raise ValueError(
                f"Zone 0 is {nx}x{ny}x{nz}; a 3D volume needs at least 2 per axis"
            )
        var_names = [str(v) for v in data["var_names"]]
        var_data = data["variables_data"]
        lower = [v.strip().lower() for v in var_names]
        try:
            xi, yi, zi = lower.index("x"), lower.index("y"), lower.index("z")
        except ValueError as exc:
            raise KeyError("Zone 0 has no X/Y/Z coordinate variables") from exc
        coords = [
            np.asarray(var_data[var_names[a]], dtype=np.float64) for a in (xi, yi, zi)
        ]
        # Tecplot ordered grid: I varies fastest, then J, then K.
        grids = [c.reshape((nz, ny, nx)) for c in coords]
        x1 = grids[0][0, 0, :]
        y1 = grids[1][0, :, 0]
        z1 = grids[2][:, 0, 0]
        for g, line, axis in zip(grids, (x1, y1, z1), "xyz", strict=True):
            full = np.zeros_like(g)
            if axis == "x":
                full = np.broadcast_to(line[None, None, :], g.shape)
            elif axis == "y":
                full = np.broadcast_to(line[None, :, None], g.shape)
            else:
                full = np.broadcast_to(line[:, None, None], g.shape)
            if float(np.max(np.abs(g - full))) > tolerance:
                raise ValueError(
                    f"Zone 0 is not axis-aligned along {axis}; this reader "
                    "handles uniform Cartesian volumes only"
                )
        spacing = []
        for line in (x1, y1, z1):
            d = np.diff(line)
            if float(np.max(d)) <= 0.0:
                raise ValueError("Zone 0 has a non-positive axis spacing")
            if float(np.max(d) - np.min(d)) > tolerance:
                raise ValueError(
                    "Zone 0 is not uniformly spaced; this reader needs a uniform grid"
                )
            spacing.append(float(np.mean(d)))
        if array_name not in var_data:
            raise KeyError(
                f"Zone 0 has no array {array_name!r}. Available: "
                + ", ".join(repr(v) for v in var_names[3:] if v not in ("X", "Y", "Z"))
            )
        values = np.asarray(var_data[array_name], dtype=np.float64).reshape(
            (nz, ny, nx)
        )
        return cls.from_grid(
            (float(x1[0]), float(y1[0]), float(z1[0])),
            spacing,
            values,
            name=array_name,
        )


@dataclass(frozen=True)
class RotatedGridField:
    """A uniform 3D grid whose axes are rotated in world space.

    Every rotated crystal dataset in the project (all of the ``Pd*.plt``
    volumes) stores Zone 0 as a lattice that is uniform and orthogonal but NOT
    axis-aligned -- ``Pd_06_10K.plt`` is rotated 45 deg about z. Tracing
    gradient paths through those volumes needs a field that samples that
    lattice, and reading it as an axis-aligned box would sample the wrong
    points entirely.

    The lattice is the affine map ``world(i, j, k) = origin + i*vi + j*vj +
    k*vk``. Sampling inverts it: a world point is expressed in lattice
    coordinates, and the same trilinear weights as :class:`RegularGridField`
    interpolate value and node gradient. The node gradients are differentiated
    along the LATTICE axes and rotated into world frame, so the integrator
    still steps in world coordinates.

    Attributes:
        origin: World position of lattice node ``(0, 0, 0)``.
        axes: ``(vi, vj, vk)``, the lattice step vectors in world units.
        dims: ``(nx, ny, nz)``, node counts per lattice axis.
        values: ``(nz, ny, nx)`` node values, Tecplot's ``[k, j, i]`` order.
        gradient: ``(nz, ny, nx, 3)`` node gradients in WORLD components.
        name: The array's name, for the viewer's provenance line.
    """

    origin: Point
    axes: tuple[Point, Point, Point]
    dims: tuple[int, int, int]
    values: NDArray[np.float64]
    gradient: NDArray[np.float64]
    name: str = ""

    @classmethod
    def from_lattice(
        cls,
        origin: Sequence[float],
        axes: Sequence[Sequence[float]] | NDArray[np.float64],
        values: NDArray[np.float64],
        name: str = "",
        *,
        orthogonality_tol: float = 1e-3,
    ) -> RotatedGridField:
        """Build a field from a rotated uniform lattice.

        Args:
            origin: World position of node ``(0, 0, 0)``.
            axes: ``(vi, vj, vk)`` step vectors, world units.
            values: ``(nz, ny, nx)`` node values.
            name: Label for the field.
            orthogonality_tol: Largest allowed absolute off-diagonal of the
                normalised axis Gram matrix. The trilinear weights and the
                central differences are only meaningful on an orthogonal
                lattice, so a skewed one is refused rather than sampled wrong.

        Returns:
            The field, with node gradients rotated into world frame.

        Raises:
            ValueError: ``values`` is not 3D with at least 2 nodes per axis,
                an axis is degenerate, the axes are not orthogonal to within
                ``orthogonality_tol``, or the shapes do not agree.
        """
        vals = np.asarray(values, dtype=np.float64)
        if vals.ndim != 3:
            raise ValueError(f"values must be (nz, ny, nx), got shape {vals.shape}")
        if min(vals.shape) < 2:
            raise ValueError(
                f"every axis needs at least 2 nodes, got shape {vals.shape}"
            )
        A = np.asarray(axes, dtype=np.float64)
        if A.shape != (3, 3) or not bool(np.all(np.isfinite(A))):
            raise ValueError(f"axes must be 3 finite vectors, got {axes!r}")
        lengths = np.linalg.norm(A, axis=1)
        if bool(np.any(lengths <= 0.0)):
            raise ValueError(f"every lattice axis must be non-degenerate, got {axes!r}")
        unit = A / lengths[:, None]
        gram = unit @ unit.T
        off = gram - np.diag(np.diag(gram))
        if float(np.max(np.abs(off))) > orthogonality_tol:
            raise ValueError(
                "lattice axes are not orthogonal (max off-diagonal "
                f"{float(np.max(np.abs(off))):.3e} > {orthogonality_tol:.1e}); "
                "a skewed lattice needs a different interpolation"
            )
        org = tuple(float(v) for v in origin)
        if len(org) != 3:
            raise ValueError(f"origin must be 3 numbers, got {origin!r}")
        nz, ny, nx = vals.shape
        # ``np.gradient`` takes (axis0, axis1, axis2) spacings and returns the
        # derivatives in that SAME axis order. ``values`` is [k, j, i], so axis
        # 0 is k, axis 1 is j, axis 2 is i.
        #
        # The central difference along a lattice axis gives d/di = grad .
        # unit_vi, so the lattice-frame components are ``world @ unit.T`` and
        # inverting that relation recovers the WORLD gradient the integrator
        # steps along.
        gk, gj, gi = np.gradient(vals, lengths[2], lengths[1], lengths[0], edge_order=2)
        lattice = np.stack((gi, gj, gk), axis=-1)
        world = lattice @ np.linalg.inv(unit.T)
        return cls(
            origin=(org[0], org[1], org[2]),
            axes=(
                (A[0, 0], A[0, 1], A[0, 2]),
                (A[1, 0], A[1, 1], A[1, 2]),
                (A[2, 0], A[2, 1], A[2, 2]),
            ),
            dims=(nx, ny, nz),
            values=vals,
            gradient=world,
            name=name,
        )

    @classmethod
    def from_zone0(
        cls,
        plt_path: str,
        array_name: str,
        *,
        uniformity_tol: float = 1e-3,
        orthogonality_tol: float = 1e-3,
    ) -> RotatedGridField:
        """Build a field from Zone 0 of a ``.plt``, accepting a rotated lattice.

        Accepts what :meth:`RegularGridField.from_zone0` refuses: a volume
        whose grid is rotated in world space, which is the shape every rotated
        crystal dataset has. The lattice is read from the corner step vectors
        and checked against the whole coordinate array, so a curvilinear
        volume -- where the step vectors vary across the grid -- is refused
        rather than approximated.

        Args:
            plt_path: Path to the ``.plt``.
            array_name: The point-data array to trace, e.g.
                ``"Electron Density (condensed)"``.
            uniformity_tol: Largest allowed deviation of any node from the
                affine lattice, in world units.
            orthogonality_tol: Passed to :meth:`from_lattice`.

        Returns:
            The field.

        Raises:
            FileNotFoundError: The ``.plt`` is absent.
            KeyError: The file has no such array, or no X/Y/Z coordinates.
            ValueError: Zone 0 is not an ordered, uniform, orthogonal lattice,
                or a coordinate axis is degenerate.
        """
        data = _parse_zone0(plt_path)
        zone = data["zone"]
        nx, ny, nz = int(zone["imax"]), int(zone["jmax"]), int(zone["kmax"])
        if nx < 2 or ny < 2 or nz < 2:
            raise ValueError(
                f"Zone 0 is {nx}x{ny}x{nz}; a 3D volume needs at least 2 per axis"
            )
        var_names = [str(v) for v in data["var_names"]]
        var_data = data["variables_data"]
        lower = [v.strip().lower() for v in var_names]
        try:
            xi, yi, zi = lower.index("x"), lower.index("y"), lower.index("z")
        except ValueError as exc:
            raise KeyError("Zone 0 has no X/Y/Z coordinate variables") from exc
        # Tecplot ordered grid: I varies fastest, then J, then K.
        points = np.stack(
            [
                np.asarray(var_data[var_names[a]], dtype=np.float64).reshape(
                    (nz, ny, nx)
                )
                for a in (xi, yi, zi)
            ],
            axis=-1,
        )
        origin = points[0, 0, 0]
        axes = np.stack(
            (
                points[0, 0, 1] - origin,
                points[0, 1, 0] - origin,
                points[1, 0, 0] - origin,
            )
        )
        # Verify the corner step vectors describe the WHOLE grid: an affine
        # lattice reproduces every node, a curvilinear one does not.
        ii = np.arange(nx)[None, None, :, None]
        jj = np.arange(ny)[None, :, None, None]
        kk = np.arange(nz)[:, None, None, None]
        model = origin + ii * axes[0] + jj * axes[1] + kk * axes[2]
        err = float(np.max(np.linalg.norm(model - points, axis=-1)))
        if err > uniformity_tol:
            raise ValueError(
                f"Zone 0 is not a uniform lattice (max node deviation {err:.3e} "
                f"> {uniformity_tol:.1e}); this reader needs an affine grid"
            )
        if array_name not in var_data:
            raise KeyError(
                f"Zone 0 has no array {array_name!r}. Available: "
                + ", ".join(repr(v) for v in var_names[3:] if v not in ("X", "Y", "Z"))
            )
        values = np.asarray(var_data[array_name], dtype=np.float64).reshape(
            (nz, ny, nx)
        )
        return cls.from_lattice(
            origin, axes, values, name=array_name, orthogonality_tol=orthogonality_tol
        )

    @property
    def bounds(self) -> tuple[Point, Point]:
        """``(min_corner, max_corner)`` of the lattice's world bounding box."""
        nx, ny, nz = self.dims
        corners = np.array(
            [
                self.origin
                + i * np.array(self.axes[0])
                + j * np.array(self.axes[1])
                + k * np.array(self.axes[2])
                for i in (0, nx - 1)
                for j in (0, ny - 1)
                for k in (0, nz - 1)
            ]
        )
        lo = corners.min(axis=0)
        hi = corners.max(axis=0)
        return (float(lo[0]), float(lo[1]), float(lo[2])), (
            float(hi[0]),
            float(hi[1]),
            float(hi[2]),
        )

    @property
    def min_spacing(self) -> float:
        """Smallest lattice step, the step the integrator scales from."""
        return float(min(float(np.linalg.norm(a)) for a in self.axes))

    def contains(self, point: Sequence[float]) -> bool:
        """True when ``point`` maps inside the lattice, inclusive of the faces."""
        f = self._lattice_coords(point)
        if f is None:
            return False
        return bool(
            np.all(f >= -1e-9) and np.all(f <= np.array(self.dims) - 1.0 + 1e-9)
        )

    def _lattice_coords(self, point: Sequence[float]) -> NDArray[np.float64] | None:
        """Fractional lattice coordinates ``(i, j, k)`` of a world point.

        Returns:
            ``(3,)`` fractional indices, or ``None`` for a non-finite point.
        """
        p = np.asarray(point, dtype=np.float64)
        if p.shape != (3,) or not bool(np.all(np.isfinite(p))):
            return None
        A = np.array(self.axes, dtype=np.float64)
        # world - origin = c . axes, with axes as ROWS, so solve c = solve(A^T).
        return np.linalg.solve(A.T, p - np.asarray(self.origin, dtype=np.float64))

    def value_and_gradient(
        self, point: Sequence[float]
    ) -> tuple[float, NDArray[np.float64]]:
        """Trilinear value and interpolated node gradient at one point.

        Args:
            point: The query point, world units.

        Returns:
            ``(value, gradient)`` in world components. Both are ``nan`` when
            the point maps outside the lattice, which the integrator turns into
            :data:`TERMINUS_OUT_OF_BOUNDS`.
        """
        f = self._lattice_coords(point)
        if f is None:
            return math.nan, np.full(3, math.nan)
        nx, ny, nz = self.dims
        idx: list[int] = []
        frac: list[float] = []
        for a, n in enumerate((nx, ny, nz)):
            if f[a] < -1e-9 or f[a] > n - 1.0 + 1e-9:
                return math.nan, np.full(3, math.nan)
            i = min(max(int(f[a]), 0), n - 2)
            idx.append(i)
            frac.append(min(max(float(f[a]) - i, 0.0), 1.0))
        i0, j0, k0 = idx
        tx, ty, tz = frac
        i1, j1, k1 = min(i0 + 1, nx - 1), min(j0 + 1, ny - 1), min(k0 + 1, nz - 1)
        value = 0.0
        grad = np.zeros(3, dtype=np.float64)
        for di, wx in ((0, 1.0 - tx), (1, tx)):
            for dj, wy in ((0, 1.0 - ty), (1, ty)):
                for dk, wz in ((0, 1.0 - tz), (1, tz)):
                    ww = wx * wy * wz
                    if ww == 0.0:
                        continue
                    i = i0 if di == 0 else i1
                    j = j0 if dj == 0 else j1
                    k = k0 if dk == 0 else k1
                    value += ww * self.values[k, j, i]
                    grad += ww * self.gradient[k, j, i]
        return float(value), grad


def _parse_zone0(plt_path: str) -> dict[str, Any]:
    """Parse Zone 0 of a ``.plt`` through the project's existing reader.

    Imported lazily: ``BondalyzerParaView`` is a legacy tree, and pulling it in
    at module scope would make every pure test depend on it.

    Args:
        plt_path: The file to read.

    Returns:
        The reader's dict: ``zone``, ``var_names``, ``variables_data``.

    Raises:
        FileNotFoundError: The file does not exist.
    """
    from BondalyzerParaView.plt_zone0_to_vtk import parse_tecplot_zone0

    return parse_tecplot_zone0(plt_path)


def zone0_array_names(plt_path: str) -> tuple[str, ...]:
    """Names of the point-data arrays Zone 0 carries.

    Args:
        plt_path: The ``.plt`` to inspect.

    Returns:
        The variable names after the X/Y/Z coordinates, in file order, for the
        viewer's field dropdown.
    """
    data = _parse_zone0(plt_path)
    names = [str(v) for v in data["var_names"]]
    return tuple(n for n in names[3:] if n.strip().lower() not in ("x", "y", "z"))


def resolve_zone0_field(selected: str, available: Sequence[str]) -> str:
    """Which Zone 0 array to trace: always the electron (charge) density.

    The wedge gradient paths are always the gradient paths of the charge
    density (``grad rho``). The viewer's ``selected_field`` dropdown is a
    sphere-surface selector (which chooses the field whose basin boundary the
    seeds sit on, such as ``V`` or curvedness), and must never redirect the
    3D volume trace onto another field. ``selected`` is accepted for API
    compatibility and ignored.

    Args:
        selected: Ignored (kept for caller compatibility).
        available: Zone 0 array names, from :func:`zone0_array_names`.

    Returns:
        ``"Electron Density"`` when present, else ``"Electron Density
        (condensed)"``, else the first array ``available`` carries.

    Raises:
        ValueError: ``available`` is empty -- the volume carries no field.
    """
    del selected
    names = [str(n) for n in available]
    if not names:
        raise ValueError("Zone 0 carries no point-data arrays to trace")
    for candidate in ("Electron Density", "Electron Density (condensed)"):
        if candidate in names:
            return candidate
    return names[0]


def load_zone0_field(plt_path: str, array_name: str) -> GriddedField:
    """Load Zone 0 of a ``.plt`` as a traceable field, rotated lattice included.

    Every dataset in the project is one of two shapes: an axis-aligned uniform
    volume (the molecules) or a rotated uniform lattice (the Pd crystals). The
    axis-aligned reader refuses the second with a clear ``ValueError``, so the
    loader tries it first and falls through to the lattice reader.

    Args:
        plt_path: The ``.plt`` to read.
        array_name: The point-data array, from :func:`resolve_zone0_field`.

    Returns:
        The field, ready for :func:`trace_gradient_paths`.

    Raises:
        FileNotFoundError: The ``.plt`` is absent.
        KeyError: The volume has no such array.
        ValueError: Zone 0 is neither an axis-aligned uniform grid nor an
            orthogonal uniform lattice.
    """
    try:
        return RegularGridField.from_zone0(plt_path, array_name)
    except ValueError:
        return RotatedGridField.from_zone0(plt_path, array_name)


@dataclass(frozen=True)
class TraceBudget:
    """Limits that end a path, and the scales that define arrival.

    The step is ADAPTIVE, and that is not an optimisation -- it is what makes a
    path terminate. Integrating the unit field ``grad/|grad|`` at a fixed step
    marches straight through a critical point and orbits it, because the flow
    has no length scale near a sink. Scaling the step by ``|grad| /
    gradient_scale`` makes the step shrink as the path approaches, so the path
    converges and the floor is reachable. A path far from any critical point
    keeps the full step, so the cost is paid only where the geometry needs it.

    Attributes:
        step: Maximum arc length per RK4 step, world units.
        max_length: Total arc length a path may travel.
        max_steps: Hard step ceiling.
        gradient_floor: ``|grad|`` below which the path has arrived.
        gradient_scale: The field's own gradient magnitude, the denominator of
            the step scaling. See :meth:`for_field`.
        min_step_fraction: Below this fraction of ``step`` the path has
            converged and is declared to have arrived.
        direction: ``+1`` ascends to the nucleus (the atomic basin); ``-1``
            descends, which is how a bond path is traced.
    """

    step: float = 0.01
    max_length: float = 10.0
    max_steps: int = DEFAULT_MAX_STEPS
    gradient_floor: float = DEFAULT_GRADIENT_FLOOR
    gradient_scale: float = 1.0
    min_step_fraction: float = 1e-6
    direction: int = 1

    def __post_init__(self) -> None:
        """Reject a budget that cannot integrate.

        Raises:
            ValueError: ``step``, ``max_length`` or ``gradient_scale`` is not
                positive, ``max_steps`` is below 1, ``gradient_floor`` is
                negative, ``min_step_fraction`` is outside ``(0, 1]``, or
                ``direction`` is not ``+1`` / ``-1``.
        """
        if self.step <= 0.0:
            raise ValueError(f"step must be positive, got {self.step}")
        if self.max_length <= 0.0:
            raise ValueError(f"max_length must be positive, got {self.max_length}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps}")
        if self.gradient_floor < 0.0:
            raise ValueError(
                f"gradient_floor must not be negative, got {self.gradient_floor}"
            )
        if self.gradient_scale <= 0.0:
            raise ValueError(
                f"gradient_scale must be positive, got {self.gradient_scale}"
            )
        if not 0.0 < self.min_step_fraction <= 1.0:
            raise ValueError(
                f"min_step_fraction must be in (0, 1], got {self.min_step_fraction}"
            )
        if self.direction not in (-1, 1):
            raise ValueError(f"direction must be +1 or -1, got {self.direction}")

    @classmethod
    def for_field(
        cls,
        field: GriddedField,
        *,
        step_fraction: float = DEFAULT_STEP_FRACTION,
        max_length: float | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        gradient_floor: float = DEFAULT_GRADIENT_FLOOR,
        direction: int = 1,
    ) -> TraceBudget:
        """Build a budget scaled to one grid's spacing and gradient magnitude.

        The floor is made RELATIVE to the field's own gradient scale. A density
        on the scale of 1e3 and a shape index on the scale of 1e-3 need
        different absolute thresholds, and a single constant would silently
        terminate one and never terminate the other.

        Args:
            field: The grid the paths will run in.
            step_fraction: Step as a fraction of the smallest grid spacing.
            max_length: Total arc length; defaults to the volume's space
                diagonal, which is generous for a basin.
            max_steps: Hard step ceiling.
            gradient_floor: Fraction of the field's median nonzero gradient
                below which a path has arrived at a critical point.
            direction: ``+1`` ascends, ``-1`` descends.

        Returns:
            The budget.

        Raises:
            ValueError: A fraction is not positive, or :class:`TraceBudget`
                rejects the derived numbers.
        """
        if step_fraction <= 0.0:
            raise ValueError(f"step_fraction must be positive, got {step_fraction}")
        if gradient_floor < 0.0:
            raise ValueError(
                f"gradient_floor must not be negative, got {gradient_floor}"
            )
        step = step_fraction * field.min_spacing
        if max_length is None:
            lo, hi = field.bounds
            max_length = math.sqrt(sum((hi[a] - lo[a]) ** 2 for a in range(3)))
        scale = _gradient_scale(field)
        return cls(
            step=step,
            max_length=float(max_length),
            max_steps=int(max_steps),
            gradient_floor=float(gradient_floor) * scale,
            gradient_scale=scale,
            direction=int(direction),
        )


def _gradient_scale(field: GriddedField) -> float:
    """Median nonzero node-gradient magnitude, the field's own gradient scale.

    Args:
        field: The grid to measure.

    Returns:
        The median magnitude, or 1.0 for a constant field (where no path can
        move and the floor is irrelevant).
    """
    mags = np.linalg.norm(field.gradient, axis=-1)
    flat = mags[np.isfinite(mags) & (mags > 0.0)]
    if flat.size == 0:
        return 1.0
    return float(np.median(flat))


@dataclass(frozen=True)
class GradientPath:
    """One integrated gradient path.

    Attributes:
        seed_index: Index of the seed this path started from, so a table can be
            joined against :attr:`wedge_seeds.SeedSet.seeds`.
        points: The polyline, starting at the seed.
        terminus: Where the path stopped.
        reason: One of :data:`TERMINUS_REASONS`.
        length: Arc length travelled, world units.
        n_steps: Integration steps taken.
        start_value: Density at the seed.
        end_value: Density at the terminus.
    """

    seed_index: int
    points: tuple[Point, ...]
    terminus: Point
    reason: str
    length: float
    n_steps: int
    start_value: float
    end_value: float

    @property
    def n_points(self) -> int:
        """Number of polyline points."""
        return len(self.points)

    @property
    def reached_critical_point(self) -> bool:
        """True when the path ended on a critical point."""
        return self.reason == TERMINUS_CRITICAL_POINT


@dataclass(frozen=True)
class PathSet:
    """Every path of one basin, with the budget that produced them.

    Attributes:
        paths: The paths, in seed order.
        enclosed_id: The basin the seeds came from.
        field_name: The array that was traced.
        budget: The limits used, recorded so a run is reproducible.
    """

    paths: tuple[GradientPath, ...] = ()
    enclosed_id: str = ""
    field_name: str = ""
    budget: TraceBudget | None = None

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return len(self.paths)

    def reason_counts(self) -> dict[str, int]:
        """Paths per terminus reason, all reasons present.

        Returns:
            ``{reason: count}`` over :data:`TERMINUS_REASONS`, so the viewer's
            summary line cannot omit a reason that happened to be zero.
        """
        counts = dict.fromkeys(TERMINUS_REASONS, 0)
        for p in self.paths:
            counts[p.reason] = counts.get(p.reason, 0) + 1
        return counts

    def polyline(self) -> tuple[tuple[Point, ...], ...]:
        """The paths as polylines, for drawing one actor per path."""
        return tuple(p.points for p in self.paths)


def trace_gradient_path(
    field: ScalarField,
    start: Sequence[float],
    budget: TraceBudget,
    seed_index: int = 0,
) -> GradientPath:
    """Integrate one gradient path from ``start`` to its terminus.

    Classical Runge-Kutta 4 on the NORMALISED gradient, ``dx/ds = grad/|grad|``,
    so the step is a distance: ``budget.step`` is in Angstrom and one budget
    serves fields of any magnitude. Integrating the raw gradient instead would
    tie the step to the density's scale, and a path would crawl in the flat
    regions and leap through the steep ones. The step is then scaled down by
    ``|grad| / gradient_scale`` near a critical point -- see
    :class:`TraceBudget`, whose adaptive step is what lets a path arrive rather
    than orbit the sink.

    Args:
        field: The scalar field to ascend.
        start: The seed position, world units.
        budget: Step size and the limits that end the path.
        seed_index: Label carried onto the result.

    Returns:
        The :class:`GradientPath`, with its terminus reason.
    """
    p0 = (float(start[0]), float(start[1]), float(start[2]))
    v0, g0 = field.value_and_gradient(p0)
    if not math.isfinite(v0) or not bool(np.all(np.isfinite(g0))):
        # The same classification as mid-path: a seed outside the volume is a
        # normal, reportable end (the seeds came from a sphere that need not sit
        # inside the grid), while a NaN INSIDE the volume means the data is
        # broken. Reporting both as "degenerate" hides the first case.
        return GradientPath(
            seed_index=seed_index,
            points=(p0,),
            terminus=p0,
            reason=_nonfinite_reason(field, np.asarray(p0, dtype=np.float64)),
            length=0.0,
            n_steps=0,
            start_value=v0,
            end_value=v0,
        )
    pts: list[Point] = [p0]
    pos = np.asarray(p0, dtype=np.float64)
    length = 0.0
    reason = TERMINUS_MAX_STEPS
    steps = 0
    while steps < budget.max_steps:
        _, g = field.value_and_gradient(tuple(pos))
        if not bool(np.all(np.isfinite(g))):
            reason = _nonfinite_reason(field, pos)
            break
        mag = float(np.linalg.norm(g))
        if mag <= budget.gradient_floor:
            reason = TERMINUS_CRITICAL_POINT
            break
        h = budget.step * min(1.0, mag / budget.gradient_scale)
        nxt, disp, converged = _step_no_overshoot(field, pos, h, budget)
        if converged:
            reason = TERMINUS_CRITICAL_POINT
            break
        if not bool(np.all(np.isfinite(nxt))):
            # The step left the volume. Keep the last point INSIDE: a path that
            # ends on a NaN is a path that draws nothing.
            reason = TERMINUS_OUT_OF_BOUNDS
            break
        _, gn = field.value_and_gradient(tuple(nxt))
        if not bool(np.all(np.isfinite(gn))):
            reason = _nonfinite_reason(field, nxt)
            break
        pos = nxt
        length += disp
        steps += 1
        pts.append((float(pos[0]), float(pos[1]), float(pos[2])))
        if length >= budget.max_length:
            reason = TERMINUS_MAX_LENGTH
            break
    end = pts[-1]
    end_value, _ = field.value_and_gradient(end)
    return GradientPath(
        seed_index=seed_index,
        points=tuple(pts),
        terminus=end,
        reason=reason,
        length=length,
        n_steps=steps,
        start_value=float(v0),
        end_value=float(end_value),
    )


def _nonfinite_reason(field: ScalarField, pos: NDArray[np.float64]) -> str:
    """Classify a point where the field returned no gradient.

    The same NaN means two different things. Outside the volume the field is
    simply undefined -- the path ran out of the data, which is a normal and
    reportable end. Inside the volume it means the data itself is broken.

    Args:
        field: The scalar field.
        pos: The point with no gradient.

    Returns:
        :data:`TERMINUS_OUT_OF_BOUNDS` or :data:`TERMINUS_DEGENERATE`.
    """
    if isinstance(field, RegularGridField | RotatedGridField) and not field.contains(
        tuple(pos)
    ):
        return TERMINUS_OUT_OF_BOUNDS
    return TERMINUS_DEGENERATE


def _rk4_step(
    field: ScalarField, pos: NDArray[np.float64], signed_step: float
) -> NDArray[np.float64]:
    """One RK4 step of the unit gradient field.

    Args:
        field: The scalar field.
        pos: Current position.
        signed_step: Arc length to travel; negative descends.

    Returns:
        The new position, or a NaN vector when the field is unusable.
    """

    def rhs(x: NDArray[np.float64]) -> NDArray[np.float64]:
        _, g = field.value_and_gradient(tuple(x))
        if not bool(np.all(np.isfinite(g))):
            return np.full(3, math.nan)
        n = float(np.linalg.norm(g))
        if n <= 0.0:
            return np.zeros(3)
        return g / n

    h = signed_step
    k1 = rhs(pos)
    k2 = rhs(pos + 0.5 * h * k1)
    k3 = rhs(pos + 0.5 * h * k2)
    k4 = rhs(pos + h * k3)
    out = pos + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return out


def _overshot(
    field: ScalarField,
    pos: NDArray[np.float64],
    nxt: NDArray[np.float64],
    direction: int,
) -> bool:
    """True when a step crossed a critical point instead of approaching one.

    The test is the flow's own direction: a path ascends, so the gradient at
    the new point must still point forward along the travel. If it points
    backward, the step went past the sink and is now climbing back out -- the
    signature of an overshoot, and the reason a fixed step orbits a critical
    point forever instead of arriving.

    A growing ``|grad|`` is NOT used as the signal: on the approach to a
    maximum the gradient legitimately grows (a Gaussian's peaks at one sigma),
    and treating that as an overshoot would stall every path in the steep wall.

    Args:
        field: The scalar field.
        pos: Position before the step.
        nxt: Position after the step.
        direction: ``+1`` ascending, ``-1`` descending.

    Returns:
        True when the step crossed a critical point.
    """
    step = nxt - pos
    if not bool(np.all(np.isfinite(step))) or float(np.linalg.norm(step)) <= 0.0:
        return False
    _, g_new = field.value_and_gradient(tuple(nxt))
    if not bool(np.all(np.isfinite(g_new))):
        return False
    return direction * float(np.dot(g_new, step)) < 0.0


def _step_no_overshoot(
    field: ScalarField,
    pos: NDArray[np.float64],
    step: float,
    budget: TraceBudget,
) -> tuple[NDArray[np.float64], float, bool]:
    """One step, halved until it stops crossing the critical point.

    Near a sink the normalised flow has no length scale, so any fixed step
    overshoots. Halving makes the step smaller than the remaining distance, the
    path converges geometrically, and the arrival test becomes reachable. The
    displacement is the ACTUAL distance moved, not the nominal step: near the
    sink those differ by orders of magnitude, and counting the nominal step
    would report a path that travelled metres to move a micrometre.

    Args:
        field: The scalar field.
        pos: Position to step from.
        step: Nominal arc length for this step, world units.
        budget: Supplies the direction, the convergence floor and the halving
            ceiling.

    Returns:
        ``(new_position, displacement, converged)``. ``converged`` is True when
        the step has been halved below :attr:`TraceBudget.min_step_fraction`,
        which means the point cannot move measurably further: it has arrived.
    """
    h = step * float(budget.direction)
    floor = budget.min_step_fraction * budget.step
    nxt = pos
    disp = 0.0
    for _ in range(MAX_STEP_HALVINGS):
        nxt = _rk4_step(field, pos, h)
        if not bool(np.all(np.isfinite(nxt))):
            return nxt, 0.0, False
        disp = float(np.linalg.norm(nxt - pos))
        if disp <= floor:
            return pos, 0.0, True
        if not _overshot(field, pos, nxt, budget.direction):
            return nxt, disp, False
        h *= 0.5
    # Halved to the limit and still crossing: the point is as close to the
    # critical point as the arithmetic allows, which is arrival.
    return pos, 0.0, True


def trace_gradient_paths(
    field: ScalarField,
    seeds: Sequence[Sequence[float]] | NDArray[np.float64],
    budget: TraceBudget,
    *,
    enclosed_id: str = "",
    field_name: str = "",
) -> PathSet:
    """Integrate one gradient path per seed.

    Args:
        field: The scalar field to ascend.
        seeds: Seed positions, typically :meth:`wedge_seeds.SeedSet.positions`
            (an ``(N, 3)`` array, which is why the annotation admits an array
            and not only a sequence of sequences).
        budget: Step size and limits.
        enclosed_id: The basin label carried onto the set.
        field_name: The array label carried onto the set.

    Returns:
        The :class:`PathSet`, in seed order.
    """
    paths = tuple(
        trace_gradient_path(field, s, budget, seed_index=i) for i, s in enumerate(seeds)
    )
    return PathSet(
        paths=paths,
        enclosed_id=str(enclosed_id),
        field_name=str(field_name),
        budget=budget,
    )


def nearest_critical_point(
    terminus: Sequence[float], cps: Sequence[Any]
) -> tuple[str, float] | None:
    """Which critical point a path ended on, and how close it got.

    The terminus reason says a path found a critical point; this says WHICH,
    which is the difference between a wedge that fills its basin and a path
    that leaked through the separatrix to a saddle.

    Args:
        terminus: The path's end, world units.
        cps: Records with a ``position`` (3-sequence) and an id (``cp_id`` or
            ``id``), duck-typed so a test can pass plain records.

    Returns:
        ``(cp_id, distance)`` for the nearest CP, or ``None`` when ``cps`` is
        empty.
    """
    best: tuple[str, float] | None = None
    t = np.asarray(terminus, dtype=np.float64)
    for cp in cps:
        pos = getattr(cp, "position", None)
        if pos is None:
            continue
        cid = str(getattr(cp, "cp_id", None) or getattr(cp, "id", ""))
        d = float(np.linalg.norm(t - np.asarray(pos, dtype=np.float64)))
        if best is None or d < best[1]:
            best = (cid, d)
    return best


def path_to_dict(path: GradientPath) -> dict[str, Any]:
    """JSON-safe form of one path.

    Args:
        path: The path to serialize.

    Returns:
        A dict ready for ``json.dump``.
    """
    return {
        "seed_index": path.seed_index,
        "points": [list(p) for p in path.points],
        "terminus": list(path.terminus),
        "reason": path.reason,
        "length": path.length,
        "n_steps": path.n_steps,
        "start_value": path.start_value,
        "end_value": path.end_value,
    }


def _path_from_dict(row: dict[str, Any]) -> GradientPath:
    """Rebuild one path from its document.

    Args:
        row: The ``paths`` entry.

    Returns:
        The path.

    Raises:
        ValueError: The record has no points, or an unknown terminus reason.
    """
    pts = row.get("points")
    if not isinstance(pts, list) or not pts:
        raise ValueError("Path record carries no points")
    reason = str(row.get("reason", TERMINUS_MAX_STEPS))
    if reason not in TERMINUS_REASONS:
        raise ValueError(f"Unknown terminus reason {reason!r}")
    return GradientPath(
        seed_index=int(row.get("seed_index", 0)),
        points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts),
        terminus=(
            (
                float(row["terminus"][0]),
                float(row["terminus"][1]),
                float(row["terminus"][2]),
            )
            if row.get("terminus")
            else (float(pts[-1][0]), float(pts[-1][1]), float(pts[-1][2]))
        ),
        reason=reason,
        length=float(row.get("length", 0.0)),
        n_steps=int(row.get("n_steps", 0)),
        start_value=float(row.get("start_value", math.nan)),
        end_value=float(row.get("end_value", math.nan)),
    )


def path_set_to_dict(paths: PathSet) -> dict[str, Any]:
    """Convert a path set to its JSON-safe document.

    Args:
        paths: The set to serialize.

    Returns:
        A dict ready for ``json.dump``, carrying the budget so a scene can be
        reproduced from the file.
    """
    budget = paths.budget
    return {
        "path_schema_version": PATH_SCHEMA_VERSION,
        "tool": "gba_topology2.gradient_paths",
        "enclosed_id": paths.enclosed_id,
        "field_name": paths.field_name,
        "budget": (
            None
            if budget is None
            else {
                "step": budget.step,
                "max_length": budget.max_length,
                "max_steps": budget.max_steps,
                "gradient_floor": budget.gradient_floor,
                "direction": budget.direction,
            }
        ),
        "reason_counts": paths.reason_counts(),
        "paths": [path_to_dict(p) for p in paths.paths],
    }


def path_set_from_dict(doc: Any) -> PathSet:
    """Rebuild a path set from its document.

    Args:
        doc: The document produced by :func:`path_set_to_dict`.

    Returns:
        The path set.

    Raises:
        TypeError: The document is not an object.
        ValueError: The schema version is unknown, or a path record is unusable.
    """
    if not isinstance(doc, dict):
        raise TypeError(f"Path document must be an object, got {type(doc).__name__}")
    version = int(doc.get("path_schema_version", 0))
    if version != PATH_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported path_schema_version {version}; this build reads "
            f"{PATH_SCHEMA_VERSION}"
        )
    raw_budget = doc.get("budget")
    budget = (
        None
        if not raw_budget
        else TraceBudget(
            step=float(raw_budget["step"]),
            max_length=float(raw_budget["max_length"]),
            max_steps=int(raw_budget["max_steps"]),
            gradient_floor=float(raw_budget["gradient_floor"]),
            direction=int(raw_budget["direction"]),
        )
    )
    return PathSet(
        paths=tuple(_path_from_dict(p) for p in doc.get("paths", ())),
        enclosed_id=str(doc.get("enclosed_id", "")),
        field_name=str(doc.get("field_name", "")),
        budget=budget,
    )


#: Schema of a path document. Independent of the overlay and seed schemas:
#: paths are the most derived artifact of the three and are regenerated freely.
PATH_SCHEMA_VERSION = 1
