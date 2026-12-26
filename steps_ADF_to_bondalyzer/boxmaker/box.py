"""Fit a padded box around a set of atoms in a user-defined orthonormal frame.

The native frame of a ``.run`` file is the right-handed Cartesian ``xyz`` frame
its coordinates are written in.  The box is axis aligned in a *second* frame
built from three user vectors ``v1, v2, v3``, which are normalised to the
unit vectors ``u1, u2, u3``.

The construction, step by step:

1. Normalise ``v1, v2, v3`` and require them to be mutually orthogonal.
2. Express the selected atoms in the new frame (the two frames share an origin,
   so this is a pure rotation)::

       x1_i = r_i . u1,   y1_i = r_i . u2,   z1_i = r_i . u3

3. Take the extrema over the selected atoms: ``x1min..z1max``.
4. Lower-back-left corner in the new frame::

       o = (x1min - pad, y1min - pad, z1min - pad)

   far corner::

       h = (x1max + pad, y1max + pad, z1max + pad)

5. Edge lengths ``L_k = h_k - o_k`` (a span of zero gives ``2 * pad``).
6. Map the corner back to the native frame.  Because ``{u1, u2, u3}`` is
   orthonormal the inverse transform is the transpose::

       origin_xyz = o1*u1 + o2*u2 + o3*u3

7. Report ``origin_xyz`` and ``L1, L2, L3`` in the native length unit.

All stored coordinates are plain :data:`~boxmaker.numeric.Vec3` tuples so the
dataclasses compare and hash by value.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from boxmaker.numeric import Matrix, Vec3, as_tuple3, as_vector
from boxmaker.runfile import Atom

__all__ = [
    "AXIS_NAMES",
    "DEFAULT_ORTHOTOL",
    "Box",
    "BoxGeometryError",
    "Frame",
    "compute_box",
    "make_frame",
]

#: Default tolerance for the mutual-orthogonality test on the frame vectors.
#: 1e-4 accepts hand-typed triples (e.g. a (1,1,1)-family frame typed to six
#: decimals, dot product ~5e-7) while still refusing genuinely skewed frames:
#: a 1e-4 dot product is a 0.0057 deg tilt, ~1e-3 A of corner displacement
#: over a 10 A edge.
DEFAULT_ORTHOTOL: Final[float] = 1e-4

#: Relative tolerance below which a vector norm counts as zero.
_ZERO_NORM: Final[float] = 1e-12

#: The three box-frame axis names, in order.
AXIS_NAMES: Final[tuple[str, str, str]] = ("x1", "y1", "z1")

#: The three input vector names, in order.
_VECTOR_NAMES: Final[tuple[str, str, str]] = ("v1", "v2", "v3")


class BoxGeometryError(ValueError):
    """Raised when the frame vectors cannot define a box."""


@dataclass(frozen=True)
class Frame:
    """An orthonormal basis ``(u1, u2, u3)`` of the box frame.

    Attributes:
        u1: Unit vector along the first box edge, native frame.
        u2: Unit vector along the second box edge, native frame.
        u3: Unit vector along the third box edge, native frame.
        max_offdiag_dot: Largest ``|u_i . u_j|`` for ``i != j``; zero when the
            input was exactly orthogonal.
    """

    u1: Vec3
    u2: Vec3
    u3: Vec3
    max_offdiag_dot: float = 0.0

    @property
    def units(self) -> tuple[Vec3, Vec3, Vec3]:
        """Return ``(u1, u2, u3)`` as a tuple."""
        return (self.u1, self.u2, self.u3)

    @property
    def rows(self) -> Matrix:
        """Return the basis as a ``(3, 3)`` array whose rows are ``u1, u2, u3``.

        Multiplying a native-frame position by this matrix gives its coordinates
        in the box frame.
        """
        return np.vstack([as_vector(unit) for unit in self.units])

    @property
    def is_right_handed(self) -> bool:
        """Return ``True`` when ``(u1, u2, u3)`` is right handed."""
        return bool(np.linalg.det(self.rows) > 0.0)

    def to_frame(self, points: Sequence[object] | Matrix) -> Matrix:
        """Express ``points`` in the box frame.

        Args:
            points: ``(N, 3)`` native-frame coordinates.  A single ``(3,)``
                point is accepted and treated as one row.

        Returns:
            ``(N, 3)`` coordinates ``(x1, y1, z1)`` in the box frame.
        """
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, 3)
        return arr @ self.rows.T

    def to_native(self, point: Sequence[float]) -> Vec3:
        """Map one box-frame coordinate back to the native frame."""
        return as_tuple3(self.rows.T @ as_vector(point))


def make_frame(
    v1: Sequence[float],
    v2: Sequence[float],
    v3: Sequence[float],
    orthotol: float = DEFAULT_ORTHOTOL,
) -> Frame:
    """Normalise three vectors into an orthonormal box frame.

    The vectors are used as given -- they are **not** re-orthogonalised, because
    a non-orthogonal triple means the input does not describe the box that was
    intended, and silently repairing it would hide the mistake.

    Args:
        v1: First edge direction, native frame.
        v2: Second edge direction, native frame.
        v3: Third edge direction, native frame.
        orthotol: Maximum allowed ``|u_i . u_j|`` for ``i != j``.

    Returns:
        The normalised :class:`Frame`.

    Raises:
        BoxGeometryError: If any vector is (numerically) zero, has a non-finite
            component, the vectors are not mutually orthogonal within
            ``orthotol``, or ``orthotol`` is not positive.
    """
    if not orthotol > 0.0:
        raise BoxGeometryError(f"orthotol must be > 0, got {orthotol}")

    units: list[Vec3] = []
    for name, raw in zip(_VECTOR_NAMES, (v1, v2, v3), strict=True):
        vec = as_vector(raw)
        if not np.all(np.isfinite(vec)):
            raise BoxGeometryError(f"{name} contains a non-finite component: {vec}")
        norm = float(np.linalg.norm(vec))
        if norm <= _ZERO_NORM:
            raise BoxGeometryError(
                f"{name} has zero length ({list(vec)}); it cannot define a box edge"
            )
        units.append(as_tuple3(vec / norm))

    vectors = [as_vector(unit) for unit in units]
    worst = 0.0
    worst_pair: tuple[int, int] | None = None
    for i, j in ((0, 1), (0, 2), (1, 2)):
        dot = abs(float(np.dot(vectors[i], vectors[j])))
        if dot > worst:
            worst = dot
            worst_pair = (i, j)
    if worst > orthotol:
        assert worst_pair is not None
        a, b = _VECTOR_NAMES[worst_pair[0]], _VECTOR_NAMES[worst_pair[1]]
        angle = math.degrees(math.acos(min(1.0, worst)))
        raise BoxGeometryError(
            f"{a} and {b} are not orthogonal: |u.u| = {worst:.6g} "
            f"(deviation {90.0 - angle:.6g} deg from 90 deg) exceeds tolerance "
            f"{orthotol:.6g}; supply an orthogonal triple"
        )
    return Frame(u1=units[0], u2=units[1], u3=units[2], max_offdiag_dot=worst)


@dataclass(frozen=True)
class Box:
    """A box fitted to atoms in a :class:`Frame`.

    Attributes:
        origin: Lower-back-left corner in the **native** frame, in the length
            units of the source file.
        lengths: Edge lengths ``(L1, L2, L3)`` along ``u1, u2, u3``.
        frame: The orthonormal frame the box is aligned with.
        origin_local: Lower-back-left corner in the box frame.
        far_local: Upper-right-front corner in the box frame.
        local_min: Per-axis minima of the atoms before padding.
        local_max: Per-axis maxima of the atoms before padding.
        pad: Padding applied to every side.
        atom_indices: 1-based indices of the atoms the box was fitted to.
    """

    origin: Vec3
    lengths: Vec3
    frame: Frame
    origin_local: Vec3
    far_local: Vec3
    local_min: Vec3
    local_max: Vec3
    pad: float
    atom_indices: tuple[int, ...] = ()

    @property
    def local_span(self) -> Vec3:
        """Return the per-axis atom extent ``(dx1, dy1, dz1)`` before padding."""
        return as_tuple3(as_vector(self.local_max) - as_vector(self.local_min))

    @property
    def volume(self) -> float:
        """Return the box volume in the cube of the native length unit."""
        return float(self.lengths[0] * self.lengths[1] * self.lengths[2])

    @property
    def centre(self) -> Vec3:
        """Return the box centre in the native frame."""
        half = as_vector(self.lengths) / 2.0
        return as_tuple3(as_vector(self.origin) + self.frame.rows.T @ half)

    def corners(self) -> Matrix:
        """Return the eight corners in the native frame, ``(8, 3)``.

        Row order is ``(000, 100, 010, 110, 001, 101, 011, 111)`` in units of the
        box frame axes, starting at :attr:`origin_local`.
        """
        offsets = np.array(
            [
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            dtype=np.float64,
        )
        pts = as_vector(self.origin_local) + offsets * as_vector(self.lengths)
        return np.vstack([np.asarray(self.frame.to_native(pt)) for pt in pts])


def compute_box(
    atoms: Sequence[Atom],
    v1: Sequence[float],
    v2: Sequence[float],
    v3: Sequence[float],
    pad: float = 1.0,
    orthotol: float = DEFAULT_ORTHOTOL,
) -> Box:
    """Fit a padded, frame-aligned box around ``atoms``.

    Args:
        atoms: The atoms to enclose.  Their coordinates must share the native
            length unit of the source file.
        v1: First box-edge direction, native frame.
        v2: Second box-edge direction, native frame.
        v3: Third box-edge direction, native frame.
        pad: Empty margin added on every side, same length unit as the atoms.
        orthotol: Orthogonality tolerance for the frame vectors.

    Returns:
        The fitted :class:`Box`.

    Raises:
        BoxGeometryError: If ``atoms`` is empty, ``pad`` is negative or
            non-finite, or the frame vectors are rejected by :func:`make_frame`.
    """
    if len(atoms) == 0:
        raise BoxGeometryError("no atoms supplied; a box needs at least one atom")
    if not math.isfinite(pad):
        raise BoxGeometryError(f"pad must be finite, got {pad}")
    if pad < 0.0:
        raise BoxGeometryError(f"pad must be >= 0, got {pad}")

    frame = make_frame(v1, v2, v3, orthotol=orthotol)
    points = np.vstack([as_vector(atom.xyz) for atom in atoms])
    local = points @ frame.rows.T

    local_min = as_tuple3(local.min(axis=0))
    local_max = as_tuple3(local.max(axis=0))

    origin_local = as_tuple3(as_vector(local_min) - pad)
    far_local = as_tuple3(as_vector(local_max) + pad)
    lengths = as_tuple3(as_vector(far_local) - as_vector(origin_local))

    return Box(
        origin=frame.to_native(origin_local),
        lengths=lengths,
        frame=frame,
        origin_local=origin_local,
        far_local=far_local,
        local_min=local_min,
        local_max=local_max,
        pad=float(pad),
        atom_indices=tuple(sorted(atom.index for atom in atoms)),
    )
