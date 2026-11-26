"""Shared numeric aliases for the boxmaker package."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["Matrix", "Vec3", "Vector", "as_tuple3", "as_vector"]

#: A 3x3 real matrix (rows are usually basis vectors).
Matrix = NDArray[np.float64]

#: A length-3 real vector.
Vector = NDArray[np.float64]

#: A plain 3-tuple of floats, used where value equality and hashing matter.
Vec3 = tuple[float, float, float]


def as_vector(values: object) -> Vector:
    """Return ``values`` as a writable length-3 float64 vector.

    Args:
        values: Anything convertible to three floats (sequence, ndarray).

    Returns:
        A new ``(3,)`` ``numpy.ndarray`` of dtype ``float64``.

    Raises:
        ValueError: If ``values`` does not hold exactly three numbers.
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"expected 3 numbers, got {arr.size}: {values!r}")
    return arr.astype(np.float64, copy=True)


def as_tuple3(values: Sequence[float] | Vector) -> Vec3:
    """Return ``values`` as a plain ``(float, float, float)`` tuple.

    Raises:
        ValueError: If ``values`` does not hold exactly three numbers.
    """
    arr = as_vector(values)
    return (float(arr[0]), float(arr[1]), float(arr[2]))
