"""Grid-spacing and grid-point calculations for BoxViewer."""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = [
    "calculate_grid",
    "calculate_grid_for_spacing",
    "parse_grid_spacing",
]


def parse_grid_spacing(value: object) -> float:
    """Parse a manually entered positive finite grid spacing.

    Args:
        value: Spacing entered in the numeric field, in the box length units.

    Returns:
        The parsed spacing.

    Raises:
        ValueError: If the value is not finite and positive.
        TypeError: If ``value`` is not numeric or a numeric string.
    """
    if isinstance(value, bool):
        raise TypeError("grid spacing must be a number or numeric string")
    if not isinstance(value, (int, float, str)):
        raise TypeError("grid spacing must be a number or numeric string")
    try:
        spacing = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("enter a positive spacing") from exc
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("enter a positive finite spacing")
    return spacing


def calculate_grid(
    lengths: Sequence[float], x_divisions: int
) -> tuple[float, tuple[int, int, int]]:
    """Calculate isotropic grid spacing and per-axis grid point counts.

    The x-axis count is the requested division count. The y and z counts are
    rounded up so each box edge is covered at the same spacing.

    Args:
        lengths: Positive box edge lengths ``(x, y, z)``.
        x_divisions: Positive integer number of x-axis grid divisions.

    Returns:
        A pair containing grid spacing ``D`` and grid point counts
        ``(x, y, z)``.

    Raises:
        ValueError: If lengths are missing, non-finite, or non-positive, or if
            ``x_divisions`` is not a positive integer.
    """
    if len(lengths) != 3:
        raise ValueError("box lengths must contain exactly three values")
    if any(not math.isfinite(length) or length <= 0.0 for length in lengths):
        raise ValueError("box lengths must be finite and positive")
    if (
        isinstance(x_divisions, bool)
        or not isinstance(x_divisions, int)
        or x_divisions <= 0
    ):
        raise ValueError("x divisions must be a positive integer")

    spacing = lengths[0] / x_divisions
    y_count = math.ceil(lengths[1] / spacing)
    z_count = math.ceil(lengths[2] / spacing)
    return spacing, (x_divisions, y_count, z_count)


def calculate_grid_for_spacing(
    lengths: Sequence[float], spacing: float
) -> tuple[float, tuple[int, int, int]]:
    """Calculate all three grid counts for a manually selected spacing.

    Args:
        lengths: Positive box edge lengths ``(x, y, z)``.
        spacing: Positive grid spacing in the same units as ``lengths``.

    Returns:
        A pair containing ``spacing`` and point counts
        ``(ceil(x / spacing), ceil(y / spacing), ceil(z / spacing))``.

    Raises:
        ValueError: If lengths are missing, non-finite, or non-positive, or if
            ``spacing`` is not finite and positive.
    """
    if len(lengths) != 3:
        raise ValueError("box lengths must contain exactly three values")
    if any(not math.isfinite(length) or length <= 0.0 for length in lengths):
        raise ValueError("box lengths must be finite and positive")
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("grid spacing must be finite and positive")

    ratios = tuple(length / spacing for length in lengths)
    if any(not math.isfinite(ratio) for ratio in ratios):
        raise ValueError("grid spacing is too small to represent point counts")
    counts = tuple(math.ceil(ratio) for ratio in ratios)
    return spacing, (counts[0], counts[1], counts[2])
