"""Grid-spacing and grid-point calculations for BoxViewer."""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["calculate_grid", "parse_grid_divisions"]


def parse_grid_divisions(value: object) -> int:
    """Parse a manually entered positive whole-number grid count.

    Args:
        value: Value from the numeric field.

    Returns:
        The parsed positive integer.

    Raises:
        ValueError: If the value is not a finite, positive whole number.
        TypeError: If ``value`` is not numeric or a numeric string.
    """
    if isinstance(value, bool):
        raise TypeError("grid divisions must be a number or numeric string")
    if not isinstance(value, (int, float, str)):
        raise TypeError("grid divisions must be a number or numeric string")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("enter a positive whole number") from exc
    if not math.isfinite(number) or number <= 0.0 or not number.is_integer():
        raise ValueError("enter a positive whole number")
    return int(number)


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
