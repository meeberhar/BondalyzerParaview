"""Tests for BoxViewer grid spacing and point-count calculations."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from boxviewer.grid import calculate_grid, parse_grid_divisions


def test_calculate_grid_uses_x_length_for_spacing() -> None:
    """The x divisions determine one common grid spacing."""
    spacing, counts = calculate_grid((12.0, 3.0, 6.0), 120)
    assert spacing == pytest.approx(0.1)
    assert counts == (120, 30, 60)


def test_calculate_grid_ceil_rounds_up_y_and_z_counts() -> None:
    """Non-integral y and z extents round up to cover the full box."""
    spacing, counts = calculate_grid((10.0, 4.1, 2.21), 100)
    assert spacing == pytest.approx(0.1)
    assert counts == (100, 41, 23)


@pytest.mark.parametrize(
    ("lengths", "divisions", "message"),
    [
        ((1.0, 2.0), 50, "exactly three"),
        ((1.0, 0.0, 2.0), 50, "positive"),
        ((1.0, math.inf, 2.0), 50, "finite"),
        ((1.0, 2.0, 3.0), 0, "positive integer"),
        ((1.0, 2.0, 3.0), True, "positive integer"),
    ],
)
def test_calculate_grid_rejects_invalid_input(
    lengths: Sequence[float], divisions: int, message: str
) -> None:
    """Invalid box dimensions and division counts fail explicitly."""
    with pytest.raises(ValueError, match=message):
        calculate_grid(lengths, divisions)


@pytest.mark.parametrize(("value", "expected"), [("120", 120), (50, 50), (300.0, 300)])
def test_parse_grid_divisions_accepts_positive_integers(
    value: object, expected: int
) -> None:
    """Manual field values are parsed into positive integer counts."""
    assert parse_grid_divisions(value) == expected


@pytest.mark.parametrize("value", ["", "0", "-2", "3.5", "nan"])
def test_parse_grid_divisions_rejects_invalid_values(value: object) -> None:
    """Manual grid counts must be positive whole numbers."""
    with pytest.raises(ValueError, match="positive whole number"):
        parse_grid_divisions(value)


@pytest.mark.parametrize("value", [True, None, []])
def test_parse_grid_divisions_rejects_invalid_types(value: object) -> None:
    """Manual grid count values must be numeric strings or numbers."""
    with pytest.raises(TypeError, match="numeric string"):
        parse_grid_divisions(value)
