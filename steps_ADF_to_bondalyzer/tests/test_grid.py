"""Tests for BoxViewer grid spacing and point-count calculations."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from boxviewer.grid import (
    calculate_grid,
    calculate_grid_for_spacing,
    parse_grid_spacing,
)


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


def test_calculate_grid_for_manual_spacing_rounds_up_all_axes() -> None:
    """A manually chosen spacing derives counts for x, y, and z."""
    spacing, counts = calculate_grid_for_spacing((10.1, 4.1, 2.21), 0.1)
    assert spacing == pytest.approx(0.1)
    assert counts == (101, 41, 23)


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


@pytest.mark.parametrize(
    ("lengths", "spacing", "message"),
    [
        ((1.0, 2.0), 0.1, "exactly three"),
        ((1.0, 0.0, 2.0), 0.1, "positive"),
        ((1.0, 2.0, 3.0), 0.0, "spacing"),
        ((1.0, 2.0, 3.0), math.inf, "spacing"),
        ((1.0, 2.0, 3.0), math.ulp(0.0), "too small"),
    ],
)
def test_calculate_grid_for_spacing_rejects_invalid_input(
    lengths: Sequence[float], spacing: float, message: str
) -> None:
    """Manual spacing calculations reject invalid box dimensions and spacing."""
    with pytest.raises(ValueError, match=message):
        calculate_grid_for_spacing(lengths, spacing)


@pytest.mark.parametrize(("value", "expected"), [("0.1", 0.1), (0.25, 0.25)])
def test_parse_grid_spacing_accepts_positive_values(
    value: object, expected: float
) -> None:
    """Manual field values are parsed into positive floating-point spacing."""
    assert parse_grid_spacing(value) == pytest.approx(expected)


@pytest.mark.parametrize("value", ["", "0", "-0.2", "nan", "inf"])
def test_parse_grid_spacing_rejects_invalid_values(value: object) -> None:
    """Manual grid spacing must be finite and positive."""
    with pytest.raises(ValueError, match="positive"):
        parse_grid_spacing(value)


@pytest.mark.parametrize("value", [True, None, []])
def test_parse_grid_spacing_rejects_invalid_types(value: object) -> None:
    """Manual spacing values must be numeric strings or numbers."""
    with pytest.raises(TypeError, match="numeric string"):
        parse_grid_spacing(value)
