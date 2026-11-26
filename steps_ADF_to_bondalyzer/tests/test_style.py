"""Tests for :mod:`boxviewer.style`."""

from __future__ import annotations

from boxviewer.style import (
    BALL_AND_STICK_SCALE,
    BOND_CUTOFF_FACTOR,
    COVALENT_RADII,
    CPK_COLORS,
    DEFAULT_COLOR,
    get_covalent_radius,
    get_cpk_color,
)


def test_radii_table_matches_trame_viewer_convention() -> None:
    """Key elements carry the Cordero values the big viewer uses."""
    assert COVALENT_RADII["H"] == 0.31
    assert COVALENT_RADII["C"] == 0.76
    assert COVALENT_RADII["B"] == 0.84
    assert BALL_AND_STICK_SCALE == 1.05
    assert BOND_CUTOFF_FACTOR == 1.15


def test_get_covalent_radius_lookup_is_case_insensitive() -> None:
    """``c``, ``C`` and ``cl`` resolve like the canonical spellings."""
    assert get_covalent_radius("C") == 0.76
    assert get_covalent_radius("c") == 0.76
    assert get_covalent_radius("cl") == 1.02
    assert get_covalent_radius("Pd") == 1.39


def test_get_covalent_radius_default_for_unknown() -> None:
    """Unknown symbols fall back, and the caller can override the fallback."""
    assert get_covalent_radius("Xx") == 0.75
    assert get_covalent_radius("Xx", default=1.0) == 1.0


def test_cpk_colors_are_0_255_rgb_triples() -> None:
    """Every palette entry is a 3-tuple in range."""
    for symbol, color in CPK_COLORS.items():
        assert len(color) == 3, symbol
        assert all(0 <= channel <= 255 for channel in color), symbol


def test_get_cpk_color_lookup() -> None:
    """CPK colors resolve case-insensitively with a gray default."""
    assert get_cpk_color("H") == (255, 255, 255)
    assert get_cpk_color("h") == (255, 255, 255)
    assert get_cpk_color("cl") == CPK_COLORS["Cl"]
    assert get_cpk_color("Xx") == DEFAULT_COLOR


def test_carbon_is_dark_and_hydrogen_white() -> None:
    """The two elements of every organic test file read correctly."""
    assert get_cpk_color("C")[0] < 128  # dark gray
    assert get_cpk_color("H") == (255, 255, 255)
