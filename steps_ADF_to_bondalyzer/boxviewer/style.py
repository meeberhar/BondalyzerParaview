"""Display constants for the BoxViewer: radii, colors, sizes.

Mirrors the dictionary-driven style of ``BondalyzerParaView/trame_viewer.py``:
covalent radii (Cordero et al., Dalton Trans. 2008, 2832-2838), CPK element
colors, and the ball-and-stick scale factor, all as module-level data.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "BALL_AND_STICK_SCALE",
    "BOND_CUTOFF_FACTOR",
    "BOND_TUBE_RADIUS",
    "BOX_COLOR",
    "BOX_TUBE_RADIUS",
    "COVALENT_RADII",
    "CPK_COLORS",
    "DEFAULT_COLOR",
    "OUTLINE_COLOR",
    "OUTLINE_SCALE",
    "get_covalent_radius",
    "get_cpk_color",
]

# ---------------------------------------------------------------------------
# Covalent radii in angstroms (Cordero et al., Dalton Trans. 2008, 2832-2838),
# copied from BondalyzerParaView/trame_viewer.py so the two viewers agree.
# ---------------------------------------------------------------------------
COVALENT_RADII: Final[dict[str, float]] = {
    # Period 1
    "H": 0.31,
    "He": 0.28,
    # Period 2
    "Li": 1.28,
    "Be": 0.96,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Ne": 0.58,
    # Period 3
    "Na": 1.66,
    "Mg": 1.41,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Ar": 1.06,
    # Period 4
    "K": 2.03,
    "Ca": 1.76,
    "Sc": 1.70,
    "Ti": 1.60,
    "V": 1.53,
    "Cr": 1.39,
    "Mn": 1.39,
    "Fe": 1.32,
    "Co": 1.26,
    "Ni": 1.24,
    "Cu": 1.32,
    "Zn": 1.22,
    "Ga": 1.22,
    "Ge": 1.20,
    "As": 1.19,
    "Se": 1.20,
    "Br": 1.20,
    "Kr": 1.16,
    # Period 5
    "Rb": 2.20,
    "Sr": 1.95,
    "Y": 1.90,
    "Zr": 1.75,
    "Nb": 1.64,
    "Mo": 1.54,
    "Tc": 1.47,
    "Ru": 1.46,
    "Rh": 1.42,
    "Pd": 1.39,
    "Ag": 1.45,
    "Cd": 1.44,
    "In": 1.42,
    "Sn": 1.39,
    "Sb": 1.39,
    "Te": 1.38,
    "I": 1.39,
    "Xe": 1.40,
    # Period 6 & lanthanides
    "Cs": 2.44,
    "Ba": 2.15,
    "La": 2.07,
    "Ce": 2.04,
    "Pr": 2.03,
    "Nd": 2.01,
    "Pm": 1.99,
    "Sm": 1.98,
    "Eu": 1.98,
    "Gd": 1.96,
    "Tb": 1.94,
    "Dy": 1.92,
    "Ho": 1.92,
    "Er": 1.89,
    "Tm": 1.90,
    "Yb": 1.87,
    "Lu": 1.87,
    "Hf": 1.75,
    "Ta": 1.70,
    "W": 1.62,
    "Re": 1.51,
    "Os": 1.44,
    "Ir": 1.41,
    "Pt": 1.36,
    "Au": 1.36,
    "Hg": 1.32,
    "Tl": 1.45,
    "Pb": 1.46,
    "Bi": 1.48,
    "Po": 1.40,
    "At": 1.50,
    "Rn": 1.50,
    # Period 7 & actinides
    "Fr": 2.60,
    "Ra": 2.21,
    "Ac": 2.15,
    "Th": 2.06,
    "Pa": 2.00,
    "U": 1.96,
    "Np": 1.90,
    "Pu": 1.87,
    "Am": 1.80,
    "Cm": 1.69,
}

#: Fallback radius for elements missing from the table.
DEFAULT_RADIUS: Final[float] = 0.75

# ---------------------------------------------------------------------------
# CPK element colors as 0-255 RGB tuples (normalized on use, like the
# RGBColor arrays trame_viewer reads from .vtm blocks).
# ---------------------------------------------------------------------------
CPK_COLORS: Final[dict[str, tuple[int, int, int]]] = {
    "H": (255, 255, 255),
    "B": (255, 205, 155),
    "C": (90, 90, 90),
    "N": (45, 90, 240),
    "O": (255, 50, 50),
    "F": (140, 220, 90),
    "P": (255, 130, 30),
    "S": (230, 210, 60),
    "Cl": (60, 200, 60),
    "Br": (165, 90, 40),
    "I": (145, 70, 190),
    "Si": (240, 200, 160),
    "Li": (200, 120, 255),
    "Na": (170, 90, 240),
    "K": (140, 80, 220),
    "Mg": (130, 210, 0),
    "Ca": (60, 200, 120),
    "Fe": (230, 120, 40),
    "Pd": (0, 150, 140),
    "Pt": (230, 230, 235),
    "Au": (255, 215, 0),
    "Ag": (200, 200, 210),
    "Cu": (200, 130, 90),
    "Zn": (120, 160, 180),
    "Al": (160, 175, 190),
    "He": (110, 240, 255),
    "Ne": (180, 240, 255),
    "Ar": (125, 225, 255),
    "X": (200, 200, 200),  # ghost atom
}

#: Color for elements without a CPK entry.
DEFAULT_COLOR: Final[tuple[int, int, int]] = (180, 180, 180)

#: Standard ball-and-stick scale on covalent radii (trame_viewer convention).
BALL_AND_STICK_SCALE: Final[float] = 1.05

#: Bond detection cutoff: bonded if d < factor * (rA + rB).
BOND_CUTOFF_FACTOR: Final[float] = 1.15

#: Subset emphasis: outline sphere is this multiple of the atom sphere.
OUTLINE_SCALE: Final[float] = 1.15

#: Tube radii in angstroms. Bond tubes are 75% of their former diameter.
BOND_TUBE_RADIUS: Final[float] = 0.09
BOX_TUBE_RADIUS: Final[float] = 0.035

#: Box edges (orange) and subset outlines (cyan), as 0-1 RGB.
BOX_COLOR: Final[tuple[float, float, float]] = (1.0, 0.65, 0.0)
OUTLINE_COLOR: Final[tuple[float, float, float]] = (0.0, 0.9, 0.9)

#: Bond tube color, 0-1 RGB.
BOND_COLOR: Final[tuple[float, float, float]] = (0.55, 0.55, 0.58)


def get_covalent_radius(element_symbol: str, default: float = DEFAULT_RADIUS) -> float:
    """Return the covalent radius of ``element_symbol`` in angstroms.

    Args:
        element_symbol: Element symbol, any casing (``"c"``, ``"Cl"``).
        default: Value returned for unknown symbols.

    Returns:
        The Cordero covalent radius, or ``default``.
    """
    key = element_symbol.strip().capitalize()
    radius = COVALENT_RADII.get(key)
    if radius is None:
        radius = COVALENT_RADII.get(element_symbol.strip().upper(), default)
    return radius


def get_cpk_color(
    element_symbol: str,
) -> tuple[int, int, int]:
    """Return the CPK color of ``element_symbol`` as a 0-255 RGB tuple.

    Args:
        element_symbol: Element symbol, any casing.

    Returns:
        The CPK color, or :data:`DEFAULT_COLOR` for unknown symbols.
    """
    key = element_symbol.strip().capitalize()
    color = CPK_COLORS.get(key)
    if color is None:
        color = CPK_COLORS.get(element_symbol.strip().upper(), DEFAULT_COLOR)
    return color
