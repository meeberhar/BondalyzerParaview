"""BoxViewer -- trame 3D view of a molecule and its BoxMaker box.

Modules:

* :mod:`boxviewer.style` -- covalent radii, CPK colors, display constants.
* :mod:`boxviewer.bonds` -- bond list from ``BondOrders`` or geometry.
* :mod:`boxviewer.scene` -- pure-VTK scene builder (headless-testable).
* :mod:`boxviewer.app`   -- trame server and interactive UI.
"""

from __future__ import annotations

from boxviewer.bonds import detect_bonds, parse_bond_orders, resolve_bonds
from boxviewer.scene import SceneActors, build_scene, clear_scene
from boxviewer.style import get_covalent_radius, get_cpk_color

__all__ = [
    "SceneActors",
    "build_scene",
    "clear_scene",
    "detect_bonds",
    "get_covalent_radius",
    "get_cpk_color",
    "parse_bond_orders",
    "resolve_bonds",
]
