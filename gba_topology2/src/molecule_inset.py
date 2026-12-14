"""The molecule inset renderer: a ball-and-stick reference view.

The sphere viewer's upper-left inset shows the WHOLE molecule (or the
analysed subset) while the main view shows one atom's sphere. It answers
"where is this wedge pointing, in the molecule?" -- a reference, not an
analysis, so it is drawn from :mod:`molecule_model` data only: CPK-coloured
balls, grey sticks, and one atom picked out.

Visual language follows ``BondalyzerParaView/trame_viewer.py``'s molecule
representation: balls use per-element COVALENT RADII scaled by
:data:`BALL_AND_STICK_SCALE`, and every INFERRED BOND (covalent and
``(vdW)`` contacts alike -- the .plt's ``InferredBonds`` zones) is a
cylindrical tube built with ``vtkTubeFilter`` on the two-point segment.

- The atom being analysed is YELLOW, every atom that CAN be analysed is
  WHITE, and the rest are dimmed grey, so the eye finds the centre of the
  wedge and the analysable set instantly.
- ``mode="full"`` draws the whole molecule; ``mode="analyzed"`` draws only
  the atoms the analysis reached (and the bonds between them).

The renderer draws the molecule in WORLD coordinates and frames its own
camera with its focal point on the ATOM BEING ANALYSED; the viewer couples
the inset camera's ORIENTATION to the main camera (see
:func:`sync_inset_orientation`) so the inset rotates in lockstep with the
main view -- about the analysed atom -- while keeping its own framing.
Changing the analysed atom shifts the pivot.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkTubeFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkTextActor,
    vtkTextProperty,
)

from gba_topology2.src.molecule_model import Molecule

__all__ = [
    "BALL_AND_STICK_SCALE",
    "COVALENT_RADII",
    "INSET_VIEWPORT",
    "build_inset_renderer",
    "hex_to_rgb",
    "sync_inset_orientation",
]

#: Normalised viewport of the inset: the upper-left quarter, inset a little.
INSET_VIEWPORT: tuple[float, float, float, float] = (0.0, 0.72, 0.26, 1.0)

#: The grey every non-analysed atom wears, so the white/yellow atoms pop.
DIM_GRAY: tuple[float, float, float] = (0.45, 0.45, 0.48)

#: White: every atom that CAN be analysed.
ANALYZED_WHITE: tuple[float, float, float] = (1.0, 1.0, 1.0)

#: Yellow: the atom currently being analysed.
CURRENT_YELLOW: tuple[float, float, float] = (1.0, 0.85, 0.10)

#: Stick colour: a mid grey that reads against both the dark background and
#: the dimmed balls.
STICK_GRAY: tuple[float, float, float] = (0.62, 0.62, 0.66)

# Covalent radii in Angstroms (Cordero et al., Dalton Trans. 2008), matching
# trame_viewer.py; the inset scales them by BALL_AND_STICK_SCALE for the ball
# radius, exactly as the main viewer's ball-and-stick glyphs do.
COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "He": 0.28,
    "Li": 1.28,
    "Be": 0.96,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Ne": 0.58,
    "Na": 1.66,
    "Mg": 1.41,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Ar": 1.06,
    "K": 2.03,
    "Ca": 1.76,
    "Fe": 1.32,
    "Pd": 1.39,
    "Pt": 1.36,
    "Au": 1.36,
}

#: Ball-and-stick display scale on the covalent radii (trame_viewer.py).
BALL_AND_STICK_SCALE = 1.05

#: Fallback covalent radius for elements the table lacks (trame_viewer.py).
_DEFAULT_COVALENT_RADIUS = 0.75

#: Tube radius for inferred bonds, in Angstroms (trame_viewer.py).
_TUBE_RADIUS = 0.045


def hex_to_rgb(color_hex: str) -> tuple[float, float, float]:
    """Convert a ``"#rrggbb"`` colour to normalised RGB.

    Args:
        color_hex: The colour; anything unparsable becomes white.

    Returns:
        ``(r, g, b)`` in ``[0, 1]``.
    """
    text = color_hex.strip().lstrip("#")
    if len(text) != 6:
        return (1.0, 1.0, 1.0)
    try:
        r, g, b = (int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        return (r, g, b)
    except ValueError:
        return (1.0, 1.0, 1.0)


def ball_radius_for(symbol: str) -> float:
    """Ball radius for an element: covalent radius x the display scale.

    Mirrors trame_viewer.py's ball-and-stick glyph sizing
    (``2.0 * r_cov * BALL_AND_STICK_SCALE`` on a unit-diameter sphere).

    Args:
        symbol: Element symbol, e.g. ``"C"``; unknown symbols use 0.75 A.

    Returns:
        The sphere radius in Angstroms.
    """
    r_cov = COVALENT_RADII.get(symbol.strip(), _DEFAULT_COVALENT_RADIUS)
    return r_cov * BALL_AND_STICK_SCALE


def _ball(radius: float) -> vtkSphereSource:
    """One sphere source; tessellation tuned for a small inset."""
    src = vtkSphereSource()
    src.SetRadius(radius)
    src.SetThetaResolution(20)
    src.SetPhiResolution(14)
    return src


def _bond_tube(a: np.ndarray, b: np.ndarray) -> vtkPolyData:
    """A cylindrical tube spanning ``a`` to ``b`` (trame_viewer.py style).

    Builds the two-point polyline and runs it through ``vtkTubeFilter`` --
    the same construction the main viewer uses for inferred bonds -- so the
    stick is a true round cylinder in world units, immune to the scaling
    distortion a unit-cylinder actor suffers.
    """
    pts = vtkPoints()
    pts.InsertNextPoint(*a.tolist())
    pts.InsertNextPoint(*b.tolist())
    lines = vtkCellArray()
    # This VTK binding's runtime overload is (int, sequence-of-ids); the
    # (int, vtkIdList) form mypy prefers raises TypeError at call time.
    lines.InsertNextCell(np.int64(2), np.array([0, 1], dtype=np.int64))  # type: ignore[call-overload]
    poly = vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(lines)
    tube = vtkTubeFilter()
    tube.SetInputData(poly)
    tube.SetRadius(_TUBE_RADIUS)
    tube.SetNumberOfSides(16)
    tube.CappingOn()
    tube.Update()
    out = vtkPolyData()
    out.ShallowCopy(tube.GetOutput())
    return out


def build_inset_renderer(
    molecule: Molecule,
    current_atom: int | None,
    mode: str = "full",
) -> vtkRenderer:
    """Build the inset renderer for one molecule, current atom, and mode.

    Args:
        molecule: The molecule from :func:`molecule_model.read_molecule`.
        current_atom: The atom being analysed, drawn in its CPK colour;
            ``None`` (or a number the molecule lacks) dims every atom.
        mode: ``"full"`` for the whole molecule, ``"analyzed"`` for the
            analysed subset only.

    Returns:
        A ``vtkRenderer`` with :data:`INSET_VIEWPORT`, its camera framed on
        the molecule. An empty selection yields an empty renderer (the inset
        is simply blank, which is the truth for a file with no Atoms zones).
    """
    renderer = vtkRenderer()
    renderer.SetViewport(*INSET_VIEWPORT)
    renderer.SetBackground(0.10, 0.11, 0.14)
    renderer.SetBackground2(0.16, 0.18, 0.22)
    renderer.SetGradientBackground(True)
    renderer.SetLayer(1)

    by_number = molecule.by_number()
    if mode == "analyzed":
        shown = {a.atom_number for a in molecule.analyzed_atoms}
    else:
        shown = set(by_number)
    if current_atom is not None and current_atom in by_number:
        # The current atom is always visible, even in "analyzed" mode with a
        # molecule whose analysed set is empty (a defensive no-op on real data).
        shown.add(int(current_atom))
    atoms = [a for a in molecule.atoms if a.atom_number in shown]
    if not atoms:
        return renderer

    # Every inferred bond (covalent and vdW contacts) whose endpoints show,
    # matching trame_viewer.py's "Inferred Bonds" representation.
    bonds = [b for b in molecule.bonds if b.i in shown and b.j in shown]

    for bond in bonds:
        a = np.asarray(by_number[bond.i].position, dtype=np.float64)
        b = np.asarray(by_number[bond.j].position, dtype=np.float64)
        actor = vtkActor()
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(_bond_tube(a, b))
        mapper.ScalarVisibilityOff()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*STICK_GRAY)
        actor.GetProperty().SetAmbient(0.35)
        actor.GetProperty().SetDiffuse(0.75)
        actor.GetProperty().SetSpecular(0.4)
        actor.GetProperty().SetSpecularPower(30)
        actor.SetObjectName("inset_stick")
        renderer.AddActor(actor)

    for atom in atoms:
        ball = _ball(ball_radius_for(atom.symbol))
        actor = vtkActor()
        actor.SetMapper(vtkPolyDataMapper())
        actor.GetMapper().SetInputConnection(ball.GetOutputPort())
        if atom.atom_number == current_atom:
            # The atom being analysed: yellow, the viewer's highlight colour.
            actor.GetProperty().SetColor(*CURRENT_YELLOW)
            actor.GetProperty().SetAmbient(0.9)
            actor.GetProperty().SetDiffuse(0.6)
        elif atom.analyzed:
            # Reachable for analysis: white, so the set pops against the dim.
            actor.GetProperty().SetColor(*ANALYZED_WHITE)
        else:
            actor.GetProperty().SetColor(*DIM_GRAY)
        actor.SetPosition(*np.asarray(atom.position, dtype=np.float64).tolist())
        renderer.AddActor(actor)

    # The camera orbits the ATOM BEING ANALYSED, not the molecule centroid:
    # rotating the main view spins the molecule about the highlighted ball,
    # and switching atoms shifts the inset's pivot to the new centre.
    if current_atom is not None and current_atom in by_number:
        pivot = np.asarray(by_number[int(current_atom)].position, dtype=np.float64)
    else:
        pivot = molecule.center()
    radius = max(molecule.radius(), 1.0)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*pivot.tolist())
    camera.SetPosition(*(pivot + np.array([0.0, 0.0, 3.0 * radius])).tolist())
    camera.SetViewUp(0.0, 1.0, 0.0)
    renderer.ResetCameraClippingRange()

    # Current-atom badge: the inset's caption, naming the coloured ball.
    if current_atom is not None and current_atom in by_number:
        badge = vtkTextActor()
        badge.SetInput(by_number[int(current_atom)].label)
        prop = vtkTextProperty()
        prop.SetFontSize(13)
        prop.SetBold(True)
        prop.SetColor(1.0, 1.0, 1.0)
        badge.SetTextProperty(prop)
        badge.SetPosition(8.0, 8.0)  # viewport-local pixels, lower-left
        renderer.AddViewProp(badge)
    return renderer


def sync_inset_orientation(main_camera: Any, inset_camera: Any) -> None:
    """Copy the main camera's ORIENTATION onto the inset camera.

    The inset keeps its own focal point (the analysed atom) and its own
    zoom; only the direction of projection and the view-up are copied, so the
    inset rotates in lockstep with the main view. Called from a
    ``ModifiedEvent`` observer on the main camera.

    Args:
        main_camera: The viewer's ``vtkCamera`` (the one the operator drives).
        inset_camera: The inset renderer's ``vtkCamera``.
    """
    pos = np.asarray(main_camera.GetPosition(), dtype=np.float64)
    focal = np.asarray(main_camera.GetFocalPoint(), dtype=np.float64)
    direction = pos - focal
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:
        return
    inset_focal = np.asarray(inset_camera.GetFocalPoint(), dtype=np.float64)
    inset_pos = np.asarray(inset_camera.GetPosition(), dtype=np.float64)
    distance = float(np.linalg.norm(inset_pos - inset_focal))
    inset_camera.SetPosition(*(inset_focal + (direction / norm) * distance).tolist())
    inset_camera.SetViewUp(*main_camera.GetViewUp())
