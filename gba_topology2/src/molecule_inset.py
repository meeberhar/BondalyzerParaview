"""The molecule inset renderer: a ball-and-stick reference view.

The sphere viewer's upper-right inset shows the WHOLE molecule (or the
analysed subset) while the main view shows one atom's sphere. It answers
"where is this wedge pointing, in the molecule?" -- a reference, not an
analysis, so it is drawn from :mod:`molecule_model` data only: CPK-coloured
balls, grey sticks, and one atom picked out.

Visual language (fixed with the operator, Stage 1):

- The atom being analysed wears its full CPK colour; every other atom is
  dimmed grey, so the eye finds the centre of the wedge instantly.
- ``mode="full"`` draws the whole molecule; ``mode="analyzed"`` draws only
  the atoms the analysis reached (and the bonds between them).
- Covalent bonds only -- the ``(vdW)`` contacts are skipped.

The renderer draws the molecule in WORLD coordinates and frames its own
camera on the molecule centroid; the viewer couples the inset camera's
ORIENTATION to the main camera (see :func:`sync_inset_orientation`) so the
inset rotates in lockstep with the main view while keeping its own framing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vtkmodules.vtkFiltersSources import vtkCylinderSource, vtkSphereSource
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkTextActor,
    vtkTextProperty,
)

from gba_topology2.src.molecule_model import Molecule

__all__ = [
    "INSET_VIEWPORT",
    "build_inset_renderer",
    "hex_to_rgb",
    "sync_inset_orientation",
]

#: Normalised viewport of the inset: the upper-right quarter, inset a little.
INSET_VIEWPORT: tuple[float, float, float, float] = (0.74, 0.72, 1.0, 1.0)

#: The grey every non-current atom wears, so the CPK current atom pops.
DIM_GRAY: tuple[float, float, float] = (0.45, 0.45, 0.48)

#: Stick colour: a mid grey that reads against both the dark background and
#: the dimmed balls.
STICK_GRAY: tuple[float, float, float] = (0.62, 0.62, 0.66)

#: Ball radius as a fraction of the shortest covalent bond length.
_BALL_FRACTION = 0.30

#: Stick radius as a fraction of the ball radius.
_STICK_FRACTION = 0.32

#: Fallback ball radius when the molecule has no bonds (a lone atom).
_FALLBACK_BALL_RADIUS = 0.45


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


def _ball(radius: float) -> vtkSphereSource:
    """One sphere source; tessellation tuned for a small inset."""
    src = vtkSphereSource()
    src.SetRadius(radius)
    src.SetThetaResolution(20)
    src.SetPhiResolution(14)
    return src


def _stick(radius: float) -> vtkCylinderSource:
    """A unit-height cylinder source; :func:`_place_stick` positions it."""
    src = vtkCylinderSource()
    src.SetRadius(radius)
    src.SetHeight(1.0)
    src.SetResolution(12)
    return src


def _place_stick(actor: vtkActor, a: np.ndarray, b: np.ndarray) -> None:
    """Position/orient/scale a unit cylinder actor to span ``a`` to ``b``."""
    delta = b - a
    length = float(np.linalg.norm(delta))
    if length <= 0.0:
        actor.SetVisibility(False)
        return
    axis = delta / length
    # VTK cylinders are centred at the origin along +Z, height 1.
    z = np.array([0.0, 0.0, 1.0])
    rot_axis = np.cross(z, axis)
    rot_sin = float(np.linalg.norm(rot_axis))
    rot_cos = float(np.dot(z, axis))
    actor.SetPosition(*((a + b) / 2.0).tolist())
    actor.SetScale(1.0, 1.0, length)
    if rot_sin > 1e-12:
        actor.SetOrientation(
            *(
                (rot_axis / rot_sin) * (np.degrees(np.arctan2(rot_sin, rot_cos)))
            ).tolist()
        )
    elif rot_cos < 0.0:
        actor.SetOrientation(180.0, 0.0, 0.0)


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

    bonds = [b for b in molecule.bonds if b.covalent and b.i in shown and b.j in shown]
    lengths = [
        float(np.linalg.norm(by_number[b.i].position - by_number[b.j].position))
        for b in bonds
    ]
    ball_radius = _BALL_FRACTION * min(lengths) if lengths else _FALLBACK_BALL_RADIUS
    stick_radius = _STICK_FRACTION * ball_radius

    for bond in bonds:
        a = by_number[bond.i].position
        b = by_number[bond.j].position
        stick = _stick(stick_radius)
        actor = vtkActor()
        actor.SetMapper(vtkPolyDataMapper())
        actor.GetMapper().SetInputConnection(stick.GetOutputPort())
        actor.GetProperty().SetColor(*STICK_GRAY)
        _place_stick(
            actor, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        renderer.AddActor(actor)

    for atom in atoms:
        ball = _ball(ball_radius)
        actor = vtkActor()
        actor.SetMapper(vtkPolyDataMapper())
        actor.GetMapper().SetInputConnection(ball.GetOutputPort())
        if atom.atom_number == current_atom:
            actor.GetProperty().SetColor(*hex_to_rgb(atom.color_hex))
            actor.GetProperty().SetAmbient(0.9)
            actor.GetProperty().SetDiffuse(0.6)
        else:
            actor.GetProperty().SetColor(*DIM_GRAY)
        actor.SetPosition(*np.asarray(atom.position, dtype=np.float64).tolist())
        renderer.AddActor(actor)

    center = molecule.center()
    radius = max(molecule.radius(), 1.0)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*center.tolist())
    camera.SetPosition(*(center + np.array([0.0, 0.0, 3.0 * radius])).tolist())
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

    The inset keeps its own focal point (the molecule centroid) and its own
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
