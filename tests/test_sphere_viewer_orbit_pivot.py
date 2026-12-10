"""Unit tests for the orbit pivot: the camera must turn about the atom.

The symptom on arwen.plt: orbiting H26 with the trackpad made it swing about a
point far from its sphere, while the other atoms looked fine.

The view streams server-rendered images: the browser forwards mouse events to
the server and the server's ``vtkInteractorStyleTrackballCamera`` does the
rotation, about the camera's **focal point**. The viewer used an argument-free
``vtkRenderer.ResetCamera()``, which frames on the bounds of every visible prop
-- so any overlay far from the atom drags the focal point, and the pivot with
it. Framing on the atom's own bounds keeps the pivot on the nucleus.

Two things this file pins down:

1. The mechanism, by running VTK: with a distant prop visible, a bare reset
   puts the focal point tens of Angstrom from the nucleus and the nucleus
   travels tens of pixels under a trackball drag; atom-scoped framing leaves it
   put.
2. The wiring. The viewer's actions are closures inside ``run_sphere_viewer``,
   which needs a live trame server, so the wiring is checked at source level in
   the idiom the rest of the viewer suite uses.

Why one atom showed the defect and its neighbours did not is scale, not a
special case in the code: the pivot error is shared, but the swing it causes is
large relative to the atom on screen whenever the camera sits close to a small
sphere. H26 has the smallest sphere of the analysed set.
"""

from __future__ import annotations

import ast
import pathlib
import sys

import numpy as np
import pytest
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkCoordinate,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gba_topology2.src.camera_state import frame_camera_on_atom

_VIEWER = REPO_ROOT / "gba_topology2" / "src" / "sphere_viewer.py"

# H26 in arwen.plt: the atom the operator reported, and the one whose sphere
# radius (0.233 A) is the smallest of the analysed set -- the smallest sphere
# is the one whose framing is most easily swamped by an overlay.
NUCLEUS = (2.1873, 4.2641, -0.0018)
RADIUS = 0.233


def _body_src(func_name: str) -> str:
    """Return the source of a function defined inside ``run_sphere_viewer``.

    Args:
        func_name: Name of the function to extract.

    Returns:
        The function's own source text.

    Raises:
        AssertionError: If no function with that name exists.
    """
    src = _VIEWER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return ast.get_source_segment(src, node) or ""
    raise AssertionError(f"{_VIEWER.name} defines no function {func_name!r}")


def _sphere_actor(center: tuple[float, float, float], radius: float) -> vtkActor:
    """Build a low-resolution sphere actor.

    Args:
        center: Sphere centre in world coordinates.
        radius: Sphere radius.

    Returns:
        The actor, ready to add to a renderer.
    """
    source = vtkSphereSource()
    source.SetCenter(*center)
    source.SetRadius(radius)
    source.SetThetaResolution(6)
    source.SetPhiResolution(6)
    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(source.GetOutputPort())
    actor = vtkActor()
    actor.SetMapper(mapper)
    return actor


def _display_position(
    renderer: vtkRenderer, point: tuple[float, float, float]
) -> np.ndarray:
    """Project a world point to display coordinates.

    Args:
        renderer: The renderer providing the transform.
        point: World coordinates.

    Returns:
        The ``(x, y)`` display position in pixels.
    """
    coord = vtkCoordinate()
    coord.SetCoordinateSystemToWorld()
    coord.SetValue(float(point[0]), float(point[1]), float(point[2]))
    x, y = coord.GetComputedDisplayValue(renderer)
    return np.array([x, y], dtype=float)


class _Scene:
    """A render window holding the atom plus one distant overlay prop.

    Attributes:
        renderer: The renderer holding both props.
        render_window: The window, sized 500x500.
        interactor: The interactor the drag is driven through.
        style: The trackball style that owns the camera motion.
    """

    def __init__(self) -> None:
        """Build the scene and do the first render.

        Raises:
            pytest.skip.Exception: If no OpenGL context can be created, so the
                pixel-level assertions are skipped rather than failed on a
                machine with no display.
        """
        self.renderer = vtkRenderer()
        self.renderer.AddActor(_sphere_actor(NUCLEUS, RADIUS))
        self.renderer.AddActor(_sphere_actor((60.0, 60.0, 60.0), 0.1))
        self.render_window = vtkRenderWindow()
        self.render_window.SetSize(500, 500)
        self.render_window.AddRenderer(self.renderer)
        self.interactor = vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.render_window)
        self.style = vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(self.style)
        try:
            self.render_window.Render()
        except Exception as exc:  # pragma: no cover - depends on the machine
            pytest.skip(f"no OpenGL context available for the pivot test: {exc}")

    def drag(self) -> np.ndarray:
        """Rotate the camera with a trackball drag starting off-centre.

        A drag through the window centre is a pure roll, which moves nothing;
        the start point must be off-centre for the orbit to show.

        Returns:
            The nucleus' display position after the drag, in pixels.
        """
        # The style resolves the renderer itself; without this StartRotate
        # bails out and the camera never moves.
        self.style.SetCurrentRenderer(self.renderer)
        self.interactor.SetEventPosition(250, 250)
        self.style.StartRotate()
        self.interactor.SetEventPosition(190, 205)
        self.style.OnMouseMove()
        self.style.EndRotate()
        self.render_window.Render()
        return _display_position(self.renderer, NUCLEUS)


# ---------------------------------------------------------------------------
# The mechanism: framing on the atom puts the orbit centre on the nucleus
# ---------------------------------------------------------------------------


def test_a_bare_reset_puts_the_focal_point_on_the_scene_not_the_atom() -> None:
    """The bug, stated as a fact about VTK.

    ``ResetCamera()`` with no arguments targets every visible prop, and the
    focal point is what the trackball rotates about.
    """
    renderer = vtkRenderer()
    renderer.AddActor(_sphere_actor(NUCLEUS, RADIUS))
    renderer.AddActor(_sphere_actor((60.0, 60.0, 60.0), 0.1))

    renderer.ResetCamera()
    focal = renderer.GetActiveCamera().GetFocalPoint()

    assert max(abs(f - n) for f, n in zip(focal, NUCLEUS)) > 10.0


def test_framing_on_the_atom_pins_the_focal_point_to_the_nucleus() -> None:
    """Atom-scoped framing is what puts the pivot back on the atom."""
    renderer = vtkRenderer()
    renderer.AddActor(_sphere_actor(NUCLEUS, RADIUS))
    renderer.AddActor(_sphere_actor((60.0, 60.0, 60.0), 0.1))
    renderer.ResetCamera()

    frame_camera_on_atom(renderer, NUCLEUS, RADIUS)
    focal = renderer.GetActiveCamera().GetFocalPoint()

    assert max(abs(f - n) for f, n in zip(focal, NUCLEUS)) < 1e-6


def test_the_nucleus_does_not_travel_under_a_drag_after_framing() -> None:
    """End-to-end on the server: drag the trackball, the atom stays centred.

    This is the user-visible symptom measured in pixels. With the bare reset
    the nucleus sweeps across the frame; after atom-scoped framing it does not.
    """
    scene = _Scene()

    scene.renderer.ResetCamera()
    start = _display_position(scene.renderer, NUCLEUS)
    polluted = scene.drag() - start

    frame_camera_on_atom(scene.renderer, NUCLEUS, RADIUS)
    start = _display_position(scene.renderer, NUCLEUS)
    framed = scene.drag() - start

    assert np.linalg.norm(polluted) > 20.0, (
        "the bare reset should swing the atom well away from where it started; "
        "if VTK stops doing that, this test no longer covers the bug"
    )
    assert np.linalg.norm(framed) < 5.0


def test_the_interactor_style_centre_of_rotation_is_not_the_pivot() -> None:
    """Guard against "fixing" this by setting the style's centre of rotation.

    ``vtkInteractorStyle`` carries a centre of rotation, which is why it looks
    like the right knob, but the trackball style ignores it: it rotates about
    the camera's focal point. Setting it changes nothing, so the fix has to be
    the focal point.
    """
    scene = _Scene()

    scene.renderer.ResetCamera()
    scene.style.SetCenterOfRotation(*NUCLEUS)
    assert scene.style.GetCenterOfRotation() == pytest.approx(NUCLEUS, abs=1e-9)

    start = _display_position(scene.renderer, NUCLEUS)
    drift = scene.drag() - start

    assert np.linalg.norm(drift) > 20.0


# ---------------------------------------------------------------------------
# The wiring: every path that re-frames goes through the atom-scoped helper
# ---------------------------------------------------------------------------


def test_the_viewer_frames_on_the_atom_at_startup() -> None:
    """The startup camera must not be a bare scene-wide reset."""
    src = _VIEWER.read_text(encoding="utf-8")

    assert "renderer.ResetCamera()" not in src, (
        "a bare ResetCamera() frames on every visible prop, which moves the "
        "orbit centre off the nucleus"
    )
    assert (
        "frame_camera_on_atom(renderer, session.center, session.sphere_radius)" in src
    )


def test_the_atom_switch_reframes_on_the_new_atom() -> None:
    """The switch is the reported repro: the pivot must follow the new atom."""
    body = _body_src("on_atom_change")

    assert "frame_on_atom()" in body
    assert "renderer.ResetCamera()" not in body


def test_framing_goes_through_the_atom_scoped_helper() -> None:
    """The viewer must not re-implement the framing box inline."""
    body = _body_src("frame_on_atom")

    assert (
        "frame_camera_on_atom(renderer, session.center, session.sphere_radius)" in body
    )


def test_the_reset_camera_button_is_wired_to_the_server_side_framing() -> None:
    """The button used to bind a controller function that was never defined.

    In remote-rendering mode the browser's renderer holds no props, so the
    client-side ``view.reset_camera`` has nothing to frame on; the handler has
    to run the server-side framing.
    """
    body = _body_src("reset_camera")
    src = _VIEWER.read_text(encoding="utf-8")

    assert "frame_on_atom()" in body
    assert '@ctrl.add("reset_camera")' in src
    assert "click=ctrl.reset_camera" in src


def test_a_restored_camera_resets_the_clipping_range() -> None:
    """A snapshot's camera can sit far from the atom; the clip range must follow.

    The snapshot's focal point is rebased onto the nucleus, which is what keeps
    the orbit pivot on the atom, so restoring must not re-frame.
    """
    body = _body_src("apply_camera")

    assert "renderer.ResetCameraClippingRange()" in body
    assert "frame_on_atom()" not in body
