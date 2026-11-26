"""Native desktop VTK window fallback for BoxViewer.

Mirrors the ``run_native_vtk_window`` pattern of
``BondalyzerParaView/trame_viewer.py``: when trame is not installed (e.g. when
run under ParaView's ``pvpython``), show the same molecule + box scene in an
interactive on-screen VTK window.  On-screen OpenGL works on macOS 26; only
the *offscreen* rendering used by trame's remote view crashes there, so this
window is also a workaround for that environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
from vtkmodules.vtkRenderingCore import (
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
)

from boxviewer.app import _USER_ERRORS, load_scene_inputs
from boxviewer.scene import SceneActors, build_scene

__all__ = ["NativeScene", "create_native_scene", "run_native_window"]

if not hasattr(sys, "argv") or not sys.argv:  # pragma: no cover - defensive
    sys.argv = ["BoxViewer"]


class NativeScene:
    """Bundle of VTK objects for the native window (kept alive together).

    VTK stores raw pointers between the render window, interactor, and
    orientation widget; all of them must stay referenced for the window's
    lifetime, so they are owned by this object.
    """

    def __init__(
        self,
        renderer: vtkRenderer,
        render_window: vtkRenderWindow,
        interactor: vtkRenderWindowInteractor,
        widget: vtkOrientationMarkerWidget,
        scene: SceneActors,
        status_text: str,
    ) -> None:
        self.renderer = renderer
        self.render_window = render_window
        self.interactor = interactor
        self.widget = widget
        self.scene = scene
        self.status_text = status_text


def create_native_scene(run_path: Path, setup_path: Path) -> NativeScene:
    """Build the on-screen scene (window, interactor, actors) without starting it.

    Args:
        run_path: ``.run`` geometry file.
        setup_path: ``densfsetup`` parameter file.

    Returns:
        A :class:`NativeScene` ready for ``render_window.Render()`` and
        ``interactor.Start()``.

    Raises:
        boxmaker errors: Propagated from :func:`boxviewer.app.load_scene_inputs`
            for bad files/selections; the caller presents them.
    """
    geometry, setup, selection, box, bonds, bond_source = load_scene_inputs(
        run_path, setup_path
    )

    renderer = vtkRenderer()
    renderer.TwoSidedLightingOn()
    renderer.SetBackground(0.12, 0.13, 0.16)
    renderer.SetBackground2(0.20, 0.22, 0.26)
    renderer.SetGradientBackground(True)

    render_window = vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetSize(1200, 800)
    render_window.SetWindowName("BoxViewer (native)")

    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())

    axes = vtkAxesActor()
    axes.SetShaftTypeToCylinder()
    axes.SetCylinderRadius(0.03)
    widget = vtkOrientationMarkerWidget()
    widget.SetOrientationMarker(axes)
    widget.SetInteractor(interactor)
    widget.SetViewport(0.85, 0.85, 0.99, 0.99)
    widget.SetEnabled(1)
    widget.InteractiveOff()

    scene = SceneActors()
    build_scene(renderer, geometry, selection, box, bonds)
    renderer.ResetCamera()

    status_text = (
        f"{geometry.source.name}: {len(geometry.atoms)} atoms, "
        f"{len(bonds)} bonds ({bond_source})  |  box around "
        f"{', '.join(selection.labels)}  pad={setup.pad:g} A  "
        f"origin=({box.origin[0]:.3f}, {box.origin[1]:.3f}, {box.origin[2]:.3f})  "
        f"lengths=({box.lengths[0]:.3f}, {box.lengths[1]:.3f}, {box.lengths[2]:.3f})"
    )
    return NativeScene(renderer, render_window, interactor, widget, scene, status_text)


def run_native_window(run_path: Path | None, setup_path: Path | None) -> int:
    """Open the molecule + box in a native interactive VTK window.

    Args:
        run_path: ``.run`` geometry file (required).
        setup_path: ``densfsetup`` parameter file (required).

    Returns:
        Process exit code: 0 after the window closes, 1 on input errors.
    """
    if run_path is None or setup_path is None:
        print(
            "BoxViewer (native): both a .run file and a densfsetup file are required.",
            file=sys.stderr,
        )
        return 1
    try:
        native = create_native_scene(run_path, setup_path)
    except _USER_ERRORS as exc:
        print(f"BoxViewer (native): {exc}", file=sys.stderr)
        return 1

    print(f"[BoxViewer/native] {native.status_text}")
    native.render_window.Render()
    native.interactor.Initialize()
    native.interactor.Start()
    return 0
