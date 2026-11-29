"""Trame application: interactive viewer for molecule + BoxMaker box.

Follows the structure of ``BondalyzerParaView/trame_viewer.py``: an offscreen
``vtkRenderWindow`` with a persistent renderer and orientation widget, a trame
server streaming the scene through ``VtkLocalView`` (vtk.js renders in the
browser), and controller triggers that rebuild the scene.  The scene itself
comes from :mod:`boxviewer.scene`, and all file parsing from the
:mod:`boxmaker` package.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from boxmaker.atoms import AtomSelection, AtomSelectionError, parse_atom_list
from boxmaker.box import Box, BoxGeometryError, compute_box
from boxmaker.runfile import Atom, RunfileError, RunfileGeometry, parse_runfile
from boxmaker.setupfile import Setup, SetupFileError, parse_setup
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingCore import (
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
)

from boxviewer.bonds import resolve_bonds
from boxviewer.densf_run import DENSF_TEMPLATE_PATH, write_densf_run
from boxviewer.grid import (
    calculate_grid,
    calculate_grid_for_spacing,
    parse_grid_spacing,
)
from boxviewer.scene import (
    SceneActors,
    build_scene,
    clear_scene,
    create_orientation_widget,
)
from boxviewer.t41_bridge import T41Atoms, T41BridgeError, load_t41
from boxviewer.t41_map import (
    DEFAULT_TOLERANCE_ANGSTROM,
    AtomMap,
    build_atom_map,
    format_designations,
)

try:
    from trame.app import get_server
    from trame.ui.vuetify3 import SinglePageWithDrawerLayout
    from trame.widgets import html
    from trame.widgets import vuetify3 as v3
    from trame.widgets.vtk import VtkLocalView
    from trame_vtk import reference_id

    TRAME_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without trame
    TRAME_AVAILABLE = False

__all__ = [
    "GRID_DIVISIONS_MAX",
    "GRID_DIVISIONS_MIN",
    "TRAME_AVAILABLE",
    "atom_selection_for_indices",
    "frozen_display_selection",
    "inspect_atom_selection",
    "load_scene_inputs",
    "open_native_file_dialog",
    "resolve_atom_pick",
    "run_viewer",
    "toggle_atom_selection",
]

#: Actor groups the drawer offers a visibility switch for, as
#: ``(state key, group name, label, on icon, off icon)``.
VISIBILITY_SWITCHES: tuple[tuple[str, str, str, str, str], ...] = (
    ("show_atoms", "atoms", "Atoms", "mdi-circle", "mdi-circle-outline"),
    ("show_bonds", "bonds", "Bonds", "mdi-link", "mdi-link-variant-off"),
    ("show_outlines", "outlines", "Subset", "mdi-target", "mdi-target-variant"),
    ("show_box", "box", "Box", "mdi-cube-outline", "mdi-cube-off-outline"),
)

#: Atom-size slider range (multiplier on the CPK/covalent sphere size).
ATOM_SCALE_MIN: float = 0.2
ATOM_SCALE_MAX: float = 2.0
ATOM_SCALE_STEP: float = 0.05

#: Slider range for the x-axis grid division count.
GRID_DIVISIONS_MIN: int = 50
GRID_DIVISIONS_MAX: int = 300

#: Seconds a slider drag must be quiet before the scene is pushed to the
#: browser.  Each push re-tessellates and re-streams the glyph geometry, so
#: coalescing the drag events keeps the slider responsive.
VIEW_PUSH_DEBOUNCE_S: float = 0.12

#: Errors that are shown in the status bar instead of raised to the user.
_USER_ERRORS = (
    RunfileError,
    SetupFileError,
    AtomSelectionError,
    BoxGeometryError,
    T41BridgeError,
    OSError,
    ValueError,
)


def open_native_file_dialog(
    prompt: str = "Select a file", initial_dir: str | None = None
) -> str | None:
    """Open a native OS file dialog (macOS/Windows/Linux) via subprocess.

    The same dependency-free approach as ``trame_viewer.open_native_file_dialog``.

    Args:
        prompt: Dialog title text.
        initial_dir: Directory the dialog opens in.

    Returns:
        The chosen path, or ``None`` when cancelled or unavailable.
    """
    init_path = os.path.abspath(initial_dir or os.getcwd())
    if not os.path.isdir(init_path):
        init_path = os.path.dirname(init_path) or os.getcwd()

    if sys.platform == "darwin":
        script = (
            f'set defaultPath to POSIX file "{init_path}"\n'
            "try\n"
            f'    set chosenFile to choose file with prompt "{prompt}" '
            "default location defaultPath\n"
            "    return POSIX path of chosenFile\n"
            "on error\n"
            '    return ""\n'
            "end try"
        )
        commands: list[list[str]] = [["osascript", "-e", script]]
    elif sys.platform == "win32":  # pragma: no cover - not our platform
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$f = New-Object System.Windows.Forms.OpenFileDialog;"
            f'$f.Title = "{prompt}";'
            f'$f.InitialDirectory = "{init_path}";'
            '$f.Filter = "All Files (*.*)|*.*";'
            "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK)"
            "{ Write-Output $f.FileName }"
        )
        commands = [["powershell", "-NoProfile", "-NonInteractive", "-Command", ps]]
    else:
        commands = []
        if shutil.which("zenity"):
            commands.append(
                [
                    "zenity",
                    "--file-selection",
                    f"--title={prompt}",
                    f"--filename={init_path}/",
                ]
            )
        if shutil.which("kdialog"):
            commands.append(
                ["kdialog", "--title", prompt, "--getopenfilename", init_path]
            )

    for command in commands:
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=120, check=False
            )
            out = result.stdout.strip()
            if out and os.path.exists(out):
                return out
        except Exception as exc:  # pragma: no cover - dialog is best effort
            print(f"[BoxViewer] file dialog notice: {exc}")
    return None


def load_scene_inputs(run_path: Path, setup_path: Path) -> tuple[Any, ...]:
    """Run the BoxMaker pipeline for the viewer.

    Args:
        run_path: ``.run`` geometry file.
        setup_path: ``densfsetup`` parameter file.

    Returns:
        ``(geometry, setup, selection, box, bonds, bond_source)``.

    Raises:
        boxmaker errors: Propagated for the caller to present.
    """
    geometry = parse_runfile(run_path)
    setup = parse_setup(setup_path)
    selection = parse_atom_list(setup.atom_list, geometry)
    box = compute_box(
        selection.atoms,
        setup.v1,
        setup.v2,
        setup.v3,
        pad=setup.pad,
        orthotol=setup.orthotol,
    )
    bonds, bond_source = resolve_bonds(geometry)
    return geometry, setup, selection, box, bonds, bond_source


def toggle_atom_selection(
    selected_indices: Sequence[int],
    clicked_index: int,
    all_indices: Sequence[int],
) -> tuple[int, ...]:
    """Toggle one atom, falling back to the full molecule if selection empties.

    Args:
        selected_indices: Current selected 1-based atom indices.
        clicked_index: The atom index clicked in the viewer.
        all_indices: Every valid 1-based atom index in the molecule.

    Returns:
        Sorted selected indices after applying the toggle.

    Raises:
        ValueError: If the molecule is empty or ``clicked_index`` is invalid.
    """
    available = set(all_indices)
    if not available:
        raise ValueError("cannot select atoms from an empty molecule")
    if clicked_index not in available:
        raise ValueError(f"clicked atom index {clicked_index} is not in the molecule")

    selected = set(selected_indices)
    if clicked_index in selected:
        selected.remove(clicked_index)
        if not selected:
            selected = available
    else:
        selected.add(clicked_index)
    return tuple(sorted(selected))


def atom_selection_for_indices(
    geometry: RunfileGeometry, selected_indices: Sequence[int]
) -> AtomSelection:
    """Build an ``AtomSelection`` for a set of valid molecule indices."""
    selected = set(selected_indices)
    atoms = tuple(atom for atom in geometry.atoms if atom.index in selected)
    if not atoms or len(atoms) != len(selected):
        raise ValueError("selected atom indices must be valid and non-empty")
    return AtomSelection(atoms=atoms, included=tuple(atom.index for atom in atoms))


def display_selection_for_indices(
    geometry: RunfileGeometry, selected_indices: Sequence[int]
) -> AtomSelection:
    """Build an ``AtomSelection`` that may legitimately be empty.

    A frozen box is drawn with the whole molecule and **no** atoms selected, so
    the display path needs an empty selection, which
    :func:`atom_selection_for_indices` rejects because a box cannot be fitted
    to nothing.

    Args:
        geometry: All atoms of the molecule.
        selected_indices: Indices to include; may be empty.

    Returns:
        The selection, in molecule order.

    Raises:
        ValueError: If an index is not an atom of ``geometry``.
    """
    selected = set(selected_indices)
    atoms = tuple(atom for atom in geometry.atoms if atom.index in selected)
    if len(atoms) != len(selected):
        raise ValueError("selected atom indices must be valid")
    return AtomSelection(atoms=atoms, included=tuple(atom.index for atom in atoms))


def inspect_atom_selection(
    inspected_indices: Sequence[int],
    clicked_index: int,
    all_indices: Sequence[int],
) -> tuple[int, ...]:
    """Toggle one atom in the frozen-mode inspect set.

    Unlike :func:`toggle_atom_selection` there is **no** full-molecule
    fallback: an empty inspect set is the point of freezing, since it is what
    shows the box with the whole molecule and nothing selected.

    Args:
        inspected_indices: Currently highlighted 1-based indices.
        clicked_index: The atom index clicked in the viewer.
        all_indices: Every valid 1-based atom index in the molecule.

    Returns:
        Sorted inspect indices after applying the toggle.

    Raises:
        ValueError: If ``clicked_index`` is not an atom of the molecule.
    """
    available = set(all_indices)
    if clicked_index not in available:
        raise ValueError(f"clicked atom index {clicked_index} is not in the molecule")

    inspected = set(inspected_indices) & available
    if clicked_index in inspected:
        inspected.remove(clicked_index)
    else:
        inspected.add(clicked_index)
    return tuple(sorted(inspected))


def frozen_display_selection(
    box_frozen: bool,
    inspected_indices: Sequence[int],
    selected_indices: Sequence[int],
) -> tuple[int, ...]:
    """Return which atoms the subset shells should mark right now.

    While the box is frozen the shells follow the inspect set (clicks only
    highlight); coupled to the box they follow the live selection.
    """
    return tuple(inspected_indices if box_frozen else selected_indices)


def resolve_atom_pick(
    pick_info: object,
    actor_atoms: Mapping[str, Sequence[Atom]],
) -> int | None:
    """Map a vtk.js atom-actor pick to the nearest atom in its glyph group.

    The vtk.js pick includes the actor's VTK reference ID and surface position.
    Grouping actors by element means the surface position is needed to identify
    the atom within that actor.

    Args:
        pick_info: Payload emitted by ``VtkLocalView``'s ``click`` event.
        actor_atoms: Actor reference ID to the atoms represented by that actor.

    Returns:
        The picked atom's 1-based index, or ``None`` for non-atom/unrecognized
        picks.
    """
    if not isinstance(pick_info, Mapping):
        return None

    actor_id: object = pick_info.get("id")
    if actor_id is None:
        actor_id = pick_info.get("propID")
    if actor_id is None:
        remote_id = pick_info.get("remoteId")
        if isinstance(remote_id, Mapping):
            actor_id = remote_id.get("id")
        else:
            actor_id = remote_id
    if actor_id is None:
        return None

    atoms = actor_atoms.get(str(actor_id))
    world_position = pick_info.get("worldPosition")
    if not atoms or not isinstance(world_position, Sequence) or len(world_position) < 3:
        return None
    try:
        point = tuple(float(world_position[i]) for i in range(3))
    except (TypeError, ValueError):
        return None
    return min(
        atoms,
        key=lambda atom: sum((atom.xyz[axis] - point[axis]) ** 2 for axis in range(3)),
    ).index


def _init_render_context() -> tuple[
    vtkRenderer, vtkRenderWindow, vtkRenderWindowInteractor, vtkOrientationMarkerWidget
]:
    """Create the offscreen render window, renderer, interactor, and orientation widget.

    The widget (and the interactor) must stay referenced by the caller for the
    life of the app: VTK keeps only raw pointers to the widget's internal
    renderer, so letting it be garbage-collected crashes the first offscreen
    render (segfault inside ``vtkWindowToImageFilter``).
    """
    renderer = vtkRenderer()
    renderer.TwoSidedLightingOn()
    renderer.SetBackground(0.12, 0.13, 0.16)
    renderer.SetBackground2(0.20, 0.22, 0.26)
    renderer.SetGradientBackground(True)

    render_window = vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetSize(1200, 800)
    render_window.SetWindowName("BoxViewer")
    render_window.SetOffScreenRendering(1)

    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
    interactor.Initialize()

    widget = create_orientation_widget(interactor)
    return renderer, render_window, interactor, widget


def run_viewer(
    run_path: Path | None = None,
    setup_path: Path | None = None,
    port: int | None = None,
    open_browser: bool = True,
    t41_path: Path | None = None,
) -> None:
    """Launch the trame viewer.

    Args:
        run_path: Initial ``.run`` file, if any.
        setup_path: Initial ``densfsetup`` file, if any.
        port: Server port; ``None`` lets trame choose.
        open_browser: Open a browser window on start.
        t41_path: Initial ``.t41`` file whose atoms are matched to the deck.

    Raises:
        RuntimeError: If trame is not installed.
    """
    if not TRAME_AVAILABLE:  # pragma: no cover - trame is a project dependency
        raise RuntimeError("trame is not installed; run `uv sync` first")

    renderer, render_window, interactor, orientation_widget = _init_render_context()
    # Keep the interactor and orientation widget referenced for the life of the
    # server (VTK holds only raw pointers internally; GC'ing them segfaults the
    # first browser render).
    _context_refs = (interactor, orientation_widget)
    scene = SceneActors()

    server = get_server("boxviewer")
    state, ctrl = server.state, server.controller

    state.run_file = str(run_path) if run_path else ""
    state.setup_file = str(setup_path) if setup_path else ""
    state.t41_file = str(t41_path) if t41_path else ""
    state.t41_map_text = "No .t41 loaded"
    state.box_frozen = False
    state.status_text = "No scene loaded"
    state.status_ok = True
    state.has_scene = False
    state.selected_atoms_text = "No atoms selected"
    state.box_info_text = "No fitted box"
    state.selected_atom_indices = []
    state.box_origin = []
    state.box_lengths = []
    state.box_pad = None
    state.grid_divisions = 100
    state.grid_spacing_manual = ""
    state.grid_spacing_text = "—"
    state.grid_points_text = "—"
    state.grid_input_error = ""
    state.grid_spacing = None
    state.grid_point_counts = []
    state.write_densf_run = False
    state.densf_run_path = ""
    state.densf_run_message = ""
    for state_key, *_rest in VISIBILITY_SWITCHES:
        setattr(state, state_key, True)
    state.atom_scale = 1.0

    geometry: RunfileGeometry | None = None
    setup: Setup | None = None
    bonds: Sequence[tuple[int, int]] = ()
    bond_source = "none"
    selected_indices: tuple[int, ...] = ()
    inspected_indices: tuple[int, ...] = ()
    atom_actor_ids: dict[str, Sequence[Atom]] = {}
    t41_atoms: T41Atoms | None = None
    atom_map: AtomMap | None = None
    # Frozen-box state: the box captured at freeze time and the selection it
    # was fitted to, which unfreezing restores.
    freeze: dict[str, Any] = {"active": False, "box": None, "selection": ()}

    def update_grid_state() -> None:
        """Recalculate the displayed spacing and counts from current box state."""
        lengths = state.box_lengths
        if not lengths:
            state.grid_spacing_text = "—"
            state.grid_points_text = "—"
            state.grid_input_error = ""
            state.grid_spacing = None
            state.grid_point_counts = []
            return

        manual_value = str(state.grid_spacing_manual or "").strip()
        try:
            box_lengths = tuple(float(length) for length in lengths)
            if manual_value:
                spacing = parse_grid_spacing(manual_value)
                spacing, counts = calculate_grid_for_spacing(box_lengths, spacing)
            else:
                spacing, counts = calculate_grid(box_lengths, int(state.grid_divisions))
        except (TypeError, ValueError) as exc:
            state.grid_spacing_text = "—"
            state.grid_points_text = "—"
            state.grid_input_error = str(exc)
            state.grid_spacing = None
            state.grid_point_counts = []
            return

        state.grid_spacing = spacing
        state.grid_point_counts = list(counts)
        state.grid_spacing_text = f"{spacing:.6g} A"
        state.grid_points_text = f"({counts[0]}, {counts[1]}, {counts[2]})"
        state.grid_input_error = ""

    def refresh_view() -> None:
        """Push the render window to the browser if the view is mounted."""
        update: Callable[[], None] | None = getattr(ctrl, "view_update", None)
        if callable(update):
            update()

    push_timer: dict[str, asyncio.TimerHandle | None] = {"handle": None}

    def schedule_view_push(delay: float = VIEW_PUSH_DEBOUNCE_S) -> None:
        """Coalesce a burst of updates (a slider drag) into one scene push.

        Every push re-tessellates the glyphs and re-streams the geometry, so
        pushing on each of the dozens of drag events makes the slider feel
        dead.  The push runs once the value has been quiet for ``delay``.
        Outside the server event loop (e.g. during startup) the push is
        immediate.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            refresh_view()
            return
        pending = push_timer["handle"]
        if pending is not None:
            pending.cancel()
        push_timer["handle"] = loop.call_later(delay, _flush_view_push)

    def _flush_view_push() -> None:
        """Run the debounced push."""
        push_timer["handle"] = None
        refresh_view()

    def apply_visibility() -> None:
        """Push every visibility switch in the drawer onto the scene."""
        scene.set_group_visibility(
            {
                group: bool(getattr(state, state_key))
                for state_key, group, *_rest in VISIBILITY_SWITCHES
            }
        )

    def render_selection(
        reset_camera: bool, display_indices: Sequence[int] | None = None
    ) -> None:
        """Rebuild actors from the live selection, honouring a frozen box.

        Args:
            reset_camera: Reset the renderer camera to include the new scene.
            display_indices: Atoms to mark with subset shells; defaults to the
                inspect set while frozen and the live selection otherwise.
        """
        nonlocal scene
        if geometry is None or setup is None:
            return
        if display_indices is None:
            display_indices = frozen_display_selection(
                bool(state.box_frozen), inspected_indices, selected_indices
            )
        display = display_selection_for_indices(geometry, display_indices)

        frozen = freeze["box"] if state.box_frozen else None
        box = frozen if frozen is not None else _fit_box(selected_indices)
        if box is None:
            return

        clear_scene(renderer, scene)
        scene = build_scene(
            renderer, geometry, display, box, bonds, reset_camera=reset_camera
        )
        scene.set_atom_scale(float(state.atom_scale or 1.0))
        apply_visibility()

        actor_ids: dict[str, Sequence[Atom]] = {}
        for actor, atoms in scene.atom_groups:
            object_id = reference_id(actor)
            if object_id:
                actor_ids[object_id] = atoms
        atom_actor_ids.clear()
        atom_actor_ids.update(actor_ids)

        state.selected_atoms_text = format_designations(
            display.indices, geometry.atoms, atom_map
        )
        state.selected_atom_indices = list(display.indices)
        state.box_origin = list(box.origin)
        state.box_lengths = list(box.lengths)
        state.box_pad = setup.pad
        update_grid_state()
        state.box_info_text = (
            f"Origin ({box.origin[0]:.3f}, {box.origin[1]:.3f}, "
            f"{box.origin[2]:.3f}) A; lengths "
            f"({box.lengths[0]:.3f}, {box.lengths[1]:.3f}, "
            f"{box.lengths[2]:.3f}) A"
        )
        state.status_text = (
            f"{geometry.source.name}: {len(geometry.atoms)} atoms, "
            f"{len(display)} selected, {len(bonds)} bonds ({bond_source})  |  "
            f"box pad={setup.pad:g} A"
            + ("  |  BOX FROZEN: clicks inspect atoms only" if state.box_frozen else "")
        )
        state.status_ok = True
        state.has_scene = True
        refresh_view()

    def _fit_box(indices: Sequence[int]) -> Box | None:
        """Fit the setup's box to ``indices``; ``None`` when nothing is selected."""
        if setup is None or geometry is None or not indices:
            return None
        return compute_box(
            atom_selection_for_indices(geometry, indices).atoms,
            setup.v1,
            setup.v2,
            setup.v3,
            pad=setup.pad,
            orthotol=setup.orthotol,
        )

    def refresh_atom_map() -> None:
        """Read the selected ``.t41`` and map it onto the loaded deck atoms."""
        nonlocal t41_atoms, atom_map
        path_text = str(state.t41_file or "")
        if not path_text:
            t41_atoms = None
            atom_map = None
            state.t41_map_text = "No .t41 loaded"
            return

        state.status_text = f"Reading {Path(path_text).name} ..."
        state.status_ok = True
        refresh_view()
        try:
            t41_atoms = load_t41(Path(path_text))
            if geometry is None:
                atom_map = None
                state.t41_map_text = (
                    f"{t41_atoms.source.name}: {len(t41_atoms)} atoms; "
                    "load a .run file to map them"
                )
                return
            atom_map = build_atom_map(
                geometry.atoms, t41_atoms, DEFAULT_TOLERANCE_ANGSTROM
            )
            state.t41_map_text = (
                f"{t41_atoms.source.name}: {len(atom_map)} atoms mapped "
                f"(max Δ {atom_map.max_distance:.3g} A)"
            )
        except _USER_ERRORS as exc:
            t41_atoms = None
            atom_map = None
            state.t41_map_text = f"Error: {exc}"
            state.status_text = f"Error: {exc}"
            state.status_ok = False
            refresh_view()
            return

    def rebuild() -> None:
        """Reload both files and rebuild the scene, reporting via status."""
        nonlocal geometry, setup, bonds, bond_source, selected_indices
        nonlocal inspected_indices, freeze, atom_map, t41_atoms
        run_text, setup_text = state.run_file, state.setup_file
        if not run_text or not setup_text:
            state.status_text = "Load a .run file and a parameter file"
            state.status_ok = True
            refresh_view()
            return
        try:
            (
                loaded_geometry,
                loaded_setup,
                selection,
                _box,
                loaded_bonds,
                loaded_bond_source,
            ) = load_scene_inputs(Path(run_text), Path(setup_text))
            geometry = loaded_geometry
            setup = loaded_setup
            bonds = loaded_bonds
            bond_source = loaded_bond_source
            selected_indices = selection.indices
            # A reload restarts from the setup file: unfrozen, nothing inspected.
            freeze = {"active": False, "box": None, "selection": ()}
            inspected_indices = ()
            if state.box_frozen:
                state.box_frozen = False
            if str(state.t41_file or ""):
                refresh_atom_map()
            else:
                atom_map = None
            render_selection(reset_camera=True)
        except _USER_ERRORS as exc:
            state.status_text = f"Error: {exc}"
            state.status_ok = False
            refresh_view()
            return

    @state.change("box_frozen")
    def _on_box_frozen(box_frozen: bool, **_kwargs: object) -> None:
        """Freeze the fitted box, or release it and re-couple to the selection."""
        nonlocal selected_indices, inspected_indices, freeze
        requested = bool(box_frozen)
        if geometry is None or setup is None or requested == freeze["active"]:
            if requested and (geometry is None or setup is None):
                state.box_frozen = False
            return
        try:
            if requested:
                if not selected_indices:
                    # Nothing to freeze a box to; the fitted box needs atoms.
                    state.box_frozen = False
                    return
                freeze = {
                    "active": True,
                    "box": _fit_box(selected_indices),
                    "selection": tuple(selected_indices),
                }
                # Frozen means "box plus whole molecule, nothing selected".
                selected_indices = ()
                inspected_indices = ()
                render_selection(reset_camera=False)
            else:
                restored = freeze["selection"]
                freeze = {"active": False, "box": None, "selection": ()}
                selected_indices = restored
                inspected_indices = ()
                render_selection(reset_camera=False)
        except _USER_ERRORS as exc:
            state.status_text = f"Error changing box freeze: {exc}"
            state.status_ok = False
            refresh_view()

    @ctrl.add("atom_clicked")
    def _on_atom_clicked(pick_info: object = None, **_kwargs: object) -> None:
        """Toggle the picked atom, moving the box only when it is unfrozen."""
        nonlocal selected_indices, inspected_indices
        if geometry is None:
            return
        atom_index = resolve_atom_pick(pick_info, atom_actor_ids)
        if atom_index is None:
            return
        all_indices = tuple(atom.index for atom in geometry.atoms)
        try:
            if state.box_frozen:
                inspected_indices = inspect_atom_selection(
                    inspected_indices, atom_index, all_indices
                )
            else:
                selected_indices = toggle_atom_selection(
                    selected_indices, atom_index, all_indices
                )
            render_selection(reset_camera=False)
        except _USER_ERRORS as exc:
            state.status_text = f"Error updating atom selection: {exc}"
            state.status_ok = False
            refresh_view()

    def pick(kind: str) -> None:
        """Open a file dialog for ``kind`` ('run', 'setup' or 't41')."""
        prompts = {
            "run": "Select ADF/AMS .run geometry file",
            "setup": "Select densfsetup parameter file",
            "t41": "Select AMS/ADF .t41 (TAPE41) file",
        }
        start = os.path.dirname(getattr(state, f"{kind}_file") or os.getcwd())
        chosen = open_native_file_dialog(prompts[kind], start)
        if not chosen:
            return
        setattr(state, f"{kind}_file", chosen)
        if kind == "t41":
            refresh_atom_map()
            if geometry is not None and setup is not None:
                render_selection(reset_camera=False)
        else:
            rebuild()

    def make_visibility_handler(state_key: str, group: str) -> Callable[..., None]:
        """Return the ``state.change`` handler for one visibility switch."""

        def _handler(**_kwargs: object) -> None:
            scene.set_visible(group, bool(getattr(state, state_key)))
            refresh_view()

        return _handler

    for _key, _group, _label, _on, _off in VISIBILITY_SWITCHES:
        state.change(_key)(make_visibility_handler(_key, _group))

    @state.change("atom_scale")
    def _on_atom_scale(atom_scale: float, **_kwargs: object) -> None:
        scene.set_atom_scale(float(atom_scale or 1.0))
        schedule_view_push()

    @state.change("grid_divisions")
    def _on_grid_divisions(**_kwargs: object) -> None:
        """Use the moved slider value instead of any manual override."""
        if str(state.grid_spacing_manual or "").strip():
            state.grid_spacing_manual = ""
        update_grid_state()

    @state.change("grid_spacing_manual")
    def _on_manual_grid_spacing(**_kwargs: object) -> None:
        """Recalculate grid counts from manually entered spacing."""
        update_grid_state()

    @state.change("write_densf_run")
    def _on_write_densf_run(**_kwargs: object) -> None:
        """Write a new numbered densf script when the drawer toggle is enabled."""
        if not state.write_densf_run:
            return
        if setup is None or not state.run_file:
            state.densf_run_message = "Load a molecule and box setup first."
            state.write_densf_run = False
            return

        spacing = state.grid_spacing
        grid_points = state.grid_point_counts
        if spacing is None or len(grid_points) != 3:
            state.densf_run_message = (
                state.grid_input_error or "Set a valid grid spacing first."
            )
            state.write_densf_run = False
            return

        try:
            output_path = write_densf_run(
                DENSF_TEMPLATE_PATH,
                Path(state.run_file).resolve().parent,
                float(spacing),
                tuple(int(count) for count in grid_points),
                setup.vectors,
            )
        except (OSError, TypeError, ValueError) as exc:
            state.densf_run_message = f"Error writing densf.run: {exc}"
            state.write_densf_run = False
            state.status_text = state.densf_run_message
            state.status_ok = False
            refresh_view()
            return

        state.densf_run_path = str(output_path)
        state.densf_run_message = f"Wrote {output_path.name}"
        state.status_text = f"Wrote {output_path}"
        state.status_ok = True
        refresh_view()

    @ctrl.add("open_run")
    def _on_open_run() -> None:
        pick("run")

    @ctrl.add("open_setup")
    def _on_open_setup() -> None:
        pick("setup")

    @ctrl.add("open_t41")
    def _on_open_t41() -> None:
        pick("t41")

    @ctrl.add("reload_scene")
    def _on_reload() -> None:
        rebuild()

    @ctrl.add("reset_camera")
    def _on_reset_camera() -> None:
        renderer.ResetCamera()
        refresh_view()

    with SinglePageWithDrawerLayout(server, show_drawer=True, width=300) as layout:
        layout.title.set_text("BoxViewer")
        with layout.toolbar:
            v3.VBtn(
                "Open .run",
                variant="outlined",
                size="small",
                prepend_icon="mdi-atom",
                click=ctrl.open_run,
            )
            v3.VBtn(
                "Open setup",
                variant="outlined",
                size="small",
                prepend_icon="mdi-file-cog-outline",
                click=ctrl.open_setup,
            )
            v3.VBtn(
                "Open .t41",
                variant="outlined",
                size="small",
                prepend_icon="mdi-database-import-outline",
                click=ctrl.open_t41,
            )
            v3.VBtn(
                "Reload",
                variant="tonal",
                size="small",
                prepend_icon="mdi-refresh",
                click=ctrl.reload_scene,
            )
            v3.VSpacer()
            v3.VBtn(
                icon="mdi-camera-retake",
                variant="text",
                size="small",
                tooltip="Reset camera",
                click=ctrl.reset_camera,
            )
        with layout.drawer:
            with html.Div(classes="pa-3"):
                v3.VListSubheader("Display", classes="px-0 text-uppercase")
                for _key, _group, label, on_icon, off_icon in VISIBILITY_SWITCHES:
                    v3.VSwitch(
                        v_model=(_key,),
                        on_icon=on_icon,
                        off_icon=off_icon,
                        label=label,
                        color="primary",
                        density="compact",
                        hide_details=True,
                    )
                v3.VDivider(classes="my-3")
                v3.VListSubheader("Box", classes="px-0 text-uppercase")
                v3.VSwitch(
                    v_model=("box_frozen",),
                    on_icon="mdi-cube-snowflake",
                    off_icon="mdi-cube-outline",
                    label="Freeze box",
                    color="primary",
                    density="compact",
                    hide_details=True,
                )
                html.Div(
                    v_text=(
                        "box_frozen"
                        " ? 'Box frozen: clicks inspect atoms only'"
                        " : 'Box follows atom selection'"
                    ),
                    classes="text-caption text-grey",
                    style="white-space: normal;",
                )
                v3.VDivider(classes="my-3")
                v3.VListSubheader("Atom size", classes="px-0 text-uppercase")
                # No inline `label`: the label above the slider keeps the full
                # drawer width for the track, so the thumb is easy to grab.
                v3.VSlider(
                    v_model=("atom_scale",),
                    min=ATOM_SCALE_MIN,
                    max=ATOM_SCALE_MAX,
                    step=ATOM_SCALE_STEP,
                    color="primary",
                    thumb_label="always",
                    density="compact",
                    hide_details=True,
                    classes="mt-4",
                )
                html.Div(
                    v_text="'x' + Number(atom_scale).toFixed(2) + ' of CPK radii'",
                    classes="text-caption text-grey mt-1",
                )
                v3.VDivider(classes="my-3")
                v3.VListSubheader("Grid", classes="px-0 text-uppercase")
                v3.VSlider(
                    v_model=("grid_divisions",),
                    min=GRID_DIVISIONS_MIN,
                    max=GRID_DIVISIONS_MAX,
                    step=1,
                    color="primary",
                    thumb_label="always",
                    density="compact",
                    hide_details=True,
                    classes="mt-4",
                )
                v3.VTextField(
                    v_model=("grid_spacing_manual",),
                    label="Manual spacing (A)",
                    type="number",
                    min=0,
                    step="any",
                    placeholder="Use slider value",
                    clearable=True,
                    density="compact",
                    hide_details=True,
                )
                html.Div(
                    v_text="grid_input_error",
                    classes="text-caption text-error",
                    style="min-height: 1.25em;",
                )
                v3.VListSubheader("Grid spacing D", classes="px-0 text-uppercase")
                html.Div(
                    v_text="grid_spacing_text",
                    classes="text-caption text-grey",
                )
                v3.VListSubheader(
                    "Grid points (x, y, z)", classes="px-0 text-uppercase"
                )
                html.Div(
                    v_text="grid_points_text",
                    classes="text-caption text-grey",
                )
                v3.VDivider(classes="my-3")
                v3.VListSubheader("Densf input", classes="px-0 text-uppercase")
                v3.VSwitch(
                    v_model=("write_densf_run",),
                    label="Write densf.run",
                    color="primary",
                    density="compact",
                    hide_details=True,
                )
                html.Div(
                    v_text="densf_run_message",
                    classes="text-caption text-grey",
                    style="white-space: normal; overflow-wrap: anywhere;",
                )
                v3.VDivider(classes="my-3")
                v3.VListSubheader("Files", classes="px-0 text-uppercase")
                html.Div(
                    v_text="run_file || 'no .run file'",
                    classes="text-caption text-grey text-truncate",
                    title=("run_file",),
                )
                html.Div(
                    v_text="setup_file || 'no parameter file'",
                    classes="text-caption text-grey text-truncate",
                    title=("setup_file",),
                )
                html.Div(
                    v_text="t41_file || 'no .t41 file'",
                    classes="text-caption text-grey text-truncate",
                    title=("t41_file",),
                )
                v3.VDivider(classes="my-3")
                v3.VListSubheader("T41 mapping", classes="px-0 text-uppercase")
                html.Div(
                    v_text="t41_map_text",
                    classes="text-caption text-grey",
                    style="white-space: normal; overflow-wrap: anywhere;",
                )
                v3.VDivider(classes="my-3")
                v3.VListSubheader("Selected atoms", classes="px-0 text-uppercase")
                html.Div(
                    v_text="selected_atoms_text",
                    classes="text-caption text-grey",
                    style="white-space: normal; overflow-wrap: anywhere;",
                )
                v3.VListSubheader("Fitted box", classes="px-0 text-uppercase")
                html.Div(
                    v_text="box_info_text",
                    classes="text-caption text-grey",
                    style="white-space: normal;",
                )
                v3.VDivider(classes="my-3")
                v3.VBtn(
                    "Reset camera",
                    variant="outlined",
                    size="small",
                    block=True,
                    prepend_icon="mdi-camera-retake",
                    click=ctrl.reset_camera,
                )
        with layout.content:
            with html.Div(style="position: relative; width: 100%; height: 100%;"):
                # VtkLocalView streams the scene geometry to the browser and
                # renders with vtk.js.  VtkRemoteView (server-side OpenGL
                # capture) segfaults in vtkWindowToImageFilter on macOS 26 +
                # VTK 9.7, so the local view is used for reliability.
                view = VtkLocalView(
                    render_window,
                    widgets=[orientation_widget],
                    picking_modes="['click']",
                    click=(ctrl.atom_clicked, "[$event]"),
                )
                ctrl.view_update = view.update
        with layout.footer:
            html.Div(
                v_text="status_text",
                style=(
                    "width: 100%; padding: 4px 12px; font: 12px/1.4 monospace;"
                    "color: (${status_ok ? '#9fdc9f' : '#ff8080'});"
                    "white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                ),
            )

    if run_path and setup_path:
        rebuild()
    elif t41_path:
        # No molecule loaded yet: report the T41 contents so the file button
        # gives feedback, and the map is built once a .run file arrives.
        refresh_atom_map()
        refresh_view()

    print(f"[BoxViewer] {state.status_text}")
    server.start(port=port, open_browser=open_browser)
