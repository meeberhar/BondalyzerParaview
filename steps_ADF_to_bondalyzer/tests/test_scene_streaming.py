"""Regression tests for streaming scene updates to vtk.js.

BoxViewer runs as a trame ``VtkLocalView``: every atom click pushes a scene
delta to the browser, where vtk.js keeps one proxy per object keyed by
``trame_vtk.reference_id(obj)`` -- the raw C++ pointer address.  The original
click handler tore the whole scene down (``clear_scene``) and rebuilt it
(``build_scene``); the allocator then recycled the freed objects' addresses, so
"new" actors arrived in the browser under the ids of dead ones.  vtk.js mutated
the stale proxies -- fresh points mixed with stale cells -- which drew ghost
surfaces through the molecule and faceted the box (observed live, Safari).

These tests run the *real* trame-vtk serializer headlessly (no server, no
browser) over simulated click cycles and pin the invariant that fixes it:
**selection and box updates must not change the identity of any actor.**
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from boxmaker.atoms import parse_atom_list
from boxmaker.box import Box, compute_box
from boxmaker.runfile import RunfileGeometry, parse_runfile
from boxmaker.setupfile import Setup, parse_setup_text
from boxviewer.bonds import resolve_bonds
from boxviewer.scene import build_scene, clear_scene
from trame_vtk import reference_id
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow

try:
    from trame_vtk.modules.vtk.serializers import (
        initialize_serializers,
        serialize,
    )
    from trame_vtk.modules.vtk.serializers.synchronization_context import (
        SynchronizationContext,
    )

    TRAME_VTK_SERIALIZER = True
except ImportError:  # pragma: no cover - trame-vtk is a project dependency
    TRAME_VTK_SERIALIZER = False

pytestmark = pytest.mark.skipif(
    not TRAME_VTK_SERIALIZER, reason="trame-vtk serializers not importable"
)

SETUP_TEXT = "atom list = 1-2\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\npad = 1.0\n"


def _renderer_with_window() -> tuple[vtkRenderer, vtkRenderWindow]:
    """An offscreen render window + renderer, as ``app._init_render_context`` builds.

    Both objects are returned: VTK keeps only a raw pointer from renderer to
    window, so the caller must hold the window for the scene to stay serializable.
    """
    renderer = vtkRenderer()
    window = vtkRenderWindow()
    window.AddRenderer(renderer)
    window.SetOffScreenRendering(1)
    return renderer, window


def _scene_inputs(
    mini_deck: Path,
) -> tuple[RunfileGeometry, Setup, Box, Sequence[tuple[int, int]]]:
    """Geometry, setup, initial selection/box and bonds for the mini deck."""
    geometry = parse_runfile(mini_deck)
    setup = parse_setup_text(SETUP_TEXT)
    selection = parse_atom_list(setup.atom_list, geometry)
    box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
    bonds, _source = resolve_bonds(geometry)
    return geometry, setup, box, bonds


def _serialize_scene(
    renderer: vtkRenderer, context: SynchronizationContext
) -> dict[str, str]:
    """Serialize ``renderer``'s scene and return ``{object id: type name}``.

    Mirrors what ``VtkLocalView.update()`` sends: the render window is walked
    through the registered serializers and every object that reaches the
    browser carries a ``reference_id``.
    """
    initialize_serializers()
    window = renderer.GetRenderWindow()
    instance = serialize(None, window, "view-under-test", context, 1)
    assert instance is not None
    found: dict[str, str] = {}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if "id" in node and "type" in node:
                found[str(node["id"])] = str(node["type"])
            for dep in node.get("dependencies", []):
                walk(dep)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(instance)
    return found


def _actor_ids(ids: dict[str, str]) -> set[str]:
    """The ids in a serialized scene that belong to actors."""
    return {key for key, type_name in ids.items() if type_name == "vtkActor"}


def test_teardown_rebuild_recycles_actor_ids(mini_deck: Path) -> None:
    """The old click path (clear + rebuild) collides with the previous scene.

    This pins the *bug*: with the freed actors garbage-collected, the rebuilt
    scene reuses actor addresses, so the browser receives new actors under the
    ids of proxies it already owns.  If this test ever stops colliding the
    allocator behaviour changed, not the bug -- re-read the module docstring.
    """
    geometry, setup, box, bonds = _scene_inputs(mini_deck)
    renderer, _window = _renderer_with_window()
    context = SynchronizationContext()

    scene = build_scene(
        renderer,
        geometry,
        parse_atom_list("1-2", geometry),
        box,
        bonds,
        reset_camera=False,
    )
    previous = _actor_ids(_serialize_scene(renderer, context))

    # Address recycling is allocator-state dependent, so a couple of cycles
    # can (rarely) miss; a run of click-length rebuilds makes a collision
    # certain, which is what a user's session does.
    last = geometry.atoms[-1].index
    collisions = 0
    for step in range(25):
        extra = 3 + step % (last - 2)
        clear_scene(renderer, scene)
        del scene  # free the VTK objects, as the app's GC does after a click
        selection = parse_atom_list(f"1-2,{extra}", geometry)
        box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
        scene = build_scene(  # noqa: F841 -- rebound each loop; the old one is freed
            renderer, geometry, selection, box, bonds, reset_camera=False
        )
        current = _actor_ids(_serialize_scene(renderer, context))
        collisions += len(previous & current)
        previous = current
    assert collisions > 0, (
        "teardown/rebuild no longer recycles actor ids; the streaming model "
        "may have changed -- verify the incremental path is still needed"
    )


def test_incremental_updates_keep_actor_identity(mini_deck: Path) -> None:
    """Selection/box updates never change the set of actor ids.

    This is the fix: one build per loaded file, then ``update_selection`` and
    ``update_box`` mutate the glyph/tube inputs in place, so every actor keeps
    its ``reference_id`` and the browser mutates its existing proxies.
    """
    geometry, setup, box, bonds = _scene_inputs(mini_deck)
    renderer, _window = _renderer_with_window()
    context = SynchronizationContext()

    scene = build_scene(
        renderer,
        geometry,
        parse_atom_list("1-2", geometry),
        box,
        bonds,
        reset_camera=False,
    )
    stable = {reference_id(actor) for actor in scene.all()}
    assert stable

    for extra in range(3, geometry.atoms[-1].index + 1):
        selection = parse_atom_list(f"1-2,{extra}", geometry)
        box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
        scene.update_selection(selection)
        scene.update_box(box)
        assert {reference_id(actor) for actor in scene.all()} == stable
        assert _actor_ids(_serialize_scene(renderer, context)) <= stable


def test_incremental_updates_only_stream_live_objects(mini_deck: Path) -> None:
    """Every id in every delta belongs to a live object of the current scene.

    A hidden actor legitimately drops its mapper/property from the delta and
    re-streams them (under the same ids) when shown again -- safe, because
    those ids name live objects.  The address-recycling bug is the opposite:
    a delta id that names a *dead* object whose address a new object now
    occupies.  Dataset ids are keyed ``<mapper id>-dataset`` by trame-vtk, so
    they must key off a live mapper.
    """
    geometry, setup, box, bonds = _scene_inputs(mini_deck)
    renderer, _window = _renderer_with_window()
    context = SynchronizationContext()

    scene = build_scene(
        renderer,
        geometry,
        parse_atom_list("1-2", geometry),
        box,
        bonds,
        reset_camera=False,
    )
    live_actors = {reference_id(actor) for actor in scene.all()}
    live_mappers = {reference_id(actor.GetMapper()) for actor in scene.all()}
    for extra in range(3, geometry.atoms[-1].index + 1):
        selection = parse_atom_list(f"1-2,{extra}", geometry)
        box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
        scene.update_selection(selection)
        scene.update_box(box)
        ids = _serialize_scene(renderer, context)
        for obj_id, type_name in ids.items():
            if type_name == "vtkActor":
                assert obj_id in live_actors, f"dead actor id streamed: {obj_id}"
            elif type_name == "vtkPolyDataMapper":
                assert obj_id in live_mappers, f"dead mapper id streamed: {obj_id}"
            elif obj_id.endswith("-dataset"):
                assert obj_id[: -len("-dataset")] in live_mappers


def test_reference_id_is_object_address() -> None:
    """``reference_id`` is the C++ pointer, so freed objects' ids get reused."""
    from vtkmodules.vtkRenderingCore import vtkActor

    actor = vtkActor()
    # __this__ is the pybind11 capsule exposing the C++ pointer; the typed
    # stubs do not declare it.
    this_pointer: str = actor.__this__  # type: ignore[attr-defined]
    assert reference_id(actor) == this_pointer[1:17]
