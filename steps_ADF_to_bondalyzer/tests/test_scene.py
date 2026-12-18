"""Tests for :mod:`boxviewer.scene` (headless VTK, no trame)."""

from __future__ import annotations

from pathlib import Path

import pytest
from boxmaker.atoms import AtomSelection, parse_atom_list
from boxmaker.box import compute_box
from boxmaker.runfile import parse_runfile
from boxmaker.setupfile import parse_setup_text
from boxviewer.bonds import resolve_bonds
from boxviewer.scene import (
    BOX_EDGES,
    ORIENTATION_WIDGET_VIEWPORT,
    SceneActors,
    build_scene,
    clear_scene,
    create_orientation_widget,
)
from boxviewer.style import BOND_TUBE_RADIUS
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkFiltersCore import vtkGlyph3D, vtkTubeFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
)

SETUP_TEXT = "atom list = 1-3\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\npad = 1.0\n"

#: vtkTubeFilter sides used by boxviewer.scene (SetNumberOfSides(12)).
TUBE_SIDES = 12


@pytest.fixture
def scene_inputs(mini_deck: Path) -> tuple:
    """Geometry, selection, box and bonds for the mini deck."""
    geometry = parse_runfile(mini_deck)
    setup = parse_setup_text(SETUP_TEXT)
    selection = parse_atom_list(setup.atom_list, geometry)
    box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
    bonds, _source = resolve_bonds(geometry)
    return geometry, selection, box, bonds


def _upstream_polydata(actor: vtkActor) -> vtkPolyData:
    """Return the polydata feeding ``actor``'s mapper (glyph/tube output)."""
    connection = actor.GetMapper().GetInputConnection(0, 0)
    assert connection is not None
    producer = connection.GetProducer()
    # The scene only ever feeds mappers from vtkGlyph3D / vtkTubeFilter.
    assert isinstance(producer, (vtkGlyph3D, vtkTubeFilter))
    producer.Update()  # the filters are lazy; re-run after in-place edits
    poly = producer.GetOutput()
    assert isinstance(poly, vtkPolyData)
    return poly


def visible_outlines_of(scene: SceneActors) -> list[vtkActor]:
    """The outline actors currently visible (elements with selected atoms)."""
    return [actor for actor in scene.outlines if actor.GetVisibility()]


def _sphere_point_count() -> int:
    """Return the point count of one tessellated sphere source."""
    probe = vtkSphereSource()
    probe.SetThetaResolution(24)
    probe.SetPhiResolution(24)
    probe.Update()
    return int(probe.GetOutput().GetNumberOfPoints())


def test_build_scene_creates_all_groups(scene_inputs: tuple) -> None:
    """Atoms, bonds, outlines and box actors are all present."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    assert scene.atoms and scene.bonds and scene.outlines and scene.box
    # Mini deck has elements C, O, H -> one atom actor per element.
    assert len(scene.atoms) == 3
    assert len(scene.bonds) == 1
    assert len(scene.box) == 1
    # One outline actor per element present in the geometry (a fixed set, so
    # selection updates never add or remove actors); subset 1-3 (C, C, O)
    # leaves the H outline hidden.
    assert len(scene.outlines) == 3
    visible_outlines = [a for a in scene.outlines if a.GetVisibility()]
    assert len(visible_outlines) == 2
    # Every actor is in the renderer.
    assert renderer.GetActors().GetNumberOfItems() == len(scene.all())


def test_atom_glyphs_cover_every_atom(scene_inputs: tuple) -> None:
    """The atom glyph actors together carry one sphere per atom."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    per_sphere = _sphere_point_count()
    points = sum(_upstream_polydata(actor).GetNumberOfPoints() for actor in scene.atoms)
    assert points == len(geometry.atoms) * per_sphere


def test_outline_glyphs_cover_only_subset(scene_inputs: tuple) -> None:
    """Outline actors carry exactly the subset atoms' glyphs."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    per_sphere = _sphere_point_count()
    points = sum(
        _upstream_polydata(actor).GetNumberOfPoints() for actor in scene.outlines
    )
    assert points == len(selection.atoms) * per_sphere


def test_bond_actor_has_one_tube_per_bond(scene_inputs: tuple) -> None:
    """The bonds actor carries one tube per bond pair."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    poly = _upstream_polydata(scene.bonds[0])
    # vtkTubeFilter tessellates each line into TUBE_SIDES quads.
    assert poly.GetNumberOfCells() == len(bonds) * TUBE_SIDES
    mapper = scene.bonds[0].GetMapper()
    connection = mapper.GetInputConnection(0, 0)
    assert connection is not None
    tube = connection.GetProducer()
    assert isinstance(tube, vtkTubeFilter)
    assert BOND_TUBE_RADIUS == pytest.approx(0.12 * 0.75)
    assert tube.GetRadius() == pytest.approx(BOND_TUBE_RADIUS)


def test_only_atom_actors_are_pickable(scene_inputs: tuple) -> None:
    """Picking selects atoms, never bonds, subset shells, or box edges."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    assert scene.atom_groups
    assert all(actor.GetPickable() for actor in scene.atoms)
    assert all(not actor.GetPickable() for actor in scene.bonds)
    assert all(not actor.GetPickable() for actor in scene.outlines)
    assert all(not actor.GetPickable() for actor in scene.box)


def test_orientation_widget_is_larger_and_axes_are_lowercase() -> None:
    """The orientation marker contains enlarged, attached axis label geometry."""
    interactor = vtkRenderWindowInteractor()
    widget = create_orientation_widget(interactor)
    marker = widget.GetOrientationMarker()
    assert isinstance(marker, vtkActor)
    mapper = marker.GetMapper()
    assert mapper is not None
    mapper.Update()
    polydata = mapper.GetInput()
    assert isinstance(polydata, vtkPolyData)
    assert polydata.GetNumberOfCells() > 0
    colors = polydata.GetCellData().GetScalars()
    assert colors is not None
    assert colors.GetName() == "AxisColors"
    assert {
        tuple(colors.GetTuple4(index)) for index in range(colors.GetNumberOfTuples())
    } == {
        (255.0, 0.0, 0.0, 255.0),
        (255.0, 255.0, 0.0, 255.0),
        (0.0, 128.0, 0.0, 255.0),
        (0.0, 0.0, 0.0, 0.0),
    }
    assert polydata.GetBounds()[1] > 1.0
    assert polydata.GetBounds()[3] > 1.0
    assert polydata.GetBounds()[5] > 1.0
    bounds = polydata.GetBounds()
    assert bounds[0] == pytest.approx(-bounds[1])
    assert bounds[2] == pytest.approx(-bounds[3])
    assert bounds[4] == pytest.approx(-bounds[5])
    assert widget.GetViewport() == pytest.approx(ORIENTATION_WIDGET_VIEWPORT)
    assert ORIENTATION_WIDGET_VIEWPORT[2] - ORIENTATION_WIDGET_VIEWPORT[0] == 0.375
    assert ORIENTATION_WIDGET_VIEWPORT[3] - ORIENTATION_WIDGET_VIEWPORT[1] == 0.375
    widget.SetEnabled(0)


def test_orientation_widget_is_enabled_but_not_interactive() -> None:
    """The marker is shown but must not hijack the camera.

    ``vtkOrientationMarkerWidget.SetEnabled`` resets the interactive flag to
    ON, so the widget must be enabled *before* ``InteractiveOff``.  An
    interactive marker is serialized to vtk.js as an interactive CameraSync
    widget, which freezes zoom, rotation, and picking in the browser.
    """
    render_window = vtkRenderWindow()
    render_window.AddRenderer(vtkRenderer())
    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    interactor.Initialize()
    widget = create_orientation_widget(interactor)
    assert widget.GetEnabled() == 1
    assert widget.GetInteractive() == 0
    widget.SetEnabled(0)


def test_box_edges_are_a_closed_hexahedron() -> None:
    """The 12 edge pairs cover all 8 corners, 3 edges per corner."""
    assert len(BOX_EDGES) == 12
    corners: set[int] = set()
    degree: dict[int, int] = {}
    for first, second in BOX_EDGES:
        corners.update((first, second))
        degree[first] = degree.get(first, 0) + 1
        degree[second] = degree.get(second, 0) + 1
    assert corners == set(range(8))
    assert all(count == 3 for count in degree.values())


def test_box_actor_has_twelve_tubes(scene_inputs: tuple) -> None:
    """The box actor carries 12 tube cells (one per edge)."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    poly = _upstream_polydata(scene.box[0])
    assert poly.GetNumberOfCells() == len(BOX_EDGES) * TUBE_SIDES


def test_visibility_toggles(scene_inputs: tuple) -> None:
    """Group visibility can be switched, and unknown groups raise."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    scene.set_visible("box", False)
    assert all(actor.GetVisibility() == 0 for actor in scene.box)
    scene.set_visible("box", True)
    assert all(actor.GetVisibility() == 1 for actor in scene.box)
    scene.set_visible("outlines", False)
    assert all(actor.GetVisibility() == 0 for actor in scene.outlines)
    with pytest.raises(KeyError):
        scene.set_visible("nope", True)


def test_set_group_visibility_applies_map(scene_inputs: tuple) -> None:
    """A visibility map is applied to every named group at once."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    scene.set_group_visibility({"atoms": False, "bonds": False, "box": True})
    assert all(actor.GetVisibility() == 0 for actor in scene.atoms)
    assert all(actor.GetVisibility() == 0 for actor in scene.bonds)
    assert all(actor.GetVisibility() == 1 for actor in scene.box)
    # Groups absent from the map keep their state: the C/O outlines of the
    # selection stay visible (the H outline was built hidden, no H selected).
    assert all(actor.GetVisibility() == 1 for actor in visible_outlines_of(scene))
    with pytest.raises(KeyError):
        scene.set_group_visibility({"nope": True})


def test_outline_actors_use_frontface_culling(scene_inputs: tuple) -> None:
    """The cyan outline trick relies on front-face culling being on."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    for actor in scene.outlines:
        assert actor.GetProperty().GetFrontfaceCulling() == 1
    for actor in scene.atoms:
        assert actor.GetProperty().GetFrontfaceCulling() == 0


def test_clear_scene_empties_renderer(scene_inputs: tuple) -> None:
    """After clearing, the renderer has no actors and groups are empty."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    clear_scene(renderer, scene)
    assert renderer.GetActors().GetNumberOfItems() == 0
    assert scene.all() == []


def test_scene_actors_defaults() -> None:
    """A fresh SceneActors is empty in every group."""
    scene = SceneActors()
    assert scene.all() == []


def test_no_bonds_gives_no_bond_actor(tmp_path: Path) -> None:
    """A molecule with no bonds builds a scene with an empty bonds group."""
    text = "System\n  Atoms\n    C 0 0 0\n    H 5 0 0\n  End\nEnd\n"
    path = tmp_path / "nobonds.deck"
    path.write_text(text, encoding="utf-8")
    geometry = parse_runfile(path)
    setup = parse_setup_text("atom list = 1\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\n")
    selection = parse_atom_list(setup.atom_list, geometry)
    box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds=[])
    assert scene.bonds == []
    assert scene.atoms and scene.box


def test_real_deck_scene(arwen_deck: Path) -> None:
    """The real deck + densftest-style setup builds a full scene."""
    geometry = parse_runfile(arwen_deck)
    setup = parse_setup_text(
        "atom list = B23, C26, C28, C30\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\npad = 1.0\n"
    )
    selection = parse_atom_list(setup.atom_list, geometry)
    box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
    bonds, source = resolve_bonds(geometry)
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    assert source == "file"
    assert len(scene.atoms) == 3  # C, H, B
    assert len(scene.outlines) == 3  # one per element; H outline hidden
    assert len(visible_outlines_of(scene)) == 2  # B, C selected
    assert len(scene.bonds) == 1
    assert renderer.GetActors().GetNumberOfItems() == len(scene.all())


def test_atom_scale_defaults_to_one(scene_inputs: tuple) -> None:
    """A freshly built scene reports scale 1.0 (CPK sizes)."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    assert scene.atom_scale == 1.0


def test_set_atom_scale_scales_glyphs(scene_inputs: tuple) -> None:
    """set_atom_scale multiplies every atom/outline glyph factor."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    base_factors = [glyph.GetScaleFactor() for glyph, _ in scene._glyphs]
    assert base_factors and all(f > 0 for f in base_factors)

    scene.set_atom_scale(2.0)
    assert scene.atom_scale == 2.0
    for (glyph, base), before in zip(scene._glyphs, base_factors):
        assert glyph.GetScaleFactor() == pytest.approx(base * 2.0)
        assert base == pytest.approx(before)

    scene.set_atom_scale(0.5)
    for glyph, base in scene._glyphs:
        assert glyph.GetScaleFactor() == pytest.approx(base * 0.5)


def test_set_atom_scale_changes_glyph_geometry(mini_deck: Path) -> None:
    """For a single atom, the glyph bounds width equals the sphere diameter."""
    geometry = parse_runfile(mini_deck)
    setup = parse_setup_text("atom list = 1\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\n")
    selection = parse_atom_list(setup.atom_list, geometry)
    box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
    bonds, _source = resolve_bonds(geometry)
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)

    # First outline glyph is the single selected C atom (one point).
    glyph = scene._glyphs[len(scene.atoms)][0]
    glyph.Update()
    bounds = glyph.GetOutput().GetBounds()
    width_before = bounds[1] - bounds[0]

    scene.set_atom_scale(2.0)
    glyph.Update()
    bounds = glyph.GetOutput().GetBounds()
    width_after = bounds[1] - bounds[0]
    assert width_after == pytest.approx(2.0 * width_before)


def test_scale_survives_clear_scene(scene_inputs: tuple) -> None:
    """clear_scene drops glyph handles; rescaling afterwards is a no-op."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    clear_scene(renderer, scene)
    scene.set_atom_scale(1.5)  # must not raise
    assert scene.atom_scale == 1.5


def test_update_selection_retargets_glyphs_in_place(scene_inputs: tuple) -> None:
    """update_selection keeps actor identity and follows the new subset."""
    geometry, _selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(
        renderer, geometry, parse_atom_list("1-3", geometry), box, bonds
    )
    before = list(scene.outlines)
    per_sphere = _sphere_point_count()

    # Select the H atom (index 4): the H outline appears, C/O hide.
    scene.update_selection(parse_atom_list("4", geometry))
    assert scene.outlines == before  # same actor objects, no add/remove
    assert renderer.GetActors().GetNumberOfItems() == len(scene.all())
    visible = visible_outlines_of(scene)
    assert len(visible) == 1
    assert _upstream_polydata(visible[0]).GetNumberOfPoints() == per_sphere  # one glyph

    # Back to a C+O selection.
    scene.update_selection(parse_atom_list("1,3", geometry))
    visible = visible_outlines_of(scene)
    assert len(visible) == 2
    assert (
        sum(_upstream_polydata(a).GetNumberOfPoints() for a in visible)
        == 2 * per_sphere
    )


def test_update_selection_empty_hides_all_outlines(scene_inputs: tuple) -> None:
    """An empty selection hides every outline (never a zero-point glyph)."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    empty = AtomSelection(atoms=())
    scene.update_selection(empty)
    assert all(actor.GetVisibility() == 0 for actor in scene.outlines)


def test_outlines_toggle_skips_empty_elements(scene_inputs: tuple) -> None:
    """Re-showing the outlines group keeps elements with no atoms hidden."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    scene.update_selection(parse_atom_list("4", geometry))  # only H has points
    scene.set_visible("outlines", True)
    visible = visible_outlines_of(scene)
    assert len(visible) == 1
    assert _upstream_polydata(visible[0]).GetNumberOfPoints() > 0


def test_update_box_moves_corners_in_place(scene_inputs: tuple) -> None:
    """update_box retargets the box input; the actor keeps its identity."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    box_actor = scene.box[0]
    box_input = scene._box_input
    assert box_input is not None
    bounds_before = box_input.GetBounds()

    setup = parse_setup_text(
        "atom list = 4\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\npad = 1.0\n"
    )
    other = compute_box(
        parse_atom_list("4", geometry).atoms,
        setup.v1,
        setup.v2,
        setup.v3,
        pad=setup.pad,
    )
    scene.update_box(other)
    assert scene.box == [box_actor]
    corners = other.corners()
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    zs = [corner[2] for corner in corners]
    bounds_after = box_input.GetBounds()
    assert bounds_after[0] == pytest.approx(min(xs))
    assert bounds_after[1] == pytest.approx(max(xs))
    assert bounds_after[2] == pytest.approx(min(ys))
    assert bounds_after[3] == pytest.approx(max(ys))
    assert bounds_after[4] == pytest.approx(min(zs))
    assert bounds_after[5] == pytest.approx(max(zs))
    assert bounds_after != bounds_before


def test_atom_scale_survives_updates(scene_inputs: tuple) -> None:
    """A scale set before an in-place update is not reset by it."""
    geometry, selection, box, bonds = scene_inputs
    renderer = vtkRenderer()
    scene = build_scene(renderer, geometry, selection, box, bonds)
    scene.set_atom_scale(2.0)
    scene.update_selection(parse_atom_list("4", geometry))
    scene.update_box(box)
    assert scene.atom_scale == 2.0
    for glyph, base in scene._glyphs:
        assert glyph.GetScaleFactor() == pytest.approx(base * 2.0)
