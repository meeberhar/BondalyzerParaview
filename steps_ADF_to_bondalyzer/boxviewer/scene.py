"""Build the VTK scene: ball-and-stick molecule plus the BoxMaker box.

Pure VTK, no trame: :func:`build_scene` adds actors to a supplied
``vtkRenderer`` and returns handles for toggling and teardown, so the scene can
be built headless in tests and streamed by trame in the app.

Actor groups (values are lists of ``vtkActor``):

- ``atoms``: one glyph actor per element (sphere glyphs scaled by covalent
  radius, CPK colors), the ball-and-stick convention of
  ``BondalyzerParaView/trame_viewer.py``.
- ``bonds``: one tube actor over the bond line segments.
- ``outlines``: enlarged, front-face-culled cyan spheres on the subset atoms;
  culling leaves only the back-face silhouette, which reads as an outline.
  One actor per element **present in the geometry** (a fixed set), so a
  selection change never adds or removes actors.
- ``box``: twelve tube edges of the fitted box.

**Streaming invariant.** Under trame's ``VtkLocalView`` the browser keys its
vtk.js proxies by ``reference_id(obj)`` -- the raw C++ pointer address.  Tearing
the scene down and rebuilding it per atom click recycles those addresses, and
the browser then mutates stale proxies (ghost surfaces; the original bug).
A loaded file therefore builds its scene **once**; selection and box changes
mutate the persistent input polydata in place via
:meth:`SceneActors.update_selection` and :meth:`SceneActors.update_box`,
exactly the pattern ``gba_topology2/src/sphere_viewer.py`` uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from boxmaker.atoms import AtomSelection
from boxmaker.box import Box
from boxmaker.runfile import Atom, RunfileGeometry
from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints, vtkUnsignedCharArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import vtkAppendPolyData, vtkGlyph3D, vtkTubeFilter
from vtkmodules.vtkFiltersGeneral import vtkTransformFilter
from vtkmodules.vtkFiltersSources import vtkArrowSource, vtkSphereSource
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindowInteractor,
)
from vtkmodules.vtkRenderingFreeType import vtkVectorText

from boxviewer.style import (
    BALL_AND_STICK_SCALE,
    BOND_COLOR,
    BOND_TUBE_RADIUS,
    BOX_COLOR,
    BOX_TUBE_RADIUS,
    OUTLINE_COLOR,
    OUTLINE_SCALE,
    get_covalent_radius,
    get_cpk_color,
)

__all__ = [
    "BOX_EDGES",
    "ORIENTATION_WIDGET_VIEWPORT",
    "SceneActors",
    "build_scene",
    "clear_scene",
    "create_orientation_widget",
]

#: The 12 edges of a hexahedron as corner-index pairs, matching the corner
#: order of :meth:`boxmaker.box.Box.corners`
#: (000, 100, 010, 110, 001, 101, 011, 111).
BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),  # edges along axis 1
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),  # edges along axis 2
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),  # edges along axis 3
)

#: Sphere tessellation, same as trame_viewer.
_SPHERE_RESOLUTION: int = 24

# The 37.5% square view occupies the upper-right corner of the viewer.
ORIENTATION_WIDGET_VIEWPORT: tuple[float, float, float, float] = (
    0.615,
    0.615,
    0.99,
    0.99,
)


def _append_colored_geometry(
    appender: vtkAppendPolyData,
    source: vtkArrowSource | vtkVectorText,
    transform: vtkTransform,
    color: tuple[int, int, int],
) -> None:
    """Append one transformed, uniformly colored geometry piece."""
    transformed = vtkTransformFilter()
    transformed.SetInputConnection(source.GetOutputPort())
    transformed.SetTransform(transform)
    transformed.Update()

    polydata = vtkPolyData()
    polydata.DeepCopy(transformed.GetOutput())
    colors = vtkUnsignedCharArray()
    colors.SetName("AxisColors")
    colors.SetNumberOfComponents(4)
    colors.SetNumberOfTuples(polydata.GetNumberOfCells())
    for cell_id in range(polydata.GetNumberOfCells()):
        colors.SetTypedTuple(cell_id, (*color, 255))
    polydata.GetCellData().SetScalars(colors)
    appender.AddInputData(polydata)


def create_orientation_widget(
    interactor: vtkRenderWindowInteractor,
) -> vtkOrientationMarkerWidget:
    """Create a large upper-right orientation widget with attached axis labels.

    Args:
        interactor: Render-window interactor used by the widget.

    Returns:
        An enabled, non-interactive orientation widget. Its 37.5% viewport
        square is 150% of the previous marker size. Axis arrows and their
        lowercase labels share one geometry actor, so labels follow rotations.
    """
    geometry = vtkAppendPolyData()
    axis_specs: tuple[
        tuple[str, tuple[int, int, int], tuple[float, float, float], str],
        ...,
    ] = (
        ("x", (255, 0, 0), (1.08, -0.08, 0.0), "x"),
        ("y", (255, 255, 0), (-0.08, 1.08, 0.0), "y"),
        ("z", (0, 128, 0), (0.12, 0.12, 1.08), "z"),
    )
    for axis, color, label_position, label in axis_specs:
        arrow = vtkArrowSource()
        arrow.SetShaftRadius(0.03)
        arrow.SetTipRadius(0.09)
        arrow.SetTipLength(0.2)
        arrow.Update()

        arrow_transform = vtkTransform()
        if axis == "y":
            arrow_transform.RotateZ(90)
        elif axis == "z":
            arrow_transform.RotateY(-90)
        _append_colored_geometry(geometry, arrow, arrow_transform, color)

        text = vtkVectorText()
        text.SetText(label)
        text_transform = vtkTransform()
        text_transform.Translate(*label_position)
        text_transform.Scale(0.2, 0.2, 0.2)
        _append_colored_geometry(geometry, text, text_transform, color)

    geometry.Update()
    # Symmetric bounds keep vtk.js rotation centered on the axis intersection.
    bounds = geometry.GetOutput().GetBounds()
    anchor_extent = max(abs(bound) for bound in bounds) + 0.05
    anchor_points = vtkPoints()
    for x in (-anchor_extent, anchor_extent):
        for y in (-anchor_extent, anchor_extent):
            for z in (-anchor_extent, anchor_extent):
                anchor_points.InsertNextPoint(x, y, z)
    centered_bounds = vtkPolyData()
    centered_bounds.SetPoints(anchor_points)
    anchor_lines = vtkCellArray()
    for corner_id in range(8):
        for bit in (1, 2, 4):
            neighbor_id = corner_id ^ bit
            if corner_id < neighbor_id:
                anchor_lines.InsertNextCell(2)
                anchor_lines.InsertCellPoint(corner_id)
                anchor_lines.InsertCellPoint(neighbor_id)
    centered_bounds.SetLines(anchor_lines)
    invisible_colors = vtkUnsignedCharArray()
    invisible_colors.SetName("AxisColors")
    invisible_colors.SetNumberOfComponents(4)
    invisible_colors.SetNumberOfTuples(anchor_lines.GetNumberOfCells())
    for cell_id in range(anchor_lines.GetNumberOfCells()):
        invisible_colors.SetTypedTuple(cell_id, (0, 0, 0, 0))
    centered_bounds.GetCellData().SetScalars(invisible_colors)
    geometry.AddInputData(centered_bounds)
    geometry.Update()

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(geometry.GetOutputPort())
    mapper.SetScalarModeToUseCellData()
    mapper.SetColorModeToDirectScalars()
    actor = vtkActor()
    actor.SetMapper(mapper)

    widget = vtkOrientationMarkerWidget()
    widget.SetOrientationMarker(actor)
    widget.SetInteractor(interactor)
    widget.SetViewport(*ORIENTATION_WIDGET_VIEWPORT)
    # Enable before disabling interaction: ``SetEnabled`` resets the
    # interactive flag to ON, so calling ``InteractiveOff`` first is a no-op
    # (VTK warns "Set interactor and Enabled before changing interaction").
    # An interactive marker is serialized to vtk.js as an interactive
    # CameraSync widget, which hijacks the main camera and freezes zoom,
    # rotation, and picking in the browser.
    widget.SetEnabled(1)
    widget.InteractiveOff()
    return widget


@dataclass
class SceneActors:
    """Actors created by :func:`build_scene`, grouped for toggling.

    Attributes:
        atoms: Ball actors, one per element present.
        bonds: Stick actor (empty list when there are no bonds).
        outlines: Cyan silhouette actors, one per element present in the
            geometry; an element with no selected atoms renders nothing.
        box: The box edge actor.
        atom_groups: Pickable ball actor and the atoms represented by it.
    """

    atoms: list[vtkActor] = field(default_factory=list)
    bonds: list[vtkActor] = field(default_factory=list)
    outlines: list[vtkActor] = field(default_factory=list)
    box: list[vtkActor] = field(default_factory=list)
    atom_groups: list[tuple[vtkActor, tuple[Atom, ...]]] = field(default_factory=list)
    # (glyph filter, base scale factor) for every sphere-glyph actor, so
    # :meth:`set_atom_scale` can rescale atoms and outlines together.
    _glyphs: list[tuple[vtkGlyph3D, float]] = field(default_factory=list)
    _scale: float = 1.0
    # Persistent inputs mutated by the update_* methods (streaming invariant:
    # the actors and filters above are never replaced, only their data).
    _outline_inputs: dict[str, vtkPolyData] = field(default_factory=dict)
    _outline_actors: dict[str, vtkActor] = field(default_factory=dict)
    _box_input: vtkPolyData | None = None
    _outlines_visible: bool = True

    def all(self) -> list[vtkActor]:
        """Return every actor in the scene."""
        return [*self.atoms, *self.bonds, *self.outlines, *self.box]

    def set_visible(self, group: str, visible: bool) -> None:
        """Show or hide one named group (``atoms``/``bonds``/``outlines``/``box``).

        Raises:
            KeyError: If ``group`` is not a known group name.
        """
        if group not in ("atoms", "bonds", "outlines", "box"):
            raise KeyError(f"unknown actor group {group!r}")
        if group == "outlines":
            self._outlines_visible = bool(visible)
            # An outline whose element has no selected atoms has an empty
            # input; showing it would stream a points-only dataset over the
            # cells the browser already holds.  Keep such actors hidden.
            for symbol, actor in self._outline_actors.items():
                has_points = self._outline_inputs[symbol].GetNumberOfPoints() > 0
                actor.SetVisibility(bool(visible) and has_points)
            return
        for actor in getattr(self, group):
            actor.SetVisibility(bool(visible))

    def set_group_visibility(self, visible: dict[str, bool]) -> None:
        """Apply a whole visibility map at once (used when a scene is rebuilt).

        Args:
            visible: Mapping of group name (``atoms``/``bonds``/``outlines``/
                ``box``) to its desired visibility.  Groups absent from the
                map keep their current state.

        Raises:
            KeyError: If a key is not a known group name.
        """
        for group, flag in visible.items():
            self.set_visible(group, bool(flag))

    def set_atom_scale(self, factor: float) -> None:
        """Scale all atom (and outline) spheres by ``factor`` relative to CPK.

        Args:
            factor: Multiplier applied to each glyph's base diameter; 1.0 is
                the default covalent-radius rendering.
        """
        self._scale = float(factor)
        for glyph, base in self._glyphs:
            glyph.SetScaleFactor(base * self._scale)
            glyph.Update()

    @property
    def atom_scale(self) -> float:
        """The current atom size multiplier (1.0 = CPK default)."""
        return self._scale

    def update_selection(self, selection: AtomSelection) -> None:
        """Point the outline glyphs at ``selection`` without new actors.

        Each per-element outline actor keeps its identity (see the module
        docstring's streaming invariant); only the input point clouds are
        rebuilt.  An element with no selected atoms hides its actor: a glyph
        over zero points would stream a points-only dataset over the stale
        cells the browser already holds.

        Args:
            selection: The atoms to outline; may be empty.
        """
        by_element = _group_by_element(selection.atoms)
        for symbol, poly in self._outline_inputs.items():
            atoms = by_element.get(symbol, [])
            poly.SetPoints(_points_of(atoms))
            poly.Modified()
            actor = self._outline_actors[symbol]
            actor.SetVisibility(bool(atoms) and self._outlines_visible)

    def update_box(self, box: Box) -> None:
        """Move the box edges to ``box`` without a new actor.

        Args:
            box: The (re)fitted box; the actor keeps its identity.
        """
        if self._box_input is None:
            return
        points = vtkPoints()
        for corner in box.corners():
            points.InsertNextPoint(float(corner[0]), float(corner[1]), float(corner[2]))
        self._box_input.SetPoints(points)
        self._box_input.Modified()


def _atom_scale(atom: Atom) -> float:
    """Return the sphere diameter for ``atom`` (vtkSphereSource r=0.5)."""
    return 2.0 * get_covalent_radius(atom.symbol) * BALL_AND_STICK_SCALE


def _points_of(atoms: Sequence[Atom]) -> vtkPoints:
    """Return a ``vtkPoints`` with one point per atom, in the given order."""
    points = vtkPoints()
    for atom in atoms:
        points.InsertNextPoint(atom.xyz[0], atom.xyz[1], atom.xyz[2])
    return points


def _sphere_glyph_actor(
    atoms: Sequence[Atom],
    scale: float,
    color: tuple[float, float, float],
    outline: bool,
    poly: vtkPolyData | None = None,
) -> tuple[vtkActor, vtkGlyph3D, vtkPolyData]:
    """Return a sphere-glyph actor over ``atoms``, its glyph filter, and its input.

    Args:
        atoms: Atoms to mark (positions are read from ``atom.xyz``).
        scale: Sphere diameter in angstroms.
        color: RGB in 0-1.
        outline: When ``True``, render only the back-face silhouette (cyan
            outline trick) with lighting suppressed.
        poly: Existing input polydata to feed the glyph (its points are
            replaced).  ``None`` creates a fresh one.  Passing a persistent
            polydata is what lets :meth:`SceneActors.update_selection` change
            the glyphs without changing the actor's streamed identity.

    Returns:
        ``(actor, glyph filter, input polydata)``.
    """
    if poly is None:
        poly = vtkPolyData()
    poly.SetPoints(_points_of(atoms))

    sphere = vtkSphereSource()
    sphere.SetRadius(0.5)
    sphere.SetThetaResolution(_SPHERE_RESOLUTION)
    sphere.SetPhiResolution(_SPHERE_RESOLUTION)

    glyph = vtkGlyph3D()
    glyph.SetSourceConnection(sphere.GetOutputPort())
    glyph.SetInputData(poly)
    glyph.ScalingOn()
    glyph.SetScaleModeToDataScalingOff()
    glyph.SetScaleFactor(scale)

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(glyph.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    if outline:
        actor.PickableOff()
        prop.FrontfaceCullingOn()
        prop.SetAmbient(1.0)
        prop.SetDiffuse(0.0)
        prop.SetSpecular(0.0)
    else:
        prop.SetAmbient(0.35)
        prop.SetDiffuse(0.75)
        prop.SetSpecular(0.5)
        prop.SetSpecularPower(40)
    return actor, glyph, poly


def _lines_actor(
    points: vtkPoints,
    edges: Sequence[tuple[int, int]],
    radius: float,
    color: tuple[float, float, float],
) -> vtkActor:
    """Return a tube actor for ``edges`` (index pairs into ``points``)."""
    actor, _poly = _lines_actor_with_input(points, edges, radius, color)
    return actor


def _lines_actor_with_input(
    points: vtkPoints,
    edges: Sequence[tuple[int, int]],
    radius: float,
    color: tuple[float, float, float],
) -> tuple[vtkActor, vtkPolyData]:
    """Return a tube actor for ``edges`` and its persistent input polydata.

    The input is exposed so :meth:`SceneActors.update_box` can move the box
    corners in place; the lines (topology) never change, only the points.
    """
    lines = vtkCellArray()
    for first, second in edges:
        line = vtkIdList()
        line.InsertNextId(first)
        line.InsertNextId(second)
        lines.InsertNextCell(line)

    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(lines)

    tube = vtkTubeFilter()
    tube.SetInputData(poly)
    tube.SetRadius(radius)
    tube.SetNumberOfSides(12)

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(tube.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.PickableOff()
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetAmbient(0.35)
    prop.SetDiffuse(0.75)
    prop.SetSpecular(0.5)
    prop.SetSpecularPower(40)
    return actor, poly


def _group_by_element(atoms: Sequence[Atom]) -> dict[str, list[Atom]]:
    """Return atoms bucketed by element symbol, preserving file order."""
    groups: dict[str, list[Atom]] = {}
    for atom in atoms:
        groups.setdefault(atom.symbol, []).append(atom)
    return groups


def build_scene(
    renderer: vtkRenderer,
    geometry: RunfileGeometry,
    selection: AtomSelection,
    box: Box,
    bonds: Sequence[tuple[int, int]],
    reset_camera: bool = True,
) -> SceneActors:
    """Add the molecule and box actors to ``renderer``.

    Args:
        renderer: Target renderer (cleared by the caller if needed).
        geometry: All atoms of the molecule.
        selection: The subset the box was fitted to.
        box: The fitted box.
        bonds: Bonded 1-based index pairs.
        reset_camera: Reset the renderer camera to include the new scene.

    Returns:
        The created :class:`SceneActors`.
    """
    scene = SceneActors()
    element_groups = _group_by_element(geometry.atoms)

    # Atoms: one actor per element so each CPK color is a plain actor color.
    for symbol, atoms in element_groups.items():
        red, green, blue = get_cpk_color(symbol)
        base_scale = _atom_scale(atoms[0])
        actor, glyph, _poly = _sphere_glyph_actor(
            atoms,
            scale=base_scale,
            color=(red / 255.0, green / 255.0, blue / 255.0),
            outline=False,
        )
        renderer.AddActor(actor)
        scene.atoms.append(actor)
        scene.atom_groups.append((actor, tuple(atoms)))
        scene._glyphs.append((glyph, base_scale))

    # Bonds: line segments between bonded atoms, as tubes.
    if bonds:
        points = vtkPoints()
        index_to_point: dict[int, int] = {}
        for atom in geometry.atoms:
            index_to_point[atom.index] = points.InsertNextPoint(
                atom.xyz[0], atom.xyz[1], atom.xyz[2]
            )
        edges = [
            (index_to_point[first], index_to_point[second])
            for first, second in bonds
            if first in index_to_point and second in index_to_point
        ]
        if edges:
            actor = _lines_actor(points, edges, BOND_TUBE_RADIUS, BOND_COLOR)
            renderer.AddActor(actor)
            scene.bonds.append(actor)

    # Subset outlines: enlarged cyan silhouettes, one actor per element
    # present in the geometry (a fixed set), grouped by element so the
    # enlargement follows each element's atom scale.  An element with no
    # selected atoms starts hidden; :meth:`SceneActors.update_selection`
    # swaps the input points and toggles visibility as the selection changes.
    selected_by_element = _group_by_element(selection.atoms)
    for symbol, atoms in element_groups.items():
        base_scale = OUTLINE_SCALE * _atom_scale(atoms[0])
        shown = selected_by_element.get(symbol, [])
        poly = vtkPolyData()
        actor, glyph, _ = _sphere_glyph_actor(
            shown,
            scale=base_scale,
            color=OUTLINE_COLOR,
            outline=True,
            poly=poly,
        )
        actor.SetVisibility(bool(shown))
        renderer.AddActor(actor)
        scene.outlines.append(actor)
        scene._glyphs.append((glyph, base_scale))
        scene._outline_inputs[symbol] = poly
        scene._outline_actors[symbol] = actor

    # Box: 12 edges of the fitted box, on a persistent input so the box can
    # be refitted in place.
    box_points = vtkPoints()
    for corner in box.corners():
        box_points.InsertNextPoint(float(corner[0]), float(corner[1]), float(corner[2]))
    box_actor, box_input = _lines_actor_with_input(
        box_points, BOX_EDGES, BOX_TUBE_RADIUS, BOX_COLOR
    )
    renderer.AddActor(box_actor)
    scene.box.append(box_actor)
    scene._box_input = box_input

    if reset_camera:
        renderer.ResetCamera()
    return scene


def clear_scene(renderer: vtkRenderer, scene: SceneActors) -> None:
    """Remove ``scene``'s actors from ``renderer`` and empty the group lists."""
    for actor in scene.all():
        renderer.RemoveActor(actor)
    scene.atoms.clear()
    scene.bonds.clear()
    scene.outlines.clear()
    scene.box.clear()
    scene.atom_groups.clear()
    scene._glyphs.clear()
    scene._outline_inputs.clear()
    scene._outline_actors.clear()
    scene._box_input = None
