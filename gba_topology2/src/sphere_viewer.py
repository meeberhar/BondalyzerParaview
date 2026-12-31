"""Sphere Viewer Subroutine for gba_topology2.

Step 2 Interactive Viewer:
- Displays atom sphere, raw critical points (minima, maxima, saddles), and micro-cluster boundary rings.
- Interactive 3D Picking: Clicking directly on a cluster or CP in the 3D viewport or sidebar table
  immediately opens its inspector card displaying all constituent CPs, coordinates, scalar values,
  angular radius, and local Euler index.
- Clean separation from algorithmic subroutines: imports mesh_geometry, morse_detector, and micro_cluster.

Run with:
    uv run python -m gba_topology2.src.sphere_viewer Pd_20K.plt
or:
    uv run python gba_topology2/src/sphere_viewer.py Pd_20K.plt
"""

import argparse
import copy
import json
import math
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast

import numpy as np
import numpy.typing as npt

# VTK Imports
from vtkmodules.util import numpy_support
from vtkmodules.vtkCommonCore import vtkCommand, vtkLookupTable, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import (
    vtkAppendPolyData,
    vtkContourFilter,
    vtkGlyph3D,
    vtkPolyDataNormals,
    vtkTubeFilter,
)
from vtkmodules.vtkFiltersSources import vtkCubeSource, vtkSphereSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkCellPicker,
    vtkColorTransferFunction,
    vtkCoordinate,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
)

# Trame Imports
try:
    from trame.app import get_server
    from trame.ui.vuetify3 import SinglePageWithDrawerLayout
    from trame.widgets import html
    from trame.widgets import vuetify3 as v3
    from trame.widgets.vtk import VtkRemoteView
except ImportError:
    # trame 3 is the declared dependency; this fallback serves an older install. Its
    # widget module has no VCardItem/VTable, so binding ``v3`` to it makes every
    # vuetify component in this file a type error -- the union of the two modules
    # only exposes what both have. The v2 surface is genuinely untyped here, and
    # saying so once at the import is what keeps the ~20 call sites honest.
    from trame.app import get_server  # type: ignore[no-redef]
    from trame.ui.vuetify import SinglePageWithDrawerLayout  # type: ignore[no-redef]
    from trame.widgets import html  # type: ignore[no-redef]
    from trame.widgets import vuetify as _vuetify2

    v3 = cast(Any, _vuetify2)
    from trame.widgets.vtk import VtkRemoteView  # type: ignore[no-redef]

# Add workspace parent dir so imports resolve cleanly
workspace_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from BondalyzerParaView.plt_gba_to_vtm import extract_gba_zones_from_plt
from BondalyzerParaView.trame_viewer import get_display_title, get_robust_scalar_bounds
from gba_topology2.src.atom_inventory import (
    AnalyzedAtom,
    describe_analyzed_atoms,
    discover_analyzed_atoms,
    format_atom_table,
)
from gba_topology2.src.basin_boundary import (
    MaximumBasin,
    MinimumBasin,
    build_connection_graph,
    connection_from_state_dict,
    effective_boundary_tables,
    find_maximum_basins,
    find_minimum_basins,
    get_basin_arcs,
    get_max_basin_arcs,
    min_connection_from_state_dict,
    min_connection_to_state_dict,
    serialize_connection_graph,
    serialize_maximum_basins,
    serialize_minimum_basins,
)
from gba_topology2.src.basin_center import (
    BasinCenter,
    extract_basin_centers,
)
from gba_topology2.src.basin_integration import (
    BasinIntegralResult,
    assemble_ring_from_arcs,
    integrate_basin,
    is_condensed_field,
    sphere_total_integrals,
)
from gba_topology2.src.basin_integration_export import (
    BasinIntegrationRow,
    write_basin_integration_csv,
)
from gba_topology2.src.basin_overlay import (
    LEVEL_GEODESIC,
    LEVEL_REFINED,
    LEVEL_SMOOTHED,
    BoundaryOverlay,
    default_overlay_path,
    list_directory_overlays,
    overlay_from_dict,
    overlay_label,
    overlay_summary,
    overlay_to_dict,
    place_points,
    read_overlay,
    write_overlay,
)
from gba_topology2.src.basin_vertex import (
    VertexTarget,
    designate_basin_vertices,
    summarize_vertex_targets,
    vertex_target_to_state_dict,
)
from gba_topology2.src.camera_state import (
    CameraState,
    apply_camera_state,
    capture_camera_state,
    frame_camera_on_atom,
    rebase_camera_state,
)
from gba_topology2.src.catastrophe_classifier import (
    EffectiveCatastrophe,
    classify_catastrophes,
)

# `summarize_connections` is aliased: params_schema exports a function of that
# name for the Step 3 connector table, and a later import would silently shadow
# whichever came first.
from gba_topology2.src.connection_loops import (
    ConnectionReport,
    check_connections,
    connection_coverage,
    connection_edges,
)
from gba_topology2.src.connection_loops import (
    summarize_connections as summarize_connection_loops_report,
)

# Both names are aliased. `refine_connections` collides with max_connection's
# RIDGE SMOOTHING post-pass (imported below, driven by the Additional Tools'
# refine_ridge_paths switch), and `summarize_refined` is generic enough to collide
# with anything. The shadowing is silent -- ruff and mypy both accept it and the
# later binding wins -- which is the trap already recorded for
# summarize_connections above.
from gba_topology2.src.connection_refine import (
    SEGMENT_CONNECTOR,
    RefinedConnection,
    boundary_segment_source,
    refinement_coverage,
)
from gba_topology2.src.connection_refine import (
    refine_connections as refine_boundary_connections,
)
from gba_topology2.src.connection_refine import (
    summarize_refined as summarize_boundary_refinement,
)

# Level 2, aliased for the same reason as level 1 above: `smooth_connections`
# would sit beside `refine_connections` in a module that already has two
# same-named imports, and the shadowing is silent.
from gba_topology2.src.connection_smooth import (
    SmoothedConnection,
)
from gba_topology2.src.connection_smooth import (
    smooth_connections as smooth_boundary_connections,
)
from gba_topology2.src.connection_smooth import (
    summarize_smoothed as summarize_boundary_smoothing,
)
from gba_topology2.src.excision_boundary import (
    KNearestFinder,
    profile_boundary_loop,
)
from gba_topology2.src.excision_launch_seeds import (
    SADDLE_BALANCED_RINGS,
    SeedRequest,
    expand_excision_seed,
    summarize_outcomes,
)
from gba_topology2.src.gradient_paths import (
    TERMINUS_REASONS,
    GriddedField,
    PathSet,
    TraceBudget,
    load_zone0_field,
    resolve_zone0_field,
    trace_gradient_paths,
    zone0_array_names,
)
from gba_topology2.src.harmonic_nudge import (
    harmonic_nudge_critical_point,
    perfect_boundary_ports,
    reposition_ports_on_ring,
)
from gba_topology2.src.local_override import (
    LocalCombineResult,
    LocalUnion,
    apply_effective_cp_moves,
    apply_local_combines,
    apply_raw_cp_moves,
    local_move_map,
    ray_sphere_intersection,
    rescale_to_sphere,
)
from gba_topology2.src.locator_workflow import (
    DEFAULT_MODE as LOCATOR_DEFAULT_MODE,
)
from gba_topology2.src.locator_workflow import (
    ISOLATE_BUTTON_LABEL,
    MODE_ASSIGN_TOPOLOGY,
    MODE_FIND_BASINS,
    MODE_VIEW_WEDGE,
    PICK_SHOWN_ALL_MESSAGE,
    SHOW_ALL_BUTTON_LABEL,
    WedgeSelection,
    all_boundary_switch_keys,
    is_basin_mode,
    is_topology_mode,
    is_wedge_mode,
    normalize_mode,
    select_wedge_for_viewing,
    wedge_display_for_selection,
    wedge_panel_v_if,
    wedge_pin_for_selection,
    wedge_status_message,
)
from gba_topology2.src.locator_workflow import (
    MODE_ICONS as LOCATOR_MODE_ICONS,
)
from gba_topology2.src.locator_workflow import (
    MODE_LABELS as LOCATOR_MODE_LABELS,
)
from gba_topology2.src.max_connection import (
    DiscGeometry,
    MaxConnection,
    MinConnection,
    SmoothableConnection,
    build_connection_pool,
    connect_seed_to_maxima,
    connect_seed_to_minima,
    disc_geometry_from_cluster,
    refine_connections,
    summarize_connections,
    summarize_smoothing,
    summarize_traced_connectors,
)
from gba_topology2.src.mesh_geometry import analyze_mesh_geometry
from gba_topology2.src.micro_cluster import (
    BoundaryRingPoint,
    MicroCluster,
    compute_micro_clusters,
)
from gba_topology2.src.molecule_inset import (
    build_inset_renderer,
    sync_inset_orientation,
)
from gba_topology2.src.molecule_model import Molecule, read_molecule
from gba_topology2.src.morse_detector import CriticalPoint, compute_discrete_morse_cps
from gba_topology2.src.neutral_pair import NeutralPair, find_neutral_pairs
from gba_topology2.src.params_loader import RestorePlan, resolve_restore_plan
from gba_topology2.src.params_schema import (
    DEFAULT_UI_STATE,
    PARAM_BOOL_KEYS,
    PARAM_CONTEXT_STRING_KEYS,
    PARAM_FLOAT_KEYS,
    PARAM_METRIC_KEYS,
    PARAM_STRING_KEYS,
    PARAMS_SCHEMA_VERSION,
    default_params_path,
    load_params_from_dict,
    make_arc_gradify_stats,
    make_ridge_probe_stats,
    make_trace_connector_stats,
    save_params_to_dict,
    snapshot_timestamp,
    unique_params_path,
)
from gba_topology2.src.point_locator import make_kdtree_nearest_finder
from gba_topology2.src.polarity_detector import (
    classify_cluster_polarity,
    effective_reduction_decision,
)
from gba_topology2.src.preliminary_loops import (
    LoopAssembly,
    PreliminaryLoop,
    assemble_preliminary_loops,
    summarize_preliminary_loops,
)
from gba_topology2.src.ridge_refiner import gradify_connections, probe_gradient_ridge
from gba_topology2.src.saddle_launch import SaddleLaunchSeed
from gba_topology2.src.separation_matrix import (
    build_separation_matrix,
    candidate_map,
)
from gba_topology2.src.separatrix_tracer import excision_regions
from gba_topology2.src.sphere_frame import (
    compute_atom_frame,
    radial_offset,
    rotate_towards,
    tangent_project,
    to_global,
    to_global_array,
    to_local,
)
from gba_topology2.src.sphere_frame import unit as unit_vector
from gba_topology2.src.string_aggregator import (
    MacroString,
    aggregate_cluster_strings,
)
from gba_topology2.src.topology_validator import validate_basin_topology
from gba_topology2.src.viewer_memory import ViewerMemory
from gba_topology2.src.wedge_scene import (
    INNER_COLOR,
    REASON_COLORS,
    SEED_COLOR,
    build_paths_scene,
)
from gba_topology2.src.wedge_seeds import SeedSet, generate_seeds_by_angle
from gba_topology2.src.wedge_surface import SURFACE_COLOR, knit_surface, trim_path

__all__ = [
    "DEFAULT_UI_STATE",
    "PARAMS_SCHEMA_VERSION",
    "PARAM_BOOL_KEYS",
    "PARAM_CONTEXT_STRING_KEYS",
    "PARAM_FLOAT_KEYS",
    "PARAM_METRIC_KEYS",
    "PARAM_STRING_KEYS",
    "VUE3_THEME_CONFIG",
    "ReductionUnit",
    "apply_neutral_pairs",
    "basin_center_id_for_cluster",
    "basin_center_id_for_cp",
    "build_reduction_units",
    "catastrophe_claimed_cluster_ids",
    "cluster_id_for_cp",
    "default_params_path",
    "extract_atom_sphere_mesh",
    "fusable_catastrophes",
    "launch_seed_stub_endpoint",
    "load_params_from_dict",
    "macro_string_to_cluster",
    "resolve_atom_number",
    "run_sphere_viewer",
    "saddle_seed_id_for_cluster",
    "saddle_seed_id_for_cp",
    "save_params_to_dict",
    "snapshot_timestamp",
    "unique_params_path",
]

# Module-level caches for basin topology. These hold Python objects that
# are not JSON-serializable, so they are kept outside Trame state to prevent
# serialization warnings. They are cleared whenever the pipeline rebuilds.
_minimum_basins_cache: dict[str, MinimumBasin] | None = None
_maximum_basins_cache: dict[str, MaximumBasin] | None = None
_connection_graph: Any = None
# Basin integration cache: per-basin result dicts (from BasinIntegralResult.to_dict()).
# Populated on-demand by _run_basin_integration; cleared when caches rebuild.
# Written into the saved params JSON under ``basin_integrals``.
_basin_integrals_cache: dict[str, dict[str, Any]] = {}

# Vuetify theme handed to createVuetify() through the layout's
# ``vuetify_config=`` argument (which stores it as ``trame__vuetify3_config``).
#
# Why a theme and not CSS overrides: the drawer previously carried an
# ``html.Style`` block forcing dark cards with ``!important``. Vue strips
# ``<style>`` from component templates, so that block never reached the document
# and the app rendered entirely in Vuetify's stock *light* theme -- where
# ``surface-variant`` is a #424242 panel, emphasis text is black at 0.6 opacity
# (1.73:1 on that panel), and the Material accents the cards name (``.text-teal``
# #009688, ``.text-grey`` #9e9e9e) are light-theme mid-tones. That is the
# grey-on-grey this palette removes.
#
# Vuetify generates ``.text-{color}`` / ``.bg-{color}`` rules from this palette
# into its own stylesheet, injected after the static CSS and with ``!important``
# at equal specificity -- so a palette entry wins over the static Material rule.
# Naming the accents here therefore fixes all of them at once, with no per-widget
# edits.
#
# Every value is the darkest shade of its own hue family that clears WCAG AA
# (4.5:1) in *both* roles a color plays, measured against every surface it can
# land on:
#   - as text (``text-teal`` on a card), and
#   - as a chip label, where VChip defaults to ``variant="tonal"``: the label is
#     the accent and the background is that same accent at 12% over the card, so
#     the accent must survive its own tint.
# Hues are deliberately preserved, so teal still reads as teal.
# ``medium-emphasis-opacity`` is raised from the stock 0.6 to 0.80, which lifts
# the ~50 ``text-medium-emphasis`` labels from 1.7:1 to 11.8:1 in one place.
VUE3_THEME_CONFIG: dict[str, Any] = {
    "defaultTheme": "light",
    # Cards are white-on-white in a light theme, so they need the edge the dark
    # theme gave for free. Setting it as a Vuetify *default* applies it to every
    # VCard from one place; the border color comes from the theme's
    # ``border-color``/``border-opacity`` variables below.
    "defaults": {"VCard": {"border": True}},
    "theme": {
        "themes": {
            "light": {
                "dark": False,
                "colors": {
                    # Neutrals. surface-variant is the card fill used by every
                    # step card; the stock light value (#424242) is a dark panel
                    # that only makes sense in a dark theme.
                    "background": "#FFFFFF",
                    "on-background": "#000000",
                    "surface": "#FFFFFF",
                    "on-surface": "#000000",
                    "surface-bright": "#FFFFFF",
                    "surface-light": "#E8EBF0",
                    "surface-variant": "#F2F4F7",
                    "on-surface-variant": "#1A1A1A",
                    # Semantic accents.
                    "primary": "#1256A3",
                    "secondary": "#006256",
                    "tertiary": "#6A1B9A",
                    "error": "#A5231C",
                    "info": "#0B4F9E",
                    "success": "#1B5E20",
                    "warning": "#7A4100",
                    # Material accents named by the cards. Without these entries
                    # the static Material CSS supplies light-theme mid-tones that
                    # fail on white (.text-teal is #009688, .bg-grey is #9e9e9e).
                    "teal": "#006256",
                    "cyan": "#006064",
                    "purple": "#6A1B9A",
                    "amber": "#7A4100",
                    "orange": "#7A4100",
                    "deep-orange": "#9F2D0A",
                    "grey": "#5A5A5A",
                    # Basin Step 4's accent. The vertex arcs in the 3D scene are a
                    # bright yellow-green (VERTEX_MAX_RGB); the UI accent is the same
                    # hue pushed to an olive dark enough to read on white, since the
                    # stock Material lime (#cddc39) is 1.5:1 on a white card.
                    "lime": "#4C5A00",
                    # Basin Step 4 REFINEMENT LEVEL 1's accent. The refined paths in
                    # the 3D scene are a bright magenta (REFINE_MAX_RGB); the UI
                    # accent is the same hue at Material pink 900, dark enough to
                    # read on white, kept distinct from ``purple`` (the loops' and
                    # catastrophe inspector's accent).
                    "pink": "#880E4F",
                    # The Boundary Overlay card's accent, the hue the exported
                    # boundary is drawn in. Material indigo 900: the stock
                    # Material indigo (#3f51b5) is 6.4:1 as text and the family's
                    # lighter shades fall below AA as a tonal chip label.
                    "indigo": "#1A237E",
                    # trame's layout footer hardcodes ``text-grey-lighten-1`` on
                    # its "Powered by trame" links. The static Material value
                    # (#bdbdbd) is legible on the dark footer it was written for
                    # and 1.88:1 on a white one, so the palette overrides it.
                    # Kept lighter than ``grey`` so the ramp order holds.
                    "grey-lighten-1": "#6A6A6A",
                    "blue": "#1256A3",
                    "green": "#1B5E20",
                    "red": "#A5231C",
                    # Explicit -darken-N entries for the chips the source names,
                    # so the result does not depend on Vuetify's generated
                    # variation arithmetic. Ordered so each -darken-N stays darker
                    # than its base.
                    "amber-darken-2": "#6D5200",
                    "amber-darken-3": "#874400",
                    "orange-darken-2": "#913C00",
                    "deep-orange-darken-1": "#993414",
                    "cyan-darken-2": "#006069",
                    "purple-darken-2": "#7B1FA2",
                    "lime-darken-2": "#3A4600",
                    "pink-darken-2": "#6A0D40",
                    "grey-darken-1": "#4A4A4A",
                },
                "variables": {
                    "border-color": "#000000",
                    "border-opacity": 0.24,
                    "high-emphasis-opacity": 0.87,
                    "medium-emphasis-opacity": 0.80,
                    "disabled-opacity": 0.60,
                },
            }
        }
    },
}


# One row of EITHER connection table. The viewer's smoothing helper is generic over
# the record so the ascent keeps ``list[MaxConnection]`` and the descent keeps
# ``list[MinConnection]``: a loop over the two tables erases both to the protocol and
# mypy refuses the assignment back (see the post-pass in ``update_topology``).
_ConnectionT = TypeVar("_ConnectionT", bound=SmoothableConnection)


def _state_number(value: object, name: str) -> float:
    """Read one trame control as a float, and name the control when it is not one.

    ``state`` is trame's dynamic object, so every ``state.k_pitch`` arrives typed
    ``Any``: the arithmetic that follows loses its types, and a value that is not a
    number -- which trame can deliver, a text input handing back a string -- raises a
    bare ``TypeError`` naming neither the control nor the file. ``float()`` accepts
    exactly what this accepts, so the numbers do not move; the difference is the
    message and the type.

    Args:
        value: The raw value read from ``state``.
        name: The control's name, for the error message.

    Returns:
        The value as a float.

    Raises:
        TypeError: If the value cannot be read as a number.
    """
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError as exc:
        raise TypeError(f"trame control {name!r} is not a number: {value!r}") from exc


def _state_list(value: object, name: str) -> list[dict[str, Any]]:
    """Read one trame state list, treating an unset key as empty.

    Trame hands back ``None`` for a control that has never been set, and every
    consumer here iterates the value or hands it to a resolver that walks it. An
    empty list is the same answer with no crash, and it types as a list of rows
    instead of ``Any | None``.

    Args:
        value: The raw value read from ``state``.
        name: The control's name, for the error message.

    Returns:
        The rows, or an empty list when nothing is set.

    Raises:
        TypeError: If the value is set to something that is not a list.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return cast("list[dict[str, Any]]", value)
    raise TypeError(f"trame state {name!r} is not a list: {type(value).__name__}")


def _state_str_list(value: object, name: str) -> list[str]:
    """Read one trame state list of strings, treating an unset key as empty.

    Args:
        value: The raw value read from ``state``.
        name: The control's name, for the error message.

    Returns:
        The strings, or an empty list when nothing is set.

    Raises:
        TypeError: If the value is set to something that is not a list.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [v for v in cast("list[object]", value) if isinstance(v, str)]
    raise TypeError(f"trame state {name!r} is not a list: {type(value).__name__}")


def _state_dict(value: object, name: str) -> dict[str, Any]:
    """Read one trame state mapping, treating an unset key as empty.

    Args:
        value: The raw value read from ``state``.
        name: The control's name, for the error message.

    Returns:
        The mapping, or an empty dict when nothing is set.

    Raises:
        TypeError: If the value is set to something that is not a dict.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return cast("dict[str, Any]", value)
    raise TypeError(f"trame state {name!r} is not a dict: {type(value).__name__}")


def _state_str(value: object, name: str) -> str:
    """Read one trame state string, treating an unset key as empty.

    The consumers are VTK array names: ``GetArray("")`` returns ``None``, which the
    callers here already treat as "no such array", so an unset selection fails the
    way a missing array does instead of raising inside VTK.

    Args:
        value: The raw value read from ``state``.
        name: The control's name, for the error message.

    Returns:
        The value as a string, empty when nothing is set.
    """
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


# Basin-overlay toggles: switches that re-draw the arc actor from the connections
# ALREADY computed, so they are view-only and must not rebuild the pipeline. Both
# polarities are pure overlay (basin v11), so both pairs live here: a maximum's
# ring is built from the descent table, which these toggles never touch.
BASIN_ONLY_TOGGLES: frozenset[str] = frozenset(
    {
        "show_basin_for_selected_minimum",
        "show_all_minimum_basins",
        "show_basin_for_selected_maximum",
        "show_all_maximum_basins",
        # basin Step 4: the vertex arcs are re-rendered from the table the last
        # rebuild already computed, so showing them is a view change, not a
        # topology change -- rebuilding for it would clear the selection overlay
        # the operator is looking at.
        "show_basin_vertices",
        # basin Step 3: the connection loops chain from the vertex table the last
        # rebuild computed, so showing a ring is a view change. Rebuilding for it
        # would clear the selection the operator is inspecting, and the ring is
        # exactly what they are looking at.
        "show_all_max_connection_loops",
        "show_all_min_connection_loops",
        "show_connection_loops_for_selected_maximum",
        "show_connection_loops_for_selected_minimum",
        # basin Step 4: refinement level 1. Same argument as the loops -- the
        # refined paths come from the lazily computed, cached refinement of the
        # table the last rebuild made, so showing them is a view change. The
        # first toggle on a fresh table pays for the tracing, which is why the
        # cache lives on the runtime and not on the actor.
        "refine_max_boundary",
        "refine_min_boundary",
        # Level 2 is the same argument one level up: it smooths the cached level-1
        # paths, so toggling it re-draws and must not rebuild the pipeline.
        "refine_max_boundary_l2",
        "refine_min_boundary_l2",
        "show_refined_for_selected_maximum",
        "show_refined_for_selected_minimum",
        "show_refined_geodesic_fallbacks",
        # The IMPORTED overlay: its geometry comes from a file, not from the
        # pipeline, so showing it is the purest overlay of all -- and rebuilding
        # for it would clear the layer the operator just loaded.
        "show_overlay_max",
        "show_overlay_min",
        "show_overlay_cps",
    }
)


ENABLE_VIEWER_MEMORY: bool = False


def _pick_default_field(field_items: Sequence[dict[str, str]]) -> str:
    """Return the default field name, preferring Electron Density when present.

    Args:
        field_items: Discovered ``{"title": ..., "value": ...}`` field entries.

    Returns:
        The ``value`` of the Electron Density condensed field if present, else
        the first discovered field, or ``"Electron Density"`` when empty.
    """
    if not field_items:
        return "Electron Density"
    for item in field_items:
        val = str(item.get("value", ""))
        if "electron density" in val.lower():
            return val
    return str(field_items[0]["value"])


def is_basin_only_change(changed: Iterable[str]) -> bool:
    """Decide whether a state-change batch is basin-overlay-only.

    The basin toggles are pure overlay: :func:`compute_and_show_basin` re-renders
    the arc actor from the existing ``max_connections_list``. Running the full
    pipeline (``update_field`` -> ``update_topology``) for such a toggle clears
    ``minimum_basins_cache`` and re-emits the selected maximum's arcs over the
    basin ring — the visualization appears, then a rebuild erases it. The observer
    uses this predicate to skip the rebuild when a batch contains ONLY basin
    toggles; any pipeline-affecting control in the batch forces the rebuild.

    Args:
        changed: The set/list of state keys that changed in this batch.

    Returns:
        ``True`` when the batch is non-empty and every key is a basin toggle.
    """
    keys = set(changed)
    return bool(keys) and keys <= BASIN_ONLY_TOGGLES


#: ``"descent"`` / ``"ascent"`` -> the side of the boundary the refinement
#: switches are named for. A DESCENT ring bounds a MAXIMUM and an ASCENT ring a
#: MINIMUM, so the switch that refines a maximum's boundary is
#: ``refine_max_boundary``. Written out rather than derived from a polarity map
#: so the string that reaches ``getattr`` is visible at the definition.
REFINE_SWITCH_SIDES: dict[str, str] = {"descent": "max", "ascent": "min"}


def refine_switch_keys(kind: str) -> tuple[str, str]:
    """The two refinement-switch state keys that govern one boundary kind.

    Args:
        kind: ``"descent"`` (a maximum's boundary) or ``"ascent"`` (a
            minimum's).

    Returns:
        ``(level_1_key, level_2_key)``, e.g. ``("refine_max_boundary",
        "refine_max_boundary_l2")``.

    Raises:
        KeyError: ``kind`` is not one of the two branch kinds.
    """
    side = REFINE_SWITCH_SIDES[kind]
    return f"refine_{side}_boundary", f"refine_{side}_boundary_l2"


def chain_refined_boundary(
    node_ids: Sequence[str],
    edge_ids: Sequence[str],
    curves: Sequence[tuple[str, str, str, Sequence[Sequence[float]]]],
) -> list[Sequence[float]]:
    """Concatenate the refined curves of a ring into one closed polyline.

    A Step 3 ring is chained from connections by id, and the Step 4 refinement
    replaces each connection's great circle with the path the field carried.
    The ring's ``edge_ids[i]`` runs ``node_ids[i] -> node_ids[(i+1) % n]`` and
    each refined curve is stored SADDLE-FIRST, so a step that leaves a node
    which is a curve's ENDPOINT traverses the curve backwards -- the same rule
    :func:`connection_loops._walk_points` applies to the Step 3 arcs. This is
    what lets a viewer draw (or seed from) the boundary the refinement produced
    instead of the ring it replaced.

    Args:
        node_ids: The ring's nodes in traversal order, first node not repeated.
        edge_ids: The ring's connections, ``edge_ids[i]`` from ``node_ids[i]``.
        curves: ``(label, saddle_id, target_id, points)`` per refined
            connection; ``points`` is the world-frame polyline, saddle first.
            A label with no curve (a synthetic chord, a refused trace with no
            points) is skipped, which leaves the ring open exactly where the
            refinement is silent.

    Returns:
        The concatenated world-frame polyline, endpoints NOT repeated; empty
        when no curve matched.
    """
    by_label = {label: (saddle, target, pts) for label, saddle, target, pts in curves}
    out: list[Sequence[float]] = []
    n = len(node_ids)
    if n < 3:
        return out
    for i, label in enumerate(edge_ids):
        found = by_label.get(label)
        if found is None:
            continue
        saddle, target, pts = found
        if len(pts) < 2:
            continue
        src, dst = node_ids[i % n], node_ids[(i + 1) % n]
        step = list(pts)
        if saddle == dst and target == src:
            step.reverse()
        out.extend(step if not out else step[1:])
    return out


def resolve_export_level(l1_on: bool, l2_on: bool) -> int:
    """The highest refinement level the operator has switched ON.

    Level 2 consumes level 1's polyline, so a level-2 switch with its level-1
    switch off has nothing to smooth and the exported level is 1 -- the same
    dependency the emitter has. With neither switch on the boundary is the Step 3
    ring, level 0.

    Args:
        l1_on: The group's level-1 refinement switch.
        l2_on: The group's level-2 smoothing switch.

    Returns:
        ``LEVEL_SMOOTHED``, ``LEVEL_REFINED`` or ``LEVEL_GEODESIC``.
    """
    if l1_on and l2_on:
        return LEVEL_SMOOTHED
    return LEVEL_REFINED if l1_on else LEVEL_GEODESIC


def overlay_library_rows(plt_path: str, paths: Sequence[str]) -> list[dict[str, str]]:
    """Turn overlay file paths into the import dropdown's rows.

    The label is what the operator recognises and the value is what the import
    reads, so a row carries both. Labels come from
    :func:`~gba_topology2.src.basin_overlay.overlay_label`: this dataset's own
    ``<stem>_rho.overlay.json`` is ``rho``, and a sibling dataset's
    ``Pd_rho.overlay.json`` is ``Pd_rho``, stem and all -- the cross-system case,
    where that distinction IS the experiment.

    Args:
        plt_path: The ``.plt`` currently open.
        paths: Absolute overlay paths, e.g. from
            :func:`~gba_topology2.src.basin_overlay.list_directory_overlays`.

    Returns:
        ``{"title": label, "value": path}`` rows, in the order given (which is
        the library's own-scan order: this dataset first, then the rest by name
        and mtime).
    """
    return [
        {"title": overlay_label(plt_path, str(path)), "value": str(path)}
        for path in paths
    ]


# basin v11 -- the two gate constants, one per polarity, and the colour each
# polarity's ring is drawn in. They live at module scope, not inside the drawing
# closure, because the drawer, the classifier and the tests must agree on them:
# a gate that only the screen knows is a gate that cannot be explained.
#
# MAX keeps the 0.5 the v10 minimum side invented, so a hill and a valley are
# judged by one number; the name says what it gates (a ring, not a proximity
# search). MIN is None ("no gate") because giving the minimum side a real gate
# would change v10's rendered output, which is Unit D's scope, not this one.
MAX_BASIN_GATE_DEG: float = 0.5
MIN_BASIN_GATE_DEG: float | None = None

# The ring is drawn in the colour of the centre it bounds, so a hill's basin
# reads as a hill (purple, the maximum glyph) and a valley's stays gold.
MIN_BASIN_RING_COLOR: tuple[float, float, float] = (1.0, 0.84, 0.0)
MAX_BASIN_RING_COLOR: tuple[float, float, float] = (0.294, 0.0, 0.514)

# A raycast arc is a RAY, not a ring. On the maximum side these are the hits
# that mean the hill has no closed boundary: a ray that stops on a saddle falls
# straight through it (the stable manifold passes through, there is no shell
# there to hide anything), while a ray captured by a MAXIMUM is the ascent-side
# mirror of the saddle raycast that already occludes a minimum's basin.
RAYCAST_OCCLUDERS: frozenset[str] = frozenset({"saddle", "maximum"})


def basin_ring_gate_deg(polarity: str) -> float | None:
    """The closure gate for one polarity, as one lookup for both call sites.

    The drawer and the classifier read the gate through this function so the
    pair cannot drift: a 0.5 on the screen and a 0.35 in the warning would
    diagnose a basin the drawing calls closed.

    Args:
        polarity: ``"minimum"`` or ``"maximum"``.

    Returns:
        The gate in degrees, or ``None`` when that polarity is ungated (the
        minimum side, pinned to v10's behaviour).
    """
    return MAX_BASIN_GATE_DEG if polarity == "maximum" else MIN_BASIN_GATE_DEG


def basin_ring_color(polarity: str) -> tuple[float, float, float]:
    """The colour of one polarity's basin ring.

    Args:
        polarity: ``"minimum"`` or ``"maximum"``.

    Returns:
        An RGB triple for ``vtkProperty.SetColor``.
    """
    return MAX_BASIN_RING_COLOR if polarity == "maximum" else MIN_BASIN_RING_COLOR


def basin_stats_template(polarity: str) -> str:
    """The drawer's one-line summary template for one basin polarity group.

    The Vue string is built here rather than inlined twice in the layout so the
    two panels cannot drift, and because the interpolation braces are literal
    Vue syntax that an f-string would eat. Every value comes from
    :func:`classify_basin_connection`, which is also what gated the drawing.

    Args:
        polarity: ``"minimum"`` or ``"maximum"``.

    Returns:
        A dash/dcc ``html.Div`` children string.
    """
    short = "min" if polarity == "minimum" else "max"
    label = "Minimum basins" if polarity == "minimum" else "Maximum basins"
    return (
        f"{label}: {{{{ active_{short}_basins.length }}}}"
        f" | bound: {{{{ basin_group_stats['{polarity}']['status'] }}}}"
        f" | rings: {{{{ basin_group_stats['{polarity}']['n_rings'] }}}}"
        f" | rays: {{{{ basin_group_stats['{polarity}']['n_rays'] }}}}"
        f" | min sep: {{{{ basin_group_stats['{polarity}']['min_sep_text'] }}}}"
        f" | gate: {{{{ basin_group_stats['{polarity}']['gate_text'] }}}}"
    )


def occludes(occluder: str, center: str) -> bool:
    """Decide whether one attractor's shell hides one basin centre.

    A minimum's stable shell is the INNER one (a hill sits inside a valley), so
    it never hides a maximum's ring; a maximum's shell is the OUTER one, so it
    does. Rays are excluded here except on the maximum side, where a raycast hit
    on one of :data:`RAYCAST_OCCLUDERS` is the ascent-side mirror of the saddle
    raycast that already occludes a minimum's basin. The endpoint is NOT an
    occluder: a basin's boundary arcs terminate on the very centre they bound.

    Args:
        occluder: The polarity of the attractor whose shell may hide: the ring's
            centre, or a ray's hit kind.
        center: The polarity of the basin centre being tested.

    Returns:
        ``True`` when the occluder's shell draws over ``center``'s ring.
    """
    if occluder == center:
        return False
    if center == "minimum":
        return True
    return occluder in RAYCAST_OCCLUDERS


def basin_draw_order(
    rings: Iterable[Mapping[str, Any]],
    *,
    pinned: Iterable[str] = (),
) -> list[str]:
    """Order the visible basin groups, deepest shell first.

    One event per occlusion: a group is dropped when any ring of the opposite
    polarity occludes it, evaluated over the FULL set before anything is drawn
    (decisions are not interleaved with drawing, so the order the groups happen
    to be emitted in cannot change which ones survive). A group whose ring set
    is empty is never visible and never occludes -- an open hill does not hide a
    valley.

    A group named in ``pinned`` is never dropped by occlusion: the caller has
    asked for BOTH sets on screen, so the mutual hiding is accepted, not an
    artefact to resolve. Pinning does not create a group -- a pinned group with
    no rings is still nothing to draw.

    Args:
        rings: Render rows, each with ``polarity`` (the centre it bounds) and
            ``kind`` (``"ring"`` or ``"ray"``).
        pinned: Polarity group names that occlusion must not drop (empty by
            default, which is the v11 rule unchanged).

    Returns:
        The polarity group names to draw, minimum basins first: the minimum
        side, which has been on screen since v10, keeps z-order primacy.
    """
    rows = list(rings)
    keep = set(pinned)
    visible: list[str] = []
    for center in ("minimum", "maximum"):
        mine = [
            r for r in rows if r.get("polarity") == center and r.get("kind") == "ring"
        ]
        if not mine:
            continue
        if center not in keep:
            others = [
                r
                for r in rows
                if r.get("polarity") != center and r.get("kind") == "ring"
            ]
            if any(occludes(str(o.get("polarity", "")), center) for o in others):
                continue
        visible.append(center)
    return visible


#: The switches that draw ONE centre: the extremum named by the current
#: selection. Six switches, two polarities, three features -- the Step 3 ring,
#: the Step 4 basin boundary, and the Step 4 refined boundary. Each entry is the
#: switch's own state key and the feature it shows, so the message that names
#: them is recognisable from the label on screen ("Show Basin Boundary For
#: Selected Minimum" -> "Basin boundary").
SELECTION_SCOPED_SWITCHES: dict[str, tuple[tuple[str, str], ...]] = {
    "minimum": (
        ("show_connection_loops_for_selected_minimum", "Connection loop"),
        ("show_basin_for_selected_minimum", "Basin boundary"),
        ("show_refined_for_selected_minimum", "Refined boundary"),
    ),
    "maximum": (
        ("show_connection_loops_for_selected_maximum", "Connection loop"),
        ("show_basin_for_selected_maximum", "Basin boundary"),
        ("show_refined_for_selected_maximum", "Refined boundary"),
    ),
}


def selection_scoped_pending(
    selected_id: object,
    switches: Sequence[tuple[str, str]],
    read: Callable[[str], bool],
) -> list[str]:
    """Which selection-scoped switches are on with nothing selected.

    Every "for selected" switch in the basin drawer draws the ONE centre named
    by the current selection, and draws nothing when there is no selection. That
    is correct behaviour and terrible feedback: the switch is lit, the screen is
    bare, and the panel that reports basin status is itself hidden until a basin
    is drawn, so the operator is left holding a toggle that appears broken.

    Args:
        selected_id: The selected centre's id for this polarity, or None.
        switches: ``(state_key, feature)`` pairs for this polarity, in the order
            the drawer shows them.
        read: Reads one state key as a boolean.

    Returns:
        The features of the switches that are on, empty when a centre is selected
        or none of them is on.
    """
    if selected_id is not None:
        return []
    return [feature for key, feature in switches if read(key)]


def selection_pending_message(polarity: str, features: Sequence[str]) -> str:
    """The drawer's message for switches waiting on a selection.

    One sentence, naming the switches and the two ways out of the state. Built
    as a pure function so the wording is testable and the Vue template stays a
    single interpolation.

    Args:
        polarity: ``"minimum"`` or ``"maximum"`` -- which centre is wanted.
        features: The features whose "for selected" switch is on, from
            :func:`selection_scoped_pending`.

    Returns:
        The message, or the empty string when nothing is pending.
    """
    if not features:
        return ""
    listed = ", ".join(features[:-1])
    listed = f"{listed}, and {features[-1]}" if len(features) > 1 else features[0]
    return (
        f"{listed} for the selected {polarity} draws one centre, and none is "
        f"selected: pick a {polarity} in Step 1 (Basin Centers) or click its "
        "glyph on the sphere, or use the show-all switch"
    )


def basin_selection_pending(
    selected_id: object,
    show_for_selected: bool,
    show_all: bool,
) -> bool:
    """True when a "for selected" basin switch is on with nothing selected.

    The two selection-driven basin switches (Step 4, both polarities) and their
    Step 4 refinement twins draw ONE centre: the extremum named by the current
    selection. With no selection they draw nothing, which is correct behaviour
    and terrible feedback -- the switch is lit, the screen is empty, and the
    drawer says nothing, because the panel that reports basin status is itself
    hidden until a basin is drawn. The operator is left holding a toggle that
    appears broken.

    This predicate names that state so the drawer can report it. It is a pure
    function of the three state keys so the rule is testable without trame, and
    so the panel and the classifier cannot disagree about what "pending" means.

    Args:
        selected_id: The selected centre's id for this polarity, or None.
        show_for_selected: The "for selected" switch for this polarity.
        show_all: The "show all" switch for this polarity, which draws every
            centre and so makes the selection irrelevant.

    Returns:
        True when a selection is required and absent.
    """
    return bool(show_for_selected) and not bool(show_all) and selected_id is None


def classify_basin_connection(
    center_polarity: str,
    rows: Iterable[Mapping[str, Any]],
    gate_deg: float | None,
    *,
    selection_pending: bool = False,
) -> dict[str, Any]:
    """Classify one basin's connectivity from its projected arcs.

    The single source of truth for the render gate and the drawer's warning
    text: the same function computes both, so the message never contradicts the
    geometry on screen. A basin of a minimum is what v10 drew -- no gate at all
    -- and the None gate means every separation is above it. A basin of a
    maximum is bounded by RINGS; raycast arcs are not a basin, so the gate
    applies to ring pairs only and a basin with no ring pair is UNBOUNDED, which
    draws nothing (see the plan's acceptance test: a 1.0 deg ring pair warns, it
    does not withhold the ring).

    Args:
        center_polarity: ``"minimum"`` or ``"maximum"``.
        rows: Projected render rows for the selected centre (see
            :func:`project_basin_arcs`).
        gate_deg: The closure gate in degrees, or None for no gate.
        selection_pending: A "for selected" switch is on with no centre selected
            (see :func:`basin_selection_pending`). The empty group is then
            explained as the missing selection -- the action the operator can
            take -- rather than as a property of the field.

    Returns:
        A summary dict: ``status`` (``"bounded"`` / ``"unbounded"`` /
        ``"no_basin"``), ``n_rings``, ``n_rays``, ``unbounded``, ``warnings,
        ``reason`` (empty when bounded), ``min_separation_deg`` (over the ring
        pairs), and ``ring_gate_deg`` (0.5 for a maximum, None for a minimum --
        the asymmetry, visible in the payload).
    """
    arcs = list(rows)
    ring_rows = [r for r in arcs if r.get("kind") == "ring"]
    ray_rows = [r for r in arcs if r.get("kind") == "ray"]
    label = "Basin" if center_polarity == "minimum" else "Maximum basin"

    warnings: list[str] = []
    unbounded = False
    # The gate reads the ring set, ring_saddles, and min_separation over the
    # ring pairs. Inclusion is by SEPARATION, not by the endpoint's stored
    # polarity: a geodesic arc whose separation exceeds its own port gate records
    # as a ray, and excluding those from the gate on the minimum side would make
    # a raycast-only basin read as unbounded -- v10 draws it, so it stays
    # bounded. A minimum's gate is None, so every separation passes.
    seps = sorted(
        float(r["separation_deg"])
        for r in ring_rows
        if r.get("separation_deg") is not None
    )
    min_sep = max((seps[i + 1] - seps[i] for i in range(len(seps) - 1)), default=None)

    if not arcs:
        status = "no_basin"
        reason = (
            f"no {center_polarity} is selected: this switch draws the basin of "
            "the selected centre only, so pick one in Step 1 (Basin Centers) or "
            "on the sphere, or use the show-all switch"
            if selection_pending
            else f"basin of a {center_polarity} draws nothing: "
            "a ring that bounds this centre exists on the other polarity"
        )
        return {
            "status": status,
            "n_rings": 0,
            "n_rays": 0,
            "unbounded": False,
            # The reason is the actionable half of this state, and the panel that
            # renders warnings is hidden while the group is empty. Carrying it as
            # a warning too means the operator sees it wherever the drawer shows
            # basin findings.
            "warnings": [reason] if selection_pending else warnings,
            "reason": reason,
            "min_separation_deg": None,
            "ring_gate_deg": gate_deg,
            # On EVERY return path, including this one. The panel binds
            # `min_sep_text` and `gate_text` unconditionally, so omitting them here
            # leaves both boxes blank exactly in the state where the reader most
            # wants a number -- the group that drew no separatrix at all. "n/a" is
            # what every other empty case already says.
            "min_sep_text": "n/a",
            "gate_text": "none" if gate_deg is None else f"{gate_deg:.2f}°",
        }

    if not ring_rows and ray_rows:
        # Bounded with a warning on BOTH sides. The minimum side has never
        # withheld a raycast-only ring, and the maximum side's gate is about
        # separation, not about the existence of a ring.
        warnings.append(
            f"{label} is bounded by raycast arcs only; the basin is not closed"
        )
        status = "bounded"
    elif ray_rows == [] and ring_rows:
        # Ring-only basins are valid and complete. Raycast arcs are optional
        # verification arcs; their absence doesn't indicate a problem.
        status = "bounded"
    else:
        status = "bounded"

    if gate_deg is not None and min_sep is not None and min_sep < gate_deg:
        # The warning fires where v10 SILENTLY DROPS the ring.
        warnings.append(
            f"{label} is connected {min_sep:.1f}° apart; "
            f"basin closure needs a gate of at least {gate_deg:.1f}°"
        )

    if center_polarity == "maximum" and not ring_rows:
        unbounded = True
        status = "unbounded"

    return {
        "status": status,
        "n_rings": len(ring_rows),
        "n_rays": len(ray_rows),
        "unbounded": unbounded,
        "warnings": warnings,
        "reason": "" if not unbounded else f"no ring bounds this {center_polarity}",
        "min_separation_deg": min_sep,
        "ring_gate_deg": gate_deg,
        # Preformatted for the drawer: a Vue template cannot format a float, and
        # an unformatted None renders as "None" on a diagnostics panel.
        "min_sep_text": "n/a" if min_sep is None else f"{min_sep:.3f}°",
        "gate_text": "none" if gate_deg is None else f"{gate_deg:.2f}°",
    }


def resolve_atom_number(plt_path: str, requested: int | None) -> int:
    """Pick the atom to isolate, from what the file actually carries.

    The atom used to be a bare default of ``1``, which is only correct when the
    dataset happens to have analysed atom 1. On a partially analysed molecule
    (``arwen.plt``: 33 atoms, 6 analysed) it names an atom with no data and the
    viewer dies inside the extraction.

    Args:
        plt_path: Path to the .plt file.
        requested: The ``--atom`` value, or ``None`` when the flag was omitted.

    Returns:
        ``requested`` when the file has data for it, otherwise the lowest
        analysed atom number.

    Raises:
        FileNotFoundError: If the .plt file does not exist.
        RuntimeError: If the file carries no analysed atoms at all, so there is
            nothing the viewer could show.
    """
    atoms = discover_analyzed_atoms(plt_path)
    if not atoms:
        raise RuntimeError(
            f"{plt_path} has no analysed atoms: it carries no AtomSphereData "
            "zones. Run the Bondalyzer analysis on it before launching the viewer."
        )
    if requested is None:
        return atoms[0].atom_number
    if requested not in {atom.atom_number for atom in atoms}:
        raise RuntimeError(
            f"Atom #{requested} has no data in {plt_path}. Analysed atoms: "
            f"{describe_analyzed_atoms(atoms)}. Choose one with --atom N, or "
            "run --list-atoms for the full table."
        )
    return requested


def _format_available_atoms(found: list[tuple[int, str]]) -> str:
    """Render discovered ``(atom_number, symbol)`` pairs as an ordered list.

    Sorted by atom number, so the list reads ``C4, C8, C9, C10`` and not the
    alphabetical ``C10, C4, C8, C9`` a string sort would give.

    Args:
        found: Pairs of atom number and element symbol, duplicates allowed.

    Returns:
        Comma-separated labels such as ``"C4, C8, H26"``, or ``"none"``.
    """
    if not found:
        return "none"
    return ", ".join(f"{symbol}{number}" for number, symbol in sorted(set(found)))


def _parse_aux_radius(aux: dict[str, Any]) -> float | None:
    """Read an authoritative sphere radius from a zone's auxiliary metadata.

    Args:
        aux: Zone auxiliary key/value map from the PLT header.

    Returns:
        The Aux SphereRadius in Angstrom, or None when absent, unparsable, or
        not strictly positive.
    """
    raw = aux.get("SphereRadius")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0.0 else None


def extract_atom_sphere_mesh(
    plt_path: str, target_atom_num: int = 1
) -> tuple[vtkPolyData, list[dict[str, str]], dict[str, Any]]:
    """Extract the AtomSphereData mesh and condensed scalar fields from a .plt file.

    The returned mesh is translated into the atom's own frame: its vertices are
    centre-relative, so the nucleus sits at (0, 0, 0) and every angular
    formula in the pipeline (normals ``p / ||p||``, tangent planes, great-circle
    rings, ``dir * R`` reconstructions) is correct without knowing where the
    atom lives in the molecule. ``atom_info["center"]`` carries the world-frame
    nucleus, and ``sphere_frame.to_global`` maps coordinates back for drawing
    and display. An isolated atom centred on the origin yields center ~ 0, so
    the pipeline is unchanged for it.

    A .plt describes the whole molecule but carries sphere data only for the
    atoms the analysis reached, so ``target_atom_num`` must name one of those.
    A zone whose ``Aux AtomNumber`` is missing or unparsable is skipped rather
    than read as atom 1: attributing an unlabelled sphere to the first atom of
    the molecule analyses the wrong atom in silence.

    Args:
        plt_path: Path to the .plt file.
        target_atom_num: Atom number (1-based index).

    Returns:
        Tuple of (sphere_poly, field_items, atom_info), where sphere_poly is in
        the centred atom frame and atom_info records the world-frame centre,
        its distance from the origin, the sphere radius and where that radius
        came from ("metadata" = the zone's Aux SphereRadius, "fitted" = the
        mean centre-relative vertex distance).

    Raises:
        FileNotFoundError: If the .plt file does not exist.
        RuntimeError: If the requested atom has no sphere zone. The message
            lists the atoms the file does carry data for, because "atom 1 is
            missing" is only actionable once you know what is present.
    """
    abs_plt = os.path.abspath(plt_path)
    if not os.path.exists(abs_plt):
        raise FileNotFoundError(f"PLT file not found: {abs_plt}")

    gba_mb, gba_meta = extract_gba_zones_from_plt(
        abs_plt,
        output_vtm=None,
        include_sphere_patches=False,
        include_surfaces=False,
        include_atom_spheres=True,
    )

    sphere_poly: vtkPolyData | None = None
    atom_symbol = "C"
    atom_aux: dict[str, Any] = {}
    # Atoms of every sphere zone in the file, collected while matching so a miss
    # can report what *is* available without a second pass over the file.
    available: list[tuple[int, str]] = []

    for entry in gba_meta:
        ztype = entry.get("zone_type")
        block_idx = entry.get("block_index")
        if block_idx is None:
            continue
        if ztype != "AtomSphereData":
            continue
        poly = gba_mb.GetBlock(int(block_idx))
        if not isinstance(poly, vtkPolyData) or poly.GetNumberOfPoints() == 0:
            continue

        raw_atom_nr = entry.get("atom_number", "")
        try:
            atom_nr = int(str(raw_atom_nr).strip())
        except (ValueError, TypeError):
            # No usable AtomNumber: this sphere belongs to no identified atom.
            continue

        symbol = str(entry.get("atom_type", "C") or "?")
        available.append((atom_nr, symbol))

        if atom_nr != target_atom_num:
            continue

        sphere_poly = poly
        atom_symbol = symbol
        atom_aux = dict(entry.get("aux", {}))
        break

    if sphere_poly is None:
        detail = (
            f"the atoms it does carry data for are: {_format_available_atoms(available)}"
            if available
            else "the file carries no AtomSphereData zones at all"
        )
        raise RuntimeError(
            f"Atom #{target_atom_num} has no AtomSphereData in {plt_path}: "
            f"{detail}. Choose one of those atoms."
        )

    # Discover condensed surface fields
    pd = sphere_poly.GetPointData()
    discovered_fields: list[str] = []
    for i in range(pd.GetNumberOfArrays()):
        aname = pd.GetArrayName(i)
        if not aname:
            continue
        # Single source of truth for "condensed vs surface density": the
        # same predicate the integrator uses to pick the vertex-sum rule.
        is_condensed = is_condensed_field(aname)
        is_ignored = aname in (
            "X",
            "Y",
            "Z",
            "RGBColor",
            "Normals",
            "atomic_number",
            "AtomicNumber",
        )
        if is_condensed and not is_ignored and aname not in discovered_fields:
            discovered_fields.append(aname)

    if not discovered_fields:
        discovered_fields = ["Electron Density (condensed)"]

    field_items = [
        {"title": get_display_title(f), "value": f} for f in discovered_fields
    ]
    atom_nodes = int(sphere_poly.GetNumberOfPoints())
    num_tris = int(sphere_poly.GetNumberOfPolys())

    # Recover the atom's own frame and translate the mesh into it. The numpy
    # array is a view on the VTK points, so the subtraction recentres the mesh
    # in place; scalar point data is unaffected by a translation.
    pts_arr = numpy_support.vtk_to_numpy(sphere_poly.GetPoints().GetData())
    center, fitted_radius = compute_atom_frame(pts_arr)
    pts_arr -= center
    sphere_poly.GetPoints().Modified()
    sphere_poly.Modified()

    meta_radius = _parse_aux_radius(atom_aux)
    if meta_radius is not None:
        sphere_radius = meta_radius
        radius_source = "metadata"
        if abs(meta_radius - fitted_radius) / fitted_radius > 0.01:
            print(
                f"[sphere_viewer] Aux SphereRadius {meta_radius:.6f} A disagrees "
                f"with the fitted radius {fitted_radius:.6f} A for "
                f"{atom_symbol}{target_atom_num}; using the metadata value."
            )
    else:
        sphere_radius = fitted_radius
        radius_source = "fitted"

    atom_info = {
        "atom_number": target_atom_num,
        "atom_symbol": atom_symbol,
        "atom_name": f"{atom_symbol}{target_atom_num}",
        "num_nodes": atom_nodes,
        "num_triangles": num_tris,
        "sphere_radius": sphere_radius,
        "fitted_radius": fitted_radius,
        "radius_source": radius_source,
        # World-frame nucleus. The returned mesh is centre-relative; add this
        # back with sphere_frame.to_global for anything drawn or displayed.
        "center": [float(center[0]), float(center[1]), float(center[2])],
        "center_offset": float(np.linalg.norm(center)),
    }

    return sphere_poly, field_items, atom_info


def build_discrete_colormap(
    n_colors: int, f_min: float, f_max: float
) -> vtkColorTransferFunction:
    """Build smooth Viridis transfer function."""
    ctf = vtkColorTransferFunction()
    anchors = [
        (0.00, 0.267, 0.004, 0.329),  # dark purple
        (0.25, 0.190, 0.407, 0.556),  # dark blue
        (0.50, 0.127, 0.566, 0.550),  # teal
        (0.75, 0.369, 0.788, 0.382),  # bright green
        (1.00, 0.993, 0.906, 0.143),  # bright yellow
    ]
    n_steps = max(2, min(n_colors, 64))
    for step in range(n_steps):
        frac = step / (n_steps - 1)
        for a_i in range(len(anchors) - 1):
            f0, r0, g0, b0 = anchors[a_i]
            f1, r1, g1, b1 = anchors[a_i + 1]
            if f0 <= frac <= f1:
                t = (frac - f0) / (f1 - f0) if f1 > f0 else 0.0
                r = r0 + t * (r1 - r0)
                g = g0 + t * (g1 - g0)
                b = b0 + t * (b1 - b0)
                break
        else:
            r, g, b = anchors[-1][1:]

        val = f_min + frac * (f_max - f_min)
        ctf.AddRGBPoint(val, r, g, b)
    return ctf


_RAW_TYPE_META: dict[str, tuple[str, str]] = {
    "maximum": ("Maximum", "error"),
    "minimum": ("Minimum", "info"),
    "saddle": ("Saddle", "success"),
}

_EFF_TYPE_META: dict[str, tuple[str, str]] = {
    "E-MAX": ("Effective Maximum", "error"),
    "E-MIN": ("Effective Minimum", "info"),
    "E-SAD": ("Effective Saddle", "success"),
}


def catastrophe_claimed_cluster_ids(
    catastrophes: list[EffectiveCatastrophe],
    reduce_catastrophes: bool,
) -> set[str]:
    """Return the cluster IDs whose reduction is owned by the catastrophe stage.

    The Step 6 pipeline reduces a micro-cluster in exactly one place. A cluster
    absorbed into a catastrophe constellation is collapsed by the catastrophe
    stage (into a single ``E-SAD`` at the constellation centroid), so the
    standalone multi-cluster stage must skip it to avoid emitting a duplicate
    effective CP and double-counting its index.

    When ``reduce_catastrophes`` is off, the catastrophe stage collapses
    nothing. Claiming those clusters anyway would strand them: the cluster
    stage would skip them and no effective CP would ever be emitted, so a
    symmetric set carrying a real net index (e.g. a chi = -1 saddle string)
    silently disappears from the reduced view. Ownership therefore follows the
    toggle that actually performs the collapse.

    Only *fused* constellations are collapsed, so only they claim their
    constituents (see ``fusable_catastrophes``). A split constellation is
    left standing, which means its clusters stay eligible for standalone
    reduction -- that is what keeps the extrema of a split constellation's core
    cluster visible instead of being swallowed.

    Args:
        catastrophes: Detected catastrophe constellations.
        reduce_catastrophes: Whether the catastrophe reduction toggle is active.

    Returns:
        Set of ``MicroCluster.cluster_id`` values to exclude from standalone
        multi-cluster reduction. Empty when catastrophe reduction is disabled.
    """
    if not reduce_catastrophes:
        return set()

    claimed: set[str] = set()
    for cat in fusable_catastrophes(catastrophes):
        for cl in cat.constituent_clusters:
            claimed.add(cl.cluster_id)
    return claimed


def fusable_catastrophes(
    catastrophes: list[EffectiveCatastrophe],
) -> list[EffectiveCatastrophe]:
    """Return the catastrophes that may be collapsed into one effective saddle.

    A catastrophe is collapsed only when it is *fused* -- i.e. classified as a
    ``spurious_unfolding``. A fused constellation is a numerical artefact: its
    poles are a single genuine critical point that the mesh happens to split
    into several, so collapsing them into one ``E-SAD`` removes the artefact
    without destroying real structure.

    A *split* constellation (``physical_symmetry_breaking``) is the opposite
    case. Its members are genuinely distinct critical points that a real
    symmetry breaking has separated; the classifier deliberately keeps them
    apart. Collapsing them into a single synthetic saddle at the constellation
    centroid fabricates a critical point that does not exist on the mesh, and
    -- because the core cluster of such a constellation can itself be a
    composite extremum set -- it hides real extrema as well. On the ethene4
    Electron Density field this swallowed the field's global maximum: the core
    cluster MC3 (2 Max + 1 Sad) was absorbed into an ``E-SAD`` whose centroid is
    not a critical point, and the maximum glyph vanished.

    The spurious / physical distinction is therefore the gate, and the
    classification must be honoured rather than merely displayed.

    Args:
        catastrophes: Detected catastrophe constellations.

    Returns:
        The subset of catastrophes that may be collapsed into one effective
        saddle each. Empty when every constellation is a genuine split.
    """
    return [cat for cat in catastrophes if cat.is_fused]


@dataclass(frozen=True)
class ReductionUnit:
    """One set of critical points reduced to at most one effective CP.

    A unit is either a single micro-cluster or a macro-string bridged from
    several collinear micro-clusters along one ridge/valley corridor. The Step 6
    reduction loop consumes units rather than raw clusters so that a corridor
    fragmented by the isotropic clustering radius collapses to a single
    effective CP carrying the summed index of all its fragments.

    Attributes:
        unit_id: Display identifier (``MC12`` for a lone cluster, ``MS1`` for a
            bridged corridor).
        origin_ids: Cluster IDs folded into this unit.
        members: Every critical point in the unit, de-duplicated by vertex id.
        centroid: (3,) Euclidean centroid on the sphere.
        centroid_unit: (3,) unit centroid direction.
        local_euler_index: Net index of the whole unit.
        n_maxima: Count of maximum members.
        n_minima: Count of minimum members.
        n_saddles: Count of saddle members.
        total_saddle_index: Multiplicity-weighted saddle index.
        boundary_ring: Ring enclosing the whole unit.
        is_string: True when the unit bridges two or more clusters.
        morphology: ``"string"`` or ``"compact"``.
        aspect_ratio: Tangent-plane anisotropy of the unit.
        spatial_diameter: Extent of the unit across its members (Angstrom).
        as_cluster: MicroCluster view of the unit, so subroutines written
            against the cluster interface (catastrophe classification, polarity
            probing) consume a bridged corridor unchanged.
    """

    unit_id: str
    origin_ids: tuple[str, ...]
    members: list[CriticalPoint]
    centroid: tuple[float, float, float]
    centroid_unit: tuple[float, float, float]
    local_euler_index: int
    n_maxima: int
    n_minima: int
    n_saddles: int
    total_saddle_index: int
    boundary_ring: list[BoundaryRingPoint]
    is_string: bool
    morphology: str
    aspect_ratio: float
    spatial_diameter: float
    as_cluster: MicroCluster

    @property
    def composition_summary(self) -> str:
        """Human-readable composition string for the sidebar table."""
        parts: list[str] = []
        if self.n_maxima > 0:
            parts.append(f"{self.n_maxima} Max")
        if self.n_saddles > 0:
            if self.total_saddle_index > self.n_saddles:
                parts.append(f"{self.n_saddles} Sad (mult {self.total_saddle_index})")
            else:
                parts.append(f"{self.n_saddles} Sad")
        if self.n_minima > 0:
            parts.append(f"{self.n_minima} Min")
        return ", ".join(parts) if parts else "0 CPs"


def macro_string_to_cluster(ms: MacroString) -> MicroCluster:
    """Adapt a MacroString to the MicroCluster interface.

    Downstream subroutines (notably ``classify_cluster_polarity``) take a
    MicroCluster. This adapter exposes a bridged corridor through that same
    interface, so a string is polarity-classified by exactly the same rule as a
    lone cluster instead of needing a parallel code path.

    Args:
        ms: The bridged macro-string.

    Returns:
        A MicroCluster carrying the string's members, index and elliptical ring.
    """
    extent = _unit_spatial_diameter(ms.all_members, ms.centroid)
    return MicroCluster(
        cluster_id=ms.string_id,
        members=list(ms.all_members),
        centroid=ms.centroid,
        centroid_unit=ms.centroid_unit,
        angular_radius_rad=ms.semi_major_rad,
        angular_radius_deg=ms.angular_length_deg / 2.0,
        angular_diameter_rad=ms.angular_length_rad,
        angular_diameter_deg=ms.angular_length_deg,
        spatial_diameter=extent,
        n_maxima=ms.n_maxima,
        n_minima=ms.n_minima,
        n_saddles=ms.n_saddles,
        total_saddle_index=ms.total_saddle_index,
        local_euler_index=ms.local_euler_index,
        is_multi_cp=len(ms.all_members) > 1,
        boundary_ring=list(ms.boundary_ring),
        morphology="string",
        aspect_ratio=min(ms.aspect_ratio, 999.0),
        principal_axis_unit=ms.principal_axis_unit,
        semi_major_rad=ms.semi_major_rad,
        semi_minor_rad=ms.semi_minor_rad,
    )


def _unit_spatial_diameter(
    members: list[CriticalPoint], centroid: tuple[float, float, float]
) -> float:
    """Return twice the largest member-to-centroid distance.

    Args:
        members: Critical points in the unit.
        centroid: Unit centroid.

    Returns:
        Twice the maximum member-to-centroid distance, in Angstrom.
    """
    if not members:
        return 0.0
    cx, cy, cz = centroid
    far = max(
        math.sqrt(
            (m.position[0] - cx) ** 2
            + (m.position[1] - cy) ** 2
            + (m.position[2] - cz) ** 2
        )
        for m in members
    )
    return 2.0 * far


def _unit_from_cluster(cl: MicroCluster) -> ReductionUnit:
    """Wrap a lone micro-cluster as a reduction unit.

    Args:
        cl: The micro-cluster.

    Returns:
        A single-cluster ReductionUnit.
    """
    return ReductionUnit(
        unit_id=cl.cluster_id,
        origin_ids=(cl.cluster_id,),
        members=list(cl.members),
        centroid=cl.centroid,
        centroid_unit=cl.centroid_unit,
        local_euler_index=cl.local_euler_index,
        n_maxima=cl.n_maxima,
        n_minima=cl.n_minima,
        n_saddles=cl.n_saddles,
        total_saddle_index=cl.total_saddle_index,
        boundary_ring=list(cl.boundary_ring),
        is_string=False,
        morphology=cl.morphology,
        aspect_ratio=cl.aspect_ratio,
        spatial_diameter=cl.spatial_diameter,
        as_cluster=cl,
    )


def _unit_from_macro_string(ms: MacroString) -> ReductionUnit:
    """Wrap a bridged macro-string as a reduction unit.

    A one-cluster macro-string is the clustering stage's own string, not a
    bridge, so it keeps its ``MC`` identity. Renaming it ``MS3`` would imply a
    merge that never happened.

    Args:
        ms: The bridged corridor.

    Returns:
        A ReductionUnit carrying the summed index of its constituents.
    """
    bridged = len(ms.constituent_clusters) > 1
    unit_id = ms.string_id if bridged else ms.constituent_clusters[0].cluster_id
    return ReductionUnit(
        unit_id=unit_id,
        origin_ids=tuple(cl.cluster_id for cl in ms.constituent_clusters),
        members=list(ms.all_members),
        centroid=ms.centroid,
        centroid_unit=ms.centroid_unit,
        local_euler_index=ms.local_euler_index,
        n_maxima=ms.n_maxima,
        n_minima=ms.n_minima,
        n_saddles=ms.n_saddles,
        total_saddle_index=ms.total_saddle_index,
        boundary_ring=list(ms.boundary_ring),
        is_string=bridged,
        morphology="string",
        aspect_ratio=min(ms.aspect_ratio, 999.0),
        spatial_diameter=_unit_spatial_diameter(ms.all_members, ms.centroid),
        as_cluster=macro_string_to_cluster(ms),
    )


def build_reduction_units(
    clusters: list[MicroCluster],
    delta_theta_mesh_rad: float,
    sphere_radius: float,
    aggregate_strings: bool,
    k_bridge: float = 3.0,
    aspect_ratio_threshold: float = 2.0,
) -> tuple[list[ReductionUnit], int]:
    """Partition micro-clusters into the sets reduced to one effective CP each.

    With ``aggregate_strings`` off this is the identity partition: one unit per
    micro-cluster, reproducing the pre-aggregation pipeline exactly. With it on,
    collinear neighbours along one ridge/valley corridor are bridged first, so a
    corridor fragmented by the isotropic clustering radius -- for example a
    saddle/dipole/saddle chain whose fragments individually carry chi = 0 and
    chi = +1 -- is evaluated on its summed index and collapses to a single
    effective saddle at the corridor centre.

    Bridging is disjoint: every cluster lands in exactly one unit, so the sum of
    unit indices always equals the sum of cluster indices and the displayed
    Euler characteristic is invariant under aggregation.

    Args:
        clusters: Micro-clusters from the clustering stage.
        delta_theta_mesh_rad: Mesh pitch in radians.
        sphere_radius: Sphere radius R.
        aggregate_strings: Whether to bridge collinear corridors.
        k_bridge: Maximum centroid separation, in delta_theta units, for
            bridging two clusters into one corridor.
        aspect_ratio_threshold: Minimum tangent-plane aspect ratio for a bridged
            group to qualify as a corridor.

    Returns:
        Tuple of (reduction units, number of clusters folded into a corridor).
    """
    if not aggregate_strings:
        return [_unit_from_cluster(cl) for cl in clusters], 0

    macro_strings, isolated = aggregate_cluster_strings(
        clusters=clusters,
        delta_theta_mesh_rad=delta_theta_mesh_rad,
        sphere_radius=sphere_radius,
        k_bridge=k_bridge,
        aspect_ratio_threshold=aspect_ratio_threshold,
        bridge_all=True,
    )

    units: list[ReductionUnit] = [_unit_from_cluster(cl) for cl in isolated]
    n_bridged = 0
    for ms in macro_strings:
        units.append(_unit_from_macro_string(ms))
        if len(ms.constituent_clusters) > 1:
            n_bridged += len(ms.constituent_clusters)

    # Order like compute_micro_clusters does (largest first, then earliest
    # source cluster) so the sidebar table reads the same with aggregation on
    # or off. Sorting by unit_id would interleave MC10 before MC2.
    order = {cl.cluster_id: i for i, cl in enumerate(clusters)}
    units.sort(key=lambda u: (-len(u.members), min(order[o] for o in u.origin_ids)))
    return units, n_bridged


def neutral_pair_to_unit(pair: NeutralPair) -> ReductionUnit:
    """Wrap a neutral pair as a reduction unit.

    Args:
        pair: The neutral pair produced by :func:`find_neutral_pairs`.

    Returns:
        A ReductionUnit carrying the pair's summed (zero) index.
    """
    return ReductionUnit(
        unit_id=pair.pair_id,
        origin_ids=pair.origin_ids,
        members=list(pair.members),
        centroid=pair.centroid,
        centroid_unit=pair.centroid_unit,
        local_euler_index=pair.local_euler_index,
        n_maxima=pair.n_maxima,
        n_minima=pair.n_minima,
        n_saddles=pair.n_saddles,
        total_saddle_index=pair.total_saddle_index,
        boundary_ring=list(pair.boundary_ring),
        is_string=False,
        morphology="neutral_pair",
        aspect_ratio=1.0,
        spatial_diameter=_unit_spatial_diameter(pair.members, pair.centroid),
        as_cluster=pair.as_cluster,
    )


def apply_neutral_pairs(
    units: list[ReductionUnit],
    delta_theta_mesh_rad: float,
    field_span: float = 1.0,
    k_pair: float = 2.5,
    excluded_origin_ids: Iterable[str] = (),
    sphere_radius: float = 1.0,
) -> tuple[list[ReductionUnit], list[NeutralPair]]:
    """Replace eligible single-cluster units with neutral-pair units.

    Bridging runs first and owns every ``MS`` corridor; this stage only sees
    the standalone units bridging left behind.  A pair is formed when two
    single-origin units have opposite net index and centroids within
    ``k_pair * delta_theta`` (distance is the only gate; the scalar range is
    reported on the pair but does not filter).  The pair carries ``chi = 0``
    so Step 6 annihilates it through ``effective_reduction_decision``.

    Args:
        units: Post-bridge reduction units.
        delta_theta_mesh_rad: Mesh pitch in radians.
        field_span: Scalar field span ``ptp(f)``, for the reported barrier.
        k_pair: Maximum centroid separation in mesh-pitch units.
        excluded_origin_ids: Cluster IDs owned by another reduction stage.
        sphere_radius: Sphere radius R.

    Returns:
        Tuple of (units with neutral pairs substituted, the pairs found).
    """
    pairs = find_neutral_pairs(
        units=units,
        delta_theta_mesh_rad=delta_theta_mesh_rad,
        field_span=field_span,
        k_pair=k_pair,
        excluded_origin_ids=excluded_origin_ids,
        sphere_radius=sphere_radius,
    )
    if not pairs:
        return list(units), []

    pair_by_unit: dict[str, NeutralPair] = {}
    for pair in pairs:
        pair_by_unit[pair.unit_a_id] = pair
        pair_by_unit[pair.unit_b_id] = pair

    order = {u.unit_id: i for i, u in enumerate(units)}
    result: list[ReductionUnit] = []
    emitted: set[str] = set()
    for unit in units:
        matched = pair_by_unit.get(unit.unit_id)
        if matched is None:
            result.append(unit)
            continue
        if matched.pair_id in emitted:
            continue
        emitted.add(matched.pair_id)
        result.append(neutral_pair_to_unit(matched))

    result.sort(
        key=lambda u: (
            -len(u.members),
            min(order.get(oid, len(order)) for oid in u.origin_ids),
        )
    )
    return result, pairs


def local_union_to_unit(union: LocalUnion) -> ReductionUnit:
    """Wrap a local combine union as a reduction unit.

    Args:
        union: The union produced by :func:`apply_local_combines`.

    Returns:
        A ReductionUnit carrying the union's summed index and members.
    """
    return ReductionUnit(
        unit_id=union.union_id,
        origin_ids=union.origin_ids,
        members=list(union.members),
        centroid=union.centroid,
        centroid_unit=union.centroid_unit,
        local_euler_index=union.local_euler_index,
        n_maxima=union.n_maxima,
        n_minima=union.n_minima,
        n_saddles=union.n_saddles,
        total_saddle_index=union.total_saddle_index,
        boundary_ring=list(union.boundary_ring),
        is_string=False,
        morphology="local_combine",
        aspect_ratio=1.0,
        spatial_diameter=_unit_spatial_diameter(union.members, union.centroid),
        as_cluster=union.as_cluster,
    )


def raw_cp_to_ui(
    cp: CriticalPoint, center: tuple[float, float, float] | None = None
) -> dict[str, Any]:
    """Convert a raw Discrete Morse critical point into its sidebar/inspector dict.

    Args:
        cp: The raw CriticalPoint produced by the Morse detector, in the centred
            atom frame.
        center: World-frame nucleus. When given, the emitted position is mapped
            into world coordinates so the inspector, the VTK glyphs and the
            picker all agree.

    Returns:
        JSON-serializable dict consumed by the CP table and inspector card.
    """
    title, badge = _RAW_TYPE_META.get(cp.cp_type, (cp.cp_type, "grey"))
    return {
        "vertex_id": cp.vertex_id,
        "type": cp.cp_type,
        "type_title": title,
        "badge_color": badge,
        "value": cp.value,
        "position": list(to_global(cp.position, center) if center else cp.position),
        "multiplicity": cp.multiplicity,
        "id_label": f"{cp.cp_type[:3].upper()}_{cp.vertex_id}",
        "is_effective": False,
        "is_hidden": False,
        "moved_locally": False,
    }


def effective_cp_to_ui(
    entity_id: str,
    eff_type: str,
    position: tuple[float, float, float],
    value: float,
    index: int,
    members: list[CriticalPoint],
    origin_id: str,
    origin_label: str,
    fold_order: int,
    nudge: Any,
    center: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Convert a reduced effective critical point into its sidebar/inspector dict.

    Args:
        entity_id: Identifier of the effective entity (e.g. ``E-MAX_MC12``).
        eff_type: One of ``"E-MAX"``, ``"E-MIN"``, ``"E-SAD"``.
        position: Displayed (3,) coordinates in the centred atom frame
            (nudged when the nudge toggle is on).
        value: Representative scalar value of the collapsed set.
        index: Net topological index carried by the collapsed set.
        members: Constituent raw critical points.
        origin_id: Cluster / catastrophe identifier this entity was reduced from.
        origin_label: Human-readable origin kind ("Micro-Cluster" or "Catastrophe").
        fold_order: Symmetry fold order k used by the harmonic nudge.
        nudge: Optional ``NudgeResult`` when the harmonic nudge was applied.
        center: World-frame nucleus. When given, every emitted coordinate
            (position, nudge pre/post, member positions) is mapped into world
            coordinates.

    Returns:
        JSON-serializable dict consumed by the CP table and inspector card.
    """
    title, badge = _EFF_TYPE_META.get(eff_type, (eff_type, "grey"))
    nudge_applied = nudge is not None
    nudge_dict: dict[str, Any] | None = None
    if nudge is not None:
        nudge_dict = {
            "initial_position": list(
                to_global(nudge.initial_position, center)
                if center
                else nudge.initial_position
            ),
            "optimized_position": list(
                to_global(nudge.optimized_position, center)
                if center
                else nudge.optimized_position
            ),
            "displacement_ang_deg": nudge.displacement_ang_deg,
            "initial_energy": nudge.initial_energy,
            "final_energy": nudge.final_energy,
            "energy_drop": nudge.initial_energy - nudge.final_energy,
            "iterations": nudge.iterations,
            "converged": nudge.converged,
        }
    return {
        "vertex_id": -1,
        "type": eff_type,
        "type_title": title,
        "badge_color": badge,
        "value": value,
        "position": list(to_global(position, center) if center else position),
        "multiplicity": 1,
        "id_label": entity_id,
        "is_effective": True,
        "is_hidden": False,
        "moved_locally": False,
        "net_index": index,
        "member_count": len(members),
        "origin_id": origin_id,
        "origin_label": origin_label,
        "fold_order": fold_order,
        "nudge_applied": nudge_applied,
        "nudge": nudge_dict,
        "members": [
            {
                "vertex_id": m.vertex_id,
                "type": m.cp_type,
                "value": m.value,
                "multiplicity": m.multiplicity,
                "index_contrib": -m.multiplicity if m.cp_type == "saddle" else 1,
                "position": list(
                    to_global(m.position, center) if center else m.position
                ),
                "id_label": f"{m.cp_type[:3].upper()}_{m.vertex_id}",
            }
            for m in members
        ],
    }


def build_launch_requests(
    saddles: list[CriticalPoint],
    effective_cps: list[dict[str, Any]],
    hidden_vertex_ids: set[int],
    eff_ring_radius: dict[str, float],
    center: tuple[float, float, float],
    delta_theta_mesh_rad: float,
    k_pitch: float,
) -> list[SeedRequest]:
    """Build one excision-ring seed request per saddle the operator can see.

    The set is the **displayed** saddles, not the raw Morse output: a raw saddle
    absorbed by catastrophe fusion or a cluster reduction has no glyph, so
    seeding it would launch separatrices from a point the reduction replaced.
    Effective saddles are included, which is the whole reason the seeds are read
    off an excision boundary -- the cyclic-link scan needs a ``vertex_id`` and an
    effective CP has none.

    Args:
        saddles: Raw saddle critical points, in the centred atom frame.
        effective_cps: Effective CP UI dicts. Positions are **world frame** (the
            builder mapped them) and are the nudged centre when the nudge is on.
        hidden_vertex_ids: Raw vertices collapsed by reduction; excluded.
        eff_ring_radius: Initial excision radius per effective CP, keyed by
            ``id_label``. Falls back to the lone-critical-point rule when absent.
        center: World-frame nucleus, used to map effective positions back to the
            centred frame the algorithms work in.
        delta_theta_mesh_rad: Intrinsic angular mesh pitch.
        k_pitch: Micro-clustering pitch multiplier, which sets the floor of the
            lone-critical-point excision-radius rule.

    Returns:
        One :class:`SeedRequest` per visible saddle, raw first then effective,
        each carrying the fold order the reduction reports for it. Both raw and
        effective saddles request the second balanced ring
        (:data:`SADDLE_BALANCED_RINGS`).
    """
    # The excision-radius rule for a lone critical point: the boundary margin, or
    # half the clustering threshold, whichever is larger.
    lone_a0 = max(math.radians(1.5), k_pitch * delta_theta_mesh_rad / 2.0)

    requests: list[SeedRequest] = []
    for sd in saddles:
        if sd.vertex_id in hidden_vertex_ids:
            continue
        requests.append(
            SeedRequest(
                saddle_id=f"SAD_{sd.vertex_id}",
                centre=sd.position,
                saddle_value=sd.value,
                expected_k=int(sd.multiplicity) + 1,
                a0_rad=lone_a0,
                vertex_id=sd.vertex_id,
                multiplicity=int(sd.multiplicity),
                required_balanced=SADDLE_BALANCED_RINGS,
            )
        )

    for eff in effective_cps:
        if eff["type"] != "E-SAD":
            continue
        # The ring is generated fresh at this centre, so it sits on the effective
        # saddle -- including the nudged position -- rather than on the pre-nudge
        # centroid the constellation stored.
        centre = to_local(tuple(eff["position"]), center)
        requests.append(
            SeedRequest(
                saddle_id=str(eff["id_label"]),
                centre=(float(centre[0]), float(centre[1]), float(centre[2])),
                saddle_value=float(eff["value"]),
                expected_k=int(eff["fold_order"]),
                a0_rad=eff_ring_radius.get(str(eff["id_label"]), lone_a0),
                vertex_id=-1,
                multiplicity=0,
                required_balanced=SADDLE_BALANCED_RINGS,
            )
        )
    return requests


@dataclass
class ViewerSession:
    """The mesh-bound state of the viewer for one atom of one file.

    Everything in here changes when a different .plt or a different atom is
    loaded, so it is kept together in one object rather than spread over
    dozen closure variables. That is what makes a runtime reload possible:
    the session is replaced wholesale, and the pipeline reads from it.

    Attributes:
        plt_path: Absolute path of the loaded .plt.
        atom_number: The isolated atom (1-based).
        sphere_poly: The atom's sphere mesh, in the centred atom frame.
        field_items: The condensed fields discovered on that mesh.
        atom_info: Atom metadata (name, symbol, radius, nucleus, ...).
        center: World-frame nucleus of the atom.
        pts_np: (N, 3) centre-relative mesh vertices.
        triangles_np: (M, 3) triangle connectivity.
        render_poly: The mesh translated into the world frame, for drawing.
        locator: Kd-tree over ``pts_np`` for local neighbour queries, built once
            per mesh so hundreds of excision rings can share it.
        geom_info: Mesh geometry metrics (radius, pitch, counts).
        sphere_radius: Sphere radius R, in Angstrom.
        delta_theta_rad: Intrinsic angular mesh pitch, in radians.
        atom_items: Every atom the file carries data for, as Vuetify
            ``{title, value}`` pairs, for the viewer's atom selector.
        analyzed_atoms: The same inventory as :class:`AnalyzedAtom` records, for
            code that needs the radii and zone names rather than the labels.
    """

    plt_path: str
    atom_number: int
    sphere_poly: vtkPolyData
    field_items: list[dict[str, str]]
    atom_info: dict[str, Any]
    center: tuple[float, float, float]
    pts_np: npt.NDArray[np.float64]
    triangles_np: npt.NDArray[np.int32]
    render_poly: vtkPolyData
    locator: KNearestFinder
    geom_info: dict[str, Any]
    sphere_radius: float
    delta_theta_rad: float
    # ``object``, not ``str``: a field item's value is a field name, an atom
    # item's value is an atom NUMBER, and the selector must hand back an int.
    atom_items: list[dict[str, object]]
    analyzed_atoms: list[AnalyzedAtom]


def build_viewer_session(plt_path: str, atom_number: int) -> ViewerSession:
    """Extract a mesh and assemble the viewer state bound to it.

    The extracted mesh is centre-relative: ``pts_np`` and every coordinate
    the algorithms produce live in the atom's own frame, where the outward
    normal of a surface point is ``p / ||p||``. VTK draws in the world
    frame, so the surface mesh gets a translated copy and every glyph, ring
    and port is mapped back with ``to_global(center)``.

    Args:
        plt_path: Path to the .plt file.
        atom_number: Atom to isolate (1-based).

    Returns:
        The assembled :class:`ViewerSession`.

    Raises:
        FileNotFoundError: If the .plt file does not exist.
        RuntimeError: If the requested atom has no sphere mesh.
    """
    abs_plt = os.path.abspath(plt_path)
    sphere_poly, field_items, atom_info = extract_atom_sphere_mesh(
        abs_plt, target_atom_num=atom_number
    )

    center: tuple[float, float, float] = tuple(atom_info["center"])  # type: ignore[assignment]

    # ``vtk_to_numpy`` is typed to return an array of *some* dtype: the VTK signature
    # admits uint8 for a point field, which is not assignable to the float64/int32
    # every algorithm downstream is built on. np.asarray with an explicit dtype is
    # the honest narrowing -- a no-op when the array already matches (it always does
    # for a sphere mesh and a double field), a copy when it does not.
    pts_np: npt.NDArray[np.float64] = np.asarray(
        numpy_support.vtk_to_numpy(sphere_poly.GetPoints().GetData()),
        dtype=np.float64,
    )
    n_cells = sphere_poly.GetNumberOfPolys()
    cell_arr = numpy_support.vtk_to_numpy(sphere_poly.GetPolys().GetData())
    triangles_np: npt.NDArray[np.int32] = np.asarray(
        cell_arr.reshape((n_cells, 4))[:, 1:4], dtype=np.int32
    )

    render_poly = vtkPolyData()
    render_pts = vtkPoints()
    for p in to_global_array(pts_np, center):
        render_pts.InsertNextPoint(p[0], p[1], p[2])
    render_poly.SetPoints(render_pts)
    render_poly.SetPolys(sphere_poly.GetPolys())
    render_poly.GetPointData().ShallowCopy(sphere_poly.GetPointData())

    geom_info = analyze_mesh_geometry(
        pts_np, triangles_np, sphere_radius=float(atom_info["sphere_radius"])
    )

    # Indexed over the centred mesh (sphere_poly carries pts_np), which is the
    # frame every algorithm in the pipeline works in.
    locator = make_kdtree_nearest_finder(sphere_poly)

    # The inventory is read from the header, so the viewer can offer every
    # analysable atom rather than only the one it was launched with.
    analyzed_atoms = discover_analyzed_atoms(abs_plt)

    return ViewerSession(
        plt_path=abs_plt,
        atom_number=atom_number,
        sphere_poly=sphere_poly,
        field_items=field_items,
        atom_items=[
            {"title": atom.label, "value": atom.atom_number} for atom in analyzed_atoms
        ],
        analyzed_atoms=analyzed_atoms,
        atom_info=atom_info,
        center=center,
        pts_np=pts_np,
        triangles_np=triangles_np,
        render_poly=render_poly,
        locator=locator,
        geom_info=geom_info,
        sphere_radius=float(geom_info["sphere_radius"]),
        delta_theta_rad=float(geom_info["mesh_pitch_rad"]),
    )


def _uploaded_file_content(uploaded: Any) -> bytes | None:
    """Extract the bytes of a file uploaded from the browser.

    Trame's file widgets deliver the selected file as a dict carrying the
    file name, size, mime type and the content, which arrives either as a
    single ``bytes`` blob or as a list of chunks that have to be joined.

    Args:
        uploaded: The state value bound to the file input, or None.

    Returns:
        The file content as bytes, or None when nothing was uploaded.
    """
    if not isinstance(uploaded, dict):
        return None
    content = uploaded.get("content")
    if isinstance(content, list):
        chunks: list[bytes] = []
        for chunk in content:
            if isinstance(chunk, bytes):
                chunks.append(chunk)
        return b"".join(chunks) if chunks else None
    if isinstance(content, bytes):
        return content
    return None


def cluster_id_for_cp(
    cp_item: dict[str, Any] | None,
    clusters: list[dict[str, Any]],
) -> str | None:
    """Find the micro-cluster / corridor row that owns a selected critical point.

    The picker selects a CP by glyph, but the operator's question is "which set
    is this in?", so the Step 2 table must light up the owning row. The join
    differs by CP kind, exactly as the reduction stage builds it:

    - a RAW CP is a member of a unit, so match on ``members[].vertex_id``;
    - an EFFECTIVE CP carries ``origin_id``, the unit id it was reduced from, so
      match on the row's ``id``. A catastrophe-derived CP has a CAT-prefixed
      origin that lives in the catastrophe table, not here, and resolves to None.

    Args:
        cp_item: The selected CP dict (``state.selected_cp``), or None.
        clusters: ``state.clusters_list`` (the flattened reduction units).

    Returns:
        The matching row ``id``, or None when no row owns the CP.
    """
    if not isinstance(cp_item, dict):
        return None

    if cp_item.get("is_effective"):
        origin = cp_item.get("origin_id")
        if not isinstance(origin, str):
            return None
        for cl in clusters:
            if cl.get("id") == origin:
                return str(origin)
        return None

    vertex_id = cp_item.get("vertex_id")
    if not isinstance(vertex_id, int):
        return None
    for cl in clusters:
        for mem in cl.get("members", []):
            if mem.get("vertex_id") == vertex_id:
                return str(cl.get("id"))
    return None


def basin_center_id_for_cp(
    cp_item: dict[str, Any] | None,
    basin_centers: list[dict[str, Any]],
) -> str | None:
    """Find the basin-center row that corresponds to a selected critical point.

    Clicking a maximum glyph selects a CP, and the operator wants to know which
    maximum that is -- so the Extrema table must highlight the matching row. The
    two live in different id spaces, which is why this needs a rule rather than a
    lookup:

    - a RAW extremum carries ``vertex_id`` and its basin center is ``MAX_<v>`` /
      ``MIN_<v>``, so the join is exact and positional;
    - an EFFECTIVE CP carries ``origin_id`` (the cluster/catastrophe it collapsed
      from) and its basin center id is the CP's own ``id_label``, so the join is
      by id.

    A saddle is not an extremum and has no basin center, so it resolves to None
    and nothing is highlighted -- the micro-cluster row is the right thing to
    light up for a saddle, and the picker already does that.

    Args:
        cp_item: The selected CP dict (``state.selected_cp``), or None.
        basin_centers: ``state.basin_centers_list`` (the flattened UI dicts).

    Returns:
        The matching basin-center ``id``, or None when the CP is a saddle,
        hidden, or has no visible extremum.
    """
    if not isinstance(cp_item, dict):
        return None

    if cp_item.get("is_effective"):
        label = cp_item.get("id_label")
        if not isinstance(label, str):
            return None
        for bc in basin_centers:
            if bc.get("id") == label:
                return str(label)
        return None

    # Raw CP: only extrema have a basin center, and a CP collapsed into an
    # effective entity is not drawn as one.
    if cp_item.get("is_hidden"):
        return None
    if cp_item.get("type") not in ("maximum", "minimum"):
        return None
    vertex_id = cp_item.get("vertex_id")
    if not isinstance(vertex_id, int):
        return None
    prefix = "MAX" if cp_item["type"] == "maximum" else "MIN"
    want = f"{prefix}_{vertex_id}"
    for bc in basin_centers:
        if bc.get("id") == want:
            return str(want)
    return None


def saddle_seed_id_for_cp(
    cp_item: dict[str, Any] | None,
    seed_ids: set[str],
) -> str | None:
    """Find the launch seed a selected saddle CP owns.

    The connection table is keyed by the seed's ``saddle_id``, and the seed is
    named from the CP it was built from: ``SAD_<vertex_id>`` for a raw saddle
    (``build_launch_requests``) and the effective CP's own ``id_label``,
    ``E-SAD_<unit>``, for a reduced one. So the join is the ``id_label`` itself --
    no geometry, no tolerance -- provided the seed exists, which it does only for
    a VISIBLE saddle the launch stage seeded.

    Args:
        cp_item: The selected CP dict, or None.
        seed_ids: Every ``saddle_id`` in the connection table.

    Returns:
        The matching seed id, or None for a non-saddle CP, a hidden saddle, or a
        saddle the launch stage did not seed.
    """
    if not isinstance(cp_item, dict):
        return None
    if cp_item.get("type") not in ("saddle", "E-SAD"):
        return None
    if cp_item.get("is_hidden"):
        return None
    label = cp_item.get("id_label")
    if isinstance(label, str) and label in seed_ids:
        return label
    return None


def saddle_seed_id_for_cluster(
    cluster_item: dict[str, Any] | None,
    seed_ids: set[str],
) -> str | None:
    """Find the launch seed a selected saddle cluster / corridor owns.

    The picker tests cluster centroids before CP glyphs, so clicking a saddle
    glyph usually lands here, not on select_cp. A seeded saddle is either an
    effective saddle whose seed id is ``E-SAD_<cluster id>`` (the effective CP's
    id_label is built from the unit id, which is the cluster id), or a raw
    saddle left visible by the reduction, whose seed is ``SAD_<vertex>`` for one
    of the cluster's saddle members. A cluster with no seeded saddle -- all its
    members hidden, e.g. -- resolves to None.

    Args:
        cluster_item: The selected cluster dict, or None.
        seed_ids: Every ``saddle_id`` in the connection table.

    Returns:
        The matching seed id, or None.
    """
    if not isinstance(cluster_item, dict):
        return None
    cid = cluster_item.get("id")
    if isinstance(cid, str):
        want = f"E-SAD_{cid}"
        if want in seed_ids:
            return want
    for mem in cluster_item.get("members", []):
        if mem.get("type") != "saddle":
            continue
        vid = mem.get("vertex_id")
        if isinstance(vid, int):
            want = f"SAD_{vid}"
            if want in seed_ids:
                return want
    return None


def basin_center_id_for_cluster(
    cluster_item: dict[str, Any] | None,
    basin_centers: list[dict[str, Any]],
) -> str | None:
    """Find the extremum a selected micro-cluster / corridor IS, if it is one.

    The picker tests cluster centroids before CP glyphs, so clicking a maximum
    usually lands on the cluster, not the CP. The operator's question is the same
    either way -- "which maximum is this?" -- so the cluster path has to resolve
    the basin center too. Two id spaces, mirroring how the reduction names them:

    - a set reduced to an effective extremum is ``E-MAX_<unit_id>`` /
      ``E-MIN_<unit_id>`` (``effective_cp_to_ui`` builds that id_label, and
      ``extract_basin_centers`` copies it to ``center_id``);
    - a cluster left un-reduced contributes its raw members, ``MAX_<v>`` /
      ``MIN_<v>``.

    A saddle cluster matches neither and resolves to None, so clicking a saddle
    highlights the cluster row and clears the extremum selection.

    Args:
        cluster_item: The selected cluster dict (``state.selected_cluster``).
        basin_centers: ``state.basin_centers_list``.

    Returns:
        The matching basin-center ``id``, or None. A multi-member cluster can
        contain several extrema; the first match in table order wins, which is
        the highest-value one because the list is sorted by value descending.
    """
    if not isinstance(cluster_item, dict):
        return None

    cid = cluster_item.get("id")
    if isinstance(cid, str):
        for prefix in ("E-MAX_", "E-MIN_"):
            want = f"{prefix}{cid}"
            for bc in basin_centers:
                if bc.get("id") == want:
                    return str(want)

    member_ids = {
        f"{'MAX' if m.get('type') == 'maximum' else 'MIN'}_{m.get('vertex_id')}"
        for m in cluster_item.get("members", [])
        if isinstance(m.get("vertex_id"), int)
    }
    if not member_ids:
        return None
    for bc in basin_centers:
        if bc.get("id") in member_ids:
            return str(bc["id"])
    return None


def _geom_info_for_state(session: ViewerSession) -> dict[str, Any]:
    """Build the viewer's ``geom_info`` state entry from a session.

    Args:
        session: The session to read the geometry from.

    Returns:
        The state dict describing the mesh.
    """
    geom_info = session.geom_info
    atom_info = session.atom_info
    return {
        "num_vertices": geom_info["num_vertices"],
        "num_triangles": geom_info["num_triangles"],
        "num_edges": geom_info["num_edges"],
        "sphere_radius": float(geom_info["sphere_radius"]),
        "avg_edge_length": float(geom_info["avg_edge_length"]),
        "mesh_pitch_deg": float(geom_info["mesh_pitch_deg"]),
        "center": list(session.center),
        "center_offset": float(atom_info["center_offset"]),
        "radius_source": str(atom_info["radius_source"]),
    }


# Launch seed stubs: ascent (ridge / unstable manifold) is orange-red, descent
# (valley / stable manifold) is cyan. The same hues are used for the verified and
# the unverified actors, which differ only in opacity -- a third colour would add
# a legend entry for what is the same manifold, measured on a ring that disagreed
# with the reduction's index.
ASCENT_RGB = (1.0, 0.35, 0.10)
DESCENT_RGB = (0.10, 0.75, 1.0)
UNVERIFIED_OPACITY = 0.45

# Launch seed stub length, degrees of arc from the saddle centre. Fixed, not a
# control: the stub is a direction indicator, and its length must not vary with
# the excision ring radius the ring search happened to accept for each saddle.
LAUNCH_SEED_LENGTH_DEG = 5.0

# Step 3 connection arcs: gold, the same hue as the basin-center halo, at a
# slight transparency so overlapping arcs through a dense seed field stay
# separable and the sphere beneath them is not hidden.
MAX_ARC_RGB = (1.0, 0.84, 0.0)
MAX_ARC_OPACITY = 0.85

# Step 4 gradient connectors: cyan, deliberately far from gold. A traced ridge
# line is a different kind of claim than a straight geodesic -- it is the field
# itself, not a construction between endpoints -- so it must never be mistaken
# for one on screen.
GRADIENT_ARC_RGB = (0.0, 0.85, 1.0)

# Basin VERTEX arcs (basin Step 4). A vertex arc names the extremum a launch
# branch is a corner of, which is a statement about the basin's ADJACENCY, not
# about the boundary Step 3 draws -- so it gets its own hues, taken from the two
# extrema it joins: lime for a hill (the maximum a branch climbs to) and violet
# for a valley (the minimum it drains to). Neither is gold, because a vertex and
# a boundary arc on the same saddle must be tellable apart at a glance.
VERTEX_MAX_RGB = (0.55, 0.95, 0.10)
VERTEX_MIN_RGB = (0.72, 0.32, 0.95)
# An AMBIGUOUS vertex -- a pool the distance parameter tied AND the separation
# parameter could not separate -- is drawn dim white. It is the rule's own
# admission that it guessed, and it must be visible without being able to pass
# for a resolved vertex.
VERTEX_AMBIG_RGB = (0.92, 0.92, 0.92)
VERTEX_ARC_OPACITY = 0.9
VERTEX_AMBIG_OPACITY = 0.4

# Basin Step 3 CONNECTION LOOPS: the closed ring of connections around one
# extremum, chained from the vertex-target table. The ring is drawn in the hue of
# the CP it ENCLOSES, which is the opposite polarity from the arcs that form it --
# a maximum's ring is made of descent arcs (violet) and a minimum's of ascent arcs
# (lime) -- so the ring needs its own pair. Gold reads as "the enclosed CP's own
# colour" against the CP glyphs, so a ring is told from its arcs by being a closed
# loop of a hue its arcs never use.
LOOP_MAX_RGB = (1.00, 0.80, 0.10)
LOOP_MIN_RGB = (0.10, 0.80, 0.95)
LOOP_OPACITY = 0.95

# Basin Step 3, "show all ... connections": the whole set of connections of one
# polarity, drawn under the rings. Same hues as the rings, much fainter, so a
# connection that belongs to a ring reads as one bright line (the ring drawn over
# the connection) and a connection in NO ring reads as a faint orphan. Giving the
# show-all set its own colour would hide exactly that distinction.
CONN_ALL_OPACITY = 0.30

# A ring the chaining could not close and the completion rule had to close with a
# great-circle chord. The ring hue of the ENCLOSED CP, desaturated toward white:
# the family stays recognisable, and a synthetic closure is never mistaken for a
# separatrix the field supplied.
LOOP_DONE_MAX_RGB = (1.00, 0.92, 0.62)
LOOP_DONE_MIN_RGB = (0.66, 0.92, 0.98)

# Basin Step 4 REFINEMENT LEVEL 1: the connection after the field has been asked
# what its path is. Two actors, one per boundary group -- a MAXIMUM's boundary is
# made of descent connections and a MINIMUM's of ascent ones. The hues are the two
# the loops do not use, so a refined path is never mistaken for the ring it belongs
# to: magenta against the loops' gold, green against their cyan.
REFINE_MAX_RGB = (1.00, 0.30, 0.65)
REFINE_MIN_RGB = (0.35, 0.90, 0.35)
REFINE_OPACITY = 0.95

# A boundary segment REFINEMENT DID NOT IMPROVE, drawn in the connector's own
# gold. Two verdicts land here and they are the same geometry: the seed already
# aimed at its target (the gate kept the great circle on purpose, because it IS
# the connection) and the field REFUSED (both legs were traced, neither arrived,
# the tips never met, and a great circle stands in). In both cases what is on
# screen is the connector, so it wears the connector's colour, and the group's
# hue means exactly one thing: the field carried this segment.
#
# The operator's rule, verbatim: "the purpose of refining is to improve on the
# basic connectors. If neither level of refinement is successful then the
# boundary should default back to the connector as the link ... if you want to
# designate segments of that boundary that failed refinement with a different
# color use the gold color of the connector to indicate that segment failed
# refinement. But I need a full boundary."
#
# Gold is MAX_ARC_RGB, the Step 3 connector hue, so a boundary reads as the
# connectors it is built from with the field's improvements laid over them.
REFINE_CONNECTOR_RGB = MAX_ARC_RGB
REFINE_CONNECTOR_OPACITY = 0.9

# The ridge probe's two glyph sets. Knots are BLACK: they mark a position on the
# traced path (a sharp continuous bend), and black is the one hue that reads as
# "a mark on the geometry" against the cyan path, the gold arcs and the sphere.
# Ridge points are WHITE: they are NOT on the path -- they are where the field's
# ridge lies beside it -- and white is the only colour in the scene that does not
# already mean a manifold, an extremum or a connector. The contrast is the point:
# the operator is comparing two lines, one drawn and one measured.
RIDGE_KNOT_RGB = (0.0, 0.0, 0.0)
RIDGE_PROBE_RGB = (1.0, 1.0, 1.0)

# Refused probe samples: a dim grey mark ON the path. Grey because it means
# "sampled, no answer", not "a feature"; on the path because the probe declined to
# move it. Without this the operator sees a bare stretch of cyan and cannot tell
# "the field does not define a ridge here" from "the probe is broken".
RIDGE_REFUSE_RGB = (0.45, 0.45, 0.45)

#: The IMPORTED boundary overlay, drawn in its own pair of hues. They must not
#: collide with the live boundary: the whole point of the feature is to see a
#: rho basin lying on top of a Shape Index surface, and a ring drawn in the
#: gold the live maximum ring uses is unreadable. Indigo and teal are the two
#: hues this drawer does not use for geometry, and the CPs are white -- the
#: colour the ridge probe already uses for "this is a marker, not a feature".
OVERLAY_MAX_RGB = (0.30, 0.30, 1.00)
OVERLAY_MIN_RGB = (0.00, 0.75, 0.65)
OVERLAY_CP_RGB = (1.00, 1.00, 1.00)
#: Slightly inside the live rings' 1.020 shell. Two overlays at the same radius
#: z-fight, and the imported boundary is the one that should sit behind.
OVERLAY_LIFT = 1.014
OVERLAY_OPACITY = 1.0
#: Base glyph radius for an overlay's critical points, Angstrom. A touch under
#: the drawer's own extrema (0.045) so an imported CP reads as a marker beside
#: the live one, not as a duplicate of it; the ``cp_glyph_scale`` slider is
#: applied on top, in :func:`_emit_boundary_overlay`.
OVERLAY_CP_RADIUS = 0.038

# Sidebar row highlight. Clicking a glyph in the scene selects a CP, a cluster,
# or a basin center; the matching table row must light up so the operator can
# read the designation. Vue strips <style> from templates, so there is no custom
# CSS to hook -- the highlight is a Vuetify utility class bound with :class.
# Each expression is the row's static classes plus the tint when the row is the
# selected one. Trame emits a dynamic binding only for a tuple value, hence the
# trailing comma at each use site.
CLUSTER_ROW_CLASSES = (
    "`cursor-pointer` + (cl.id === highlighted_cluster_id ? ' bg-amber-lighten-4' : '')"
)
EFFECTIVE_CP_ROW_CLASSES = (
    "`cursor-pointer` + (selected_cp && selected_cp.id_label === ecp.id_label"
    " ? ' bg-amber-lighten-4' : '')"
)
BASIN_CENTER_ROW_CLASSES = (
    "`cursor-pointer` + (selected_basin_center"
    " && selected_basin_center.id === bc.id"
    " ? ' bg-amber-lighten-4' : '')"
)


def _append_lifted_arc(
    pts: Any,
    cells: Any,
    points: Sequence[Sequence[float]],
    center: Any,
    lift: float = 1.020,
) -> None:
    """Append one arc's points to a polydata/cellarray, lifted off the sphere.

    A connector travels on the sphere of radius ``sphere_radius`` about
    ``center``, and both renderers would be z-fighting with the surface at that
    radius, so every arc is drawn 2% further out. The points arrive in the WORLD
    frame, so the lift has to be applied about the nucleus: drop back to centred
    first, scale the radial, go back out. Same arithmetic for both the gold and
    the cyan actor, and for the dim geodesic beside a traced stub -- one
    subroutine, so the three shells cannot drift apart by an edit.

    Args:
        pts: The VTK ``vtkPoints`` to append into.
        cells: The VTK ``vtkCellArray`` that receives one polyline cell.
        points: The arc's vertices, in the world frame, in travel order.
        center: The sphere's centre in the world frame, as ``(x, y, z)``.
        lift: Multiplicative radial scale. 1.020 for an arc's own shell; the
            traced stub uses the same so the two never separate.
    """
    base = pts.GetNumberOfPoints()
    for p in points:
        lifted = to_global(radial_offset(to_local(p, center), lift), center)
        pts.InsertNextPoint(lifted[0], lifted[1], lifted[2])
    cells.InsertNextCell(len(points))
    for k in range(len(points)):
        cells.InsertCellPoint(base + k)


def launch_seed_stub_endpoint(
    saddle_position: npt.ArrayLike,
    launch_position: npt.ArrayLike,
    sphere_radius: float,
    length_deg: float = LAUNCH_SEED_LENGTH_DEG,
) -> tuple[float, float, float]:
    """Endpoint of a fixed-length launch-seed stub, in the centred atom frame.

    The seed stub is a direction indicator: it leaves the saddle centre along
    the branch's launch direction. Its length is a fixed angular arc rather than
    the distance to ``launch_position``, because that distance is the excision
    ring radius the ring search accepted for this saddle, which varies with the
    field. A fixed arc keeps every stub the same length on screen.

    Args:
        saddle_position: Saddle centre in the centred atom frame.
        launch_position: The branch's launch port in the centred atom frame;
            only its direction from the saddle is used.
        sphere_radius: Atom sphere radius R.
        length_deg: Stub length in degrees of arc from the saddle centre.

    Returns:
        The stub endpoint in the centred atom frame, at ``sphere_radius`` from
        the nucleus. Degenerate inputs (a saddle at the centre, or a port
        coincident with the saddle) return the saddle position unchanged.
    """
    saddle = np.asarray(saddle_position, dtype=np.float64)
    saddle_unit = unit_vector(saddle)
    if saddle_unit is None:
        return (
            float(saddle[0]),
            float(saddle[1]),
            float(saddle[2]),
        )
    port = np.asarray(launch_position, dtype=np.float64)
    direction = unit_vector(tangent_project(port, saddle_unit))
    if direction is None:
        return (
            float(saddle[0]),
            float(saddle[1]),
            float(saddle[2]),
        )
    return rotate_towards(
        saddle_unit, direction, math.radians(float(length_deg)), sphere_radius
    )


def _make_seed_actor(
    renderer: Any,
    rgb: tuple[float, float, float],
    opacity: float = 1.0,
    radius: float = 0.008,
) -> tuple[vtkPolyData, vtkActor]:
    """Build a launch-seed tube pipeline and register its actor with the renderer.

    Args:
        renderer: The renderer to add the actor to.
        rgb: Actor colour as (r, g, b).
        opacity: Actor opacity; below 1 marks the seeds as provisional.
        radius: Tube radius in Angstrom. The default suits a seed line; a feature
            measured in hundredths of an Angstrom (the ridge probe's tick) needs a
            tube THINNER than the feature, or the blob swallows it.

    Returns:
        Tuple of the (empty) polydata to fill with seed lines and the actor.
    """
    poly = vtkPolyData()
    tubes = vtkTubeFilter()
    tubes.SetInputData(poly)
    tubes.SetRadius(radius)
    tubes.SetNumberOfSides(8)
    tubes.CappingOn()

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(tubes.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*rgb)
    actor.GetProperty().SetAmbient(0.8)
    actor.GetProperty().SetDiffuse(0.2)
    if opacity < 1.0:
        actor.GetProperty().SetOpacity(opacity)
    actor.SetVisibility(False)
    renderer.AddActor(actor)
    return poly, actor


def _make_glyph_actor(
    renderer: Any,
    rgb: tuple[float, float, float],
    radius: float,
) -> tuple[vtkPolyData, vtkActor, vtkSphereSource]:
    """Build a sphere-glyph pipeline over a point set and register its actor.

    The point-set analogue of :func:`_make_seed_actor`: the caller fills the
    returned polydata's points and the glyphs appear at them. Scaling is off so
    every glyph is the same size regardless of the field's value at its position.

    The sphere source is returned as well, because the glyph size is a property
    of the SOURCE, not of the actor: an overlay's critical points follow the
    drawer's ``cp_glyph_scale`` slider, and a caller given only the polydata and
    the actor has no way to change the radius.

    Args:
        renderer: The renderer to add the actor to.
        rgb: Glyph colour as (r, g, b).
        radius: Glyph radius in Angstrom.

    Returns:
        Tuple of the (empty) polydata to fill with points, the actor, and the
        sphere source whose radius sets the glyph size.
    """
    poly = vtkPolyData()
    poly.SetPoints(vtkPoints())

    src = vtkSphereSource()
    src.SetRadius(radius)
    src.SetThetaResolution(14)
    src.SetPhiResolution(14)

    glyph = vtkGlyph3D()
    glyph.SetSourceConnection(src.GetOutputPort())
    glyph.SetInputData(poly)
    glyph.SetScaleModeToDataScalingOff()

    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(glyph.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*rgb)
    actor.GetProperty().SetAmbient(0.75)
    actor.GetProperty().SetDiffuse(0.35)
    actor.SetVisibility(False)
    renderer.AddActor(actor)
    return poly, actor, src


def run_sphere_viewer(
    plt_file: str,
    atom_num: int = 1,
    port: int | None = None,
    open_browser: bool = True,
    params_path: str | None = None,
) -> None:
    """Launch Step 2 sphere viewer application for a given atom and PLT file.

    Args:
        plt_file: Path to the .plt file to open.
        atom_num: Atom to isolate (1-based).
        port: Trame web server port.
        open_browser: Whether to open a browser on startup.
        params_path: Optional path to a parameter snapshot to restore on
            startup. The snapshot may name a different file, atom or field;
            the viewer opens whatever it asks for.
    """
    session = build_viewer_session(plt_file, atom_num)
    field_items = session.field_items
    atom_info = session.atom_info
    render_poly = session.render_poly

    # Renderer and Window
    renderer = vtkRenderer()
    renderer.SetBackground(0.12, 0.13, 0.16)
    renderer.SetBackground2(0.20, 0.22, 0.26)
    renderer.SetGradientBackground(True)

    render_window = vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetSize(1000, 750)
    render_window.SetWindowName(
        f"gba_topology2 - Sphere Viewer: {atom_info['atom_name']}"
    )
    render_window.SetOffScreenRendering(1)

    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
    interactor.Initialize()

    # Molecule inset (upper-left): the ball-and-stick reference view.
    # The molecule is a property of the FILE, not the atom, so it is read
    # once per .plt and cached across atom switches; the inset RENDERER is
    # rebuilt whenever the current atom, the mode, or the file changes.
    # read_molecule seeks past every zone it does not want, so even the
    # 854 MB arwen file costs ~2 s at first launch.
    molecule_cache: dict[str, Molecule] = {}

    def _molecule_for(plt_path: str) -> Molecule:
        cached = molecule_cache.get(plt_path)
        if cached is not None:
            return cached
        try:
            cached = read_molecule(plt_path)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[sphere_viewer] molecule read failed for {plt_path}: {exc}")
            cached = Molecule()
        molecule_cache[plt_path] = cached
        return cached

    inset_renderer: vtkRenderer | None = None

    def _rebuild_inset() -> None:
        """Rebuild the inset renderer for the current file, atom, and mode."""
        nonlocal inset_renderer
        if inset_renderer is not None:
            render_window.RemoveRenderer(inset_renderer)
            inset_renderer = None
        if not bool(state.show_molecule_inset):
            return
        molecule = _molecule_for(session.plt_path)
        if molecule.n_atoms == 0:
            return
        inset_renderer = build_inset_renderer(
            molecule,
            session.atom_number,
            str(state.molecule_inset_mode or "full"),
        )
        render_window.AddRenderer(inset_renderer)

    def _sync_inset_camera(_caller: Any, _event: Any) -> None:
        """Mirror the main camera's orientation onto the inset (lockstep)."""
        if inset_renderer is not None:
            sync_inset_orientation(
                renderer.GetActiveCamera(), inset_renderer.GetActiveCamera()
            )

    renderer.GetActiveCamera().AddObserver(vtkCommand.ModifiedEvent, _sync_inset_camera)

    # Orientation axes
    axes_actor = vtkAxesActor()
    axes_actor.SetShaftTypeToCylinder()
    axes_actor.SetCylinderRadius(0.03)
    axes_actor.SetTotalLength(1.0, 1.0, 1.0)
    axes_actor.SetNormalizedShaftLength(0.75, 0.75, 0.75)
    axes_actor.SetNormalizedTipLength(0.25, 0.25, 0.25)
    for cap_actor in (
        axes_actor.GetXAxisCaptionActor2D(),
        axes_actor.GetYAxisCaptionActor2D(),
        axes_actor.GetZAxisCaptionActor2D(),
    ):
        cap_actor.GetTextActor().SetTextScaleModeToNone()
        cap_prop = cap_actor.GetCaptionTextProperty()
        cap_prop.SetFontSize(16)
        cap_prop.BoldOn()
        cap_prop.ShadowOn()

    orientation_widget = vtkOrientationMarkerWidget()
    orientation_widget.SetOrientationMarker(axes_actor)
    orientation_widget.SetInteractor(interactor)
    orientation_widget.SetViewport(0.72, 0.72, 0.98, 0.98)
    orientation_widget.SetEnabled(1)
    orientation_widget.InteractiveOff()

    # 1. Sphere Surface Flood Actor
    flood_mapper = vtkPolyDataMapper()
    flood_mapper.SetInputData(render_poly)
    flood_mapper.SetScalarModeToUsePointFieldData()
    flood_mapper.ScalarVisibilityOn()

    flood_actor = vtkActor()
    flood_actor.SetMapper(flood_mapper)
    flood_actor.GetProperty().SetAmbient(0.35)
    flood_actor.GetProperty().SetDiffuse(0.75)
    flood_actor.GetProperty().SetSpecular(0.40)
    flood_actor.GetProperty().SetSpecularPower(30)
    renderer.AddActor(flood_actor)

    # 2. Sphere Isocontours Actor
    contour_filter = vtkContourFilter()
    contour_filter.SetInputData(render_poly)

    contour_mapper = vtkPolyDataMapper()
    contour_mapper.SetInputConnection(contour_filter.GetOutputPort())
    contour_mapper.ScalarVisibilityOff()

    contour_actor = vtkActor()
    contour_actor.SetMapper(contour_mapper)
    contour_actor.GetProperty().SetColor(1.0, 1.0, 1.0)
    contour_actor.GetProperty().SetLineWidth(1.8)
    contour_actor.GetProperty().SetLighting(False)
    renderer.AddActor(contour_actor)

    # 3. Sphere Wireframe Actor
    sphere_wire_mapper = vtkPolyDataMapper()
    sphere_wire_mapper.SetInputData(render_poly)
    sphere_wire_mapper.ScalarVisibilityOff()

    sphere_wire_actor = vtkActor()
    sphere_wire_actor.SetMapper(sphere_wire_mapper)
    sphere_wire_actor.GetProperty().SetRepresentationToWireframe()
    sphere_wire_actor.GetProperty().SetColor(0.85, 0.85, 0.85)
    sphere_wire_actor.GetProperty().SetOpacity(0.20)
    sphere_wire_actor.GetProperty().SetLineWidth(1.0)
    sphere_wire_actor.SetVisibility(False)
    renderer.AddActor(sphere_wire_actor)

    # 4. Critical Point Glyphs
    # Maxima (Red Spheres)
    maxima_pts = vtkPoints()
    maxima_poly = vtkPolyData()
    maxima_poly.SetPoints(maxima_pts)

    max_sphere_src = vtkSphereSource()
    max_sphere_src.SetRadius(0.045)
    max_sphere_src.SetThetaResolution(16)
    max_sphere_src.SetPhiResolution(16)

    max_glyph = vtkGlyph3D()
    max_glyph.SetSourceConnection(max_sphere_src.GetOutputPort())
    max_glyph.SetInputData(maxima_poly)
    max_glyph.ScalingOff()

    max_mapper = vtkPolyDataMapper()
    max_mapper.SetInputConnection(max_glyph.GetOutputPort())
    max_mapper.ScalarVisibilityOff()

    max_actor = vtkActor()
    max_actor.SetMapper(max_mapper)
    max_actor.GetProperty().SetColor(0.95, 0.15, 0.15)
    max_actor.GetProperty().SetAmbient(0.6)
    max_actor.GetProperty().SetDiffuse(0.6)
    renderer.AddActor(max_actor)

    # Minima (Blue Spheres)
    minima_pts = vtkPoints()
    minima_poly = vtkPolyData()
    minima_poly.SetPoints(minima_pts)

    min_sphere_src = vtkSphereSource()
    min_sphere_src.SetRadius(0.045)
    min_sphere_src.SetThetaResolution(16)
    min_sphere_src.SetPhiResolution(16)

    min_glyph = vtkGlyph3D()
    min_glyph.SetSourceConnection(min_sphere_src.GetOutputPort())
    min_glyph.SetInputData(minima_poly)
    min_glyph.ScalingOff()

    min_mapper = vtkPolyDataMapper()
    min_mapper.SetInputConnection(min_glyph.GetOutputPort())
    min_mapper.ScalarVisibilityOff()

    min_actor = vtkActor()
    min_actor.SetMapper(min_mapper)
    min_actor.GetProperty().SetColor(0.15, 0.55, 0.95)
    min_actor.GetProperty().SetAmbient(0.6)
    min_actor.GetProperty().SetDiffuse(0.6)
    renderer.AddActor(min_actor)

    # Saddles (Green Cubes)
    saddles_pts = vtkPoints()
    saddles_poly = vtkPolyData()
    saddles_poly.SetPoints(saddles_pts)

    sad_cube_src = vtkCubeSource()
    sad_cube_src.SetXLength(0.065)
    sad_cube_src.SetYLength(0.065)
    sad_cube_src.SetZLength(0.065)

    sad_glyph = vtkGlyph3D()
    sad_glyph.SetSourceConnection(sad_cube_src.GetOutputPort())
    sad_glyph.SetInputData(saddles_poly)
    sad_glyph.ScalingOff()

    sad_mapper = vtkPolyDataMapper()
    sad_mapper.SetInputConnection(sad_glyph.GetOutputPort())
    sad_mapper.ScalarVisibilityOff()

    sad_actor = vtkActor()
    sad_actor.SetMapper(sad_mapper)
    sad_actor.GetProperty().SetColor(0.20, 0.85, 0.35)
    sad_actor.GetProperty().SetAmbient(0.6)
    sad_actor.GetProperty().SetDiffuse(0.6)
    renderer.AddActor(sad_actor)

    # 5. Micro-Cluster Boundary Rings (Tubes on sphere surface)
    cluster_rings_poly = vtkPolyData()
    cluster_rings_tubes = vtkTubeFilter()
    cluster_rings_tubes.SetInputData(cluster_rings_poly)
    cluster_rings_tubes.SetRadius(0.010)
    cluster_rings_tubes.SetNumberOfSides(12)
    cluster_rings_tubes.CappingOn()

    cluster_rings_mapper = vtkPolyDataMapper()
    cluster_rings_mapper.SetInputConnection(cluster_rings_tubes.GetOutputPort())
    cluster_rings_mapper.ScalarVisibilityOff()

    cluster_rings_actor = vtkActor()
    cluster_rings_actor.SetMapper(cluster_rings_mapper)
    cluster_rings_actor.GetProperty().SetColor(0.05, 0.05, 0.05)  # Crisp black rings
    cluster_rings_actor.GetProperty().SetAmbient(0.9)
    cluster_rings_actor.GetProperty().SetDiffuse(0.1)
    renderer.AddActor(cluster_rings_actor)

    # 5a. Annulled Cluster Rings (ghost-grey tubes): boundary of a chi = 0 set that
    # reduced to NOTHING. The glyph is gone; the ring is the record of the annulment.
    annulled_rings_poly = vtkPolyData()
    annulled_rings_tubes = vtkTubeFilter()
    annulled_rings_tubes.SetInputData(annulled_rings_poly)
    annulled_rings_tubes.SetRadius(0.014)
    annulled_rings_tubes.SetNumberOfSides(12)
    annulled_rings_tubes.CappingOn()

    annulled_rings_mapper = vtkPolyDataMapper()
    annulled_rings_mapper.SetInputConnection(annulled_rings_tubes.GetOutputPort())
    annulled_rings_mapper.ScalarVisibilityOff()

    annulled_rings_actor = vtkActor()
    annulled_rings_actor.SetMapper(annulled_rings_mapper)
    annulled_rings_actor.GetProperty().SetColor(0.78, 0.78, 0.82)  # Ghost grey
    annulled_rings_actor.GetProperty().SetAmbient(0.9)
    annulled_rings_actor.GetProperty().SetDiffuse(0.1)
    annulled_rings_actor.GetProperty().SetOpacity(0.85)
    annulled_rings_actor.SetVisibility(False)
    renderer.AddActor(annulled_rings_actor)

    # 5b. Catastrophe Rings (Purple tubes on sphere surface)
    cat_rings_poly = vtkPolyData()
    cat_rings_tubes = vtkTubeFilter()
    cat_rings_tubes.SetInputData(cat_rings_poly)
    cat_rings_tubes.SetRadius(0.012)
    cat_rings_tubes.SetNumberOfSides(12)
    cat_rings_tubes.CappingOn()

    cat_rings_mapper = vtkPolyDataMapper()
    cat_rings_mapper.SetInputConnection(cat_rings_tubes.GetOutputPort())
    cat_rings_mapper.ScalarVisibilityOff()

    cat_rings_actor = vtkActor()
    cat_rings_actor.SetMapper(cat_rings_mapper)
    cat_rings_actor.GetProperty().SetColor(0.60, 0.20, 0.85)  # Purple
    cat_rings_actor.GetProperty().SetAmbient(0.8)
    cat_rings_actor.GetProperty().SetDiffuse(0.2)
    renderer.AddActor(cat_rings_actor)

    # 5c. Boundary Ports: Ridge Ports (orange-red) and Valley Ports (cyan).
    # Colours match the launch-seed actors below: a ridge port is the ascent
    # (unstable) manifold and a valley port is the descent (stable) manifold, and
    # once seeds launch from the ports they are the same manifold, so they must
    # not be drawn in opposite colours.
    vports_pts = vtkPoints()
    vports_poly = vtkPolyData()
    vports_poly.SetPoints(vports_pts)

    vport_src = vtkSphereSource()
    vport_src.SetRadius(0.035)
    vport_src.SetThetaResolution(14)
    vport_src.SetPhiResolution(14)

    vport_glyph = vtkGlyph3D()
    vport_glyph.SetSourceConnection(vport_src.GetOutputPort())
    vport_glyph.SetInputData(vports_poly)
    vport_glyph.SetScaleModeToDataScalingOff()

    vport_mapper = vtkPolyDataMapper()
    vport_mapper.SetInputConnection(vport_glyph.GetOutputPort())
    vport_mapper.ScalarVisibilityOff()

    vport_actor = vtkActor()
    vport_actor.SetMapper(vport_mapper)
    # Valley ports are the descent manifold: the same hue as the descent seeds
    # that launch from them, shared through the module constant.
    vport_actor.GetProperty().SetColor(*DESCENT_RGB)
    vport_actor.GetProperty().SetAmbient(0.7)
    vport_actor.GetProperty().SetDiffuse(0.5)
    renderer.AddActor(vport_actor)

    rports_pts = vtkPoints()
    rports_poly = vtkPolyData()
    rports_poly.SetPoints(rports_pts)

    rport_src = vtkSphereSource()
    rport_src.SetRadius(0.035)
    rport_src.SetThetaResolution(14)
    rport_src.SetPhiResolution(14)

    rport_glyph = vtkGlyph3D()
    rport_glyph.SetSourceConnection(rport_src.GetOutputPort())
    rport_glyph.SetInputData(rports_poly)
    rport_glyph.SetScaleModeToDataScalingOff()

    rport_mapper = vtkPolyDataMapper()
    rport_mapper.SetInputConnection(rport_glyph.GetOutputPort())
    rport_mapper.ScalarVisibilityOff()

    rport_actor = vtkActor()
    rport_actor.SetMapper(rport_mapper)
    # Ridge ports are the ascent manifold: the same hue as the ascent seeds that
    # launch from them, shared through the module constant.
    rport_actor.GetProperty().SetColor(*ASCENT_RGB)
    rport_actor.GetProperty().SetAmbient(0.7)
    rport_actor.GetProperty().SetDiffuse(0.5)
    renderer.AddActor(rport_actor)

    # 6. Selection Highlight Actor
    highlight_src = vtkSphereSource()
    highlight_src.SetRadius(0.08)
    highlight_src.SetThetaResolution(18)
    highlight_src.SetPhiResolution(18)

    highlight_mapper = vtkPolyDataMapper()
    highlight_mapper.SetInputConnection(highlight_src.GetOutputPort())

    highlight_actor = vtkActor()
    highlight_actor.SetMapper(highlight_mapper)
    highlight_actor.GetProperty().SetColor(1.0, 0.95, 0.1)  # Vivid yellow
    highlight_actor.GetProperty().SetRepresentationToWireframe()
    highlight_actor.GetProperty().SetLineWidth(3.0)
    highlight_actor.SetVisibility(False)
    renderer.AddActor(highlight_actor)

    # 7. Cluster Member Highlight Rings (Cyan wireframe spheres)
    cluster_members_pts = vtkPoints()
    cluster_members_poly = vtkPolyData()
    cluster_members_poly.SetPoints(cluster_members_pts)

    cluster_member_src = vtkSphereSource()
    cluster_member_src.SetRadius(0.065)
    cluster_member_src.SetThetaResolution(16)
    cluster_member_src.SetPhiResolution(16)

    cluster_members_glyph = vtkGlyph3D()
    cluster_members_glyph.SetSourceConnection(cluster_member_src.GetOutputPort())
    cluster_members_glyph.SetInputData(cluster_members_poly)
    cluster_members_glyph.ScalingOff()

    cluster_members_mapper = vtkPolyDataMapper()
    cluster_members_mapper.SetInputConnection(cluster_members_glyph.GetOutputPort())
    cluster_members_mapper.ScalarVisibilityOff()

    cluster_members_actor = vtkActor()
    cluster_members_actor.SetMapper(cluster_members_mapper)
    cluster_members_actor.GetProperty().SetColor(0.2, 0.9, 1.0)  # Cyan
    cluster_members_actor.GetProperty().SetRepresentationToWireframe()
    cluster_members_actor.GetProperty().SetLineWidth(2.5)
    cluster_members_actor.SetVisibility(False)
    renderer.AddActor(cluster_members_actor)

    # 8. Active Basin Center Halo Actor (Gold wireframe sphere)
    basin_center_src = vtkSphereSource()
    basin_center_src.SetRadius(0.09)
    basin_center_src.SetThetaResolution(20)
    basin_center_src.SetPhiResolution(20)

    basin_center_mapper = vtkPolyDataMapper()
    basin_center_mapper.SetInputConnection(basin_center_src.GetOutputPort())

    basin_center_actor = vtkActor()
    basin_center_actor.SetMapper(basin_center_mapper)
    basin_center_actor.GetProperty().SetColor(1.0, 0.84, 0.0)  # Pure Gold
    basin_center_actor.GetProperty().SetRepresentationToWireframe()
    basin_center_actor.GetProperty().SetLineWidth(3.5)
    basin_center_actor.SetVisibility(False)
    renderer.AddActor(basin_center_actor)

    # 8b. Wedge Step 2: the seed skeleton of the pinned basin. The inner ring
    # (one mesh spacing inside the boundary, capped-smoothed) is a tube so it
    # reads as a curve; the seeds are glyphs so each one reads as a point.
    # Colours come from wedge_scene so the standalone scene builder and the
    # viewer cannot drift apart.
    wedge_inner_poly, wedge_inner_actor = _make_seed_actor(renderer, INNER_COLOR)
    # Glyph radius 0.015 A: double the inner tube's 0.008 so each seed reads
    # as a point ON the curve, not a bead lost inside it.
    wedge_seed_poly, wedge_seed_actor, _wedge_seed_src = _make_glyph_actor(
        renderer, SEED_COLOR, 0.015
    )

    # 8c. Wedge Step 3: the gradient-path bundle of the pinned basin. One
    # actor for the paths (tubes, coloured by terminus reason through a
    # lookup table built from wedge_scene's palette, so the scene builder's
    # indices and the viewer's colours cannot drift) and one for the terminus
    # glyphs. The scalar array is the numeric reason index the scene builder
    # publishes as the active scalars.
    wedge_paths_poly = vtkPolyData()
    _paths_tubes = vtkTubeFilter()
    _paths_tubes.SetInputData(wedge_paths_poly)
    _paths_tubes.SetRadius(0.004)
    _paths_tubes.SetNumberOfSides(6)
    _paths_mapper = vtkPolyDataMapper()
    _paths_mapper.SetInputConnection(_paths_tubes.GetOutputPort())
    _paths_mapper.SetScalarModeToUsePointFieldData()
    _paths_mapper.ScalarVisibilityOn()
    wedge_paths_lut = vtkLookupTable()
    wedge_paths_lut.SetNumberOfTableValues(len(TERMINUS_REASONS))
    for _i, _reason in enumerate(TERMINUS_REASONS):
        wedge_paths_lut.SetTableValue(_i, *REASON_COLORS[_reason], 1.0)
    wedge_paths_lut.SetRange(0.0, max(len(TERMINUS_REASONS) - 1, 1))
    wedge_paths_lut.Build()
    _paths_mapper.SetLookupTable(wedge_paths_lut)
    wedge_paths_actor = vtkActor()
    wedge_paths_actor.SetMapper(_paths_mapper)
    wedge_paths_actor.GetProperty().SetAmbient(0.8)
    wedge_paths_actor.GetProperty().SetDiffuse(0.2)
    wedge_paths_actor.SetVisibility(False)
    renderer.AddActor(wedge_paths_actor)
    wedge_term_poly, wedge_term_actor, _wedge_term_src = _make_glyph_actor(
        renderer, SEED_COLOR, 0.012
    )

    # 8d. Wedge Step 4: the translucent sheet knitted between adjacent outward
    # paths. One polydata filled by wedge_surface.knit_surface, smoothed by a
    # normals filter (auto-oriented, so the sheet shades consistently from
    # both sides), and drawn translucent in the scene's teal. Translucent
    # geometry is drawn in VTK's translucent pass, after the opaque paths, so
    # the tube skeleton reads THROUGH the sheet.
    wedge_surface_poly = vtkPolyData()
    _surface_normals = vtkPolyDataNormals()
    _surface_normals.SetInputData(wedge_surface_poly)
    _surface_normals.SetAutoOrientNormals(True)
    _surface_normals.SetConsistency(True)
    _surface_normals.SetSplitting(False)
    _surface_mapper = vtkPolyDataMapper()
    _surface_mapper.SetInputConnection(_surface_normals.GetOutputPort())
    _surface_mapper.ScalarVisibilityOff()
    wedge_surface_actor = vtkActor()
    wedge_surface_actor.SetMapper(_surface_mapper)
    wedge_surface_actor.GetProperty().SetColor(*SURFACE_COLOR)
    wedge_surface_actor.GetProperty().SetOpacity(0.4)
    wedge_surface_actor.GetProperty().SetAmbient(0.6)
    wedge_surface_actor.GetProperty().SetDiffuse(0.4)
    wedge_surface_actor.GetProperty().SetBackfaceCulling(False)
    wedge_surface_actor.SetVisibility(False)
    renderer.AddActor(wedge_surface_actor)

    # 9. Saddle Launch Seed Rays (Basin Locator Step 2)
    # Ascent = ridge / unstable manifold (towards maxima), Descent = valley /
    # stable manifold (towards minima). Rendered as short tubes so they read as
    # directional stubs on the surface rather than flat lines.
    #
    # Two sets: verified seeds (the ring converged on the fold order the
    # reduction reports) at full opacity, and unverified seeds (the ring balanced
    # cleanly at a DIFFERENT fold order) at reduced opacity. The unverified set
    # is what makes the chi = 1 - k audit visible in the scene: the ring is often
    # the trustworthy measurement, because the reduction merged a neighbouring
    # feature into the saddle and reported too small an index.
    launch_ascent_poly, launch_ascent_actor = _make_seed_actor(renderer, ASCENT_RGB)
    launch_descent_poly, launch_descent_actor = _make_seed_actor(renderer, DESCENT_RGB)
    launch_unv_ascent_poly, launch_unv_ascent_actor = _make_seed_actor(
        renderer, ASCENT_RGB, opacity=UNVERIFIED_OPACITY
    )
    launch_unv_descent_poly, launch_unv_descent_actor = _make_seed_actor(
        renderer, DESCENT_RGB, opacity=UNVERIFIED_OPACITY
    )

    # 10. Maximum Connection Arcs (Basin Locator Step 3)
    # Great-circle connectors from the SELECTED maximum to every saddle whose
    # ascent branch claims it. Gold, the basin-center hue, so an arc reads as
    # belonging to the selected extremum, and semi-transparent because the arcs
    # span tens of degrees straight through the seed field.
    # Filled by select_basin_center, not by update_topology: which arcs to draw
    # is a function of the selection, and rebuilding the pipeline on every click
    # would be wasteful.
    max_arc_poly, max_arc_actor = _make_seed_actor(
        renderer, MAX_ARC_RGB, opacity=MAX_ARC_OPACITY
    )
    gradient_arc_poly, gradient_arc_actor = _make_seed_actor(
        renderer, GRADIENT_ARC_RGB, opacity=MAX_ARC_OPACITY
    )
    # The ray's straight connector, kept as a DIM reference beside a traced stub.
    # Two shapes land here, and they mean different things: a trace that STALLED
    # or ran out of arc budget (the field refused to carry the path, so the ray's
    # verdict stands), and a trace that never ran at all. Dim and dashed-by-opacity
    # rather than a different hue -- the gold is the ray's, the gradient hue is the
    # field's, and a third colour would make a third claim. Empty on every run with
    # tracing off, so the default picture is byte-identical to before it.
    geodesic_arc_poly, geodesic_arc_actor = _make_seed_actor(
        renderer, MAX_ARC_RGB, opacity=MAX_ARC_OPACITY * 0.30
    )

    # 10b. Basin VERTEX arcs (Basin Locator Step 4)
    # Great-circle connectors from the SELECTED saddle to the extremum each of
    # its launch branches designates as a basin vertex: one arc per branch, to a
    # maximum for each ascent branch and to a minimum for each descent branch.
    # Three actors, not one, because the three verdicts mean different things:
    # a resolved hill vertex, a resolved valley vertex, and an AMBIGUOUS vertex
    # the rule had to break a tie on. Filled by _emit_vertex_arcs, so -- like the
    # Step 3 arcs -- which arcs exist is a function of the selection and a
    # pipeline rebuild must not be needed to draw them.
    vertex_max_poly, vertex_max_actor = _make_seed_actor(
        renderer, VERTEX_MAX_RGB, opacity=VERTEX_ARC_OPACITY
    )
    vertex_min_poly, vertex_min_actor = _make_seed_actor(
        renderer, VERTEX_MIN_RGB, opacity=VERTEX_ARC_OPACITY
    )
    vertex_ambig_poly, vertex_ambig_actor = _make_seed_actor(
        renderer, VERTEX_AMBIG_RGB, opacity=VERTEX_AMBIG_OPACITY
    )

    # 10c. Basin CONNECTION LOOPS (Basin Locator Step 3)
    # The closed ring of connections around one extremum, chained from the
    # vertex-target table by connection_loops. Two actors, one per enclosed
    # polarity, and each draws every ring its toggle asks for: "all" draws the
    # whole tiling, "selected" draws the one ring around the CP on screen. Filled
    # by _emit_connection_loops, which is overlay-only -- the table a rebuild
    # already computed is the only input, so drawing a ring must not rebuild.
    loop_max_poly, loop_max_actor = _make_seed_actor(
        renderer, LOOP_MAX_RGB, opacity=LOOP_OPACITY
    )
    loop_min_poly, loop_min_actor = _make_seed_actor(
        renderer, LOOP_MIN_RGB, opacity=LOOP_OPACITY
    )

    # 10c-2. The CONNECTIONS themselves, and the rings that had to be COMPLETED.
    # "Show all maximum connections" is a question about the target table -- every
    # saddle's uphill connection should be on screen -- and the ring chaining is a
    # claim about the tiling, which can leave a connection out. So the show-all
    # switch draws the whole set of connections on its own dim pair of actors,
    # under the rings, and the rings keep their bright pair. A connection that is
    # in no ring is therefore visible instead of silently dropped.
    #
    # The completed rings get a third pair: a ring closed by a chord the field did
    # not supply must not be drawn in the same hue as one the chaining produced.
    conn_all_max_poly, conn_all_max_actor = _make_seed_actor(
        renderer, LOOP_MAX_RGB, opacity=CONN_ALL_OPACITY
    )
    conn_all_min_poly, conn_all_min_actor = _make_seed_actor(
        renderer, LOOP_MIN_RGB, opacity=CONN_ALL_OPACITY
    )
    loop_done_max_poly, loop_done_max_actor = _make_seed_actor(
        renderer, LOOP_DONE_MAX_RGB, opacity=LOOP_OPACITY
    )
    loop_done_min_poly, loop_done_min_actor = _make_seed_actor(
        renderer, LOOP_DONE_MIN_RGB, opacity=LOOP_OPACITY
    )

    # 10d. REFINED CONNECTIONS (Basin Locator Step 4, refinement level 1)
    # The same connections the Step 3 rings are made of, redrawn after the field
    # has been asked where its path goes: a great arc where the launch seed
    # already aims at its target, a traced path where it does not. Two actors, one
    # per boundary group, filled by _emit_refined_connections. Overlay-only -- the
    # table is computed in the rebuild and cached, so drawing it must not rebuild.
    refine_max_poly, refine_max_actor = _make_seed_actor(
        renderer, REFINE_MAX_RGB, opacity=REFINE_OPACITY
    )
    refine_min_poly, refine_min_actor = _make_seed_actor(
        renderer, REFINE_MIN_RGB, opacity=REFINE_OPACITY
    )
    # One gold actor for both groups: "the connector stands in here" is the same
    # finding whichever boundary it belongs to, and the switch that reveals it is
    # one switch.
    refine_connector_poly, refine_connector_actor = _make_seed_actor(
        renderer, REFINE_CONNECTOR_RGB, opacity=REFINE_CONNECTOR_OPACITY
    )

    # 10e. IMPORTED BOUNDARY OVERLAY
    # A boundary computed on ANOTHER field and loaded from a file, drawn on the
    # sphere being displayed. Three actors: one per enclosed polarity (so a
    # maximum's rings and a minimum's rings can be told apart and switched
    # independently, exactly like the live loops) and one for the overlay's
    # critical points. Filled by _emit_boundary_overlay, which is pure overlay --
    # the geometry comes from the file, not from the pipeline, which is why the
    # layer survives every field change.
    overlay_max_poly, overlay_max_actor = _make_seed_actor(
        renderer, OVERLAY_MAX_RGB, opacity=OVERLAY_OPACITY
    )
    overlay_min_poly, overlay_min_actor = _make_seed_actor(
        renderer, OVERLAY_MIN_RGB, opacity=OVERLAY_OPACITY
    )
    overlay_cp_poly, overlay_cp_actor, overlay_cp_src = _make_glyph_actor(
        renderer, OVERLAY_CP_RGB, radius=OVERLAY_CP_RADIUS
    )

    # The ridge probe overlay: black circles at the sharp continuous bends of a
    # traced connector, white circles at the ridge the field puts beside it. Filled
    # by _emit_max_arcs, so it is scoped to the SELECTION like the arcs and costs
    # nothing on a field with no gradient connectors (Pd_20K: 928 branches, 0
    # gradient). The traced path is NOT moved by this -- see ridge_refiner.
    ridge_knot_poly, ridge_knot_actor, _ridge_knot_src = _make_glyph_actor(
        renderer, RIDGE_KNOT_RGB, radius=0.012
    )
    ridge_probe_poly, ridge_probe_actor, _ridge_probe_src = _make_glyph_actor(
        renderer, RIDGE_PROBE_RGB, radius=0.005
    )
    # The measured displacement is ~0.0063 A on ethene3 (0.39 pitch at R=0.413 A):
    # SMALLER THAN A GLYPH. A dot at the ridge point therefore renders on top of the
    # path and reads as "not displaced", which is exactly what the operator reported.
    # The tick is the cure -- a thin line from the sample to its ridge point, so the
    # shift is visible as a segment with a length, a direction and a side. Its tube
    # radius is a quarter of the shift, so the shift is what is drawn.
    ridge_tick_poly, ridge_tick_actor = _make_seed_actor(
        renderer, RIDGE_PROBE_RGB, radius=0.0015
    )
    # Refused samples: a dim grey mark on the path, so the sampling is visible along
    # the whole leg and the accepted ones stand out of it.
    ridge_refuse_poly, ridge_refuse_actor, _ridge_refuse_src = _make_glyph_actor(
        renderer, RIDGE_REFUSE_RGB, radius=0.004
    )

    # Frame on the atom, not on the scene. A bare ResetCamera() targets the
    # bounds of every visible prop, which puts the focal point -- and so the
    # trackball's pivot -- wherever the overlays average to.
    frame_camera_on_atom(renderer, session.center, session.sphere_radius)

    # Trame Server Setup
    server = get_server("sphere_viewer_step2")
    if server is None:
        # get_server is typed to return None when the named server does not exist.
        # Everything below binds controls, state and callbacks to it, so there is no
        # degraded mode worth running in -- fail with the cause, not an AttributeError
        # three lines in.
        raise RuntimeError(
            'Trame server "sphere_viewer_step2" could not be created; '
            "the viewer needs a running trame server."
        )
    state, ctrl = server.state, server.controller
    if state is None:
        # ``ServerProxy.state`` is typed to yield None, and this closure reads it in
        # every callback. Narrowing once here is what makes those reads type-check as
        # the control values they are; without it every ``state.x`` downstream is
        # ``Any | None`` and the whole viewer is untypeable. There is no viewer to run
        # with no state, so this fails with the cause.
        raise RuntimeError(
            'Trame server "sphere_viewer_step2" exposes no state; the viewer needs '
            "a running trame server."
        )

    def request_view_update() -> None:
        if hasattr(ctrl, "view_update") and callable(ctrl.view_update):
            try:
                ctrl.view_update()
            except (RuntimeError, Exception):
                pass

    def frame_on_atom() -> None:
        """Frame the camera on the current atom and orbit about its nucleus.

        Replaces the bare, argument-free ``ResetCamera`` the viewer used to
        call. The view streams server-rendered images: the browser forwards
        mouse events here and the server's ``vtkInteractorStyleTrackballCamera``
        does the rotation, about the camera's focal point. A bare reset frames
        on the bounds of every visible prop, so one overlay far from the atom
        moves that focal point -- and with it the pivot the atom swings around.
        Framing on the atom's own bounds keeps the pivot on the nucleus.

        ``vtkInteractorStyle`` also carries a centre of rotation, but the
        trackball style ignores it (only ``ResetCameraEvent`` refreshes it and
        only the joystick/keyboard styles read it), so it is not touched.
        """
        frame_camera_on_atom(renderer, session.center, session.sphere_radius)
        render_window.Render()

    @ctrl.add("reset_camera")
    def reset_camera() -> None:
        """Re-frame the view on the atom the operator is looking at.

        Bound to the "Reset Camera" button. The client-side
        ``view.reset_camera`` is not used: in remote-rendering mode the
        browser's renderer holds no props, so a client reset has nothing to
        frame on.
        """
        frame_on_atom()
        request_view_update()

    # Initial state. The Vuetify theme is not set here: ``trame__theme`` is read
    # by nothing in trame, so the palette is supplied to ``createVuetify()``
    # through ``vuetify_config=`` on the layout below.
    default_field = _pick_default_field(field_items)
    # The workflow mode, the very top of the drawer: "Assign Topology" shows
    # the topology tools, "Discover Basins" shows the basin tools, and
    # "View Wedges" collapses both and shows the wedge panel.
    # Bound to a Vuetify tab bar exactly as trame_viewer.py binds its Viewer /
    # SCA Tools / GBA Tools selector, and the collapse is a v_if on this one key
    # (see locator_workflow.basin_panel_v_if) so no parameter value is lost.
    state.locator_mode = LOCATOR_DEFAULT_MODE
    # The Discover Basins "Additional Tools" card is collapsed by default; the
    # operator toggles it open.  Session-scoped UI state, not a params control.
    state.additional_tools_open = []
    # The wedge the operator has picked, as a JSON-safe dict for the panel's
    # readouts. The dataclass lives in locator_workflow; trame state carries the
    # dict, because a dataclass is not JSON-safe and the template reads fields
    # through mustache.
    state.wedge_selection = WedgeSelection().to_dict()
    state.wedge_status = wedge_status_message(WedgeSelection())
    # Wedge Step 2: the seed skeleton. Seeds sit one mesh spacing INSIDE the
    # pinned basin's boundary, spaced by ANGLE (degrees) along it, so the
    # picket fence is uniform no matter how the boundary's chaining segments
    # it. The switch is opt-in: entering wedge mode shows the handoff image,
    # not seeds. The status line reports the seed count and any seed the
    # inside-test flagged (a concave boundary can swallow a seed).
    state.wedge_seed_spacing_deg = 10.0
    state.show_wedge_seeds = False
    state.wedge_seed_status = ""
    # Wedge Step 3: the gradient-path bundle of the pinned basin. The paths
    # run DOWNHILL (-grad rho) from each seed, outward from the sphere: the
    # user's reading of the wedge is the petal surface the outward bundle
    # sweeps, while the uphill paths are the radial spokes to the nucleus.
    # The switch is opt-in and the trace is lazy -- Zone 0 of the .plt is
    # ~15M nodes, so the field loads once per (file, array) and is cached.
    state.show_wedge_paths = False
    state.wedge_path_direction = "outward"
    state.wedge_path_status = ""
    # Step 4: the translucent sheet knitted between adjacent OUTWARD paths.
    # The surface is always the outward bundle -- inward paths converge on
    # the nucleus, and a sheet pinched to a point is slivers, not a wedge.
    state.show_wedge_surface = False
    state.wedge_surface_opacity = 0.4
    state.wedge_surface_trim_a = 0.0  # 0.0 = auto: the shortest path's length
    state.wedge_surface_rows = 24
    state.wedge_surface_status = ""
    # Molecule inset: the upper-left ball-and-stick reference view of the
    # WHOLE molecule (mode "full") or the analysed subset (mode "analyzed").
    # It rotates in lockstep with the main view and singles out the atom
    # being analysed, so the operator sees how a wedge is oriented in the
    # molecule. Session-scoped workflow state, like the wedge keys: NOT in
    # the params snapshot.
    state.show_molecule_inset = True
    state.molecule_inset_mode = "full"
    # The handoff image: the boundary switches as the basin locator left them,
    # captured on entering "View Wedges". The wedge viewer treats that image as
    # its input and never writes back into it -- isolation rewrites the
    # switches, and "Show all" (and leaving wedge mode) restores this snapshot.
    # It is a closure variable, not trame state: the front end has no business
    # editing the handoff, and a state key invites exactly that.
    wedge_handoff: dict[str, bool] | None = None
    state.plt_file = os.path.basename(session.plt_path)
    # The absolute path, for the overlay card's cross-system notice: an overlay
    # records its source as an absolute path, so comparing against a bare
    # filename would flag every overlay as foreign.
    state.plt_file_full = os.path.abspath(session.plt_path)
    state.atom_info = session.atom_info
    state.geom_info = _geom_info_for_state(session)
    state.field_items = session.field_items
    state.selected_field = default_field
    # The atom selector is the first control in the panel: the operator picks
    # which atom to work with, from the ones the file carries data for.
    state.atom_items = session.atom_items
    state.selected_atom = session.atom_number
    state.analyzed_atom_count = len(session.analyzed_atoms)
    # Seed every interactive control from the single canonical defaults table so
    # the initial state and the "Reset to Defaults" action cannot drift apart.
    state.update(DEFAULT_UI_STATE)
    state.reduction_stats = {
        "n_catastrophes_reduced": 0,
        "n_clusters_reduced": 0,
        "n_clusters_annihilated": 0,
        "n_clusters_irreducible": 0,
        "n_clusters_bridged": 0,
        "n_neutral_pairs": 0,
        "n_local_combines": 0,
        "local_combines": [],
        "n_local_moves": 0,
        "n_effective_cps": 0,
        "n_raw_cps_hidden": 0,
        "n_nudged": 0,
        "max_nudge_deg": 0.0,
        "mean_nudge_deg": 0.0,
        "n_ports_perfected": 0,
    }

    # Computed lists & selection
    state.morse_counts = {
        "minima": 0,
        "maxima": 0,
        "saddles": 0,
        "euler": 2,
        "valid": True,
    }
    # Counts of the critical points actually rendered (after reduction)
    state.display_counts = {
        "minima": 0,
        "maxima": 0,
        "saddles": 0,
        "euler": 2,
        "valid": True,
    }
    state.all_cps_list = []
    state.clusters_list = []
    state.catastrophes_list = []
    state.basin_centers_list = []
    state.launch_stats = summarize_outcomes([])
    state.connection_stats = summarize_connections([])
    state.max_connections_list = []
    # basin v10: the descent table (the basin adjacency) and its summary, the
    # export's min_connections_list / descent_connection_stats metrics. Rows are
    # JSON-safe dicts written on every rebuild, mirroring max_connections_list.
    state.min_connections_list = []
    state.descent_connection_stats = {}
    state.max_arcs_list = []
    # Basin Step 4: the vertex-target table and its summary. The summary is built
    # from the empty table so the KEY SET EXISTS BEFORE ANY MEASUREMENT -- the
    # trace_connector_stats lesson: a trame template that reads an attribute the
    # state never defined evaluates to ``undefined``, throws in the browser, and
    # takes the card's whole body down with it.
    state.basin_vertex_stats = summarize_vertex_targets([])
    state.basin_vertex_list = []
    # The SELECTED saddle's vertices, the drawer-table analogue of max_arcs_list.
    state.basin_vertex_arcs_list = []
    # The ridge probe's summary for the drawer AND for the saved snapshot. It is
    # display-only in the sense that nothing downstream reads it, so it is absent
    # from DEFAULT_UI_STATE and the @state.change decorator like max_arcs_list --
    # but it is a MEASUREMENT, and it travels with the other derived metrics.
    # Built by the schema helper so the key set never depends on whether a probe
    # has run yet: the hand-written copy of this dict used to omit n_refused, so a
    # snapshot saved before the first probe carried five keys and one saved after
    # carried six.
    state.ridge_probe_stats = make_ridge_probe_stats([], on=False)
    # The arc gradification's summary, same discipline as the probe's: the keys exist
    # before anything has been measured, so a saved snapshot's metric set never
    # depends on whether the switch was ever flipped, and "not measured" is
    # distinguishable from a measured zero.
    state.arc_gradify_stats = make_arc_gradify_stats(on=False)
    # The traced-connector summary, same discipline for a sharper reason. A trame
    # template that reads an attribute the state never defined evaluates to
    # ``undefined`` in the browser, throws ``undefined is not an object`` from the
    # card's readout, and takes the card's whole body with it -- title only, no
    # switches. So the key is defined before anything has been measured, and
    # "not traced yet" is a measured zero rather than an absent attribute.
    state.trace_connector_stats = make_trace_connector_stats(on=False)
    state.selected_cp = None
    state.selected_cluster = None
    state.selected_catastrophe = None
    # The Step 2 table row to light up. Set by select_cluster (a row click) AND
    # by select_cp (a glyph click resolves to the owning unit), so clicking a
    # maximum highlights its micro-cluster. Kept separate from selected_cluster
    # because a CP click shows the cluster row without opening the cluster
    # inspector card.
    state.highlighted_cluster_id = None
    state.selected_basin_center = None
    # The saddle whose ascent branches are on screen. Selecting a maximum draws the
    # branches that ARRIVE at it; selecting a saddle draws the branches that LEAVE
    # it, which is the only view that shows a gradient climb ending on a point that
    # is not a maximum. Mutually exclusive with selected_basin_center.
    state.selected_saddle_id = None
    # Minimum basin boundaries: lazily computed cycles enclosing minima
    state.show_basin_for_selected_minimum = False
    state.show_all_minimum_basins = False
    # Maximum basin boundaries (basin v11): the same rule read from the other
    # end, so the same four pieces of state exist on this side. Defaults are
    # False on BOTH sides -- a maximum's ring is drawn only when asked.
    state.show_basin_for_selected_maximum = False
    state.show_all_maximum_basins = False
    # Basin Locator Step 4: the vertex arcs. A fifth pure overlay -- the table is
    # computed on every rebuild and this switch only shows or hides it, so it
    # belongs to BASIN_ONLY_TOGGLES and must be declared here like the others.
    state.show_basin_vertices = False
    # Basin Locator Step 3 (was Step 4): the CONNECTION loops. Four pure overlays
    # on the vertex-target table -- the rings are chained from rows the last
    # rebuild already computed -- so all four belong to BASIN_ONLY_TOGGLES and
    # must be declared here like the vertex switch. "All" draws every ring of the
    # tiling; "selected" draws the one ring around the CP on screen.
    state.show_all_max_connection_loops = False
    state.show_all_min_connection_loops = False
    state.show_connection_loops_for_selected_maximum = False
    state.show_connection_loops_for_selected_minimum = False
    # The loop findings, JSON-safe, for the card's counts and the export. None
    # means "never computed"; a dict with crossings means the matrix is not planar
    # and no ring was searched for.
    state.connection_loop_stats = {"descent": None, "ascent": None}
    # The Step 3 PRELIMINARY loop verdict, per kind: rings closed against the
    # extremum count, and the open walks with the reason each failed. This is
    # what the Step 3 card reads now -- the old chaining's stats stay in the
    # export for the CLI, but the display is the bridging assembly.
    state.preliminary_loop_stats = {"descent": None, "ascent": None}
    # Basin Locator Step 4, REFINEMENT LEVEL 1: replace a connection's great arc
    # with the field's own path. Two groups, because the operator refines a
    # maximum's boundary and a minimum's boundary separately -- they are the
    # descent and the ascent tables, and on a real dataset one is often entirely
    # straight while the other is entirely curved. "Selected" narrows the DRAWING
    # to the boundary of the CP on screen; the refinement itself always covers the
    # whole group, so the switch is a view, not a computation.
    state.refine_max_boundary = False
    state.refine_min_boundary = False
    # REFINEMENT LEVEL 2: smooth the level-1 boundary. Gated on level 1 -- level 2
    # has nothing to smooth until level 1 has produced a polyline -- and "show
    # refine" draws the HIGHEST enabled level, so the level-2 curve replaces the
    # level-1 line rather than being drawn beside it.
    state.refine_max_boundary_l2 = False
    state.refine_min_boundary_l2 = False
    state.show_refined_for_selected_maximum = False
    state.show_refined_for_selected_minimum = False
    state.show_refined_geodesic_fallbacks = False
    # The refinement's verdict, JSON-safe, per group. None means "never computed";
    # a dict is the counts, the worst gap and the curvature ratio, plus the
    # warnings the card shows.
    state.connection_refine_stats = {"descent": None, "ascent": None}
    # The level-2 verdict, same shape and same rules: node counts, turning removed,
    # and the worst deviation of the smoothed curve from the level-1 path it
    # replaces.
    state.connection_smooth_stats = {"descent": None, "ascent": None}
    state.selected_minimum_id = None
    # The selected maximum, named so the selection-driven basin toggles can find
    # the basin of the CP on screen. The center itself is state.selected_basin_center.
    state.selected_maximum_id = None
    # basin v11 render truth (the four lists + the summary the drawer and the
    # classifier share). The MIN keys are the side that has existed since v10;
    # the MAX keys are this unit's addition, and the pair is what occlusion
    # orders. basin_groups is deliberately absent: vtkActors are not JSON-safe.
    state.active_min_basins = []
    state.min_basin_arcs = []
    state.active_max_basins = []
    state.max_basin_arcs = []
    state.basin_group_stats = {"minimum": {}, "maximum": {}}
    # Per-polarity sentence naming the "for selected" switches that are on with
    # no centre selected. Those switches draw one centre and draw nothing when
    # none is picked, which is correct behaviour and no visible feedback; the
    # string is what tells the operator to select one. Empty means nothing is
    # waiting.
    state.basin_selection_pending = {"minimum": "", "maximum": ""}
    # Basin Integration card state: the toggle, the last-computed result rows,
    # and the basin it describes. `basin_integration_rows` is a list of
    # {field, integral, mean} dicts for display in the table.  `basin_integration_id`
    # and `_polarity` tell the card what it computed.  None / empty means the stage
    # has not run yet (or refine_max_boundary is off).
    state.integrate_basins_enabled = False
    state.basin_integration_id = ""
    state.basin_integration_polarity = ""
    state.basin_integration_area_sr = None
    state.basin_integration_area_a2 = None
    state.basin_integration_status = ""
    state.basin_integration_rows = []
    # Metric: per-basin integration result dicts, written into derived_metrics
    # on save so the values are diff-able against diagnose_params.  Keyed by
    # basin_id.  Empty dict = never integrated in this session.
    state.basin_integration_results = {}
    # Metric: full-sphere field totals (the "Atomic Basin" row of the CSV
    # export), computed when the export runs.  Empty = export not run yet.
    state.sphere_total_integrals = {}
    # Path of the most recent basin-integration CSV export (empty = none yet
    # this session), and the message of the last export failure, for the card.
    state.basin_integration_export_path = ""
    state.basin_integration_export_error = ""
    # JSON-safe exports of the basin topology, written when the cache computes
    # and cleared when the arc table rebuilds. SAVE PARAMETERS copies these
    # into derived_metrics (PARAM_METRIC_KEYS); None means "never computed", so
    # a saved file distinguishes "no basins" from "basins not derived".
    _connection_graph = None
    state.minimum_basins = None
    state.maximum_basins = None
    # Basin-boundary validity report (topology_validator): opt-in via
    # ``validate_basin_topology_enabled`` (default off so parameter changes do
    # not pay for validation unless requested).  Merged per-polarity verdicts
    # plus a global ``valid`` flag, refreshed when enabled and either side's
    # basins are (re)computed. ``topology_validation_text`` is the drawer chip.
    state.validate_basin_topology_enabled = False
    state.topology_validation = None
    state.topology_validation_text = "not assessed yet"
    # Absolute path of the most recent "Save Parameters" JSON, for the
    # drawer confirmation chip. Export-only: deliberately absent from
    # DEFAULT_UI_STATE and the @state.change decorator (it triggers no
    # recompute and must survive "Reset to Defaults").
    state.params_last_saved_path = ""
    # Name of the most recently loaded snapshot, and the error from the last
    # load attempt. Both are display-only and never feed the pipeline.
    state.params_last_loaded_path = ""
    state.params_load_error = ""
    # Boundary Overlay export. `overlay_export_name` is the operator's label,
    # which NAMES the file (`<stem>_<name>.overlay.json` beside the .plt`) and
    # later the import dropdown, so it is a control the operator types, not a
    # display field. The path and the summary are the confirmation chip and the
    # card's provenance line; the error is a failed write. All four are
    # export-only: absent from DEFAULT_UI_STATE and from @state.change, so they
    # trigger no recompute and survive "Reset to Defaults" -- the same contract
    # as params_last_saved_path above.
    state.overlay_export_name = "rho_basins"
    state.overlay_export_polarity = "maximum"
    state.overlay_last_exported_path = ""
    state.overlay_export_summary = ""
    state.overlay_export_error = ""
    # Boundary Overlay IMPORT. `overlay_library` is the dropdown's content: the
    # overlays that sit beside the open .plt, as {title, value} rows keyed by
    # absolute path. It is a snapshot of a directory listing, so it is refreshed
    # on demand (the button) and after an export -- a watcher on the field would
    # rescan the disk on every slider move. `active_overlay` is the imported
    # overlay flattened to JSON-safe dicts, which is what the drawer's
    # provenance line and the renderer both read; None means "nothing loaded".
    # The path and summary are the confirmation chip, the error a failed read.
    # None of these feed the Morse pipeline, so none are in DEFAULT_UI_STATE.
    state.overlay_library = []
    state.overlay_import_path = None
    state.active_overlay = None
    state.overlay_last_imported_path = ""
    state.overlay_import_summary = ""
    state.overlay_import_error = ""
    # The "Import Overlay" dialog, mirroring load_dialog_open /
    # load_dialog_file: the file is picked in the browser and uploaded, so an
    # overlay from anywhere can be loaded without the server knowing its path.
    state.overlay_dialog_open = False
    state.overlay_dialog_file = None
    # The three overlay switches. These three ARE pipeline controls in the sense
    # that the params snapshot records them -- a snapshot is a record of what was
    # on screen, and an imported layer on screen is part of that record. The
    # geometry itself is not: it lives in the .overlay.json.
    state.show_overlay_max = False
    state.show_overlay_min = False
    state.show_overlay_cps = False

    # Local overrides: the operator's manual layer beside the automatic
    # topology.  ``local_overrides`` is the persisted section (schema v20);
    # ``override_selection`` is the transient set of unit ids designated for
    # the next local combine, and ``move_target_id`` is the CP id awaiting a
    # click-to-place move.  None of these are DEFAULT_UI_STATE controls: they
    # are written by @ctrl actions, not sliders, so they are deliberately
    # absent from the @state.change recompute list.
    state.local_overrides = {"combines": [], "moves": []}
    state.override_selection = []
    state.move_target_id = ""
    state.override_message = ""

    # Cached in memory for 3D picking ray-cast
    runtime_cps: list[CriticalPoint] = []
    runtime_clusters: list[MicroCluster] = []
    runtime_catastrophes: list[EffectiveCatastrophe] = []
    runtime_effective_cps: list[dict[str, Any]] = []
    runtime_hidden_vertex_ids: set[int] = set()
    runtime_annulled_cluster_ids: set[str] = set()
    runtime_irreducible_cluster_ids: set[str] = set()
    # Step 3: the full connection table, kept as objects (not the flattened UI
    # dicts) because select_basin_center needs the arc polylines.
    runtime_max_connections: list[MaxConnection] = []
    # The connection table BEFORE the ridge post-pass. The probe measures the ridge
    # beside the ASCENT, so it must never be handed a line the smoother already
    # moved -- and since the smoother resamples, a smoothed record does not even
    # carry the vertices the probe was sized for.
    runtime_traced_connections: list[MaxConnection] = []
    # Every saddle_id the launch stage seeded. Selecting a saddle glyph resolves
    # to its seed through this set, which is the join the connection table uses.
    runtime_seed_ids: set[str] = set()
    # The seed OBJECTS themselves, verified and unverified together, kept beside
    # the id set. Nothing in the viewer needs them after the launch pass -- the
    # arcs, the connections and the vertices all take the seed list as a local
    # argument -- but a saddle's position, fold order and value exist nowhere
    # else, so "export the critical points on screen" has no source without
    # them. Rebuilt with every launch pass, which is where it is assigned.
    runtime_seeds: list[SaddleLaunchSeed] = []
    # The imported boundary overlay, as the parsed object. `state.active_overlay`
    # is its JSON-safe twin for the drawer; the renderer needs the dataclasses
    # (typed rings, per-ring refinement level), and a dataclass cannot live in
    # trame state. It survives every field change by design -- that is the whole
    # point of the feature -- and is replaced only by another import or a clear.
    runtime_overlay: BoundaryOverlay | None = None
    # Basin Step 4: the vertex-target table, kept as objects (not the flattened UI
    # dicts) because _emit_vertex_arcs needs the arc polylines.
    runtime_vertex_targets: list[VertexTarget] = []
    # The Step 3 connection-loop findings, computed LAZILY and cached. The ring
    # chaining itself is microseconds, but the crossing check that gates it is
    # O(arcs^2) -- ~2 s on the Pd snapshot's 88 branches -- and a ring is an
    # overlay the operator asks for, not a fact the pipeline needs. So the pair of
    # reports is built the first time a loop toggle is on and reused until the
    # vertex table changes, which `runtime_vertex_targets` being rebuilt is the
    # signal of, and the cache is cleared at that site.
    runtime_connection_loops: dict[str, ConnectionReport] = {}
    # The Step 3 PRELIMINARY loops, assembled from the vertex table by the
    # bridging rule (see preliminary_loops). Cached beside the old chaining for
    # the same reason: the assembly is an overlay, and the table it reads is
    # rebuilt only on a topology change.
    runtime_preliminary_loops: dict[str, LoopAssembly] = {}
    # The Step 4 refinement, computed LAZILY and cached per kind. Tracing is the
    # expensive step (a gradient sample every pitch, on both legs), and a refined
    # boundary is an overlay the operator asks for, so the cost is paid the first
    # time a refine toggle is on and reused until the vertex table changes -- the
    # same lazy pattern as the loops, and cleared at the same site.
    runtime_connection_refined: dict[str, list[RefinedConnection]] = {}
    # Wedge Step 3 caches. The Zone 0 field is keyed by (plt path, array) and
    # survives a vertex-table rebuild -- it depends on the FILE, not the
    # topology, and reading 15M nodes costs ~8 s, so it is the one cache that
    # must NOT be cleared with the others. The PathSet is keyed by everything
    # the trace depends on (pin, spacing, direction, field); a slider drag
    # that lands on a key already traced is free.
    runtime_zone0_field: dict[tuple[str, str], GriddedField] = {}
    runtime_zone0_names: dict[str, tuple[str, ...]] = {}
    runtime_wedge_paths: dict[tuple[str, str], PathSet] = {}
    # Refinement LEVEL 2, cached per kind beside level 1's cache and cleared at the
    # same site. Smoothing is pure geometry -- no field sampling -- so it is cheap
    # (a windowed average and a SQUAD per connection), but it is keyed by the same
    # vertex table and must be dropped with it.
    runtime_connection_smoothed: dict[str, list[SmoothedConnection]] = {}
    # What the refinement needs that the loops do not: the CP positions, the Step 2
    # launch ports, and the excision radii. They are locals of the topology pass,
    # so the lazy compute cannot close over them; the rebuild writes the bundle
    # beside the vertex table it belongs to, and the cache is cleared with it.
    # ``radii`` is keyed by CP id and holds the ANGULAR radius in radians, which is
    # what the arrival test needs -- the excision boundary is the region the
    # reduction declared to be that CP, and a leg is connected when it enters it.
    runtime_refine_inputs: dict[str, Any] = {}

    # Workflow staging: Stage 1 (Assign Topology: Steps 1-8) vs Stage 2
    # (Discover Basins: Steps 9-10b + basin overlays). While in Assign Topology
    # on a fresh (atom, field) pair, Stage 2 is deferred until the user enters
    # Discover Basins (or View Wedges). Once visited for the current pair,
    # returning to Assign Topology keeps Stage 2 live so overlays such as vertex
    # targets stay interactive during topology adjustments.
    runtime_stage1_context: dict[str, Any] = {}
    basins_dirty: bool = True
    has_visited_find_basins: bool = False
    active_field_name: str = str(state.selected_field or "")

    # Re-entrancy latch for bulk state writes (see reset_defaults). Trame fires a
    # @state.change callback per changed key, so a 19-key batched reset would
    # otherwise rebuild the whole pipeline 19 times.
    suppress_param_change = False

    # ------------------------------------------------------------------
    # Per-atom / per-field settings memory.
    # One entry per (atom_number, selected_field) pair, auto-saved to
    # ``<stem>_viewer_memory.json`` beside the .plt. The pair currently on
    # screen gains an entry the moment it is viewed; switching atom or field
    # captures the outgoing pair, then restores the incoming pair's stored
    # entry -- or, for a first-time pair, inherits a copy of the previously
    # viewed pair's settings. Outputs are never faked by a copy: they are
    # what the incoming pair's pipeline recomputes.
    # ------------------------------------------------------------------
    viewer_memory = ViewerMemory(session.plt_path)
    memory_key: tuple[int, str] = (session.atom_number, str(state.selected_field))
    memory_previous: dict[str, Any] | None = None

    def capture_memory_entry() -> None:
        """Snapshot the live state into the memory entry for the viewed pair."""
        nonlocal memory_previous
        try:
            entry = save_params_to_dict(
                state,
                plt_path=session.plt_path,
                atom_info={
                    **session.atom_info,
                    "field_items": session.field_items,
                },
                atom_num=session.atom_number,
                camera=capture_current_camera(),
                camera_center=session.center,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            print(f"[sphere_viewer] Settings-memory capture skipped: {exc}")
            return
        # Write under ``memory_key`` -- the pair that is ON SCREEN -- not the
        # live state's field: trame fires @state.change AFTER the state has
        # flipped to the new field, so reading state.selected_field here would
        # overwrite the incoming pair with the outgoing pair's settings.
        # The live state's selected_field has ALREADY flipped to the incoming
        # field; the entry belongs to the pair being left, so pin it there.
        # Without this, restoring the entry would switch to the wrong field.
        entry["settings"]["params"]["strings"]["selected_field"] = memory_key[1]
        viewer_memory.put(
            *memory_key, entry, atom_name=str(session.atom_info.get("atom_name", ""))
        )
        memory_previous = entry

    def flush_viewer_memory() -> None:
        """Persist the settings memory, printing (never raising) write failures."""
        try:
            viewer_memory.save()
        except OSError as exc:
            print(f"[sphere_viewer] Settings-memory save failed: {exc}")

    def refresh_memory_settings() -> None:
        """Keep the current entry's control values in sync after a change.

        A cheap dict copy of the control keys -- the full metrics/camera
        serialization happens on switch and on explicit save, not per click.
        """
        entry = viewer_memory.get(*memory_key)
        if entry is None:
            capture_memory_entry()
            return
        params = entry["settings"]["params"]
        for key in PARAM_BOOL_KEYS:
            params["bools"][key] = getattr(state, key)
        for key in PARAM_FLOAT_KEYS:
            params["floats"][key] = getattr(state, key)
        for key in PARAM_STRING_KEYS:
            params["strings"][key] = getattr(state, key)

    def restore_memory_entry() -> bool:
        """Restore the stored entry for the viewed pair, or inherit one.

        A first-time pair copies the previously viewed pair's entry: its
        ``input`` and ``output`` sections are reset (the input is rewritten
        from the live session on the next capture, and the output is what
        THIS pair's pipeline recomputes), while the settings -- controls,
        selection ids and camera -- are applied verbatim.

        Returns:
            True when an entry was applied (the pipeline was rebuilt by
            :func:`apply_restore_plan`), False when the live state stands.
        """
        nonlocal memory_key, memory_previous
        memory_key = (session.atom_number, str(state.selected_field))
        stored = viewer_memory.get(*memory_key)
        if stored is None:
            if memory_previous is None:
                return False
            stored = copy.deepcopy(memory_previous)
            stored["input"] = {}
            stored["output"] = {}
            viewer_memory.put(*memory_key, stored)
        try:
            params = load_params_from_dict(stored)
        except (ValueError, KeyError, TypeError) as exc:
            print(f"[sphere_viewer] Settings-memory entry ignored: {exc}")
            return False
        # The entry's recorded field may predate a capture-time flip; the
        # memory key is the authority on which field this entry belongs to.
        params["selected_field"] = memory_key[1]
        plan = resolve_restore_plan(
            params,
            current_plt_path=session.plt_path,
            current_atom_number=session.atom_number,
            source_path=viewer_memory.path,
        )
        apply_restore_plan(plan)
        # The applied entry becomes the inheritance source for the next
        # first-time pair, so a B -> C switch copies B's restored settings.
        memory_previous = stored
        return True

    def update_topology() -> None:
        nonlocal runtime_stage1_context, basins_dirty, has_visited_find_basins
        update_topology_assignment()
        if not is_topology_mode(state.locator_mode) or has_visited_find_basins:
            update_basin_discovery()

    def update_topology_assignment() -> None:
        """Stage 1: Morse detection, micro-clustering, catastrophes, reduction, and basin centers."""
        global _minimum_basins_cache, _maximum_basins_cache, _connection_graph
        nonlocal runtime_cps, runtime_clusters, runtime_catastrophes
        nonlocal runtime_effective_cps, runtime_hidden_vertex_ids
        nonlocal runtime_stage1_context, basins_dirty
        cur_field = _state_str(state.selected_field, "selected_field")
        pd = session.sphere_poly.GetPointData()
        # The field name comes from state and is typed Any|None; an unset selection
        # must not reach GetArray, which takes a str. Coercing to "" keeps the
        # existing contract: a name with no array yields None and the stage returns.
        arr = pd.GetArray(str(cur_field) if cur_field else "")
        if not arr:
            return

        # See build_viewer_session: vtk_to_numpy's signature admits uint8, which is
        # not the float64 the pipeline is built on. np.asarray narrows honestly.
        f_vals_np: npt.NDArray[np.float64] = np.asarray(
            numpy_support.vtk_to_numpy(arr), dtype=np.float64
        )

        # 1. Run Morse Detector (Subroutine 2)
        morse_res = compute_discrete_morse_cps(
            session.pts_np,
            session.triangles_np,
            f_vals_np,
            tie_break_epsilon=1e-15,
        )

        state.morse_counts = {
            "minima": len(morse_res.minima),
            "maxima": len(morse_res.maxima),
            "saddles": len(morse_res.saddles),
            "euler": morse_res.euler_characteristic,
            "valid": morse_res.is_valid_euler,
        }

        # Update Glyph Points
        scale = _state_number(state.cp_glyph_scale, "cp_glyph_scale")
        max_sphere_src.SetRadius(0.045 * scale)
        max_sphere_src.Update()
        min_sphere_src.SetRadius(0.045 * scale)
        min_sphere_src.Update()
        sad_cube_src.SetXLength(0.065 * scale)
        sad_cube_src.SetYLength(0.065 * scale)
        sad_cube_src.SetZLength(0.065 * scale)
        sad_cube_src.Update()

        # NOTE: The CP glyph point sets (maxima_pts / minima_pts / saddles_pts) are
        # populated at the END of this routine, after the effective-CP reduction stage,
        # so that sets collapsed into effective critical points can be hidden while
        # their boundary rings stay on screen.

        # =====================================================================
        # [PIPELINE EXTENSION POINT - Step 3: Adjacent Extrema Fusion]
        # Currently, Simulation of Simplicity (SoS) tie-breaking (tie_break_epsilon=1e-15)
        # in morse_detector.py resolves flat plateau ties deterministically, guaranteeing
        # integer chi = 2 without leaving adjacent same-type extrema (d_G = 1) across the mesh.
        # Downstream, any sub-grid positioning is further optimized in Step 8 (Harmonic Nudge).
        #
        # If raw unperturbed data (tie_break_epsilon = 0.0) or explicit plateau clique
        # collapsing is required in the future, insert the adjacency scan/fusion stage
        # here BEFORE micro-clustering:
        #
        #     # from gba_topology2.src.extrema_fusion import fuse_adjacent_extrema
        #     # fused_minima = fuse_adjacent_extrema(morse_res.minima, pts, triangles, f_vals)
        #     # fused_maxima = fuse_adjacent_extrema(morse_res.maxima, pts, triangles, f_vals)
        #     # all_raw_cps = fused_minima + fused_maxima + morse_res.saddles
        # =====================================================================

        # 2. Run Micro-Cluster (Subroutine 3)
        all_raw_cps = morse_res.minima + morse_res.maxima + morse_res.saddles
        runtime_cps = all_raw_cps
        k_val = _state_number(state.k_pitch, "k_pitch")
        clusters = compute_micro_clusters(
            cps=all_raw_cps,
            delta_theta_mesh_rad=session.delta_theta_rad,
            k_pitch=k_val,
            sphere_radius=session.sphere_radius,
            min_boundary_margin_deg=1.5,
            num_boundary_points=48,
        )
        runtime_clusters = clusters

        # 2b. Bridge collinear corridor fragments into single reduction units.
        # The clustering radius is isotropic, so a ridge/valley corridor whose
        # node spacing varies is routinely cut into fragments that individually
        # carry chi = 0 (annulled to nothing) or chi = +1 (reduced to a spurious
        # extremum). Bridging first lets each corridor be judged on its summed
        # index, so it collapses to one effective saddle at its centre.
        do_aggregate = bool(state.aggregate_strings)
        units, n_bridged = build_reduction_units(
            clusters=clusters,
            delta_theta_mesh_rad=session.delta_theta_rad,
            sphere_radius=session.sphere_radius,
            aggregate_strings=do_aggregate,
            k_bridge=_state_number(state.k_bridge, "k_bridge"),
        )

        # 3. Run Catastrophe Classifier (Phase 2 & Phase 3)
        # Runs on the raw micro-clusters, not the bridged units, so catastrophe
        # detection is identical whether or not aggregation is enabled.
        b_tol = _state_number(state.cat_barrier_tol, "cat_barrier_tol")
        ang_mult = _state_number(state.cat_angular_tol_mult, "cat_angular_tol_mult")
        catastrophes, _ = classify_catastrophes(
            clusters=clusters,
            field_vals=f_vals_np,
            delta_theta_mesh_rad=session.delta_theta_rad,
            sphere_radius=session.sphere_radius,
            barrier_tol=b_tol,
            angular_tol_mult=ang_mult,
        )
        runtime_catastrophes = catastrophes

        # 3b. Neutral-pair annihilation. Bridging owns every MS corridor; this
        # stage only sees the standalone units bridging left behind. A pair of
        # nearby opposite-index units carries chi = 0, so Step 6 annihilates
        # it through effective_reduction_decision. Distance is the only gate.
        field_span = float(np.ptp(f_vals_np)) if len(f_vals_np) > 0 else 1.0
        do_neutral_pairs = bool(state.reduce_neutral_pairs)
        neutral_pairs: list[NeutralPair] = []
        if do_neutral_pairs:
            reduce_cats_for_claim = bool(state.reduce_catastrophes)
            claimed_for_pairs = catastrophe_claimed_cluster_ids(
                catastrophes, reduce_cats_for_claim
            )
            units, neutral_pairs = apply_neutral_pairs(
                units=units,
                delta_theta_mesh_rad=session.delta_theta_rad,
                field_span=field_span,
                k_pair=_state_number(state.k_pair, "k_pair"),
                excluded_origin_ids=claimed_for_pairs,
                sphere_radius=session.sphere_radius,
            )

        # 3c. Local combines: the operator's manual layer beside the automatic
        # topology.  Designated units are fused into a synthetic LC# unit with
        # the summed index; the automatic stages above never see this list, and
        # removing the spec restores the automatic topology exactly.  Local
        # combines collapse regardless of reduce_multi_clusters.
        local_overrides_raw = _state_dict(state.local_overrides, "local_overrides")
        local_combine_specs = local_overrides_raw.get("combines", [])
        local_combine_results: list[LocalCombineResult] = []
        if isinstance(local_combine_specs, list) and local_combine_specs:
            units, local_combine_results = apply_local_combines(
                units=units,
                combines=[s for s in local_combine_specs if isinstance(s, dict)],
                delta_theta_mesh_rad=session.delta_theta_rad,
                sphere_radius=session.sphere_radius,
                field_span=field_span,
                build=local_union_to_unit,
            )
        local_combined_ids = {r.union_id for r in local_combine_results if r.applied}
        # Forget designations whose units no longer exist (the automatic
        # topology moved under them, or a combine consumed them).
        current_unit_ids = {u.unit_id for u in units}
        designation = [
            uid
            for uid in _state_str_list(state.override_selection, "override_selection")
            if uid in current_unit_ids
        ]
        state.override_selection = designation

        # Build VTK geometry for cluster boundary rings
        ring_pts = vtkPoints()
        ring_lines = vtkCellArray()
        pt_counter = 0

        multi_units = [u for u in units if len(u.members) > 1]
        for unit in multi_units:
            ring = unit.boundary_ring
            n_r = len(ring)
            if n_r < 3:
                continue

            for rp in ring:
                # Lift the ring radially in the atom frame to prevent z-fighting
                # with the sphere, then place it in the world frame.
                lifted = radial_offset(rp.position, 1.008)
                g = to_global(lifted, session.center)
                ring_pts.InsertNextPoint(g[0], g[1], g[2])

            ring_lines.InsertNextCell(n_r + 1)
            for k in range(n_r):
                ring_lines.InsertCellPoint(pt_counter + k)
            ring_lines.InsertCellPoint(pt_counter)  # Close the ring
            pt_counter += n_r

        cluster_rings_poly.SetPoints(ring_pts)
        cluster_rings_poly.SetLines(ring_lines)
        cluster_rings_poly.Modified()
        cluster_rings_actor.SetVisibility(bool(state.show_rings and pt_counter > 0))

        # Format reduction units for the sidebar table. With aggregation off a
        # unit is exactly one micro-cluster, so the table is unchanged; with it
        # on, a bridged corridor appears as one MS-prefixed row.
        clusters_ui: list[dict[str, Any]] = []
        for unit in units:
            clusters_ui.append(
                {
                    "id": unit.unit_id,
                    "size": len(unit.members),
                    "composition_summary": unit.composition_summary,
                    "local_euler_index": unit.local_euler_index,
                    "n_maxima": unit.n_maxima,
                    "n_minima": unit.n_minima,
                    "n_saddles": unit.n_saddles,
                    "total_saddle_index": unit.total_saddle_index,
                    "is_multi_cp": len(unit.members) > 1,
                    "morphology": unit.morphology,
                    "aspect_ratio": unit.aspect_ratio,
                    "angular_radius_deg": unit.as_cluster.angular_radius_deg,
                    "angular_diameter_deg": unit.as_cluster.angular_diameter_deg,
                    "spatial_diameter": unit.spatial_diameter,
                    "centroid": list(to_global(unit.centroid, session.center)),
                    "centroid_unit": list(unit.centroid_unit),
                    "is_string": unit.is_string,
                    "origin_ids": list(unit.origin_ids),
                    "members": [
                        {
                            "vertex_id": m.vertex_id,
                            "type": m.cp_type,
                            "value": m.value,
                            "multiplicity": m.multiplicity,
                            "index_contrib": -m.multiplicity
                            if m.cp_type == "saddle"
                            else 1,
                            "position": list(to_global(m.position, session.center)),
                            "id_label": f"{m.cp_type[:3].upper()}_{m.vertex_id}",
                        }
                        for m in unit.members
                    ],
                    "is_annulled": False,
                    "is_irreducible": False,
                }
            )
        # NOTE: state.clusters_list is assigned after the Step 6 reduction stage,
        # once the annulled / irreducible flags are known.

        # Build VTK geometry for catastrophe boundary rings and boundary ports
        c_ring_pts = vtkPoints()
        c_ring_lines = vtkCellArray()
        c_pt_counter = 0

        vports_pts.Reset()
        rports_pts.Reset()

        # 4. Effective Critical Point Reduction & Harmonic Nudge (Step 6 assessment)
        # Four independent switches let each algorithmic stage be judged in isolation:
        #   reduce_catastrophes  -> collapse catastrophe constellations to one E-SAD
        #   reduce_multi_clusters -> collapse multi-CP micro-clusters to E-MAX / E-MIN
        #   nudge_cp_positions   -> symmetry-energy pattern search on effective CPs
        #   perfect_port_angles  -> enforce ideal 360/k azimuthal port spacing
        reduce_cats = bool(state.reduce_catastrophes)
        reduce_clusts = bool(state.reduce_multi_clusters)
        do_nudge = bool(state.nudge_cp_positions)
        do_perfect = bool(state.perfect_port_angles)
        max_nudge_pitch = _state_number(state.nudge_max_pitch, "nudge_max_pitch")

        # Only *fused* (spurious) catastrophes may be collapsed. A split
        # constellation is genuine physical symmetry breaking whose poles are
        # distinct critical points; collapsing it would fabricate a saddle at a
        # centroid that is not a critical point and would hide real extrema
        # carried by its core cluster. See fusable_catastrophes.
        hidden_vertex_ids: set[int] = set()
        effective_cps_ui: list[dict[str, Any]] = []
        # Initial excision radius per effective CP, keyed by id_label. The ring
        # must enclose the whole collapsed set, so it comes from the set's own
        # boundary; Step 9 generates it fresh at the (possibly nudged) centre.
        eff_ring_radius: dict[str, float] = {}
        # The same boundaries as fitted ELLIPSES. A bridged corridor's excision
        # boundary is elongated, and the connection pool needs the transverse
        # radius, not the semi-major, so an occluding corridor is not inflated
        # into a disc of radius a. Catastrophes are isotropic rings.
        eff_disc_geometry: dict[str, DiscGeometry] = {}
        n_cats_reduced = 0
        n_clusts_reduced = 0
        n_clusts_annihilated = 0
        n_clusts_irreducible = 0
        n_ports_perfected = 0
        nudge_degs: list[float] = []

        catastrophes_ui: list[dict[str, Any]] = []
        for cat in catastrophes:
            # Excision boundary profiling for ports
            b_res = profile_boundary_loop(
                ring_points=cat.boundary_ring,
                mesh_pts=session.pts_np,
                f_vals=f_vals_np,
            )

            v_ports = b_res.valley_ports
            r_ports = b_res.ridge_ports
            if do_perfect:
                v_in = perfect_boundary_ports(v_ports, cat.fold_order)
                r_in = perfect_boundary_ports(r_ports, cat.fold_order)
                v_ports = reposition_ports_on_ring(
                    v_in,
                    cat.boundary_ring,
                    session.sphere_radius,
                    f_vals_np,
                    session.pts_np,
                )
                r_ports = reposition_ports_on_ring(
                    r_in,
                    cat.boundary_ring,
                    session.sphere_radius,
                    f_vals_np,
                    session.pts_np,
                )
                n_ports_perfected += len(v_ports) + len(r_ports)

            for v_port in v_ports:
                g = to_global(radial_offset(v_port.position, 1.008), session.center)
                vports_pts.InsertNextPoint(g[0], g[1], g[2])
            for r_port in r_ports:
                g = to_global(radial_offset(r_port.position, 1.008), session.center)
                rports_pts.InsertNextPoint(g[0], g[1], g[2])

            # Tube geometry for purple catastrophe ring
            c_ring = cat.boundary_ring
            n_cr = len(c_ring)
            if n_cr >= 3:
                for c_pt in c_ring:
                    g = to_global(radial_offset(c_pt.position, 1.012), session.center)
                    c_ring_pts.InsertNextPoint(g[0], g[1], g[2])
                c_ring_lines.InsertNextCell(n_cr + 1)
                for k in range(n_cr):
                    c_ring_lines.InsertCellPoint(c_pt_counter + k)
                c_ring_lines.InsertCellPoint(c_pt_counter)
                c_pt_counter += n_cr

            # Collapse the constellation into a single effective saddle, keeping the
            # purple excision ring on screen as the record of the collapsed set.
            # Only *fused* constellations qualify: a split constellation is
            # genuine physical symmetry breaking whose poles are distinct
            # critical points, so collapsing it would fabricate a saddle at a
            # centroid that is not a critical point and would hide the real
            # extrema its core cluster carries.
            fuse_this = reduce_cats and cat.is_fused
            cat_nudge = None
            if fuse_this and do_nudge:
                probe_pitch = max(
                    1.5,
                    cat.angular_span_deg
                    / 2.0
                    / max(math.degrees(session.delta_theta_rad), 1e-9),
                )
                cat_nudge = harmonic_nudge_critical_point(
                    initial_pos=cat.centroid,
                    mesh_pts=session.pts_np,
                    f_vals=f_vals_np,
                    fold_order=cat.fold_order,
                    delta_theta_mesh_rad=session.delta_theta_rad,
                    sphere_radius=session.sphere_radius,
                    max_displacement_pitch=max_nudge_pitch,
                    probe_radius_pitch=probe_pitch,
                )
            if fuse_this:
                if cat_nudge is not None:
                    eff_pos = cat_nudge.optimized_position
                    nudge_degs.append(cat_nudge.displacement_ang_deg)
                else:
                    eff_pos = cat.centroid
                eff_val = (
                    max(m.value for m in cat.all_members) if cat.all_members else 0.0
                )
                cat_entity_id = f"E-SAD_{cat.entity_id}"
                effective_cps_ui.append(
                    effective_cp_to_ui(
                        entity_id=cat_entity_id,
                        eff_type="E-SAD",
                        position=eff_pos,
                        value=eff_val,
                        index=cat.net_euler_index,
                        members=cat.all_members,
                        origin_id=cat.entity_id,
                        origin_label="Catastrophe",
                        fold_order=cat.fold_order,
                        nudge=cat_nudge if do_nudge else None,
                        center=session.center,
                    )
                )
                eff_ring_radius[cat_entity_id] = cat.angular_radius_rad
                eff_disc_geometry[cat_entity_id] = DiscGeometry(
                    angular_radius_rad=float(cat.angular_radius_rad),
                    semi_major_rad=float(cat.angular_radius_rad),
                    semi_minor_rad=float(cat.angular_radius_rad),
                )
                for m in cat.all_members:
                    hidden_vertex_ids.add(m.vertex_id)
                n_cats_reduced += 1

            catastrophes_ui.append(
                {
                    "id": cat.entity_id,
                    "type": cat.catastrophe_type,
                    "classification": cat.classification,
                    "is_fused": cat.is_fused,
                    "fold_order": cat.fold_order,
                    "net_euler_index": cat.net_euler_index,
                    "centroid": list(to_global(cat.centroid, session.center)),
                    "centroid_unit": list(cat.centroid_unit),
                    "angular_radius_deg": cat.angular_radius_deg,
                    "angular_span_deg": cat.angular_span_deg,
                    "barrier_depth": cat.barrier_depth,
                    "relative_barrier_depth": cat.relative_barrier_depth,
                    "bifurcation_score": cat.bifurcation_score,
                    "num_valleys": len(v_ports),
                    "num_ridges": len(r_ports),
                    "is_balanced": b_res.is_topologically_balanced,
                    "constituent_cluster_ids": [
                        cl.cluster_id for cl in cat.constituent_clusters
                    ],
                    "all_member_count": len(cat.all_members),
                    "is_reduced": fuse_this,
                    "ports_perfected": do_perfect,
                    "nudge_deg": cat_nudge.displacement_ang_deg
                    if (fuse_this and do_nudge and cat_nudge is not None)
                    else None,
                }
            )

        cat_rings_poly.SetPoints(c_ring_pts)
        cat_rings_poly.SetLines(c_ring_lines)
        cat_rings_poly.Modified()
        cat_rings_actor.SetVisibility(
            bool(state.show_catastrophes and c_pt_counter > 0)
        )

        vports_poly.SetPoints(vports_pts)
        vports_poly.Modified()
        vport_actor.SetVisibility(
            bool(state.show_ports and vports_pts.GetNumberOfPoints() > 0)
        )

        rports_poly.SetPoints(rports_pts)
        rports_poly.Modified()
        rport_actor.SetVisibility(
            bool(state.show_ports and rports_pts.GetNumberOfPoints() > 0)
        )

        state.catastrophes_list = catastrophes_ui

        # 5. Collapse each multi-CP reduction unit into one effective CP.
        # A unit is a lone micro-cluster, or a bridged corridor of collinear
        # fragments. Units absorbed by a catastrophe are handled above and
        # skipped here; a corridor is claimed when any of its fragments is, so
        # aggregation cannot smuggle a catastrophe's index into a second glyph.
        # The reduction kind is dictated by the set's net Euler index (topological
        # contract, see effective_reduction_decision):
        #   chi == 0  -> annihilate: members hidden, NO glyph, ring kept (annulled)
        #   chi == +1 -> E-MAX / E-MIN via the radial-slope polarity classifier
        #   chi <= -1 -> E-SAD carrying the net index (fold order k = 1 - chi)
        #   chi >= +2 -> irreducible: a single effective CP carries at most +1,
        #                so the set stays fully expanded (counted, not reduced)
        #
        # Ownership follows the toggle that performs the collapse: with
        # reduce_catastrophes off, nothing is claimed, so a chi = -1 string
        # absorbed into an unreduced catastrophe still reduces here (see
        # catastrophe_claimed_cluster_ids for the full rationale).
        cat_cluster_ids = catastrophe_claimed_cluster_ids(catastrophes, reduce_cats)

        annihilated_unit_ids: set[str] = set()
        irreducible_unit_ids: set[str] = set()
        neutral_pair_ids: set[str] = {p.pair_id for p in neutral_pairs}

        if reduce_clusts or local_combined_ids or neutral_pair_ids:
            for unit in units:
                if len(unit.members) <= 1:
                    continue
                is_local_combine = unit.unit_id in local_combined_ids
                is_neutral_pair = unit.unit_id in neutral_pair_ids
                if not reduce_clusts and not is_local_combine and not is_neutral_pair:
                    continue
                # A local combine is the operator's explicit judgement, so the
                # automatic catastrophe claim-skip does not strand it.
                if (
                    not is_local_combine
                    and not is_neutral_pair
                    and any(oid in cat_cluster_ids for oid in unit.origin_ids)
                ):
                    continue
                eff = classify_cluster_polarity(
                    cluster=unit.as_cluster,
                    mesh_pts=session.pts_np,
                    f_vals=f_vals_np,
                    delta_theta_mesh_rad=session.delta_theta_rad,
                    sphere_radius=session.sphere_radius,
                )
                decision = effective_reduction_decision(
                    unit.local_euler_index, eff.extremum_type
                )

                if decision == "E-NONE":
                    # Topologically neutral set: reduce to nothing. Hide the
                    # member glyphs and keep the boundary ring (rendered in the
                    # annulment style) as the record that a set was collapsed.
                    for m in unit.members:
                        hidden_vertex_ids.add(m.vertex_id)
                    annihilated_unit_ids.add(unit.unit_id)
                    n_clusts_annihilated += 1
                    continue

                if decision == "IRREDUCIBLE":
                    # Net index >= +2 cannot be carried by one effective CP.
                    irreducible_unit_ids.add(unit.unit_id)
                    n_clusts_irreducible += 1
                    continue

                eff_type = decision
                eff_index = unit.local_euler_index
                eff_val = eff.effective_value
                fold_order = 0
                if eff_type == "E-SAD":
                    eff_val = (
                        max(m.value for m in unit.members) if unit.members else 0.0
                    )
                    fold_order = 1 - eff_index
                cl_nudge = None
                if do_nudge:
                    cl_nudge = harmonic_nudge_critical_point(
                        initial_pos=unit.centroid,
                        mesh_pts=session.pts_np,
                        f_vals=f_vals_np,
                        fold_order=fold_order,
                        delta_theta_mesh_rad=session.delta_theta_rad,
                        sphere_radius=session.sphere_radius,
                        max_displacement_pitch=max_nudge_pitch,
                        probe_radius_pitch=max(
                            1.5,
                            unit.as_cluster.angular_radius_deg
                            / max(math.degrees(session.delta_theta_rad), 1e-9),
                        ),
                    )
                if cl_nudge is not None:
                    eff_pos = cl_nudge.optimized_position
                    nudge_degs.append(cl_nudge.displacement_ang_deg)
                else:
                    eff_pos = unit.centroid
                unit_entity_id = f"{eff_type}_{unit.unit_id}"
                effective_cps_ui.append(
                    effective_cp_to_ui(
                        entity_id=unit_entity_id,
                        eff_type=eff_type,
                        position=eff_pos,
                        value=eff_val,
                        index=eff_index,
                        members=unit.members,
                        origin_id=unit.unit_id,
                        origin_label=(
                            "Local Combine"
                            if unit.morphology == "local_combine"
                            else (
                                "Saddle Corridor" if unit.is_string else "Micro-Cluster"
                            )
                        ),
                        fold_order=fold_order,
                        nudge=cl_nudge if do_nudge else None,
                        center=session.center,
                    )
                )
                eff_ring_radius[unit_entity_id] = unit.as_cluster.angular_radius_rad
                eff_disc_geometry[unit_entity_id] = disc_geometry_from_cluster(
                    unit.as_cluster
                )
                for m in unit.members:
                    hidden_vertex_ids.add(m.vertex_id)
                n_clusts_reduced += 1

        # Annulment rings: a chi = 0 set leaves no glyph, so re-emit its boundary
        # ring in the ghost-grey annulment style (drawn over the black ring).
        a_ring_pts = vtkPoints()
        a_ring_lines = vtkCellArray()
        a_pt_counter = 0
        for unit in units:
            if unit.unit_id not in annihilated_unit_ids:
                continue
            a_ring = unit.boundary_ring
            n_ar = len(a_ring)
            if n_ar < 3:
                continue
            for rp in a_ring:
                g = to_global(radial_offset(rp.position, 1.014), session.center)
                a_ring_pts.InsertNextPoint(g[0], g[1], g[2])
            a_ring_lines.InsertNextCell(n_ar + 1)
            for k in range(n_ar):
                a_ring_lines.InsertCellPoint(a_pt_counter + k)
            a_ring_lines.InsertCellPoint(a_pt_counter)
            a_pt_counter += n_ar

        annulled_rings_poly.SetPoints(a_ring_pts)
        annulled_rings_poly.SetLines(a_ring_lines)
        annulled_rings_poly.Modified()
        annulled_rings_actor.SetVisibility(bool(state.show_rings and a_pt_counter > 0))
        runtime_annulled_cluster_ids.clear()
        runtime_annulled_cluster_ids.update(annihilated_unit_ids)
        runtime_irreducible_cluster_ids.clear()
        runtime_irreducible_cluster_ids.update(irreducible_unit_ids)

        for cl_dict in clusters_ui:
            cl_dict["is_annulled"] = cl_dict["id"] in annihilated_unit_ids
            cl_dict["is_irreducible"] = cl_dict["id"] in irreducible_unit_ids
        state.clusters_list = clusters_ui

        # 5b. Local CP moves — the manual layer applied AFTER the automatic
        # topology is complete and BEFORE anything downstream reads the CP set.
        # Micro-clustering, units, rings and the reduction above were computed
        # from the original Morse positions and never see these moves; the
        # adjusted copies below are what glyphs, basin centers, launch seeds,
        # connection pool and basin boundaries receive.
        local_moves = local_overrides_raw.get("moves", [])
        if isinstance(local_moves, list) and local_moves:
            adjusted_raw = apply_raw_cp_moves(
                morse_res, local_moves, session.sphere_radius
            )
            morse_res = adjusted_raw
            all_raw_cps = (
                adjusted_raw.minima + adjusted_raw.maxima + adjusted_raw.saddles
            )
            effective_cps_ui = apply_effective_cp_moves(
                effective_cps_ui,
                local_moves,
                session.center,
                session.sphere_radius,
            )
            runtime_cps = all_raw_cps

        # 6. Populate CP glyph point sets from the (possibly reduced) CP set.
        maxima_pts.Reset()
        minima_pts.Reset()
        saddles_pts.Reset()
        n_disp_max = 0
        n_disp_min = 0
        n_disp_sad = 0
        # Index sum uses multiplicity for raw saddles and the net index for
        # effective CPs, so collapsing a set never changes the displayed chi.
        index_sum = 0

        # Glyph point sets are drawn by VTK, so they carry world coordinates.
        # The effective-CP loop below reads eff_dict["position"], which the UI
        # builder already mapped to the world frame.
        for mx in morse_res.maxima:
            if mx.vertex_id in hidden_vertex_ids:
                continue
            p = to_global(mx.position, session.center)
            maxima_pts.InsertNextPoint(p[0], p[1], p[2])
            n_disp_max += 1
            index_sum += 1
        for mn in morse_res.minima:
            if mn.vertex_id in hidden_vertex_ids:
                continue
            p = to_global(mn.position, session.center)
            minima_pts.InsertNextPoint(p[0], p[1], p[2])
            n_disp_min += 1
            index_sum += 1
        for sd in morse_res.saddles:
            if sd.vertex_id in hidden_vertex_ids:
                continue
            p = to_global(sd.position, session.center)
            saddles_pts.InsertNextPoint(p[0], p[1], p[2])
            n_disp_sad += 1
            index_sum -= sd.multiplicity

        for eff_dict in effective_cps_ui:
            pos = eff_dict["position"]
            if eff_dict["type"] == "E-MAX":
                maxima_pts.InsertNextPoint(pos[0], pos[1], pos[2])
                n_disp_max += 1
            elif eff_dict["type"] == "E-MIN":
                minima_pts.InsertNextPoint(pos[0], pos[1], pos[2])
                n_disp_min += 1
            else:
                saddles_pts.InsertNextPoint(pos[0], pos[1], pos[2])
                n_disp_sad += 1
            index_sum += int(eff_dict["net_index"])

        maxima_poly.SetPoints(maxima_pts)
        maxima_poly.Modified()
        max_actor.SetVisibility(bool(state.show_cps and state.show_maxima))

        minima_poly.SetPoints(minima_pts)
        minima_poly.Modified()
        min_actor.SetVisibility(bool(state.show_cps and state.show_minima))

        saddles_poly.SetPoints(saddles_pts)
        saddles_poly.Modified()
        sad_actor.SetVisibility(bool(state.show_cps and state.show_saddles))

        # 7. Flatten CP list for UI: visible raw CPs first, then effective CPs.
        moved_raw_ids = set(
            local_move_map(local_moves) if isinstance(local_moves, list) else {}
        )
        cps_ui: list[dict[str, Any]] = []
        for cp in all_raw_cps:
            cp_dict = raw_cp_to_ui(cp, session.center)
            cp_dict["is_hidden"] = cp.vertex_id in hidden_vertex_ids
            cp_dict["moved_locally"] = cp_dict["id_label"] in moved_raw_ids
            cps_ui.append(cp_dict)
        cps_ui.extend(effective_cps_ui)
        state.all_cps_list = sorted(cps_ui, key=lambda x: -x["value"])
        runtime_effective_cps = effective_cps_ui
        runtime_hidden_vertex_ids = hidden_vertex_ids

        # 8. Extract Basin Centers (Basin Locator - Step 1)
        # Raw CPs are centred-frame, the effective dicts are already world-frame;
        # `session.center` lets the subroutine map the former so both agree on the sphere.
        basin_centers = extract_basin_centers(
            raw_cps=all_raw_cps,
            effective_cps=effective_cps_ui,
            hidden_vertex_ids=hidden_vertex_ids,
            center=session.center,
        )
        state.basin_centers_list = [
            {
                "id": bc.center_id,
                "polarity": bc.polarity,
                "badge_color": "error" if bc.polarity == "maximum" else "info",
                "position": list(bc.position),
                "value": bc.value,
                "is_effective": bc.is_effective,
                "vertex_id": bc.vertex_id,
                "origin_id": bc.origin_id,
                "net_index": bc.net_index,
                "member_count": bc.member_count,
            }
            for bc in basin_centers
        ]

        # Refresh active basin session.center selection if previous selection exists
        if state.selected_basin_center:
            curr_id = state.selected_basin_center.get("id")
            matching_bc = next(
                (b for b in state.basin_centers_list if b["id"] == curr_id), None
            )
            if matching_bc:
                select_basin_center(matching_bc)
            else:
                select_basin_center(None)

        n_raw_hidden = len(hidden_vertex_ids)
        state.display_counts = {
            "minima": n_disp_min,
            "maxima": n_disp_max,
            "saddles": n_disp_sad,
            "euler": index_sum,
            "valid": index_sum == 2,
        }
        state.reduction_stats = {
            "n_catastrophes_reduced": n_cats_reduced,
            "n_clusters_reduced": n_clusts_reduced,
            "n_clusters_annihilated": n_clusts_annihilated,
            "n_clusters_irreducible": n_clusts_irreducible,
            "n_clusters_bridged": n_bridged,
            "n_neutral_pairs": len(neutral_pairs),
            "n_local_combines": sum(1 for r in local_combine_results if r.applied),
            "local_combines": [
                r.to_dict(session.center) for r in local_combine_results
            ],
            "n_local_moves": len(
                local_move_map(local_moves) if isinstance(local_moves, list) else {}
            ),
            "n_effective_cps": len(effective_cps_ui),
            "n_raw_cps_hidden": n_raw_hidden,
            "n_nudged": len(nudge_degs) if do_nudge else 0,
            "max_nudge_deg": max(nudge_degs) if (do_nudge and nudge_degs) else 0.0,
            "mean_nudge_deg": (sum(nudge_degs) / len(nudge_degs))
            if (do_nudge and nudge_degs)
            else 0.0,
            "n_ports_perfected": n_ports_perfected if do_perfect else 0,
        }

        # Clear stale Stage 2 caches & actors; Stage 2 will run lazily when
        # entering Discover Basins (or immediately if already visited).
        _minimum_basins_cache = None
        _maximum_basins_cache = None
        _connection_graph = None
        state.minimum_basins = None
        state.maximum_basins = None
        state.topology_validation = None
        state.topology_validation_text = "not assessed yet"
        state.min_basin_arcs = []
        state.max_basin_arcs = []
        state.active_min_basins = []
        state.active_max_basins = []
        _set_basin_visible("minimum", [])
        _set_basin_visible("maximum", [])
        launch_ascent_actor.SetVisibility(False)
        launch_descent_actor.SetVisibility(False)
        launch_unv_ascent_actor.SetVisibility(False)
        launch_unv_descent_actor.SetVisibility(False)
        max_arc_actor.SetVisibility(False)
        gradient_arc_actor.SetVisibility(False)
        ridge_knot_actor.SetVisibility(False)
        ridge_probe_actor.SetVisibility(False)
        ridge_tick_actor.SetVisibility(False)
        ridge_refuse_actor.SetVisibility(False)
        vertex_max_actor.SetVisibility(False)
        vertex_min_actor.SetVisibility(False)
        vertex_ambig_actor.SetVisibility(False)
        loop_max_actor.SetVisibility(False)
        loop_min_actor.SetVisibility(False)
        refine_connector_actor.SetVisibility(False)
        loop_done_max_actor.SetVisibility(False)
        loop_done_min_actor.SetVisibility(False)
        conn_all_max_actor.SetVisibility(False)
        conn_all_min_actor.SetVisibility(False)
        runtime_stage1_context = {
            "f_vals_np": f_vals_np,
            "morse_res": morse_res,
            "clusters": clusters,
            "units": units,
            "effective_cps_ui": effective_cps_ui,
            "hidden_vertex_ids": hidden_vertex_ids,
            "eff_ring_radius": eff_ring_radius,
            "eff_disc_geometry": eff_disc_geometry,
            "basin_centers": basin_centers,
        }
        basins_dirty = True

    def update_basin_discovery() -> None:
        """Stage 2: Saddle launch seeds, connectors, vertex targets, and basin overlays."""
        global _minimum_basins_cache, _maximum_basins_cache, _connection_graph
        nonlocal runtime_max_connections, runtime_traced_connections
        nonlocal runtime_seed_ids, runtime_seeds
        nonlocal runtime_vertex_targets, runtime_refine_inputs, basins_dirty
        if not runtime_stage1_context:
            return
        f_vals_np = runtime_stage1_context["f_vals_np"]
        morse_res = runtime_stage1_context["morse_res"]
        clusters = runtime_stage1_context["clusters"]
        units = runtime_stage1_context["units"]
        effective_cps_ui = runtime_stage1_context["effective_cps_ui"]
        hidden_vertex_ids = runtime_stage1_context["hidden_vertex_ids"]
        eff_ring_radius = runtime_stage1_context["eff_ring_radius"]
        eff_disc_geometry = runtime_stage1_context["eff_disc_geometry"]
        basin_centers = runtime_stage1_context["basin_centers"]

        # 9. Saddle separatrix launch seeds (Basin Locator - Step 2)
        # Extracted for every saddle the operator can actually see: the raw
        # saddles that survived reduction, plus every effective saddle, whose
        # centre replaces the degenerate core of the set it collapsed.
        #
        # The seeds are read off each saddle's excision boundary, not off a mesh
        # vertex. The cyclic-link scan in saddle_launch needs a vertex_id to walk
        # the incident-triangle graph, and an effective CP has none -- its
        # position is a mean of member directions, optionally nudged. The
        # excision loop is defined for any point on the sphere, which is what
        # makes it the substrate that covers the reduced set.
        dtheta = session.delta_theta_rad
        launch_requests = build_launch_requests(
            saddles=morse_res.saddles,
            effective_cps=effective_cps_ui,
            hidden_vertex_ids=hidden_vertex_ids,
            eff_ring_radius=eff_ring_radius,
            center=session.center,
            delta_theta_mesh_rad=dtheta,
            k_pitch=_state_number(state.k_pitch, "k_pitch"),
        )

        # Step, ceiling and sample count are module constants on
        # expand_excision_seed, not controls: the topology found must not depend
        # on operator tuning.
        outcomes = [
            expand_excision_seed(
                request=req,
                mesh_pts=session.pts_np,
                f_vals=f_vals_np,
                sphere_radius=session.sphere_radius,
                delta_theta_mesh_rad=dtheta,
                find_k_nearest=session.locator,
            )
            for req in launch_requests
        ]
        seeds = [o.seed for o in outcomes if o.converged]
        unverified_seeds = [o.seed for o in outcomes if o.unverified]
        runtime_seed_ids = {s.saddle_id for s in [*seeds, *unverified_seeds]}
        runtime_seeds = [*seeds, *unverified_seeds]
        launch_summary = summarize_outcomes(outcomes)

        a_pts, a_lines = vtkPoints(), vtkCellArray()
        d_pts, d_lines = vtkPoints(), vtkCellArray()
        ua_pts, ua_lines = vtkPoints(), vtkCellArray()
        ud_pts, ud_lines = vtkPoints(), vtkCellArray()

        def _emit_branch(
            seed: SaddleLaunchSeed,
            branch: Any,
            lines: vtkCellArray,
            pts_acc: vtkPoints,
        ) -> None:
            base = pts_acc.GetNumberOfPoints()
            s0 = to_global(radial_offset(seed.saddle_position, 1.016), session.center)
            stub_end = launch_seed_stub_endpoint(
                seed.saddle_position,
                branch.launch_position,
                session.sphere_radius,
            )
            s1 = to_global(radial_offset(stub_end, 1.016), session.center)
            pts_acc.InsertNextPoint(s0[0], s0[1], s0[2])
            pts_acc.InsertNextPoint(s1[0], s1[1], s1[2])
            lines.InsertNextCell(2)
            lines.InsertCellPoint(base)
            lines.InsertCellPoint(base + 1)

        def _emit_seeds(
            seed_list: list[SaddleLaunchSeed],
            ascent_pts: vtkPoints,
            ascent_lines: vtkCellArray,
            descent_pts: vtkPoints,
            descent_lines: vtkCellArray,
        ) -> None:
            for seed in seed_list:
                for br in seed.ascent_branches:
                    _emit_branch(seed, br, ascent_lines, ascent_pts)
                for br in seed.descent_branches:
                    _emit_branch(seed, br, descent_lines, descent_pts)

        _emit_seeds(seeds, a_pts, a_lines, d_pts, d_lines)
        _emit_seeds(unverified_seeds, ua_pts, ua_lines, ud_pts, ud_lines)

        for poly, pts, lines in (
            (launch_ascent_poly, a_pts, a_lines),
            (launch_descent_poly, d_pts, d_lines),
            (launch_unv_ascent_poly, ua_pts, ua_lines),
            (launch_unv_descent_poly, ud_pts, ud_lines),
        ):
            poly.SetPoints(pts)
            poly.SetLines(lines)
            poly.Modified()

        show_seeds = bool(state.show_launch_seeds)
        # Gate on the verified and unverified counts together: the actors are
        # filled from both lists, so gating on one alone can leave a populated
        # actor hidden.
        n_ascent = int(launch_summary["n_ascent"]) + int(
            launch_summary["n_ascent_unverified"]
        )
        n_descent = int(launch_summary["n_descent"]) + int(
            launch_summary["n_descent_unverified"]
        )
        launch_ascent_actor.SetVisibility(show_seeds and n_ascent > 0)
        launch_descent_actor.SetVisibility(show_seeds and n_descent > 0)
        launch_unv_ascent_actor.SetVisibility(
            show_seeds and int(launch_summary["n_ascent_unverified"]) > 0
        )
        launch_unv_descent_actor.SetVisibility(
            show_seeds and int(launch_summary["n_descent_unverified"]) > 0
        )

        state.launch_stats = launch_summary

        # 10. Maximum connections (Basin Locator - Step 3)
        # Every ascent branch launches from its PORT on the excision boundary and
        # claims the FIRST critical point whose excision DISC the great circle
        # enters. The table is computed for ALL of them on every rebuild -- it is
        # cheap and the sidebar lists it -- while the arcs themselves are drawn
        # only for the selected maximum, by select_basin_center.
        #
        # The seed set is the verified and provisional lists together, matching
        # what the scene draws; each record carries `verified` so the two stay
        # separable.
        #
        # The pool is every VISIBLE critical point, not just the maxima. A ray
        # that flies over a minimum on its way to a distant maximum is occluded,
        # and the rule can only see that with the minimum in the pool. The basin
        # centers carry the extrema; the visible saddles are added from the raw
        # Morse saddles the reduction left unhidden AND the E-SAD entries, which
        # have no vertex to scan -- build_connection_pool reconciles the two
        # frames (centred raw, world effective).
        #
        # Each CP carries its fitted excision boundary, from two places: the raw
        # micro-cluster it belongs to (keyed by vertex) and the reduction stage's
        # eff_disc_geometry (keyed by entity id). The boundary is what makes a
        # ray that passes 7 deg from a 1.6 deg minimum a non-event, what lets a
        # maximum be captured at its boundary rather than its centre point, and
        # -- because it is an ELLIPSE, not a disc -- what stops a long thin
        # corridor from occluding a ray that passes wide of its minor axis.
        disc_by_vertex = {
            m.vertex_id: disc_geometry_from_cluster(cl)
            for cl in clusters
            for m in cl.members
        }
        connection_pool = build_connection_pool(
            basin_centers=basin_centers,
            raw_saddles=morse_res.saddles,
            effective_cps=effective_cps_ui,
            hidden_vertex_ids=hidden_vertex_ids,
            center=session.center,
            disc_by_vertex=disc_by_vertex,
            disc_by_id=eff_disc_geometry,
        )
        connection_regions = excision_regions([u.as_cluster for u in units])
        separation_matrix = build_separation_matrix(
            seeds=[*seeds, *unverified_seeds],
            targets=connection_pool,
            center=session.center,
        )
        runtime_max_connections = connect_seed_to_maxima(
            seeds=[*seeds, *unverified_seeds],
            targets=connection_pool,
            sphere_radius=session.sphere_radius,
            delta_theta_mesh_rad=dtheta,
            center=session.center,
            mesh_pts=session.pts_np,
            f_vals=f_vals_np,
            find_k_nearest=session.locator,
            # The VISIBLE boundaries, the same source the pool uses. A raw
            # micro-cluster nested inside a corridor is not a boundary the
            # operator can see, and resuming at its ring drops the ascent back
            # into ground the reduction already declared noisy.
            excision_regions=connection_regions,
            # Step 3, GRADIENT TRACING: the straight great-circle arc is the ray's
            # answer about an endpoint, not a gradient path. This traces the branch
            # uphill from its port and draws the traced ridge; the ray still runs and
            # still names a candidate maximum, but as a HYPOTHESIS. Off by default,
            # because on any field where the ray and the field disagree this moves the
            # basin ADJACENCY, and that is a statement about the field rather than a
            # rendering choice.
            trace_connectors=bool(state.trace_connectors),
            candidate_ids=candidate_map(separation_matrix, "maximum"),
        )
        # basin v10: the DESCENT connector, the basin adjacency. The same port,
        # the same walk with the arrival polarity on minima, the same field
        # fallback -- and it is the record that replaces v9's "3 spatially
        # nearest saddles" rule, which saturated. Computed on the RAW table:
        # refine is an ascent-side concept, the drain says where water goes.
        runtime_min_connections = connect_seed_to_minima(
            seeds=[*seeds, *unverified_seeds],
            targets=connection_pool,
            sphere_radius=session.sphere_radius,
            delta_theta_mesh_rad=dtheta,
            center=session.center,
            mesh_pts=session.pts_np,
            f_vals=f_vals_np,
            find_k_nearest=session.locator,
            # The VISIBLE boundaries, the same source the pool and the ascent use.
            excision_regions=connection_regions,
            # The descent mirror of the ascent's flag. Here a disagreement moves the
            # basin adjacency itself: a stable manifold draining somewhere other than
            # the minimum the ray predicted is exactly the association these records
            # exist to name.
            trace_connectors=bool(state.trace_connectors),
            candidate_ids=candidate_map(separation_matrix, "minimum"),
        )
        # 10b. Basin vertices (Basin Locator Step 4)
        # Every launch branch designates the nearest same-polarity extremum in
        # the direction its seed points at: a maximum for each ascent branch, a
        # minimum for each descent branch. This is the basin's ADJACENCY read
        # from the SEED, and it is deliberately computed off the same
        # ``connection_pool`` Step 3 uses -- the visible extrema, carrying their
        # fitted excision boundaries -- so the two steps cannot disagree about
        # which extrema exist.
        #
        # It runs on the RAW tables, before gradification and before the
        # smoother, and it reads nothing from them: the vertex is a property of
        # the launch direction and the extremum SET, so bending a Step 3
        # connector must not move a vertex. Computed for ALL branches on every
        # rebuild (the sidebar lists it) while the arcs themselves are drawn
        # only for the SELECTED saddle, by _emit_vertex_arcs.
        runtime_vertex_targets = designate_basin_vertices(
            seeds=[*seeds, *unverified_seeds],
            targets=connection_pool,
            sphere_radius=session.sphere_radius,
            center=session.center,
            # CONNECTOR ADOPTION: a branch the cone leaves "no target" adopts
            # the Step 3 connector's target when the connector is connected
            # (status "connector"). The connector tables here are the RAW Step
            # 3 records, before gradify and the smoother, so the adoption reads
            # the field's verdict, not a rendering choice. Measured on arwen
            # atom 9: SAD_8294 descent 1 was gate "behind" for the ray, the
            # gradient fall reached E-MIN_MC4, and the cone drew nothing.
            connectors=[*runtime_max_connections, *runtime_min_connections],
            mesh_pts=session.pts_np,
            f_vals=f_vals_np,
            delta_theta_mesh_rad=dtheta,
            find_k_nearest=session.locator,
            excision_regions=connection_regions,
        )
        state.basin_vertex_stats = summarize_vertex_targets(runtime_vertex_targets)
        state.basin_vertex_list = [
            vertex_target_to_state_dict(v) for v in runtime_vertex_targets
        ]
        # The vertex table is the loop finder's ONLY input, so a fresh table
        # invalidates the cached rings. The stats are cleared rather than
        # recomputed: the rings are an overlay, and a rebuild that has not been
        # asked to show them must not pay for the crossing check.
        runtime_connection_loops.clear()
        runtime_preliminary_loops.clear()
        state.connection_loop_stats = {"descent": None, "ascent": None}
        state.preliminary_loop_stats = {"descent": None, "ascent": None}
        # Step 4 REFINEMENT LEVEL 1: the inputs the lazy refinement needs. It
        # traces on the field, so unlike the loops it cannot work from the vertex
        # table alone -- it needs where every CP is, where each branch's launch
        # PORT is, and how big each CP's excision disc is.
        #
        # The ports are the saddle-side legs' start points and they are not a
        # detail: inside a CP's excision boundary the field is the degenerate core
        # the reduction exists to remove, and a leg started at a saddle centre has
        # no gradient to follow (measured on Pd_06_10k: the field at a saddle
        # centre and one mesh pitch away agree to 1e-18).
        #
        # Saddle centres come from the seeds, in the CENTRED frame, and are mapped
        # out here so the bundle is one frame. The basin centres are already world.
        # The radii come from the SAME pool Step 3 used, so the arrival disc is the
        # boundary the operator sees and the two steps cannot disagree about it.
        runtime_refine_inputs = {
            "f_vals": f_vals_np,
            "positions": {
                **{bc.center_id: tuple(bc.position) for bc in basin_centers},
                **{
                    s.saddle_id: tuple(to_global(s.saddle_position, session.center))
                    for s in [*seeds, *unverified_seeds]
                },
            },
            "ports": {
                (s.saddle_id, b.kind, b.sector_index): tuple(
                    to_global(b.launch_position, session.center)
                )
                for s in [*seeds, *unverified_seeds]
                for b in s.all_branches
            },
            "radii": {t.cp_id: float(t.angular_radius_rad) for t in connection_pool},
            # The direction of every connection and of its launch seed, keyed
            # like ``ports``. The refinement's gate reads the angle between
            # them (bearing_deg on the vertex row); these maps carry the raw
            # vectors so a consumer can re-measure or draw them.
            "connection_directions": {
                (v.saddle_id, v.kind, v.branch_index): v.connection_direction
                for v in runtime_vertex_targets
                if v.connection_direction is not None
            },
            "seed_directions": {
                (s.saddle_id, b.kind, b.sector_index): tuple(b.tangent_direction)
                for s in [*seeds, *unverified_seeds]
                for b in s.all_branches
            },
        }
        runtime_connection_refined.clear()
        runtime_connection_smoothed.clear()
        state.connection_refine_stats = {"descent": None, "ascent": None}
        state.connection_smooth_stats = {"descent": None, "ascent": None}
        # Step 3, arc GRADIFICATION: the ray's answer about an endpoint, drawn as a
        # great circle, is not a gradient path -- a true one crosses the contours
        # perpendicular to them. This bends each straight connector onto the crest
        # node by node with the PROBE's own criterion (see
        # ``ridge_refiner.gradify_arc``), pinning the CP centres, the excision-region
        # ground and each region's crossing ports, and carrying the refusals from their
        # accepted neighbours. The endpoints never move, so the connection's IDENTITY
        # -- which saddle, which maximum, and therefore which basin boundary it bounds
        # -- is untouched, and basin v12's degree rule reads that identity.
        #
        # Both polarities, because the basin boundary is drawn from the DESCENT arcs'
        # polylines as much as the ascent's; one rule, one switch. Runs BEFORE the
        # state rows are written (so the saved/sorted basin tables carry the geometry
        # that is on screen) and BEFORE Step 6 (so the smoothing acts on the gold arcs
        # as the operator asked). The traced table for the probe is taken after it:
        # the probe measures what is DRAWN, which is the point of the diagnostic.
        arc_gradify_stats: dict[str, Any] = make_arc_gradify_stats(on=False)
        if state.gradify_arcs and len(session.pts_np) and len(f_vals_np):
            n_gradify_nodes = _state_number(
                state.arc_gradify_nodes, "arc_gradify_nodes"
            )
            runtime_max_connections, arc_gradify_stats = gradify_connections(
                runtime_max_connections,
                mesh_pts=session.pts_np,
                f_vals=f_vals_np,
                sphere_radius=session.sphere_radius,
                delta_theta_mesh_rad=dtheta,
                center=session.center,
                find_k_nearest=session.locator,
                regions=connection_regions,
                n_nodes=n_gradify_nodes,
                # Ascent connectors climb to a MAXIMUM, so the ridge (most-negative
                # transverse curvature) is their across-crest axis.
                polarity="maximum",
            )
            runtime_min_connections, min_gradify_stats = gradify_connections(
                runtime_min_connections,
                mesh_pts=session.pts_np,
                f_vals=f_vals_np,
                sphere_radius=session.sphere_radius,
                delta_theta_mesh_rad=dtheta,
                center=session.center,
                find_k_nearest=session.locator,
                regions=connection_regions,
                n_nodes=n_gradify_nodes,
                # Descent connectors run saddle -> MINIMUM along a valley floor, so
                # they need the valley criterion. The ascent's ridge rule reads a
                # node's most-NEGATIVE eigenvector as its across-crest axis; on a
                # valley floor that vector points ALONG the path, the along-path gate
                # refuses every node, and the arc comes back bit-identical to the
                # great circle it started as -- which is exactly why a descending
                # boundary rendered straight. See polarity_field.
                polarity="minimum",
            )
            # The two tables are the same rule on the same field; the ascent's numbers
            # are what the card reports, and the descent's counts ride along so a
            # boundary that did not bend can be told from one that bent off-screen.
            arc_gradify_stats["descent"] = min_gradify_stats
        # ``on`` follows the SWITCH, not the presence of arcs: an all-zero summary
        # labelled "on" reads as "the bend ran and moved nothing", which is a claim
        # about the field the operator never made (with tracing on there are no gold
        # arcs left to bend, so n_arcs is legitimately 0 while the switch is off).
        state.arc_gradify_stats = make_arc_gradify_stats(
            arc_gradify_stats, on=bool(state.gradify_arcs)
        )
        # Step 6: the sawtooth-smoothing post-pass, on BOTH tables. A gradient-traced
        # connector is an ASCENT (or a DESCENT), not the ridge it approximates: in
        # flat ground the integrator chatters across the crest -- or along a valley
        # floor -- with teeth one mesh pitch long. The smoother replaces each chatter
        # run with one smooth spherical curve, with the endpoints, the transited
        # centres and the detected corners pinned, so a real sharp bend survives. A
        # PLAIN geodesic connector is skipped inside refine_connections -- a great
        # circle is not an approximation of anything, so it has no chatter to remove;
        # a GRADIFIED one is real bent geometry at sub-pitch spacing and it does come
        # through. Off by
        # default: the ascent is the measurement and the smoothed line is an
        # interpretation, and the operator must be able to see both. The traced
        # table is kept because the probe measures the ASCENT, and a smoothed
        # record does not even carry the vertices the probe was sized for.
        #
        # The descent table goes through the SAME call for the same reason the
        # gradifier does: the chatter is a property of the step size, not of the
        # polarity, and the basin boundary is drawn from THESE polylines. Running it
        # on the ascent alone made ``Coarse Structural Curves`` a claim about one
        # half of the picture -- saddle->min connectors, and the basin rings built
        # from them, stayed raw sawtooth under a label that said they were curves.
        # The rows below are written AFTER this pass: the basin overlay projects
        # ``state.min_connections_list``, so a row written before it would render the
        # chatter the operator just switched off.
        runtime_traced_connections = list(runtime_max_connections)
        if state.refine_ridge_paths or state.coarse_ridge_curves:
            # The two are alternative descriptions of the same drawn line; the
            # coarse curve is the rendering, so it wins when both are on. One value
            # for both tables: a boundary smoothed by one mode and a connector
            # smoothed by the other is not a picture, it is two.
            coarse_curves = bool(state.coarse_ridge_curves)

            # ONE rule, written once, applied to both tables. It used to be a 2x2
            # (fidelity / coarse x ascent / descent) with the same argument list typed
            # four times -- and that is exactly where the descent table got dropped
            # when ``coarse`` was added to the ascent alone.
            def smooth(table: list[_ConnectionT]) -> list[_ConnectionT]:
                """Apply the smoothing post-pass to whichever table is handed in.

                Generic over the record, so the polarity cannot be a term in the
                arguments and each table keeps its own type. A loop over
                ``[ascent, descent]`` is not expressible here: :func:`refine_connections`
                is generic in the record, so the union argument erases both tables to
                ``SmoothableConnection`` and mypy refuses the assignment back to
                ``list[MaxConnection]`` ("list is invariant, consider Sequence"). One
                generic call per table writes the rule once and keeps both types.
                """
                return refine_connections(
                    table,
                    session.sphere_radius,
                    dtheta,
                    center=session.center,
                    regions=connection_regions,
                    coarse=coarse_curves,
                )

            runtime_max_connections = smooth(runtime_max_connections)
            runtime_min_connections = smooth(runtime_min_connections)
        state.min_connections_list = [
            min_connection_to_state_dict(d) for d in runtime_min_connections
        ]
        state.descent_connection_stats = {
            "n_branches": len(runtime_min_connections),
            "n_connected": sum(
                1 for d in runtime_min_connections if d.status == "connected"
            ),
            "n_occluded": sum(
                1 for d in runtime_min_connections if d.status == "occluded"
            ),
            "n_no_target": sum(
                1 for d in runtime_min_connections if d.status == "no_target"
            ),
            "n_gradient": sum(
                1 for d in runtime_min_connections if d.method == "gradient"
            ),
            # The smoothing's own accounting, by the reducer the ascent's
            # connection_stats uses: the switch is one rule over both tables, so its
            # cost is reported on both sides and read out of the same fields.
            **summarize_smoothing(runtime_min_connections),
        }
        state.connection_stats = summarize_connections(runtime_max_connections)
        # The gradification's summary travels INSIDE the table's stats as well as in
        # its own metric: the top-level key is what the switch's card line reads, the
        # nested one is the measurement of the full field bound to the records it
        # describes, so a headless replay (diagnose, and the reproduce check) can
        # certify a saved number without re-deriving the on-screen scope.
        state.connection_stats["arc_gradify_stats"] = state.arc_gradify_stats
        # The traced connectors' numbers are built the same way and for the same
        # reason; the ascent is the top level and the descent rides in ``"descent"``,
        # because a basin boundary can be traced off-screen and the operator has to be
        # able to tell that from a boundary that was never offered a trace.
        trace_connector_stats: dict[str, Any] = make_trace_connector_stats(
            summarize_traced_connectors(runtime_max_connections),
            on=bool(state.trace_connectors),
        )
        trace_connector_stats["descent"] = make_trace_connector_stats(
            summarize_traced_connectors(runtime_min_connections),
            on=bool(state.trace_connectors),
        )
        state.trace_connector_stats = trace_connector_stats
        # The SAME dict object goes to both readers -- the card's top-level metric and
        # the copy nested in connection_stats that the export binds to the records --
        # so the line the operator sees and the number the replay certifies cannot
        # drift apart.
        state.connection_stats["trace_connector_stats"] = trace_connector_stats
        state.max_connections_list = [
            {
                "saddle_id": c.saddle_id,
                "branch_index": c.branch_index,
                "max_id": c.max_id,
                "status": c.status,
                "cross_track_deg": c.cross_track_deg,
                "along_track_deg": c.along_track_deg,
                "separation_deg": c.separation_deg,
                "mutual": c.mutual,
                "verified": c.verified,
                "method": c.method,
                "failure_gate": c.failure_gate,
                "stall_point": list(c.stall_point) if c.stall_point else None,
                "transited_ids": list(c.transited_ids),
                "completed_leg_deg": c.completed_leg_deg,
                "refined": c.refined,
                "refine_max_shift_deg": c.refine_max_shift_deg,
                "n_corners": c.n_corners,
                "n_runs": c.n_runs,
                "n_nodes": c.n_nodes,
                "total_turn_before_deg": c.total_turn_before_deg,
                "total_turn_after_deg": c.total_turn_after_deg,
                "gradified": c.gradified,
                "gradify_nodes": c.gradify_nodes,
                "gradify_moved": c.gradify_moved,
                "gradify_carried": c.gradify_carried,
                "gradify_pinned": c.gradify_pinned,
                "gradify_median_offset_pitch": c.gradify_median_offset_pitch,
                "gradify_max_offset_pitch": c.gradify_max_offset_pitch,
                "gradify_status": c.gradify_status,
                "gradify_residual_pitch": c.gradify_residual_pitch,
                "blocker_id": c.blocker_id,
                "blocker_polarity": c.blocker_polarity,
                "arc_points": [list(p) for p in c.arc_points],
                "saddle_value": c.saddle_value,
                "max_value": c.max_value,
                "direction_mode": c.direction_mode,
            }
            for c in runtime_max_connections
        ]
        # The arc table is the raw material of the basin topology; a rebuild
        # invalidates every derived structure, so the exported graph can never
        # lag behind the exported arcs. maximum_basins_cache is the new entry on
        # this list; leaving it out is how a recompute ends up drawing a hill's
        # ring around last run's saddles.
        _minimum_basins_cache = None
        _maximum_basins_cache = None
        _connection_graph = None
        state.minimum_basins = None
        state.maximum_basins = None
        state.topology_validation = None
        state.topology_validation_text = "not assessed yet"
        # The basin overlay is drawn from the tables that just went away, so it
        # goes with them -- both groups, in both their switches' states. The
        # selection refresh below redraws the side that is still selected.
        state.min_basin_arcs = []
        state.max_basin_arcs = []
        state.active_min_basins = []
        state.active_max_basins = []
        _set_basin_visible("minimum", [])
        _set_basin_visible("maximum", [])
        # The selection overlay is selection-driven, so a rebuild has to refresh
        # it: the arcs drawn for the currently selected maximum are gone with the
        # old table until this runs.
        select_basin_center(state.selected_basin_center)
        # The basin groups are selection-driven by the same argument, and they
        # are NOT covered by the line above: select_basin_center emits the
        # selection overlay, not the basin rings. Without this refresh a
        # recompute leaves the rings of the previous parameter set on screen,
        # which is exactly the failure v10 spent a release eliminating.
        _refresh_basin_overlays()
        basins_dirty = False

    def update_field() -> None:
        cur_field = _state_str(state.selected_field, "selected_field")
        pd = session.sphere_poly.GetPointData()
        arr = pd.GetArray(cur_field)
        if arr:
            f_min, f_max = get_robust_scalar_bounds(arr, lower_pct=2.0, upper_pct=98.0)
            n_levels = max(2, int(_state_number(state.num_contours, "num_contours")))

            if state.show_flood:
                ctf = build_discrete_colormap(n_levels, f_min, f_max)
                flood_mapper.SelectColorArray(cur_field)
                flood_mapper.SetLookupTable(ctf)
                flood_mapper.SetScalarRange(f_min, f_max)
                flood_actor.SetVisibility(True)
            else:
                flood_actor.SetVisibility(False)

            if state.show_contours:
                contour_filter.SetInputArrayToProcess(0, 0, 0, 0, cur_field)
                step_lin = (f_max - f_min) / (n_levels - 1)
                contour_filter.SetNumberOfContours(n_levels)
                for i in range(n_levels):
                    contour_filter.SetValue(i, f_min + i * step_lin)
                contour_filter.Update()
                contour_actor.SetVisibility(True)
            else:
                contour_actor.SetVisibility(False)

        sphere_wire_actor.SetVisibility(bool(state.show_sphere_wire))
        update_topology()
        render_window.Render()
        request_view_update()

    def select_cp(cp_item: dict[str, Any] | None) -> None:
        state.selected_cp = cp_item
        # VIEW WEDGE: the glyph-click half of the wedge picker, and it MUST run
        # before the basin resolution below. Selecting a basin works by flipping
        # the show-all / show-for-selected switches, and the emits that read them
        # (compute_and_show_max_basin, _apply_basin_groups, _emit_connection_loops,
        # _emit_refined_connections) all happen inside select_basin_center. Set the
        # switches after those emits and the scene is drawn from the OLD switches,
        # so the click changes nothing on screen -- which is the "selecting a
        # maximum did not change the boundaries" symptom.
        _apply_wedge_pick(cp_item)
        if cp_item is None:
            highlight_actor.SetVisibility(False)
        else:
            p = cp_item["position"]
            scale = _state_number(state.cp_glyph_scale, "cp_glyph_scale")
            highlight_src.SetRadius(0.075 * scale)
            highlight_src.SetCenter(p[0], p[1], p[2])
            highlight_src.Update()
            highlight_actor.SetVisibility(True)

        # A CP and the extremum it IS are two rows in two tables. Selecting the
        # glyph must light up both, and for a maximum that also means drawing its
        # saddle arcs when the overlay is on -- which is what selecting the basin
        # center does. A saddle resolves to no basin center, so the click clears
        # the extremum selection and leaves the cluster row highlighted.
        #
        # Guarded against self-recursion: select_basin_center does not call
        # select_cp, so this is a one-way edge, but the id check also keeps a
        # re-click on the same maximum from rebuilding the arcs.
        matched_bc_id = basin_center_id_for_cp(
            cp_item, _state_list(state.basin_centers_list, "basin_centers_list")
        )
        current_bc_id = (
            state.selected_basin_center.get("id")
            if isinstance(state.selected_basin_center, dict)
            else None
        )
        if matched_bc_id != current_bc_id:
            if matched_bc_id is None:
                select_basin_center(None)
            else:
                matched_bc = next(
                    (
                        bc
                        for bc in _state_list(
                            state.basin_centers_list, "basin_centers_list"
                        )
                        if bc.get("id") == matched_bc_id
                    ),
                    None,
                )
                if matched_bc is not None:
                    select_basin_center(matched_bc)

        # The saddle side of the same join. A saddle has no basin center, so the
        # block above clears the extremum; here the click resolves to the seed the
        # launch stage built from this saddle, and selecting it draws every ascent
        # branch that leaves it -- including the climbs that reach no maximum.
        # Mutually exclusive with the maximum selection, which the block above just
        # cleared (select_basin_center(None) resets this too, so guard the order:
        # set the saddle AFTER the basin resolution, and clear it when the CP is
        # not a saddle).
        seed_id = saddle_seed_id_for_cp(cp_item, runtime_seed_ids)
        if seed_id is not None:
            select_saddle(seed_id)

        state.highlighted_cluster_id = cluster_id_for_cp(
            cp_item, _state_list(state.clusters_list, "clusters_list")
        )
        render_window.Render()
        request_view_update()

    def select_cluster(cluster_item: dict[str, Any] | None) -> None:
        state.selected_cluster = cluster_item
        # A row click highlights itself; the id is kept in its own key so a CP
        # glyph click can light the same row without opening this inspector.
        state.highlighted_cluster_id = (
            cluster_item.get("id") if isinstance(cluster_item, dict) else None
        )
        if cluster_item is None:
            cluster_members_pts.Reset()
            cluster_members_poly.SetPoints(cluster_members_pts)
            cluster_members_poly.Modified()
            cluster_members_actor.SetVisibility(False)
            highlight_actor.SetVisibility(False)
        else:
            c_pos = cluster_item["centroid"]
            highlight_src.SetRadius(
                max(float(cluster_item.get("spatial_diameter", 0.08)) * 0.75, 0.08)
            )
            highlight_src.SetCenter(c_pos[0], c_pos[1], c_pos[2])
            highlight_src.Update()
            highlight_actor.SetVisibility(True)

            # Highlight all individual member CPs in cyan rings
            cluster_members_pts.Reset()
            for mem in cluster_item.get("members", []):
                m_pos = mem["position"]
                cluster_members_pts.InsertNextPoint(m_pos[0], m_pos[1], m_pos[2])
            cluster_members_poly.SetPoints(cluster_members_pts)
            cluster_members_poly.Modified()
            cluster_members_actor.SetVisibility(
                len(cluster_item.get("members", [])) > 0
            )

        # The picker tests cluster centroids before CP glyphs, so clicking a
        # maximum usually lands here, not on select_cp. Resolve the extremum the
        # set IS so the Extrema row lights up and, with the overlay on, its
        # saddle arcs appear. A saddle cluster resolves to None and clears it.
        matched_bc_id = basin_center_id_for_cluster(
            cluster_item, _state_list(state.basin_centers_list, "basin_centers_list")
        )
        current_bc_id = (
            state.selected_basin_center.get("id")
            if isinstance(state.selected_basin_center, dict)
            else None
        )
        if matched_bc_id != current_bc_id:
            matched_bc = (
                next(
                    (
                        bc
                        for bc in _state_list(
                            state.basin_centers_list, "basin_centers_list"
                        )
                        if bc.get("id") == matched_bc_id
                    ),
                    None,
                )
                if matched_bc_id is not None
                else None
            )
            select_basin_center(matched_bc)

        # The saddle side, mirroring select_cp: the picker lands here for a saddle
        # glyph, so the ascent branches must resolve from the cluster too. Only
        # when the cluster is NOT an extremum (matched_bc_id is None) -- a maximum
        # cluster has just selected its basin center, and the two views are
        # mutually exclusive.
        if matched_bc_id is None:
            seed_id = saddle_seed_id_for_cluster(cluster_item, runtime_seed_ids)
            if seed_id is not None:
                select_saddle(seed_id)

        render_window.Render()
        request_view_update()

    def select_catastrophe(cat_item: dict[str, Any] | None) -> None:
        state.selected_catastrophe = cat_item
        if cat_item is None:
            highlight_actor.SetVisibility(False)
        else:
            c_pos = cat_item["centroid"]
            highlight_src.SetRadius(
                max(float(cat_item.get("angular_radius_deg", 5.0)) * 0.02, 0.12)
            )
            highlight_src.SetCenter(c_pos[0], c_pos[1], c_pos[2])
            highlight_src.Update()
            highlight_actor.SetVisibility(True)
        render_window.Render()
        request_view_update()

    def _emit_max_arcs(
        basin_id: str | None = None,
        saddle_id: str | None = None,
        basin_arcs: list[MaxConnection] | None = None,
    ) -> None:
        """Fill the arc actors with the connections of one maximum, saddle, or basin.

        A geodesic connection draws in gold, a gradient-traced one in cyan. The
        geometry is the same pipeline -- both are polylines lifted 2% off the
        sphere -- so the split is by ``conn.method`` alone, and it is what lets the
        operator see, at a glance, which connectors the straight ray resolved and
        which the field climb had to finish.

        Selecting the SADDLE is the other half of the view. A maximum's table shows
        the branches that ARRIVE at it; a saddle's shows every ascent branch that
        LEAVES it, including the ones that reach nothing. A stalled climb draws the
        ridge line to the highest point it found and stops there, which is the only
        way to SEE that the gradient and the topology disagree: from the maximum's
        side such a branch is invisible, because it has no maximum to select.

        Args:
            basin_id: A selected maximum's id, drawing the branches that claim it.
            saddle_id: A selected saddle's seed id, drawing every branch that
                launches from it. At most one of the two is given; a minimum (or
                neither) draws nothing.
            basin_arcs: Ordered list of MaxConnection objects forming a basin
                boundary. When provided, only these arcs are rendered (overrides
                basin_id and saddle_id).
        """
        rows: list[dict[str, Any]] = []
        probed: list[MaxConnection] = []
        traced_by_key = {
            (c.saddle_id, c.branch_index): c for c in runtime_traced_connections
        }
        # (points, cells) per method, so the two actors can be filled in one pass.
        groups: dict[str, tuple[vtkPoints, vtkCellArray]] = {
            "geodesic": (vtkPoints(), vtkCellArray()),
            "gradient": (vtkPoints(), vtkCellArray()),
            # The ray's straight connector beside a stub the trace left unfinished.
            # A third group rather than a property of the other two, because the
            # traced path is still drawn in full when the ray is kept: the stub is
            # what the field found, the dim geodesic is what the ray proposed.
            "dim": (vtkPoints(), vtkCellArray()),
        }
        # Determine connections to render: basin_arcs override basin_id/saddle_id
        render_connections: list[MaxConnection] = []
        if basin_arcs is not None:
            render_connections = basin_arcs
        elif basin_id is not None or saddle_id is not None:
            render_connections = runtime_max_connections

        if render_connections:
            for conn in render_connections:
                # Skip filtering when rendering basin_arcs; filter by ID only for
                # basin_id and saddle_id modes
                if basin_arcs is None:
                    if basin_id is not None:
                        if conn.max_id != basin_id:
                            continue
                    elif conn.saddle_id != saddle_id:
                        continue
                # A stalled climb has no max_id and no connector in the old sense,
                # but it carries the path it travelled: draw it. This is the fix for
                # "MC18 remains incomplete" -- the branch WAS resolved by the
                # gradient, it just ends on a point that is not a maximum.
                if len(conn.arc_points) < 2:
                    continue
                pts, cells = groups.get(conn.method, groups["geodesic"])
                _append_lifted_arc(pts, cells, conn.arc_points, session.center)
                # The ray's straight connector is kept whenever the trace did NOT
                # arrive, which is two different facts: a path the field refused to
                # carry (stalled, out of budget) and a branch the trace never ran.
                # Either way the straight connector is still the only claim, so it is
                # shown -- dim, because it is the ray's hypothesis and not the field's
                # answer. A branch the trace carried nowhere else draws both, and the
                # operator sees exactly how far apart the two are.
                if conn.geodesic_points:
                    dim_pts, dim_cells = groups["dim"]
                    _append_lifted_arc(
                        dim_pts, dim_cells, conn.geodesic_points, session.center
                    )
                rows.append(
                    {
                        "saddle_id": conn.saddle_id,
                        "branch_index": conn.branch_index,
                        "max_id": conn.max_id,
                        "status": conn.status,
                        "cross_track_deg": conn.cross_track_deg,
                        "along_track_deg": conn.along_track_deg,
                        "separation_deg": conn.separation_deg,
                        "mutual": conn.mutual,
                        "verified": conn.verified,
                        "method": conn.method,
                        "failure_gate": conn.failure_gate,
                        "stall_point": conn.stall_point,
                        "transited_ids": list(conn.transited_ids),
                        "completed_leg_deg": conn.completed_leg_deg,
                        "refined": conn.refined,
                        "refine_max_shift_deg": conn.refine_max_shift_deg,
                        "n_corners": conn.n_corners,
                        "gradified": conn.gradified,
                        "gradify_nodes": conn.gradify_nodes,
                        "gradify_moved": conn.gradify_moved,
                        "gradify_carried": conn.gradify_carried,
                        "gradify_pinned": conn.gradify_pinned,
                        "gradify_median_offset_pitch": conn.gradify_median_offset_pitch,
                        "gradify_residual_pitch": conn.gradify_residual_pitch,
                        "gradify_status": conn.gradify_status,
                        # The trace's own bookkeeping. ``traced``/``trace_status``
                        # are what the card aggregates; ``ray_predicted_id`` is kept
                        # beside ``max_id`` so a disagreement is attributable in the
                        # drawer instead of only in a count; ``n_geodesic_points``
                        # says the dim polyline beside this row is the ray's, and
                        # how coarse it is.
                        "traced": conn.traced,
                        "trace_status": conn.trace_status,
                        "ray_predicted_id": conn.ray_predicted_id,
                        "n_geodesic_points": len(conn.geodesic_points),
                    }
                )
                if conn.method == "gradient":
                    # The probe measures the ASCENT, so it is handed the traced
                    # record, not the smoothed one it is drawn beside. When the
                    # post-pass is off the two tables are the same object.
                    probed.append(
                        traced_by_key.get((conn.saddle_id, conn.branch_index), conn)
                    )
                elif conn.gradified:
                    # A GRADIFIED arc is probed as drawn, and that is the point: the
                    # probe's own criterion bent it, so the ticks it draws beside this
                    # path ARE the certification -- a short tick means the node reached
                    # the crest, a long one says the bend did not take. Handing it the
                    # pre-gradification geodesic would measure the disease, not the
                    # cure, and the card's probe median would never move when the
                    # operator flipped the switch.
                    probed.append(conn)

        show = bool(state.show_max_saddle_arcs)
        for (
            poly,
            actor,
        ), (pts, cells) in zip(
            (
                (max_arc_poly, max_arc_actor),
                (gradient_arc_poly, gradient_arc_actor),
                (geodesic_arc_poly, geodesic_arc_actor),
            ),
            (groups["geodesic"], groups["gradient"], groups["dim"]),
        ):
            poly.SetPoints(pts)
            poly.SetLines(cells)
            poly.Modified()
            actor.SetVisibility(show and cells.GetNumberOfCells() > 0)

        # The ridge probe. Drawn only for the connectors on screen, so the cost is
        # one disc fit per sample on a handful of paths, and Pd_20K (928 branches,
        # 0 gradient) pays nothing. The traced path above is NOT modified: these are
        # marks beside it, so the operator can judge where the field's ridge lies
        # before any refinement is rebuilt on the answer.
        probe_on = show and bool(state.probe_ridge_points)
        knot_pts = vtkPoints()
        probe_pts = vtkPoints()
        refuse_pts = vtkPoints()
        tick_pts = vtkPoints()
        tick_cells = vtkCellArray()
        probe_rows: list[dict[str, Any]] = []
        if probe_on and probed:
            # The field name is a trame control and may be unset; GetArray takes a
            # str, and an empty name yields None, which the guard below already
            # treats as "no probe".
            field_name = str(state.selected_field) if state.selected_field else ""
            arr = session.sphere_poly.GetPointData().GetArray(field_name)
            if arr is not None:
                # vtk_to_numpy's signature admits uint8; probe_gradient_ridge is
                # built on float64. np.asarray narrows honestly (see update_topology).
                f_vals: npt.NDArray[np.float64] = np.asarray(
                    numpy_support.vtk_to_numpy(arr), dtype=np.float64
                )
                by_key = {(r["saddle_id"], r["branch_index"]): r for r in rows}
                for conn in probed:
                    probe = probe_gradient_ridge(
                        conn.arc_points,
                        session.pts_np,
                        f_vals,
                        session.sphere_radius,
                        session.delta_theta_rad,
                        center=session.center,
                        find_k_nearest=session.locator,
                    )
                    for pos in probe.knot_positions_world:
                        lifted = to_global(
                            radial_offset(to_local(pos, session.center), 1.022),
                            session.center,
                        )
                        knot_pts.InsertNextPoint(*lifted)
                    for sample in probe.samples:
                        # Both endpoints of a tick are centred unit radials scaled
                        # to R; the lift keeps them on the arc's 1.022 shell so the
                        # tick lies in the same plane as the path it measures.
                        su = sample.from_unit
                        from_pos = (
                            float(su[0]) * session.sphere_radius,
                            float(su[1]) * session.sphere_radius,
                            float(su[2]) * session.sphere_radius,
                        )
                        from_lift = to_global(
                            radial_offset(from_pos, 1.022), session.center
                        )
                        if not sample.point.accepted:
                            refuse_pts.InsertNextPoint(*from_lift)
                            continue
                        ru = sample.point.position_unit
                        to_pos = (
                            float(ru[0]) * session.sphere_radius,
                            float(ru[1]) * session.sphere_radius,
                            float(ru[2]) * session.sphere_radius,
                        )
                        to_lift = to_global(
                            radial_offset(to_pos, 1.022), session.center
                        )
                        probe_pts.InsertNextPoint(*to_lift)
                        base = tick_pts.GetNumberOfPoints()
                        tick_pts.InsertNextPoint(*from_lift)
                        tick_pts.InsertNextPoint(*to_lift)
                        tick_cells.InsertNextCell(2)
                        tick_cells.InsertCellPoint(base)
                        tick_cells.InsertCellPoint(base + 1)
                    row = by_key.get((conn.saddle_id, conn.branch_index))
                    if row is not None:
                        row["n_knots"] = len(probe.knot_positions_world)
                        row["n_probe"] = probe.n_accepted
                        row["probe_offset_pitch"] = probe.median_offset_pitch
                        row["probe_refused"] = len(probe.samples) - probe.n_accepted
                    # Counted from the probe, not from the table row, so a
                    # connector whose row is missing from by_key still lands in the
                    # aggregate. The drawer's scope is the set it draws; the saved
                    # number is the set that was measured.
                    probe_rows.append(
                        {
                            "n_knots": len(probe.knot_positions_world),
                            "n_probe": probe.n_accepted,
                            "probe_offset_pitch": probe.median_offset_pitch,
                            "probe_refused": len(probe.samples) - probe.n_accepted,
                        }
                    )
        ridge_knot_poly.SetPoints(knot_pts)
        ridge_knot_poly.Modified()
        ridge_knot_actor.SetVisibility(probe_on and knot_pts.GetNumberOfPoints() > 0)
        ridge_probe_poly.SetPoints(probe_pts)
        ridge_probe_poly.Modified()
        ridge_probe_actor.SetVisibility(probe_on and probe_pts.GetNumberOfPoints() > 0)
        ridge_refuse_poly.SetPoints(refuse_pts)
        ridge_refuse_poly.Modified()
        ridge_refuse_actor.SetVisibility(
            probe_on and refuse_pts.GetNumberOfPoints() > 0
        )
        ridge_tick_poly.SetPoints(tick_pts)
        ridge_tick_poly.SetLines(tick_cells)
        ridge_tick_poly.Modified()
        ridge_tick_actor.SetVisibility(probe_on and tick_cells.GetNumberOfCells() > 0)
        state.ridge_probe_stats = make_ridge_probe_stats(
            probe_rows,
            on=probe_on,
            basin_id=basin_id,
            saddle_id=saddle_id,
        )
        # Flattened for the drawer table: which arcs are on screen is a property
        # of the selection, so the list travels with the geometry that draws it.
        state.max_arcs_list = rows

    def _emit_vertex_arcs(saddle_id: str | None) -> None:
        """Draw the basin vertex arcs of one saddle.

        Basin Step 4. A vertex arc runs from the saddle centre to the extremum
        one of its launch branches designates: a maximum for each ascent
        branch, a minimum for each descent branch. The arcs exist ONLY for the
        selected saddle -- the same selection-scoped contract as the Step 3
        overlay, because the operator's question ("what is this saddle a vertex
        OF?") is asked by clicking it.

        Three actors, because the three verdicts mean different things: a
        resolved hill vertex (lime), a resolved valley vertex (violet), and an
        AMBIGUOUS vertex the rule tied on distance and could not separate by
        aim (dim white). A guessed vertex is drawn, because hiding it would
        make the rule's uncertainty invisible; it is drawn dim, because it must
        not pass for a resolved one.

        Args:
            saddle_id: The selected saddle's seed id; None draws nothing.
        """
        groups: dict[str, tuple[vtkPoints, vtkCellArray]] = {
            "maximum": (vtkPoints(), vtkCellArray()),
            "minimum": (vtkPoints(), vtkCellArray()),
            "ambiguous": (vtkPoints(), vtkCellArray()),
        }
        rows: list[dict[str, Any]] = []
        if saddle_id is not None:
            for v in runtime_vertex_targets:
                if v.saddle_id != saddle_id or not v.arc_points:
                    continue
                # The AMBIGUOUS verdict owns its own actor, whatever polarity it
                # targets: the uncertainty is the fact being drawn.
                key = "ambiguous" if v.status == "ambiguous" else v.polarity
                pts, cells = groups[key]
                _append_lifted_arc(pts, cells, v.arc_points, session.center)
                rows.append(vertex_target_to_state_dict(v))

        show = bool(state.show_basin_vertices)
        for (poly, actor), key in zip(
            (
                (vertex_max_poly, vertex_max_actor),
                (vertex_min_poly, vertex_min_actor),
                (vertex_ambig_poly, vertex_ambig_actor),
            ),
            ("maximum", "minimum", "ambiguous"),
        ):
            pts, cells = groups[key]
            poly.SetPoints(pts)
            poly.SetLines(cells)
            poly.Modified()
            actor.SetVisibility(show and cells.GetNumberOfCells() > 0)

        # The drawer table shows the SELECTION's vertices, the way max_arcs_list
        # shows the selection's connectors; the full table stays in
        # state.basin_vertex_list for the card's counts and the export.
        state.basin_vertex_arcs_list = rows

    def _enclosed_cp_ids(kind: str) -> list[str]:
        """The ids of the extrema one kind of ring encloses.

        A DESCENT ring encloses a MAXIMUM and an ASCENT ring a MINIMUM -- the
        branches that make a ring are the ones that FEED the enclosed CP, so the
        polarity is always the opposite of the branch's own direction.

        Args:
            kind: ``"descent"`` or ``"ascent"``.

        Returns:
            Sorted CP ids from the visible basin-centre table.
        """
        enclosed = "maximum" if kind == "descent" else "minimum"
        return sorted(
            {
                str(c["id"])
                for c in state.basin_centers_list
                if c.get("polarity") == enclosed
            }
        )

    def _connection_loop_report(kind: str) -> ConnectionReport | None:
        """The OLD Eulerian chaining's findings, computed on demand and cached.

        This is the pre-bridging loop finder, kept for the export and the CLI:
        the Step 3 switches no longer draw it (they draw the preliminary assembly
        from :func:`_preliminary_loops`), but ``connection_loop_stats`` is still
        a recorded metric and the crossing check is still a finding about the
        matrix. The chaining is microseconds; the crossing check that gates it is
        quadratic in the branch count (~2 s on the Pd snapshot's 88 branches), so
        the cost is paid only when something asks for it, and only once per
        vertex table -- the cache is cleared where the table is rebuilt.

        Args:
            kind: ``"descent"`` (rings maxima) or ``"ascent"`` (rings minima).

        Returns:
            The report, or None when there is no vertex table to chain.
        """
        if not runtime_vertex_targets:
            return None

        def _publish(rep: ConnectionReport) -> ConnectionReport:
            """Push the findings of ``rep`` into the card, plus the coverage."""
            summary = summarize_connection_loops_report(
                rep, n_cps=len(_enclosed_cp_ids(kind))
            )
            # The completeness check the operator asked for: a connection that is
            # in no ring is named here rather than silently absent from the view.
            drawable = rep.drawable
            if drawable is not None:
                summary["coverage"] = connection_coverage(
                    runtime_vertex_targets, kind, report=drawable
                )
            # The WHOLE dict is reassigned, not one key of it mutated. trame pushes
            # a key when its value is replaced; a nested mutation of a dict already
            # in state reaches the browser only by luck -- when some later
            # top-level assignment flushes the state, which is what hid this during
            # a rebuild. A ring toggle is a basin-only change, so nothing follows
            # it, and the card would keep showing "-" next to rings on screen.
            state.connection_loop_stats = {**state.connection_loop_stats, kind: summary}
            return rep

        cached = runtime_connection_loops.get(kind)
        if cached is not None:
            # Same reason as the refinement: the stats describe the rings being
            # drawn, so a warm cache must be able to re-state them.
            return _publish(cached)
        cp_ids = _enclosed_cp_ids(kind)
        report = check_connections(runtime_vertex_targets, kind, cp_ids=cp_ids)
        runtime_connection_loops[kind] = report
        return _publish(report)

    def _preliminary_loops(kind: str) -> LoopAssembly | None:
        """The Step 3 preliminary rings of one kind, assembled and cached.

        The rings are ASSEMBLED from the vertex-target table by the bridging
        rule in :mod:`gba_topology2.src.preliminary_loops`: a ring around an
        extremum is the alternating cycle of its saddles and the opposite-kind
        CPs that bridge them. No Eulerian search over a mixed saddle/extremum
        graph, no completion chord, no crossing gate -- the operator's rule is
        that a connection has a saddle at one end, and the ring is what those
        connections make.

        Args:
            kind: ``"descent"`` (rings maxima) or ``"ascent"`` (rings minima).

        Returns:
            The assembly, or None when there is no vertex table to assemble.
        """
        if not runtime_vertex_targets:
            return None
        cached = runtime_preliminary_loops.get(kind)
        if cached is not None:
            return cached
        assembly = assemble_preliminary_loops(
            runtime_vertex_targets, kind, cp_ids=_enclosed_cp_ids(kind)
        )
        runtime_preliminary_loops[kind] = assembly
        n_connections = sum(
            1
            for v in runtime_vertex_targets
            if str(getattr(v, "kind", "")) == kind and v.target_id
        )
        state.preliminary_loop_stats = {
            **state.preliminary_loop_stats,
            kind: summarize_preliminary_loops(assembly, n_connections=n_connections),
        }
        return assembly

    def _all_connection_arcs(
        kind: str,
    ) -> list[tuple[str, list[tuple[float, float, float]]]]:
        """Every connection of one polarity, as the arc that draws it.

        The set the "show all ... connections" switch is asked for: one entry per
        ``(saddle, branch)`` of this polarity, using the SAME arc geometry the rings
        are chained from, so a connection that is part of a ring lies exactly under
        it and only the orphans show as faint lines.

        Returns:
            ``(edge_id, points)`` pairs, empty without a vertex table.
        """
        if not runtime_vertex_targets:
            return []
        return [
            (edge.edge_id, list(edge.arc_points))
            for edge in connection_edges(runtime_vertex_targets, kind)
            if len(edge.arc_points) >= 2
        ]

    def _emit_connection_loops() -> None:
        """Draw the Step 3 connections and the preliminary rings assembled from them.

        Three layers per polarity, on three pairs of actors:

        * the whole set of connections of the polarity, faint, on the show-all
          switch -- the vertex-target table itself, one arc per saddle branch,
          with a saddle at one end. Nothing else is drawn on this layer: no
          chaining, no completion chord, no crossing gate;
        * the preliminary rings, bright, assembled from those connections by the
          bridging rule (see :mod:`gba_topology2.src.preliminary_loops`);
        * the rings that did NOT close, in a desaturated hue, so an open walk is
          visible as one instead of being closed with a chord the field never
          supplied.

        A ring is drawn in the hue of the CP it ENCLOSES, so a maximum's ring --
        built from the DESCENT arcs, drawn violet -- is gold, and the two are told
        apart at a glance.

        Selection-scoped rings are drawn only when a CP is selected; with nothing
        on screen the selected switches draw nothing rather than everything.
        """
        for spec in (
            (
                "descent",
                loop_max_poly,
                loop_max_actor,
                loop_done_max_poly,
                loop_done_max_actor,
                conn_all_max_poly,
                conn_all_max_actor,
                "show_all_max_connection_loops",
                "show_connection_loops_for_selected_maximum",
                state.selected_maximum_id,
            ),
            (
                "ascent",
                loop_min_poly,
                loop_min_actor,
                loop_done_min_poly,
                loop_done_min_actor,
                conn_all_min_poly,
                conn_all_min_actor,
                "show_all_min_connection_loops",
                "show_connection_loops_for_selected_minimum",
                state.selected_minimum_id,
            ),
        ):
            (
                kind,
                poly,
                actor,
                done_poly,
                done_actor,
                all_poly,
                all_actor,
                all_key,
                sel_key,
                sel_id,
            ) = spec
            pts, cells = vtkPoints(), vtkCellArray()
            done_pts, done_cells = vtkPoints(), vtkCellArray()
            all_pts, all_cells = vtkPoints(), vtkCellArray()
            show_all = bool(getattr(state, all_key))
            show_sel = bool(getattr(state, sel_key))
            if show_all:
                for _edge_id, arc in _all_connection_arcs(kind):
                    _append_lifted_arc(all_pts, all_cells, arc, session.center)
            if show_all or show_sel:
                assembly = _preliminary_loops(kind)
                if assembly is not None:
                    for loop in assembly.loops:
                        if not show_all and loop.enclosed_id != sel_id:
                            continue
                        _append_lifted_arc(pts, cells, loop.points, session.center)
                    for walk in assembly.open_walks:
                        if not show_all and walk.enclosed_id != sel_id:
                            continue
                        _append_lifted_arc(
                            done_pts, done_cells, walk.points, session.center
                        )
            for poly_obj, pts_obj, cells_obj, actor_obj in (
                (poly, pts, cells, actor),
                (done_poly, done_pts, done_cells, done_actor),
                (all_poly, all_pts, all_cells, all_actor),
            ):
                n = cells_obj.GetNumberOfCells()
                actor_obj.SetVisibility(n > 0)
                if n > 0:
                    poly_obj.SetPoints(pts_obj)
                    poly_obj.SetLines(cells_obj)
                    poly_obj.Modified()

    def _branch_count(kind: str) -> int:
        """How many branches of one kind the current vertex table carries."""
        return sum(
            1 for v in runtime_vertex_targets if str(getattr(v, "kind", "")) == kind
        )

    def _refined_connections(kind: str) -> list[RefinedConnection]:
        """The Step 4 refinement of one boundary group, computed on demand.

        Tracing is the expensive step in the whole drawer: a field sample every
        mesh pitch, on both legs, of every branch. So it is lazy and cached like
        the loops -- paid the first time a refine toggle is on, reused until the
        vertex table is rebuilt, which is where the cache is cleared.

        Args:
            kind: ``"descent"`` (a maximum's boundary) or ``"ascent"`` (a
                minimum's).

        Returns:
            The refined connections, empty when there is no vertex table or the
            refinement inputs were never staged.
        """

        def _publish(paths: list[RefinedConnection], n_branches: int) -> None:
            """Push the verdicts of ``paths`` into the Step 4 card.

            The summary plus the MATRIX COVERAGE. Step 3 checks its rings against
            the connection matrix; Step 4 asks the field for each matrix connection
            and can be refused, so its view can be a strict subset of the graph the
            "show all connections" toggle just drew in full. Coverage names the
            refused connections instead of leaving the operator to count holes.
            """
            summary = summarize_boundary_refinement(paths, n_branches=n_branches)
            summary["coverage"] = refinement_coverage(
                paths, edges=connection_edges(runtime_vertex_targets, kind)
            )
            # Reassigned, not mutated -- see _connection_loop_report.
            state.connection_refine_stats = {
                **state.connection_refine_stats,
                kind: summary,
            }

        if not runtime_vertex_targets:
            return []
        inputs = runtime_refine_inputs
        f_vals = inputs.get("f_vals")
        if f_vals is None:
            return []
        cached = runtime_connection_refined.get(kind)
        if cached is not None:
            # The summary is written on a cache HIT too. It describes the paths
            # being drawn, so a warm cache must never leave the card showing "-"
            # next to a boundary that is on screen -- and the rebuild clears the
            # stats, which is exactly the state a warm cache outlives.
            _publish(cached, _branch_count(kind))
            return cached
        branches = [
            v for v in runtime_vertex_targets if str(getattr(v, "kind", "")) == kind
        ]
        refined = refine_boundary_connections(
            branches,
            positions_by_id=inputs.get("positions", {}),
            mesh_pts=session.pts_np,
            f_vals=f_vals,
            sphere_radius=session.sphere_radius,
            delta_theta_mesh_rad=session.delta_theta_rad,
            center=session.center,
            find_k_nearest=session.locator,
            ports=inputs.get("ports"),
            radii_by_id=inputs.get("radii"),
            kinds=(kind,),
        )
        runtime_connection_refined[kind] = refined
        _publish(refined, len(branches))
        return refined

    def _smoothed_connections(
        kind: str, refined: list[RefinedConnection]
    ) -> list[SmoothedConnection]:
        """Refinement level 2: the smooth curve through each level-1 path's nodes.

        Level 1 answers "where does the gradient go?" and its polyline carries
        everything the integrator carried -- the sawtooth of a wide flat ridge, the
        kink where a leg hands over to its closing arc. Level 2 answers "what is the
        shape of this connection?": it takes the nodes that say where the connection
        GOES (evenly spaced along the arc, at the CENTRE of every excision region it
        transits with brackets a pitch or two outside, and bracketing every kink)
        and replaces everything between them with one smooth spherical curve.

        It consumes level 1's output, so a level-2 switch with its level-1 switch
        off has nothing to smooth and draws nothing. Smoothing is pure geometry --
        no field sampling -- so unlike level 1 it is cheap, and it is cached only so
        the card's numbers survive a redraw.

        Args:
            kind: ``"descent"`` (a maximum's boundary) or ``"ascent"`` (a minimum's).
            refined: The group's level-1 paths, in the order to return in.

        Returns:
            One smoothed curve per input path, on centred unit radials.
        """
        inputs = runtime_refine_inputs
        cached = runtime_connection_smoothed.get(kind)
        if cached is not None and len(cached) == len(refined):
            state.connection_smooth_stats = {
                **state.connection_smooth_stats,
                kind: summarize_boundary_smoothing(cached),
            }
            return cached
        smoothed = smooth_boundary_connections(
            [list(c.points) for c in refined],
            inputs.get("positions", {}),
            inputs.get("radii", {}),
            session.delta_theta_rad,
            endpoint_ids=[(c.saddle_id, c.target_id) for c in refined],
            center=session.center,
        )
        runtime_connection_smoothed[kind] = smoothed
        state.connection_smooth_stats = {
            **state.connection_smooth_stats,
            kind: summarize_boundary_smoothing(smoothed),
        }
        return smoothed

    def _boundary_edge_ids(kind: str, enclosed_id: Any) -> set[str]:
        """The connections that make up the ring around one CP.

        Args:
            kind: ``"descent"`` (rings maxima) or ``"ascent"`` (rings minima).
            enclosed_id: The CP on screen, whose ring is wanted.

        Returns:
            The edge labels of that CP's preliminary ring, empty when nothing is
            selected, no ring closed, or the CP is not on the tiling.
        """
        if enclosed_id is None:
            return set()
        assembly = _preliminary_loops(kind)
        if assembly is None:
            return set()
        return {
            eid
            for loop in assembly.loops
            if loop.enclosed_id == enclosed_id
            for eid in loop.edge_ids
        }

    def _emit_refined_connections() -> None:
        """Draw the Step 4 refined connections of one boundary group.

        Four switches, two actors, the same shape as the loops. A maximum's
        boundary is made of DESCENT connections and a minimum's of ASCENT ones,
        and the groups are refined separately because on a real dataset they
        behave completely differently -- on the Pd test snapshot every ascent
        connection is a straight great arc (its launch seed aims at its minimum to
        within 0.02 degrees, so the gate leaves it alone) while every descent
        connection is curved and has to be traced.

        "Selected" narrows the DRAWING to the boundary of the CP on screen, which
        is the Step 3 RING around it -- the refined paths are the same connections
        the ring is chained from, so the ring's edge list is what "its boundary"
        means. The refinement itself always covers the whole group: the gate and
        the trace depend only on a branch and its field, so refining a subset would
        give the same paths and a table that does not describe what is on screen.

        A refined path is drawn in the hue of the CP it bounds -- magenta for a
        maximum, green for a minimum -- and the great-circle FALLBACKS can be
        switched off, which is how the operator sees exactly which connections the
        field refused to trace.

        A fallback is ``is_geodesic_fallback``, NOT ``method == "geodesic"``. A
        connection whose launch seed already aims at its target passes the gate and
        is drawn as a great circle on purpose, and on a well-tuned topology that is
        often the entire minimum boundary -- every ascent seed aims at its minimum.
        Filtering on the method hid those gate-passed rows together with the real
        failures, so "Refine Minimum Boundaries" drew nothing at all on
        Pd_5k_rotated_system, where the loops are correct and every ascent
        connection is a gate-passed arc. The boundary is then invisible even though
        the refinement ran and reported it.

        The highest ENABLED level is what gets drawn, and it REPLACES the lower one.
        Two lines through the same boundary would be two boundaries on screen, and
        the operator's question is "what is this boundary", not "show me every
        approximation of it". So turning on level 2 over a level-1 boundary swaps
        the line in place, and the level-1 switch stays the gate that produces the
        polyline level 2 smooths.
        """
        # Accumulated across both polarities: one gold actor, two groups.
        fb_pts, fb_cells = vtkPoints(), vtkCellArray()
        # VIEW WEDGE: the wedge pin. A basin isolated in wedge mode is the
        # wedge viewer's working image, not a transient highlight, so its
        # refined boundary is drawn from the PINNED extremum and survives every
        # later click; the scene selection is free to move underneath it. With
        # no pin (basin mode, or after "Show all") the emit falls back to the
        # viewer's own selection, exactly as before.
        wedge_pin = WedgeSelection.from_dict(state.wedge_selection)
        pin_max = wedge_pin_for_selection(wedge_pin, "maximum")
        pin_min = wedge_pin_for_selection(wedge_pin, "minimum")
        for kind, poly, actor, all_key, sel_key, sel_id, l2_key in (
            (
                "descent",
                refine_max_poly,
                refine_max_actor,
                "refine_max_boundary",
                "show_refined_for_selected_maximum",
                pin_max or state.selected_maximum_id,
                "refine_max_boundary_l2",
            ),
            (
                "ascent",
                refine_min_poly,
                refine_min_actor,
                "refine_min_boundary",
                "show_refined_for_selected_minimum",
                pin_min or state.selected_minimum_id,
                "refine_min_boundary_l2",
            ),
        ):
            pts, cells = vtkPoints(), vtkCellArray()
            show_all = bool(getattr(state, all_key))
            show_sel = bool(getattr(state, sel_key))
            if show_all or show_sel:
                wanted = None if show_all else _boundary_edge_ids(kind, sel_id)
                refined = _refined_connections(kind)
                # Level 2 needs level 1: it smooths the traced polyline, and a
                # gate-passed great circle is already smooth. It applies to the
                # whole group, so "show for selected" narrows the DRAWING exactly
                # as it does at level 1.
                #
                # Zipped by position, not keyed by label: a SmoothedConnection is
                # one per input path in the input order, and it carries no identity
                # of its own -- the smoothing is geometry and knows nothing about
                # saddles.
                if bool(getattr(state, l2_key)):
                    smoothed = _smoothed_connections(kind, refined)
                    # path_unit is a UNIT radial; a level-1 path is a world point at
                    # radius R. Scaling by R is what puts the smoothed curve on the
                    # same shell as the boundary it replaces -- without it the arc
                    # sits on a radius-1 sphere around the nucleus, i.e. inside the
                    # molecule, and "turning on level 2 makes the boundary vanish".
                    curves: Sequence[Sequence[Sequence[float]]] = [
                        to_global_array(
                            s.path_unit * session.sphere_radius, session.center
                        ).tolist()
                        for s in smoothed
                    ]
                    # Level 2 improves a segment the FIELD carried. A segment that
                    # is the connector at level 1 is the connector at level 2 as
                    # well -- smoothing a great circle cannot invent a separatrix
                    # the field refused -- so it keeps its level-1 points and stays
                    # gold. Taking the smoothed curve for those rows is what made
                    # level 2 look like a different, and no better, boundary.
                    curves = [
                        c.points
                        if boundary_segment_source(c) == SEGMENT_CONNECTOR
                        else pt
                        for c, pt in zip(refined, curves)
                    ]
                else:
                    curves = [c.points for c in refined]
                for conn, points in zip(refined, curves):
                    if wanted is not None and conn.label not in wanted:
                        continue
                    # EVERY connection is drawn: the boundary is complete by
                    # construction, because it is the connection matrix and the
                    # matrix has no holes. The hue says who drew the segment.
                    #   group hue -- the field carried it (traced, or met)
                    #   gold       -- the CONNECTOR stands in: the seed aimed true
                    #                 and the great circle IS the connection, or
                    #                 the field refused and a great circle is the
                    #                 best available link.
                    # The switch that used to `continue` past the refusals is what
                    # produced "the refined basin boundaries are incomplete": the
                    # segments were deleted, not degraded.
                    # The switch MARKS the unrefined segments, it never removes
                    # them. Off, a connector segment is drawn in the group's own
                    # hue -- the boundary is still whole, it is simply not
                    # annotated. A snapshot that saved the switch OFF (every
                    # snapshot taken before this change did) must not be able to
                    # reproduce the reported defect: "I need a full boundary."
                    target = (
                        (fb_pts, fb_cells)
                        if boundary_segment_source(conn) == SEGMENT_CONNECTOR
                        and bool(state.show_refined_geodesic_fallbacks)
                        else (pts, cells)
                    )
                    _append_lifted_arc(*target, points, session.center)
            actor.SetVisibility(cells.GetNumberOfCells() > 0)
            if cells.GetNumberOfCells() > 0:
                poly.SetPoints(pts)
                poly.SetLines(cells)
                poly.Modified()
        # Published ONCE, after both groups: one gold actor, and the ascent pass
        # must not erase the descent group's connector segments. The switch is
        # already applied at routing time (an unmarked segment went to the group
        # actor), so this only publishes what it was given.
        n_connector = fb_cells.GetNumberOfCells()
        refine_connector_actor.SetVisibility(n_connector > 0)
        if n_connector > 0:
            refine_connector_poly.SetPoints(fb_pts)
            refine_connector_poly.SetLines(fb_cells)
            refine_connector_poly.Modified()

    def _emit_wedge_seeds() -> None:
        """Draw the Step 2 seed skeleton of the pinned wedge basin.

        The wedge viewer's second step: seeds spaced ``wedge_seed_spacing_deg``
        degrees apart along the PINNED basin's boundary, stepped one mesh
        spacing inward and capped-smoothed (see
        :func:`gba_topology2.src.wedge_seeds.generate_seeds_by_angle`). The
        boundary itself is already on screen -- the pin's refined boundary is
        the wedge viewer's working image -- so this draws only the inner curve
        and the seed glyphs, in the wedge_scene colours.

        The ring comes from the same report the refined emit reads: a maximum's
        boundary is a DESCENT loop, a minimum's an ASCENT one, and the loop
        that encloses the pinned CP is the boundary. Its ``points`` are the
        world-frame polyline with the closing arc implied (last point joins
        the first), the convention ``generate_seeds_by_angle`` takes.

        The seeds are generated from the boundary the operator SEES, not from
        the Step 3 ring: where the refinement (level 1, and level 2 when that
        switch is on) has replaced a ring segment with a traced or smoothed
        curve, the seed ring follows the curve. Seeding from the raw ring is
        what displaced one section of the skeleton by many mesh spacings on
        arwen MAX_784 -- the field-traced boundary curves away from the ring
        there, and the seeds kept the old line. The chain below rebuilds the
        drawn boundary from the same per-connection curves
        :meth:`_emit_refined_connections` draws, in the ring's walk order; a
        boundary with no refined curves at all falls back to the ring.

        Everything is conditional on the pin: no pin, no seeds. A pin whose
        loop has no polyline (the report carries no arc points) leaves the
        actors hidden and says so in the status line -- a silent empty toggle
        is the failure mode this viewer has trained the operator to distrust.
        """
        wedge_seed_inner: SeedSet | None = None
        note = ""
        pin = WedgeSelection.from_dict(state.wedge_selection)
        if (
            bool(state.show_wedge_seeds)
            and is_wedge_mode(state.locator_mode)
            and pin.cp_id
        ):
            wedge_seed_inner, note = _build_wedge_seed_set(pin)
        if wedge_seed_inner is None:
            wedge_inner_actor.SetVisibility(False)
            wedge_seed_actor.SetVisibility(False)
            state.wedge_seed_status = note
            return
        # Inner curve: lifted polyline arc(s), drawn just off the sphere like
        # every other arc, so it never z-fights with the surface. The pinch
        # rule opens the curve where two boundary segments merged, so the set
        # carries arcs, not one ring: each run is its own polyline, closed
        # only when the runs form the whole (undropped) ring.
        pts_v, cells_v = vtkPoints(), vtkCellArray()
        for arc in wedge_seed_inner.inner_arc_positions():
            if arc.shape[0] < 2:
                continue
            arc_pts = arc.tolist()
            if wedge_seed_inner.inner_arcs_closed:
                arc_pts = np.vstack([arc, arc[:1]]).tolist()
            _append_lifted_arc(
                pts_v,
                cells_v,
                arc_pts,
                session.center,
                lift=1.012,
            )
        wedge_inner_poly.SetPoints(pts_v)
        wedge_inner_poly.SetLines(cells_v)
        wedge_inner_poly.Modified()
        wedge_inner_actor.SetVisibility(True)
        seed_pts = vtkPoints()
        for p in wedge_seed_inner.positions().tolist():
            seed_pts.InsertNextPoint(p[0], p[1], p[2])
        wedge_seed_poly.SetPoints(seed_pts)
        wedge_seed_actor.SetVisibility(seed_pts.GetNumberOfPoints() > 0)
        status = (
            f"{wedge_seed_inner.n_seeds} seeds, "
            f"{float(state.wedge_seed_spacing_deg):g} deg apart, "
            f"{wedge_seed_inner.offset_distance:.3f} A inside"
        )
        if wedge_seed_inner.n_seeds_dropped:
            status += f" | {wedge_seed_inner.n_seeds_dropped} dropped at pinch"
        if any("outside" in w for w in wedge_seed_inner.warnings):
            status += " | seed(s) outside boundary"
        state.wedge_seed_status = status

    def _build_wedge_seed_set(pin: WedgeSelection) -> tuple[SeedSet | None, str]:
        """Generate the pinned basin's seed skeleton (no drawing).

        The Step 3 path emit traces from the SAME seeds the Step 2 skeleton
        draws, so the generation lives here and both emits call it: a path
        bundle that used its own seed ring would silently disagree with the
        skeleton on screen. Returns the SeedSet, or a status note explaining
        why there is none (no boundary polyline, degenerate ring, rejected
        spacing) -- the caller publishes the note and hides its actors.
        """
        kind = "descent" if pin.polarity == "maximum" else "ascent"
        assembly = _preliminary_loops(kind)
        boundary: PreliminaryLoop | None = next(
            (
                loop
                for loop in (assembly.loops if assembly is not None else ())
                if loop.enclosed_id == pin.cp_id and len(loop.points) > 3
            ),
            None,
        )
        if boundary is None:
            return None, f"No boundary polyline for {pin.cp_id}."
        center = np.asarray(session.center, dtype=np.float64)

        def _seed_boundary_points(
            seed_kind: str,
            nodes: Sequence[str],
            edges: Sequence[str],
            fallback: Any,
        ) -> Sequence[Sequence[float]]:
            """The boundary polyline the operator SEES for this pin.

            The refined curves are built exactly as
            :meth:`_emit_refined_connections` builds them -- level 2
            when its switch is on (connector segments keeping their
            level-1 points), level 1 otherwise -- and chained through
            the ring's nodes. When the refinement has produced nothing
            (no vertex table, no field inputs) the Step 3 ring's own
            polyline is the boundary on screen, so it seeds the ring.
            """
            refined = _refined_connections(seed_kind)
            if not refined:
                return list(fallback.points)
            _, l2_key = refine_switch_keys(seed_kind)
            if bool(getattr(state, l2_key)):
                smoothed = _smoothed_connections(seed_kind, refined)
                curves_src: Sequence[Sequence[Sequence[float]]] = [
                    to_global_array(
                        s.path_unit * session.sphere_radius, session.center
                    ).tolist()
                    for s in smoothed
                ]
                curves_src = [
                    c.points if boundary_segment_source(c) == SEGMENT_CONNECTOR else pt
                    for c, pt in zip(refined, curves_src)
                ]
            else:
                curves_src = [c.points for c in refined]
            chained = chain_refined_boundary(
                nodes,
                edges,
                [
                    (c.label, c.saddle_id, c.target_id, pts)
                    for c, pts in zip(refined, curves_src)
                ],
            )
            return chained if len(chained) > 3 else list(fallback.points)

        pts = np.asarray(
            _seed_boundary_points(kind, boundary.node_ids, boundary.edge_ids, boundary),
            dtype=np.float64,
        )
        local = pts - center
        radius = session.sphere_radius
        unit_ring = local / np.linalg.norm(local, axis=1)[:, None]
        # The interior direction is the ring's own centroid, not the
        # enclosed CP: a boundary that carries a great-circle connector
        # has arcs whose great circle PASSES THROUGH that CP, and the
        # inward normal is undefined on such an arc. The centroid of a
        # small closed ring is strictly inside it, so it never is.
        centroid = unit_ring.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm < 1e-9:
            return None, f"Boundary of {pin.cp_id} has no interior direction."
        target_unit = centroid / norm
        spacing = radius * session.delta_theta_rad
        try:
            return (
                generate_seeds_by_angle(
                    unit_ring.tolist(),
                    target_unit.tolist(),
                    session.center,
                    radius,
                    spacing,
                    spacing_deg=float(state.wedge_seed_spacing_deg),
                    enclosed_id=str(pin.cp_id),
                    enclosed_polarity=str(pin.polarity),
                ),
                "",
            )
        except ValueError as exc:
            return None, f"Seeds rejected: {exc}"

    def _wedge_zone0_field() -> tuple[GriddedField | None, str]:
        """The Zone 0 electron-density field the wedge paths trace, cached.

        Zone 0 is the full 3D volume behind the sphere -- ~15M nodes on arwen,
        ~8 s to read -- so the field is cached by (file, array) and survives
        every topology rebuild. The array is always the electron (charge)
        density, regardless of ``state.selected_field``: only electron-density
        gradient paths have physical meaning.

        Returns:
            ``(field, "")`` on success, ``(None, note)`` when the volume has
            no usable array or the read failed.
        """
        try:
            names = runtime_zone0_names.get(session.plt_path)
            if names is None:
                names = zone0_array_names(session.plt_path)
                runtime_zone0_names[session.plt_path] = names
            array = resolve_zone0_field("", names)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            return None, f"Zone 0 unavailable: {exc}"
        key = (session.plt_path, array)
        cached = runtime_zone0_field.get(key)
        if cached is not None:
            return cached, ""
        try:
            field = load_zone0_field(session.plt_path, array)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            return None, f"Zone 0 field '{array}' failed: {exc}"
        runtime_zone0_field[key] = field
        return field, ""

    def _wedge_path_set(pin: WedgeSelection, field: GriddedField, name: str) -> PathSet:
        """The traced PathSet of one direction, from the cache or a fresh trace.

        Shared by the path emit and the surface knit so both consume the
        SAME integration: a surface knitted from paths the viewer is not
        drawing is the desync this helper exists to prevent. Seeds come
        from the same generator as the skeleton (cheap; no caching needed).
        """
        key = (
            f"{pin.cp_id}|{float(state.wedge_seed_spacing_deg):g}|{name}",
            field.name,
        )
        path_set = runtime_wedge_paths.get(key)
        if path_set is not None:
            return path_set
        seeds, _note = _build_wedge_seed_set(pin)
        if seeds is None:
            return PathSet(enclosed_id=str(pin.cp_id), field_name=field.name)
        budget = TraceBudget.for_field(field, direction=-1 if name == "outward" else 1)
        path_set = trace_gradient_paths(
            field,
            seeds.positions(),
            budget,
            enclosed_id=str(pin.cp_id),
            field_name=field.name,
        )
        runtime_wedge_paths[key] = path_set
        return path_set

    def _wedge_trim_length(path_set: PathSet) -> float:
        """The trim the wedge sliders ask for, in Angstroms from the seed.

        One rule, shared by the sheet knit and the tube bundle so the two can
        never disagree about where the fringe is: ``wedge_surface_trim_a`` of
        0 means "auto", the shortest outward path, which cuts nothing.
        """
        trim = float(state.wedge_surface_trim_a or 0.0)
        if trim > 0.0:
            return trim
        if not path_set.paths:
            return 0.0
        return min(float(p.length) for p in path_set.paths)

    def _trimmed_path_set(path_set: PathSet, trim: float) -> PathSet:
        """A copy of ``path_set`` cut at ``trim``, for drawing the tubes.

        The surface is knitted from trimmed paths, so the tubes must be too:
        an untrimmed tube pokes past the sheet's edge and the petal reads as
        a frayed bundle with a sheet inside it. The terminus moves to the cut
        point (the terminus glyphs then mark the fringe, not the volume's
        edge) while ``reason`` is kept -- the path's TRUE ending is still
        what the colour and the summary line report.
        """
        if trim <= 0.0:
            return path_set
        trimmed = []
        for path in path_set.paths:
            if len(path.points) < 2:
                trimmed.append(path)
                continue
            pts = trim_path(path.points, trim)
            if pts.shape[0] == len(path.points):
                trimmed.append(path)
                continue
            cut = (float(pts[-1, 0]), float(pts[-1, 1]), float(pts[-1, 2]))
            trimmed.append(
                replace(path, points=tuple(cut for cut in pts.tolist()), terminus=cut)
            )
        return replace(path_set, paths=tuple(trimmed))

    def _emit_wedge_paths() -> None:
        """Trace and draw the Step 3 gradient-path bundle of the pinned basin.

        One path per seed of the Step 2 skeleton, integrated through Zone 0
        of the .plt by :func:`gradient_paths.trace_gradient_paths`. The
        operator's reading of the wedge is the OUTWARD bundle: from a seed
        just inside the boundary, ``-grad rho`` leaves the basin across the
        separatrix and runs down the density to the volume's edge, sweeping
        the petal surface. ``+grad rho`` (inward) is the radial-spoke check
        the user described -- every path should fall on the nucleus -- kept
        behind the same switch's direction selector for verification.

        The paths are coloured by terminus reason (the scene builder's
        palette, via the viewer's lookup table): green paths that found a
        critical point, purple paths that left the volume, which on the
        outward bundle is the EXPECTED majority and says the wedge wall is
        open, not broken.

        "Both" draws the two bundles together: the operator's side-by-side
        view of the petal wall and the radial spokes, which is how a leaked
        seed reads (a spoke that misses the nucleus, next to a wall path that
        should not be there). The append filter merges the two scene polydatas
        -- the terminus-index arrays share names, so the lookup table colours
        each bundle by its own reasons.

        Everything is conditional on the pin and the switch. The trace is
        lazy and cached by (pin, spacing, direction, field): the first toggle
        pays the Zone 0 read and ~35 RK4 integrations, a re-toggle is free,
        and "both" reuses the two single-direction caches.
        """
        pin = WedgeSelection.from_dict(state.wedge_selection)
        direction = str(state.wedge_path_direction or "outward")
        if not (
            bool(state.show_wedge_paths)
            and is_wedge_mode(state.locator_mode)
            and pin.cp_id
        ):
            wedge_paths_actor.SetVisibility(False)
            wedge_term_actor.SetVisibility(False)
            return
        seeds, note = _build_wedge_seed_set(pin)
        if seeds is None:
            wedge_paths_actor.SetVisibility(False)
            wedge_term_actor.SetVisibility(False)
            state.wedge_path_status = note
            return
        field, note = _wedge_zone0_field()
        if field is None:
            wedge_paths_actor.SetVisibility(False)
            wedge_term_actor.SetVisibility(False)
            state.wedge_path_status = note
            return

        def _trace_one(name: str) -> Any:
            path_set = _wedge_path_set(pin, field, name)
            # Only the outward bundle is trimmed: it is the bundle the sheet
            # is knitted from, and the tubes must stop at the sheet's fringe.
            # The inward spokes run to the nucleus and have no surface.
            if name == "outward":
                path_set = _trimmed_path_set(path_set, _wedge_trim_length(path_set))
            return build_paths_scene(path_set, nucleus=session.center)

        names = ("outward", "inward") if direction == "both" else (direction,)
        scenes = [_trace_one(name) for name in names]
        if len(scenes) == 1:
            paths, terminus = scenes[0].paths, scenes[0].terminus
        else:
            paths_app = vtkAppendPolyData()
            terminus_app = vtkAppendPolyData()
            for scene in scenes:
                paths_app.AddInputData(scene.paths)
                terminus_app.AddInputData(scene.terminus)
            paths_app.Update()
            terminus_app.Update()
            paths = paths_app.GetOutput()
            terminus = terminus_app.GetOutput()
        wedge_paths_poly.DeepCopy(paths)
        wedge_paths_poly.Modified()
        wedge_term_poly.DeepCopy(terminus)
        wedge_term_poly.Modified()
        n_paths = sum(scene.n_paths for scene in scenes)
        wedge_paths_actor.SetVisibility(n_paths > 0)
        wedge_term_actor.SetVisibility(n_paths > 0)
        joined = " + ".join(scene.summary() for scene in scenes)
        state.wedge_path_status = f"{joined} | {direction} | field: {field.name}"

    def _emit_wedge_surface() -> None:
        """Knit and draw the translucent wedge sheet of the pinned basin.

        Step 4: the surface swept between adjacent OUTWARD gradient paths.
        The knit (trim -> arc-length rows -> cyclic quad mesh) lives in
        :mod:`wedge_surface`; this emit supplies the paths from the SAME
        cache the tube bundle draws from, so the sheet and the skeleton on
        screen are always the same integration.

        The trim slider is in Angstroms from the seed; 0 means "auto": the
        shortest path's length, so the default sheet cuts nothing and every
        path reaches the fringe whole. The rows slider is the mesh density
        along each path. Both re-knit from cached paths -- sub-millisecond,
        safe to drag -- and never re-trace.
        """
        pin = WedgeSelection.from_dict(state.wedge_selection)
        if not (
            bool(state.show_wedge_surface)
            and is_wedge_mode(state.locator_mode)
            and pin.cp_id
        ):
            wedge_surface_actor.SetVisibility(False)
            return
        field, note = _wedge_zone0_field()
        if field is None:
            wedge_surface_actor.SetVisibility(False)
            state.wedge_surface_status = note
            return
        path_set = _wedge_path_set(pin, field, "outward")
        if path_set.n_paths < 2:
            wedge_surface_actor.SetVisibility(False)
            state.wedge_surface_status = (
                f"Need at least two outward paths, have {path_set.n_paths}."
            )
            return
        trim = _wedge_trim_length(path_set)
        try:
            surface = knit_surface(
                path_set.paths,
                trim_length=trim,
                n_rows=int(state.wedge_surface_rows),
            )
        except ValueError as exc:
            wedge_surface_actor.SetVisibility(False)
            state.wedge_surface_status = f"Surface: {exc}"
            return
        wedge_surface_poly.DeepCopy(surface.polydata)
        wedge_surface_poly.Modified()
        wedge_surface_actor.GetProperty().SetOpacity(float(state.wedge_surface_opacity))
        wedge_surface_actor.SetVisibility(surface.n_cells > 0)
        state.wedge_surface_status = (
            f"{surface.summary()} | auto"
            if float(state.wedge_surface_trim_a or 0.0) <= 0.0
            else surface.summary()
        )

    def select_basin_center(basin_item: dict[str, Any] | None) -> None:
        state.selected_basin_center = basin_item
        # The two selections are one overlay with two ends: naming a maximum shows
        # the branches arriving at it, naming a saddle shows those leaving it.
        # Selecting one clears the other so the drawer table and the scene agree.
        state.selected_saddle_id = None
        # Update selected_minimum_id / selected_maximum_id so the basin boundary
        # toggles can find the right basin on EITHER side. Both sides name their
        # centre the same way, because both sides are the same overlay.
        state.selected_minimum_id = (
            basin_item["id"]
            if basin_item is not None and basin_item.get("polarity") == "minimum"
            else None
        )
        state.selected_maximum_id = (
            basin_item["id"]
            if basin_item is not None and basin_item.get("polarity") == "maximum"
            else None
        )
        # VIEW WEDGE: the basin-centre half of the wedge picker. It runs HERE,
        # after the selected ids are set and before every emit below, because
        # selecting a basin works by flipping the show-all / show-for-selected
        # switches and the emits read them. Set after them and the scene is drawn
        # from the OLD switches, so the click changes nothing on screen.
        _apply_wedge_pick(basin_item)
        if basin_item is None:
            basin_center_actor.SetVisibility(False)
        else:
            p = basin_item["position"]
            scale = _state_number(state.cp_glyph_scale, "cp_glyph_scale")
            basin_center_src.SetRadius(0.085 * scale)
            basin_center_src.SetCenter(p[0], p[1], p[2])
            basin_center_src.Update()
            basin_center_actor.SetVisibility(True)
        _emit_max_arcs(
            basin_item["id"]
            if basin_item is not None and basin_item.get("polarity") == "maximum"
            else None
        )
        # Basin Step 4: the vertex arcs are saddle-scoped, and this selection
        # just cleared the saddle -- so they go with it. Without this line a
        # saddle's vertex arcs stay on screen under a maximum's halo.
        _emit_vertex_arcs(None)
        # Trigger basin visualization if "Show Basin Boundary For Selected Minimum"
        # is enabled. Both polarities are selection-driven overlays now (basin
        # v11), so selecting a maximum starts drawing its basin under its own
        # switch, exactly as the minimum side has since v10. The two calls are
        # independent -- each writes only its group's render truth -- and the
        # occlusion pass in _apply_basin_groups orders them, so a CP that is
        # inside the basin it bounds is not a bug on either side.
        if state.show_basin_for_selected_minimum:
            compute_and_show_basin(state.selected_minimum_id)
        if state.show_basin_for_selected_maximum:
            compute_and_show_max_basin(state.selected_maximum_id)
        if (
            not state.show_basin_for_selected_minimum
            and not state.show_basin_for_selected_maximum
        ):
            _apply_basin_groups()
        # basin Step 3: the selected-CP ring switches follow the selection, so a
        # new CP must re-draw the rings even when the "all" switches are off.
        _emit_connection_loops()
        # basin Step 4: same for the refined boundary of the CP on screen, whose
        # connections ARE the ring's edges.
        _emit_refined_connections()
        # Basin Integration: fire when the toggle is on AND the refined boundary
        # pipeline is active (refine_max_boundary or refine_min_boundary).  The
        # trigger does NOT require the per-selection display toggles
        # (show_basin_for_selected_maximum / minimum) to be on: integration should
        # work whenever the magenta arcs are available, regardless of whether the
        # blue polygon fill is shown.
        if state.integrate_basins_enabled and basin_item is not None:
            if basin_item.get("polarity") == "maximum" and state.refine_max_boundary:
                _run_basin_integration(basin_item["id"], "maximum")
            elif basin_item.get("polarity") == "minimum" and state.refine_min_boundary:
                _run_basin_integration(basin_item["id"], "minimum")
        render_window.Render()
        request_view_update()

    def _apply_wedge_pick(picked_row: dict[str, Any] | None) -> None:
        """Consume a scene click as a wedge selection, if one is armed.

        Called from both selection paths, because a click on a maximum resolves
        two ways in this viewer: on a CP glyph it lands in :func:`select_cp`,
        and on a basin-centre marker in :func:`select_basin_center`. The wedge
        must arm identically for either, so the gate is one function and both
        callers pass the row they resolved.

        Args:
            picked_row: The CP or basin-centre row the click resolved to, or
                ``None``.
        """
        armed = bool(state.wedge_selection.get("armed"))
        if not armed:
            return
        selection = select_wedge_for_viewing(
            picked_row,
            mode=state.locator_mode,
            armed=armed,
            previous=WedgeSelection.from_dict(state.wedge_selection),
        )
        state.wedge_selection = selection.to_dict()
        state.wedge_status = wedge_status_message(selection)
        if not selection.has_selection:
            return
        # The wedge display rule: the selected basin's REFINED boundary and
        # nothing else. Rings and Step 3 loops are basin-locator furniture and
        # go dark; the refinement switches (the refined family's show-all gate)
        # stay off so only the selected centre's boundary draws.
        for key, value in wedge_display_for_selection(selection.polarity).items():
            setattr(state, key, value)

    @ctrl.add("arm_wedge_selection")
    def arm_wedge_selection() -> None:
        """Arm the wedge picker: the next click on an extremum picks the basin."""
        selection = WedgeSelection(
            cp_id=state.wedge_selection.get("cp_id"),
            polarity=state.wedge_selection.get("polarity"),
            armed=True,
        )
        state.wedge_selection = selection.to_dict()
        state.wedge_status = wedge_status_message(selection)

    @ctrl.add("clear_wedge_highlight")
    def clear_wedge_highlight() -> None:
        """Fade the click highlight as the cursor moves, in wedge mode only.

        The operator's rule for wedge mode: the highlighted critical point is
        the transient half of a pick -- it says "this is what your click hit"
        -- and the boundary is the permanent half. Moving the cursor retires
        the glyph. The boundary is untouched because it is drawn from the wedge
        PIN (see :func:`wedge_pin_for_selection`), not from the scene
        selection, so hiding the glyph cannot take it with it.

        Basin mode is left exactly as it was: there the glyph marks the row
        the tables are showing, and a mousemove that hid it would desync the
        scene from the drawer.
        """
        if not is_wedge_mode(state.locator_mode):
            return
        if not (highlight_actor.GetVisibility() or basin_center_actor.GetVisibility()):
            return
        highlight_actor.SetVisibility(False)
        basin_center_actor.SetVisibility(False)
        render_window.Render()
        request_view_update()

    @state.change("show_wedge_seeds", "wedge_seed_spacing_deg")
    def on_wedge_seed_param_change(**kwargs: Any) -> None:
        """Redraw the seed skeleton when its switch or spacing changes.

        A pure overlay: the seeds are derived from the boundary polyline the
        last report already carries, so this must not rebuild the pipeline --
        the same argument that keeps the basin toggles out of ``update_field``.
        The slider fires per drag tick; generation is a resample plus a capped
        Laplacian on a few hundred points, cheap enough to keep up.

        The Step 3 bundle is keyed by spacing, so a spacing change retires it:
        paths traced from the old seeds must not linger over the new skeleton.
        The retrace is lazy -- it happens on the next toggle, not per drag
        tick, which is why this watcher hides rather than re-emits.
        """
        _emit_wedge_seeds()
        wedge_paths_actor.SetVisibility(False)
        wedge_term_actor.SetVisibility(False)
        wedge_surface_actor.SetVisibility(False)
        render_window.Render()
        request_view_update()

    @state.change("wedge_selection")
    def on_wedge_selection_change(**kwargs: Any) -> None:
        """Re-derive the seeds when the pin moves, lands, or is released.

        The seeds belong to the PINNED basin, so every event that changes the
        pin -- a pick, "Show all", leaving wedge mode -- must redraw them. The
        emit is a no-op (hide + clear) with no pin, so the release path needs
        no special case here.

        The Step 3 paths ride along: they are traced FROM these seeds, so a
        pin change retires the bundle with the skeleton it belongs to.
        """
        _emit_wedge_seeds()
        _emit_wedge_paths()
        _emit_wedge_surface()
        render_window.Render()
        request_view_update()

    @state.change("show_wedge_paths", "wedge_path_direction")
    def on_wedge_path_param_change(**kwargs: Any) -> None:
        """Retrace (or hide) the gradient bundle when its switch flips.

        The first outward toggle pays the Zone 0 read (~8 s on arwen) and the
        integrations; the cache key means a flip back to a traced direction is
        free. The status line carries the reason counts, which is the operator's
        Step 3 verification: outward paths SHOULD mostly end out_of_bounds (the
        wedge wall is open), inward paths SHOULD all end critical_point at the
        nucleus.
        """
        _emit_wedge_paths()
        render_window.Render()
        request_view_update()

    # Stacked single-line decorators, matching the wedge family's other
    # watchers: the wedge keys are session-scoped workflow state and are
    # deliberately NOT in DEFAULT_UI_STATE (the params snapshot), and the
    # reduction test parses the FIRST multi-line @state.change block -- a
    # multi-line decorator here would claim that slot for keys the snapshot
    # must not carry.
    @state.change("show_wedge_surface", "wedge_surface_trim_a")
    @state.change("wedge_surface_opacity", "wedge_surface_rows")
    def on_wedge_surface_param_change(**kwargs: Any) -> None:
        """Re-knit (or hide) the wedge sheet when its switch or sliders move.

        The knit consumes the CACHED outward PathSet, so a slider drag costs
        a resample of ~35 polylines -- sub-millisecond -- and never re-traces.
        The opacity change re-knits too: the emit is cheap and the gate logic
        (pin, mode, switch) lives in one place.

        The path bundle re-emits with the sheet: the trim masks the OUTWARD
        tubes at the same arc length the sheet is cut at, so the tubes stop
        at the fringe instead of poking past it. The re-emit reads the same
        trace cache, so it costs a scene rebuild, not an integration.
        """
        _emit_wedge_surface()
        _emit_wedge_paths()
        render_window.Render()
        request_view_update()

    def _snapshot_wedge_handoff() -> dict[str, bool]:
        """Capture the boundary switches as the basin locator left them.

        This snapshot IS the handoff: the image "View Wedges" receives is the
        sphere with exactly these switches on. It is taken on entering wedge
        mode, before the panel has touched anything, so "Show all" can restore
        precisely what the locator handed over.

        Returns:
            The current value of every boundary-display switch.
        """
        return {key: bool(getattr(state, key)) for key in all_boundary_switch_keys()}

    def _restore_wedge_handoff() -> None:
        """Write the handoff snapshot back into the display switches.

        No-op when no snapshot exists (the operator has never entered wedge
        mode, so there is nothing that was handed over). Every switch in the
        snapshot is written, on and off alike: restoring an image means setting
        all of it, not only turning things back on.
        """
        if wedge_handoff is None:
            return
        for key, value in wedge_handoff.items():
            setattr(state, key, value)

    @ctrl.add("show_all_wedge_boundaries")
    def show_all_wedge_boundaries() -> None:
        """Restore the full boundary set the basin locator handed over.

        The wedge panel's "Show all": it undoes an isolation by writing the
        handoff snapshot back, clears the wedge selection (nothing is isolated
        any more), and disarms the picker. The snapshot itself SURVIVES -- the
        handoff image is fixed for the whole wedge session, so a second
        isolate followed by a second "Show all" restores the same image. Only
        leaving wedge mode releases it.
        """
        _restore_wedge_handoff()
        state.wedge_selection = WedgeSelection().to_dict()
        state.wedge_status = PICK_SHOWN_ALL_MESSAGE

    @state.change("validate_basin_topology_enabled")
    def on_validate_basin_topology_toggle(
        validate_basin_topology_enabled: bool = False, **kwargs: Any
    ) -> None:
        """Run (or clear) basin-boundary topology validation when toggled.

        When turned off, clear the cached verdict and drawer readout without
        recomputing basins.  When turned on, validate any basins already in
        cache (or compute them if missing? — only validate cached sides, and
        also run on future basin computations).
        """
        if not validate_basin_topology_enabled:
            state.topology_validation = None
            state.topology_validation_text = "not assessed yet"
            return
        if _maximum_basins_cache is not None:
            conn_objs = _rehydrate_ascent_rows()
            descent_objs = _rehydrate_descent_rows()
            conn_eff, descent_eff = effective_boundary_tables(
                conn_objs,
                descent_objs,
                _refined_connections("ascent"),
                _refined_connections("descent"),
            )
            try:
                _report = validate_basin_topology(
                    {},
                    _maximum_basins_cache,
                    conn_eff,
                    descent_eff,
                )
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[sphere_viewer] topology validation failed: {exc}")
            else:
                _publish_topology_validation("maximum", _report["maximum"])
        if _minimum_basins_cache is not None:
            conn_objs = _rehydrate_ascent_rows()
            descent_objs = _rehydrate_descent_rows()
            conn_eff, descent_eff = effective_boundary_tables(
                conn_objs,
                descent_objs,
                _refined_connections("ascent"),
                _refined_connections("descent"),
            )
            try:
                _report = validate_basin_topology(
                    _minimum_basins_cache,
                    {},
                    conn_eff,
                    descent_eff,
                )
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[sphere_viewer] topology validation failed: {exc}")
            else:
                _publish_topology_validation("minimum", _report["minimum"])

    @state.change("integrate_basins_enabled")
    def on_integrate_basins_toggle(
        integrate_basins_enabled: bool = False, **kwargs: Any
    ) -> None:
        """Re-run (or clear) integration when the toggle flips.

        When enabled with a basin already selected and its boundary visible,
        run the integration immediately so the user gets results without
        needing to re-click.  When disabled, clear the table.
        """
        if not integrate_basins_enabled:
            state.basin_integration_rows = []
            state.basin_integration_status = ""
            return
        # Fire on the already-selected basin if its refine boundary is active.
        if state.refine_max_boundary and state.selected_maximum_id:
            _run_basin_integration(state.selected_maximum_id, "maximum")
        elif state.refine_min_boundary and state.selected_minimum_id:
            _run_basin_integration(state.selected_minimum_id, "minimum")

    @state.change("locator_mode")
    def on_locator_mode_change(locator_mode: str | None = None, **kwargs: Any) -> None:
        """Normalise the mode, snapshot the handoff, keep the panel honest.

        The collapse itself is Vue's: topology cards carry
        ``v_if="locator_mode === 'assign_topology'"``, basin cards carry
        ``v_if="locator_mode === 'find_basins'"`` and the wedge card carries the
        complement, so nothing here draws or hides a panel. What this does is
        refuse a mode the workflow does not know -- a mode that matches no card
        would leave the drawer empty, which reads as a crash -- and manage the
        one-way handoff. Entering wedge mode captures the boundary switches as
        they stand (the image the wedge viewer is given); leaving it restores
        them, so an isolation performed in wedge mode never leaks back into the
        basin locator. The wedge panel's status line is refreshed because it is
        worded for the mode it is shown in.

        Args:
            locator_mode: The mode the front end sent.
            **kwargs: Unused trame change payload.
        """
        nonlocal wedge_handoff, has_visited_find_basins
        mode = normalize_mode(locator_mode)
        if mode != locator_mode:
            state.locator_mode = mode
        if is_wedge_mode(mode):
            has_visited_find_basins = True
            if basins_dirty:
                update_basin_discovery()
                render_window.Render()
                request_view_update()
            if wedge_handoff is None:
                wedge_handoff = _snapshot_wedge_handoff()
        else:
            _restore_wedge_handoff()
            wedge_handoff = None
            # The wedge pin is wedge-mode furniture: it rewrites the refined
            # emit's target, so a selection that survived into basin or
            # topology mode would keep drawing the wedge's boundary over the
            # locator's own "show for selected" behaviour. "Show all" clears it
            # the same way.
            state.wedge_selection = WedgeSelection().to_dict()
            if is_basin_mode(mode):
                has_visited_find_basins = True
                if basins_dirty:
                    update_basin_discovery()
                    render_window.Render()
                    request_view_update()
        state.wedge_status = wedge_status_message(
            WedgeSelection.from_dict(state.wedge_selection)
        )

    # 3D Direct Picking Ray-Caster
    picker = vtkCellPicker()
    picker.SetTolerance(0.02)
    world_coord = vtkCoordinate()
    world_coord.SetCoordinateSystemToWorld()

    @ctrl.add("on_scene_click")
    def on_scene_click(
        click_x: float | None = None,
        click_y: float | None = None,
        client_w: float | None = None,
        client_h: float | None = None,
    ) -> None:
        try:
            if click_x is None or click_y is None:
                return

            rw_size = render_window.GetSize()
            w, h = rw_size[0], rw_size[1]
            cw = float(client_w) if client_w else float(w)
            ch = float(client_h) if client_h else float(h)
            norm_x = float(click_x) / cw
            norm_y = float(click_y) / ch
            disp_x = norm_x * w
            disp_y = (1.0 - norm_y) * h

            # Armed move: place the pending CP on the atom sphere and consume
            # the click instead of picking.  The ray runs through the click from
            # the near to the far clip plane and is intersected with the atom
            # sphere; the centred-frame hit is stored as a local move override.
            move_target = _state_str(state.move_target_id, "move_target_id")
            if move_target:
                renderer.SetDisplayPoint(disp_x, disp_y, 0.0)
                renderer.DisplayToWorld()
                near = renderer.GetWorldPoint()
                renderer.SetDisplayPoint(disp_x, disp_y, 1.0)
                renderer.DisplayToWorld()
                far = renderer.GetWorldPoint()
                nw = near[3] if near[3] not in (0.0, None) else 1.0
                fw = far[3] if far[3] not in (0.0, None) else 1.0
                origin = (near[0] / nw, near[1] / nw, near[2] / nw)
                far_w = (far[0] / fw, far[1] / fw, far[2] / fw)
                direction = (
                    far_w[0] - origin[0],
                    far_w[1] - origin[1],
                    far_w[2] - origin[2],
                )
                hit = ray_sphere_intersection(
                    origin, direction, session.center, session.sphere_radius
                )
                if hit is not None:
                    local_hit = rescale_to_sphere(
                        to_local(hit, session.center), session.sphere_radius
                    )
                    current = _state_dict(state.local_overrides, "local_overrides")
                    moves = [
                        m
                        for m in current.get("moves", [])
                        if isinstance(m, dict) and m.get("target_id") != move_target
                    ]
                    moves.append(
                        {
                            "target_id": move_target,
                            "position": [local_hit[0], local_hit[1], local_hit[2]],
                        }
                    )
                    state.local_overrides = {
                        "combines": list(current.get("combines", [])),
                        "moves": moves,
                    }
                    state.move_target_id = ""
                    state.override_message = f"Moved {move_target} locally."
                    update_field()
                else:
                    state.override_message = (
                        "Click missed the atom sphere; move is still armed."
                    )
                    request_view_update()
                return

            # Ray-pick in 3D world coordinates
            picker.Pick(disp_x, disp_y, 0, renderer)
            picked_actor = picker.GetActor()

            if picked_actor is not None:
                pick_pos = picker.GetPickPosition()
                # runtime_clusters / runtime_cps are algorithm objects living in
                # the centred atom frame, so measure against the pick in that
                # same frame. The UI dicts are already world coordinates.
                pick_local = to_local(pick_pos, session.center)
                # Check closest cluster centroid
                min_cluster_dist = float("inf")
                best_cluster: MicroCluster | None = None
                for cl in runtime_clusters:
                    c_pos = cl.centroid
                    d = math.sqrt(
                        (c_pos[0] - pick_local[0]) ** 2
                        + (c_pos[1] - pick_local[1]) ** 2
                        + (c_pos[2] - pick_local[2]) ** 2
                    )
                    if d < min_cluster_dist:
                        min_cluster_dist = d
                        best_cluster = cl

                # Check closest effective critical point (reduced sets)
                min_eff_dist = float("inf")
                best_eff_dict: dict[str, Any] | None = None
                for eff_dict in runtime_effective_cps:
                    p = eff_dict["position"]
                    d = math.sqrt(
                        (p[0] - pick_pos[0]) ** 2
                        + (p[1] - pick_pos[1]) ** 2
                        + (p[2] - pick_pos[2]) ** 2
                    )
                    if d < min_eff_dist:
                        min_eff_dist = d
                        best_eff_dict = eff_dict

                # Check closest CP (raw CPs collapsed into an effective CP are skipped)
                min_cp_dist = float("inf")
                best_cp: CriticalPoint | None = None
                for cp in runtime_cps:
                    if cp.vertex_id in runtime_hidden_vertex_ids:
                        continue
                    p = cp.position
                    d = math.sqrt(
                        (p[0] - pick_local[0]) ** 2
                        + (p[1] - pick_local[1]) ** 2
                        + (p[2] - pick_local[2]) ** 2
                    )
                    if d < min_cp_dist:
                        min_cp_dist = d
                        best_cp = cp

                # If clicked close to a cluster centroid (within spatial radius or 0.15 A)
                if best_cluster is not None and min_cluster_dist <= max(
                    best_cluster.spatial_diameter, 0.15
                ):
                    for cl_dict in _state_list(state.clusters_list, "clusters_list"):
                        # A bridged corridor row is keyed by its MS id, so match
                        # the picked raw cluster against the row's origin list.
                        if (
                            cl_dict["id"] == best_cluster.cluster_id
                            or best_cluster.cluster_id in cl_dict.get("origin_ids", [])
                        ):
                            select_cluster(cl_dict)
                            return

                # Effective CP glyphs sit at set centroids, so test them first
                if best_eff_dict is not None and min_eff_dist <= 0.15:
                    select_cp(best_eff_dict)
                    return

                # Otherwise check CP
                if best_cp is not None and min_cp_dist <= 0.15:
                    for cp_dict in _state_list(state.all_cps_list, "all_cps_list"):
                        if (
                            not cp_dict.get("is_effective", False)
                            and cp_dict["vertex_id"] == best_cp.vertex_id
                        ):
                            select_cp(cp_dict)
                            return

            # Screen-space proximity fallback
            min_screen_dist = float("inf")
            screen_cluster_dict: dict[str, Any] | None = None
            for cl_dict in _state_list(state.clusters_list, "clusters_list"):
                c_pos = cl_dict["centroid"]
                world_coord.SetValue(c_pos[0], c_pos[1], c_pos[2])
                item_disp = world_coord.GetComputedDisplayValue(renderer)
                sdx = item_disp[0] - disp_x
                sdy = item_disp[1] - disp_y
                dist = math.sqrt(sdx * sdx + sdy * sdy)
                if dist < min_screen_dist:
                    min_screen_dist = dist
                    screen_cluster_dict = cl_dict

            if screen_cluster_dict is not None and min_screen_dist <= 35.0:
                select_cluster(screen_cluster_dict)
                return

            # Screen-space fallback for effective CP glyphs
            min_eff_screen = float("inf")
            eff_screen_dict: dict[str, Any] | None = None
            for eff_dict in runtime_effective_cps:
                p = eff_dict["position"]
                world_coord.SetValue(p[0], p[1], p[2])
                item_disp = world_coord.GetComputedDisplayValue(renderer)
                sdx = item_disp[0] - disp_x
                sdy = item_disp[1] - disp_y
                dist = math.sqrt(sdx * sdx + sdy * sdy)
                if dist < min_eff_screen:
                    min_eff_screen = dist
                    eff_screen_dict = eff_dict

            if eff_screen_dict is not None and min_eff_screen <= 25.0:
                select_cp(eff_screen_dict)
                return

            # Clear selection if background clicked
            select_cluster(None)
            select_cp(None)
        except (ValueError, TypeError, RuntimeError) as e:
            print(f"[sphere_viewer] Picking error: {e}")

    def _emit_boundary_overlay() -> None:
        """Draw the imported boundary overlay on the sphere being displayed.

        The geometry is the file's unit radials placed with the TARGET sphere's
        centre and radius, which is the frame contract in
        :mod:`gba_topology2.src.basin_overlay`: the same system on a different
        field reproduces the boundary exactly, and a crystal stretched along its
        axes (same orientation, new radius) gets the boundary on its new surface.
        Nothing here reads the pipeline, which is why the layer survives every
        field change -- the overlay is not derived from the field on screen.

        Three switches, three actors. Rings are drawn in the hue of the CP they
        ENCLOSE (indigo for a maximum, teal for a minimum), matching the way the
        live loops use hue; the CPs are one white glyph set. A ring's polyline is
        closed by repeating its first point -- the file stores the ring open, the
        same convention as ``node_ids``, and VTK polylines do not close
        themselves, so an unclosed ring would show a gap on one side of every
        basin.

        A ring that cannot be placed (a hand-edited file whose radials are not
        unit) draws nothing and prints the reason. A shrivelled ring drawn from
        world coordinates is the one silent failure this format has, and the
        guard in :func:`place_points` is what turns it into a message.
        """
        pts_by_polarity: dict[str, tuple[vtkPoints, vtkCellArray]] = {
            "maximum": (vtkPoints(), vtkCellArray()),
            "minimum": (vtkPoints(), vtkCellArray()),
        }
        cp_pts = vtkPoints()
        overlay = runtime_overlay
        radius = float(session.sphere_radius)
        center = session.center

        if overlay is not None:
            try:
                if bool(state.show_overlay_max):
                    for ring in overlay.rings_of("maximum"):
                        world = place_points(ring.unit_points, center, radius)
                        _append_lifted_arc(
                            *pts_by_polarity["maximum"],
                            [*world, world[0]],
                            center,
                            lift=OVERLAY_LIFT,
                        )
                if bool(state.show_overlay_min):
                    for ring in overlay.rings_of("minimum"):
                        world = place_points(ring.unit_points, center, radius)
                        _append_lifted_arc(
                            *pts_by_polarity["minimum"],
                            [*world, world[0]],
                            center,
                            lift=OVERLAY_LIFT,
                        )
                if bool(state.show_overlay_cps):
                    scale = _state_number(state.cp_glyph_scale, "cp_glyph_scale")
                    overlay_cp_src.SetRadius(OVERLAY_CP_RADIUS * scale)
                    overlay_cp_src.Update()
                    for cp in overlay.cps:
                        p = place_points((cp.unit_position,), center, radius)[0]
                        cp_pts.InsertNextPoint(p[0], p[1], p[2])
            except ValueError as exc:
                # Draw what placed cleanly, and say what was rejected.
                print(f"[sphere_viewer] Overlay geometry rejected: {exc}")
                state.overlay_import_error = f"Overlay geometry rejected: {exc}"

        for poly, actor, (pts, cells) in (
            (overlay_max_poly, overlay_max_actor, pts_by_polarity["maximum"]),
            (overlay_min_poly, overlay_min_actor, pts_by_polarity["minimum"]),
        ):
            actor.SetVisibility(cells.GetNumberOfCells() > 0)
            if cells.GetNumberOfCells() > 0:
                poly.SetPoints(pts)
                poly.SetLines(cells)
                poly.Modified()
        overlay_cp_poly.SetPoints(cp_pts)
        overlay_cp_poly.Modified()
        overlay_cp_actor.SetVisibility(cp_pts.GetNumberOfPoints() > 0)

    def _refresh_basin_overlays() -> None:
        """Redraw both basin groups from the current tables and toggles.

        Both polarities, always: each compute function writes only its own
        group's render truth, and the occlusion pass in :func:`_apply_basin_groups`
        needs BOTH groups present to order them -- calling one side alone would
        let a maximum's ring occlude a minimum's basin that is not on screen.
        Every basin entry point funnels through here (the basin-only toggle
        batch, the post-rebuild refresh) so the pair cannot be half-refreshed by
        one of them forgetting the new switch.
        """
        compute_and_show_basin(state.selected_minimum_id)
        compute_and_show_max_basin(state.selected_maximum_id)
        # basin Step 4: the vertex arcs are the third basin overlay, and they are
        # scoped to the SELECTED SADDLE rather than to a selected extremum, so
        # they cannot be refreshed by either compute function above. Every entry
        # point funnels through here for exactly the reason the rings do: a
        # rebuild that leaves the previous parameter set's vertices on screen is
        # the failure v10 spent a release eliminating.
        _emit_vertex_arcs(state.selected_saddle_id)
        # basin Step 3: the connection loops are the fourth basin overlay, and
        # they read the vertex table plus the SELECTION (the selected-CP switches),
        # so neither compute function above can refresh them.
        _emit_connection_loops()
        # basin Step 4: the refined connections are the fifth basin overlay, with
        # the same dependency on the vertex table and the selection.
        _emit_refined_connections()
        # The IMPORTED overlay is the sixth, and the only one that does not read
        # the pipeline at all -- its geometry came from a file. It is refreshed
        # here for the reason every other overlay is: a rebuild that leaves the
        # previous field's overlay off screen is the failure this pattern exists
        # to prevent, and "the rho basins over Shape Index" is the whole feature.
        _emit_boundary_overlay()
        # The wedge seed skeleton is the seventh overlay: it reads the pinned
        # selection and the loop report, so a rebuild that leaves the previous
        # basin's seeds on screen is the failure this pattern exists to prevent.
        _emit_wedge_seeds()
        # The Step 3 bundle is the eighth: same pin, same rule. A rebuild that
        # moves the boundary moves the seeds, and paths traced from the old
        # seeds over a new skeleton are exactly the desync this pattern kills.
        _emit_wedge_paths()
        # The Step 4 sheet is the ninth: knitted from the bundle above, so it
        # re-knits with it.
        _emit_wedge_surface()

    @state.change(
        "selected_field",
        "show_flood",
        "show_contours",
        "show_sphere_wire",
        "num_contours",
        "show_cps",
        "show_maxima",
        "show_minima",
        "show_saddles",
        "k_pitch",
        "cp_glyph_scale",
        "show_rings",
        "aggregate_strings",
        "k_bridge",
        "reduce_neutral_pairs",
        "k_pair",
        "show_catastrophes",
        "show_ports",
        "cat_barrier_tol",
        "cat_angular_tol_mult",
        "reduce_catastrophes",
        "reduce_multi_clusters",
        "nudge_cp_positions",
        "perfect_port_angles",
        "nudge_max_pitch",
        "show_launch_seeds",
        "show_max_saddle_arcs",
        "refine_ridge_paths",
        "coarse_ridge_curves",
        "probe_ridge_points",
        # Arc gradification changes GEOMETRY, so it must force a full rebuild, not a
        # basin-only overlay refresh -- and it is deliberately NOT in
        # BASIN_ONLY_TOGGLES for exactly that reason (the coarse_ridge_curves lesson:
        # a key that rebuilds nothing draws nothing).
        "gradify_arcs",
        "arc_gradify_nodes",
        # Tracing changes GEOMETRY (it replaces the drawn great arc with the path the
        # field actually traced), so it forces a full rebuild for the same reason
        # gradify_arcs does -- and it is deliberately not a BASIN_ONLY toggle.
        "trace_connectors",
        "show_basin_for_selected_minimum",
        "show_all_minimum_basins",
        # basin v11: watched keys, not just UI labels. A switch that is in
        # BASIN_ONLY_TOGGLES but missing here never reaches on_param_change, so
        # toggling it draws nothing.
        "show_basin_for_selected_maximum",
        "show_all_maximum_basins",
        # basin Step 4: the vertex overlay, watched for the same reason -- it is
        # in BASIN_ONLY_TOGGLES, so an unwatched key means the switch draws
        # nothing at all.
        "show_basin_vertices",
        # basin Step 3: the four loop switches, watched for the same reason --
        # they are in BASIN_ONLY_TOGGLES, so an unwatched key means the switch
        # draws nothing at all.
        "show_all_max_connection_loops",
        "show_all_min_connection_loops",
        "show_connection_loops_for_selected_maximum",
        "show_connection_loops_for_selected_minimum",
        # basin Step 4: the five refinement switches, watched for the same reason.
        "refine_max_boundary",
        "refine_min_boundary",
        # Level 2: watched for the same reason -- in BASIN_ONLY_TOGGLES, so an
        # unwatched key means the switch draws nothing at all.
        "refine_max_boundary_l2",
        "refine_min_boundary_l2",
        "show_refined_for_selected_maximum",
        "show_refined_for_selected_minimum",
        "show_refined_geodesic_fallbacks",
        # The imported overlay's three switches, watched for the same reason:
        # they are in BASIN_ONLY_TOGGLES, so an unwatched key means the switch
        # draws nothing at all.
        "show_overlay_max",
        "show_overlay_min",
        "show_overlay_cps",
    )
    def on_param_change(**kwargs: Any) -> None:
        nonlocal suppress_param_change, has_visited_find_basins, basins_dirty
        nonlocal active_field_name
        if suppress_param_change:
            return
        # Trame passes every watched key in kwargs to @state.change handlers,
        # not just the key that was modified. Detect a real field switch by
        # comparing state.selected_field against active_field_name.
        current_field = str(state.selected_field or "")
        field_switched = current_field != active_field_name
        if field_switched:
            active_field_name = current_field
            if ENABLE_VIEWER_MEMORY:
                capture_memory_entry()
                flush_viewer_memory()
                if restore_memory_entry():
                    _refresh_basin_overlays()
                    return
            else:
                suppress_param_change = True
                try:
                    clear_analysis_visuals()
                    state.update(dict(DEFAULT_UI_STATE))
                    state.locator_mode = LOCATOR_DEFAULT_MODE
                    has_visited_find_basins = False
                    basins_dirty = True
                finally:
                    suppress_param_change = False
                update_field()
                return
        # Basin toggles are a pure overlay: they re-render the arc actor from the
        # connections already computed, so they must NOT trigger a pipeline
        # rebuild. update_field() -> update_topology() reruns the whole Morse
        # pipeline, clears minimum_basins_cache, and ends by calling
        # select_basin_center -> _emit_max_arcs(basin_id=...), which overwrites
        # the basin ring with the selected maximum's arcs. That overwrite is
        # exactly "basins appear, then vanish a moment later": compute_and_show_basin
        # draws, then update_field erases. Basin-only batches draw and return;
        # every rebuild re-applies the overlay on top of the fresh arcs.
        if is_basin_only_change(kwargs):
            _refresh_basin_overlays()
            if ENABLE_VIEWER_MEMORY:
                refresh_memory_settings()
            return
        update_field()
        if not is_topology_mode(state.locator_mode) or has_visited_find_basins:
            _refresh_basin_overlays()
        if ENABLE_VIEWER_MEMORY:
            refresh_memory_settings()

    def clear_analysis_visuals() -> None:
        """Hide every analysis overlay and drop the selections that index them.

        Shared by "Reset to Defaults" and an atom switch. Both discard a
        computed analysis, and the ids in the selection state (critical point,
        cluster, basin centre, saddle) index the MESH that produced them: on a
        new sphere those ids name different vertices, so a surviving selection
        highlights an unrelated feature. The imported boundary overlay is data
        the operator loaded, not an analysis result, so its layer survives --
        only its switches go off screen, which is why its actors are here.

        Does not rebuild the pipeline; the caller decides when, so a switch can
        batch this with the rest of its state writes.
        """
        global _minimum_basins_cache, _maximum_basins_cache, _connection_graph
        _minimum_basins_cache = None
        _maximum_basins_cache = None
        _connection_graph = None
        _basin_integrals_cache.clear()
        state.basin_integration_results = {}
        state.sphere_total_integrals = {}
        state.minimum_basins = None
        state.maximum_basins = None
        state.topology_validation = None
        state.topology_validation_text = "not assessed yet"
        state.selected_cp = None
        state.selected_cluster = None
        state.selected_catastrophe = None
        state.selected_basin_center = None
        state.highlighted_cluster_id = None
        # Local overrides are keyed by ids that index the mesh that produced
        # them: on a new atom (or a reset) they name unrelated objects, so the
        # manual layer goes with the analysis it was adjusting.
        state.local_overrides = {"combines": [], "moves": []}
        state.override_selection = []
        state.move_target_id = ""
        state.override_message = ""
        highlight_actor.SetVisibility(False)
        basin_center_actor.SetVisibility(False)
        wedge_inner_actor.SetVisibility(False)
        wedge_seed_actor.SetVisibility(False)
        state.wedge_seed_status = ""
        wedge_paths_actor.SetVisibility(False)
        wedge_term_actor.SetVisibility(False)
        state.wedge_path_status = ""
        wedge_surface_actor.SetVisibility(False)
        state.wedge_surface_status = ""
        launch_ascent_actor.SetVisibility(False)
        launch_descent_actor.SetVisibility(False)
        launch_unv_ascent_actor.SetVisibility(False)
        launch_unv_descent_actor.SetVisibility(False)
        max_arc_actor.SetVisibility(False)
        gradient_arc_actor.SetVisibility(False)
        ridge_knot_actor.SetVisibility(False)
        ridge_probe_actor.SetVisibility(False)
        ridge_tick_actor.SetVisibility(False)
        ridge_refuse_actor.SetVisibility(False)
        vertex_max_actor.SetVisibility(False)
        vertex_min_actor.SetVisibility(False)
        vertex_ambig_actor.SetVisibility(False)
        loop_max_actor.SetVisibility(False)
        loop_min_actor.SetVisibility(False)
        refine_connector_actor.SetVisibility(False)
        loop_done_max_actor.SetVisibility(False)
        loop_done_min_actor.SetVisibility(False)
        conn_all_max_actor.SetVisibility(False)
        conn_all_min_actor.SetVisibility(False)
        # The imported layer is not reset -- it is data the operator loaded, not
        # an analysis control -- but its switches are, so the layer goes off
        # screen with the rest of the overlays.
        overlay_max_actor.SetVisibility(False)
        overlay_min_actor.SetVisibility(False)
        overlay_cp_actor.SetVisibility(False)
        state.max_arcs_list = []
        state.basin_vertex_arcs_list = []
        state.selected_saddle_id = None
        cluster_members_pts.Reset()
        cluster_members_poly.SetPoints(cluster_members_pts)
        cluster_members_poly.Modified()
        cluster_members_actor.SetVisibility(False)

    @ctrl.add("reset_defaults")
    def reset_defaults() -> None:
        """Restore every analysis control to its canonical baseline.

        Re-seeds all sliders, switches and reduction toggles from
        ``DEFAULT_UI_STATE`` and clears any active selection. The selected
        condensed field is deliberately preserved: switching fields is a data
        choice, not an analysis parameter, and resetting it would discard the
        operator's context.

        The whole write is performed with ``suppress_param_change`` raised so
        the batched state update rebuilds the pipeline exactly once instead of
        once per changed key.
        """
        nonlocal suppress_param_change
        suppress_param_change = True
        try:
            state.update(dict(DEFAULT_UI_STATE))
            clear_analysis_visuals()
        finally:
            suppress_param_change = False

        update_field()

    def active_camera() -> Any:
        """Return the render window's active camera.

        Returns:
            The ``vtkCamera`` the renderer is currently using.
        """
        return renderer.GetActiveCamera()

    def capture_current_camera() -> CameraState:
        """Snapshot the camera the operator is currently looking through.

        Trame mirrors the browser's camera onto the server-side camera
        whenever the user interacts, so the server camera reflects the
        current viewing direction and zoom.

        Returns:
            The captured camera state.
        """
        return capture_camera_state(active_camera())

    def apply_camera(camera_state: CameraState) -> None:
        """Apply a camera state to the renderer, re-based onto the live atom.

        The snapshot is stored relative to the nucleus it was captured
        around, so it is translated onto the atom that is currently loaded
        before being applied. That keeps the camera pointing at the atom
        even when the snapshot was taken against a different one.

        Args:
            camera_state: The camera to apply.
        """
        rebased = rebase_camera_state(camera_state, (0.0, 0.0, 0.0), session.center)
        apply_camera_state(active_camera(), rebased)
        # The snapshot's focal point is rebased onto the nucleus, so the orbit
        # pivot is right; the clipping range must follow the restored camera.
        renderer.ResetCameraClippingRange()
        render_window.Render()
        request_view_update()

    def adopt_session(new_session: ViewerSession) -> None:
        """Point the live viewer at a freshly built session.

        The swap is in place, not a rebinding: every closure in
        ``run_sphere_viewer`` reads through ``session``, so replacing the
        object would leave them drawing the previous mesh. The three mappers
        are the only places the mesh is referenced by identity, so they are
        re-pointed explicitly.

        Args:
            new_session: The session to adopt, from :func:`build_viewer_session`.
        """
        nonlocal suppress_param_change

        session.plt_path = new_session.plt_path
        session.atom_number = new_session.atom_number
        session.sphere_poly = new_session.sphere_poly
        session.field_items = new_session.field_items
        session.atom_items = new_session.atom_items
        session.analyzed_atoms = new_session.analyzed_atoms
        session.atom_info = new_session.atom_info
        session.center = new_session.center
        session.pts_np = new_session.pts_np
        session.triangles_np = new_session.triangles_np
        session.render_poly = new_session.render_poly
        # Indexed over the old mesh, so it must be swapped with the points
        # it indexes: a stale tree returns neighbours of a discarded sphere.
        session.locator = new_session.locator
        session.geom_info = new_session.geom_info
        session.sphere_radius = new_session.sphere_radius
        session.delta_theta_rad = new_session.delta_theta_rad

        # Re-point the drawing pipeline at the new mesh.
        flood_mapper.SetInputData(session.render_poly)
        contour_filter.SetInputData(session.render_poly)
        sphere_wire_mapper.SetInputData(session.render_poly)
        # ``selected_atom`` is watched, and the atom-switch handler is what
        # calls this: writing it unsuppressed would re-enter the switch and
        # rebuild the session a second time.
        suppress_param_change = True
        try:
            state.plt_file = os.path.basename(session.plt_path)
            state.plt_file_full = os.path.abspath(session.plt_path)
            state.atom_info = session.atom_info
            state.geom_info = _geom_info_for_state(session)
            state.field_items = session.field_items
            state.atom_items = session.atom_items
            state.selected_atom = session.atom_number
            state.analyzed_atom_count = len(session.analyzed_atoms)
        finally:
            suppress_param_change = False
        render_window.SetWindowName(
            f"gba_topology2 - Sphere Viewer: {session.atom_info['atom_name']}"
        )
        # The inset singles out the atom being analysed, so a new session --
        # atom switch or file switch -- rebuilds it. The molecule itself is
        # cached per file; a file switch pays the read once.
        _rebuild_inset()

    @state.change("selected_atom")
    def on_atom_change(**kwargs: Any) -> None:
        """Load the atom the operator picked in the selector.

        A switch to a new atom is a new dataset as far as the analysis is
        concerned: the mesh, its fields, its radius and its mesh pitch all
        change, and every critical-point id computed on the old sphere names a
        different vertex on the new one. So the session is rebuilt, the analysis
        visuals are cleared, and the field is re-resolved against the new mesh.

        The switch is deliberately NOT routed through ``on_param_change``: that
        watcher rebuilds the pipeline from the CURRENT mesh, which is the mesh
        being replaced.
        """
        nonlocal suppress_param_change, has_visited_find_basins, basins_dirty
        nonlocal active_field_name

        if suppress_param_change:
            return
        requested = state.selected_atom
        if requested is None:
            return
        try:
            target_atom = int(requested)
        except (TypeError, ValueError):
            return
        if target_atom == session.atom_number:
            return

        # The atom being LEFT is still the live session here: capture its
        # settings memory before the swap destroys the state it describes.
        if ENABLE_VIEWER_MEMORY:
            capture_memory_entry()

        try:
            adopt_session(build_viewer_session(session.plt_path, target_atom))
        except (OSError, ValueError, RuntimeError) as exc:
            # Keep the selector on the atom that is actually loaded, so the
            # control cannot claim to be showing an atom the viewer rejected.
            print(f"[sphere_viewer] Atom switch to #{target_atom} failed: {exc}")
            suppress_param_change = True
            try:
                state.selected_atom = session.atom_number
            finally:
                suppress_param_change = False
            return

        suppress_param_change = True
        try:
            clear_analysis_visuals()
            if not ENABLE_VIEWER_MEMORY:
                state.update(dict(DEFAULT_UI_STATE))
                state.locator_mode = LOCATOR_DEFAULT_MODE
                has_visited_find_basins = False
                basins_dirty = True
            available = [f["value"] for f in session.field_items]
            if state.selected_field not in available and available:
                state.selected_field = _pick_default_field(session.field_items)
            active_field_name = str(state.selected_field or "")
        finally:
            suppress_param_change = False
        if ENABLE_VIEWER_MEMORY:
            flush_viewer_memory()
            if not restore_memory_entry():
                update_field()
        else:
            update_field()
        # Re-frame on the NEW atom. Without this the camera keeps the previous
        # atom's focal point and the freshly loaded atom swings around it.
        frame_on_atom()
        render_window.Render()
        request_view_update()

    def apply_restore_plan(plan: RestorePlan) -> None:
        """Apply a resolved restore plan to the live viewer.

        Re-opens the file or atom the snapshot names, pushes the control
        values into the state, and restores the camera. The whole write is
        performed with ``suppress_param_change`` raised so the batched
        state update rebuilds the pipeline exactly once instead of once per
        changed key.

        Args:
            plan: The plan to apply.
        """
        nonlocal suppress_param_change, active_field_name

        needs_reload = plan.plt_path is not None or plan.atom_number is not None
        if needs_reload:
            target_plt = plan.plt_path or session.plt_path
            target_atom = (
                plan.atom_number
                if plan.atom_number is not None
                else session.atom_number
            )
            if not os.path.exists(target_plt):
                raise FileNotFoundError(f"PLT file not found: {target_plt}")
            adopt_session(build_viewer_session(target_plt, target_atom))

        suppress_param_change = True
        try:
            state.update(plan.controls)
        finally:
            suppress_param_change = False

        # A reload may have changed which fields exist, so re-resolve the
        # requested field against the mesh that is now loaded.
        if plan.selected_field is not None:
            available = [f["value"] for f in session.field_items]
            if plan.selected_field in available:
                state.selected_field = plan.selected_field
            elif available:
                state.selected_field = available[0]
        active_field_name = str(state.selected_field or "")

        # The camera is captured relative to the nucleus it was taken around;
        # the plan re-based it onto the origin, so applying it re-bases it
        # onto the live atom.
        if plan.camera is not None:
            apply_camera(plan.camera)

        # The manual override layer rides on the snapshot: restore it after any
        # reload (clear_analysis_visuals dropped the previous session's layer)
        # and before the single rebuild below.
        state.local_overrides = dict(plan.local_overrides)

        update_field()
        # The overlay LAST, after the rebuild: the rebuild re-emits the field's
        # own arcs, and a layer drawn before it is drawn under a scene that is
        # about to be replaced. A snapshot that names no overlay clears the
        # layer -- the file is a record of the whole picture, and leaving the
        # previous session's basins on screen would be a picture of nothing.
        if plan.overlay_path:
            import_boundary_overlay(plan.overlay_path, switches_from_file=False)
        elif runtime_overlay is not None:
            clear_boundary_overlay()

    def load_params_from_file(path: str) -> None:
        """Load a parameter snapshot from disk and restore the viewer.

        Basin caches are cleared to force recomputation with the current
        filtering logic, ensuring old params files benefit from any new
        filtering rules (e.g., monkey saddle branch filtering).

        Args:
            path: Path of the JSON snapshot to read.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If the snapshot is malformed or has the wrong schema.
            KeyError: If a required control key is missing.
            TypeError: If a control value has the wrong type.
            FileNotFoundError: If the snapshot names a .plt that is missing.
        """
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        params = load_params_from_dict(payload)
        plan = resolve_restore_plan(
            params,
            current_plt_path=session.plt_path,
            current_atom_number=session.atom_number,
            source_path=os.path.abspath(path),
        )
        apply_restore_plan(plan)
        # Clear basin caches to force recomputation with the current filtering
        # logic. Old saved params may have basin data computed without the latest
        # filtering rules (e.g., monkey saddle branch filtering).
        global _minimum_basins_cache, _maximum_basins_cache
        _minimum_basins_cache = None
        _maximum_basins_cache = None
        _basin_integrals_cache.clear()
        state.basin_integration_results = {}
        state.sphere_total_integrals = {}
        state.minimum_basins = None
        state.maximum_basins = None
        state.topology_validation = None
        state.topology_validation_text = "not assessed yet"
        state.params_last_loaded_path = os.path.abspath(path)
        print(f"[sphere_viewer] Parameters loaded from: {os.path.abspath(path)}")

    @ctrl.add("save_parameters")
    def save_parameters() -> None:
        """Write every editable control, context, camera and metric to JSON.

        Diagnostic capture for reproducing an observed viewer state in
        headless scripts. The snapshot goes to
        ``unique_params_path(plt_file, atom_num, stamp)`` next to the .plt
        file, with ``indent=2`` and sorted keys for stable diffs. The name
        carries the save instant (``..._atom1_20261205T153350Z_params.json``)
        and a ``_2``/``_3`` suffix on a same-second collision, so a save never
        overwrites an earlier snapshot -- these files are how an observation is
        reproduced, and the second click used to destroy the first. The same
        instant is written to the payload's ``timestamp_utc``, so a file on
        disk and the session that produced it always agree. The absolute path
        is printed to the terminal and mirrored into
        ``state.params_last_saved_path`` for the drawer confirmation chip.
        The write is a pure state read, so no pipeline recompute is needed.
        """
        global _minimum_basins_cache, _maximum_basins_cache, _connection_graph
        try:
            # Ensure Stage 2 basin discovery has run before exporting derived
            # metrics so snapshots saved from Assign Topology remain complete.
            if basins_dirty:
                update_basin_discovery()
            # Clear the Python-object caches before serialization. They hold
            # MinimumBasin/MaximumBasin class instances that are not JSON-safe;
            # the serialized versions (state.minimum_basins, state.maximum_basins)
            # are what gets saved. The caches are computed on load, so they don't
            # need to persist.
            _minimum_basins_cache = None
            _maximum_basins_cache = None
            _connection_graph = None
            # One instant for both the filename and the payload's
            # timestamp_utc, so the two can never disagree.
            save_instant = snapshot_timestamp()
            payload = save_params_to_dict(
                state,
                plt_path=session.plt_path,
                atom_info={
                    **session.atom_info,
                    "field_items": session.field_items,
                },
                atom_num=session.atom_number,
                camera=capture_current_camera(),
                camera_center=session.center,
                timestamp=save_instant,
            )
            # Note: basin_integration_results is now in PARAM_METRIC_KEYS so it goes into
            # derived_metrics automatically via state.basin_integration_results (synced by
            # _run_basin_integration).  No separate top-level injection needed.
            out_path = unique_params_path(
                session.plt_path,
                session.atom_number,
                save_instant,
                atom_name=str(session.atom_info.get("atom_name", "")),
            )
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
            state.params_last_saved_path = out_path
            print(f"[sphere_viewer] Parameters saved to: {out_path}")
        except OSError as exc:
            print(f"[sphere_viewer] Parameter save failed: {exc}")
        else:
            # The memory entry for the pair on screen travels with the save.
            capture_memory_entry()
            flush_viewer_memory()

    @ctrl.add("export_boundary_overlay")
    def export_boundary_overlay() -> None:
        """Write the basin boundaries and CPs on screen to an overlay file.

        The mirror of "Save Parameters" for GEOMETRY: a pure state read, with no
        pipeline recompute. It reads the live caches -- the vertex table the
        rings chain, the lazily-computed refinement of both kinds, the basin
        centres and the launch seeds -- and hands them to the same
        :func:`export_overlay.overlay_from_sources` the headless CLI calls, so
        the file the button writes and the file the tool writes cannot drift.

        The level is the highest the operator has switched ON, per kind: level 2
        where "Refine ... (Smooth)" is on, level 1 where the level-1 switch is
        on, and the Step 3 ring otherwise. That is the boundary as it appears on
        screen, which is what was asked for; a ring whose smoothed curve is
        missing falls back per ring inside the builder.

        Geodesic fallbacks are KEPT. The viewer's "Show Geodesic Fallbacks"
        switch hides them on screen, but a boundary with a segment deleted is
        not a boundary, so the file carries the complete ring and records how
        many of its edges the field refused to trace.

        The file lands beside the ``.plt`` as ``<stem>_<name>.overlay.json``,
        the project's derived-file rule. Failures are printed and mirrored into
        ``state.overlay_export_error`` -- never raised into the trame event loop.
        """
        # Imported here, not at module scope: export_overlay pulls in
        # diagnose_params, which imports THIS module, so a top-level import
        # would be a cycle. The format itself (basin_overlay) is pure and is
        # imported at the top.
        from gba_topology2.export_overlay import (
            POLARITY_TO_KIND,
            OverlaySources,
            overlay_from_sources,
            saddle_row,
        )

        try:
            name = str(state.overlay_export_name or "").strip()
            if not name:
                raise ValueError(
                    "The overlay needs a name -- it is the filename and the "
                    "entry in the import dropdown"
                )
            polarity = str(state.overlay_export_polarity or "maximum")
            kinds = (
                ["descent", "ascent"]
                if polarity == "both"
                else [POLARITY_TO_KIND[polarity]]
            )
            if not runtime_vertex_targets:
                raise RuntimeError(
                    "There is no connection graph to export: the topology has "
                    "not been computed for this field. Turn on a basin or "
                    "boundary switch first, then export."
                )
            # The lazy path, on purpose: calling the viewer's own accessors means
            # the export computes the refinement exactly the way a toggle does,
            # with the same inputs and the same cache, and pays for it once.
            refined_by_kind = {k: _refined_connections(k) for k in kinds}
            smoothed_by_kind: dict[str, Any] = {}
            level = LEVEL_GEODESIC
            for kind in kinds:
                l1_key, l2_key = refine_switch_keys(kind)
                l1_on, l2_on = (
                    bool(getattr(state, l1_key)),
                    bool(getattr(state, l2_key)),
                )
                smoothed_by_kind[kind] = (
                    _smoothed_connections(kind, refined_by_kind[kind])
                    if l1_on and l2_on
                    else []
                )
                level = max(level, resolve_export_level(l1_on, l2_on))
            sources = OverlaySources(
                vertex_targets=list(runtime_vertex_targets),
                cp_rows=_state_list(state.basin_centers_list, "basin_centers_list"),
                saddle_rows=[saddle_row(s) for s in runtime_seeds],
                refined_by_kind=refined_by_kind,
                smoothed_by_kind=smoothed_by_kind,
                center=session.center,
                radius=session.sphere_radius,
                plt_path=session.plt_path,
                atom_number=session.atom_number,
                atom_symbol=str(session.atom_info.get("atom_symbol", "")),
                field_name=str(state.selected_field or ""),
            )
            overlay = overlay_from_sources(
                sources,
                name=name,
                polarity=polarity,
                level=level,
            )
            out_path = default_overlay_path(session.plt_path, name)
            write_overlay(overlay, out_path)
            state.overlay_last_exported_path = out_path
            state.overlay_export_summary = overlay_summary(overlay)
            state.overlay_export_error = ""
            print(f"[sphere_viewer] Boundary overlay written to: {out_path}")
            print(state.overlay_export_summary)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ) as exc:
            state.overlay_export_error = str(exc)
            print(f"[sphere_viewer] Boundary overlay export failed: {exc}")
        # A successful write changes the library beside the .plt, so refresh the
        # dropdown here rather than making the operator re-open it to find the
        # file they just made.
        refresh_overlay_library()

    @ctrl.add("refresh_overlay_library")
    def refresh_overlay_library() -> None:
        """Rescan the directory beside the .plt for overlay files.

        The whole directory, not only this dataset's companions: the
        cross-system comparison -- the undistorted basins drawn on the stretched
        crystal -- has a file named after the dataset it came FROM, which does
        not match the open stem. This dataset's overlays are listed first and
        the rest are labelled with their full stem+name, so the two are never
        confused.
        """
        try:
            plt_path = str(session.plt_path or "")
            paths = list_directory_overlays(plt_path)
        except (OSError, ValueError, TypeError) as exc:
            print(f"[sphere_viewer] Overlay library scan failed: {exc}")
            state.overlay_library = []
            return
        state.overlay_library = overlay_library_rows(plt_path, paths)

    @ctrl.add("open_overlay_dialog")
    def open_overlay_dialog() -> None:
        """Open the "Import Overlay" dialog.

        The library is rescanned on open, and any earlier error is cleared, so
        the dialog never shows a stale listing or a stale complaint.
        """
        refresh_overlay_library()
        state.overlay_import_error = ""
        state.overlay_dialog_open = True

    @ctrl.add("close_overlay_dialog")
    def close_overlay_dialog() -> None:
        """Close the "Import Overlay" dialog without importing anything."""
        state.overlay_dialog_open = False
        state.overlay_dialog_file = None

    @ctrl.add("import_boundary_overlay")
    def import_boundary_overlay(
        path: str = "", switches_from_file: bool = True
    ) -> None:
        """Load a boundary overlay and make it the layer on screen.

        Two routes, mirroring "Load Parameters": ``path`` names a file from the
        library beside the .plt, and with no ``path`` the browser-uploaded file
        from the dialog is used -- which is how an overlay written on one
        machine lands on another. The parsed overlay replaces any current one;
        it is NOT merged, because two boundaries drawn in the same colours are
        not readable and the operator's mental model is "the rho basins", one at
        a time.

        Args:
            path: Absolute path of an ``.overlay.json`` from the library, or
                empty to import the file chosen in the dialog.
            switches_from_file: Set the three display switches from what the file
                contains. True for an operator-initiated import -- loading a
                layer and seeing nothing is the inverse of "toggle draws
                nothing". False when a params snapshot restores the layer,
                because the snapshot's own switch values record what was on
                screen and must win.
        """
        nonlocal runtime_overlay
        try:
            if path:
                overlay = read_overlay(str(path))
                resolved = os.path.abspath(str(path))
            else:
                uploaded = _state_dict(state.overlay_dialog_file, "overlay_dialog_file")
                content = _uploaded_file_content(uploaded)
                if content is None:
                    raise ValueError("No overlay file was chosen")
                overlay = overlay_from_dict(json.loads(content.decode("utf-8")))
                resolved = str(uploaded.get("name", "") or "(uploaded file)")
            runtime_overlay = overlay
            state.active_overlay = overlay_to_dict(overlay)
            state.overlay_last_imported_path = resolved
            state.overlay_import_summary = overlay_summary(overlay)
            state.overlay_import_error = ""
            state.overlay_dialog_open = False
            state.overlay_dialog_file = None
            # Importing a layer and seeing nothing is the inverse of the
            # "toggle draws nothing" failure, so the switches follow the file:
            # maximum rings if it has them, minimum rings if it has them, the CP
            # glyphs always. The operator turns pieces off from there, and the
            # switches land in the next params snapshot.
            if switches_from_file:
                state.show_overlay_max = bool(overlay.rings_of("maximum"))
                state.show_overlay_min = bool(overlay.rings_of("minimum"))
                state.show_overlay_cps = bool(overlay.cps)
            _emit_boundary_overlay()
            request_view_update()
            print(f"[sphere_viewer] Boundary overlay loaded from: {resolved}")
            print(state.overlay_import_summary)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as exc:
            # The overlay is left as it was: a failed import must not blank the
            # layer the operator is looking at.
            state.overlay_import_error = str(exc)
            print(f"[sphere_viewer] Boundary overlay import failed: {exc}")

    @ctrl.add("import_overlay_from_upload")
    def import_overlay_from_upload() -> None:
        """Import the file chosen in the "Import Overlay" dialog.

        The zero-argument form of :func:`import_boundary_overlay` -- the dialog's
        button must not be able to pass a path.
        """
        import_boundary_overlay()

    @ctrl.add("import_overlay_from_library")
    def import_overlay_from_library() -> None:
        """Import the overlay chosen in the library dropdown.

        A thin wrapper so the button can pass no arguments: the path lives in
        ``state.overlay_import_path``, and the dropdown's rows are absolute paths.
        """
        selected = str(state.overlay_import_path or "").strip()
        if not selected:
            state.overlay_import_error = (
                "Pick an overlay from the list first, or use "
                '"Import from File..." to choose one from anywhere'
            )
            return
        import_boundary_overlay(selected)

    @ctrl.add("clear_boundary_overlay")
    def clear_boundary_overlay() -> None:
        """Drop the imported overlay and its actors.

        The confirmation chip and summary are kept -- they describe the last
        import, and "what did I just load?" is a fair question after clearing.
        """
        nonlocal runtime_overlay
        runtime_overlay = None
        state.active_overlay = None
        state.overlay_import_error = ""
        _emit_boundary_overlay()
        request_view_update()

    @ctrl.add("load_parameters")
    def load_parameters(params_path: str = "") -> None:
        """Restore the viewer from a parameter snapshot.

        The snapshot may name a different .plt, a different atom and a
        different field; the viewer opens whatever it asks for. Failures
        are reported in the terminal and surfaced in the drawer's status
        chip rather than raised into the trame event loop.

        Args:
            params_path: Path of the JSON snapshot to read.
        """
        if not params_path:
            state.params_load_error = "No parameter file selected"
            return
        try:
            load_params_from_file(params_path)
            state.params_load_error = ""
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            state.params_load_error = str(exc)
            print(f"[sphere_viewer] Parameter load failed: {exc}")

    @ctrl.add("open_load_dialog")
    def open_load_dialog() -> None:
        """Open the "Load Parameters" dialog.

        Any previous error is cleared so the dialog never shows a stale
        message from an earlier attempt.
        """
        state.params_load_error = ""
        state.load_dialog_open = True

    @ctrl.add("close_load_dialog")
    def close_load_dialog() -> None:
        """Close the "Load Parameters" dialog without loading anything."""
        state.load_dialog_open = False
        state.load_dialog_file = None

    @ctrl.add("confirm_load_parameters")
    def confirm_load_parameters() -> None:
        """Load the file chosen in the "Load Parameters" dialog.

        The file is read from the uploaded content, so it does not need to
        exist at a path the server knows about.
        """
        uploaded = _state_dict(state.load_dialog_file, "load_dialog_file")
        content = _uploaded_file_content(uploaded)
        if content is None:
            state.params_load_error = "No parameter file selected"
            return
        try:
            payload = json.loads(content.decode("utf-8"))
            params = load_params_from_dict(payload)
            plan = resolve_restore_plan(
                params,
                current_plt_path=session.plt_path,
                current_atom_number=session.atom_number,
                source_path=str(uploaded.get("name", "")),
            )
            apply_restore_plan(plan)
            state.params_load_error = ""
            state.params_last_loaded_path = str(uploaded.get("name", ""))
            state.load_dialog_open = False
            state.load_dialog_file = None
            print(
                "[sphere_viewer] Parameters loaded from: "
                f"{state.params_last_loaded_path}"
            )
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            state.params_load_error = str(exc)
            print(f"[sphere_viewer] Parameter load failed: {exc}")

    @ctrl.add("select_basin_center_from_list")
    def select_basin_center_from_list(basin_id: str) -> None:
        for bc in _state_list(state.basin_centers_list, "basin_centers_list"):
            if bc.get("id") == basin_id:
                select_basin_center(bc)
                return

    @ctrl.add("select_saddle")
    def select_saddle(saddle_id: str | None) -> None:
        """Show every ascent branch that leaves one saddle.

        The connection table is keyed by the seed's ``saddle_id``, which is the
        CP's own ``id_label`` (``SAD_<vertex>`` for a raw saddle, ``E-SAD_MC18``
        for an effective one), so the join is exact. Selecting a saddle clears the
        maximum selection: the overlay has two ends, and the drawer table shows
        one at a time.

        Args:
            saddle_id: The seed id to show, or None to clear the overlay.
        """
        if saddle_id is not None and state.selected_basin_center is not None:
            select_basin_center(None)
        state.selected_saddle_id = saddle_id
        _emit_max_arcs(None, saddle_id=saddle_id)
        # Basin Step 4: the vertex arcs are the saddle's other half. Selecting a
        # saddle shows both what its branches RUN INTO (Step 3) and what they are
        # VERTICES of (Step 4); clearing the saddle clears both.
        _emit_vertex_arcs(saddle_id)
        render_window.Render()
        request_view_update()

    @ctrl.add("select_saddle_from_list")
    def select_saddle_from_list(saddle_id: str) -> None:
        """Row-click entry point for the saddle selection.

        Args:
            saddle_id: The seed id of the clicked row's saddle.
        """
        if saddle_id in runtime_seed_ids:
            select_saddle(saddle_id)

    @ctrl.add("clear_basin_center_selection")
    def clear_basin_center_selection() -> None:
        select_basin_center(None)

    @ctrl.add("toggle_combine_designation")
    def toggle_combine_designation(unit_id: str | None = None) -> None:
        """Toggle a reduction unit in/out of the pending combine set.

        Args:
            unit_id: Unit id to toggle; defaults to ``selected_cluster['id']``.
        """
        target = unit_id
        if not target and isinstance(state.selected_cluster, dict):
            target = state.selected_cluster.get("id")
        if not isinstance(target, str) or not target:
            return
        current = _state_str_list(state.override_selection, "override_selection")
        if target in current:
            current = [uid for uid in current if uid != target]
        else:
            current.append(target)
        state.override_selection = current
        state.override_message = ""
        render_window.Render()
        request_view_update()

    @ctrl.add("combine_designated_units")
    def combine_designated_units() -> None:
        """Combine the designated units into one local ``LC#`` union."""
        designated = [
            uid
            for uid in _state_str_list(state.override_selection, "override_selection")
            if uid
        ]
        if len(designated) < 2:
            state.override_message = "Designate at least two units to combine."
            request_view_update()
            return
        current = _state_dict(state.local_overrides, "local_overrides")
        combines = [s for s in current.get("combines", []) if isinstance(s, dict)]
        next_index = 1
        for spec in combines:
            cid = str(spec.get("id", ""))
            if cid.startswith("LC") and cid[2:].isdigit():
                next_index = max(next_index, int(cid[2:]) + 1)
        spec = {"id": f"LC{next_index}", "unit_ids": list(designated)}
        state.local_overrides = {
            "combines": combines + [spec],
            "moves": list(current.get("moves", [])),
        }
        state.override_selection = []
        state.override_message = f"Local combine {spec['id']} created."
        update_field()

    @ctrl.add("remove_local_combine")
    def remove_local_combine(combine_id: str) -> None:
        """Delete one local combine spec and rebuild the automatic topology."""
        current = _state_dict(state.local_overrides, "local_overrides")
        remaining = [
            spec
            for spec in current.get("combines", [])
            if isinstance(spec, dict) and spec.get("id") != combine_id
        ]
        state.local_overrides = {
            "combines": remaining,
            "moves": list(current.get("moves", [])),
        }
        state.override_message = f"Local combine {combine_id} removed."
        update_field()

    @ctrl.add("arm_move_selected_cp")
    def arm_move_selected_cp() -> None:
        """Arm click-to-place for the currently selected critical point."""
        target = ""
        if isinstance(state.selected_cp, dict):
            target = str(state.selected_cp.get("id_label", ""))
        if not target and isinstance(state.selected_basin_center, dict):
            target = str(state.selected_basin_center.get("id", ""))
        if not target:
            state.override_message = "Select a critical point, then click Move."
            request_view_update()
            return
        state.move_target_id = target
        state.override_message = f"Click the sphere to place {target}."
        request_view_update()

    @ctrl.add("cancel_move")
    def cancel_move() -> None:
        """Disarm the pending click-to-place move."""
        state.move_target_id = ""
        state.override_message = ""
        request_view_update()

    @ctrl.add("remove_local_move")
    def remove_local_move(target_id: str) -> None:
        """Delete one local CP move spec and rebuild the topology."""
        current = _state_dict(state.local_overrides, "local_overrides")
        remaining = [
            m
            for m in current.get("moves", [])
            if isinstance(m, dict) and m.get("target_id") != target_id
        ]
        state.local_overrides = {
            "combines": list(current.get("combines", [])),
            "moves": remaining,
        }
        state.override_message = f"Local move {target_id} removed."
        update_field()

    @ctrl.add("clear_local_overrides")
    def clear_local_overrides() -> None:
        """Drop every local combine and move and rebuild the automatic topology."""
        state.local_overrides = {"combines": [], "moves": []}
        state.override_selection = []
        state.move_target_id = ""
        state.override_message = "Local overrides cleared."
        update_field()

    def _rehydrate_ascent_rows() -> list[MaxConnection]:
        """Rebuild the ascent table from its JSON rows.

        The rehydrator is dataclass-driven and None-safe: a stored null on an
        Optional field (``cross_track_deg`` = "nothing was hit") is a legitimate
        value, and the hand-written ``float(get(...))`` it replaced turned every
        such row into a swallowed TypeError — silently emptying the arc table so
        no basin rings existed.

        Returns:
            One MaxConnection per row; a row that cannot be read is dropped
            LOUDLY, per row, because a dropped arc changes the topology and a
            silent drop made a 4-of-4 failure look like a field with no
            connections at all.
        """
        conns: list[MaxConnection] = []
        for conn_dict in _state_list(
            state.max_connections_list, "max_connections_list"
        ):
            try:
                conns.append(connection_from_state_dict(conn_dict))
            except (KeyError, ValueError, TypeError) as exc:
                print(
                    "[sphere_viewer] basin topology: dropped arc "
                    f"{conn_dict.get('saddle_id', '?')}"
                    f"[{conn_dict.get('branch_index', '?')}]: {exc}"
                )
        return conns

    def _rehydrate_descent_rows() -> list[MinConnection]:
        """Rebuild the descent table (basin v10's adjacency) from its JSON rows.

        Returns:
            One MinConnection per row, with the same loud per-row drop as
            :func:`_rehydrate_ascent_rows`.
        """
        descents: list[MinConnection] = []
        for desc_dict in _state_list(
            state.min_connections_list, "min_connections_list"
        ):
            try:
                descents.append(min_connection_from_state_dict(desc_dict))
            except (KeyError, ValueError, TypeError) as exc:
                print(
                    "[sphere_viewer] basin topology: dropped descent "
                    f"{desc_dict.get('saddle_id', '?')}"
                    f"[{desc_dict.get('branch_index', '?')}]: {exc}"
                )
        return descents

    def _basin_center_objects() -> list[BasinCenter]:
        """Rebuild the basin-center pool from the UI rows.

        One builder for both polarities, so the two sides of the duality cannot
        disagree about what a center is.

        Returns:
            Every basin center, raw and effective, in table order.
        """
        return [
            BasinCenter(
                center_id=str(bc.get("id", "")),
                polarity=str(bc.get("polarity", "maximum")),
                position=tuple(bc.get("position", (0.0, 0.0, 0.0))),  # type: ignore
                value=float(bc.get("value", 0.0)),
                is_effective=bool(bc.get("is_effective", False)),
                vertex_id=int(bc.get("vertex_id", -1)),
                origin_id=(str(bc["origin_id"]) if bc.get("origin_id") else None),
                net_index=int(bc.get("net_index", 1)),
                member_count=int(bc.get("member_count", 1)),
            )
            for bc in _state_list(state.basin_centers_list, "basin_centers_list")
        ]

    # basin v11 render groups: the actor sets, keyed by basin-centre polarity.
    # A closure local, NOT state: vtkActors are not JSON-safe, and `state` is
    # serialized into SAVE PARAMETERS. The renderer's actor list is the draw
    # order, so "which group is visible" is a question about the contents of
    # these two lists, and swapping a group's actors is the occlusion rule.
    basin_groups: dict[str, list[vtkActor]] = {"minimum": [], "maximum": []}

    def _basin_group_geometry(
        polarity: str,
        rows: Sequence[Mapping[str, Any]],
    ) -> vtkPolyData:
        """Build one basin group's polylines from its projected rows.

        The geometry pipeline is the arc pipeline: a centred polyline lifted 2%
        off the sphere and mapped about the nucleus, because the arcs arrive in
        the world frame. One polydata per polarity group is what makes a group
        swap cheap: the group is an actor, and an actor is what a renderer
        removes.

        Args:
            polarity: The basin centre's polarity, for the lift (identical for
                both sides) -- kept as an argument so the caller's intent is
                explicit at every site.
            rows: Projected render rows, each carrying ``arc_points``.

        Returns:
            A polydata holding every arc, empty when there are none.
        """
        pts = vtkPoints()
        cells = vtkCellArray()
        for row in rows:
            points = list(row.get("arc_points") or [])
            if len(points) < 2:
                continue
            base = pts.GetNumberOfPoints()
            for p in points:
                lifted = to_global(
                    radial_offset(to_local(p, session.center), 1.020),
                    session.center,
                )
                pts.InsertNextPoint(lifted[0], lifted[1], lifted[2])
            cells.InsertNextCell(len(points))
            for k in range(len(points)):
                cells.InsertCellPoint(base + k)
        poly = vtkPolyData()
        poly.SetPoints(pts)
        poly.SetLines(cells)
        poly.Modified()
        return poly

    def _set_basin_visible(polarity: str, rows: Sequence[Mapping[str, Any]]) -> None:
        """Swap one basin group's actors in the renderer (not a visibility flip).

        Removing and re-adding is the whole occlusion mechanism: VTK draws
        actors in the order they were added, so a group that is not in the
        renderer cannot hide anything, and a group that is drawn second sits on
        top. A visibility flip would leave the hidden group's actors in the
        depth buffer, which is exactly the bug the occlusion rule exists to fix.

        Args:
            polarity: The basin centre's polarity whose group is being replaced.
            rows: Projected rows to draw; empty removes the group entirely.
        """
        group = basin_groups[polarity]
        for actor in group:
            renderer.RemoveActor(actor)
        group.clear()
        if not rows:
            return
        poly = _basin_group_geometry(polarity, rows)
        if poly.GetNumberOfLines() == 0:
            return
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*basin_ring_color(polarity))
        actor.GetProperty().SetLineWidth(3.0)
        renderer.AddActor(actor)
        group.append(actor)

    def _project_basin_arcs(
        center_polarity: str,
        basin_rows: Iterable[Mapping[str, Any]],
        arc_rows: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Turn serialized basin rows into drawable, classifiable render rows.

        A basin's serialized boundary arcs name ``(saddle_id, branch_index)`` and
        nothing else; the polyline lives in the connection table. This joins them
        and tags every arc with the two facts the gate and the occlusion rule
        need, so neither the drawer nor the classifier re-derives them:

        * ``kind`` -- a RING reaches an endpoint with a measured separation; a
          RAY is a branch that left the saddle and never closed (the endpoint is
          null, or the arc was chased by the gradient fallback).
        * ``occluders`` -- the attractors whose stable shell hides a basin of the
          opposite polarity. A ring terminating on a MAXIMUM occludes; a ring on
          a minimum is the inner shell and does not, for the same reason the
          center CP inside its own occluding shell is a no-op. A ray's occluder
          is its HIT, never its endpoint.

        Args:
            center_polarity: ``"minimum"`` or ``"maximum"`` -- which side of the
                duality these basins belong to.
            basin_rows: Serialized basins (``serialize_minimum_basins`` /
                ``serialize_maximum_basins`` values) for the centres on screen.
            arc_rows: The connection table rows carrying ``arc_points`` for those
                (saddle, branch) keys.

        Returns:
            One row per boundary arc, in basin order, each with the arc's own
            ``polarity`` (the centre it bounds) for the group split.
        """
        by_key = {
            (str(r.get("saddle_id", "")), int(r.get("branch_index", 0))): r
            for r in arc_rows
        }
        out: list[dict[str, Any]] = []
        for basin in basin_rows:
            for arc in basin.get("boundary_arcs") or []:
                key = (str(arc.get("saddle_id", "")), int(arc.get("branch_index", 0)))
                src = by_key.get(key)
                if src is None:
                    # The basin names an arc the table no longer has: a stale
                    # cache against a rebuilt table. Loud, because a ring that
                    # silently loses one side reads as a smaller basin.
                    print(
                        "[sphere_viewer] basin projection: no arc for "
                        f"{key[0]}[{key[1]}] in basin {center_polarity}"
                    )
                    continue
                endpoint = arc.get("min_id") or arc.get("max_id")
                separation = src.get("separation_deg")
                hit = src.get("failure_gate")
                ring = endpoint is not None and separation is not None
                occluders: list[str] = []
                if ring:
                    # The far end of a ring arc is the OTHER polarity's attractor:
                    # a basin of a minimum is bounded by arcs that climb to a
                    # maximum, and those maxima are what hide a maximum's ring.
                    if center_polarity == "minimum":
                        occluders = ["maximum"]
                elif hit in RAYCAST_OCCLUDERS:
                    occluders = [str(hit)]
                out.append(
                    {
                        "saddle_id": key[0],
                        "branch_index": key[1],
                        "polarity": center_polarity,
                        "endpoint_id": endpoint,
                        "separation_deg": separation,
                        "kind": "ring" if ring else "ray",
                        "occluders": occluders,
                        "verified": bool(src.get("verified", False)),
                        "method": str(src.get("method", "geodesic")),
                        "arc_points": [list(p) for p in (src.get("arc_points") or [])],
                    }
                )
        return out

    def _effective_arc_rows(
        kind: str,
        base_rows: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Overlay the refined boundary rows onto the drawn connection rows.

        The ring the basin rule builds now names branches the refinement
        designates (a raw branch whose ray was occluded has no endpoint). The
        raw table would then join that arc to the WRONG polyline -- the partial
        trace that ended at the blocker -- so the drawn ring would not be the
        ring that was integrated. Every branch the refinement targets takes the
        refined endpoint, polyline and separation here; every other row is kept
        exactly as drawn (including a smoothing pass's points).

        Args:
            kind: ``"descent"`` (maximum basin ring) or ``"ascent"`` (minimum
                basin ring).
            base_rows: The drawn connection rows for that table.

        Returns:
            One row per base row, refined where the refinement targets it.
        """
        refined = {(r.saddle_id, r.branch_index): r for r in _refined_connections(kind)}
        out: list[dict[str, Any]] = []
        for row in base_rows:
            key = (str(row.get("saddle_id", "")), int(row.get("branch_index", 0)))
            ref = refined.get(key)
            new = dict(row)
            if ref is not None and ref.target_id:
                new["status"] = "connected"
                new["verified"] = True
                new["failure_gate"] = None
                new["separation_deg"] = float(ref.great_circle_deg)
                new["arc_points"] = [list(p) for p in ref.points]
                if kind == "descent":
                    new["min_id"] = ref.target_id
                else:
                    new["max_id"] = ref.target_id
            out.append(new)
        return out

    def _classify_basin_group(polarity: str) -> dict[str, Any]:
        """Classify the basin group of one polarity, from the render truth.

        Thin wrapper so the drawer and the classifier read the SAME list
        (``state.min_basin_arcs`` / ``state.max_basin_arcs``) -- the screen shows
        exactly what the warning describes, which is the entire point of
        computing the two in one function.

        Args:
            polarity: The basin centre's polarity.

        Returns:
            The :func:`classify_basin_connection` summary for that group.
        """
        rows = _state_list(
            state.max_basin_arcs if polarity == "maximum" else state.min_basin_arcs,
            f"{polarity}_basin_arcs",
        )
        return classify_basin_connection(polarity, rows, basin_ring_gate_deg(polarity))

    def _apply_basin_groups() -> None:
        """Draw both basin groups in the occlusion order, then report.

        One pass over the full set (see :func:`basin_draw_order`): which groups
        are visible is decided before anything is drawn, so a maximum ring hiding
        a minimum ring is one event with one message, not two interleaved
        drawing decisions.

        Exception: with BOTH show-all switches on the operator has asked for the
        two families side by side, so both groups are pinned and drawn -- the
        mutual hiding is accepted (the maximum rings sit on top, per z-order
        primacy) instead of silently superseding the minimum set.
        """
        rows: dict[str, list[dict[str, Any]]] = {
            "minimum": _state_list(state.min_basin_arcs, "min_basin_arcs"),
            "maximum": _state_list(state.max_basin_arcs, "max_basin_arcs"),
        }
        # A group is on screen when EITHER of its two switches is on: the
        # selection-driven one (which draws only the selected centre's basin, and
        # is filtered out of `rows` by the compute function) and the
        # show-all one. The keys are the real toggle names, not a paraphrase.
        show: dict[str, bool] = {
            "minimum": bool(state.show_basin_for_selected_minimum)
            or bool(state.show_all_minimum_basins),
            "maximum": bool(state.show_basin_for_selected_maximum)
            or bool(state.show_all_maximum_basins),
        }
        visible: dict[str, list[dict[str, Any]]] = {"minimum": [], "maximum": []}
        # Both show-all switches on => show both sets: pin the pair so the
        # occlusion pass cannot drop the minimum group under a maximum ring.
        # Every other toggle combination keeps the v11 rule (pinned = empty).
        pinned: set[str] = set()
        if bool(state.show_all_minimum_basins) and bool(state.show_all_maximum_basins):
            pinned = {"minimum", "maximum"}
        ring_rows = [r for g in rows.values() for r in g]
        for polarity in basin_draw_order(ring_rows, pinned=pinned):
            if show[polarity]:
                visible[polarity] = rows[polarity]
        for polarity in ("minimum", "maximum"):
            _set_basin_visible(polarity, visible[polarity])
        # The render truth the drawer and the classifier report from, written
        # back as the per-polarity active-basin id lists the UI counts.
        for polarity in ("minimum", "maximum"):
            ids = sorted({str(r.get("endpoint_id")) for r in visible[polarity]})
            if polarity == "maximum":
                state.active_max_basins = ids
            else:
                state.active_min_basins = ids
        # The counts the drawer prints, computed once from what was drawn.
        #
        # Six switches in this drawer draw the ONE centre named by the current
        # selection (Step 3 ring, Step 4 basin, Step 4 refinement, both
        # polarities). With no selection they draw nothing -- correct, and
        # invisible, because the panel that reports basin status opens only for a
        # group that drew something. So the state publishes, per polarity, the
        # sentence naming the switches that are waiting on a selection. Empty
        # means nothing is pending, and the panel keeps its old gate.
        pending: dict[str, str] = {}
        for pol in ("minimum", "maximum"):
            features = selection_scoped_pending(
                state.selected_minimum_id
                if pol == "minimum"
                else state.selected_maximum_id,
                SELECTION_SCOPED_SWITCHES[pol],
                lambda key: bool(getattr(state, key)),
            )
            pending[pol] = selection_pending_message(pol, features)
        state.basin_selection_pending = pending
        state.basin_group_stats = {
            "minimum": classify_basin_connection(
                "minimum",
                visible["minimum"],
                basin_ring_gate_deg("minimum"),
                selection_pending=basin_selection_pending(
                    state.selected_minimum_id,
                    bool(state.show_basin_for_selected_minimum),
                    bool(state.show_all_minimum_basins),
                ),
            ),
            "maximum": classify_basin_connection(
                "maximum",
                visible["maximum"],
                basin_ring_gate_deg("maximum"),
                selection_pending=basin_selection_pending(
                    state.selected_maximum_id,
                    bool(state.show_basin_for_selected_maximum),
                    bool(state.show_all_maximum_basins),
                ),
            ),
        }

    def _publish_topology_validation(polarity: str, side_report: dict) -> None:
        """Merge one polarity's validation verdicts into the viewer state.

        Args:
            polarity: ``"minimum"`` or ``"maximum"`` -- the side being
                refreshed (the other side keeps its last verdicts).
            side_report: One polarity section of
                :func:`validate_basin_topology`'s report.
        """
        current = dict(state.topology_validation or {})
        empty: dict = {"n_basins": 0, "n_valid": 0, "per_basin": {}}
        current.setdefault("minimum", empty)
        current.setdefault("maximum", empty)
        current[polarity] = side_report
        current["valid"] = all(
            side["n_valid"] == side["n_basins"]
            for side in (current["minimum"], current["maximum"])
        )
        state.topology_validation = current
        min_side, max_side = current["minimum"], current["maximum"]
        state.topology_validation_text = (
            f"{'VALID' if current['valid'] else 'INVALID'} -- "
            f"min {min_side['n_valid']}/{min_side['n_basins']}, "
            f"max {max_side['n_valid']}/{max_side['n_basins']}"
        )
        for basin_id, verdict in side_report["per_basin"].items():
            if not verdict["valid"]:
                for reason in verdict["reasons"]:
                    print(
                        f"[sphere_viewer] Invalid {polarity} basin {basin_id}: {reason}"
                    )

    def _ensure_maximum_basins() -> dict[str, MaximumBasin]:
        """Fill and return the maximum-basin cache without painting.

        Builds the cache once from the ascent/descent tables with the refined
        boundary folded in -- the same tables the render and the integration
        use -- and publishes the serialized topology to
        ``state.maximum_basins``.  Split out of
        :func:`compute_and_show_max_basin` so the CSV export can read every
        maximum basin without touching the scene.

        Returns:
            The maximum-basin cache keyed by maximum id (empty on failure).
        """
        global _maximum_basins_cache
        if _maximum_basins_cache is None:
            conn_objs = _rehydrate_ascent_rows()
            descent_objs = _rehydrate_descent_rows()
            centers = _basin_center_objects()
            # The refined boundary (designated endpoints + traced polylines)
            # folded into the raw tables: a raw branch whose ray was occluded
            # has no endpoint, and a ring built from raw tables loses that edge.
            conn_eff, descent_eff = effective_boundary_tables(
                conn_objs,
                descent_objs,
                _refined_connections("ascent"),
                _refined_connections("descent"),
            )
            try:
                _maximum_basins_cache = find_maximum_basins(
                    conn_eff, centers, descent_eff
                )
            except (ValueError, Exception):
                _maximum_basins_cache = {}
            # Export the topology the render below draws, with the shared
            # serializers, so a saved params file and a diagnose_params results
            # file diff field-for-field against each other on BOTH sides. The
            # minimum side's export is left to compute_and_show_basin, which
            # already owns it; only the new key is written here.
            state.maximum_basins = serialize_maximum_basins(_maximum_basins_cache)
            # Validate the hill-side topology just computed against the SAME
            # effective tables the render draws from when the opt-in toggle is
            # enabled; failures print per-basin reasons and refresh the drawer
            # verdict line.
            if state.validate_basin_topology_enabled:
                try:
                    _report = validate_basin_topology(
                        {},
                        _maximum_basins_cache,
                        conn_eff,
                        descent_eff,
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    print(f"[sphere_viewer] topology validation failed: {exc}")
                else:
                    _publish_topology_validation("maximum", _report["maximum"])
        return _maximum_basins_cache or {}

    @ctrl.add("compute_and_show_max_basin")
    def compute_and_show_max_basin(maximum_id: str | None = None) -> None:
        """Lazily compute a maximum's basin boundary and draw it (basin v11).

        The mirror of :func:`compute_and_show_basin`, down to the lazily filled
        cache and the export written beside it: the adjacency comes from the
        ASCENT table (which saddles climb into this maximum) and the boundary
        geometry is the DESCENT table (the saddle->minimum arcs that fall away
        from them). Both tables are rehydrated by the shared helpers, so a null
        on an Optional field is a value here, as it is on the minimum side.

        Args:
            maximum_id: Maximum CP ID to show, or None for "show all" mode.
        """
        cache = _ensure_maximum_basins()
        drawn_ids: list[str] = []
        if state.show_all_maximum_basins:
            drawn_ids = sorted(cache)
        elif (
            state.show_basin_for_selected_maximum
            and maximum_id is not None
            and maximum_id in cache
        ):
            drawn_ids = [maximum_id]
        drawn_basins: list[MaximumBasin] = [cache[mid] for mid in drawn_ids]

        basin_rows = list(
            serialize_maximum_basins({b.maximum_id: b for b in drawn_basins}).values()
        )
        state.max_basin_arcs = _project_basin_arcs(
            "maximum",
            basin_rows,
            _effective_arc_rows(
                "descent",
                _state_list(state.min_connections_list, "min_connections_list"),
            ),
        )
        _apply_basin_groups()
        stats = state.basin_group_stats or {}
        for warning in stats.get("maximum", {}).get("warnings", []):
            print(f"[sphere_viewer] {warning}")
        render_window.Render()
        request_view_update()

    def _ensure_minimum_basins() -> dict[str, MinimumBasin]:
        """Fill and return the minimum-basin cache without painting.

        Builds the cache once from the ascent/descent tables with the refined
        boundary folded in, and publishes the serialized topology and
        connection graph to state.  Split out of :func:`compute_and_show_basin`
        so the CSV export can read every minimum basin without repainting.

        Returns:
            The minimum-basin cache keyed by minimum id (empty on failure).
        """
        global _minimum_basins_cache, _connection_graph
        # Lazily compute basins if not cached
        if _minimum_basins_cache is None:
            conn_objs = _rehydrate_ascent_rows()
            # basin v10: the descent table, rehydrated exactly like the arcs --
            # the None-safe, dataclass-driven rehydrator, loud per-row drops.
            # These rows ARE the adjacency the boundary rule consumes.
            descents = _rehydrate_descent_rows()
            basin_centers = _basin_center_objects()

            # Compute basins: boundary = the ascent arcs at the saddles whose
            # descent drains into each minimum (basin v10 adjacency). No
            # descent table -- a v9-era file -- means no adjacency is known and
            # no rings; that is the rule's honest behavior, not a regression,
            # and the metrics above say which case the screen is in.
            # The refined boundary folded into the raw tables (same reason as
            # the maximum side: an occluded raw branch has no endpoint).
            conn_eff, descent_eff = effective_boundary_tables(
                conn_objs,
                descents,
                _refined_connections("ascent"),
                _refined_connections("descent"),
            )
            try:
                _minimum_basins_cache = find_minimum_basins(
                    conn_eff, basin_centers, descent_eff
                )
            except (ValueError, Exception):
                # Topology error or malformed data; use empty dict
                _minimum_basins_cache = {}
            # Export the topology the render below is about to draw, with the
            # shared serializers so the saved params diff field-for-field
            # against diagnose_params' results dump.
            _connection_graph = serialize_connection_graph(
                build_connection_graph(conn_objs)
            )
            state.minimum_basins = serialize_minimum_basins(_minimum_basins_cache)
            # Validate the valley-side topology just computed against the SAME
            # effective tables the render draws from when the opt-in toggle is
            # enabled.
            if state.validate_basin_topology_enabled:
                try:
                    _report = validate_basin_topology(
                        _minimum_basins_cache,
                        {},
                        conn_eff,
                        descent_eff,
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    print(f"[sphere_viewer] topology validation failed: {exc}")
                else:
                    _publish_topology_validation("minimum", _report["minimum"])
        return _minimum_basins_cache or {}

    @ctrl.add("compute_and_show_basin")
    def compute_and_show_basin(minimum_id: str | None = None) -> None:
        """Lazily compute basin boundary and update visualization.

        Called when:
        - User toggles "Show Basin Boundary For Selected Minimum" with a minimum
        - User toggles "Show All Minimum Basin Boundaries"
        - User selects a minimum

        Behavior:
        - If minimum_id is None and show_all_minimum_basins is True: draw all
        - If minimum_id is not None and show_basin_for_selected_minimum is True:
          draw only that minimum's boundary
        - Otherwise: clear basin visualization

        Args:
            minimum_id: Minimum CP ID to show, or None for "show all" mode.
        """
        cache = _ensure_minimum_basins()

        # Determine which basins to draw, project them to render rows, and let
        # the shared group pass decide what is visible (basin v11). The minimum
        # side used to funnel its ring geometry through _emit_max_arcs, the
        # selection overlay's emitter, with a polarity parameter that only ever
        # received "minimum"; it now owns a group, which is what makes the two
        # polarities orderable against each other at all.
        drawn_basins: list[MinimumBasin] = []
        if state.show_all_minimum_basins and cache:
            # Draw all basin boundaries
            drawn_basins = list(cache.values())
        elif (
            state.show_basin_for_selected_minimum
            and minimum_id
            and cache
            and minimum_id in cache
        ):
            # Draw only the selected minimum's boundary
            drawn_basins = [cache[minimum_id]]

        state.min_basin_arcs = _project_basin_arcs(
            "minimum",
            list(
                serialize_minimum_basins(
                    {b.minimum_id: b for b in drawn_basins}
                ).values()
            ),
            _effective_arc_rows(
                "ascent",
                _state_list(state.max_connections_list, "max_connections_list"),
            ),
        )
        _apply_basin_groups()
        stats = state.basin_group_stats or {}
        for warning in stats.get("minimum", {}).get("warnings", []):
            print(f"[sphere_viewer] {warning}")
        render_window.Render()
        request_view_update()

    def _collect_sphere_field_arrays() -> dict[str, npt.NDArray[np.float64]]:
        """Collect every numeric point-data field array on the atom sphere.

        Iterates ``session.field_items`` (the Select Fields dropdown entries),
        so the dict order is the dropdown order.  Built on demand so a session
        opened before the feature existed still works, and shared by the
        single-basin integration and the CSV export.

        Returns:
            Mapping from field name to the ``(V,)`` float64 vertex array;
            non-numeric or missing arrays are skipped.
        """
        pd = session.sphere_poly.GetPointData()
        all_fields: dict[str, npt.NDArray[np.float64]] = {}
        for fi in session.field_items:
            fname = fi["value"]
            fa = pd.GetArray(fname)
            if fa is None:
                continue
            try:
                all_fields[fname] = np.asarray(
                    numpy_support.vtk_to_numpy(fa), dtype=np.float64
                )
            except (TypeError, ValueError):
                pass
        return all_fields

    def _basin_positions() -> dict[str, tuple[float, float, float]]:
        """Return the world-frame focus position of every basin centre, by id.

        Returns:
            Mapping from basin-centre id (superset of the basin ids) to its
            world-frame ``(x, y, z)`` position.
        """
        out: dict[str, tuple[float, float, float]] = {}
        for bc in _state_list(state.basin_centers_list, "basin_centers_list"):
            pos = bc.get("position")
            if pos is None or len(pos) < 3:
                continue
            out[str(bc.get("id", ""))] = (
                float(pos[0]),
                float(pos[1]),
                float(pos[2]),
            )
        return out

    def _run_basin_integration(basin_id: str, polarity: str) -> None:
        """Compute field integrals over a single basin and push results to state.

        Called when the user clicks a basin AND ``integrate_basins_enabled`` is
        True AND ``show_basin_for_selected_maximum`` (or minimum) is on.  Uses
        the same boundary arcs that the render path computed, so it always
        matches the drawn basin boundary.

        Args:
            basin_id:  The ID of the basin (matches the key in the cache dict).
            polarity:  ``'maximum'`` or ``'minimum'``.
        """
        # Collect all float arrays from the sphere mesh.  We build this on
        # demand so a session opened before the feature existed still works.
        all_fields = _collect_sphere_field_arrays()

        if not all_fields:
            state.basin_integration_status = "No field arrays available"
            state.basin_integration_rows = []
            return

        # Retrieve the boundary arcs from the appropriate cache.  If the cache
        # was never populated (the user has refine_max_boundary on but hasn't
        # viewed the per-selection polygon), compute it now so integration always
        # works whenever the refined boundary pipeline has the data it needs.
        arcs: list[Any] = []
        if polarity == "maximum":
            if _maximum_basins_cache is None or basin_id not in (
                _maximum_basins_cache or {}
            ):
                compute_and_show_max_basin(basin_id)
            if _maximum_basins_cache:
                basin_obj = _maximum_basins_cache.get(basin_id)
                if basin_obj is not None:
                    arcs = get_max_basin_arcs(basin_obj)
        elif polarity == "minimum":
            if _minimum_basins_cache is None or basin_id not in (
                _minimum_basins_cache or {}
            ):
                compute_and_show_basin(basin_id)
            if _minimum_basins_cache:
                basin_obj_min = _minimum_basins_cache.get(basin_id)
                if basin_obj_min is not None:
                    arcs = get_basin_arcs(basin_obj_min)

        ring = assemble_ring_from_arcs(arcs)
        result: BasinIntegralResult = integrate_basin(
            ring,
            session.pts_np,
            session.triangles_np.astype(np.intp),
            all_fields,
            session.center,
            session.sphere_radius,
            basin_id=basin_id,
            polarity=polarity,
            subdivision=8,
        )

        state.basin_integration_id = basin_id
        state.basin_integration_polarity = polarity
        state.basin_integration_area_sr = result.area_sr
        state.basin_integration_area_a2 = result.area_a2
        state.basin_integration_status = result.status

        # Build pretty-name lookup from the field_items list (same titles as
        # the "Select Field" dropdown).
        pretty_names: dict[str, str] = {
            fi["value"]: fi["title"] for fi in session.field_items
        }
        rows = [
            {
                "field": fname,
                "pretty": pretty_names.get(fname, get_display_title(fname)),
                "integral": f"{val:.4g}",
            }
            for fname, val in sorted(result.integrals.items())
        ]
        state.basin_integration_rows = rows

        # Persist the full result dict into the params-compatible cache.  Also
        # sync state.basin_integration_results so the value is picked up by PARAM_METRIC_KEYS
        # and lands in derived_metrics of the saved params JSON, where it can be
        # diffed against diagnose_params output.
        _basin_integrals_cache[basin_id] = result.to_dict()
        state.basin_integration_results = dict(_basin_integrals_cache)

    @ctrl.add("export_basin_integrations")
    def export_basin_integrations() -> None:
        """Write the basin integration CSV beside the loaded ``.plt`` file.

        Exports the full-sphere (``Atomic Basin``) totals plus every maximum
        and every minimum basin, regardless of the Refine toggles or the
        Integrate toggle: the file is the complete partition of unity for the
        atom sphere.  The path, column layout, precision and append rules are
        shared with ``diagnose_params.py`` via
        :mod:`gba_topology2.src.basin_integration_export`.

        State written:
            ``state.sphere_total_integrals`` -- the full-sphere totals.
            ``state.basin_integration_export_path`` -- the file written.
            ``state.basin_integration_export_error`` -- empty on success.
        """
        center = (
            float(session.center[0]),
            float(session.center[1]),
            float(session.center[2]),
        )
        all_fields = _collect_sphere_field_arrays()
        if not all_fields:
            state.basin_integration_export_path = ""
            state.basin_integration_export_error = "No field arrays available"
            return

        field_names = [
            fi["value"] for fi in session.field_items if fi["value"] in all_fields
        ]
        if not field_names:
            field_names = list(all_fields)
        pretty_names: dict[str, str] = {
            fi["value"]: fi["title"] for fi in session.field_items
        }

        tris = session.triangles_np.astype(np.intp)
        try:
            sphere_totals = sphere_total_integrals(
                session.pts_np, tris, all_fields, session.sphere_radius
            )
            state.sphere_total_integrals = sphere_totals

            positions = _basin_positions()
            basins: list[BasinIntegrationRow] = []

            def _integrate_one(
                polarity: str, basin_id: str, ring: Any
            ) -> BasinIntegrationRow | None:
                """Integrate one basin's ring; None when the ring is degenerate."""
                result = integrate_basin(
                    ring,
                    session.pts_np,
                    tris,
                    all_fields,
                    session.center,
                    session.sphere_radius,
                    basin_id=basin_id,
                    polarity=polarity,
                    subdivision=8,
                )
                if not result.integrals:
                    return None
                return BasinIntegrationRow(
                    basin_name=basin_id,
                    focus=positions.get(basin_id, center),
                    integrals=result.integrals,
                )

            max_cache = _ensure_maximum_basins()
            for basin_id in sorted(max_cache):
                row = _integrate_one(
                    "maximum",
                    basin_id,
                    assemble_ring_from_arcs(get_max_basin_arcs(max_cache[basin_id])),
                )
                if row is not None:
                    basins.append(row)

            min_cache = _ensure_minimum_basins()
            for basin_id in sorted(min_cache):
                row = _integrate_one(
                    "minimum",
                    basin_id,
                    assemble_ring_from_arcs(get_basin_arcs(min_cache[basin_id])),
                )
                if row is not None:
                    basins.append(row)

            path = write_basin_integration_csv(
                plt_path=session.plt_path,
                atom_name=str(session.atom_info.get("atom_name", "")),
                sphere_center=center,
                field_names=field_names,
                pretty_names=pretty_names,
                sphere_integrals=sphere_totals,
                basins=basins,
            )
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            state.basin_integration_export_path = ""
            state.basin_integration_export_error = f"{type(exc).__name__}: {exc}"
            print(f"[sphere_viewer] Basin integration export failed: {exc}")
            return

        state.basin_integration_export_path = path
        state.basin_integration_export_error = ""
        print(f"[sphere_viewer] Basin integration CSV: {path} ({1 + len(basins)} rows)")

    # Initial pipeline update
    update_field()
    _rebuild_inset()
    render_window.Render()

    @state.change("show_molecule_inset", "molecule_inset_mode")
    def on_molecule_inset_param_change(**kwargs: Any) -> None:
        """Rebuild (or hide) the molecule inset when its switch or mode moves.

        The renderer is a handful of small primitives, so a rebuild is a few
        milliseconds; the molecule itself is cached per file and never re-read.
        """
        _rebuild_inset()
        render_window.Render()
        request_view_update()

    # UI Layout
    with SinglePageWithDrawerLayout(server, vuetify_config=VUE3_THEME_CONFIG) as layout:
        layout.title.set_text("gba_topology2: Atom Sphere ({{ atom_info.atom_name }})")
        layout.drawer.width = 400

        with layout.drawer:
            # No CSS here on purpose. ``html.Style`` renders a <style> tag inside
            # the drawer's Vue template, and Vue strips <style> from templates,
            # so nothing in a scoped block ever reaches the document. All colors
            # and edges come from VUE3_THEME_CONFIG (see the layout construction
            # above), which is the only mechanism that actually applies.
            with v3.VContainer(fluid=True, classes="pa-3"):
                # -----------------------------------------------------------------
                # WORKFLOW MODES: Assign Topology | Discover Basins | View Wedges
                #
                # The same construction trame_viewer.py uses for Viewer / SCA Tools
                # / GBA Tools: a tab bar bound to one state key. The difference is
                # what the switch drives. trame_viewer wraps each mode's controls
                # in a VWindowItem, which here would mean re-indenting the ~2,800
                # lines of controls; so every topology card carries
                # v_if="locator_mode === 'assign_topology'" and every basin card
                # carries v_if="locator_mode === 'find_basins'" instead, which
                # collapses the same way and leaves each widget's state value
                # intact. Switching mode touches no geometry: the 3D view keeps
                # exactly the image the operator finished with.
                # -----------------------------------------------------------------
                with v3.VTabs(
                    v_model=("locator_mode", LOCATOR_DEFAULT_MODE),
                    density="compact",
                    color="primary",
                    grow=True,
                    classes="mb-3 rounded elevation-1",
                ):
                    for _mode in (
                        MODE_ASSIGN_TOPOLOGY,
                        MODE_FIND_BASINS,
                        MODE_VIEW_WEDGE,
                    ):
                        v3.VTab(
                            LOCATOR_MODE_LABELS[_mode],
                            value=_mode,
                            prepend_icon=LOCATOR_MODE_ICONS[_mode],
                        )

                # Confirmation chip for the last "Save Parameters" write.
                with html.Div(v_if="params_last_saved_path", classes="mb-2"):
                    v3.VChip(
                        "Saved: {{ params_last_saved_path }}",
                        size="x-small",
                        color="success",
                        classes="font-mono",
                    )

                # Confirmation chip for the last "Load Parameters" read.
                with html.Div(v_if="params_last_loaded_path", classes="mb-2"):
                    v3.VChip(
                        "Loaded: {{ params_last_loaded_path }}",
                        size="x-small",
                        color="info",
                        classes="font-mono",
                    )

                # Error chip for a failed "Load Parameters" attempt.
                with html.Div(v_if="params_load_error", classes="mb-2"):
                    v3.VChip(
                        "Load failed: {{ params_load_error }}",
                        size="x-small",
                        color="error",
                        classes="font-mono",
                    )

                # Read-only analysis identity: which file, atom and field the
                # current topology and basins belong to. The selectors live in
                # Assign Topology; the downstream tabs only report the choice so
                # the operator always knows what the picture is of.
                with v3.VCard(
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center"
                        ):
                            v3.VIcon(
                                "mdi-information-outline",
                                classes="mr-2",
                                color="info",
                            )
                            html.Span("Current Analysis")
                        v3.VCardSubtitle(
                            "Read-only; change the atom or field in Assign Topology"
                        )
                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        with v3.VRow(dense=True):
                            with v3.VCol(cols=12):
                                html.Div(
                                    "File",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ plt_file }}",
                                    classes="text-body-2 font-weight-bold",
                                )
                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Atom",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ atom_info.atom_name }}",
                                    classes="text-body-2 font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Field",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ field_items.find(f => f.value === selected_field)?.title || selected_field }}",
                                    classes="text-body-2 font-weight-bold",
                                )

                # -----------------------------------------------------------------
                # VIEW WEDGE -- the wedge panel, and for now its ONLY control.
                #
                # The wedge viewer consumes what the basin locator produced, in
                # this same process: the topology and the boundaries are already
                # in memory, so no file and no subprocess sit between them. Two
                # controls: "Isolate wedge to be viewed" arms the picker, and a
                # click on an extremum leaves ONLY that basin's refined boundary
                # on screen; "Show all" restores the full boundary set the
                # locator handed over. Switching to this tab leaves the basin
                # image untouched -- the scene changes only on a pick.
                # -----------------------------------------------------------------
                with v3.VCard(
                    v_if=wedge_panel_v_if(),
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center"
                        ):
                            v3.VIcon(
                                LOCATOR_MODE_ICONS[MODE_VIEW_WEDGE],
                                classes="mr-2",
                                color="primary",
                            )
                            html.Span("View Wedge")
                        v3.VCardSubtitle(
                            "Pick a basin; its refined boundary stays on screen "
                            "until Show all"
                        )
                    v3.VDivider()
                    with v3.VCardText(classes="pt-3 pb-2"):
                        v3.VBtn(
                            ISOLATE_BUTTON_LABEL,
                            prepend_icon="mdi-crosshairs-question",
                            click=ctrl.arm_wedge_selection,
                            variant="tonal",
                            density="compact",
                            color="primary",
                            block=True,
                            disabled=("wedge_selection.armed",),
                        )
                        v3.VBtn(
                            SHOW_ALL_BUTTON_LABEL,
                            prepend_icon="mdi-eye",
                            click=ctrl.show_all_wedge_boundaries,
                            variant="text",
                            density="compact",
                            block=True,
                            classes="mt-1",
                        )
                        v3.VAlert(
                            "{{ wedge_status }}",
                            type="info",
                            variant="tonal",
                            density="compact",
                            classes="mt-2 text-caption",
                        )
                        with html.Div(v_if="wedge_selection.cp_id", classes="mt-2"):
                            v3.VChip(
                                "{{ wedge_selection.cp_id }}",
                                size="x-small",
                                color="primary",
                                classes="font-mono mr-1",
                            )
                            v3.VChip(
                                "{{ wedge_selection.polarity }}",
                                size="x-small",
                                variant="outlined",
                            )
                        # Wedge Step 2: the seed skeleton, scoped to the pinned
                        # basin. The slider is the operator's knob for "how many
                        # seeds does the skeleton need" -- spacing by angle, so
                        # the count follows the boundary's own total turn.
                        with html.Div(v_if="wedge_selection.cp_id", classes="mt-3"):
                            v3.VSwitch(
                                label="Show seed skeleton",
                                v_model=("show_wedge_seeds",),
                                density="compact",
                                color="secondary",
                            )
                            with html.Div(v_if="show_wedge_seeds"):
                                html.Div(
                                    "Seed spacing: {{ wedge_seed_spacing_deg }} deg",
                                    classes="text-caption mt-1",
                                )
                                v3.VSlider(
                                    min=2,
                                    max=30,
                                    step=0.5,
                                    v_model=("wedge_seed_spacing_deg",),
                                    density="compact",
                                    thumb_label=False,
                                    color="secondary",
                                )
                                v3.VAlert(
                                    "{{ wedge_seed_status }}",
                                    type="info",
                                    variant="tonal",
                                    density="compact",
                                    classes="text-caption",
                                    v_if="wedge_seed_status",
                                )
                        # Wedge Step 3: gradient paths traced from the seeds
                        # through Zone 0 of the .plt. Outward (-grad rho) is
                        # the petal wall; inward (+grad rho) is the radial-
                        # spoke check against the nucleus. The first toggle
                        # reads the volume, so the status line doubles as
                        # progress: it names the field and the terminus
                        # reason counts once the bundle lands.
                        with html.Div(v_if="wedge_selection.cp_id", classes="mt-3"):
                            v3.VSwitch(
                                label="Show gradient paths",
                                v_model=("show_wedge_paths",),
                                density="compact",
                                color="tertiary",
                            )
                            with html.Div(v_if="show_wedge_paths"):
                                with v3.VBtnToggle(
                                    v_model=("wedge_path_direction",),
                                    density="compact",
                                    divided=True,
                                    mandatory=True,
                                    classes="mt-1",
                                ):
                                    v3.VBtn(
                                        "Outward",
                                        value="outward",
                                        size="small",
                                    )
                                    v3.VBtn(
                                        "Inward",
                                        value="inward",
                                        size="small",
                                    )
                                    v3.VBtn(
                                        "Both",
                                        value="both",
                                        size="small",
                                    )
                                html.Div(
                                    "Paths trace the Zone 0 density from each"
                                    " seed; the first trace reads the volume"
                                    " and takes a few seconds.",
                                    classes="text-caption mt-1",
                                )
                                v3.VAlert(
                                    "{{ wedge_path_status }}",
                                    type="info",
                                    variant="tonal",
                                    density="compact",
                                    classes="text-caption",
                                    v_if="wedge_path_status",
                                )
                        # Wedge Step 4: the translucent sheet knitted between
                        # adjacent outward paths. Always the outward bundle
                        # (inward paths pinch to the nucleus); the trim slider
                        # is the petal height, 0 = auto (shortest path), and
                        # the rows slider is the mesh density. All re-knit
                        # from the cached paths -- dragging is free.
                        with html.Div(v_if="wedge_selection.cp_id", classes="mt-3"):
                            v3.VSwitch(
                                label="Show wedge surface",
                                v_model=("show_wedge_surface",),
                                density="compact",
                                color="secondary",
                            )
                            with html.Div(v_if="show_wedge_surface"):
                                html.Div(
                                    "Opacity: {{ wedge_surface_opacity }}",
                                    classes="text-caption mt-1",
                                )
                                v3.VSlider(
                                    min=0.05,
                                    max=1.0,
                                    step=0.05,
                                    v_model=("wedge_surface_opacity",),
                                    density="compact",
                                    thumb_label=False,
                                    color="secondary",
                                )
                                html.Div(
                                    "Trim: {{ wedge_surface_trim_a }} A"
                                    " (0 = auto: shortest path)",
                                    classes="text-caption mt-1",
                                )
                                v3.VSlider(
                                    min=0.0,
                                    max=25.0,
                                    step=0.5,
                                    v_model=("wedge_surface_trim_a",),
                                    density="compact",
                                    thumb_label=False,
                                    color="secondary",
                                )
                                html.Div(
                                    "Rows per path: {{ wedge_surface_rows }}",
                                    classes="text-caption mt-1",
                                )
                                v3.VSlider(
                                    min=8,
                                    max=64,
                                    step=1,
                                    v_model=("wedge_surface_rows",),
                                    density="compact",
                                    thumb_label=False,
                                    color="secondary",
                                )
                                v3.VAlert(
                                    "{{ wedge_surface_status }}",
                                    type="info",
                                    variant="tonal",
                                    density="compact",
                                    classes="text-caption",
                                    v_if="wedge_surface_status",
                                )

                # Atom Selector -- the FIRST control, because which atom to
                # work with is the operator's first decision. The list is the
                # atoms the .plt carries AtomSphereData for, which on a
                # partially analysed molecule is a subset of the molecule:
                # arwen.plt has 33 atoms and data for 6.
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center"
                        ):
                            v3.VIcon("mdi-target", classes="mr-2", color="primary")
                            html.Span("Atom Under Analysis")

                    v3.VDivider()
                    with v3.VCardText(classes="pt-3 pb-2"):
                        v3.VSelect(
                            label="Select Atom",
                            items=("atom_items",),
                            v_model=("selected_atom",),
                            density="compact",
                            variant="outlined",
                            classes="mb-1",
                        )
                        html.Div(
                            "{{ analyzed_atom_count }} atom(s) in "
                            "{{ plt_file }} carry sphere data. Choosing one "
                            "rebuilds the analysis on that atom.",
                            classes="text-caption text-medium-emphasis",
                        )

                # Atom & Mesh Geometry Card (Step 1 metrics)
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-1 font-weight-bold d-flex align-center"
                        ):
                            v3.VIcon("mdi-atom", classes="mr-2", color="success")
                            html.Span("Atom: {{ atom_info.atom_name }}")
                        v3.VCardSubtitle("File: {{ plt_file }}")

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        with v3.VRow(dense=True):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Mesh Vertices",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ geom_info.num_vertices }}",
                                    classes="text-body-2 font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Mesh Triangles",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ geom_info.num_triangles }}",
                                    classes="text-body-2 font-weight-bold",
                                )

                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Avg Edge Length (l_e)",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ geom_info.avg_edge_length.toFixed(4) }} Å",
                                    classes="text-body-2 font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Mesh Pitch (δθ)",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ geom_info.mesh_pitch_deg.toFixed(2) }}°",
                                    classes="text-body-2 font-weight-bold text-success",
                                )

                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Sphere Radius R ({{ geom_info.radius_source }})",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ geom_info.sphere_radius.toFixed(4) }} Å",
                                    classes="text-body-2 font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Nucleus |x₀| from origin",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ geom_info.center_offset.toFixed(4) }} Å "
                                    "({{ geom_info.center[0].toFixed(3) }}, "
                                    "{{ geom_info.center[1].toFixed(3) }}, "
                                    "{{ geom_info.center[2].toFixed(3) }})",
                                    classes="text-caption font-mono font-weight-bold text-info",
                                )

                # Field Controls
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(classes="text-subtitle-2 font-weight-bold"):
                            html.Span("Condensed Field & Mesh")

                    v3.VDivider()
                    with v3.VCardText(classes="pt-3 pb-2"):
                        v3.VSelect(
                            label="Select Field",
                            items=("field_items",),
                            v_model=("selected_field",),
                            density="compact",
                            variant="outlined",
                            classes="mb-2",
                        )

                        v3.VSwitch(
                            label="Surface Color Flood",
                            v_model=("show_flood",),
                            density="compact",
                            color="primary",
                            hide_details=True,
                            classes="mb-1",
                        )

                        v3.VSwitch(
                            label="Isocontour Lines",
                            v_model=("show_contours",),
                            density="compact",
                            color="primary",
                            hide_details=True,
                            classes="mb-1",
                        )

                        with html.Div(v_if="show_contours", classes="mb-2"):
                            with html.Div(
                                classes="d-flex justify-space-between align-center mt-1"
                            ):
                                html.Div(
                                    "Number of Contours",
                                    classes="text-caption font-weight-bold text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ num_contours }}",
                                    classes="text-caption font-weight-bold text-primary",
                                )

                            v3.VSlider(
                                min=3,
                                max=50,
                                step=1,
                                v_model=("num_contours",),
                                density="compact",
                                thumb_label=False,
                                color="primary",
                                classes="mt-1",
                            )

                        v3.VSwitch(
                            label="Show Mesh Wireframe",
                            v_model=("show_sphere_wire",),
                            density="compact",
                            color="secondary",
                            hide_details=True,
                        )

                # Step 1: Discrete Morse Detection
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            html.Span("Step 1: Morse Detection (τ = 0.0)")
                            v3.VChip(
                                "Euler χ={{ morse_counts.euler }}",
                                size="x-small",
                                color="success"
                                if ("morse_counts.valid", True)
                                else "error",
                                classes="font-weight-bold",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        v3.VSwitch(
                            label="Display Critical Points",
                            v_model=("show_cps",),
                            density="compact",
                            color="primary",
                            hide_details=True,
                            classes="mb-1",
                        )

                        with html.Div(v_if="show_cps"):
                            with v3.VRow(dense=True, classes="align-center mb-1"):
                                with v3.VCol(cols=4):
                                    v3.VCheckbox(
                                        label="Max (Red)",
                                        v_model=("show_maxima",),
                                        density="compact",
                                        color="error",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols=4):
                                    v3.VCheckbox(
                                        label="Min (Blue)",
                                        v_model=("show_minima",),
                                        density="compact",
                                        color="info",
                                        hide_details=True,
                                    )
                                with v3.VCol(cols=4):
                                    v3.VCheckbox(
                                        label="Sad (Green)",
                                        v_model=("show_saddles",),
                                        density="compact",
                                        color="success",
                                        hide_details=True,
                                    )

                            with html.Div(classes="mt-2 pa-2 rounded surface"):
                                with v3.VRow(
                                    dense=True, classes="text-caption text-center"
                                ):
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Maxima", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ morse_counts.maxima }}",
                                            classes="text-subtitle-2 font-weight-bold text-error",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Minima", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ morse_counts.minima }}",
                                            classes="text-subtitle-2 font-weight-bold text-info",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Saddles", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ morse_counts.saddles }}",
                                            classes="text-subtitle-2 font-weight-bold text-success",
                                        )

                            with html.Div(
                                v_if="reduction_stats.n_effective_cps > 0",
                                classes="text-caption font-mono text-center mt-1 text-teal",
                            ):
                                html.Div(
                                    "Displayed after reduction: {{ display_counts.maxima }} Max / {{ display_counts.minima }} Min / {{ display_counts.saddles }} Sad (χ = {{ display_counts.euler }})"
                                )

                            with html.Div(
                                classes="d-flex justify-space-between align-center mt-3"
                            ):
                                html.Div(
                                    "Glyph Size Scale",
                                    classes="text-caption font-weight-bold text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ Number(cp_glyph_scale).toFixed(1) }}x",
                                    classes="text-caption font-weight-bold text-primary",
                                )

                            v3.VSlider(
                                min=0.2,
                                max=3.0,
                                step=0.1,
                                v_model=("cp_glyph_scale",),
                                density="compact",
                                thumb_label=False,
                                color="primary",
                                classes="mt-1",
                            )

                # Step 2: Micro-Clustering & Interactive 3D Picking
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            html.Span("Step 2: Micro-Clusters")
                            v3.VChip(
                                "{{ clusters_list.filter(c => c.is_multi_cp).length }} multi-CP",
                                size="x-small",
                                color="warning",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        v3.VSwitch(
                            label="Reduce Multi-CP Clusters to Effective Extrema",
                            v_model=("reduce_multi_clusters",),
                            density="compact",
                            color="warning",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Show Cluster Boundary Rings",
                            v_model=("show_rings",),
                            density="compact",
                            color="warning",
                            hide_details=True,
                            classes="mb-1",
                        )

                        with html.Div(
                            classes="d-flex justify-space-between align-center mt-2"
                        ):
                            html.Div(
                                "Cluster Pitch Multiplier (k · δθ)",
                                classes="text-caption font-weight-bold text-medium-emphasis",
                            )
                            html.Div(
                                "{{ Number(k_pitch).toFixed(1) }}x ({{ (k_pitch * geom_info.mesh_pitch_deg).toFixed(1) }}°)",
                                classes="text-caption font-weight-bold text-warning",
                            )

                        v3.VSlider(
                            min=1.0,
                            max=5.0,
                            step=0.2,
                            v_model=("k_pitch",),
                            density="compact",
                            thumb_label=False,
                            color="warning",
                            classes="mt-1",
                        )

                        # Clusters table
                        html.Div(
                            "Micro-Clusters (Click in 3D or list to inspect)",
                            classes="text-caption font-weight-bold text-medium-emphasis mt-2 mb-1",
                        )
                        with v3.VTable(
                            density="compact",
                            classes="elevation-0",
                            style="max-height: 180px; overflow-y: auto;",
                        ):
                            with html.Thead():
                                with html.Tr():
                                    html.Th(
                                        "ID",
                                        classes="text-left text-caption font-weight-bold",
                                    )
                                    html.Th(
                                        "Composition",
                                        classes="text-left text-caption font-weight-bold",
                                    )
                                    html.Th(
                                        "χ",
                                        classes="text-right text-caption font-weight-bold",
                                    )
                            with html.Tbody():
                                with html.Tr(
                                    v_for="cl in clusters_list",
                                    key="cl.id",
                                    click=(ctrl.select_cluster_from_list, "[cl.id]"),
                                    # Lit by a row click AND by clicking the
                                    # cluster's CP glyph in the scene, so a
                                    # maximum click highlights its micro-cluster.
                                    classes=(CLUSTER_ROW_CLASSES,),
                                ):
                                    with html.Td(
                                        classes="text-caption font-weight-bold"
                                    ):
                                        html.Span("{{ cl.id }} ({{ cl.size }}) ")
                                        v3.VChip(
                                            "annulled",
                                            size="x-small",
                                            color="grey-darken-1",
                                            classes="ml-1",
                                            v_if="cl.is_annulled",
                                        )
                                        v3.VChip(
                                            "irred",
                                            size="x-small",
                                            color="deep-orange-darken-1",
                                            classes="ml-1",
                                            v_if="cl.is_irreducible",
                                        )
                                        v3.VChip(
                                            "corridor",
                                            size="x-small",
                                            color="cyan-darken-2",
                                            classes="ml-1",
                                            v_if="cl.is_string",
                                        )
                                    with html.Td():
                                        v3.VChip(
                                            "{{ cl.composition_summary }}",
                                            size="x-small",
                                            color="amber-darken-3"
                                            if ("cl.is_multi_cp", True)
                                            else "default",
                                        )
                                    html.Td(
                                        "{{ cl.local_euler_index >= 0 ? '+' + cl.local_euler_index : cl.local_euler_index }}",
                                        classes="text-right text-caption font-mono",
                                    )

                # Inspector Card: Selected Micro-Cluster
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology' && selected_cluster",
                    elevation=3,
                    classes="mb-3 border-warning",
                    color="surface",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-1 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-chart-bubble", classes="mr-2", color="warning"
                                )
                                html.Span(
                                    "{{ selected_cluster.is_string ? 'Corridor' : (selected_cluster.morphology === 'neutral_pair' ? 'Neutral Pair' : 'Cluster') }} {{ selected_cluster.id }} ({{ selected_cluster.size }} CPs)"
                                )
                            v3.VBtn(
                                icon="mdi-close",
                                variant="text",
                                density="compact",
                                click=ctrl.clear_cluster_selection,
                            )
                        v3.VCardSubtitle(
                            "Composition: {{ selected_cluster.composition_summary }} | Net Index: {{ selected_cluster.local_euler_index >= 0 ? '+' + selected_cluster.local_euler_index : selected_cluster.local_euler_index }}"
                        )
                        html.Div(
                            "Index breakdown: +{{ selected_cluster.n_maxima }} (Max) + {{ selected_cluster.n_minima }} (Min) - {{ selected_cluster.total_saddle_index }} (Saddles) = {{ selected_cluster.local_euler_index >= 0 ? '+' + selected_cluster.local_euler_index : selected_cluster.local_euler_index }}",
                            classes="text-caption text-medium-emphasis font-italic px-4 pb-1",
                        )
                        with html.Div(
                            v_if="selected_cluster.is_string",
                            classes="text-caption font-mono px-4 pb-1 text-cyan",
                        ):
                            html.Div(
                                "Bridged from: {{ selected_cluster.origin_ids.join(', ') }}"
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2"):
                        with v3.VRow(dense=True):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Morphology / Aspect Ratio",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_cluster.morphology === 'string' ? 'String (Type 2)' : (selected_cluster.morphology === 'neutral_pair' ? 'Neutral Pair (chi = 0)' : 'Compact (Type 1)') }} (AR: {{ selected_cluster.aspect_ratio ? selected_cluster.aspect_ratio.toFixed(2) : '1.00' }})",
                                    classes="text-body-2 font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Spatial Diam",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_cluster.spatial_diameter.toFixed(4) }} Å",
                                    classes="text-body-2 font-weight-bold",
                                )

                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Angular Radius / Diam",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_cluster.angular_radius_deg.toFixed(1) }}° / {{ selected_cluster.angular_diameter_deg.toFixed(1) }}°",
                                    classes="text-body-2 font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Centroid Unit Vector (X, Y, Z)",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "({{ selected_cluster.centroid_unit[0].toFixed(3) }}, {{ selected_cluster.centroid_unit[1].toFixed(3) }}, {{ selected_cluster.centroid_unit[2].toFixed(3) }})",
                                    classes="text-caption font-mono",
                                )

                        v3.VBtn(
                            "Designate {{ selected_cluster.id }} for Local Combine",
                            size="small",
                            variant="tonal",
                            color="purple",
                            classes="mt-2",
                            click=(
                                ctrl.toggle_combine_designation,
                                "[selected_cluster.id]",
                            ),
                        )
                        html.Div(
                            "Constituent Critical Points",
                            classes="text-caption font-weight-bold text-medium-emphasis mt-2 mb-1",
                        )
                        with v3.VList(density="compact", classes="pa-0 bg-transparent"):
                            with v3.VListItem(
                                v_for="mem in selected_cluster.members",
                                key="mem.id_label",
                                click=(ctrl.select_cp_from_list, "[mem.id_label]"),
                                classes="px-1 py-0 cursor-pointer",
                            ):
                                with html.Template(v_slot_prepend=True):
                                    v3.VChip(
                                        "{{ mem.id_label }}",
                                        size="x-small",
                                        color="primary",
                                        classes="mr-2",
                                    )
                                html.Span(
                                    "{{ mem.type }}{{ mem.type === 'saddle' && mem.multiplicity > 1 ? ' (mult ' + mem.multiplicity + ', idx -' + mem.multiplicity + ')' : '' }} | Val: {{ mem.value.toFixed(5) }}",
                                    classes="text-caption",
                                )

                # Step 4: Saddle String / Corridor Aggregation Card
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            html.Span("Step 4: Saddle String Aggregation")
                            v3.VChip(
                                "{{ reduction_stats.n_clusters_bridged }} bridged",
                                size="x-small",
                                color="cyan",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        v3.VSwitch(
                            label="Bridge Collinear Corridor Fragments",
                            v_model=("aggregate_strings",),
                            density="compact",
                            color="cyan",
                            hide_details=True,
                            classes="mb-1",
                        )
                        html.Div(
                            "The clustering radius is isotropic, so a ridge/valley "
                            "corridor is often cut into fragments that individually "
                            "annul (chi = 0) or reduce to a spurious extremum. "
                            "Bridging rejoins them so each corridor collapses to one "
                            "effective CP carrying its summed index.",
                            classes="text-caption text-medium-emphasis mb-2",
                        )

                        with html.Div(
                            classes="d-flex justify-space-between align-center mt-1"
                        ):
                            html.Div(
                                "Bridge Radius (k · δθ)",
                                classes="text-caption font-weight-bold text-medium-emphasis",
                            )
                            html.Div(
                                "{{ Number(k_bridge).toFixed(1) }}x ({{ (k_bridge * geom_info.mesh_pitch_deg).toFixed(1) }}°)",
                                classes="text-caption font-weight-bold text-cyan",
                            )

                        v3.VSlider(
                            min=1.0,
                            max=6.0,
                            step=0.25,
                            v_model=("k_bridge",),
                            density="compact",
                            thumb_label=False,
                            color="cyan",
                            classes="mt-1",
                        )

                # Step 5: Catastrophes (Monkey & Octupolar Saddles) & Boundary Ports Card
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            html.Span("Step 5: Catastrophes & Ports")
                            v3.VChip(
                                "{{ catastrophes_list.length }} found",
                                size="x-small",
                                color="purple",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        v3.VSwitch(
                            label="Reduce Catastrophes to Effective Saddles",
                            v_model=("reduce_catastrophes",),
                            density="compact",
                            color="purple",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Show Catastrophe Rings (Purple)",
                            v_model=("show_catastrophes",),
                            density="compact",
                            color="purple",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Show Boundary Ports (Orange=Ridge, Cyan=Valley)",
                            v_model=("show_ports",),
                            density="compact",
                            color="info",
                            hide_details=True,
                            classes="mb-2",
                        )

                        with html.Div(
                            classes="d-flex justify-space-between align-center mt-1"
                        ):
                            html.Div(
                                "Barrier Tol (Relative)",
                                classes="text-caption font-weight-bold text-medium-emphasis",
                            )
                            html.Div(
                                "{{ (cat_barrier_tol * 100).toFixed(2) }}%",
                                classes="text-caption font-weight-bold text-purple",
                            )

                        v3.VSlider(
                            min=0.001,
                            max=0.05,
                            step=0.001,
                            v_model=("cat_barrier_tol",),
                            density="compact",
                            thumb_label=False,
                            color="purple",
                            classes="mt-1",
                        )

                        with html.Div(
                            classes="d-flex justify-space-between align-center mt-1"
                        ):
                            html.Div(
                                "Angular Tol (Span Multiplier)",
                                classes="text-caption font-weight-bold text-medium-emphasis",
                            )
                            html.Div(
                                "{{ Number(cat_angular_tol_mult).toFixed(1) }}x δθ",
                                classes="text-caption font-weight-bold text-purple",
                            )

                        v3.VSlider(
                            min=2.0,
                            max=10.0,
                            step=0.5,
                            v_model=("cat_angular_tol_mult",),
                            density="compact",
                            thumb_label=False,
                            color="purple",
                            classes="mt-1",
                        )

                        # Catastrophes table
                        html.Div(
                            "Catastrophes (Click to inspect)",
                            classes="text-caption font-weight-bold text-medium-emphasis mt-2 mb-1",
                        )
                        with v3.VTable(
                            density="compact",
                            classes="elevation-0",
                            style="max-height: 150px; overflow-y: auto;",
                        ):
                            with html.Thead():
                                with html.Tr():
                                    html.Th(
                                        "ID",
                                        classes="text-left text-caption font-weight-bold",
                                    )
                                    html.Th(
                                        "Type",
                                        classes="text-left text-caption font-weight-bold",
                                    )
                                    html.Th(
                                        "χ",
                                        classes="text-center text-caption font-weight-bold",
                                    )
                                    html.Th(
                                        "Class",
                                        classes="text-right text-caption font-weight-bold",
                                    )
                            with html.Tbody():
                                with html.Tr(
                                    v_for="cat in catastrophes_list",
                                    key="cat.id",
                                    click=(
                                        ctrl.select_catastrophe_from_list,
                                        "[cat.id]",
                                    ),
                                    classes="cursor-pointer",
                                ):
                                    html.Td(
                                        "{{ cat.id }}",
                                        classes="text-caption font-weight-bold",
                                    )
                                    with html.Td():
                                        v3.VChip(
                                            "{{ cat.type }}",
                                            size="x-small",
                                            color="purple-darken-2",
                                        )
                                    html.Td(
                                        "{{ cat.net_euler_index }}",
                                        classes="text-center text-caption font-mono",
                                    )
                                    with html.Td(classes="text-right"):
                                        v3.VChip(
                                            "{{ cat.is_fused ? 'Fused' : 'Split' }}",
                                            size="x-small",
                                            color="success"
                                            if ("cat.is_fused", True)
                                            else "amber-darken-3",
                                        )

                # Inspector Card: Selected Catastrophe
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology' && selected_catastrophe",
                    elevation=3,
                    classes="mb-3 border-purple",
                    color="surface",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-1 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-atom-variant", classes="mr-2", color="purple"
                                )
                                html.Span(
                                    "{{ selected_catastrophe.id }} ({{ selected_catastrophe.type }})"
                                )
                            v3.VBtn(
                                icon="mdi-close",
                                variant="text",
                                density="compact",
                                click=ctrl.clear_catastrophe_selection,
                            )
                        v3.VCardSubtitle(
                            "Net χ = {{ selected_catastrophe.net_euler_index }} | {{ selected_catastrophe.classification === 'spurious_unfolding' ? 'Spurious Noise (Fused)' : 'Physical Symmetry Breaking (Split)' }}"
                        )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2"):
                        with v3.VRow(dense=True):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Fold Order / Ports",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "k = {{ selected_catastrophe.fold_order }} ({{ selected_catastrophe.num_valleys }}V + {{ selected_catastrophe.num_ridges }}R)",
                                    classes="text-body-2 font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Bifurcation Score",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ (selected_catastrophe.bifurcation_score * 100).toFixed(1) }}%",
                                    classes="text-body-2 font-weight-bold text-purple",
                                )

                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Barrier Depth",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_catastrophe.barrier_depth.toFixed(5) }} ({{ (selected_catastrophe.relative_barrier_depth * 100).toFixed(2) }}%)",
                                    classes="text-caption font-mono font-weight-bold",
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Angular Span",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_catastrophe.angular_span_deg.toFixed(1) }}°",
                                    classes="text-caption font-weight-bold",
                                )

                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=12):
                                html.Div(
                                    "Constituent Clusters",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_catastrophe.constituent_cluster_ids.join(', ') }} ({{ selected_catastrophe.all_member_count }} total CPs)",
                                    classes="text-caption font-mono",
                                )

                # Step 6: Effective CP Reduction & Harmonic Nudge Assessment Card
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            html.Span("Step 6: Effective CPs & Harmonic Nudge")
                            v3.VChip(
                                "{{ reduction_stats.n_effective_cps }} ECPs",
                                size="x-small",
                                color="teal",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        v3.VSwitch(
                            label="Harmonic Nudge CP Positions",
                            v_model=("nudge_cp_positions",),
                            density="compact",
                            color="teal",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Perfect Boundary Port Angles (360/k)",
                            v_model=("perfect_port_angles",),
                            density="compact",
                            color="info",
                            hide_details=True,
                            classes="mb-2",
                        )

                        with html.Div(
                            classes="d-flex justify-space-between align-center mt-1"
                        ):
                            html.Div(
                                "Max Nudge Displacement",
                                classes="text-caption font-weight-bold text-medium-emphasis",
                            )
                            html.Div(
                                "{{ Number(nudge_max_pitch).toFixed(1) }}x δθ",
                                classes="text-caption font-weight-bold text-teal",
                            )

                        v3.VSlider(
                            min=0.25,
                            max=4.0,
                            step=0.25,
                            v_model=("nudge_max_pitch",),
                            density="compact",
                            thumb_label=False,
                            color="teal",
                            classes="mt-1",
                        )

                        v3.VDivider(classes="my-2")
                        v3.VSwitch(
                            label="Annihilate Neutral Pairs (chi = 0)",
                            v_model=("reduce_neutral_pairs",),
                            density="compact",
                            color="grey",
                            hide_details=True,
                            classes="mb-1",
                        )
                        html.Div(
                            "Pairs nearby opposite-index standalone units by "
                            "distance alone (k_pair · δθ). Bridged corridors are "
                            "owned by bridging and are never split.",
                            classes="text-caption text-medium-emphasis mb-2",
                        )

                        with html.Div(
                            classes="d-flex justify-space-between align-center mt-1"
                        ):
                            html.Div(
                                "Pair Radius (k · δθ)",
                                classes="text-caption font-weight-bold text-medium-emphasis",
                            )
                            html.Div(
                                "{{ Number(k_pair).toFixed(1) }}x ({{ (k_pair * geom_info.mesh_pitch_deg).toFixed(1) }}°)",
                                classes="text-caption font-weight-bold text-grey",
                            )

                        v3.VSlider(
                            min=1.0,
                            max=6.0,
                            step=0.25,
                            v_model=("k_pair",),
                            density="compact",
                            thumb_label=False,
                            color="grey",
                            classes="mt-1",
                        )

                        with html.Div(classes="mt-2 pa-2 rounded surface"):
                            with v3.VRow(
                                dense=True, classes="text-caption text-center"
                            ):
                                with v3.VCol(cols=4):
                                    html.Div(
                                        "Cats Reduced",
                                        classes="text-medium-emphasis",
                                    )
                                    html.Div(
                                        "{{ reduction_stats.n_catastrophes_reduced }}",
                                        classes="text-subtitle-2 font-weight-bold text-purple",
                                    )
                                with v3.VCol(cols=4):
                                    html.Div(
                                        "Clusters Reduced",
                                        classes="text-medium-emphasis",
                                    )
                                    html.Div(
                                        "{{ reduction_stats.n_clusters_reduced }}",
                                        classes="text-subtitle-2 font-weight-bold text-warning",
                                    )
                                with v3.VCol(cols=4):
                                    html.Div(
                                        "CPs Hidden",
                                        classes="text-medium-emphasis",
                                    )
                                    html.Div(
                                        "{{ reduction_stats.n_raw_cps_hidden }}",
                                        classes="text-subtitle-2 font-weight-bold",
                                    )

                        with html.Div(
                            v_if="reduction_stats.n_clusters_bridged > 0",
                            classes="text-caption font-mono mt-1 text-cyan",
                        ):
                            html.Div(
                                "Corridor fragments bridged: {{ reduction_stats.n_clusters_bridged }}"
                            )
                        with html.Div(
                            v_if="reduction_stats.n_neutral_pairs > 0",
                            classes="text-caption font-mono mt-1 text-grey",
                        ):
                            html.Div(
                                "Neutral pairs formed: {{ reduction_stats.n_neutral_pairs }}"
                            )
                        with html.Div(
                            v_if="reduction_stats.n_clusters_annihilated > 0",
                            classes="text-caption font-mono mt-1 text-grey",
                        ):
                            html.Div(
                                "Annulled (χ=0, ring kept): {{ reduction_stats.n_clusters_annihilated }}"
                            )
                        with html.Div(
                            v_if="reduction_stats.n_clusters_irreducible > 0",
                            classes="text-caption font-mono mt-1 text-deep-orange",
                        ):
                            html.Div(
                                "Irreducible (χ≥+2, kept expanded): {{ reduction_stats.n_clusters_irreducible }}"
                            )
                        with html.Div(
                            v_if="nudge_cp_positions",
                            classes="text-caption font-mono mt-1 text-teal",
                        ):
                            html.Div(
                                "Nudged {{ reduction_stats.n_nudged }} | mean {{ reduction_stats.mean_nudge_deg.toFixed(2) }}° | max {{ reduction_stats.max_nudge_deg.toFixed(2) }}°"
                            )
                        with html.Div(
                            v_if="perfect_port_angles",
                            classes="text-caption font-mono mt-1 text-info",
                        ):
                            html.Div(
                                "Ports perfected: {{ reduction_stats.n_ports_perfected }}"
                            )

                        # Effective critical point table
                        with html.Div(
                            v_if="reduction_stats.n_effective_cps > 0", classes="mt-2"
                        ):
                            html.Div(
                                "Effective Critical Points (click to inspect)",
                                classes="text-caption font-weight-bold text-medium-emphasis mb-1",
                            )
                            with v3.VTable(
                                density="compact",
                                classes="elevation-0",
                                style="max-height: 150px; overflow-y: auto;",
                            ):
                                with html.Thead():
                                    with html.Tr():
                                        html.Th(
                                            "ID",
                                            classes="text-left text-caption font-weight-bold",
                                        )
                                        html.Th(
                                            "χ",
                                            classes="text-center text-caption font-weight-bold",
                                        )
                                        html.Th(
                                            "Nudge",
                                            classes="text-right text-caption font-weight-bold",
                                        )
                                with html.Tbody():
                                    with html.Tr(
                                        v_for="ecp in all_cps_list.filter(c => c.is_effective)",
                                        key="ecp.id_label",
                                        click=(
                                            ctrl.select_cp_from_list,
                                            "[ecp.id_label]",
                                        ),
                                        classes=(EFFECTIVE_CP_ROW_CLASSES,),
                                    ):
                                        html.Td(
                                            "{{ ecp.id_label }}",
                                            classes="text-caption font-weight-bold",
                                        )
                                        html.Td(
                                            "{{ ecp.net_index }}",
                                            classes="text-center text-caption font-mono",
                                        )
                                        html.Td(
                                            "{{ ecp.nudge ? ecp.nudge.displacement_ang_deg.toFixed(2) + '°' : '-' }}",
                                            classes="text-right text-caption font-mono",
                                        )

                # Step 7: Local Overrides (Manual) Card: the operator's manual
                # layer beside the automatic topology.  Local combines fuse
                # designated units into LC# units; local moves place
                # raw/effective CPs by click.  Both are recorded in the
                # snapshot's local_overrides section and are applied after the
                # automatic stages, so removing them restores the automatic
                # topology exactly.
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            html.Span("Step 7: Local Overrides (Manual)")
                            v3.VChip(
                                "{{ reduction_stats.n_local_combines || 0 }} combine(s)",
                                size="x-small",
                                color="purple",
                            )
                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        html.Div(
                            "Designate two or more clusters (from the Step 2 "
                            "table or the Inspector) and combine them into one "
                            "LC# unit; the result follows the same net-index "
                            "rule as automatic reduction. Non-neutral results "
                            "are allowed with a warning. Moves place the "
                            "selected CP on the clicked point of the sphere.",
                            classes="text-caption text-medium-emphasis mb-2",
                        )
                        with html.Div(
                            classes="d-flex flex-wrap align-center ga-2 mb-2",
                        ):
                            v3.VBtn(
                                "Designate Selected Cluster",
                                size="small",
                                variant="tonal",
                                color="purple",
                                click=ctrl.toggle_combine_designation,
                            )
                            v3.VBtn(
                                "Combine Designated ({{ override_selection.length }})",
                                size="small",
                                variant="tonal",
                                color="purple",
                                disabled=("override_selection.length < 2",),
                                click=ctrl.combine_designated_units,
                            )
                            v3.VBtn(
                                "Clear All Overrides",
                                size="small",
                                variant="text",
                                click=ctrl.clear_local_overrides,
                            )
                        with html.Div(
                            v_if="override_selection.length > 0",
                            classes="d-flex flex-wrap ga-1 mb-2",
                        ):
                            with v3.VChip(
                                v_for="uid in override_selection",
                                key="uid",
                                size="x-small",
                                color="purple",
                                closable=True,
                                click=(ctrl.toggle_combine_designation, "[uid]"),
                            ):
                                html.Span("{{ uid }}")
                        html.Div(
                            "{{ override_message }}",
                            v_if="override_message",
                            classes="text-caption text-info mb-1",
                        )
                        with html.Div(
                            v_for="spec in reduction_stats.local_combines",
                            key="spec.id",
                            classes="text-caption font-mono d-flex justify-space-between align-center mb-1",
                        ):
                            html.Span(
                                "{{ spec.id }} = {{ spec.unit_ids.join(' + ') }} (chi {{ spec.local_euler_index }})"
                            )
                            v3.VChip(
                                "{{ spec.warning ? 'warning' : 'applied' }}",
                                size="x-small",
                                color="deep-orange",
                            )
                            v3.VBtn(
                                icon="mdi-close",
                                size="x-small",
                                variant="text",
                                click=(ctrl.remove_local_combine, "[spec.id]"),
                            )
                        with html.Div(
                            v_for="mv in local_overrides.moves",
                            key="mv.target_id",
                            classes="text-caption font-mono d-flex justify-space-between align-center mb-1",
                        ):
                            html.Span("{{ mv.target_id }} moved")
                            v3.VBtn(
                                icon="mdi-close",
                                size="x-small",
                                variant="text",
                                click=(ctrl.remove_local_move, "[mv.target_id]"),
                            )
                        with html.Div(
                            v_if="move_target_id",
                            classes="d-flex align-center ga-2 mt-1",
                        ):
                            v3.VChip(
                                "Placing {{ move_target_id }} — click the sphere",
                                size="x-small",
                                color="amber-darken-2",
                            )
                            v3.VBtn(
                                "Cancel",
                                size="x-small",
                                variant="text",
                                click=ctrl.cancel_move,
                            )

                # Inspector Card: Selected Critical Point
                with v3.VCard(
                    v_if="locator_mode === 'assign_topology' && selected_cp",
                    elevation=3,
                    classes="mb-3 border-primary",
                    color="surface",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-1 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-crosshairs-gps",
                                    classes="mr-2",
                                    color="amber-darken-2",
                                )
                                html.Span("{{ selected_cp.id_label }}")
                            v3.VBtn(
                                icon="mdi-close",
                                variant="text",
                                density="compact",
                                click=ctrl.clear_cp_selection,
                            )
                        v3.VCardSubtitle(
                            "Vertex Index: {{ selected_cp.vertex_id }}",
                            v_if="!selected_cp.is_effective",
                        )
                        v3.VCardSubtitle(
                            "Reduced from {{ selected_cp.origin_label }} {{ selected_cp.origin_id }} ({{ selected_cp.member_count }} CPs) | Net χ = {{ selected_cp.net_index }}",
                            v_if="!!selected_cp.is_effective",
                        )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2"):
                        with v3.VRow(dense=True):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Type", classes="text-caption text-medium-emphasis"
                                )
                                v3.VChip(
                                    "{{ selected_cp.type_title }}",
                                    size="x-small",
                                    color=("selected_cp.badge_color",),
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Scalar Value",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_cp.value.toFixed(6) }}",
                                    classes="text-body-2 font-weight-bold",
                                )

                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=12):
                                html.Div(
                                    "Coordinates (X, Y, Z) — molecular frame",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "({{ selected_cp.position[0].toFixed(4) }}, {{ selected_cp.position[1].toFixed(4) }}, {{ selected_cp.position[2].toFixed(4) }})",
                                    classes="text-body-2 font-mono",
                                )

                        with html.Div(
                            v_if="!!selected_cp.nudge",
                            classes="mt-2 pa-2 rounded surface",
                        ):
                            html.Div(
                                "Harmonic Nudge (k = {{ selected_cp.fold_order }})",
                                classes="text-caption font-weight-bold text-teal",
                            )
                            html.Div(
                                "Displacement: {{ selected_cp.nudge.displacement_ang_deg.toFixed(3) }}° in {{ selected_cp.nudge.iterations }} iters",
                                classes="text-caption font-mono",
                            )
                            html.Div(
                                "Symmetry energy: {{ selected_cp.nudge.initial_energy.toFixed(6) }} → {{ selected_cp.nudge.final_energy.toFixed(6) }} (Δ = {{ selected_cp.nudge.energy_drop.toFixed(6) }})",
                                classes="text-caption font-mono",
                            )
                            html.Div(
                                "Pre-nudge center: ({{ selected_cp.nudge.initial_position[0].toFixed(4) }}, {{ selected_cp.nudge.initial_position[1].toFixed(4) }}, {{ selected_cp.nudge.initial_position[2].toFixed(4) }})",
                                classes="text-caption font-mono text-medium-emphasis",
                            )

                        with html.Div(classes="d-flex align-center ga-2 mt-2"):
                            v3.VBtn(
                                "Move {{ selected_cp.id_label }} (click sphere)",
                                size="small",
                                variant="tonal",
                                color="amber-darken-2",
                                click=ctrl.arm_move_selected_cp,
                            )
                            v3.VChip(
                                "Moved locally",
                                size="x-small",
                                color="purple",
                                v_if="selected_cp.moved_locally",
                            )
                        with html.Div(
                            v_if="move_target_id",
                            classes="text-caption text-amber-darken-2 mt-1",
                        ):
                            html.Span("Armed: {{ move_target_id }} — click the sphere")
                        with html.Div(v_if="!!selected_cp.members", classes="mt-2"):
                            html.Div(
                                "Constituent Critical Points",
                                classes="text-caption font-weight-bold text-medium-emphasis mb-1",
                            )
                            with html.Div(
                                v_for="mem in selected_cp.members",
                                key="mem.id_label",
                                classes="text-caption font-mono d-flex justify-space-between",
                            ):
                                html.Span("{{ mem.id_label }}")
                                html.Span("{{ mem.value.toFixed(6) }}")

                # Step 7: Basin Center Selection Card
                with v3.VCard(
                    v_if="locator_mode === 'find_basins'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-bullseye-arrow", classes="mr-2", color="amber"
                                )
                                html.Span("Basins: Step 1 Centers")
                            v3.VChip(
                                "{{ basin_centers_list.length }} Extrema",
                                size="x-small",
                                color="amber-darken-3",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        html.Div(
                            "Candidate Basin Centers (Click to highlight & inspect)",
                            classes="text-caption font-weight-bold text-medium-emphasis mb-1",
                        )
                        with v3.VTable(
                            density="compact",
                            classes="elevation-0",
                            style="max-height: 180px; overflow-y: auto;",
                        ):
                            with html.Thead():
                                with html.Tr():
                                    html.Th(
                                        "ID",
                                        classes="text-left text-caption font-weight-bold",
                                    )
                                    html.Th(
                                        "Type",
                                        classes="text-center text-caption font-weight-bold",
                                    )
                                    html.Th(
                                        "Value",
                                        classes="text-right text-caption font-weight-bold",
                                    )
                            with html.Tbody():
                                with html.Tr(
                                    v_for="bc in basin_centers_list",
                                    key="bc.id",
                                    click=(
                                        ctrl.select_basin_center_from_list,
                                        "[bc.id]",
                                    ),
                                    # Lit by a table click AND by clicking the
                                    # extremum's glyph, which is how a click
                                    # answers "which maximum is this?".
                                    classes=(BASIN_CENTER_ROW_CLASSES,),
                                ):
                                    with html.Td(
                                        classes="text-caption font-weight-bold"
                                    ):
                                        html.Span("{{ bc.id }}")
                                        v3.VChip(
                                            "eff",
                                            size="x-small",
                                            color="teal",
                                            classes="ml-1",
                                            v_if="bc.is_effective",
                                        )
                                    with html.Td(classes="text-center"):
                                        v3.VChip(
                                            "{{ bc.polarity === 'maximum' ? 'MAX' : 'MIN' }}",
                                            size="x-small",
                                            color=("bc.badge_color",),
                                        )
                                    html.Td(
                                        "{{ bc.value.toFixed(5) }}",
                                        classes="text-right text-caption font-mono",
                                    )

                # Inspector Card: Selected Basin Center
                with v3.VCard(
                    v_if="locator_mode === 'find_basins' && selected_basin_center",
                    elevation=3,
                    classes="mb-3 border-warning",
                    color="surface",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-1 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-bullseye-arrow",
                                    classes="mr-2",
                                    color="amber",
                                )
                                html.Span(
                                    "Basin Center: {{ selected_basin_center.id }}"
                                )
                            v3.VBtn(
                                icon="mdi-close",
                                variant="text",
                                density="compact",
                                click=ctrl.clear_basin_center_selection,
                            )
                        v3.VCardSubtitle(
                            "{{ selected_basin_center.is_effective ? 'Effective Extremum from ' + selected_basin_center.origin_id + ' (' + selected_basin_center.member_count + ' CPs)' : 'Raw Discrete Morse Extremum (Vertex ' + selected_basin_center.vertex_id + ')' }}"
                        )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2"):
                        with v3.VRow(dense=True):
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Polarity",
                                    classes="text-caption text-medium-emphasis",
                                )
                                v3.VChip(
                                    "{{ selected_basin_center.polarity.toUpperCase() }}",
                                    size="x-small",
                                    color=("selected_basin_center.badge_color",),
                                )
                            with v3.VCol(cols=6):
                                html.Div(
                                    "Scalar Value",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ selected_basin_center.value.toFixed(6) }}",
                                    classes="text-body-2 font-weight-bold",
                                )

                        with v3.VRow(dense=True, classes="mt-1"):
                            with v3.VCol(cols=12):
                                html.Div(
                                    "Coordinates (X, Y, Z)",
                                    classes="text-caption text-medium-emphasis",
                                )
                                html.Div(
                                    "({{ selected_basin_center.position[0].toFixed(4) }}, {{ selected_basin_center.position[1].toFixed(4) }}, {{ selected_basin_center.position[2].toFixed(4) }})",
                                    classes="text-body-2 font-mono",
                                )

                # Basin Locator Step 2: Saddle Launch Seeds Card
                with v3.VCard(
                    v_if="locator_mode === 'find_basins'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-arrow-decision", classes="mr-2", color="orange"
                                )
                                html.Span("Basins: Step 2 Launch Seeds")
                            v3.VChip(
                                "{{ launch_stats.n_saddles_seeded }} saddles",
                                size="x-small",
                                color="orange-darken-2",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        v3.VSwitch(
                            label="Show Launch Seeds (Orange=Ascent, Cyan=Descent)",
                            v_model=("show_launch_seeds",),
                            density="compact",
                            color="orange",
                            hide_details=True,
                            classes="mb-1",
                        )

                        with html.Div(v_if="show_launch_seeds"):
                            with html.Div(classes="mt-2 pa-2 rounded surface"):
                                with v3.VRow(
                                    dense=True, classes="text-caption text-center"
                                ):
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Ascent", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ launch_stats.n_ascent }}",
                                            classes="text-subtitle-2 font-weight-bold text-orange",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Descent", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ launch_stats.n_descent }}",
                                            classes="text-subtitle-2 font-weight-bold text-info",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Max k", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ launch_stats.max_fold_order }}",
                                            classes="text-subtitle-2 font-weight-bold",
                                        )
                                with v3.VRow(
                                    dense=True, classes="text-caption text-center"
                                ):
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Ring @ a0", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ launch_stats.n_rings_converged_at_a0 }}",
                                            classes="text-subtitle-2 font-weight-bold text-success",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Expanded", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ launch_stats.n_rings_expanded }}",
                                            classes="text-subtitle-2 font-weight-bold text-warning",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "2nd balanced",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ launch_stats.n_rings_second_balanced }}",
                                            classes="text-subtitle-2 font-weight-bold text-info",
                                        )
                                html.Div(
                                    "Mean {{ Number(launch_stats.mean_radii_tried).toFixed(2) }} radii profiled (max {{ launch_stats.max_radii_tried }})",
                                    classes="text-caption text-medium-emphasis text-center mt-1",
                                )
                                with html.Div(
                                    v_if="launch_stats.n_saddles_seeded_unverified > 0"
                                ):
                                    with v3.VRow(
                                        dense=True,
                                        classes="text-caption text-center mt-1",
                                    ):
                                        with v3.VCol(cols=12):
                                            html.Div(
                                                "Provisional (faded in scene): {{ launch_stats.n_saddles_seeded_unverified }} saddle(s), {{ launch_stats.n_ascent_unverified }} ascent + {{ launch_stats.n_descent_unverified }} descent",
                                                classes="text-medium-emphasis font-italic",
                                            )

                            with html.Div(
                                v_if="launch_stats.n_rings_k_mismatch > 0",
                                classes="text-caption font-mono mt-1 text-deep-orange",
                            ):
                                html.Div(
                                    "Index mismatch (ring k != reduction k): {{ launch_stats.n_rings_k_mismatch }}"
                                )
                            with html.Div(
                                v_if="launch_stats.n_rings_unbalanced > 0",
                                classes="text-caption font-mono mt-1 text-deep-orange",
                            ):
                                html.Div(
                                    "Never balanced (degenerate core): {{ launch_stats.n_rings_unbalanced }}"
                                )

                            with html.Div(
                                v_if="launch_stats.n_rings_failed > 0",
                                classes="mt-2 pa-2 rounded surface",
                            ):
                                html.Div(
                                    "Unresolved rings ({{ launch_stats.n_rings_failed }})",
                                    classes="text-caption font-weight-bold text-medium-emphasis",
                                )
                                with v3.VList(
                                    density="compact", classes="pa-0 bg-transparent"
                                ):
                                    with v3.VListItem(
                                        v_for="f in launch_stats.failures",
                                        key="f.id",
                                        classes="px-1 py-0",
                                    ):
                                        html.Span(
                                            "{{ f.id }}",
                                            classes="text-caption font-mono font-weight-bold text-deep-orange",
                                        )
                                        html.Span(
                                            "{{ f.status }} · {{ f.observed_k > 0 ? 'k=' + f.observed_k + '≠' + f.expected_k : 'never balanced' }} · {{ f.radii_tried }} radii · @{{ f.final_radius_deg.toFixed(1) }}°",
                                            classes="text-caption font-mono text-medium-emphasis ml-1",
                                        )
                                        html.Span(
                                            "{{ f.renderable ? ' · ' + (f.n_ascent + f.n_descent) + ' seeds shown faded' : '' }}",
                                            classes="text-caption font-mono text-warning",
                                        )

                            with html.Div(
                                classes="text-caption text-medium-emphasis mt-1 font-italic",
                            ):
                                html.Div(
                                    "Seeds launch from each saddle's excision boundary, expanded until the port signature is pure. Saddles take the second balanced ring. k=2 simple, k=3 monkey, k=4 octupolar. Stubs are a fixed 5° from the saddle centre."
                                )

                # Basin Locator Step 3: Basin Vertex Targets & Connection Loops Card
                with v3.VCard(
                    v_if="locator_mode === 'find_basins'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-pentagon-outline",
                                    classes="mr-2",
                                    color="lime",
                                )
                                html.Span("Basins: Step 3 Vertex Targets")
                            v3.VChip(
                                "{{ basin_vertex_stats.n_targeted }}/{{ basin_vertex_stats.n_branches }} vertices",
                                size="x-small",
                                color="lime-darken-2",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        v3.VSwitch(
                            label="Show Basin Vertex Targets (Lime=Max, Violet=Min)",
                            v_model=("show_basin_vertices",),
                            density="compact",
                            color="lime",
                            hide_details=True,
                            classes="mb-1",
                        )

                        v3.VDivider(classes="my-2")
                        with html.Div(
                            classes="text-caption text-medium-emphasis mb-1 font-italic",
                        ):
                            html.Div(
                                "Vertex targets are chosen by distance only: each saddle designates its k nearest maxima and k nearest minima (k = fold order), assigned one-to-one to its branches. A CONNECTION is one of those rows -- a saddle at one end, an extremum at the other -- and the show-all switches draw every connection of that polarity (faint) and nothing else. A PRELIMINARY LOOP is assembled from them: around an extremum E, take the saddles whose branch targets E, then the opposite-polarity CPs that bridge two of those saddles (targeted by both); the loop is the alternating cycle saddle-bridge-saddle-bridge. A maximum's loop is built from its saddles' DESCENT branches, a minimum's from its ASCENT branches, and the enclosed CP is not a node of its own loop -- it is named by the branches of the OPPOSITE kind. A loop that does not close is drawn pale and named with its odd-degree nodes; it is never closed with a chord the field did not supply."
                            )
                        v3.VSwitch(
                            label="Show All Maximum Connections + Loops (Gold)",
                            v_model=("show_all_max_connection_loops",),
                            density="compact",
                            color="amber",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Show All Minimum Connections + Loops (Cyan)",
                            v_model=("show_all_min_connection_loops",),
                            density="compact",
                            color="cyan",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Show Maximum Connection Loop for Selected",
                            v_model=("show_connection_loops_for_selected_maximum",),
                            density="compact",
                            color="amber",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Show Minimum Connection Loop for Selected",
                            v_model=("show_connection_loops_for_selected_minimum",),
                            density="compact",
                            color="cyan",
                            hide_details=True,
                            classes="mb-1",
                        )

                        # The preliminary-loop verdict, per kind. The rings are
                        # ASSEMBLED from the vertex-target table by the bridging
                        # rule, so the card reports what that assembly found: rings
                        # closed against the extremum count, and the open walks
                        # with the reason each failed. There is no crossing gate
                        # and no completion chord on this layer.
                        with html.Div(
                            v_if="show_all_max_connection_loops"
                            " || show_all_min_connection_loops"
                            " || show_connection_loops_for_selected_maximum"
                            " || show_connection_loops_for_selected_minimum",
                            classes="mt-1",
                        ):
                            with html.Div(classes="mt-1 pa-2 rounded surface"):
                                with v3.VRow(
                                    dense=True,
                                    classes="text-caption text-center",
                                    v_if="show_all_max_connection_loops"
                                    " || show_all_min_connection_loops",
                                ):
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Max connections",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ preliminary_loop_stats.descent?.n_connections ?? '-' }}"
                                            " in {{ preliminary_loop_stats.descent?.n_loops ?? '-' }} rings",
                                            classes="text-subtitle-2 font-weight-bold text-amber",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Min connections",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ preliminary_loop_stats.ascent?.n_connections ?? '-' }}"
                                            " in {{ preliminary_loop_stats.ascent?.n_loops ?? '-' }} rings",
                                            classes="text-subtitle-2 font-weight-bold text-cyan",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Open walks",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ (preliminary_loop_stats.descent?.n_open_walks ?? 0) + (preliminary_loop_stats.ascent?.n_open_walks ?? 0) }}",
                                            classes="text-subtitle-2 font-weight-bold",
                                        )
                                with html.Div(
                                    v_if="(preliminary_loop_stats.descent?.cp_ids_without_loop?.length ?? 0) > 0"
                                    " || (preliminary_loop_stats.ascent?.cp_ids_without_loop?.length ?? 0) > 0",
                                    classes="text-caption text-warning",
                                ):
                                    html.Div(
                                        "Extrema with no closed ring: "
                                        "max {{ (preliminary_loop_stats.descent?.cp_ids_without_loop ?? []).join(', ') || 'none' }}; "
                                        "min {{ (preliminary_loop_stats.ascent?.cp_ids_without_loop ?? []).join(', ') || 'none' }}"
                                    )
                                with v3.VRow(
                                    dense=True, classes="text-caption text-center"
                                ):
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Max rings",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ preliminary_loop_stats.descent?.n_loops ?? '-' }}"
                                            " / {{ preliminary_loop_stats.descent?.n_cps ?? '-' }}",
                                            classes="text-subtitle-2 font-weight-bold text-amber",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Min rings",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ preliminary_loop_stats.ascent?.n_loops ?? '-' }}"
                                            " / {{ preliminary_loop_stats.ascent?.n_cps ?? '-' }}",
                                            classes="text-subtitle-2 font-weight-bold text-cyan",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Open walks",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ (preliminary_loop_stats.descent?.n_open_walks ?? 0) + (preliminary_loop_stats.ascent?.n_open_walks ?? 0) }}",
                                            classes="text-subtitle-2 font-weight-bold",
                                        )
                            # The "select a centre first" sentence. The stats
                            # block opens for the selected-CP switches too, so
                            # this is where an operator who just clicked "Show
                            # Maximum Connection Loop for Selected" looks -- and
                            # the ring count next to it reads 4/4, which is
                            # precisely the number that makes an empty screen
                            # look like a bug.
                            for _pol in ("maximum", "minimum"):
                                html.Div(
                                    "{{ basin_selection_pending['" + _pol + "'] }}",
                                    v_if=f"basin_selection_pending['{_pol}']",
                                    classes="text-warning text-caption",
                                )
                            # Every open walk, both kinds, NAMED with the reason
                            # it failed to close. The assembly never closes a ring
                            # with a chord, so this list is the whole finding.
                            for _kind, _color in (
                                ("descent", "amber"),
                                ("ascent", "cyan"),
                            ):
                                with html.Div(
                                    v_for=f"(w, i) in (preliminary_loop_stats['{_kind}']?.open ?? [])",
                                    classes="text-warning text-caption font-mono",
                                ):
                                    html.Span("{{ w.enclosed_id }}: {{ w.reason }}")

                        with html.Div(v_if="show_basin_vertices"):
                            with html.Div(classes="mt-2 pa-2 rounded surface"):
                                with v3.VRow(
                                    dense=True, classes="text-caption text-center"
                                ):
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "To maxima", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ basin_vertex_stats.n_ascent }}",
                                            classes="text-subtitle-2 font-weight-bold text-lime",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "To minima", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ basin_vertex_stats.n_descent }}",
                                            classes="text-subtitle-2 font-weight-bold text-purple",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "Saddles", classes="text-medium-emphasis"
                                        )
                                        html.Div(
                                            "{{ basin_vertex_stats.n_saddles }}",
                                            classes="text-subtitle-2 font-weight-bold",
                                        )
                                with v3.VRow(
                                    dense=True, classes="text-caption text-center"
                                ):
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "By distance",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ basin_vertex_stats.n_by_distance }}",
                                            classes="text-subtitle-2 font-weight-bold text-success",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "By separation",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ basin_vertex_stats.n_by_separation }}",
                                            classes="text-subtitle-2 font-weight-bold text-warning",
                                        )
                                    with v3.VCol(cols=4):
                                        html.Div(
                                            "No target",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Div(
                                            "{{ basin_vertex_stats.n_no_target }}",
                                            classes="text-subtitle-2 font-weight-bold text-grey",
                                        )
                                html.Div(
                                    "Mean distance {{ basin_vertex_stats.mean_distance_deg.toFixed(1) }}° (max {{ basin_vertex_stats.max_distance_deg.toFixed(1) }}°) · mean aim offset {{ basin_vertex_stats.mean_separation_deg.toFixed(1) }}° · worst bearing {{ basin_vertex_stats.max_bearing_deg.toFixed(1) }}° of a 45° cone · smallest gap between the two nearest {{ basin_vertex_stats.min_tie_margin_deg.toFixed(2) }}°",
                                    classes="text-caption text-medium-emphasis text-center mt-1",
                                )

                            # Every branch the rule could NOT resolve, named. An
                            # AMBIGUOUS vertex is its admission that it guessed --
                            # tied on distance AND indistinguishable in aim -- and a
                            # NO_TARGET branch is a launch direction with no
                            # same-polarity extremum in front of it. Both are drawn
                            # here rather than counted and buried, because a field
                            # the rule cannot resolve is a finding.
                            #
                            # One list, status per row: v-if is evaluated BEFORE
                            # v-for in Vue 3, so a v_if on the looped element cannot
                            # read the loop variable -- filtering here would be a
                            # template that throws.
                            with html.Div(
                                v_if="basin_vertex_stats.unresolved.length > 0",
                                classes="mt-2 pa-2 rounded surface",
                            ):
                                html.Div(
                                    "Unresolved vertices: {{ basin_vertex_stats.n_ambiguous }} tied, {{ basin_vertex_stats.n_no_target }} with no target in front",
                                    classes="text-caption font-weight-bold text-deep-orange",
                                )
                                with v3.VList(
                                    density="compact", classes="pa-0 bg-transparent"
                                ):
                                    with v3.VListItem(
                                        v_for="u in basin_vertex_stats.unresolved",
                                        key="u.id + '-' + u.kind",
                                        classes="px-1 py-0",
                                    ):
                                        v3.VChip(
                                            "{{ u.status }}",
                                            size="x-small",
                                            color="deep-orange",
                                            classes="mr-1",
                                        )
                                        html.Span(
                                            "{{ u.id }}",
                                            classes="text-caption font-mono font-weight-bold text-deep-orange",
                                        )
                                        html.Span(
                                            " {{ u.kind }} · {{ u.distance_deg != null ? u.distance_deg.toFixed(1) : '-' }}°"
                                            + "{{ u.runner_up_id ? ' vs ' + u.runner_up_id : '' }}"
                                            + " · aim {{ u.cross_track_deg != null ? u.cross_track_deg.toFixed(1) : '-' }}°",
                                            classes="text-caption font-mono text-medium-emphasis ml-1",
                                        )

                            with html.Div(
                                v_if="!selected_saddle_id",
                                classes="text-caption text-medium-emphasis mt-2 font-italic",
                            ):
                                html.Div(
                                    "Select a saddle to draw the extremum each of its launch branches is a vertex of.",
                                )

                            with html.Div(v_if="selected_saddle_id"):
                                html.Div(
                                    "Basin vertices of {{ selected_saddle_id }}: one arc per launch branch, to the nearest maximum (ascent) or minimum (descent) in the direction the seed points.",
                                    classes="text-caption text-lime mt-1 font-italic",
                                )
                                with v3.VTable(classes="text-caption"):
                                    with html.Thead():
                                        with html.Tr():
                                            html.Th("Branch")
                                            html.Th("Target")
                                            html.Th("Dist", classes="text-center")
                                            html.Th("Aim", classes="text-center")
                                            html.Th("Bearing", classes="text-center")
                                            html.Th("Gap", classes="text-center")
                                    with html.Tbody():
                                        with html.Tr(
                                            v_for="v in basin_vertex_arcs_list",
                                            key="v.saddle_id + '-' + v.kind + '-' + v.branch_index",
                                        ):
                                            with html.Td(
                                                classes="font-mono font-weight-bold"
                                            ):
                                                html.Span(
                                                    "{{ v.kind === 'ascent' ? '↑' : '↓' }}{{ v.branch_index }}"
                                                )
                                                v3.VChip(
                                                    "amb",
                                                    size="x-small",
                                                    color="grey",
                                                    classes="ml-1",
                                                    v_if="v.status === 'ambiguous'",
                                                )
                                                v3.VChip(
                                                    "tie",
                                                    size="x-small",
                                                    color="orange",
                                                    classes="ml-1",
                                                    v_if="v.status === 'tie_broken'",
                                                )
                                                v3.VChip(
                                                    "field",
                                                    size="x-small",
                                                    color="cyan",
                                                    classes="ml-1",
                                                    v_if="v.status === 'connector'",
                                                )
                                                v3.VChip(
                                                    "prov",
                                                    size="x-small",
                                                    color="warning",
                                                    classes="ml-1",
                                                    v_if="!v.verified",
                                                )
                                            with html.Td(
                                                classes="font-mono",
                                            ):
                                                html.Span(
                                                    "{{ v.target_id || '—' }}",
                                                    classes="font-weight-bold",
                                                )
                                            with html.Td(
                                                classes="text-center font-mono"
                                            ):
                                                html.Span(
                                                    "{{ v.distance_deg != null ? v.distance_deg.toFixed(1) : '-' }}"
                                                )
                                            with html.Td(
                                                classes="text-center font-mono"
                                            ):
                                                html.Span(
                                                    "{{ v.cross_track_deg != null ? v.cross_track_deg.toFixed(1) : '-' }}"
                                                )
                                            with html.Td(
                                                classes="text-center font-mono"
                                            ):
                                                html.Span(
                                                    "{{ v.bearing_deg != null ? v.bearing_deg.toFixed(1) : '-' }}"
                                                )
                                            with html.Td(
                                                classes="text-center font-mono"
                                            ):
                                                html.Span(
                                                    "{{ v.tie_margin_deg != null ? v.tie_margin_deg.toFixed(1) : '-' }}",
                                                    classes="text-medium-emphasis",
                                                )
                                                html.Span(
                                                    " · pool {{ v.n_candidates }}",
                                                    classes="text-caption text-medium-emphasis",
                                                )

                            with html.Div(
                                classes="text-caption text-medium-emphasis mt-1 font-italic",
                            ):
                                html.Div(
                                    "Each branch pools the 4 nearest same-polarity extrema inside its forward cone. DISTANCE from the saddle is the principal determinant; when the two nearest are within 2° of each other, the SEPARATION from the launch great arc decides. Dist = saddle-to-target angle, Aim = the target's closest approach to the launch arc, Bearing = the angle at the saddle between the branch and the target (this is what the cone tests and what Step 4 refinement gates on: ≤ 5° keeps the great circle, > 5° traces the gradient), Gap = how far the runner-up was. Aim and Bearing disagree for a target that is far and abeam: at a 4-fold (index -3) saddle, whose ports are 90° apart, a neighbour 45° away on the next port's meridian has Aim 45° and Bearing 90°, and only the Bearing measures aim. Pool size, tie margin and cone are fixed constants, not controls."
                                )

                # Basin Locator Step 4: Refine Connections Card
                # The connections Step 3 verified, redrawn as the FIELD draws them.
                # The gate is the launch seed's aim -- the cross-track angle the
                # vertex table already records -- because a seed that points at its
                # target needs no field at all, and a seed that points 22 degrees
                # away is a straight line through a field with no such ridge. Above
                # the gate the connection stays a great circle; below it the path is
                # traced from BOTH ends and any gap is closed with a great circle.
                # The output is explicitly NOT smooth: smoothing is level 2.
                with v3.VCard(
                    v_if="locator_mode === 'find_basins'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-spline-squiggle",
                                    classes="mr-2",
                                    color="pink",
                                )
                                html.Span("Basins: Step 4 Refine Connections")
                            v3.VChip(
                                "{{ (connection_refine_stats.descent?.n_traced ?? 0) + (connection_refine_stats.ascent?.n_traced ?? 0) + (connection_refine_stats.descent?.n_met ?? 0) + (connection_refine_stats.ascent?.n_met ?? 0) }} traced",
                                size="x-small",
                                color="pink-darken-2",
                            )

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        with html.Div(
                            classes="text-caption text-medium-emphasis mb-1 font-italic",
                        ):
                            html.Div(
                                "Refinement level 1: keep the great arc when the Step 2 launch seed already aims at its target, follow the field when it does not. A connection is never lost -- a path the field refuses to trace stays a great circle and is counted as a fallback. The result is a better approximation to the real gradient path and is deliberately NOT smooth."
                            )
                        v3.VSwitch(
                            label="Refine Maximum Boundaries (Magenta)",
                            v_model=("refine_max_boundary",),
                            density="compact",
                            color="pink",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Refine Minimum Boundaries (Green)",
                            v_model=("refine_min_boundary",),
                            density="compact",
                            color="green",
                            hide_details=True,
                            classes="mb-1",
                        )
                        # REFINEMENT LEVEL 2. Indented under its level-1 switch,
                        # because it IS one: level 2 smooths the polyline level 1
                        # traced, so with level 1 off there is nothing to smooth.
                        with html.Div(classes="pl-6"):
                            v3.VSwitch(
                                label="Refine Maximum Boundaries Level 2 (Smooth)",
                                v_model=("refine_max_boundary_l2",),
                                density="compact",
                                color="pink",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                label="Refine Minimum Boundaries Level 2 (Smooth)",
                                v_model=("refine_min_boundary_l2",),
                                density="compact",
                                color="green",
                                hide_details=True,
                                classes="mb-1",
                            )
                        v3.VSwitch(
                            label="Show Refined for Selected Maximum",
                            v_model=("show_refined_for_selected_maximum",),
                            density="compact",
                            color="pink",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Show Refined for Selected Minimum",
                            v_model=("show_refined_for_selected_minimum",),
                            density="compact",
                            color="green",
                            hide_details=True,
                            classes="mb-1",
                        )
                        v3.VSwitch(
                            label="Mark Unrefined Segments (gold)",
                            v_model=("show_refined_geodesic_fallbacks",),
                            density="compact",
                            color="grey",
                            hide_details=True,
                            classes="mb-1",
                        )

                        # The refinement's verdict, per group. The counts say how
                        # much of the boundary the field actually drew; the closing
                        # leg says how far apart the two legs were left; the ratio
                        # says how badly the straight arc misrepresented the path.
                        with html.Div(
                            v_if="refine_max_boundary"
                            " || refine_min_boundary"
                            " || show_refined_for_selected_maximum"
                            " || show_refined_for_selected_minimum",
                            classes="mt-1",
                        ):
                            for _kind, _color, _name in (
                                ("descent", "pink", "Maximum boundaries"),
                                ("ascent", "green", "Minimum boundaries"),
                            ):
                                with html.Div(classes="mt-1 pa-2 rounded surface"):
                                    html.Div(
                                        _name,
                                        classes=f"text-caption font-weight-bold text-{_color}",
                                    )
                                    with v3.VRow(
                                        dense=True, classes="text-caption text-center"
                                    ):
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Traced",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_refine_stats['{_kind}']?.n_traced ?? '-' }}}}",
                                                classes=f"text-subtitle-2 font-weight-bold text-{_color}",
                                            )
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Great arc",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_refine_stats['{_kind}']?.n_geodesic ?? '-' }}}}",
                                                classes="text-subtitle-2 font-weight-bold",
                                            )
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Max gap",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_refine_stats['{_kind}'] ? connection_refine_stats['{_kind}'].max_gap_deg.toFixed(1) + '°' : '-' }}}}",
                                                classes="text-subtitle-2 font-weight-bold",
                                            )
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Max ratio",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_refine_stats['{_kind}'] ? connection_refine_stats['{_kind}'].max_curvature_ratio.toFixed(2) : '-' }}}}",
                                                classes="text-subtitle-2 font-weight-bold",
                                            )
                                    # What the boundary is MADE of. Every matrix
                                    # connection is drawn, so the boundary is
                                    # complete by construction -- the hue says who
                                    # drew each segment. Gold = the connector
                                    # stands in (the seed aimed true, so the great
                                    # circle IS the connection, or the field
                                    # refused and the connector is the best link
                                    # available). A bridge is a "met" whose
                                    # closing leg is longer than the field ever
                                    # leaves between two traced tips.
                                    with html.Div(
                                        classes="text-caption text-center mt-1"
                                    ):
                                        html.Span(
                                            f"{{{{ connection_refine_stats['{_kind}']"
                                            f"?.coverage?.n_traced_or_met ?? 0 }}}}"
                                            " by the field, ",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Span(
                                            f"{{{{ connection_refine_stats['{_kind}']"
                                            f"?.coverage?.n_connector_segments ?? 0 }}}} "
                                            "by the connector (gold), ",
                                            classes="text-warning",
                                        )
                                        html.Span(
                                            f"{{{{ connection_refine_stats['{_kind}']"
                                            f"?.coverage?.n_bridge_long ?? 0 }}}}"
                                            " long bridge, ",
                                            classes="text-medium-emphasis",
                                        )
                                        html.Span(
                                            f"{{{{ connection_refine_stats['{_kind}']"
                                            f"?.coverage?.n_skipped ?? 0 }}}} skipped",
                                            classes="text-medium-emphasis",
                                        )
                                    html.Div(
                                        (
                                            f"{{{{ (connection_refine_stats['{_kind}']"
                                            f"?.coverage?.n_skipped ?? 0) > 0"
                                            f" ? 'INCOMPLETE: ' + connection_refine_stats"
                                            f"['{_kind}'].coverage.n_skipped"
                                            f" + ' connection(s) lack CP-table endpoints'"
                                            f" : 'Boundary is COMPLETE: gold is the"
                                            f" connector, colour is the field' }}}}"
                                        ),
                                        classes=(
                                            "text-caption font-weight-bold text-info"
                                        ),
                                    )
                                    # Every warning this group raised: the
                                    # connections that fell back to a great circle
                                    # and the ones that met short of a target, each
                                    # NAMED, so the operator can go look at it.
                                    with html.Div(
                                        v_for=f"(w, i) in (connection_refine_stats['{_kind}']?.warnings ?? [])",
                                        classes="text-warning text-caption font-mono",
                                    ):
                                        html.Span("{{ w }}")

                        # The level-2 verdict, per group. Nodes says how much shape
                        # the curve was given; the two turnings say what the
                        # smoothing did -- total turning is the CHATTER it removed
                        # (chatter's turning is spurious and cancels over a window),
                        # peak turning is the KINK it rounded (rounding a corner
                        # REDISTRIBUTES its angle, so the sum barely moves); and the
                        # deviation is the honesty check -- a curve that is smooth
                        # because it ignored the connection has a large value here.
                        with html.Div(
                            v_if="refine_max_boundary_l2 || refine_min_boundary_l2",
                            classes="mt-2",
                        ):
                            for _kind, _color, _name in (
                                ("descent", "pink", "Maximum boundaries (level 2)"),
                                ("ascent", "green", "Minimum boundaries (level 2)"),
                            ):
                                with html.Div(classes="mt-1 pa-2 rounded surface"):
                                    html.Div(
                                        _name,
                                        classes=f"text-caption font-weight-bold text-{_color}",
                                    )
                                    with v3.VRow(
                                        dense=True, classes="text-caption text-center"
                                    ):
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Nodes",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_smooth_stats['{_kind}']?.n_nodes ?? '-' }}}}",
                                                classes=f"text-subtitle-2 font-weight-bold text-{_color}",
                                            )
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Kinks",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_smooth_stats['{_kind}']?.n_kinks ?? '-' }}}}",
                                                classes="text-subtitle-2 font-weight-bold",
                                            )
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Turn cut",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_smooth_stats['{_kind}'] ? connection_smooth_stats['{_kind}'].median_turn_reduction.toFixed(0) + '%' : '-' }}}}",
                                                classes="text-subtitle-2 font-weight-bold",
                                            )
                                        with v3.VCol(cols=3):
                                            html.Div(
                                                "Max dev",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                f"{{{{ connection_smooth_stats['{_kind}'] ? connection_smooth_stats['{_kind}'].max_deviation_deg.toFixed(2) + '°' : '-' }}}}",
                                                classes="text-subtitle-2 font-weight-bold",
                                            )

                        with html.Div(
                            classes="text-caption text-medium-emphasis mt-1 font-italic",
                        ):
                            html.Div(
                                "A leg starts on the CP's excision boundary, never at its centre: inside that boundary the field is the degenerate core the reduction exists to remove, and a leg started there has no gradient to follow. A leg succeeds by ARRIVING inside the target's excision boundary, not by aiming at it -- on the Pd test dataset the aim test fires 36° short of the minimum. Max gap is the closing great circle; max ratio is the traced length over the straight arc, so 1.00 means the straight connector was right."
                            )

                # Basin Integration Card
                with v3.VCard(
                    v_if="locator_mode === 'find_basins'",
                    elevation=3,
                    classes="mb-3 border-teal",
                    color="surface",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-1 font-weight-bold d-flex align-center"
                        ):
                            v3.VIcon(
                                "mdi-math-integral-box", classes="mr-2", color="teal"
                            )
                            html.Span("Basin Integration")
                    with v3.VCardText(classes="py-2"):
                        # Toggle
                        v3.VSwitch(
                            label="Integrate Fields For Selected Basin",
                            v_model="integrate_basins_enabled",
                            density="compact",
                            color="teal",
                            hide_details=True,
                            classes="mb-2",
                        )
                        # Export button: writes the full-sphere totals plus every
                        # maximum and minimum basin to a CSV beside the .plt.
                        # Independent of the toggle above (and of the Refine
                        # toggles): the export always covers the whole sphere.
                        v3.VBtn(
                            "Export Integration Data",
                            prepend_icon="mdi-file-delimited-outline",
                            click=ctrl.export_basin_integrations,
                            variant="tonal",
                            density="compact",
                            color="teal",
                            classes="mb-2",
                            tooltip=(
                                "Write the full-sphere totals and every maximum and "
                                "minimum basin to <stem>_Basin_Integrations.csv beside "
                                "the .plt (appended; a different field set starts a "
                                "_2 file)"
                            ),
                        )
                        with html.Div(
                            v_if="basin_integration_export_path",
                            classes="text-caption text-teal mb-2",
                        ):
                            html.Span(
                                "Last export: {{ basin_integration_export_path }}"
                            )
                        with html.Div(
                            v_if="basin_integration_export_error",
                            classes="text-caption text-error mb-2",
                        ):
                            html.Span("{{ basin_integration_export_error }}")
                        # Hint shown while no results are ready
                        with html.Div(
                            v_if="!integrate_basins_enabled || !basin_integration_rows || basin_integration_rows.length === 0",
                            classes="text-caption text-medium-emphasis",
                        ):
                            html.Span(
                                "Click a maximum or minimum basin with the corresponding "
                                "Refined Boundaries toggle enabled to integrate. "
                                "Results appear as an overlay in the 3-D view."
                            )

                # Boundary Overlay Card: the basin boundaries and critical points
                # on screen, written out as a layer that can be drawn on ANOTHER
                # field. The viewer computes a ring, refines it and smooths it, and
                # a field change throws it away; an overlay survives because it is
                # loaded, not computed. Export is a pure state read -- the same
                # overlay_from_sources the headless CLI calls -- so the file is a
                # record of the pixels, not a re-derivation of them.
                with v3.VCard(
                    v_if="locator_mode === 'find_basins'",
                    elevation=2,
                    classes="mb-3",
                    color="surface-variant",
                ):
                    with v3.VCardItem():
                        with v3.VCardTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center"
                        ):
                            v3.VIcon(
                                "mdi-vector-polygon",
                                classes="mr-2",
                                color="indigo",
                            )
                            html.Span("Boundary Overlay: Export")

                    v3.VDivider()
                    with v3.VCardText(classes="pt-2 pb-2"):
                        html.Div(
                            "Write the basin boundaries and effective critical "
                            "points on screen to a file beside the .plt, and draw "
                            "them later on ANY field of this set -- or on a "
                            "stretched copy of the same crystal. The geometry is "
                            "stored as unit directions from the nucleus, so the "
                            "boundary lands on the sphere being drawn, at its "
                            "radius. Export captures the highest refinement level "
                            "you have switched on.",
                            classes="text-caption text-medium-emphasis mb-2 font-italic",
                        )
                        v3.VTextField(
                            label="Overlay name",
                            v_model=("overlay_export_name",),
                            density="compact",
                            variant="outlined",
                            hide_details=True,
                            classes="mb-2",
                        )
                        v3.VSelect(
                            label="Basins to export",
                            items=(
                                [
                                    {"title": "Maximum basins", "value": "maximum"},
                                    {"title": "Minimum basins", "value": "minimum"},
                                    {"title": "Both", "value": "both"},
                                ],
                            ),
                            item_value="value",
                            item_title="title",
                            v_model=("overlay_export_polarity",),
                            density="compact",
                            variant="outlined",
                            hide_details=True,
                            classes="mb-2",
                        )
                        v3.VBtn(
                            "Export Overlay",
                            prepend_icon="mdi-export-variant",
                            click=ctrl.export_boundary_overlay,
                            variant="tonal",
                            density="compact",
                            color="indigo",
                            block=True,
                        )

                        with html.Div(
                            v_if="overlay_last_exported_path", classes="mt-2"
                        ):
                            v3.VChip(
                                "Written: {{ overlay_last_exported_path }}",
                                size="x-small",
                                color="success",
                                classes="font-mono",
                            )
                        with html.Div(v_if="overlay_export_error", classes="mt-2"):
                            v3.VAlert(
                                "{{ overlay_export_error }}",
                                type="error",
                                variant="tonal",
                                density="compact",
                            )
                        with html.Div(v_if="overlay_export_summary", classes="mt-2"):
                            with html.Pre(
                                "{{ overlay_export_summary }}",
                                classes="text-caption font-mono pa-2",
                                style=(
                                    "background: rgba(127,127,127,0.12);"
                                    " white-space: pre-wrap; border-radius: 4px;"
                                ),
                            ):
                                pass

                        # ---- Import ------------------------------------------------
                        # The mirror of Export, and the mirror of "Load Parameters":
                        # a file beside the .plt is picked by NAME from the library,
                        # and a file from anywhere else is uploaded by the browser.
                        v3.VDivider(classes="mt-4 mb-3")
                        html.Div(
                            "Import a boundary that was computed on another field "
                            "and draw it on top of this one. The overlay is stored "
                            "as directions from the nucleus, so it lands on the "
                            "sphere you are looking at; it needs the same crystal "
                            "ORIENTATION, which a stretch along z preserves.",
                            classes="text-caption text-medium-emphasis mb-2 font-italic",
                        )
                        with html.Div(classes="d-flex align-center ga-1 mb-2"):
                            v3.VSelect(
                                label="Overlay library",
                                items=("overlay_library",),
                                item_value="value",
                                item_title="title",
                                v_model=("overlay_import_path", None),
                                density="compact",
                                variant="outlined",
                                hide_details=True,
                                classes="flex-grow-1",
                            )
                            v3.VBtn(
                                icon=True,
                                prepend_icon="mdi-refresh",
                                size="small",
                                variant="text",
                                density="compact",
                                click=ctrl.refresh_overlay_library,
                                tooltip=(
                                    "Rescan the directory beside the .plt for "
                                    "<stem>_*.overlay.json files"
                                ),
                            )
                        with html.Div(
                            classes="d-flex align-center ga-1 mb-2",
                            v_if="overlay_library.length === 0",
                        ):
                            html.Span(
                                "No overlays beside this .plt yet. Export one, "
                                "or import from a file.",
                                classes="text-caption text-grey",
                            )
                        with html.Div(classes="d-flex align-center ga-1 mb-2"):
                            v3.VBtn(
                                "Import",
                                prepend_icon="mdi-content-import",
                                click=ctrl.import_overlay_from_library,
                                variant="tonal",
                                density="compact",
                                color="teal",
                                classes="flex-grow-1",
                            )
                            v3.VBtn(
                                "From File...",
                                prepend_icon="mdi-file-upload-outline",
                                click=ctrl.open_overlay_dialog,
                                variant="tonal",
                                density="compact",
                                color="teal",
                                classes="flex-grow-1",
                            )
                            v3.VBtn(
                                "Clear",
                                prepend_icon="mdi-close-circle-outline",
                                click=ctrl.clear_boundary_overlay,
                                variant="text",
                                density="compact",
                                color="grey",
                                v_if="active_overlay",
                            )

                        with html.Div(
                            v_if="overlay_last_imported_path", classes="mt-2"
                        ):
                            v3.VChip(
                                "Loaded: {{ overlay_last_imported_path }}",
                                size="x-small",
                                color="teal",
                                classes="font-mono",
                            )

                        # The three layer switches, shown only once something is
                        # loaded: a switch that can only draw nothing is noise.
                        # They are in BASIN_ONLY_TOGGLES, so flipping one re-draws
                        # the layer without touching the field on screen.
                        with html.Div(v_if="active_overlay", classes="mt-3"):
                            v3.VSwitch(
                                label="Overlay: maximum basins",
                                v_model=("show_overlay_max",),
                                density="compact",
                                color="indigo",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                label="Overlay: minimum basins",
                                v_model=("show_overlay_min",),
                                density="compact",
                                color="teal",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                label="Overlay: critical points",
                                v_model=("show_overlay_cps",),
                                density="compact",
                                color="grey",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # Provenance, in full: which file, which atom, WHICH
                            # FIELD drew the line you are looking at, and which
                            # refinement level the rings carry. The field is the
                            # fact that matters most -- the overlay is drawn on a
                            # DIFFERENT field, and a boundary on screen with no
                            # stated origin is a boundary you cannot interpret.
                            html.Div(
                                "Source: {{ active_overlay.source.atom_symbol }} "
                                "atom {{ active_overlay.source.atom_number }} of "
                                "{{ active_overlay.source.plt_path }} on field "
                                "{{ active_overlay.source.field }}",
                                classes="text-caption text-medium-emphasis font-mono",
                            )
                            # Shown when the overlay came from a DIFFERENT .plt:
                            # the cross-system case, and the one assumption the
                            # comparison rests on. The file stores directions with
                            # no frame attached, so a rotated source would draw a
                            # rotated picture of the wrong sphere and nothing here
                            # would complain. Stretching a cell along its axes
                            # preserves the axes, which is the use case; a rotated
                            # cell is not, and the operator has to know that.
                            v3.VAlert(
                                "From another dataset: the overlay carries "
                                "directions, not a frame. It is placed in the "
                                "orientation of the sphere being drawn, so the "
                                "two crystals must share an orientation -- a "
                                "stretch along the cell axes does, a rotated "
                                "cell does not.",
                                type="warning",
                                variant="tonal",
                                density="compact",
                                v_if="active_overlay.source.plt_path !== plt_file_full",
                            )
                            # The counts and the refinement-level histogram are
                            # printed by the summary block below, NOT dereferenced
                            # here: a template that reads `stats.levels.level_0`
                            # blanks its whole card body when a hand-edited file
                            # has no stats section, which is a failure this drawer
                            # has already paid for once. Only the guaranteed scalar
                            # source fields are read above.
                        with html.Div(v_if="overlay_import_error", classes="mt-2"):
                            v3.VAlert(
                                "{{ overlay_import_error }}",
                                type="error",
                                variant="tonal",
                                density="compact",
                            )
                        with html.Div(v_if="overlay_import_summary", classes="mt-2"):
                            with html.Pre(
                                "{{ overlay_import_summary }}",
                                classes="text-caption font-mono pa-2",
                                style=(
                                    "background: rgba(127,127,127,0.12);"
                                    " white-space: pre-wrap; border-radius: 4px;"
                                ),
                            ):
                                pass

                # Additional Tools Card (collapsed by default; toggle to open)
                with v3.VExpansionPanels(
                    v_if="locator_mode === 'find_basins'",
                    v_model=("additional_tools_open", []),
                    multiple=True,
                    flat=True,
                    classes="mb-3",
                ):
                    with v3.VExpansionPanel(value="additional_tools"):
                        with v3.VExpansionPanelTitle(
                            classes="text-subtitle-2 font-weight-bold d-flex align-center justify-space-between"
                        ):
                            with html.Div(classes="d-flex align-center"):
                                v3.VIcon(
                                    "mdi-connection", classes="mr-2", color="amber"
                                )
                                html.Span("Additional Tools")
                            v3.VChip(
                                "{{ connection_stats.n_connected }}/{{ connection_stats.n_branches }} connect",
                                size="x-small",
                                color="amber-darken-2",
                            )
                        with v3.VExpansionPanelText(classes="pt-2 pb-2"):
                            v3.VSwitch(
                                label="Show Arcs From Selected Maximum",
                                v_model=("show_max_saddle_arcs",),
                                density="compact",
                                color="amber",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # Step 6. The cyan connectors are gradient ascents, which
                            # chatter across the crest in flat ground: a sawtooth whose
                            # teeth are one mesh pitch long. This replaces each chatter
                            # run with one smooth spherical curve, pinning the endpoints,
                            # the transited excision centres and the detected corners so a
                            # real sharp bend stays sharp. Gold geodesic arcs are never
                            # touched, and the traced path is kept for comparison.
                            v3.VSwitch(
                                label="Smooth Sawtooth Chatter",
                                v_model=("refine_ridge_paths",),
                                density="compact",
                                color="cyan",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # The coarse rendering. Where the switch above preserves the
                            # ascent and removes only mesh-scale chatter, this replaces it
                            # with ONE curve through a handful of structural nodes, spaced
                            # NODE_PITCH mesh pitches apart. The spacing is a low-pass
                            # filter's cutoff: on a connector that spirals inside an
                            # excision region, fine spacing reproduces the winding and
                            # coarse spacing filters it out. This is the line the 3D
                            # representation wants; the ascent is what it wants to show.
                            v3.VSwitch(
                                label="Coarse Structural Curves",
                                v_model=("coarse_ridge_curves",),
                                density="compact",
                                color="cyan",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # The probe draws, it does not move: black circles at the
                            # sharp continuous bends, white circles at the ridge the
                            # field puts beside the traced path. Judge the criterion
                            # here before the refinement is rebuilt on it.
                            v3.VSwitch(
                                label="Probe Ridge Points (Diagnostic)",
                                v_model=("probe_ridge_points",),
                                density="compact",
                                color="grey",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # Step 3, GRADIENT TRACING -- the primary connector. The
                            # straight great-circle arc is the RAY's answer about an
                            # endpoint: a hypothesis that a ridge/valley exists between
                            # these two critical points. On a field whose crests curve
                            # it cuts across the contours, which is not what a basin
                            # boundary is. This casts the same ray (so the candidate
                            # terminus is still found the straight way), then walks the
                            # field uphill from the saddle's port -- downhill for a
                            # descent -- and DRAWS that path. The ray's verdict survives
                            # as ``ray_predicted_id``: a trace that arrives there
                            # vindicates it, one that arrives elsewhere MOVES the
                            # association, one that arrives nowhere leaves the ray's
                            # verdict standing with the traced stub drawn beside the dim
                            # straight connector. Off by default because it can change
                            # the basin ADJACENCY, which is a claim about the field and
                            # not a rendering choice; independent of gradify below, since
                            # a traced path is already a gradient path.
                            v3.VSwitch(
                                label="Gradient Path Connectors",
                                v_model=("trace_connectors",),
                                density="compact",
                                color="cyan",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # The traced/arrived/stalled readout, and the one number that
                            # matters: how often the field disagreed with the ray. A
                            # disagreement is a renamed association, not a cosmetic
                            # change, so it is shown beside the switch rather than buried
                            # in a JSON export. Bound to the TOP-LEVEL
                            # ``trace_connector_stats`` metric, not through
                            # ``connection_stats``: a template reads one state attribute as
                            # its root, and the nested copy under connection_stats exists
                            # for the export/replay path, which is a different reader. The
                            # key is seeded at startup, so flipping the switch cannot paint
                            # a card whose readout dereferences ``undefined`` -- which is
                            # what killed this card's whole body once. When tracing is off
                            # every count is 0 and this line says so, not a stale number.
                            html.Div(
                                "Traced {{ trace_connector_stats.n_traced }} / {{ trace_connector_stats.n_branches }} · arrived {{ trace_connector_stats.n_trace_arrived }} · stalled {{ trace_connector_stats.n_trace_stalled }} · ray disagreed {{ trace_connector_stats.n_ray_disagrees }}",
                                v_if="trace_connectors",
                                classes="text-caption text-cyan mt-1 mb-2",
                            )
                            # Arc gradification -- the ALTERNATIVE to tracing above, kept
                            # because the two make different claims. This keeps the
                            # straight arc's own geometry and endpoint identity and moves
                            # its free nodes SIDEWAYS onto the crest with the probe's
                            # criterion, so the connector crosses the contours
                            # perpendicular to them. Ends never move, so no adjacency is
                            # touched: where tracing can rename which maximum a saddle
                            # feeds, gradifying only ever reshapes a line between two
                            # fixed critical points. The two are independent, and on a
                            # traced path this one has nothing to bend.
                            v3.VSwitch(
                                label="Gradify Arcs Into Gradient Paths",
                                v_model=("gradify_arcs",),
                                density="compact",
                                color="amber",
                                hide_details=True,
                                classes="mb-1",
                            )
                            with html.Div(
                                v_if="gradify_arcs",
                                classes="d-flex justify-space-between align-center mt-1",
                            ):
                                html.Div(
                                    "Free Nodes Per Arc",
                                    classes="text-caption font-weight-bold text-medium-emphasis",
                                )
                                html.Div(
                                    "{{ Number(arc_gradify_nodes).toFixed(0) }}",
                                    classes="text-caption font-weight-bold text-amber",
                                )
                            v3.VSlider(
                                v_if="gradify_arcs",
                                min=5.0,
                                max=40.0,
                                step=1.0,
                                v_model=("arc_gradify_nodes",),
                                density="compact",
                                thumb_label=False,
                                color="amber",
                                classes="mt-1",
                            )
                            # Minimum basin boundaries: closed cycles enclosing each
                            # minimum CP. Show individual minimum or all at once.
                            v3.VSwitch(
                                label="Show Basin Boundary For Selected Minimum",
                                v_model=("show_basin_for_selected_minimum",),
                                density="compact",
                                color="green",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                label="Show All Minimum Basin Boundaries",
                                v_model=("show_all_minimum_basins",),
                                density="compact",
                                color="green",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # Maximum basin boundaries (basin v11): the same rule read
                            # from the other end. A hill's ring is made of the VALLEY
                            # floors that surround it, so a maximum is bounded exactly
                            # as a minimum is -- by connectivity, and drawn in purple,
                            # the colour of the centre it bounds.
                            v3.VSwitch(
                                label="Show Basin Boundary For Selected Maximum",
                                v_model=("show_basin_for_selected_maximum",),
                                density="compact",
                                color="purple",
                                hide_details=True,
                                classes="mb-1",
                            )
                            v3.VSwitch(
                                label="Show All Maximum Basin Boundaries",
                                v_model=("show_all_maximum_basins",),
                                density="compact",
                                color="purple",
                                hide_details=True,
                                classes="mb-1",
                            )
                            # One summary per polarity, rendered from the SAME function
                            # that gated the drawing, so the drawer can never
                            # contradict the screen. A minimum's basin carries no ring
                            # gate (v10 parity, gate = None); a maximum's is closed by
                            # 0.5° rings -- the asymmetry is stated on the panel, not
                            # hidden in a default. Each line is one preformatted
                            # `summary` string plus the gate's warnings verbatim.
                            for _basin in (
                                ("minimum", "active_min_basins", "amber"),
                                ("maximum", "active_max_basins", "purple"),
                            ):
                                _pol, _ids_key, _color = _basin
                                # Opens for a drawn group, and for a group whose
                                # "for selected" switch is on with nothing selected:
                                # that is the one case where the drawer must speak
                                # up, because the switch is lit, the screen is bare,
                                # and the reason is visible nowhere else.
                                with html.Div(
                                    v_if=f"{_ids_key}.length > 0"
                                    f" || basin_selection_pending['{_pol}']",
                                    classes="mt-1 pa-2 rounded surface text-caption",
                                ):
                                    html.Div(
                                        basin_stats_template(_pol),
                                        classes=f"text-{_color}-accent-text",
                                    )
                                    # The "select a centre first" sentence, above the
                                    # warnings: it names the switches the operator
                                    # just clicked.
                                    html.Div(
                                        "{{ basin_selection_pending['" + _pol + "'] }}",
                                        v_if=f"basin_selection_pending['{_pol}']",
                                        classes="text-warning text-caption",
                                    )
                                    with html.Div(
                                        v_for=f"(w, i) in basin_group_stats['{_pol}']['warnings']",
                                        key="i",
                                        classes="text-warning text-caption",
                                    ):
                                        html.Div("{{ w }}")

                            # Whole-topology validity verdict (topology_validator):
                            # opt-in toggle (default off) + one-line verdict over
                            # BOTH polarities -- every minimum basin boundary must
                            # be a closed alternating saddle/maxima cycle and every
                            # maximum one over saddles/minima, with the closure
                            # (drain/ascent) consistency checked too.
                            v3.VSwitch(
                                label="Check Valid Basins",
                                v_model=("validate_basin_topology_enabled",),
                                density="compact",
                                color="teal",
                                hide_details=True,
                                classes="mt-1 mb-1",
                            )
                            html.Div(
                                "Topology: {{ topology_validation_text }}",
                                v_if="validate_basin_topology_enabled",
                                classes="mt-1 pa-2 rounded surface text-caption",
                            )

                            with html.Div(v_if="show_max_saddle_arcs"):
                                with html.Div(classes="mt-2 pa-2 rounded surface"):
                                    with v3.VRow(
                                        dense=True, classes="text-caption text-center"
                                    ):
                                        with v3.VCol(cols=4):
                                            html.Div(
                                                "Saddles",
                                                classes="text-medium-emphasis",
                                            )
                                            html.Div(
                                                "{{ connection_stats.n_saddles_connected }}",
                                                classes="text-subtitle-2 font-weight-bold text-amber",
                                            )
                                        with v3.VCol(cols=4):
                                            html.Div(
                                                "Maxima", classes="text-medium-emphasis"
                                            )
                                            html.Div(
                                                "{{ connection_stats.n_maxima_connected }}",
                                                classes="text-subtitle-2 font-weight-bold text-amber",
                                            )
                                        with v3.VCol(cols=4):
                                            html.Div(
                                                "Mutual", classes="text-medium-emphasis"
                                            )
                                            html.Div(
                                                "{{ connection_stats.n_mutual }}",
                                                classes="text-subtitle-2 font-weight-bold text-amber",
                                            )
                                    html.Div(
                                        "Mean cross-track {{ Number(connection_stats.mean_cross_track_deg).toFixed(2) }}° (max {{ Number(connection_stats.max_cross_track_deg).toFixed(2) }}°), mean separation {{ Number(connection_stats.mean_separation_deg).toFixed(1) }}°",
                                        classes="text-caption text-medium-emphasis mt-1",
                                    )
                                    # Occlusion is the finding, not a failure: a
                                    # branch blocked by a minimum means the ray
                                    # crosses a basin on the way, so the straight-line
                                    # connector cannot reach the maximum behind it.
                                    with html.Div(
                                        v_if="connection_stats.n_occluded > 0"
                                    ):
                                        html.Div(
                                            "{{ connection_stats.n_occluded }} occluded ({{ connection_stats.n_blocked_by_minimum }} by a minimum, {{ connection_stats.n_blocked_by_saddle }} by a saddle) · {{ connection_stats.n_no_target }} no target",
                                            classes="text-caption text-deep-orange mt-1",
                                        )
                                    # The two-stage split. Gradient connectors are the
                                    # branches the straight ray could not resolve (the
                                    # maximum lay behind the port, off the cone) and the
                                    # field climb finished -- cyan in the scene.
                                    with html.Div(
                                        v_if="connection_stats.n_gradient > 0"
                                    ):
                                        html.Div(
                                            "{{ connection_stats.n_gradient }} by gradient ascent (cyan), {{ connection_stats.n_geodesic }} by great circle (gold)",
                                            classes="text-caption text-cyan mt-1",
                                        )
                                    # Transit accounting: a branch carried across an
                                    # excision region terminated in noise, and the
                                    # ascent was resumed at that boundary's field
                                    # maximum and climbed on.
                                    with html.Div(
                                        v_if="connection_stats.n_transited > 0"
                                    ):
                                        html.Div(
                                            "{{ connection_stats.n_transited }} carried across an excision region ({{ connection_stats.transited_regions.join(', ') }})",
                                            classes="text-caption text-orange mt-1",
                                        )
                                    # Completion accounting: a climb that converged on a
                                    # maximum but stepped past it (a sharp peak makes a
                                    # one-pitch integrator overshoot and orbit just
                                    # outside the disc) is finished with a straight leg
                                    # onto the centre, so the path terminates AT the
                                    # maximum. The leg is a completion, not a measurement.
                                    with html.Div(
                                        v_if="connection_stats.n_completed > 0"
                                    ):
                                        html.Div(
                                            "{{ connection_stats.n_completed }} completed onto its maximum (last leg drawn, not measured; longest {{ Number(connection_stats.max_completed_leg_deg).toFixed(1) }}°)",
                                            classes="text-caption text-info mt-1",
                                        )
                                    # Smoothing accounting. The drawn line is an
                                    # INTERPRETATION of the ascent, so its cost is shown
                                    # next to the record it interprets: how many
                                    # connectors were touched, what the operation
                                    # removed, and how many corners survived as corners.
                                    # The two modes report different quantities, so the
                                    # line is per-mode: runs for the fidelity smoother,
                                    # nodes for the coarse curve.
                                    with html.Div(
                                        v_if="refine_ridge_paths && !coarse_ridge_curves"
                                    ):
                                        html.Div(
                                            "{{ connection_stats.n_refined }} cyan ridges smoothed ({{ connection_stats.n_refined_runs }} sawtooth runs removed; {{ connection_stats.n_refined_corners }} corners kept sharp; total turning {{ Number(connection_stats.total_turn_before_deg).toFixed(0) }}° → {{ Number(connection_stats.total_turn_after_deg).toFixed(0) }}°; max deviation from traced {{ Number(connection_stats.max_refine_shift_deg).toFixed(2) }}°)",
                                            classes="text-caption text-cyan mt-1",
                                        )
                                        # The descent side of the same switch, in the
                                        # same words: a traced valley chatters exactly
                                        # like an ascent chatters, and the basin boundary
                                        # is drawn from THESE polylines, so the operator
                                        # has to be able to see that the rule reached them
                                        # too. Guarded on a comparison, not a dereference:
                                        # before the first topology run the metric is {}
                                        # and `undefined > 0` is simply false.
                                        html.Div(
                                            "descent (saddle→min, basin arcs): {{ descent_connection_stats.n_refined }}/{{ descent_connection_stats.n_gradient }} valleys smoothed ({{ descent_connection_stats.n_refined_runs }} runs removed; {{ descent_connection_stats.n_refined_corners }} corners kept sharp; max deviation from traced {{ Number(descent_connection_stats.max_refine_shift_deg).toFixed(2) }}°)",
                                            v_if="descent_connection_stats.n_refined > 0",
                                            classes="text-caption text-grey mt-1",
                                        )
                                    with html.Div(v_if="coarse_ridge_curves"):
                                        html.Div(
                                            "{{ connection_stats.n_refined }} cyan ridges drawn as coarse curves ({{ connection_stats.n_curve_nodes }} structural nodes; {{ connection_stats.n_refined_corners }} corners kept sharp; total turning {{ Number(connection_stats.total_turn_before_deg).toFixed(0) }}° → {{ Number(connection_stats.total_turn_after_deg).toFixed(0) }}°; max deviation from traced {{ Number(connection_stats.max_refine_shift_deg).toFixed(2) }}°)",
                                            classes="text-caption text-cyan mt-1",
                                        )
                                        html.Div(
                                            "descent (saddle→min, basin arcs): {{ descent_connection_stats.n_refined }}/{{ descent_connection_stats.n_gradient }} valleys drawn as coarse curves ({{ descent_connection_stats.n_curve_nodes }} structural nodes; {{ descent_connection_stats.n_refined_corners }} corners kept sharp; total turning {{ Number(descent_connection_stats.total_turn_before_deg).toFixed(0) }}° → {{ Number(descent_connection_stats.total_turn_after_deg).toFixed(0) }}°)",
                                            v_if="descent_connection_stats.n_refined > 0",
                                            classes="text-caption text-grey mt-1",
                                        )
                                    # Gradification accounting. The straight arc is the
                                    # ray's answer about an ENDPOINT; the gradified arc is
                                    # a statement about the FIELD, so the card says what
                                    # the field answered: how many arcs it let the rule
                                    # bend, how many nodes were measured ("moved") versus
                                    # inherited ("carried"), how far the steps were, and
                                    # the RESIDUAL -- the same criterion asked again at the
                                    # bent positions, i.e. the arc's error as a gradient
                                    # path. Off/zero arcs are named, not hidden.
                                    with html.Div(v_if="arc_gradify_stats.on"):
                                        html.Div(
                                            "gradify: {{ arc_gradify_stats.n_gradified }}/{{ arc_gradify_stats.n_arcs }} gold arcs bent onto the crest"
                                            + " ({{ arc_gradify_stats.n_nodes }} nodes: {{ arc_gradify_stats.n_moved }} measured, {{ arc_gradify_stats.n_carried }} carried, {{ arc_gradify_stats.n_pinned_nodes }} pinned)"
                                            + " · step {{ (arc_gradify_stats.median_offset_pitch * 100).toFixed(0) }}% of a pitch (max {{ (arc_gradify_stats.max_offset_pitch * 100).toFixed(0) }}%)"
                                            + " · residual {{ (arc_gradify_stats.residual_median_pitch * 100).toFixed(0) }}%",
                                            classes="text-caption text-amber mt-1",
                                        )
                                        html.Div(
                                            "{{ arc_gradify_stats.n_all_refused }} arc{{ arc_gradify_stats.n_all_refused === 1 ? '' : 's' }} the field refused everywhere: left straight",
                                            v_if="arc_gradify_stats.n_all_refused > 0",
                                            classes="text-caption text-orange mt-1",
                                        )
                                        html.Div(
                                            "descent (basin arcs): {{ arc_gradify_stats.descent.n_gradified }}/{{ arc_gradify_stats.descent.n_arcs }} bent, residual {{ (arc_gradify_stats.descent.residual_median_pitch * 100).toFixed(0) }}% of a pitch",
                                            v_if="arc_gradify_stats.descent && arc_gradify_stats.descent.on",
                                            classes="text-caption text-grey mt-1",
                                        )
                                    # The probe's numbers, so "did it find the ridge?"
                                    # is answered by the tool. Median offset is the
                                    # honest size of the correction: Entry 058 reported
                                    # a max and the max was the knot.
                                    with html.Div(v_if="ridge_probe_stats.on"):
                                        html.Div(
                                            "probe: {{ ridge_probe_stats.n_points }} ridge points (white, ticked to the path), {{ ridge_probe_stats.n_knots }} knots; median offset {{ (ridge_probe_stats.median_offset_pitch * 100).toFixed(0) }}% of a pitch",
                                            classes="text-caption text-grey mt-1",
                                        )
                                        # The scope, named. These counters describe the
                                        # connectors on screen, not the run, and the
                                        # saved snapshot says the same thing -- so the
                                        # operator can tell "4 of one basin" from "4 of
                                        # 928" without recomputing anything.
                                        html.Div(
                                            "{{ ridge_probe_stats.n_connections }} probed connector{{ ridge_probe_stats.n_connections === 1 ? '' : 's' }}"
                                            + " · on screen: {{ ridge_probe_stats.scope_basin_id || ridge_probe_stats.scope_saddle_id || 'all (full field)' }}",
                                            classes="text-caption text-grey",
                                        )
                                        # Refusals named, so a bare stretch of cyan is
                                        # readable as "the field is flat here" rather
                                        # than as a broken probe. Measured on ethene3:
                                        # every refused step lands at the path's own
                                        # field value to 4 decimals -- 0 of 22
                                        # out_of_reach steps would have gained
                                        # anything. The ridge is developed near the
                                        # maxima; along the legs f is 0.4-1.3% of span.
                                        html.Div(
                                            "{{ ridge_probe_stats.n_refused }} samples refused (grey): the field defines no ridge within reach there",
                                            classes="text-caption text-grey mt-1",
                                        )
                                    # The commitment audit. Every ascent branch must be
                                    # claimed, occluded, or unresolved WITH A GATE, and
                                    # no two branches may draw the same line. A non-zero
                                    # count is a bug, not a finding, so it is shown in
                                    # red and only when it fires.
                                    with html.Div(
                                        v_if="connection_stats.n_uncommitted > 0 || connection_stats.n_degenerate_arcs > 0 || connection_stats.n_gradient_uncommitted > 0"
                                    ):
                                        html.Div(
                                            "AUDIT FAIL: {{ connection_stats.n_uncommitted }} uncommitted, {{ connection_stats.n_gradient_uncommitted }} gradient paths uncommitted ({{ connection_stats.uncommitted_branches.join(', ') }}), {{ connection_stats.n_degenerate_arcs }} degenerate arcs ({{ connection_stats.degenerate_arcs.join(', ') }})",
                                            classes="text-caption text-red font-weight-bold mt-1",
                                        )

                                with html.Div(
                                    v_if="!selected_basin_center && !selected_saddle_id"
                                ):
                                    html.Div(
                                        "Select a maximum (arcs arriving) or a saddle (arcs leaving) to draw its connectors.",
                                        classes="text-caption text-medium-emphasis mt-2 font-italic",
                                    )
                                with html.Div(
                                    v_if="selected_basin_center && selected_basin_center.polarity === 'minimum'"
                                ):
                                    html.Div(
                                        "Minima have no ascent connections; select a maximum.",
                                        classes="text-caption text-medium-emphasis mt-2 font-italic",
                                    )

                                with html.Div(
                                    v_if="(selected_basin_center && selected_basin_center.polarity === 'maximum') || selected_saddle_id"
                                ):
                                    with html.Div(v_if="selected_saddle_id"):
                                        html.Div(
                                            "Ascent branches leaving {{ selected_saddle_id }}. A cyan path that ends in mid-sphere is a gradient climb that reached its highest point on ground the topology does not call a maximum.",
                                            classes="text-caption text-cyan mt-1 font-italic",
                                        )
                                    with v3.VTable(classes="text-caption"):
                                        with html.Thead():
                                            with html.Tr():
                                                html.Th("Saddle")
                                                html.Th("Target")
                                                html.Th("Along", classes="text-center")
                                                html.Th("Cross", classes="text-center")
                                                html.Th("Sep", classes="text-center")
                                        with html.Tbody():
                                            with html.Tr(
                                                v_for="a in max_arcs_list",
                                                key="a.saddle_id + '-' + a.branch_index",
                                            ):
                                                with html.Td(
                                                    classes="font-mono font-weight-bold"
                                                ):
                                                    html.Span("{{ a.saddle_id }}")
                                                    html.Span(
                                                        "/{{ a.branch_index }}",
                                                        classes="text-medium-emphasis",
                                                    )
                                                    v3.VChip(
                                                        "grad",
                                                        size="x-small",
                                                        color="cyan",
                                                        classes="ml-1",
                                                        v_if="a.method === 'gradient'",
                                                    )
                                                    v3.VChip(
                                                        "transit",
                                                        size="x-small",
                                                        color="orange",
                                                        classes="ml-1",
                                                        v_if="a.transited_ids.length > 0",
                                                    )
                                                    v3.VChip(
                                                        "complete",
                                                        size="x-small",
                                                        color="info",
                                                        classes="ml-1",
                                                        v_if="a.completed_leg_deg != null",
                                                    )
                                                    # The line drawn is the REFINED
                                                    # ridge, not the raw ascent: the
                                                    # chip says so, so the overlay is
                                                    # never mistaken for a measurement.
                                                    v3.VChip(
                                                        "refined",
                                                        size="x-small",
                                                        color="success",
                                                        classes="ml-1",
                                                        v_if="a.refined",
                                                    )
                                                    v3.VChip(
                                                        "M",
                                                        size="x-small",
                                                        color="teal",
                                                        classes="ml-1",
                                                        v_if="a.mutual",
                                                    )
                                                    v3.VChip(
                                                        "prov",
                                                        size="x-small",
                                                        color="grey",
                                                        v_if="!a.verified",
                                                        classes="ml-1",
                                                    )
                                                # The far end of the connector: the
                                                # maximum it claims, or "stall" for a
                                                # climb that topped out on ground the
                                                # topology does not call a maximum.
                                                with html.Td(
                                                    classes="font-mono text-caption"
                                                ):
                                                    html.Span(
                                                        "{{ a.max_id }}",
                                                        v_if="a.max_id",
                                                    )
                                                    v3.VChip(
                                                        "stall",
                                                        size="x-small",
                                                        color="deep-orange",
                                                        v_if="!a.max_id && a.stall_point",
                                                    )
                                                    html.Span(
                                                        "—",
                                                        classes="text-medium-emphasis",
                                                        v_if="!a.max_id && !a.stall_point",
                                                    )
                                                # A gradient connector has no cross-track
                                                # (it is not a ray), so the cells must
                                                # tolerate null -- .toFixed on null throws.
                                                html.Td(
                                                    "{{ a.along_track_deg != null ? a.along_track_deg.toFixed(1) : '-' }}°",
                                                    classes="text-center font-mono",
                                                )
                                                html.Td(
                                                    "{{ a.cross_track_deg != null ? a.cross_track_deg.toFixed(2) : '-' }}°",
                                                    classes="text-center font-mono",
                                                )
                                                html.Td(
                                                    "{{ a.separation_deg != null ? a.separation_deg.toFixed(1) : '-' }}°",
                                                    classes="text-center font-mono",
                                                )

                                with html.Div(
                                    classes="text-caption text-medium-emphasis mt-1 font-italic",
                                ):
                                    html.Div(
                                        "Each ascent branch launches from its port on the saddle's excision boundary and walks outward, connecting to the FIRST maximum in its forward sector; a minimum or saddle whose excision disc the ray enters occludes it. The connector drawn is the single great circle from saddle centre to maximum centre. Along = arc-length to the basin boundary (the ranking key), Cross = perpendicular deviation, Sep = centre-to-centre angle."
                                    )

        # Toolbar
        with layout.toolbar:
            v3.VSpacer()
            v3.VBtn(
                "Save Parameters",
                prepend_icon="mdi-content-save",
                click=ctrl.save_parameters,
                variant="tonal",
                density="compact",
                color="success",
                tooltip=(
                    "Write every editable control, the run context, the view "
                    "camera and the derived metrics to a JSON file next to "
                    "the .plt for headless reproduction"
                ),
            )
            v3.VBtn(
                "Load Parameters",
                prepend_icon="mdi-content-load",
                click=ctrl.open_load_dialog,
                variant="tonal",
                density="compact",
                color="info",
                tooltip=(
                    "Restore a saved parameter snapshot: the file, atom, "
                    "field, controls and camera it describes"
                ),
            )
            v3.VBtn(
                "Import Overlay",
                prepend_icon="mdi-layers-import",
                click=ctrl.open_overlay_dialog,
                variant="tonal",
                density="compact",
                color="teal",
                tooltip=(
                    "Draw a saved basin-boundary overlay (boundaries + critical "
                    "points) on top of the field being displayed, from the "
                    "library beside the .plt or from any file"
                ),
            )
            v3.VBtn(
                "Reset Defaults",
                prepend_icon="mdi-restore",
                click=ctrl.reset_defaults,
                variant="tonal",
                density="compact",
                color="warning",
                tooltip="Restore all analysis sliders, switches and reduction toggles",
            )
            v3.VBtn(
                "Reset Camera",
                prepend_icon="mdi-camera-flip-outline",
                click=ctrl.reset_camera,
                variant="tonal",
                density="compact",
                color="primary",
                tooltip="Frame the view on the atom and orbit about its nucleus",
            )
            # Molecule inset: the upper-left ball-and-stick reference view.
            # The switch hides the inset renderer; the toggle chooses the whole
            # molecule or the analysed subset. The current atom is always the
            # coloured one; everything else is dimmed grey.
            with html.Div(classes="d-flex align-center ml-3"):
                v3.VSwitch(
                    label="Molecule inset",
                    v_model=("show_molecule_inset", True),
                    density="compact",
                    hide_details=True,
                    color="teal",
                    tooltip=(
                        "Upper-left ball-and-stick view of the molecule; it "
                        "rotates with the main view and singles out the atom "
                        "being analysed"
                    ),
                )
                with v3.VBtnToggle(
                    v_model=("molecule_inset_mode", "full"),
                    density="compact",
                    classes="ml-2",
                    divided=True,
                    color="teal",
                    v_if="show_molecule_inset",
                ):
                    v3.VBtn("Full", value="full")
                    v3.VBtn("Analysed", value="analyzed")

        # 3D Viewport with direct clicking
        with layout.content:
            with html.Div(
                style="position: relative; width: 100%; height: 100%; cursor: pointer;",
                click=(
                    ctrl.on_scene_click,
                    "[$event.offsetX, $event.offsetY, $event.currentTarget.clientWidth, $event.currentTarget.clientHeight]",
                ),
                # VIEW WEDGE: moving the cursor retires the click highlight
                # (the glyph is transient, the boundary is pinned). The handler
                # is a no-op outside wedge mode and when nothing is highlighted,
                # so basin-mode mousemoves cost nothing.
                v_on_mousemove=ctrl.clear_wedge_highlight,
            ):
                view = VtkRemoteView(render_window, interactive_ratio=1.0)
                ctrl.view_update = view.update
                ctrl.view_reset_camera = view.reset_camera

                # ── Basin-integration overlay ───────────────────────────────
                # Anchored to the bottom-left of the 3-D canvas; black (80 %
                # opaque) rectangle with white text so it stays legible on any
                # field colour-map.  The table body scrolls inside a fixed
                # max-height box so a long field list cannot grow the card over
                # the viewer.  Scrolling needs the wheel, so the scrolling box
                # takes pointer-events:auto -- drags inside the card do not
                # rotate the viewer (clicks elsewhere on the canvas still do).
                with html.Div(
                    v_if="integrate_basins_enabled && basin_integration_rows && basin_integration_rows.length > 0",
                    style=(
                        "position: absolute;"
                        "bottom: 18px;"
                        "left: 18px;"
                        "background: rgba(0,0,0,0.80);"
                        "border-radius: 6px;"
                        "padding: 6px 12px 8px 12px;"
                        "color: #fff;"
                        "font-size: 11px;"
                        "min-width: 360px;"
                        "max-width: 48%;"
                        "box-shadow: 0 2px 10px rgba(0,0,0,0.30);"
                        "z-index: 10;"
                    ),
                ):
                    # Header: basin id / polarity / area
                    with html.Div(
                        style="margin-bottom: 4px; font-weight: 700; font-size: 11px; white-space: nowrap;"
                    ):
                        html.Span(
                            "{{ basin_integration_id }}"
                            " ({{ basin_integration_polarity }})"
                            " \u2014 "
                            "{{ basin_integration_area_sr ? basin_integration_area_sr.toFixed(4) + '\u202fsr / ' + basin_integration_area_a2.toFixed(4) + '\u202f\u00c5\u00b2' : '' }}"
                        )
                    # Field table: fixed max-height with its own scrollbar so
                    # the card cannot grow with the field list.
                    with html.Div(
                        style=(
                            "max-height: 170px;"
                            "overflow-y: auto;"
                            "overscroll-behavior: contain;"
                            "pointer-events: auto;"
                        )
                    ):
                        with html.Table(
                            style="width: 100%; border-collapse: collapse; font-family: monospace; font-size: 11px;"
                        ):
                            with html.Thead():
                                with html.Tr(
                                    style="border-bottom: 1px solid rgba(255,255,255,0.30);"
                                ):
                                    html.Th(
                                        "Field",
                                        style=(
                                            "text-align: left; padding: 1px 8px 2px 0;"
                                            " font-weight: 700; position: sticky;"
                                            " top: 0; background: rgba(0,0,0,0.95);"
                                        ),
                                    )
                                    html.Th(
                                        "Integral",
                                        style=(
                                            "text-align: right; padding: 1px 0 2px 12px;"
                                            " font-weight: 700; position: sticky;"
                                            " top: 0; background: rgba(0,0,0,0.95);"
                                        ),
                                    )
                            with html.Tbody():
                                with html.Tr(
                                    v_for="row in basin_integration_rows",
                                    key="row.field",
                                ):
                                    html.Td(
                                        "{{ row.pretty }}",
                                        style="text-align: left; padding: 1px 8px 1px 0; white-space: nowrap;",
                                    )
                                    html.Td(
                                        "{{ row.integral }}",
                                        style="text-align: right; padding: 1px 0 1px 12px;",
                                    )

        # Load Parameters dialog. The file is picked in the browser and
        # uploaded to the server, so a snapshot can be restored without the
        # server knowing where it lives on disk.
        with v3.VDialog(v_model=("load_dialog_open", False), max_width="640"):
            with v3.VCard():
                with v3.VCardTitle(classes="text-subtitle-1 font-weight-bold"):
                    html.Span("Load Parameters")
                v3.VDivider()
                with v3.VCardText(classes="pt-3"):
                    html.Div(
                        "Choose a parameter snapshot (.json) written by "
                        '"Save Parameters". The file, atom, field, controls '
                        "and camera it describes are restored.",
                        classes="text-caption text-medium-emphasis mb-3",
                    )
                    v3.VFileInput(
                        label="Parameter file",
                        v_model=("load_dialog_file", None),
                        accept=".json",
                        prepend_icon="mdi-file-code-outline",
                        density="compact",
                        variant="outlined",
                        show_size=True,
                        truncate_length=40,
                        hide_details=True,
                        __properties=["accept"],
                    )
                    with html.Div(v_if="params_load_error", classes="mt-3"):
                        v3.VAlert(
                            "{{ params_load_error }}",
                            type="error",
                            variant="tonal",
                            density="compact",
                        )
                with v3.VCardActions():
                    v3.VSpacer()
                    v3.VBtn(
                        "Cancel",
                        variant="text",
                        density="compact",
                        click=ctrl.close_load_dialog,
                    )
                    v3.VBtn(
                        "Load",
                        variant="tonal",
                        density="compact",
                        color="info",
                        click=ctrl.confirm_load_parameters,
                    )

        # Import Overlay dialog: the browser-side half of the import. The
        # library dropdown can only name files beside the open .plt; this is how
        # an overlay written on another machine, or in another directory, gets
        # here. The bytes are uploaded, so the server never needs the path.
        with v3.VDialog(v_model=("overlay_dialog_open", False), max_width="640"):
            with v3.VCard():
                with v3.VCardTitle(classes="text-subtitle-1 font-weight-bold"):
                    html.Span("Import Boundary Overlay")
                v3.VDivider()
                with v3.VCardText(classes="pt-3"):
                    html.Div(
                        'Choose an overlay (.overlay.json) written by "Export '
                        'Overlay". Its basin boundaries and critical points are '
                        "drawn on the sphere you are looking at, on whatever "
                        "field is displayed. The source orientation must match.",
                        classes="text-caption text-medium-emphasis mb-3",
                    )
                    v3.VFileInput(
                        label="Overlay file",
                        v_model=("overlay_dialog_file", None),
                        accept=".json",
                        prepend_icon="mdi-file-code-outline",
                        density="compact",
                        variant="outlined",
                        show_size=True,
                        truncate_length=40,
                        hide_details=True,
                        __properties=["accept"],
                    )
                    with html.Div(v_if="overlay_import_error", classes="mt-3"):
                        v3.VAlert(
                            "{{ overlay_import_error }}",
                            type="error",
                            variant="tonal",
                            density="compact",
                        )
                with v3.VCardActions():
                    v3.VSpacer()
                    v3.VBtn(
                        "Cancel",
                        variant="text",
                        density="compact",
                        click=ctrl.close_overlay_dialog,
                    )
                    v3.VBtn(
                        "Import",
                        variant="tonal",
                        density="compact",
                        color="teal",
                        click=ctrl.import_overlay_from_upload,
                    )

    # Optional startup restore. The snapshot may name a different file, atom
    # or field than the command line asked for; the snapshot wins, because it
    # is the more specific description of the state to reproduce. Without an
    # explicit snapshot, the per-atom/per-field memory restores the pair the
    # viewer launched on -- and the launch records that pair's entry.
    if params_path:
        try:
            load_params_from_file(params_path)
            state.params_last_loaded_path = os.path.abspath(params_path)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            state.params_load_error = str(exc)
            print(f"[sphere_viewer] Parameter load failed: {exc}")
    elif ENABLE_VIEWER_MEMORY:
        restore_memory_entry()
        capture_memory_entry()
        flush_viewer_memory()
    else:
        update_field()

    print(
        f"\n[gba_topology2] Starting Sphere Viewer for {session.atom_info['atom_name']} "
        f"from {session.plt_path}"
    )
    server.start(port=port, open_browser=open_browser)


def main() -> None:
    """CLI entrypoint for sphere_viewer.

    The target atom is resolved against the file's inventory before the viewer
    starts, so an unanalysed atom fails in seconds with the list of analysed
    atoms rather than after a multi-gigabyte parse.

    Raises:
        SystemExit: If ``--list-atoms`` is given (after printing), or if the
            requested atom has no data in the file.
    """
    parser = argparse.ArgumentParser(
        prog="sphere_viewer.py",
        description="gba_topology2 Step 2: Isolated Atom Sphere & Micro-Cluster Interactive Viewer",
    )
    parser.add_argument(
        "plt_file",
        nargs="?",
        default="Pd_20K.plt",
        help="Input Tecplot .plt file (default: Pd_20K.plt)",
    )
    parser.add_argument(
        "-a",
        "--atom",
        type=int,
        default=None,
        help=(
            "Target atom number to isolate. Default: the lowest atom the file "
            "carries data for, which is atom 1 on a fully analysed dataset."
        ),
    )
    parser.add_argument(
        "--list-atoms",
        action="store_true",
        help="List the atoms the file carries data for and exit",
    )
    parser.add_argument(
        "-p", "--port", type=int, default=None, help="Trame web server port"
    )
    parser.add_argument(
        "--params",
        default=None,
        help=(
            "Path to a parameter snapshot (.json) to restore on startup. "
            "The snapshot may name its own .plt, atom and field, which then "
            "take precedence over the positional arguments."
        ),
    )
    parser.add_argument(
        "--server", action="store_true", help="Run without auto-opening browser"
    )
    args, unknown = parser.parse_known_args()

    if args.list_atoms:
        try:
            atoms = discover_analyzed_atoms(args.plt_file)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(format_atom_table(atoms, os.path.basename(args.plt_file)))
        raise SystemExit(0)

    try:
        atom_num = resolve_atom_number(args.plt_file, args.atom)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    sys.argv = [sys.argv[0], args.plt_file] + unknown
    run_sphere_viewer(
        args.plt_file,
        atom_num=atom_num,
        port=args.port,
        open_browser=not args.server,
        params_path=args.params,
    )


if __name__ == "__main__":
    main()
