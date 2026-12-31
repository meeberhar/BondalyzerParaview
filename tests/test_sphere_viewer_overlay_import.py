"""Tests for the viewer's boundary-overlay import.

Two halves, for two reasons:

* :func:`gba_topology2.src.sphere_viewer.overlay_library_rows` is a pure
  function, so it is tested directly -- the label the dropdown shows is the
  name the operator typed at export time, and getting the prefix/suffix strip
  wrong produces a library of unreadable filenames.
* the actions themselves live in a closure that needs a render window, so
  their wiring is checked structurally against the module source: the state
  keys the drawer binds to must exist, the import must be reachable from both
  routes (library path and browser upload), and a failed read must not blank
  the overlay already on screen.
"""

from __future__ import annotations

import ast
import json
import pathlib
from typing import Any

import pytest

from gba_topology2.src.basin_overlay import (
    BoundaryOverlay,
    OverlayCP,
    OverlayRing,
    overlay_from_dict,
    overlay_summary,
    overlay_to_dict,
    read_overlay,
    write_overlay,
)
from gba_topology2.src.sphere_viewer import overlay_library_rows

_VIEWER_SOURCE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "gba_topology2"
    / "src"
    / "sphere_viewer.py"
)


def _viewer_action(name: str) -> ast.FunctionDef:
    """The ``def name`` anywhere in the viewer module."""
    tree = ast.parse(_VIEWER_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined in the viewer")


def _overlay(name: str = "rho_basins") -> BoundaryOverlay:
    """A one-ring, three-CP overlay: the smallest thing that round-trips."""
    ring = OverlayRing(
        enclosed_id="E-MAX_MC1",
        enclosed_polarity="maximum",
        node_ids=("E-MAX_MC1", "E-SAD_MS1"),
        edge_ids=("SAD_1[0]", "SAD_1[1]"),
        unit_points=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    )
    cps = (
        OverlayCP("E-MAX_MC1", "maximum", (1.0, 0.0, 0.0), value=2.0),
        OverlayCP("E-MIN_MN1", "minimum", (-1.0, 0.0, 0.0), value=0.1),
        OverlayCP("E-SAD_MS1", "saddle", (0.0, 0.0, 1.0), net_index=-1),
    )
    return BoundaryOverlay(
        name=name,
        rings=(ring,),
        cps=cps,
        source_center=(0.0, 0.0, 3.0),
        source_radius=12.5,
        source_plt_path="/data/Pd.plt",
        source_atom_number=1,
        source_atom_symbol="Pd",
        source_field="Electron Density",
    )


class TestOverlayLibraryRows:
    """The dropdown's content, built from a directory listing."""

    def test_the_companion_prefix_is_stripped_to_the_operator_name(self) -> None:
        rows = overlay_library_rows(
            "/data/Pd_06_10k.plt",
            ["/data/Pd_06_10k_rho_basins.overlay.json"],
        )

        assert rows == [
            {
                "title": "rho_basins",
                "value": "/data/Pd_06_10k_rho_basins.overlay.json",
            }
        ]

    def test_the_path_is_what_the_import_reads(self) -> None:
        """The label is for the human; the value must be the full path.

        A row keyed by the bare name would import the wrong file the moment
        two datasets in one directory have an overlay of the same name.
        """
        rows = overlay_library_rows(
            "/data/Pd.plt",
            ["/data/Pd_a.overlay.json", "/data/Pd_b.overlay.json"],
        )

        assert [r["value"] for r in rows] == [
            "/data/Pd_a.overlay.json",
            "/data/Pd_b.overlay.json",
        ]

    def test_the_order_of_the_library_is_preserved(self) -> None:
        """``list_overlays`` sorts by name then mtime; newest must stay last."""
        rows = overlay_library_rows(
            "/data/Pd.plt",
            ["/data/Pd_old.overlay.json", "/data/Pd_new.overlay.json"],
        )

        assert [r["title"] for r in rows] == ["old", "new"]

    def test_a_foreign_overlay_is_labelled_with_its_origin(self) -> None:
        """The cross-system case, and the mix-up this label rule prevents.

        ``Pd_rho.overlay.json`` beside ``Pd_stretched.plt`` holds the
        UNDISTORTED basins. Labelled ``rho`` it is indistinguishable from
        ``Pd_stretched_rho.overlay.json`` in the same dropdown, and choosing the
        wrong one draws the comparison's control as its result.
        """
        rows = overlay_library_rows(
            "/data/Pd_stretched.plt",
            [
                "/data/Pd_stretched_rho.overlay.json",
                "/data/Pd_rho.overlay.json",
            ],
        )

        assert [r["title"] for r in rows] == ["rho", "Pd_rho"]

    def test_a_foreign_name_with_underscores_is_not_split(self) -> None:
        """No rule can tell where the stem ends, so none is invented.

        ``slugify_overlay_name`` keeps underscores, so
        ``Pd_rho_max_basins`` is stem ``Pd`` + name ``rho_max_basins`` and
        ``Pd_rho_max`` + ``basins`` is the same string. Splitting on the last
        underscore labels one of the two wrongly; the full stem+name is always
        right, and the file's own ``source.plt_path`` -- which a directory scan
        must not open -- is the only authority.
        """
        rows = overlay_library_rows(
            "/data/Pd_06_10k_stretched.plt",
            [
                "/data/Pd_06_10k_rotated_system_rho_max_basins.overlay.json",
                "/data/stray.overlay.json",
            ],
        )

        assert [r["title"] for r in rows] == [
            "Pd_06_10k_rotated_system_rho_max_basins",
            "stray",
        ]

    def test_an_empty_library_is_an_empty_list(self) -> None:
        """A viewer with no overlays must open normally, not error."""
        assert overlay_library_rows("/data/Pd.plt", []) == []


class TestOverlayStateKeys:
    """The drawer binds to these; an unset key is a half-drawn card."""

    KEYS = (
        "overlay_library",
        "overlay_import_path",
        "active_overlay",
        "overlay_last_imported_path",
        "overlay_import_summary",
        "overlay_import_error",
        "overlay_dialog_open",
        "overlay_dialog_file",
    )

    def test_every_bound_key_is_initialised(self) -> None:
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        for key in self.KEYS:
            assert f"state.{key} =" in source, f"{key} is never initialised"

    def test_the_import_keys_are_not_pipeline_controls(self) -> None:
        """An import is a layer, not a recompute trigger.

        Watching these would rebuild the Morse pipeline when the operator
        picks a file, and putting them in ``DEFAULT_UI_STATE`` would write the
        overlay's geometry into the params snapshot -- which is the artifact
        the overlay feature exists to replace.
        """
        from gba_topology2.src.params_schema import DEFAULT_UI_STATE

        source = _VIEWER_SOURCE.read_text(encoding="utf-8")
        watched = source.split("def on_param_change")[0]
        trigger_line = [
            line for line in watched.splitlines() if "state.change(" in line
        ]
        joined = "".join(trigger_line)

        for key in self.KEYS:
            assert key not in DEFAULT_UI_STATE, f"{key} is a pipeline control"
            assert f'"{key}"' not in joined, f"{key} is a recompute trigger"


class TestImportAction:
    """Both routes, and the failure contract."""

    def test_the_library_route_reads_the_file_from_disk(self) -> None:
        action = _viewer_action("import_boundary_overlay")
        names = {
            call.func.id
            for call in ast.walk(action)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        }

        assert "read_overlay" in names, "the by-name route is missing"
        assert "overlay_from_dict" in names, "the upload route is missing"

    def test_the_upload_route_reuses_the_parameter_upload_helper(self) -> None:
        """One upload implementation, so the chunked-content quirk is handled once."""
        action = _viewer_action("import_boundary_overlay")
        names = {
            call.func.id
            for call in ast.walk(action)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        }

        assert "_uploaded_file_content" in names

    def test_the_parsed_overlay_is_kept_outside_trame_state(self) -> None:
        """The renderer needs the dataclasses; the drawer needs JSON-safe dicts.

        ``state.active_overlay`` is the flattened twin. If the object itself
        were the only copy, the renderer would have to re-parse the document on
        every field change, and a re-parse is a second validation path -- the
        drift this feature cannot afford.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        assert "runtime_overlay: BoundaryOverlay | None = None" in source
        action = _viewer_action("import_boundary_overlay")
        assigned = {
            target.attr
            for stmt in ast.walk(action)
            if isinstance(stmt, ast.Assign)
            for target in stmt.targets
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
        }
        assert "active_overlay" in assigned
        assert "runtime_overlay" not in assigned, "runtime_overlay is not a state key"

    def test_a_failed_import_leaves_the_current_overlay_in_place(self) -> None:
        """A bad file must not blank the layer on screen.

        The except block writes only the error string. If it also cleared
        ``runtime_overlay``, one typo'd upload would destroy the comparison the
        operator was in the middle of making.
        """
        action = _viewer_action("import_boundary_overlay")
        for handler in ast.walk(action):
            if not isinstance(handler, ast.ExceptHandler):
                continue
            writes = {
                target.attr
                for stmt in ast.walk(handler)
                if isinstance(stmt, ast.Assign)
                for target in stmt.targets
                if isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
            }
            assert writes == {"overlay_import_error"}, writes
            assert "runtime_overlay" not in {
                node.id
                for node in ast.walk(handler)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            }

    def test_the_clear_action_drops_the_layer(self) -> None:
        action = _viewer_action("clear_boundary_overlay")
        text = ast.unparse(action)

        assert "runtime_overlay = None" in text
        assert "state.active_overlay = None" in text

    def test_the_library_is_rescanned_after_an_export(self) -> None:
        """The file the operator just wrote must appear without a reopen."""
        action = _viewer_action("export_boundary_overlay")
        names = {
            call.func.id
            for call in ast.walk(action)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        }

        assert "refresh_overlay_library" in names

    def test_the_library_scan_survives_an_unreadable_directory(self) -> None:
        """An overlay library is optional; a scan failure is not a crash."""
        action = _viewer_action("refresh_overlay_library")
        handlers = list(ast.walk(action))

        assert any(isinstance(h, ast.ExceptHandler) for h in handlers)

    def test_the_dialog_button_cannot_smuggle_a_path(self) -> None:
        """The upload route is the zero-argument form, deliberately.

        ``import_boundary_overlay(path)`` trusts ``path`` completely -- it is
        the library route, whose values come from a server-side listing. A
        browser widget bound to it directly would let a crafted payload read
        any JSON file the server can reach, so the dialog gets the wrapper.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")
        dialog = source.split('html.Span("Import Boundary Overlay")')[1]

        assert "ctrl.import_overlay_from_upload" in dialog
        assert "ctrl.import_boundary_overlay" not in dialog
        assert "import_overlay_from_upload" in _VIEWER_SOURCE.read_text(
            encoding="utf-8"
        )


class TestOverlayDocumentRoundTrip:
    """The document the import parses, exercised without a viewer."""

    def test_a_written_overlay_reads_back_as_the_same_summary(self) -> None:
        overlay = _overlay()
        text = json.dumps(overlay_to_dict(overlay))
        parsed = json.loads(text)

        assert overlay_summary(overlay) == overlay_summary(overlay_from_dict(parsed))

    def test_the_document_is_json_safe(self) -> None:
        """``state.active_overlay`` is trame state; a tuple of tuples is not."""
        payload: dict[str, Any] = overlay_to_dict(_overlay())
        json.dumps(payload)

        assert all(
            isinstance(ring["unit_points"][0], list) for ring in payload["rings"]
        )

    def test_a_file_written_by_the_cli_imports(self, tmp_path: pathlib.Path) -> None:
        """The writer the export uses and the reader the import uses agree."""
        path = tmp_path / "Pd_rho.overlay.json"
        write_overlay(_overlay(), path)

        assert read_overlay(path).name == "rho_basins"

    def test_a_non_unit_radial_file_is_rejected(self) -> None:
        """The one silent failure mode: world coordinates read as directions.

        A ring of world points drawn as radials shrivels onto the sphere and
        looks like a plausible picture of the wrong geometry.
        """
        payload = overlay_to_dict(_overlay())
        payload["rings"][0]["unit_points"] = [[12.5, 0.0, 0.0], [0.0, 12.5, 0.0]]

        with pytest.raises(ValueError, match="UNIT radials"):
            overlay_from_dict(payload)


class TestOverlayDrawing:
    """The layer is DRAWN, and it survives the field change that is the point."""

    TOGGLES = ("show_overlay_max", "show_overlay_min", "show_overlay_cps")

    def test_the_overlay_switches_are_pure_overlay(self) -> None:
        """An imported boundary is not derived from the field on screen.

        Toggling it must not rebuild the pipeline: the rebuild re-emits the
        current field's arcs, which is the mechanism that erased the basin rings
        in v10. Here it would erase the layer the operator just loaded.
        """
        from gba_topology2.src.sphere_viewer import (
            BASIN_ONLY_TOGGLES,
            is_basin_only_change,
        )

        for key in self.TOGGLES:
            assert key in BASIN_ONLY_TOGGLES, f"{key} rebuilds the pipeline"
        assert is_basin_only_change(set(self.TOGGLES))

    def test_the_overlay_switches_are_watched(self) -> None:
        """The pair BASIN_ONLY_TOGGLES needs: a watched key.

        A toggle in the set and not in the decorator never reaches
        ``on_param_change``, so the switch draws nothing at all -- the
        coarse_ridge_curves lesson, which is why this is asserted from the
        decorator's own argument list.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")
        decorator = source.split("def on_param_change")[0]
        watched = decorator.split("@state.change")[-1]

        for key in self.TOGGLES:
            assert f'"{key}"' in watched, f"{key} is not a watched key"

    def test_the_overlay_is_refreshed_by_the_funnel(self) -> None:
        """Every overlay entry point funnels through ``_refresh_basin_overlays``.

        A rebuild that does not re-emit the overlay leaves the previous field's
        layer off screen -- "the basins appeared, then vanished when I switched
        field", the failure this pattern exists to prevent.
        """
        action = _viewer_action("_refresh_basin_overlays")
        names = {
            call.func.id
            for call in ast.walk(action)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        }

        assert "_emit_boundary_overlay" in names, sorted(names)

    def test_the_emitter_places_the_geometry_on_the_target_sphere(self) -> None:
        """The frame contract, in one assertion.

        ``place_points`` takes the TARGET centre and radius, never the source's;
        a call that passed ``overlay.source_center`` would draw the source
        sphere's radius on the target, which is the silent half of the bug the
        unit-radial format exists to prevent.
        """
        action = _viewer_action("_emit_boundary_overlay")
        text = ast.unparse(action)

        assert "place_points(" in text
        assert "session.sphere_radius" in text
        assert "session.center" in text
        assert "source_center" not in text
        assert "source_radius" not in text

    def test_the_rings_are_closed_for_drawing(self) -> None:
        """The file stores a ring OPEN; a VTK polyline does not close itself.

        An unclosed ring shows a gap on one side of every basin, which reads as
        a boundary that does not close -- the exact thing the operator is
        checking for.
        """
        action = _viewer_action("_emit_boundary_overlay")
        text = ast.unparse(action)

        assert "*world, world[0]" in text

    def test_the_overlay_sits_inside_the_live_rings(self) -> None:
        """Two overlays at the same radius z-fight.

        The imported boundary is the one that should sit behind, so its lift is
        strictly smaller than the 1.020 the live arcs use.
        """
        from gba_topology2.src.sphere_viewer import OVERLAY_LIFT

        assert OVERLAY_LIFT < 1.020
        assert OVERLAY_LIFT > 1.0

    def test_the_cp_glyphs_follow_the_glyph_scale_slider(self) -> None:
        """A CP the operator has enlarged must not stay tiny.

        The glyph radius is a property of the sphere SOURCE, which is why
        ``_make_glyph_actor`` returns it -- a caller given only the polydata and
        the actor cannot resize the glyphs at all.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")
        action = _viewer_action("_emit_boundary_overlay")
        text = ast.unparse(action)

        assert "cp_glyph_scale" in text
        assert "overlay_cp_src.SetRadius(" in text
        assert "vtkSphereSource" in source

    def test_the_three_switches_are_snapshot_controls(self) -> None:
        """A snapshot records what was ON SCREEN, and a layer is on screen.

        The geometry stays out (it lives in the .overlay.json, with its own
        schema version); the switches belong in the params file so a snapshot
        reproduces the picture.
        """
        from gba_topology2.src.params_schema import (
            DEFAULT_UI_STATE,
            PARAM_BOOL_KEYS,
        )

        for key in self.TOGGLES:
            assert key in DEFAULT_UI_STATE, f"{key} is not in the snapshot"
            assert DEFAULT_UI_STATE[key] is False, f"{key} defaults to on"
            assert key in PARAM_BOOL_KEYS

    def test_importing_switches_on_what_the_file_actually_has(self) -> None:
        """Import and see nothing is the inverse of "toggle draws nothing".

        A minimum-only overlay must not arrive with the maximum switch on and
        the minimum switch off.
        """
        action = _viewer_action("import_boundary_overlay")
        text = ast.unparse(action)

        assert "state.show_overlay_max = bool(overlay.rings_of('maximum'))" in text
        assert "state.show_overlay_min = bool(overlay.rings_of('minimum'))" in text
        assert "state.show_overlay_cps = bool(overlay.cps)" in text
        assert "_emit_boundary_overlay()" in text

    def test_clearing_redraws_the_scene_empty(self) -> None:
        """Dropping the layer must drop the actors, not just the state."""
        action = _viewer_action("clear_boundary_overlay")
        names = {
            call.func.id
            for call in ast.walk(action)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        }

        assert "_emit_boundary_overlay" in names
        assert "request_view_update" in names

    def test_the_switches_are_bound_in_the_drawer(self) -> None:
        """A switch with no ``v_model`` is a switch that does not exist."""
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        for key in self.TOGGLES:
            assert f'v_model=("{key}",)' in source, f"{key} has no widget"

    def test_the_hues_are_not_the_live_boundarys(self) -> None:
        """The point of the feature is to see both at once.

        An imported ring drawn in the gold of the live maximum ring is
        unreadable, so the overlay's hues must be disjoint from every geometry
        colour the drawer already uses.
        """
        from gba_topology2.src import sphere_viewer as sv

        live = {
            sv.LOOP_MAX_RGB,
            sv.LOOP_MIN_RGB,
            sv.REFINE_MAX_RGB,
            sv.REFINE_MIN_RGB,
            sv.MAX_ARC_RGB,
            sv.VERTEX_MAX_RGB,
            sv.VERTEX_MIN_RGB,
            sv.VERTEX_AMBIG_RGB,
            sv.ASCENT_RGB,
            sv.DESCENT_RGB,
            sv.GRADIENT_ARC_RGB,
        }
        overlay = {sv.OVERLAY_MAX_RGB, sv.OVERLAY_MIN_RGB}

        assert overlay.isdisjoint(live), overlay & live


class TestOverlaySurvivesThePipeline:
    """The layer is not pipeline output, and the snapshot records it as a layer."""

    def test_the_loaded_overlay_path_is_a_snapshot_control(self) -> None:
        """A saved session restores its layer.

        The path is a CONTEXT string (data-dependent, like ``selected_field``),
        not a control: what travels is which file was loaded, never the ring
        coordinates, which stay in the overlay's own schema-versioned file.
        """
        from gba_topology2.src.params_schema import PARAM_CONTEXT_STRING_KEYS

        assert "overlay_last_imported_path" in PARAM_CONTEXT_STRING_KEYS

    def test_a_snapshot_without_the_key_still_loads(self) -> None:
        """An overlay is optional, so its absence means "no layer".

        Every snapshot written before this feature -- and every session that
        never loaded one -- has nothing to say here. Refusing to read those
        files would destroy the evidence they are, which is exactly what the
        legacy-version rule in this schema exists to prevent.
        """
        from gba_topology2.src.params_schema import (
            PARAM_OPTIONAL_STRING_KEYS,
            PARAMS_SCHEMA_VERSION,
            save_params_to_dict,
        )

        assert "overlay_last_imported_path" in PARAM_OPTIONAL_STRING_KEYS

        class _State:
            """A state object with every control EXCEPT the overlay path."""

            def __init__(self, values: dict[str, Any]) -> None:
                self.__dict__.update(values)
                self.selected_field = "Electron Density (condensed)"

        state = _State(_default_ui_state())
        payload = save_params_to_dict(
            state,
            plt_path="Pd.plt",
            atom_info={
                "atom_name": "Pd1",
                "atom_symbol": "Pd",
                "field_items": [],
            },
            atom_num=1,
        )

        assert payload["schema_version"] == PARAMS_SCHEMA_VERSION
        assert (
            payload["settings"]["params"]["strings"]["overlay_last_imported_path"] == ""
        )

    def test_the_restore_plan_carries_the_overlay_path(self) -> None:
        """The plan resolves it; the viewer loads it.

        Pushing the path through ``controls`` would set the confirmation chip
        without loading anything, so a snapshot would claim a layer it never
        drew -- the worst kind of record.
        """
        from gba_topology2.src.params_loader import resolve_restore_plan

        plan = resolve_restore_plan(
            {
                "selected_field": None,
                "overlay_last_imported_path": "/data/Pd_rho.overlay.json",
                "show_overlay_max": True,
            }
        )

        assert plan.overlay_path == "/data/Pd_rho.overlay.json"
        assert "overlay_last_imported_path" not in plan.controls
        assert plan.controls["show_overlay_max"] is True

    def test_a_snapshot_with_no_overlay_resolves_to_none(self) -> None:
        from gba_topology2.src.params_loader import resolve_restore_plan

        plan = resolve_restore_plan({"overlay_last_imported_path": ""})

        assert plan.overlay_path is None

    def test_the_restore_loads_the_layer_after_the_rebuild(self) -> None:
        """Order matters: the rebuild re-emits the field's arcs.

        A layer drawn BEFORE ``update_field`` is drawn under a scene about to be
        replaced, and the operator sees the basins appear and vanish. A snapshot
        naming no overlay must also CLEAR the current layer -- leaving the
        previous session's basins on screen is a picture of nothing.
        """
        action = _viewer_action("apply_restore_plan")
        text = ast.unparse(action)

        assert "update_field()" in text
        assert text.index("update_field()") < text.index("plan.overlay_path")
        assert "import_boundary_overlay(" in text
        assert "clear_boundary_overlay()" in text

    def test_a_restored_layer_keeps_the_snapshot_switch_values(self) -> None:
        """The snapshot's switches are the record; the file's content is not.

        A session saved with only the minimum rings showing must come back with
        only the minimum rings showing, even though the file also contains
        maximum rings.
        """
        action = _viewer_action("import_boundary_overlay")
        text = ast.unparse(action)

        assert "switches_from_file" in text
        restore = _viewer_action("apply_restore_plan")
        assert "switches_from_file=False" in ast.unparse(restore)

    def test_the_card_names_the_field_that_drew_the_line(self) -> None:
        """Provenance is the point of the card.

        The overlay is drawn on a DIFFERENT field from the one that produced it;
        a boundary on screen with no stated origin is a boundary the operator
        cannot interpret.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        assert "active_overlay.source.field" in source
        assert "active_overlay.source.plt_path" in source
        assert "active_overlay.source.atom_number" in source

    def test_the_card_warns_when_the_overlay_came_from_another_dataset(self) -> None:
        """The cross-system case is the one place the format makes an assumption.

        The file stores unit radials with no frame attached, so the viewer places
        them in the orientation of the sphere on screen. That is exactly right for
        a crystal stretched along its cell axes and exactly wrong for a rotated
        cell -- and nothing fails loudly, the picture just is not the boundary.
        The card has to say so, and the comparison must be against the ABSOLUTE
        path: an overlay records its source absolutely, so comparing with
        ``state.plt_file`` (a bare filename) would flag every overlay as foreign.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        assert "state.plt_file_full = os.path.abspath(session.plt_path)" in source
        assert "active_overlay.source.plt_path !== plt_file_full" in source
        assert "orientation" in source

    def test_the_card_does_not_dereference_the_stats_section(self) -> None:
        """A nested read on optional data blanks the whole card body.

        The counts are printed by the summary block, which is a plain string.
        ``stats.levels.level_0`` on a hand-edited file with no stats section
        takes the card down with it -- the failure this drawer has paid for once.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        assert "active_overlay.stats." not in source

    def test_the_overlay_is_not_a_pipeline_cache(self) -> None:
        """The layer lives OUTSIDE the caches the rebuild resets.

        ``update_basin_discovery`` clears the vertex/refinement caches; if the
        overlay were stored with them, switching field would drop it, which is
        the behaviour the whole feature replaces.
        """
        topology = _viewer_action("update_basin_discovery")
        text = ast.unparse(topology)

        assert "runtime_overlay" not in text
        for cleared in ("runtime_vertex_targets", "runtime_connection_refined"):
            assert cleared in text, f"{cleared} is no longer cleared by a rebuild"


def _default_ui_state() -> dict[str, Any]:
    """The schema's own defaults, imported lazily to keep the module import light."""
    from gba_topology2.src.params_schema import DEFAULT_UI_STATE

    return dict(DEFAULT_UI_STATE)
