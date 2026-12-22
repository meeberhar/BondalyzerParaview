"""Unit tests for the locator workflow's mode state machine.

The workflow is the top of the drawer: "Find rho basins" (everything the sphere
viewer does today) and "View wedge" (the wedge viewer, which consumes the
boundaries just located). Three behaviours are load-bearing and all three are
pure, so they are tested here with no render window, no browser and no trame:

1. **Collapse.** Basin panels are on screen in basin mode and off screen in
   wedge mode, expressed as ``v_if`` strings -- the mechanism the drawer uses.
2. **The scene survives the switch.** Nothing in this module touches geometry,
   so the tests assert the module exposes no scene mutation: switching mode is
   a panel event only.
3. **The pick gate.** A click selects a basin only in wedge mode, only while
   armed, and only on an extremum. A click on a saddle, a click while unarmed,
   and a click in basin mode must all change nothing.

The CP rows are the viewer's own flattened UI dicts, in both id spaces: a raw
CP (``type == "maximum"``, ``id_label == "MAX_42"``) and an effective CP
(``type == "E-MAX"``, ``id_label == "E-MAX_MC5"``).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from gba_topology2.src.locator_workflow import (
    DEFAULT_MODE,
    ISOLATE_BUTTON_LABEL,
    MODE_ASSIGN_TOPOLOGY,
    MODE_FIND_BASINS,
    MODE_ICONS,
    MODE_LABELS,
    MODE_VIEW_WEDGE,
    PICK_ARMED_MESSAGE,
    PICK_IDLE_MESSAGE,
    PICK_REJECTED_MESSAGE,
    PICK_SELECTED_MESSAGE,
    PICK_SHOWN_ALL_MESSAGE,
    SHOW_ALL_BUTTON_LABEL,
    WORKFLOW_MODES,
    WedgeSelection,
    all_boundary_switch_keys,
    basin_display_for_selection,
    basin_panel_v_if,
    cp_label,
    is_basin_mode,
    is_topology_mode,
    is_valid_mode,
    is_wedge_mode,
    mode_label,
    normalize_mode,
    polarity_of,
    select_wedge_for_viewing,
    topology_panel_v_if,
    wedge_display_for_selection,
    wedge_panel_v_if,
    wedge_pin_for_selection,
    wedge_status_message,
)


def _raw_cp(vertex_id: int, cp_type: str) -> dict[str, Any]:
    prefix = {"maximum": "MAX", "minimum": "MIN", "saddle": "SAD"}[cp_type]
    return {
        "vertex_id": vertex_id,
        "type": cp_type,
        "id_label": f"{prefix}_{vertex_id}",
        "is_effective": False,
    }


def _eff_cp(id_label: str, cp_type: str) -> dict[str, Any]:
    kind = {"maximum": "E-MAX", "minimum": "E-MIN", "saddle": "E-SAD"}[cp_type]
    return {
        "vertex_id": -1,
        "type": kind,
        "id_label": id_label,
        "is_effective": True,
    }


def _basin_row(center_id: str, polarity: str) -> dict[str, Any]:
    """A basin-centre row: it names its polarity outright, and has no ``type``.

    Clicking a basin-centre marker resolves here rather than to a CP row, so the
    wedge picker must gate this shape too.
    """
    return {
        "id": center_id,
        "polarity": polarity,
        "is_effective": True,
        "vertex_id": -1,
    }


# --- mode identity -----------------------------------------------------------


def test_the_three_modes_are_the_operators_three_words() -> None:
    """The tab labels are the operator's own phrasing, in tab order."""
    assert WORKFLOW_MODES == (
        MODE_ASSIGN_TOPOLOGY,
        MODE_FIND_BASINS,
        MODE_VIEW_WEDGE,
    )
    assert MODE_LABELS[MODE_ASSIGN_TOPOLOGY] == "Assign Topology"
    assert MODE_LABELS[MODE_FIND_BASINS] == "Discover Basins"
    assert MODE_LABELS[MODE_VIEW_WEDGE] == "View Wedges"
    assert set(MODE_ICONS) == set(WORKFLOW_MODES)


def test_the_drawer_opens_in_the_topology_stage() -> None:
    """A basin needs a topology first, so topology assignment is the entry mode."""
    assert DEFAULT_MODE == MODE_ASSIGN_TOPOLOGY
    assert is_topology_mode(DEFAULT_MODE)
    assert not is_basin_mode(DEFAULT_MODE)
    assert not is_wedge_mode(DEFAULT_MODE)


@pytest.mark.parametrize(
    "raw",
    [None, "", "sca", "gba", 0, "find_basins ", "FIND_BASINS"],
)
def test_an_unknown_mode_degrades_to_the_entry_mode(raw: Any) -> None:
    """Trame can hand back None or a stale string; neither may blank the drawer.

    A mode that matches no panel's ``v_if`` shows an empty drawer, which looks
    like a crash to the operator.
    """
    assert normalize_mode(raw) == DEFAULT_MODE
    assert is_topology_mode(raw)
    assert not is_basin_mode(raw)
    assert not is_wedge_mode(raw)
    assert mode_label(raw) == MODE_LABELS[DEFAULT_MODE]


def test_the_three_modes_are_exclusive_and_exhaustive() -> None:
    """Every mode is exactly one of the three, so exactly one panel set shows."""
    for mode in WORKFLOW_MODES:
        assert is_valid_mode(mode)
        flags = (is_topology_mode(mode), is_basin_mode(mode), is_wedge_mode(mode))
        assert sum(flags) == 1


# --- the collapse ------------------------------------------------------------


def test_topology_panels_are_bound_to_the_topology_mode() -> None:
    """The collapse is a ``v_if`` on the mode variable, per panel."""
    assert topology_panel_v_if() == "locator_mode === 'assign_topology'"
    assert topology_panel_v_if("my_mode") == "my_mode === 'assign_topology'"


def test_basin_panels_are_bound_to_the_basin_mode() -> None:
    """The collapse is a ``v_if`` on the mode variable, per panel."""
    assert basin_panel_v_if() == "locator_mode === 'find_basins'"
    assert basin_panel_v_if("my_mode") == "my_mode === 'find_basins'"


def test_wedge_panels_are_bound_to_the_wedge_mode() -> None:
    """The wedge panel shows only in wedge mode."""
    assert wedge_panel_v_if() == "locator_mode === 'view_wedge'"
    assert wedge_panel_v_if("my_mode") == "my_mode === 'view_wedge'"


def test_the_two_v_if_expressions_are_never_both_true() -> None:
    """The expressions are evaluated by Vue in the browser, so the strings
    themselves must be disjoint: one mode variable, two distinct literals."""
    topology = topology_panel_v_if()
    basin = basin_panel_v_if()
    wedge = wedge_panel_v_if()
    assert len({topology, basin, wedge}) == 3
    assert MODE_ASSIGN_TOPOLOGY in topology and MODE_ASSIGN_TOPOLOGY not in basin
    assert MODE_FIND_BASINS in basin and MODE_FIND_BASINS not in wedge
    assert MODE_VIEW_WEDGE in wedge and MODE_VIEW_WEDGE not in basin


def test_switching_mode_mutates_no_geometry() -> None:
    """The mode switch is a panel event, never a scene event.

    The operator's instruction is that clicking "View wedge" leaves the image
    they finished with on screen. This module is the whole mode switch, so it
    must not be able to touch a scene: no numpy, no VTK, no trame import.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.locator_workflow as lw

    source_path = inspect.getsourcefile(lw)
    assert source_path is not None
    tree = ast.parse(pathlib.Path(source_path).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported == {"__future__", "collections", "dataclasses", "typing"}, imported


# --- polarity of a picked CP -------------------------------------------------


@pytest.mark.parametrize(
    "cp,expected",
    [
        (_raw_cp(42, "maximum"), "maximum"),
        (_raw_cp(7, "minimum"), "minimum"),
        (_raw_cp(9, "saddle"), None),
        (_eff_cp("E-MAX_MC5", "maximum"), "maximum"),
        (_eff_cp("E-MIN_MC2", "minimum"), "minimum"),
        (_eff_cp("E-SAD_MC1", "saddle"), None),
        (_basin_row("MAX_42", "maximum"), "maximum"),
        (_basin_row("MIN_7", "minimum"), "minimum"),
        ({"polarity": "maximum"}, "maximum"),
        ({"polarity": "saddle", "type": "E-SAD"}, None),
        (None, None),
        ({}, None),
        ({"type": None}, None),
        ({"type": "unknown"}, None),
    ],
)
def test_only_an_extremum_has_a_polarity(
    cp: dict[str, Any] | None, expected: str | None
) -> None:
    """Basins belong to extrema; a saddle has no basin of its own.

    Covers all three row shapes a click can resolve to: raw CP, effective CP,
    and basin centre.
    """
    assert polarity_of(cp) == expected


def test_cp_label_prefers_the_id_label() -> None:
    """The row's own name is what the operator reads in the table."""
    assert cp_label(_eff_cp("E-MAX_MC5", "maximum")) == "E-MAX_MC5"
    assert cp_label(_raw_cp(42, "maximum")) == "MAX_42"
    assert cp_label(_basin_row("MAX_42", "maximum")) == "MAX_42"
    assert cp_label({"vertex_id": 3}) == "CP 3"
    assert cp_label(None) == "?"


# --- the pick gate -----------------------------------------------------------


def test_an_armed_click_on_a_maximum_selects_its_basin() -> None:
    """The one path that must work: wedge mode, armed, extremum."""
    sel = select_wedge_for_viewing(_eff_cp("E-MAX_MC5", "maximum"), armed=True)
    assert sel.cp_id == "E-MAX_MC5"
    assert sel.polarity == "maximum"
    assert sel.has_selection
    # Arming is consumed by a successful pick: one click, one basin.
    assert not sel.armed
    assert sel.rejected == ""


def test_an_armed_click_on_a_minimum_selects_its_basin() -> None:
    """Minimum basins are wedge candidates too."""
    sel = select_wedge_for_viewing(_raw_cp(7, "minimum"), armed=True)
    assert sel.polarity == "minimum"
    assert sel.cp_id == "MIN_7"


def test_an_armed_click_on_a_basin_centre_selects_its_basin() -> None:
    """The basin-centre click path must arm exactly like the glyph path.

    Clicking a maximum in the 3D view resolves to a CP row when it hits the
    glyph and to a basin-centre row when it hits the centre marker. The operator
    sees one click, so both must select the same wedge.
    """
    sel = select_wedge_for_viewing(_basin_row("E-MAX_MC5", "maximum"), armed=True)
    assert sel.cp_id == "E-MAX_MC5"
    assert sel.polarity == "maximum"
    assert sel.has_selection


def test_a_click_in_basin_mode_selects_nothing() -> None:
    """The click handler runs for every click in the scene.

    In basin mode a click selects a CP for the basin tables; it must not also
    hijack the wedge selection, and above all it must not redraw the boundary.
    """
    sel = select_wedge_for_viewing(
        _eff_cp("E-MAX_MC5", "maximum"), mode=MODE_FIND_BASINS, armed=True
    )
    assert not sel.has_selection
    assert sel.cp_id is None


def test_an_unarmed_click_in_wedge_mode_selects_nothing() -> None:
    """Clicking a glyph in wedge mode is camera work, not selection.

    Without this gate, orbiting the scene would replace the highlighted basin
    the operator is looking at.
    """
    sel = select_wedge_for_viewing(_eff_cp("E-MAX_MC5", "maximum"), armed=False)
    assert not sel.has_selection
    assert sel.rejected == ""


def test_a_click_on_a_saddle_is_reported_not_selected() -> None:
    """A saddle has no basin, so the panel must say why nothing happened."""
    sel = select_wedge_for_viewing(_eff_cp("E-SAD_MC1", "saddle"), armed=True)
    assert not sel.has_selection
    assert sel.armed is False
    assert sel.rejected == "E-SAD_MC1"


def test_a_click_on_empty_space_is_reported() -> None:
    """A click that hits no CP is a miss, and the picker disarms."""
    sel = select_wedge_for_viewing(None, armed=True)
    assert not sel.has_selection
    assert sel.armed is False
    assert sel.rejected == "Nothing"


def test_a_stale_mode_string_cannot_select_a_basin() -> None:
    """A mode the drawer does not know is basin mode, so the gate stays shut."""
    sel = select_wedge_for_viewing(
        _eff_cp("E-MAX_MC5", "maximum"), mode="gba", armed=True
    )
    assert not sel.has_selection


# --- the highlight switches --------------------------------------------------


def test_selecting_a_maximum_draws_only_its_own_boundary() -> None:
    """The highlight is the viewer's existing single-basin rule.

    ``show_basin_for_selected_maximum`` draws the boundary of the ONE centre
    named by the selection; the show-all switches draw every basin. So the
    selected ring is highlighted by being the only ring drawn.
    """
    switches = basin_display_for_selection("maximum")
    assert switches["show_basin_for_selected_maximum"] is True
    assert switches["show_basin_for_selected_minimum"] is False
    assert switches["show_all_maximum_basins"] is False
    assert switches["show_all_minimum_basins"] is False


def test_selecting_a_minimum_draws_only_its_own_boundary() -> None:
    """The minimum side mirrors the maximum side."""
    switches = basin_display_for_selection("minimum")
    assert switches["show_basin_for_selected_minimum"] is True
    assert switches["show_basin_for_selected_maximum"] is False
    assert switches["show_all_minimum_basins"] is False
    assert switches["show_all_maximum_basins"] is False


def test_no_selection_draws_no_boundary() -> None:
    """With nothing selected every switch is off, so the scene is left alone."""
    assert not any(basin_display_for_selection(None).values())
    assert not any(basin_display_for_selection("nonsense").values())


def test_the_wedge_pick_is_applied_before_the_boundary_emits() -> None:
    """The switch writes must precede every emit that reads them.

    Selecting a basin works by flipping the show-all / show-for-selected
    switches. The emits that draw boundaries -- ``compute_and_show_max_basin``,
    ``_apply_basin_groups``, ``_emit_connection_loops``,
    ``_emit_refined_connections`` -- read those switches. Calling
    ``_apply_wedge_pick`` AFTER them draws the scene from the OLD switches, so
    the click reports a selection in the panel and changes nothing on screen.
    That is the "selecting a maximum did not change the boundaries" symptom, and
    it is invisible to any test that checks the switches' final values, because
    they do end up correct.

    Pinned on source: both functions live in the ``run_sphere_viewer`` closure.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    tree = ast.parse(pathlib.Path(str(inspect.getfile(sv))).read_text())
    emits = (
        "compute_and_show_max_basin",
        "compute_and_show_basin",
        "_apply_basin_groups",
        "_emit_connection_loops",
        "_emit_refined_connections",
    )

    class _CallOrder(ast.NodeVisitor):
        """Call names in source order (``ast.walk`` is breadth-first)."""

        def __init__(self) -> None:
            self.names: list[str] = []

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name):
                self.names.append(node.func.id)
            self.generic_visit(node)

    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name not in ("select_cp", "select_basin_center"):
            continue
        visitor = _CallOrder()
        visitor.visit(node)
        calls = visitor.names
        assert "_apply_wedge_pick" in calls, f"{node.name} never picks a wedge"
        pick_at = calls.index("_apply_wedge_pick")
        for emit in emits:
            if emit in calls:
                assert pick_at < calls.index(emit), (
                    f"{node.name} calls _apply_wedge_pick AFTER {emit}(), so the "
                    "boundary switches are set after the scene was drawn from them"
                )
        checked += 1
    assert checked == 2, "the wedge pick hooks left select_cp / select_basin_center"


def test_the_mode_handler_never_rebuilds_the_pipeline() -> None:
    """Switching to "View wedge" must not recompute the analysis.

    The operator's requirement is that the wedge tab shows the image they
    finished with in the basin locator. A mode handler that called
    ``update_field()`` would rebuild the topology and re-project every ring, so
    the scene the operator was looking at would be regenerated under them.
    Pinned on source because the handler lives in the ``run_sphere_viewer``
    closure, which pytest cannot invoke without a render window.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    source = pathlib.Path(str(inspect.getfile(sv))).read_text()
    tree = ast.parse(source)
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "on_locator_mode_change"
    )
    called = {
        call.func.id
        for call in ast.walk(handler)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    }
    for forbidden in ("update_field", "update_topology", "compute_and_show_max_basin"):
        assert forbidden not in called, f"mode switch calls {forbidden}()"


def test_the_wedge_panel_is_bound_to_the_wedge_mode_in_the_viewer() -> None:
    """The viewer wires the panel to the mode key the module names.

    A card whose ``v_if`` is spelled by hand can drift from the module's
    constant, and the failure is silent: the panel simply never appears.
    """
    import inspect

    import gba_topology2.src.sphere_viewer as sv

    source = inspect.getsource(sv)
    # The wedge card calls the helper, so it cannot drift; the basin cards carry
    # the expression as a literal, which is what this check protects.
    assert "v_if=wedge_panel_v_if()" in source
    assert f'v_if="{basin_panel_v_if()}"' in source
    assert 'v_model=("locator_mode"' in source


def test_the_panel_buttons_use_the_operators_words() -> None:
    """The labels are the operator's: "Isolate wedge to be viewed", "Show all"."""
    assert ISOLATE_BUTTON_LABEL == "Isolate wedge to be viewed"
    assert SHOW_ALL_BUTTON_LABEL == "Show all"


def test_the_viewer_wires_both_wedge_buttons() -> None:
    """Both labels and both handlers must be bound in the viewer source.

    A button whose click target does not exist on the controller is a silent
    no-op in the browser, which is the failure this pins.
    """
    import inspect

    import gba_topology2.src.sphere_viewer as sv

    source = inspect.getsource(sv)
    assert "ISOLATE_BUTTON_LABEL," in source
    assert "SHOW_ALL_BUTTON_LABEL," in source
    assert 'ctrl.add("arm_wedge_selection")' in source
    assert 'ctrl.add("show_all_wedge_boundaries")' in source
    assert "click=ctrl.show_all_wedge_boundaries" in source


def test_show_all_restores_the_snapshot_it_does_not_clear_it() -> None:
    """The handoff image is fixed for the wedge session.

    "Show all" restores the snapshot and KEEPS it, so a second isolate followed
    by a second "Show all" restores the same image. Only leaving wedge mode
    releases the snapshot; a "Show all" that cleared it would restore the
    isolated scene on the next restore, which is not the handed-over image.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    source = pathlib.Path(str(inspect.getfile(sv))).read_text()
    tree = ast.parse(source)
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "show_all_wedge_boundaries"
    )
    # The handler restores, and it must not assign None to the snapshot.
    assert any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_restore_wedge_handoff"
        for n in ast.walk(handler)
    )
    assert "wedge_handoff = None" not in ast.unparse(handler)


def test_mode_switch_snapshots_on_entry_and_restores_on_exit() -> None:
    """The handoff is one-way: enter captures, leaving restores.

    Wedge isolation writes the boundary switches; if leaving wedge mode did not
    restore the snapshot, the basin locator would come back showing the wedge's
    isolated scene -- the settings would have leaked backwards, which the
    operator explicitly ruled out.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    source = pathlib.Path(str(inspect.getfile(sv))).read_text()
    tree = ast.parse(source)
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "on_locator_mode_change"
    )
    body = ast.unparse(handler)
    assert "_snapshot_wedge_handoff()" in body
    assert "_restore_wedge_handoff()" in body
    assert "is_wedge_mode(mode)" in body


def test_the_wedge_display_isolates_the_refined_boundary_only() -> None:
    """Isolation shows the selected basin's REFINED boundary and nothing else.

    The operator's rule for wedge mode: rings and Step 3 connection loops are
    basin-locator furniture and go dark -- their show-all AND selected switches
    are off. Only the Step 4 refined family draws, and only through its
    selected-side switch: the refinement switch IS the family's show-all gate
    (the emit draws EVERY refined path when it is on), so it must stay off for
    the isolation to draw one boundary instead of all of them.
    """
    switches = wedge_display_for_selection("maximum")
    # Basin rings: fully off, selected side included.
    assert switches["show_all_maximum_basins"] is False
    assert switches["show_all_minimum_basins"] is False
    assert switches["show_basin_for_selected_maximum"] is False
    assert switches["show_basin_for_selected_minimum"] is False
    # Step 3 connection loops: fully off, selected side included.
    assert switches["show_all_max_connection_loops"] is False
    assert switches["show_all_min_connection_loops"] is False
    assert switches["show_connection_loops_for_selected_maximum"] is False
    assert switches["show_connection_loops_for_selected_minimum"] is False
    # Step 4 refined boundary: the gate stays off, the selected side draws.
    assert switches["refine_max_boundary"] is False
    assert switches["refine_min_boundary"] is False
    assert switches["show_refined_for_selected_maximum"] is True
    assert switches["show_refined_for_selected_minimum"] is False


def test_the_wedge_display_isolates_a_minimum_the_same_way() -> None:
    """A minimum pick draws the minimum's refined boundary, symmetrically."""
    switches = wedge_display_for_selection("minimum")
    assert switches["show_refined_for_selected_minimum"] is True
    assert switches["show_refined_for_selected_maximum"] is False
    assert switches["refine_min_boundary"] is False
    assert not any(
        v for k, v in switches.items() if "refined" not in k and "refine_" not in k
    )


def test_the_wedge_display_clears_the_opposite_polarity() -> None:
    """Selecting a maximum must not leave every minimum boundary drawn."""
    switches = wedge_display_for_selection("maximum")
    for key, value in switches.items():
        if "minimum" in key or "_min_" in key:
            assert value is False, key


def test_the_wedge_display_draws_nothing_without_a_selection() -> None:
    """No basin selected => every switch off, so the scene is left alone."""
    assert not any(wedge_display_for_selection(None).values())


def test_the_wedge_display_leaves_level2_smoothing_alone() -> None:
    """Level 2 chooses curve quality, not which boundaries are drawn.

    Isolation never writes it: the operator's smoothing choice survives a pick
    untouched, and the handoff snapshot excludes it for the same reason.
    """
    switches = wedge_display_for_selection("maximum")
    assert "refine_max_boundary_l2" not in switches
    assert "refine_min_boundary_l2" not in switches


def test_the_handoff_snapshot_covers_every_boundary_switch() -> None:
    """The snapshot IS the handoff image, so it must cover all of it.

    A switch missing from the snapshot is a switch "Show all" cannot restore:
    an isolation would leak out of wedge mode through it. The snapshot set is
    exactly the keys the isolation writes, minus the level-2 switches it never
    touches.
    """
    keys = all_boundary_switch_keys()
    for polarity in ("maximum", "minimum", None):
        assert set(wedge_display_for_selection(polarity)) <= set(keys)
    assert "refine_max_boundary_l2" not in keys
    assert "refine_min_boundary_l2" not in keys
    assert len(keys) == len(set(keys))


def test_the_handoff_snapshot_keys_are_all_real_viewer_state() -> None:
    """A snapshot key that is not real state restores nothing, silently."""
    import inspect

    from gba_topology2.src import sphere_viewer as sv

    source = inspect.getsource(sv)
    for key in all_boundary_switch_keys():
        assert f"state.{key}" in source, key


def test_the_wedge_display_keys_are_all_real_viewer_state() -> None:
    """A key that is not a real state variable silently draws nothing.

    ``setattr`` on a typo'd name creates a state key nothing reads, so the
    switch appears to work and the boundary stays on screen.
    """
    import inspect

    from gba_topology2.src import sphere_viewer as sv

    source = inspect.getsource(sv)
    for polarity in ("maximum", "minimum", None):
        for key in wedge_display_for_selection(polarity):
            assert f"state.{key}" in source, key


def test_the_switch_keys_are_the_viewer_state_names() -> None:
    """The keys must be the viewer's own state variables.

    A key that is not a watched trame state name silently draws nothing, which
    is the failure mode the viewer's own comments warn about.
    """
    import inspect

    from gba_topology2.src import sphere_viewer as sv

    source = inspect.getsource(sv)
    for key in basin_display_for_selection("maximum"):
        assert f"state.{key}" in source, key


# --- the panel's message -----------------------------------------------------


def test_the_idle_message_tells_the_operator_to_arm_the_picker() -> None:
    """Before anything is armed the panel explains the two-step gesture."""
    assert wedge_status_message(WedgeSelection()) == PICK_IDLE_MESSAGE


def test_the_armed_message_names_what_to_click() -> None:
    """While armed the panel says to click an extremum."""
    msg = wedge_status_message(WedgeSelection(armed=True))
    assert msg == PICK_ARMED_MESSAGE
    assert "maximum" in msg.lower()


def test_the_selected_message_names_the_basin() -> None:
    """After a pick the panel names the basin that is highlighted."""
    msg = wedge_status_message(WedgeSelection(cp_id="E-MAX_MC5", polarity="maximum"))
    assert msg == PICK_SELECTED_MESSAGE.format(label="E-MAX_MC5", polarity="maximum")
    assert "E-MAX_MC5" in msg


def test_the_shown_all_message_names_the_handoff() -> None:
    """ "Show all" reports that the locator's full set is back on screen."""
    assert "boundary" in PICK_SHOWN_ALL_MESSAGE.lower()
    assert "locator" in PICK_SHOWN_ALL_MESSAGE.lower()


def test_the_rejected_message_names_what_was_clicked() -> None:
    """A rejected pick explains itself using the clicked row's id."""
    msg = wedge_status_message(WedgeSelection(rejected="E-SAD_MC1"))
    assert msg == PICK_REJECTED_MESSAGE.format(what="E-SAD_MC1")
    assert "E-SAD_MC1" in msg


def test_a_selection_is_json_safe_for_trame_state() -> None:
    """The panel reads these fields through mustache, so they must serialise."""
    sel = WedgeSelection(cp_id="E-MAX_MC5", polarity="maximum", armed=True)
    assert json.loads(json.dumps(sel.to_dict())) == {
        "cp_id": "E-MAX_MC5",
        "polarity": "maximum",
        "armed": True,
        "rejected": "",
    }


def test_a_selection_survives_a_state_round_trip() -> None:
    """Read-modify-write on trame state goes through from_dict, not **kwargs."""
    sel = WedgeSelection(cp_id="MIN_7", polarity="minimum", armed=True, rejected="X")
    assert WedgeSelection.from_dict(sel.to_dict()) == sel


def test_from_dict_ignores_keys_a_newer_build_added() -> None:
    """A stale browser tab can hand back a dict with extra keys.

    ``WedgeSelection(**raw)`` raises TypeError on an unknown key, and the raise
    happens inside a state-change handler, where nothing catches it -- the whole
    drawer goes blank. from_dict reads the fields it knows and ignores the rest.
    """
    raw = {
        "cp_id": "E-MAX_MC5",
        "polarity": "maximum",
        "armed": True,
        "rejected": "",
        "wedge_scale": 2.5,
    }
    sel = WedgeSelection.from_dict(raw)
    assert sel.cp_id == "E-MAX_MC5"
    assert sel.polarity == "maximum"
    assert sel.armed is True


@pytest.mark.parametrize("raw", [None, "", 7, [], {"cp_id": None}])
def test_from_dict_degrades_to_an_empty_selection(raw: Any) -> None:
    """A missing or malformed state value means "nothing selected"."""
    sel = WedgeSelection.from_dict(raw)
    assert not sel.has_selection
    assert not sel.armed
    assert wedge_status_message(sel) == PICK_IDLE_MESSAGE


def test_a_selection_without_a_polarity_is_not_a_selection() -> None:
    """An id with no polarity cannot draw a basin, so it is not "selected"."""
    assert not WedgeSelection(cp_id="E-MAX_MC5").has_selection
    assert not WedgeSelection(polarity="maximum").has_selection
    assert WedgeSelection(cp_id="E-MAX_MC5", polarity="maximum").has_selection


# --- the wedge pin -----------------------------------------------------------
#
# The operator's rule for wedge mode: an isolated boundary is PERMANENT. The
# highlighted critical point is the transient half of a pick (it retires on the
# next click or when the cursor moves); the boundary is the permanent half and
# the only way to release it is "Show all". Mechanically the pin IS the wedge
# selection: the refined-boundary emit draws from it, not from the scene's
# click selection, so clearing the scene selection cannot erase the boundary.


def test_the_pin_is_the_selected_basin_for_its_own_polarity() -> None:
    """A pinned maximum drives the maximum family's boundary emit."""
    sel = WedgeSelection(cp_id="E-MAX_MC5", polarity="maximum")
    assert wedge_pin_for_selection(sel, "maximum") == "E-MAX_MC5"
    assert wedge_pin_for_selection(sel, "minimum") is None


def test_the_pin_is_the_selected_minimum_for_its_own_polarity() -> None:
    """A pinned minimum drives the minimum family, not the maximum family."""
    sel = WedgeSelection(cp_id="MIN_7", polarity="minimum")
    assert wedge_pin_for_selection(sel, "minimum") == "MIN_7"
    assert wedge_pin_for_selection(sel, "maximum") is None


def test_nothing_is_pinned_before_a_pick() -> None:
    """Armed, rejected, and empty selections pin no basin."""
    assert wedge_pin_for_selection(WedgeSelection(), "maximum") is None
    assert wedge_pin_for_selection(WedgeSelection(armed=True), "maximum") is None
    assert wedge_pin_for_selection(WedgeSelection(rejected="X"), "maximum") is None


def test_a_rejected_pick_keeps_the_pinned_basin() -> None:
    """A mis-click while re-armed must not erase the boundary on screen.

    After isolating a basin the operator re-arms to look for another; a click
    that hits a saddle (or nothing) is a miss, and the pinned basin stays
    selected. Only a successful pick replaces the pin.
    """
    pinned = WedgeSelection(cp_id="E-MAX_MC5", polarity="maximum")
    miss = select_wedge_for_viewing(None, armed=True, previous=pinned)
    assert miss.cp_id == "E-MAX_MC5"
    assert miss.polarity == "maximum"
    assert not miss.armed
    assert miss.rejected == "Nothing"
    assert wedge_pin_for_selection(miss, "maximum") == "E-MAX_MC5"

    saddle = select_wedge_for_viewing(
        _eff_cp("E-SAD_MC1", "saddle"), armed=True, previous=pinned
    )
    assert saddle.cp_id == "E-MAX_MC5"
    assert saddle.rejected == "E-SAD_MC1"


def test_a_successful_pick_replaces_the_pin() -> None:
    """Clicking a new extremum moves the pin to the new basin."""
    pinned = WedgeSelection(cp_id="E-MAX_MC5", polarity="maximum")
    sel = select_wedge_for_viewing(_raw_cp(7, "minimum"), armed=True, previous=pinned)
    assert sel.cp_id == "MIN_7"
    assert sel.polarity == "minimum"
    assert wedge_pin_for_selection(sel, "minimum") == "MIN_7"
    assert wedge_pin_for_selection(sel, "maximum") is None


def test_a_rejection_is_reported_even_while_a_basin_is_pinned() -> None:
    """The status line must explain the miss, not restate the pinned basin."""
    msg = wedge_status_message(
        WedgeSelection(cp_id="E-MAX_MC5", polarity="maximum", rejected="Nothing")
    )
    assert msg == PICK_REJECTED_MESSAGE.format(what="Nothing")


def test_the_selected_message_says_the_boundary_stays() -> None:
    """The panel promises persistence, matching the pin's behaviour."""
    assert "stays" in PICK_SELECTED_MESSAGE.lower()


def test_the_boundary_emit_draws_from_the_pin() -> None:
    """The refined-boundary emit consults the pin before the scene selection.

    This is the whole mechanism: the scene's click selection is cleared by the
    next click (that is the highlight retiring), and if the emit read only the
    scene selection the boundary would vanish with it. Reading the pin first
    makes the boundary permanent until "Show all" clears the pin.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    source = pathlib.Path(str(inspect.getfile(sv))).read_text()
    tree = ast.parse(source)
    emit = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_emit_refined_connections"
    )
    body = ast.unparse(emit)
    assert "wedge_pin_for_selection" in body
    assert "state.wedge_selection" in body
    # The pin feeds the selected-id slots of the boundary switches.
    assert "pin_max" in body and "pin_min" in body


def test_show_all_releases_the_pin() -> None:
    """ "Show all" clears the wedge selection, which is the pin.

    The operator's rule: the pinned boundary's ONLY release is "Show all".
    The handler already cleared the selection for the highlight switches; this
    test pins that it keeps doing so.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    source = pathlib.Path(str(inspect.getfile(sv))).read_text()
    tree = ast.parse(source)
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "show_all_wedge_boundaries"
    )
    body = ast.unparse(handler)
    assert "state.wedge_selection = WedgeSelection().to_dict()" in body


def test_leaving_wedge_mode_releases_the_pin() -> None:
    """The pin must not leak into basin mode.

    The pin overrides the scene selection in the boundary emit; if it survived
    a mode switch, basin mode's "selected" boundary switches would draw the
    stale wedge's boundary no matter what the operator clicked there.
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    source = pathlib.Path(str(inspect.getfile(sv))).read_text()
    tree = ast.parse(source)
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "on_locator_mode_change"
    )
    body = ast.unparse(handler)
    assert "state.wedge_selection = WedgeSelection().to_dict()" in body


def test_the_viewport_clears_the_highlight_on_mouse_move() -> None:
    """Moving the cursor retires the highlight glyph, in wedge mode only.

    The operator asked for the highlighted critical point to disappear "with
    the next click or by moving the cursor". The click path already clears it;
    this pins the mousemove wiring: the viewport div carries
    ``v_on_mousemove`` to the handler that hides the glyph actors (and the
    handler is a no-op outside wedge mode, so basin mode is untouched).
    """
    import ast
    import inspect
    import pathlib

    import gba_topology2.src.sphere_viewer as sv

    source = pathlib.Path(str(inspect.getfile(sv))).read_text()
    assert "v_on_mousemove=ctrl.clear_wedge_highlight" in source

    tree = ast.parse(source)
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "clear_wedge_highlight"
    )
    body = ast.unparse(handler)
    assert "is_wedge_mode(state.locator_mode)" in body
    assert "highlight_actor.SetVisibility(False)" in body
    assert "basin_center_actor.SetVisibility(False)" in body
