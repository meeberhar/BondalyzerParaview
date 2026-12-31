"""Tests for workflow-staged computation and default settings in ``sphere_viewer.py``.

Verifies:
- ``_pick_default_field`` prefers Electron Density when available.
- ``ENABLE_VIEWER_MEMORY`` is ``False`` and atom/field switches reset to defaults
  and ``assign_topology``.
- ``update_topology`` splits Stage 1 (``update_topology_assignment``) from Stage 2
  (``update_basin_discovery``), deferring Stage 2 during the initial
  ``assign_topology`` pass, running it lazily on entering ``find_basins`` /
  ``view_wedge``, and keeping it live on a return trip to ``assign_topology`` for
  the same ``(atom, field)``.
- ``reduce_multi_clusters`` sits in Step 2 (first switch) and
  ``reduce_catastrophes`` sits in Step 5.
"""

from __future__ import annotations

import ast
import pathlib

from gba_topology2.src import sphere_viewer as SV

SOURCE = (
    pathlib.Path(__file__).resolve().parent.parent
    / "gba_topology2"
    / "src"
    / "sphere_viewer.py"
)


def _src() -> str:
    return SOURCE.read_text(encoding="utf-8")


def _fn_body(fn_name: str) -> str:
    src = _src()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            seg = ast.get_source_segment(src, node)
            assert seg is not None
            return seg
    raise AssertionError(f"Function {fn_name!r} not found in sphere_viewer.py")


def test_pick_default_field_prefers_electron_density() -> None:
    fields = [
        {"title": "Laplacian", "value": "Laplacian (condensed)"},
        {"title": "Electron Density", "value": "Electron Density (condensed)"},
    ]
    assert SV._pick_default_field(fields) == "Electron Density (condensed)"
    assert SV._pick_default_field([fields[0]]) == "Laplacian (condensed)"
    assert SV._pick_default_field([]) == "Electron Density"


def test_viewer_memory_is_disabled_by_default() -> None:
    assert SV.ENABLE_VIEWER_MEMORY is False


def test_update_topology_gates_stage2_on_mode_and_second_trip() -> None:
    body = _fn_body("update_topology")
    assert "update_topology_assignment()" in body
    assert "update_basin_discovery()" in body
    assert "not is_topology_mode(state.locator_mode) or has_visited_find_basins" in body


def test_on_locator_mode_change_runs_stage2_lazily_and_marks_visited() -> None:
    body = _fn_body("on_locator_mode_change")
    assert "has_visited_find_basins = True" in body
    assert "if basins_dirty:" in body
    assert "update_basin_discovery()" in body


def test_atom_and_field_switches_reset_defaults_and_workflow_flags() -> None:
    atom_body = _fn_body("on_atom_change")
    assert "state.update(dict(DEFAULT_UI_STATE))" in atom_body
    assert "state.locator_mode = LOCATOR_DEFAULT_MODE" in atom_body
    assert "has_visited_find_basins = False" in atom_body
    assert "basins_dirty = True" in atom_body

    param_body = _fn_body("on_param_change")
    assert "field_switched = current_field != active_field_name" in param_body
    assert "if field_switched:" in param_body
    assert 'if "selected_field" in kwargs:' not in param_body
    assert "state.update(dict(DEFAULT_UI_STATE))" in param_body
    assert "state.locator_mode = LOCATOR_DEFAULT_MODE" in param_body
    assert "has_visited_find_basins = False" in param_body
    assert "basins_dirty = True" in param_body


def test_save_parameters_ensures_stage2_before_export() -> None:
    body = _fn_body("save_parameters")
    assert "if basins_dirty:" in body
    assert "update_basin_discovery()" in body


def test_card_placement_of_reduction_switches() -> None:
    src = _src()
    step2 = src[src.index('html.Span("Step 2: Micro-Clusters")') :]
    step2 = step2[: step2.index('html.Span("Step 4: Saddle String Aggregation")')]
    assert 'v_model=("reduce_multi_clusters",)' in step2
    assert step2.index('v_model=("reduce_multi_clusters",)') < step2.index(
        'v_model=("show_rings",)'
    )

    step4 = src[src.index('html.Span("Step 4: Saddle String Aggregation")') :]
    step4 = step4[: step4.index('html.Span("Step 5: Catastrophes & Ports")')]
    assert 'v_model=("reduce_neutral_pairs",)' not in step4
    assert 'v_model=("k_pair",)' not in step4

    step5 = src[src.index('html.Span("Step 5: Catastrophes & Ports")') :]
    step5 = step5[: step5.index('html.Span("Step 6: Effective CPs & Harmonic Nudge")')]
    assert 'v_model=("reduce_catastrophes",)' in step5

    step6 = src[src.index('html.Span("Step 6: Effective CPs & Harmonic Nudge")') :]
    step6 = step6[: step6.index('html.Span("Step 7: Local Overrides (Manual)")')]
    assert 'v_model=("reduce_catastrophes",)' not in step6
    assert 'v_model=("reduce_multi_clusters",)' not in step6
    assert 'v_model=("nudge_cp_positions",)' in step6
    assert 'v_model=("perfect_port_angles",)' in step6
    assert 'v_model=("reduce_neutral_pairs",)' in step6
    assert 'v_model=("k_pair",)' in step6

    step7 = src[src.index('html.Span("Step 7: Local Overrides (Manual)")') :]
    step7 = step7[: step7.index('html.Span("Basins: Step 1 Centers")')]
    assert "ctrl.combine_designated_units" in step7


def test_neutral_pair_annihilation_runs_without_reduce_multi_clusters() -> None:
    body = _fn_body("update_topology_assignment")
    assert "neutral_pair_ids" in body
    assert "if reduce_clusts or local_combined_ids or neutral_pair_ids:" in body
