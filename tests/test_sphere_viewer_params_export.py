"""Unit tests for the sphere_viewer "Save Parameters" diagnostic export.

Covers the JSON parameter snapshot helpers added to ``sphere_viewer``:
1. ``save_params_to_dict`` -- builds the JSON-safe snapshot from a duck-typed
   state object (the trame ``state`` satisfies the same protocol).
2. ``load_params_from_dict`` -- validates and coerces a saved payload back
   into a flat dict safe for ``state.update()``.
3. ``default_params_path`` / ``unique_params_path`` -- the timestamped output
   naming, so a save cannot overwrite an earlier snapshot.

The control-key coverage test reads the module source the same way
``test_sphere_viewer_reduction.py`` does, so the export cannot silently drift
out of sync with the controls wired to ``@state.change``.
"""

from __future__ import annotations

import json
import pathlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

import gba_topology2.src.sphere_viewer as sv
from gba_topology2.src.basin_vertex import summarize_vertex_targets
from gba_topology2.src.params_schema import (
    ARC_GRADIFY_STAT_KEYS,
    PARAM_CONTEXT_STRING_KEYS,
    PARAM_LEGACY_SCHEMA_VERSIONS,
    TRACE_CONNECTOR_STAT_KEYS,
    make_arc_gradify_stats,
    make_trace_connector_stats,
    normalize_payload_sections,
    sanitize_atom_name,
    timestamp_slug,
)
from gba_topology2.src.sphere_viewer import (
    DEFAULT_UI_STATE,
    PARAMS_SCHEMA_VERSION,
    default_params_path,
    load_params_from_dict,
    make_ridge_probe_stats,
    save_params_to_dict,
    snapshot_timestamp,
    unique_params_path,
)


class _FakeState:
    """Duck-typed stand-in for the trame state object.

    Args:
        values: Attribute names mapped to their values.
    """

    # Attributes the tests touch directly; the rest live in __dict__ via
    # setattr in __init__.
    morse_counts: dict[str, Any]
    k_pitch: float

    def __init__(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            setattr(self, key, value)


ATOM_INFO: dict[str, Any] = {
    "atom_number": 1,
    "atom_symbol": "C",
    "atom_name": "C1",
    "num_nodes": 100,
    "center": [0.0, 0.0, 0.0],
    "field_items": [
        {"title": "Electron Density", "value": "Electron Density (condensed)"}
    ],
}


def _make_state(**overrides: Any) -> _FakeState:
    """Build a fake state seeded with the canonical defaults.

    Args:
        overrides: Keys whose default value should be replaced.

    Returns:
        A _FakeState carrying every control, metric, context and selection key.
    """
    values: dict[str, Any] = dict(DEFAULT_UI_STATE)
    values["selected_field"] = "Electron Density (condensed)"
    values["geom_info"] = {
        "num_vertices": 100,
        "num_triangles": 196,
        "sphere_radius": 1.5,
        "mesh_pitch_deg": 2.0,
        "center": [0.0, 0.0, 0.0],
        "center_offset": 0.0,
        "radius_source": "metadata",
    }
    values["morse_counts"] = {
        "minima": 2,
        "maxima": 3,
        "saddles": 4,
        "euler": 2,
        "valid": True,
    }
    values["display_counts"] = {
        "minima": 2,
        "maxima": 3,
        "saddles": 4,
        "euler": 2,
        "valid": True,
    }
    values["reduction_stats"] = {"n_effective_cps": 0}
    values["launch_stats"] = {"n_saddles_seeded": 4, "max_fold_order": 2}
    values["connection_stats"] = {"n_branches": 8, "n_connected": 8}
    # The probe's measurement, in the shape ``make_ridge_probe_stats`` writes. The
    # exporter skips a metric that is None, so a fake state that never carried it
    # silently exported a subset of PARAM_METRIC_KEYS.
    values["ridge_probe_stats"] = make_ridge_probe_stats([], on=False)
    # The gradification's numbers, same discipline: the exporter skips a metric that
    # is None, so the key set must not depend on whether the switch has ever run.
    values["arc_gradify_stats"] = make_arc_gradify_stats(on=False)
    # The traced connectors' numbers, same discipline for the same reason: the
    # exporter skips a metric that is None, so a fake state that never carried this
    # one would silently export a subset of PARAM_METRIC_KEYS.
    values["trace_connector_stats"] = make_trace_connector_stats(on=False)
    # v9: the arc table, its CP scoring targets, and the derived basin topology.
    # The exporter skips a None metric, so a state that never carried these
    # exports a subset and the strict export test fails on the key set.
    values["max_connections_list"] = []
    values["basin_centers_list"] = []
    values["connection_graph"] = {}
    values["minimum_basins"] = {}
    values["maximum_basins"] = {}
    values["topology_validation"] = {}
    # v10: the descent drain table (basin adjacency) and its summary.
    values["min_connections_list"] = []
    values["descent_connection_stats"] = {}
    # v11: what each basin GROUP drew and what the shared classifier said. The
    # exporter skips a None metric, so a state that never carried these exports a
    # subset and the strict key-set assertion fails on the new names.
    values["min_basin_arcs"] = []
    values["max_basin_arcs"] = []
    values["active_min_basins"] = []
    values["active_max_basins"] = []
    values["basin_group_stats"] = {"minimum": {}, "maximum": {}}
    # basin Step 4: the vertex table, the arcs the selection drew, and the summary.
    # Same discipline as above -- the exporter skips a None metric, so a state that
    # never ran Step 4 would export a subset of PARAM_METRIC_KEYS.
    values["basin_vertex_list"] = []
    values["basin_vertex_arcs_list"] = []
    values["basin_vertex_stats"] = summarize_vertex_targets([])
    # basin Step 3: the connection-loop verdicts, per kind. A kind is None until a
    # loop toggle has asked for it, so the KEY is present with a None per kind --
    # "never asked for" must survive the round trip, and it is not "asked, found
    # none", which is a dict with n_loops == 0.
    values["connection_loop_stats"] = {"descent": None, "ascent": None}
    # basin Step 3: the PRELIMINARY loop verdicts, per kind. Same rule as the
    # chaining's stats: a kind is None until the assembly has been asked for.
    values["preliminary_loop_stats"] = {"descent": None, "ascent": None}
    # basin Step 4: the refinement level 1 verdicts, per kind. A kind is None
    # until a refine toggle has asked for it, so tracing never ran -- which is not
    # the same as "traced, and every connection stayed a great circle".
    values["connection_refine_stats"] = {"descent": None, "ascent": None}
    # basin Step 4: the refinement LEVEL 2 verdicts, per kind, same rule.
    values["connection_smooth_stats"] = {"descent": None, "ascent": None}
    # basin_integration: per-basin field integrals, populated by the integration
    # stage. An empty dict means no basin was integrated in this session; a state
    # that never ran integration exports {} so the key-set assertion passes.
    values["basin_integration_results"] = {}
    # sphere totals: the Atomic Basin row of the CSV export; empty until the
    # export runs, so a state that never exported still covers PARAM_METRIC_KEYS.
    values["sphere_total_integrals"] = {}
    values["selected_cp"] = {"id_label": "SAD_42", "is_effective": False}
    values["selected_cluster"] = {"id": "MC3"}
    values["selected_catastrophe"] = None
    values["selected_basin_center"] = {"id": "BC1"}
    values.update(overrides)
    return _FakeState(values)


def _export(**overrides: Any) -> dict[str, Any]:
    """Snapshot a fake state with the standard atom context.

    Returns the flat-shaped view (``params``/``context``/``derived_metrics``/
    ``selection``) of the v21 payload via ``normalize_payload_sections``, so
    tests that mutate a snapshot to simulate older schema versions keep one
    section layout. The v21 ``settings``/``input``/``output`` layout itself is
    asserted against the raw payload in
    :func:`test_export_records_context_metrics_and_selection`.
    """
    return normalize_payload_sections(
        save_params_to_dict(
            _make_state(**overrides),
            plt_path="ethene4.plt",
            atom_info=ATOM_INFO,
            atom_num=1,
        )
    )


def test_export_covers_every_reactive_control() -> None:
    """Every key wired to @state.change appears in the export params.

    The key list is parsed from the module source (same technique as
    test_default_ui_state_covers_every_reactive_control), so a control added
    to the decorator but forgotten in DEFAULT_UI_STATE fails here too.
    """
    src = pathlib.Path(sv.__file__).read_text(encoding="utf-8")
    marker = "    @state.change(\n"
    start = src.index(marker) + len(marker)
    end = src.index("    )\n", start)
    wired = set(re.findall(r'"([a-z_]+)"', src[start:end]))
    assert wired, "no keys parsed from the @state.change decorator"

    payload = _export()
    exported = set(payload["params"]["bools"]) | set(payload["params"]["floats"])
    exported |= set(payload["params"]["strings"])

    assert wired <= exported
    # The context strings are the data-dependent controls (the field, the loaded
    # overlay), so the rule is stated from the schema's own list rather than from
    # a literal -- a new context key must not require editing this line.
    assert exported == set(DEFAULT_UI_STATE) | set(PARAM_CONTEXT_STRING_KEYS)


def test_export_types_match_widgets() -> None:
    """Switches export as bool, sliders as float, selectors as str."""
    payload = _export()
    bools = payload["params"]["bools"]
    floats = payload["params"]["floats"]
    strings = payload["params"]["strings"]

    assert all(isinstance(v, bool) for v in bools.values())
    assert all(isinstance(v, float) for v in floats.values())
    assert all(isinstance(v, str) for v in strings.values())
    # num_contours is an int slider default; it must widen to float in JSON.
    assert isinstance(floats["num_contours"], float)
    assert floats["num_contours"] == 20.0
    assert bools["reduce_catastrophes"] is False
    assert strings["selected_field"] == "Electron Density (condensed)"


def test_export_is_json_serializable_and_round_trips() -> None:
    """The snapshot survives json.dumps and load_params_from_dict."""
    payload = _export()
    text = json.dumps(payload)
    reloaded = json.loads(text)

    params = load_params_from_dict(reloaded)
    for key, expected in DEFAULT_UI_STATE.items():
        got = params[key]
        if isinstance(expected, bool):
            assert got is expected, key
        else:
            assert got == pytest.approx(expected), key
    assert params["selected_field"] == "Electron Density (condensed)"


def test_export_records_context_metrics_and_selection() -> None:
    """The v21 layout groups the snapshot by provenance: settings/input/output."""
    payload = save_params_to_dict(
        _make_state(),
        plt_path="ethene4.plt",
        atom_info=ATOM_INFO,
        atom_num=1,
    )

    assert payload["schema_version"] == PARAMS_SCHEMA_VERSION
    assert payload["tool"] == "gba_topology2.sphere_viewer"
    assert payload["timestamp_utc"].endswith("+00:00")

    ctx = payload["input"]
    assert ctx["plt_path"].endswith("ethene4.plt")
    assert pathlib.Path(ctx["plt_path"]).is_absolute()
    assert ctx["atom_number"] == 1
    assert ctx["atom_name"] == "C1"
    assert ctx["field_items"][0]["value"] == "Electron Density (condensed)"

    metrics = payload["output"]
    assert set(metrics) == set(sv.PARAM_METRIC_KEYS)
    assert metrics["morse_counts"]["euler"] == 2

    sel = payload["settings"]["selection"]
    assert sel["selected_cp_id"] == "SAD_42"
    assert sel["selected_cluster_id"] == "MC3"
    assert sel["selected_catastrophe_id"] is None
    assert sel["selected_basin_center_id"] == "BC1"


def test_export_deep_copies_metrics() -> None:
    """Mutating the state metrics after export must not alter the snapshot."""
    state = _make_state()
    payload = save_params_to_dict(
        state, plt_path="ethene4.plt", atom_info=ATOM_INFO, atom_num=1
    )
    state.morse_counts["euler"] = 999

    assert payload["output"]["morse_counts"]["euler"] == 2


def test_export_missing_control_key_raises() -> None:
    """A state object missing a control is a hard error, not a silent gap."""
    state = _make_state()
    del state.k_pitch

    with pytest.raises((AttributeError, KeyError)):
        save_params_to_dict(
            state, plt_path="ethene4.plt", atom_info=ATOM_INFO, atom_num=1
        )


def test_export_rejects_typed_mismatch() -> None:
    """A slider carrying a str is rejected at export time."""
    with pytest.raises(TypeError):
        _export(k_pitch="wide")


def test_load_rejects_unknown_schema_version() -> None:
    """A stale/broken schema version must be rejected, not guessed at.

    Version 1 is the case that matters: it is a real file on disk, written
    before the excision ring controls existed. It lacks every new key, so
    without the version gate it would fail as a confusing "Missing parameter
    'ring_samples'" KeyError instead of a clear version message.

    The 99 is deliberate, not PARAMS_SCHEMA_VERSION + 1: version 4 is admitted as
    LEGACY (it was the refinement control's version, and that step was reverted),
    so a v4 snapshot on disk must still open. Only a version above every known
    one is rejected.
    """
    payload = _export()
    for bad in (0, 1, 99, "one", None):
        payload["schema_version"] = bad
        with pytest.raises(ValueError):
            load_params_from_dict(payload)


def test_a_version_14_snapshot_loads_the_connection_loops_as_off() -> None:
    """The Pd_06_10k vertex-target snapshots on disk are version 14.

    v15 moves the vertex overlay from Step 4 to Step 3 and adds the four
    CONNECTION LOOP switches. A v14 file has no such key, and the switch did not
    exist, so it was not on screen -- filling it from the default (off) is the
    faithful reading, exactly as the v13 -> v14 step did for the vertex switch.
    Rejecting the file would make the operator's whole vertex-target record,
    including the 176-row table the loops are chained from, unreadable.
    """
    payload = _export()
    payload["schema_version"] = 14
    for key in (
        "show_all_max_connection_loops",
        "show_all_min_connection_loops",
        "show_connection_loops_for_selected_maximum",
        "show_connection_loops_for_selected_minimum",
    ):
        del payload["params"]["bools"][key]
    # v14 has no loop metric either, and a metric the file never had stays absent.
    payload["derived_metrics"].pop("connection_loop_stats", None)

    params = load_params_from_dict(payload)
    for key in (
        "show_all_max_connection_loops",
        "show_all_min_connection_loops",
        "show_connection_loops_for_selected_maximum",
        "show_connection_loops_for_selected_minimum",
    ):
        assert params[key] is False, key
    # The vertex table the loops read is a v14 metric and survives untouched.
    assert "basin_vertex_list" in payload["derived_metrics"]


def test_a_version_15_snapshot_loads_the_refinement_as_off() -> None:
    """The connection-loop snapshots on disk are version 15.

    v16 adds the five REFINEMENT LEVEL 1 switches. A v15 file has no such key, and
    the switches did not exist, so nothing was traced -- filling them from the
    default (off) is the faithful reading, exactly as the v14 -> v15 step did for
    the loop switches. Rejecting the file would make the operator's settled
    connection record, including the loop verdicts, unreadable.
    """
    payload = _export()
    payload["schema_version"] = 15
    for key in (
        "refine_max_boundary",
        "refine_min_boundary",
        "show_refined_for_selected_maximum",
        "show_refined_for_selected_minimum",
        "show_refined_geodesic_fallbacks",
    ):
        del payload["params"]["bools"][key]
    # v15 has no refinement metric either, and a metric the file never had stays
    # absent -- diagnose_params reports it as "no comparable metric", not a zero.
    payload["derived_metrics"].pop("connection_refine_stats", None)

    params = load_params_from_dict(payload)
    for key in (
        "refine_max_boundary",
        "refine_min_boundary",
        "show_refined_for_selected_maximum",
        "show_refined_for_selected_minimum",
    ):
        assert params[key] is False, key
    # The fallback switch is the exception, and deliberately so. It used to be the
    # only switch whose default deleted information: off, a connection the field
    # refused was not drawn at all, and the boundary read as "incomplete" with no
    # indication that anything was missing (arwen.plt atom 4, 5 of 48 connections).
    # It is now a STYLE switch -- a refusal is drawn in grey -- so the faithful
    # reading of a file that never had the key is "show me everything".
    assert params["show_refined_geodesic_fallbacks"] is True
    # The loop stats the refinement builds on are a v15 metric and survive untouched.
    assert "connection_loop_stats" in payload["derived_metrics"]


def test_a_version_16_snapshot_loads_level_2_as_off() -> None:
    """The snapshots on disk from the level-1 work are version 16.

    v17 adds the two REFINEMENT LEVEL 2 switches. A v16 file has no such key and
    they did not exist, so nothing was smoothed -- filling them from the default
    (off) is the faithful reading, exactly as the v15 -> v16 step did for the
    level-1 switches. The name of the level-1 pair is deliberately unchanged, so
    what a v16 file says was on screen means the same thing in v17.
    """
    payload = _export()
    payload["schema_version"] = 16
    for key in ("refine_max_boundary_l2", "refine_min_boundary_l2"):
        del payload["params"]["bools"][key]
    # v16 has no level-2 metric, and a metric the file never had stays absent.
    payload["derived_metrics"].pop("connection_smooth_stats", None)

    params = load_params_from_dict(payload)
    for key in ("refine_max_boundary_l2", "refine_min_boundary_l2"):
        assert params[key] is False, key
    # The level-1 switches and their verdict are v16 metrics and survive untouched.
    assert "refine_max_boundary" in payload["params"]["bools"]
    assert "connection_refine_stats" in payload["derived_metrics"]


def test_a_version_18_snapshot_loads_neutral_pairing_as_off() -> None:
    """v19 adds the neutral-pair annihilation stage.

    A v18 file has no ``reduce_neutral_pairs`` key, and the stage did not exist,
    so nothing was annihilated by it -- filling the switch from the default
    (off) is the faithful reading. The two tuning controls take their defaults
    for the same reason.
    """
    payload = _export()
    payload["schema_version"] = 18
    for key in ("reduce_neutral_pairs", "k_pair"):
        del payload["params"]["bools" if key == "reduce_neutral_pairs" else "floats"][
            key
        ]
    payload["derived_metrics"]["reduction_stats"].pop("n_neutral_pairs", None)

    params = load_params_from_dict(payload)
    assert params["reduce_neutral_pairs"] is False
    assert params["k_pair"] == pytest.approx(DEFAULT_UI_STATE["k_pair"])
    # The controls that did exist survive untouched.
    assert params["k_bridge"] == pytest.approx(payload["params"]["floats"]["k_bridge"])


def test_a_version_19_snapshot_loads_the_retired_barrier_key_ignored() -> None:
    """v20 removes ``neutral_pair_barrier_tol``; a v19 file still loads.

    The v19 snapshot has the barrier slider in ``params.floats``.  The key is
    no longer a control, so the loader ignores it rather than rejecting the
    file, and the distance-only pairing of v20 applies.  A v19 file also
    predates ``local_overrides``, so the loader supplies the empty section.
    """
    payload = _export()
    payload["schema_version"] = 19
    payload["params"]["floats"]["neutral_pair_barrier_tol"] = 0.049
    payload.pop("local_overrides", None)

    params = load_params_from_dict(payload)
    assert "neutral_pair_barrier_tol" not in params
    assert params["k_pair"] == pytest.approx(payload["params"]["floats"]["k_pair"])
    assert params["local_overrides"] == {"combines": [], "moves": []}


def test_export_carries_the_local_overrides_section() -> None:
    """A v20 snapshot writes local_overrides; the loader normalises it back."""
    payload = _export(
        local_overrides={
            "combines": [
                {"id": "LC1", "unit_ids": ["MC8", "MC26"]},
                {"id": "LC2", "unit_ids": ["MC1"]},  # invalid: <2 ids
            ],
            "moves": [
                {"target_id": "E-SAD_MC8", "position": [0.0, 0.0, 1.0]},
                {"target_id": "E-SAD_MC9", "position": ["bad", 0, 0]},  # invalid
            ],
        }
    )
    assert payload["local_overrides"] == {
        "combines": [{"id": "LC1", "unit_ids": ["MC8", "MC26"]}],
        "moves": [{"target_id": "E-SAD_MC8", "position": [0.0, 0.0, 1.0]}],
    }
    params = load_params_from_dict(payload)
    assert params["local_overrides"] == payload["local_overrides"]


def test_export_defaults_local_overrides_to_empty() -> None:
    """A state with no local overrides writes the empty section, not None."""
    payload = _export()
    assert payload["local_overrides"] == {"combines": [], "moves": []}


def test_legacy_version_loads_with_defaults_for_new_controls() -> None:
    """A version 2 snapshot reproduces: absent controls take their defaults.

    The saved Pd_20K observations we diagnose against are version 2 files. A
    control invented after they were written had exactly one value on screen --
    its default -- so filling it is the faithful reading, and rejecting the file
    would destroy the evidence.
    """
    payload = _export()
    payload["schema_version"] = 2
    del payload["params"]["bools"]["show_max_saddle_arcs"]

    params = load_params_from_dict(payload)
    assert params["show_max_saddle_arcs"] is DEFAULT_UI_STATE["show_max_saddle_arcs"]
    # Everything the file did record survives untouched.
    assert params["k_pitch"] == pytest.approx(payload["params"]["floats"]["k_pitch"])


def test_a_version_3_snapshot_loads_the_ridge_refinement_control_as_off() -> None:
    """Every ethene3 and Pd_20K snapshot on disk is version 3.

    The ridge-refinement control is invented after them, so a v3 file has no
    ``refine_ridge_paths`` key. Filling it from the default is the faithful
    reading -- the control did not exist, so it was not on screen, and its default
    is off, which is exactly the state those observations were made in. Rejecting
    the file would make every saved observation on the branch unreadable.
    """
    payload = _export()
    payload["schema_version"] = 3
    del payload["params"]["bools"]["refine_ridge_paths"]

    params = load_params_from_dict(payload)
    assert params["refine_ridge_paths"] is False
    assert DEFAULT_UI_STATE["refine_ridge_paths"] is False
    assert params["k_pitch"] == pytest.approx(payload["params"]["floats"]["k_pitch"])


def test_v6_snapshot_replays_the_fidelity_smoother_not_the_coarse_curve() -> None:
    """A v6 file recorded the FIDELITY smoother, and must keep recording it.

    The coarse structural curve is a NEW key (``coarse_ridge_curves``, v7) rather
    than a new meaning for ``refine_ridge_paths``, and the reason is on disk: the
    ethene3 snapshots were saved with ``refine_ridge_paths`` ON, and their recorded
    connection_stats reproduce the fidelity smoother exactly (n_refined 4,
    total_turn_after_deg 5987.902, max_refine_shift_deg 0.898). Overloading the key
    would replay those files with geometry that was never on screen -- the one thing
    a snapshot must not do.

    So a v6 payload with the fidelity control on loads with the coarse control OFF,
    and the pipeline runs the smoother the file describes.
    """
    payload = _export()
    payload["schema_version"] = 6
    payload["params"]["bools"]["refine_ridge_paths"] = True
    del payload["params"]["bools"]["coarse_ridge_curves"]

    params = load_params_from_dict(payload)
    assert params["refine_ridge_paths"] is True, "the recorded control must survive"
    assert params["coarse_ridge_curves"] is False, (
        "a v6 file predates the coarse curve; it was not on screen"
    )
    assert DEFAULT_UI_STATE["coarse_ridge_curves"] is False


def test_current_version_uses_defaults_for_missing_controls() -> None:
    """Missing parameters fall back to defaults, enabling forward compatibility.

    When a new parameter is added to a feature (like show_all_minimum_basins),
    old parameter files saved before the feature was added should still load.
    Missing parameters take their defaults from DEFAULT_UI_STATE.
    """
    payload = _export()
    assert payload["schema_version"] == PARAMS_SCHEMA_VERSION
    del payload["params"]["bools"]["show_max_saddle_arcs"]

    params = load_params_from_dict(payload)
    assert params["show_max_saddle_arcs"] is DEFAULT_UI_STATE["show_max_saddle_arcs"]


def test_load_missing_control_key_uses_default() -> None:
    """Missing control keys are filled from DEFAULT_UI_STATE.

    This enables old parameter files (saved before a new feature was added)
    to load successfully by using the default value for missing parameters.
    """
    payload = _export()
    del payload["params"]["floats"]["k_bridge"]

    params = load_params_from_dict(payload)
    assert params["k_bridge"] == DEFAULT_UI_STATE["k_bridge"]


def test_load_rejects_bool_for_slider_and_number_for_toggle() -> None:
    """Type coercion is strict in both directions."""
    payload = _export()
    payload["params"]["floats"]["k_pitch"] = True
    with pytest.raises(TypeError):
        load_params_from_dict(payload)

    payload = _export()
    payload["params"]["bools"]["show_rings"] = 1.0
    with pytest.raises(TypeError):
        load_params_from_dict(payload)


def test_load_widens_int_sliders_to_float() -> None:
    """json.loads gives int for 15.0 written as 15; the loader widens it."""
    payload = _export()
    payload["params"]["floats"]["num_contours"] = 15  # int, as json may emit
    params = load_params_from_dict(payload)
    assert isinstance(params["num_contours"], float)
    assert params["num_contours"] == 15.0


def test_load_sections_passthrough() -> None:
    """context/derived_metrics/selection ride along for diagnostics."""
    params = load_params_from_dict(_export())
    assert params["context"]["atom_name"] == "C1"
    assert params["derived_metrics"]["launch_stats"]["max_fold_order"] == 2
    assert params["selection"]["selected_cluster_id"] == "MC3"
    assert params["local_overrides"] == {"combines": [], "moves": []}


STAMP = datetime(2026, 12, 5, 15, 33, 50, tzinfo=timezone.utc)


def test_default_params_path_naming(tmp_path: pathlib.Path) -> None:
    """The default path sits next to the .plt, atom-tagged and timestamped."""
    plt = tmp_path / "sub" / "Pd_20K.plt"
    plt.parent.mkdir()
    plt.write_text("")

    out = default_params_path(str(plt), 7, STAMP)

    assert out == str(tmp_path / "sub" / "Pd_20K_atom7_20261205T153350Z_params.json")


def test_default_params_path_uses_the_atom_display_name(
    tmp_path: pathlib.Path,
) -> None:
    """With a display name the file reads like the viewer's title (``C1``)."""
    plt = tmp_path / "sub" / "Pd_20K.plt"

    out = default_params_path(str(plt), 7, STAMP, atom_name="C7")

    assert out == str(tmp_path / "sub" / "Pd_20K_C7_20261205T153350Z_params.json")


def test_atom_display_names_are_sanitized_for_file_names() -> None:
    """Path separators and odd characters cannot smuggle a directory."""
    assert sanitize_atom_name("C 1/../x", 7) == "C1x"
    assert sanitize_atom_name("", 7) == "atom7"


def test_the_stamp_defaults_to_now_in_utc(tmp_path: pathlib.Path) -> None:
    """Omitting the instant still yields a timestamped, sortable name."""
    plt = tmp_path / "Pd.plt"

    out = pathlib.Path(default_params_path(str(plt), 1)).name

    assert re.fullmatch(r"Pd_atom1_\d{8}T\d{6}Z_params\.json", out)


def test_the_stamp_is_shell_and_glob_safe(tmp_path: pathlib.Path) -> None:
    """No ``:``, ``+``, ``.`` or space: the name survives a shell and a glob.

    The payload stores ``2026-12-05T15:33:50+00:00``; a filename needs the same
    instant in a form an operator can paste into a command without quoting.
    """
    name = pathlib.Path(default_params_path(str(tmp_path / "Pd.plt"), 1, STAMP)).name

    assert re.fullmatch(r"[A-Za-z0-9._-]+", name), name
    assert timestamp_slug(STAMP) == "20261205T153350Z"


def test_the_stamp_sorts_chronologically() -> None:
    """``ls`` lists a dataset's snapshots oldest-first, which is the point."""
    stamps = [STAMP + timedelta(minutes=n) for n in (0, 2, 15, 90)]

    slugs = [timestamp_slug(s) for s in stamps]

    assert slugs == sorted(slugs)


def test_a_naive_timestamp_is_treated_as_utc() -> None:
    """A naive datetime is not silently interpreted in local time."""
    naive = datetime(2026, 12, 5, 15, 33, 50)  # noqa: DTZ001 - naive on purpose
    assert timestamp_slug(naive) == "20261205T153350Z"


def test_a_non_utc_timestamp_is_renders_in_utc() -> None:
    """The stamp is UTC regardless of the machine's zone, so it stays sortable."""
    offset = datetime(2026, 12, 5, 10, 33, 50, tzinfo=timezone(timedelta(hours=-5)))

    assert timestamp_slug(offset) == "20261205T153350Z"


def test_saving_twice_never_overwrites(
    tmp_path: pathlib.Path,
) -> None:
    """The behaviour this naming exists for.

    Snapshots are how an observation is reproduced, and a debugging session
    saves several of them. The fixed name meant the second "Save Parameters"
    click destroyed the first, so the earlier state could not be diffed or
    re-opened.
    """
    plt = tmp_path / "Pd.plt"

    first = unique_params_path(str(plt), 1, STAMP)
    pathlib.Path(first).write_text("{}")
    second = unique_params_path(str(plt), 1, STAMP)

    assert first != second
    assert pathlib.Path(second).name == "Pd_atom1_20261205T153350Z_2_params.json"
    assert pathlib.Path(first).read_text() == "{}"


def test_repeated_collisions_keep_counting_up(tmp_path: pathlib.Path) -> None:
    """A burst of same-second saves gets 2, 3, 4 ... and keeps every file."""
    plt = str(tmp_path / "Pd.plt")
    written = []
    for _ in range(4):
        path = unique_params_path(plt, 1, STAMP)
        pathlib.Path(path).write_text("{}")
        written.append(path)

    assert len(set(written)) == 4
    assert [pathlib.Path(p).name for p in written[1:]] == [
        "Pd_atom1_20261205T153350Z_2_params.json",
        "Pd_atom1_20261205T153350Z_3_params.json",
        "Pd_atom1_20261205T153350Z_4_params.json",
    ]


def test_a_later_second_gets_a_clean_name_again(tmp_path: pathlib.Path) -> None:
    """The ``_2`` suffix is a same-second tiebreak, not a permanent shift."""
    plt = str(tmp_path / "Pd.plt")
    first = unique_params_path(plt, 1, STAMP)
    pathlib.Path(first).write_text("{}")

    later = unique_params_path(plt, 1, STAMP + timedelta(seconds=1))

    assert pathlib.Path(later).name == "Pd_atom1_20261205T153351Z_params.json"


def test_the_filename_stamp_matches_the_payload_stamp(
    tmp_path: pathlib.Path,
) -> None:
    """One instant names the file and is recorded inside it.

    Two separate ``now()`` calls would drift, and a snapshot whose name and
    payload disagree cannot be matched to the session that produced it.
    """
    instant = snapshot_timestamp()

    payload = save_params_to_dict(
        _make_state(),
        plt_path=str(tmp_path / "Pd.plt"),
        atom_info=ATOM_INFO,
        atom_num=1,
        timestamp=instant,
    )
    name = pathlib.Path(default_params_path(str(tmp_path / "Pd.plt"), 1, instant)).name

    assert timestamp_slug(instant) in name
    assert payload["timestamp_utc"].startswith(instant.isoformat())


def test_default_params_path_ignores_the_working_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot follows its dataset, it does not land where the viewer ran.

    The .plt lives outside the checkout, so a snapshot written to the working
    directory would scatter one JSON per launch directory -- the clutter the
    Data directory was created to remove. The viewer prints the absolute path
    it used, which is how an operator finds it again.
    """
    data_dir = tmp_path / "Data" / "PLT"
    data_dir.mkdir(parents=True)
    plt = data_dir / "Pd_20K.plt"
    plt.write_text("")
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    monkeypatch.chdir(launch_dir)

    out = default_params_path(str(plt), 1, STAMP)

    assert out == str(data_dir / "Pd_20K_atom1_20261205T153350Z_params.json")
    assert list(launch_dir.iterdir()) == []


def test_control_key_tables_partition_defaults() -> None:
    """bool/float/string tables cover DEFAULT_UI_STATE exactly once each."""
    bools, floats, strings = (
        sv.PARAM_BOOL_KEYS,
        sv.PARAM_FLOAT_KEYS,
        sv.PARAM_STRING_KEYS,
    )
    assert bools & floats == frozenset()
    assert bools & strings == frozenset()
    assert floats & strings == frozenset()
    assert bools | floats | strings == set(DEFAULT_UI_STATE)


def test_ring_geometry_is_not_a_control() -> None:
    """The excision ring step, ceiling and sample count are not adjustable.

    They are module constants in ``excision_launch_seeds``. Exposing them as
    controls let the operator change WHICH saddles produce seeds, not just how
    finely the search runs -- the topology found must not depend on tuning. An
    earlier revision's early-exit had exactly this defect: it counted consecutive
    ladder rungs, and rung spacing is the expand step.

    Pinned here so the three keys cannot be re-added to DEFAULT_UI_STATE as a
    side effect of re-exposing a slider.
    """
    for key in ("ring_samples", "ring_expand_pitch", "ring_max_pitch"):
        assert key not in DEFAULT_UI_STATE, f"{key} must be a constant, not a control"
        assert key not in sv.PARAM_BOOL_KEYS
        assert key not in sv.PARAM_FLOAT_KEYS


def test_snapshot_with_retired_ring_keys_still_loads() -> None:
    """Files saved while the ring controls existed load unchanged.

    The loader iterates the SCHEMA's keys and reads them from the payload, so an
    extra key in an older file is ignored. Retiring a control therefore needs no
    schema version bump and no fixture migration -- only ADDING a key breaks old
    files, because a missing required key raises.
    """
    payload = _export()
    payload["params"]["floats"]["ring_samples"] = 96.0
    payload["params"]["floats"]["ring_expand_pitch"] = 0.5
    payload["params"]["floats"]["ring_max_pitch"] = 20.0

    params = load_params_from_dict(payload)

    assert "ring_samples" not in params
    assert "ring_expand_pitch" not in params
    assert "ring_max_pitch" not in params
    assert params["k_pitch"] == DEFAULT_UI_STATE["k_pitch"]


def test_probe_output_is_recorded_in_the_snapshot() -> None:
    """The ridge probe's MEASUREMENT travels with the switch that asked for it.

    ``probe_ridge_points`` was already in the file, and it recorded only the request:
    the counters lived in ``state`` for the drawer and died with the process. A saved
    snapshot is the citation for an observation, so the numbers are the point.
    """
    payload = _export(
        probe_ridge_points=True,
        show_max_saddle_arcs=True,
        selected_basin_center={"id": "MAX_4864"},
        ridge_probe_stats=make_ridge_probe_stats(
            [
                {
                    "n_knots": 4,
                    "n_probe": 3,
                    "probe_refused": 1,
                    "probe_offset_pitch": 0.42,
                }
            ],
            on=True,
            basin_id="MAX_4864",
        ),
    )

    stats = payload["derived_metrics"]["ridge_probe_stats"]
    assert stats["on"] is True
    assert stats["n_connections"] == 1
    assert stats["n_points"] == 3
    assert stats["n_refused"] == 1
    assert stats["median_offset_pitch"] == pytest.approx(0.42)
    # The scope, named: these counters describe the arcs on screen, and without the
    # ids a reader cannot tell "4 of one basin" from "4 of 928".
    assert stats["scope_basin_id"] == "MAX_4864"
    assert stats["scope_saddle_id"] is None


def test_selection_records_the_saddle_end() -> None:
    """The arc overlay has two ends, and the probe scopes itself to either.

    Selecting a saddle is how a STALLED ascent gets seen -- it has no maximum to
    select -- so a saddle-scoped measurement was unreproducible from the file alone.
    """
    payload = _export(selected_saddle_id="SAD_4864")

    assert payload["selection"]["selected_saddle_id"] == "SAD_4864"
    assert (
        load_params_from_dict(payload)["selection"]["selected_saddle_id"] == "SAD_4864"
    )


def test_selection_without_a_saddle_writes_null_not_empty_string() -> None:
    """An empty selection is null, the same shape as the other four ids.

    The default is ``""`` and the ids round-trip through ``_selection_id``, which
    writes None for nothing selected; a bare ``state.selected_saddle_id`` would have
    put ``""`` in some files and ``null`` in others for the same state.
    """
    assert _export()["selection"]["selected_saddle_id"] is None


def test_a_v7_file_loads_with_the_probe_scope_absent() -> None:
    """Schema 8 adds the saddle end; a v7 file has no saddle scope to restore.

    v7 is listed as legacy, so its absent controls come from the defaults and it
    loads. What cannot be recovered is the SCOPE of a saved probe, which v7 did not
    record -- the replay says so in ``n_missing`` rather than inventing a selection.
    """
    payload = _export(probe_ridge_points=True)
    payload["schema_version"] = 7
    payload["selection"].pop("selected_saddle_id")

    params = load_params_from_dict(payload)

    assert params["probe_ridge_points"] is True
    assert "selected_saddle_id" not in params["selection"]
    assert params["derived_metrics"]["ridge_probe_stats"]["scope_basin_id"] is None


def test_basin_topology_is_recorded_in_the_snapshot() -> None:
    """The saddle->max graph and each minimum's basin cycle travel in the file.

    Basin boundaries are cycles in the connection graph, so a saved observation
    that renders them must CARRY the graph: toggles that draw nothing were
    undiagnosable from a file that recorded neither the arcs nor the cycles.
    """
    graph = {
        "SAD_1": [
            {
                "max_id": "MAX_1",
                "branch_index": 0,
                "status": "connected",
                "verified": True,
            }
        ]
    }
    basins = {
        "MIN_1": {
            "minimum_id": "MIN_1",
            "n_boundary_arcs": 1,
            "boundary_arcs": [
                {"saddle_id": "SAD_1", "branch_index": 0, "max_id": "MAX_1"}
            ],
            "boundary_saddles": ["SAD_1"],
            "boundary_maxima": ["MAX_1"],
        }
    }
    payload = _export(
        connection_graph=graph,
        minimum_basins=basins,
        max_connections_list=[{"saddle_id": "SAD_1", "max_id": "MAX_1"}],
        basin_centers_list=[{"id": "MIN_1", "polarity": "minimum"}],
    )

    metrics = payload["derived_metrics"]
    assert metrics["connection_graph"] == graph
    assert metrics["minimum_basins"] == basins
    assert metrics["max_connections_list"] == [
        {"saddle_id": "SAD_1", "max_id": "MAX_1"}
    ]
    assert metrics["basin_centers_list"] == [{"id": "MIN_1", "polarity": "minimum"}]
    # A v9 file loads, and the sections pass through untouched (metrics are
    # outputs: the loader never feeds them back into the pipeline).
    loaded = load_params_from_dict(payload)
    assert loaded["derived_metrics"]["minimum_basins"] == basins
    # schema_version is a top-level key of the exported payload; the restored
    # params dict carries sections, not the version (the loader consumed it).
    assert payload["schema_version"] == PARAMS_SCHEMA_VERSION


def test_selection_records_the_minimum_end() -> None:
    """Which minimum's basin was on screen is part of the observation."""
    payload = _export(selected_minimum_id="MIN_5011")

    assert payload["selection"]["selected_minimum_id"] == "MIN_5011"
    assert (
        load_params_from_dict(payload)["selection"]["selected_minimum_id"] == "MIN_5011"
    )


def test_a_v8_file_loads_without_the_basin_sections() -> None:
    """Schema 9 adds the basin exports; a v8 file has no graph to restore.

    v8 is listed as legacy: its controls come from the defaults, and the
    derived_metrics section simply has no basin keys -- the absence is the
    honest record of a snapshot taken before the topology was exportable.
    """
    payload = _export(show_all_minimum_basins=True)
    payload["schema_version"] = 8
    for key in (
        "max_connections_list",
        "basin_centers_list",
        "connection_graph",
        "minimum_basins",
    ):
        payload["derived_metrics"].pop(key)
    payload["selection"].pop("selected_minimum_id")

    params = load_params_from_dict(payload)

    assert params["show_all_minimum_basins"] is True
    assert "minimum_basins" not in params["derived_metrics"]
    assert "selected_minimum_id" not in params["selection"]


#: One descent row in the exact shape min_connection_to_state_dict writes --
#: the basin v10 adjacency as it crosses the file boundary, nulls included
#: (min_id None means "drained nowhere", a stored value, not corruption).
DESCENT_ROW: dict[str, Any] = {
    "saddle_id": "SAD_1",
    "branch_index": 0,
    "min_id": "MIN_1",
    "status": "connected",
    "direction_mode": "port_tangent",
    "cross_track_deg": 0.0,
    "along_track_deg": 25.0,
    "separation_deg": 30.0,
    "arc_points": [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]],
    "saddle_value": 0.5,
    "min_value": 0.0003,
    "verified": True,
    "blocker_id": None,
    "blocker_polarity": None,
    "method": "geodesic",
    "failure_gate": None,
    "stall_point": None,
    "transited_ids": [],
    "completed_leg_deg": None,
}


def test_v10_export_carries_the_descent_table() -> None:
    """basin v10: the drain table is the adjacency; the file must carry it.

    A v9 file recorded the arcs and rebuilt the ring from proximity -- the rule
    that saturated. The rows cross the boundary verbatim here; their field-for-
    field rehydration is pinned in test_basin_boundary.py (the v9 None-safety
    bug class included).
    """
    stats = {
        "n_branches": 2,
        "n_connected": 1,
        "n_occluded": 1,
        "n_no_target": 0,
        "n_gradient": 0,
    }
    payload = _export(
        min_connections_list=[DESCENT_ROW], descent_connection_stats=stats
    )

    metrics = payload["derived_metrics"]
    assert metrics["min_connections_list"] == [DESCENT_ROW]
    assert metrics["descent_connection_stats"] == stats
    assert payload["schema_version"] == PARAMS_SCHEMA_VERSION
    loaded = load_params_from_dict(json.loads(json.dumps(payload)))
    assert loaded["derived_metrics"]["min_connections_list"] == [DESCENT_ROW]


def test_v11_export_carries_the_maximum_basin_group() -> None:
    """basin v11: the hill side's ring becomes citable.

    The arcs a group drew, the centres on screen, the shared classification, and
    the selected maximum. v10 recorded `selected_minimum_id` and never the
    maximum's id, so a snapshot of a maximum's basin boundary named the valley
    centre -- the asymmetry this pins shut from the file side.
    """
    stats = {
        "minimum": {"status": "bounded", "n_rings": 1},
        "maximum": {
            "status": "bounded",
            "n_rings": 2,
            "min_separation_deg": 24.8,
            "ring_gate_deg": 0.5,
        },
    }
    payload = _export(
        max_basin_arcs=[{"arc_kind": "ring", "endpoint_id": "MAX_1"}],
        basin_group_stats=stats,
        selected_maximum_id="MAX_7",
    )
    assert payload["schema_version"] == PARAMS_SCHEMA_VERSION
    assert payload["derived_metrics"]["max_basin_arcs"] == [
        {"arc_kind": "ring", "endpoint_id": "MAX_1"}
    ]
    assert payload["derived_metrics"]["basin_group_stats"]["maximum"]["n_rings"] == 2
    loaded = load_params_from_dict(payload)
    assert (
        loaded["derived_metrics"]["max_basin_arcs"]
        == payload["derived_metrics"]["max_basin_arcs"]
    )
    assert loaded["selection"]["selected_maximum_id"] == "MAX_7"


def test_a_v10_snapshot_loads_and_its_new_toggles_fill_off() -> None:
    """The v10 incident was rings appearing unasked.

    A v10 file says nothing about the maximum group, and "nothing" must read as
    both switches off. The metrics v11 adds are ABSENT, not empty: an empty
    `max_basin_arcs` would claim the group was computed and drew nothing, which is
    a different statement about the past than "this file predates the group".
    """
    payload = _export()
    payload["schema_version"] = 10
    for key in (
        "min_basin_arcs",
        "max_basin_arcs",
        "active_min_basins",
        "active_max_basins",
        "basin_group_stats",
        "maximum_basins",
    ):
        payload["derived_metrics"].pop(key, None)
    payload["selection"].pop("selected_maximum_id", None)

    params = load_params_from_dict(payload)
    assert params["show_basin_for_selected_maximum"] is False
    assert params["show_all_maximum_basins"] is False
    assert "max_basin_arcs" not in params["derived_metrics"]
    # The v10 replay wrote no `maximum_basins` key at all. Its absence is the
    # honest record; `minimum_basins` is present because v10 computed it.
    assert "maximum_basins" not in params["derived_metrics"]
    assert "minimum_basins" in params["derived_metrics"]
    assert "selected_maximum_id" not in params["selection"]


def test_a_v9_file_loads_without_the_descent_table() -> None:
    """v10 adds the descent export; v9 is legacy: no drain table, honest absence.

    The replay of a v9 file reports its basins as un-derivable-by-v10: the
    adjacency was never recorded, and proximity -- what the old rule used -- is
    exactly what v10 rejected. The loader must not invent it.
    """
    payload = _export(show_all_minimum_basins=True)
    payload["schema_version"] = 9
    for key in ("min_connections_list", "descent_connection_stats"):
        payload["derived_metrics"].pop(key)

    params = load_params_from_dict(payload)

    assert params["show_all_minimum_basins"] is True
    assert "min_connections_list" not in params["derived_metrics"]


def test_gradification_is_recorded_in_the_snapshot() -> None:
    """What the field answered about the gold arcs travels with the switch.

    ``probe_ridge_points`` shipped recording only the REQUEST; the same trap is open
    here. The bend is a measurement of the field -- and the RESIDUAL is the number a
    later low-order representation (method 3) will be scored against -- so the
    counters are the point of saving, not the slider position.
    """
    counters = {
        "n_arcs": 12,
        "n_gradified": 11,
        "n_all_refused": 1,
        "n_nodes": 240,
        "n_moved": 190,
        "n_carried": 50,
        "n_pinned_nodes": 44,
        "median_offset_pitch": 0.31,
        "max_offset_pitch": 0.62,
        "residual_median_pitch": 0.04,
    }
    stats = make_arc_gradify_stats(counters, on=True)
    # The viewer writes the rule's summary TWICE: as the metric `arc_gradify_stats`
    # (the switch's readout, with the measurement's `descent`), and inside
    # `connection_stats`, bound to the records it describes. The fixture reproduces
    # that shape so the save path is what is under test, not a hoped-for one.
    payload = _export(
        gradify_arcs=True,
        arc_gradify_nodes=24.0,
        arc_gradify_stats=stats,
        connection_stats={
            "n_branches": 40,
            "n_geodesic": 12,
            "n_gradient": 28,
            "n_transited": 0,
            "transited_regions": [],
            "arc_gradify_stats": stats,
        },
    )

    saved = payload["derived_metrics"]["arc_gradify_stats"]
    assert set(saved) == set(ARC_GRADIFY_STAT_KEYS)
    assert saved["on"] is True
    assert saved["n_arcs"] == 12
    assert saved["n_gradified"] == 11
    # The accounting identity, as saved: every placed node was either measured by
    # the field or inherited from a neighbour that was. A reader who cannot tell the
    # two apart is being sold interpolation as data.
    assert saved["n_moved"] + saved["n_carried"] == saved["n_nodes"]
    assert saved["residual_median_pitch"] == pytest.approx(0.04)
    assert saved["median_offset_pitch"] == pytest.approx(0.31)
    # The switch and the slider: the bool goes in `params.bools`, the slider in
    # `params.floats`, widened to float on the way out, matching VSlider's v-model.
    assert payload["params"]["bools"]["gradify_arcs"] is True
    assert payload["params"]["floats"]["arc_gradify_nodes"] == 24.0
    assert isinstance(payload["params"]["floats"]["arc_gradify_nodes"], float)
    # The rule's summary rides inside the table's stats as well, identical.
    assert payload["derived_metrics"]["connection_stats"]["arc_gradify_stats"] == saved

    # And it survives the round trip, which is what a diagnostic's reproduce check
    # compares.
    params = load_params_from_dict(payload)
    assert params["gradify_arcs"] is True
    assert params["arc_gradify_nodes"] == pytest.approx(24.0)
    assert params["derived_metrics"]["arc_gradify_stats"] == saved
    assert params["derived_metrics"]["connection_stats"]["arc_gradify_stats"] == saved


def test_a_v11_file_loads_with_gradification_off_and_its_metrics_absent() -> None:
    """v12 adds the arc bend; a v11 file says nothing about it.

    Absence is the honest record. An ``arc_gradify_stats`` of zeroes would claim the
    rule RAN and the field let nothing bend, which is a statement about the field
    that this file's author never made. The controls fill at their defaults, which is
    what a pre-v12 viewer's screen actually looked like: every gold arc straight.
    """
    payload = _export()
    payload["schema_version"] = 11
    payload["derived_metrics"].pop("arc_gradify_stats")
    # A v11 `connection_stats` carries no nested summary either. The export writes
    # the whole dict it was handed, so the FAKE is what must represent the old
    # screen; this asserts the loader does not invent the key, on either path.
    payload["derived_metrics"]["connection_stats"].pop("arc_gradify_stats", None)

    params = load_params_from_dict(payload)

    assert params["gradify_arcs"] is False
    assert params["arc_gradify_nodes"] == DEFAULT_UI_STATE["arc_gradify_nodes"]
    assert "arc_gradify_stats" not in params["derived_metrics"]
    assert "arc_gradify_stats" not in params["derived_metrics"]["connection_stats"]


def test_traced_connectors_are_recorded_in_the_snapshot() -> None:
    """The trace's verdict travels with the switch, and so does its disagreement.

    This is the same trap ``test_gradification_is_recorded_in_the_snapshot`` closes
    for the bend: a switch records the REQUEST, but what an operator needs to
    reproduce an observation is the field's ANSWER. For a trace that answer is
    ``n_ray_disagrees`` -- the branches whose traced path arrived somewhere the
    straight ray did not predict. Zero there means the great circles were honest;
    a large value means the basin adjacency the snapshot recorded was rewritten by
    the field.
    """
    ascent = {
        "n_branches": 40,
        "n_traced": 38,
        "n_trace_arrived": 30,
        "n_trace_stalled": 4,
        "n_trace_budget": 2,
        "n_trace_no_start": 1,
        "n_trace_unreachable": 1,
        "n_trace_unconfirmed": 0,
        "n_ray_disagrees": 3,
    }
    descent = {
        "n_branches": 18,
        "n_traced": 18,
        "n_trace_arrived": 16,
        "n_trace_stalled": 1,
        "n_trace_budget": 0,
        "n_trace_no_start": 1,
        "n_trace_unreachable": 0,
        "n_trace_unconfirmed": 0,
        "n_ray_disagrees": 5,
    }
    stats = make_trace_connector_stats(ascent, on=True)
    stats["descent"] = make_trace_connector_stats(descent, on=True)

    payload = _export(trace_connectors=True, trace_connector_stats=stats)

    saved = payload["derived_metrics"]["trace_connector_stats"]
    assert set(saved) == set(TRACE_CONNECTOR_STAT_KEYS)
    assert saved["on"] is True
    assert saved["n_branches"] == 40
    assert saved["n_traced"] == 38
    assert saved["n_trace_arrived"] == 30
    assert saved["n_ray_disagrees"] == 3
    # The accounting identity: every traced branch ended in exactly one verdict, so
    # the verdict counters sum to the traced count. A reader who cannot tell which
    # bucket a branch fell into is being sold a summary, not a measurement.
    assert (
        saved["n_trace_arrived"]
        + saved["n_trace_stalled"]
        + saved["n_trace_budget"]
        + saved["n_trace_no_start"]
        + saved["n_trace_unreachable"]
        + saved["n_trace_unconfirmed"]
        == saved["n_traced"]
    )
    # The descent rides nested, normalised to the same shape as its ascent.
    assert saved["descent"]["on"] is True
    assert saved["descent"]["n_branches"] == 18
    assert saved["descent"]["n_ray_disagrees"] == 5
    # The switch is a rebuild trigger, so it is a bool in `params.bools`.
    assert payload["params"]["bools"]["trace_connectors"] is True

    # And it survives the round trip, which is what a diagnostic's reproduce check
    # compares.
    params = load_params_from_dict(payload)
    assert params["trace_connectors"] is True
    assert params["derived_metrics"]["trace_connector_stats"] == saved


def test_a_v12_file_loads_with_tracing_off_and_its_metrics_absent() -> None:
    """v13 adds the traced connectors; a v12 file says nothing about them.

    Absence is the honest record, exactly as it is for the v12 bend: a
    ``trace_connector_stats`` of zeroes would claim the trace RAN and every branch
    agreed with its ray, which is a statement about the field that this file's
    author never made. The control fills at False, which is what a pre-v13 viewer's
    screen actually looked like -- every connector a great circle.
    """
    payload = _export()
    payload["schema_version"] = 12
    payload["derived_metrics"].pop("trace_connector_stats")
    # A v12 `connection_stats` carries no nested summary either; the export writes
    # the dict it was handed, so the FAKE is what represents the old screen.
    payload["derived_metrics"]["connection_stats"].pop("trace_connector_stats", None)

    params = load_params_from_dict(payload)

    assert params["trace_connectors"] is False
    assert "trace_connector_stats" not in params["derived_metrics"]
    assert "trace_connector_stats" not in params["derived_metrics"]["connection_stats"]


def test_a_v19_snapshot_round_trips_through_the_loader() -> None:
    """The raw v21 settings/input/output payload loads without manual rewriting."""
    payload = save_params_to_dict(
        _make_state(k_pitch=1.5),
        plt_path="ethene4.plt",
        atom_info=ATOM_INFO,
        atom_num=1,
    )
    assert payload["schema_version"] == PARAMS_SCHEMA_VERSION
    assert set(payload) >= {"settings", "input", "output"}

    params = load_params_from_dict(json.loads(json.dumps(payload)))

    assert params["k_pitch"] == pytest.approx(1.5)
    assert params["context"]["atom_name"] == "C1"
    assert params["derived_metrics"]["morse_counts"]["euler"] == 2
    assert params["selection"]["selected_cp_id"] == "SAD_42"


def test_a_v18_snapshot_still_loads_as_legacy() -> None:
    """v18's flat params/context/derived_metrics layout is admitted as legacy."""
    assert PARAMS_SCHEMA_VERSION == 21
    assert 18 in PARAM_LEGACY_SCHEMA_VERSIONS
    v19 = save_params_to_dict(
        _make_state(k_pitch=2.5),
        plt_path="ethene4.plt",
        atom_info=ATOM_INFO,
        atom_num=1,
    )
    v18 = normalize_payload_sections(v19)
    v18["schema_version"] = 18

    params = load_params_from_dict(json.loads(json.dumps(v18)))

    assert params["k_pitch"] == pytest.approx(2.5)
    assert params["context"]["atom_name"] == "C1"
    assert params["derived_metrics"]["morse_counts"]["euler"] == 2


def test_normalize_is_a_noop_for_flat_payloads() -> None:
    """A v18 payload has no settings section, so normalization passes it through."""
    flat = {"schema_version": 18, "params": {}, "context": {}}
    assert normalize_payload_sections(flat) is flat
