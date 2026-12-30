"""Unit tests for the diagnose_params headless analysis runner.

Covers the pure, UI-free pieces of ``gba_topology2/diagnose_params.py``:
1. ``diff_leaf`` / ``diff_metrics`` -- the reproduce-check comparison,
   including float tolerance, bool strictness, list leaves, and the
   skip-missing-keys rule that makes --only stops comparable.
2. ``apply_overrides`` -- typed key=value overrides for sweeps.
3. ``run_stages`` -- stage ordering, --only early stop, and the morse-first
   guard.
4. The Step 3 max-connections card -- ``connection_ridge_details`` /
   ``summarize_ridge_postpass`` (the two ridge switches' per-connector output) and
   ``stage_probe`` (CP probing, which changes no geometry and so is invisible to
   every other metric).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData

from gba_topology2 import diagnose_params
from gba_topology2.diagnose_params import (
    STAGES,
    MaxConnection,
    MetricDiff,
    RunContext,
    apply_overrides,
    computed_metrics,
    connection_ridge_details,
    diff_leaf,
    diff_metrics,
    dump_results,
    is_memory_payload,
    parse_entry_selector,
    replay_memory_entries,
    run_stages,
    select_memory_entries,
    stage_connect,
    stage_minimum_basins,
    stage_probe,
    stage_refine,
    stage_vertices,
    summarize_ridge_postpass,
)
from gba_topology2.src.basin_boundary import (
    MinimumBasin,
    build_connection_graph,
    find_maximum_basins,
    serialize_connection_graph,
    serialize_maximum_basins,
)
from gba_topology2.src.point_locator import make_kdtree_nearest_finder
from gba_topology2.src.sphere_frame import angular_distance, unit


def _poly_from_points(pts: np.ndarray) -> vtkPolyData:
    """Wrap an (N, 3) array as a point-only vtkPolyData for the locator."""
    vp = vtkPoints()
    for p in pts:
        vp.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
    poly = vtkPolyData()
    poly.SetPoints(vp)
    return poly


def _make_ctx(**overrides: Any) -> RunContext:
    """Build a minimal RunContext on a tiny octahedron sphere mesh.

    Args:
        overrides: params keys to override on top of the defaults.

    Returns:
        A RunContext whose morse stage can run on the octahedron with an
        f_vals field chosen to yield a valid chi = 2 Morse function.
    """
    pts = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int32,
    )
    params: dict[str, Any] = {
        "k_pitch": 2.0,
        "aggregate_strings": False,
        "k_bridge": 3.0,
        "cat_barrier_tol": 0.005,
        "cat_angular_tol_mult": 4.0,
        "reduce_catastrophes": False,
        "reduce_multi_clusters": False,
        "nudge_cp_positions": False,
        "perfect_port_angles": False,
        "nudge_max_pitch": 1.5,
        "refine_ridge_paths": False,
        "selected_field": "V (condensed)",
    }
    params.update(overrides)
    # Quadrupole field f = x^2 - y^2: the detector's own reference case yields
    # 2 maxima (v0, v1), 2 minima (v2, v3) and 2 simple saddles (v4, v5), so
    # chi = 2 and the saddle-consuming stages have exact expected counts.
    f_vals = pts[:, 0] ** 2 - pts[:, 1] ** 2
    return RunContext(
        params=params,
        plt_path="synthetic.plt",
        atom_num=1,
        field_name="V (condensed)",
        center=(0.0, 0.0, 0.0),
        pts=pts,
        triangles=triangles,
        f_vals=f_vals,
        sphere_radius=1.0,
        delta_theta_rad=math.pi / 2.0,
        geom_info={"num_vertices": 6, "mesh_pitch_deg": 90.0},
        locator=make_kdtree_nearest_finder(_poly_from_points(pts)),
    )


class TestDiffLeaf:
    """Scalar leaf comparison semantics."""

    def test_bools_compare_strictly(self) -> None:
        assert diff_leaf(True, True, 1e-6)
        assert not diff_leaf(True, 1, 1e-6)
        assert not diff_leaf(1, True, 1e-6)

    def test_ints_and_floats_use_tolerance(self) -> None:
        assert diff_leaf(2, 2.0, 1e-6)
        assert diff_leaf(1.0, 1.0 + 1e-12, 1e-6)
        assert not diff_leaf(2, 3, 1e-6)

    def test_strings_compare_by_equality(self) -> None:
        assert diff_leaf("metadata", "metadata", 1e-6)
        assert not diff_leaf("metadata", "fitted", 1e-6)

    def test_mixed_types_are_not_equal(self) -> None:
        assert not diff_leaf("2", 2, 1e-6)


class TestDiffMetrics:
    """Recursive metric comparison against the saved derived_metrics."""

    def test_matching_nested_dicts_all_pass(self) -> None:
        saved = {"morse_counts": {"minima": 6, "euler": 2, "valid": True}}
        computed = {"morse_counts": {"minima": 6, "euler": 2, "valid": True}}

        diffs = diff_metrics(saved, computed)

        assert len(diffs) == 3
        assert all(d.matches for d in diffs)

    def test_drift_is_isolated_to_the_drifting_leaf(self) -> None:
        saved = {"morse_counts": {"minima": 6, "maxima": 8}}
        computed = {"morse_counts": {"minima": 6, "maxima": 7}}

        diffs = diff_metrics(saved, computed)
        drift = [d for d in diffs if not d.matches]

        assert [d.path for d in drift] == ["morse_counts.maxima"]
        assert drift[0].saved == 8
        assert drift[0].computed == 7

    def test_missing_computed_section_is_skipped(self) -> None:
        """An early --only stop leaves later sections uncomputed: skip them."""
        saved = {
            "morse_counts": {"minima": 6},
            "launch_stats": {"n_saddles_seeded": 12},
        }
        computed = {"morse_counts": {"minima": 6}}

        diffs = diff_metrics(saved, computed)

        assert [d.path for d in diffs] == ["morse_counts.minima"]
        assert diffs[0].matches

    def test_list_leaf_compares_elementwise(self) -> None:
        saved = {"geom_info": {"center": [1.0, 2.0, 3.0]}}
        same = {"geom_info": {"center": [1.0, 2.0, 3.0]}}
        moved = {"geom_info": {"center": [1.0, 2.0, -3.0]}}
        short = {"geom_info": {"center": [1.0, 2.0]}}

        assert diff_metrics(saved, same)[0].matches
        assert not diff_metrics(saved, moved)[0].matches
        assert not diff_metrics(saved, short)[0].matches

    def test_dict_vs_scalar_shape_mismatch_is_drift(self) -> None:
        saved = {"morse_counts": {"minima": 6}}
        computed = {"morse_counts": 6}

        diffs = diff_metrics(saved, computed)

        assert len(diffs) == 1
        assert not diffs[0].matches

    def test_empty_saved_yields_no_diffs(self) -> None:
        assert diff_metrics({}, {"geom_info": {"num_vertices": 6}}) == []

    def test_diff_is_immutable(self) -> None:
        """MetricDiff is frozen: assignment is rejected, not silently accepted."""
        import dataclasses

        d = MetricDiff(path="a", saved=1, computed=2, matches=False)
        with pytest.raises(dataclasses.FrozenInstanceError):
            d.path = "b"  # type: ignore[misc]

    def test_diff_fields_are_ordered_for_reporting(self) -> None:
        """Reports index by dotted path, so the field order is contractual."""
        import dataclasses

        names = [f.name for f in dataclasses.fields(MetricDiff)]
        assert names == ["path", "saved", "computed", "matches"]


class TestApplyOverrides:
    """Typed key=value overrides used for parameter sweeps."""

    def test_float_override(self) -> None:
        params: dict[str, Any] = {"k_pitch": 2.0}
        apply_overrides(params, ["k_pitch=3.5"])
        assert params["k_pitch"] == 3.5

    def test_bool_override_accepts_true_false_case_insensitive(self) -> None:
        params: dict[str, Any] = {"reduce_catastrophes": False}
        apply_overrides(params, ["reduce_catastrophes=TRUE"])
        assert params["reduce_catastrophes"] is True

    def test_string_override_for_selected_field(self) -> None:
        params: dict[str, Any] = {"selected_field": "V (condensed)"}
        apply_overrides(params, ["selected_field=ELF (condensed)"])
        assert params["selected_field"] == "ELF (condensed)"

    def test_bool_override_rejects_numbers(self) -> None:
        params: dict[str, Any] = {"show_rings": True}
        with pytest.raises(ValueError, match="true/false"):
            apply_overrides(params, ["show_rings=1"])

    def test_float_override_rejects_words(self) -> None:
        params: dict[str, Any] = {"k_pitch": 2.0}
        with pytest.raises(ValueError, match="number"):
            apply_overrides(params, ["k_pitch=wide"])

    def test_unknown_key_raises_keyerror(self) -> None:
        with pytest.raises(KeyError, match="not_a_control"):
            apply_overrides({}, ["not_a_control=1"])

    def test_missing_equals_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="key=value"):
            apply_overrides({}, ["k_pitch"])


class TestRunStages:
    """Stage ordering, early stop, and the morse-first guard."""

    def test_stage_order_matches_viewer_pipeline(self) -> None:
        names = [name for name, _ in STAGES]
        assert names == [
            "geometry",
            "morse",
            "clusters",
            "bridge",
            "units",
            "catastrophes",
            # Neutral pairing runs after catastrophe claims so a pair can never
            # include a claimed origin, and before ports/reduction so the
            # annihilated unit is visible to Step 6.
            "neutral_pairs",
            # Local combines are the operator's manual layer: they fuse
            # designated units into LC# unions and must run after the automatic
            # units/neutral pairing, before Step 6 consumes the unit list.
            "local_overrides",
            "ports",
            "reduction",
            # Local CP moves are applied to copies AFTER automatic reduction,
            # before the basin-boundary consumers (basins, launch, connect),
            # so the automatic clustering/units never see a manual position.
            "local_moves",
            "basins",
            "launch",
            "connect",
            # Basin Step 4 reads the pool the connect stage filled, and needs
            # nothing else; it sits before the basin stages because it consumes
            # no basin output.
            "vertices",
            # Basin Step 4's refinement consumes the vertex table, so it follows it
            # directly -- the same order the viewer's card puts them in.
            "refine",
            # Minimum basins are computed from the connections topology.
            "minimum_basins",
            # Basin integration: runs after minimum_basins so both caches are
            # populated; produces per-basin field integrals for all 7 basins.
            "stage_integrate",
            # Basin integration CSV export: consumes the stage_integrate results
            # and the full-sphere totals, so it follows it directly.
            "export_integrations",
            # The probe runs last: it measures the traced ascent, which only exists
            # once the connect stage has produced it. In the viewer the same order
            # holds -- the probe lives in _emit_max_arcs, after the post-pass.
            "probe",
        ]

    def test_geometry_only_stop_runs_single_stage(self) -> None:
        ctx = _make_ctx()
        results = run_stages(ctx, stop_after="geometry")

        assert [name for name, _ in results] == ["geometry"]
        assert results[0][1]["num_vertices"] == 6
        assert ctx.morse is None

    def test_morse_stage_populates_counts(self) -> None:
        ctx = _make_ctx()
        results = dict(run_stages(ctx, stop_after="morse"))

        assert ctx.morse is not None
        assert results["morse"] == {
            "minima": 2,
            "maxima": 2,
            "saddles": 2,
            "euler": 2,
            "valid": True,
        }

    def test_full_run_on_octahedron_preserves_euler(self) -> None:
        """Quadrupole octahedron: 2 Max + 2 Min + 2 Sad, chi = 2 end to end.

        k_pitch=2.0 on a 90-degree mesh pitch merges all six CPs into one
        unit, so with reduction off every glyph stays visible and the
        displayed index sum must still equal 2.
        """
        ctx = _make_ctx()
        results = run_stages(ctx)

        by_name = dict(results)
        assert by_name["morse"]["euler"] == 2
        assert by_name["clusters"]["index_sum"] == 2
        assert by_name["units"]["n_units"] == 1
        assert by_name["reduction"]["display_counts"]["euler"] == 2
        assert by_name["basins"]["n_basin_centers"] == 4
        assert by_name["launch"]["n_saddles_seeded"] == 2

    def test_neutral_pairs_stage_is_off_by_default(self) -> None:
        """The stage reports zero pairs and leaves the units untouched when off."""
        ctx = _make_ctx()
        results = run_stages(ctx, stop_after="neutral_pairs")
        by_name = dict(results)
        assert by_name["neutral_pairs"]["n_neutral_pairs"] == 0
        assert ctx.neutral_pairs == []
        # The reduction stage reports the same count in its stats block.
        ctx2 = _make_ctx()
        by_name2 = dict(run_stages(ctx2, stop_after="reduction"))
        assert by_name2["reduction"]["n_neutral_pairs"] == 0

    def test_neutral_pairs_stage_runs_after_catastrophes(self) -> None:
        """The stage must see the catastrophe claims, so it follows them."""
        names = [name for name, _ in STAGES]
        assert names.index("neutral_pairs") > names.index("catastrophes")
        assert names.index("neutral_pairs") < names.index("reduction")

    def test_local_overrides_stage_is_off_by_default(self) -> None:
        """With no override specs the stage reports nothing and leaves units alone."""
        ctx = _make_ctx(k_pitch=0.5)
        by_name = dict(run_stages(ctx, stop_after="local_overrides"))
        assert by_name["local_overrides"] == {"n_local_combines": 0, "combines": []}
        assert ctx.local_combines == []
        assert len(ctx.units) == 6

    def test_local_combine_stage_fuses_designated_units(self) -> None:
        """A local combine replaces the designated units with one LC# union."""
        ctx = _make_ctx(k_pitch=0.5)
        ctx.local_overrides = {
            "combines": [{"id": "LC1", "unit_ids": ["MC1", "MC3"]}],
            "moves": [],
        }
        by_name = dict(run_stages(ctx, stop_after="local_overrides"))
        assert by_name["local_overrides"]["n_local_combines"] == 1
        assert [u.unit_id for u in ctx.units] == [
            "LC1",
            "MC2",
            "MC4",
            "MC5",
            "MC6",
        ]
        assert ctx.units[0].local_euler_index == 2
        # The spec is reported with its warning because chi = +2.
        spec = by_name["local_overrides"]["combines"][0]
        assert spec["applied"] is True
        assert "net index +2" in spec["warning"]

    def test_local_combine_collapses_without_reduce_multi_clusters(self) -> None:
        """A local combine is the operator's judgement, so it collapses regardless."""
        ctx = _make_ctx(k_pitch=0.5)
        ctx.local_overrides = {
            "combines": [{"id": "LC1", "unit_ids": ["MC1", "MC3"]}],
            "moves": [],
        }
        by_name = dict(run_stages(ctx, stop_after="reduction"))
        assert by_name["reduction"]["n_local_combines"] == 1
        assert by_name["reduction"]["n_clusters_irreducible"] == 1
        assert ctx.units[0].unit_id == "LC1"

    def test_local_raw_move_reaches_basin_centers(self) -> None:
        """A raw-CP move is applied after reduction and reaches basin centers."""
        ctx = _make_ctx(k_pitch=0.5)
        ctx.local_overrides = {
            "combines": [],
            "moves": [{"target_id": "MAX_0", "position": [0.0, 0.0, 1.0]}],
        }
        run_stages(ctx, stop_after="basins")
        max_zero = next(b for b in ctx.basin_centers if b.center_id == "MAX_0")
        assert max_zero.position == pytest.approx((0.0, 0.0, 1.0))

    def test_local_move_does_not_change_automatic_units(self) -> None:
        """A move is applied after reduction, so automatic units are untouched."""
        ctx = _make_ctx(k_pitch=0.5)
        run_stages(ctx, stop_after="reduction")
        auto_units = [(u.unit_id, u.centroid) for u in ctx.units]

        ctx2 = _make_ctx(k_pitch=0.5)
        ctx2.local_overrides = {
            "combines": [],
            "moves": [{"target_id": "MAX_0", "position": [0.0, 0.0, 1.0]}],
        }
        run_stages(ctx2, stop_after="local_moves")
        assert [(u.unit_id, u.centroid) for u in ctx2.units] == auto_units

    def test_local_effective_move_changes_displayed_position(self) -> None:
        """A move on an effective CP changes its position after automatic reduction."""
        ctx = _make_ctx(k_pitch=0.5)
        ctx.local_overrides = {
            "combines": [{"id": "LC1", "unit_ids": ["MC1", "MC3", "MC5"]}],
            "moves": [{"target_id": "E-MIN_LC1", "position": [0.0, 0.0, 1.0]}],
        }
        by_name = dict(run_stages(ctx, stop_after="local_moves"))
        assert ctx.effective_cps
        eff = next(e for e in ctx.effective_cps if e["id_label"] == "E-MIN_LC1")
        assert eff["type"] == "E-MIN"
        assert eff["moved_locally"] is True
        assert eff["position"] == pytest.approx([0.0, 0.0, 1.0])
        assert by_name["reduction"]["n_local_combines"] == 1
        assert by_name["reduction"]["n_local_moves"] == 1
        assert by_name["local_moves"]["n_local_moves"] == 1

    def test_connect_stage_populates_connection_table(self) -> None:
        """The connect stage runs last and fills the Step 3 context fields.

        On the quadrupole octahedron the two saddles (poles) each launch ascent
        branches toward the equatorial maxima, so a full run must produce a
        non-empty connection table whose counters agree with the records.
        """
        ctx = _make_ctx()
        by_name = dict(run_stages(ctx))

        assert "connect" in by_name
        assert len(ctx.connections) == by_name["connect"]["n_branches"]
        # The stage summary is the viewer's aggregate stats PLUS the card's ridge
        # footer. ``connection_stats`` itself stays exactly the viewer's state key,
        # so the reproduce check compares like for like.
        assert by_name["connect"] == {
            **ctx.connection_stats,
            **summarize_ridge_postpass(ctx.connections),
            # The gradification's summary rides in the stage output too, under the
            # name the export writes: a saved arc_gradify_stats must be reproducible.
            "arc_gradify_stats": ctx.arc_gradify_stats,
            # Same rule for the traced connectors: the stage output carries the
            # viewer's key so a saved trace_connector_stats is diffable.
            "trace_connector_stats": ctx.trace_connector_stats,
        }
        # Every record is one of the three verdicts, and the summary counts agree.
        assert all(
            c.status in ("connected", "occluded", "no_target") for c in ctx.connections
        )
        n_connected = sum(1 for c in ctx.connections if c.status == "connected")
        assert n_connected == by_name["connect"]["n_connected"]
        # The pool carries the visible saddles, not just the extrema: that is what
        # lets a branch be occluded. On the octahedron the 2 saddles are in it.
        assert any(t.polarity == "saddle" for t in ctx.connection_pool)
        # Arc points, when present, sit on the unit sphere (center is origin).
        for c in ctx.connections:
            for p in c.arc_points:
                assert float(np.linalg.norm(p)) == pytest.approx(1.0, rel=1e-9)

    def test_connect_requires_morse_first(self) -> None:
        """The connect stage needs the morse saddles to build the occlusion pool."""
        ctx = _make_ctx()
        # No prior stages: the pool is built from the Morse saddles, so connect
        # fails loudly rather than silently scoring against an empty pool.
        with pytest.raises(RuntimeError, match="morse"):
            stage_connect(ctx)

    def test_unknown_stop_stage_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown stage"):
            run_stages(_make_ctx(), stop_after="teleport")

    def test_reduction_requires_morse_stage(self) -> None:
        """Calling a consumer stage directly without morse fails loudly."""
        from gba_topology2.diagnose_params import stage_reduction

        ctx = _make_ctx()
        with pytest.raises(RuntimeError, match="morse"):
            stage_reduction(ctx)

    def test_display_counts_include_effective_cps(self) -> None:
        """Displayed counts must include the effective CPs, not just raw ones.

        Regression guard: the viewer's glyph bookkeeping adds one glyph per
        effective CP (E-MAX -> maxima, E-SAD -> saddles) on top of the
        visible raw CPs. Counting only the raw CPs under-reports both the
        glyph counts and the index sum, and the reproduce check then reports
        drift that is an artefact of the runner rather than of the data.
        """
        from gba_topology2.diagnose_params import stage_reduction  # noqa: F401

        ctx = _make_ctx(reduce_multi_clusters=True)
        run_stages(ctx, stop_after="reduction")

        n_eff_max = sum(1 for e in ctx.effective_cps if e["type"] == "E-MAX")
        n_eff_min = sum(1 for e in ctx.effective_cps if e["type"] == "E-MIN")
        n_eff_sad = sum(1 for e in ctx.effective_cps if e["type"] == "E-SAD")

        raw_max = sum(
            1
            for m in ctx.require_morse().maxima
            if m.vertex_id not in ctx.hidden_vertex_ids
        )
        raw_min = sum(
            1
            for m in ctx.require_morse().minima
            if m.vertex_id not in ctx.hidden_vertex_ids
        )
        raw_sad = sum(
            1
            for m in ctx.require_morse().saddles
            if m.vertex_id not in ctx.hidden_vertex_ids
        )

        assert ctx.display_counts["maxima"] == raw_max + n_eff_max
        assert ctx.display_counts["minima"] == raw_min + n_eff_min
        assert ctx.display_counts["saddles"] == raw_sad + n_eff_sad
        # The index sum must survive the collapse: chi is preserved.
        assert ctx.display_counts["euler"] == 2

    def test_display_counts_match_with_reduction_off(self) -> None:
        """With reduction off there are no effective CPs, so counts are raw."""
        ctx = _make_ctx()
        results = dict(run_stages(ctx, stop_after="reduction"))

        assert ctx.effective_cps == []
        assert results["reduction"]["display_counts"] == {
            "minima": 2,
            "maxima": 2,
            "saddles": 2,
            "euler": 2,
            "valid": True,
        }


def _conn(**overrides: Any) -> MaxConnection:
    """Build one connector: saddle on +x, maximum on +z, a 3-point arc between.

    Args:
        overrides: ``MaxConnection`` fields to replace.

    Returns:
        A connector with every required field filled and the ridge post-pass
        fields at their defaults.
    """
    base: dict[str, Any] = {
        "saddle_id": "SAD_1",
        "branch_index": 0,
        "max_id": "MAX_1",
        "status": "connected",
        "direction_mode": "port_tangent",
        "cross_track_deg": 1.0,
        "along_track_deg": 2.0,
        "separation_deg": 3.0,
        "mutual": True,
        "arc_points": ((1.0, 0.0, 0.0), (0.7071, 0.0, 0.7071), (0.0, 0.0, 1.0)),
        "saddle_value": 0.0,
        "max_value": 1.0,
        "verified": True,
        "method": "gradient",
    }
    base.update(overrides)
    return MaxConnection(**base)


class TestConnectionRidgeDetails:
    """The per-connector record of the two ridge switches."""

    def test_rows_are_one_per_connector_in_table_order(self) -> None:
        conns = [_conn(saddle_id="SAD_1"), _conn(saddle_id="SAD_2", branch_index=3)]
        rows = connection_ridge_details(conns)
        assert [r["id"] for r in rows] == ["SAD_1#0", "SAD_2#3"]

    def test_carries_the_cards_fields(self) -> None:
        """Every field the card's row/footer shows must be in the record.

        The card reads these out of ``state.max_connections_list``; a replay that
        cannot report them cannot be compared against what was on screen.
        """
        row = connection_ridge_details(
            [_conn(refined=True, refine_max_shift_deg=1.5, n_nodes=9, n_runs=0)]
        )[0]
        for key in (
            "refined",
            "refine_max_shift_deg",
            "n_corners",
            "n_runs",
            "n_nodes",
            "total_turn_before_deg",
            "total_turn_after_deg",
        ):
            assert key in row, f"{key} missing from the per-connector record"
        assert row["refined"] is True
        assert row["n_nodes"] == 9

    def test_values_are_plain_python_for_json(self) -> None:
        """Numpy scalars in the record would make ``--out`` raise on dump."""
        row = connection_ridge_details([_conn(refined=True)])[0]
        assert all(type(v) in (bool, int, float, str, type(None)) for v in row.values())

    def test_untouched_connector_reads_zeroed(self) -> None:
        """Both switches off: the post-pass never ran, so every counter is 0."""
        assert summarize_ridge_postpass([_conn()]) == {
            "n_refined": 0,
            "n_coarse": 0,
            "n_smoothed": 0,
            "max_refine_shift_deg": 0.0,
            "n_curve_nodes": 0,
        }

    def test_coarse_and_smooth_signatures_are_separable(self) -> None:
        """The footer must distinguish the two switches, not just "something ran".

        Measured on the ethene3 atom-1 snapshot: coarse on gives
        ``n_refined=4, n_coarse=4, n_curve_nodes=38``; smooth on gives
        ``n_refined=3, n_coarse=0, n_curve_nodes=0``. ``refined`` alone cannot tell
        those apart, which is why ``n_nodes`` and ``n_runs`` are both recorded.
        """
        coarse = summarize_ridge_postpass([_conn(refined=True, n_nodes=9)])
        smooth = summarize_ridge_postpass([_conn(refined=True, n_runs=4)])
        assert coarse["n_coarse"] == 1 and coarse["n_smoothed"] == 0
        assert smooth["n_coarse"] == 0 and smooth["n_smoothed"] == 1
        assert coarse["n_curve_nodes"] == 9


class TestStageProbe:
    """``probe_ridge_points`` changes no geometry, so it needs its own stage.

    These tests set ``probe_all``: they ask WHICH connectors the measurement runs
    over and what it computes, and the full-field mode is the scope-free way to
    ask that. The display gates that pick the scope in a replay are
    :class:`TestProbeScope`.
    """

    def test_off_reports_zeroed_stats(self) -> None:
        """The default is off, and the stage must say so in the viewer's keys."""
        ctx = _make_ctx()
        ctx.traced_connections = [_conn()]
        ctx.probe_all = True
        stats = stage_probe(ctx)
        assert stats["on"] is False
        assert stats["n_connections"] == 0
        assert ctx.probe_details == []

    def test_stats_use_the_viewers_state_names(self) -> None:
        """Same names as ``state.ridge_probe_stats``, so the two are comparable."""
        ctx = _make_ctx(probe_ridge_points=True)
        ctx.probe_all = True
        ctx.traced_connections = [_conn()]
        stats = stage_probe(ctx)
        assert set(stats) >= {
            "on",
            "n_knots",
            "n_points",
            "n_refused",
            "median_offset_pitch",
        }

    def test_only_gradient_connectors_are_probed(self) -> None:
        """A geodesic ray is a great circle, not an ascent: no ridge to measure."""
        ctx = _make_ctx(probe_ridge_points=True)
        ctx.probe_all = True
        ctx.traced_connections = [
            _conn(saddle_id="SAD_1", method="gradient"),
            _conn(saddle_id="SAD_2", method="geodesic"),
        ]
        stats = stage_probe(ctx)
        assert stats["n_connections"] == 1
        assert [p["saddle_id"] for p in ctx.probe_details] == ["SAD_1"]

    def test_measures_the_traced_table_not_the_postpassed_one(self) -> None:
        """The probe measures the ASCENT, so it reads ``traced_connections``.

        This mirrors the viewer, which hands the probe
        ``runtime_traced_connections``: a smoothed record does not even carry the
        vertices the probe was sized for.
        """
        ctx = _make_ctx(probe_ridge_points=True)
        ctx.probe_all = True
        ctx.traced_connections = [_conn(method="gradient")]
        ctx.connections = [_conn(method="geodesic")]
        assert stage_probe(ctx)["n_connections"] == 1

    def test_short_arcs_are_skipped(self) -> None:
        """A connector with no interior path has no ridge beside it."""
        ctx = _make_ctx(probe_ridge_points=True)
        ctx.probe_all = True
        ctx.traced_connections = [_conn(arc_points=((1.0, 0.0, 0.0),))]
        assert stage_probe(ctx)["n_connections"] == 0


class TestProbeScope:
    """A replayed probe measures the arcs the operator had on screen.

    In the viewer the probe is not a run-wide measurement: it is the diagnostic on
    the saddle-to-basin overlay, so it walks the branches the selection names --
    the selected saddle's launching ones and the selected basin's arriving ones --
    and runs only while the overlay is visible. Those counters are what a snapshot
    saves, so a replay that measured every connector would print numbers no screen
    ever showed and a diff against the saved file would report a change that is the
    tool's, not the parameters'.
    """

    def test_hidden_overlay_means_no_probe(self) -> None:
        """Nothing is on screen, so there is nothing to reproduce."""
        ctx = _make_ctx(probe_ridge_points=True, show_max_saddle_arcs=False)
        ctx.probe_basin_id = "MAX_1"
        ctx.traced_connections = [_conn(method="gradient")]
        stats = stage_probe(ctx)
        assert stats["on"] is False
        assert stats["n_connections"] == 0

    def test_no_selection_means_no_probe(self) -> None:
        """Visible arcs but none selected: the probe walks the selection only."""
        ctx = _make_ctx(probe_ridge_points=True, show_max_saddle_arcs=True)
        ctx.traced_connections = [_conn(method="gradient")]
        stats = stage_probe(ctx)
        assert stats["on"] is False

    def test_basin_scope_takes_the_arriving_branches_only(self) -> None:
        """One saddle, two basins: selecting a basin selects its own branch."""
        ctx = _make_ctx(probe_ridge_points=True, show_max_saddle_arcs=True)
        ctx.probe_basin_id = "MAX_2"
        ctx.connections = [
            _conn(max_id="MAX_1", branch_index=0, method="gradient"),
            _conn(max_id="MAX_2", branch_index=1, method="gradient"),
        ]
        ctx.traced_connections = list(ctx.connections)
        stats = stage_probe(ctx)
        assert stats["n_connections"] == 1
        assert stats["scope_basin_id"] == "MAX_2"
        assert [d["branch_index"] for d in ctx.probe_details] == [1]

    def test_saddle_scope_takes_the_launching_branches_only(self) -> None:
        """One basin, two saddles: selecting a saddle selects its own launches."""
        ctx = _make_ctx(probe_ridge_points=True, show_max_saddle_arcs=True)
        ctx.probe_saddle_id = "SAD_2"
        ctx.connections = [
            _conn(saddle_id="SAD_1", max_id="MAX_1", method="gradient"),
            _conn(saddle_id="SAD_2", max_id="MAX_1", method="gradient"),
        ]
        ctx.traced_connections = list(ctx.connections)
        stats = stage_probe(ctx)
        assert stats["n_connections"] == 1
        assert stats["scope_saddle_id"] == "SAD_2"
        assert [d["saddle_id"] for d in ctx.probe_details] == ["SAD_2"]

    def test_selection_beats_the_traced_table(self) -> None:
        """The scope is the display table; the traced record supplies the path.

        The viewer walks ``max_arcs_list`` (drawn arcs, already basin-culled and
        fusion-culled) and looks the ascent up by ``(saddle_id, branch_index)``. A
        replay that scoped itself to the traced table would probe branches the
        operator never saw.
        """
        ctx = _make_ctx(probe_ridge_points=True, show_max_saddle_arcs=True)
        ctx.probe_basin_id = "MAX_1"
        ctx.connections = [_conn(max_id="MAX_1", method="gradient")]
        ctx.traced_connections = [
            _conn(max_id="MAX_1", method="gradient"),
            _conn(max_id="MAX_2", method="gradient"),
        ]
        stats = stage_probe(ctx)
        assert stats["n_connections"] == 1

    def test_probe_all_drops_the_display_gates(self) -> None:
        """``--probe-all`` is the superset: no selection, hidden overlay, all run.

        It keeps the switch itself. A probe the operator never turned on was never
        on screen, and inventing one is not what the flag asks for.
        """
        ctx = _make_ctx(probe_ridge_points=True, show_max_saddle_arcs=False)
        ctx.probe_all = True
        ctx.traced_connections = [_conn(method="gradient")]
        stats = stage_probe(ctx)
        assert stats["on"] is True
        assert stats["scope_basin_id"] is None

    def test_scope_is_reported_even_when_empty(self) -> None:
        """The card says what it measured, including "nothing", in both modes."""
        ctx = _make_ctx(probe_ridge_points=True)
        stats = stage_probe(ctx)
        assert {"scope_basin_id", "scope_saddle_id"} <= set(stats)
        assert stats["scope_basin_id"] is None

    def test_a_pre_v8_selection_degrades_to_no_scope(self) -> None:
        """A snapshot that never recorded a scope has none, and the replay says so.

        ``selection`` is a passthrough section, so a v7 file arrives with the keys it
        wrote -- no ``selected_saddle_id``, and no probe counters to compare against.
        The reader must not invent a basin out of a missing key: an empty selection
        exports as ``None``, which is the same shape as ``""`` in the schema default.
        """
        assert diagnose_params._scope_id(None, "selected_saddle_id") is None
        assert diagnose_params._scope_id({}, "selected_saddle_id") is None
        assert (
            diagnose_params._scope_id(
                {"selected_saddle_id": None}, "selected_saddle_id"
            )
            is None
        )
        assert (
            diagnose_params._scope_id({"selected_saddle_id": ""}, "selected_saddle_id")
            is None
        )
        assert (
            diagnose_params._scope_id(
                {"selected_basin_center_id": 7}, "selected_basin_center_id"
            )
            is None
        )
        # A real id is a string, and only a string scopes the probe.
        assert (
            diagnose_params._scope_id(
                {"selected_basin_center_id": "MAX_4864"}, "selected_basin_center_id"
            )
            == "MAX_4864"
        )


class TestRidgeOutputPlumbing:
    """The card's output reaches ``--out`` and the stage order is right."""

    def test_probe_runs_after_connect(self) -> None:
        """Probing needs a traced table, so the stage order is load-bearing."""
        names = [name for name, _ in STAGES]
        assert names.index("connect") < names.index("probe")

    def test_connect_saves_the_traced_table(self) -> None:
        """``stage_connect`` must publish the pre-post-pass table for the probe."""
        ctx = _make_ctx()
        for name, fn in STAGES:
            fn(ctx)
            if name == "connect":
                break
        assert len(ctx.traced_connections) == len(ctx.connections)
        assert ctx.connection_details, "the card's per-connector rows are missing"

    def test_dump_records_the_card_output(self, tmp_path: Path) -> None:
        """``--out`` must carry the ridge fields, the footer, and the probe."""
        ctx = _make_ctx(probe_ridge_points=True)
        ctx.probe_all = True
        for name, fn in STAGES:
            fn(ctx)
            if name == "connect":
                # The octahedron resolves its pairs by straight ray, so it yields
                # no ascent for the probe to measure. Hand it a traced gradient
                # connector to exercise the real probe->dump path.
                ctx.traced_connections = [_conn(method="gradient")]
            if name == "probe":
                break
        out = tmp_path / "dump.json"
        dump_results(ctx, str(out))
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["ridge_probe_stats"]["on"] is True
        assert payload["probe_details"][0]["id"] == "SAD_1#0"
        assert payload["connection_ridge_details"]
        assert {"refined", "n_nodes", "total_turn_after_deg"} <= set(
            payload["max_connections"][0]
        )


class TestMaximumBasinReplay:
    """basin v11: the replay produces the hill side's boundary, not just its name.

    The viewer draws a maximum's basin ring; a snapshot is only evidence if
    `diagnose_params` reproduces the same basin from the file. The two tables the
    dual consumes are already built by the connect stage, so what is being tested
    here is the wiring and the reporting shape, not a new algorithm.
    """

    def test_the_octahedron_bounds_both_hills(self) -> None:
        """The quadrupole octahedron is symmetric under negating the field, so the
        dual must land on the same counts the minimum side gets -- and on the same
        saddles, read the other way round.
        """
        ctx = _make_ctx()
        summary = dict(run_stages(ctx))["minimum_basins"]

        assert summary["n_maximum_basins"] == 2
        assert sorted(ctx.maximum_basins) == ["MAX_0", "MAX_1"]
        for basin in ctx.maximum_basins.values():
            # The two saddles climb into each maximum, and they drain into both
            # minima: the ring is closed because there are two of them.
            assert sorted({str(a.saddle_id) for a in basin.boundary_arcs}) == [
                "SAD_4",
                "SAD_5",
            ]
            assert sorted({str(a.min_id) for a in basin.boundary_arcs}) == [
                "MIN_2",
                "MIN_3",
            ]
        assert summary["maxima_without_basins"] == []

    def test_the_boundary_is_the_climbing_saddles_not_the_near_ones(self) -> None:
        """The rule is adjacency off the field, and this is the one test that says
        so: each maximum's boundary saddles are exactly the saddles whose ASCENT
        branch reaches it. A spatial rule would agree on this symmetric mesh, which
        is why the set is computed from the connection table here.
        """
        ctx = _make_ctx()
        run_stages(ctx)

        climbs: dict[str, set[str]] = {}
        for c in ctx.connections:
            if c.status == "connected" and c.max_id is not None:
                climbs.setdefault(c.max_id, set()).add(c.saddle_id)

        assert climbs, "the fixture produced no ascent connections"
        for max_id, basin in ctx.maximum_basins.items():
            assert {str(a.saddle_id) for a in basin.boundary_arcs} == climbs[max_id], (
                max_id
            )

    def test_no_descent_arcs_means_no_hill_basin(self) -> None:
        """An open boundary is not a basin.

        The descent table is the boundary GEOMETRY on this side. With the adjacency
        intact and the geometry gone, the answer is "unbounded", not "bounded by
        nothing" -- the failure that made v9's rings meaningless.
        """
        ctx = _make_ctx()
        run_stages(ctx)

        assert find_maximum_basins(ctx.connections, ctx.basin_centers, []) == {}

    def test_a_hill_no_saddle_climbs_into_is_reported_with_its_gate(self) -> None:
        """The operator needs the reason, and on this side the reason lives in the
        ascent table: no branch climbed into the maximum.
        """
        ctx = _make_ctx()
        run_stages(ctx, stop_after="connect")
        ctx.connection_graph = build_connection_graph(
            [c for c in ctx.connections if c.max_id != "MAX_1"]
        )
        # Drop MAX_1 from the adjacency by removing every branch that named it. The
        # descent table is untouched: the hill's boundary geometry exists, nothing
        # climbs the hill.
        ctx.connections = [c for c in ctx.connections if c.max_id != "MAX_1"]

        summary = stage_minimum_basins(ctx)

        assert "MAX_1" not in ctx.maximum_basins
        reported = {
            row["maximum_id"]: row["failure_gates"]
            for row in summary["maxima_without_basins"]
        }
        assert "MAX_1" in reported
        assert reported["MAX_1"], "an unbounded hill must say why"

    def test_the_dump_carries_the_dual_field_for_field(self, tmp_path: Path) -> None:
        """The results JSON and the viewer's params JSON diff against each other, so
        the dual is emitted through the SHARED serializer, unconditionally.
        """
        ctx = _make_ctx()
        run_stages(ctx)
        out = tmp_path / "dump.json"
        dump_results(ctx, str(out))
        with open(out, encoding="utf-8") as fh:
            payload = json.load(fh)

        assert payload["maximum_basins"] == serialize_maximum_basins(ctx.maximum_basins)
        assert sorted(payload["maximum_basins"]) == ["MAX_0", "MAX_1"]
        arc = payload["maximum_basins"]["MAX_0"]["boundary_arcs"][0]
        assert set(arc) == {"saddle_id", "branch_index", "min_id"}

    """v9: the basin topology reaches ``--out`` in the params-JSON shape."""

    def test_keys_are_unconditional(self, tmp_path: Path) -> None:
        """A ctx that never built basins still exports both keys as empty.

        The old dump omitted them when empty, so a missing key was ambiguous
        between "stage did not run" and "topology found nothing".
        """
        ctx = _make_ctx()
        out = tmp_path / "dump.json"
        dump_results(ctx, str(out))
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["connection_graph"] == {}
        assert payload["minimum_basins"] == {}

    def test_dump_matches_shared_serializers(self, tmp_path: Path) -> None:
        """The dump section is byte-identical to what SAVE PARAMETERS writes."""
        ctx = _make_ctx()
        conns = [
            _conn(saddle_id="SAD_1", max_id="MAX_A"),
            _conn(saddle_id="SAD_1", max_id="MAX_B", branch_index=1),
        ]
        ctx.connection_graph = build_connection_graph(conns)
        ctx.minimum_basins = {
            "MIN_1": MinimumBasin(minimum_id="MIN_1", boundary_arcs=list(conns))
        }
        out = tmp_path / "dump.json"
        dump_results(ctx, str(out))
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["connection_graph"] == serialize_connection_graph(
            ctx.connection_graph
        )
        basin = payload["minimum_basins"]["MIN_1"]
        assert basin["n_boundary_arcs"] == 2
        assert basin["boundary_saddles"] == ["SAD_1"]
        assert basin["boundary_maxima"] == ["MAX_A", "MAX_B"]
        assert basin["boundary_arcs"][0] == {
            "saddle_id": "SAD_1",
            "branch_index": 0,
            "max_id": "MAX_A",
        }


class TestVerticesStage:
    """Basin Step 4: the headless replay of the vertex-target rule."""

    def _run(self, **overrides: Any) -> RunContext:
        ctx = _make_ctx(**overrides)
        run_stages(ctx, stop_after="vertices")
        return ctx

    def test_vertices_requires_connect(self) -> None:
        """The pool is the connect stage's output; a bare ctx must not pass.

        An empty pool would yield an empty table, which is indistinguishable
        from "the field has no vertices" -- the same false-negative the
        morse-first guard exists to prevent.
        """
        with pytest.raises(RuntimeError, match="'connect' stage"):
            stage_vertices(_make_ctx())

    def test_octahedron_gives_two_targets_per_polarity_per_saddle(self) -> None:
        """A k=2 saddle designates 2 maxima and 2 minima, and each is its antipode.

        The octahedron's two saddles sit on the equator between the ±X maxima and
        the ±Y minima, so every branch points straight at exactly one extremum of
        its own polarity: 90 deg away, aim offset 0. The distance-only rule pools
        the two same-polarity extrema, so each branch sees two candidates.
        """
        ctx = self._run()
        rows = ctx.vertex_targets
        assert len(rows) == 8
        assert {len([v for v in rows if v.kind == "ascent"])} == {4}
        assert {len([v for v in rows if v.kind == "descent"])} == {4}
        for v in rows:
            assert v.status == "unique"
            assert v.decider == "distance"
            assert v.n_candidates >= 1
            assert v.distance_deg == pytest.approx(90.0)
            # A vertex is the same-polarity extremum: ascent->maximum, descent->minimum.
            polarity = {t.cp_id: t.polarity for t in ctx.connection_pool}
            assert v.target_id is not None
            assert polarity[v.target_id] == v.polarity

    def test_summary_matches_the_viewer_state_key(self) -> None:
        """The stage publishes exactly what the viewer's card binds."""
        from gba_topology2.src.basin_vertex import summarize_vertex_targets

        ctx = self._run()
        assert ctx.vertex_stats == summarize_vertex_targets(ctx.vertex_targets)
        assert computed_metrics(ctx)["basin_vertex_stats"] == ctx.vertex_stats

    def test_dump_records_the_table_and_round_trips(self, tmp_path: Path) -> None:
        """``--out`` carries the vertex rows, and they rebuild the same records.

        The POOL is the evidence for a verdict -- a "unique" target is unique
        because of its runner-up's distance -- so the rows must survive the
        JSON trip with it, or a saved observation cannot be audited.
        """
        from gba_topology2.src.basin_vertex import vertex_target_from_state_dict

        ctx = self._run()
        out = tmp_path / "dump.json"
        dump_results(ctx, str(out))
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["basin_vertex_stats"] == ctx.vertex_stats
        rows = payload["basin_vertices"]
        assert len(rows) == len(ctx.vertex_targets)
        assert {"pool", "arc_points", "runner_up_id", "tie_margin_deg"} <= set(rows[0])
        rebuilt = [vertex_target_from_state_dict(r) for r in rows]
        assert [r["target_id"] for r in rows] == [v.target_id for v in rebuilt]
        # The pool's unit vectors are deliberately NOT stored (the snapshot keeps
        # the arc, not the pool geometry), so compare with them normalised away.
        from dataclasses import replace

        def strip(v: Any) -> Any:
            return replace(
                v,
                pool=tuple(replace(c, position_unit=(0.0, 0.0, 0.0)) for c in v.pool),
            )

        assert [strip(v) for v in rebuilt] == [strip(v) for v in ctx.vertex_targets]

    def test_arcs_are_on_the_sphere(self) -> None:
        """Every arc vertex sits at the sphere radius, so the viewer can lift it.

        ``_append_lifted_arc`` treats the points as world-frame and rescales the
        radial about the nucleus; a point off the radius would be drawn on the
        wrong shell.
        """
        ctx = self._run()
        for v in ctx.vertex_targets:
            assert len(v.arc_points) >= 2
            for p in v.arc_points:
                assert math.dist(p, (0.0, 0.0, 0.0)) == pytest.approx(
                    ctx.sphere_radius, rel=1e-9
                )


def _unit(point: Any) -> np.ndarray:
    """Unit radial of a world point (the fixture's centre is the origin)."""
    v = unit(np.asarray(point, dtype=np.float64))
    assert v is not None
    return v


class TestRefineStage:
    """Basin Step 4: the headless replay of the boundary refinement, both levels."""

    def _run(self, **overrides: Any) -> RunContext:
        ctx = _make_ctx(**overrides)
        run_stages(ctx, stop_after="refine")
        return ctx

    def test_refine_requires_vertices(self) -> None:
        """The vertex table is the branch list; a bare ctx must not pass.

        An empty table would refine nothing and report an empty verdict, which is
        indistinguishable from "the boundary is entirely great circles".
        """
        with pytest.raises(RuntimeError, match="'vertices' stage"):
            stage_refine(_make_ctx())

    def test_refine_is_a_known_stage_after_vertices(self) -> None:
        names = [n for n, _ in STAGES]
        assert names.index("refine") == names.index("vertices") + 1

    def test_both_groups_are_refined(self) -> None:
        """Both polarities, unconditionally: the switches say what was ON SCREEN."""
        ctx = self._run()
        assert set(ctx.refine_stats) == {"descent", "ascent"}
        assert set(ctx.smooth_stats) == {"descent", "ascent"}
        for kind in ("descent", "ascent"):
            assert ctx.refine_stats[kind]["n_refined"] == len(
                ctx.refined_connections[kind]
            )
            assert ctx.smooth_stats[kind]["n"] == len(ctx.smoothed_connections[kind])

    def test_level2_consumes_level1(self) -> None:
        """Every smoothed curve corresponds to one traced path, in order."""
        ctx = self._run()
        for kind in ("descent", "ascent"):
            refined = ctx.refined_connections[kind]
            smoothed = ctx.smoothed_connections[kind]
            assert len(smoothed) == len(refined)
            for r, s in zip(refined, smoothed):
                # The curve starts and ends where the traced path does: the
                # endpoints are pinned, so the connection's identity survives.
                assert angular_distance(s.path_unit[0], _unit(r.points[0])) < 1e-9
                assert angular_distance(s.path_unit[-1], _unit(r.points[-1])) < 1e-9

    def test_the_verdicts_are_published_under_the_viewer_names(self) -> None:
        """A saved snapshot diffs field-for-field only under the same key names."""
        from gba_topology2.src.connection_refine import summarize_refined
        from gba_topology2.src.connection_smooth import summarize_smoothed

        ctx = self._run()
        # The stage adds `coverage` on top of the summariser's verdicts, so the
        # comparison is made with that key split out: the point of the test is
        # that the shared keys carry the viewer's names, and the coverage is the
        # stage's own contribution (checked by the next assertion).
        for kind, stats in ctx.refine_stats.items():
            assert "coverage" in stats
            paths = ctx.refined_connections[kind]
            assert {k: v for k, v in stats.items() if k != "coverage"} == (
                summarize_refined(paths, n_branches=len(paths))
            )
        assert all(
            s["coverage"]["n_connections"] == len(ctx.refined_connections[k])
            for k, s in ctx.refine_stats.items()
        )
        assert ctx.smooth_stats == {
            k: summarize_smoothed(v) for k, v in ctx.smoothed_connections.items()
        }
        metrics = computed_metrics(ctx)
        assert metrics["connection_refine_stats"] == ctx.refine_stats
        assert metrics["connection_smooth_stats"] == ctx.smooth_stats

    def test_dump_records_both_verdicts_and_their_evidence(
        self, tmp_path: Path
    ) -> None:
        """``--out`` carries the aggregates AND the per-connection rows."""
        ctx = self._run()
        out = tmp_path / "dump.json"
        dump_results(ctx, str(out))
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["connection_refine_stats"] == ctx.refine_stats
        assert payload["connection_smooth_stats"] == ctx.smooth_stats
        assert len(payload["refine_details"]) == sum(
            len(v) for v in ctx.refined_connections.values()
        )
        assert {"method", "status", "gap_deg", "arc_length_deg"} <= set(
            payload["refine_details"][0]
        )
        assert {"n_nodes", "n_kinks", "max_turn_after_deg", "max_deviation_deg"} <= set(
            payload["smooth_details"][0]
        )
        # JSON-safe: no numpy scalars, no tuples that would become lists on reload.
        json.dumps(payload)


# ---------------------------------------------------------------------------
# Viewer-memory (multi-entry) replay
# ---------------------------------------------------------------------------


def test_is_memory_payload_distinguishes_memory_from_snapshot() -> None:
    """A memory file routes to multi-entry replay; a snapshot does not."""
    assert is_memory_payload(
        {"tool": "gba_topology2.viewer_memory", "schema_version": 1, "entries": {}}
    )
    assert not is_memory_payload({"schema_version": 19, "settings": {"params": {}}})


def test_parse_entry_selector_forms() -> None:
    """``ATOM`` selects the atom's fields; ``ATOM:FIELD`` one exact pair."""
    assert parse_entry_selector("7") == ("7", None)
    assert parse_entry_selector("C1") == ("C1", None)
    assert parse_entry_selector("C1:Electron Density (condensed)") == (
        "C1",
        "Electron Density (condensed)",
    )
    with pytest.raises(ValueError):
        parse_entry_selector(":FIELD")


def test_select_memory_entries_supports_atom_display_names() -> None:
    """``--entry`` matches by atom number or display name, case-insensitively."""
    payload = {
        "tool": "gba_topology2.viewer_memory",
        "entries": {
            "C1": {"atom_number": 1, "fields": {"LOCPOT": {"a": 1}}},
            "O2": {"atom_number": 2, "fields": {"LOCPOT": {"b": 2}}},
        },
    }
    by_name = select_memory_entries(payload, ["c1"])
    assert by_name == [(1, "LOCPOT", {"a": 1})]
    by_number = select_memory_entries(payload, ["2"])
    assert by_number == [(2, "LOCPOT", {"b": 2})]


def test_select_memory_entries_default_and_filtered() -> None:
    """No selectors replays every entry sorted; selectors filter exactly."""
    payload = {
        "tool": "gba_topology2.viewer_memory",
        "entries": {
            "9": {"LOCPOT": {"settings": {}}, "Electron Density (condensed)": {"b": 1}},
            "1": {"LOCPOT": {"a": 1}},
        },
    }
    everything = select_memory_entries(payload, [])
    assert [(a, f) for a, f, _ in everything] == [
        (1, "LOCPOT"),
        (9, "Electron Density (condensed)"),
        (9, "LOCPOT"),
    ]
    one_atom = select_memory_entries(payload, ["9"])
    assert len(one_atom) == 2
    exact = select_memory_entries(payload, ["9:LOCPOT"])
    assert exact == [(9, "LOCPOT", {"settings": {}})]
    with pytest.raises(ValueError):
        select_memory_entries(payload, ["9:Missing Field"])


def test_replay_memory_entries_failing_entry_is_not_a_reproduce() -> None:
    """An entry that fails to load counts as NOT reproducing (exit code 1)."""
    import argparse

    payload = {
        "tool": "gba_topology2.viewer_memory",
        "entries": {"1": {"LOCPOT": {"not": "a valid entry"}}},
    }
    args = argparse.Namespace(
        entry=[],
        overrides=[],
        plt=None,
        atom=None,
        field=None,
        only="geometry",
        probe_all=False,
        quiet=True,
        out=None,
    )
    assert replay_memory_entries(payload, args) == 1
