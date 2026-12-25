"""Basin v11 viewer logic: occlusion, draw order, connection class, routing.

Minimum basin boundaries shipped in v10. v11 draws the same rule from the other
end -- the closed separatrix ring encircling a MAXIMUM -- and both rings can be
on screen at once, which forces four things that a single-polarity viewer never
needed:

* one occlusion rule between two attractors (:func:`occludes`);
* one draw order computed over the FULL set, before anything is drawn
  (:func:`basin_draw_order`);
* one classification of a group's arcs that feeds BOTH the render gate and the
  warning text, so the message cannot contradict the screen
  (:func:`classify_basin_connection`);
* one toggle routing, so all four switches skip the pipeline rebuild that erased
  the rings in v10 (:data:`BASIN_ONLY_TOGGLES`, :func:`is_basin_only_change`).

These are the module-level half of the feature and they are pure -- no trame, no
VTK, no browser. The nested half (the actor groups, the caches) is pinned by the
source guards at the bottom of this file, in the idiom the rest of the viewer
suite uses.
"""

from __future__ import annotations

import ast
import pathlib
from typing import Any

import pytest

import gba_topology2.src.sphere_viewer as sv
from gba_topology2.src.sphere_viewer import (
    BASIN_ONLY_TOGGLES,
    MAX_BASIN_GATE_DEG,
    MAX_BASIN_RING_COLOR,
    MIN_BASIN_GATE_DEG,
    MIN_BASIN_RING_COLOR,
    RAYCAST_OCCLUDERS,
    SELECTION_SCOPED_SWITCHES,
    basin_draw_order,
    basin_ring_color,
    basin_ring_gate_deg,
    basin_selection_pending,
    basin_stats_template,
    classify_basin_connection,
    is_basin_only_change,
    occludes,
    selection_pending_message,
    selection_scoped_pending,
)

SOURCE = pathlib.Path(sv.__file__)
MIN_KEY = "show_basin_for_selected_minimum"
MIN_ALL_KEY = "show_all_minimum_basins"
MAX_KEY = "show_basin_for_selected_maximum"
MAX_ALL_KEY = "show_all_maximum_basins"
# basin Step 4: the vertex arcs are the fifth pure overlay -- the table is
# computed on every rebuild, the switch only shows or hides what is already drawn.
VERTEX_KEY = "show_basin_vertices"
# basin Step 3 (was Step 4): the four CONNECTION LOOP switches. The rings are
# chained from the vertex-target table the last rebuild already computed, so
# showing a ring is a view change; rebuilding for it would clear the selection the
# operator is inspecting, which is the v10 incident all over again.
LOOP_KEYS = frozenset(
    {
        "show_all_max_connection_loops",
        "show_all_min_connection_loops",
        "show_connection_loops_for_selected_maximum",
        "show_connection_loops_for_selected_minimum",
    }
)
# basin Step 4 (REFINEMENT LEVEL 1): the five switches that replace a connection's
# great arc with the field's own path. The refined paths come from the lazily
# computed refinement of the vertex table the last rebuild made, so showing them is
# a view change -- and tracing costs a field sample every mesh pitch, which is
# precisely why a toggle must not start a pipeline rebuild.
REFINE_KEYS = frozenset(
    {
        "refine_max_boundary",
        "refine_min_boundary",
        # Level 2 smooths the level-1 polyline, so it is the same overlay argument
        # one level up -- and it is gated on its level-1 switch, which is why it
        # draws nothing with level 1 off.
        "refine_max_boundary_l2",
        "refine_min_boundary_l2",
        "show_refined_for_selected_maximum",
        "show_refined_for_selected_minimum",
        "show_refined_geodesic_fallbacks",
    }
)
# The IMPORTED boundary overlay: three switches whose geometry comes from an
# .overlay.json, not from the pipeline. Purest overlay in the drawer -- a rebuild
# would not just be wasted work, it would clear the layer the operator loaded.
OVERLAY_KEYS = frozenset(
    {
        "show_overlay_max",
        "show_overlay_min",
        "show_overlay_cps",
    }
)


def _ring(
    polarity: str, sep: float | None = 12.0, endpoint: str = "X"
) -> dict[str, Any]:
    """One projected RING row: an arc that closes on an endpoint."""
    return {
        "polarity": polarity,
        "kind": "ring",
        "separation_deg": sep,
        "endpoint_id": endpoint,
        "occluders": ["maximum"] if polarity == "minimum" else [],
    }


def _ray(polarity: str, hit: str = "saddle") -> dict[str, Any]:
    """One projected RAY row: a branch that left and never closed."""
    return {
        "polarity": polarity,
        "kind": "ray",
        "separation_deg": None,
        "endpoint_id": None,
        "occluders": [hit],
    }


# ---------------------------------------------------------------------------
# A. The occlusion rule
# ---------------------------------------------------------------------------


class TestOccludes:
    def test_a_group_never_occludes_itself(self) -> None:
        """Same attractor on both sides: a maximum's ring is not hidden by other
        maxima's rings. Only the OPPOSITE shell can be in the way."""
        assert occludes("maximum", "maximum") is False
        assert occludes("minimum", "minimum") is False

    def test_a_maximums_shell_hides_a_minimums_ring(self) -> None:
        """A maximum's stable shell is the OUTER one, so it sits between the
        camera and a valley's boundary."""
        assert occludes("maximum", "minimum") is True

    def test_a_minimums_shell_does_not_hide_a_maximums_ring(self) -> None:
        """The asymmetry, and the reason the two sides are not mirror images: a
        minimum's stable shell is the INNER one -- a hill is not inside a valley
        -- so it cannot screen a hill's ring."""
        assert occludes("minimum", "maximum") is False

    def test_a_saddle_hit_occludes_a_maximums_ring(self) -> None:
        """The ascent-side mirror of the saddle raycast that already occludes a
        minimum's basin."""
        assert occludes("saddle", "maximum") is True

    def test_a_saddle_hit_occludes_a_minimums_ring(self) -> None:
        assert occludes("saddle", "minimum") is True

    def test_the_raycast_occluders_are_the_attractors_a_ray_can_stop_on(self) -> None:
        """A ray that stops ON an attractor is screened by that attractor's
        shell; a ray that flies past everything is screened by nothing."""
        assert set(RAYCAST_OCCLUDERS) == {"saddle", "maximum"}

    def test_an_unknown_occluder_hides_nothing_on_the_maximum_side(self) -> None:
        """Conservative default: a hit kind we do not know is not a shell."""
        assert occludes("minimum", "maximum") is False
        assert occludes("", "maximum") is False


# ---------------------------------------------------------------------------
# B. The draw order, decided over the full set
# ---------------------------------------------------------------------------


class TestBasinDrawOrder:
    def test_minimum_first(self) -> None:
        """The group added first is underneath. The minimum side has been on
        screen since v10, so it keeps the primacy slot and the maximum's ring --
        which occludes it -- is added last."""
        assert basin_draw_order([_ring("minimum"), _ring("maximum")]) == ["maximum"]

    def test_a_group_with_no_rings_is_not_visible(self) -> None:
        assert basin_draw_order([_ring("minimum")]) == ["minimum"]
        assert basin_draw_order([_ring("maximum")]) == ["maximum"]

    def test_rays_never_occlude(self) -> None:
        """Rays are decorations. A ray-only maximum set leaves the minimum's
        rings on screen -- the v10 output is unchanged by v11."""
        assert basin_draw_order([_ring("minimum"), _ray("maximum")]) == ["minimum"]

    def test_an_all_ray_group_occludes_nothing(self) -> None:
        """An open hill does not hide a valley: no rings, so the group is not
        even a candidate, and the minimum keeps its rings."""
        assert basin_draw_order(
            [_ring("minimum"), _ray("maximum"), _ray("maximum")]
        ) == ["minimum"]

    def test_no_rows_at_all_draws_nothing(self) -> None:
        assert basin_draw_order([]) == []

    def test_the_decision_is_made_over_the_full_set_not_per_group(self) -> None:
        """Row order must not matter: emitting the maximum first is the same
        scene as emitting it last. Interleaving the decision with the drawing is
        what made v10's rings vanish, so the order of INPUTS is pinned."""
        forward = [_ring("minimum"), _ring("maximum")]
        backward = list(reversed(forward))
        assert basin_draw_order(forward) == basin_draw_order(backward) == ["maximum"]

    def test_more_minima_do_not_outvote_one_maximum(self) -> None:
        """Presence, not count: ten valley rings are still behind one hill's
        shell. The shipped rule is geometric; a count-based rule would make the
        visible set depend on how many CPs the classifier happened to find."""
        rows = [_ring("minimum", endpoint=f"MIN_{i}") for i in range(10)]
        rows.append(_ring("maximum"))
        assert basin_draw_order(rows) == ["maximum"]

    def test_a_pinned_group_survives_the_opposite_shell(self) -> None:
        """Show-all + show-all: the operator asked for BOTH families on screen,
        so the pair is pinned and the mutual hiding is accepted. The maximum
        rings draw on top (z-order primacy), they do not supersede."""
        rows = [_ring("minimum"), _ring("maximum")]
        assert basin_draw_order(rows, pinned=("minimum", "maximum")) == [
            "minimum",
            "maximum",
        ]

    def test_pinning_one_side_uses_the_rule_for_the_other(self) -> None:
        """Pinning is per-group, not a global off-switch for the rule."""
        rows = [_ring("minimum"), _ring("maximum")]
        # Only the minimum is pinned; the maximum is unpinned, and a minimum's
        # inner shell does not occlude it, so both survive.
        assert basin_draw_order(rows, pinned=("minimum",)) == ["minimum", "maximum"]
        # Only the maximum is pinned; the unpinned minimum is dropped as before.
        assert basin_draw_order(rows, pinned=("maximum",)) == ["maximum"]

    def test_pinning_does_not_invent_a_group(self) -> None:
        """A pinned group with no rings is still nothing to draw: pinning
        bypasses the occlusion drop, not the emptiness check."""
        assert basin_draw_order([_ring("maximum")], pinned=("minimum",)) == ["maximum"]

    def test_the_default_pinned_set_is_the_v11_rule_unchanged(self) -> None:
        rows = [_ring("minimum"), _ring("maximum")]
        assert (
            basin_draw_order(rows, pinned=()) == basin_draw_order(rows) == ["maximum"]
        )


# ---------------------------------------------------------------------------
# C. The gates and colours, one per polarity
# ---------------------------------------------------------------------------


class TestGatesAndColors:
    def test_the_maximum_gate_is_the_number_v10_invented(self) -> None:
        """One number judges a hill and a valley."""
        assert MAX_BASIN_GATE_DEG == pytest.approx(0.5)
        assert basin_ring_gate_deg("maximum") == pytest.approx(0.5)

    def test_the_minimum_side_is_ungated(self) -> None:
        """Giving the minimum side a real gate would change v10's rendered
        output. None means every separation passes, which is v10's behaviour."""
        assert MIN_BASIN_GATE_DEG is None
        assert basin_ring_gate_deg("minimum") is None

    def test_the_drawer_and_the_classifier_read_one_gate(self) -> None:
        """The pair cannot drift: there is one lookup, not a constant at each
        call site."""
        assert basin_ring_gate_deg("minimum") is MIN_BASIN_GATE_DEG
        assert basin_ring_gate_deg("maximum") == MAX_BASIN_GATE_DEG

    def test_an_unknown_polarity_is_treated_as_the_minimum_side(self) -> None:
        """Fail to the permissive gate: an unrecognised label draws, it does not
        withhold geometry."""
        assert basin_ring_gate_deg("saddle") is None

    def test_each_polarity_rings_in_the_colour_of_its_centre(self) -> None:
        """Purple hill, gold valley, and the purple is the palette's maximum
        colour so a ring reads as the entity it bounds."""
        assert basin_ring_color("maximum") == MAX_BASIN_RING_COLOR
        assert basin_ring_color("minimum") == MIN_BASIN_RING_COLOR
        assert MAX_BASIN_RING_COLOR == (0.294, 0.0, 0.514)
        assert MIN_BASIN_RING_COLOR == (1.0, 0.84, 0.0)

    def test_the_two_rings_are_distinguishable(self) -> None:
        """Two full layers on one sphere: if the colours matched, the screen
        would show one undiagnosable tangle."""
        assert MAX_BASIN_RING_COLOR != MIN_BASIN_RING_COLOR

    def test_both_rings_lift_off_the_sphere(self) -> None:
        """The lift is shared by the one geometry builder, so a z-fight between
        the two polarities' rings is structurally impossible."""
        src = _body_src("_basin_group_geometry")
        assert "radial_offset" in src
        assert src.count("1.020") == 1


# ---------------------------------------------------------------------------
# D. The stats template, built once for both panels
# ---------------------------------------------------------------------------


class TestStatsTemplate:
    def test_each_polarity_reads_its_own_stats_block(self) -> None:
        for polarity in ("minimum", "maximum"):
            assert f"basin_group_stats['{polarity}']" in basin_stats_template(polarity)

    def test_the_templates_differ_only_by_polarity(self) -> None:
        """One template, two instantiations: a field added on one panel appears
        on the other, which is the point of not inlining the Vue string twice."""
        lo = basin_stats_template("minimum")
        hi = basin_stats_template("maximum")
        assert len(lo) == len(hi)
        for field in ("status", "n_rings", "n_rays", "min_sep_text", "gate_text"):
            assert field in lo and field in hi, field

    def test_the_active_count_uses_the_policys_own_list(self) -> None:
        assert "active_min_basins" in basin_stats_template("minimum")
        assert "active_max_basins" in basin_stats_template("maximum")


# ---------------------------------------------------------------------------
# E. classify_basin_connection -- the render gate and the text, in one function
# ---------------------------------------------------------------------------


class TestClassifyBasinConnection:
    def test_no_arcs_is_not_a_basin_at_all(self) -> None:
        """The empty case names the reason, because the drawer shows it: an
        unclassified maximum's group is empty, and that is NOT 'the hill is
        open'."""
        out = classify_basin_connection("minimum", [], MIN_BASIN_GATE_DEG)
        assert out["status"] == "no_basin"
        assert out["n_rings"] == 0 and out["n_rays"] == 0
        assert out["unbounded"] is False
        assert out["warnings"] == []
        assert "other polarity" in out["reason"]

    def test_the_ring_gate_is_visible_in_the_payload(self) -> None:
        """The asymmetry must be reportable, not folklore: the number that gated
        the drawing travels with the summary."""
        assert (
            classify_basin_connection("minimum", [_ring("minimum")], None)[
                "ring_gate_deg"
            ]
            is None
        )
        assert classify_basin_connection("maximum", [_ring("maximum")], 0.5)[
            "ring_gate_deg"
        ] == pytest.approx(0.5)

    def test_rings_tightly_connected_warn_on_the_maximum_side(self) -> None:
        """Plan acceptance: a bunched ring pair WARNS, it does not withhold the
        ring -- the gate reports, the drawer draws.

        The shipped gate is 0.5 deg, so "tightly connected" means every gap
        between consecutive rings is under half a degree.
        """
        rows = [_ring("maximum", sep=10.0), _ring("maximum", sep=10.3)]
        out = classify_basin_connection("maximum", rows, MAX_BASIN_GATE_DEG)
        assert out["min_separation_deg"] == pytest.approx(0.3)
        assert out["status"] == "bounded"
        gate_warnings = [w for w in out["warnings"] if "gate" in w]
        assert gate_warnings, out["warnings"]
        assert "0.3" in gate_warnings[0]

    def test_a_spread_ring_pair_is_quiet(self) -> None:
        """Rings on opposite sides of the hill close a basin: no gate warning.

        The ring-only set still carries the "no rays" note, which is a different
        statement (the separatrix set is incomplete), so this asserts on the gate
        warnings only.
        """
        rows = [_ring("maximum", sep=10.0), _ring("maximum", sep=30.0)]
        out = classify_basin_connection("maximum", rows, MAX_BASIN_GATE_DEG)
        assert [w for w in out["warnings"] if "gate" in w] == []
        assert out["status"] == "bounded"
        assert out["unbounded"] is False

    def test_the_gate_never_withholds_a_basin(self) -> None:
        """The gate's whole job is the warning: a tightly-connected hill is still
        a basin on screen (it is BOUNDED BY MINIMA, and the minima are drawn)."""
        rows = [_ring("maximum", sep=10.0), _ring("maximum", sep=10.2)]
        out = classify_basin_connection("maximum", rows, MAX_BASIN_GATE_DEG)
        assert out["status"] == "bounded"
        assert out["n_rings"] == 2

    def test_one_ring_cannot_be_measured_against_itself(self) -> None:
        """The gap statistic is measured between PAIRS; a lone ring has none, so
        the gate cannot fire and the text says n/a."""
        out = classify_basin_connection(
            "maximum", [_ring("maximum")], MAX_BASIN_GATE_DEG
        )
        assert out["min_separation_deg"] is None
        assert out["min_sep_text"] == "n/a"
        assert [w for w in out["warnings"] if "gate" in w] == []

    def test_raycast_only_is_bounded_with_a_warning_on_the_minimum_side(self) -> None:
        """v10's output, pinned: a raycast-only valley ring is drawn, with the
        'not closed' note."""
        out = classify_basin_connection(
            "minimum", [_ray("minimum")], MIN_BASIN_GATE_DEG
        )
        assert out["status"] == "bounded"
        assert out["n_rays"] == 1
        assert any("raycast arcs only" in w for w in out["warnings"])

    def test_raycast_only_is_unbounded_on_the_maximum_side(self) -> None:
        """A hill with no ring has no closed boundary: that is what 'unbounded'
        means, and the drawer draws nothing for it."""
        out = classify_basin_connection(
            "maximum", [_ray("maximum")], MAX_BASIN_GATE_DEG
        )
        assert out["status"] == "unbounded"
        assert out["unbounded"] is True
        assert out["n_rings"] == 0

    def test_a_rayless_ring_set_is_bounded_for_minima(self) -> None:
        """A minimum's ring-only basin is valid and bounded; no warning needed."""
        out = classify_basin_connection(
            "minimum", [_ring("minimum")], MIN_BASIN_GATE_DEG
        )
        assert out["status"] == "bounded"
        # Minima don't need raycast fallback arcs; ring-only basins are complete
        assert not any("ray" in w.lower() for w in out["warnings"])

    def test_the_gate_ignores_rays(self) -> None:
        """The gate measures separation between RINGS; rays have no separation,
        and averaging them in would invent gaps of None."""
        rows = [_ring("maximum", sep=10.0), _ray("maximum"), _ring("maximum", sep=10.1)]
        out = classify_basin_connection("maximum", rows, MAX_BASIN_GATE_DEG)
        assert out["min_separation_deg"] == pytest.approx(0.1)
        assert out["n_rings"] == 2 and out["n_rays"] == 1

    def test_the_minimum_side_is_never_declared_unbounded(self) -> None:
        """v10's parity: no gate, and a raycast-only basin stays bounded."""
        cases: list[list[dict[str, Any]]] = [
            [],
            [_ray("minimum")],
            [_ring("minimum")],
            [_ray("minimum"), _ring("minimum")],
        ]
        for rows in cases:
            out = classify_basin_connection("minimum", rows, MIN_BASIN_GATE_DEG)
            assert out["unbounded"] is False, rows
            assert out["status"] in ("bounded", "no_basin"), rows

    def test_the_gate_reads_the_widest_gap_between_consecutive_rings(self) -> None:
        """The statistic is the MAX of the consecutive gaps, not the min.

        The question a closure gate asks is "is there any room in this ring set
        at all?" A set with one wide gap encloses the centre; a set whose every
        gap is sub-gate is a bunch of near-coincident arcs, which bounds nothing.
        Taking the min would call the second set fine as soon as one pair was
        far apart -- and the field is named ``min_separation_deg``, so the name
        reads against the value. Pinned here for exactly that reason.
        """
        rows = [
            _ring("maximum", sep=30.0),
            _ring("maximum", sep=5.0),
            _ring("maximum", sep=5.2),
            _ring("maximum", sep=40.0),
        ]
        out = classify_basin_connection("maximum", rows, MAX_BASIN_GATE_DEG)
        # sorted seps: 5.0, 5.2, 30.0, 40.0 -> gaps 0.2, 24.8, 10.0 -> max 24.8
        assert out["min_separation_deg"] == pytest.approx(24.8)
        assert [w for w in out["warnings"] if "gate" in w] == []

    def test_a_bunch_of_rings_is_the_case_the_gate_is_for(self) -> None:
        rows = [_ring("maximum", sep=float(i) * 0.1) for i in range(5)]
        out = classify_basin_connection("maximum", rows, MAX_BASIN_GATE_DEG)
        assert out["min_separation_deg"] == pytest.approx(0.1)
        assert [w for w in out["warnings"] if "gate" in w], out["warnings"]

    def test_the_text_fields_are_preformatted(self) -> None:
        """A Vue template cannot format a float, and a bare None renders as
        'None' on a diagnostics panel."""
        out = classify_basin_connection("maximum", [_ring("maximum", sep=9.0)], 0.5)
        assert out["gate_text"] == "0.50°"
        assert out["min_sep_text"] == "n/a"
        pair = classify_basin_connection(
            "maximum", [_ring("maximum", sep=9.0), _ring("maximum", sep=9.25)], 0.5
        )
        assert pair["min_sep_text"] == "0.250°"

    def test_every_return_path_carries_the_same_keys(self) -> None:
        """The panel binds ``min_sep_text`` and ``gate_text`` unconditionally, so a
        status that omits them renders those boxes blank -- in the ``no_basin``
        return that is exactly the state where the reader most wants a number.

        Pinned as a key-set CONTRACT over every status the classifier can return,
        because the bug was invisible to any single-path assertion. The expected set
        is the UNION over the statuses rather than a literal, so adding a statistic
        stays green while a status that forgets one goes red.
        """
        cases: list[tuple[str, list[dict[str, Any]]]] = [
            ("minimum", []),  # no_basin
            ("minimum", [_ray("minimum")]),  # rays only
            ("minimum", [_ray("minimum"), _ring("minimum")]),
            ("maximum", [_ring("maximum"), _ring("maximum", sep=30.0)]),  # bounded
            ("maximum", [_ray("maximum")]),  # unbounded hill
            ("maximum", []),
        ]
        outs = [classify_basin_connection(p, r, MIN_BASIN_GATE_DEG) for p, r in cases]
        statuses = {str(o["status"]) for o in outs}
        assert statuses == {"no_basin", "bounded", "unbounded"}, statuses

        union: set[str] = set()
        for o in outs:
            union |= set(o)
        for (polarity, rows), o in zip(cases, outs):
            assert set(o) == union, f"{polarity}/{rows} status={o['status']}"

        # The two boxes the template binds, present and formatted on every path.
        assert {"min_sep_text", "gate_text"} <= union
        for o in outs:
            assert isinstance(o["min_sep_text"], str) and o["min_sep_text"]
            assert isinstance(o["gate_text"], str) and o["gate_text"]


# ---------------------------------------------------------------------------
# F. Toggle routing: four switches, one behaviour
# ---------------------------------------------------------------------------


class TestToggleRouting:
    def test_all_basin_switches_skip_the_pipeline_rebuild(self) -> None:
        """A basin switch is a pure overlay: a rebuild clears the caches and
        re-emits the selection arcs over the ring (v10's incident)."""
        assert (
            set(BASIN_ONLY_TOGGLES)
            == {
                MIN_KEY,
                MIN_ALL_KEY,
                MAX_KEY,
                MAX_ALL_KEY,
                VERTEX_KEY,
            }
            | LOOP_KEYS
            | REFINE_KEYS
            | OVERLAY_KEYS
        )
        for key in BASIN_ONLY_TOGGLES:
            assert is_basin_only_change({key}), key

    def test_every_basin_switch_together_still_skips(self) -> None:
        assert is_basin_only_change(set(BASIN_ONLY_TOGGLES))

    def test_a_mixed_batch_rebuilds(self) -> None:
        """A batch that also changes a pipeline control must not skip the
        rebuild -- the non-basin control in the same flush is real work."""
        assert not is_basin_only_change({MAX_ALL_KEY, "k_pitch"})

    def test_an_empty_batch_is_not_a_basin_change(self) -> None:
        assert not is_basin_only_change(set())

    def test_the_toggle_handler_routes_basin_batches_to_the_funnel(self) -> None:
        """The gate is only worth having if the handler honours it.

        Four switches, one handler, one funnel: a basin-only batch must reach
        ``_refresh_basin_overlays`` and return, skipping the rebuild. The v10
        incident was every basin switch re-emitting the selection arcs over the
        ring -- an infinite ring burst on a toggle.
        """
        calls = _calls_in("on_param_change")
        assert "is_basin_only_change" in calls, sorted(calls)
        assert "_refresh_basin_overlays" in calls, sorted(calls)

    def test_the_funnel_refreshes_both_polarities_together(self) -> None:
        """The funnel draws BOTH sides, unconditionally.

        Each compute writes only its own group's render truth, and the occlusion
        pass needs both groups present to order them: a one-sided refresh lets a
        maximum's ring occlude a minimum basin that is not on screen. This is the
        invariant a direct per-side call site breaks.
        """
        calls = _calls_in("_refresh_basin_overlays")
        assert "compute_and_show_basin" in calls, sorted(calls)
        assert "compute_and_show_max_basin" in calls, sorted(calls)

    def test_the_funnel_does_not_rebuild(self) -> None:
        """A basin toggle that rebuilds the scene is the v10 bug, in one line."""
        calls = _calls_in("_refresh_basin_overlays")
        assert "rebuild" not in " ".join(calls), sorted(calls)

    def test_every_basin_draw_call_site_is_a_known_one(self) -> None:
        """Guard rail on the fan-out that caused this class of bug.

        The two compute-and-show functions are the only basin draws, and every place
        that calls them is listed here by enclosing handler. A new caller must be
        added deliberately -- and the point of listing them is that a call site which
        draws ONE side conditionally (rather than funneling through
        ``_refresh_basin_overlays``) half-refreshes the occlusion pair, which is the
        one shape the funnel exists to prevent.

        ``run_sphere_viewer`` is the startup pass, before any group exists, so it
        calls the pair directly and that is fine.
        """
        tree = _tree()
        draw_names = {"compute_and_show_basin", "compute_and_show_max_basin"}
        sites: dict[str, set[str]] = {}
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            hit = {
                n.func.id
                for n in ast.walk(fn)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id in draw_names
            }
            if hit and fn.name not in draw_names:
                sites[fn.name] = hit
        assert set(sites) == {
            "_refresh_basin_overlays",
            "select_basin_center",
            "run_sphere_viewer",
            "_run_basin_integration",
        }, sites
        # The funnel is the complete one; the direct site is the known exception.
        assert sites["_refresh_basin_overlays"] == draw_names
        body = _body_src("select_basin_center")
        assert "_refresh_basin_overlays" not in body, (
            "select_basin_center draws per side behind conditionals; it should call "
            "the funnel so the occlusion pair is refreshed as a pair"
        )

    def test_the_maximum_toggles_are_declared_on_state(self) -> None:
        """A switch with no state key is invisible: the v_model binds to nothing
        and the card renders dead."""
        src = SOURCE.read_text(encoding="utf-8")
        for key in (MAX_KEY, MAX_ALL_KEY):
            assert f"state.{key} = False" in src, f"no state declaration for {key}"

    def test_the_maximum_card_is_declared(self) -> None:
        src = SOURCE.read_text(encoding="utf-8")
        for key in (MAX_KEY, MAX_ALL_KEY):
            assert f'v_model=("{key}",)' in src, f"no card for {key}"

    def test_the_maximum_switches_are_registered_as_controls(self) -> None:
        """Unregistered keys silently disable the parameter SAVE (Unit B).

        PARAM_CONTROL_KEYS is derived from DEFAULT_UI_STATE, so the real gate is
        PARAM_BOOL_KEYS: a bool missing from it arrives from JSON as a string and
        reads truthy, which turns "off" into "on" for a switch whose whole job is
        to stay off.
        """
        from gba_topology2.src.params_schema import (
            DEFAULT_UI_STATE,
            PARAM_BOOL_KEYS,
            PARAM_CONTROL_KEYS,
        )

        for key in (MAX_KEY, MAX_ALL_KEY):
            assert key in DEFAULT_UI_STATE, key
            assert key in PARAM_CONTROL_KEYS, key
            assert key in PARAM_BOOL_KEYS, key

    def test_the_maximum_switches_default_off(self) -> None:
        """The DEFAULT_UI_STATE entry IS the pipeline-snapshot default: a
        snapshot with no UI block is a pipeline run, and the v10 incident's
        symptom was rings appearing unasked."""
        from gba_topology2.src.params_schema import DEFAULT_UI_STATE

        assert DEFAULT_UI_STATE[MAX_KEY] is False
        assert DEFAULT_UI_STATE[MAX_ALL_KEY] is False
        assert DEFAULT_UI_STATE[MIN_KEY] is False
        assert DEFAULT_UI_STATE[MIN_ALL_KEY] is False

    # -- basin Step 4: the vertex switch joins the overlay family -------------

    def test_the_vertex_toggle_is_declared_on_state(self) -> None:
        src = SOURCE.read_text(encoding="utf-8")
        assert f"state.{VERTEX_KEY} = False" in src

    def test_the_vertex_card_is_declared(self) -> None:
        src = SOURCE.read_text(encoding="utf-8")
        assert f'v_model=("{VERTEX_KEY}",)' in src

    def test_the_vertex_switch_is_registered_as_a_control(self) -> None:
        from gba_topology2.src.params_schema import (
            DEFAULT_UI_STATE,
            PARAM_BOOL_KEYS,
            PARAM_CONTROL_KEYS,
        )

        assert VERTEX_KEY in DEFAULT_UI_STATE
        assert VERTEX_KEY in PARAM_CONTROL_KEYS
        assert VERTEX_KEY in PARAM_BOOL_KEYS

    def test_the_vertex_switch_defaults_off(self) -> None:
        from gba_topology2.src.params_schema import DEFAULT_UI_STATE

        assert DEFAULT_UI_STATE[VERTEX_KEY] is False

    def test_the_funnel_refreshes_the_vertex_arcs(self) -> None:
        """The vertex switch is basin-only, so the funnel is the ONLY path that
        redraws on it -- it must re-emit the vertex arcs, or the switch is inert.

        The coarse_ridge_curves lesson: a key in BASIN_ONLY_TOGGLES whose refresh
        does not draw it toggles nothing.
        """
        calls = _calls_in("_refresh_basin_overlays")
        assert "_emit_vertex_arcs" in calls, sorted(calls)

    def test_both_selection_handlers_clear_the_vertex_arcs(self) -> None:
        """The arcs are saddle-scoped, so BOTH selections must clear them.

        ``select_basin_center`` clears the saddle, and a stale saddle's vertex
        arcs would stay lit under a maximum's halo; ``select_saddle`` draws the
        new saddle's arcs.
        """
        assert "_emit_vertex_arcs" in _calls_in("select_basin_center")
        assert "_emit_vertex_arcs" in _calls_in("select_saddle")


class TestConnectionLoopWiring:
    """The Step 3 loop switches must be wired end to end.

    The coarse_ridge_curves lesson, restated: a switch whose schema key, card,
    and consumer all exist but which is missing from the state subscription is
    inert -- it toggles a value nothing reads. Four switches and two actors make
    that easy to repeat, so the whole chain is asserted here.
    """

    @pytest.mark.parametrize("key", sorted(LOOP_KEYS))
    def test_each_loop_switch_is_a_control(self, key: str) -> None:
        from gba_topology2.src.params_schema import (
            DEFAULT_UI_STATE,
            PARAM_BOOL_KEYS,
            PARAM_CONTROL_KEYS,
        )

        assert key in PARAM_CONTROL_KEYS
        assert key in PARAM_BOOL_KEYS
        assert DEFAULT_UI_STATE[key] is False

    def test_every_loop_switch_is_subscribed(self) -> None:
        """In a ``@state.change`` list, or the handler never sees the toggle."""
        watched: set[str] = set()
        for node in ast.walk(ast.parse(SOURCE.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "change"
                ):
                    watched |= {
                        a.value
                        for a in dec.args
                        if isinstance(a, ast.Constant) and isinstance(a.value, str)
                    }
        missing = sorted(LOOP_KEYS - watched)
        assert not missing, f"not subscribed: {missing}"

    def test_the_funnel_refreshes_the_loops(self) -> None:
        """Basin-only batches reach the funnel and stop; it must draw the rings."""
        calls = _calls_in("_refresh_basin_overlays")
        assert "_emit_connection_loops" in calls, sorted(calls)

    def test_selecting_a_cp_redraws_the_rings(self) -> None:
        """The selected-CP switches follow the selection, so it must re-draw."""
        assert "_emit_connection_loops" in _calls_in("select_basin_center")

    def test_the_loops_are_an_overlay_on_the_vertex_table_only(self) -> None:
        """The ring finder reads the vertex targets and nothing else.

        The operator asked for a new identifier rather than the Step 3 boundary
        routines, which are not reliable. Importing a boundary builder here would
        put the old, untrusted path back under the new switches.
        """
        src = SOURCE.read_text(encoding="utf-8")
        body = src[
            src.index("def _connection_loop_report") : src.index(
                "def select_basin_center"
            )
        ]
        assert "runtime_vertex_targets" in body
        for forbidden in (
            "min_connections_list",
            "max_connections_list",
            "find_minimum_basins",
        ):
            assert forbidden not in body, forbidden

    def test_the_rings_are_the_preliminary_assembly(self) -> None:
        """The Step 3 rings are ASSEMBLED, not chained by the old Eulerian search.

        The operator's rule is that a connection has a saddle at one end, and a
        ring is what those connections make around an extremum. The old chaining
        walked a mixed saddle/extremum graph and its trails read as min-min
        connections, so the emitter must read the bridging assembly and never
        ``report.drawable`` or a completion chord.
        """
        src = SOURCE.read_text(encoding="utf-8")
        body = src[
            src.index("def _emit_connection_loops") : src.index("def _branch_count")
        ]
        assert "_preliminary_loops(kind)" in body
        assert "_all_connection_arcs(kind)" in body
        assert "assembly.loops" in body
        assert "assembly.open_walks" in body
        for forbidden in ("report.drawable", "loops.completions", "report.loops"):
            assert forbidden not in body, forbidden

    def test_show_all_draws_every_connection_of_the_polarity(self) -> None:
        """The show-all switch is a question about the target table, not the tiling.

        Every connection of the polarity must reach the screen, so the helper
        builds its arcs from ``connection_edges`` -- the whole table -- and not
        from the ring edges.
        """
        src = SOURCE.read_text(encoding="utf-8")
        body = src[
            src.index("def _all_connection_arcs") : src.index(
                "def _emit_connection_loops"
            )
        ]
        assert "connection_edges(runtime_vertex_targets, kind)" in body
        assert "edge.arc_points" in body
        emitter = src[
            src.index("def _emit_connection_loops") : src.index("def _branch_count")
        ]
        assert "if show_all:" in emitter

    def test_the_completed_rings_have_their_own_actors(self) -> None:
        """A chord the field did not supply must not be drawn as traced data.

        Four new actors: the faint whole-connection layer per polarity, and a
        desaturated ring layer per polarity. All four are reset with the rest of
        the overlays, so a rebuild cannot leave a stale ring on screen.
        """
        src = SOURCE.read_text(encoding="utf-8")
        for name in (
            "conn_all_max_actor",
            "conn_all_min_actor",
            "loop_done_max_actor",
            "loop_done_min_actor",
        ):
            assert f"{name} = _make_seed_actor(" in src, name
            assert f"{name}.SetVisibility(False)" in src, name
        assert "CONN_ALL_OPACITY" in src
        assert "LOOP_DONE_MAX_RGB" in src
        assert "LOOP_DONE_MIN_RGB" in src

    def test_step4_boundary_reads_the_preliminary_ring(self) -> None:
        """Step 4's "show for selected" must cover the ring's connections.

        The ring around the selected CP is the definition of "its boundary", so
        its edge ids are what the refinement is scoped to. The ring is the
        preliminary assembly now, so the boundary reads that and never the old
        chaining or a completion chord.
        """
        src = SOURCE.read_text(encoding="utf-8")
        body = src[
            src.index("def _boundary_edge_ids") : src.index(
                "def _emit_refined_connections"
            )
        ]
        assert "_preliminary_loops(kind)" in body
        assert "assembly.loops" in body
        for forbidden in ("report.drawable", "loops.completions"):
            assert forbidden not in body, forbidden

    def test_the_loop_stats_metric_is_exported(self) -> None:
        from gba_topology2.src.params_schema import PARAM_METRIC_KEYS

        assert "connection_loop_stats" in PARAM_METRIC_KEYS
        assert "preliminary_loop_stats" in PARAM_METRIC_KEYS

    def test_the_preliminary_assembly_is_cached_and_cleared(self) -> None:
        """The assembly is an overlay on the vertex table, so it is cached.

        A cached ring set from the previous parameter set is a lie, so the site
        that rebuilds the vertex table must clear it, exactly as the old
        chaining's cache is cleared.
        """
        src = SOURCE.read_text(encoding="utf-8")
        assert "runtime_preliminary_loops: dict[str, LoopAssembly] = {}" in src
        site = src.index("runtime_vertex_targets = designate_basin_vertices")
        window = src[site : site + 2500]
        assert "runtime_preliminary_loops.clear()" in window
        assert (
            'state.preliminary_loop_stats = {"descent": None, "ascent": None}' in window
        )

    def test_the_preliminary_stats_are_reassigned_not_mutated(self) -> None:
        """``state.preliminary_loop_stats[kind] = ...`` does not reach the browser."""
        assert "preliminary_loop_stats" in _assigns_in("_preliminary_loops")
        assert "state.preliminary_loop_stats[" not in _body_src("_preliminary_loops")

    def test_the_cards_are_in_the_workflows_order(self) -> None:
        """Vertex targets and their loops are Step 3; the refinement tools are Step 4.

        The operator's workflow is: tune the topology, show the launch seeds, then
        read the CONNECTIONS the seeds imply. Only after that are the boundaries
        refined, which is what the old Step 3's tools do. Reordering the cards
        back puts the refinement before the thing it refines.
        """
        src = SOURCE.read_text(encoding="utf-8")
        order = [
            src.index('html.Span("Basins: Step 2 Launch Seeds")'),
            src.index('html.Span("Basins: Step 3 Vertex Targets")'),
            src.index('html.Span("Basins: Step 4 Refine Connections")'),
            src.index('html.Span("Additional Tools")'),
        ]
        assert order == sorted(order)
        # The loop switches live in the Step 3 card, not a later one.
        step3 = src[order[1] : order[2]]
        for key in LOOP_KEYS:
            assert f'v_model=("{key}",)' in step3, key
        assert "show_basin_vertices" in step3

    def test_the_cache_is_invalidated_when_the_vertex_table_is_rebuilt(self) -> None:
        """A cached ring set from the previous parameter set is a lie.

        The vertex table is the loop finder's only input, so the site that
        rebuilds it must clear the cache; otherwise tuning a pitch and re-showing
        the rings draws the old topology's rings.
        """
        src = SOURCE.read_text(encoding="utf-8")
        site = src.index("runtime_vertex_targets = designate_basin_vertices")
        window = src[site : site + 2500]
        assert "runtime_connection_loops.clear()" in window


class TestRefinementWiring:
    """The Step 4 refinement switches must be wired end to end.

    The coarse_ridge_curves lesson for the fifth time: a switch whose schema key,
    card, and consumer all exist but which is missing from the state subscription
    is inert. Five switches, two actors and a lazy cache make that easy to repeat,
    so the whole chain is asserted here.
    """

    @pytest.mark.parametrize("key", sorted(REFINE_KEYS))
    def test_each_refine_switch_is_a_control(self, key: str) -> None:
        from gba_topology2.src.params_schema import (
            DEFAULT_UI_STATE,
            PARAM_BOOL_KEYS,
            PARAM_CONTROL_KEYS,
        )

        assert key in PARAM_CONTROL_KEYS
        assert key in PARAM_BOOL_KEYS
        if key == "show_refined_geodesic_fallbacks":
            # The one switch that must default ON. It is a STYLE switch, not a
            # layer switch: off, a connection the field refused is not drawn at
            # all, which is how a complete connection matrix came to look like an
            # incomplete boundary on arwen.plt atom 4 (5 of 48 connections).
            assert DEFAULT_UI_STATE[key] is True
        else:
            assert DEFAULT_UI_STATE[key] is False

    def test_every_refine_switch_is_subscribed(self) -> None:
        """In a ``@state.change`` list, or the handler never sees the toggle."""
        watched: set[str] = set()
        for node in ast.walk(ast.parse(SOURCE.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "change"
                ):
                    watched |= {
                        a.value
                        for a in dec.args
                        if isinstance(a, ast.Constant) and isinstance(a.value, str)
                    }
        missing = sorted(REFINE_KEYS - watched)
        assert not missing, f"not subscribed: {missing}"

    def test_the_funnel_refreshes_the_refined_paths(self) -> None:
        """Basin-only batches reach the funnel and stop; it must draw the paths."""
        calls = _calls_in("_refresh_basin_overlays")
        assert "_emit_refined_connections" in calls, sorted(calls)

    def test_selecting_a_cp_redraws_the_refined_boundary(self) -> None:
        """The selected-CP switches follow the selection, so it must re-draw."""
        assert "_emit_refined_connections" in _calls_in("select_basin_center")

    def test_the_refinement_is_not_the_additional_tools(self) -> None:
        """A NEW tool, not a repurposed one.

        The operator was explicit: the boundary routines in Additional Tools are
        not reliable and must stay in their own section. Importing the ridge
        smoother, the coarse-curve builder or the gradient connector machinery
        under the new switches would put the discredited path back in play.
        """
        src = SOURCE.read_text(encoding="utf-8")
        body = src[
            src.index("def _refined_connections") : src.index("def select_basin_center")
        ]
        assert "refine_boundary_connections" in body
        for forbidden in (
            "refine_ridge_paths",
            "coarse_ridge_curves",
            "trace_uphill",
            "trace_downhill",
            "gradify_arc",
        ):
            assert forbidden not in body, forbidden

    def test_the_refine_connections_import_is_aliased(self) -> None:
        """``refine_connections`` is taken by max_connection's ridge smoother.

        Two imports of the same name at module level are accepted by ruff and mypy
        and the later binding silently wins, which would make the new switches run
        the smoothing pass. The alias is the only thing keeping them apart.
        """
        src = SOURCE.read_text(encoding="utf-8")
        assert "refine_connections as refine_boundary_connections" in src
        assert "refine_boundary_connections(" in _body_src("_refined_connections")

    def test_the_refined_paths_are_scoped_by_the_rings_edges(self) -> None:
        """A descent connection's TARGET is a minimum, not the maximum it bounds.

        So "the refined boundary of the CP on screen" cannot be found by matching
        target ids; it is the set of connections the Step 3 ring is chained from,
        which is why the ring's ``edge_ids`` and the refined row's ``label`` are
        the same string.
        """
        body = _body_src("_emit_refined_connections")
        assert "_boundary_edge_ids" in body
        assert "conn.label" in body
        assert "conn.target_id != sel_id" not in body

    def test_the_refined_cache_is_invalidated_with_the_vertex_table(self) -> None:
        """A traced boundary from the previous parameter set is a lie."""
        src = SOURCE.read_text(encoding="utf-8")
        site = src.index("runtime_vertex_targets = designate_basin_vertices")
        window = src[site : site + 5000]
        assert "runtime_connection_refined.clear()" in window
        assert "runtime_refine_inputs = {" in window

    def test_the_refinement_stats_metric_is_exported(self) -> None:
        from gba_topology2.src.params_schema import PARAM_METRIC_KEYS

        assert "connection_refine_stats" in PARAM_METRIC_KEYS

    @pytest.mark.parametrize(
        "name,stats_key",
        [
            ("_refined_connections", "connection_refine_stats"),
            ("_connection_loop_report", "connection_loop_stats"),
        ],
    )
    def test_the_stats_are_reassigned_not_mutated(
        self, name: str, stats_key: str
    ) -> None:
        """``state.stats[kind] = ...`` does not reach the browser.

        trame pushes a key when its VALUE is replaced; mutating a dict already in
        state is invisible until some later top-level assignment flushes it. A
        refine toggle is a basin-only change -- the handler draws and returns -- so
        nothing follows it, and the card kept showing "-" beside a boundary that was
        on screen. The loops had the same latent bug; their panel looked fine only
        because the test snapshot carried the stats in from a previous session.
        """
        assert stats_key in _assigns_in(name)
        assert f"state.{stats_key}[" not in _body_src(name)

    def test_the_fallback_switch_hides_only_the_field_refusals(self) -> None:
        """Filter on ``is_geodesic_fallback``, never on ``method == "geodesic"``.

        A gate-passed connection is drawn as a great circle ON PURPOSE, and on a
        well-tuned topology that is often the entire minimum boundary -- every
        ascent seed aims at its minimum. Matching the method hid those rows with
        the real failures, so "Refine Minimum Boundaries" drew nothing on
        Pd_5k_rotated_system while the loops drew correctly.
        """
        body = _body_src("_emit_refined_connections")
        assert "is_geodesic_fallback" in body
        # AST, not text: the docstring above deliberately quotes the wrong test.
        for node in ast.walk(_node("_emit_refined_connections")):
            if not isinstance(node, ast.Compare):
                continue
            attrs = {
                n.attr
                for n in node.comparators + [node.left]
                if isinstance(n, ast.Attribute)
            }
            strs = {n.value for n in node.comparators if isinstance(n, ast.Constant)}
            assert not ("method" in attrs and "geodesic" in strs), (
                "the fallback switch must use is_geodesic_fallback"
            )

    def test_every_connection_is_drawn_the_boundary_is_complete(self) -> None:
        """The operator's rule: "I need a full boundary."

        arwen.plt atom 4: "the refined basin boundaries are incomplete though the
        show all maximum connectors ... give full closed loops. The purpose of
        refining is to improve on the basic connectors. If neither level of
        refinement is successful then the boundary should default back to the
        connector as the link." The emitter used to `continue` past a fallback,
        which DELETES a boundary segment. Now every matrix connection is drawn and
        the hue carries the verdict: group colour where the field carried the
        segment, connector gold where it did not.
        """
        body = _body_src("_emit_refined_connections")
        assert "fb_cells" in body and "refine_connector_poly" in body
        # Routing is the module's own rule, so the viewer and the tests cannot
        # drift: a gate-passed geodesic IS the connector, so it is gold too.
        assert "boundary_segment_source(conn) == SEGMENT_CONNECTOR" in body
        # AST, not text: the loop must have EXACTLY ONE skip, and it is the "for
        # selected" narrowing. A second skip -- the old
        # `if conn.is_geodesic_fallback and not switch: continue` -- is the bug
        # that produced "the refined basin boundaries are incomplete".
        src = SOURCE.read_text(encoding="utf-8")
        node = _node("_emit_refined_connections")
        parents: dict[ast.AST, ast.AST] = {
            child: parent
            for parent in ast.walk(node)
            for child in ast.iter_child_nodes(parent)
        }
        continues = [n for n in ast.walk(node) if isinstance(n, ast.Continue)]
        assert len(continues) == 1
        guard = parents[continues[0]]
        assert isinstance(guard, ast.If)
        assert "wanted is not None" in (ast.get_source_segment(src, guard.test) or "")
        # The switch is a MARKER: it chooses which actor a segment lands on, and
        # the unmarked path is the group's own actor -- never "no actor". A
        # snapshot that saved the switch OFF must not reproduce the defect.
        assert "and bool(state.show_refined_geodesic_fallbacks)" in body
        assert "else (pts, cells)" in body

    def test_the_unrefined_segments_use_the_connector_gold(self) -> None:
        """The colour is the connector's own gold, not a new hue.

        "if you want to designate segments of that boundary that failed
        refinement with a different color use the gold color of the connector to
        indicate that segment failed refinement."
        """
        src = SOURCE.read_text(encoding="utf-8")
        site = src.index("REFINE_CONNECTOR_RGB")
        decl = src[site : site + 200]
        assert "MAX_ARC_RGB" in decl, "gold must be the connector's hue"
        assert "refine_connector_actor = _make_seed_actor" in src

    def test_level2_keeps_the_connector_where_the_field_failed(self) -> None:
        """Smoothing a great circle cannot invent a separatrix the field refused.

        A segment the field did not carry at level 1 is the connector at level 2
        as well, so it keeps its level-1 points and stays gold. Smoothing those
        rows is what made level 2 look like a different, and no better, boundary.
        """
        body = _body_src("_emit_refined_connections")
        assert "boundary_segment_source(c) == SEGMENT_CONNECTOR" in body
        assert "c.points" in body

    def test_the_gold_actor_is_reset_with_the_other_overlays(self) -> None:
        """A connector segment from the previous parameter set must not persist."""
        src = SOURCE.read_text(encoding="utf-8")
        assert "refine_connector_actor.SetVisibility(False)" in src

    def test_the_gold_actor_is_published_once_for_both_groups(self) -> None:
        """One gold actor, two polarities: the ascent pass must not erase descent.

        The accumulators are hoisted above the polarity loop and the actor is
        published after it. Publishing inside the loop with a `kind == "ascent"`
        guard works only while the pair stays in that order.
        """
        body = _body_src("_emit_refined_connections")
        hoist = body.index("fb_pts, fb_cells = vtkPoints(), vtkCellArray()")
        loop = body.index("for kind, poly, actor, all_key, sel_key, sel_id, l2_key")
        publish = body.index("refine_connector_poly.SetPoints(fb_pts)")
        assert hoist < loop < publish

    def test_the_refinement_is_checked_against_the_connection_matrix(self) -> None:
        """Step 3 checks its rings against the matrix; Step 4 must too.

        The asymmetry is the whole defect: "show all connections" draws the
        matrix and is complete by construction, while refinement asks the field
        for each matrix connection and can be refused. Without the check the
        operator has to count holes to discover that.
        """
        calls = _calls_in("_refined_connections")
        assert "refinement_coverage" in calls
        assert "connection_edges" in calls
        body = _body_src("_refined_connections")
        assert 'summary["coverage"]' in body
        # Reassigned, not nested-mutated: trame does not push a nested mutation.
        assert "state.connection_refine_stats = {" in body
        assert "state.connection_refine_stats[" not in body

    def test_the_step4_card_states_completeness(self) -> None:
        """The card must state what the boundary is made of, in the same terms.

        "N by the field, M by the connector (gold)" is the on-screen split, and
        the completeness line is now about the only way a boundary CAN be
        incomplete: a connection whose endpoints are not in the CP table.
        """
        src = SOURCE.read_text(encoding="utf-8")
        assert "?.coverage?.n_traced_or_met" in src
        assert "?.coverage?.n_connector_segments" in src
        assert "by the connector (gold)" in src
        assert "Boundary is COMPLETE" in src
        assert "lack CP-table endpoints" in src

    def test_the_refine_switches_bind_in_the_step4_card(self) -> None:
        """Every switch has a widget, in the card the operator reads it from."""
        src = SOURCE.read_text(encoding="utf-8")
        card = src[
            src.index('html.Span("Basins: Step 4 Refine Connections")') : src.index(
                'html.Span("Additional Tools")'
            )
        ]
        for key in REFINE_KEYS:
            assert f'v_model=("{key}",)' in card, key


class TestRefinementLevel2:
    """Level 2 smooths the level-1 boundary, and REPLACES it on screen.

    The contract has three parts the level-1 guards do not cover: the smoothing
    consumes level 1's output (so it must be called with it, and must not be the
    Additional-Tools smoother), the highest enabled level is what gets drawn (not
    both, which would be two boundaries), and the smoothed cache belongs to the
    vertex table like the traced one does.
    """

    L2_KEYS = ("refine_max_boundary_l2", "refine_min_boundary_l2")

    def test_level2_is_not_the_additional_tools_smoother(self) -> None:
        """The operator was explicit: the boundary routines in Additional Tools
        are not reliable and stay in their own section. Level 2 is
        ``connection_smooth``, not the ridge smoother."""
        body = _body_src("_smoothed_connections")
        assert "smooth_boundary_connections" in body
        for forbidden in (
            "refine_ridge_paths",
            "coarse_ridge_curves",
            "refine_ridge_connections",
            "coarse_ridge_connection",
            "gradify_arc",
        ):
            assert forbidden not in body, forbidden

    def test_the_smooth_connections_import_is_aliased(self) -> None:
        src = SOURCE.read_text(encoding="utf-8")
        assert "smooth_connections as smooth_boundary_connections" in src
        assert "smooth_boundary_connections(" in _body_src("_smoothed_connections")

    def test_the_emitter_draws_level2_over_level1(self) -> None:
        """One line per boundary: the highest enabled level replaces the lower."""
        body = _body_src("_emit_refined_connections")
        assert "_smoothed_connections" in body
        # The per-group level-2 switch is read from state, not hardcoded.
        assert "l2_key" in body and "getattr(state, l2_key)" in body
        # And the drawn points come from the smoothed curve when it is on.
        assert "to_global_array" in body
        assert "curves" in body

    def test_the_smoothed_curve_is_scaled_to_the_sphere_radius(self) -> None:
        """``path_unit`` is a UNIT radial; a level-1 point is a world point at R.

        Feeding the unit radials straight into ``to_global_array`` draws the
        smoothed boundary on a radius-1 sphere around the nucleus -- inside the
        molecule -- so turning on level 2 makes a visible boundary VANISH. The
        emitter must scale by ``session.sphere_radius`` before going to world.
        """
        body = _body_src("_emit_refined_connections")
        assert "path_unit * session.sphere_radius" in body

    def test_level2_consumes_level1s_paths(self) -> None:
        """Level 2 smooths the traced polyline, so it is fed level 1's output."""
        body = _body_src("_smoothed_connections")
        assert "refined" in body
        calls = _calls_in("_emit_refined_connections")
        assert "_refined_connections" in calls

    def test_the_smoothed_cache_is_invalidated_with_the_vertex_table(self) -> None:
        """A smoothed boundary from the previous parameter set is a lie."""
        src = SOURCE.read_text(encoding="utf-8")
        site = src.index("runtime_vertex_targets = designate_basin_vertices")
        window = src[site : site + 4200]
        assert "runtime_connection_smoothed.clear()" in window

    def test_the_smoothing_stats_are_exported(self) -> None:
        from gba_topology2.src.params_schema import PARAM_METRIC_KEYS

        assert "connection_smooth_stats" in PARAM_METRIC_KEYS

    def test_the_smoothing_stats_are_reassigned_not_mutated(self) -> None:
        """Same trame rule as level 1: a nested mutation never reaches the card."""
        assert "connection_smooth_stats" in _assigns_in("_smoothed_connections")
        assert "state.connection_smooth_stats[" not in _body_src(
            "_smoothed_connections"
        )

    def test_the_smoothing_stats_are_cleared_with_the_refinement(self) -> None:
        """A warm card beside a cold cache shows numbers for paths not on screen."""
        src = SOURCE.read_text(encoding="utf-8")
        site = src.index("runtime_connection_smoothed.clear()")
        assert (
            'state.connection_smooth_stats = {"descent": None, "ascent": None}'
            in (src[site : site + 400])
        )


# ---------------------------------------------------------------------------
# G. Structural guards on the nested half
# ---------------------------------------------------------------------------


def _tree() -> ast.Module:
    return ast.parse(SOURCE.read_text(encoding="utf-8"))


def _node(name: str) -> ast.FunctionDef:
    for node in ast.walk(_tree()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined in {SOURCE.name}")


def _body_src(name: str) -> str:
    segment = ast.get_source_segment(SOURCE.read_text(encoding="utf-8"), _node(name))
    assert segment is not None, name
    return segment


def _calls_in(name: str) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(_node(name)):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                out.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                out.add(node.func.attr)
    return out


def _assigns_in(name: str) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(_node(name)):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute):
                    out.add(tgt.attr)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute):
            out.add(str(node.target.attr))
    return out


class TestViewerWiring:
    def test_the_rebuild_refreshes_the_pair(self) -> None:
        """v10's fix, widened: refreshing one group from a rebuild is half a
        refresh the moment two groups order against each other."""
        calls = _calls_in("update_topology")
        assert "_refresh_basin_overlays" in calls
        assert "compute_and_show_basin" not in calls
        assert "compute_and_show_max_basin" not in calls

    def test_the_toggle_handler_refreshes_the_pair(self) -> None:
        calls = _calls_in("on_param_change")
        assert "_refresh_basin_overlays" in calls
        assert "compute_and_show_basin" not in calls

    def test_the_refresh_covers_both_groups(self) -> None:
        calls = _calls_in("_refresh_basin_overlays")
        assert {"compute_and_show_basin", "compute_and_show_max_basin"} <= calls

    def test_both_computers_project_and_apply_the_same_group_pass(self) -> None:
        """Each side writes its OWN arc list, then hands the pair to the one
        occlusion pass. A side that drew directly would bypass the order."""
        for name, arcs in (
            ("compute_and_show_basin", "min_basin_arcs"),
            ("compute_and_show_max_basin", "max_basin_arcs"),
        ):
            assigned = _assigns_in(name)
            assert arcs in assigned, f"{name} does not write {arcs}"
            assert "_apply_basin_groups" in _calls_in(name), name
            assert "_project_basin_arcs" in _calls_in(name), name

    def test_the_computers_share_the_rehydrators(self) -> None:
        """Three builders, one implementation each: the centre pool, the ascent
        table, the descent table. Two copies is where a null-safety fix lands on
        one side only.

        The builders sit in ``_ensure_minimum_basins`` / ``_ensure_maximum_basins``
        -- split out of the ``compute_and_show_*`` painters so the CSV export can
        fill both caches without touching the scene -- and the painters must go
        through those ensure helpers.
        """
        for name in ("_ensure_minimum_basins", "_ensure_maximum_basins"):
            calls = _calls_in(name)
            assert "_basin_center_objects" in calls, name
            assert "_rehydrate_ascent_rows" in calls, name
            assert "_rehydrate_descent_rows" in calls, name
        for name, ensure in (
            ("compute_and_show_basin", "_ensure_minimum_basins"),
            ("compute_and_show_max_basin", "_ensure_maximum_basins"),
        ):
            assert ensure in _calls_in(name), name

    def test_the_maximum_side_reads_the_descent_table_for_geometry(self) -> None:
        """A maximum's boundary is traced DOWNHILL from its bounding saddles, so
        the arc points come from the descent (saddle->minimum) table. Reading the
        ascent table for geometry is the two-copies bug this pins out."""
        src = _body_src("compute_and_show_max_basin")
        assert "min_connections_list" in src
        assert "max_connections_list" not in src

    def test_the_minimum_side_reads_the_ascent_table_for_geometry(self) -> None:
        src = _body_src("compute_and_show_basin")
        assert "max_connections_list" in src

    def test_occlusion_is_an_actor_swap_not_a_visibility_flip(self) -> None:
        """VTK draws actors in the order they were added. A visibility flip
        leaves the hidden group in the depth buffer -- the exact artefact the
        rule exists to prevent. The renderer is SHARED with the surface, the
        ports and the CP overlay, so the removal is per-group, never
        RemoveAllViewProps."""
        src = _body_src("_set_basin_visible")
        assert "RemoveActor" in src
        assert "AddActor" in src
        assert "RemoveAllViewProps" not in src
        assert "SetVisibility" not in src

    def test_the_groups_are_closure_locals_not_state(self) -> None:
        """vtkActors are not JSON-safe, and `state` is serialized into SAVE
        PARAMETERS."""
        assert "vtkActor" in _body_src("run_sphere_viewer")
        src = SOURCE.read_text(encoding="utf-8")
        assert "self._min_basin_actors" not in src
        assert "self._max_basin_actors" not in src

    def test_the_class_is_reported_from_the_render_truth(self) -> None:
        """The stats name what was DRAWN, so a group whose rows exist in the
        table but were dropped by occlusion is not reported as visible."""
        src = _body_src("_apply_basin_groups")
        assert "visible[" in src
        assert "classify_basin_connection" in src
        assert "basin_draw_order" in src

    def test_both_show_all_switches_pin_the_pair(self) -> None:
        """The drawer half of "both show-all toggles show both sets": the group
        pass reads the two show-all keys and passes the pinned pair to
        :func:`basin_draw_order`, so the maximum rings no longer supersede the
        minimum rings when both switches are on. Every other combination keeps
        the v11 rule (an empty pinned set)."""
        src = _body_src("_apply_basin_groups")
        assert "show_all_minimum_basins" in src
        assert "show_all_maximum_basins" in src
        assert "pinned" in src
        assert "basin_draw_order(ring_rows, pinned=pinned)" in src

    def test_active_ids_come_from_the_drawn_rows(self) -> None:
        src = _body_src("_apply_basin_groups")
        assert "active_min_basins" in src
        assert "active_max_basins" in src
        assert "endpoint_id" in src

    def test_the_selection_handlers_do_not_write_either_group(self) -> None:
        """v10's incident, generalized.

        The selection overlay used to overwrite the basin group's arc table, and
        the rings vanished a moment after appearing. A selection refresh goes
        through the group computers, which read the toggles and can therefore
        clear -- it never writes the arc lists by hand.
        """
        for name in (
            "select_basin_center",
            "select_basin_center_from_list",
            "clear_basin_center_selection",
        ):
            assigned = _assigns_in(name)
            assert not assigned & {"min_basin_arcs", "max_basin_arcs"}, name
            assert "basin_arcs" not in assigned, name

    def test_selection_refreshes_under_the_toggles_and_clears_without_them(
        self,
    ) -> None:
        """The guarded form of the pair refresh: selecting a centre with a switch
        on draws that centre's ring; selecting with both switches off must still
        run the occlusion pass, which removes every ring."""
        src = _body_src("select_basin_center")
        assert "compute_and_show_basin" in src
        assert "compute_and_show_max_basin" in src
        assert "_apply_basin_groups" in src

    def test_an_empty_group_removes_its_actors(self) -> None:
        """A recompute that yields no rings must not leave the previous
        parameter set's ring on screen -- the failure v10 spent a release
        eliminating."""
        src = _body_src("_set_basin_visible")
        assert "if not rows:" in src

    def test_the_export_writes_both_serializers(self) -> None:
        """A parameter-only file is enough to reproduce the ring (v10's lesson):
        the topology each side draws is exported by the function that draws it."""
        assert "serialize_minimum_basins" in _body_src("compute_and_show_basin")
        assert "serialize_maximum_basins" in _body_src("compute_and_show_max_basin")


def test_module_exports_the_basin_helpers() -> None:
    """The report side and the tests read these names; keep them importable."""
    for name in (
        "occludes",
        "basin_draw_order",
        "classify_basin_connection",
        "basin_ring_gate_deg",
        "basin_ring_color",
        "basin_stats_template",
        "is_basin_only_change",
    ):
        assert callable(getattr(sv, name)), name


# ---------------------------------------------------------------------------
# F. The "for selected" switches with nothing selected.
#
# Six switches in the basin drawer draw the ONE centre named by the current
# selection: the Step 3 connection loop, the Step 4 basin boundary, and the
# Step 4 refined boundary, on both polarities. With no selection they draw
# nothing -- correct, and invisible. The status panel that reports basin state
# opened only for a group that had drawn something, so the operator was left
# with a lit switch, a bare sphere, and no message anywhere. The reported
# symptom was "the option to show boundaries for selected minima and maxima
# does not appear to work".
# ---------------------------------------------------------------------------


class TestSelectionScopedSwitches:
    def test_every_selection_scoped_key_is_a_real_toggle(self) -> None:
        """The table the message is built from must name the drawer's switches.

        A key that is not in BASIN_ONLY_TOGGLES is a switch that rebuilds the
        pipeline (and clears the selection) when clicked, which would make the
        message's advice impossible to follow.
        """
        keys = [k for pair in SELECTION_SCOPED_SWITCHES.values() for k, _ in pair]
        assert len(keys) == 6
        assert set(keys) <= BASIN_ONLY_TOGGLES

    def test_both_polarities_cover_the_same_three_features(self) -> None:
        features = {
            pol: tuple(f for _, f in pair)
            for pol, pair in SELECTION_SCOPED_SWITCHES.items()
        }
        assert features["minimum"] == features["maximum"]
        assert len(features["minimum"]) == 3

    def test_a_selection_clears_the_pending_state(self) -> None:
        def every_switch_is_on(key: str) -> bool:
            return True

        assert (
            selection_scoped_pending(
                "E-MAX_MC1",
                SELECTION_SCOPED_SWITCHES["maximum"],
                every_switch_is_on,
            )
            == []
        )

    def test_no_switch_on_means_nothing_is_pending(self) -> None:
        assert (
            selection_scoped_pending(
                None, SELECTION_SCOPED_SWITCHES["maximum"], lambda key: False
            )
            == []
        )

    def test_the_on_switches_are_named_in_drawer_order(self) -> None:
        on = {
            "show_basin_for_selected_maximum",
            "show_connection_loops_for_selected_maximum",
        }
        out = selection_scoped_pending(
            None, SELECTION_SCOPED_SWITCHES["maximum"], lambda key: key in on
        )
        assert out == ["Connection loop", "Basin boundary"]

    def test_the_message_names_the_switches_and_both_ways_out(self) -> None:
        msg = selection_pending_message(
            "maximum", ["Connection loop", "Basin boundary", "Refined boundary"]
        )
        assert "Connection loop" in msg and "Refined boundary" in msg
        assert "none is selected" in msg
        assert "Step 1" in msg
        assert "show-all" in msg

    def test_no_pending_features_produce_no_message(self) -> None:
        assert selection_pending_message("minimum", []) == ""


class TestClassifyBasinConnectionSelectionPending:
    def test_pending_selection_names_the_missing_selection(self) -> None:
        """The empty group says "select one", not "the field has no ring here"."""
        out = classify_basin_connection(
            "maximum", [], MAX_BASIN_GATE_DEG, selection_pending=True
        )
        assert out["status"] == "no_basin"
        assert "none is selected" not in out["reason"]
        assert "no maximum is selected" in out["reason"]
        assert "Step 1" in out["reason"]

    def test_the_pending_reason_is_also_a_warning(self) -> None:
        """The reason is the actionable half, and warnings are what the drawer shows."""
        out = classify_basin_connection(
            "minimum", [], MIN_BASIN_GATE_DEG, selection_pending=True
        )
        assert out["warnings"] == [out["reason"]]

    def test_not_pending_keeps_the_field_explanation(self) -> None:
        """The pre-existing empty case is untouched: no selection issue, so the
        duality explanation stands."""
        out = classify_basin_connection("maximum", [], MAX_BASIN_GATE_DEG)
        assert "other polarity" in out["reason"]
        assert out["warnings"] == []

    def test_a_drawn_group_ignores_the_flag(self) -> None:
        """The flag explains an EMPTY group; it never edits a drawn one."""
        out = classify_basin_connection(
            "maximum", [_ring("maximum")], MAX_BASIN_GATE_DEG, selection_pending=True
        )
        assert out["status"] == "bounded"
        assert out["n_rings"] == 1


class TestBasinSelectionPendingPredicate:
    def test_for_selected_on_with_no_selection_is_pending(self) -> None:
        assert basin_selection_pending(None, True, False) is True

    def test_show_all_makes_the_selection_irrelevant(self) -> None:
        assert basin_selection_pending(None, True, True) is False

    def test_a_selection_resolves_it(self) -> None:
        assert basin_selection_pending("E-MIN_MC2", True, False) is False

    def test_switch_off_is_never_pending(self) -> None:
        assert basin_selection_pending(None, False, False) is False


class TestSelectionPendingIsWiredUp:
    """The nested half: the group pass computes the state and the drawer shows it."""

    def test_the_group_pass_publishes_the_pending_state(self) -> None:
        src = _body_src("_apply_basin_groups")
        assert "selection_scoped_pending" in src
        assert "basin_selection_pending" in src
        assert "selection_pending=" in src

    def test_the_state_key_is_seeded(self) -> None:
        """An undefined state attribute is `undefined` in the browser, and the
        template dereferences it -- the half-drawn-card incident."""
        src = SOURCE.read_text(encoding="utf-8")
        assert 'state.basin_selection_pending = {"minimum": "", "maximum": ""}' in src

    def test_the_panel_opens_for_a_pending_group(self) -> None:
        """The v_if that hid the message: `active_*_basins.length > 0` is false
        in exactly the state that needs the sentence."""
        src = SOURCE.read_text(encoding="utf-8")
        # The panel is built in a loop over the two polarities, so the key is
        # interpolated from the loop variable, not spelled out per polarity.
        assert "basin_selection_pending['{_pol}']" in src
        assert src.count("basin_selection_pending['{_pol}']") >= 2

    def test_the_step_3_card_shows_the_message_too(self) -> None:
        """The loop switches live in the Step 3 card, and its stats block prints
        `4 / 4` rings next to the empty screen -- the number that makes an empty
        screen look like a bug rather than a missing selection."""
        src = SOURCE.read_text(encoding="utf-8")
        card = src[src.index("Basins: Step 3 Vertex Targets") :]
        step4 = card.index("Basins: Step 4")
        assert "basin_selection_pending" in card[:step4]


class TestWedgeZone0FlatFieldFallback:
    """Surface-only arrays zero-padded in Zone 0 must fall back to density."""

    def test_flat_zone0_field_falls_back_to_electron_density(self) -> None:
        body = _body_src("_wedge_zone0_field")
        assert "np.ptp" in body
        assert 'resolve_zone0_field("", names)' in body
        assert "is flat; tracing" in body
