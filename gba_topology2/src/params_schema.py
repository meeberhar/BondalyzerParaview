"""Parameter Snapshot Schema for gba_topology2.

The sphere viewer can export its complete observable state to JSON ("Save
Parameters") and read it back ("Load Parameters"). This module owns the
*format* of that snapshot, so the viewer, the headless diagnostic runner and
the tests all agree on one definition instead of three copies.

The snapshot has five top-level sections:

``schema_version``
    Bumped on any breaking change to the layout below, so a stale file is
    rejected rather than silently misread.
``params``
    Every editable control, split into ``bools`` / ``floats`` / ``strings``
    by the type its widget produces. This is the only section that is fed
    back into the viewer's state.
``context``
    The run context: the absolute .plt path, the atom number and the
    discovered condensed field list. A loader uses it to decide whether a
    different file or atom has to be opened.
``camera``
    The view camera (direction, zoom, projection), stored relative to the
    atom's nucleus so it travels with the atom when a different file or atom
    is loaded. Optional: files written before the camera existed still load.
``derived_metrics`` / ``selection``
    Diagnostics captured at observation time. These are outputs, never inputs:
    a loader must not feed them back into the pipeline.
``local_overrides``
    Optional manual layer (schema v20): local combines and CP position moves.
    Absent in older files, which means "no overrides".

Everything here is pure and UI-free, so the format can be exercised without a
browser, a render window or a viewer instance.
"""

from __future__ import annotations

import json
import os
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from gba_topology2.src.camera_state import (
    CameraState,
    camera_section_to_dict,
)

__all__ = [
    "ARC_GRADIFY_STAT_KEYS",
    "DEFAULT_UI_STATE",
    "PARAMS_SCHEMA_VERSION",
    "PARAM_BOOL_KEYS",
    "PARAM_CONTEXT_STRING_KEYS",
    "PARAM_CONTROL_KEYS",
    "PARAM_FLOAT_KEYS",
    "PARAM_LEGACY_SCHEMA_VERSIONS",
    "PARAM_LOCAL_OVERRIDES_SECTION",
    "PARAM_METRIC_KEYS",
    "PARAM_OPTIONAL_STRING_KEYS",
    "PARAM_STRING_KEYS",
    "RIDGE_PROBE_STAT_KEYS",
    "TRACE_CONNECTOR_STAT_KEYS",
    "default_params_path",
    "load_params_from_dict",
    "make_arc_gradify_stats",
    "make_ridge_probe_stats",
    "make_trace_connector_stats",
    "normalize_local_overrides",
    "normalize_payload_sections",
    "save_params_to_dict",
    "snapshot_timestamp",
    "timestamp_slug",
    "unique_params_path",
]

#: Optional top-level snapshot section carrying the operator's manual
#: overrides (local combines and CP position moves).  Absent in files saved
#: before schema v20, which means "no overrides".
PARAM_LOCAL_OVERRIDES_SECTION = "local_overrides"


def normalize_local_overrides(raw: Any) -> dict[str, Any]:
    """Return a validated, JSON-safe local-overrides section.

    The section is optional and forward-tolerant: anything malformed or absent
    reads as "no overrides", so a snapshot from before the feature (or a file
    the operator hand-edited) still loads.  Valid entries are copied shallowly
    into new dicts so callers cannot mutate a shared default.

    Args:
        raw: The ``local_overrides`` value from a snapshot, or None.

    Returns:
        Dict ``{"combines": [...], "moves": [...]}`` with only well-formed
        entries kept:
        ``combines`` entries are ``{"id": str, "unit_ids": [str, ...]}`` with
        at least two ids; ``moves`` entries are ``{"target_id": str,
        "position": [float, float, float]}``.
    """
    combines: list[dict[str, Any]] = []
    moves: list[dict[str, Any]] = []
    if not isinstance(raw, dict):
        return {"combines": combines, "moves": moves}

    raw_combines = raw.get("combines")
    if isinstance(raw_combines, list):
        for entry in raw_combines:
            if not isinstance(entry, dict):
                continue
            cid = entry.get("id")
            unit_ids = entry.get("unit_ids")
            if not isinstance(cid, str) or not cid:
                continue
            if not isinstance(unit_ids, list):
                continue
            cleaned = [u for u in unit_ids if isinstance(u, str) and u]
            if len(cleaned) < 2:
                continue
            combines.append({"id": cid, "unit_ids": cleaned})

    raw_moves = raw.get("moves")
    if isinstance(raw_moves, list):
        for entry in raw_moves:
            if not isinstance(entry, dict):
                continue
            target = entry.get("target_id")
            pos = entry.get("position")
            if not isinstance(target, str) or not target:
                continue
            if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                continue
            coords: list[float] = []
            ok = True
            for c in pos:
                if isinstance(c, bool) or not isinstance(c, (int, float)):
                    ok = False
                    break
                coords.append(float(c))
            if not ok:
                continue
            moves.append({"target_id": target, "position": coords})

    return {"combines": combines, "moves": moves}


# Canonical baseline for every interactive control in the viewer. Consumed
# both by the initial state seeding in ``run_sphere_viewer`` and by the
# "Reset to Defaults" action, so the two can never drift apart.
# NOTE: "selected_field" is intentionally absent -- the default field is data
# dependent (the first discovered condensed array) and supplied at runtime.
DEFAULT_UI_STATE: dict[str, Any] = {
    # Field & mesh display
    "show_flood": True,
    "show_contours": True,
    "show_sphere_wire": False,
    "num_contours": 20,
    # Step 1: Morse detection
    "show_cps": True,
    "show_maxima": True,
    "show_minima": True,
    "show_saddles": True,
    "cp_glyph_scale": 0.5,
    # Step 2: Micro-clustering
    "k_pitch": 2.0,
    "show_rings": True,
    # Step 4: Saddle-string / corridor aggregation
    "aggregate_strings": False,
    "k_bridge": 3.0,
    # Step 4b: Neutral-pair annihilation. Bridging owns elongated corridors;
    # this stage pairs nearby opposite-index standalone units by distance alone
    # (k_pair * delta_theta), so Step 6 annihilates them.
    "reduce_neutral_pairs": False,
    "k_pair": 2.5,
    # Step 5: Catastrophes & excision boundary ports
    "show_catastrophes": False,
    "show_ports": False,
    "cat_barrier_tol": 0.005,
    "cat_angular_tol_mult": 4.0,
    # Step 6: Effective CP reduction & harmonic nudge
    "reduce_catastrophes": False,
    "reduce_multi_clusters": True,
    "nudge_cp_positions": False,
    "perfect_port_angles": False,
    "nudge_max_pitch": 1.5,
    # Basin Locator Step 2: saddle separatrix launch seeds. Seeds launch from
    # each saddle's excision boundary, expanded until the port signature is pure.
    # The ring step, ceiling and sample count are deliberately NOT controls: they
    # are module constants in excision_launch_seeds, because the topology found
    # must not depend on operator tuning.
    "show_launch_seeds": False,
    # Basin Locator Step 3: maximum connections. Each ascent branch extrapolates
    # a great-circle ray and claims the maximum it points at; the arcs are drawn
    # only from the SELECTED maximum, so this is an inspection overlay. The arc
    # length cap is likewise a module constant (max_connection.MAX_ARC_DEG, in
    # degrees), not a slider, for the same reason as the ring geometry above.
    "show_max_saddle_arcs": False,
    # Basin Locator Step 6: the coarse structural curve. A gradient-traced
    # connector is an ascent at one mesh pitch per step, so it carries the
    # integrator's step size as chatter and, on a spiralling field, as winding.
    # This replaces each CYAN connector with one smooth spherical curve through its
    # structural nodes -- the launch port, the maximum, the detected corners (which
    # stay sharp), the transited excision centres, and points spaced several mesh
    # pitches along the arc between them. Geodesic connectors are never touched -- a
    # great circle is not an approximation of anything. Off by default: the traced
    # ascent is the measurement and the curve is an interpretation of it, and the
    # operator must be able to see both.
    #
    # The key name is kept from the Entry-058 transverse nudge that this replaced.
    # The semantic change is invisible to the file format: every snapshot on disk
    # has this control OFF, so a v6 snapshot replays identically, and a snapshot
    # saved with it on asks for "the interpretation of the ascent", which is what
    # this is. Renaming it would force a v7 for no change in what a file means.
    "refine_ridge_paths": False,
    # Basin Locator Step 6, the coarse rendering. The structural curve: ONE smooth
    # spherical curve through a handful of nodes -- the launch port, the maximum, the
    # detected corners (which stay sharp), the transited excision centres, and points
    # spaced NODE_PITCH mesh pitches along the arc between them. Where the fidelity
    # smoother preserves the ascent and removes only mesh-scale chatter, this replaces
    # it: the exact path of the ascent is a property of the integrator's step size, and
    # the 3D representation wants the connection. The node spacing is a low-pass
    # filter's cutoff, not a density knob -- at 1 pitch a spiralling connector is
    # reproduced almost exactly (65935 of 66010 deg of turning), at 8 it is filtered to
    # 651 deg. Takes precedence over refine_ridge_paths when both are on, since the
    # two are alternative descriptions of the same drawn line.
    "coarse_ridge_curves": False,
    # Ridge PROBE (diagnostic). Marks, on the SELECTED connector, the sharp
    # continuous bends (black) and the ridge the field puts beside the traced path
    # (white), computed from the Hessian of log f over a wide disc. The path is NOT
    # moved: this measures how far off-crest the ascent runs -- the drift the
    # smoother deliberately leaves alone, since removing a tooth is a change to the
    # path's shape, not a shift across it. Off by default; it costs one disc fit per
    # sample on the visible paths only.
    "probe_ridge_points": False,
    # ARC GRADIFICATION (basin Step 3). The geodesic connector is the ray's answer
    # about an ENDPOINT, drawn as a great circle; the great circle is not a gradient
    # path, and on a field whose crests curve it cuts across the contours. This bends
    # it onto the crest WITHOUT moving its endpoints -- the probe's own criterion at
    # N free nodes, refusals carried from their accepted neighbours, CP-centre and
    # excision-region ground pinned on the great circle (see
    # ``ridge_refiner.gradify_arc``). The connection's IDENTITY is therefore
    # untouched: which saddle, which maximum, which basin boundary it bounds. Off by
    # default, because the straight arc is the measurement of the ray and a gradified
    # arc is a statement about the field; and it costs one disc fit per node per arc.
    "gradify_arcs": False,
    # Free nodes per arc -- a BUDGET, spent on the measurable ground between the
    # pins, in proportion to each span's arc length. 20 is the operator's number.
    # It is a count, not a spacing: on a 12 pitch span the steps land at ~0.6 pitch,
    # which is DENSER than the traced connectors the Step 6 smoother eats, and the
    # emitted line is walked to one pitch so the smoother's pitch-scaled windows see
    # the whole bend.
    "arc_gradify_nodes": 20.0,
    # GRADIENT TRACED CONNECTORS (basin Step 3). The straight great-circle arc is
    # the ray's answer about an ENDPOINT, not a gradient path: on a field whose
    # crests curve it cuts across the contours. This traces the connector with the
    # field instead -- uphill from the saddle's port for an ascent, downhill for a
    # descent -- and DRAWS the traced path. The ray is not discarded: it still runs
    # and still names a candidate maximum or minimum, but as a HYPOTHESIS. A trace
    # that arrives there vindicates the ray; one that arrives elsewhere moves the
    # association and the ray's id stays on the record (``ray_predicted_id``); one
    # that arrives nowhere leaves the ray's verdict standing, with the traced stub
    # drawn beside the dim straight connector. Off by default: it changes the basin
    # ADJACENCY on any field where the ray and the field disagree, and it costs one
    # integration per branch. Independent of ``gradify_arcs`` -- a traced path is
    # already a gradient path, so gradifying it would bend the same geometry twice.
    "trace_connectors": False,
    # Minimum basin boundaries: visualization of closed cycles enclosing each
    # minimum CP in the connection topology. Show individual minimum or all at once.
    "show_basin_for_selected_minimum": False,
    "show_all_minimum_basins": False,
    # Maximum basin boundaries (basin v11): the same rule read from the other end,
    # so the same two switches exist for the hill side. Defaults are False on BOTH
    # sides -- a maximum's ring is drawn only when asked, and a snapshot that says
    # nothing says "off", which is why the old file's silence is not a mismatch.
    "show_basin_for_selected_maximum": False,
    "show_all_maximum_basins": False,
    # Basin Locator Step 4: basin VERTEX targets. Every launch branch designates
    # the nearest same-polarity extremum in the direction its seed points at -- a
    # maximum for each ascent branch, a minimum for each descent branch -- and
    # the arcs are drawn only from the SELECTED saddle, so this too is an
    # inspection overlay. The pool size, the tie margin and the direction cone
    # are module constants in basin_vertex, not controls: which extrema are a
    # basin's vertices is a property of the field, and a topology that moves when
    # a slider moves cannot be diagnosed from a saved snapshot.
    "show_basin_vertices": False,
    # Basin Locator Step 3 (was Step 4): the CONNECTION loops. The vertex-target
    # table is the operator's settled statement of which extremum each saddle
    # feeds, and its separatrices tile the sphere, so the descent branches close
    # into one ring per maximum and the ascent branches into one ring per
    # minimum. These four switches draw those rings; the enclosed CP is a theorem
    # away, not a heuristic, so a ring count that disagrees with the CP count is
    # a real finding and is reported. They are overlays on the vertex table, not
    # basin BOUNDARIES: the boundary refinement tools (sawtooth smoothing, ridge
    # probes, gradient connectors, gradification) are Step 4's, and a ring here
    # is the connection the operator verified, not a curve that was traced.
    # Defaults are False on all four -- a ring is drawn only when asked.
    "show_all_max_connection_loops": False,
    "show_all_min_connection_loops": False,
    "show_connection_loops_for_selected_maximum": False,
    "show_connection_loops_for_selected_minimum": False,
    # Basin Locator Step 4 (REFINEMENT LEVEL 1): replace a connection's great arc
    # with the field's own path. The gate is the Step 2 launch seed's AIM -- the
    # cross-track angle the vertex table already records -- because a seed that
    # points at its target needs no field at all, and a seed that points 22 degrees
    # away is a straight line through a field that has no such ridge. Above the
    # gate the connection stays a great circle; below it the path is traced from
    # BOTH ends and any gap between the legs is closed with a great circle. The
    # result is a better approximation to the real gradient path and is explicitly
    # NOT smooth -- smoothing is refinement level 2's job.
    #
    # Two groups, because a maximum's boundary is made of DESCENT connections and a
    # minimum's of ASCENT ones, and on a real dataset they behave completely
    # differently: on the Pd test snapshot every ascent connection is straight (its
    # seed aims at its minimum to within 0.02 degrees) while every descent
    # connection is curved and must be traced. Defaults are False -- tracing costs
    # a field sample every mesh pitch, and a boundary is drawn only when asked.
    # "Selected" narrows the drawing to the ring around the CP on screen; the
    # refinement itself always covers the whole group.
    "refine_max_boundary": False,
    "refine_min_boundary": False,
    # REFINEMENT LEVEL 2: smooth the level-1 boundary. Level 1 answers "where does
    # the gradient go?" and its polyline carries everything the integrator carried
    # -- the sawtooth of a flat ridge, the kink where a leg hands over to its
    # closing arc. Level 2 answers "what is the shape of this connection?": it
    # takes nodes that say where the connection GOES (evenly spaced along the arc,
    # at the CENTRE of every excision region it transits with brackets a pitch or
    # two outside, and bracketing every kink) and replaces everything between them
    # with one smooth spherical curve.
    #
    # Gated on level 1: level 2 smooths the level-1 polyline, so a level-2 switch
    # with its level-1 switch off has nothing to smooth and does nothing. And
    # "show refine" always draws the HIGHEST enabled level -- the level-2 curve
    # REPLACES the level-1 line, it is not drawn alongside it, because two lines
    # through the same boundary is two boundaries on screen.
    #
    # This is what the two Additional-Tools smoothing switches ("Smooth Sawtooth
    # Chatter", "Coarse Structural Curves") do for a CONNECTOR, merged into one
    # option for the basin boundary. Those switches stay in Additional Tools
    # untouched as connector diagnostics.
    "refine_max_boundary_l2": False,
    "refine_min_boundary_l2": False,
    "show_refined_for_selected_maximum": False,
    "show_refined_for_selected_minimum": False,
    # Show the connections the gate kept as great circles. Off by default, so what
    # is on screen under a refine switch is what the FIELD produced -- and turning
    # it on is how the operator sees which connections the field refused to trace.
    # A MARKER, not a layer: on, a segment the connector carries is drawn in gold;
    # off, the same segment is drawn in the boundary's own hue. It can never remove
    # geometry -- that is what produced "the refined basin boundaries are incomplete
    # ... I need a full boundary" on arwen.plt atom 4, and a snapshot saved with the
    # switch off must not be able to reproduce it. Defaults on so the split is
    # visible.
    "show_refined_geodesic_fallbacks": True,
    # Boundary Overlay: the three switches that draw an IMPORTED boundary. These
    # are the only overlay keys in the snapshot: the overlay's GEOMETRY lives in
    # its own .overlay.json file (that is what the export writes), and a params
    # file that carried ring coordinates would be two sources of truth for one
    # boundary. What belongs here is which layer was loaded and which parts of it
    # were on screen, so a snapshot reproduces the picture.
    #
    # They are in DEFAULT_UI_STATE (hence PARAM_BOOL_KEYS, hence the snapshot) and
    # in BASIN_ONLY_TOGGLES: an imported boundary is drawn from the file, not from
    # the pipeline, so toggling it must not rebuild the Morse analysis -- and it is
    # the rebuild that would clear the layer the operator is looking at.
    "show_overlay_max": False,
    "show_overlay_min": False,
    "show_overlay_cps": False,
}

# Schema version of the JSON file written by the "Save Parameters" button.
# Bump on any breaking change to the layout below so loaders can reject
# stale files instead of silently misreading them.
#
# Version 1 covers the original layout (params / context / derived_metrics /
# selection). The "camera" section was added later as an *optional* section,
# so it did not warrant a version bump: files without it still load, and
# files with it are recognised by the presence of the key.
#
# Version 2 adds the excision ring controls. Adding a control is breaking on its
# own: load_params_from_dict requires every control key to be present, so a
# version 1 file would fail with a confusing "Missing parameter
# 'ring_samples'" KeyError. Bumping makes the rejection a clear version message.
#
# Version 3 adds the maximum-connection overlay control. Because the snapshots we
# diagnose WITH are version 2 files on disk, version 2 is admitted as a legacy
# version (see PARAM_LEGACY_SCHEMA_VERSIONS) and its absent controls are filled
# from DEFAULT_UI_STATE, so an existing observation still reproduces.
#
# Version 4 added the connector-refinement control. That step was reverted -- the
# refinement will be rebuilt differently -- so the control is gone from
# DEFAULT_UI_STATE, but snapshots saved while it existed are still on disk. v4 is
# admitted as legacy: the loader reads the keys it knows and ignores the one it
# no longer has, so an observation made with refinement on still opens and
# reproduces the pipeline it describes.
#
# Version 5 adds the ridge-refinement control (refine_ridge_paths), the rebuilt
# Step 6. Version 3 is the one that matters as legacy: every ethene3 and Pd_20K
# snapshot on disk is v3, and a control invented after them had exactly one value
# on screen -- its default, off -- so filling it is the faithful reading.
#
# Version 6 adds the ridge-probe control (probe_ridge_points). Version 5 is
# admitted as legacy for the same reason v3 was: a snapshot predating the control
# shows it off, which is its default.
#
# Version 7 adds the coarse structural curve (coarse_ridge_curves). It is a NEW key
# rather than a new meaning for refine_ridge_paths, and the reason is evidence, not
# tidiness: the ethene3 snapshots on disk were saved with refine_ridge_paths ON, and
# their recorded connection_stats reproduce the FIDELITY smoother exactly
# (n_refined 4, total_turn_after_deg 5987.902, max_refine_shift_deg 0.898 -- all four
# match to the last digit). Overloading the key would replay those snapshots with
# geometry that was never on screen, which is the one thing a snapshot must not do.
# Version 6 is admitted as legacy: it predates coarse_ridge_curves, so the control
# was off, which is its default, and the snapshot replays the line it recorded.
#
# Version 8 exports the ridge probe's OUTPUT (derived_metrics.ridge_probe_stats), not
# just its switch. No control key was invented, so the strict/legacy split is
# unaffected: metrics are outputs the loader never feeds back into the pipeline, and
# a v7 file simply has no probe block to compare. v7 is admitted as legacy because
# every snapshot on disk predates the export, and the absence of a measurement is not
# a measurement of zero -- diagnose_params reports "no comparable metric" for those
# files rather than a mismatch.
# Version 8 exports the ridge probe's OUTPUT (derived_metrics.ridge_probe_stats), not
# just its switch. No control key was invented, so the strict/legacy split is
# unaffected: metrics are outputs the loader never feeds back into the pipeline, and
# a v7 file simply has no probe block to compare. v7 is admitted as legacy because
# every snapshot on disk predates the export, and the absence of a measurement is not
# a measurement of zero -- diagnose_params reports "no comparable metric" for those
# files rather than a mismatch.
#
# Version 9 exports the structures behind the minimum-basin visualization:
# max_connections_list (the saddle->max arc table, arc geometry included),
# basin_centers_list, and the derived connection_graph / minimum_basins. Basin
# boundaries are cycles in that graph, so a saved observation is not verifiable
# without it -- toggles that render nothing were undiagnosable from the file.
# All four are METRICS, not controls: absent sections in an older file mean the
# feature did not exist, never a computed-empty. v8 is admitted as legacy for the
# same reason v7 was: every snapshot on disk predates the export.
#
# Version 10 exports the descent connector: min_connections_list (the saddle->min
# drain table -- the basin adjacency itself, arc geometry included) and its
# summary descent_connection_stats. basin v10 bounds a minimum's basin by the
# ascent arcs at the saddles that DRAIN into it, so a saved observation is not
# verifiable without the drainage: v9 recorded the arcs and rebuilt the ring from
# spatial proximity (the k=3 nearest saddles), which saturated on few-saddle
# systems and could not be diagnosed from the file. v9 is admitted as legacy: it
# has no descent table, so the loader's replay reports its basins as
# un-derivable-by-v10 rather than reconstructing them from the rule v10 rejected.
#
# Version 11 exports the maximum basin group: the ring/shell rows it draws
# (max_basin_arcs), which centres are on screen (active_max_basins), the shared
# occlusion classification (basin_group_stats, per polarity), and
# selected_maximum_id. v10 shipped the rings for minima only, so a saved
# observation of a hill's boundary was -- literally -- unrecordable: the file had
# the arcs it drew for the valley side and nothing for the hill side, while the
# screen showed both. v10 is admitted as legacy: its two new toggles are absent
# and fill to False, which is what the v10 screen did with them (nothing), and
# the metrics it lacks are absent because the feature did not exist, never
# computed-empty.
#
# Version 12 adds the arc-gradification controls (gradify_arcs, arc_gradify_nodes)
# and exports what they measured (derived_metrics.arc_gradify_stats). v11 is admitted
# as legacy: the switch did not exist, so it fills to False, and a v11 file replays
# exactly the gold great circles it recorded. The metric is absent from those files
# because the measurement was never made -- diagnose_params reports "no comparable
# metric" for them, not "0", which is the v8 rule for a probe that did not run.
#
# Version 13 adds the gradient-traced connectors (trace_connectors) and exports what
# they found (derived_metrics.trace_connector_stats): how many branches were traced,
# how many arrived, and how many DISAGREED with the ray the straight arc came from.
# v12 is admitted as legacy: the switch fills to False, so a v12 file replays the
# straight arcs it recorded. The metric is absent there because no trace was run.
#
# Version 14 adds the basin VERTEX overlay (show_basin_vertices) and exports the
# table it draws (derived_metrics.basin_vertex_list), the selection's arcs
# (basin_vertex_arcs_list) and the summary (basin_vertex_stats). A vertex is a NEW
# relation -- the extremum a launch branch
# is a corner of, named from the seed's direction rather than from the first disc
# the ray enters -- and it is not recoverable from the Step 3 table: Step 3 answers
# with occlusion and "no target", and a vertex exists precisely where Step 3 says
# nothing. v13 is admitted as legacy: the switch did not exist, so it fills to
# False, and a v13 file replays exactly the arcs it recorded. The two metrics are
# absent from those files because the measurement was never made, which
# diagnose_params reports as "no comparable metric", not as a zero.
# Version 15 moves the VERTEX TARGET overlay from Step 4 to Step 3, right after
# the launch seeds, and adds the four CONNECTION LOOP switches that draw the rings
# the vertex-target table implies. The rename is the point: at this stage of the
# workflow the arcs are CONNECTIONS -- the association the targeting rule
# designates and the operator verifies by eye -- and only in Step 4 do they become
# BOUNDARIES, after smoothing, ridge probing, gradient tracing and gradification
# have refined them. v14 is admitted as legacy: the four switches did not exist,
# so they fill to False, and a v14 file replays exactly the vertex arcs it
# recorded. The loop metrics (derived_metrics.connection_loop_stats) are absent
# from those files because the decomposition was never run, which diagnose_params
# reports as "no comparable metric", not as a zero.
# Version 16 adds the REFINEMENT LEVEL 1 switches: the two group switches that
# replace a connection's great arc with the field's own path, the two
# selected-CP switches that narrow the drawing to the ring around the CP on
# screen, and the switch that reveals the great-circle fallbacks. It exports what
# the pass concluded (derived_metrics.connection_refine_stats): the per-method
# counts, the worst closing leg, the curvature ratio, and the warnings. The
# refinement is not recoverable from any other section -- it is a property of the
# field along each connection, measured by tracing -- so a file that predates it
# has no way to state it. v15 is admitted as legacy: the five switches did not
# exist, so they fill to False, and a v15 file replays exactly the arcs it
# recorded.
#
# Version 17 adds refinement LEVEL 2: refine_max_boundary_l2 and
# refine_min_boundary_l2, which smooth the level-1 boundary through nodes (see
# ``connection_smooth``). The name of the existing pair is unchanged -- what
# "refine a boundary" meant in v16 is level 1 in v17, and the level-2 switches are
# additive. v16 is admitted as legacy: the two switches did not exist, so they fill
# to False, and a v16 file replays exactly the level-1 boundaries it recorded.
#
# Version 18 adds the three IMPORTED-overlay switches (show_overlay_max,
# show_overlay_min, show_overlay_cps), which draw a boundary loaded from an
# .overlay.json beside the .plt. v17 is admitted as legacy: the switches did not
# exist, so they fill to False, and a v17 file replays without the overlay layer.
# The overlay's geometry is deliberately NOT part of the snapshot -- it is a
# separate artifact with its own schema version, and a params file that copied
# ring coordinates would let one boundary have two sources of truth.
#
# Version 21 nests the payload into ``settings`` / ``input`` / ``output``
# sections (controls + selection, run context + mesh descriptors, derived
# metrics) so a per-atom/per-field viewer-memory entry reads as one coherent
# record, while keeping every v20 control and the top-level ``local_overrides``
# section. v18, v19 and v20 are admitted as legacy:
# ``normalize_payload_sections`` folds a flat pre-v21 payload into the v21
# section names on load, so every old snapshot stays restorable.
PARAMS_SCHEMA_VERSION = 21

# Older schema versions that still load, with absent controls defaulted. A
# snapshot is a record of what was ON SCREEN, so refusing to read a file written
# before a control was invented destroys the evidence. The current version stays
# strict: a truncated CURRENT file is a bug to surface, not a gap to paper over.
# v20 removes the neutral-pair barrier gate (distance only) and adds the
# optional ``local_overrides`` section (manual combines and CP position moves).
PARAM_LEGACY_SCHEMA_VERSIONS: frozenset[int] = frozenset(
    {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
)

# Every editable control, in DEFAULT_UI_STATE's canonical order.
PARAM_CONTROL_KEYS: tuple[str, ...] = tuple(DEFAULT_UI_STATE)

# Type coercion tables: the viewer state is duck-typed, so the export pins
# each control to the JSON type its widget produces (switch -> bool,
# slider -> float, select -> str). Every control key must appear in exactly
# one table; the module-level checks below enforce that at import time.
PARAM_BOOL_KEYS: frozenset[str] = frozenset(
    k for k, v in DEFAULT_UI_STATE.items() if isinstance(v, bool)
)
PARAM_FLOAT_KEYS: frozenset[str] = frozenset(
    k
    for k, v in DEFAULT_UI_STATE.items()
    if isinstance(v, (int, float)) and not isinstance(v, bool)
)
# No control produces a string today: every selector in the viewer is
# data-dependent and lives in PARAM_CONTEXT_STRING_KEYS. Derived from the
# defaults so the first str widget registers itself.
PARAM_STRING_KEYS: frozenset[str] = frozenset(
    k for k, v in DEFAULT_UI_STATE.items() if isinstance(v, str)
)
if set(PARAM_BOOL_KEYS | PARAM_FLOAT_KEYS | PARAM_STRING_KEYS) != set(
    PARAM_CONTROL_KEYS
):
    raise RuntimeError(
        "PARAM_*_KEYS tables must cover exactly the DEFAULT_UI_STATE controls"
    )

# Data-dependent string control, supplied at runtime (absent from
# DEFAULT_UI_STATE), exported under params["strings"].
#
# ``overlay_last_imported_path`` is the .overlay.json the operator loaded, and it
# is a PATH, not geometry: the snapshot records which layer was on screen so a
# saved session restores it, and the ring coordinates stay in the overlay file,
# which has its own schema version. One boundary, one source of truth.
PARAM_CONTEXT_STRING_KEYS: tuple[str, ...] = (
    "selected_field",
    "overlay_last_imported_path",
)

# Context strings a snapshot may omit. ``selected_field`` must always be present
# -- a snapshot that does not name its field is not reproducible -- but an
# overlay is optional, and a file written before the feature (or a session that
# never loaded one) has nothing to say. Absent means "no layer", which is "".
PARAM_OPTIONAL_STRING_KEYS: frozenset[str] = frozenset({"overlay_last_imported_path"})

# Derived metric snapshots copied verbatim into the export. These are
# pipeline outputs, not inputs: the loader returns them for diagnostics but
# they must never be fed back into state.update().
PARAM_METRIC_KEYS: tuple[str, ...] = (
    "geom_info",
    "morse_counts",
    "display_counts",
    "reduction_stats",
    "launch_stats",
    "connection_stats",
    # The ridge probe measures the ascent beside the connectors on screen, and
    # until now the ONLY record of that measurement was the pixels in the drawer.
    # Saving it makes a diagnostic observation citable: the switch was already in
    # the snapshot, but a switch says what was asked for, not what was found.
    "ridge_probe_stats",
    # The arc gradification's numbers: how many straight connectors the field let it
    # bend, how far the steps were, how many nodes were measured (``n_moved``) versus
    # inherited (``n_carried``), and the RESIDUAL -- the same criterion asked a second
    # time at the bent positions, i.e. the arc's error as a gradient path. A switch
    # says what was asked for; this says what the field answered, and it is the number
    # a later low-order-polynomial representation (method 3) will be scored against.
    "arc_gradify_stats",
    # The gradient-traced connectors' numbers: how many branches were traced, how
    # many arrived, how many stalled or ran out of budget, and -- the one that
    # matters -- how many arrived somewhere OTHER than the maximum the straight ray
    # predicted. A switch says what was asked for; this says whether the field
    # agreed with the straight line, which is the question the trace exists to ask.
    "trace_connector_stats",
    # The saddle->max arc table and the CP table it is scored against. These are
    # the raw material of the minimum-basin boundaries: a saved observation that
    # shows basin cycles must carry the arcs, their geometry, and the minima they
    # enclose, or the file cannot be checked against the screen.
    "max_connections_list",
    "basin_centers_list",
    # Derived topology, serialized by basin_boundary.serialize_* (shared with
    # diagnose_params so the two files diff field-for-field): the graph as
    # saddle_id -> outgoing arcs, and each minimum's boundary cycle.
    "connection_graph",
    "minimum_basins",
    # basin v11: the hill side of the same rule. The viewer draws a maximum's
    # boundary ring, so the replay must produce it -- and it costs nothing, since
    # find_maximum_basins consumes the two tables stage_minimum_basins already
    # builds. Saved with them, a ring on a hill is citable from the file.
    "maximum_basins",
    # Live basin-boundary validity verdicts (topology_validator): closed
    # alternating saddle cycles per basin plus the global flag. Saved so a
    # snapshot that showed INVALID rings replays to the same verdicts.
    "topology_validation",
    # basin v10: the descent drain table (the adjacency) and its summary.
    # Absent in a v9-era file -- the feature did not exist, never computed-empty.
    "min_connections_list",
    "descent_connection_stats",
    # basin v11: what the two basin GROUPS drew and what the shared classifier
    # said about them. The arc lists are render truth (the screen shows exactly
    # what the gate warns about), basin_group_stats is the report; both are saved
    # so a ring drawn for a maximum is citable, not just visible.
    "min_basin_arcs",
    "max_basin_arcs",
    "active_min_basins",
    "active_max_basins",
    "basin_group_stats",
    # basin Step 4: the vertex table, the arcs the selection drew, and the summary.
    # A vertex is not derivable from the Step 3 table -- Step 3 answers with
    # occlusion and "no target", and a vertex exists precisely where Step 3 says
    # nothing -- so a saved observation of the vertex overlay is unverifiable
    # without the table it drew. The per-branch POOL travels with each row, which
    # is the evidence for the verdict: the runner-up's distance is what makes a
    # "unique" target unique, and a margin of zero is what makes one ambiguous.
    "basin_vertex_list",
    "basin_vertex_arcs_list",
    "basin_vertex_stats",
    # basin Step 3: the CONNECTION LOOP findings, per kind. The rings themselves
    # are geometry the operator can re-chain from basin_vertex_list, so what is
    # worth saving is the VERDICT: the crossing count that gated discovery, the
    # ring count against the CP count, and the names of the CPs whose ring failed
    # to close. A short count is a finding about the field, and a screenshot of a
    # warning chip is not a record of it. None for a kind means the loops were
    # never asked for, which is not the same as "asked and found none".
    "connection_loop_stats",
    # basin Step 3: the PRELIMINARY loop verdict, per kind. The rings the Step 3
    # switches draw are assembled from the vertex-target table by the bridging
    # rule (preliminary_loops), not chained by the old Eulerian search, so the
    # finding worth saving is that assembly's: rings closed against the extremum
    # count, and the open walks with the reason each failed. None for a kind
    # means the assembly was never asked for.
    "preliminary_loop_stats",
    # basin Step 4: the REFINEMENT LEVEL 1 verdict, per kind. Which connections the
    # gate left as great circles, which the field traced, the longest closing leg
    # between the two legs, and how much longer the traced path is than the
    # straight arc. The traced polylines themselves are not saved -- they are a
    # function of the field, the ports and the gate, all of which are recorded --
    # but the verdict is the finding, and "the descent boundary is 12% longer than
    # the straight arcs" is not recoverable from anything else in the file.
    "connection_refine_stats",
    # basin Step 4: the REFINEMENT LEVEL 2 verdict, per kind. How many nodes the
    # curves were given, how many kinks were found and bracketed, the median share
    # of total turning removed (the chatter), and the worst deviation of a smoothed
    # curve from the level-1 path it replaces. The curves themselves are not saved
    # -- they are a deterministic function of the level-1 paths and the node
    # constants, and the level-1 paths are a function of the field, the ports and
    # the gate, all of which are recorded. The verdict is the finding: "level 2
    # removed 33% of the descent boundary's turning and stayed within 0.8 deg of
    # the traced path" is not recoverable from anything else in the file.
    "connection_smooth_stats",
    # Basin integration: per-basin signed solid-angle quadrature of every condensed
    # surface field.  Keyed by basin_id; each entry carries area_sr, area_a2,
    # integrals (dict field->float), means, status and message.  An empty dict
    # means no basin was integrated in this session (toggle off or no click).  The
    # presence of this key in derived_metrics makes the values diff-able between a
    # saved params file and a diagnose_params run so accuracy regressions are
    # caught by the reproduce check.
    "basin_integration_results",
    # Full-sphere field totals: the "Atomic Basin" row of the basin integration CSV
    # export.  Written when the export runs (viewer) or when
    # stage_export_basin_integrations runs (diagnose_params).  Empty when never
    # computed, so an older snapshot with no such key is simply not compared.
    "sphere_total_integrals",
)

# The probe's summary, in the order ``make_ridge_probe_stats`` writes it. Exported so
# the drawer, the replay and the tests all key off one definition.
RIDGE_PROBE_STAT_KEYS: tuple[str, ...] = (
    "on",
    "n_connections",
    "n_knots",
    "n_points",
    "n_refused",
    "median_offset_pitch",
    "scope_basin_id",
    "scope_saddle_id",
)

# Per-connection probe fields the aggregator reads off a row. The viewer stamps these
# onto its arc-table rows; diagnose_params builds the same dicts headlessly.
_PROBE_ROW_KEYS = {
    "n_knots": "n_knots",
    "n_probe": "n_points",
    "probe_refused": "n_refused",
}


def make_ridge_probe_stats(
    probe_rows: Sequence[Mapping[str, Any]],
    *,
    on: bool,
    basin_id: str | None = None,
    saddle_id: str | None = None,
) -> dict[str, Any]:
    """Aggregate per-connector ridge-probe rows into the saved summary.

    ONE implementation of the aggregation, deliberately: the viewer measures the
    probe while drawing and the headless replay measures it while reproducing, and
    a saved number is only worth diffing if both sides compute it identically. The
    two callers used to sum by hand, and the sum is exactly the kind of thing that
    drifts -- the viewer's init block had already dropped ``n_refused`` from its
    copy of this dict, so a file saved before any probe ran reported a different
    key set than one saved after.

    Args:
        probe_rows: One mapping per PROBED connector, carrying ``n_knots``,
            ``n_probe``, ``probe_refused`` and ``probe_offset_pitch`` (the field
            names the viewer's arc table uses). Rows are counted, not filtered:
            pass only the connectors the probe actually measured.
        on: Whether the probe ran, i.e. the toggle AND its display gates. False
            zeroes every counter; the scope ids are dropped with it, because a
            scope that measured nothing is not a fact about the field.
        basin_id: The selected maximum whose arcs were on screen, when the probe
            was selection-scoped. Recorded so a reader can tell 4 connectors on
            one basin from 4 connectors in the whole run.
        saddle_id: The selected saddle whose launch branches were probed, when it
            was the saddle that was selected. Mutually exclusive with basin_id,
            as in ``_emit_max_arcs``.

    Returns:
        A JSON-safe dict with exactly ``RIDGE_PROBE_STAT_KEYS``. The median is over
        the PER-CONNECTOR medians, matching ``np.median`` on both parities, so the
        viewer and this function agree bit-for-bit.
    """
    offsets = (
        [
            float(row["probe_offset_pitch"])
            for row in probe_rows
            if "probe_offset_pitch" in row
        ]
        if on
        else []
    )
    stats: dict[str, Any] = {
        "on": bool(on),
        "n_connections": len(probe_rows) if on else 0,
        "n_knots": sum(int(row.get("n_knots", 0)) for row in probe_rows) if on else 0,
        "n_points": sum(int(row.get("n_probe", 0)) for row in probe_rows) if on else 0,
        "n_refused": (
            sum(int(row.get("probe_refused", 0)) for row in probe_rows) if on else 0
        ),
        "median_offset_pitch": (float(statistics.median(offsets)) if offsets else 0.0),
        "scope_basin_id": str(basin_id) if (on and basin_id is not None) else None,
        "scope_saddle_id": str(saddle_id) if (on and saddle_id is not None) else None,
    }
    return {key: stats[key] for key in RIDGE_PROBE_STAT_KEYS}


# The arc gradification's published numbers. ``on`` is the switch; the rest are what
# the field answered. The three counts that must add up are the point: ``n_nodes`` is
# the layout's budget, ``n_moved`` is what the field measured, ``n_carried`` is what
# the rule inherited, and a reader who cannot tell the two apart is being sold
# interpolation as data. ``residual_median_pitch`` is the same criterion asked a SECOND
# time at the bent positions -- the arc's error as a gradient path, and the number a
# later low-order-polynomial representation (method 3) will be scored against.
ARC_GRADIFY_STAT_KEYS: tuple[str, ...] = (
    "on",
    "n_arcs",
    "n_gradified",
    "n_all_refused",
    "n_pinned",
    "n_degenerate",
    "n_nodes",
    "n_moved",
    "n_carried",
    "n_pinned_nodes",
    "median_offset_pitch",
    "max_offset_pitch",
    "residual_median_pitch",
    "residual_max_pitch",
    "n_nodes_target",
    "scope",
    "descent",
)


def make_arc_gradify_stats(
    stats: Mapping[str, Any] | None = None,
    *,
    on: bool = True,
) -> dict[str, Any]:
    """Normalise one arc-gradification summary to the published key set.

    The twin of :func:`make_ridge_probe_stats`, and for the same reason: the key set
    must not depend on whether the rule has run. The viewer initialises its metric
    through this before the first rebuild, and every value the gradifier computes is
    preserved (``stats`` is the dict ``ridge_refiner.gradify_connections`` returns).

    Args:
        stats: The gradifier's aggregate, or None when it has not run. Unknown keys
            are dropped, so the published shape is this function's, not the
            producer's.
        on: Whether the rule ran. False zeroes every counter and drops the scope,
            because a scope that measured nothing is not a fact about the field.

    Returns:
        A JSON-safe dict with exactly :data:`ARC_GRADIFY_STAT_KEYS`.
    """
    src = stats if (on and stats) else {}
    stats_out: dict[str, Any] = {
        "on": bool(on),
        "n_arcs": int(src.get("n_arcs", 0)),
        "n_gradified": int(src.get("n_gradified", 0)),
        "n_all_refused": int(src.get("n_all_refused", 0)),
        "n_pinned": int(src.get("n_pinned", 0)),
        "n_degenerate": int(src.get("n_degenerate", 0)),
        "n_nodes": int(src.get("n_nodes", 0)),
        "n_moved": int(src.get("n_moved", 0)),
        "n_carried": int(src.get("n_carried", 0)),
        "n_pinned_nodes": int(src.get("n_pinned_nodes", 0)),
        "median_offset_pitch": float(src.get("median_offset_pitch", 0.0)),
        "max_offset_pitch": float(src.get("max_offset_pitch", 0.0)),
        "residual_median_pitch": float(src.get("residual_median_pitch", 0.0)),
        "residual_max_pitch": float(src.get("residual_max_pitch", 0.0)),
        "n_nodes_target": int(src.get("n_nodes_target", 0)),
        "scope": src.get("scope") if on else None,
        # The descent table's own numbers, nested (the card reports them on a second
        # line: a basin boundary that did not bend must be tellable from one that bent
        # off-screen). Normalised through this function so the shape is the same.
        "descent": (
            make_arc_gradify_stats(src.get("descent"), on=bool(src.get("descent")))
            if on and src.get("descent")
            else None
        ),
    }
    return {key: stats_out[key] for key in ARC_GRADIFY_STAT_KEYS}


# The gradient-traced connectors' published shape, and for the same reason as
# ARC_GRADIFY_STAT_KEYS: the key set must not depend on whether the rule ran. The
# counts that must add up are ``n_traced`` against the trace_status histogram, and
# ``n_ray_disagrees`` is the one an operator reads -- it is the field overruling the
# straight ray, which is the whole question a trace exists to ask. ``descent`` is
# nested because the card reports the basin side on its own line.
TRACE_CONNECTOR_STAT_KEYS: tuple[str, ...] = (
    "on",
    "n_branches",
    "n_traced",
    "n_trace_arrived",
    "n_trace_stalled",
    "n_trace_budget",
    "n_trace_no_start",
    "n_trace_unreachable",
    "n_trace_unconfirmed",
    "n_ray_disagrees",
    "descent",
)


def make_trace_connector_stats(
    stats: Mapping[str, Any] | None = None,
    *,
    on: bool = True,
) -> dict[str, Any]:
    """Normalise one traced-connector summary to the published key set.

    The twin of :func:`make_arc_gradify_stats`. ``stats`` is what
    ``max_connection.summarize_connections`` returns for ONE polarity (the ascent,
    normally); the descent's summary rides in ``"descent"`` and is normalised through
    this same function so the two halves have one shape.

    Args:
        stats: The summary, or None when tracing has not run. Unknown keys are
            dropped, so the published shape is this function's, not the producer's.
        on: Whether tracing ran. False zeroes every counter and drops the scope,
            because a scope that measured nothing is not a fact about the field.

    Returns:
        A JSON-safe dict with exactly :data:`TRACE_CONNECTOR_STAT_KEYS`.
    """
    src = stats if (on and stats) else {}
    stats_out: dict[str, Any] = {
        "on": bool(on),
        "n_branches": int(src.get("n_branches", 0)),
        "n_traced": int(src.get("n_traced", 0)),
        "n_trace_arrived": int(src.get("n_trace_arrived", 0)),
        "n_trace_stalled": int(src.get("n_trace_stalled", 0)),
        "n_trace_budget": int(src.get("n_trace_budget", 0)),
        "n_trace_no_start": int(src.get("n_trace_no_start", 0)),
        "n_trace_unreachable": int(src.get("n_trace_unreachable", 0)),
        "n_trace_unconfirmed": int(src.get("n_trace_unconfirmed", 0)),
        "n_ray_disagrees": int(src.get("n_ray_disagrees", 0)),
        # The descent table's own numbers, nested (the card reports them on a second
        # line: a basin boundary that was traced off-screen must be tellable from
        # one that was not). Normalised through this function so the shape is same.
        "descent": (
            make_trace_connector_stats(src.get("descent"), on=bool(src.get("descent")))
            if on and src.get("descent")
            else None
        ),
    }
    return {key: stats_out[key] for key in TRACE_CONNECTOR_STAT_KEYS}


# Name of the optional top-level section holding the view camera.
PARAM_CAMERA_SECTION = "camera"


def snapshot_timestamp() -> datetime:
    """Return the instant a snapshot is being taken, in UTC.

    Call this once per save and pass the result to both
    :func:`save_params_to_dict` and :func:`default_params_path`, so the
    filename and the ``timestamp_utc`` inside the file name the same instant.
    """
    return datetime.now(timezone.utc)


def timestamp_slug(when: datetime) -> str:
    """Render a snapshot instant as a filesystem-safe, sortable stamp.

    ``2026-12-05T15:33:50.123456+00:00`` is what the payload stores; a filename
    needs the same instant without the characters that hurt a shell (``:``,
    ``+``, ``.``). Digits plus a trailing ``Z`` sort chronologically, so
    ``ls`` lists a dataset's snapshots oldest-first.

    Args:
        when: The snapshot instant. A naive datetime is treated as UTC.

    Returns:
        ``YYYYMMDDTHHMMSSZ``, e.g. ``20261205T153350Z``.
    """
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sanitize_atom_name(atom_name: str, atom_num: int) -> str:
    """Make an atom display name safe for a file name.

    Args:
        atom_name: Display name from the mesh, e.g. ``"C1"``.
        atom_num: Target atom number, used when the name is empty or reduces
            to nothing once sanitized.

    Returns:
        A path-safe slug, falling back to ``atom<N>``.
    """
    safe = "".join(c for c in str(atom_name) if c.isalnum() or c in "-_").strip()
    return safe or f"atom{atom_num}"


def default_params_path(
    plt_path: str,
    atom_num: int,
    timestamp: datetime | None = None,
    atom_name: str = "",
) -> str:
    """Return the default output path for a saved parameter snapshot.

    The name carries a timestamp so a save never overwrites an earlier one:
    snapshots are how an observation is reproduced, and the second "Save
    Parameters" click in a debugging session used to destroy the first. The
    stamp is the same instant the payload records in ``timestamp_utc`` when the
    caller passes one, so a file on disk and the session that produced it can
    always be matched.

    Args:
        plt_path: Path to the .plt file the viewer was launched with.
        atom_num: Target atom number (1-based).
        timestamp: Instant to name the file with. Defaults to now, in UTC.
        atom_name: Atom display name (e.g. ``"C1"``). When given, the file is
            named ``<stem>_<atom_name>_<stamp>_params.json`` so the file name
            reads like the viewer's title; empty falls back to ``atom<N>``.

    Returns:
        ``<plt_dir>/<plt_stem>_<atom_name>_`` (or ``atom<N>``) ``_<stamp>_params.json``,
        beside the .plt. The directory is not created.
    """
    when = snapshot_timestamp() if timestamp is None else timestamp
    abs_plt = os.path.abspath(plt_path)
    directory = os.path.dirname(abs_plt)
    stem = os.path.splitext(os.path.basename(abs_plt))[0]
    atom_slug = (
        sanitize_atom_name(atom_name, atom_num) if atom_name else f"atom{atom_num}"
    )
    return os.path.join(
        directory, f"{stem}_{atom_slug}_{timestamp_slug(when)}_params.json"
    )


def unique_params_path(
    plt_path: str, atom_num: int, timestamp: datetime, atom_name: str = ""
) -> str:
    """Return a snapshot path that does not clobber an existing file.

    A second-resolution stamp collides when two snapshots are saved inside the
    same second, which is exactly the rapid A/B iteration the viewer is used
    for. The first collision gains a ``_2`` suffix, then ``_3``, and so on.

    Args:
        plt_path: Path to the .plt file the viewer was launched with.
        atom_num: Target atom number (1-based).
        timestamp: Instant to name the file with.
        atom_name: Atom display name forwarded to
            :func:`default_params_path`.

    Returns:
        :func:`default_params_path` for ``timestamp``, with a ``_<n>`` suffix
        inserted before ``_params.json`` until the path is unused.
    """
    base = default_params_path(plt_path, atom_num, timestamp, atom_name)
    candidate = base
    head = base[: -len("_params.json")]
    suffix = 2
    while os.path.exists(candidate):
        candidate = f"{head}_{suffix}_params.json"
        suffix += 1
    return candidate


def _coerce_bool(key: str, raw: Any) -> bool:
    """Coerce an exported toggle value, rejecting non-bool types.

    Args:
        key: Control key, for the error message.
        raw: Value read from the viewer state or a JSON payload.

    Returns:
        The value as a bool.

    Raises:
        TypeError: If the value is not a bool.
    """
    if not isinstance(raw, bool):
        raise TypeError(f"Parameter '{key}' must be a bool, got {type(raw).__name__}")
    return raw


def _coerce_float(key: str, raw: Any) -> float:
    """Coerce an exported slider value to float, rejecting bools.

    Args:
        key: Control key, for the error message.
        raw: Value read from the viewer state or a JSON payload.

    Returns:
        The value as a float (ints from JSON, e.g. num_contours, widen to
        float).

    Raises:
        TypeError: If the value is a bool or non-numeric.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"Parameter '{key}' must be a number, got {raw!r}")
    return float(raw)


def _coerce_str(key: str, raw: Any) -> str:
    """Coerce an exported selector value to str, rejecting non-strings.

    Args:
        key: Control key, for the error message.
        raw: Value read from the viewer state or a JSON payload.

    Returns:
        The value as a str.

    Raises:
        TypeError: If the value is not a str.
    """
    if not isinstance(raw, str):
        raise TypeError(f"Parameter '{key}' must be a str, got {type(raw).__name__}")
    return raw


def _selection_id(selected: Any, key: str = "id_label") -> str | None:
    """Extract a stable id from a selection dict for the export.

    Args:
        selected: The selection state value (a dict or None).
        key: Which key carries the id ("id_label" for CPs, "id" otherwise).

    Returns:
        The id string, or None when nothing is selected.
    """
    if not isinstance(selected, dict):
        return None
    value = selected.get(key)
    return value if isinstance(value, str) else None


def save_params_to_dict(
    state_like: Any,
    *,
    plt_path: str,
    atom_info: dict[str, Any],
    atom_num: int,
    camera: CameraState | None = None,
    camera_center: tuple[float, float, float] | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Snapshot every editable viewer control plus context and metrics.

    The returned dict is JSON-serializable and fully describes the GUI state
    observed on screen: every toggle (bool), slider (float) and selector
    (str), the run context (absolute .plt path, atom, selected condensed
    field, discovered field list), the view camera, the derived pipeline
    metrics, and the active selection ids. Diagnostic scripts feed the file
    back through ``load_params_from_dict`` to reproduce an observation
    headlessly.

    Args:
        state_like: Object exposing the control/metric keys as attributes
            (the trame ``state`` object satisfies this).
        plt_path: .plt path the viewer was launched with; stored absolute.
        atom_info: Atom metadata dict from ``extract_atom_sphere_mesh``.
        atom_num: Target atom number (1-based).
        camera: Optional view-camera snapshot. When given it is written to
            the optional ``camera`` section so the zoom level and viewing
            direction travel with the parameters.
        camera_center: The world-frame nucleus the camera was captured
            around. Required when ``camera`` is given, so the camera can be
            re-based when it is restored against a different atom.
        timestamp: Instant recorded as ``timestamp_utc``. Pass the same value
            given to :func:`default_params_path` so the filename and the file's
            own stamp agree. Defaults to now, in UTC.

    Returns:
        Schema-versioned export dict with keys: schema_version, tool,
        timestamp_utc, params (bools/floats/strings), context, camera,
        derived_metrics, selection, local_overrides.

    Raises:
        KeyError: If a control key is missing from the state object.
        TypeError: If a control value has an unexpected type.
        ValueError: If a camera is given without its reference nucleus.
    """
    bools = {
        k: _coerce_bool(k, getattr(state_like, k)) for k in sorted(PARAM_BOOL_KEYS)
    }
    floats = {
        k: _coerce_float(k, getattr(state_like, k)) for k in sorted(PARAM_FLOAT_KEYS)
    }
    strings = {
        k: _coerce_str(k, getattr(state_like, k)) for k in sorted(PARAM_STRING_KEYS)
    }
    for key in PARAM_CONTEXT_STRING_KEYS:
        # The optional context keys are read with a default: a state object that
        # predates the overlay feature (a test double, an older caller) has no
        # such attribute, and "no overlay loaded" is the honest reading.
        value = getattr(state_like, key) if hasattr(state_like, key) else ""
        strings[key] = _coerce_str(key, value)

    context: dict[str, Any] = {
        "plt_path": os.path.abspath(plt_path),
        "atom_number": int(atom_num),
        "atom_name": str(atom_info.get("atom_name", "")),
        "atom_symbol": str(atom_info.get("atom_symbol", "")),
        "field_items": [
            {"title": str(f["title"]), "value": str(f["value"])}
            for f in atom_info.get("field_items", [])
        ],
    }

    metrics: dict[str, Any] = {
        key: json.loads(json.dumps(getattr(state_like, key)))
        for key in PARAM_METRIC_KEYS
        if getattr(state_like, key, None) is not None
    }

    selection: dict[str, str | None] = {
        "selected_cp_id": _selection_id(getattr(state_like, "selected_cp", None)),
        "selected_cluster_id": _selection_id(
            getattr(state_like, "selected_cluster", None), "id"
        ),
        "selected_catastrophe_id": _selection_id(
            getattr(state_like, "selected_catastrophe", None), "id"
        ),
        "selected_basin_center_id": _selection_id(
            getattr(state_like, "selected_basin_center", None), "id"
        ),
        # The arc overlay has two ends and the snapshot used to record one of them.
        # Naming a saddle is a first-class selection -- it is how a STALLED ascent
        # gets seen, since it has no maximum to select -- and the ridge probe scopes
        # itself to whatever is on screen, so a saddle-scoped measurement was
        # unreproducible from the file alone.
        "selected_saddle_id": (getattr(state_like, "selected_saddle_id", None) or None),
        # Basin visualization: the minimum selected for boundary display.
        "selected_minimum_id": (
            getattr(state_like, "selected_minimum_id", None) or None
        ),
        # basin v11: the pair. v10 recorded the valley selection and not the hill
        # one, so a snapshot could say which minimum's ring was on screen and never
        # which maximum's. The two are read by the same panel and gated by the same
        # rule; the file now names both.
        "selected_maximum_id": (
            getattr(state_like, "selected_maximum_id", None) or None
        ),
    }

    settings: dict[str, Any] = {
        "params": {"bools": bools, "floats": floats, "strings": strings},
        "selection": selection,
    }
    if camera is not None:
        if camera_center is None:
            raise ValueError(
                "A camera snapshot requires the nucleus it was captured around"
            )
        settings[PARAM_CAMERA_SECTION] = camera_section_to_dict(camera, camera_center)
    raw_overrides = getattr(state_like, PARAM_LOCAL_OVERRIDES_SECTION, None)
    payload: dict[str, Any] = {
        "schema_version": PARAMS_SCHEMA_VERSION,
        "tool": "gba_topology2.sphere_viewer",
        "timestamp_utc": (
            snapshot_timestamp() if timestamp is None else timestamp
        ).isoformat(),
        "settings": settings,
        "input": context,
        "output": metrics,
    }
    # v20's manual-override layer stays a top-level section beside the v21
    # grouping: it is neither a control snapshot nor a pipeline result.
    payload[PARAM_LOCAL_OVERRIDES_SECTION] = normalize_local_overrides(raw_overrides)
    return payload


def normalize_payload_sections(payload: dict[str, Any]) -> dict[str, Any]:
    """Map a v21 ``settings``/``input``/``output`` payload onto flat sections.

    A v18 (or older) flat payload is returned unchanged. A grouped (v19+/v21)
    payload is rewritten onto the flat section names every downstream consumer
    reads -- ``params``/``context``/``derived_metrics``/``selection``/``camera``
    -- while the top-level ``local_overrides`` section (v20) is carried over
    verbatim, so the viewer restore path, :mod:`params_loader` and
    ``diagnose_params.py`` see one shape regardless of the file version.

    Args:
        payload: Dict loaded from a params snapshot or a viewer-memory entry.

    Returns:
        The payload with flat section names (a new dict when the input was
        grouped-shaped, the same object otherwise).
    """
    settings = payload.get("settings")
    if not isinstance(settings, dict):
        return payload
    normalized: dict[str, Any] = {
        "schema_version": payload.get("schema_version"),
        "tool": payload.get("tool"),
        "timestamp_utc": payload.get("timestamp_utc"),
        "params": settings.get("params", {}),
        "context": payload.get("input", {}),
        "derived_metrics": payload.get("output", {}),
        "selection": settings.get("selection", {}),
    }
    if PARAM_CAMERA_SECTION in settings:
        normalized[PARAM_CAMERA_SECTION] = settings[PARAM_CAMERA_SECTION]
    if PARAM_LOCAL_OVERRIDES_SECTION in payload:
        normalized[PARAM_LOCAL_OVERRIDES_SECTION] = payload[
            PARAM_LOCAL_OVERRIDES_SECTION
        ]
    return normalized


def load_params_from_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a saved parameter snapshot and prepare it for state.update().

    Checks ``schema_version``, requires every control key to be present, and
    coerces values to their widget types (bools strict, ints widened to
    float). The result's top level is safe to pass to ``state.update()``
    directly: it contains exactly the control keys plus ``selected_field``.
    The ``context``, ``derived_metrics``, ``selection`` and ``camera``
    sections are returned alongside for diagnostics; they are outputs/ids, not
    inputs, so callers must not feed them back into the pipeline state.

    Args:
        payload: Dict loaded from a file written by ``save_params_to_dict``
            (e.g. ``json.load(f)``).

    Returns:
        Dict with the flat control params, plus "context",
        "derived_metrics", "selection", "camera" and "local_overrides"
        passthrough sections (``local_overrides`` is always normalised to a
        dict with ``combines``/``moves`` lists).

    Raises:
        ValueError: If schema_version is missing, unsupported, or a legacy
            version is missing a control that has no default.
        KeyError: If any required control key is absent at the current version.
        TypeError: If any value has the wrong type.
    """
    payload = normalize_payload_sections(payload)
    version = payload.get("schema_version")
    strict = version == PARAMS_SCHEMA_VERSION
    if not strict and version not in PARAM_LEGACY_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported params schema_version {version!r}; "
            f"expected {PARAMS_SCHEMA_VERSION} "
            f"(legacy: {sorted(PARAM_LEGACY_SCHEMA_VERSIONS)})"
        )
    params = payload.get("params")
    if params is None:
        raise KeyError("Params payload is missing the 'params' section")
    if not isinstance(params, dict):
        raise TypeError("Params payload section 'params' must be a dict")

    def _section(name: str, keys: list[str], coerce: Any) -> dict[str, Any]:
        section = params.get(name)
        if not isinstance(section, dict):
            raise KeyError(f"Params section '{name}' is missing")
        out: dict[str, Any] = {}
        for key in keys:
            if key not in section:
                # A snapshot predates the control (either from an older schema
                # version or an older file from the current version), so the
                # control had a known value: its default. Filling it keeps an
                # old observation reproducible instead of unreadable.
                if key in DEFAULT_UI_STATE:
                    out[key] = DEFAULT_UI_STATE[key]
                    continue
                if key in PARAM_OPTIONAL_STRING_KEYS:
                    out[key] = ""
                    continue
                raise ValueError(
                    f"Params section '{name}' is missing '{key}' and no default exists"
                )
            out[key] = coerce(key, section[key])
        return out

    bools = _section("bools", sorted(PARAM_BOOL_KEYS), _coerce_bool)
    floats = _section("floats", sorted(PARAM_FLOAT_KEYS), _coerce_float)
    strings = _section(
        "strings",
        sorted(PARAM_STRING_KEYS | set(PARAM_CONTEXT_STRING_KEYS)),
        _coerce_str,
    )

    result: dict[str, Any] = {**bools, **floats, **strings}
    for section in ("context", "derived_metrics", "selection", PARAM_CAMERA_SECTION):
        value = payload.get(section)
        if isinstance(value, dict):
            result[section] = value
    result[PARAM_LOCAL_OVERRIDES_SECTION] = normalize_local_overrides(
        payload.get(PARAM_LOCAL_OVERRIDES_SECTION)
    )
    return result
