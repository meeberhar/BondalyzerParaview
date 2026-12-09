"""Export a basin-boundary overlay from a saved parameter snapshot.

Headless companion of the viewer's "Export Overlay" button: it replays the
pipeline against the snapshot's ``.plt`` and writes the boundary polylines and
effective critical points as a ``.overlay.json`` that the viewer can import and
draw on top of ANY field -- including the one the basins came from, and
including a field of a stretched copy of the same crystal.

The replay contract that matters, learned the hard way: ``build_context`` must
receive ``load_params_from_dict(full_payload)`` and
``selection=payload["selection"]``. Passing ``payload["params"]`` silently skips
the reduction and bridging, so you get 92 fold-2 saddles, no ``E-SAD_MS*`` ids,
and an overlay of a topology that was never on screen.

Examples
--------
Export the maximum basins of a snapshot, named for the field that defines them::

    uv run python gba_topology2/export_overlay.py \\
        --params ../Data/PLT/Pd_06_10k_-3saddle_params.json \\
        --name rho_max

Export both polarities at level 1 to an explicit path::

    uv run python gba_topology2/export_overlay.py \\
        --params ../Data/PLT/Pd_06_10k_-3saddle_params.json \\
        --name rho_both --polarity both --level 1 --out /tmp/rho.overlay.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

if __package__ in (None, ""):  # pragma: no cover - script-path bootstrap
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gba_topology2.diagnose_params import build_context, run_stages
from gba_topology2.src.basin_center import BasinCenter
from gba_topology2.src.basin_overlay import (
    LEVEL_GEODESIC,
    LEVEL_REFINED,
    LEVEL_SMOOTHED,
    BoundaryOverlay,
    OverlayCP,
    build_boundary_overlay,
    compute_overlay_stats,
    cp_from_row,
    default_overlay_path,
    overlay_summary,
    ring_table,
    saddle_cp,
    write_overlay,
)
from gba_topology2.src.connection_loops import check_connections
from gba_topology2.src.connection_refine import RefinedConnection
from gba_topology2.src.connection_smooth import SmoothedConnection
from gba_topology2.src.params_schema import (
    PARAMS_SCHEMA_VERSION,
    load_params_from_dict,
)
from gba_topology2.src.sphere_frame import to_global_array

#: ``--polarity`` -> the branch kind whose ring encloses it. A DESCENT ring
#: encloses a MAXIMUM and an ASCENT ring a MINIMUM: the branches that make a
#: ring are the ones that FEED the enclosed CP.
POLARITY_TO_KIND: dict[str, str] = {
    "maximum": "descent",
    "minimum": "ascent",
}

#: The inverse, for the code that starts from a kind and needs to know which
#: extrema its rings enclose. Written out rather than derived from the map above
#: so both directions are readable at the point of use.
KIND_TO_POLARITY: dict[str, str] = {
    "descent": "maximum",
    "ascent": "minimum",
}


def cp_row(center: BasinCenter) -> dict[str, Any]:
    """Project a :class:`BasinCenter` onto the row shape :func:`cp_from_row` reads.

    Args:
        center: The basin centre, world frame.

    Returns:
        A dict with the keys ``cp_from_row`` consumes, matching the viewer's
        ``state.basin_centers_list`` row.
    """
    return {
        "id": center.center_id,
        "polarity": center.polarity,
        "position": list(center.position),
        "value": center.value,
        "is_effective": center.is_effective,
        "vertex_id": center.vertex_id,
        "origin_id": center.origin_id,
        "net_index": center.net_index,
        "member_count": center.member_count,
    }


def saddle_row(seed: Any) -> dict[str, Any]:
    """Project a launch seed onto the row shape :func:`saddle_cp` reads.

    Args:
        seed: A ``SaddleLaunchSeed``. Its ``saddle_position`` is already in the
            centred frame, which is what the overlay's radial wants.

    Returns:
        A dict with the keys ``saddle_cp`` consumes.
    """
    # The "E-" prefix IS the viewer's effective-entity naming convention, so
    # reading it here is reading a documented fact, not guessing at a string.
    # origin_id is deliberately None: the seed knows the saddle it launched
    # from, not the cluster the reduction collapsed into that saddle, and
    # inventing one would put a provenance in the file that was never measured.
    return {
        "saddle_id": seed.saddle_id,
        "saddle_position": tuple(seed.saddle_position),
        "saddle_value": float(seed.saddle_value),
        "vertex_id": int(seed.vertex_id),
        "fold_order": int(seed.fold_order),
        "is_effective": bool(str(seed.saddle_id).startswith("E-")),
        "origin_id": None,
    }


def all_seeds(ctx: Any) -> list[Any]:
    """Every launch seed the viewer draws, verified and unverified together.

    The unverified seeds are not a footnote: they are the seeds whose ring
    balanced at a DIFFERENT fold order than the reduction reported, and the
    ring is often the trustworthy measurement -- the reduction merged a
    neighbouring feature into the saddle and reported too small an index. An
    overlay that carried only the verified seeds would drop the saddles whose
    index is most worth comparing.

    Args:
        ctx: A run context with the ``launch`` stage run.

    Returns:
        ``ctx.seeds`` followed by ``ctx.unverified_seeds``, de-duplicated by
        ``saddle_id`` so a saddle that appears in both is carried once.
    """
    seen: set[str] = set()
    out: list[Any] = []
    for seed in [*ctx.seeds, *ctx.unverified_seeds]:
        if seed.saddle_id in seen:
            continue
        seen.add(seed.saddle_id)
        out.append(seed)
    return out


def overlay_cps(
    cp_rows: Sequence[Mapping[str, Any]],
    center: Sequence[float],
    saddle_rows: Sequence[Mapping[str, Any]] = (),
) -> list[OverlayCP]:
    """Build an overlay's CP list: every extremum and every saddle.

    The ring's nodes ARE saddles, so an overlay drawn without them is a set of
    loops with nothing at their corners -- and a saddle's index is usually the
    fact being compared between two fields. The saddle set is the one the viewer
    draws glyphs for (the reduced raw saddles plus every effective one), so the
    overlay's CP set is the on-screen CP set.

    Args:
        cp_rows: Basin-centre rows, WORLD-frame positions.
        center: The nucleus, for the extremum unit-radial conversion.
        saddle_rows: Saddle rows in the :func:`saddle_row` shape, positions
            already CENTRED.

    Returns:
        Extrema in the input order, then saddles in the input order.
    """
    return [cp_from_row(r, center) for r in cp_rows] + [
        saddle_cp(r) for r in saddle_rows
    ]


def refined_paths(
    refined: Sequence[RefinedConnection],
) -> dict[str, Sequence[Sequence[float]]]:
    """Level-1 table: ``edge label -> world-frame polyline``.

    Args:
        refined: The group's level-1 connections.

    Returns:
        The table the builder consumes. Keyed by ``RefinedConnection.label``,
        which is deliberately the same string as ``ConnectionEdge.edge_id``.
    """
    return {c.label: c.points for c in refined}


def smoothed_paths(
    refined: Sequence[RefinedConnection],
    smoothed: Sequence[SmoothedConnection],
    center: Sequence[float],
    radius: float,
) -> dict[str, Sequence[Sequence[float]]]:
    """Level-2 table: ``edge label -> world-frame polyline``.

    Zipped by POSITION, not keyed by label: a :class:`SmoothedConnection` is one
    per input path in the input order and carries no identity of its own -- the
    smoothing is geometry and knows nothing about saddles. This is the same
    coupling the viewer's emitter relies on.

    ``path_unit`` is a UNIT radial in the centred frame; scaling by the sphere
    radius and adding the centre is what puts it on the same shell as the
    level-1 path it replaces.

    Args:
        refined: The group's level-1 connections, in order.
        smoothed: One smoothed curve per level-1 connection, same order.
        center: The nucleus, world frame.
        radius: The sphere radius.

    Returns:
        The table the builder consumes. Empty when the two lists disagree in
        length, which means the replay is out of sync and the export must fall
        back to level 1 rather than pair the wrong curve with a connection.
    """
    if len(smoothed) != len(refined):
        return {}
    return {
        c.label: [
            (float(p[0]), float(p[1]), float(p[2]))
            for p in to_global_array(s.path_unit * radius, center)
        ]
        for c, s in zip(refined, smoothed, strict=True)
    }


@dataclass(frozen=True)
class OverlaySources:
    """Everything the builder needs, from a replayed context or the live viewer.

    The viewer's export button and the CLI must not carry two copies of the
    assembly, or "what the button wrote" drifts from "what the tool wrote" --
    the same reason ``serialize_minimum_basins`` is shared with
    ``diagnose_params``. This is the seam: each caller projects its own state
    onto these fields, and one builder consumes them.

    Attributes:
        vertex_targets: The Step 4 vertex-target table, the loop finder's only
            input (``RunContext.vertex_targets`` / ``runtime_vertex_targets``).
        cp_rows: Basin-centre rows in the viewer's
            ``state.basin_centers_list`` shape -- ``id``, ``polarity``,
            ``position`` (WORLD frame) and the metadata.
        saddle_rows: Saddle rows in the :func:`saddle_row` shape, positions
            already CENTRED.
        refined: The group's level-1 paths (``RefinedConnection``).
        smoothed: The group's level-2 curves (``SmoothedConnection``).
        center: The nucleus, world frame.
        radius: The sphere radius the geometry was measured on.
        plt_path: Provenance: the ``.plt``.
        atom_number: Provenance: the atom.
        atom_symbol: Provenance: the element.
        field_name: Provenance: the condensed field the basins came from.
    """

    vertex_targets: Sequence[Any]
    cp_rows: Sequence[Mapping[str, Any]]
    saddle_rows: Sequence[Mapping[str, Any]]
    refined_by_kind: Mapping[str, Sequence[RefinedConnection]]
    smoothed_by_kind: Mapping[str, Sequence[SmoothedConnection]]
    center: Sequence[float]
    radius: float
    plt_path: str = ""
    atom_number: int = 0
    atom_symbol: str = ""
    field_name: str = ""


def sources_from_context(ctx: Any, atom_symbol: str = "") -> OverlaySources:
    """Project a replayed :class:`diagnose_params.RunContext` onto the seam.

    Args:
        ctx: A run context with the ``refine`` stage run.
        atom_symbol: Element symbol. The context carries no atom metadata, so
            the caller reads it from the snapshot's ``context`` section.

    Returns:
        The sources the builder consumes.
    """
    return OverlaySources(
        vertex_targets=list(ctx.vertex_targets),
        cp_rows=[cp_row(bc) for bc in ctx.basin_centers],
        saddle_rows=[saddle_row(s) for s in all_seeds(ctx)],
        refined_by_kind=dict(ctx.refined_connections),
        smoothed_by_kind=dict(ctx.smoothed_connections),
        center=tuple(ctx.center),
        radius=float(ctx.sphere_radius),
        plt_path=str(ctx.plt_path),
        atom_number=int(ctx.atom_num),
        atom_symbol=atom_symbol,
        field_name=str(ctx.field_name),
    )


def build_overlay_for_kind(
    sources: OverlaySources,
    kind: str,
    *,
    name: str,
    max_level: int,
    keep_geodesic_fallbacks: bool = True,
) -> tuple[BoundaryOverlay, int]:
    """Build one polarity's overlay from the seam.

    Args:
        sources: The projected state, per-kind tables included.
        kind: ``"descent"`` (rings maxima) or ``"ascent"`` (rings minima).
        name: Overlay label.
        max_level: Highest level to use. A level above what the source produced
            falls back, per ring, inside :func:`build_boundary_overlay`.
        keep_geodesic_fallbacks: Keep the connections the field refused to
            trace. ``True`` (the default) exports the COMPLETE boundary and
            records how many of its edges are great-circle fallbacks; ``False``
            drops them from the level-1 and level-2 tables, which mirrors the
            viewer's "Show Geodesic Fallbacks" switch and makes any ring
            containing one fall back to level 0, because a boundary with a
            segment missing is not the boundary of anything.

    Returns:
        ``(overlay, n_rings)``.

    Raises:
        RuntimeError: The crossing check refused the ring search, i.e. the
            connection matrix is non-planar. A boundary chained on a crossed
            matrix is the boundary of a field that cannot exist, so the export
            refuses it in the same words the viewer uses.
    """
    kind_sources = sources
    cp_polarity = KIND_TO_POLARITY[kind]
    cp_ids = sorted(
        str(r["id"])
        for r in kind_sources.cp_rows
        if str(r.get("polarity", "")) == cp_polarity
    )
    report = check_connections(kind_sources.vertex_targets, kind, cp_ids=cp_ids)
    if report.loops is None:
        n = len(report.crossings)
        raise RuntimeError(
            f"{kind}: the connection matrix has {n} crossing(s), so no ring is "
            "chained and there is no boundary to export. Fix the topology in "
            "the viewer and re-save; a ring on a crossed matrix is the boundary "
            "of a field that cannot exist."
        )
    refined = list(kind_sources.refined_by_kind.get(kind, []))
    smoothed = list(kind_sources.smoothed_by_kind.get(kind, []))
    if len(smoothed) != len(refined):
        smoothed = []
    if not keep_geodesic_fallbacks:
        # Filtered BY INDEX on both sides. A SmoothedConnection carries no
        # identity, so level 2 is zipped against level 1 by position; dropping
        # the refused traces from one list and not the other would pair every
        # smoothed curve with the wrong connection.
        keep = [i for i, c in enumerate(refined) if not c.is_geodesic_fallback]
        refined = [refined[i] for i in keep]
        smoothed = [smoothed[i] for i in keep]

    paths_by_level: dict[int, Mapping[str, Sequence[Sequence[float]]]] = {
        LEVEL_REFINED: refined_paths(refined)
    }
    if max_level >= LEVEL_SMOOTHED:
        level2 = smoothed_paths(
            refined, smoothed, kind_sources.center, kind_sources.radius
        )
        if level2:
            paths_by_level[LEVEL_SMOOTHED] = level2
    if max_level <= LEVEL_GEODESIC:
        paths_by_level = {}

    ring_ids = {lp.enclosed_id for lp in report.loops.loops}
    return (
        build_boundary_overlay(
            name=name,
            rings=report.loops.loops,
            paths_by_level=paths_by_level,
            cps=[cp_from_row(r, kind_sources.center) for r in kind_sources.cp_rows]
            + [saddle_cp(r) for r in kind_sources.saddle_rows],
            center=kind_sources.center,
            radius=kind_sources.radius,
            source_plt_path=kind_sources.plt_path,
            source_atom_number=kind_sources.atom_number,
            source_atom_symbol=kind_sources.atom_symbol,
            source_field=kind_sources.field_name,
            params_schema_version=PARAMS_SCHEMA_VERSION,
            fallback_labels={c.label for c in refined if c.is_geodesic_fallback},
            cp_ids_without_ring=[c for c in cp_ids if c not in ring_ids],
        ),
        len(report.loops.loops),
    )


def merge_overlays(overlays: Sequence[BoundaryOverlay], name: str) -> BoundaryOverlay:
    """Join per-polarity overlays into one document.

    The CP list is de-duplicated by id -- both polarities carry the same saddle
    and extremum set -- and the stats are recomputed from the joined rings so
    the merged file's counts describe the merged file.

    Args:
        overlays: The per-polarity overlays, in the order to concatenate rings.
        name: The merged overlay's label.

    Returns:
        One overlay carrying every ring and every distinct CP.
    """
    rings = [r for o in overlays for r in o.rings]
    cps: dict[str, OverlayCP] = {}
    for o in overlays:
        for c in o.cps:
            cps.setdefault(c.cp_id, c)
    first = overlays[0]
    holes = sorted(
        {i for o in overlays for i in o.stats.get("cp_ids_without_ring", [])}
    )
    stats = compute_overlay_stats(
        rings,
        list(cps.values()),
        cp_ids_without_ring=holes,
    )
    return BoundaryOverlay(
        name=name,
        rings=tuple(rings),
        cps=tuple(cps.values()),
        source_center=first.source_center,
        source_radius=first.source_radius,
        source_plt_path=first.source_plt_path,
        source_atom_number=first.source_atom_number,
        source_atom_symbol=first.source_atom_symbol,
        source_field=first.source_field,
        timestamp_utc=first.timestamp_utc,
        params_schema_version=first.params_schema_version,
        stats=stats,
    )


def overlay_from_sources(
    sources: OverlaySources,
    *,
    name: str,
    polarity: str = "maximum",
    level: int = LEVEL_SMOOTHED,
    keep_geodesic_fallbacks: bool = True,
) -> BoundaryOverlay:
    """Build the overlay for a projected state.

    The single implementation the CLI and the viewer share. The viewer's export
    button calls this with its own live caches projected onto
    :class:`OverlaySources`, so "what the button wrote" and "what the headless
    tool wrote" cannot drift apart -- the same reason
    ``serialize_minimum_basins`` is shared with ``diagnose_params``.

    Args:
        sources: The projected state, per-kind tables included.
        name: Overlay label.
        polarity: ``"maximum"``, ``"minimum"`` or ``"both"``.
        level: Highest refinement level to export.
        keep_geodesic_fallbacks: Keep the connections the field refused to
            trace; see :func:`build_overlay_for_kind`.

    Returns:
        The overlay, with one polarity's rings or the merged pair.

    Raises:
        ValueError: Unknown polarity or unsupported level.
        RuntimeError: A crossing refused the ring search for a requested kind.
    """
    if polarity not in ("maximum", "minimum", "both"):
        raise ValueError(
            f"Unknown polarity {polarity!r}; expected maximum, minimum or both"
        )
    if level not in (LEVEL_GEODESIC, LEVEL_REFINED, LEVEL_SMOOTHED):
        raise ValueError(f"Unknown level {level}; expected 0, 1 or 2")
    kinds = (
        [POLARITY_TO_KIND[polarity]] if polarity != "both" else ["descent", "ascent"]
    )
    built = [
        build_overlay_for_kind(
            sources,
            kind,
            name=name,
            max_level=level,
            keep_geodesic_fallbacks=keep_geodesic_fallbacks,
        )[0]
        for kind in kinds
    ]
    return built[0] if len(built) == 1 else merge_overlays(built, name)


def overlay_from_context(
    ctx: Any,
    *,
    name: str,
    polarity: str = "maximum",
    level: int = LEVEL_SMOOTHED,
    atom_symbol: str = "",
) -> BoundaryOverlay:
    """Build the overlay for a replayed run context.

    Convenience wrapper over :func:`overlay_from_sources` for the headless CLI.

    Args:
        ctx: A :class:`diagnose_params.RunContext` with the ``refine`` stage
            already run, so ``refined_connections`` and ``smoothed_connections``
            are filled for both kinds.
        name: Overlay label.
        polarity: ``"maximum"``, ``"minimum"`` or ``"both"``.
        level: Highest refinement level to export.
        atom_symbol: Element symbol for the provenance line.

    Returns:
        The overlay, with one polarity's rings or the merged pair.

    Raises:
        ValueError: Unknown polarity or unsupported level.
        RuntimeError: A crossing refused the ring search for a requested kind.
    """
    return overlay_from_sources(
        sources_from_context(ctx, atom_symbol=atom_symbol),
        name=name,
        polarity=polarity,
        level=level,
    )


def export_overlay(
    params_json: str,
    *,
    name: str,
    polarity: str = "maximum",
    level: int = LEVEL_SMOOTHED,
    plt: str | None = None,
    atom: int | None = None,
    field: str | None = None,
    out: str | None = None,
) -> tuple[BoundaryOverlay, str]:
    """Replay a snapshot and write its boundary overlay.

    Args:
        params_json: The ``*_params.json`` to replay.
        name: Overlay label; names the file.
        polarity: ``"maximum"``, ``"minimum"`` or ``"both"``.
        level: Highest refinement level to export (2, 1 or 0).
        plt: Override for the recorded ``.plt`` path.
        atom: Override for the recorded atom number.
        field: Override for the recorded condensed field.
        out: Explicit output path. Defaults to
            :func:`default_overlay_path` beside the ``.plt``.

    Returns:
        ``(overlay, path_written)``.

    Raises:
        FileNotFoundError: The snapshot or its ``.plt`` is missing.
        RuntimeError: The connection matrix is crossed, so no ring exists.
        ValueError: An unknown polarity, an unsupported level, or a name with
            no filename-safe characters.
    """
    with open(params_json, encoding="utf-8") as fh:
        payload = json.load(fh)
    ctx = build_context(
        load_params_from_dict(payload),
        plt_path=plt,
        atom_num=atom,
        field_name=field,
        selection=payload.get("selection"),
    )
    run_stages(ctx, stop_after="refine")
    overlay = overlay_from_context(
        ctx,
        name=name,
        polarity=polarity,
        level=level,
        atom_symbol=str((payload.get("context") or {}).get("atom_symbol", "")),
    )
    path = out or default_overlay_path(ctx.plt_path, name)
    return overlay, write_overlay(overlay, path)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument vector, defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code; 0 on success, 1 on a user-facing failure.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Export a basin-boundary overlay (boundaries + critical points) "
            "from a *_params.json snapshot, for import into the sphere viewer "
            "on any field."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--params", required=True, help="Path to the *_params.json snapshot"
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Overlay name; names the file and the import dropdown",
    )
    parser.add_argument(
        "--polarity",
        choices=("maximum", "minimum", "both"),
        default="maximum",
        help="Which basins to export (default: maximum)",
    )
    parser.add_argument(
        "--level",
        type=int,
        choices=(0, 1, 2),
        default=LEVEL_SMOOTHED,
        help=(
            "Highest refinement level to export: 2 = smoothed, 1 = field-traced, "
            "0 = the Step 3 ring (default: 2, falling back per ring)"
        ),
    )
    parser.add_argument("--plt", default=None, help="Override the recorded .plt path")
    parser.add_argument("-a", "--atom", type=int, default=None, help="Override atom")
    parser.add_argument("-f", "--field", default=None, help="Override condensed field")
    parser.add_argument(
        "--out", default=None, help="Explicit output path (default: beside the .plt)"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Print only the written path"
    )
    args = parser.parse_args(argv)

    try:
        overlay, path = export_overlay(
            args.params,
            name=args.name,
            polarity=args.polarity,
            level=args.level,
            plt=args.plt,
            atom=args.atom,
            field=args.field,
            out=args.out,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        FileNotFoundError,
    ) as exc:
        print(f"export_overlay: {exc}", file=sys.stderr)
        return 1

    if args.quiet:
        print(path)
        return 0
    print(overlay_summary(overlay))
    print()
    print(ring_table(overlay))
    print(f"\nwrote: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
