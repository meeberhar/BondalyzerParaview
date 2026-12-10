"""Read-only diagnostic: is a saved connection matrix planar?

The Morse-Smale complex of a field on a sphere is a cell decomposition of S^2,
so its separatrix graph is PLANAR. Two connectors that cross at a point which is
not a shared endpoint therefore cannot both be separatrices of the field the
reduction describes. This script finds those crossings in a saved params file and
reports them. It does not repair anything -- a crossing is a diagnostic on the
matrix, and what to do about one is the operator's call.

It also prints the two Euler counts, because they are one line each and they say
whether the matrix is even self-consistent before the geometry is examined:

    chi   = #minima - #saddles + #maxima            (must be 2 on a sphere)
    graph = V - E + F with E the separatrices       (must be 2 as well)

With ``--loops`` the script switches from the connector tables to the VERTEX
TARGETS and reports the connection loops of Basin Step 3: the crossing check
first, and the rings of maxima (descent) or minima (ascent) only if the matrix
is planar. That is the same code path the viewer's Step 3 card runs.

Run with:
    uv run python gba_topology2/inspect_connection_matrix.py <params.json>
    uv run python gba_topology2/inspect_connection_matrix.py <params.json> --polarity ascent
    uv run python gba_topology2/inspect_connection_matrix.py <params.json> --min-angle-deg 8
    uv run python gba_topology2/inspect_connection_matrix.py <params.json> --dump crossings.json
    uv run python gba_topology2/inspect_connection_matrix.py <params.json> --loops --polarity both
"""

import argparse
import json
import os
import sys
from collections import Counter
from typing import Any

workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from gba_topology2.src.arc_crossings import (
    DEFAULT_ENDPOINT_TOL_DEG,
    DEFAULT_MIN_ANGLE_DEG,
    Arc,
    Crossing,
    arcs_from_connections,
    find_crossings,
    summarize_crossings,
)

# Which table and which target field, per polarity.
_TABLES = {
    "descent": ("min_connections_list", "min_id"),
    "ascent": ("max_connections_list", "max_id"),
}


def _load(path: str) -> dict[str, Any]:
    """Read a params snapshot and return its ``derived_metrics``."""
    with open(path) as handle:
        doc = json.load(handle)
    derived = doc.get("derived_metrics")
    if not isinstance(derived, dict):
        raise SystemExit(
            f"{path}: no derived_metrics block "
            f"(schema version {doc.get('schema_version')})"
        )
    return derived


def _visible_counts(derived: dict[str, Any]) -> dict[str, int]:
    """Count the VISIBLE extrema and saddles of the reduced complex.

    Extrema come from ``basin_centers_list`` (the pool Step 3 uses). Saddles
    come from ``launch_stats.n_saddles_seeded``: the seeds are built for exactly
    the saddles the operator can see, so the seed count IS the saddle count.
    """
    centers = derived.get("basin_centers_list") or []
    by_polarity = Counter(str(c.get("polarity", "")) for c in centers)
    launch = derived.get("launch_stats") or {}
    return {
        "minima": int(by_polarity.get("minimum", 0)),
        "maxima": int(by_polarity.get("maximum", 0)),
        "saddles": int(launch.get("n_saddles_seeded", 0)),
        "branches": int(launch.get("n_ascent", 0)) + int(launch.get("n_descent", 0)),
    }


def _euler_lines(derived: dict[str, Any]) -> list[str]:
    """The two Euler checks, as printable lines.

    ``chi`` is the Morse count over the visible critical points. ``graph`` is
    the separatrix 1-skeleton: V vertices, E separatrices (2k per saddle of
    fold order k, which is what the seed table reports), and F implied by
    Euler's formula. A matrix whose E is not the seed count, or whose vertices
    have odd degree, is not a cell decomposition and no crossing report on it
    means much.
    """
    counts = _visible_counts(derived)
    v = counts["minima"] + counts["maxima"] + counts["saddles"]
    e = counts["branches"]
    chi = counts["minima"] - counts["saddles"] + counts["maxima"]
    faces = e - v + 2
    out = [
        (
            f"chi   = {counts['minima']} min - {counts['saddles']} sad + "
            f"{counts['maxima']} max = {chi}  "
            f"{'OK' if chi == 2 else 'NOT 2 -- the visible set is not a sphere'}"
        ),
        (
            f"graph = V {v} - E {e} + F {faces} = {v - e + faces}  "
            "(F implied by Euler; each face is a max-min cell bounded by 4 "
            "separatrices)"
        ),
    ]
    launch = derived.get("launch_stats") or {}
    failures = launch.get("failures") or []
    for failure in failures:
        out.append(f"  unseeded saddle: {failure}")
    return out


def _degree_lines(arcs: list[Arc]) -> list[str]:
    """Vertex degrees over the arcs, and the vertices of odd degree.

    Every vertex of a planar separatrix graph has even degree: a saddle of fold
    order k contributes 2k separatrices, and an extremum on a closed basin
    boundary is met by two bounding saddles per boundary it shares. An odd
    degree is a leaf, which is the same defect basin v12 prunes -- reported here
    so a crossing report and a leaf report can be read together.
    """
    deg: Counter[str] = Counter()
    for a in arcs:
        deg[a.source_id] += 1
        if a.target_id:
            deg[a.target_id] += 1
    odd = sorted(k for k, n in deg.items() if n % 2)
    hist = Counter(deg.values())
    out = [
        "degrees = "
        + " ".join(f"{d}:{hist[d]}" for d in sorted(hist))
        + f"   ({len(odd)} odd)",
    ]
    for vid in odd[:20]:
        out.append(f"  odd degree {deg[vid]}: {vid}")
    if len(odd) > 20:
        out.append(f"  ... {len(odd) - 20} more")
    return out


def _crossing_lines(crossings: list[Crossing], limit: int = 40) -> list[str]:
    """One line per planarity violation, worst first."""
    summary = summarize_crossings(crossings)
    out = [
        (
            f"crossing {summary['n_crossing']}  "
            f"grazing {summary['n_grazing']}  "
            f"through-vertex {summary['n_through_vertex']}  "
            f"(on a transit: {summary['n_crossing_on_transit']})"
        ),
    ]
    if summary["n_crossing"]:
        out.append(
            f"angles: min {summary['min_angle_deg']:.1f} deg, median "
            f"{summary['median_angle_deg']:.1f} deg, over "
            f"{summary['n_arcs_involved']} arcs"
        )
    true = sorted((c for c in crossings if c.is_crossing), key=lambda c: -c.angle_deg)
    for c in true[:limit]:
        out.append(
            f"  {c.a_id} -> {c.a_target}  x  {c.b_id} -> {c.b_target}   "
            f"{c.angle_deg:5.1f} deg at "
            f"({c.point[0]:+.3f}, {c.point[1]:+.3f}, {c.point[2]:+.3f})"
            + ("  [transit]" if c.a_transited or c.b_transited else "")
        )
    if len(true) > limit:
        out.append(f"  ... {len(true) - limit} more")
    return out


def _report_loops(args: argparse.Namespace, derived: dict[str, Any]) -> None:
    """Print the vertex-target connection loops for the requested polarities."""
    from gba_topology2.src.connection_loops import (
        check_connections,
        summarize_connections,
    )

    rows = derived.get("basin_vertex_list") or []
    print(os.path.basename(args.params_file))
    print(f"vertex targets: {len(rows)} rows")
    if not rows:
        print(
            "\nno vertex-target table in this file. Open the dataset in the "
            "viewer,\nrun Basin Step 2 (launch seeds) and Vertex Targets, and "
            "save a params file."
        )
        return

    def targets_of(kind: str) -> list[str]:
        key = "target_id"
        return sorted(
            {str(r.get(key)) for r in rows if r.get("kind") == kind and r.get(key)}
        )

    # The enclosed CP of a descent ring is a maximum, named by the ASCENT rows.
    cps = {"descent": targets_of("ascent"), "ascent": targets_of("descent")}
    polarities = ("descent", "ascent") if args.polarity == "both" else (args.polarity,)
    for pol in polarities:
        report = check_connections(
            rows,
            pol,
            cp_ids=cps[pol],
            endpoint_tol_deg=(
                DEFAULT_ENDPOINT_TOL_DEG
                if args.endpoint_tol_deg is None
                else args.endpoint_tol_deg
            ),
            min_angle_deg=(
                DEFAULT_MIN_ANGLE_DEG
                if args.min_angle_deg is None
                else args.min_angle_deg
            ),
        )
        summary = summarize_connections(report, n_cps=len(cps[pol]))
        enclosed = summary["enclosed_polarity"]
        plural = "maxima" if enclosed == "maximum" else "minima"
        print()
        print(f"{pol}: rings around {plural}")
        print("-" * 72)
        print(f"crossings: {summary['n_crossings']}")
        if summary["blocked"]:
            # The tiling CLAIM is vetoed; the chaining is not, and the viewer
            # draws it. Say which of the two this report is talking about.
            print(
                "  matrix is NOT PLANAR -> the tiling is not claimed"
                + (
                    " (the chaining below is what the viewer draws)"
                    if summary.get("drawn_from_ungated")
                    else " -> loop discovery stopped"
                )
            )
        if summary.get("n_loops") is not None:
            print(
                f"loops: {summary['n_loops']}   open walks: "
                f"{summary['n_open_walks']}   odd nodes: {summary['n_odd']}   "
                f"unassigned: {summary['n_unassigned']}"
            )
            print(
                f"{plural} with a loop: {summary['n_loops']}/{len(cps[pol])}"
                + ("  <-- TILING" if summary["count_matches"] else "")
            )
            completed = list(summary.get("completed_ids", []))
            if completed:
                print(
                    f"  rings completed (one connection short of closing): "
                    f"{', '.join(completed[: args.limit])}"
                )
            # A completed CP has a ring on screen, so naming it here too would
            # contradict the completion line two lines above.
            missing = [
                c for c in summary["cp_ids_without_loop"] if c not in set(completed)
            ]
            if missing:
                shown = ", ".join(missing[: args.limit])
                extra = (
                    f" ... {len(missing) - args.limit} more"
                    if len(missing) > args.limit
                    else ""
                )
                print(f"  no loop for: {shown}{extra}")
            sizes = sorted(
                (l["n_edges"] for l in summary.get("loops", [])), reverse=True
            )
            if sizes:
                print(f"  ring sizes (connections): {sizes}")
        for w in summary["warnings"][: args.limit]:
            print(f"  ! {w}")
        if len(summary["warnings"]) > args.limit:
            print(f"  ... {len(summary['warnings']) - args.limit} more warnings")


def main() -> None:
    parser = argparse.ArgumentParser(prog="inspect_connection_matrix.py")
    parser.add_argument("params_file", help="Saved params JSON")
    parser.add_argument(
        "--polarity",
        choices=("descent", "ascent", "both"),
        default="descent",
        help="Which connection table. Default: descent (the basins).",
    )
    parser.add_argument(
        "--min-angle-deg",
        type=float,
        default=None,
        help="Intersection angle below which a pair is reported as grazing. "
        "Default: the module constant.",
    )
    parser.add_argument(
        "--endpoint-tol-deg",
        type=float,
        default=None,
        help="Radius around a shared vertex treated as incidence. Default: the "
        "module constant.",
    )
    parser.add_argument(
        "--limit", type=int, default=40, help="Crossing lines to print."
    )
    parser.add_argument(
        "--dump", type=str, default=None, help="Write every crossing as JSON."
    )
    parser.add_argument(
        "--loops",
        action="store_true",
        help="Report the vertex-target connection loops (Basin Step 3) instead "
        "of the connector-table crossings.",
    )
    args = parser.parse_args()

    derived = _load(args.params_file)

    if args.loops:
        _report_loops(args, derived)
        return

    from gba_topology2.src.arc_crossings import (
        DEFAULT_ENDPOINT_TOL_DEG,
        DEFAULT_MIN_ANGLE_DEG,
    )

    tol = (
        DEFAULT_ENDPOINT_TOL_DEG
        if args.endpoint_tol_deg is None
        else args.endpoint_tol_deg
    )
    ang = DEFAULT_MIN_ANGLE_DEG if args.min_angle_deg is None else args.min_angle_deg

    print(os.path.basename(args.params_file))
    print("-" * 72)
    for line in _euler_lines(derived):
        print(line)

    polarities = ("descent", "ascent") if args.polarity == "both" else (args.polarity,)
    dumped: dict[str, list[dict[str, Any]]] = {}
    for pol in polarities:
        table, target_key = _TABLES[pol]
        rows = derived.get(table) or []
        arcs = arcs_from_connections(rows, target_key=target_key)
        crossings = find_crossings(arcs, endpoint_tol_deg=tol, min_angle_deg=ang)
        print()
        print(f"{pol}: {len(arcs)} arcs, {len(rows)} rows")
        print("-" * 72)
        for line in _degree_lines(arcs):
            print(line)
        for line in _crossing_lines(crossings, args.limit):
            print(line)
        # An `occluded` row's polyline is a straight stub to whatever blocked it,
        # not a separatrix, so its crossings are artifacts of drawing an
        # unresolved edge. Crossings among the RESOLVED arcs alone are the ones
        # that mean the connection matrix itself is non-planar.
        resolved = [a for a in arcs if a.resolved]
        res_only = [
            c
            for c in find_crossings(resolved, endpoint_tol_deg=tol, min_angle_deg=ang)
            if c.is_crossing
        ]
        print(
            f"among RESOLVED arcs only: {len(resolved)}/{len(arcs)} arcs -> "
            f"{len(res_only)} crossing(s)"
            + ("  <-- matrix is PLANAR" if not res_only else "")
        )
        dumped[pol] = [c.__dict__ for c in crossings]

    if args.dump:
        with open(args.dump, "w") as handle:
            json.dump(dumped, handle, indent=1)
        print(f"\nwrote {args.dump}")


if __name__ == "__main__":
    main()
