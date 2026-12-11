"""Preview the Wedge Locator's Step 2 and Step 3 checkpoints headlessly.

The interactive viewer is the eventual home of these scenes, and it is currently
unimportable (an in-flight repair of the atom-inventory removal). The plan's
checkpoints are visual, so this tool produces them without a GUI: it writes
``.vtp`` files that open in ParaView, and prints the same summary lines the
viewer's card will show.

The handoff is the file the sphere viewer exports (``BoundaryOverlay`` JSON), so
this tool exercises the real seam: overlay file -> seeds -> gradient paths.

Examples
--------
Seeds only, from an exported overlay, with an explicit grid spacing::

    uv run python tools/preview_wedge.py --overlay Pd_atom1_overlay.json --ring 0

Seeds AND gradient paths through the real density (Zone 0 of the ``.plt``)::

    uv run python tools/preview_wedge.py --overlay Pd_atom1_overlay.json \\
        --plt Pd.plt --array "Electron Density"

Output lands **beside the input** (AGENTS.md §0): ``<stem>_wedge_seeds.vtp`` and
``<stem>_wedge_paths.vtp`` next to the overlay, or next to the ``.plt`` when one
is given, because the paths are derived from the density. ``-o`` overrides.
"""

from __future__ import annotations

import argparse
import os
import sys

from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkFiltersCore import vtkAppendPolyData
from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter

# Allow `uv run python tools/preview_wedge.py` from the repo root.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from gba_topology2.src.basin_overlay import BoundaryOverlay, OverlayCP, read_overlay
from gba_topology2.src.data_paths import default_output_path
from gba_topology2.src.gradient_paths import (
    GriddedField,
    RegularGridField,
    RotatedGridField,
    TraceBudget,
    trace_gradient_paths,
    zone0_array_names,
)
from gba_topology2.src.wedge_scene import build_paths_scene, build_seeds_scene
from gba_topology2.src.wedge_seeds import seeds_from_overlay


def _write_polydata(path: str, *datasets: vtkPolyData) -> str:
    """Write datasets to one ``.vtp``, merging their points and cells.

    One file per checkpoint so the operator opens one thing in ParaView and sees
    the whole scene, with each dataset's arrays intact.

    Args:
        path: Destination ``.vtp``.
        *datasets: Polydata to merge (points and lines/verts).

    Returns:
        ``path``, for chaining.
    """
    app = vtkAppendPolyData()
    for ds in datasets:
        app.AddInputData(ds)
    app.Update()
    writer = vtkXMLPolyDataWriter()
    writer.SetFileName(path)
    writer.SetInputConnection(app.GetOutputPort())
    writer.Write()
    return path


def _load_field(plt_path: str, array: str) -> GriddedField:
    """Read Zone 0 as a field, axis-aligned if it is, rotated if it is not.

    Every rotated crystal dataset in the project stores Zone 0 on a lattice
    that is rotated in world space, so the axis-aligned reader refuses it.
    Trying the cheap reader first keeps the common molecular case on the code
    path that has always worked.

    Args:
        plt_path: The ``.plt`` to read.
        array: The point-data array name.

    Returns:
        The field.

    Raises:
        KeyError: The file has no such array.
        ValueError: Zone 0 is neither an axis-aligned nor an orthogonal
            uniform grid.
    """
    try:
        return RegularGridField.from_zone0(plt_path, array)
    except ValueError as axis_aligned_error:
        field = RotatedGridField.from_zone0(plt_path, array)
        print(
            f"Zone 0 is not axis-aligned ({axis_aligned_error}); "
            "reading it as a rotated lattice."
        )
        return field


def _target_cp(overlay: BoundaryOverlay, ring_index: int) -> OverlayCP | None:
    """The CP a ring encloses, for the summary line.

    Args:
        overlay: The overlay being seeded.
        ring_index: The ring being seeded.

    Returns:
        The enclosed :class:`OverlayCP`, or ``None`` when the ring names no CP.
    """
    ring = overlay.rings[ring_index]
    for cp in overlay.cps:
        if cp.cp_id == ring.enclosed_id:
            return cp
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the preview.

    Args:
        argv: Argument vector; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code; 0 on success.
    """
    ap = argparse.ArgumentParser(
        description="Render the Wedge Locator checkpoints to .vtp files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--overlay", required=True, help="BoundaryOverlay JSON to seed")
    ap.add_argument("--ring", type=int, default=0, help="Which ring of the overlay")
    ap.add_argument(
        "--plt",
        default=None,
        help="Zone 0 .plt to trace gradient paths through (omit for seeds only)",
    )
    ap.add_argument(
        "--array",
        default="Electron Density",
        help="Zone 0 array to trace when --plt is given",
    )
    ap.add_argument(
        "--spacing",
        type=float,
        default=None,
        help="Grid spacing in Angstrom; read from Zone 0 when --plt is given",
    )
    ap.add_argument(
        "--seeds-per-segment", type=int, default=10, help="Seeds per boundary segment"
    )
    ap.add_argument(
        "--offset-spacings",
        type=float,
        default=1.0,
        help="Inward offset in grid spacings",
    )
    ap.add_argument(
        "--smooth-iterations", type=int, default=3, help="Laplacian passes on the ring"
    )
    ap.add_argument(
        "--step-fraction",
        type=float,
        default=1.0,
        help="RK4 step as a fraction of the grid spacing",
    )
    ap.add_argument(
        "--max-length-spacings",
        type=float,
        default=200.0,
        help="Path arc-length budget in grid spacings",
    )
    ap.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output path stem; files become <stem>_wedge_seeds.vtp / _wedge_paths.vtp",
    )
    args = ap.parse_args(argv)

    overlay = read_overlay(args.overlay)
    if not overlay.rings:
        print("Overlay carries no rings.", file=sys.stderr)
        return 2
    if not 0 <= args.ring < len(overlay.rings):
        print(
            f"--ring {args.ring} outside 0..{len(overlay.rings) - 1}",
            file=sys.stderr,
        )
        return 2

    field = None
    spacing = args.spacing
    if args.plt:
        names = zone0_array_names(args.plt)
        if args.array not in names:
            print(
                f"--array {args.array!r} not in Zone 0. Available: {', '.join(names)}",
                file=sys.stderr,
            )
            return 2
        print(f"Reading Zone 0 of {args.plt} ({args.array}) ...", flush=True)
        field = _load_field(args.plt, args.array)
        if spacing is None:
            spacing = field.min_spacing
            print(f"Grid spacing from Zone 0: {spacing:.6f} A")
    if spacing is None:
        print("--spacing is required when --plt is not given.", file=sys.stderr)
        return 2

    seed_set = seeds_from_overlay(
        overlay,
        args.ring,
        spacing=spacing,
        n_seeds_per_segment=args.seeds_per_segment,
        offset_spacings=args.offset_spacings,
        smooth_iterations=args.smooth_iterations,
    )
    cp = _target_cp(overlay, args.ring)
    centre = seed_set.center
    cp_text = ""
    if cp is not None:
        world = [centre[k] + seed_set.radius * cp.unit_position[k] for k in range(3)]
        cp_text = " at ({:.4f}, {:.4f}, {:.4f})".format(*world)
    print(
        f"Ring {args.ring}: encloses {seed_set.enclosed_id} "
        f"({seed_set.enclosed_polarity}){cp_text}"
    )
    for warning in seed_set.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    seeds_scene = build_seeds_scene(seed_set)
    print(f"Step 2: {seeds_scene.summary()}")

    # Seeds belong to the overlay; the paths are derived from the density, so
    # they belong to the .plt. An explicit -o stem puts all three together.
    def out(derived_from: str, suffix: str) -> str:
        if args.output:
            return f"{args.output}{suffix}.vtp"
        return default_output_path(derived_from, suffix, ".vtp")

    seeds_path = out(args.overlay, "_wedge_seeds")
    offsets_path = out(args.overlay, "_wedge_offsets")
    paths_path = out(args.plt or args.overlay, "_wedge_paths")

    _write_polydata(
        seeds_path, seeds_scene.boundary, seeds_scene.inner, seeds_scene.seeds
    )
    print(f"  wrote {seeds_path}")
    # The offset vectors are drawn separately: they are 0.1 A long next to a
    # 2 A sphere, so merging them with the rings makes them invisible.
    _write_polydata(offsets_path, seeds_scene.offsets)
    print(f"  wrote {offsets_path} (open alongside the seeds file)")

    if field is None:
        print("Step 3 skipped: pass --plt to trace paths through the density.")
        return 0

    budget = TraceBudget.for_field(
        field,
        step_fraction=args.step_fraction,
        max_length=spacing * args.max_length_spacings,
    )
    print(
        f"Tracing {seed_set.n_seeds} paths "
        f"(step {budget.step:.6f} A, max length {budget.max_length:.4f} A) ...",
        flush=True,
    )
    path_set = trace_gradient_paths(
        field,
        seed_set.positions(),
        budget,
        enclosed_id=seed_set.enclosed_id,
        field_name=args.array,
    )
    paths_scene = build_paths_scene(path_set, nucleus=centre)
    print(f"Step 3: {paths_scene.summary()}")
    arrived = paths_scene.reason_counts.get("critical_point", 0)
    print(f"  arrived at a critical point: {arrived}/{paths_scene.n_paths}")
    _write_polydata(paths_path, paths_scene.paths, paths_scene.terminus)
    print(f"  wrote {paths_path}")

    print("\nper-path table (seed, reason, length, distance from nucleus):")
    for row in paths_scene.table:
        print(
            f"  {row['seed_index']:>4}  {row['reason']:<15} "
            f"{row['length']:>10.4f}  {row['distance_from_nucleus']:>10.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
