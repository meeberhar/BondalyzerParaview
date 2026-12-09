"""Tests for the export seam the viewer's button and the CLI share.

:func:`gba_topology2.export_overlay.overlay_from_sources` is the single
implementation both callers reach, so the tests are about the seam:

* a state projected onto :class:`OverlaySources` produces the rings, from the
  vertex table alone when no refinement was switched on;
* the geodesic-fallback filter drops level 1 AND level 2 by INDEX, because a
  ``SmoothedConnection`` carries no identity -- filtering one list and not the
  other pairs every smoothed curve with the wrong connection, which is the bug
  this file exists to prevent;
* the viewer's level resolution reads the switches the emitter reads, and
  level 2 without level 1 is level 1 (there is nothing to smooth);
* the CP list carries extrema AND saddles, from the two frames the viewer uses.
"""

from __future__ import annotations

import ast
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from gba_topology2.export_overlay import (
    LEVEL_GEODESIC,
    LEVEL_REFINED,
    LEVEL_SMOOTHED,
    OverlaySources,
    overlay_from_sources,
    sources_from_context,
)
from gba_topology2.src.connection_refine import RefinedConnection
from gba_topology2.src.connection_smooth import SmoothedConnection

CENTER = (0.0, 0.0, 0.0)
RADIUS = 10.0

#: The viewer, read as text: its actions live in a closure that needs a
#: render window, so the wiring is checked structurally.
_VIEWER_SOURCE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "gba_topology2"
    / "src"
    / "sphere_viewer.py"
)


def _row(
    saddle: str,
    target: str,
    kind: str,
    branch: int,
) -> dict[str, Any]:
    """One vertex-target row, in the ``basin_vertex_list`` shape.

    The arcs are the two corners of a quarter great circle, which is all the
    crossing check needs: a tiling whose arcs do not cross is the case here.

    Args:
        saddle: The saddle the branch leaves.
        target: The endpoint it lands on.
        kind: ``"descent"`` or ``"ascent"``.
        branch: The branch index, which names the edge.

    Returns:
        A row dict.
    """
    return {
        "saddle_id": saddle,
        "target_id": target,
        "kind": kind,
        "branch_index": branch,
        "status": "unique",
        "polarity": "maximum" if kind == "ascent" else "minimum",
        "arc_points": [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    }


def _tiling() -> list[dict[str, Any]]:
    """One maximum ringed by two saddles and two minima.

    The descent branches are the ring (SAD_1 -> MIN_1 -> SAD_2 -> MIN_2 and
    back), and each saddle's ascent branch names ``MAX_1`` as the CP the ring
    encloses -- the rule the loop finder reads.

    Returns:
        Six vertex-target rows.
    """
    return [
        _row("SAD_1", "MIN_1", "descent", 0),
        _row("SAD_1", "MIN_2", "descent", 1),
        _row("SAD_2", "MIN_2", "descent", 0),
        _row("SAD_2", "MIN_1", "descent", 1),
        _row("SAD_1", "MAX_1", "ascent", 0),
        _row("SAD_2", "MAX_1", "ascent", 0),
    ]


def _cp_rows() -> list[dict[str, Any]]:
    """The basin-centre rows: one maximum, two minima, world frame."""
    return [
        {
            "id": "MAX_1",
            "polarity": "maximum",
            "position": [0.0, 0.0, RADIUS],
            "value": 1.0,
            "net_index": 1,
            "member_count": 3,
            "is_effective": True,
            "vertex_id": 0,
            "origin_id": None,
        },
        {
            "id": "MIN_1",
            "polarity": "minimum",
            "position": [RADIUS, 0.0, 0.0],
            "value": -1.0,
            "net_index": 1,
            "member_count": 2,
            "is_effective": True,
            "vertex_id": 1,
            "origin_id": None,
        },
        {
            "id": "MIN_2",
            "polarity": "minimum",
            "position": [0.0, RADIUS, 0.0],
            "value": -1.0,
            "net_index": 1,
            "member_count": 2,
            "is_effective": True,
            "vertex_id": 2,
            "origin_id": None,
        },
    ]


def _saddle_rows() -> list[dict[str, Any]]:
    """The saddle rows, positions already CENTRED (the seed's frame)."""
    return [
        {
            "saddle_id": "SAD_1",
            "saddle_position": [0.7, 0.0, 0.7],
            "saddle_value": 0.0,
            "vertex_id": 3,
            "fold_order": 2,
            "is_effective": False,
            "origin_id": None,
        },
        {
            "saddle_id": "SAD_2",
            "saddle_position": [-0.7, 0.7, 0.0],
            "saddle_value": 0.0,
            "vertex_id": 4,
            "fold_order": 4,
            "is_effective": True,
            "origin_id": None,
        },
    ]


#: The four corners of the synthetic ring, in the order the edges visit them.
#: Each path is saddle-first, so path i ends at the corner path i+1 starts from.
_CORNERS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (-1.0, 0.0, 0.0),
)


def _refined(
    labels: list[str], *, fallbacks: Sequence[str] = ()
) -> list[RefinedConnection]:
    """Level-1 paths, one per label, chained corner to corner.

    The paths CHAIN (path i ends at the corner path i+1 starts from) because
    that is what a real ring's saddle-first paths do, and it puts a distinct
    corner on every edge so a test can tell "the ring's geometry came from the
    level-1 table" apart from "it came from the vertex table's arcs".

    ``label`` and ``is_geodesic_fallback`` are computed properties, so the
    fallback is expressed the way the dataclass expresses it: a great circle
    whose ``status`` is not the gate's is a connection the field refused.

    Args:
        labels: The edge labels, in the order the smoothing zips against.
        fallbacks: Labels the field refused to trace.

    Returns:
        ``RefinedConnection`` rows, one per label.
    """
    out: list[RefinedConnection] = []
    for i, label in enumerate(labels):
        saddle, _, branch = label.partition("[")
        refused = label in fallbacks
        a = _CORNERS[i % 4]
        b = _CORNERS[(i + 1) % 4]
        out.append(
            RefinedConnection(
                saddle_id=saddle,
                target_id=f"T{i}",
                kind="descent",
                branch_index=int(branch.rstrip("]")),
                method="geodesic",
                status="stalled" if refused else "geodesic",
                points=(
                    (a[0] * RADIUS, a[1] * RADIUS, a[2] * RADIUS),
                    (b[0] * RADIUS, b[1] * RADIUS, b[2] * RADIUS),
                ),
            )
        )
    return out


def _smoothed(n: int) -> list[SmoothedConnection]:
    """Level-2 curves, one per level-1 path, in the same order.

    Args:
        n: How many curves to make.

    Returns:
        ``SmoothedConnection`` rows on centred unit radials.
    """
    return [
        SmoothedConnection(
            path_unit=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            node_indices=(0, 1),
        )
        for _ in range(n)
    ]


def _sources(
    *,
    refined: dict[str, Any] | None = None,
    smoothed: dict[str, Any] | None = None,
) -> OverlaySources:
    """The synthetic tiling, projected onto the seam.

    Args:
        refined: Per-kind level-1 tables.
        smoothed: Per-kind level-2 tables.

    Returns:
        The sources the builder consumes.
    """
    return OverlaySources(
        vertex_targets=_tiling(),
        cp_rows=_cp_rows(),
        saddle_rows=_saddle_rows(),
        refined_by_kind=refined or {},
        smoothed_by_kind=smoothed or {},
        center=CENTER,
        radius=RADIUS,
        plt_path="/data/Pd.plt",
        atom_number=1,
        atom_symbol="Pd",
        field_name="Electron Density",
    )


class TestOverlayFromSources:
    """The seam builds the same document from a projected state."""

    def test_the_vertex_table_alone_gives_the_level_0_ring(self) -> None:
        overlay = overlay_from_sources(
            _sources(), name="rho", polarity="maximum", level=LEVEL_GEODESIC
        )

        assert len(overlay.rings) == 1
        assert overlay.rings[0].enclosed_id == "MAX_1"
        assert overlay.rings[0].refinement_level == LEVEL_GEODESIC

    def test_the_provenance_comes_from_the_sources(self) -> None:
        overlay = overlay_from_sources(_sources(), name="rho", level=LEVEL_GEODESIC)

        assert overlay.source_plt_path == "/data/Pd.plt"
        assert overlay.source_atom_number == 1
        assert overlay.source_atom_symbol == "Pd"
        assert overlay.source_field == "Electron Density"
        assert overlay.source_radius == pytest.approx(RADIUS)

    def test_the_carry_list_carries_extrema_and_saddles(self) -> None:
        """A ring's nodes ARE saddles, so they must be in the file.

        The two sources use two frames: the basin centre is world, the seed
        position is already centred. Reading both through one builder is the
        asymmetry this pins.
        """
        overlay = overlay_from_sources(_sources(), name="rho", level=LEVEL_GEODESIC)

        by_id = {c.cp_id: c for c in overlay.cps}
        assert by_id["MAX_1"].unit_position == pytest.approx((0.0, 0.0, 1.0))
        assert by_id["SAD_1"].unit_position == pytest.approx(
            (0.7071067811865476, 0.0, 0.7071067811865476)
        )
        assert by_id["SAD_2"].net_index == -3

    def test_the_level_1_paths_become_the_ring(self) -> None:
        """The ring's geometry is the traced paths, not the Step 3 arcs.

        The vertex table's arcs are all the same quarter great circle, so the
        ring's corners are only present when the level-1 table supplied them.
        """
        labels = ["SAD_1[0]", "SAD_1[1]", "SAD_2[0]", "SAD_2[1]"]
        overlay = overlay_from_sources(
            _sources(refined={"descent": _refined(labels)}),
            name="rho",
            level=LEVEL_REFINED,
        )

        ring = overlay.rings[0]
        assert ring.refinement_level == LEVEL_REFINED
        assert ring.edge_ids == tuple(labels)
        assert set(ring.unit_points) == set(_CORNERS)

    def test_the_level_2_curves_replace_the_level_1_paths(self) -> None:
        labels = ["SAD_1[0]", "SAD_1[1]", "SAD_2[0]", "SAD_2[1]"]
        overlay = overlay_from_sources(
            _sources(
                refined={"descent": _refined(labels)},
                smoothed={"descent": _smoothed(len(labels))},
            ),
            name="rho",
            level=LEVEL_SMOOTHED,
        )

        assert overlay.rings[0].refinement_level == LEVEL_SMOOTHED
        # The smoothed curve is a UNIT radial scaled by the radius, so it lands
        # on the same shell as the level-1 path it replaces.
        radii = [
            (p[0] ** 2 + p[1] ** 2 + p[2] ** 2) ** 0.5
            for p in overlay.rings[0].unit_points
        ]
        assert radii == pytest.approx([1.0] * len(radii), abs=1e-9)

    def test_both_polarity_merges_into_one_document(self) -> None:
        overlay = overlay_from_sources(
            _sources(), name="rho", polarity="both", level=LEVEL_GEODESIC
        )

        assert overlay.stats["n_max_rings"] == 1
        assert len({c.cp_id for c in overlay.cps}) == len(overlay.cps)

    def test_an_unknown_polarity_is_refused(self) -> None:
        with pytest.raises(ValueError, match="polarity"):
            overlay_from_sources(_sources(), name="rho", polarity="saddle")

    def test_an_unknown_level_is_refused(self) -> None:
        with pytest.raises(ValueError, match="level"):
            overlay_from_sources(_sources(), name="rho", level=7)


class TestGeodesicFallbackFilter:
    """Dropping the refused traces must drop BOTH levels, by index."""

    def test_the_fallbacks_are_recorded_when_kept(self) -> None:
        labels = ["SAD_1[0]", "SAD_1[1]", "SAD_2[0]", "SAD_2[1]"]
        overlay = overlay_from_sources(
            _sources(refined={"descent": _refined(labels, fallbacks=["SAD_2[0]"])}),
            name="rho",
            level=LEVEL_REFINED,
        )

        assert overlay.rings[0].n_geodesic_fallbacks == 1
        assert overlay.stats["n_geodesic_fallbacks"] == 1

    def test_dropping_the_fallbacks_drops_the_level_2_curve_with_them(self) -> None:
        """The pairing bug: filter level 1 and not level 2 and every smoothed
        curve lands on the wrong connection. The lists must be filtered by the
        same indices, so the zip stays honest.
        """
        labels = ["SAD_1[0]", "SAD_1[1]", "SAD_2[0]", "SAD_2[1]"]
        sources = _sources(
            refined={"descent": _refined(labels, fallbacks=["SAD_1[0]"])},
            smoothed={"descent": _smoothed(len(labels))},
        )

        overlay = overlay_from_sources(
            sources,
            name="rho",
            level=LEVEL_SMOOTHED,
            keep_geodesic_fallbacks=False,
        )

        # Three of the ring's four edges survive, so no level covers the whole
        # ring and the ring falls back to its own polyline -- the honest answer
        # when a segment of the boundary is missing.
        assert overlay.rings[0].refinement_level == LEVEL_GEODESIC
        assert overlay.stats["n_geodesic_fallbacks"] == 0

    def test_a_length_mismatch_between_the_levels_falls_back(self) -> None:
        """A smoothed table that does not match level 1 is an out-of-sync replay."""
        labels = ["SAD_1[0]", "SAD_1[1]", "SAD_2[0]", "SAD_2[1]"]
        sources = _sources(
            refined={"descent": _refined(labels)},
            smoothed={"descent": _smoothed(len(labels) - 1)},
        )

        overlay = overlay_from_sources(sources, name="rho", level=LEVEL_SMOOTHED)

        assert overlay.rings[0].refinement_level == LEVEL_REFINED


class TestSourcesFromContext:
    """The CLI's projection of a replayed context onto the seam."""

    class _Ctx:
        """The attributes :func:`sources_from_context` reads."""

        def __init__(self) -> None:
            self.vertex_targets = _tiling()
            self.basin_centers: list[Any] = []
            self.seeds: list[Any] = []
            self.unverified_seeds: list[Any] = []
            self.refined_connections: dict[str, Any] = {"descent": ["x"]}
            self.smoothed_connections: dict[str, Any] = {}
            self.center = CENTER
            self.sphere_radius = RADIUS
            self.plt_path = "/data/Pd.plt"
            self.atom_num = 1
            self.field_name = "Electron Density"

    def test_the_per_kind_tables_are_carried_through(self) -> None:
        sources = sources_from_context(self._Ctx(), atom_symbol="Pd")

        assert sources.refined_by_kind == {"descent": ["x"]}
        assert sources.smoothed_by_kind == {}
        assert sources.atom_symbol == "Pd"
        assert sources.radius == pytest.approx(RADIUS)


class TestViewerLevelResolution:
    """The button exports the level the operator switched on."""

    def test_the_switch_names_are_the_ones_the_emitter_reads(self) -> None:
        from gba_topology2.src.sphere_viewer import refine_switch_keys

        assert refine_switch_keys("descent") == (
            "refine_max_boundary",
            "refine_max_boundary_l2",
        )
        assert refine_switch_keys("ascent") == (
            "refine_min_boundary",
            "refine_min_boundary_l2",
        )

    def test_an_unknown_kind_is_refused(self) -> None:
        from gba_topology2.src.sphere_viewer import refine_switch_keys

        with pytest.raises(KeyError):
            refine_switch_keys("sideways")

    def test_the_level_is_the_highest_switch_on(self) -> None:
        from gba_topology2.src.sphere_viewer import resolve_export_level

        assert resolve_export_level(True, True) == LEVEL_SMOOTHED
        assert resolve_export_level(True, False) == LEVEL_REFINED
        assert resolve_export_level(False, False) == LEVEL_GEODESIC

    def test_level_2_without_level_1_is_level_1(self) -> None:
        """Level 2 smooths level 1's polyline; with it off there is nothing to
        smooth, so the exported boundary is the traced path, not a curve built
        from the Step 3 ring."""
        from gba_topology2.src.sphere_viewer import resolve_export_level

        assert resolve_export_level(False, True) == LEVEL_GEODESIC


class TestViewerExportAction:
    """The button is wired to the seam, not to a second implementation.

    The action lives in the ``run_sphere_viewer`` closure, which needs a trame
    server and a render window, so the wiring is checked structurally -- the
    same approach ``test_sphere_viewer_param_triggers.py`` uses for the
    subscription list.
    """

    def test_the_action_is_registered(self) -> None:
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        assert '@ctrl.add("export_boundary_overlay")' in source

    def test_the_action_calls_the_shared_builder(self) -> None:
        """A second assembly in the viewer is the drift this seam prevents."""
        tree = ast.parse(_VIEWER_SOURCE.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == "export_boundary_overlay"
            ):
                names = {
                    call.func.id
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                }
                assert "overlay_from_sources" in names
                return
        raise AssertionError("export_boundary_overlay is not defined in the viewer")

    def test_the_export_state_keys_are_initialised(self) -> None:
        """The card binds to them, so an unset key is a half-drawn card."""
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        for key in (
            "overlay_export_name",
            "overlay_export_polarity",
            "overlay_last_exported_path",
            "overlay_export_summary",
            "overlay_export_error",
        ):
            assert f"state.{key} =" in source, f"{key} is never initialised"

    def test_the_export_keys_are_not_pipeline_controls(self) -> None:
        """An export is a pure state read.

        These keys are the button's label, its confirmation chip and its error
        line. Registering them as recompute triggers would rebuild the whole
        Morse pipeline every time the operator typed a name, and registering
        them in ``DEFAULT_UI_STATE`` would put them in the params snapshot,
        which is not what an overlay file is for.
        """
        from gba_topology2.src.params_schema import DEFAULT_UI_STATE

        for key in (
            "overlay_export_name",
            "overlay_export_polarity",
            "overlay_last_exported_path",
            "overlay_export_summary",
            "overlay_export_error",
        ):
            assert key not in DEFAULT_UI_STATE, f"{key} is a pipeline control"

    def test_the_seeds_are_cached_for_the_export(self) -> None:
        """A saddle's position, fold order and value exist only on the seed.

        Without ``runtime_seeds`` the exported CP list has no saddles, and a
        boundary with nothing at its corners is the file the operator cannot
        use for the comparison the feature exists for.
        """
        source = _VIEWER_SOURCE.read_text(encoding="utf-8")

        assert "runtime_seeds: list[SaddleLaunchSeed] = []" in source
        assert "runtime_seeds = [*seeds, *unverified_seeds]" in source
