"""Tests for :mod:`gba_topology2.src.basin_overlay`.

The overlay is a file format with a frame contract, so the tests are about the
contract, not about drawing:

* a ring that leaves and returns to its start, with no duplicated joint;
* the level rule -- highest available, per ring, with the fallback recorded;
* the round trip through JSON, byte-identical;
* placement on a sphere of a DIFFERENT radius and centre, which is the whole
  reason the format stores unit radials;
* the reader refusing a file of world coordinates, the one failure mode that
  would draw a plausible picture of the wrong geometry.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from gba_topology2.src.basin_overlay import (
    LEVEL_GEODESIC,
    LEVEL_REFINED,
    LEVEL_SMOOTHED,
    OVERLAY_SCHEMA_VERSION,
    OVERLAY_SUFFIX,
    BoundaryOverlay,
    OverlayCP,
    OverlayRing,
    build_boundary_overlay,
    compute_overlay_stats,
    cp_from_row,
    default_overlay_path,
    list_directory_overlays,
    list_overlays,
    overlay_from_dict,
    overlay_label,
    overlay_summary,
    overlay_to_dict,
    place_overlay,
    place_points,
    read_overlay,
    ring_table,
    saddle_cp,
    slugify_overlay_name,
    unit_radials,
    write_overlay,
)

CENTER = (1.0, -2.0, 0.5)
RADIUS = 2.5
STAMP = datetime(2026, 12, 8, 15, 33, 50, tzinfo=timezone.utc)


@dataclass(frozen=True)
class _Ring:
    """Stand-in for ``connection_loops.ConnectionLoops``.

    The overlay consumes a structural shape on purpose, so the test must not
    import the graph builder to make one.
    """

    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    enclosed_id: str | None
    points: tuple[tuple[float, float, float], ...]


def _flat(points: Any) -> list[float]:
    """Flatten a point sequence for an approximate comparison.

    ``pytest.approx`` refuses nested structures, and an overlay's geometry is a
    tuple of 3-tuples, so the comparison flattens both sides.

    Args:
        points: Any sequence of 3-sequences.

    Returns:
        The coordinates in order, as one list.
    """
    return [float(c) for p in points for c in p]


def _angular_gaps(points: Any) -> list[float]:
    """Degrees between consecutive points, measured about the origin.

    Args:
        points: Sequence of 3-sequences, anywhere on the sphere.

    Returns:
        The central angle of each successive pair, in degrees.
    """
    gaps: list[float] = []
    for a, b in pairwise(np.asarray(points, dtype=float)):
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        gaps.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    return gaps


def _on_sphere(unit: tuple[float, float, float]) -> tuple[float, float, float]:
    """Put a direction on the source sphere, in the world frame.

    Args:
        unit: A direction.

    Returns:
        The world-frame point at ``CENTER + RADIUS * unit``.
    """
    c = np.asarray(CENTER)
    v = np.asarray(unit, dtype=np.float64)
    v = v / np.linalg.norm(v)
    w = v * RADIUS + c
    return (float(w[0]), float(w[1]), float(w[2]))


def _square_ring() -> _Ring:
    """A four-node ring around a maximum: min, saddle, min, saddle.

    Returns:
        A ring whose great-arc polyline has one point per corner, plus the
        closing joint, so the concatenation's de-duplication is exercised.
    """
    corners = [
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (-1.0, 0.0, 0.0),
    ]
    pts = [_on_sphere(c) for c in corners]
    pts.append(pts[0])
    return _Ring(
        node_ids=("MIN_1", "SAD_1", "MIN_2", "SAD_2"),
        edge_ids=("SAD_1[0]", "SAD_2[0]", "SAD_1[1]", "SAD_2[1]"),
        enclosed_id="MAX_1",
        points=tuple(pts),
    )


def _paths(level_points: int) -> dict[str, list[tuple[float, float, float]]]:
    """A per-edge path table whose paths share joints, as real ones do.

    Args:
        level_points: Points per path. Each path runs from its edge's source
            node to its target node, so consecutive paths share a corner.

    Returns:
        ``edge label -> polyline``.
    """
    corners = {
        "SAD_1[0]": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        "SAD_2[0]": ((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
        "SAD_1[1]": ((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        "SAD_2[1]": ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
    }
    out: dict[str, list[tuple[float, float, float]]] = {}
    for label, (a, b) in corners.items():
        if level_points <= 2:
            out[label] = [_on_sphere(a), _on_sphere(b)]
            continue
        va, vb = np.asarray(a, float), np.asarray(b, float)
        pts = []
        for k in range(level_points):
            t = k / (level_points - 1)
            v = va * (1 - t) + vb * t
            pts.append(_on_sphere(tuple(v / np.linalg.norm(v))))
        out[label] = pts
    return out


def _cps() -> list[OverlayCP]:
    """Two extrema and one saddle, on the source sphere.

    Returns:
        The CP list a minimal overlay carries.
    """
    return [
        OverlayCP("MAX_1", "maximum", (0.0, 1.0, 0.0), value=0.75, net_index=1),
        OverlayCP("MIN_1", "minimum", (0.0, -1.0, 0.0), value=-0.25, net_index=1),
        OverlayCP(
            "SAD_1", "saddle", (1.0, 0.0, 0.0), value=0.1, net_index=0, vertex_id=42
        ),
    ]


def _overlay(**kw: Any) -> BoundaryOverlay:
    """Build a minimal overlay; keyword arguments override the defaults.

    Returns:
        The overlay.
    """
    args: dict[str, Any] = {
        "name": "rho_max",
        "rings": [_square_ring()],
        "paths_by_level": {LEVEL_REFINED: _paths(2)},
        "cps": _cps(),
        "center": CENTER,
        "radius": RADIUS,
        "source_plt_path": "/data/Pd.plt",
        "source_atom_number": 1,
        "source_atom_symbol": "Pd",
        "source_field": "Electron Density (condensed)",
        "params_schema_version": 17,
        "timestamp": STAMP,
    }
    args.update(kw)
    return build_boundary_overlay(**args)


class TestUnitRadials:
    """The forward half of the frame contract."""

    def test_a_world_point_becomes_a_unit_direction_about_the_centre(self) -> None:
        w = _on_sphere((0.0, 1.0, 0.0))

        u = unit_radials([w], CENTER)[0]

        assert u == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)

    def test_the_radius_is_discarded(self) -> None:
        """A point at 3R and the same direction at R give one radial.

        That is the property that makes an overlay survive a stretched sphere:
        the radius is not in the data, so the target's radius wins.
        """
        far = tuple(np.asarray((0.0, 0.0, 1.0)) * (RADIUS * 3) + np.asarray(CENTER))

        u = unit_radials([tuple(float(x) for x in far)], CENTER)[0]

        assert u == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)

    def test_a_point_at_the_centre_is_refused(self) -> None:
        """No direction exists, and a zero vector would draw through the sphere."""
        with pytest.raises(ValueError, match="coincides with the centre"):
            unit_radials([CENTER], CENTER)


class TestPlacePoints:
    """The inverse half, and the guards a hand-built overlay must pass."""

    def test_points_land_on_the_target_sphere(self) -> None:
        u = unit_radials([_on_sphere((0.0, 1.0, 0.0))], CENTER)

        placed = place_points(u, (10.0, 0.0, 0.0), 7.0)

        assert placed[0] == pytest.approx((10.0, 7.0, 0.0), abs=1e-12)

    def test_the_source_centre_and_radius_do_not_move_the_result(self) -> None:
        """Placement is the TARGET's geometry, so provenance cannot leak in."""
        u = unit_radials([_on_sphere((1.0, 1.0, 0.0))], CENTER)

        a = place_points(u, CENTER, RADIUS)
        b = place_points(u, (0.0, 0.0, 0.0), 1.0)

        assert a[0] == pytest.approx(
            tuple(np.asarray(b[0]) * RADIUS + np.asarray(CENTER)), abs=1e-12
        )

    def test_a_non_unit_stored_point_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not 1"):
            place_points([(0.0, 2.0, 0.0)], CENTER, RADIUS)

    def test_a_non_positive_radius_is_refused(self) -> None:
        with pytest.raises(ValueError, match="radius must be positive"):
            place_points([(0.0, 1.0, 0.0)], CENTER, 0.0)

    def test_place_overlay_keeps_the_per_ring_order(self) -> None:
        overlay = _overlay()

        placed = place_overlay(overlay, CENTER, RADIUS)

        assert len(placed["rings"]) == len(overlay.rings)
        assert len(placed["cps"]) == len(overlay.cps)
        for ring, pts in zip(overlay.rings, placed["rings"], strict=True):
            assert len(pts) == len(ring.unit_points)
            radii = [
                float(np.linalg.norm(np.asarray(p) - np.asarray(CENTER))) for p in pts
            ]
            assert radii == pytest.approx([RADIUS] * len(pts), abs=1e-9)


class TestRingAssembly:
    """The ring is one closed circuit, not four paths with doubled corners."""

    def test_shared_joints_are_not_duplicated(self) -> None:
        """Four 2-point paths around a square give four points, not eight.

        Each path is saddle-first, so path i ends where path i+1 starts. Keeping
        both copies puts a doubled vertex at every corner of the boundary.
        """
        overlay = _overlay(
            paths_by_level={
                LEVEL_REFINED: {
                    "SAD_1[0]": [_on_sphere((1, 0, 0)), _on_sphere((0, 0, 1))],
                    "SAD_2[0]": [_on_sphere((0, 0, 1)), _on_sphere((-1, 0, 0))],
                    "SAD_1[1]": [_on_sphere((-1, 0, 0)), _on_sphere((0, 0, -1))],
                    "SAD_2[1]": [_on_sphere((0, 0, -1)), _on_sphere((1, 0, 0))],
                }
            }
        )

        assert len(overlay.rings[0].unit_points) == 4

    def test_saddle_first_paths_grouped_by_saddle_still_form_one_circuit(
        self,
    ) -> None:
        """The real storage convention: every path saddle-first, edges by saddle.

        ``RefinedConnection.points`` and ``ConnectionEdge.arc_points`` both start
        at the saddle, and a ring alternates minimum, saddle, minimum, saddle. So
        the stored paths arrive grouped by saddle and running backward along the
        circuit every other step. Concatenating them in list order teleports the
        ring back to the saddle at each of those joins, and the exported
        ``unit_points`` contain jumps of a whole edge length -- overlapping loops,
        not a boundary, and unusable as a wedge seed ring.

        This is not hypothetical: every ring in a real exported overlay had seven
        ~1.04 rad jumps in eight edges until the join chained by geometry.
        """
        corners = {
            "MIN_1": (0.0, 0.0, 1.0),
            "SAD_1": (1.0, 0.0, 0.0),
            "MIN_2": (0.0, 0.0, -1.0),
            "SAD_2": (-1.0, 0.0, 0.0),
        }
        saddle_first = {
            "SAD_1[0]": ["SAD_1", "MIN_1"],
            "SAD_2[0]": ["SAD_2", "MIN_2"],
            "SAD_1[1]": ["SAD_1", "MIN_2"],
            "SAD_2[1]": ["SAD_2", "MIN_1"],
        }
        paths = {
            edge: [_on_sphere(corners[a]), _on_sphere(corners[b])]
            for edge, (a, b) in saddle_first.items()
        }

        overlay = _overlay(paths_by_level={LEVEL_REFINED: paths})
        pts = [np.asarray(p, float) for p in overlay.rings[0].unit_points]

        assert len(pts) == 4
        steps = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
        # A square of unit radials has four equal sides; a broken join shows up
        # as one side much longer than the others.
        assert steps.max() == pytest.approx(steps.min(), rel=1e-9)

    def test_path_order_does_not_change_the_ring(self) -> None:
        """Chaining is by geometry, so any input order gives the same circuit."""
        corners = {
            "MIN_1": (0.0, 0.0, 1.0),
            "SAD_1": (1.0, 0.0, 0.0),
            "MIN_2": (0.0, 0.0, -1.0),
            "SAD_2": (-1.0, 0.0, 0.0),
        }
        saddle_first = {
            "SAD_1[0]": ["SAD_1", "MIN_1"],
            "SAD_2[0]": ["SAD_2", "MIN_2"],
            "SAD_1[1]": ["SAD_1", "MIN_2"],
            "SAD_2[1]": ["SAD_2", "MIN_1"],
        }
        paths = {
            edge: [_on_sphere(corners[a]), _on_sphere(corners[b])]
            for edge, (a, b) in saddle_first.items()
        }
        forward = _overlay(paths_by_level={LEVEL_REFINED: paths})
        shuffled = {
            edge: list(reversed(paths[edge])) if k % 2 else list(paths[edge])
            for k, edge in enumerate(sorted(paths, reverse=True))
        }
        reversed_input = _overlay(paths_by_level={LEVEL_REFINED: shuffled})

        def circuit(overlay: BoundaryOverlay) -> set[tuple[float, ...]]:
            pts = [
                tuple(np.round(np.asarray(p, float), 9))
                for p in overlay.rings[0].unit_points
            ]
            return set(pts)

        assert circuit(reversed_input) == circuit(forward)
        assert len(reversed_input.rings[0].unit_points) == 4

    def test_the_ring_closes_back_to_its_first_point(self) -> None:
        """The last point must be adjacent to the first, endpoints not repeated."""
        overlay = _overlay()
        pts = overlay.rings[0].unit_points

        first = np.asarray(pts[0])
        last = np.asarray(pts[-1])
        assert float(np.linalg.norm(first - last)) > 1e-9
        # Closing the ring by hand gives a closed circuit of unit radials.
        assert float(np.linalg.norm(first)) == pytest.approx(1.0, abs=1e-9)

    def test_a_smoothed_ring_replaces_the_refined_one(self) -> None:
        """Level 2 wins when it covers every edge, and the file says so."""
        overlay = _overlay(
            paths_by_level={
                LEVEL_REFINED: _paths(2),
                LEVEL_SMOOTHED: _paths(9),
            }
        )

        ring = overlay.rings[0]
        assert ring.refinement_level == LEVEL_SMOOTHED
        assert len(ring.unit_points) > 4

    def test_a_partial_level_2_falls_back_to_level_1_for_that_ring(self) -> None:
        """A ring is never half smoothed: the level is per ring, all or nothing."""
        partial = _paths(9)
        partial.pop("SAD_2[1]")

        overlay = _overlay(
            paths_by_level={LEVEL_REFINED: _paths(2), LEVEL_SMOOTHED: partial}
        )

        assert overlay.rings[0].refinement_level == LEVEL_REFINED

    def test_no_paths_at_all_falls_back_to_the_ring_polyline(self) -> None:
        overlay = _overlay(paths_by_level={})

        ring = overlay.rings[0]
        assert ring.refinement_level == LEVEL_GEODESIC
        assert len(ring.unit_points) == 4

    def test_a_ring_with_no_geometry_anywhere_is_refused(self) -> None:
        empty = _Ring(
            node_ids=("MIN_1", "SAD_1"),
            edge_ids=("SAD_1[0]", "SAD_2[0]"),
            enclosed_id="MAX_1",
            points=(),
        )

        with pytest.raises(ValueError, match="nothing to export"):
            _overlay(rings=[empty], paths_by_level={})

    def test_a_ring_that_names_no_enclosed_cp_is_refused(self) -> None:
        anonymous = _Ring(
            node_ids=("MIN_1", "SAD_1"),
            edge_ids=("SAD_1[0]", "SAD_2[0]"),
            enclosed_id=None,
            points=(),
        )

        with pytest.raises(ValueError, match="name the CP it encloses"):
            _overlay(rings=[anonymous], paths_by_level={})

    def test_an_unknown_refinement_level_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Unknown refinement level"):
            _overlay(paths_by_level={7: {}})

    def test_a_non_positive_radius_is_refused(self) -> None:
        with pytest.raises(ValueError, match="radius must be positive"):
            _overlay(radius=0.0)


class TestEnclosedPolarity:
    """A ring's nodes name the polarity it encloses, by being the opposite."""

    def test_a_ring_of_minima_and_saddles_encloses_a_maximum(self) -> None:
        assert _overlay().rings[0].enclosed_polarity == "maximum"

    def test_a_ring_of_maxima_and_saddles_encloses_a_minimum(self) -> None:
        ring = _Ring(
            node_ids=("MAX_1", "SAD_1", "MAX_2", "SAD_2"),
            edge_ids=("SAD_1[0]", "SAD_2[0]", "SAD_1[1]", "SAD_2[1]"),
            enclosed_id="MIN_1",
            points=_square_ring().points,
        )

        overlay = _overlay(rings=[ring])

        assert overlay.rings[0].enclosed_polarity == "minimum"

    def test_an_effective_id_is_read_the_same_way(self) -> None:
        """``E-MAX_MC31`` carries the MAX token, so the prefix is not a problem."""
        ring = _Ring(
            node_ids=("E-MIN_MC1", "E-SAD_MS25", "E-MIN_MC2", "E-SAD_MC5"),
            edge_ids=("a", "b", "c", "d"),
            enclosed_id="E-MAX_MC31",
            points=_square_ring().points,
        )

        assert _overlay(rings=[ring]).rings[0].enclosed_polarity == "maximum"


class TestStats:
    """The overlay must describe its own holes."""

    def test_the_counts_describe_the_content(self) -> None:
        stats = _overlay(
            paths_by_level={LEVEL_SMOOTHED: _paths(5)},
            fallback_labels={"SAD_1[0]"},
        ).stats

        assert stats["n_rings"] == 1
        assert stats["n_max_rings"] == 1
        assert stats["n_min_rings"] == 0
        assert stats["n_connections"] == 4
        assert stats["n_geodesic_fallbacks"] == 1
        assert stats["n_cps"] == 3
        assert stats["n_max_cps"] == 1
        assert stats["n_saddle_cps"] == 1
        assert stats["levels"] == {"level_0": 0, "level_1": 0, "level_2": 1}

    def test_a_missing_ring_is_recorded_as_a_hole(self) -> None:
        overlay = _overlay(cp_ids_without_ring=["MAX_9", "MAX_7"])

        assert overlay.stats["n_cps_without_ring"] == 2
        assert overlay.stats["cp_ids_without_ring"] == ["MAX_7", "MAX_9"]

    def test_compute_overlay_stats_defaults_the_levels_from_the_rings(self) -> None:
        overlay = _overlay(paths_by_level={LEVEL_SMOOTHED: _paths(5)})

        stats = compute_overlay_stats(overlay.rings, overlay.cps)

        assert stats["levels"]["level_2"] == 1
        assert stats["n_rings"] == 1

    def test_a_merged_overlay_recounts_from_the_joined_rings(self) -> None:
        """The ``--polarity both`` path: merged stats describe the merged file."""
        from gba_topology2.export_overlay import merge_overlays

        maxima = _overlay()
        minima = _overlay(
            rings=[
                _Ring(
                    node_ids=("MAX_1", "SAD_1", "MAX_2", "SAD_2"),
                    edge_ids=("SAD_1[0]", "SAD_2[0]", "SAD_1[1]", "SAD_2[1]"),
                    enclosed_id="MIN_1",
                    points=_square_ring().points,
                )
            ]
        )

        merged = merge_overlays([maxima, minima], "rho_both")

        assert merged.name == "rho_both"
        assert len(merged.rings) == 2
        assert merged.stats["n_max_rings"] == 1
        assert merged.stats["n_min_rings"] == 1
        # Both polarities carry the same CP set; the merge must not double it.
        assert len(merged.cps) == len(_cps())
        assert merged.stats["n_cps"] == 3


class TestSerialization:
    """The file is the artifact, so the round trip is the contract."""

    def test_the_round_trip_is_exact(self) -> None:
        overlay = _overlay(paths_by_level={LEVEL_SMOOTHED: _paths(5)})

        back = overlay_from_dict(overlay_to_dict(overlay))

        assert back.name == overlay.name
        assert back.source_field == overlay.source_field
        assert back.source_center == pytest.approx(overlay.source_center)
        assert back.source_radius == pytest.approx(overlay.source_radius)
        assert back.stats == overlay.stats
        assert len(back.rings) == len(overlay.rings)
        assert _flat(back.rings[0].unit_points) == pytest.approx(
            _flat(overlay.rings[0].unit_points), abs=1e-12
        )
        assert back.rings[0].node_ids == overlay.rings[0].node_ids
        assert back.cps[2].cp_id == "SAD_1"
        assert back.cps[2].net_index == 0

    def test_the_document_is_json_safe(self) -> None:
        text = json.dumps(overlay_to_dict(_overlay()), sort_keys=True)

        assert OVERLAY_SCHEMA_VERSION == 1
        assert '"overlay_schema_version": 1' in text

    def test_an_unsupported_schema_version_is_refused(self) -> None:
        payload = overlay_to_dict(_overlay())
        payload["overlay_schema_version"] = 99

        with pytest.raises(ValueError, match="Unsupported overlay_schema_version"):
            overlay_from_dict(payload)

    def test_world_coordinates_are_refused_as_not_unit(self) -> None:
        """The one failure that would draw a plausible picture of the wrong thing."""
        payload = overlay_to_dict(_overlay())
        payload["rings"][0]["unit_points"][0] = [1.0, -2.0, 3.0]

        with pytest.raises(ValueError, match="UNIT radials"):
            overlay_from_dict(payload)

    def test_a_non_finite_point_is_refused(self) -> None:
        payload = overlay_to_dict(_overlay())
        payload["rings"][0]["unit_points"][0] = [float("nan"), 0.0, 1.0]

        with pytest.raises(ValueError, match="non-finite"):
            overlay_from_dict(payload)

    def test_a_truncated_ring_is_refused(self) -> None:
        payload = overlay_to_dict(_overlay())
        payload["rings"][0]["node_ids"] = payload["rings"][0]["node_ids"][:-1]

        with pytest.raises(ValueError, match="cannot connect"):
            overlay_from_dict(payload)

    def test_a_ring_with_no_points_is_refused(self) -> None:
        payload = overlay_to_dict(_overlay())
        payload["rings"][0]["unit_points"] = []

        with pytest.raises(ValueError, match="carries no points"):
            overlay_from_dict(payload)

    def test_a_missing_section_is_refused(self) -> None:
        payload = overlay_to_dict(_overlay())
        payload.pop("cps")

        with pytest.raises(KeyError, match="'cps'"):
            overlay_from_dict(payload)

    def test_a_bad_source_centre_is_refused(self) -> None:
        payload = overlay_to_dict(_overlay())
        payload["source"]["center"] = [1.0, 2.0]

        with pytest.raises(ValueError, match="center must be 3D"):
            overlay_from_dict(payload)

    def test_an_unknown_cp_polarity_is_refused(self) -> None:
        payload = overlay_to_dict(_overlay())
        payload["cps"][0]["polarity"] = "extremum"

        with pytest.raises(ValueError, match="Invalid CP polarity"):
            overlay_from_dict(payload)

    def test_origin_id_survives_as_none(self) -> None:
        """None is a real value here: "raw CP, no origin", not "missing"."""
        payload = overlay_to_dict(_overlay())

        back = overlay_from_dict(payload)

        assert payload["cps"][0]["origin_id"] is None
        assert back.cps[0].origin_id is None


class TestCPBuilders:
    """The two frame conventions, written down as tests."""

    def test_cp_from_row_centres_a_world_position(self) -> None:
        row = {
            "id": "E-MAX_MC31",
            "polarity": "maximum",
            "position": _on_sphere((0.0, 0.0, 1.0)),
            "value": 1.5,
            "net_index": 1,
            "member_count": 3,
            "is_effective": True,
            "vertex_id": -1,
            "origin_id": "CLUSTER_7",
        }

        cp = cp_from_row(row, CENTER)

        assert cp.cp_id == "E-MAX_MC31"
        assert cp.unit_position == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
        assert cp.member_count == 3
        assert cp.origin_id == "CLUSTER_7"

    def test_saddle_cp_reads_a_centred_position_directly(self) -> None:
        """Seeds are centred already, so the radial is taken about the origin."""
        cp = saddle_cp(
            {
                "saddle_id": "E-SAD_MS25",
                "saddle_position": (0.0, 1.0, 0.0),
                "saddle_value": 0.2,
                "vertex_id": -1,
                "fold_order": 4,
                "is_effective": True,
            }
        )

        assert cp.polarity == "saddle"
        assert cp.unit_position == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)
        assert cp.net_index == -3
        assert cp.is_effective is True

    def test_the_index_is_one_minus_the_fold_order(self) -> None:
        """A fold-2 saddle is -1, a monkey saddle -2, the merged one -3.

        This is the convention the Euler sum closes on, and it is the number
        the operator is comparing when they look at a saddle across two fields.
        """

        def index_of(fold_order: int) -> int:
            return saddle_cp(
                {
                    "saddle_id": "SAD_1",
                    "saddle_position": (1.0, 0.0, 0.0),
                    "fold_order": fold_order,
                }
            ).net_index

        assert index_of(2) == -1
        assert index_of(3) == -2
        assert index_of(4) == -3


class TestOverlayRingGuards:
    """The dataclass refuses the shapes that cannot be drawn."""

    def test_a_mismatched_edge_count_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot connect"):
            OverlayRing(
                enclosed_id="MAX_1",
                enclosed_polarity="maximum",
                node_ids=("MIN_1", "SAD_1"),
                edge_ids=("a",),
                unit_points=((0.0, 0.0, 1.0),),
            )

    def test_an_unknown_enclosed_polarity_is_refused(self) -> None:
        with pytest.raises(ValueError, match="enclosed_polarity"):
            OverlayRing(
                enclosed_id="MAX_1",
                enclosed_polarity="extremum",
                node_ids=("MIN_1",),
                edge_ids=("a",),
                unit_points=((0.0, 0.0, 1.0),),
            )


class TestFiles:
    """Naming, the library listing, and the write/read pair."""

    def test_the_name_is_slugified_for_the_filename(self) -> None:
        assert slugify_overlay_name("rho max basins!") == "rho_max_basins"
        assert slugify_overlay_name("  Rho--MAX  ") == "rho_max"

    def test_a_name_with_nothing_alphanumeric_is_refused(self) -> None:
        with pytest.raises(ValueError, match="filename-safe"):
            slugify_overlay_name("!!!")

    def test_the_default_path_is_beside_the_plt(self) -> None:
        path = default_overlay_path("/data/Pd_06_10k.plt", "rho max")

        assert path == os.path.join("/data", f"Pd_06_10k_rho_max{OVERLAY_SUFFIX}")

    def test_write_then_read_is_the_same_overlay(self, tmp_path: Any) -> None:
        overlay = _overlay(paths_by_level={LEVEL_SMOOTHED: _paths(5)})
        path = str(tmp_path / f"Pd_rho{OVERLAY_SUFFIX}")

        written = write_overlay(overlay, path)

        assert written == path
        back = read_overlay(path)
        assert _flat(back.rings[0].unit_points) == pytest.approx(
            _flat(overlay.rings[0].unit_points), abs=1e-12
        )
        assert back.stats == overlay.stats

    def test_the_written_file_is_sorted_and_indented(self, tmp_path: Any) -> None:
        path = str(tmp_path / f"Pd_rho{OVERLAY_SUFFIX}")

        write_overlay(_overlay(), path)

        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        assert text.endswith("\n")
        assert '\n  "cps": [' in text
        assert text.index('"cps"') < text.index('"name"')

    def test_list_overlays_finds_only_this_plts_overlays(self, tmp_path: Any) -> None:
        plt = tmp_path / "Pd.plt"
        plt.write_text("x")
        (tmp_path / f"Pd_rho{OVERLAY_SUFFIX}").write_text("{}")
        (tmp_path / f"Pd_tau{OVERLAY_SUFFIX}").write_text("{}")
        (tmp_path / f"Other_rho{OVERLAY_SUFFIX}").write_text("{}")
        (tmp_path / "Pd_rho_params.json").write_text("{}")

        found = list_overlays(str(plt))

        assert [os.path.basename(p) for p in found] == [
            "Pd_rho.overlay.json",
            "Pd_tau.overlay.json",
        ]

    def test_list_overlays_is_empty_for_a_missing_directory(
        self, tmp_path: Any
    ) -> None:
        """An overlay library is optional; a viewer with none must open."""
        assert list_overlays(str(tmp_path / "nope" / "Pd.plt")) == []

    def test_read_overlay_refuses_a_json_array(self, tmp_path: Any) -> None:
        path = tmp_path / "bad.overlay.json"
        path.write_text("[]")

        with pytest.raises(TypeError, match="not a JSON object"):
            read_overlay(str(path))

    def test_list_directory_overlays_includes_a_siblings_file(
        self, tmp_path: Any
    ) -> None:
        """The cross-system library: the file is named after where it came FROM.

        Drawing the undistorted crystal's basins on the stretched one is the
        whole point of the feature, and that file is ``Pd_rho.overlay.json``
        beside ``Pd_stretched.plt`` -- invisible to the companion-only scan.
        """
        (tmp_path / "Pd_stretched.plt").write_text("x")
        (tmp_path / f"Pd_stretched_rho{OVERLAY_SUFFIX}").write_text("{}")
        (tmp_path / f"Pd_rho{OVERLAY_SUFFIX}").write_text("{}")
        (tmp_path / "Pd_stretched_params.json").write_text("{}")

        found = list_directory_overlays(str(tmp_path / "Pd_stretched.plt"))

        assert [os.path.basename(p) for p in found] == [
            "Pd_stretched_rho.overlay.json",
            "Pd_rho.overlay.json",
        ]

    def test_list_directory_overlays_puts_this_dataset_first(
        self, tmp_path: Any
    ) -> None:
        """ "Yours, then the neighbourhood": the stem prefix sorts, not the name."""
        (tmp_path / "Zz.plt").write_text("x")
        (tmp_path / f"Aaa_rho{OVERLAY_SUFFIX}").write_text("{}")
        (tmp_path / f"Zz_rho{OVERLAY_SUFFIX}").write_text("{}")

        found = list_directory_overlays(str(tmp_path / "Zz.plt"))

        assert [os.path.basename(p) for p in found] == [
            "Zz_rho.overlay.json",
            "Aaa_rho.overlay.json",
        ]

    def test_list_directory_overlays_is_empty_for_a_missing_directory(
        self, tmp_path: Any
    ) -> None:
        assert list_directory_overlays(str(tmp_path / "nope" / "Pd.plt")) == []

    def test_the_label_strips_the_stem_only_for_this_dataset(self) -> None:
        assert (
            overlay_label("/data/Pd.plt", "/data/Pd_rho_max_basins.overlay.json")
            == "rho_max_basins"
        )
        assert (
            overlay_label("/data/Pd_stretched.plt", "/data/Pd_rho.overlay.json")
            == "Pd_rho"
        )

    def test_the_label_of_a_non_overlay_is_its_filename(self) -> None:
        assert overlay_label("/data/Pd.plt", "/data/notes.txt") == "notes.txt"


class TestReporting:
    """The CLI's inspection output."""

    def test_the_summary_names_the_source_field(self) -> None:
        text = overlay_summary(_overlay())

        assert "rho_max" in text
        assert "Electron Density (condensed)" in text
        assert "Pd.plt" in text
        assert "HOLES" not in text

    def test_the_summary_shouts_about_holes(self) -> None:
        text = overlay_summary(_overlay(cp_ids_without_ring=["MAX_7"]))

        assert "HOLES" in text
        assert "MAX_7" in text

    def test_the_ring_table_has_one_row_per_ring(self) -> None:
        text = ring_table(_overlay())

        assert "E-MAX" not in text  # this fixture's ring is a raw MAX_1
        assert len(text.splitlines()) == 3  # header, rule, one ring
        assert "MAX_1" in text

    def test_the_ring_table_honours_the_limit(self) -> None:
        two = _overlay(rings=[_square_ring(), _square_ring()])

        text = ring_table(two, limit=1)

        assert "more" in text


class TestGeometryIsPreserved:
    """The end-to-end claim: the same directions on a stretched sphere."""

    def test_a_stretched_sphere_gets_the_same_directions(self) -> None:
        """The use case: same orientation, new radius, same basins.

        The overlay is exported from the source sphere and drawn on a sphere of
        a different radius at a different centre. Every placed point must be at
        the target radius, and the angular separation between two ring points
        must equal the separation on the source -- the boundary is not stretched
        with the sphere, it is re-laid on it.
        """
        overlay = _overlay(paths_by_level={LEVEL_SMOOTHED: _paths(5)})
        before = _angular_gaps(overlay.rings[0].unit_points)

        placed = place_overlay(overlay, (0.0, 0.0, 0.0), RADIUS * 1.3)["rings"][0]

        assert _angular_gaps(placed) == pytest.approx(before, abs=1e-9)
        radii = [float(np.linalg.norm(np.asarray(p))) for p in placed]
        assert radii == pytest.approx([RADIUS * 1.3] * len(placed), abs=1e-9)
