"""Basin Boundary Overlay: export a basin structure and draw it on another field.

What this is for
----------------
The viewer computes the ring of connections around every extremum, refines it
with the field (level 1), smooths it (level 2), and then DISCARDS it when the
field selector changes: switching from *Electron Density* to *Shape Index*
re-runs the whole Morse pipeline against the new field, and the charge-density
basins are gone. The operator wants to tune the basins ONCE on the field that
defines them and then toggle them on over every other field of the set, and
over the same crystal after it has been stretched.

So this module defines one artifact -- a **boundary overlay** -- and the viewer
gains one concept: a *layer that is loaded, not computed*. An overlay carries
the boundary polylines and the effective critical points that own them, and it
is drawn on top of whatever field is currently displayed.

The frame contract: unit radials
--------------------------------
Every stored coordinate is a **unit radial in the centred atom frame**:
``(p - centre) / ||p - centre||``. Rendering is always

    world = unit * R_target + centre_target

with the centre and radius of the sphere BEING DRAWN, never the ones recorded
in the file. That single choice is what makes the overlay portable:

* same system, different field -- identical placement, because R and the centre
  are the same;
* a stretched crystal -- the overlay lands on the new sphere's surface in the
  same orientation, which is the comparison the feature exists for;
* a different atom offset -- still correct, because the centre comes from the
  mesh, not from the file.

**The contract this rests on: the target sphere is oriented the same way as the
source.** Directions are stored with no frame attached, so a rotated crystal
would need a rotation the file does not carry. That is deliberate -- a rotation
matrix is a knob that can be set wrong, and the use case (stretch a cubic cell
along z, recompute the fields) preserves the axes. The contract is restated on
:func:`place_overlay`, where violating it is visible, and the viewer's overlay
card shows it as a warning the moment the imported file names a different
``.plt`` than the one on screen.

The source centre and radius ARE recorded, as provenance: they say what the
overlay was measured on, and they let a reader verify the unit radials.

Why the unit radials are validated on read
------------------------------------------
A file of world coordinates read as unit radials produces a ring shrivelled
onto the unit sphere -- a plausible-looking picture of the wrong geometry,
which is the worst failure this feature can have. :func:`overlay_from_dict`
therefore checks that every stored point has unit norm and refuses the file.
It is the cheapest possible check for the one failure mode that would not
announce itself.

Pure module: numpy and the standard library only. No VTK, no trame, no file
reads at import time, so the format is testable in isolation and the CLI can
use it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "LEVEL_GEODESIC",
    "LEVEL_REFINED",
    "LEVEL_SMOOTHED",
    "OVERLAY_SCHEMA_VERSION",
    "OVERLAY_SUFFIX",
    "REFINEMENT_LEVELS",
    "BoundaryOverlay",
    "OverlayCP",
    "OverlayRing",
    "build_boundary_overlay",
    "compute_overlay_stats",
    "cp_from_row",
    "default_overlay_path",
    "list_directory_overlays",
    "list_overlays",
    "overlay_from_dict",
    "overlay_label",
    "overlay_summary",
    "overlay_to_dict",
    "place_overlay",
    "place_points",
    "read_overlay",
    "ring_table",
    "saddle_cp",
    "slugify_overlay_name",
    "unit_radials",
    "write_overlay",
]

#: A point in 3D, as a plain tuple so it is JSON-safe without a converter.
Point = tuple[float, float, float]

#: Refinement level 0: the Step 3 connection ring, a great arc per connection.
LEVEL_GEODESIC = 0

#: Refinement level 1: the path the field's gradient actually traced.
LEVEL_REFINED = 1

#: Refinement level 2: the smooth spherical curve through level 1's nodes.
LEVEL_SMOOTHED = 2

#: The levels the builder accepts, ascending.
REFINEMENT_LEVELS: tuple[int, ...] = (LEVEL_GEODESIC, LEVEL_REFINED, LEVEL_SMOOTHED)

#: Schema of an overlay document. Independent of the params snapshot's version:
#: an overlay is a different artifact with a different lifetime, and bumping one
#: must not invalidate files of the other.
OVERLAY_SCHEMA_VERSION = 1

#: Extension of an overlay file, so a directory listing separates it from the
#: ``_params.json`` snapshots that share its directory.
OVERLAY_SUFFIX = ".overlay.json"

#: Tolerance on the unit-norm check. A stored radial that is not unit is a
#: frame error, not a rounding error, so this is tight by design.
UNIT_NORM_TOL = 1e-6


@runtime_checkable
class RingLike(Protocol):
    """The ring shape :func:`build_boundary_overlay` consumes.

    Structurally satisfied by ``connection_loops.ConnectionLoops``. Declared
    here so this module does not import the loop machinery: the overlay is a
    serialization format, and a format module that pulls in the graph builder
    cannot be used by a headless reader that only wants to draw a file.

    The members are read-only properties on purpose: a protocol *attribute* is
    invariant, and ``ConnectionLoops.points`` is the narrower
    ``tuple[tuple[float, float, float], ...]``, which would then be rejected.
    """

    @property
    def node_ids(self) -> Sequence[str]: ...

    @property
    def edge_ids(self) -> Sequence[str]: ...

    @property
    def enclosed_id(self) -> str | None: ...

    @property
    def points(self) -> Sequence[Sequence[float]]: ...


@dataclass(frozen=True)
class OverlayRing:
    """One basin boundary: the closed ring around one extremum.

    Attributes:
        enclosed_id: The CP the ring bounds, e.g. ``"E-MAX_MC31"``.
        enclosed_polarity: ``"maximum"`` or ``"minimum"``, so a reader can
            group the rings without a CP lookup.
        node_ids: The ring's nodes in traversal order, endpoints NOT repeated.
        edge_ids: The connections in traversal order; ``edge_ids[i]`` runs from
            ``node_ids[i]`` to ``node_ids[(i + 1) % n]``.
        unit_points: The closed polyline as unit radials in the centred frame.
            The first point is NOT repeated at the end -- the ring closes from
            the last point back to the first, the same convention as
            ``node_ids``.
        refinement_level: Which level produced ``unit_points``. Per ring, not
            per overlay: a ring whose smoothed curve is missing falls back to
            the refined path, and the file says so.
        n_geodesic_fallbacks: Connections in the ring the field refused to
            trace, drawn as great circles. The honest cost of the boundary.
    """

    enclosed_id: str
    enclosed_polarity: str
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    unit_points: tuple[Point, ...]
    refinement_level: int = LEVEL_GEODESIC
    n_geodesic_fallbacks: int = 0

    def __post_init__(self) -> None:
        """Reject an impossible polarity or a ring that cannot close.

        Raises:
            ValueError: ``enclosed_polarity`` is unknown, or the edge and node
                counts cannot form a closed circuit.
        """
        if self.enclosed_polarity not in ("maximum", "minimum"):
            raise ValueError(
                f"Invalid enclosed_polarity {self.enclosed_polarity!r}; "
                "must be 'maximum' or 'minimum'."
            )
        if len(self.edge_ids) != len(self.node_ids):
            raise ValueError(
                f"Ring {self.enclosed_id}: {len(self.edge_ids)} edges cannot "
                f"connect {len(self.node_ids)} nodes in a closed circuit."
            )

    @property
    def n_edges(self) -> int:
        """Number of connections in the ring."""
        return len(self.edge_ids)


@dataclass(frozen=True)
class OverlayCP:
    """One critical point carried by an overlay.

    Attributes:
        cp_id: Stable id, e.g. ``"E-SAD_MS25"``. Named ``cp_id`` (not ``id``)
            so the dataclass never shadows ``object.id``.
        polarity: ``"maximum"``, ``"minimum"`` or ``"saddle"``.
        unit_position: The CP's direction as a unit radial, centred frame.
        value: Representative field value at the source. Carried for reading,
            never for drawing: it belongs to the SOURCE field, and an overlay
            is drawn on a different one.
        net_index: Topological Euler index (+1 for a simple extremum, -2 for a
            monkey saddle, -3 for the merged index -3 saddle).
        member_count: Constituent critical points (>= 1 for an effective CP).
        is_effective: True when collapsed from a multi-CP set.
        vertex_id: Mesh vertex index; -1 for an effective CP.
        origin_id: Source cluster or catastrophe id for an effective CP.
    """

    cp_id: str
    polarity: str
    unit_position: Point
    value: float = 0.0
    net_index: int = 1
    member_count: int = 1
    is_effective: bool = True
    vertex_id: int = -1
    origin_id: str | None = None

    def __post_init__(self) -> None:
        """Reject an unknown polarity.

        Raises:
            ValueError: ``polarity`` is not one of the three kinds.
        """
        if self.polarity not in ("maximum", "minimum", "saddle"):
            raise ValueError(
                f"Invalid CP polarity {self.polarity!r} for {self.cp_id}; "
                "must be 'maximum', 'minimum' or 'saddle'."
            )


@dataclass(frozen=True)
class BoundaryOverlay:
    """A basin structure that can be drawn on another field.

    Attributes:
        name: Operator-chosen label, e.g. ``"rho_max_basins"``.
        rings: The basin boundaries.
        cps: The critical points, ring owners included.
        source_center: Nucleus the geometry was measured around, world frame.
            Provenance only -- rendering uses the TARGET sphere's centre.
        source_radius: Radius of the source sphere, Angstrom. Provenance only.
        source_plt_path: The ``.plt`` the overlay came from.
        source_atom_number: Atom (1-based) the overlay came from.
        source_atom_symbol: Element symbol, for the provenance line.
        source_field: The condensed field the basins were computed on. The
            single most useful fact in the file when the overlay is drawn on
            top of a DIFFERENT field.
        timestamp_utc: ISO-8601 instant the overlay was built.
        params_schema_version: The viewer schema the source session ran, so a
            reader can tell which pipeline produced the geometry.
        stats: Counts that make the overlay self-describing: ring and CP
            totals per polarity, the refinement-level histogram, and the CPs
            whose ring is missing.
    """

    name: str
    rings: tuple[OverlayRing, ...] = ()
    cps: tuple[OverlayCP, ...] = ()
    source_center: Point = (0.0, 0.0, 0.0)
    source_radius: float = 1.0
    source_plt_path: str = ""
    source_atom_number: int = 0
    source_atom_symbol: str = ""
    source_field: str = ""
    timestamp_utc: str = ""
    params_schema_version: int = 0
    stats: Mapping[str, Any] = field(default_factory=dict)

    def rings_of(self, polarity: str) -> tuple[OverlayRing, ...]:
        """The rings enclosing one polarity.

        Args:
            polarity: ``"maximum"`` or ``"minimum"``.

        Returns:
            The matching rings, in the order they were built.
        """
        return tuple(r for r in self.rings if r.enclosed_polarity == polarity)

    def cps_of(self, polarity: str) -> tuple[OverlayCP, ...]:
        """The critical points of one polarity.

        Args:
            polarity: ``"maximum"``, ``"minimum"`` or ``"saddle"``.

        Returns:
            The matching CPs, in the order they were built.
        """
        return tuple(c for c in self.cps if c.polarity == polarity)


# --------------------------------------------------------------------------
# The frame contract
# --------------------------------------------------------------------------


def unit_radials(
    points: Sequence[Sequence[float]],
    center: Sequence[float],
) -> tuple[Point, ...]:
    """Convert world points into unit radials about ``center``.

    The forward half of the contract. Every coordinate an overlay stores passes
    through here, so the centring and the normalising happen in one place and
    the file cannot record a point that is off the unit sphere.

    Args:
        points: World-frame points, each a 3-sequence.
        center: The nucleus in world coordinates.

    Returns:
        Unit radials as float tuples, in the input order.

    Raises:
        ValueError: A point coincides with ``center``, so it has no direction.
            Silently emitting a zero vector here would put a glyph at the
            nucleus and a ring vertex through the middle of the sphere.
    """
    c = np.asarray(center, dtype=np.float64)
    out: list[Point] = []
    for p in points:
        v = np.asarray(p, dtype=np.float64) - c
        n = float(np.linalg.norm(v))
        if n <= 0.0:
            raise ValueError(f"Point {tuple(p)} coincides with the centre; no radial")
        u = v / n
        out.append((float(u[0]), float(u[1]), float(u[2])))
    return tuple(out)


def place_points(
    unit_points: Sequence[Sequence[float]],
    center: Sequence[float],
    radius: float,
) -> tuple[Point, ...]:
    """Place unit radials on the sphere ``(center, radius)``.

    The inverse of :func:`unit_radials`, and the ONLY way an overlay's geometry
    becomes drawable. Note what is NOT a parameter: the source centre and
    radius. The target sphere's own centre and radius are what position the
    points, which is the whole reason an overlay survives a new mesh.

    Args:
        unit_points: Unit radials, centred frame.
        center: Target nucleus in world coordinates.
        radius: Target sphere radius, Angstrom.

    Returns:
        World-frame points, in the input order.

    Raises:
        ValueError: ``radius`` is not positive, or a stored radial is not unit
            (see :data:`UNIT_NORM_TOL`). The radial check lives here as well as
            in the reader because a hand-built overlay -- a test fixture, a
            future tool -- deserves the same guard as a file.
    """
    if radius <= 0.0:
        raise ValueError(f"Target radius must be positive, got {radius}")
    c = np.asarray(center, dtype=np.float64)
    out: list[Point] = []
    for u in unit_points:
        v = np.asarray(u, dtype=np.float64)
        n = float(np.linalg.norm(v))
        if abs(n - 1.0) > UNIT_NORM_TOL:
            raise ValueError(
                f"Stored point {tuple(u)} has norm {n:.9f}, not 1: an overlay "
                "carries UNIT radials, not world coordinates"
            )
        w = v * radius + c
        out.append((float(w[0]), float(w[1]), float(w[2])))
    return tuple(out)


def place_overlay(
    overlay: BoundaryOverlay,
    center: Sequence[float],
    radius: float,
) -> dict[str, tuple[tuple[Point, ...], ...]]:
    """Place every ring and CP of an overlay on the target sphere.

    Contract: the target sphere is **oriented the same way** as the source. The
    file stores directions with no frame attached, so a rotated crystal needs a
    rotation the overlay does not carry. Stretching a cell along its axes
    preserves the orientation and is the case this was built for; if the
    orientation ever differs, the overlay draws a rotated picture of the wrong
    sphere and nothing here will complain.

    Args:
        overlay: The overlay to place.
        center: Target nucleus in world coordinates.
        radius: Target sphere radius, Angstrom.

    Returns:
        ``{"rings": (ring polyline, ...), "cps": (cp position, ...)}``, both in
        the overlay's own order, so a caller can zip them against
        :attr:`BoundaryOverlay.rings` / :attr:`BoundaryOverlay.cps` and keep the
        per-ring metadata (level, enclosed id) beside the geometry. Each CP
        entry is a one-point tuple for the same zip-ability.
    """
    return {
        "rings": tuple(
            place_points(ring.unit_points, center, radius) for ring in overlay.rings
        ),
        "cps": tuple(
            (place_points((cp.unit_position,), center, radius)[0],)
            for cp in overlay.cps
        ),
    }


# --------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------


def _same_point(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> bool:
    """True when two points agree to ``tol``.

    Args:
        a: First point.
        b: Second point.
        tol: Absolute tolerance per coordinate.

    Returns:
        ``True`` when every coordinate agrees.
    """
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b, strict=True))


def _as_point(p: Sequence[float]) -> Point | None:
    """Narrow a 3-sequence to a float tuple, rejecting anything else.

    Args:
        p: A stored point.

    Returns:
        The point as a float tuple, or ``None`` when it is not 3D.
    """
    if len(p) != 3:
        return None
    return (float(p[0]), float(p[1]), float(p[2]))


def _chebyshev(a: Point, b: Point) -> float:
    """Coordinate-wise distance between two points.

    Chebyshev, not Euclidean: the test is "do these two stored points describe
    the same joint", and a per-coordinate bound is what :func:`_same_point`
    accepts, so the chaining metric and the joint-dedup test cannot disagree.

    Args:
        a: First point.
        b: Second point.

    Returns:
        The largest absolute coordinate difference.
    """
    return max(abs(float(x) - float(y)) for x, y in zip(a, b, strict=True))


def _concatenate(
    paths: Sequence[Sequence[Sequence[float]]],
) -> tuple[Point, ...]:
    """Join per-connection polylines into one closed ring.

    The connections are CHAINED by geometry, not concatenated in list order, and
    each is oriented to continue from the ring's current end. Both are required:
    every stored connection is saddle-first (the convention
    ``RefinedConnection.points`` and ``ConnectionEdge.arc_points`` both keep) and
    a ring alternates minimum, saddle, minimum, saddle, so the edges arrive
    grouped by saddle and running backward along the circuit every other step.
    Concatenating them as stored teleports the ring back to the saddle at each
    of those joins, and the exported ``unit_points`` contain jumps of a whole
    edge length -- a ring that is not a closed curve, which a viewer draws as
    overlapping loops and which no downstream consumer can seed from.

    Chaining by nearest free end recovers the circuit and the direction without
    assuming a convention, so a caller that already passes traversal-ordered,
    correctly-oriented paths is unaffected: its joins are already at distance
    zero, and the greedy walk reproduces the given order.

    Each shared joint is then dropped -- drawing both copies puts a duplicate
    vertex at every corner of the ring -- and the first path's start is kept as
    the ring's start.

    Args:
        paths: One polyline per connection of one ring. Order and per-path
            direction are free.

    Returns:
        The ring's points, endpoints NOT repeated.
    """
    segments = [[q for p in path if (q := _as_point(p))] for path in paths]
    segments = [s for s in segments if s]
    if not segments:
        return ()
    out = list(segments[0])
    remaining = segments[1:]
    while remaining:
        end = out[-1]
        best_index = 0
        best_reverse = False
        best_gap: float | None = None
        for i, seg in enumerate(remaining):
            d_start = _chebyshev(end, seg[0])
            d_end = _chebyshev(end, seg[-1])
            reverse = d_end < d_start
            gap = d_end if reverse else d_start
            if best_gap is None or gap < best_gap:
                best_index, best_reverse, best_gap = i, reverse, gap
        seg = remaining.pop(best_index)
        pts: list[Point] = list(reversed(seg)) if best_reverse else seg
        out.extend(pts[1:] if _same_point(out[-1], pts[0]) else pts)
    # A closed ring whose last point equals its first would draw a zero-length
    # closing segment; the convention is that the caller closes it.
    if len(out) > 1 and _same_point(out[-1], out[0]):
        out.pop()
    return tuple(out)


def build_boundary_overlay(
    *,
    name: str,
    rings: Sequence[RingLike],
    paths_by_level: Mapping[int, Mapping[str, Sequence[Sequence[float]]]],
    cps: Sequence[OverlayCP],
    center: Sequence[float],
    radius: float,
    source_plt_path: str = "",
    source_atom_number: int = 0,
    source_atom_symbol: str = "",
    source_field: str = "",
    params_schema_version: int = 0,
    fallback_labels: Collection[str] = (),
    cp_ids_without_ring: Collection[str] = (),
    timestamp: datetime | None = None,
) -> BoundaryOverlay:
    """Assemble an overlay from the rings and the paths that draw them.

    Level selection is PER RING and prefers the highest available: a ring is
    recorded at level 2 when every one of its connections has a smoothed
    curve, at level 1 when every one has a refined path, and at level 0 from
    the ring's own great-arc polyline otherwise. That is the rule the viewer
    applies on screen -- level 2 REPLACES level 1, because two lines through
    one boundary would be two boundaries -- and applying it per ring means a
    file never contains a ring that is half smoothed and half not.

    Args:
        name: Operator-chosen label.
        rings: The Step 3 rings (see :class:`RingLike`).
        paths_by_level: ``level -> {edge label: world-frame polyline}``. Levels
            absent from the mapping are unavailable, which is how "level 2 was
            never run" reaches the builder.
        cps: The critical points, built by :func:`cp_from_row` or by hand.
        center: The nucleus the ring points are measured around, world frame.
        radius: The source sphere radius, recorded as provenance.
        source_plt_path: Provenance: the ``.plt``.
        source_atom_number: Provenance: the atom.
        source_atom_symbol: Provenance: the element.
        source_field: Provenance: the condensed field the basins came from.
        params_schema_version: Provenance: the viewer schema.
        fallback_labels: Edge labels drawn as great-circle fallbacks, counted
            per ring so a boundary's weakest links are recorded.
        cp_ids_without_ring: Extrema of the exported polarity that own no ring.
            Recorded in ``stats`` -- an overlay with holes must say so.
        timestamp: Instant to stamp the file with. Defaults to now, UTC.

    Returns:
        The assembled overlay, with ``stats`` computed.

    Raises:
        ValueError: ``center`` is not 3D, ``radius`` is not positive, an unknown
            refinement level was supplied, a ring names no enclosed CP, a ring
            has no connections, a ring has no geometry at any level, or a ring
            point coincides with ``center``.
    """
    c = np.asarray(center, dtype=np.float64)
    if c.shape != (3,):
        raise ValueError(f"center must be 3D, got shape {c.shape}")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")
    for level in paths_by_level:
        if level not in REFINEMENT_LEVELS:
            raise ValueError(
                f"Unknown refinement level {level}; expected one of {REFINEMENT_LEVELS}"
            )

    built: list[OverlayRing] = []
    levels_used: dict[str, int] = {}
    for ring in rings:
        if ring.enclosed_id is None:
            raise ValueError(
                "Every exported ring must name the CP it encloses; a ring "
                "without an enclosed_id cannot be grouped by polarity"
            )
        if not ring.edge_ids:
            raise ValueError(f"Ring {ring.enclosed_id} has no connections")
        level, points = _ring_geometry(ring, paths_by_level)
        built.append(
            OverlayRing(
                enclosed_id=str(ring.enclosed_id),
                enclosed_polarity=_enclosed_polarity(ring),
                node_ids=tuple(str(n) for n in ring.node_ids),
                edge_ids=tuple(str(e) for e in ring.edge_ids),
                unit_points=unit_radials(points, center),
                refinement_level=level,
                n_geodesic_fallbacks=sum(
                    1 for e in ring.edge_ids if e in fallback_labels
                ),
            )
        )
        levels_used[str(ring.enclosed_id)] = level

    stats = _compute_stats(
        built,
        cps,
        cp_ids_without_ring=tuple(cp_ids_without_ring),
        levels_used=levels_used,
    )
    when = datetime.now(timezone.utc) if timestamp is None else timestamp
    return BoundaryOverlay(
        name=name,
        rings=tuple(built),
        cps=tuple(cps),
        source_center=(float(c[0]), float(c[1]), float(c[2])),
        source_radius=float(radius),
        source_plt_path=source_plt_path,
        source_atom_number=int(source_atom_number),
        source_atom_symbol=source_atom_symbol,
        source_field=source_field,
        timestamp_utc=when.isoformat(),
        params_schema_version=int(params_schema_version),
        stats=stats,
    )


def _ring_geometry(
    ring: RingLike,
    paths_by_level: Mapping[int, Mapping[str, Sequence[Sequence[float]]]],
) -> tuple[int, tuple[Point, ...]]:
    """Pick the highest level that covers a whole ring, and its polyline.

    Args:
        ring: The ring to draw.
        paths_by_level: ``level -> {edge label: polyline}``.

    Returns:
        ``(level, points)``. Level 0 returns the ring's own polyline, which is
        why it always succeeds.

    Raises:
        ValueError: No level above 0 covers the ring AND the ring carries no
            polyline of its own -- there is nothing to export.
    """
    for level in sorted(paths_by_level, reverse=True):
        table = paths_by_level[level]
        if all(e in table for e in ring.edge_ids):
            return level, _concatenate([table[e] for e in ring.edge_ids])
    pts = [q for p in ring.points if (q := _as_point(p))]
    if not pts:
        raise ValueError(
            f"Ring {ring.enclosed_id}: no refined path and no ring polyline -- "
            "there is nothing to export"
        )
    if len(pts) > 1 and _same_point(pts[-1], pts[0]):
        pts.pop()
    return LEVEL_GEODESIC, tuple(pts)


def _node_polarity(node_id: str) -> str:
    """The polarity a node id names, by its ``MAX`` / ``MIN`` token.

    Args:
        node_id: A CP id such as ``"E-MAX_MC31"``, ``"MIN_8320"`` or
            ``"E-SAD_MS25"``.

    Returns:
        ``"maximum"``, ``"minimum"``, or ``"saddle"`` for anything else,
        including a saddle.
    """
    upper = node_id.upper()
    if "MAX" in upper:
        return "maximum"
    if "MIN" in upper:
        return "minimum"
    return "saddle"


def _enclosed_polarity(ring: RingLike) -> str:
    """The polarity a ring encloses, from its node ids.

    A ring's nodes are all the OPPOSITE polarity from the CP it encloses -- a
    maximum's ring is a circuit of minima and saddles -- so the majority node
    polarity names the enclosed one. This is the same inference the viewer's
    ``_enclosed_cp_ids`` makes, applied to one ring, and it keeps the file
    self-describing without the caller threading a polarity through.

    Args:
        ring: The ring to classify.

    Returns:
        ``"maximum"`` when at least as many nodes are minima as maxima, else
        ``"minimum"``. A tie goes to ``"maximum"`` because a ring of only
        saddles (the degenerate 2-node lens) is a maximum's boundary in every
        dataset seen so far.
    """
    n_min = sum(1 for n in ring.node_ids if _node_polarity(n) == "minimum")
    n_max = sum(1 for n in ring.node_ids if _node_polarity(n) == "maximum")
    return "maximum" if n_min >= n_max else "minimum"


def compute_overlay_stats(
    rings: Sequence[OverlayRing],
    cps: Sequence[OverlayCP],
    *,
    cp_ids_without_ring: Collection[str] = (),
    levels_used: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """The self-describing counts an overlay carries.

    Public because a caller that JOINS overlays -- the ``--polarity both`` path
    of the export CLI, which merges two per-polarity overlays -- must recompute
    the counts from the joined rings. Publishing the histogram rule here is
    what keeps a merged file's stats from disagreeing with a single-polarity
    file's.

    Args:
        rings: The rings to count.
        cps: The CPs to count.
        cp_ids_without_ring: Extrema of the exported polarity with no ring.
        levels_used: ``enclosed_id -> level`` for the rings that were built.
            Defaults to each ring's own ``refinement_level``.

    Returns:
        A JSON-safe dict: totals per polarity, the level histogram, the total
        connection count, the fallback count, and the holes.
    """
    levels = (
        {r.enclosed_id: r.refinement_level for r in rings}
        if levels_used is None
        else levels_used
    )
    return _compute_stats(
        rings,
        cps,
        cp_ids_without_ring=tuple(cp_ids_without_ring),
        levels_used=levels,
    )


def _compute_stats(
    rings: Sequence[OverlayRing],
    cps: Sequence[OverlayCP],
    *,
    cp_ids_without_ring: Collection[str],
    levels_used: Mapping[str, int],
) -> dict[str, Any]:
    """Count an overlay's content. See :func:`compute_overlay_stats`.

    Args:
        rings: The built rings.
        cps: The carried CPs.
        cp_ids_without_ring: Extrema of the exported polarity with no ring.
        levels_used: ``enclosed_id -> level`` for the rings that were built.

    Returns:
        A JSON-safe dict: totals per polarity, the level histogram, the total
        connection count, the fallback count, and the holes.
    """
    histogram = {f"level_{lvl}": 0 for lvl in REFINEMENT_LEVELS}
    for lvl in levels_used.values():
        histogram[f"level_{lvl}"] = histogram.get(f"level_{lvl}", 0) + 1
    return {
        "n_rings": len(rings),
        "n_max_rings": sum(1 for r in rings if r.enclosed_polarity == "maximum"),
        "n_min_rings": sum(1 for r in rings if r.enclosed_polarity == "minimum"),
        "n_connections": sum(r.n_edges for r in rings),
        "n_geodesic_fallbacks": sum(r.n_geodesic_fallbacks for r in rings),
        "n_cps": len(cps),
        "n_max_cps": sum(1 for c in cps if c.polarity == "maximum"),
        "n_min_cps": sum(1 for c in cps if c.polarity == "minimum"),
        "n_saddle_cps": sum(1 for c in cps if c.polarity == "saddle"),
        "levels": histogram,
        "n_cps_without_ring": len(cp_ids_without_ring),
        "cp_ids_without_ring": sorted(cp_ids_without_ring),
    }


def saddle_cp(
    row: Mapping[str, Any],
) -> OverlayCP:
    """Build an :class:`OverlayCP` for a saddle from a launch-seed row.

    Saddle positions arrive in the **centred** frame (``saddle_position`` is
    already nucleus-relative), so the radial is taken about the origin -- the
    opposite of :func:`cp_from_row`, which centres a world-frame position. The
    asymmetry is the frame contract, not a choice: the basin centres are stored
    world because the picker measures them, and the seeds are stored centred
    because every algorithm that reads them works centred.

    The index is ``1 - k``: a fold-2 saddle is -1, a monkey saddle (k = 3) is
    -2, and the merged index -3 saddle carries ``fold_order = 4``. That is the
    convention the Euler sum needs -- minima and maxima contribute +1 each and
    the index of a fold-k saddle is 1-k, which is what makes chi = 2 close.

    Args:
        row: A launch-seed dict with ``saddle_id``, ``saddle_position``,
            ``saddle_value``, ``vertex_id`` and ``fold_order``.

    Returns:
        The CP, positioned as a unit radial about the origin.

    Raises:
        KeyError: ``saddle_id`` or ``saddle_position`` is absent.
        ValueError: The position coincides with the origin.
    """
    unit = unit_radials([row["saddle_position"]], (0.0, 0.0, 0.0))[0]
    fold_order = int(row.get("fold_order", 2))
    return OverlayCP(
        cp_id=str(row["saddle_id"]),
        polarity="saddle",
        unit_position=unit,
        value=float(row.get("saddle_value", 0.0) or 0.0),
        net_index=1 - fold_order,
        member_count=1,
        is_effective=bool(row.get("is_effective", False)),
        vertex_id=int(row.get("vertex_id", -1)),
        origin_id=(None if row.get("origin_id") is None else str(row["origin_id"])),
    )


def cp_from_row(
    row: Mapping[str, Any],
    center: Sequence[float],
) -> OverlayCP:
    """Build an :class:`OverlayCP` from a viewer basin-centre row.

    ``state.basin_centers_list`` rows carry a WORLD-frame position; the overlay
    stores a unit radial, and this is the one place that conversion happens for
    a CP.

    Args:
        row: A basin-centre dict with ``id``, ``polarity``, ``position`` and the
            optional metadata the dataclass carries.
        center: The nucleus in world coordinates.

    Returns:
        The CP, positioned as a unit radial.

    Raises:
        KeyError: ``id``, ``polarity`` or ``position`` is absent.
        ValueError: The position coincides with ``center``, or the polarity is
            not one of the three kinds.
    """
    pos = row["position"]
    unit = unit_radials([pos], center)[0]
    return OverlayCP(
        cp_id=str(row["id"]),
        polarity=str(row["polarity"]),
        unit_position=unit,
        value=float(row.get("value", 0.0) or 0.0),
        net_index=int(row.get("net_index", 1)),
        member_count=int(row.get("member_count", 1)),
        is_effective=bool(row.get("is_effective", True)),
        vertex_id=int(row.get("vertex_id", -1)),
        origin_id=(None if row.get("origin_id") is None else str(row["origin_id"])),
    )


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------


def overlay_to_dict(overlay: BoundaryOverlay) -> dict[str, Any]:
    """Convert an overlay to its JSON-safe document.

    The writer sorts keys and indents, so two files built from the same
    structure diff clean.

    Args:
        overlay: The overlay to serialize.

    Returns:
        A dict ready for ``json.dump``.
    """
    return {
        "overlay_schema_version": OVERLAY_SCHEMA_VERSION,
        "tool": "gba_topology2.basin_overlay",
        "name": overlay.name,
        "timestamp_utc": overlay.timestamp_utc,
        "source": {
            "plt_path": overlay.source_plt_path,
            "atom_number": overlay.source_atom_number,
            "atom_symbol": overlay.source_atom_symbol,
            "field": overlay.source_field,
            "center": list(overlay.source_center),
            "radius": overlay.source_radius,
            "params_schema_version": overlay.params_schema_version,
        },
        "stats": dict(overlay.stats),
        "rings": [
            {
                "enclosed_id": r.enclosed_id,
                "enclosed_polarity": r.enclosed_polarity,
                "refinement_level": r.refinement_level,
                "n_geodesic_fallbacks": r.n_geodesic_fallbacks,
                "node_ids": list(r.node_ids),
                "edge_ids": list(r.edge_ids),
                "unit_points": [list(p) for p in r.unit_points],
            }
            for r in overlay.rings
        ],
        "cps": [
            {
                "id": c.cp_id,
                "polarity": c.polarity,
                "unit_position": list(c.unit_position),
                "value": c.value,
                "net_index": c.net_index,
                "member_count": c.member_count,
                "is_effective": c.is_effective,
                "vertex_id": c.vertex_id,
                "origin_id": c.origin_id,
            }
            for c in overlay.cps
        ],
    }


def _unit_point(raw: Any, what: str) -> Point:
    """Validate one stored point and return it as a unit radial.

    Args:
        raw: The stored coordinate list.
        what: Description for the error message.

    Returns:
        The point as a float tuple.

    Raises:
        ValueError: Not 3D, not finite, or not unit to :data:`UNIT_NORM_TOL`.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{what}: expected a 3-coordinate point, got {raw!r}")
    v = np.asarray(raw, dtype=np.float64)
    if not bool(np.all(np.isfinite(v))):
        raise ValueError(f"{what}: non-finite coordinate {tuple(raw)!r}")
    n = float(np.linalg.norm(v))
    if abs(n - 1.0) > UNIT_NORM_TOL:
        raise ValueError(
            f"{what}: stored point {tuple(raw)!r} has norm {n:.9f}, not 1. An "
            "overlay carries UNIT radials in the centred atom frame; a file of "
            "world coordinates is not an overlay."
        )
    return (float(v[0]), float(v[1]), float(v[2]))


def _ring_from_dict(row: Mapping[str, Any]) -> OverlayRing:
    """Rebuild and validate one ring row.

    Args:
        row: The ``rings`` entry.

    Returns:
        The ring.

    Raises:
        KeyError: ``enclosed_id`` is absent.
        ValueError: The edge and node counts disagree, the ring carries no
            points, or a point is not a unit radial.
    """
    if "enclosed_id" not in row:
        raise KeyError("Overlay ring is missing 'enclosed_id'")
    enclosed = str(row["enclosed_id"])
    node_ids = tuple(str(n) for n in row.get("node_ids", ()))
    edge_ids = tuple(str(e) for e in row.get("edge_ids", ()))
    if len(node_ids) != len(edge_ids):
        raise ValueError(
            f"Ring {enclosed}: {len(edge_ids)} edges cannot connect "
            f"{len(node_ids)} nodes in a closed circuit"
        )
    raw_points = row.get("unit_points")
    if not isinstance(raw_points, list) or not raw_points:
        raise ValueError(f"Ring {enclosed} carries no points")
    pts = tuple(
        _unit_point(p, f"Ring {enclosed} point {i}") for i, p in enumerate(raw_points)
    )
    return OverlayRing(
        enclosed_id=enclosed,
        enclosed_polarity=str(row.get("enclosed_polarity", "maximum")),
        node_ids=node_ids,
        edge_ids=edge_ids,
        unit_points=pts,
        refinement_level=int(row.get("refinement_level", LEVEL_GEODESIC)),
        n_geodesic_fallbacks=int(row.get("n_geodesic_fallbacks", 0)),
    )


def _cp_from_dict(row: Mapping[str, Any]) -> OverlayCP:
    """Rebuild and validate one CP row.

    Args:
        row: The ``cps`` entry.

    Returns:
        The CP.

    Raises:
        KeyError: ``id`` is absent.
        ValueError: The polarity is unknown or the position is not a unit radial.
    """
    if "id" not in row:
        raise KeyError("Overlay CP is missing 'id'")
    return OverlayCP(
        cp_id=str(row["id"]),
        polarity=str(row.get("polarity", "maximum")),
        unit_position=_unit_point(
            row.get("unit_position"), f"Overlay CP {row['id']} position"
        ),
        value=float(row.get("value", 0.0) or 0.0),
        net_index=int(row.get("net_index", 1)),
        member_count=int(row.get("member_count", 1)),
        is_effective=bool(row.get("is_effective", True)),
        vertex_id=int(row.get("vertex_id", -1)),
        origin_id=(None if row.get("origin_id") is None else str(row["origin_id"])),
    )


def _section(payload: Mapping[str, Any], name: str) -> list[Any]:
    """Read a required top-level list section.

    Args:
        payload: The overlay document.
        name: Section key, ``"rings"`` or ``"cps"``.

    Returns:
        The section's rows.

    Raises:
        KeyError: The section is absent.
        TypeError: The section is not a list.
    """
    if name not in payload:
        raise KeyError(f"Overlay document is missing the '{name}' section")
    value = payload[name]
    if not isinstance(value, list):
        raise TypeError(f"Overlay section '{name}' must be a list")
    return list(value)


def overlay_from_dict(payload: Mapping[str, Any]) -> BoundaryOverlay:
    """Rebuild an overlay from its document, validating as it goes.

    The validation is not decoration. A file of WORLD coordinates read as unit
    radials produces a ring shrivelled onto the unit sphere: a plausible
    picture of the wrong geometry, which is the worst kind of failure this
    feature can have. The unit-norm check catches it, and so does the ring
    shape check for a truncated write.

    Args:
        payload: A dict loaded from an overlay file.

    Returns:
        The reconstructed overlay.

    Raises:
        ValueError: The schema version is unsupported; a stored point is not a
            unit radial; a ring's edge and node counts disagree; a polarity is
            unknown; a ring has no points; the source centre is not 3D.
        KeyError: A required key is absent.
        TypeError: A value has the wrong type.
    """
    version = payload.get("overlay_schema_version")
    if version != OVERLAY_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported overlay_schema_version {version!r}; this build reads "
            f"version {OVERLAY_SCHEMA_VERSION}"
        )
    source = payload.get("source") or {}
    if not isinstance(source, dict):
        raise TypeError("Overlay section 'source' must be a dict")

    rings = tuple(_ring_from_dict(r) for r in _section(payload, "rings"))
    cps = tuple(_cp_from_dict(c) for c in _section(payload, "cps"))

    center = source.get("center", [0.0, 0.0, 0.0])
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        raise ValueError(f"Overlay source center must be 3D, got {center!r}")
    stats = payload.get("stats") or {}
    if not isinstance(stats, dict):
        raise TypeError("Overlay section 'stats' must be a dict")

    return BoundaryOverlay(
        name=str(payload.get("name", "")),
        rings=rings,
        cps=cps,
        source_center=(float(center[0]), float(center[1]), float(center[2])),
        source_radius=float(source.get("radius", 1.0)),
        source_plt_path=str(source.get("plt_path", "")),
        source_atom_number=int(source.get("atom_number", 0)),
        source_atom_symbol=str(source.get("atom_symbol", "")),
        source_field=str(source.get("field", "")),
        timestamp_utc=str(payload.get("timestamp_utc", "")),
        params_schema_version=int(source.get("params_schema_version", 0)),
        stats=dict(stats),
    )


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def slugify_overlay_name(name: str) -> str:
    """Make an operator-typed overlay name safe to use in a filename.

    Args:
        name: The name as typed, e.g. ``"rho max basins!"``.

    Returns:
        Lowercase, runs of non-alphanumerics collapsed to a single underscore,
        stripped of leading and trailing underscores.

    Raises:
        ValueError: Nothing alphanumeric survives, so no filename can be built.
            Writing ``..._atom1_.overlay.json`` would silently create an
            overlay the operator cannot name.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Overlay name {name!r} has no filename-safe characters")
    return slug


def default_overlay_path(plt_path: str | os.PathLike[str], name: str) -> str:
    """The path an overlay named ``name`` lives at, beside the ``.plt``.

    ``<plt_dir>/<plt_stem>_<slug(name)>.overlay.json``. Beside the dataset, per
    the project-wide rule for anything derived from a ``.plt``: ``../Data/PLT``
    stays the single place to look for everything about a dataset. An overlay
    is meant to be shared across the fields of one set, and those fields are
    all in that one file, so beside the ``.plt`` is also the natural library.

    Args:
        plt_path: The ``.plt`` the overlay describes.
        name: Operator-chosen overlay name.

    Returns:
        The path as a string. The directory is not created.

    Raises:
        ValueError: :func:`slugify_overlay_name` rejects the name.
    """
    abs_plt = os.path.abspath(str(plt_path))
    directory = os.path.dirname(abs_plt)
    stem = os.path.splitext(os.path.basename(abs_plt))[0]
    return os.path.join(
        directory, f"{stem}_{slugify_overlay_name(name)}{OVERLAY_SUFFIX}"
    )


def _mtime(path: str) -> float:
    """Modification time, 0.0 when the file vanished mid-scan.

    Args:
        path: The file to stat.

    Returns:
        Seconds since the epoch, or 0.0.
    """
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def list_overlays(plt_path: str | os.PathLike[str]) -> list[str]:
    """Every overlay beside a ``.plt``, by name then by modification time.

    The library the import-by-name dropdown reads.

    Args:
        plt_path: The ``.plt`` whose directory to scan.

    Returns:
        Absolute paths, sorted by filename and then by mtime so the most recent
        of two same-named files is last. Empty when the directory does not
        exist -- an overlay library is optional, and a viewer with none must
        open normally.
    """
    abs_plt = os.path.abspath(str(plt_path))
    directory = os.path.dirname(abs_plt)
    stem = os.path.splitext(os.path.basename(abs_plt))[0]
    prefix = f"{stem}_"
    try:
        entries = os.listdir(directory)
    except OSError:
        return []
    found = [
        os.path.join(directory, e)
        for e in entries
        if e.startswith(prefix) and e.endswith(OVERLAY_SUFFIX)
    ]
    return sorted(found, key=lambda p: (os.path.basename(p), _mtime(p)))


def list_directory_overlays(plt_path: str | os.PathLike[str]) -> list[str]:
    """Every overlay in the directory of a ``.plt``, this dataset's first.

    The cross-system library. :func:`list_overlays` returns the overlays NAMED
    AFTER this ``.plt`` (``<stem>_*.overlay.json``), which is the derived-file
    rule; that is the right scope for "the basins I made on this dataset" and
    the wrong scope for the comparison the feature exists for -- drawing the
    UNDISTORTED crystal's basins on the stretched one, where the file is named
    after the dataset it came from and so does not match the open stem.

    Ordering puts this dataset's overlays first, then every other overlay in the
    directory by name, so the dropdown reads "yours, then the neighbourhood".

    Args:
        plt_path: The ``.plt`` whose directory to scan.

    Returns:
        Absolute paths. Empty when the directory does not exist.
    """
    abs_plt = os.path.abspath(str(plt_path))
    directory = os.path.dirname(abs_plt)
    stem = os.path.splitext(os.path.basename(abs_plt))[0]
    prefix = f"{stem}_"
    try:
        entries = os.listdir(directory)
    except OSError:
        return []
    found = [os.path.join(directory, e) for e in entries if e.endswith(OVERLAY_SUFFIX)]
    return sorted(
        found,
        key=lambda p: (
            0 if os.path.basename(p).startswith(prefix) else 1,
            os.path.basename(p),
            _mtime(p),
        ),
    )


def overlay_label(plt_path: str | os.PathLike[str], overlay_path: str) -> str:
    """The dropdown label for one overlay: its name, or its whole stem+name.

    An overlay's filename is ``<source_stem>_<name>.overlay.json`` -- named after
    the dataset it came FROM. So beside a stretched crystal,
    ``Pd_rho.overlay.json`` holds the UNDISTORTED basins, and a dropdown that
    labels it ``rho`` -- the same word it uses for
    ``Pd_stretched_rho.overlay.json`` -- invites the exact mix-up the comparison
    cannot survive: choosing the wrong one draws the control as the result.

    A foreign overlay is therefore labelled with its FULL stem-plus-name, which
    is unambiguous and needs no guess. Splitting it into ``origin/name`` would
    look nicer, and would be a lie: the name is slugified and may itself contain
    underscores (``rho_max_basins``), so no rule can tell where the stem ends
    without opening the file -- and the file's own ``source.plt_path`` is the
    only authority, which a directory scan must not read.

    Args:
        plt_path: The ``.plt`` currently open.
        overlay_path: The overlay file found beside it.

    Returns:
        ``"rho"`` for this dataset's own ``<stem>_rho.overlay.json``;
        ``"Pd_rho"`` for a sibling dataset's overlay, stem and all; and the
        filename unchanged for a file that is not an overlay at all.
    """
    stem = os.path.splitext(os.path.basename(str(plt_path)))[0]
    name = os.path.basename(str(overlay_path))
    if not name.endswith(OVERLAY_SUFFIX):
        return name
    base = name[: -len(OVERLAY_SUFFIX)]
    prefix = f"{stem}_"
    return base[len(prefix) :] if name.startswith(prefix) else base


def write_overlay(overlay: BoundaryOverlay, path: str | os.PathLike[str]) -> str:
    """Write an overlay as sorted, indented JSON.

    The same shape as a params snapshot: ``indent=2``, ``sort_keys=True``,
    trailing newline, so two files built from the same structure diff clean and
    a human can read the ring table in a pager.

    Args:
        overlay: The overlay to write.
        path: Destination. An existing file is REPLACED -- an overlay is a
            named library entry the operator maintains, not an append-only
            observation, which is why this does not use the timestamped
            collision-suffix scheme of ``unique_params_path``.

    Returns:
        The absolute path written.
    """
    abs_path = os.path.abspath(str(path))
    with open(abs_path, "w", encoding="utf-8") as fh:
        json.dump(overlay_to_dict(overlay), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return abs_path


def read_overlay(path: str | os.PathLike[str]) -> BoundaryOverlay:
    """Read and validate an overlay file.

    Args:
        path: The ``.overlay.json`` to read.

    Returns:
        The overlay.

    Raises:
        OSError: The file cannot be read.
        ValueError: :func:`overlay_from_dict` rejects the document.
        KeyError: A required section is absent.
        TypeError: A value has the wrong type.
    """
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise TypeError(f"Overlay file {path} is not a JSON object")
    return overlay_from_dict(payload)


def overlay_summary(overlay: BoundaryOverlay) -> str:
    """A human-readable provenance and content block for a terminal or a card.

    Args:
        overlay: The overlay to describe.

    Returns:
        Multi-line text: the provenance line, the counts, the level histogram,
        and the holes.
    """
    stats = overlay.stats
    levels = dict(stats.get("levels", {}))
    lines = [
        f"overlay: {overlay.name}",
        (
            f"  from: {os.path.basename(overlay.source_plt_path)}"
            f" atom {overlay.source_atom_number}"
            f" ({overlay.source_atom_symbol})"
            f" field={overlay.source_field!r}"
            f" levels={levels}"
        ),
        (
            f"  rings: {stats.get('n_rings', len(overlay.rings))}"
            f" (max {stats.get('n_max_rings', 0)},"
            f" min {stats.get('n_min_rings', 0)})"
            f"  connections: {stats.get('n_connections', 0)}"
            f"  fallbacks: {stats.get('n_geodesic_fallbacks', 0)}"
        ),
        (
            f"  cps: {stats.get('n_cps', len(overlay.cps))}"
            f" (max {stats.get('n_max_cps', 0)},"
            f" min {stats.get('n_min_cps', 0)},"
            f" saddle {stats.get('n_saddle_cps', 0)})"
        ),
    ]
    n_holes = int(stats.get("n_cps_without_ring", 0))
    if n_holes:
        lines.append(
            f"  HOLES: {n_holes} extremum/ extrema own no ring:"
            f" {', '.join(stats.get('cp_ids_without_ring', []))}"
        )
    return "\n".join(lines)


def ring_table(overlay: BoundaryOverlay, limit: int = 0) -> str:
    """One line per ring, for the CLI's inspection output.

    Args:
        overlay: The overlay to tabulate.
        limit: Maximum rows; 0 means all.

    Returns:
        Header plus one row per ring, tabular text.
    """
    header = (
        f"{'enclosed':<16}{'polarity':<10}{'level':<7}"
        f"{'n_edges':<9}{'n_pts':<7}{'fb':<4}nodes"
    )
    rows = [header, "-" * len(header)]
    rings = overlay.rings if limit <= 0 else overlay.rings[:limit]
    for r in rings:
        rows.append(
            f"{r.enclosed_id:<16}{r.enclosed_polarity:<10}"
            f"{r.refinement_level:<7}{r.n_edges:<9}{len(r.unit_points):<7}"
            f"{r.n_geodesic_fallbacks:<4}{', '.join(r.node_ids)}"
        )
    if limit > 0 and len(overlay.rings) > limit:
        rows.append(f"... {len(overlay.rings) - limit} more")
    return "\n".join(rows)
