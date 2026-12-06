"""Connection-matrix crossing detection on the atom sphere.

Why crossings are a PROOF, not a warning
----------------------------------------
The extrema, the saddles and the separatrices between them form the Morse-Smale
complex of the field. On a sphere that is a cell decomposition of S^2, so its
1-skeleton is PLANAR: a correct connection matrix cannot contain two edges that
cross at a point which is not a shared endpoint. This is a theorem about the
topology of a Morse function, not an empirical regularity of these datasets.

So a crossing is not "suspicious, check it". It is evidence that at least one of
the two edges is not a separatrix of the field the reduction describes. That is
what makes the check worth running BEFORE the expensive work: it costs a
segment-pair sweep, and it reads the matrix the operator has already committed
to by tuning the reduction parameters.

This module DETECTS and CLASSIFIES. It does not repair. A crossing is a
diagnostic on the connection matrix, and deciding what to do about one --
re-tune the reduction, accept the field, add a planarity constraint to the
matcher -- is a modelling decision that belongs to the operator, not to a
post-pass that silently rewrites edges.

What is NOT a crossing
----------------------
Three things intersect for reasons that say nothing about the matrix, and each
gets its own category so the report can separate them instead of hiding them:

``shared_vertex``
    Two arcs that share a saddle (or a target) meet AT that vertex. Every
    branch leaving one saddle does this, so without the exclusion the report is
    dominated by the graph's own incidence. Excluded: a crossing within
    ``endpoint_tol_deg`` of a vertex common to both arcs is not a crossing.

``grazing``
    Two arcs that meet at a shallow angle. The connectors are great-circle
    APPROXIMATIONS of curved crests, so two edges that are clean on the real
    field can intersect as geodesics when the true paths bow apart. A shallow
    intersection is more likely that artifact than a topological statement, so
    it is counted separately and reported with its angle.

``through_vertex``
    A crossing sitting near an endpoint of exactly ONE of the two arcs: an edge
    running into a critical point it does not claim. That is not a crossing of
    two edges, it is an occlusion failure -- the ray passed through a disc the
    first-hit rule never saw. It is a real finding, and it is a different
    finding, so it is a different category.

Transits are flagged, not excluded. A gradient-traced connector carries a
straight bridge across each excision region it crossed (``transited_ids`` names
them), and that bridge is a carried line, not a measurement. The params snapshot
does not export the region geometry, so this module cannot localize a transit;
it reports the flag and lets the operator discount the crossing.

Frames
------
Arcs are read from the connection tables, which emit ``arc_points`` in the
WORLD frame. The intersection test is projective -- it uses only the planes
through the sphere's centre -- so it is invariant under translation and scaling
and needs no frame conversion. A reported ``point`` is therefore in the same
world coordinates the viewer draws, scaled to the radius of the arc it was found
on.

Run with:
    uv run python gba_topology2/inspect_connection_matrix.py <params.json>
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "CROSSING_CATEGORIES",
    "DEFAULT_ENDPOINT_TOL_DEG",
    "DEFAULT_MIN_ANGLE_DEG",
    "Arc",
    "Crossing",
    "arcs_from_connections",
    "find_crossings",
    "great_circle_intersection",
    "summarize_crossings",
]

#: A position on the sphere, world frame (the frame ``arc_points`` uses).
Point = tuple[float, float, float]

#: A crossing this close to a vertex common to both arcs is the arcs meeting at
#: their shared endpoint, which is incidence, not intersection.
DEFAULT_ENDPOINT_TOL_DEG = 1.0

#: Below this intersection angle an arc pair is reported as ``grazing``. The
#: connectors are geodesic approximations of curved crests, so shallow meetings
#: are the artifact; the mesh pitch is the natural yardstick, and 5 deg is a
#: couple of pitches on the Pd datasets.
DEFAULT_MIN_ANGLE_DEG = 5.0

#: The categories :func:`find_crossings` emits, in report order.
CROSSING_CATEGORIES = ("crossing", "grazing", "through_vertex")

# A segment shorter than this is a repeated vertex, not a segment: its great
# circle is undefined and it can only generate false positives.
_MIN_SPAN_RAD = 1e-9


@dataclass(frozen=True)
class Arc:
    """One connector of the connection matrix, as a polyline on the sphere.

    Attributes:
        arc_id: Human-readable identity, ``"<saddle_id>[<branch_index>]"``.
        source_id: The saddle the branch launches from.
        target_id: The extremum the branch claims; None when unresolved.
        points: World-frame polyline, source first.
        transited_ids: Excision regions the polyline bridges in a straight
            carried line. A crossing on such a stretch is flagged, because the
            bridge is not a measurement.
        method: ``"geodesic"`` / ``"gradient"``, from the connection record.
    """

    arc_id: str
    source_id: str
    target_id: str | None
    points: tuple[Point, ...]
    transited_ids: tuple[str, ...] = ()
    method: str = "geodesic"

    @property
    def endpoints(self) -> tuple[str, ...]:
        """The vertex ids this arc is incident to."""
        ids = [self.source_id]
        if self.target_id:
            ids.append(self.target_id)
        return tuple(ids)

    @property
    def has_transit(self) -> bool:
        """True when the polyline bridges an excision region."""
        return bool(self.transited_ids)

    @property
    def resolved(self) -> bool:
        """True when the branch claims a target.

        An unresolved (``status != "connected"``) row's polyline is a straight
        stub to whatever occluded it, not a separatrix. Its crossings are
        artifacts of drawing an edge the pipeline refused to commit to, so a
        report must separate them from the ones that mean the committed matrix is
        non-planar.
        """
        return self.target_id is not None


@dataclass(frozen=True)
class Crossing:
    """One intersection between two connectors.

    Attributes:
        category: One of :data:`CROSSING_CATEGORIES`.
        a_id: First arc's :attr:`Arc.arc_id`.
        b_id: Second arc's :attr:`Arc.arc_id`.
        a_source / a_target / b_source / b_target: Endpoint ids, carried so a
            report line is actionable without re-opening the table.
        point: World-frame position of the intersection.
        angle_deg: Angle between the two curves at the point, degrees. 90 is a
            clean transversal crossing, 0 is tangential.
        a_index / b_index: Index of the intersecting segment within each
            polyline, to locate the offending stretch.
        a_transited / b_transited: Whether the intersecting arc bridges an
            excision region anywhere. The crossing may sit on that bridge.
    """

    category: str
    a_id: str
    b_id: str
    a_source: str
    a_target: str | None
    b_source: str
    b_target: str | None
    point: Point
    angle_deg: float
    a_index: int
    b_index: int
    a_transited: bool = False
    b_transited: bool = False

    @property
    def is_crossing(self) -> bool:
        """True for the category that contradicts planarity."""
        return self.category == "crossing"


def _unit_rows(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Rows of unit vectors, degenerate rows dropped.

    The test is projective, so normalising is for numerical conditioning only:
    it keeps the cross-product magnitudes comparable across a mesh whose
    vertices sit at radius ~1 A.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    keep = norms[:, 0] > 1e-12
    return pts[keep] / norms[keep]


def _segment_normals(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals of the great circles carrying each segment of unit rows ``u``.

    Returns:
        ``(normals, keep)``: an (M, 3) array of unit normals and the (K-1,)
        boolean mask of the segments that survived. A segment whose endpoints
        are (nearly) equal or (nearly) antipodal is dropped -- its great circle
        is not unique, so it can only generate false positives -- and the mask is
        returned so the caller can slice its endpoint arrays the same way. The
        reported ``a_index`` is an index into the KEPT segments, and the mask
        turns it back into a polyline index.
    """
    if len(u) < 2:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=bool)
    a, b = u[:-1], u[1:]
    normals = np.cross(a, b)
    norms = np.linalg.norm(normals, axis=1)
    spans = np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0))
    keep = (
        (norms > _MIN_SPAN_RAD)
        & (spans > _MIN_SPAN_RAD)
        & (spans < math.pi - _MIN_SPAN_RAD)
    )
    if not np.any(keep):
        return np.zeros((0, 3), dtype=np.float64), keep
    return normals[keep] / norms[keep][:, None], keep


def _on_segment(p: np.ndarray, n: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Does the unit point ``p`` lie on the segment ``a -> b`` of the great
    circle with unit normal ``n``?

    The linear test: ``p`` is past ``a`` when ``dot(cross(n, a), p) >= 0`` and
    before ``b`` when ``dot(cross(n, p), b) >= 0``. Both are linear in ``p``, so
    neither degenerates near the antipode the way an arccos triangle-equality
    test does, and both agree with the vectorised test in :func:`_pair_crossings`.
    """
    return bool(np.dot(np.cross(n, a), p) >= 0.0 and np.dot(np.cross(n, p), b) >= 0.0)


def great_circle_intersection(
    a0: Sequence[float],
    a1: Sequence[float],
    b0: Sequence[float],
    b1: Sequence[float],
) -> tuple[Point, float] | None:
    """Where two great-circle segments cross, and at what angle.

    Args:
        a0: Start of the first segment (any non-zero 3-vector).
        a1: End of the first segment.
        b0: Start of the second segment.
        b1: End of the second segment.

    Returns:
        ``(point, angle_rad)`` at the intersection, the point on the sphere with
        the same radius as ``a0``, and the angle between the two curves in
        radians; None when the segments do not cross, are collinear, or are
        degenerate.
    """
    ua, ub = _unit_rows([a0, a1]), _unit_rows([b0, b1])
    if len(ua) < 2 or len(ub) < 2:
        return None
    n_a = np.cross(ua[0], ua[1])
    n_b = np.cross(ub[0], ub[1])
    na, nb = np.linalg.norm(n_a), np.linalg.norm(n_b)
    if na < _MIN_SPAN_RAD or nb < _MIN_SPAN_RAD:
        return None
    n_a, n_b = n_a / na, n_b / nb
    if (
        float(np.arccos(np.clip(float(ua[0] @ ua[1]), -1.0, 1.0))) < _MIN_SPAN_RAD
        or float(np.arccos(np.clip(float(ub[0] @ ub[1]), -1.0, 1.0))) < _MIN_SPAN_RAD
    ):
        return None

    d = np.cross(n_a, n_b)
    dn = float(np.linalg.norm(d))
    # The two great circles are (nearly) the same circle: infinitely many
    # intersections, and no isolated crossing to report.
    if dn < 1e-12:
        return None
    d = d / dn

    for sign in (1.0, -1.0):
        p = sign * d
        if not _on_segment(p, n_a, ua[0], ua[1]):
            continue
        if not _on_segment(p, n_b, ub[0], ub[1]):
            continue
        # Tangent of each great circle at p, then the angle between them.
        t_a = np.cross(n_a, p)
        t_b = np.cross(n_b, p)
        ta, tb = np.linalg.norm(t_a), np.linalg.norm(t_b)
        if ta < _MIN_SPAN_RAD or tb < _MIN_SPAN_RAD:
            return None
        cosang = abs(float(t_a @ t_b) / (ta * tb))
        radius = float(np.linalg.norm(np.asarray(a0, dtype=np.float64)))
        return (
            (float(p[0] * radius), float(p[1] * radius), float(p[2] * radius)),
            float(math.acos(min(1.0, cosang))),
        )
    return None


def _pair_crossings(
    a: Arc,
    b: Arc,
    ua: np.ndarray,
    na: np.ndarray,
    ka: np.ndarray,
    ub: np.ndarray,
    nb: np.ndarray,
    kb: np.ndarray,
    endpoint_tol_rad: float,
    min_angle_rad: float,
) -> list[Crossing]:
    """Every intersection between two arcs, classified.

    Vectorised over the segment pairs of the two polylines. The candidate point
    of two great circles with normals ``n_a``, ``n_b`` is ``+/- (n_a x n_b)``, so
    all M x N candidates come from one cross product. Containment is then the
    standard LINEAR test -- ``p`` is on segment ``a -> b`` of the circle with
    normal ``n`` when ``dot(cross(n, a), p) >= 0`` (p is past a) and
    ``dot(cross(n, p), b) >= 0`` (p is before b). Both are linear in ``p``, so
    the whole M x N grid is two matrix products, and neither degenerates near
    the antipode the way an arccos triangle-equality test does.

    Args:
        a: First arc.
        b: Second arc.
        ua: ``a``'s unit rows, from :func:`_unit_rows`.
        na: ``a``'s kept segment normals.
        ka: ``a``'s segment-keep mask, to slice its endpoints identically.
        ub: ``b``'s unit rows.
        nb: ``b``'s kept segment normals.
        kb: ``b``'s segment-keep mask.
        endpoint_tol_rad: Shared-vertex incidence radius.
        min_angle_rad: Grazing threshold.

    Returns:
        One :class:`Crossing` per intersection, in segment order.
    """
    if len(na) == 0 or len(nb) == 0:
        return []

    a0, a1 = ua[:-1][ka], ua[1:][ka]
    b0, b1 = ub[:-1][kb], ub[1:][kb]

    # The shared vertex's POSITION. Connection arcs are source-first, so a shared
    # saddle is the first point of each and a shared extremum is the last; the
    # cross pairings are checked too so the module is correct for an arbitrary
    # graph on the sphere, where a vertex can be one arc's source and another's
    # target.
    shared_pos: list[np.ndarray] = []
    if len(ua) and len(ub):
        pairs = [
            (a.source_id, b.source_id, ua[0], ub[0]),
            (a.target_id, b.target_id, ua[-1], ub[-1]),
            (a.source_id, b.target_id, ua[0], ub[-1]),
            (a.target_id, b.source_id, ua[-1], ub[0]),
        ]
        for sa, sb, pa, pb in pairs:
            if sa is not None and sa == sb:
                shared_pos.append(pa)
                shared_pos.append(pb)

    d = np.cross(na[:, None, :], nb[None, :, :])  # (M, N, 3)
    dn = np.linalg.norm(d, axis=2)
    ok = dn > 1e-12  # coincident great circles have no isolated intersection
    if not np.any(ok):
        return []
    d = d / np.where(dn[:, :, None] > 0, dn[:, :, None], 1.0)

    # Cross products that depend only on one polyline, hoisted out of the sign
    # loop: na x a0 and nb x b0 are the "past the start" test vectors.
    na_a0 = np.cross(na, a0)  # (M, 3)
    nb_b0 = np.cross(nb, b0)  # (N, 3)

    out: list[Crossing] = []
    for sign in (1.0, -1.0):
        p = sign * d  # (M, N, 3) candidate points
        # "past a" for each of a's M segments: (M,) x (M,N,3) -> (M,N)
        past_a = np.einsum("mk,mnk->mn", na_a0, p)
        past_b = np.einsum("nk,mnk->mn", nb_b0, p)
        # "before b": dot(cross(n_a, p), a1) >= 0
        before_a = np.einsum("mnk,mk->mn", np.cross(na[:, None, :], p), a1)
        before_b = np.einsum("mnk,nk->mn", np.cross(nb[None, :, :], p), b1)
        hit = (
            ok
            & (past_a >= 0.0)
            & (before_a >= 0.0)
            & (past_b >= 0.0)
            & (before_b >= 0.0)
        )
        if not np.any(hit):
            continue

        t_a = np.cross(na[:, None, :], p)
        t_b = np.cross(nb[None, :, :], p)
        ta = np.linalg.norm(t_a, axis=2)
        tb = np.linalg.norm(t_b, axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            cosang = np.abs(np.sum(t_a * t_b, axis=2)) / np.maximum(ta * tb, 1e-300)
        angles = np.arccos(np.clip(cosang, -1.0, 1.0))

        for i, j in zip(*np.nonzero(hit), strict=True):
            if ta[i, j] < _MIN_SPAN_RAD or tb[i, j] < _MIN_SPAN_RAD:
                continue
            point = p[i, j]
            near_shared = any(
                float(np.arccos(np.clip(float(point @ sp), -1.0, 1.0)))
                <= endpoint_tol_rad
                for sp in shared_pos
            )
            if near_shared:
                continue
            angle = float(angles[i, j])
            radius = float(np.linalg.norm(np.asarray(a.points[0], dtype=np.float64)))
            world = (
                float(point[0] * radius),
                float(point[1] * radius),
                float(point[2] * radius),
            )
            out.append(
                Crossing(
                    category=_classify(
                        point, ua, ub, endpoint_tol_rad, min_angle_rad, angle
                    ),
                    a_id=a.arc_id,
                    b_id=b.arc_id,
                    a_source=a.source_id,
                    a_target=a.target_id,
                    b_source=b.source_id,
                    b_target=b.target_id,
                    point=world,
                    angle_deg=math.degrees(angle),
                    a_index=int(np.nonzero(ka)[0][i]),
                    b_index=int(np.nonzero(kb)[0][j]),
                    a_transited=a.has_transit,
                    b_transited=b.has_transit,
                )
            )
    return out


def _classify(
    point: np.ndarray,
    ua: np.ndarray,
    ub: np.ndarray,
    endpoint_tol_rad: float,
    min_angle_rad: float,
    angle: float,
) -> str:
    """Bucket an intersection that survived the incidence exclusion.

    ``through_vertex`` wins over ``grazing``: an edge running into a critical
    point it does not claim is a specific, actionable failure, and labelling it
    "shallow" would hide it in the artifact bucket.
    """
    for pts in (ua, ub):
        if len(pts) == 0:
            continue
        for d in (
            float(np.arccos(np.clip(float(point @ pts[0]), -1.0, 1.0))),
            float(np.arccos(np.clip(float(point @ pts[-1]), -1.0, 1.0))),
        ):
            if d <= endpoint_tol_rad:
                return "through_vertex"
    return "grazing" if angle < min_angle_rad else "crossing"


def find_crossings(
    arcs: Sequence[Arc],
    endpoint_tol_deg: float = DEFAULT_ENDPOINT_TOL_DEG,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
) -> list[Crossing]:
    """Find and classify every intersection among a set of connectors.

    Args:
        arcs: The connectors, typically one polarity's table from
            :func:`arcs_from_connections`. Arcs with fewer than two points are
            skipped, as are arcs that share BOTH endpoints with another arc --
            parallel branches between one saddle and one target are a known
            shape (``basin_loop`` calls it a LENS) and they coincide everywhere,
            so they have no isolated crossing to report.
        endpoint_tol_deg: Radius around a shared vertex inside which an
            intersection is incidence, not crossing.
        min_angle_deg: Below this intersection angle the pair is reported as
            ``grazing`` rather than a crossing.

    Returns:
        Every intersection, in arc-pair order. Deterministic: the result depends
        only on the arc SET, never on its order.
    """
    kept = [a for a in arcs if len(a.points) >= 2]
    rows = [_unit_rows(a.points) for a in kept]
    segs = [_segment_normals(u) for u in rows]
    endpoint_tol_rad = math.radians(endpoint_tol_deg)
    min_angle_rad = math.radians(min_angle_deg)

    # Parallel branches: two arcs between the SAME saddle and the SAME target are
    # a known shape (basin_loop calls it a LENS) and they coincide along their
    # whole length, so they have no isolated crossing to report.
    by_endpoints: dict[frozenset[str], list[str]] = {}
    for a in kept:
        by_endpoints.setdefault(frozenset(a.endpoints), []).append(a.arc_id)
    coincident = {
        (ids[i], ids[j])
        for ids in by_endpoints.values()
        for i in range(len(ids))
        for j in range(i + 1, len(ids))
    }

    out: list[Crossing] = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            a, b = kept[i], kept[j]
            if (a.arc_id, b.arc_id) in coincident:
                continue
            na, ka = segs[i]
            nb, kb = segs[j]
            out.extend(
                _pair_crossings(
                    a,
                    b,
                    rows[i],
                    na,
                    ka,
                    rows[j],
                    nb,
                    kb,
                    endpoint_tol_rad,
                    min_angle_rad,
                )
            )
    return out


def arcs_from_connections(
    rows: Sequence[dict[str, Any]],
    source_key: str = "saddle_id",
    target_key: str = "min_id",
) -> list[Arc]:
    """Build arcs from a connection table's JSON rows.

    Reads the flattened ``min_connections_list`` / ``max_connections_list`` of a
    saved params file, so the check runs on exactly what the viewer drew.

    Args:
        rows: The table's rows.
        source_key: The launching vertex's field.
        target_key: The claimed extremum's field (``"min_id"`` for the descent
            table, ``"max_id"`` for the ascent table).

    Returns:
        One :class:`Arc` per row with at least two points, in input order.
        Unresolved rows (``status != "connected"``) are INCLUDED: an occluded
        branch still draws, and an arc that crosses things while claiming
        nothing is exactly the case the operator needs to see.
    """
    out: list[Arc] = []
    for row in rows:
        pts = row.get("arc_points") or []
        if len(pts) < 2:
            continue
        source = str(row.get(source_key, ""))
        branch = row.get("branch_index")
        out.append(
            Arc(
                arc_id=f"{source}[{branch}]",
                source_id=source,
                target_id=row.get(target_key),
                points=tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts),
                transited_ids=tuple(str(t) for t in (row.get("transited_ids") or [])),
                method=str(row.get("method", "geodesic")),
            )
        )
    return out


def summarize_crossings(crossings: Sequence[Crossing]) -> dict[str, Any]:
    """Reduce a crossing list to the counts a report leads with.

    Args:
        crossings: The output of :func:`find_crossings`.

    Returns:
        JSON-safe dict: the count per category, how many of the planarity
        violations sit on an arc that bridges an excision region, the median and
        minimum intersection angle of the true crossings, and the set of arcs
        involved.
    """
    by_cat = {cat: 0 for cat in CROSSING_CATEGORIES}
    for c in crossings:
        by_cat[c.category] = by_cat.get(c.category, 0) + 1
    true = [c for c in crossings if c.is_crossing]
    angles = sorted(c.angle_deg for c in true)
    involved = sorted({c.a_id for c in true} | {c.b_id for c in true})
    return {
        "n_total": len(crossings),
        "n_crossing": by_cat.get("crossing", 0),
        "n_grazing": by_cat.get("grazing", 0),
        "n_through_vertex": by_cat.get("through_vertex", 0),
        "n_crossing_on_transit": sum(1 for c in true if c.a_transited or c.b_transited),
        "min_angle_deg": angles[0] if angles else 0.0,
        "median_angle_deg": angles[len(angles) // 2] if angles else 0.0,
        "n_arcs_involved": len(involved),
        "arcs_involved": involved,
    }
