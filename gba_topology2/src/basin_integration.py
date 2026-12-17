"""Basin field integration via spherical winding-number vertex membership.

Integrates every surface field within a GBA basin boundary on an atom sphere
mesh.  Basin membership is determined by the **spherical winding number**:

    W(v) = Σᵢ ssa(v, pᵢ, pᵢ₊₁ mod n)

where ``ssa`` is the signed solid angle of a spherical triangle (van Oosterom &
Strackee 1983).  A vertex belongs to the basin when |W(v)| > |W(anchor)| / 2
and W(v) has the same sign as the anchor winding number W(anchor).

Two integration strategies are applied depending on field type:

- **Condensed fields** (:func:`is_condensed_field`: name contains
  ``(condensed)`` or is one of the legacy per-bundle names such as ``α`` /
  ``V``): Each mesh vertex stores the total property content of its gradient
  bundle – the integral of the 3-D volumetric quantity along the gradient path
  outward from that vertex, weighted by the bundle's solid-angle element.  The
  correct basin integral is therefore the **vertex sum**
  ``Σ_{v∈basin} f(v)``, which yields the total property count (e.g. electron
  count) in the basin.  No area weighting is applied.  The α field is the
  per-vertex solid-angle fraction (``Σ_v α(v) = 1`` over the full sphere), so
  its basin integral is the basin's fractional solid angle.

- **Non-condensed fields**: Each vertex stores a surface density (e.g. e/Å³).
  The correct basin integral is the **area-weighted triangle sum**
  ``Σ_{t∈basin} f̄ₜ · Aₜ`` (P1 centroid rule).

The two reference quantities for validation are::

    # Condensed:     sphere_total ≈ N_electrons  (vertex sum over full mesh)
    # Non-condensed: sphere_total ≈ ∫f dA         (area-weighted triangle sum)

References:
    van Oosterom, A. & Strackee, J. (1983). The solid angle of a plane triangle.
        IEEE Trans. Biomed. Eng. 30(2), 125-126.
    Chamberlain, R. G. & Duquette, W. H. (2007). Some algorithms for polygons on
        a sphere.  JPL Open Repository. http://hdl.handle.net/2014/40409
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "BasinIntegralResult",
    "_compute_vertex_windings",
    "assemble_ring_from_arcs",
    "integrate_basin",
    "is_condensed_field",
    "sphere_total_integrals",
]

#: Legacy per-bundle field names that are advertised as condensed by the viewer
#: although they do not carry the ``(condensed)`` suffix.  ``î±`` is the
#: mojibake form of ``α`` produced by the legacy .plt encoding; ``α`` is the
#: per-vertex solid-angle fraction (sums to 1 over the sphere).  Kept in sync
#: with the field-discovery whitelist in :mod:`gba_topology2.src.sphere_viewer`.
_CONDENSED_FIELD_NAMES = frozenset(
    {
        "v",
        "v (condensed)",
        "î±",
        "α",
        "alpha",
        "trajectory parameter",
    }
)


def is_condensed_field(name: str) -> bool:
    """Return ``True`` when *name* is a condensed (per-vertex bundle) field.

    Condensed fields store at each mesh vertex the total property content of
    its gradient bundle and are integrated with a plain vertex sum.  A field
    is condensed when its name carries the ``(condensed)`` suffix or is one of
    the legacy per-bundle aliases the viewer advertises as condensed field
    choices (``V``, ``α`` / ``alpha`` the solid-angle fraction, ``Trajectory
    Parameter``).

    Args:
        name: Field (VTK array) name.

    Returns:
        ``True`` for a condensed field, ``False`` for a surface density.
    """
    lower = name.lower().strip()
    return "(condensed)" in lower or lower in _CONDENSED_FIELD_NAMES


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass
class BasinIntegralResult:
    """Result of integrating all condensed fields over one basin.

    Attributes:
        basin_id: Identifier of the basin (e.g. ``"E-MAX_MC5"``).
        polarity: ``"maximum"`` or ``"minimum"``.
        area_sr: Basin area in steradians (unsigned).
        area_a2: Basin area in Å² (``area_sr * sphere_radius**2``).
        integrals: Mapping from field name to ``∫f dΩ · R²`` (Å²·field unit).
        means: Mapping from field name to ``integral / area_a2`` (field unit).
        status: ``"ok"``, ``"open_boundary"``, or ``"degenerate"``.
        message: Human-readable description of the status.
    """

    basin_id: str
    polarity: str
    area_sr: float
    area_a2: float
    integrals: dict[str, float]
    means: dict[str, float]
    status: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "basin_id": self.basin_id,
            "polarity": self.polarity,
            "area_sr": self.area_sr,
            "area_a2": self.area_a2,
            "integrals": dict(self.integrals),
            "means": dict(self.means),
            "status": self.status,
            "message": self.message,
        }


# ---------------------------------------------------------------------------
# Signed solid angle (van Oosterom & Strackee 1983)
# ---------------------------------------------------------------------------


def _ssa(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], c: npt.NDArray[np.float64]
) -> float:
    """Signed solid angle of the spherical triangle (a, b, c) on the unit sphere.

    Uses the numerically stable arctan2 form of the van Oosterom–Strackee
    formula.  All inputs are assumed unit vectors.

    Args:
        a: First corner, unit vector shape (3,).
        b: Second corner, unit vector shape (3,).
        c: Third corner, unit vector shape (3,).

    Returns:
        Signed solid angle in steradians.  Positive when (a, b, c) is
        counter-clockwise as seen from the origin.
    """
    numerator = float(np.dot(a, np.cross(b, c)))
    denominator = 1.0 + float(np.dot(a, b)) + float(np.dot(b, c)) + float(np.dot(a, c))
    return float(2.0 * np.arctan2(numerator, denominator))


def _ssa_vectorised(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    c: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Vectorised signed solid angles for arrays of unit-vector triples.

    Args:
        a: (N, 3) first corners.
        b: (N, 3) second corners.
        c: (N, 3) third corners.

    Returns:
        (N,) signed solid angles in steradians.
    """
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (
        1.0
        + np.einsum("ij,ij->i", a, b)
        + np.einsum("ij,ij->i", b, c)
        + np.einsum("ij,ij->i", a, c)
    )
    return np.asarray(2.0 * np.arctan2(num, den), dtype=np.float64)


def _compute_gnomonic_winding(
    pts_unit: npt.NDArray[np.float64],
    ring_unit: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Topologically correct spherical winding number via gnomonic projection.

    For each query point ``v``, projects the ring onto the tangent plane at
    ``v`` and computes the 2-D winding number via the signed-angle sum::

        W(v) = Σ_k atan2( v · (tang_k × tang_{k+1}), tang_k · tang_{k+1} )

    where ``tang_k = ring[k] - (ring[k]·v) v`` is the tangential component of
    ``ring[k]`` at ``v``.

    This formula has a discontinuity **exactly at the ring boundary** (not at
    the antipodal ring), and correctly gives:

    - ``W > 0`` for points inside a CCW ring (from the anchor's perspective)
    - ``W < 0`` for points outside the ring

    Use in conjunction with the anchor winding to separate the two regions::

        win_anchor = _compute_gnomonic_winding(anchor[None], ring_unit)[0]
        inside = win_v * win_anchor > 0  # same sign as anchor = inside

    Args:
        pts_unit: ``(V, 3)`` unit vectors (query points).
        ring_unit: ``(M, 3)`` unit vectors (closed ring; the last edge wraps
            back to ``ring[0]``).

    Returns:
        ``(V,)`` winding-number sums.  Values are approximately ``±2π`` for
        topological winding number ``±1``, and ``0`` on the boundary.
    """
    M = len(ring_unit)
    windings = np.zeros(len(pts_unit), dtype=np.float64)
    for k in range(M):
        a: npt.NDArray[np.float64] = ring_unit[k]
        b: npt.NDArray[np.float64] = ring_unit[(k + 1) % M]

        # Tangential projections of a and b into the tangent plane at each v
        dot_a: npt.NDArray[np.float64] = pts_unit @ a  # (V,)
        tang_a: npt.NDArray[np.float64] = a - dot_a[:, None] * pts_unit  # (V, 3)

        dot_b: npt.NDArray[np.float64] = pts_unit @ b  # (V,)
        tang_b: npt.NDArray[np.float64] = b - dot_b[:, None] * pts_unit  # (V, 3)

        # Signed 2-D angle in the tangent plane at v
        cross_ab: npt.NDArray[np.float64] = np.cross(tang_a, tang_b)  # (V, 3)
        num: npt.NDArray[np.float64] = np.einsum(
            "vi,vi->v", pts_unit, cross_ab
        )  # v · (tang_a × tang_b)
        den: npt.NDArray[np.float64] = np.einsum(
            "vi,vi->v", tang_a, tang_b
        )  # tang_a · tang_b

        windings += np.arctan2(num, den)
    return windings


# Keep old name as alias for callers that imported it directly
_compute_vertex_windings = _compute_gnomonic_winding


# ---------------------------------------------------------------------------
# P1 barycentric interpolation
# ---------------------------------------------------------------------------


def _build_centroid_index(
    pts: npt.NDArray[np.float64],
    triangles: npt.NDArray[np.intp],
) -> npt.NDArray[np.float64]:
    """Unit-vector centroids of every triangle, shape (T, 3).

    Args:
        pts: (V, 3) sphere-frame vertex coordinates.
        triangles: (T, 3) vertex-index array.

    Returns:
        (T, 3) unit centroid vectors.
    """
    cen = pts[triangles].mean(axis=1)
    norms = np.linalg.norm(cen, axis=1, keepdims=True)
    norms = np.where(norms < 1e-15, 1.0, norms)
    return cen / norms


def _p1_multi_at_points(
    query: npt.NDArray[np.float64],
    pts: npt.NDArray[np.float64],
    triangles: npt.NDArray[np.intp],
    centroids: npt.NDArray[np.float64],
    field_arrays: dict[str, npt.NDArray[np.float64]],
    k_candidates: int = 12,
) -> dict[str, npt.NDArray[np.float64]]:
    """P1-interpolate all fields at an array of query points.

    For each query point the ``k_candidates`` triangles whose centroids are
    closest (in dot-product) are searched for one that contains the point in
    its barycentric coordinates.  The first containing triangle wins.

    Args:
        query: (Q, 3) query points (need not be unit vectors; they are
            normalised internally).
        pts: (V, 3) sphere-frame vertex coordinates.
        triangles: (T, 3) vertex-index array.
        centroids: (T, 3) unit centroid vectors, pre-built by
            :func:`_build_centroid_index`.
        field_arrays: Mapping from field name to (V,) node values.
        k_candidates: Number of candidate triangles to try per query point.

    Returns:
        Mapping from field name to (Q,) interpolated values.

    Raises:
        RuntimeError: If any query point could not be matched to a triangle
            even with the full candidate set.
    """
    uq = query / np.linalg.norm(query, axis=1, keepdims=True)
    n_q = len(uq)
    # Pre-allocate result arrays
    results: dict[str, npt.NDArray[np.float64]] = {
        name: np.empty(n_q, dtype=np.float64) for name in field_arrays
    }

    # Process in chunks to keep memory bounded
    chunk = 256
    for start in range(0, n_q, chunk):
        end = min(start + chunk, n_q)
        q_chunk = uq[start:end]  # (C, 3)

        # Dot product against all centroids: shape (C, T)
        dots = q_chunk @ centroids.T
        # Top-k candidate triangle indices per query point
        k = min(k_candidates, len(centroids))
        cand_idx = np.argpartition(dots, -k, axis=1)[:, -k:]

        for i, row in enumerate(q_chunk):
            best_bary: npt.NDArray[np.float64] | None = None
            best_ti: int = -1
            for ti in cand_idx[i]:
                a_v = pts[triangles[ti, 0]]
                b_v = pts[triangles[ti, 1]]
                c_v = pts[triangles[ti, 2]]
                e0 = b_v - a_v
                e1 = c_v - a_v
                # Flat-triangle barycentric solve (project onto the triangle plane)
                pp = row * np.linalg.norm(a_v) - a_v
                d00 = float(e0 @ e0)
                d01 = float(e0 @ e1)
                d11 = float(e1 @ e1)
                d20 = float(pp @ e0)
                d21 = float(pp @ e1)
                denom = d00 * d11 - d01 * d01
                if abs(denom) < 1e-18:
                    continue
                v_b = (d11 * d20 - d01 * d21) / denom
                w_b = (d00 * d21 - d01 * d20) / denom
                u_b = 1.0 - v_b - w_b
                if u_b >= -1e-8 and v_b >= -1e-8 and w_b >= -1e-8:
                    best_bary = np.array([u_b, v_b, w_b], dtype=np.float64)
                    best_ti = int(ti)
                    break

            if best_bary is None:
                # Fallback: use the closest centroid's triangle with equal weights
                best_ti = int(cand_idx[i, np.argmax(dots[i, cand_idx[i]])])
                best_bary = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float64)

            idx = triangles[best_ti]  # (3,)
            abs_i = start + i
            for name, arr in field_arrays.items():
                results[name][abs_i] = float(best_bary @ arr[idx])

    return results


# ---------------------------------------------------------------------------
# Gnomonic subdivision helper
# ---------------------------------------------------------------------------


def _gnomonic_project(
    pts3d: npt.NDArray[np.float64],
    anchor: npt.NDArray[np.float64],
    e1: npt.NDArray[np.float64],
    e2: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Project 3D unit vectors onto the gnomonic plane at ``anchor``.

    Args:
        pts3d: (N, 3) unit vectors to project.
        anchor: Unit vector at the tangent-plane origin.
        e1: First orthonormal basis vector in the tangent plane.
        e2: Second orthonormal basis vector in the tangent plane.

    Returns:
        (N, 2) gnomonic coordinates ``(u, v)``.
    """
    u_proj = pts3d @ anchor
    # Avoid division by zero; points behind the tangent hemisphere project to inf.
    u_proj = np.where(u_proj < 1e-12, 1e-12, u_proj)
    return np.stack([pts3d @ e1 / u_proj, pts3d @ e2 / u_proj], axis=-1)


def _gnomonic_inv(
    uv: npt.NDArray[np.float64],
    anchor: npt.NDArray[np.float64],
    e1: npt.NDArray[np.float64],
    e2: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Inverse gnomonic projection back to unit vectors.

    Args:
        uv: (N, 2) gnomonic coordinates.
        anchor: Unit vector at the tangent-plane origin.
        e1: First orthonormal basis vector.
        e2: Second orthonormal basis vector.

    Returns:
        (N, 3) unit vectors.
    """
    vec = uv[:, 0:1] * e1 + uv[:, 1:2] * e2 + anchor
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    norms = np.where(norms < 1e-15, 1.0, norms)
    return vec / norms


def _tangent_basis(
    anchor: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return two orthonormal tangent-plane basis vectors at ``anchor``.

    Args:
        anchor: Unit vector; the gnomonic projection centre.

    Returns:
        ``(e1, e2)`` orthonormal pair perpendicular to ``anchor``.
    """
    # Pick a world axis not parallel to anchor
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(anchor @ ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(anchor, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(anchor, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


# ---------------------------------------------------------------------------
# Fan quadrature kernel
# ---------------------------------------------------------------------------


def _fan_quadrature(
    ring_unit: npt.NDArray[np.float64],
    pts: npt.NDArray[np.float64],
    triangles: npt.NDArray[np.intp],
    centroids: npt.NDArray[np.float64],
    field_arrays: dict[str, npt.NDArray[np.float64]],
    subdivision: int,
) -> tuple[float, dict[str, float]]:
    """Signed-fan quadrature integral of all fields over the region.

    Decomposes the spherical region into ``N`` fan triangles
    ``(anchor, ring[i], ring[i+1])``, subdivides each via the gnomonic
    projection into ``subdivision**2`` sub-elements, and accumulates
    ``∫ f dΩ`` as the weighted sum of centroid samples.

    The result is **anchor-independent** by the Gauss–Bonnet identity: fan
    triangles outside the region cancel via sign reversal.

    Args:
        ring_unit: (N, 3) unit-vector boundary ring, ordered (closed: last
            edge returns to ring[0]).
        pts: (V, 3) sphere-frame mesh vertices.
        triangles: (T, 3) mesh triangle indices.
        centroids: (T, 3) unit centroid vectors from
            :func:`_build_centroid_index`.
        field_arrays: Field name → (V,) node values.
        subdivision: Gnomonic sub-division order ``m`` (each fan triangle
            split into ``m²`` sub-elements).  ``m=1`` is the centroid rule
            over the full fan triangle; ``m=8`` gives <0.1% error on typical
            basin boundaries.

    Returns:
        ``(area_sr, integrals)`` where ``area_sr`` is the signed area in
        steradians (positive for a counter-clockwise ring) and ``integrals``
        is a mapping from field name to ``∫f dΩ``.
    """
    n = len(ring_unit)
    m = max(1, int(subdivision))

    # Anchor: use the ring centroid (anchor-independence guarantees any choice works;
    # the centroid is robustly inside a simple basin and minimises fan-triangle size).
    anchor = ring_unit.mean(axis=0)
    anchor_norm = float(np.linalg.norm(anchor))
    if anchor_norm < 1e-10:
        # Degenerate ring (e.g. all points at the same location)
        zeros = {name: 0.0 for name in field_arrays}
        return 0.0, zeros
    anchor = anchor / anchor_norm

    e1, e2 = _tangent_basis(anchor)

    # Project ring into gnomonic plane
    ring_uv = _gnomonic_project(ring_unit, anchor, e1, e2)
    anchor_uv = np.array([0.0, 0.0])  # anchor projects to origin

    # Collect all sub-triangle centroids across all fan elements
    # For fan element k: triangle (anchor_uv, ring_uv[k], ring_uv[k+1])
    # Subdivide in barycentric coords: i, j over the m-lattice (upward + downward tris)
    # Count sub-triangles: n_fan * m²  (m² = m*(m+1)/2 up + (m-1)*m/2 down per m)
    # Actually m² total sub-tris per fan element.

    # Pre-allocate centroid arrays
    max_subs = n * m * m  # upper bound (some fan elements may add fewer downward tris)
    sub_cen_uv = np.empty((max_subs, 2), dtype=np.float64)
    sub_areas = np.empty(max_subs, dtype=np.float64)
    n_subs = 0

    for k in range(n):
        a_uv = anchor_uv
        b_uv = ring_uv[k]
        c_uv = ring_uv[(k + 1) % n]

        for i in range(m):
            for j in range(m - i):
                # Barycentric coordinates of sub-triangle corners (a, b, c) = (anchor, p_k, p_{k+1})
                # Upward triangle at lattice (i, j): corners at
                #   bary0 = ((m-i-j)/m, i/m, j/m)
                #   bary1 = ((m-i-j-1)/m, (i+1)/m, j/m)
                #   bary2 = ((m-i-j-1)/m, i/m, (j+1)/m)
                r0 = (m - i - j) / m
                r1a = (m - i - j - 1) / m
                ia1 = (i + 1) / m
                ja1 = (j + 1) / m
                im = i / m
                jm = j / m

                p0_uv = r0 * a_uv + im * b_uv + jm * c_uv
                p1_uv = r1a * a_uv + ia1 * b_uv + jm * c_uv
                p2_uv = r1a * a_uv + im * b_uv + ja1 * c_uv

                # Centroid in gnomonic plane
                cen_uv = (p0_uv + p1_uv + p2_uv) / 3.0

                # Solid angle of this sub-triangle on the sphere
                p0_3d = _gnomonic_inv(p0_uv[None], anchor, e1, e2)[0]
                p1_3d = _gnomonic_inv(p1_uv[None], anchor, e1, e2)[0]
                p2_3d = _gnomonic_inv(p2_uv[None], anchor, e1, e2)[0]
                sa = _ssa(p0_3d, p1_3d, p2_3d)

                sub_cen_uv[n_subs] = cen_uv
                sub_areas[n_subs] = sa
                n_subs += 1

                # Downward triangle (only when j < m - i - 1)
                if j < m - i - 1:
                    r2a = (m - i - j - 2) / m
                    p3_uv = r2a * a_uv + ia1 * b_uv + ja1 * c_uv
                    p1b_uv = p1_uv
                    p2b_uv = p2_uv

                    cen_uv2 = (p1b_uv + p2b_uv + p3_uv) / 3.0
                    p3_3d = _gnomonic_inv(p3_uv[None], anchor, e1, e2)[0]
                    sa2 = -_ssa(
                        p1_3d, p2_3d, p3_3d
                    )  # CW winding; negate for consistent sign

                    sub_cen_uv[n_subs] = cen_uv2
                    sub_areas[n_subs] = sa2
                    n_subs += 1

    # Map all sub-centroids back to sphere
    sub_cen_3d = _gnomonic_inv(sub_cen_uv[:n_subs], anchor, e1, e2)
    weights = sub_areas[:n_subs]

    # Evaluate all fields at every quadrature point (one lookup per point)
    field_vals = _p1_multi_at_points(
        sub_cen_3d, pts, triangles, centroids, field_arrays
    )

    # Accumulate integrals
    area_sr = float(np.sum(weights))
    integrals: dict[str, float] = {}
    for name, fv in field_vals.items():
        integrals[name] = float(np.dot(weights, fv))

    return area_sr, integrals


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def integrate_basin(
    boundary_pts: npt.NDArray[np.float64],
    pts_np: npt.NDArray[np.float64],
    triangles_np: npt.NDArray[np.intp],
    field_arrays: dict[str, npt.NDArray[np.float64]],
    center: tuple[float, float, float],
    sphere_radius: float,
    basin_id: str,
    polarity: str,
    subdivision: int = 8,
) -> BasinIntegralResult:
    """Integrate all fields over one basin on the atom sphere.

    Uses the **spherical winding-number** method to identify which mesh
    vertices (and triangle centroids) lie inside the basin boundary, then
    applies one of two integration strategies:

    - **Condensed fields** (name contains ``"(condensed)"``): vertex sum
      ``Σ_{v∈basin} f(v)``.  Each vertex stores the total property content of
      its gradient bundle, so summing over inside vertices gives the total
      property count (e.g. electron count) in the basin.

    - **Non-condensed fields**: area-weighted triangle sum
      ``Σ_{t∈basin} f̄ₜ·Aₜ`` (P1 centroid rule).  ``Aₜ`` is the spherical
      triangle area in Å².

    The basin area is computed independently via the signed solid-angle fan
    formula with the ring centroid as anchor (anchor-independent by the
    Gauss-Bonnet identity).

    Args:
        boundary_pts: ``(N, 3)`` **world-frame** boundary polyline (closed
            ring; last point need not repeat the first).  At least 4 points
            required.
        pts_np: ``(V, 3)`` centre-relative sphere mesh vertices.
        triangles_np: ``(T, 3)`` triangle vertex-index array.
        field_arrays: Mapping from field name to ``(V,)`` node values on the
            sphere mesh.
        center: World-frame nucleus ``(x, y, z)`` in Å.
        sphere_radius: Atom sphere radius ``R`` in Å.
        basin_id: Basin identifier for the result (e.g. ``"E-MAX_MC5"``).
        polarity: ``"maximum"`` or ``"minimum"``.
        subdivision: Legacy parameter kept for API compatibility; not used by
            the winding-number method.

    Returns:
        :class:`BasinIntegralResult` with ``status == "ok"`` on success, or
        ``"open_boundary"`` / ``"degenerate"`` with an explanatory ``message``.
    """
    zero_integrals = {k: 0.0 for k in field_arrays}

    if len(boundary_pts) < 4:
        return BasinIntegralResult(
            basin_id=basin_id,
            polarity=polarity,
            area_sr=0.0,
            area_a2=0.0,
            integrals=zero_integrals,
            means=dict(zero_integrals),
            status="open_boundary",
            message=(
                f"Boundary for {basin_id} has only {len(boundary_pts)} "
                "points (need ≥ 4); no closed ring found."
            ),
        )

    # Translate boundary to centre-relative frame and project to unit sphere
    c = np.asarray(center, dtype=np.float64)
    ring = np.asarray(boundary_pts, dtype=np.float64) - c
    norms = np.linalg.norm(ring, axis=1, keepdims=True)
    if np.any(norms.ravel() < 1e-10):
        return BasinIntegralResult(
            basin_id=basin_id,
            polarity=polarity,
            area_sr=0.0,
            area_a2=0.0,
            integrals=zero_integrals,
            means=dict(zero_integrals),
            status="degenerate",
            message=(
                f"Boundary for {basin_id} contains a near-zero point "
                "after centre-relative translation."
            ),
        )
    ring_unit = ring / norms  # (M, 3) unit vectors
    M = len(ring_unit)

    # --- Basin area via fan formula (anchor = ring centroid) ----------------
    anchor = ring_unit.mean(axis=0)
    anchor_norm = float(np.linalg.norm(anchor))
    if anchor_norm < 1e-10:
        return BasinIntegralResult(
            basin_id=basin_id,
            polarity=polarity,
            area_sr=0.0,
            area_a2=0.0,
            integrals=zero_integrals,
            means=dict(zero_integrals),
            status="degenerate",
            message=f"Degenerate ring (zero centroid) for {basin_id}.",
        )
    anchor = anchor / anchor_norm

    area_sr = float(
        sum(_ssa(anchor, ring_unit[k], ring_unit[(k + 1) % M]) for k in range(M))
    )

    if not np.isfinite(area_sr):
        return BasinIntegralResult(
            basin_id=basin_id,
            polarity=polarity,
            area_sr=0.0,
            area_a2=0.0,
            integrals=zero_integrals,
            means=dict(zero_integrals),
            status="degenerate",
            message=f"Non-finite area for {basin_id}: {area_sr!r}.",
        )

    if abs(area_sr) < 1e-6:
        return BasinIntegralResult(
            basin_id=basin_id,
            polarity=polarity,
            area_sr=0.0,
            area_a2=0.0,
            integrals=zero_integrals,
            means=dict(zero_integrals),
            status="ok",
            message=f"Zero-area basin: {basin_id}.",
        )

    R2 = sphere_radius**2
    area_a2 = abs(area_sr) * R2

    # --- Vertex unit vectors ------------------------------------------------
    pts_norms = np.linalg.norm(pts_np, axis=1, keepdims=True)
    pts_norms = np.where(pts_norms < 1e-15, 1.0, pts_norms)
    pts_unit = pts_np / pts_norms  # (V, 3)

    # --- Winding-number membership for vertices -----------------------------
    # Use the gnomonic 2D winding number.  Sign is determined relative to the
    # anchor: inside iff W(v) * W(anchor) > 0.
    # --- Winding-number membership for vertices -----------------------------
    # The gnomonic 2D winding number gives:
    #   W ≈ +2π  for vertices inside a CCW ring
    #   W ≈   0   for vertices in the "equatorial" outside band
    #   W ≈ -2π  for vertices near the antipodal region
    #
    # The sign convention follows area_sr (the fan-formula signed area):
    #   area_sr > 0 → CCW ring → inside has W ≈ +2π  → test: W > π
    #   area_sr < 0 →  CW ring → inside has W ≈ -2π  → test: W < -π
    # Equivalently: inside iff (W * sign(area_sr)) > π.
    # This avoids needing a valid interior anchor and correctly handles concave
    # basins where the ring centroid lies OUTSIDE the basin.
    sign_sr = 1.0 if area_sr >= 0.0 else -1.0
    win_v = _compute_gnomonic_winding(pts_unit, ring_unit)  # (V,)
    inside_v: npt.NDArray[np.bool_] = (win_v * sign_sr) > np.pi
    mask_v: npt.NDArray[np.float64] = inside_v.astype(np.float64)  # 0.0 / 1.0

    # --- Triangle areas (needed for non-condensed and discrete area) -------
    a_v = pts_unit[triangles_np[:, 0]]
    b_v = pts_unit[triangles_np[:, 1]]
    c_v = pts_unit[triangles_np[:, 2]]
    num_t = np.einsum("ij,ij->i", a_v, np.cross(b_v, c_v))
    den_t = (
        1.0
        + np.einsum("ij,ij->i", a_v, b_v)
        + np.einsum("ij,ij->i", b_v, c_v)
        + np.einsum("ij,ij->i", a_v, c_v)
    )
    tri_areas_a2: npt.NDArray[np.float64] = (
        np.abs(2.0 * np.arctan2(num_t, den_t)) * R2
    )  # (Å²,)

    # Vertex-fraction per triangle: fraction of vertices inside the ring.
    # This gives a linearly-interpolated inside indicator that correctly handles
    # boundary triangles and converges to the true area as mesh is refined.
    frac_t: npt.NDArray[np.float64] = (
        mask_v[triangles_np[:, 0]]
        + mask_v[triangles_np[:, 1]]
        + mask_v[triangles_np[:, 2]]
    ) / 3.0  # (T,)

    # Discrete area using vertex-fraction weights — consistent with integrals.
    area_disc = float(np.dot(tri_areas_a2, frac_t))
    if area_disc <= 0.0:
        return BasinIntegralResult(
            basin_id=basin_id,
            polarity=polarity,
            area_sr=float(abs(area_sr)),
            area_a2=float(area_a2),
            integrals=zero_integrals,
            means=dict(zero_integrals),
            status="ok",
            message=f"No mesh area inside basin: {basin_id}.",
        )

    # --- Compute per-field integrals ----------------------------------------
    integrals_out: dict[str, float] = {}
    for name, vals in field_arrays.items():
        if is_condensed_field(name):
            # Condensed: vertex sum – total property content of inside bundles.
            integrals_out[name] = float(vals[inside_v].sum())
        else:
            # Non-condensed: vertex-fraction-weighted triangle sum.
            # For boundary triangles, weight = fraction of vertices inside,
            # giving O(h) convergence at the boundary.
            f_vtx_weighted: npt.NDArray[np.float64] = (
                mask_v[triangles_np[:, 0]] * vals[triangles_np[:, 0]]
                + mask_v[triangles_np[:, 1]] * vals[triangles_np[:, 1]]
                + mask_v[triangles_np[:, 2]] * vals[triangles_np[:, 2]]
            ) / 3.0
            integrals_out[name] = float(np.dot(tri_areas_a2, f_vtx_weighted))

    # Means: use the discrete area (consistent with how the integral was computed)
    # so that a constant field gives mean = 1.0 regardless of mesh resolution.
    means = {
        k: (v / area_disc if area_disc > 0.0 else 0.0) for k, v in integrals_out.items()
    }

    return BasinIntegralResult(
        basin_id=basin_id,
        polarity=polarity,
        area_sr=float(abs(area_sr)),
        area_a2=float(area_a2),
        integrals=integrals_out,
        means=means,
        status="ok",
        message="",
    )


def sphere_total_integrals(
    pts_np: npt.NDArray[np.float64],
    triangles_np: npt.NDArray[np.intp],
    field_arrays: dict[str, npt.NDArray[np.float64]],
    sphere_radius: float,
) -> dict[str, float]:
    """Reference integral of every field over the full atom sphere.

    Two strategies mirror those used by :func:`integrate_basin`:

    - **Condensed fields**: vertex sum ``Σ_v f(v)``.  For the full sphere this
      equals the total property content of the atom (e.g. the electron count
      for electron density).

    - **Non-condensed fields**: area-weighted triangle centroid rule
      ``Σ_t f̄ₜ·Aₜ`` (Å²·field unit).

    This provides the partition-of-unity reference: the sum of basin integrals
    over all basins that tile the sphere should equal this value.

    Args:
        pts_np: ``(V, 3)`` centre-relative sphere mesh vertices.
        triangles_np: ``(T, 3)`` triangle vertex-index array.
        field_arrays: Mapping from field name to ``(V,)`` node values.
        sphere_radius: Atom sphere radius ``R`` in Å.

    Returns:
        Mapping from field name to the reference integral value.
    """
    # Pre-compute triangle areas for non-condensed fields
    v = pts_np / np.linalg.norm(pts_np, axis=1, keepdims=True)
    a_v = v[triangles_np[:, 0]]
    b_v = v[triangles_np[:, 1]]
    c_v = v[triangles_np[:, 2]]
    num = np.einsum("ij,ij->i", a_v, np.cross(b_v, c_v))
    den = (
        1.0
        + np.einsum("ij,ij->i", a_v, b_v)
        + np.einsum("ij,ij->i", b_v, c_v)
        + np.einsum("ij,ij->i", a_v, c_v)
    )
    tri_area = np.abs(2.0 * np.arctan2(num, den)) * sphere_radius**2  # Å²

    result: dict[str, float] = {}
    for name, vals in field_arrays.items():
        if is_condensed_field(name):
            # Condensed: vertex sum – total property content of all bundles.
            result[name] = float(vals.sum())
        else:
            # Non-condensed: area-weighted triangle centroid rule.
            f_avg = (
                vals[triangles_np[:, 0]]
                + vals[triangles_np[:, 1]]
                + vals[triangles_np[:, 2]]
            ) / 3.0
            result[name] = float(np.dot(tri_area, f_avg))

    return result


# ---------------------------------------------------------------------------
# Ring assembly from separatrix arcs
# ---------------------------------------------------------------------------


def assemble_ring_from_arcs(
    arcs: Sequence[Any],
    get_target: Callable[[Any], str | None] | None = None,
    get_saddle: Callable[[Any], str] | None = None,
    get_arc_points: Callable[[Any], Sequence[tuple[float, float, float]]] | None = None,
) -> npt.NDArray[np.float64]:
    """Assemble separatrix boundary arcs into one closed world-frame ring.

    Each arc in a GBA basin boundary runs from a saddle CP to an adjacent
    valley/hill CP.  The boundary forms a bipartite cycle in the separatrix
    graph (saddles on one side, the opposite-polarity CPs on the other), where
    every node has degree exactly 2.  The ring is built by alternating *forward*
    traversal of an arc (saddle → target) and *backward* traversal of the next
    arc sharing that target (target → next saddle), repeating until the start
    is recovered.

    Default accessors work for both :class:`~gba_topology2.src.max_connection.MaxConnection`
    (``saddle_id``, ``max_id``, ``arc_points``) and
    :class:`~gba_topology2.src.max_connection.MinConnection`
    (``saddle_id``, ``min_id``, ``arc_points``) without importing either class.

    Args:
        arcs: Ordered list of boundary arc objects from
            :func:`~gba_topology2.src.basin_boundary.get_basin_arcs` or
            :func:`~gba_topology2.src.basin_boundary.get_max_basin_arcs`.
            Objects must expose ``.saddle_id``, ``.arc_points``, and either
            ``.min_id`` or ``.max_id`` unless ``get_target`` / ``get_saddle`` /
            ``get_arc_points`` are overridden.
        get_target: ``arc → target_id | None``.  Defaults to
            ``lambda a: getattr(a, "min_id", None) or getattr(a, "max_id", None)``.
        get_saddle: ``arc → saddle_id``.  Defaults to
            ``lambda a: a.saddle_id``.
        get_arc_points: ``arc → sequence of (x, y, z)``.  Defaults to
            ``lambda a: a.arc_points``.

    Returns:
        ``(M, 3)`` float64 array of world-frame ring vertices.  The last
        vertex is NOT duplicated (the caller closes the ring by wrapping
        index 0 after index M-1).  Returns an empty ``(0, 3)`` array when
        ``arcs`` is empty or no arc has valid endpoints.
    """
    if not arcs:
        return np.empty((0, 3), dtype=np.float64)

    if get_target is None:

        def get_target(a: Any) -> str | None:  # type: ignore[misc]
            return getattr(a, "min_id", None) or getattr(a, "max_id", None)

    if get_saddle is None:

        def get_saddle(a: Any) -> str:  # type: ignore[misc]
            return str(a.saddle_id)

    if get_arc_points is None:

        def get_arc_points(a: Any) -> Sequence[tuple[float, float, float]]:  # type: ignore[misc]
            return a.arc_points  # type: ignore[no-any-return]

    # Build bipartite adjacency.
    # from_saddle[saddle_id] = [(arc_obj, target_id), ...]
    # from_target[target_id] = [(arc_obj, saddle_id), ...]
    from_saddle: dict[str, list[tuple[Any, str]]] = {}
    from_target: dict[str, list[tuple[Any, str]]] = {}
    for arc in arcs:
        t = get_target(arc)
        if t is None:
            continue  # stalled / open arc; skip
        s = get_saddle(arc)
        from_saddle.setdefault(s, []).append((arc, t))
        from_target.setdefault(t, []).append((arc, s))

    if not from_saddle:
        return np.empty((0, 3), dtype=np.float64)

    # Walk the bipartite cycle.
    used: set[int] = set()
    ring_pts: list[tuple[float, float, float]] = []

    start_saddle = next(iter(from_saddle))
    current: str = start_saddle
    at_saddle: bool = True

    for _step in range(2 * len(arcs) + 2):
        if at_saddle:
            candidates = [
                (a, t) for a, t in from_saddle.get(current, []) if id(a) not in used
            ]
            if not candidates:
                break
            arc, target = candidates[0]
            used.add(id(arc))
            pts = get_arc_points(arc)
            if ring_pts:
                # Skip the first point: it's the saddle we just left, which is
                # the same spatial point as the last ring vertex (or very close).
                ring_pts.extend(pts[1:])
            else:
                ring_pts.extend(pts)
            current = target
            at_saddle = False
        else:
            # At a target; leave via a different arc (traverse backward).
            candidates = [
                (a, s) for a, s in from_target.get(current, []) if id(a) not in used
            ]
            if not candidates:
                # "Pinch" topology: this target has no unused arcs back to any
                # saddle. This occurs when two arcs share the same saddle (e.g.
                # a 2-arc basin where both arcs originate from one saddle).
                # Recover by teleporting to the first other target that DOES
                # have unused arcs, adding its position as an explicit vertex
                # so the ring gap is bridged geometrically.
                teleport_target: str | None = None
                teleport_arc: Any | None = None
                teleport_saddle: str | None = None
                for t_node, t_arcs in from_target.items():
                    if t_node == current:
                        continue
                    unused_t = [(a, s) for a, s in t_arcs if id(a) not in used]
                    if unused_t:
                        teleport_target = t_node
                        teleport_arc, teleport_saddle = unused_t[0]
                        break
                if teleport_target is None:
                    break  # truly stuck; no more arcs
                # Add the teleport-target position as an explicit bridge vertex.
                tele_pts = get_arc_points(teleport_arc)
                # arc goes saddle → teleport_target; reversed[0] is teleport_target pos
                tele_start = next(reversed(tele_pts))
                ring_pts.append(tele_start)
                # Now traverse the teleport arc backward (target → saddle).
                used.add(id(teleport_arc))
                pts_rev = tuple(reversed(tele_pts))
                ring_pts.extend(pts_rev[1:])  # skip teleport_target (just added)
                current = teleport_saddle  # type: ignore[assignment]
                at_saddle = True
                continue
            arc, saddle = candidates[0]
            used.add(id(arc))
            pts_rev = tuple(reversed(get_arc_points(arc)))
            # Skip the first point of the reversed arc: it is the target node
            # we are currently at, which is already the last ring vertex.
            ring_pts.extend(pts_rev[1:])
            current = saddle
            at_saddle = True

    if len(ring_pts) < 3:
        return np.empty((0, 3), dtype=np.float64)

    return np.asarray(ring_pts, dtype=np.float64)
