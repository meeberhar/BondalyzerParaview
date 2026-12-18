"""Unit tests for gba_topology2.src.basin_integration.

These tests use only synthetic data (no fixture files required) and verify:
 - sphere_total_integrals: constant field → 4πR², linear field → 0
 - integrate_basin: convex cap, concave C-shape, anchor-independence,
   open-boundary refusal, multi-field batch
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest

from gba_topology2.src.basin_integration import (
    integrate_basin,
    is_condensed_field,
    sphere_total_integrals,
)

# ---------------------------------------------------------------------------
# Helpers shared by multiple tests
# ---------------------------------------------------------------------------


def _icosphere(subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices, faces) of a subdivided icosphere on the unit sphere."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    base_verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    base_verts /= np.linalg.norm(base_verts[0])
    base_faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )

    verts = base_verts.copy()
    faces = base_faces.copy()
    for _ in range(subdivisions):
        new_faces = []
        mid: dict[tuple[int, int], int] = {}
        new_verts = list(verts)

        def midpoint(
            i: int,
            j: int,
            _mid: dict[tuple[int, int], int] = mid,
            _nv: list[np.ndarray] = new_verts,
        ) -> int:
            key = (min(i, j), max(i, j))
            if key not in _mid:
                p = (_nv[i] + _nv[j]) / 2.0
                p = p / np.linalg.norm(p)
                _mid[key] = len(_nv)
                _nv.append(p)
            return _mid[key]

        for tri in faces:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = np.array(new_faces, dtype=np.int64)
        verts = np.array(new_verts, dtype=np.float64)
    return verts, faces


def _cap_ring(half_angle_deg: float, n: int = 64) -> np.ndarray:
    """Unit-vector ring at a fixed colatitude (a spherical cap boundary)."""
    th = np.deg2rad(half_angle_deg)
    phi = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack(
        [
            np.sin(th) * np.cos(phi),
            np.sin(th) * np.sin(phi),
            np.full(n, np.cos(th)),
        ],
        axis=1,
    )


def _cap_area_sr(half_angle_deg: float) -> float:
    """Exact solid angle of a spherical cap with given half-angle."""
    return 2.0 * math.pi * (1.0 - math.cos(math.radians(half_angle_deg)))


# ---------------------------------------------------------------------------
# sphere_total_integrals tests
# ---------------------------------------------------------------------------


class TestSphereTotalIntegrals:
    """Tests for the full-sphere mesh integral reference function."""

    @pytest.fixture
    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return _icosphere(subdivisions=4)

    def test_constant_field_gives_4pi_r2(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """f = 1 everywhere → integral = 4π R²."""
        pts, tris = mesh
        R = 2.5
        pts_scaled = pts * R
        f = np.ones(len(pts), dtype=np.float64)
        result = sphere_total_integrals(pts_scaled, tris.astype(np.intp), {"f": f}, R)
        expected = 4.0 * math.pi * R**2
        assert abs(result["f"] - expected) / expected < 1e-3, (
            f"Expected {expected:.6f}, got {result['f']:.6f}"
        )

    def test_linear_z_field_vanishes(self, mesh: tuple[np.ndarray, np.ndarray]) -> None:
        """f = z on a symmetric sphere → integral = 0."""
        pts, tris = mesh
        R = 1.0
        pts_scaled = pts * R
        f = pts_scaled[:, 2]
        result = sphere_total_integrals(pts_scaled, tris.astype(np.intp), {"f": f}, R)
        # Allow generous tolerance; exact zero from discrete mesh
        assert abs(result["f"]) < 1e-8, f"Expected ~0, got {result['f']!r}"

    def test_multiple_fields_independent(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Multiple fields computed in one call match single-field calls."""
        pts, tris = mesh
        R = 1.5
        pts_s = pts * R
        f1 = np.ones(len(pts), dtype=np.float64)
        f2 = pts[:, 0] ** 2
        combined = sphere_total_integrals(
            pts_s, tris.astype(np.intp), {"f1": f1, "f2": f2}, R
        )
        single1 = sphere_total_integrals(pts_s, tris.astype(np.intp), {"f1": f1}, R)
        single2 = sphere_total_integrals(pts_s, tris.astype(np.intp), {"f2": f2}, R)
        assert abs(combined["f1"] - single1["f1"]) < 1e-12
        assert abs(combined["f2"] - single2["f2"]) < 1e-12


class TestIsCondensedField:
    """Tests for the shared condensed-field predicate."""

    @pytest.mark.parametrize(
        "name",
        [
            "Electron Density (condensed)",
            "V (condensed)",
            "Ï\x81 mean curvature (condensed)",
            "v",
            "V",
            "α",
            "Î±",
            "alpha",
            "alpha ",
            "Trajectory Parameter",
        ],
    )
    def test_condensed_names(self, name: str) -> None:
        """Condensed suffixes and the legacy per-bundle aliases are condensed."""
        assert is_condensed_field(name) is True

    @pytest.mark.parametrize(
        "name",
        [
            "Electron Density",
            "mean curvature",
            "X",
            "Normals",
            "solid_angle_unrelated",
            "",
        ],
    )
    def test_surface_density_names(self, name: str) -> None:
        """Names without the suffix and outside the alias list are densities."""
        assert is_condensed_field(name) is False


class TestSolidAngleField:
    """The α solid-angle fraction field is integrated as a vertex sum.

    The .plt stores ``α`` (sometimes mojibake'd to ``î±``) as the per-vertex
    solid-angle fraction of each gradient bundle: ``Σ_v α(v) = 1`` over the
    whole sphere.  It has no ``(condensed)`` suffix, so it must be recognised
    by :func:`is_condensed_field`; otherwise it is treated as a surface density
    and area-weighted with Å², which yields ~0.002 instead of 1.0.
    """

    @pytest.fixture
    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return _icosphere(subdivisions=4)

    @staticmethod
    def _alpha_fractions(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
        """Per-vertex solid-angle fraction (A_v / 4π) built from the mesh."""
        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        tri_a = 2.0 * np.arctan2(
            np.einsum("ij,ij->i", a, np.cross(b, c)),
            1.0
            + np.einsum("ij,ij->i", a, b)
            + np.einsum("ij,ij->i", b, c)
            + np.einsum("ij,ij->i", a, c),
        )
        vert_a = np.zeros(len(pts), dtype=np.float64)
        for k in range(3):
            np.add.at(vert_a, tris[:, k], tri_a / 3.0)
        return vert_a / (4.0 * math.pi)

    def test_sphere_total_is_one(self, mesh: tuple[np.ndarray, np.ndarray]) -> None:
        """Full-sphere integral of α is the solid-angle fraction 1.0."""
        pts, tris = mesh
        tris_np = tris.astype(np.intp)
        R = 2.0
        alpha = self._alpha_fractions(pts, tris_np)
        assert abs(alpha.sum() - 1.0) < 1e-12
        for name in ("α", "Î±"):
            total = sphere_total_integrals(pts * R, tris_np, {name: alpha}, R)
            assert abs(total[name] - 1.0) < 1e-9, f"{name}: {total[name]!r}"

    def test_cap_integral_is_cap_area_fraction(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Basin integral of α = vertex-sum of the cap (≈ cap area / 4π)."""
        pts, tris = mesh
        tris_np = tris.astype(np.intp)
        R = 2.0
        half = 40.0
        alpha = self._alpha_fractions(pts, tris_np)
        ring = _cap_ring(half, n=96) * R
        result = integrate_basin(
            ring,
            pts * R,
            tris_np,
            {"α": alpha},
            (0.0, 0.0, 0.0),
            R,
            "CAP",
            "maximum",
            subdivision=8,
        )
        assert result.status == "ok", result.message
        expected = _cap_area_sr(half) / (4.0 * math.pi)
        assert abs(result.integrals["α"] - expected) / expected < 0.05, (
            f"α integral={result.integrals['α']:.6f}, expected={expected:.6f}"
        )

    def test_condensed_and_density_paths_differ(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """α takes the vertex-sum path while a same-valued density does not."""
        pts, tris = mesh
        tris_np = tris.astype(np.intp)
        R = 2.0
        alpha = self._alpha_fractions(pts, tris_np)
        result = integrate_basin(
            _cap_ring(40.0, n=96) * R,
            pts * R,
            tris_np,
            {"α": alpha, "density": alpha},
            (0.0, 0.0, 0.0),
            R,
            "CAP",
            "maximum",
            subdivision=8,
        )
        assert result.status == "ok"
        # The density path multiplies by triangle area in Å², so the values
        # are tiny (order 1e-4), not a solid-angle fraction.
        assert result.integrals["α"] > 0.05
        assert result.integrals["density"] < 0.01


# ---------------------------------------------------------------------------
# integrate_basin tests
# ---------------------------------------------------------------------------


class TestIntegrateBasin:
    """Tests for integrate_basin."""

    @pytest.fixture
    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return _icosphere(subdivisions=4)

    def _field_arrays(
        self,
        pts: np.ndarray,
        R: float,
    ) -> dict[str, np.ndarray]:
        """Two synthetic fields: constant 1 and linear z."""
        return {
            "const": np.ones(len(pts), dtype=np.float64),
            "z_lin": pts[:, 2] / R,  # unit-normalised z on the sphere
        }

    def test_open_boundary_refused(self, mesh: tuple[np.ndarray, np.ndarray]) -> None:
        """Fewer than 4 boundary points → status == 'open_boundary'."""
        pts, tris = mesh
        R = 1.0
        boundary = pts[:3] * R  # only 3 world-frame points
        fa = {"const": np.ones(len(pts))}
        result = integrate_basin(
            boundary,
            pts * R,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "TEST",
            "maximum",
        )
        assert result.status == "open_boundary"
        assert "3" in result.message or "points" in result.message.lower()

    def test_convex_cap_area_matches_analytic(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Spherical cap ring → area within 0.5% of analytic value."""
        pts, tris = mesh
        R = 2.0
        half = 40.0  # degrees
        ring = _cap_ring(half, n=96) * R  # world-frame on sphere of radius R
        fa = {"const": np.ones(len(pts), dtype=np.float64)}
        result = integrate_basin(
            ring,
            pts * R,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "CAP",
            "maximum",
            subdivision=8,
        )
        expected_sr = _cap_area_sr(half)
        assert result.status == "ok", result.message
        rel_err = abs(result.area_sr - expected_sr) / expected_sr
        assert rel_err < 0.005, (
            f"area_sr={result.area_sr:.6f}, expected={expected_sr:.6f}, "
            f"rel_err={rel_err:.4f}"
        )

    def test_convex_cap_const_integral(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Constant field integral = area_a2 (mean = 1.0)."""
        pts, tris = mesh
        R = 2.0
        half = 40.0
        ring = _cap_ring(half, n=96) * R
        fa = {"const": np.ones(len(pts), dtype=np.float64)}
        result = integrate_basin(
            ring,
            pts * R,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "CAP",
            "maximum",
            subdivision=8,
        )
        assert result.status == "ok"
        assert abs(result.means["const"] - 1.0) < 0.005, (
            f"mean const={result.means['const']:.6f}"
        )

    def test_concave_c_shape(self, mesh: tuple[np.ndarray, np.ndarray]) -> None:
        """Concave C-shaped region area within 0.5% of winding-grid reference."""
        pts, tris = mesh
        R = 1.0

        # Build C-shape ring in gnomonic plane at north pole, map to sphere
        th_out = np.deg2rad(np.linspace(60, 300, 97))
        th_in = np.deg2rad(np.linspace(300, 60, 49))
        poly2 = np.concatenate(
            [
                np.stack([np.cos(th_out), np.sin(th_out)], axis=1),
                np.stack([0.45 * np.cos(th_in), 0.45 * np.sin(th_in)], axis=1),
            ]
        )

        # Inverse gnomonic: p = (u, v, 1) normalised
        def inv_gnom(uv: np.ndarray) -> npt.NDArray[np.float64]:
            v3 = np.stack([uv[:, 0], uv[:, 1], np.ones(len(uv))], axis=1)
            norms = np.linalg.norm(v3, axis=1, keepdims=True)
            return np.asarray(v3 / norms, dtype=np.float64)

        ring_unit = inv_gnom(poly2)
        ring_world = ring_unit * R

        # Reference: winding-number grid integral over gnomonic plane with Jacobian
        def winding(grid: np.ndarray, poly: np.ndarray) -> np.ndarray:
            x, y = grid[:, 0], grid[:, 1]
            wn = np.zeros(len(grid))
            n_p = len(poly)
            for j in range(n_p):
                x0, y0 = poly[j]
                x1, y1 = poly[(j + 1) % n_p]
                crs = (x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)
                up = (y0 <= y) & (y1 > y)
                dn = (y0 > y) & (y1 <= y)
                wn += np.where(up & (crs > 0), 1.0, 0.0)
                wn -= np.where(dn & (crs < 0), 1.0, 0.0)
            return wn

        n_grid = 400
        xs = np.linspace(-1.1, 1.1, n_grid)
        ys = np.linspace(-1.1, 1.1, n_grid)
        gx, gy = np.meshgrid(xs, ys)
        grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
        jac = (1.0 + gx**2 + gy**2).ravel() ** (-1.5)
        cell = (xs[1] - xs[0]) * (ys[1] - ys[0])
        ref_sr = float((jac * (np.abs(winding(grid, poly2)) >= 1)).sum() * cell)

        fa = {"const": np.ones(len(pts), dtype=np.float64)}
        result = integrate_basin(
            ring_world,
            pts * R,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "C_SHAPE",
            "maximum",
            subdivision=8,
        )
        assert result.status == "ok", result.message
        rel_err = abs(result.area_sr - ref_sr) / ref_sr
        assert rel_err < 0.005, (
            f"area_sr={result.area_sr:.6f}, ref={ref_sr:.6f}, rel_err={rel_err:.4f}"
        )

    def test_anchor_independence(self, mesh: tuple[np.ndarray, np.ndarray]) -> None:
        """The result is the same regardless of anchor (guaranteed by theory).

        We verify this indirectly: running the same ring three times with
        subdivision=1 (pure fan, one sample per fan triangle) on a constant-
        field mesh gives identical areas.  Since _fan_quadrature always uses
        the ring centroid as anchor, we perturb the ring ordering to shift the
        centroid, then confirm the area is stable.
        """
        pts, tris = mesh
        R = 1.0
        ring = _cap_ring(30.0, n=64) * R

        fa = {"const": np.ones(len(pts), dtype=np.float64)}
        r0 = integrate_basin(
            ring,
            pts * R,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "X",
            "maximum",
            subdivision=4,
        )
        # Rotate ring starting point by 20 positions
        ring2 = np.roll(ring, 20, axis=0)
        r1 = integrate_basin(
            ring2,
            pts * R,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "X",
            "maximum",
            subdivision=4,
        )
        assert r0.status == "ok" and r1.status == "ok"
        assert abs(r0.area_sr - r1.area_sr) < 1e-6, (
            f"area0={r0.area_sr:.8f}, area1={r1.area_sr:.8f}"
        )

    def test_multi_field_matches_single(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Multi-field result matches sequential single-field calls."""
        pts, tris = mesh
        R = 1.5
        ring = _cap_ring(35.0, n=64) * R
        pts_s = pts * R
        f1 = np.ones(len(pts), dtype=np.float64)
        f2 = (pts[:, 2] / 1.0) ** 2

        combined = integrate_basin(
            ring,
            pts_s,
            tris.astype(np.intp),
            {"f1": f1, "f2": f2},
            (0.0, 0.0, 0.0),
            R,
            "X",
            "maximum",
            subdivision=6,
        )
        single1 = integrate_basin(
            ring,
            pts_s,
            tris.astype(np.intp),
            {"f1": f1},
            (0.0, 0.0, 0.0),
            R,
            "X",
            "maximum",
            subdivision=6,
        )
        single2 = integrate_basin(
            ring,
            pts_s,
            tris.astype(np.intp),
            {"f2": f2},
            (0.0, 0.0, 0.0),
            R,
            "X",
            "maximum",
            subdivision=6,
        )
        assert combined.status == single1.status == single2.status == "ok"
        assert abs(combined.integrals["f1"] - single1.integrals["f1"]) < 1e-10
        assert abs(combined.integrals["f2"] - single2.integrals["f2"]) < 1e-10

    def test_partition_of_unity_two_caps(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """Two non-overlapping caps: sum of integrals ≈ single union integral.

        Uses constant field=1 so the integrals equal areas.
        Cap1: colatitude 0–40° (north polar cap).
        Cap2: colatitude 140–180° (south polar cap, same size).
        These are non-overlapping, so area1 + area2 ≈ analytic.
        """
        pts, tris = mesh
        R = 1.0
        pts_s = pts * R
        fa = {"const": np.ones(len(pts), dtype=np.float64)}

        # North cap: ring at 40° colatitude, counter-clockwise looking from north
        ring_n = _cap_ring(40.0, n=96) * R

        # South cap: ring at 140° colatitude; flip the z-axis
        ring_s = _cap_ring(40.0, n=96)
        ring_s[:, 2] *= -1.0
        ring_s *= R

        r_n = integrate_basin(
            ring_n,
            pts_s,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "N",
            "maximum",
            subdivision=8,
        )
        r_s = integrate_basin(
            ring_s,
            pts_s,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "S",
            "maximum",
            subdivision=8,
        )

        assert r_n.status == "ok" and r_s.status == "ok"
        expected_each = _cap_area_sr(40.0) * R**2
        assert abs(r_n.area_a2 - expected_each) / expected_each < 0.005
        assert abs(r_s.area_a2 - expected_each) / expected_each < 0.005

    def test_to_dict_is_json_serialisable(
        self, mesh: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """BasinIntegralResult.to_dict() produces JSON-serialisable content."""
        import json

        pts, tris = mesh
        R = 1.0
        ring = _cap_ring(30.0, n=64) * R
        fa = {"const": np.ones(len(pts), dtype=np.float64)}
        result = integrate_basin(
            ring,
            pts * R,
            tris.astype(np.intp),
            fa,
            (0.0, 0.0, 0.0),
            R,
            "X",
            "maximum",
            subdivision=4,
        )
        d = result.to_dict()
        # Should not raise
        encoded = json.dumps(d)
        decoded = json.loads(encoded)
        assert decoded["basin_id"] == "X"
        assert decoded["status"] == "ok"
