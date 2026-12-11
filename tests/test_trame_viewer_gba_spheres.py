"""Tests for multi-atom GBA contours in ``BondalyzerParaView/trame_viewer.py``.

Covers the GBA atom-sphere registry pipeline introduced for the
"contours for all atoms" fix:

* ``resolve_sphere_field_array`` — parity-aware field resolution on a sphere mesh.
* ``compute_contour_levels`` — linear/geometric iso-values with historical floors.
* ``configure_atom_sphere_contours`` — per-atom flood/contour/wireframe setup.
* A synthetic two-atom Tecplot binary ``.plt`` (built in tmp_path, mirroring the
  zone layout ``plt_gba_to_vtm.extract_gba_zones_from_plt`` consumes) exercising
  the exact registry inputs for two different atoms (C and H).
* The Show Sphere Wireframe default (``state.gba_show_sphere_boundary = False``).

No ephemeral ``../Data`` is used: the .plt fixture is generated per test (AGENTS.md §0).
"""

from __future__ import annotations

import os
import struct
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from vtkmodules.vtkFiltersCore import vtkContourFilter
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkColorTransferFunction,
    vtkPolyDataMapper,
    vtkRenderer,
)

from BondalyzerParaView import trame_viewer as TV
from BondalyzerParaView.plt_gba_to_vtm import extract_gba_zones_from_plt

FIELD = "Electron Density"
FIELD_COND = "Electron Density (condensed)"


# ---------------------------------------------------------------------------
# Synthetic Tecplot binary .plt writer (two AtomSphereData FETRIANGLE zones)
# ---------------------------------------------------------------------------


def _int_str(value: str) -> bytes:
    """Tecplot binary string: one uint32 per char, terminated by 0."""
    return b"".join(struct.pack("<I", ord(c)) for c in value) + struct.pack("<I", 0)


def _octahedron(
    center: tuple[float, float, float], radius: float
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    cx, cy, cz = center
    pts = np.array(
        [
            [cx + radius, cy, cz],
            [cx - radius, cy, cz],
            [cx, cy + radius, cz],
            [cx, cy - radius, cz],
            [cx, cy, cz + radius],
            [cx, cy, cz - radius],
        ]
    )
    tris = [
        (1, 3, 5),
        (3, 2, 5),
        (2, 4, 5),
        (4, 1, 5),
        (3, 1, 6),
        (2, 3, 6),
        (4, 2, 6),
        (1, 4, 6),
    ]
    return pts, tris


def write_minimal_gba_plt(path: str) -> None:
    """Write a two-zone AtomSphereData .plt: C #1 at origin (r=0.75), H #2 at x=5 (r=0.6).

    Mirrors the binary layout parsed by ``plt_gba_to_vtm.parse_tecplot_header`` /
    ``parse_zone_data`` (FE zones, f64 variables, 1-based triangle connectivity)
    with the AUX keys the viewer registry consumes (ZoneType/AtomType/AtomNumber/SphereRadius).
    """
    zones = [
        ("Sphere(C1)", "C", "1", "0.75", (0.0, 0.0, 0.0), 0.75, 1.0, 0.5),
        ("Sphere(H2)", "H", "2", "0.6", (5.0, 0.0, 0.0), 0.6, 0.25, 0.1),
    ]
    var_names = ["X", "Y", "Z", FIELD, FIELD_COND]

    out = bytearray()
    out += b"#!TDV112"
    out += struct.pack("<I", 1)  # little endian
    out += struct.pack("<I", 1)  # FE file type
    out += _int_str("gba fixture")
    out += struct.pack("<I", len(var_names))
    for name in var_names:
        out += _int_str(name)

    zone_payload: list[
        tuple[np.ndarray, list[tuple[int, int, int]], np.ndarray, np.ndarray]
    ] = []
    for zname, atype, anum, srad, center, radius, dens, cond in zones:
        pts, tris = _octahedron(center, float(radius))
        density = dens + 0.01 * np.arange(6)
        condensed = cond + 0.02 * np.arange(6)
        zone_payload.append((pts, tris, density, condensed))
        out += struct.pack("<f", 299.0)
        out += _int_str(zname)
        out += struct.pack("<i", -1)  # parent zone
        out += struct.pack("<i", -1)  # strand
        out += struct.pack("<d", 0.0)  # solution time
        out += struct.pack("<i", 1)  # color
        out += struct.pack("<i", 2)  # FETRIANGLE
        out += struct.pack("<i", 0)  # nodal variables
        out += struct.pack("<i", 0)  # user defines
        out += struct.pack("<i", 1)  # misc
        out += struct.pack("<iiiii", 6, len(tris), 0, 0, 0)  # nodes, elems, extras
        aux = {
            "ZoneType": "AtomSphereData",
            "AtomType": atype,
            "AtomNumber": anum,
            "SphereRadius": srad,
            "FunctionName": FIELD,
        }
        for key, val in aux.items():
            out += (
                struct.pack("<i", 1)
                + _int_str(key)
                + struct.pack("<i", 0)
                + _int_str(val)
            )
        out += struct.pack("<i", 0)  # end aux data

    out += struct.pack("<f", 357.0)  # data section marker

    for pts, tris, density, condensed in zone_payload:
        out += struct.pack("<f", 299.0)
        out += struct.pack("<iiiii", 2, 2, 2, 2, 2)  # all f64
        out += struct.pack("<iii", 0, 0, 0)  # passive / sharing / conn sharing off
        arrays = [pts[:, 0], pts[:, 1], pts[:, 2], density, condensed]
        for arr in arrays:
            out += struct.pack("<dd", float(arr.min()), float(arr.max()))
        for arr in arrays:
            out += np.asarray(arr, dtype="<f8").tobytes()
        out += np.array([t for tri in tris for t in tri], dtype="<i4").tobytes()

    with open(path, "wb") as fh:
        fh.write(bytes(out))


def make_registry_entry(
    poly: Any, atom_type: str, atom_number: str, radius: float
) -> dict[str, Any]:
    """Build one registry entry mirroring populate_dataset_pipeline's AtomSphereData branch."""
    wire_mapper = vtkPolyDataMapper()
    wire_mapper.SetInputData(poly)
    wireframe = vtkActor()
    wireframe.SetMapper(wire_mapper)

    solid_mapper = vtkPolyDataMapper()
    solid_mapper.SetInputData(poly)
    solid = vtkActor()
    solid.SetMapper(solid_mapper)

    flood_mapper = vtkPolyDataMapper()
    flood_mapper.SetInputData(poly)
    flood = vtkActor()
    flood.SetMapper(flood_mapper)

    contour_filter = vtkContourFilter()
    contour_filter.SetInputData(poly)
    contour_mapper = vtkPolyDataMapper()
    contour_mapper.SetInputConnection(contour_filter.GetOutputPort())
    contour = vtkActor()
    contour.SetMapper(contour_mapper)

    nucleus = vtkActor()
    bounds = poly.GetBounds()
    center = [
        (bounds[0] + bounds[1]) * 0.5,
        (bounds[2] + bounds[3]) * 0.5,
        (bounds[4] + bounds[5]) * 0.5,
    ]
    return {
        "atom_id": f"{atom_type}{atom_number}",
        "atom_type": atom_type,
        "atom_number": atom_number,
        "poly": poly,
        "center": center,
        "radius": radius,
        "wireframe_actor": wireframe,
        "solid_actor": solid,
        "nucleus_actor": nucleus,
        "flood_mapper": flood_mapper,
        "flood_actor": flood,
        "contour_filter": contour_filter,
        "contour_actor": contour,
    }


def _colormap_stub(
    n: int, f_min: float, f_max: float, is_log: bool
) -> vtkColorTransferFunction:
    ctf = vtkColorTransferFunction()
    ctf.AddRGBPoint(f_min, 0.0, 0.0, 1.0)
    ctf.AddRGBPoint(f_max, 1.0, 1.0, 0.0)
    return ctf


# ---------------------------------------------------------------------------
# resolve_sphere_field_array
# ---------------------------------------------------------------------------


def test_resolve_field_exact_alias_and_missing(tmp_path: str) -> None:
    """Exact name resolves; a genuinely absent name returns None."""
    plt_path = os.path.join(str(tmp_path), "mini_gba.plt")
    write_minimal_gba_plt(plt_path)
    mb, meta = extract_gba_zones_from_plt(plt_path)
    poly = mb.GetBlock(meta[0]["block_index"])
    assert TV.resolve_sphere_field_array(poly, FIELD) == FIELD
    assert TV.resolve_sphere_field_array(poly, "No Such Field XYZ") is None


def test_resolve_field_condensed_parity(tmp_path: str) -> None:
    """A plain selection never resolves a (condensed) array and vice versa."""
    plt_path = os.path.join(str(tmp_path), "mini_gba.plt")
    write_minimal_gba_plt(plt_path)
    mb, meta = extract_gba_zones_from_plt(plt_path)
    poly = mb.GetBlock(meta[0]["block_index"])
    assert TV.resolve_sphere_field_array(poly, FIELD) == FIELD
    assert TV.resolve_sphere_field_array(poly, FIELD_COND) == FIELD_COND


def test_resolve_field_none_inputs() -> None:
    """Defensive: None poly returns None without touching VTK."""
    assert TV.resolve_sphere_field_array(None, FIELD) is None
    assert TV.resolve_sphere_field_array(_mini_poly(), "") is None


# ---------------------------------------------------------------------------
# compute_contour_levels
# ---------------------------------------------------------------------------


def test_compute_contour_levels_linear() -> None:
    levels = TV.compute_contour_levels(0.0, 1.0, 11, False)
    assert len(levels) == 11
    assert levels[0] == 0.0
    assert abs(levels[-1] - 1.0) < 1e-12
    assert all(abs((levels[i + 1] - levels[i]) - 0.1) < 1e-12 for i in range(10))


def test_compute_contour_levels_log() -> None:
    levels = TV.compute_contour_levels(1e-2, 1e2, 5, True)
    assert len(levels) == 5
    assert abs(levels[0] - 1e-2) < 1e-9
    assert abs(levels[-1] - 1e2) < 1e-6
    ratios = [levels[i + 1] / levels[i] for i in range(4)]
    assert all(abs(r - ratios[0]) < 1e-9 for r in ratios)


def test_compute_contour_levels_clamps_and_log_floors() -> None:
    """n_levels clamps to 2; log floor clamps min to 1e-4 and max to 10x min."""
    assert len(TV.compute_contour_levels(0.0, 1.0, 1, False)) == 2
    levels = TV.compute_contour_levels(-5.0, 1e-6, 3, True)
    assert levels[0] == pytest.approx(1e-4)
    assert levels[-1] == pytest.approx(1e-3)


# ---------------------------------------------------------------------------
# Extraction metadata feeding the registry + configure_atom_sphere_contours
# ---------------------------------------------------------------------------


@pytest.fixture()
def two_atom_spheres(tmp_path: str) -> list[dict[str, Any]]:
    """Registry-shaped entries for the synthetic C1/H2 spheres."""
    plt_path = os.path.join(str(tmp_path), "mini_gba.plt")
    write_minimal_gba_plt(plt_path)
    mb, meta = extract_gba_zones_from_plt(plt_path)
    assert [m["zone_type"] for m in meta] == ["AtomSphereData", "AtomSphereData"]
    assert (meta[0]["atom_type"], meta[0]["atom_number"]) == ("C", "1")
    assert (meta[1]["atom_type"], meta[1]["atom_number"]) == ("H", "2")
    assert meta[0]["aux"]["SphereRadius"] == "0.75"
    return [
        make_registry_entry(mb.GetBlock(meta[0]["block_index"]), "C", "1", 0.75),
        make_registry_entry(mb.GetBlock(meta[1]["block_index"]), "H", "2", 0.6),
    ]


def test_configure_atom_sphere_contours_all_atoms(
    two_atom_spheres: list[dict[str, Any]],
) -> None:
    """Every atom resolves the field on its own mesh with its OWN robust range."""
    ctf: Callable[[int, float, float, bool], Any] = _colormap_stub
    results = [
        TV.configure_atom_sphere_contours(s, FIELD, 15, False, True, True, False, ctf)
        for s in two_atom_spheres
    ]
    assert all(results)
    ranges = []
    for sphere in two_atom_spheres:
        assert sphere["contour_actor"].GetVisibility()
        assert sphere["flood_actor"].GetVisibility()
        assert sphere["solid_actor"].GetVisibility()
        assert not sphere["wireframe_actor"].GetVisibility()
        out = sphere["contour_filter"].GetOutput()
        assert out.GetNumberOfCells() > 0
        ranges.append(
            TV.get_robust_scalar_bounds(
                sphere["poly"].GetPointData().GetArray(FIELD), 2.0, 98.0
            )
        )
    # C ~1.0-1.05, H ~0.25-0.30: per-atom ranges are disjoint (H is NOT C's range)
    assert ranges[0][0] > ranges[1][1]


def test_configure_atom_sphere_contours_missing_field(
    two_atom_spheres: list[dict[str, Any]],
) -> None:
    """A field absent from every sphere disables flood/contour, keeps solid (+wireframe flag)."""
    ctf: Callable[[int, float, float, bool], Any] = _colormap_stub
    ok = TV.configure_atom_sphere_contours(
        two_atom_spheres[0], "No Such Field XYZ", 15, False, True, True, True, ctf
    )
    sphere = two_atom_spheres[0]
    assert ok is False
    assert not sphere["flood_actor"].GetVisibility()
    assert not sphere["contour_actor"].GetVisibility()
    assert sphere["solid_actor"].GetVisibility()
    assert sphere["wireframe_actor"].GetVisibility()


def test_clear_pipeline_dataset_resets_registry() -> None:
    """clear_pipeline_dataset empties the registry and nulls the legacy keys."""
    renderer = vtkRenderer()
    pipeline_data: dict[str, Any] = {
        "gba_atom_spheres": [
            make_registry_entry(_mini_poly(), "C", "1", 0.75),
            make_registry_entry(_mini_poly(), "H", "2", 0.6),
        ],
        "gba_sphere_actor": None,
        "gba_atom_contour_actor": None,
    }
    for sphere in pipeline_data["gba_atom_spheres"]:
        for key in (
            "wireframe_actor",
            "solid_actor",
            "nucleus_actor",
            "flood_actor",
            "contour_actor",
        ):
            renderer.AddActor(sphere[key])
    TV.clear_pipeline_dataset(pipeline_data, renderer)
    assert pipeline_data["gba_atom_spheres"] == []
    assert pipeline_data["gba_sphere_actor"] is None
    assert renderer.GetActors().GetNumberOfItems() == 0


def _mini_poly() -> Any:
    from vtkmodules.util import numpy_support
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    pts, tris = _octahedron((0.0, 0.0, 0.0), 1.0)
    poly = vtkPolyData()
    points = vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(pts, deep=1))
    poly.SetPoints(points)
    conn = np.array([[3, a - 1, b - 1, c - 1] for a, b, c in tris], dtype=np.int64)
    cells = vtkCellArray()
    cells.SetCells(
        len(tris), numpy_support.numpy_to_vtkIdTypeArray(conn.ravel(), deep=1)
    )
    poly.SetPolys(cells)
    return poly


# ---------------------------------------------------------------------------
# Show Sphere Wireframe default
# ---------------------------------------------------------------------------


def test_wireframe_default_off_in_server_state() -> None:
    """The app state initializes state.gba_show_sphere_boundary = False (default off)."""
    import inspect

    source = inspect.getsource(TV.run_trame_app)
    assert "state.gba_show_sphere_boundary = False" in source
    assert "state.gba_show_sphere_boundary = True" not in source
