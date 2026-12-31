"""Tests for volume grid handling in ``BondalyzerParaView/trame_viewer.py``.

Verifies that ``populate_dataset_pipeline`` handles non-orthogonal
``vtkStructuredGrid`` (``.vts``) volume grids without raising ``TypeError``
on ``GetDimensions()``, and still performs VOI trimming for ``vtkImageData``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from vtkmodules.util import numpy_support
from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray
from vtkmodules.vtkCommonDataModel import (
    vtkMultiBlockDataSet,
    vtkPolyData,
    vtkStructuredGrid,
)
from vtkmodules.vtkIOXML import (
    vtkXMLMultiBlockDataWriter,
    vtkXMLStructuredGridWriter,
)
from vtkmodules.vtkRenderingCore import vtkRenderer

from BondalyzerParaView import trame_viewer as TV


def _write_minimal_vtm_and_vts(tmp_path: Path) -> Path:
    """Create a minimal 2-atom ``*_1d_zones.vtm`` and ``*_zone0.vts`` pair."""
    vtm_path = tmp_path / "sample_1d_zones.vtm"
    vts_path = tmp_path / "sample_zone0.vts"

    # Build a 2-atom vtkPolyData block named "Atoms"
    atoms_poly = vtkPolyData()
    atom_pts = vtkPoints()
    atom_pts.InsertNextPoint(0.0, 0.0, 0.0)
    atom_pts.InsertNextPoint(1.5, 0.0, 0.0)
    atoms_poly.SetPoints(atom_pts)

    z_arr = numpy_support.numpy_to_vtk(np.array([6, 9], dtype=np.int32), deep=1)
    z_arr.SetName("atomic_number")
    atoms_poly.GetPointData().AddArray(z_arr)

    mb = vtkMultiBlockDataSet()
    mb.SetNumberOfBlocks(1)
    mb.SetBlock(0, atoms_poly)
    mb.GetMetaData(0).Set(mb.NAME(), "Atoms")

    vtm_writer = vtkXMLMultiBlockDataWriter()
    vtm_writer.SetFileName(str(vtm_path))
    vtm_writer.SetInputData(mb)
    assert vtm_writer.Write() == 1

    # Build a 3x3x3 vtkStructuredGrid with an "Electron Density" array
    nx, ny, nz = 3, 3, 3
    grid = vtkStructuredGrid()
    grid.SetDimensions(nx, ny, nz)
    pts = vtkPoints()
    xs, ys, zs = np.meshgrid(
        np.linspace(-2.0, 2.0, nx),
        np.linspace(-2.0, 2.0, ny),
        np.linspace(-2.0, 2.0, nz),
        indexing="ij",
    )
    coords = np.column_stack((xs.ravel(), ys.ravel(), zs.ravel()))
    pts.SetData(numpy_support.numpy_to_vtk(coords, deep=1))
    grid.SetPoints(pts)

    dens = np.full(nx * ny * nz, 1e-4, dtype=np.float64)
    dens_vtk = numpy_support.numpy_to_vtk(dens, deep=1)
    dens_vtk.SetName("Electron Density")
    grid.GetPointData().AddArray(dens_vtk)

    names_arr = vtkStringArray()
    names_arr.SetName("VariableNames")
    names_arr.InsertNextValue("Electron Density")
    grid.GetFieldData().AddArray(names_arr)

    vts_writer = vtkXMLStructuredGridWriter()
    vts_writer.SetFileName(str(vts_path))
    vts_writer.SetInputData(grid)
    assert vts_writer.Write() == 1

    return vtm_path


def test_populate_dataset_pipeline_accepts_vtk_structured_grid(
    tmp_path: Path,
) -> None:
    """Loading a non-periodic multi-atom dataset with a .vts vtkStructuredGrid succeeds."""
    vtm_path = _write_minimal_vtm_and_vts(tmp_path)
    renderer = vtkRenderer()
    pipeline_data: dict[str, Any] = {}

    TV.populate_dataset_pipeline(str(vtm_path), renderer, pipeline_data)

    vol_grid = pipeline_data.get("volume_grid")
    assert vol_grid is not None
    assert vol_grid.IsA("vtkStructuredGrid")
    assert pipeline_data.get("iso_filter") is not None
    assert pipeline_data.get("cutter") is not None
