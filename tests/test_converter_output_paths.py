"""The converters must write beside the ``.plt``, not into the working directory.

Every tool that turns a ``.plt`` into VTK files used to build its default output
name from the input *stem* alone -- ``f"{base}_1d_zones.vtm"`` -- which is a
relative path, so the file landed in the directory the tool happened to be
launched from. Since the datasets live outside the checkout, that scattered one
set of generated files per working directory; the repo root is the evidence
(seven ``*_1d_zones.vtm``, six ``*_zone0.vti/.vts``, a stray
``ethene_metadata.txt``).

The tests below chdir into a temporary directory and assert two things: the
artifact appears next to the input, and the launch directory stays empty.
"""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import pytest

from BondalyzerParaView import (
    plt_1d_to_vtm,
    plt_gba_to_vtm,
    plt_zone0_to_vtk,
    trame_viewer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PLT = REPO_ROOT / "tests" / "fixtures" / "plt" / "ethene4_atom1_sphere.plt"


def encode_int_str(text: str) -> bytes:
    """Encode a TDV string: four bytes per character, NUL-terminated word."""
    encoded = text.encode("utf-32-le") + b"\x00\x00\x00\x00"
    return struct.pack("<I", len(text)) + encoded


def write_ordered_zone_plt(path: Path, nx: int = 3, ny: int = 2, nz: int = 2) -> Path:
    """Write a minimal Tecplot binary file holding one ORDERED volume zone.

    ``plt_zone0_to_vtk`` needs an ORDERED zone 0 with X/Y/Z; the committed
    fixture's zone 0 is an FETRIANGLE surface, so it cannot drive that test.
    The grid is axis-aligned and uniformly spaced, which is what makes the
    converter pick ``.vtr`` under ``grid_type="auto"``.

    Args:
        path: Destination file.
        nx: Points along I.
        ny: Points along J.
        nz: Points along K.

    Returns:
        The same ``path``, for chaining.
    """
    n = nx * ny * nz
    header = bytearray()
    header += b"#!TDV112"
    header += struct.pack("<I", 1)  # little-endian
    header += struct.pack("<I", 1)  # file type
    header += encode_int_str("synthetic volume")
    header += struct.pack("<I", 4)
    for name in ("X", "Y", "Z", "rho"):
        header += encode_int_str(name)

    header += struct.pack("<f", 299.0)
    header += encode_int_str("volume")
    header += struct.pack("<i", -1)  # parent zone
    header += struct.pack("<i", 0)  # strand id
    header += struct.pack("<d", 0.0)  # solution time
    header += struct.pack("<i", 0)  # color
    header += struct.pack("<i", 0)  # zone type: ORDERED
    header += struct.pack("<i", 0)  # var location: all nodal
    header += struct.pack("<i", 0)  # no user-defined face neighbours
    header += struct.pack("<i", 0)  # misc
    header += struct.pack("<iii", nx, ny, nz)
    header += struct.pack("<i", 0)  # end of zone aux data

    header += struct.pack("<f", 357.0)  # data section marker

    data = bytearray()
    data += struct.pack("<f", 299.0)
    data += struct.pack("<iiii", 1, 1, 1, 1)  # all Float32
    data += struct.pack("<i", 0)  # no passive variables
    data += struct.pack("<i", 0)  # no variable sharing
    data += struct.pack("<i", -1)  # no connectivity sharing
    for lo, hi in ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)):
        data += struct.pack("<dd", lo, hi)

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                xs.append(i / (nx - 1))
                ys.append(j / (ny - 1))
                zs.append(k / (nz - 1))
    assert len(xs) == n
    for arr in (xs, ys, zs, [x + y + z for x, y, z in zip(xs, ys, zs)]):
        data += struct.pack(f"<{len(arr)}f", *arr)

    path.write_bytes(bytes(header) + bytes(data))
    return path


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    """A directory standing in for ``../Data/PLT``, away from the launch dir."""
    directory = tmp_path / "Data" / "PLT"
    directory.mkdir(parents=True)
    return directory


@pytest.fixture()
def launch_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty working directory, chdir'd into; must stay empty."""
    directory = tmp_path / "launch"
    directory.mkdir()
    monkeypatch.chdir(directory)
    return directory


def _copy_fixture(dest_dir: Path, name: str = "Pd.plt") -> Path:
    dest = dest_dir / name
    dest.write_bytes(FIXTURE_PLT.read_bytes())
    return dest


# ---------------------------------------------------------------------------
# 1D skeleton -> .vtm
# ---------------------------------------------------------------------------


def test_1d_zones_land_beside_the_plt(data_dir: Path, launch_dir: Path) -> None:
    """The default output follows the dataset; the launch dir stays clean."""
    plt = _copy_fixture(data_dir)

    out = plt_1d_to_vtm.convert_1d_zones_to_vtm(str(plt))

    assert Path(out) == data_dir / "Pd_1d_zones.vtm"
    assert Path(out).is_file()
    assert list(launch_dir.iterdir()) == []


def test_1d_zones_explicit_output_still_wins(
    data_dir: Path, tmp_path: Path, launch_dir: Path
) -> None:
    """An explicit -o is honoured; only the default moved."""
    plt = _copy_fixture(data_dir)
    explicit = tmp_path / "custom_name.vtm"

    out = plt_1d_to_vtm.convert_1d_zones_to_vtm(str(plt), str(explicit))

    assert Path(out) == explicit
    assert explicit.is_file()


def test_1d_zones_relative_input_writes_next_to_it(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Launching from the data directory is unchanged: same directory in, out."""
    _copy_fixture(data_dir)
    monkeypatch.chdir(data_dir)

    out = plt_1d_to_vtm.convert_1d_zones_to_vtm("Pd.plt")

    assert Path(out) == data_dir / "Pd_1d_zones.vtm"


# ---------------------------------------------------------------------------
# Zone 0 volume -> .vtr / .vts
# ---------------------------------------------------------------------------


def test_zone0_grid_lands_beside_the_plt(data_dir: Path, launch_dir: Path) -> None:
    """The volume grid is written next to its source, extension chosen by auto.

    The synthetic grid is axis-aligned and uniformly spaced, so ``auto`` picks
    ``.vti``; pinning the extension shows the format selection is untouched and
    only the directory moved.
    """
    plt = write_ordered_zone_plt(data_dir / "Pd.plt")

    out = plt_zone0_to_vtk.convert_zone0_to_vtk(str(plt), grid_type="auto")

    assert Path(out) == data_dir / "Pd_zone0.vti"
    assert Path(out).is_file()
    assert list(launch_dir.iterdir()) == []


def test_gba_zone0_grid_lands_beside_the_plt(data_dir: Path, launch_dir: Path) -> None:
    """The engine used by trame_viewer places its volume grid the same way."""
    plt = write_ordered_zone_plt(data_dir / "Pd.plt")

    out = plt_gba_to_vtm.convert_zone0_to_vtk(str(plt), grid_type="auto")

    assert Path(out) == data_dir / "Pd_zone0.vti"
    assert Path(out).is_file()
    assert list(launch_dir.iterdir()) == []


def test_gba_zone0_respects_an_explicit_output(
    data_dir: Path, tmp_path: Path, launch_dir: Path
) -> None:
    """The explicit path is untouched by the default change."""
    plt = write_ordered_zone_plt(data_dir / "Pd.plt")
    explicit = tmp_path / "grid.vts"

    out = plt_gba_to_vtm.convert_zone0_to_vtk(str(plt), str(explicit), "structured")

    assert Path(out) == explicit
    assert explicit.is_file()


# ---------------------------------------------------------------------------
# GBA patches -> .vtm
# ---------------------------------------------------------------------------


def test_gba_patches_land_beside_the_plt(data_dir: Path, launch_dir: Path) -> None:
    """The sphere/patch extraction writes its .vtm beside the dataset."""
    plt = _copy_fixture(data_dir)

    out = plt_gba_to_vtm.convert_1d_zones_to_vtm(str(plt))
    _, meta = plt_gba_to_vtm.extract_gba_zones_from_plt(
        str(plt), output_vtm=str(data_dir / "patches.vtm")
    )

    assert Path(out) == data_dir / "Pd_1d_zones.vtm"
    assert len(meta) == 1
    assert (data_dir / "patches.vtm").is_file()
    assert list(launch_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def test_cli_default_writes_beside_the_plt(data_dir: Path, launch_dir: Path) -> None:
    """Running the script from an unrelated directory is the normal case.

    This also pins the import shim: a script launched as
    ``python BondalyzerParaView/plt_1d_to_vtm.py`` has this directory, not the
    repo root, on ``sys.path``.
    """
    plt = _copy_fixture(data_dir)

    result = subprocess.run(
        [sys.executable, "BondalyzerParaView/plt_1d_to_vtm.py", str(plt)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (data_dir / "Pd_1d_zones.vtm").is_file()
    assert list(launch_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# Secondary writers: SVG charts and the viewer's companion-.plt lookup
# ---------------------------------------------------------------------------


def test_pair_scale_svgs_land_beside_the_plt(data_dir: Path, launch_dir: Path) -> None:
    """``inspect_pair_scales.py --svg`` follows the dataset too.

    Run as a subprocess: the script is a CLI, and launching it by path is how
    it is documented to be used.
    """
    plt = _copy_fixture(data_dir)

    result = subprocess.run(
        [
            sys.executable,
            "gba_topology2/inspect_pair_scales.py",
            str(plt),
            "-a",
            "1",
            "--fields",
            "V",
            "--svg",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    svgs = sorted(p.name for p in data_dir.glob("*.svg"))
    assert svgs, result.stdout[-2000:]
    assert list(launch_dir.iterdir()) == []


def test_viewer_lookup_finds_the_sibling_plt(data_dir: Path, launch_dir: Path) -> None:
    """The viewer regenerates a .vtm from the .plt sitting next to it."""
    plt = _copy_fixture(data_dir)
    vtm = data_dir / "Pd_1d_zones.vtm"
    vtm.write_bytes(b"<VTKFile/>")

    assert trame_viewer.resolve_plt_for(str(vtm)) == str(plt)


def test_viewer_lookup_refuses_to_guess_a_dataset(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No companion means None -- not a dataset borrowed from the CWD.

    The lookup used to end with hardcoded fallbacks to ethene4.plt /
    ethene2.plt / ethene.plt in the working directory. Refreshing
    ``Pd_1d_zones.vtm`` could then convert a *different* dataset and write the
    result beside that one, which is how a viewer session silently ends up
    showing the wrong molecule.

    The stem names a dataset that exists in no directory, so the only way the
    old behaviour could pass is by picking up the CWD fallback.
    """
    (tmp_path / "ethene4.plt").write_bytes(b"#!TDV112")
    monkeypatch.chdir(tmp_path)
    vtm = data_dir / "ghost_dataset_1d_zones.vtm"
    vtm.write_bytes(b"<VTKFile/>")

    assert trame_viewer.resolve_plt_for(str(vtm)) is None
