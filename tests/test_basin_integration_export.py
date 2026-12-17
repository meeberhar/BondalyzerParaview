"""Unit tests for gba_topology2.src.basin_integration_export.

Covers the CSV export of basin field integrations:
 - path derivation beside the .plt (base name and counter names)
 - header / row construction with full-precision float formatting
 - append-when-header-matches, create-when-missing-or-empty, and the
   counter fallback when the existing header differs
 - unicode pretty field names round-tripping through the CSV
"""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path

import pytest

from gba_topology2.src.basin_integration_export import (
    ATOMIC_BASIN_NAME,
    FOCUS_COLUMNS,
    BasinIntegrationRow,
    basin_integration_csv_header,
    basin_integration_csv_line,
    basin_integration_csv_path,
    basin_integration_csv_rows,
    write_basin_integration_csv,
)

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


class TestCsvPath:
    """basin_integration_csv_path()."""

    def test_base_path_beside_plt(self, tmp_path: Path) -> None:
        plt = tmp_path / "arwen.t41_-_SCF_Density_gbd.plt"
        path = basin_integration_csv_path(plt)
        assert path == str(
            tmp_path / "arwen.t41_-_SCF_Density_gbd_Basin_Integrations.csv"
        )

    def test_dotted_stem_is_preserved(self, tmp_path: Path) -> None:
        plt = tmp_path / "Pd_06_10K.plt"
        assert basin_integration_csv_path(plt).endswith(
            "Pd_06_10K_Basin_Integrations.csv"
        )

    def test_counter_names(self, tmp_path: Path) -> None:
        plt = tmp_path / "x.plt"
        assert basin_integration_csv_path(plt, counter=1).endswith(
            "x_Basin_Integrations.csv"
        )
        assert basin_integration_csv_path(plt, counter=2).endswith(
            "x_Basin_Integrations_2.csv"
        )
        assert basin_integration_csv_path(plt, counter=3).endswith(
            "x_Basin_Integrations_3.csv"
        )


# ---------------------------------------------------------------------------
# Header / rows
# ---------------------------------------------------------------------------


class TestHeaderAndRows:
    """basin_integration_csv_header() and basin_integration_csv_rows()."""

    def test_header_is_focus_columns_then_pretty_names(self) -> None:
        header = basin_integration_csv_header(["Electron Density (ρ)", "V"])
        assert header == [*FOCUS_COLUMNS, "Electron Density (ρ)", "V"]
        assert header[:5] == [
            "Atom Name",
            "Basin Name",
            "Focus X Pos.",
            "Focus Y Pos.",
            "Focus Z Pos.",
        ]

    def test_atomic_basin_row_first_with_sphere_centre_focus(self) -> None:
        rows = basin_integration_csv_rows(
            atom_name="C9",
            sphere_center=(1.0, -2.0, 3.5),
            field_names=["ED", "V"],
            sphere_integrals={"ED": 4.883, "V": -0.25},
            basins=[
                BasinIntegrationRow(
                    "E-MAX_MC7", (0.25, 0.5, -0.75), {"ED": 1.7867, "V": 0.1}
                )
            ],
        )
        assert len(rows) == 2
        atomic = rows[0]
        assert atomic[0] == "C9"
        assert atomic[1] == ATOMIC_BASIN_NAME == "Atomic Basin"
        assert [float(c) for c in atomic[2:5]] == [1.0, -2.0, 3.5]
        assert [float(c) for c in atomic[5:]] == [4.883, -0.25]
        basin = rows[1]
        assert basin[0] == "C9"
        assert basin[1] == "E-MAX_MC7"
        assert [float(c) for c in basin[2:5]] == [0.25, 0.5, -0.75]
        assert [float(c) for c in basin[5:]] == [1.7867, 0.1]

    def test_values_use_full_repr_precision(self) -> None:
        third = 1.0 / 3.0
        rows = basin_integration_csv_rows(
            atom_name="C9",
            sphere_center=(0.0, 0.0, 0.0),
            field_names=["ED"],
            sphere_integrals={"ED": math.pi},
            basins=[BasinIntegrationRow("MIN_793", (0.0, 0.0, 0.0), {"ED": third})],
        )
        assert rows[0][5] == repr(math.pi)
        assert rows[1][5] == repr(third)
        assert rows[1][5] != f"{third:.6f}"

    def test_missing_integral_renders_nan(self) -> None:
        rows = basin_integration_csv_rows(
            atom_name="C9",
            sphere_center=(0.0, 0.0, 0.0),
            field_names=["ED", "V"],
            sphere_integrals={"ED": 1.0},
            basins=[BasinIntegrationRow("B", (0.0, 0.0, 0.0), {"ED": 1.0})],
        )
        assert rows[0][6] == "nan"

    def test_line_quoting_for_commas(self) -> None:
        line = basin_integration_csv_line(["C9", "A, B", "1.0"])
        assert line == 'C9,"A, B",1.0'


# ---------------------------------------------------------------------------
# write_basin_integration_csv: create / append / counter fallback
# ---------------------------------------------------------------------------


def _write(
    plt: Path,
    *,
    field_names: list[str] | None = None,
    pretty: dict[str, str] | None = None,
    basins: list[BasinIntegrationRow] | None = None,
) -> str:
    """Call write_basin_integration_csv with simple defaults."""
    fields = field_names if field_names is not None else ["ED"]
    return write_basin_integration_csv(
        plt_path=plt,
        atom_name="C9",
        sphere_center=(0.0, 0.0, 0.0),
        field_names=fields,
        pretty_names=pretty if pretty is not None else {"ED": "Electron Density (ρ)"},
        sphere_integrals={fields[0]: 4.5},
        basins=basins
        if basins is not None
        else [BasinIntegrationRow("MIN_793", (0.1, 0.2, 0.3), {fields[0]: 0.5})],
    )


class TestWriteAppend:
    """write_basin_integration_csv() file lifecycle."""

    def test_creates_file_with_header_and_rows(self, tmp_path: Path) -> None:
        plt = tmp_path / "ds.plt"
        path = _write(plt)
        assert path.endswith("ds_Basin_Integrations.csv")
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        assert (
            lines[0]
            == "Atom Name,Basin Name,Focus X Pos.,Focus Y Pos.,Focus Z Pos.,Electron Density (ρ)"
        )
        assert len(lines) == 3  # header + atomic + basin
        assert lines[1].startswith("C9,Atomic Basin,")
        assert lines[2].startswith("C9,MIN_793,")

    def test_second_write_appends_without_second_header(self, tmp_path: Path) -> None:
        plt = tmp_path / "ds.plt"
        first = _write(plt)
        second = _write(plt)
        assert first == second
        lines = Path(first).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 5
        assert sum(1 for line in lines if line.startswith("Atom Name")) == 1

    def test_empty_file_gets_header_and_rows(self, tmp_path: Path) -> None:
        plt = tmp_path / "ds.plt"
        target = tmp_path / "ds_Basin_Integrations.csv"
        target.write_text("", encoding="utf-8")
        path = _write(plt)
        assert path == str(target)
        lines = target.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        assert lines[0].startswith("Atom Name,")

    def test_mismatched_header_creates_counter_file(self, tmp_path: Path) -> None:
        plt = tmp_path / "ds.plt"
        base = _write(plt, field_names=["ED"])
        other = _write(plt, field_names=["ED", "V"], pretty={"ED": "ED", "V": "V"})
        assert base != other
        assert other.endswith("ds_Basin_Integrations_2.csv")
        # original untouched
        assert len(Path(base).read_text(encoding="utf-8").splitlines()) == 3
        assert len(Path(other).read_text(encoding="utf-8").splitlines()) == 3
        # writing the same (second) header again appends to _2
        again = _write(plt, field_names=["ED", "V"], pretty={"ED": "ED", "V": "V"})
        assert again == other
        assert len(Path(other).read_text(encoding="utf-8").splitlines()) == 5

    def test_third_distinct_header_uses_3(self, tmp_path: Path) -> None:
        plt = tmp_path / "ds.plt"
        _write(plt, field_names=["ED"])
        _write(plt, field_names=["ED", "V"], pretty={"ED": "ED", "V": "V"})
        third = _write(
            plt,
            field_names=["ED", "V", "L"],
            pretty={"ED": "ED", "V": "V", "L": "L"},
        )
        assert third.endswith("ds_Basin_Integrations_3.csv")

    def test_unicode_pretty_names_round_trip(self, tmp_path: Path) -> None:
        plt = tmp_path / "ds.plt"
        path = _write(
            plt,
            field_names=["ED", "A"],
            pretty={"ED": "Electron Density (ρ)", "A": "α"},
        )
        with open(path, encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows[0][5:] == ["Electron Density (ρ)", "α"]
        assert len(rows) == 3

    def test_unwritable_directory_raises(self, tmp_path: Path) -> None:
        plt = tmp_path / "nope" / "ds.plt"
        with pytest.raises(OSError):
            _write(plt)


# ---------------------------------------------------------------------------
# Viewer wiring (AST source guards -- the trame app cannot run headless here)
# ---------------------------------------------------------------------------

SPHERE_VIEWER = (
    Path(__file__).resolve().parents[1] / "gba_topology2" / "src" / "sphere_viewer.py"
)


def _viewer_source() -> str:
    return SPHERE_VIEWER.read_text(encoding="utf-8")


def _viewer_node(name: str) -> ast.FunctionDef:
    for node in ast.walk(ast.parse(_viewer_source())):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined in {SPHERE_VIEWER.name}")


def _viewer_body(name: str) -> str:
    segment = ast.get_source_segment(_viewer_source(), _viewer_node(name))
    assert segment is not None, name
    return segment


def _viewer_calls(name: str) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(_viewer_node(name)):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                out.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                out.add(node.func.attr)
    return out


class TestViewerWiring:
    def test_export_handler_is_registered_on_the_controller(self) -> None:
        src = _viewer_source()
        assert '@ctrl.add("export_basin_integrations")' in src
        assert "def export_basin_integrations()" in src

    def test_export_handler_uses_the_shared_csv_module(self) -> None:
        calls = _viewer_calls("export_basin_integrations")
        assert "write_basin_integration_csv" in calls
        assert "sphere_total_integrals" in calls
        assert "integrate_basin" in calls
        assert "assemble_ring_from_arcs" in calls

    def test_export_handler_fills_both_caches_without_painting(self) -> None:
        """The export needs every maximum and minimum basin, and must not draw
        or clear anything on the way."""
        calls = _viewer_calls("export_basin_integrations")
        assert "_ensure_maximum_basins" in calls
        assert "_ensure_minimum_basins" in calls
        assert "compute_and_show_max_basin" not in calls
        assert "compute_and_show_basin" not in calls

    def test_export_button_sits_in_the_basin_integration_card(self) -> None:
        src = _viewer_source()
        assert "Export Integration Data" in src
        assert "ctrl.export_basin_integrations" in src
        # The card is where the Integrate toggle lives; the button must follow
        # it in source order (below it in the card's layout).
        assert src.index("Export Integration Data") > src.index(
            "Integrate Fields For Selected"
        )

    def test_export_reports_its_path_and_error_in_state(self) -> None:
        body = _viewer_body("export_basin_integrations")
        assert "basin_integration_export_path" in body
        assert "basin_integration_export_error" in body
        assert "sphere_total_integrals" in body

    def test_compute_painters_go_through_the_ensure_helpers(self) -> None:
        for painter, ensure in (
            ("compute_and_show_basin", "_ensure_minimum_basins"),
            ("compute_and_show_max_basin", "_ensure_maximum_basins"),
        ):
            assert ensure in _viewer_calls(painter), painter
