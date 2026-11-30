"""Tests for the T41/RKF geometry reader."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from read_t41 import (
    T41Geometry,
    T41Grid,
    T41ReadError,
    format_geometry,
    format_json,
    main,
    parse_labels,
    read_geometry,
)


def _install_fake_plams(
    monkeypatch: pytest.MonkeyPatch, values: dict[str, object]
) -> None:
    """Install a ``scm.plams`` stub whose ``KFReader`` returns ``values``."""

    class FakeKFReader:
        """Minimal stand-in for AMS's KFReader."""

        def __init__(self, path: str) -> None:
            pass

        def read(self, section: str, variable: str) -> object:
            return values[variable]

    plams = ModuleType("scm.plams")
    plams.KFReader = FakeKFReader  # type: ignore[attr-defined]
    scm = ModuleType("scm")
    scm.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scm", scm)
    monkeypatch.setitem(sys.modules, "scm.plams", plams)


def test_parse_labels_from_padded_rkf_string() -> None:
    """PLAMS' concatenated fixed-width labels become individual symbols."""
    assert parse_labels("C".ljust(160) + "H".ljust(160), 2) == ("C", "H")


def test_parse_labels_accepts_sequence() -> None:
    """Reader versions returning a list of strings preserve each field."""
    assert parse_labels([" C ", "B\x00"], 2) == ("C", "B")


@pytest.mark.parametrize(
    ("value", "count", "message"),
    [
        ("C", 2, "unexpected length"),
        (["C"], 2, "expected 2"),
        (["C", ""], 2, "value 2 is empty"),
        ("C", 0, "positive integer"),
    ],
)
def test_parse_labels_rejects_malformed_values(
    value: object, count: int, message: str
) -> None:
    """Invalid counts and malformed/missing labels fail clearly."""
    with pytest.raises(T41ReadError, match=message):
        parse_labels(value, count)


def test_read_geometry_uses_ams_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader requests the canonical Geometry variables from KFReader."""
    file_path = tmp_path / "mini.t41"
    file_path.write_bytes(b"test")
    values: dict[str, object] = {
        "nnuc": 2,
        "labels": "C".ljust(160) + "B".ljust(160),
        "xyznuc": [0, 1, 2, 3, 4, 5],
        "unit of length": 1.0,
        "Start_point": [1.0, 2.0, 3.0],
        "nr of points x": 3,
        "nr of points y": 5,
        "nr of points z": 11,
        "x-vector": [0.5, 0.0, 0.0],
        "y-vector": [0.0, 0.3, 0.4],
        "z-vector": [0.0, 0.0, 0.1],
    }
    calls: list[tuple[str, str]] = []

    class FakeKFReader:
        """Minimal stand-in for AMS's KFReader."""

        def __init__(self, path: str) -> None:
            assert path == str(file_path)

        def read(self, section: str, variable: str) -> object:
            calls.append((section, variable))
            return values[variable]

    plams = ModuleType("scm.plams")
    plams.KFReader = FakeKFReader  # type: ignore[attr-defined]
    scm = ModuleType("scm")
    scm.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scm", scm)
    monkeypatch.setitem(sys.modules, "scm.plams", plams)

    geometry = read_geometry(file_path)

    assert geometry == T41Geometry(
        labels=("C", "B"),
        xyznuc=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
        unit_of_length=1.0,
        grid=T41Grid(
            origin=(1.0, 2.0, 3.0),
            point_counts=(3, 5, 11),
            step_vectors=((0.5, 0.0, 0.0), (0.0, 0.3, 0.4), (0.0, 0.0, 0.1)),
            side_lengths=(1.0, 2.0, 1.0),
        ),
    )
    assert calls == [
        ("Geometry", "nnuc"),
        ("Geometry", "labels"),
        ("Geometry", "xyznuc"),
        ("Geometry", "unit of length"),
        ("Grid", "Start_point"),
        ("Grid", "nr of points x"),
        ("Grid", "nr of points y"),
        ("Grid", "nr of points z"),
        ("Grid", "x-vector"),
        ("Grid", "y-vector"),
        ("Grid", "z-vector"),
    ]


def test_read_geometry_rejects_coordinate_count_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing coordinate value is not silently accepted."""
    file_path = tmp_path / "bad.t41"
    file_path.touch()
    values: dict[str, object] = {
        "nnuc": 1,
        "labels": "C".ljust(160),
        "xyznuc": [0.0, 1.0],
        "unit of length": 1.0,
    }

    class FakeKFReader:
        """Minimal stand-in for AMS's KFReader."""

        def __init__(self, path: str) -> None:
            pass

        def read(self, section: str, variable: str) -> object:
            return values[variable]

    plams = ModuleType("scm.plams")
    plams.KFReader = FakeKFReader  # type: ignore[attr-defined]
    scm = ModuleType("scm")
    scm.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scm", scm)
    monkeypatch.setitem(sys.modules, "scm.plams", plams)

    with pytest.raises(T41ReadError, match="xyznuc contains 2 values"):
        read_geometry(file_path)


def test_format_geometry_prints_labels_and_coordinate_triples() -> None:
    """The report exposes the requested records in atom order."""
    geometry = T41Geometry(
        labels=("C", "H"),
        xyznuc=(1.0, 2.0, 3.0, -1.0, -2.0, -3.0),
        unit_of_length=1.0,
        grid=T41Grid(
            origin=(0.1, 0.2, 0.3),
            point_counts=(5, 6, 7),
            step_vectors=((0.25, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 1.0)),
            side_lengths=(1.0, 2.5, 6.0),
        ),
    )

    text = format_geometry(geometry, "sample.t41")

    assert "Geometry/labels:" in text
    assert "Geometry/xyznuc" in text
    assert "  1     C" in text
    assert "  2     H" in text
    assert "     1.000000000" in text
    assert "    -3.000000000" in text
    assert "Grid (values as stored" in text
    assert "origin: (0.100000000, 0.200000000, 0.300000000)" in text
    assert "points: 5 x 6 x 7" in text
    assert "side lengths: x=1.000000000, y=2.500000000, z=6.000000000" in text


def test_format_json_emits_the_records_as_one_object() -> None:
    """The bridge contract keeps labels, flat coordinates and the unit."""
    geometry = T41Geometry(
        labels=("C", "H"),
        xyznuc=(1.0, 2.0, 3.0, -1.0, -2.0, -3.0),
        unit_of_length=1.0,
    )

    payload = json.loads(format_json(geometry, "sample.t41"))

    assert payload == {
        "labels": ["C", "H"],
        "nnuc": 2,
        "source": "sample.t41",
        "unit_of_length": 1.0,
        "xyznuc": [1.0, 2.0, 3.0, -1.0, -2.0, -3.0],
        "grid": None,
    }


def test_format_json_keeps_missing_unit_as_null() -> None:
    """A file without ``unit of length`` round-trips as JSON null."""
    geometry = T41Geometry(labels=("C",), xyznuc=(0.0, 0.0, 0.0), unit_of_length=None)

    payload = json.loads(format_json(geometry, "sample.t41"))

    assert payload["unit_of_length"] is None


def test_cli_json_flag_prints_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--json`` selects the machine-readable output."""
    file_path = tmp_path / "mini.t41"
    file_path.touch()
    _install_fake_plams(
        monkeypatch,
        {
            "nnuc": 2,
            "labels": "C".ljust(160) + "B".ljust(160),
            "xyznuc": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "unit of length": 1.0,
            "Start_point": [1.0, 2.0, 3.0],
            "nr of points x": 3,
            "nr of points y": 5,
            "nr of points z": 11,
            "x-vector": [0.5, 0.0, 0.0],
            "y-vector": [0.0, 0.3, 0.4],
            "z-vector": [0.0, 0.0, 0.1],
        },
    )

    assert main(["--json", str(file_path)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["nnuc"] == 2
    assert payload["labels"] == ["C", "B"]
    assert payload["xyznuc"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert payload["grid"] == {
        "origin": [1.0, 2.0, 3.0],
        "point_counts": [3, 5, 11],
        "step_vectors": [[0.5, 0.0, 0.0], [0.0, 0.3, 0.4], [0.0, 0.0, 0.1]],
        "side_lengths": [1.0, 2.0, 1.0],
    }


def test_cli_without_flag_keeps_text_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The documented default output stays the human-readable table."""
    file_path = tmp_path / "mini.t41"
    file_path.touch()
    _install_fake_plams(
        monkeypatch,
        {
            "nnuc": 1,
            "labels": "C".ljust(160),
            "xyznuc": [0.0, 0.0, 0.0],
            "unit of length": 1.0,
        },
    )

    assert main([str(file_path)]) == 0

    captured = capsys.readouterr()
    assert captured.out.startswith("File: ")
    assert "Geometry/labels:" in captured.out
    with pytest.raises(json.JSONDecodeError):
        json.loads(captured.out)


def test_cli_reports_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    """A missing path is a concise user-facing error with a failing status."""
    assert main(["does-not-exist.t41"]) == 1
    captured = capsys.readouterr()
    assert "read_t41: error:" in captured.err
    assert "does not exist" in captured.err
    assert not captured.out
