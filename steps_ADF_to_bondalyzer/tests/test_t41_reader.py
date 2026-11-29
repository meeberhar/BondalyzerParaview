"""Tests for the T41/RKF geometry reader."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest
from read_t41 import (
    T41Geometry,
    T41ReadError,
    format_geometry,
    main,
    parse_labels,
    read_geometry,
)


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
    )
    assert calls == [
        ("Geometry", "nnuc"),
        ("Geometry", "labels"),
        ("Geometry", "xyznuc"),
        ("Geometry", "unit of length"),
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
    )

    text = format_geometry(geometry, "sample.t41")

    assert "Geometry/labels:" in text
    assert "Geometry/xyznuc" in text
    assert "  1     C" in text
    assert "  2     H" in text
    assert "     1.000000000" in text
    assert "    -3.000000000" in text


def test_cli_reports_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    """A missing path is a concise user-facing error with a failing status."""
    assert main(["does-not-exist.t41"]) == 1
    captured = capsys.readouterr()
    assert "read_t41: error:" in captured.err
    assert "does not exist" in captured.err
    assert not captured.out
