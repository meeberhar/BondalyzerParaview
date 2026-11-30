"""Tests for the BoxViewer T41 bridge (boxviewer.t41_bridge).

The AMS reader is never invoked: every test injects a fake command runner, so
the suite runs on a machine without AMS installed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from boxviewer import t41_bridge
from boxviewer.t41_bridge import (
    CACHE_SUFFIX,
    READ_T41_SCRIPT,
    T41Atoms,
    T41BridgeError,
    cache_path,
    load_t41,
    parse_t41_json,
    read_cache,
    read_t41_json,
    resolve_amspython,
)

PAYLOAD = {
    "source": "sample.t41",
    "nnuc": 2,
    "labels": ["C", "B"],
    "xyznuc": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
    "unit_of_length": 1.0,
}


def _payload_text() -> str:
    """Return valid reader stdout."""
    return json.dumps(PAYLOAD)


@pytest.fixture
def t41_file(tmp_path: Path) -> Path:
    """A placeholder TAPE41 whose contents the fake runner ignores."""
    path = tmp_path / "sample.t41"
    path.write_bytes(b"rkf-placeholder")
    return path


class RecordingRunner:
    """A command runner that returns fixed stdout and records each command."""

    def __init__(self, stdout: str) -> None:
        self.stdout = stdout
        self.commands: list[list[str]] = []

    def __call__(self, command: Sequence[str]) -> str:
        self.commands.append(list(command))
        return self.stdout


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the developer's AMS environment from the interpreter lookup."""
    monkeypatch.delenv("AMSPYTHON", raising=False)
    monkeypatch.delenv("AMSBIN", raising=False)
    # The macOS bundle scan is the last candidate; point it at an empty dir.
    monkeypatch.setattr(t41_bridge, "APPLICATIONS_DIR", Path("/nonexistent-ams"))


def test_resolve_amspython_prefers_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AMSPYTHON wins over AMSBIN."""
    executable = tmp_path / "amspython"
    executable.write_text("#!/bin/sh\n")
    amsbin = tmp_path / "bin"
    amsbin.mkdir()
    (amsbin / "amspython").write_text("#!/bin/sh\n")
    monkeypatch.setenv("AMSPYTHON", str(executable))
    monkeypatch.setenv("AMSBIN", str(amsbin))

    assert resolve_amspython() == executable


def test_resolve_amspython_uses_amsbin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an override, $AMSBIN/amspython is used."""
    amsbin = tmp_path / "bin"
    amsbin.mkdir()
    executable = amsbin / "amspython"
    executable.write_text("#!/bin/sh\n")
    monkeypatch.setenv("AMSBIN", str(amsbin))

    assert resolve_amspython() == executable


def test_resolve_amspython_reports_searched_paths(tmp_path: Path) -> None:
    """A machine without AMS gets an actionable message."""
    with pytest.raises(T41BridgeError, match="could not find the AMS Python"):
        resolve_amspython()


def test_resolve_amspython_skips_missing_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An AMSPYTHON pointing at nothing falls through to AMSBIN."""
    amsbin = tmp_path / "bin"
    amsbin.mkdir()
    executable = amsbin / "amspython"
    executable.write_text("#!/bin/sh\n")
    monkeypatch.setenv("AMSPYTHON", str(tmp_path / "absent-python"))
    monkeypatch.setenv("AMSBIN", str(amsbin))

    assert resolve_amspython() == executable


def test_read_t41_json_builds_geometry(t41_file: Path, tmp_path: Path) -> None:
    """The reader JSON becomes labels, flat coordinates and the unit."""
    runner = RecordingRunner(_payload_text())
    interpreter = tmp_path / "amspython"

    geometry = read_t41_json(t41_file, runner=runner, interpreter=interpreter)

    assert geometry.labels == ("C", "B")
    assert geometry.xyznuc == (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    assert geometry.unit_of_length == 1.0
    assert geometry.source == t41_file
    assert not geometry.from_cache
    assert len(geometry) == 2
    assert geometry.xyz(2) == (3.0, 4.0, 5.0)
    assert runner.commands == [
        [str(interpreter), str(READ_T41_SCRIPT), "--json", str(t41_file)]
    ]


def test_xyz_rejects_out_of_range_index(t41_file: Path) -> None:
    """Atom indices are 1-based and bounded."""
    geometry = T41Atoms(("C",), (0.0, 0.0, 0.0), 1.0, t41_file)
    with pytest.raises(IndexError):
        geometry.xyz(2)
    with pytest.raises(IndexError):
        geometry.xyz(0)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("[]", "not a JSON object"),
        ({"labels": [], "xyznuc": [], "unit_of_length": 1.0}, "no labels"),
        (
            {"labels": ["C", ""], "xyznuc": [0] * 6, "unit_of_length": 1.0},
            "empty label",
        ),
        ({"labels": ["C"], "xyznuc": [0, 1], "unit_of_length": 1.0}, "for 1 labels"),
        ({"labels": ["C"], "xyznuc": "abc", "unit_of_length": 1.0}, "no coordinates"),
        (
            {"labels": ["C"], "xyznuc": [0, 1, "x"], "unit_of_length": 1.0},
            "non-numeric coordinate",
        ),
        (
            {"labels": ["C"], "xyznuc": [0, 1, 2], "unit_of_length": "a"},
            "non-numeric unit",
        ),
    ],
)
def test_parse_t41_json_rejects_malformed_payloads(
    payload: object, message: str, t41_file: Path
) -> None:
    """Every malformed reader response fails with a specific reason."""
    with pytest.raises(T41BridgeError, match=message):
        parse_t41_json(payload, t41_file)


def test_parse_t41_json_accepts_missing_unit(t41_file: Path) -> None:
    """A file without ``unit of length`` is readable with unit ``None``."""
    geometry = parse_t41_json(
        {"labels": ["C"], "xyznuc": [0.0, 0.0, 0.0], "unit_of_length": None}, t41_file
    )
    assert geometry.unit_of_length is None


def test_read_t41_json_reports_invalid_json(t41_file: Path, tmp_path: Path) -> None:
    """Non-JSON stdout (e.g. a reader banner) is reported, not swallowed."""
    runner = RecordingRunner("not json at all")

    with pytest.raises(T41BridgeError, match="not valid JSON"):
        read_t41_json(t41_file, runner=runner, interpreter=tmp_path / "amspython")


def test_load_t41_writes_sidecar_cache(t41_file: Path, tmp_path: Path) -> None:
    """A cold read runs the reader once and caches the result."""
    runner = RecordingRunner(_payload_text())
    interpreter = tmp_path / "amspython"

    first = load_t41(t41_file, runner=runner, interpreter=interpreter)
    assert not first.from_cache
    assert cache_path(t41_file).is_file()

    second = load_t41(t41_file, runner=runner, interpreter=interpreter)
    assert second.from_cache
    assert second.labels == first.labels
    assert second.xyznuc == first.xyznuc
    assert len(runner.commands) == 1


def test_load_t41_ignores_cache_after_file_changes(
    t41_file: Path, tmp_path: Path
) -> None:
    """A regenerated TAPE41 invalidates the sidecar by size/mtime."""
    runner = RecordingRunner(_payload_text())
    interpreter = tmp_path / "amspython"
    load_t41(t41_file, runner=runner, interpreter=interpreter)

    t41_file.write_bytes(b"a-larger-regenerated-tape41")

    fresh = load_t41(t41_file, runner=runner, interpreter=interpreter)
    assert not fresh.from_cache
    assert len(runner.commands) == 2


def test_load_t41_ignores_malformed_cache(t41_file: Path, tmp_path: Path) -> None:
    """A corrupt sidecar never blocks a read."""
    sidecar = cache_path(t41_file)
    sidecar.write_text("{not json", encoding="utf-8")
    runner = RecordingRunner(_payload_text())

    geometry = load_t41(t41_file, runner=runner, interpreter=tmp_path / "amspython")

    assert geometry.labels == ("C", "B")
    assert len(runner.commands) == 1


def test_load_t41_ignores_cache_with_other_schema(t41_file: Path) -> None:
    """A sidecar from an older format is not trusted."""
    sidecar = cache_path(t41_file)
    sidecar.write_text(
        json.dumps({"schema": "other", "geometry": PAYLOAD}), encoding="utf-8"
    )

    assert read_cache(t41_file) is None


def test_load_t41_can_bypass_cache(t41_file: Path, tmp_path: Path) -> None:
    """``use_cache=False`` always re-reads the file."""
    runner = RecordingRunner(_payload_text())
    interpreter = tmp_path / "amspython"
    load_t41(t41_file, runner=runner, interpreter=interpreter)

    load_t41(t41_file, runner=runner, interpreter=interpreter, use_cache=False)

    assert len(runner.commands) == 2


def test_load_t41_reports_missing_file(tmp_path: Path) -> None:
    """A missing path is a user-facing bridge error."""
    with pytest.raises(T41BridgeError, match="does not exist"):
        load_t41(tmp_path / "absent.t41", runner=RecordingRunner("{}"))


def test_cache_path_uses_sidecar_suffix(t41_file: Path) -> None:
    """The sidecar sits beside the file with the documented suffix."""
    assert cache_path(t41_file).name == f"sample.t41{CACHE_SUFFIX}"
    assert cache_path(t41_file).parent == t41_file.parent


GRID = {
    "origin": [0.0566917837387731] * 3,
    "point_counts": [271, 256, 109],
    "step_vectors": [
        [0.05690175330817597, 0.0, 0.0],
        [0.0, 0.056914104459317306, 0.0],
        [0.0, 0.0, 0.057216707662280264],
    ],
    "side_lengths": [15.3634734, 14.51309664, 6.17940443],
}


def _grid_payload_text() -> str:
    """Return reader stdout that includes the Arwen mesh records."""
    return json.dumps({**PAYLOAD, "grid": GRID})


def test_parse_t41_json_reads_grid(t41_file: Path) -> None:
    """The mesh records survive the JSON hand-off from the reader."""
    atoms = parse_t41_json({**PAYLOAD, "grid": GRID}, t41_file)
    assert atoms.grid is not None
    assert atoms.grid.point_counts == (271, 256, 109)
    assert atoms.grid.origin == (0.0566917837387731,) * 3
    assert atoms.grid.step_vectors[0] == (0.05690175330817597, 0.0, 0.0)
    assert atoms.grid.side_lengths[0] == pytest.approx(15.3634734)


def test_parse_t41_json_grid_absent_is_none(t41_file: Path) -> None:
    """A file without a Grid section yields no grid, not an error."""
    assert parse_t41_json(PAYLOAD, t41_file).grid is None
    assert parse_t41_json({**PAYLOAD, "grid": None}, t41_file).grid is None


@pytest.mark.parametrize(
    "grid",
    [
        "not-a-record",
        {},
        {**GRID, "origin": [1.0, 2.0]},
        {**GRID, "origin": ["a", "b", "c"]},
        {**GRID, "point_counts": [271, 0, 109]},
        {**GRID, "point_counts": [271, 256]},
        {**GRID, "point_counts": [271.5, 256, 109]},
        {**GRID, "step_vectors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        {**GRID, "side_lengths": [1.0, 1.0, "x"]},
    ],
)
def test_parse_t41_json_rejects_malformed_grid(t41_file: Path, grid: object) -> None:
    """A present-but-broken grid is reported rather than silently ignored."""
    with pytest.raises(T41BridgeError, match="grid"):
        parse_t41_json({**PAYLOAD, "grid": grid}, t41_file)


def test_load_t41_caches_grid(t41_file: Path, tmp_path: Path) -> None:
    """The mesh round-trips through the sidecar cache."""
    runner = RecordingRunner(_grid_payload_text())
    interpreter = tmp_path / "amspython"

    fresh = load_t41(t41_file, runner=runner, interpreter=interpreter)
    cached = load_t41(t41_file, runner=runner, interpreter=interpreter)

    assert fresh.grid is not None and fresh.grid.point_counts == (271, 256, 109)
    assert cached.from_cache
    assert cached.grid == fresh.grid
    assert len(runner.commands) == 1


def test_load_t41_ignores_schema_v1_cache(t41_file: Path, tmp_path: Path) -> None:
    """A v1 sidecar has no grid, so it must not be served."""
    sidecar = cache_path(t41_file)
    info = t41_file.stat()
    sidecar.write_text(
        json.dumps(
            {
                "schema": "boxviewer-t41-v1",
                "signature": [int(info.st_size), int(info.st_mtime)],
                "geometry": {
                    "source": str(t41_file),
                    "nnuc": 2,
                    "labels": ["C", "B"],
                    "xyznuc": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    "unit_of_length": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )

    runner = RecordingRunner(_grid_payload_text())
    atoms = load_t41(t41_file, runner=runner, interpreter=tmp_path / "amspython")

    assert len(runner.commands) == 1
    assert atoms.grid is not None
