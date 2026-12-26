"""Tests for generation of BoxViewer Densf run scripts."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from boxviewer.densf_run import write_densf_run


def _make_template(tmp_path: Path) -> Path:
    """Write a synthetic 12-line densf template (the real ``Examp_Densf.run``
    is operator-supplied ADF data and must not be a test dependency)."""
    template = tmp_path / "template.run"
    lines = [f"template line {index}\n" for index in range(1, 13)]
    template.write_text("".join(lines), encoding="utf-8")
    return template


def test_write_densf_run_replaces_grid_lines_and_preserves_template(
    tmp_path: Path,
) -> None:
    """Only template lines 7–11 change and use current grid/vector data."""
    template_path = _make_template(tmp_path)
    template = template_path.read_text(encoding="utf-8").splitlines(keepends=True)
    output = write_densf_run(
        template_path,
        tmp_path / "out",
        (1.5, -2.0, 0.25),
        0.1,
        (101, 41, 23),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )

    written = output.read_text(encoding="utf-8").splitlines(keepends=True)
    assert output == tmp_path / "out" / "densf.run"
    assert os.access(output, os.X_OK) == os.access(template_path, os.X_OK)
    assert written[:6] == template[:6]
    assert written[6:11] == [
        " 1.5 -2 0.25\n",
        "101 41 23\n",
        " 1 0 0 10.1\n",
        " 0 1 0 4.1\n",
        " 0 0 1 2.3\n",
    ]
    assert written[11:] == template[11:]


def test_write_densf_run_uses_first_available_numbered_name(
    tmp_path: Path,
) -> None:
    """Existing output files are preserved and the next suffix is selected."""
    (tmp_path / "densf.run").write_text("keep base", encoding="utf-8")
    (tmp_path / "densf_1.run").write_text("keep first", encoding="utf-8")

    output = write_densf_run(
        _make_template(tmp_path),
        tmp_path,
        (0.0, 0.0, 0.0),
        0.1,
        (100, 100, 100),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )

    assert output == tmp_path / "densf_2.run"
    assert (tmp_path / "densf.run").read_text(encoding="utf-8") == "keep base"
    assert (tmp_path / "densf_1.run").read_text(encoding="utf-8") == "keep first"


@pytest.mark.parametrize(
    ("origin", "spacing", "grid_points", "vectors", "message"),
    [
        ((0, 0), 0.1, (10, 10, 10), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "origin"),
        (
            (0, 0, float("nan")),
            0.1,
            (10, 10, 10),
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            "origin",
        ),
        ((0, 0, 0), 0.0, (10, 10, 10), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "spacing"),
        ((0, 0, 0), 0.1, (10, 10), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "grid points"),
        ((0, 0, 0), 0.1, (10, 10, 10), ((1, 0, 0), (0, 1, 0)), "directions"),
    ],
)
def test_write_densf_run_rejects_invalid_grid_data(
    tmp_path: Path,
    origin: tuple[float, ...],
    spacing: float,
    grid_points: tuple[int, ...],
    vectors: tuple[tuple[int, ...], ...],
    message: str,
) -> None:
    """Invalid origin, spacing, point counts, and vectors are rejected."""
    with pytest.raises(ValueError, match=message):
        write_densf_run(
            _make_template(tmp_path),
            tmp_path,
            origin,
            spacing,
            grid_points,
            vectors,
        )


def test_write_densf_run_rejects_short_template(tmp_path: Path) -> None:
    """A template missing any requested replacement lines fails explicitly."""
    template = tmp_path / "short.run"
    template.write_text("one\ntwo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="eleven lines"):
        write_densf_run(
            template,
            tmp_path,
            (0, 0, 0),
            0.1,
            (10, 10, 10),
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
