"""Tests for :mod:`boxmaker.report` and the ``BoxMaker.py`` command line."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from boxmaker.atoms import parse_atom_list
from boxmaker.box import compute_box
from boxmaker.cli import main
from boxmaker.report import (
    DEFAULT_BOX_SUFFIX,
    box_file_text,
    default_box_path,
    format_number,
    summary_text,
    write_box_file,
)
from boxmaker.runfile import parse_runfile
from boxmaker.setupfile import parse_setup_text

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
SETUP_TEXT = "atom list = 1-4\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\npad = 1.0\n"


@pytest.fixture
def fitted(mini_deck: Path) -> tuple:
    """Geometry, setup, selection and box for the mini deck."""
    geometry = parse_runfile(mini_deck)
    setup = parse_setup_text(SETUP_TEXT, source=mini_deck.with_name("densfsetup"))
    selection = parse_atom_list(setup.atom_list, geometry)
    box = compute_box(selection.atoms, setup.v1, setup.v2, setup.v3, pad=setup.pad)
    return geometry, setup, selection, box


# --------------------------------------------------------------------- formatting


def test_format_number_is_fixed_width() -> None:
    """Numbers use eight decimals, so output is stable and diffable."""
    assert format_number(1.5) == "1.50000000"
    assert format_number(-2.0) == "-2.00000000"


def test_format_number_normalises_negative_zero() -> None:
    """``-0.0`` is written as ``0.0`` so files compare equal."""
    assert format_number(-0.0) == "0.00000000"
    assert format_number(-1e-15) == "0.00000000"


# ------------------------------------------------------------------- box file


def test_box_file_text_layout(fitted: tuple) -> None:
    """The file has an ORIGIN line and one direction+length line per axis."""
    _, _, _, box = fitted
    text = box_file_text(box)
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    assert len(lines) == 4
    assert lines[0].startswith("ORIGIN")
    origin_tokens = lines[0].split()[1:]
    assert [float(token) for token in origin_tokens] == [-2.0, -2.0, -1.0]
    values = [float(token) for token in lines[1].split()]
    assert values[:3] == [1.0, 0.0, 0.0]
    assert values[3] == pytest.approx(4.0)
    # Mini deck extrema: x -1..1, y -1..2, z 0..2, each padded on both sides.
    assert [float(row.split()[3]) for row in lines[1:]] == pytest.approx(
        [4.0, 5.0, 4.0]
    )
    assert [row.split()[:3] for row in lines[2:]] == [
        ["0.00000000", "1.00000000", "0.00000000"],
        ["0.00000000", "0.00000000", "1.00000000"],
    ]


def test_box_file_text_includes_comment(fitted: tuple) -> None:
    """A header comment is the first line when supplied."""
    _, _, _, box = fitted
    text = box_file_text(box, comment="from mini.deck")
    assert text.splitlines()[0] == "# from mini.deck"


def test_box_file_text_ends_with_newline(fitted: tuple) -> None:
    """POSIX-friendly trailing newline."""
    _, _, _, box = fitted
    assert box_file_text(box).endswith("\n")


def test_box_file_is_deterministic(fitted: tuple) -> None:
    """The same inputs produce byte-identical text."""
    _, _, _, box = fitted
    assert box_file_text(box) == box_file_text(box)


def test_default_box_path_uses_run_stem(mini_deck: Path) -> None:
    """The default name sits beside the ``.run`` file as ``<stem>_box.grid``."""
    geometry = parse_runfile(mini_deck)
    path = default_box_path(geometry)
    assert path.parent == mini_deck.parent
    assert path.name == f"mini_box{DEFAULT_BOX_SUFFIX}"


def test_write_box_file_creates_parents(fitted: tuple, tmp_path: Path) -> None:
    """Parent directories are created on demand."""
    geometry, setup, selection, box = fitted
    destination = tmp_path / "deep" / "nested" / "box.grid"
    written = write_box_file(box, destination, geometry, setup, selection)
    assert written == destination
    text = destination.read_text(encoding="utf-8")
    assert "ORIGIN" in text
    assert "atom list = 1-4" in text
    assert "pad = 1.00000000" in text


# --------------------------------------------------------------------- summary


def test_summary_reports_every_quantity(fitted: tuple, tmp_path: Path) -> None:
    """The stdout report names the inputs, subset, extrema, origin and lengths."""
    geometry, setup, selection, box = fitted
    text = summary_text(geometry, setup, selection, box, tmp_path / "box.grid")
    for needle in (
        "mini.deck",
        "atoms in file : 4",
        "subset        : 4 atoms",
        "x1min",
        "x1max",
        "pad           : 1.00000000",
        "origin (native xyz)",
        "length along v1",
        "length along v2",
        "length along v3",
        "box file",
    ):
        assert needle in text, needle
    # No stray character-joined lists from the vector formatter.
    assert "[ , -" not in text
    assert "-2.00000000, -2.00000000, -1.00000000" in text


def test_summary_lists_subset_atoms(fitted: tuple, tmp_path: Path) -> None:
    """Each selected atom appears with its index, symbol and coordinates."""
    geometry, setup, selection, box = fitted
    text = summary_text(geometry, setup, selection, box, tmp_path / "b.grid")
    assert "O3" in text
    assert "2.00000000" in text


def test_summary_reports_handedness(fitted: tuple, tmp_path: Path) -> None:
    """The frame handedness is stated."""
    geometry, setup, selection, box = fitted
    text = summary_text(geometry, setup, selection, box, tmp_path / "b.grid")
    assert "handedness   : right" in text


# -------------------------------------------------------------------------- cli


def test_cli_writes_file_and_prints(
    mini_deck: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A normal run exits 0, prints the summary, and writes the box file."""
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(SETUP_TEXT, encoding="utf-8")
    out = tmp_path / "box.grid"
    code = main([str(mini_deck), str(setup_path), "--output", str(out)])
    assert code == 0
    captured = capsys.readouterr()
    assert "origin (native xyz)" in captured.out
    assert out.is_file()
    assert "ORIGIN" in out.read_text(encoding="utf-8")


def test_cli_default_output_path(mini_deck: Path, tmp_path: Path) -> None:
    """Without ``--output`` the file lands next to the ``.run`` as ``_box.grid``."""
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(SETUP_TEXT, encoding="utf-8")
    assert main([str(mini_deck), str(setup_path)]) == 0
    assert (mini_deck.parent / "mini_box.grid").is_file()


def test_cli_output_key_in_setup_is_used(mini_deck: Path, tmp_path: Path) -> None:
    """The ``output`` key of the setup file is honoured."""
    target = tmp_path / "from_setup.grid"
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(SETUP_TEXT + f"output = {target}\n", encoding="utf-8")
    assert main([str(mini_deck), str(setup_path)]) == 0
    assert target.is_file()


def test_cli_output_flag_beats_setup_key(mini_deck: Path, tmp_path: Path) -> None:
    """The command line flag has the last word."""
    from_setup = tmp_path / "from_setup.grid"
    from_flag = tmp_path / "from_flag.grid"
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(SETUP_TEXT + f"output = {from_setup}\n", encoding="utf-8")
    assert main([str(mini_deck), str(setup_path), "-o", str(from_flag)]) == 0
    assert from_flag.is_file()
    assert not from_setup.exists()


def test_cli_quiet_suppresses_stdout(
    mini_deck: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--quiet`` writes the file but prints nothing."""
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(SETUP_TEXT, encoding="utf-8")
    out = tmp_path / "box.grid"
    assert main([str(mini_deck), str(setup_path), "-o", str(out), "--quiet"]) == 0
    assert capsys.readouterr().out == ""
    assert out.is_file()


def test_cli_reports_missing_run_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing ``.run`` exits 1 with the message on stderr, not a traceback."""
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(SETUP_TEXT, encoding="utf-8")
    code = main([str(tmp_path / "absent.run"), str(setup_path)])
    assert code == 1
    captured = capsys.readouterr()
    assert "cannot read" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    ("setup_text", "needle"),
    [
        (
            "atom list = C99\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\n",
            "beyond the last atom",
        ),
        ("atom list = 1\nv1 = 1 0 0\nv2 = 1 1 0\nv3 = 0 0 1\n", "not orthogonal"),
        ("atom list = 1\nv1 = 0 0 0\nv2 = 0 1 0\nv3 = 0 0 1\n", "zero length"),
        ("v1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\n", "missing required key"),
    ],
)
def test_cli_surfaces_pipeline_errors(
    mini_deck: Path,
    tmp_path: Path,
    setup_text: str,
    needle: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every user-facing failure exits 1 and prints one clear message."""
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(setup_text, encoding="utf-8")
    assert main([str(mini_deck), str(setup_path)]) == 1
    assert needle in capsys.readouterr().err


def test_cli_requires_two_arguments(tmp_path: Path) -> None:
    """Missing arguments are an argparse usage error (exit 2)."""
    with pytest.raises(SystemExit) as excinfo:
        main([str(tmp_path)])
    assert excinfo.value.code == 2


def test_cli_end_to_end_numbers(mini_deck: Path, tmp_path: Path) -> None:
    """The written file carries the analytically expected origin and lengths."""
    setup_path = tmp_path / "densfsetup"
    setup_path.write_text(SETUP_TEXT, encoding="utf-8")
    out = tmp_path / "box.grid"
    assert main([str(mini_deck), str(setup_path), "-o", str(out)]) == 0
    rows = [
        line.split()
        for line in out.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    origin = [float(value) for value in rows[0][1:]]
    lengths = [float(row[3]) for row in rows[1:]]
    # Mini deck extrema: x -1..1, y -1..2, z 0..2 -> padded by 1 on each side.
    assert origin == pytest.approx([-2.0, -2.0, -1.0])
    assert lengths == pytest.approx([4.0, 5.0, 4.0])
    assert math.isclose(
        float(lengths[0]) * float(lengths[1]) * float(lengths[2]),
        4.0 * 5.0 * 4.0,
        rel_tol=1e-9,
    )
