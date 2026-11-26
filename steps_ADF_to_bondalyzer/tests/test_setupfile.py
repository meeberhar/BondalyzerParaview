"""Tests for :mod:`boxmaker.setupfile`."""

from __future__ import annotations

from pathlib import Path

import pytest
from boxmaker.setupfile import (
    DEFAULT_ORTHOTOL,
    DEFAULT_PAD,
    Setup,
    SetupFileError,
    parse_setup,
    parse_setup_text,
)

MINIMAL = """atom list = B23, C26
v1 = 1 0 0
v2 = 0 1 0
v3 = 0 0 1
"""


def test_minimal_file_parses() -> None:
    """The four required keys are enough, with defaults filled in."""
    setup = parse_setup_text(MINIMAL)
    assert setup.atom_list == "B23, C26"
    assert setup.v1 == (1.0, 0.0, 0.0)
    assert setup.v2 == (0.0, 1.0, 0.0)
    assert setup.v3 == (0.0, 0.0, 1.0)
    assert setup.pad == DEFAULT_PAD
    assert setup.orthotol == DEFAULT_ORTHOTOL
    assert setup.output is None
    assert any("pad" in note for note in setup.notes)


def test_vectors_property() -> None:
    """``Setup.vectors`` exposes the three directions in order."""
    setup = parse_setup_text(MINIMAL)
    assert setup.vectors == (setup.v1, setup.v2, setup.v3)


def test_pad_and_output_are_read() -> None:
    """Optional keys override the defaults."""
    setup = parse_setup_text(MINIMAL + "pad = 2.5\noutput = /tmp/mybox.grid\n")
    assert setup.pad == 2.5
    assert setup.output == Path("/tmp/mybox.grid")
    assert setup.notes == ()


def test_comments_and_blank_lines_ignored() -> None:
    """``#`` and ``;`` comments and blank lines are skipped."""
    text = (
        "# a comment\n"
        "\n"
        "atom list = 23   ; trailing comment\n"
        "v1 = 1 0 0\n"
        "v2 = 0 1 0\n"
        "v3 = 0 0 1\n"
    )
    setup = parse_setup_text(text)
    assert setup.atom_list == "23"


def test_bang_is_not_a_comment_marker() -> None:
    """``!`` survives in the value so exclusions like ``all !1-17`` work."""
    setup = parse_setup_text(MINIMAL.replace("B23, C26", "all !1-17"))
    assert setup.atom_list == "all !1-17"


def test_keys_are_case_insensitive_with_spaces_and_underscores() -> None:
    """``Atom List``, ``atomlist`` and ``ATOM_LIST`` all name the same key."""
    for spelling in ("Atom List", "atomlist", "ATOM_LIST", "atom-list", "subset"):
        setup = parse_setup_text(
            f"{spelling} = 23\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\n"
        )
        assert setup.atom_list == "23", spelling


def test_key_order_is_free() -> None:
    """Keys may appear in any order."""
    text = "v3 = 0 0 1\npad = 0.5\nv1 = 1 0 0\natom list = 1\nv2 = 0 1 0\n"
    setup = parse_setup_text(text)
    assert setup.pad == 0.5
    assert setup.atom_list == "1"


def test_vectors_accept_commas_and_exponents() -> None:
    """Vector fields may be comma separated and use exponent notation."""
    setup = parse_setup_text(
        "atom list = 1\nv1 = 1.0, 0, 0\nv2 = 0,1,0\nv3 = 0 0 1e0\n"
    )
    assert setup.v1 == (1.0, 0.0, 0.0)
    assert setup.v2 == (0.0, 1.0, 0.0)
    assert setup.v3 == (0.0, 0.0, 1.0)


def test_non_unit_vectors_are_kept_as_given() -> None:
    """The parser does not normalise; that is the geometry step's job."""
    setup = parse_setup_text("atom list = 1\nv1 = 2 0 0\nv2 = 0 3 0\nv3 = 0 0 4\n")
    assert setup.v1 == (2.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("spelling", "canonical"),
    [
        ("atom list", "atom_list"),
        ("v1", "v1"),
        ("v2", "v2"),
        ("v3", "v3"),
    ],
)
def test_missing_required_key_is_reported(spelling: str, canonical: str) -> None:
    """Every required key is enforced, and reported by its canonical name."""
    lines = [line for line in MINIMAL.splitlines() if not line.startswith(spelling)]
    with pytest.raises(
        SetupFileError, match=f"missing required key\\(s\\): {canonical}"
    ):
        parse_setup_text("\n".join(lines))


def test_line_without_equals_is_reported() -> None:
    """A bare word is not a valid parameter line."""
    with pytest.raises(SetupFileError, match="expected 'key = value'"):
        parse_setup_text(MINIMAL + "stray text\n")


def test_unknown_key_is_reported() -> None:
    """A typo in a key name is an error, not silently ignored."""
    with pytest.raises(SetupFileError, match="unknown key 'grid'"):
        parse_setup_text(MINIMAL + "grid = 0.1\n")


def test_duplicate_key_is_reported() -> None:
    """A key given twice is an error naming both lines."""
    with pytest.raises(SetupFileError, match="given twice"):
        parse_setup_text(MINIMAL + "pad = 1.0\npad = 2.0\n")


def test_empty_value_is_reported() -> None:
    """A key with no value is an error."""
    with pytest.raises(SetupFileError, match="has no value"):
        parse_setup_text("atom list =\nv1 = 1 0 0\nv2 = 0 1 0\nv3 = 0 0 1\n")


@pytest.mark.parametrize("value", ["1 2", "1 2 3 4", "a b c"])
def test_vector_with_wrong_shape_is_reported(value: str) -> None:
    """Vectors must hold exactly three numbers."""
    with pytest.raises(SetupFileError, match="v2"):
        parse_setup_text(f"atom list = 1\nv1 = 1 0 0\nv2 = {value}\nv3 = 0 0 1\n")


def test_negative_pad_is_reported() -> None:
    """A negative padding has no geometric meaning."""
    with pytest.raises(SetupFileError, match="pad must be >= 0"):
        parse_setup_text(MINIMAL + "pad = -0.5\n")


def test_pad_zero_is_allowed() -> None:
    """Zero padding (tight box) is valid."""
    assert parse_setup_text(MINIMAL + "pad = 0\n").pad == 0.0


def test_non_numeric_pad_is_reported() -> None:
    """``pad`` must be a number."""
    with pytest.raises(SetupFileError, match="pad is not a number"):
        parse_setup_text(MINIMAL + "pad = wide\n")


def test_non_positive_orthotol_is_reported() -> None:
    """The orthogonality tolerance must be positive."""
    with pytest.raises(SetupFileError, match="orthotol must be > 0"):
        parse_setup_text(MINIMAL + "orthotol = 0\n")


def test_parse_setup_from_disk(tmp_path: Path) -> None:
    """The file reader records the source path."""
    path = tmp_path / "densfsetup"
    path.write_text(MINIMAL, encoding="utf-8")
    setup = parse_setup(path)
    assert setup.source == path
    assert isinstance(setup, Setup)


def test_parse_setup_missing_file(tmp_path: Path) -> None:
    """An unreadable path becomes a ``SetupFileError``."""
    with pytest.raises(SetupFileError, match="cannot read"):
        parse_setup(tmp_path / "absent")
