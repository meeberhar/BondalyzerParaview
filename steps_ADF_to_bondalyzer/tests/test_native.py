"""Tests for the native desktop window fallback (boxviewer.native)."""

from __future__ import annotations

from pathlib import Path

import pytest
from boxviewer.native import create_native_scene, run_native_window


def test_create_native_scene_builds_full_scene(
    mini_deck: Path, mini_setup: Path
) -> None:
    native = create_native_scene(mini_deck, mini_setup)
    assert native.status_text.startswith(mini_deck.name)
    assert "atoms" in native.status_text
    assert "bonds" in native.status_text
    assert "box around" in native.status_text
    # Renderer holds the atom/bond/box/outline actors.
    assert native.renderer.GetActors().GetNumberOfItems() >= 3
    # Window is on-screen (no offscreen rendering) and named.
    assert native.render_window.GetOffScreenRendering() == 0
    assert native.render_window.GetWindowName() == "BoxViewer (native)"
    assert native.interactor.GetRenderWindow() is native.render_window
    native.render_window.Finalize()


def test_create_native_scene_status_matches_box(
    arwen_deck: Path, tmp_path: Path
) -> None:
    setup = tmp_path / "setup.text"
    setup.write_text(
        "atom list = B23, C26\nv1= 1 0 0\nv2= 0 1 0\nv3= 0 0 1\npad= 0.5\n"
    )
    native = create_native_scene(arwen_deck, setup)
    assert "33 atoms" in native.status_text
    assert "box around B23, C26" in native.status_text
    native.render_window.Finalize()


def test_run_native_window_requires_both_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_native_window(None, None) == 1
    assert "required" in capsys.readouterr().err


def test_run_native_window_reports_bad_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.run"
    setup = tmp_path / "setup.text"
    setup.write_text("atom list = C1\nv1= 1 0 0\nv2= 0 1 0\nv3= 0 0 1\n")
    assert run_native_window(missing, setup) == 1
    assert "BoxViewer (native)" in capsys.readouterr().err
