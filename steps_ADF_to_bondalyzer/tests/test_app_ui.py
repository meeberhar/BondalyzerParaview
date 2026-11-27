"""Tests for the trame app UI configuration (boxviewer.app).

The trame layout itself is verified live; these tests pin the declarative
configuration the layout is built from: the drawer's visibility switches map
onto real ``SceneActors`` groups, the slider range is sane, and the module
imports cleanly with or without trame installed.
"""

from __future__ import annotations

import pytest
from boxviewer.app import (
    ATOM_SCALE_MAX,
    ATOM_SCALE_MIN,
    ATOM_SCALE_STEP,
    TRAME_AVAILABLE,
    VISIBILITY_SWITCHES,
)
from boxviewer.scene import SceneActors


def test_visibility_switches_map_to_scene_groups() -> None:
    """Every drawer switch targets a group ``SceneActors`` knows about."""
    keys = [key for key, _group, *_rest in VISIBILITY_SWITCHES]
    groups = [group for _key, group, *_rest in VISIBILITY_SWITCHES]
    assert len(set(keys)) == len(keys)
    scene = SceneActors()
    # set_group_visibility raises KeyError for unknown groups.
    scene.set_group_visibility(dict.fromkeys(groups, False))


def test_visibility_switches_have_labels_and_icons() -> None:
    """Each switch carries a non-empty label and on/off icons."""
    for key, group, label, on_icon, off_icon in VISIBILITY_SWITCHES:
        assert key.startswith("show_")
        assert label
        assert on_icon.startswith("mdi-")
        assert off_icon.startswith("mdi-")


def test_atom_scale_slider_range() -> None:
    """Slider bounds bracket 1.0 (CPK default) on a positive step."""
    assert ATOM_SCALE_MIN < 1.0 < ATOM_SCALE_MAX
    assert ATOM_SCALE_STEP > 0.0


@pytest.mark.skipif(not TRAME_AVAILABLE, reason="trame is not installed")
def test_drawer_layout_available() -> None:
    """The drawer layout used by the viewer is importable."""
    from trame.ui.vuetify3 import SinglePageWithDrawerLayout  # noqa: F401
