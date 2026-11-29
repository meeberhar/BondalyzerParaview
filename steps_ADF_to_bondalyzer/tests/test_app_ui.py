"""Tests for the trame app UI configuration (boxviewer.app).

The trame layout itself is verified live; these tests pin the declarative
configuration the layout is built from: the drawer's visibility switches map
onto real ``SceneActors`` groups, the slider range is sane, and the module
imports cleanly with or without trame installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from boxmaker.atoms import parse_atom_list
from boxmaker.box import compute_box
from boxmaker.runfile import parse_runfile
from boxviewer.app import (
    ATOM_SCALE_MAX,
    ATOM_SCALE_MIN,
    ATOM_SCALE_STEP,
    GRID_DIVISIONS_MAX,
    GRID_DIVISIONS_MIN,
    TRAME_AVAILABLE,
    VISIBILITY_SWITCHES,
    atom_selection_for_indices,
    display_selection_for_indices,
    frozen_display_selection,
    inspect_atom_selection,
    resolve_atom_pick,
    toggle_atom_selection,
)
from boxviewer.scene import SceneActors


def test_atom_selection_toggle_adds_and_removes_atoms() -> None:
    """Clicking an atom toggles membership in the sorted live selection."""
    assert toggle_atom_selection((1, 3), 2, (1, 2, 3)) == (1, 2, 3)
    assert toggle_atom_selection((1, 2, 3), 2, (1, 2, 3)) == (1, 3)


def test_removing_last_atom_selects_full_molecule() -> None:
    """Removing the final selected atom restores the full-molecule selection."""
    assert toggle_atom_selection((2,), 2, (1, 2, 3)) == (1, 2, 3)


def test_atom_selection_toggle_rejects_invalid_index() -> None:
    """Only indices from the loaded molecule may be toggled."""
    with pytest.raises(ValueError, match="not in the molecule"):
        toggle_atom_selection((1,), 4, (1, 2, 3))


def test_selection_indices_recompute_box(mini_deck: Path) -> None:
    """Changing live indices changes the fitted box without setup-file edits."""
    geometry = parse_runfile(mini_deck)
    setup = parse_atom_list("C1, C2", geometry)
    selected = atom_selection_for_indices(geometry, setup.indices)
    all_indices = tuple(atom.index for atom in geometry.atoms)
    expanded_indices = toggle_atom_selection(setup.indices, 3, all_indices)
    expanded = atom_selection_for_indices(geometry, expanded_indices)
    before = compute_box(selected.atoms, (1, 0, 0), (0, 1, 0), (0, 0, 1), pad=1.0)
    after = compute_box(expanded.atoms, (1, 0, 0), (0, 1, 0), (0, 0, 1), pad=1.0)
    assert before != after


def test_atom_pick_resolves_atom_from_actor_and_world_position(mini_deck: Path) -> None:
    """A picked atom actor and surface point resolve to the nearest atom."""
    geometry = parse_runfile(mini_deck)
    atom = geometry.by_index(2)
    assert (
        resolve_atom_pick(
            {"remoteId": "actor-17", "worldPosition": atom.xyz},
            {"actor-17": (geometry.by_index(1), atom)},
        )
        == atom.index
    )


def test_atom_pick_ignores_non_atom_or_incomplete_events() -> None:
    """Bonds, boxes, background and malformed pick events do not toggle atoms."""
    assert (
        resolve_atom_pick({"id": 99, "worldPosition": (0.0, 0.0, 0.0)}, {"17": ()})
        is None
    )
    assert resolve_atom_pick({"id": 17}, {"17": ()}) is None
    assert resolve_atom_pick(None, {"17": ()}) is None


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


def test_grid_division_slider_range() -> None:
    """The x-axis grid division slider spans the requested inclusive range."""
    assert GRID_DIVISIONS_MIN == 50
    assert GRID_DIVISIONS_MAX == 300


@pytest.mark.skipif(not TRAME_AVAILABLE, reason="trame is not installed")
def test_drawer_layout_available() -> None:
    """The drawer layout used by the viewer is importable."""
    from trame.ui.vuetify3 import SinglePageWithDrawerLayout  # noqa: F401


def test_inspect_toggle_has_no_full_molecule_fallback() -> None:
    """Freezing means an empty inspect set is allowed and stays empty."""
    assert inspect_atom_selection((1, 3), 2, (1, 2, 3)) == (1, 2, 3)
    assert inspect_atom_selection((2,), 2, (1, 2, 3)) == ()
    assert inspect_atom_selection((), 2, (1, 2, 3)) == (2,)


def test_inspect_toggle_rejects_invalid_index() -> None:
    """Only indices from the loaded molecule may be inspected."""
    with pytest.raises(ValueError, match="not in the molecule"):
        inspect_atom_selection((1,), 9, (1, 2, 3))


def test_display_selection_follows_mode() -> None:
    """Frozen shows the inspect set; coupled shows the live selection."""
    assert frozen_display_selection(True, (2,), (1, 3)) == (2,)
    assert frozen_display_selection(False, (2,), (1, 3)) == (1, 3)


def test_display_selection_allows_empty(mini_deck: Path) -> None:
    """A frozen box renders with no atoms marked, which fitting forbids."""
    geometry = parse_runfile(mini_deck)
    empty = display_selection_for_indices(geometry, ())
    assert empty.indices == ()
    assert empty.atoms == ()
    with pytest.raises(ValueError, match="non-empty"):
        atom_selection_for_indices(geometry, ())


def test_display_selection_rejects_unknown_index(mini_deck: Path) -> None:
    """A stale index from a previous molecule is reported."""
    geometry = parse_runfile(mini_deck)
    with pytest.raises(ValueError, match="must be valid"):
        display_selection_for_indices(geometry, (1, 99))
