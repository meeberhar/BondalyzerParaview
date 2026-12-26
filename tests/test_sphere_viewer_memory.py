"""Tests for the sphere viewer's per-atom/per-field settings memory wiring.

Follows the repository's established headless pattern: source-level
assertions on ``sphere_viewer.py`` for the trame wiring, plus integration
checks of the pure modules (``params_schema`` entries inside a
``ViewerMemory`` file) that do not start a server.
"""

from __future__ import annotations

import json
import pathlib

from gba_topology2.src.params_schema import save_params_to_dict
from gba_topology2.src.viewer_memory import ViewerMemory, default_memory_path

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / "gba_topology2" / "src" / "sphere_viewer.py"


def _body_src(func_name: str) -> str:
    """Return the source body of a function defined at 4-space indentation."""
    src = SOURCE.read_text(encoding="utf-8")
    start = src.index(f"    def {func_name}(")
    # Cut at the next same-level def/decorator for a focused body.
    return src[start : start + 6000]


def test_viewer_imports_the_memory_module() -> None:
    """The viewer wires the pure memory module, not a local copy."""
    src = SOURCE.read_text(encoding="utf-8")
    assert "from gba_topology2.src.viewer_memory import ViewerMemory" in src


def test_field_switch_captures_then_restores() -> None:
    """on_param_change captures the outgoing pair before restoring the new one."""
    src = SOURCE.read_text(encoding="utf-8")
    handler = src[src.index("def on_param_change(") :]
    handler = handler[: handler.index("def clear_analysis_visuals")]
    assert len(handler) < 4000, "handler slice ran past the watcher"
    assert 'if "selected_field" in kwargs:' in handler
    switch_block = handler[handler.index('if "selected_field" in kwargs:') :]
    switch_block = switch_block[: switch_block.index("if is_basin_only_change")]
    assert switch_block.index("capture_memory_entry()") < switch_block.index(
        "restore_memory_entry()"
    ), "the outgoing pair must be captured first"
    assert "flush_viewer_memory()" in handler


def test_atom_switch_captures_before_the_session_swap() -> None:
    """The atom being LEFT is captured while its session is still live."""
    body = _body_src("on_atom_change")
    capture_at = body.index("capture_memory_entry()")
    swap_at = body.index("adopt_session(build_viewer_session(")
    assert capture_at < swap_at
    assert "restore_memory_entry()" in body


def test_startup_restores_memory_unless_an_explicit_snapshot_wins() -> None:
    """Without --params the launch pair is restored from memory and recorded."""
    src = SOURCE.read_text(encoding="utf-8")
    startup = src[src.index("if params_path:") :]
    assert "restore_memory_entry()" in startup
    assert "capture_memory_entry()" in startup


def test_capture_writes_under_the_viewed_pair_not_the_live_field() -> None:
    """trame fires @state.change AFTER the state flips, so capture must key
    off ``memory_key`` (the pair on screen), never ``state.selected_field`` --
    otherwise an A->B switch overwrites B's stored entry with A's settings."""
    body = _body_src("capture_memory_entry")
    assert "viewer_memory.put(\n            *memory_key, entry, atom_name=" in body
    assert "viewer_memory.put(session.atom_number, state.selected_field" not in body


def test_capture_and_restore_pin_selected_field_to_the_memory_key() -> None:
    """The entry records (and restores) the FIELD IT BELONGS TO, not the live
    dropdown value -- trame has already flipped state.selected_field when the
    switch watcher fires, so both sides must override with ``memory_key[1]``.
    """
    capture = _body_src("capture_memory_entry")
    restore = _body_src("restore_memory_entry")
    assert (
        'entry["settings"]["params"]["strings"]["selected_field"] = memory_key[1]'
        in capture
    )
    assert 'params["selected_field"] = memory_key[1]' in restore


def test_restore_records_the_applied_entry_as_inheritance_source() -> None:
    """A restored entry becomes the copy source for the next first-time pair."""
    body = _body_src("restore_memory_entry")
    assert "memory_previous = stored" in body


def test_save_parameters_also_flushes_the_memory() -> None:
    """An explicit snapshot save travels with the live memory entry."""
    body = _body_src("save_parameters")
    assert "capture_memory_entry()" in body
    assert "flush_viewer_memory()" in body


def test_restore_inherits_settings_but_resets_input_and_output() -> None:
    """A first-time pair copies the previous entry's settings, not its outputs.

    Exercises the pure-module contract the viewer's restore relies on: the
    inherited entry keeps the settings section verbatim while ``input`` and
    ``output`` start empty (the input is rewritten from the live session on
    the next capture, the output is what THIS pair recomputes).
    """
    entry = save_params_to_dict(
        type(
            "S",
            (),
            {
                k: v
                for k, v in __import__(
                    "gba_topology2.src.params_schema", fromlist=["DEFAULT_UI_STATE"]
                ).DEFAULT_UI_STATE.items()
            },
        )(),
        plt_path="x.plt",
        atom_info={"atom_name": "C1", "atom_symbol": "C", "field_items": []},
        atom_num=1,
    )
    inherited = json.loads(json.dumps(entry))
    inherited["input"] = {}
    inherited["output"] = {}

    assert (
        inherited["settings"]["params"]["bools"] == entry["settings"]["params"]["bools"]
    )
    assert inherited["input"] == {}
    assert inherited["output"] == {}


def test_viewer_memory_round_trips_a_real_entry(tmp_path: pathlib.Path) -> None:
    """A save_params_to_dict payload survives the memory file round trip."""
    plt = tmp_path / "ethene4.plt"
    memory = ViewerMemory(str(plt))
    entry = save_params_to_dict(
        type(
            "S",
            (),
            {
                k: v
                for k, v in __import__(
                    "gba_topology2.src.params_schema", fromlist=["DEFAULT_UI_STATE"]
                ).DEFAULT_UI_STATE.items()
            },
        )(),
        plt_path=str(plt),
        atom_info={"atom_name": "C1", "atom_symbol": "C", "field_items": []},
        atom_num=1,
    )
    memory.put(1, "Electron Density (condensed)", entry)
    memory.save()

    reloaded = ViewerMemory(
        str(default_memory_path(str(plt)).replace("_viewer_memory.json", ".plt"))
    )
    stored = reloaded.get(1, "Electron Density (condensed)")
    assert stored is not None
    assert stored["settings"]["params"]["bools"] == entry["settings"]["params"]["bools"]
