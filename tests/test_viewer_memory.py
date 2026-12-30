"""Unit tests for the per-atom/per-field viewer settings memory module."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from gba_topology2.src.viewer_memory import (
    MEMORY_SCHEMA_VERSION,
    ViewerMemory,
    default_memory_path,
    load_memory_file,
    save_memory_file,
)


def _entry(k_pitch: float = 1.0) -> dict[str, Any]:
    """A minimal v19-shaped entry payload for tests."""
    return {
        "schema_version": 19,
        "tool": "gba_topology2.sphere_viewer",
        "settings": {
            "params": {"bools": {}, "floats": {"k_pitch": k_pitch}, "strings": {}}
        },
        "input": {"plt_path": "/tmp/x.plt", "atom_number": 1},
        "output": {},
    }


def test_default_memory_path_lives_beside_the_plt(tmp_path: pathlib.Path) -> None:
    """Derived files land next to the source, never in the working directory."""
    plt = tmp_path / "sub" / "ethene4.plt"
    path = default_memory_path(str(plt))
    assert path == str(tmp_path / "sub" / "ethene4_viewer_memory.json")


def test_load_missing_file_is_an_empty_memory(tmp_path: pathlib.Path) -> None:
    """Entries are created lazily, so a missing file is not an error."""
    assert load_memory_file(str(tmp_path / "missing.json")) == ({}, {})


def test_round_trip_preserves_entries(
    tmp_path: pathlib.Path,
) -> None:
    """save_memory_file -> load_memory_file returns the same map."""
    plt = tmp_path / "ethene4.plt"
    path = default_memory_path(str(plt))
    entries = {(1, "ELF"): _entry(1.0), (3, "EDD"): _entry(2.5)}
    save_memory_file(path, str(plt), entries, {1: "C1", 3: "C3"})

    loaded, names = load_memory_file(path)

    assert set(loaded) == {(1, "ELF"), (3, "EDD")}
    assert loaded[(3, "EDD")]["settings"]["params"]["floats"]["k_pitch"] == 2.5
    assert names == {1: "C1", 3: "C3"}


def test_file_header_records_the_source_dataset(
    tmp_path: pathlib.Path,
) -> None:
    """The header names the .plt; sections are keyed by atom display name."""
    plt = tmp_path / "ethene4.plt"
    path = default_memory_path(str(plt))
    save_memory_file(path, str(plt), {(1, "ELF"): _entry()}, {1: "C1"})
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

    assert payload["schema_version"] == MEMORY_SCHEMA_VERSION
    assert payload["tool"] == "gba_topology2.viewer_memory"
    assert payload["plt_path"] == str(plt)
    assert payload["updated_utc"].endswith("+00:00")
    assert payload["entries"]["C1"] == {
        "atom_number": 1,
        "fields": {"ELF": _entry()},
    }


def test_atoms_without_known_names_fall_back_to_atom_number(
    tmp_path: pathlib.Path,
) -> None:
    """A missing display name keys the section ``atom<N>`` instead of failing."""
    plt = tmp_path / "ethene4.plt"
    path = default_memory_path(str(plt))
    save_memory_file(path, str(plt), {(4, "ELF"): _entry()})
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

    assert payload["entries"]["atom4"]["atom_number"] == 4
    loaded, _ = load_memory_file(path)
    assert set(loaded) == {(4, "ELF")}


def test_legacy_v1_numeric_keys_are_migrated(
    tmp_path: pathlib.Path,
) -> None:
    """v1 files (numeric atom keys) still load and are rewritten as v2."""
    plt = tmp_path / "ethene4.plt"
    path = tmp_path / "ethene4_viewer_memory.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool": "gba_topology2.viewer_memory",
                "plt_path": str(plt),
                "entries": {"2": {"LOCPOT": _entry(4.0)}},
            }
        ),
        encoding="utf-8",
    )

    loaded, _ = load_memory_file(str(path))

    assert loaded[(2, "LOCPOT")]["settings"]["params"]["floats"]["k_pitch"] == 4.0


def test_viewer_memory_class_get_put_save(tmp_path: pathlib.Path) -> None:
    """The class exposes lazy lookup, upsert and an atomic flush."""
    plt = tmp_path / "Pd.plt"
    memory = ViewerMemory(str(plt))
    assert memory.get(1, "ELF") is None

    memory.put(1, "ELF", _entry(7.0), atom_name="Pd1")
    memory.save()

    reloaded = ViewerMemory(str(plt))
    stored_elf = reloaded.get(1, "ELF")
    assert stored_elf is not None
    assert stored_elf["settings"]["params"]["floats"]["k_pitch"] == 7.0
    assert reloaded.get(2, "ELF") is None
    assert reloaded.atom_names == {1: "Pd1"}


def test_save_replaces_the_file_atomically(tmp_path: pathlib.Path) -> None:
    """A second save overwrites the previous file content, no temp leftovers."""
    plt = tmp_path / "Pd.plt"
    path = default_memory_path(str(plt))
    save_memory_file(path, str(plt), {(1, "ELF"): _entry()})
    save_memory_file(path, str(plt), {(2, "EDD"): _entry()})

    assert set(load_memory_file(path)[0]) == {(2, "EDD")}
    assert not pathlib.Path(f"{path}.tmp").exists()


def test_wrong_schema_version_is_rejected(tmp_path: pathlib.Path) -> None:
    """A stale memory file is rejected, not silently misread."""
    path = tmp_path / "x_viewer_memory.json"
    path.write_text(json.dumps({"schema_version": 99, "entries": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        load_memory_file(str(path))


def test_malformed_entries_are_rejected(tmp_path: pathlib.Path) -> None:
    """Sections without a valid atom_number and non-dict entries raise."""
    path = tmp_path / "x_viewer_memory.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": MEMORY_SCHEMA_VERSION,
                "entries": {"C1": {"fields": {"ELF": {}}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="atom_number"):
        load_memory_file(str(path))

    path.write_text(
        json.dumps(
            {
                "schema_version": MEMORY_SCHEMA_VERSION,
                "entries": {"C1": {"atom_number": 1, "fields": {"ELF": "nope"}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="must be a dict"):
        load_memory_file(str(path))
