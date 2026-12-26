"""Per-atom / per-field viewer settings memory for gba_topology2.

The sphere viewer keeps one entry per ``(atom_number, selected_field)`` pair
in a single JSON file beside the source ``.plt``
(``<stem>_viewer_memory.json``). An entry is a v19
:func:`gba_topology2.src.params_schema.save_params_to_dict` payload --
``settings`` (controls, selection ids, camera), ``input`` (what was read from
the source file) and ``output`` (the values the pipeline computed). Entries
are created lazily: a pair gains an entry the first time it is selected, and
a first-time pair inherits a copy of the previously viewed pair's settings.

Everything here is pure and UI-free -- file format, key (de)serialization and
CRUD -- so the memory format can be exercised without a browser, a render
window or a viewer instance, and ``diagnose_params.py`` can replay every
stored entry headlessly.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

from gba_topology2.src.params_schema import snapshot_timestamp

__all__ = [
    "MEMORY_SCHEMA_VERSION",
    "EntryKey",
    "ViewerMemory",
    "default_memory_path",
]

#: Version of the memory file layout. Bumped on any breaking change so a
#: stale file is rejected rather than silently misread.
MEMORY_SCHEMA_VERSION = 1

#: ``(atom_number, field_value)`` -- the pair an entry belongs to.
EntryKey = tuple[int, str]


def default_memory_path(plt_path: str) -> str:
    """Return the canonical memory-file path for a ``.plt`` dataset.

    Follows the repository's derived-file rule: everything derived from a
    ``.plt`` lives beside that ``.plt``, never in the working directory.

    Args:
        plt_path: Path to the source ``.plt`` (or converted ``.vtk``) file.

    Returns:
        Absolute path ``<stem>_viewer_memory.json`` beside the source file.
    """
    stem = os.path.splitext(os.path.basename(plt_path))[0]
    return os.path.join(
        os.path.dirname(os.path.abspath(plt_path)), f"{stem}_viewer_memory.json"
    )


class ViewerMemory:
    """Mutable ``(atom, field) -> entry`` map backed by one JSON file.

    The map is loaded once at construction (a missing file yields an empty
    map, not an error -- entries are created lazily) and flushed with
    :meth:`save`, which writes atomically (temp file + ``os.replace``).
    """

    def __init__(self, plt_path: str, path: str | None = None) -> None:
        """Bind to a dataset and load the existing memory file if present.

        Args:
            plt_path: Source ``.plt`` the entries belong to; recorded in the
                file header so a stale memory file can be spotted.
            path: Memory file path. Defaults to
                :func:`default_memory_path` beside ``plt_path``.
        """
        self.plt_path = os.path.abspath(plt_path)
        self.path = path or default_memory_path(plt_path)
        self.entries: dict[EntryKey, dict[str, Any]] = load_memory_file(self.path)

    def get(self, atom_number: int, field_value: str) -> dict[str, Any] | None:
        """Return the stored entry for a pair, or ``None`` when unvisited."""
        return self.entries.get((int(atom_number), str(field_value)))

    def put(self, atom_number: int, field_value: str, entry: dict[str, Any]) -> None:
        """Store (or replace) the entry for one ``(atom, field)`` pair."""
        self.entries[(int(atom_number), str(field_value))] = entry

    def save(self) -> None:
        """Flush the map to disk atomically."""
        save_memory_file(self.path, self.plt_path, self.entries)


def load_memory_file(path: str) -> dict[EntryKey, dict[str, Any]]:
    """Read a memory file into a ``(atom_number, field_value) -> entry`` map.

    Args:
        path: Memory file path. A missing file is an empty memory, not an
            error -- entries are created lazily on first selection.

    Returns:
        Mapping from entry key to the stored v19 entry payload.

    Raises:
        ValueError: If the file exists but is not a valid memory file
            (bad JSON, wrong schema version, malformed entries).
    """
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    version = payload.get("schema_version")
    if version != MEMORY_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported viewer-memory schema_version {version!r} in {path!r}; "
            f"expected {MEMORY_SCHEMA_VERSION}"
        )
    entries: dict[EntryKey, dict[str, Any]] = {}
    raw_entries = payload.get("entries") or {}
    if not isinstance(raw_entries, dict):
        raise TypeError(f"Viewer-memory 'entries' section must be a dict: {path!r}")
    for atom_key, fields in raw_entries.items():
        try:
            atom_number = int(atom_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Viewer-memory atom key {atom_key!r} is not an integer"
            ) from exc
        if not isinstance(fields, dict):
            raise TypeError(f"Viewer-memory atom section {atom_key!r} must be a dict")
        for field_value, entry in fields.items():
            if not isinstance(entry, dict):
                raise TypeError(
                    f"Viewer-memory entry ({atom_number}, {field_value!r}) "
                    "must be a dict"
                )
            entries[(atom_number, str(field_value))] = entry
    return entries


def save_memory_file(
    path: str,
    plt_path: str,
    entries: dict[EntryKey, dict[str, Any]],
    *,
    timestamp: datetime | None = None,
) -> None:
    """Write the ``(atom, field) -> entry`` map atomically to ``path``.

    Args:
        path: Memory file path.
        plt_path: Source dataset the entries belong to (recorded absolute).
        entries: Mapping produced by :class:`ViewerMemory`.
        timestamp: Instant recorded as ``updated_utc``. Defaults to now, UTC.
    """
    payload = {
        "schema_version": MEMORY_SCHEMA_VERSION,
        "tool": "gba_topology2.viewer_memory",
        "updated_utc": (
            snapshot_timestamp() if timestamp is None else timestamp
        ).isoformat(),
        "plt_path": os.path.abspath(plt_path),
        "entries": {
            str(atom_number): {
                field_value: entry for field_value, entry in sorted(fields.items())
            }
            for atom_number, fields in _group_by_atom(entries).items()
        },
    }
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp_path, path)


def _group_by_atom(
    entries: dict[EntryKey, dict[str, Any]],
) -> dict[int, dict[str, dict[str, Any]]]:
    """Group a flat entry map by atom number for the JSON layout."""
    grouped: dict[int, dict[str, dict[str, Any]]] = {}
    for (atom_number, field_value), entry in sorted(entries.items()):
        grouped.setdefault(atom_number, {})[field_value] = entry
    return grouped
