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

from gba_topology2.src.params_schema import sanitize_atom_name, snapshot_timestamp

__all__ = [
    "MEMORY_SCHEMA_VERSION",
    "EntryKey",
    "ViewerMemory",
    "default_memory_path",
]

#: Version of the memory file layout. Bumped on any breaking change so a
#: stale file is rejected rather than silently misread. v2 keys each atom
#: section by its display name (``"C1"``) instead of a bare number.
MEMORY_SCHEMA_VERSION = 2

#: Layouts :func:`load_memory_file` still understands (migrated in memory).
MEMORY_LEGACY_SCHEMA_VERSIONS = frozenset({1})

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
        self.entries, self.atom_names = load_memory_file(self.path)

    def get(self, atom_number: int, field_value: str) -> dict[str, Any] | None:
        """Return the stored entry for a pair, or ``None`` when unvisited."""
        return self.entries.get((int(atom_number), str(field_value)))

    def put(
        self,
        atom_number: int,
        field_value: str,
        entry: dict[str, Any],
        atom_name: str = "",
    ) -> None:
        """Store (or replace) the entry for one ``(atom, field)`` pair.

        Args:
            atom_number: 1-based atom index.
            field_value: Selected field name.
            entry: v19 entry payload.
            atom_name: Atom display name (e.g. ``"C1"``) recorded so the saved
                file keys the atom section by a human-readable name.
        """
        self.entries[(int(atom_number), str(field_value))] = entry
        if atom_name:
            self.atom_names[int(atom_number)] = str(atom_name)

    def save(self) -> None:
        """Flush the map to disk atomically."""
        save_memory_file(self.path, self.plt_path, self.entries, self.atom_names)


def load_memory_file(
    path: str,
) -> tuple[dict[EntryKey, dict[str, Any]], dict[int, str]]:
    """Read a memory file into a ``(atom_number, field_value) -> entry`` map.

    v2 files key each atom section by its display name and carry the numeric
    index inside the section; v1 files (numeric keys) are still read and
    migrated in memory.

    Args:
        path: Memory file path. A missing file is an empty memory, not an
            error -- entries are created lazily on first selection.

    Returns:
        ``(entries, atom_names)``: the entry map and the known
        ``atom_number -> display name`` mapping.

    Raises:
        ValueError: If the file exists but is not a valid memory file
            (bad JSON, wrong schema version, malformed entries).
    """
    if not os.path.exists(path):
        return {}, {}
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    version = payload.get("schema_version")
    if version not in ({MEMORY_SCHEMA_VERSION} | set(MEMORY_LEGACY_SCHEMA_VERSIONS)):
        raise ValueError(
            f"Unsupported viewer-memory schema_version {version!r} in {path!r}; "
            f"expected {MEMORY_SCHEMA_VERSION} (or legacy "
            f"{sorted(MEMORY_LEGACY_SCHEMA_VERSIONS)})"
        )
    entries: dict[EntryKey, dict[str, Any]] = {}
    atom_names: dict[int, str] = {}
    raw_entries = payload.get("entries") or {}
    if not isinstance(raw_entries, dict):
        raise TypeError(f"Viewer-memory 'entries' section must be a dict: {path!r}")
    for atom_key, section in raw_entries.items():
        if not isinstance(section, dict):
            raise TypeError(f"Viewer-memory atom section {atom_key!r} must be a dict")
        if version == MEMORY_SCHEMA_VERSION:
            # v2: {"<atom_name>": {"atom_number": N, "fields": {...}}}
            try:
                atom_number = int(section["atom_number"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Viewer-memory atom section {atom_key!r} lacks a valid "
                    "'atom_number'"
                ) from exc
            if str(atom_key).strip():
                atom_names[atom_number] = str(atom_key)
            fields = section.get("fields") or {}
        else:
            # v1: {"<N>": {"<field>": entry}}
            try:
                atom_number = int(atom_key)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Viewer-memory atom key {atom_key!r} is not an integer"
                ) from exc
            fields = section
        for field_value, entry in fields.items():
            if not isinstance(entry, dict):
                raise TypeError(
                    f"Viewer-memory entry ({atom_number}, {field_value!r}) "
                    "must be a dict"
                )
            entries[(atom_number, str(field_value))] = entry
    return entries, atom_names


def save_memory_file(
    path: str,
    plt_path: str,
    entries: dict[EntryKey, dict[str, Any]],
    atom_names: dict[int, str] | None = None,
    *,
    timestamp: datetime | None = None,
) -> None:
    """Write the ``(atom, field) -> entry`` map atomically to ``path``.

    Args:
        path: Memory file path.
        plt_path: Source dataset the entries belong to (recorded absolute).
        entries: Mapping produced by :class:`ViewerMemory`.
        atom_names: Known ``atom_number -> display name`` mapping; each atom
            section is keyed by the (sanitized) display name, falling back to
            ``atom<N>``.
        timestamp: Instant recorded as ``updated_utc``. Defaults to now, UTC.
    """
    names = atom_names or {}
    payload = {
        "schema_version": MEMORY_SCHEMA_VERSION,
        "tool": "gba_topology2.viewer_memory",
        "updated_utc": (
            snapshot_timestamp() if timestamp is None else timestamp
        ).isoformat(),
        "plt_path": os.path.abspath(plt_path),
        "entries": {
            sanitize_atom_name(names.get(atom_number, ""), atom_number): {
                "atom_number": atom_number,
                "fields": {
                    field_value: entry for field_value, entry in sorted(fields.items())
                },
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
