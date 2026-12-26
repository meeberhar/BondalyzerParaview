# Plan: Per-Field / Per-Atom Sphere-Viewer Settings Memory

## Motivation

The sphere viewer today saves one append-only snapshot per click
(`gba_topology2/src/sphere_viewer.py::save_parameters` →
`<stem>_atom<N>_<stamp>_params.json` beside the `.plt`, schema v18, defined in
`gba_topology2/src/params_schema.py`). The operator must re-tune every control
by hand whenever they switch atom or field, and `gba_topology2/diagnose_params.py`
can replay exactly one snapshot at a time.

**Goal (user request, m00001):** a per-(atom, field) memory of viewer settings.
Switching atom/field loads that pair's stored parameters; a first-time pair
inherits a copy of the previously viewed pair's parameters; entries are created
lazily on first selection. `diagnose_params.py` learns to read the memory file,
run over all stored entries or a selected subset. The entry format is cleaned
up into `settings` / `input` / `output` sections.

## Decisions (user-confirmed via ask_user_question, m00041)

1. **Persistence:** auto-saved stable memory file beside the `.plt`
   (`<stem>_viewer_memory.json`). The existing append-only timestamped
   "Save Parameters" snapshots stay unchanged as point-in-time records.
2. **Write timing:** live — every control change updates the current entry in
   memory immediately; flushing to disk happens on atom/field switch, explicit
   save, and shutdown.
3. **Entry layout (pragmatic three-way split):**
   - `settings` — every editable control (`bools`/`floats`/`strings`), the
     `selection` ids, and the `camera`.
   - `input` — what was read from the `.plt`/`.vtk`: absolute plt path, atom
     number/name/symbol, `field_items` (today's `context` section).
   - `output` — today's `derived_metrics` (intermediate/final computed values).
4. **diagnose_params CLI:** keep `-a/--atom` / `-f/--field` as context
   overrides; add dedicated repeatable `--entry` selectors
   (`--entry 3` = all fields of atom 3, `--entry 3:"ELF (condensed)"` = one
   entry). No `--entry` = run every stored entry sequentially.

## Background (current architecture, verified by reading source)

- `gba_topology2/src/params_schema.py` (1199 lines):
  - `DEFAULT_UI_STATE` + derived `PARAM_BOOL_KEYS` / `PARAM_FLOAT_KEYS` /
    `PARAM_STRING_KEYS` / `PARAM_CONTEXT_STRING_KEYS`; `PARAM_METRIC_KEYS`.
  - `save_params_to_dict(state_like, *, plt_path, atom_info, atom_num, camera,
    camera_center, timestamp)` → payload
    `{schema_version: 18, tool, timestamp_utc, params{bools,floats,strings},
    context, derived_metrics, selection, camera?}`.
  - `load_params_from_dict(payload)` → flat controls dict + passthrough
    `context` / `derived_metrics` / `selection` / `camera` sections.
    `PARAM_LEGACY_SCHEMA_VERSIONS` fills absent controls from defaults.
- `gba_topology2/src/params_loader.py`: `resolve_restore_plan(params, ...)` →
  `RestorePlan(plt_path, atom_number, selected_field, controls, camera,
  field_items, overlay_path)` — consumes the FLAT normalized dict, so keeping
  that normalization contract means `params_loader` needs no change.
- `gba_topology2/src/sphere_viewer.py` (12417 lines) hook points:
  - `run_sphere_viewer(...)` seeds state from `DEFAULT_UI_STATE` (~line 3450)
    and does startup restore via `load_params_from_file(params_path)` (~12320).
  - `on_atom_change` (@state.change("selected_atom"), line 7318): rebuilds the
    session via `adopt_session(build_viewer_session(...))` — the previous atom
    is known at handler entry via `session.atom_number` before the swap.
  - `on_param_change` (@state.change over all controls incl.
    `selected_field`, line 7032) → `update_field()` → `update_topology()`.
  - `save_parameters` (line 7489) / `capture_current_camera()` (line 7228).
- `gba_topology2/diagnose_params.py` (2428 lines): `main()` loads ONE
  `params_json` → `load_params_from_dict` → `build_context(params, plt_path=,
  atom_num=, field_name=, selection=)` → `run_stages(ctx, stop_after=)` →
  `diff_metrics(payload["derived_metrics"], computed_metrics(ctx))`; exit 1 on
  drift.
- Tests: `tests/test_sphere_viewer_params_export.py`,
  `tests/test_sphere_viewer_params_load.py`, `tests/test_params_loader.py`,
  `tests/test_diagnose_params.py` (pure-helper style, fixtures under
  `tests/fixtures/`).

## Design

### Step 1 — `params_schema.py`: v19 entry layout with a legacy adapter

- Bump `PARAMS_SCHEMA_VERSION = 19`; add `18` to `PARAM_LEGACY_SCHEMA_VERSIONS`.
- `save_params_to_dict` writes the cleaned layout:
  ```json
  {
    "schema_version": 19,
    "tool": "gba_topology2.sphere_viewer",
    "timestamp_utc": "...",
    "settings": {"params": {"bools": {...}, "floats": {...}, "strings": {...}},
                  "selection": {...}, "camera": {...}} ,
    "input":  {"plt_path": ..., "atom_number": ..., "atom_name": ...,
                "atom_symbol": ..., "field_items": [...]},
    "output": {<derived metrics>}
  }
  ```
- `load_params_from_dict(payload)` normalizes BOTH layouts into the existing
  return shape (flat controls + `context`/`derived_metrics`/`selection`/
  `camera` passthrough), so `params_loader.py`, the viewer restore path and
  `diagnose_params.build_context` keep working unchanged. Add a small
  `_normalize_payload_sections()` that maps v19 `settings/input/output` back
  onto the internal section names.
- Verification: round-trip save→load on v19; a captured v18 fixture file loads
  with identical flat controls; unit tests in
  `tests/test_sphere_viewer_params_export.py` (extended).

### Step 2 — New pure module `gba_topology2/src/viewer_memory.py`

- `MEMORY_SCHEMA_VERSION = 1`; file layout:
  ```json
  {
    "schema_version": 1,
    "tool": "gba_topology2.sphere_viewer_memory",
    "updated_utc": "...",
    "plt_path": "/abs/path.plt",
    "entries": {"<atom_number>": {"<field_value>": <v19 entry payload>}}
  }
  ```
- Pure functions (UI-free, testable):
  - `default_memory_path(plt_path)` → `<stem>_viewer_memory.json` beside the
    `.plt` (same derived-file rule as `params_schema.default_params_path`).
  - `load_memory(path)` → `dict[tuple[int, str], dict[str, Any]]` (missing file
    → `{}`; wrong schema → clear `ValueError`).
  - `save_memory(path, plt_path, entries)` → atomic write (tmp + `os.replace`),
    `indent=2`, sorted keys.
  - `get_entry` / `upsert_entry` / `iter_entries` (sorted by atom then field)
    helpers with JSON-key (de)serialization.
- Verification: `tests/test_viewer_memory.py` round-trip, lazy creation, atomic
  replace, key helpers.

### Step 3 — Viewer wiring in `sphere_viewer.py`

- New closure-level `ViewerMemoryState` inside `run_sphere_viewer`:
  - `memory: dict[(atom, field), entry]` loaded from
    `default_memory_path(session.plt_path)` at startup;
  - `memory_key: (session.atom_number, state.selected_field)` — the pair the
    live state currently represents.
- **Live capture:** at the end of `on_param_change` (non-basin-only and
  basin-only branches alike), refresh `memory[memory_key]["settings"]["params"]`
  from the current control state — a cheap dict copy of `PARAM_*_KEYS`, no
  metric serialization per click.
- **Switch capture + load:** at the top of `on_atom_change` and in a dedicated
  `selected_field` pre-switch step:
  1. capture the outgoing entry fully (settings incl. camera + selection ids,
     `input` from the live session, `output` from current state metrics) and
     flush the memory file;
  2. if an entry exists for the incoming pair → restore it through the existing
     `resolve_restore_plan` / `apply_restore_plan` machinery (same suppression
     discipline as `load_params_from_file`);
  3. else → create it as a copy of the outgoing entry's SETTINGS (controls,
     camera, selection ids), with `input` from the live session and empty
     `output` (outputs are never faked by a copy — documented assumption).
- Startup: after session build, if a memory entry exists for the launched
  (atom, field), restore it exactly like `--params` does; explicit
  `--params <snapshot>` still wins over memory.
- Flush the memory file on switch, on `save_parameters`, and best-effort in the
  server shutdown path.
- Verification: extend `tests/test_sphere_viewer_params_load.py` / a new
  `tests/test_sphere_viewer_memory.py` using the established duck-typed-state +
  source-parsing test patterns (lazy entry creation, copy-on-first-selection,
  restore-on-return, live capture on control change).

### Step 4 — `diagnose_params.py` multi-entry mode

- New pure helpers: `is_memory_payload(payload)`,
  `select_memory_entries(payload, entries: list[str])` (parse
  `ATOM` / `ATOM:FIELD`, clear errors for unknown pairs, listing what exists).
- `main()`: memory file → iterate selected (default: all) entries; per entry
  run the existing `load_params_from_dict` → `build_context` → `run_stages` →
  `diff_metrics` flow, printing a per-entry header and reproduce summary, then
  an aggregate summary; exit code 0 only if every selected entry reproduces.
  Single-snapshot files keep the exact current behavior. `--set` overrides
  apply to every selected entry; `--out` writes a per-entry results dict.
- Verification: extend `tests/test_diagnose_params.py` for the pure selector
  helpers, plus an end-to-end CLI test on a tiny hand-built memory JSON using
  the committed fixture plt.

### Step 5 — Docs

- `README.md` viewer section + `gba_topology2/journal.md` / root `journal.md`
  entry: memory file semantics, v19 layout rationale, CLI examples.

## Verification (completion criteria)

1. `uv run pytest` green (existing suites + new memory tests).
2. `uv run ruff format gba_topology2 tests tools` &&
   `uv run ruff check gba_topology2 tests tools` &&
   `uv run mypy gba_topology2 tests tools` clean.
3. Smoke: an old v18 snapshot on disk (`../Data/PLT/arwen...params.json`) still
   loads in the viewer and reproduces via `diagnose_params.py`.
4. Smoke: launching the viewer on a real `.plt`, toggling controls, switching
   atom/field back and forth preserves per-pair settings; the
   `<stem>_viewer_memory.json` beside the `.plt` reflects them;
   `diagnose_params.py <memory.json>` runs all entries and
   `--entry N:FIELD` restricts correctly.

## Commits (conventional, one per step)

1. `feat: params schema v19 settings/input/output layout with v18 adapter`
2. `feat: viewer_memory module for per-atom/per-field settings memory files`
3. `feat: sphere viewer per-atom/per-field settings memory with auto-switch restore`
4. `feat: diagnose_params multi-entry memory mode with --entry selectors`
5. `docs: document viewer settings memory and multi-entry diagnostics`
