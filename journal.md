# Project Journal

## Console entry points for the three viewers (`uv run boxviewer|sphere-viewer|trame-viewer`)

**Change.** `pyproject.toml` now declares `[project.scripts]`:

- `boxviewer` → `steps_ADF_to_bondalyzer.BoxViewer:main`
- `sphere-viewer` → `gba_topology2.src.sphere_viewer:main`
- `trame-viewer` → `BondalyzerParaView.trame_viewer:main`

The stale explicit `[tool.setuptools] packages`/`py-modules` lists were replaced
by `[tool.setuptools.packages.find]` with namespace discovery covering
`gba_topology*`, `gba_topology2*`, `BondalyzerParaView*`, and
`steps_ADF_to_bondalyzer*`. The old `py-modules` entries (`trame_viewer`,
`plt_gba_to_vtm`, …) pointed at repo-root files that no longer exist — they
live under `BondalyzerParaView/`.

**Why it works.** The project is installed editable in `.venv`; `uv sync`
regenerates the editable finder (now mapping the two `__init__.py`-less
namespace dirs) and the console scripts in `.venv/bin`. Verified
`--help` for all three commands from `/tmp` (i.e. not relying on cwd).

**Caveats.**
- The default uv cache (`~/.cache/uv`) fails with `Operation not permitted`
  in this shell session; `UV_CACHE_DIR=.uv-cache uv sync` worked.
- 15 tests in `tests/test_sphere_viewer_basin_groups.py` and
  `steps_ADF_to_bondalyzer/tests/test_densf_run.py` fail at branch baseline
  (TDD tests referencing unimplemented names) — verified identical before and
  after this change via `git stash`.

## Green suite again: stale basin-group tests, uncommitted densf template, uv cache (test/fix-tests)

**Change.** Three fixes, suite back to `2232 passed, 12 skipped, 0 failed`:

1. `tests/test_sphere_viewer_basin_groups.py` — the `TestSelectionScopedSwitches`,
   `TestBasinSelectionPendingPredicate` and `TestSelectionPendingIsWiredUp` classes
   referenced `SELECTION_SCOPED_SWITCHES`, `selection_scoped_pending`,
   `selection_pending_message` and `basin_selection_pending` without importing them
   (the functions exist in `gba_topology2/src/sphere_viewer.py`); imports added.
   The two literal-text source guards in `TestSelectionPendingIsWiredUp` were
   rewritten as anchored window checks because the drawer now emits the per-polarity
   panels from `for _pol in ...` loops, so no literal
   `basin_selection_pending['minimum']` exists in the source text.
2. `steps_ADF_to_bondalyzer/tests/test_densf_run.py` — no longer reads
   `Examp_Densf.run`, an operator-supplied ADF deck that was never committed
   (AGENTS.md fixtures rule); all grid-writing tests build a synthetic 12-line
   template in `tmp_path` instead.
3. uv cache — the default `~/.cache/uv/sdists-v9` is TCC write-protected in this
   agent shell (`EPERM` on uv's startup marker, on `rm`, and on the whole home
   dir), so every `uv run` failed. Session workaround:
   `UV_CACHE_DIR=$PWD/.uv-cache` (uv self-ignores the dir). For a permanent fix,
   add `export UV_CACHE_DIR="$HOME/Library/Caches/uv"` to `~/.zshrc` from a
   Terminal that has write access to the home directory.

**Caveats.** `boxviewer`'s runtime "generate densf run" feature still requires the
operator to place `Examp_Densf.run` in `steps_ADF_to_bondalyzer/` (unchanged
behaviour, now only tested synthetically).
