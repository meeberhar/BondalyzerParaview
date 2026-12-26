# PR: feat: `uv run` console entry points for the three viewers (`box-viewer`, `sphere-viewer`, `trame-viewer`)

`twilsonco:feat/uv-commands` → `meeberhar:main`

## Summary

Replaces path-based launches like `uv run python steps_ADF_to_bondalyzer/BoxViewer.py …` with short console commands installed by `uv sync`:

| Command | Source | Purpose |
|---|---|---|
| `trame-viewer` | `BondalyzerParaView/trame_viewer.py` | Main interactive molecule, SCA, and GBA viewer |
| `sphere-viewer` | `gba_topology2/src/sphere_viewer.py` | gba_topology2 Step 2 isolated atom-sphere viewer |
| `box-viewer` | `steps_ADF_to_bondalyzer/BoxViewer.py` | ADF/AMS `.run` box setup and TAPE41 atom selection |

## Changes

- **`pyproject.toml`**
  - New `[project.scripts]` section mapping the three commands to their existing `main()` functions (no code changes in the scripts themselves).
  - Replaced the stale explicit `[tool.setuptools] packages` / `py-modules` lists with find-based namespace discovery (`gba_topology*`, `gba_topology2*`, `BondalyzerParaView*`, `steps_ADF_to_bondalyzer*`). The old `py-modules` entries (`trame_viewer`, `plt_gba_to_vtm`, …) pointed at repo-root files that no longer exist — they live under `BondalyzerParaView/` — so the editable install never actually mapped them.
- **`README.md` / `SETUP.md`** — usage snippets updated, plus a new "Console commands" section describing each tool with verified examples taken from the real `--help` output.
- **`journal.md`** — new root journal entry recording the change and rationale.

## Verification

- `uv sync` rebuilds the editable install; `.venv/bin/{box-viewer,sphere-viewer,trame-viewer}` are created.
- `--help` verified for all three commands **from `/tmp`**, proving entry-point resolution via the editable install rather than cwd luck.
- `uv run pytest` / `ruff` / `mypy` show no new failures: the 15 failing TDD tests in `tests/test_sphere_viewer_basin_groups.py` and `steps_ADF_to_bondalyzer/tests/test_densf_run.py` are identical at branch baseline (confirmed via `git stash`) and unrelated to packaging.
