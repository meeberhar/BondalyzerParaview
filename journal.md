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
