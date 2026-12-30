# Plan: `uv run boxviewer / sphere-viewer / trame-viewer` console entry points

## Motivation

Running the viewers currently requires knowing each script's path, e.g.
`uv run python steps_ADF_to_bondalyzer/BoxViewer.py ...`. The user wants short
commands: `uv run boxviewer ...`, `uv run sphere-viewer ...`,
`uv run trame-viewer ...`.

## Background (verified facts)

- The project is already an **editable install** in `.venv`
  (`__editable__.bondalyzer_paraview-0.1.0.pth`), so adding
  `[project.scripts]` to `pyproject.toml` + `uv sync` yields console scripts.
- Entry functions (all verified importable in the current venv from repo root):
  - `steps_ADF_to_bondalyzer/BoxViewer.py` → `main(argv: list[str] | None = None) -> int`;
    self-inserts its parent dir into `sys.path` before `from boxviewer.app import ...`.
  - `gba_topology2/src/sphere_viewer.py` → `main() -> None` (argparse on `sys.argv`).
  - `BondalyzerParaView/trame_viewer.py` → `main()` (argparse on `sys.argv`).
- `BondalyzerParaView/` and `steps_ADF_to_bondalyzer/` have **no `__init__.py`**
  (PEP 420 namespace packages) and are not declared in the current
  `[tool.setuptools] packages` list, so a console script's module path would not
  resolve outside the repo root until the packaging config is fixed.
- The current `[tool.setuptools] py-modules = [...]` entries (`trame_viewer`,
  `plt_gba_to_vtm`, …) are **stale** — those files live under
  `BondalyzerParaView/`, not the repo root.

## Decisions

- Command names (user choice): **`boxviewer`, `sphere-viewer`, `trame-viewer`**
  (lowercase hyphenated).
- Config cleanup (user choice): **replace the stale explicit
  `packages`/`py-modules` lists with setuptools find-based discovery**.

## Steps

1. **pyproject.toml**
   - Add:
     ```toml
     [project.scripts]
     boxviewer = "steps_ADF_to_bondalyzer.BoxViewer:main"
     sphere-viewer = "gba_topology2.src.sphere_viewer:main"
     trame-viewer = "BondalyzerParaView.trame_viewer:main"
     ```
   - Replace `[tool.setuptools] packages=[...] / py-modules=[...]` with
     `[tool.setuptools.packages.find]` (namespace discovery) including
     `gba_topology*`, `BondalyzerParaView*`, `steps_ADF_to_bondalyzer*`
     (and their subpackages such as `boxviewer`, `boxmaker`), excluding
     `tests*`, `.probe*`, `Data*`.
2. **Re-sync**: `uv sync` (regenerates the editable install + console scripts),
   then verify each command: `uv run boxviewer --help`,
   `uv run sphere-viewer --help`, `uv run trame-viewer --help` — each must print
   argparse help and exit 0 without launching a server.
3. **Regression**: `uv run pytest`, `uv run ruff format/check` and
   `uv run mypy gba_topology2 tests tools` on the gated trees.
4. **Docs**: update `README.md` / `SETUP.md` usage snippets if they list the old
   long-form launch commands; add a `journal.md` entry.
5. **Commit** (conventional `feat:` message; pre-commit hooks run).

## Verification / completion criteria

- `uv run boxviewer --help`, `uv run sphere-viewer --help`,
  `uv run trame-viewer --help` all work **from any working directory** (test
  from `/tmp` too), proving the editable-install mapping, not just cwd imports.
- Full `uv run pytest` suite green; ruff/mypy clean on gated trees; committed.
