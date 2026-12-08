# Agent Context: `boxviewer`

Interactive 3D picking for the two independent stages that produce a Bondalyzer
input, built with [trame](https://kitware.github.io/trame/) on the same
architecture as `BondalyzerParaView/trame_viewer.py`:

```
.run  ──(stage 1: mesh)──▶  mesh + densf.run  ──(densf)──▶  .t41
.t41  ──(stage 2: selection)──────────────────────────────▶  Bondalyzer atom list
```

The mode is chosen by the file you load — **Open .run** enters stage 1,
**Open .t41** enters stage 2, and loading one clears the other's paths. The stages
share no state; stage 2 never looks at a `.run`.

Full per-stage UI behaviour is in [README.md](README.md). Cross-cutting rules
(numbering, units, data locations, quality gates) are in [../AGENTS.md](../AGENTS.md).

---

## Module map

| Module | Single responsibility |
|---|---|
| `style.py` | Display constants only: Cordero covalent radii, CPK colours, ball-and-stick scale, bond cutoff, box/outline colours, `get_covalent_radius`, `get_cpk_color`. |
| `bonds.py` | Bond list for ball-and-stick: `parse_bond_orders` (depth-aware `BondOrders`/`Bonds` block), `detect_bonds` (geometric cutoff fallback), `resolve_bonds` (file bonds else geometric, source reported). |
| `grid.py` | Grid maths, no UI: `calculate_grid` (x-divisions → spacing + counts), `calculate_grid_for_spacing` (manual spacing → `ceil(L/D)` counts), `parse_grid_spacing`. |
| `densf_run.py` | `write_densf_run`: expand `Examp_Densf.run` into a numbered densf deck. |
| `scene.py` | **Pure VTK scene builder** — `build_scene`, `clear_scene`, `SceneActors`, `create_orientation_widget`. No trame import. |
| `app.py` | The trame application: toolbar, left drawer, file dialogs, click picking, status line, `run_viewer`, `TRAME_AVAILABLE`, `MODE_RUN`/`MODE_T41`. |
| `native.py` | Native desktop VTK window fallback (no trame, `--native`, ParaView's `pvpython`). |
| `t41_bridge.py` | TAPE41 → data, by running `amspython read_t41.py --json` as a subprocess, with a JSON sidecar cache. |
| `t41_scene.py` | TAPE41 data → viewer inputs: Angstrom coordinates, `RunfileGeometry`, the mesh `Box`, atoms-inside-mesh, geometric bonds. |

Geometry parsing and box maths are **imported from `boxmaker/`**, never copied.

---

## Architectural invariants

1. **`scene.py` must stay pure VTK and headless-testable.** It adds actors to a
   supplied `vtkRenderer` and returns handles; it must never import trame. All
   trame wiring lives in `app.py`, and `native.py` is the no-trame mirror of the
   same scene. `test_scene.py` builds the whole scene with no display — keep that
   possible.
2. **Rendering is `VtkLocalView`** (the server streams geometry, vtk.js renders in
   the browser). Do not switch to `VtkRemoteView`: offscreen server-side OpenGL
   **segfaults with VTK 9.7 wheels on macOS 26**. On-screen OpenGL is fine, which
   is why `native.py` works there.
3. **Stage 2 reads only the `.t41`.** Coordinates come from `Geometry/xyznuc`
   (Bohr, scaled to Angstrom), the mesh box from the file's own `Grid` records, and
   atoms are identified by their position in the file — **`.t41` numbering only**
   (`B33 (.t41)` is `B23 (.run)`; the TAPE41 order is grouped by element). Labels
   must say `(.t41)` so the operator copies the right number into Bondalyzer.
4. **The mesh box is fixed; clicking atoms must never refit it.** The mesh is the
   region `densf` actually sampled, which is a *sub-region* of the molecule (on
   Arwen: 8.130 × 7.680 × 3.270 Å containing 4 of 33 atoms). Stage 2 therefore has
   no sliders and no **Write densf.run**. Do not "fix" the small overlap — it is
   the point of the tool.
5. **Mesh spacing is the point-to-point gap, taken from the x axis**
   (`x-length / (x-points − 1)`; the densf mesh is isotropic, so x defines it —
   `app.mesh_spacing`). `densf.run` asks for a spacing `D` and `points` samples, and
   the TAPE41 stores extent `points × D`, so the recovered value is slightly larger
   than what was typed (0.0301111 Å for the 0.03 Å requested). That is a faithful
   reading of the file, not a bug.
6. **TAPE41 carries no bond list** ⇒ bonds are geometric, and the status bar says
   `bonds (geometric)`. Stage 1 prefers the deck's `BondOrders` block and reports
   which source it used.
7. **Click semantics differ by stage.** Stage 1: clicking empty space / removing
   the last atom restores the full molecule. Stage 2: clicking empty space leaves
   the list untouched — an empty Bondalyzer list is a meaningful answer, so there
   is deliberately no "select all" fallback.
8. **`t41_bridge.py` is a subprocess boundary, and it must stay injectable.** The
   project venv lacks AMS's `scm.plams`, and `$AMSBIN/amspython` is far too old an
   interpreter to import `boxmaker` — so the reader runs as a child process and its
   JSON is parsed here. Interpreter discovery: `$AMSPYTHON` → `$AMSBIN/amspython` →
   macOS `AMS*.app/Contents/Resources/amshome/bin/amspython`. `runner` and
   `interpreter` are parameters, and `test_t41_bridge.py` injects a fake
   subprocess — **never make the suite require real AMS**.
9. **The sidecar cache is validated by size + mtime.** A TAPE41 is huge (Arwen's is
   364 MB, ~4 s cold), so each read is cached as `<file>.t41.geometry.json` beside
   the file, reused only while size and mtime still match; a corrupt or foreign
   sidecar is ignored. Sidecars are git-ignored. Do not cache in the checkout.
10. **`densf_run.py` never overwrites.** It copies the template replacing **only
    lines 7–11** — line 7 the grid origin, line 8 the counts, lines 9–11 each
    direction vector with its extent — preserves every other line and the template's
    executable bit, and writes `densf.run`, `densf_1.run`, `densf_2.run`, … beside
    the molecule `.run`. The spacing is *not* written on its own line: `densf`
    derives it from extent ÷ point count (see the `GRID` trap in
    [../AGENTS.md](../AGENTS.md) §3). Turning the toggle off keeps generated files.
11. **Camera traps (all three were real bugs, fixed the hard way).**
    - The orientation marker widget must be created **non-interactive**
      (`create_orientation_widget`); an interactive widget hijacks the camera.
    - The client-side camera reset must be **delayed until the scene delta lands**,
      otherwise a toolbar load leaves a zoomed-in standby view framed on the
      orientation axes.
    - Toolbar-loaded files need explicit framing/zoom, not the startup path's.
12. **Scene pushes are debounced** (`VIEW_PUSH_DEBOUNCE_S = 0.12`) because each push
    re-tessellates and re-streams the glyph geometry; the atom-size slider (default
    `ATOM_SCALE_DEFAULT = 0.5`) drags smoothly only with the debounce.
13. **Errors update the status line and keep the last good scene** — never tear the
    view down on a bad file, and never raise into the browser.

---

## Running

```bash
uv run python steps_ADF_to_bondalyzer/BoxViewer.py \
    ../Data/run-files/Pd.run steps_ADF_to_bondalyzer/densftest.text   # stage 1
uv run python steps_ADF_to_bondalyzer/BoxViewer.py --t41 /path/to/Arwen.t41  # stage 2
# --server (no browser)  --port N  --native (desktop VTK window)
```

Both paths are optional in web mode (the toolbar opens files) and required in
native mode (no toolbar). `--native` forces the desktop window even when trame is
installed.

---

## Tests

```bash
uv run pytest steps_ADF_to_bondalyzer/tests/test_scene.py \
              steps_ADF_to_bondalyzer/tests/test_app_ui.py \
              steps_ADF_to_bondalyzer/tests/test_native.py \
              steps_ADF_to_bondalyzer/tests/test_style.py \
              steps_ADF_to_bondalyzer/tests/test_bonds.py \
              steps_ADF_to_bondalyzer/tests/test_grid.py \
              steps_ADF_to_bondalyzer/tests/test_densf_run.py \
              steps_ADF_to_bondalyzer/tests/test_t41_bridge.py \
              steps_ADF_to_bondalyzer/tests/test_t41_scene.py -q
```

- `test_app_ui.py` skips when trame is absent; `test_t41_bridge.py` injects a fake
  subprocess; the one real-TAPE41 test skips when the git-ignored file or its
  sidecar is absent.
- `test_densf_run.py` reads `DENSF_TEMPLATE_PATH` (`Examp_Densf.run`), which is
  **git-ignored** — see the trap in [../AGENTS.md](../AGENTS.md) §4.
- For UI changes, verify live in the browser (the journal records Playwright
  sessions against the running server). When automating clicks, target the specific
  control: several buttons share text, and a mis-targeted click silently loads the
  wrong file.
- Gates: `uv run ruff format steps_ADF_to_bondalyzer`,
  `uv run ruff check steps_ADF_to_bondalyzer`,
  `uv run mypy steps_ADF_to_bondalyzer/boxviewer` — none run in pre-commit
  ([../AGENTS.md](../AGENTS.md) §5). `vtk*`, `trame*` and friends are
  `ignore_missing_imports` in `pyproject.toml`.
