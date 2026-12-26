# Journal — steps_ADF_to_bondalyzer

Working notes for the ADF -> `densf` -> Bondalyzer/ParaView pipeline.

---

## 2026-11-25 — BoxMaker increment 1: fit a padded box around an atom subset

### Goal

Read an ADF/AMS `.run` file plus a `densfsetup` parameter file, select a subset
of atoms, and fit a box around them that is axis aligned in a user-defined frame
`(v1, v2, v3)`.  Report the box origin in the **native** `xyz` frame and the
three edge lengths.  Geometry only — no `densf` script generation yet.

Started from scratch.  The previous attempt in this directory
(`DensfMaker.py` / `test_DensfMaker.py`) is **not** used as a base, imported, or
refactored.  Its leftover `test_DensfMaker.py` was deleted in this increment: it
imported the already-removed `DensfMaker` module, which made `pytest` fail at
collection for the whole repository.

### Facts established about the input format

From `Arwen/Arwen_TS.run`:

- Geometry is the `Atoms` … `End` block inside `System`: `Atoms` on line 7,
  33 atom lines on **lines 8-40**, `End` on line 41.
- Line format is `<Symbol> <x> <y> <z>`, whitespace separated.  The file
  contains exponent notation (`-2.220446049250313e-16`) and `-0.0`, so the
  parser must accept both.
- **Atom index = line number - 7**, i.e. 1-based order of appearance.  This is
  the same numbering the `BondOrders` block (lines 42-76) uses, which is the
  authoritative confirmation of the convention.
- There is **no `Units` block**, so the coordinates are Angstrom (the AMS
  default).
- Composition is 11 C, 21 H, 1 B.  The only boron is **index 23** (line 30);
  index 25 is an H.
- The file is a shell heredoc (`#!/bin/sh`, `"$AMSBIN/ams" << eor`, `Task
  SinglePoint`, `Engine ADF … EndEngine`, `eor`).  Everything outside the
  `Atoms` block must be ignored.

### Decisions and rationale

**Atom labels are `Symbol + global index`, and the symbol is validated.**
Chosen explicitly by the user.  The practical benefit showed up immediately: the
example label `B25` from the request is rejected with
`index 25 is H in Arwen_TS.run, not B`, which is exactly the class of
copy-paste-between-files mistake worth catching.  Bare indices (`23`), ranges
(`26-30`, `C28-30`), element keywords (`B`, `all`) and exclusions (`all !1-17`)
are supported on top of that.

**Frame vectors are normalised, never re-orthogonalised.**
A non-orthogonal `(v1, v2, v3)` does not describe the box that was intended.
Gram-Schmidt would silently produce a box whose axes are not the ones the user
typed, and the error would surface much later as a grid that looks skewed.  The
program therefore refuses and reports the deviation in degrees.  The tolerance
is configurable (`orthotol`, default `1e-8`) for vectors typed by hand at
limited precision.

**Extrema are taken over the subset only.**
The box is meant to enclose the fragment, not the molecule; including the
spectator atoms would defeat the purpose of gridding a sub-region.

**Bohr input is refused, not converted.**
`Units` -> `length bohr` raises with a message naming the missing conversion.
Silently assuming Angstrom would produce a box that is ~1.9x too large, which is
the kind of error that is invisible until the field data is nonsense.
`ANGSTROM_PER_BOHR` is already defined for the increment that adds it.

**Nested `End` must be depth-aware.**
The first parser broke the `Atoms` block at the *first* `End` it saw, which
truncates the geometry for any deck with a nested block inside `Atoms`
(e.g. `Fragment … End`).  Found by a test, fixed by tracking depth in
`_collect_body`.  This is why the "nested End does not truncate atoms" test is
worth keeping.

**Coordinates are stored as plain `Vec3` tuples, not ndarrays.**
A frozen dataclass holding an `numpy.ndarray` is immutable but *not* hashable,
and `==` on it returns an array, so `assert box1 == box2` raises
`ValueError: truth value is ambiguous`.  `Atom`, `Frame` and `Box` therefore
store tuples and convert to arrays only inside the linear algebra.  This is a
general trap for geometry value objects.

**`!` is not a comment character in `densfsetup`.**
It is the exclusion marker in the atom list, so `atom list = all !1-17` must
survive parsing.  Comments are `#` and `;`.  The `.run` parser keeps `!` as a
comment marker, where AMS uses it.

**Output extension is `.grid`.**
The repository `.gitignore` excludes `*.run` and `*.txt`, so a `.txt`/`.run`
result would be invisible to `git status`.  `.grid` is descriptive and
untracked-safe.

**Two outputs.**  A human-readable stdout summary (subset, extrema, frame,
handedness, origin, lengths) and a machine-readable box file in the style of the
`GRID` block of `Examp_Densf.run`: an `ORIGIN` line plus one
`ux uy uz length` line per edge.  The unit directions are written alongside the
lengths because the lengths are meaningless without the axes they lie along.
Fixed `%.8f` formatting and `-0.0` normalisation make the file byte-stable, so
tests can compare text.

### Verification

- 128 tests pass (`uv run pytest steps_ADF_to_bondalyzer/tests/ -q`); 125 pass
  and 3 skip when the git-ignored `Arwen_TS.run` is absent.
- `ruff format --check`, `ruff check`, and `mypy` (project settings, which
  include `disallow_untyped_defs`) are clean on the package, the entry point,
  and the tests.
- Analytic check on the real deck, subset `B23, C26, C28, C30`, identity frame,
  `pad = 1`: extrema `x1 0..2.20954395`, `y1 0..1.85440580`, `z1 0..1.22090121`
  -> origin `(-1, -1, -1)`, lengths `(4.20954395, 3.85440580, 3.22090121)`.
- Rotated-frame check (`v1=0 0 1, v2=-1 0 0, v3=0 1 0`, `all !1-17`): the
  reported native origin equals `o1*u1 + o2*u2 + o3*u3` by hand, and the
  left-handed triple is reported as such.
- Repo-wide suite is unaffected: 1044 passed, 1 skipped.

### Open items

1. **Pre-commit does not cover this directory.**  `.pre-commit-config.yaml`
   scopes ruff to `files: ^(gba_topology2/|tests/)` and runs
   `mypy gba_topology2 tests`, so the gates above were run by hand.  Extending
   the patterns to `steps_ADF_to_bondalyzer/` is a repo-wide change and was left
   for the user to decide.
2. **`Examp_Densf.run` GRID semantics are only partly mirrored.**  In that
   example the fourth column of each direction line is the origin offset
   (`1.0 0.0 0.0 3.0`), not the length.  Our box file is self-describing
   (`ORIGIN` line + `ux uy uz length`) and is an intermediate, not a drop-in
   `densf` deck.  Reconciling the two is the first job of the script-generation
   increment.

### Next increment (agreed scope)

Grid spacing and point counts from a `spacing` key, then assembly of a real
`densf` deck (`ADFFILE`, `OUTPUTFILE`, `GRID`, fields), bohr support, and
optionally running `densf`.

---

## 2026-07-29 — BoxViewer: trame visualisation of atoms + box

### Goal

Interactive 3D check of BoxMaker output: ball-and-stick molecule from the
`.run` file with the padded box (from the densfsetup file) drawn around the
selected subset. Built with the same architecture as
`BondalyzerParaView/trame_viewer.py` (module-level style dicts, trame
`SinglePageLayout` + `VtkRemoteView`, controller/state callbacks).

### Components (`boxviewer/`)

- `style.py` — `COVALENT_RADII` (Cordero, copied from trame_viewer),
  `CPK_COLORS`, `BALL_AND_STICK_SCALE = 1.05`, bond cutoff factor 1.15,
  outline scale 1.15, box/outline colours.
- `bonds.py` — `parse_bond_orders` (depth-aware `BondOrders` block parser,
  same nesting discipline as `boxmaker.runfile`), `detect_bonds` (geometric
  fallback), `resolve_bonds` (file bonds, else geometric; source reported).
- `scene.py` — pure VTK, headless-testable: per-element sphere glyph actors
  (CPK colours), bond tubes (half at midpoint), cyan subset outlines
  (enlarged spheres + front-face culling), box as 12 tube edges.
- `app.py` — trame app: Open .run / Open setup (native dialogs), Reload,
  Box/Subset toggles, Reset camera, status line. Errors update the status
  and keep the last good scene.
- `BoxViewer.py` — CLI: `uv run python BoxViewer.py [run] [setup]
  [--server] [--port]`.

### Decisions

- Bonds: `BondOrders` block when present (Arwen decks carry it), geometric
  fallback otherwise; status line reports which was used.
- Subset emphasis: all atoms keep CPK colours; selected atoms get a cyan
  shell (scale 1.15, front-face culled) — no transparency.
- Minimal UI first: no PNG export, no labels, no file browser.

### Discoveries

- `state.trigger("name")` is `None` before the layout is built; wire
  callbacks with `@state.change("key")` (parameter name must equal the
  state key) and `@ctrl.add("name")` instead of `state.add_controller`.
- `vtkTubeFilter` emits `NumberOfSides` (12) cells per input line — tests
  must count tube *cells*, not edges.
- Glyph point-data arrays must be built with sequential point ids; using
  `atom.index - 1` breaks for subset glyphs (out-of-range tuples).
- VTK's typed stubs expose `GetProducer()` as `vtkAlgorithm`; narrow with
  `isinstance` before `GetOutput()` for mypy.
- Live smoke test: server answers HTTP 200 and the status line reads
  "33 atoms, 33 bonds (file) | box around B23, C26, C28, C30 ...".

### Tests

`tests/test_style.py`, `tests/test_bonds.py`, `tests/test_scene.py` (29 new;
suite total 158). Scene tests render offscreen and pick at box-edge midpoints
(orange pixels) and empty space (background) to prove the box is visible.

### Next steps

- Grid slicing inside the box; Densf grid spacing input; densf deck assembly.
- Optional: PNG export, atom labels, colour-by-element toggle.

---

## 2026-11-26 — BoxViewer fix: "Connection closed" (server segfault)

### Symptom

Browser opened the trame page, then showed "Connection closed" with a
spinner. The server process died with `SIGSEGV` the moment a browser
connected.

### Root cause (diagnosed via macOS crash reports)

Faulting stack on every connect:
`vtkWebApplication::StillRenderToBuffer -> vtkWindowToImageFilter::RequestData
-> memmove` at a null pixel buffer.  A minimal trame app with a single cone
reproduced it, and the existing `BondalyzerParaView/trame_viewer.py` crashes
the same way on this machine — so it is **environmental, not app code**:
Intel MacBook Pro, macOS 26.6, x86_64 Python 3.12, VTK 9.7.0 wheels —
server-side offscreen OpenGL2 rendering (used by `VtkRemoteView`) is broken
in this combination.

Bisecting showed plain `vtkRenderWindow.Render()` + `vtkWindowToImageFilter`
crashes even for a bare cone; the BoxViewer scene itself renders fine in
isolation.

### Fix

- Switched the view widget from `VtkRemoteView` to **`VtkLocalView`**: the
  server streams scene geometry (JSON) and the browser renders with vtk.js.
  No server-side OpenGL is used, so the segfault path is gone.
- The `vtkOrientationMarkerWidget` is passed to `VtkLocalView(widgets=[...])`
  and kept referenced by `run_viewer` (VTK stores raw pointers; GC'ing the
  widget/interactor is unsafe).
- Status line moved into `layout.footer` (the old fixed-position div inside
  `layout.content` was squeezed into a vertical strip by the flex layout).

### Verified live

Browser connects, molecule + box render, Box/Subset switches toggle actors,
server stays up (port 8921 test).  158 tests, ruff, mypy all pass.

### Notes for future work

- vtk.js local rendering supports the standard pipeline we use (glyphs,
  tubes, per-actor colors).  Picking-based features (atom click) would need
  `picking_modes` on the local view.
- If server-side rendering is ever required (e.g. PNG export), use
  `vtkExport`-style offscreen with Metal backend on Apple Silicon, or run on
  a machine where OpenGL2 offscreen works.

---

## 2026-11-26 — BoxViewer native window fallback (pvpython)

### Why

`trame_viewer.py` documents running under ParaView's bundled Python
(`/Applications/ParaView-6.2.0-RC1.app/Contents/bin/pvpython`).  Checked that
environment: pvpython is Python 3.12.7 x86_64 with VTK 9.7.0 (same VTK as
the repo venv) and **no trame** — so `trame_viewer.py` there uses its
`run_native_vtk_window` fallback, not the web app.  Key discovery: **on-screen
OpenGL works fine** on this machine (macOS 26, Intel); only *offscreen*
rendering crashes.  BoxViewer's scene builder renders cleanly under pvpython.

### Change

- New `boxviewer/native.py`: `create_native_scene()` (window + interactor +
  orientation widget + `build_scene`, returns a `NativeScene` bundle that
  keeps every VTK object referenced) and `run_native_window()` (prints the
  status line, `Render()`, `interactor.Start()`).  `sys.argv` is normalised
  at import for pvpython compatibility.
- `BoxViewer.py`: `--native` flag forces the window; when trame is missing
  the CLI falls back to the native window automatically (files required in
  that mode) instead of exiting with an error.
- `tests/conftest.py`: added `MINI_SETUP`/`mini_setup` fixture;
  `tests/test_native.py`: 4 tests (scene contents, on-screen window,
  missing-file and bad-file paths).  Suite: 162 passed.

### Verified

- `pvpython BoxViewer.py Arwen/Arwen_TS.run densftest.text` → prints the
  fallback notice + status line, window opens and stays alive.
- venv `--native` → same, with trame installed.

---

## 2026-11-26 — BoxViewer: atom-size slider

- `SceneActors` now records `(vtkGlyph3D, base_scale_factor)` for every
  sphere-glyph actor (atoms and subset outlines) and exposes
  `set_atom_scale(factor)` / `atom_scale`; the factor multiplies each
  element's CPK base diameter, so relative sizes are preserved.  Bonds and
  the box are untouched.
- trame toolbar: `VSlider` bound to state key `atom_scale` (0.2–2.0,
  step 0.05, `thumb_label="always"`); `@state.change("atom_scale")` calls
  `scene.set_atom_scale` + `view.update`.  `rebuild()` re-applies the
  current slider value to the fresh scene.
- Tests: 4 new in `test_scene.py` (default 1.0, factor applied to all
  glyphs, single-atom bounds double with the scale, rescale after
  `clear_scene` is a no-op).  Suite: 166 passed.
- Verified live: slider at 1.50 grows balls + cyan shells, 0.50 shrinks
  them; bonds/box unchanged; server stable.
- Note: glyph bounds include atom-center spread, so the bounds-doubling
  test uses a single-atom selection (outline glyph) where width == sphere
  diameter.

---

## 2026-11-26 — BoxViewer: slider fix + left options drawer

### Symptom

The atom-size slider "was not responding", and the toolbar was getting
crowded.

### Diagnosis (live, with Playwright against the running server)

- The toolbar `VSlider` was squeezed to a **35 px track** (the inline
  "Atom size" label + `max-width: 170px` + flex toolbar).  Grabbing a 20 px
  thumb inside a 35 px track is nearly impossible, so the widget read as
  dead; keyboard/drag worked when hit precisely.
- Each `state.change("atom_scale")` pushed a full scene update
  synchronously; measured cost ~10-20 ms per push (glyph re-tessellation +
  geometry stream), which adds lag during drags.

### Fix

- `app.py`: switched `SinglePageLayout` -> `SinglePageWithDrawerLayout`
  (300 px, starts open, hamburger toggles it).  The drawer holds a
  **Display** section (Atoms / Bonds / Subset / Box switches, from the new
  `VISIBILITY_SWITCHES` table), the **Atom size** slider (full drawer
  width: 244 px track, ~7x easier to grab), a live `x1.00 of CPK radii`
  readout, the loaded **Files** paths, and **Reset camera**.  The toolbar
  keeps Open .run / Open setup / Reload + camera button, leaving room for
  future options.
- Slider pushes are now **debounced** (`schedule_view_push`,
  `VIEW_PUSH_DEBOUNCE_S = 0.12`): the glyph scale applies immediately
  server-side, and the browser push is coalesced via
  `asyncio.loop.call_later` so a drag triggers one scene stream.
- New `SceneActors.set_group_visibility(map)` applies the whole switch
  state after a rebuild (replaces the per-group calls for box/outlines;
  atoms/bonds switches are new).
- Tests: `test_set_group_visibility_applies_map` (test_scene.py) and
  `tests/test_app_ui.py` (switch table maps to real scene groups, slider
  range brackets 1.0).  Suite: 171 passed.

### Verified live

Track click, thumb drag, keyboard arrows, and rapid drag bursts all move
the slider and the scene (balls + cyan shells scale, bonds/box unchanged);
switches hide/show each group; Reload re-applies scale + visibility;
server stable.

---

## 2026-11-27 — BoxViewer: wire controls to rebuilt scene

### Symptom

The drawer displayed and accepted slider/switch changes, but those controls did
not affect the rendered molecule.

### Diagnosis and fix

- `rebuild()` added actors to the renderer but discarded the `SceneActors`
  returned by `build_scene()`.  The app-level `scene` handle therefore stayed
  empty, so atom scaling and visibility callbacks had no actors to update.
- `rebuild()` now replaces the captured handle with the newly built scene.
  Existing scale and visibility settings are then applied to the live actors.
- `SceneActors.set_atom_scale()` explicitly updates each glyph filter before
  the local view serializes its geometry.  `refresh_view()` no longer silently
  discards view-update errors.

### Verification

- Live BoxViewer: moving the slider to 2.00 visibly enlarges the atoms and
  subset shells; switching Atoms off hides atoms while leaving other groups
  visible.
- Targeted tests: 21 passed; Ruff and mypy passed.

---

## 2026-11-27 — BoxViewer: thinner bond tubes

Reduced the bond tube radius from 0.12 Å to 0.09 Å, reducing tube diameter
to 75% of its former size. Added a scene regression assertion and updated the
BoxViewer README. Targeted scene tests, Ruff, and mypy pass.

---

## 2026-11-27 — BoxViewer: click-to-toggle atom selection

### Behavior

- Clicking an atom toggles its 1-based index in the live selection. Clicking
  bonds, box edges, subset shells, or the background does not change it.
- The fitted box, cyan subset shells, selected-atom list, and displayed origin
  and lengths update immediately. Removing the last selected atom falls back
  to the full molecule.
- The live selection does not modify the loaded setup file; Reload restores the
  file's original selection. DensF input generation remains a future action.
- Structured state values `selected_atom_indices`, `box_origin`, `box_lengths`,
  and `box_pad` retain the current selection and fitted box parameters for that
  future action.

### Implementation and verification

- Enabled `VtkLocalView` point picking and mapped each atom actor's VTK
  reference ID plus picked world position to its nearest source atom.
- Marked bonds, box edges, and subset outlines non-pickable, and rebuilt the
  scene without resetting the camera after a selection change.
- Added unit tests for actor/world-position mapping, toggling, full-molecule
  fallback, and fitted-box changes. Live browser test added and removed an atom
  and confirmed the selected labels and box dimensions updated.
- Validation: 178 BoxViewer/BoxMaker tests passed; Ruff, mypy, and
  `git diff --check` passed.

---

## 2026-11-28 — BoxViewer: enlarge and label coordinate widget

Expanded the upper-right axes marker from a 14% to a 25% viewport square and
set the axis captions to lowercase `x`, `y`, and `z`. Centralized widget
construction so both Trame and native BoxViewer modes use the same size. The
vtk.js view did not render `vtkAxesActor` captions, so the Trame view initially
used a static color key below the marker.

### Follow-up

Replaced the static key with colored 3D arrow and text geometry in one marker
actor, positioning each lowercase label at its axis end. Because the labels
are part of the marker geometry, they rotate with the axes in browser and
native views. Increased the marker viewport by 50%, from 25% to 37.5% square.
Updated tests and documentation.

### Origin anchoring

Added a transparent, symmetric bounds frame around the marker geometry. The
orientation renderer now rotates around the axes' shared origin instead of
the asymmetric bounds center, keeping that origin fixed as the view rotates.

---

## 2026-11-28 — BoxViewer: dynamic box grid counts

Added a 50–300 x-division slider to preview spacing
`D = x-length / x-divisions` and its resulting grid counts.

### Manual spacing

Replaced manual x-division entry with manual spacing in angstroms. A valid
manual spacing overrides the slider-derived spacing and calculates all three
counts with `ceil(edge-length / D)`. Moving the slider clears the manual
override. Spacing and counts update when either control or the fitted box
changes; grid generation is not included in this step.

---

## 2026-11-28 — BoxViewer: write densf.run

Added a drawer toggle that writes a densf run script beside the loaded molecule
`.run` file. It starts from `Examp_Densf.run`, replacing only lines 7–11 with
the current isotropic spacing, grid point counts, and setup directions plus
their axis extents (`count * spacing`). Existing files are preserved; each
toggle activation chooses the next unused name (`densf.run`, `densf_1.run`,
etc.). Turning the toggle off does not delete generated files.

---

## 2026-11-28 — Add a terminal T41 geometry reader

Added `read_t41.py`, a reusable command-line and Python entry point that reads
`Geometry/nnuc`, `Geometry/labels`, and `Geometry/xyznuc` through AMS PLAMS's
`KFReader`. It prints labels and coordinate triples in file order and leaves
coordinate values in their stored units. The README documents invocation from
a separate terminal using `$AMSBIN/amspython`. Tests use a fake KFReader, so
the validation suite does not require an AMS installation.

## 2026-11-29 — Include T41 grid box dimensions

Extended the T41 reader to report `Grid/Start_point`, the x/y/z point counts,
the three grid step vectors, and grid-box side lengths. Each side length is
the norm of its step vector multiplied by `point count - 1`, because the count
includes both end points. Human-readable and JSON output include the origin,
counts, and side lengths; grid records remain in their stored units. A T41
without a `Grid` section still returns its geometry and reports the grid as
absent.

---

## 2026-11-28 — BoxViewer branch: T41 reading through an AMS subprocess

Explored on branch `feat/boxviewer-freeze-box-t41-map` so the current BoxViewer
stays recoverable.  Goal: read a TAPE41 inside BoxViewer and pair its atoms with
the `.run` atoms.

### Facts measured on `Arwen/Arwen.t41` (364 MB)

- `$AMSBIN/amspython read_t41.py` reads it in **3.6 s**: `nnuc = 33`,
  `unit of length = 1.0`, labels grouped **all C, then all H, then B**.
- The `.t41` order is **not** the `.run` order.  Converting `xyznuc` Bohr -> Å
  reproduces the `Arwen_TS.run` coordinates to a maximum deviation of
  **5.7e-15 Å**, and nearest-neighbour assignment is a perfect **bijection**
  (`t41 #7 C <-> run #18 C`, `t41 #33 B <-> run #23 B`).  The correspondence is
  therefore positional; index equality would be silently wrong.
- `unit of length = 1.0` means the stored unit **is** the Bohr, so the scale to
  Å is `unit_of_length * ANGSTROM_PER_BOHR`.  That expression is also a no-op
  for a file that stores `unit of length = 0.5291772109` (i.e. already Å).

### Constraint that shaped the design

`scm.plams` is not in the project venv, and `$AMSBIN/amspython` is Python 3.8,
which cannot import `boxmaker` (`typing.TypeAlias` needs 3.10).  Neither side
can import the other, so `boxviewer/t41_bridge.py` runs
`amspython read_t41.py --json` as a **subprocess** and parses plain JSON.
`read_t41.py` gained `--json` for exactly this; its text table stays the
default.

### Cache decision

A 364 MB read is far too slow to repeat on every viewer open, so each read is
cached in a 2.2 KB sidecar, `<file>.t41.geometry.json`, validated by the
source's size **and** mtime plus a schema tag.  Measured: 3.84 s cold, 0.000 s
warm.  A malformed, stale, or foreign-schema sidecar is ignored rather than
fatal, and a sidecar that cannot be written costs only a re-read.

Interpreter lookup is `$AMSPYTHON`, then `$AMSBIN/amspython`, then the macOS
`AMS*.app` bundle glob.  The subprocess hook is injectable, so the test suite
needs no AMS install.

### Positional atom map

`boxviewer/t41_map.py` pairs the deck atoms with the T41 nuclei: same-element
candidates only, sorted by increasing distance, greedily accepted when both
atoms are free and the distance is within the tolerance (default **0.01 Å**),
and the whole map is accepted only when every atom of both files is paired
exactly once.

Greedy nearest-first, not index order, matters: a deck atom can sit closer to
another atom's partner than to its own, and a test pins that the smaller
separation wins.  Strictness is deliberate -- a partially matching map is the
kind of error that surfaces much later as a designation that is confidently
wrong, so an unpaired atom raises with its label and the reason.

Verified against the real files by an integration test that uses the sidecar
cache (so the suite still needs no AMS): all 33 atoms pair, maximum separation
is below 1e-9 A, and the boron is `B23 (.run) = B33 (.t41)`.

## 2026-11-28 — BoxViewer: Freeze box toggle and dual atom designations

### Freeze box

The drawer's **Freeze box** switch decouples the fitted box from the atom
selection.  Turning it on captures the current box *and* the selection it was
fitted to, clears the selection, and re-renders: box plus whole molecule, no
subset shells.  Clicks then toggle an *inspect* set that only highlights and
lists atoms.  Turning it off restores the captured selection and re-couples.

Two details that needed separating from the existing behaviour:

- `toggle_atom_selection()` deliberately falls back to the **full molecule**
  when the last atom is removed, which is right for box fitting (a box needs
  atoms) and wrong for inspecting, where an empty set is the whole point.  A
  separate `inspect_atom_selection()` has no fallback.
- `atom_selection_for_indices()` rejects an empty selection for the same
  reason, so the display path uses a new `display_selection_for_indices()`
  that permits it.  `build_scene()` already handled an empty selection (it
  simply emits no outline actors).

`render_selection()` now takes the box from the freeze capture when frozen and
from `compute_box()` when coupled, and marks the inspect set while frozen and
the live selection otherwise.  **Reload** always starts unfrozen, matching the
existing rule that Reload returns to the setup file.

### Dual designations

**Open .t41** (and `--t41 PATH`) loads a TAPE41 through the bridge, builds the
map, and the drawer's *Selected atoms* panel shows both identities:
`B23 (.run) = B33 (.t41)`.  A new *T41 mapping* panel reports the atom count
and the largest pair separation.  With no TAPE41 loaded the panel keeps the
plain `.run` labels, so nothing about the existing workflow changes.

### Live verification (browser, real files)

`Arwen_TS.run` + `densftest.text` + `Arwen.t41`:

- Startup: `Arwen.t41: 33 atoms mapped (max Δ 5.65e-15 A)`; selection
  `B23 (.run) = B33 (.t41), C26 = C9, C28 = C10, C30 = C11`.
- Coupled click on an H: selection gains `H16 (.run) = H21 (.t41)` and the box
  refits (origin x -1.000 -> -2.028, lengths 4.210 -> 5.238).
- Freeze: selection clears to `No atoms selected`, box origin/lengths
  unchanged, status reads `BOX FROZEN: clicks inspect atoms only`.
- Frozen click: only `H16 (.run) = H21 (.t41)` listed, box unchanged.
- Unfreeze: the five-atom selection and the frozen box geometry both return.
- Missing `--t41` path: status reports the bridge error, server still starts.

### One trap worth recording

A drawer caption first used Python's `if not box_frozen else` inside a `v_text`
expression.  Vue evaluates that as JavaScript, so the whole layout failed to
mount with `SyntaxError: missing ) after argument list` and the viewer rendered
blank.  `v_text` expressions are JavaScript, not Python.

---

## 2026-11-29 — Workflow revision: the two stages are independent

### Why the mapping and the freeze toggle were removed

The real pipeline is: `.run` -> interactive mesh -> `densf` input -> (external
`densf`) -> `.t41` -> Bondalyzer atom list.  The `.run` and `.t41` halves never
meet: atom selection for Bondalyzer is done **entirely inside the `.t41`**, in
`.t41` coordinates and `.t41` numbering.  The positional `.run` <-> `.t41` map
(`t41_map.py`) and the freeze-box toggle that made that map inspectable both
solved a problem the workflow does not have, so both are deleted
(`refactor(boxviewer): drop freeze-box and .run/.t41 atom mapping`).  The
pre-revision behaviour stays recoverable at commit `bc391c7`.

`t41_bridge.py` is **kept** — a `.t41`-first workflow needs exactly what it
provides (subprocess read under `amspython` + sidecar cache).

### The mesh lives in the `.t41` itself

`read_t41.py` already reads the `Grid` section (`T41Grid`, `_read_grid`,
commit `59fca4a`), and `format_json()` already emits a `grid` key.  Measured on
`Arwen/Arwen.t41`:

- `Start_point` = (0.0566918, 0.0566918, 0.0566918) Bohr
- `nr of points x|y|z` = 271, 256, 109
- `x|y|z-vector` = 0.0569018, 0.0569141, 0.0572167 Bohr
- extents = **8.130 x 7.680 x 3.270 A** at spacing **0.0301 A**

which reproduces `Arwen/densf.run` exactly.  So the `.t41` stage needs no setup
file and no sidecar to draw the mesh box.

### The mesh is a sub-region, not the whole molecule

Only **4 of the 33** `.t41` atoms lie inside the grid box.  That is correct --
the mesh was fitted to `B23, C26, C28, C30` plus 1 A of pad -- and it has two
consequences for the `.t41` stage: the box must **not** be re-fitted when atoms
are clicked (it is the mesh, not a fit), and the camera must frame the whole
molecule so the atoms outside the mesh stay clickable.

`KFReader` has no section-listing API (only `read`, `variable_type`, `word`,
`endian`, `path`), so grid probing must name each record explicitly -- which is
what `_read_grid()` already does.

### The bridge now carries the mesh

`read_t41.py --json` already emitted a `grid` key, but `t41_bridge.py` dropped
it.  `T41Atoms` gains `grid: T41Grid | None` (a local mirror of
`read_t41.T41Grid`, declared here because the project interpreter has no
`scm.plams`), `parse_t41_json()` parses it, and the sidecar writes it back, so
a cached read is identical to a cold one.  `_CACHE_SCHEMA` moves to
`boxviewer-t41-v2`: a v1 sidecar has no grid and must not be served.

Verified on the real file: the existing v1 sidecar is ignored (cold read 4.78 s
under `amspython`), the grid arrives as
`origin=(0.0566918,)*3, counts=(271,256,109), side_lengths=(15.3635, 14.5131,
6.1794)` Bohr = **8.130 x 7.680 x 3.270 A**, and the warm read is 0.0005 s with
an identical grid (sidecar 2563 bytes).

### `t41_scene.py`: the TAPE41 as a first-class viewer input

`RunfileGeometry` and `Atom` are plain frozen dataclasses, so a TAPE41 can be
expressed in the viewer's existing geometry form and every downstream piece
(`build_scene`, `detect_bonds`, `resolve_atom_pick`, `SceneActors`) works
unchanged.  Three functions:

- `t41_geometry()` -- `Atom(index = file order, symbol, xyz in A)`.  The index
  **is** the TAPE41 designation the user asked for: on Arwen the last nucleus
  is `B33`, which is `B23` in the deck.
- `t41_box()` -- the mesh from the `Grid` records, in Angstrom, `pad = 0`.
  `Box.origin_local` must be the native-frame origin (the scene builds corners
  as `origin_local + offsets * lengths` then maps through the frame), so a
  mesh box sets `origin_local = frame.to_frame(origin)` and
  `far_local = origin_local + lengths`.
- `t41_bonds()` -- a TAPE41 has no `BondOrders`, so connectivity is the
  covalent-radius rule.

Measured on the real file: box origin (0.030, 0.030, 0.030) A, lengths
**8.130 x 7.680 x 3.270 A**, 33 bonds, and exactly the 4 atoms
`C11, H22, H30, H31` inside the mesh.

A skewed grid is refused by `make_frame` rather than drawn as a slanted box --
consistent with the rule used everywhere else in `boxmaker` that a bad frame is
an error, never silently repaired.

### Two stages, chosen by the file you load

`state.mode` is `MODE_RUN` or `MODE_T41`, and the toolbar decides it: **Open
.run** / **Open setup** start the mesh stage and clear the TAPE41 path, **Open
.t41** starts the Bondalyzer selection stage and clears the deck paths.  The
stages are independent, so there is no state in which both are live.

In the selection stage the drawer drops the controls that would change nothing
(grid slider, manual spacing, **Write densf.run**) and reports the mesh the
file carries instead.  `toggle_atom_membership()` is used there instead of
`toggle_atom_selection()`: emptying the Bondalyzer list must stay empty, while
the mesh stage keeps its long-standing rule that removing the last atom
restores the whole molecule.

`mesh_spacing()` divides the edge length by `points - 1`, which is what the
TAPE41 `x-vector` means.  Note the densf convention: `densf.run` asks for 271
points at 0.03 A and writes an extent of `271 * 0.03` = 8.13 A, so the spacing
recovered from the file is 8.13 / 270 = **0.0301111 A**, matching the stored
`x-vector` (0.0569018 Bohr) exactly -- it is not the 0.03 that was typed in.

`render_selection()` binds `setup` to a local before narrowing it: it is a
closure variable assigned by the nested rebuild functions, so mypy cannot
narrow the closure variable itself.

## 2026-11-30 — BoxViewer: live browser verification of the two stages

Both stages were driven in a real browser (trame `VtkLocalView`, so picking is
vtk.js in the page, not a server-side render) to confirm the split behaves as
specified end to end.

**Stage 2** (`BoxViewer.py --t41 Arwen/Arwen.t41 --server`): the status bar
reads `Arwen.t41: 33 atoms, 0 selected, 33 bonds (geometric) | 4 of 33 atoms
inside the mesh`, and the drawer shows the mesh panel (`4 of 33 atoms inside
the mesh`, spacing `0.0301111 A`, points `(271, 256, 109)`, box origin
`(0.030, 0.030, 0.030) A` with lengths `(8.130, 7.680, 3.270) A`).  The stage-1
controls (grid slider, manual spacing, **Write densf.run**) are correctly
absent.  Clicking atoms selects and deselects them and the labels carry the
`.t41` suffix (`C6 (.t41)`, `H13 (.t41)`, `B33 (.t41)`); the mesh box
origin/lengths are byte-identical before and after selection, which is the
whole point of the stage.  Clicking empty space leaves the list unchanged.

**Stage 1** (`BoxViewer.py Arwen/Arwen_TS.run densftest.text --server`) was
started as a control and behaves exactly as before: clicking adds atoms
(`C2, C5, B23, C26, C28, C30`), the box refits to the selection, and the grid
preview updates.  The two stages therefore coexist without regression.

### Gotcha: browser-automation click targeting

Automated clicks initially "found" no atoms in stage 2, which looked like a
picking regression.  It was not: the drawer occupies the left of a full-page
screenshot, so screenshot pixel positions do not map linearly onto the canvas.
Derive click targets from the canvas element's bounding box, not the screenshot,
and sweep a grid of points when a single guess misses.  A single `page.mouse.click`
per call is more reliable than a long click loop (long loops return a
`deferredResultId` that can expire).  Hooking `window.trame.trigger` is a
useful way to confirm whether a pick event reaches the Python handler at all.

## 2026-11-30 — Densf line 7 is the grid origin; atom size opens at 0.5

Two corrections to the stage-1 densf writer and the viewer default.

**Line 7 was the spacing; it must be the origin.**  `write_densf_run` wrote the
isotropic spacing on template line 7 (`0.03 0.03 0.03`).  The densf grid block
is: line 7 = grid **origin**, line 8 = point counts, lines 9-11 = the three
direction vectors with their grid extents.  The spacing is not a line of its
own -- densf derives it from each vector's extent divided by its point count.
The reference `Arwen/densf.run` confirms this: its line 7 is `0.03 0.03 0.03`,
which is the box origin (it happens to sit near the origin), and the 0.03
spacing lives in the line 9-11 extents (8.13 = 271 x 0.03, etc.).  `write_densf_run`
now takes an `origin` argument and writes it on line 7; the app passes
`state.box_origin`.  The vector extents are unchanged (`points x spacing`), so
the spacing is still carried correctly.

**Opening atom size 0.5.**  `state.atom_scale` starts at `ATOM_SCALE_DEFAULT`
(0.5) instead of 1.0, so the viewer opens as ball-and-stick.  The scene builder
keeps its neutral 1.0 default -- that is the glyph scale, not the app's opening
value -- so `test_scene.py` is untouched.

## 2026-11-30 — Frozen camera in the browser: the orientation widget was interactive

**Symptom.**  With a scene loaded from the command line, the browser view had
no working zoom -- and in fact no working rotation or atom picking either: the
camera was completely frozen.

**Cause.**  `create_orientation_widget` called `InteractiveOff()` *before*
`SetEnabled(1)`.  `vtkOrientationMarkerWidget::SetEnabled` resets the
interactive flag to ON -- exactly what the startup warning
`Set interactor and Enabled before changing interaction` has been saying all
along.  The widget therefore reached vtk.js through trame's
`serialize_widget` as `{type: "CameraSync", interactive: true}`, and the
client installed the orientation marker as an **interactive** widget that
hijacks the main camera: every wheel/drag/click went to the marker, not the
scene.

**Fix.**  Enable first, then disable interaction (`SetEnabled(1)` followed by
`InteractiveOff()`), so the serializer sends `interactive: false`.  Verified
live: wheel zooms (camera z 22.27 -> 20.24), drag rotates (viewUp changes),
clicks pick atoms (box refits), and the marker still renders in the corner.
`test_scene.py` pins `GetEnabled() == 1 and GetInteractive() == 0` -- note the
widget needs a render window attached for `SetEnabled` to succeed, so the
regression test builds one.

**Lesson.**  A VTK warning printed at startup is a bug report: this one named
the exact ordering rule it was violating.

---

## 2026-11-30 — BoxViewer: Fix toolbar loading camera framing and interaction

### Problem

When launching BoxViewer without command-line arguments (standby mode) and then
loading datasets via the toolbar ("Open .run" and "Open setup"):
1. The rendered molecule overfilled the screen (excessive zoom / incorrect framing).
2. Zooming via mouse wheel/touchpad gesture and keyboard did not work.
3. Clicking on atoms did not toggle selection.
4. Only rotation worked.
When started from the command line with files pre-specified, all features worked.

### Root Cause

In `_init_render_context()`:
- `renderer` (layer 0) is created empty (no actors).
- `orientation_widget` creates an internal auxiliary renderer (layer 1) with an axes actor.
- In `trame-vtk`'s `renderer_serializer`, a renderer is only serialized if `len(dependencies) > 1` (camera + at least one prop/light).
- At startup in standby mode, the main renderer had only a camera (`len == 1`), so `trame-vtk` omitted layer 0 entirely from the initial render window state. Only layer 1 (orientation widget axes) was registered as the first renderer in `vtk.js`.
- When files were loaded later from the toolbar, layer 0 actors were streamed in, but `vtk.js` had bound `this.renderer` to layer 1. Because the orientation axes has fixed bounds `[-1.3, 1.3]`, camera synchronization was broken, causing extreme scaling/framing, disabling zoom, and blocking picking.
- Furthermore, `VtkLocalView` requires client-side camera reset (`view.reset_camera()`) when new geometry arrives dynamically.

### Fix

1. In `_init_render_context()` in `boxviewer/app.py`, call `renderer.CreateLight()` during initialization. This gives layer 0 two dependencies (camera + light) at startup, ensuring layer 0 is always serialized before layer 1 even before dataset actors are loaded.
2. In `app.py`, bind `ctrl.view_reset_camera = view.reset_camera` and invoke `reset_view_camera()` on `render_selection(reset_camera=True)` and `_on_reset_camera()`.


---

## 2026-12-01 — BoxViewer: camera reset raced the scene delta (zoomed-in standby load)

### Problem

After the renderer-serialization fix (2026-11-30), launching BoxViewer in
standby mode (`uv run python BoxViewer.py` with no args) and loading
`Arwen_TS.run` + `densftest.text` from the toolbar rendered the scene with
working zoom/rotate/pick, but the view opened extremely zoomed in on the
molecule.  Command-line loading was unaffected.

### Root cause

`render_selection(reset_camera=True)` calls `refresh_view()` (which is
`view.update()`) and then `reset_view_camera()` (a client-side
`js_call(resetCamera)`) back-to-back.  `view.update()` publishes the
`trame.vtk.delta` event asynchronously and the browser applies the new
geometry in a microtask; the `resetCamera` call therefore raced the delta and
ran against the browser's *stale* scene.  In the standby session the stale
scene contained only the orientation axes (bounds +/-1.3 A), so
`renderer.resetCamera()` framed the camera on the axes -- a camera distance of
a few Angstroms -- and the molecule that arrived a moment later overfilled the
screen.  With a command-line load the scene is built before the view is
mounted, so the first client reset already sees the full scene.

### Fix

`reset_view_camera()` in `boxviewer/app.py` now schedules the client
`resetCamera` on the server event loop after `CAMERA_RESET_DELAY_S` (0.3 s)
via `loop.call_later`, so the scene delta has landed in the browser before the
camera fits the bounds.  Outside a running loop (startup/tests) it falls back
to the immediate call.

### Verification

Standby server on :8906, files set via state + Reload: camera distance after
load is ~21.5 A (was ~4 A framing the axes), the molecule sits centred with
margin, and zoom/rotate/pick all work.  `uv run pytest tests/` -- 293 passed;
ruff and mypy clean.

---

## 2026-12-05 — The `.run` decks left the repository; the tests keep their own data

**What changed.** All ADF/AMS `.run` decks moved to `/Users/meberhar/Development/Data/run-files`
(`Pd.run`, `Pd_mesh3.run`), alongside `../Data/PLT` for the Tecplot datasets. The
workspace keeps source only. `BONDALYZER_RUN_DIR` relocates the directory.

The `Arwen/` working directory is gone from the checkout entirely — `Arwen_TS.run`,
`Arwen.t41`, `arwen_propenyl.conf` and the `.results/` trees are all absent, and they
were never tracked (`*.run` and `*.t41` are git-ignored).

**The rule this repo now enforces.** A test may depend only on data **reserved in the
repository**. `../Data` is ephemeral: git-ignored, hand-managed, absent on a fresh clone.
A test pointed at it passes on one machine and silently skips on every other one, which
is worse than failing.

**What that means here.** The suite is already almost data-free: `conftest.py` writes a
synthetic four-atom AMS deck to `tmp_path`, and 286 of 293 tests use it. The six
`arwen_deck` integration tests are the exception, and `Arwen_TS.run` cannot be reserved
because it exists nowhere on this machine. They stay opt-in, and the skip message now
says where to put the file:

```
Arwen_TS.run not available: reserve it in
.../steps_ADF_to_bondalyzer/tests/fixtures or set BOXMAKER_ARWEN_RUN to its path
```

`find_arwen_deck()` (renamed from `_find_arwen`, exported in `__all__`) checks
`BOXMAKER_ARWEN_RUN` first, then the new reserved `tests/fixtures/` directory, then the
historical `Arwen/` path. `test_bonds.py`'s `skipif` had hardcoded the dead
`Arwen/Arwen_TS.run` path independently of the fixture, so the guard and the fixture
could drift; it now calls the same helper.

`.gitignore` un-ignores `steps_ADF_to_bondalyzer/tests/fixtures/**`, so a deck placed
there is tracked — the directory is small by policy, and `.run` decks are (670 bytes for
`Pd.run`), so that is realistic.

**Documentation.** `README.md` gains a "Where the input files live" section: the
`Arwen/...` paths in the DensfMaker example and the `read_t41.py` invocations point at a
directory that no longer exists, so they are marked as working files and the T41 examples
now take `/path/to/Arwen.t41`.

**Validation.** `uv run pytest -q` in this directory: 286 passed, 7 skipped (6 Arwen deck
+ 1 Arwen TAPE41 sidecar), unchanged from before the move — the tests that were skipping
on the missing deck still skip, now with an actionable message. Full-repo suite: 0 failed,
1275 passed, 7 skipped.

---

## 2026-12-08 — The BoxViewer/T41 branch line is merged into `main`

`main` had not moved since 2026-11-02 while work ran three branches deep. The chain
`main` -> `vertex-finder` -> `feat/boxviewer-freeze-box-t41-map` ->
`feat/basin-vertex-targets` was a single linear sequence (verified with
`git rev-list --count --ancestry-path` and `git cherry`), so it folded back in as one
fast-forward. Full lineage and the verification commands are in
`gba_topology2/journal.md`, entry "Branch lineage consolidated into `main`".

The leg that concerns this directory is `vertex-finder..feat/boxviewer-freeze-box-t41-map`
(15 commits, 2026-11-28 -> 2026-12-02, 19 files, +3126/-132). Its shape is a
build-then-delete cycle worth remembering: freeze-box and position-based `.run`/`.t41`
atom mapping landed, were then dropped in favour of building geometry, mesh box and
bonds directly from a T41 read through an AMS subprocess. The camera fixes -- the
orientation widget hijacking the camera, toolbar framing and zoom, the client reset
racing the scene delta -- are the part that stuck.

Nothing in this directory changes as a result of the merge; the note is here so the
BoxViewer history has a landing date.

---

## 2026-12-08 — Per-directory `AGENTS.md` files for this subproject

**What changed.** Three new agent-context files, documentation only:

- `AGENTS.md` — the subproject overview: the two-stage pipeline, the layout table,
  the cross-cutting invariants, data-location rules, the quality gates, the journal
  discipline, and the open items carried above.
- `boxmaker/AGENTS.md` — the pure-geometry package: module map with the public
  names, `.run`/`densfsetup` format facts, the eight design rules, its tests.
- `boxviewer/AGENTS.md` — the viewer: module map, the thirteen architectural
  invariants (headless `scene.py`, `VtkLocalView`, stage-2-reads-only-the-`.t41`,
  the fixed mesh box, the subprocess bridge and sidecar, the numbered `densf.run`,
  the three camera traps), its tests.

No code, config, or README changed. The READMEs stay the authoritative usage docs;
the new files are the gist plus pointers, matching the pattern of
`BondalyzerParaView/AGENTS.md`, `gba_topology/AGENTS.md` and `gba_topology2/AGENTS.md`
— this directory was the last subproject without one.

**Why the files exist.** Every session in this directory started by re-reading a
931-line journal and three long READMEs before it could safely touch anything. The
facts that matter are short and sharp (numbering, units, `GRID` semantics), and the
ones that are dangerous to lose are the *rationales* for things that look like
defects: the removed `.run`<->`.t41` mapping, the refusal to convert bohr, the mesh
that covers 4 of 33 atoms, the spacing that reads back as 0.0301111 for 0.03.

**Facts established while writing them.**

- **`README.md` is the legacy `DensfMaker` document.** `DensfMaker.py` and
  `test_DensfMaker.py` were deleted in increment 1 (entry above), so the README's
  `python3 DensfMaker.py ...` and `python3 -m unittest test_DensfMaker` commands are
  dead, and its `flattol` near-zero-extent snapping is **not implemented in the live
  code** (`grep -rn flattol --include=*.py` returns nothing). The live zero-span
  behaviour needs no code: `min - pad` / `max + pad` gives `2*pad` centred on the
  axis. The README is still the best reference for `densf` *format* facts, and the
  new `AGENTS.md` says exactly which parts to trust.
- **`Examp_Densf.run` is git-ignored and is a test dependency.** `.gitignore:32`
  (`*.run`) excludes it, `git ls-files` confirms it is untracked, and
  `boxviewer/densf_run.py` uses it as the template that `tests/test_densf_run.py`
  reads through `DENSF_TEMPLATE_PATH` -- 8 tests, all passing here because the file
  exists on this machine. On a fresh clone they fail. Documented as a trap in
  `AGENTS.md` section 4 rather than fixed: adding the template to git means
  un-ignoring one path, and generating it in a fixture means inventing a template
  that is supposed to be the vendor's. Both are the developer's call.
- **Mesh spacing is defined by the x axis**, not by all three: `app.mesh_spacing`
  divides the x length by `x-points - 1` because the densf mesh is isotropic. The
  boxviewer file now says so; "extent / (points - 1)" alone was ambiguous.
- **Baseline for this directory, measured:** `uv run pytest
  steps_ADF_to_bondalyzer/tests -q` -> 286 passed, 7 skipped. The skips are 6
  `Arwen_TS.run` tests (`test_atoms`, `test_bonds`, `test_native`, `test_runfile`
  x2, `test_scene`) plus 1 TAPE41 sidecar test (`test_t41_scene`), each with the
  actionable "reserve it in tests/fixtures" message. `ruff format --check` clean
  (46 files: 38 Python plus the 3 new `AGENTS.md` and 5 READMEs -- ruff 0.16.5 also
  checks fenced Python blocks in Markdown, so a code block in these files has to be
  well-formatted, which is why the count moved from 43); `mypy` clean on `boxmaker`
  (9 files), `boxviewer` (10 files) and `tests`; `ruff check` reports one
  pre-existing `I001` in `tests/test_bonds.py`.
- **Pre-commit does not cover this directory** (`.pre-commit-config.yaml` scopes
  ruff to `^(gba_topology2/|tests/|tools/)`, mypy to `gba_topology2 tests tools`),
  so the four gate commands are written out verbatim in `AGENTS.md` section 5. This
  was already noted as open item 1 of increment 1; it is now stated where an agent
  will read it before committing, and it remains open.

**Verification.** Every command, path, env var, flag, constant and test count in the
three files was checked against the tree: the `BoxMaker`/`BoxViewer`/`read_t41`
invocations against their `argparse` blocks, `AMSPYTHON` -> `AMSBIN` -> `AMS*.app`
against `t41_bridge.resolve_amspython`, `VIEW_PUSH_DEBOUNCE_S = 0.12` and
`ATOM_SCALE_DEFAULT = 0.5` against `app.py`, `NUMBER_FORMAT = "%.8f"` and
`DEFAULT_BOX_SUFFIX = ".grid"` against `report.py`, the click semantics against
`toggle_atom_selection` (full-molecule fallback) and `toggle_atom_membership` (no
fallback), and the per-package `mypy` commands by running them. Suite re-run after
the edits: 286 passed, 7 skipped, unchanged.

**Open items.** Unchanged, and now recorded in `AGENTS.md` section 7: bohr input,
reconciling the box file with real `densf` `GRID` semantics, pre-commit scope. The
`Examp_Densf.run` test dependency is added to that list by section 4.

## 2026-12-18 — BoxViewer ghost surfaces: `reference_id` collisions from per-click scene rebuilds

**Symptom.** In the browser viewer, clicking atoms to expand the selection drew a
gray faceted sheet with vertices at (nearly) every atom position, and after enough
clicks the bounding box filled with box-colored facets. Non-deterministic in click
count; reproduced on the Apple Silicon / Safari 27 machine, never on the Intel /
Safari 26.2.2 machine. `sphere_viewer.py` (trame, redraws scenes) never showed it.

**Root cause.** `trame_vtk.reference_id(obj)` is the raw C++ pointer address
(`obj.__this__[1:17]`). `VtkLocalView` streams scene deltas keyed by that id and
vtk.js mutates the existing proxy when an id it already owns reappears. Every
click ran `clear_scene()` + `build_scene()`; the freed actors' addresses were
recycled by the next allocation (repro: 162/180 ids, 90%, collided across
rebuilds), so the browser applied *fresh points to stale cells* -- a glyph
polydata whose cell topology came from a previous, larger glyph set. That is
exactly the observed sheet through the atom positions, and the box fill (the box
tube input reusing a glyph's stale cells). The array `digest()` cache keyed by
(address, MTime) compounds it. Machine dependence is allocator state, not WebGL:
the collision is produced server-side and repros headlessly with no browser.
Dependency versions were ruled out -- both machines run byte-identical
numpy 2.5.2 / vtk 9.7.0 / trame 3.13.2 / trame-vuetify 3.2.5 / trame-vtk 2.11.16,
so pinning is not a workaround.

**The fix (streaming invariant).** `boxviewer/scene.py` now follows the
`sphere_viewer.py` pattern: actors are created once per file load and updates
mutate the *inputs* in place. `SceneActors.update_selection()` rebuilds each
per-element outline's input `vtkPolyData` points and hides actors whose element
has no selected atoms (a zero-point glyph would stream points over the browser's
stale cells -- visibility rides safely in the actor delta); `update_box()`
retargets the persistent box input's 8 corner points. One outline actor per
element *present in the geometry* is built (fixed set), so a selection change
never adds or removes actors. `app.py render_selection()` takes the incremental
path whenever `scene_built_for is geometry` (the click case) and does a full
teardown/rebuild only on file load; torn-down scenes go on a bounded retire list
(`RETIRED_SCENES_MAX = 3`) so a freed address cannot be recycled under proxies
the browser still holds.

**Tests.** `tests/test_scene_streaming.py` runs the real trame-vtk serializer
headlessly: `test_teardown_rebuild_recycles_actor_ids` pins the bug (the old
path collides; 25 rebuild cycles make the allocator-state-dependent collision
certain), and the incremental tests assert actor identity never changes and
every streamed id belongs to a live object. `test_scene.py` gained coverage for
in-place selection/box updates, empty selections, the outlines toggle skipping
empty elements, and scale surviving updates. Headless end-to-end check against
the real trame server (22-atom deck, 44 clicks expand + shrink): zero actor
identity changes, zero streamed ids outside the live scene.

**Gates.** `uv run pytest steps_ADF_to_bondalyzer/tests -q` -> 295 passed,
7 skipped (baseline 286 + 9 new). `ruff format`/`check` clean on the tree
(the one pre-existing `I001` in `test_bonds.py` left alone); `mypy` clean on
`boxmaker`, `boxviewer`, `tests`.

## 2026-12-26 — Orthogonality default relaxed from 1e-8 to 1e-4

**Symptom.** `BoxViewer.py ~/.../CH3X/CH3I.run densftest.text` refused to start:
`v1 and v2 are not orthogonal: |u.u| = 4.6625e-07 (deviation 2.67142e-05 deg
from 90 deg) exceeds tolerance 1e-08`.

**Facts.** The `.run` was fine; the failure is in `make_frame`, which sees only
the setup-file vectors. `densftest.text` carries the (1,1,1)-family frame typed
to six decimals (`0.788675 -0.211325 -0.57735`, exact values
`0.7886751346 -0.2113248654 -0.5773502692`), giving v1·v2 = −4.66e−07 — a
transcription artifact 47× over the 1e-8 default. A 2.7e−05 deg tilt displaces
a box corner by ~5e−6 A over a 10 A edge: scientifically nil.

**Decision.** Raise `DEFAULT_ORTHOTOL` to **1e-4** in `box.py` and `setupfile.py`
(kept in sync), per the developer: "tolerances of 10^-4 should be more than
adequate." 1e-4 = a 0.0057 deg tilt, ~1e−3 A corner displacement over a 10 A
edge — still refuses genuinely skewed frames (the 45-deg and 1e-3-skew tests
keep passing). The per-file `orthotol` key remains the escape hatch for
anything looser; the never-re-orthogonalise rule (AGENTS.md invariant 4) is
unchanged. Docs quoting `1e-8` updated: `setupfile.py` docstring,
`boxmaker/README.md`, `boxmaker/AGENTS.md`, `AGENTS.md` invariant 4.

**Verification.** `test_default_orthotol_is_tight` (asserted `== 1e-8`) replaced
by `test_default_orthotol_accepts_hand_typed_triples` (builds the exact
six-decimal frame above) and `test_default_orthotol_still_refuses_skewed_frames`
(1e-3 skew refused). Gates: `pytest steps_ADF_to_bondalyzer/tests -q` ->
296 passed, 7 skipped (baseline 295 + 1 net new); `ruff format` clean;
`ruff check` shows only the pre-existing `I001` in `test_bonds.py`; `mypy`
clean. End-to-end: `BoxMaker.py CH3I.run densftest.text` now exits 0, frame
reports `max |u_i.u_j| = 0.00000047`, right-handed, box 6.272 A per edge.
