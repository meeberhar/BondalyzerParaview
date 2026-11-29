# BoxViewer

Interactive 3D check of a BoxMaker result: the molecule from a `.run` file
(ball-and-stick, CPK colours) with the padded box drawn around the selected
atom subset. Built with [trame](https://kitware.github.io/trame/) on the
same architecture as `BondalyzerParaView/trame_viewer.py`.

## Run

```bash
cd steps_ADF_to_bondalyzer
uv run python BoxViewer.py Arwen/Arwen_TS.run densftest.text
```

A browser opens with the scene. Both paths are optional — the toolbar's
**Open .run** / **Open setup** / **Open .t41** buttons pick files at runtime,
**Reload** re-reads both from disk (handy while editing `densftest.text`).
Flags: `--server` (browser stays closed), `--port PORT`, `--native`
(native desktop VTK window instead of the web app), `--t41 PATH` (start with
a TAPE41 whose atoms are matched to the deck).

Rendering uses `VtkLocalView`: the server streams scene geometry and the
browser renders it with vtk.js (no server-side OpenGL, which segfaults with
VTK 9.7 wheels on macOS 26 — see `../journal.md`).

## Native window (no trame)

Without trame installed — e.g. under ParaView's bundled Python — BoxViewer
falls back to an interactive desktop VTK window (same pattern as
`trame_viewer.py`):

```bash
/Applications/ParaView-6.2.0-RC1.app/Contents/bin/pvpython BoxViewer.py \
    Arwen/Arwen_TS.run densftest.text
```

Both file arguments are required in native mode (no toolbar). `--native`
forces the window even when trame is installed.

## What you see

- **Left drawer** (collapsible with the hamburger icon): visibility
  switches for **Atoms / Bonds / Subset / Box**, the **Freeze box** switch,
  the **Atom size** slider, the grid controls, the **T41 mapping** status,
  the paths of the loaded files, and a **Reset camera** button. The top
  bar keeps the file buttons so there is room for future options.
- **Atoms**: spheres at covalent radii (Cordero), CPK colours.
- **Coordinate widget**: the upper-right marker is 150% of its previous size.
  The lowercase **x**, **y**, and **z** labels are 3D geometry attached to the
  corresponding axis ends, so they rotate with the widget in both browser and
  native views. Its origin stays pinned while the view rotates.
- **Click selection**: click an atom sphere to add it to or remove it from the
  live atom list. The fitted box and cyan subset shells update immediately.
  Removing the last selected atom restores the full molecule. The selection is
  kept in the viewer and does not modify the loaded setup file; Reload restores
  the setup file's original atom list.
- **Freeze box**: the drawer's **Box** switch decouples the box from the atom
  selection. Turning it on keeps the current box, clears the selection, and
  shows the box with the whole molecule and nothing selected; clicks then only
  highlight atoms (cyan shells) and list them, and the box, its origin, its
  lengths and the grid preview stay exactly as they were. Turning it off
  restores the selection the box was fitted to and re-couples, so the box
  follows clicks again. **Reload** always starts unfrozen.
- **T41 mapping**: **Open .t41** (or `--t41`) reads an AMS/ADF TAPE41 and pairs
  its nuclei with the deck atoms **by position** — a TAPE41 lists the same
  atoms in its own order (on Arwen: all C, then all H, then B), so index
  equality would silently pair the wrong atoms. A pair is accepted only when
  the element symbols agree and the positions agree within 0.01 Å, and the map
  is accepted only when every atom of both files pairs exactly once; otherwise
  the drawer reports why. The **T41 mapping** panel shows the atom count and
  the largest pair separation, e.g.
  `Arwen.t41: 33 atoms mapped (max Δ 5.65e-15 A)`.
- **Selected atoms**: the active atom labels. With a TAPE41 mapped, each shows
  both designations, e.g. `B23 (.run) = B33 (.t41)`.
- **Fitted box**: the drawer shows box origin and edge lengths. These live
  values are available for a future densF input-file action in the
  `selected_atom_indices`, `box_origin`, `box_lengths`, and `box_pad`
  application state values.
- **Grid**: the drawer's x-division slider (50–300) sets
  `D = x-length / x-divisions` to preview spacing and counts. A manual spacing
  field in angstroms can override that value; moving the slider clears the
  override. For manual spacing, the grid-point vector is
  `(ceil(x-length / D), ceil(y-length / D), ceil(z-length / D))`. Spacing and
  counts update when the divisor, manual spacing, or fitted box changes. Grid
  generation is not yet performed.
- **Densf input**: enabling **Write densf.run** generates a new numbered run
  script beside the loaded molecule `.run` file. It copies
  `Examp_Densf.run`, replacing only lines 7–11 with current spacing, grid
  counts, and the setup's `v1/v2/v3` directions with their corresponding
  grid extents. Existing files are never overwritten: subsequent outputs are
  named `densf_1.run`, `densf_2.run`, and so on. Turning the toggle off keeps
  generated files.
- **Bonds**: tubes from the deck's `BondOrders` block when present,
  otherwise a geometric cutoff (1.15 x sum of covalent radii). The status
  bar reports which source was used. Bond tube diameters are 75% of the
  previous size.
- **Box**: orange frame at the BoxMaker origin with the three edge lengths,
  oriented along the normalised `v1/v2/v3`.
- **Subset**: selected atoms get a cyan shell; the **Subset** switch shows
  only them (plus the box).
- **Atom size**: drawer slider (0.2–2.0, default 1.0) scales the atom and
  outline spheres; bonds and the box keep their size. The scene push is
  debounced (~0.12 s after the drag settles) so dragging stays smooth —
  each push re-tessellates and re-streams the glyph geometry.

## Modules

| File       | Responsibility                                             |
|------------|------------------------------------------------------------|
| `style.py` | Covalent radii, CPK colours, scales, box/outline colours.  |
| `bonds.py` | `BondOrders` parsing, geometric fallback, `resolve_bonds`. |
| `densf_run.py` | Example-template expansion and numbered densf script output. |
| `grid.py` | Grid spacing and grid point count calculations.       |
| `t41_bridge.py` | Runs `amspython read_t41.py --json`, caches the geometry sidecar. |
| `t41_map.py` | Positional `.run` ↔ T41 atom correspondence.          |
| `scene.py` | Pure VTK scene builder (headless-testable, no trame).      |
| `app.py`   | trame application: toolbar, left drawer, file dialogs, status. |
| `native.py`| Native desktop VTK window fallback (no trame / `--native`). |

Geometry, setup-file parsing, and box maths are reused from `boxmaker/`.

## Reading a TAPE41

`read_t41.py` needs AMS's PLAMS `KFReader`, which the project venv does not
have, and `$AMSBIN/amspython` is too old an interpreter to import `boxmaker`
— so `t41_bridge.py` runs the reader as a subprocess and parses its JSON.

The interpreter is found via `$AMSPYTHON`, then `$AMSBIN/amspython`, then the
macOS `AMS*.app` bundle. If neither variable is set and no bundle is
installed, the drawer reports how to set one.

A TAPE41 is large (Arwen's is 364 MB, ~4 s to read), so each read is cached in
a small sidecar, `<file>.t41.geometry.json`, beside the file. The sidecar is
reused only while the source's size and modification time still match, so a
regenerated TAPE41 is re-read automatically; a corrupt or foreign sidecar is
ignored. Sidecars are git-ignored. Tests inject a fake subprocess, so the
suite runs without AMS; the one real-file test skips when the git-ignored
TAPE41 or its cache is absent.
