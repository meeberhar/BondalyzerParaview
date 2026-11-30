# BoxViewer

Interactive 3D picking for the two independent stages that produce a Bondalyzer
input. Built with [trame](https://kitware.github.io/trame/) on the same
architecture as `BondalyzerParaView/trame_viewer.py`.

## The two stages

The pipeline to Bondalyzer is

```
.run  ──(this app, stage 1)──▶  mesh + densf.run  ──(densf)──▶  .t41
.t41  ──(this app, stage 2)──▶  Bondalyzer atom list
```

Stage 1 defines the mesh to compute fields on and writes the `densf` input.
Stage 2 opens the resulting TAPE41, shows the molecule together with the mesh
`densf` actually used, and collects the atoms to analyse.

**The stages are independent.** They share no state, and stage 2 never looks at
a `.run` file: coordinates, atom numbering, and the box all come from the
`.t41`, which is the file Bondalyzer interrogates. So you can start the app
straight at stage 2 whenever a TAPE41 already exists.

The mode is chosen by the file you load — **Open .run** enters stage 1,
**Open .t41** enters stage 2, and loading one clears the other's paths.

```bash
cd steps_ADF_to_bondalyzer
uv run python BoxViewer.py Arwen/Arwen_TS.run densftest.text   # stage 1
uv run python BoxViewer.py --t41 Arwen/Arwen.t41               # stage 2
```

## Run

```bash
cd steps_ADF_to_bondalyzer
uv run python BoxViewer.py Arwen/Arwen_TS.run densftest.text
```

A browser opens with the scene. Both paths are optional — the toolbar's
**Open .run** / **Open setup** / **Open .t41** buttons pick files at runtime,
**Reload** re-reads the loaded files from disk (handy while editing
`densftest.text`). Flags: `--server` (browser stays closed), `--port PORT`,
`--native` (native desktop VTK window instead of the web app).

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

## What you see (stage 1: `.run`)

- **Left drawer** (collapsible with the hamburger icon): visibility
  switches for **Atoms / Bonds / Subset / Box**,
  the **Atom size** slider, the grid controls,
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
- **Selected atoms**: the active atom labels, e.g. `B23, C26`.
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
  `Examp_Densf.run`, replacing only lines 7–11 with the box **origin** (line 7),
  the grid counts (line 8), and the setup's `v1/v2/v3` directions with their
  corresponding grid extents (lines 9–11). The grid spacing is not written on
  its own line — densf takes the origin on line 7 and derives the spacing from
  each vector's extent divided by its point count. Existing files are never
  overwritten: subsequent outputs are named `densf_1.run`, `densf_2.run`, and
  so on. Turning the toggle off keeps generated files.
- **Bonds**: tubes from the deck's `BondOrders` block when present,
  otherwise a geometric cutoff (1.15 x sum of covalent radii). The status
  bar reports which source was used. Bond tube diameters are 75% of the
  previous size.
- **Box**: orange frame at the BoxMaker origin with the three edge lengths,
  oriented along the normalised `v1/v2/v3`.
- **Subset**: selected atoms get a cyan shell; the **Subset** switch shows
  only them (plus the box).
- **Atom size**: drawer slider (0.2–2.0, opening default 0.5) scales the atom
  and outline spheres; bonds and the box keep their size. The viewer opens at
  0.5 so the molecule reads as ball-and-stick before any adjustment. The scene
  push is debounced (~0.12 s after the drag settles) so dragging stays smooth —
  each push re-tessellates and re-streams the glyph geometry.

## What you see (stage 2: `.t41`)

Stage 2 is the Bondalyzer atom list. It is deliberately simpler than stage 1:
the mesh is a fact recorded in the file, not something to be adjusted.

- **Molecule**: the atoms from the TAPE41's `Coordinates` block, in Bohr,
  scaled to angstroms. Bonds are detected geometrically (the TAPE41 carries no
  bond list), and the status bar says `bonds (geometric)`.
- **Mesh box (from .t41)**: the box built from the file's `Grid` records —
  `Start_point`, the three unit vectors, and the point counts. It is **fixed**:
  clicking atoms never refits it, and the sliders and **Write densf.run** of
  stage 1 are absent. The camera frames the whole molecule, not the box.
- **The mesh is a sub-region**: for `Arwen.t41` the mesh is 8.130 × 7.680 ×
  3.270 Å and only 4 of the 33 atoms sit inside it. That is expected — the
  mesh is where `densf` sampled, not a bounding box of the molecule. The drawer
  reports `N of M atoms inside the mesh`.
- **Mesh spacing**: reported as the point-to-point spacing, `extent / (points
  − 1)`. `densf.run` asks for a spacing `D` and `points` samples, and the
  TAPE41 stores the extent `points × D`, so the value recovered from the file
  is slightly larger than the number typed in (0.0301111 Å for the 0.03 Å
  requested for Arwen).
- **Click selection**: click an atom to add it to, or remove it from, the
  Bondalyzer list. Clicking empty space leaves the list untouched — there is
  no "select all" fallback, because an empty list is a meaningful answer here.
- **Selected atoms**: labels in **`.t41` numbering only**, e.g. `C6 (.t41),
  B33 (.t41)`. That numbering is the TAPE41's own atom order, which is grouped
  by element and is *not* the deck order: `B33 (.t41)` is `B23 (.run)`. Use the
  `.t41` labels when filling in the Bondalyzer input.

## Modules

| File       | Responsibility                                             |
|------------|------------------------------------------------------------|
| `style.py` | Covalent radii, CPK colours, scales, box/outline colours.  |
| `bonds.py` | `BondOrders` parsing, geometric fallback, `resolve_bonds`. |
| `densf_run.py` | Example-template expansion and numbered densf script output. |
| `grid.py` | Grid spacing and grid point count calculations.       |
| `t41_bridge.py` | Runs `amspython read_t41.py --json`, caches the geometry sidecar. |
| `t41_scene.py` | TAPE41 → viewer geometry, mesh box, geometric bonds.    |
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
