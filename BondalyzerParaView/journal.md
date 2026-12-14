# Development Journal: `BondalyzerParaView`

This journal tracks atomic engineering units, decisions, empirical findings, and
validation milestones for the legacy viewer/converter scripts, starting with the
trame viewer work. Standards: root `/AGENTS.md`.

---

## Work Log

### [Entry 001] GBA Atom Contours for all atoms; wireframe default off (2026-12-09)

- **Objective**: In the GBA TOOLS tab, Atom Contours mode showed flood/contours on
  exactly one atom (the dropdown selection appeared to do nothing), while Basin
  Patches correctly showed all atoms. Requested: contours on *all* atoms, selection-
  independent; Show Sphere Wireframe default disabled.
- **Root cause** (`trame_viewer.py`, evidence: `.probe/probe4_repro.py` on arwen):
  `populate_dataset_pipeline()` builds the full per-atom actor set for every
  `AtomSphereData` zone but registered only the **last** atom by overwriting single
  `pipeline_data` keys (`gba_sphere_poly`, `gba_atom_contour_filter`, ...);
  `update_gba_patches()` consumed only those keys. The dropdown's
  `selected_gba_atom_id` never entered the contour path.
- **Changes**:
  - `populate_dataset_pipeline()`: new `pipeline_data["gba_atom_spheres"]` registry —
    one entry per atom sphere (`atom_id/atom_type/atom_number`, `poly`, `center`,
    `radius`, wireframe/solid/nucleus/flood/contour actors + contour filter). Legacy
    single-sphere keys stay for existing consumers (cleanup, wedge fallback, camera
    focus) and are now pinned deterministically to the **first** sphere zone (was:
    accidental last-atom-wins). `clear_pipeline_dataset()` empties the registry and
    removes all per-sphere actors from the renderer.
  - New module-level pure helpers (mypy/pytest-friendly, import-safe):
    `resolve_sphere_field_array(poly, sel_field)` (exact → normalized →
    `matches_field` alias, condensed-parity filtered),
    `compute_contour_levels(f_min, f_max, n_levels, is_log)` (linear + geometric
    with historical floors 1e-4 / 10×min),
    `configure_atom_sphere_contours(sphere, sel_field, n_levels, is_log, show_flood,
    show_contours, show_wireframe, colormap_builder)`.
  - `update_gba_patches()`: contours mode loops the registry — each atom resolves the
    selected field on **its own** mesh and uses **its own** robust 2–98% range
    (measured on arwen: H26 `[0.261, 0.320]` vs C10 `[1.241, 1.341]`, so a shared
    range would flatten every light atom). Basins mode hides all flood/contour via
    the registry. Field missing on an atom → solid (+wireframe) only; warning only
    when **zero** atoms resolve the field.
  - `update_gba_wedge_geometry()`: basin wedge apex now looks up the registry entry
    matching the basin's `AtomType`+`AtomNumber` (was: single legacy center → every
    wedge on a multi-atom dataset apext at one atom's nucleus).
  - `state.gba_show_sphere_boundary` default `True` → **`False`** (Show Sphere
    Wireframe starts disabled; the UI toggle is unchanged).
- **Verification**:
  - `.probe/probe8_verify.py` (arwen, headless): ALL PASS (32 checks) — registry
    6/6, ids == `gba_atoms_list`, legacy keys == first atom, contours visible on all
    6 spheres (4192–6734 cells each, ranges == probe4 baselines, 39 ms per
    contours-mode update), basins mode hides all, wedge lookup per atom,
    `clear_pipeline_dataset` leaves 0 actors.
  - `.probe/probe9_synthetic_plt.py`: minimal synthetic binary `.plt` (two
    AtomSphereData octahedron zones) round-trips through
    `plt_gba_to_vtm.extract_gba_zones_from_plt` — the registry's exact input contract.
  - `tests/test_trame_viewer_gba_spheres.py` (10 tests, committed-fixture policy:
    `.plt` generated in `tmp_path`, no `../Data`): helpers, parity, per-atom disjoint
    ranges, missing-field path, registry cleanup, default-off source pin.
  - Gates: full `pytest` 1659 passed; 3 failures pre-existing/environmental
    (`steps_ADF_to_bondalyzer` ×2 need unreserved `Examp_Densf.run`, also fail on
    `main`; `tests/test_data_paths.py` repo-root-name assert is false in any git
    worktree). `ruff format --check`/`ruff check` clean on gated trees; `mypy
    gba_topology2 tests tools` clean.
- **Known limit**: contours cost is ~5 ms/atom per field/level change → 6 atoms 40 ms,
  ~420-atom Pd datasets ≈ 2–3 s per update (VTK skips unmodified filters). Accepted
  for v1; future: slider debounce, optional shared-range mode.
- **Rejected design**: client-side (vtk.js) contour rendering — trame 3.13.2 /
  trame_server 3.14.0 expose no per-client `restoreState` (broadcast-only state,
  4 MB wslink message cap) and the rewrite exceeds the request; server-side per-atom
  actors mirror the existing Basin Patches pattern (421 actors on arwen).

### Consolidation record (2026-12-09)

- Branch `pendant/trame-viewer-multi-atom-contours` (Pendant worktree
  `.pendant/worktrees/trame-viewer-multi-atom-contours`), branched from `main` at
  `8359531`. Leg (linear, 4 commits): `10ad1d4` fix (multi-atom contours +
  wireframe default + wedge apex + registry), `7beabf1` test
  (`tests/test_trame_viewer_gba_spheres.py`), `f4f2d46` docs (this journal +
  `.plans/`), this consolidation note. Tagged `consolidation/gba-multi-atom-contours`
  at the tip; merged into `main` `--ff-only` after manual smoke test of the viewer
  on arwen (operator-confirmed).

### Open

- Optional follow-ups (not requested): debounced contour sliders, shared-range toggle.
