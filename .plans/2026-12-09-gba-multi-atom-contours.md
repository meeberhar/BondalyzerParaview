# GBA Atom Contours for All Atoms + Wireframe Default Off

Date: 2026-12-09 · Branch: `trame-viewer-multi-atom-contours` · File: `BondalyzerParaView/trame_viewer.py`

## 1. Request (verbatim intent)

- When the GBA TOOLS tab is in **Atom Contours** mode, contours are shown only for one atom
  ("the first atom in the Select GBA Atom dropdown, regardless of which atom is selected").
  Contours should be shown for **all** atoms, regardless of the dropdown selection — the way
  **Basin Patches** mode already shows patches for all atoms.
- The **Show Sphere Wireframe** toggle must be **disabled by default**.

## 2. Root cause (verified, probe4)

`populate_dataset_pipeline()` (trame_viewer.py:1567) iterates **all** `AtomSphereData` zones
(trame_viewer.py:2078–2177) and creates the full per-atom actor set (wireframe, solid, nucleus,
flood mapper/actor, contour filter/mapper/actor), adding every actor to the renderer. But it
**registers only the last atom** by overwriting the same `pipeline_data` keys each iteration:
`gba_sphere_poly`, `gba_sphere_actor`, `gba_sphere_solid_actor`, `gba_nucleus_center`,
`gba_nucleus_actor`, `gba_atom_flood_mapper/actor`, `gba_atom_contour_filter/actor`.

`update_gba_patches()` (trame_viewer.py:2707) reads only those single keys, so contours-mode
rendering is hardwired to that one sphere. Headless repro on arwen
(`.probe/probe4_repro.py`, 6 GBA atoms `['C4','B33','C10','C9','H26','C8']`):

- registered `gba_sphere_poly` center = `[-1.3904, 4.5599, -2.4984]` → **C8, the LAST atom**
  (dropdown default is C4, the first — the widget selection never touches rendering);
- "spheres receiving contours: 1 of 6"; basin patches mode shows 421 patches over all 6 atoms.

Notes:
- `selected_gba_atom_id` (the dropdown) only feeds selection/info paths, never the contour loop —
  which is why the visible result never changes with selection.
- `state.gba_show_sphere_boundary = True` is set at startup (trame_viewer.py:2427) — the
  wireframe-on-by-default behavior.

## 3. Evidence collected (probes in `.probe/`, main-repo venv
`/Users/haiiro/NoSync/BondalyzerParaview/.venv/bin/python`)

| Probe | Finding |
|---|---|
| probe1/2/3 | Zone census of ethene2-5 / arwen plt+vtm: 22 GBA field arrays on VolumeData and AtomSphereData zones (identical name sets); arwen has 6 AtomSphereData zones. |
| probe4 | Repro above. Per-sphere contour cost: **5 ms/atom** (vtkContourFilter, 15 levels, ~6.2k cells/sphere); 6 atoms total **40 ms**. Field array resolution succeeds for every atom incl. H26. **Per-atom robust ranges differ widely** (H26 `[0.261, 0.320]` vs C10 `[1.241, 1.341]`) → contours must be computed per atom on its own 2–98% robust range, matching today's single-atom look. |
| probe5 | VTK mapper API check. |
| probe7 | Evaluated a client-side (vtk.js/WebGL) redesign: sphere-shell grid sampling cost/timing; plus trame API probe. **REJECTED**: installed trame 3.13.2 / trame_server 3.14.0 has **no per-client `restoreState`** (`Server` exposes only broadcast `state` / `force_state_push` / `js_call(ref, method)` — `trame_server/core.py`), state deltas replay to every new client, wslink caps messages at 4 MB (chunked). A client-side mesh pipeline would be a rewrite far beyond this request. Server-side per-atom actors are the minimal, architecture-consistent fix (identical to how Basin Patches already renders 421 actors). |

## 4. Design

### Unit 1 — Per-atom sphere registry (`populate_dataset_pipeline`)
In the `AtomSphereData` branch (2078–2177), keep building the identical per-actor set per zone,
and append to a new list:

```python
pipeline_data["gba_atom_spheres"].append({
    "atom_id": f"{atom_type.strip()}{atom_number}",   # e.g. "C4" — matches molecule_info["gba_atoms_list"]
    "poly": poly_b, "center": nucleus_center, "radius": sr_val,
    "wireframe_actor": actor, "solid_actor": solid_actor, "nucleus_actor": nucleus_actor,
    "flood_mapper": gba_atom_flood_mapper, "flood_actor": gba_atom_flood_actor,
    "contour_filter": gba_atom_contour_filter, "contour_actor": gba_atom_contour_actor,
})
```

Legacy single keys remain (set to the **first** sphere zone, deterministically, instead of the
current accidental last-atom-wins) so every existing consumer keeps working:
cleanup list (2316–2325), wedge center fallback (2939–2946), highlight, camera focus.
`clear_pipeline_dataset()` (1512) resets `gba_atom_spheres = []` and radius default.

### Unit 2 — `update_gba_patches()` contours mode loops over all atoms (2746–2829)
Replace the single-sphere flood/contour block with a loop over `gba_atom_spheres`:
- resolve the target field on **each** atom's poly with the existing parity-aware resolution
  (exact match → `normalize_field_name` → `matches_field`, condensed-parity filter) — extracted
  into a module-level pure helper `_resolve_sphere_field_array(poly, sel_field) -> Optional[str]`
  for testability (probe4: resolves on all 6 arwen atoms);
- per atom: `get_robust_scalar_bounds(array, 2.0, 98.0)` → its own `[f_min, f_max]`;
  levels = `state.gba_num_contours`, scale = `state.gba_scale_type` (log/linear formula unchanged);
  stepped flood CTF construction extracted as pure helper `build_stepped_ctf(f_min, f_max, n)`;
- visibility: flood actor ← `state.gba_show_flood`, contour actor ← `state.gba_show_contours`,
  wireframe ← `state.gba_show_sphere_boundary`, solid + nucleus ← True for **all** atoms
  ("regardless of which atom is selected");
- atom whose poly lacks the field: solid+wireframe only, no flood/contour (graceful; a warning
  notification is emitted only when **zero** atoms resolve the field — today's error path today
  fires for 5 of 6 atoms in a correct multi-atom world).
Basins mode branch (2836–2844): hide all per-atom flood/contour, wireframe per toggle — looped
over the registry (same net behavior as today, applied to all atoms).

Cost (measured): 5 ms/atom/interaction → 6 atoms 40 ms, 26 atoms (ethene4) ≈ 180 ms,
420 atoms (Pd) ≈ 2–3 s per field/level change. Acceptable for v1; VTK skips re-contouring when
inputs are unmodified. Documented as a known limit (future: debounce slider, shared-range mode).

### Unit 3 — Selection paths follow the selection (adjacent latent bug, small fix)
`update_gba_wedge_geometry()` nucleus center (2939–2946) uses the **legacy single** center —
today the last atom — for **every** basin wedge, i.e. wedges for basins on atom C4 get their apex
at C8's center. Fix: look up the registry entry whose `atom_id` matches the basin's
`atom_type+atom_number`, fall back to existing atom-list logic. (Directly in scope: with all
contours visible, per-atom wedge correctness is the remaining selection-dependent visual.)

### Unit 4 — Wireframe default off
`state.gba_show_sphere_boundary = True` → `False` (trame_viewer.py:2427). The dataset-reload
handler (3088–3105) does not re-set it — verified no second site.

## 5. Verification / completion criteria

1. **Headless arwen probe** (extends `.probe/probe4_repro.py`, offscreen renderer):
   - contours mode → visible contour actors == 6, each output > 0 cells; per-atom ranges as in probe4;
   - basin mode → 0 flood/contour/wireframe visible, 421 patches visible;
   - changing `selected_gba_atom_id` does not change contour visibility (all stay visible);
   - fresh state → `gba_show_sphere_boundary is False` and 0 wireframe actors visible; toggle True → 6 visible.
2. **pytest** (new `tests/test_trame_viewer_gba_spheres.py`, committed fixtures only per AGENTS.md §0):
   pure helpers `_resolve_sphere_field_array` (exact/alias/parity/None), `build_stepped_ctf`
   (n, range endpoints, monotone RGB), registry built from a 2-atom synthetic
   `vtkMultiBlockDataSet` + zone METADATA (write `.vtm` in tmp_path via VTK writers, mirroring
   `plt_gba_to_vtm` metadata keys), default `gba_show_sphere_boundary is False`.
3. Gates (AGENTS.md §1): `uv run pytest`, `uv run ruff format gba_topology2 tests tools`,
   `uv run ruff check gba_topology2 tests tools`, `uv run mypy gba_topology2 tests tools` —
   note `trame_viewer.py` lives in `BondalyzerParaView/` (not a mypy-gated tree; ruff is
   pre-commit scoped). Docstrings + `journal.md` entry. Conventional commits per unit.
4. Manual smoke (user, optional): `python BondalyzerParaView/trame_viewer.py <arwen .plt>` →
   GBA tab → Atom Contours: rings on all 6 atoms; dropdown changes only selection/wedge;
   wireframe unchecked at startup.

## 6. Assumptions & non-goals

- "Contours for all atoms" = flood + iso-lines on each GBA atom's own sphere mesh, per-atom robust
  range (probe4-validated), driven by the existing Number-of-levels / log-linear controls.
- Non-GBA atoms have no sphere zone and stay unfloored/uncontoured (unchanged).
- No client-side/vtk.js work, no new dependencies, no trame version bump (evidence §3 rejected it).
- Slider debounce and a global-shared-range option are noted future work, not in scope.
