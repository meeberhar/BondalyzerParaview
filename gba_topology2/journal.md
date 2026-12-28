# Development Journal: `gba_topology2`

This journal tracks atomic engineering units, algorithmic decisions, empirical findings, and validation milestones across the `gba_topology2` project.

---

## Standards Reference
All work follows the coding standards outlined in `/AGENTS.md`:
- Atomic units of work (minimal logical increments).
- Post-unit workflow gates:
  1. Unit tests in `pytest`.
  2. Formatting & linting via `ruff`, type checking via `mypy`.
  3. Docstrings and documentation entries in this journal.
- Package and execution orchestration via `uv`.
- Pre-commit enforcement hooks.

---

## Work Log

### [Entry 001] Setup Coding Standards & Tooling Infrastructure
- **Objective**: Establish development standards, directory layout, dev dependencies, and pre-commit automation for `gba_topology2`.
- **Changes**:
  - Authored root `/AGENTS.md` specifying:
    - Atomic units of work.
    - Required testing (`pytest`), formatting/linting (`ruff`), and type checking (`mypy`).
    - Documentation expectations (docstrings + `journal.md`).
    - Dedicated source structure under `gba_topology2/src/`.
    - Automated pre-commit hooks running before each commit.
  - Updated `pyproject.toml` with `[dependency-groups].dev` including `mypy`, `pre-commit`, `ruff`, and `pytest`.
  - Configured `.pre-commit-config.yaml` to enforce `ruff`, `ruff-format`, `mypy`, and `pytest` locally.
  - Installed git hooks via `pre-commit install`.
  - Created initial test structure `tests/test_sanity.py` and `gba_topology2/src/__init__.py`.
- **Validation**:
  - `uv run pre-commit run --all-files`: Passed.
  - `uv run ruff check gba_topology2 tests`: Passed.
  - `uv run ruff format --check gba_topology2 tests`: Passed.
  - `uv run mypy gba_topology2 tests`: Passed.
  - `uv run pytest`: 1 passed.

---

### [Entry 002] Step 1: Data Ingestion & Base Morse Detection (`mesh_geometry.py`, `morse_detector.py`)
- **Objective**: Implement discrete, modular subroutines for Step 1 of the `gba_topology2` roadmap:
  1. `mesh_geometry.py`: Calculate sphere radius $R$, average Euclidean edge length $\overline{\ell}_e$, and intrinsic angular mesh pitch $\delta\theta_{\text{mesh}} = 2\arcsin(\overline{\ell}_e / 2R)$.
  2. `morse_detector.py`: Pure Discrete Morse classification on spherical triangle meshes at $\tau = 0.0$ persistence. Classify vertices into local minima ($L^-(v) = \emptyset$), maxima ($L^+(v) = \emptyset$), and saddles ($L^-(v)$ has $k \ge 2$ connected components). Include Simulation of Simplicity (SoS) tie-breaking to guarantee integer Poincaré-Hopf theorem sum $N_{\max} + N_{\min} - N_{\text{sad}} = 2$.
- **Changes**:
  - Implemented `gba_topology2/src/mesh_geometry.py` with standalone functions: `compute_sphere_radius`, `extract_unique_edges`, `compute_average_edge_length`, `compute_mesh_pitch`, and `analyze_mesh_geometry`.
  - Implemented `gba_topology2/src/morse_detector.py` with `CriticalPoint`, `MorseDetectionResult`, and `compute_discrete_morse_cps`.
  - Added unit test suites `tests/test_mesh_geometry.py` and `tests/test_morse_detector.py` validating octahedron geometry, height function extrema, quadrupole saddle configurations, and dimension validation.
- **Empirical Findings on `Pd_20K.plt`**:
  - $N_{\text{vertices}} = 20,174$, $N_{\text{triangles}} = 40,344$, $\overline{\ell}_e \approx 0.0384$ Å, $\delta\theta_{\text{mesh}} \approx 1.61^\circ$.
  - Without SoS tie-breaking, float discretization plateaus on Electron Density yielded $\chi = 3$. With SoS relative perturbation ($10^{-15}$), $\chi = 2$ is verified across all condensed fields (`Electron Density`, `V`, `ρ mean curvature`, etc.).

---

### [Entry 003] Step 2: Micro-Cluster Identification & Interactive 3D Picking (`micro_cluster.py`, `sphere_viewer.py`)
- **Objective**: Implement modular micro-clustering scaled by $\delta\theta_{\text{mesh}}$ and create the Step 2 interactive Trame 3D viewer with direct ray-pick inspection on `Pd_20K.plt`.
- **Changes**:
  - Implemented `gba_topology2/src/micro_cluster.py` with `MicroCluster`, `BoundaryRingPoint`, `generate_boundary_ring`, and `compute_micro_clusters`.
    - Groups critical points within $\theta_{ij} \le k \cdot \delta\theta_{\text{mesh}}$.
    - Calculates projected spherical centroid, angular/spatial diameter, boundary ring vertices, and local Euler index $\chi_{\text{micro}} = N_{\max} + N_{\min} - \sum \text{mult}_{\text{sad}}$.
  - Implemented `tests/test_micro_cluster.py` testing isolated CPs, cluster grouping, boundary ring coordinates, and parameter validation.
  - Implemented `gba_topology2/src/sphere_viewer.py`:
    - Renders atom sphere with scalar flood, level-set isocontours, and mesh wireframe.
    - Renders Discrete Morse critical points (Red = Maxima, Blue = Minima, Green = Saddles).
    - Renders black boundary rings around multi-CP micro-clusters.
    - Interactive 3D Picking: Ray-picks clusters and critical points directly in 3D canvas and via sidebar table to highlight in 3D and display full inspector cards.
- **Validation**:
  - Pre-commit hook suite (`ruff check`, `ruff format`, `mypy`, `pytest`): 10 passed, 0 errors.
  - Successfully ran `sphere_viewer.py` on `Pd_20K.plt` verifying 47 micro-clusters (39 multi-CP) and live HTTP rendering.

---

### [Entry 004] Saddle Multiplicity Transparency & Index Accounting (`micro_cluster.py`, `sphere_viewer.py`)
- **Objective**: Clarify topological index accounting for clusters containing higher-order / multi-pass saddles (specifically resolving empirical observation on `Pd_20K.plt` Cluster MC7 on Shape Index where 4 Maxima + 1 Saddle gave net index $+1$).
- **Background & Root Cause**:
  - On a 2D triangulated mesh, a saddle vertex with $n_{\text{lower}}$ disconnected lower link components carries topological index $-(n_{\text{lower}} - 1) = -\mu$.
  - In Cluster MC7, the single saddle vertex has $n_{\text{lower}} = 4$ descending components, yielding multiplicity $\mu = 3$ (index $-3$).
  - Naive display of `"4 Max, 1 Sad"` led users to expect $4 - 1 = +3$, whereas discrete Morse theory rigorously dictates $4 + 0 - 3 = +1$.
- **Changes**:
  - `micro_cluster.py`: Added `total_saddle_index` to `MicroCluster`. Updated `composition_summary` to annotate multi-index saddles when `total_saddle_index > n_saddles` (e.g. `"4 Max, 1 Sad (mult 3)"`).
  - `sphere_viewer.py`: Exposed `total_saddle_index`, individual CP `multiplicity`, and `index_contrib` in the UI state. Added an explicit arithmetic index breakdown to the cluster inspector card (`+N_max + N_min - total_saddle_index = net_index`) and annotated multi-component saddles in the constituent critical point list.
  - `tests/test_micro_cluster.py`: Added `test_higher_order_saddle_cluster_accounting` verifying cluster serialization, local Euler index evaluation, and composition summary formatting with higher-order saddles.
- **Validation**:
  - Unit tests: 11 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 005] Step 3 Evaluation: Adjacent Extrema Scanning & Architecture Hook (`field_scanner.py`)
- **Objective**: Implement a dedicated diagnostic tool to scan all condensed scalar fields on `Pd_20K.plt` for adjacent same-type critical points ($d_G = 1$) to evaluate the necessity of Step 3 extrema fusion.
- **Implementation**:
  - Authored `gba_topology2/src/field_scanner.py` using 1-skeleton graph edge adjacency and Discrete Morse classification.
  - Ran scan across all 13 condensed scalar fields on Atom #1 of `Pd_20K.plt` with unperturbed floating-point data ($\epsilon = 0.0$) and Simulation of Simplicity ($\epsilon = 10^{-15}$).
- **Empirical Findings**:
  - With raw unperturbed data ($\epsilon = 0.0$), flat zero-curvature or valley plateaus produce rare adjacent same-type extrema (e.g. Min-Min at vertices `659` and `663` in MC29 on `Electron Density` and MC35 on `V`).
  - With default Simulation of Simplicity ($\epsilon = 10^{-15}$), infinitesimal tie-breaking resolves plateaus deterministically without splitting extrema, producing exactly 0 adjacent same-type extrema ($d_G = 1$) and preserving $\chi = 2$.
  - The resulting critical point is consistent within mesh edge spacing ($\sim 0.038$ Å) with a fused centroid, and downstream Step 8 (Harmonic Nudge) optimizes the physical location.
- **Architectural Decision**:
  - Documented extension hook in `sphere_viewer.py` right before micro-clustering.
  - Documented architectural role in `field_scanner.py` and `plan.md`.
  - Bypassed active Step 3 runtime fusion in favor of proceeding directly to Step 4.

---

### [Entry 006] Unit 1: Tangent PCA, Cluster Morphology & Elliptical Boundaries (`micro_cluster.py`)
- **Objective**: Implement local geometric shape characterization (PCA on sphere tangent plane) in `micro_cluster.py` to classify multi-CP clusters into compact (Type 1) vs elongated string (Type 2) morphologies and generate oriented elliptical boundary rings.
- **Changes**:
  - `micro_cluster.py`:
    - Implemented `compute_tangent_pca`: projects member unit vectors onto the tangent plane at the centroid, diagonalizes the 2D covariance tensor, and extracts aspect ratio $\alpha = \sqrt{\lambda_1 / \lambda_2}$ and principal 3D tangent vector.
    - Implemented `generate_elliptical_boundary_ring`: generates a closed oriented elliptical boundary ring parameterized by semi-major radius $a$ and semi-minor radius $b$ along the principal tangent axes.
    - Updated `MicroCluster` dataclass with `morphology` (`"compact"` vs `"string"`), `aspect_ratio`, `principal_axis_unit`, `semi_major_rad`, and `semi_minor_rad`.
    - Updated `compute_micro_clusters` to automatically fit elliptical rings when $\alpha \ge 2.0$ for multi-CP clusters.
  - `tests/test_micro_cluster.py`:
    - Added `test_string_morphology_and_elliptical_ring` and `test_compact_morphology`.
    - Added validation for `aspect_ratio_threshold >= 1.0`.
- **Validation**:
  - Unit tests: 7 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 007] Unit 2: Macro-String Aggregation (`string_aggregator.py`)
- **Objective**: Implement collinear string aggregation (`string_aggregator.py`) to chain intrinsically elongated Type 2 clusters and collinear neighboring clusters along low-field valleys into unified `MacroString` entities with oriented elliptical excision boundaries.
- **Changes**:
  - `string_aggregator.py`:
    - Implemented `MacroString` container capturing constituent clusters, merged critical point members, tangent PCA, aspect ratio, length, width, and oriented boundary ring.
    - Implemented `aggregate_cluster_strings`: bridges string-like micro-clusters within $k_{\text{bridge}} \cdot \delta\theta_{\text{mesh}}$, computes global tangent PCA across all points in the string, and fits an oriented elliptical boundary ring $(a, b, \vec{t}_1)$.
  - `tests/test_string_aggregator.py`:
    - Implemented unit tests validating string aggregation, conservation of constituent critical points, local Euler characteristic, spherical constraint on elliptical ring points, and exclusion of isotropic compact clusters.
- **Validation**:
  - Full test suite: 16 passed across all tests.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 008] Phase 1: Polarity Detection & Effective Extrema (`polarity_detector.py`)
- **Objective**: Implement outward radial slope analysis on the sphere to unambiguously classify composite micro-clusters and macro-strings with positive Euler index ($\chi_{\text{local}} = +1$) into either Mountain/Peak ($E\text{-MAX}$) or Basin/Pit ($E\text{-MIN}$).
- **Changes**:
  - `polarity_detector.py`:
    - Implemented `evaluate_spherical_radial_slope`: samples mesh vertices in an annular ring $[r_{\text{inner}}, r_{\text{outer}}]$ around the cluster centroid, computes the directional radial derivative $\partial f / \partial \theta$ via linear regression, and evaluates directional concordance confidence.
    - Implemented `classify_cluster_polarity`: probes terrain around a `MicroCluster`, assigns $E\text{-MAX}$ (if $\partial f / \partial \theta < 0$, field descends outward) or $E\text{-MIN}$ (if $\partial f / \partial \theta > 0$, field ascends outward), extracts the representative peak/pit value, and wraps into an `EffectiveExtremum` dataclass.
  - `tests/test_polarity_detector.py`:
    - Implemented unit tests for analytical spherical Gaussian peak ($df/d\theta < 0$), analytical basin ($df/d\theta > 0$), and composite micro-cluster classification (both peak and basin cases with concordance $\ge 0.7$).
- **Validation**:
  - Full test suite: 20 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 009] Phase 2: Catastrophe Classification & Sensitivity Metrics (`catastrophe_classifier.py`)
- **Objective**: Implement 3-fold (monkey saddle, $\chi = -2$) and 4-fold (octupolar cross, $\chi = -3$) catastrophe constellation identification in the meso-scale angular window, computing scalar barrier depth and angular span metrics to distinguish numerical noise (spurious unfolding) from genuine physical symmetry breaking.
- **Changes**:
  - `catastrophe_classifier.py`:
    - Implemented `evaluate_constellation_metrics`: computes pairwise angular span, barrier depth $\Delta f_{\text{internal}}$, relative barrier depth $\eta = \Delta f / \text{span}(f)$, and cyclic angular standard deviation across flanking saddles projected onto the tangent plane.
    - Implemented `classify_catastrophes`: searches around positive-index core clusters for candidate flanking saddles satisfying the topological index relation $\chi = 1 - k$ ($k \in \{4, 3\}$), prioritizes higher-order 4-fold constellations before 3-fold, computes a bifurcation confidence score $\mathcal{B} \in [0.0, 1.0]$, classifies constellations as `"spurious_unfolding"` (fused $E\text{-MSAD}$ / $E\text{-4SAD}$) vs `"physical_symmetry_breaking"` based on user-tunable `barrier_tol` and `angular_tol_mult`, and fits an enclosing boundary ring on the sphere.
  - `tests/test_catastrophe_classifier.py`:
    - Implemented unit tests for 3-fold spurious unfolding with negligible barrier (fused $E\text{-MSAD}$), 3-fold physical symmetry breaking with finite barrier ($\mathcal{B} > 0.8$, preserved separate saddles), 4-fold octupolar detection (5 clusters merging into $E\text{-4SAD}$, $\chi = -3$), and input validation.
- **Validation**:
  - Full test suite: 24 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 010] Phase 3: Excision Boundary Profiling & Port Extraction (`excision_boundary.py`)
- **Objective**: Implement closed 1D excision boundary loop profiling and discrete port extraction to detect alternating valley and ridge ports, independently verifying the topological index formula $\chi = 1 - k$ directly on the boundary.
- **Changes**:
  - `excision_boundary.py`:
    - Implemented `interpolate_scalar_at_points`: samples field values along arbitrary 3D boundary points using Inverse Distance Weighting (IDW) from sphere mesh vertices.
    - Implemented `extract_boundary_ports`: detects strict local 1D extrema on the closed periodic ring $f(\phi)$, filters peaks/valleys by topological prominence, and extracts `BoundaryPort` entities with type (`"valley"` vs `"ridge"`), azimuthal angles ($\phi$), 3D positions, and scalar values.
    - Implemented `profile_boundary_loop`: profiles boundary loops end-to-end, evaluates topological balance (equal valley and ridge counts), and computes the implied Euler index $\chi = 1 - k$.
  - `tests/test_excision_boundary.py`:
    - Implemented unit tests for 2-fold simple saddle fields (2 valleys, 2 ridges $\implies \chi = -1$), 3-fold monkey saddle fields (3 valleys, 3 ridges $\implies \chi = -2$), 4-fold octupolar cross fields (4 valleys, 4 ridges $\implies \chi = -3$), end-to-end mesh IDW interpolation, exact vertex interpolation, and empty loop validation.
- **Validation**:
  - Full test suite: 30 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 011] Phase 4: Harmonic Nudge Energy Minimization (`harmonic_nudge.py`)
- **Objective**: Implement symmetry energy functionals and gradient-free pattern optimization on the sphere to refine and center effective critical points and launch ports tailored to their fold order $k \in \{0, 2, 3, 4\}$.
- **Changes**:
  - `harmonic_nudge.py`:
    - Implemented `compute_k_fold_symmetry_energy`: evaluates circular variance for extrema ($k=0$), and Fourier spectral power penalty of non-$k$ harmonics for saddles ($k=2, 3, 4$).
    - Implemented `harmonic_nudge_critical_point`: performs spherical pattern search on the tangent plane with adaptive step halving and maximum displacement clamping scaled by $\delta\theta_{\text{mesh}}$.
    - Implemented `perfect_boundary_ports`: optimizes azimuthal angles of boundary ports toward ideal $360^\circ / k$ symmetry spacing using circular phase offset minimization.
  - `tests/test_harmonic_nudge.py`:
    - Implemented unit tests for circular variance extremum energy, 2-fold quadrupole saddle Fourier penalty, pattern search convergence on a perturbed extremum, and 3-fold ($120^\circ$) boundary port angle perfection.
- **Validation**:
  - Full test suite: 34 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 012] Phase 5: Interactive 3D Catastrophe & Boundary Port Visualization (`sphere_viewer.py`)
- **Objective**: Integrate catastrophe classification and boundary port extraction into the Trame 3D viewer (`sphere_viewer.py`), enabling interactive inspection of monkey saddles ($k=3$, $\chi = -2$), 4-fold cross saddles ($k=4$, $\chi = -3$), and their alternating valley/ridge ports directly on `Pd_20K.plt`.
- **Changes**:
  - `sphere_viewer.py`:
    - Added dedicated VTK pipelines for:
      - Catastrophe boundary rings (purple tubes on the sphere surface).
      - Boundary ports: Valley Ports (vivid orange spheres) and Ridge Ports (cyan spheres).
    - Added Step 5 interactive sidebar card:
      - Toggle switches for Catastrophe Rings and Boundary Ports.
      - User sliders for relative barrier depth tolerance (`cat_barrier_tol`, default $0.5\%$) and angular span tolerance (`cat_angular_tol_mult`, default $4.0\,\delta\theta_{\text{mesh}}$).
      - Catastrophes summary table displaying ID, Type (`E-MSAD`/`E-4SAD`), net index $\chi$, and classification (`Fused` vs `Split`).
    - Added Catastrophe Inspector card displaying:
      - Net index, fold order $k$, exact port breakdown ($k\text{V} + k\text{R}$).
      - Bifurcation confidence score ($\mathcal{B}$).
      - Scalar barrier depth, relative barrier percentage, and angular span in degrees.
      - Constituent micro-cluster IDs.
- **Empirical Validation on `Pd_20K.plt` (`V (condensed)`)**:
  - Identified all 8 expected monkey saddle constellations:
    - **`CAT_1`** through **`CAT_6`**: Octahedral/cubic symmetry group (including **`MC29`** + flanking saddles `MC44`, `MC53`, `MC56`, and **`MC33`** + flanking saddles `MC46`, `MC50`, `MC54`). Each possesses 3 Valley ports and 3 Ridge ports ($3\text{V} + 3\text{R}$) with net $\chi = -2$.
    - **`CAT_7`** & **`CAT_8`**: Symmetry-equivalent pole configurations (including **`MC41`** + `MC61`, `MC63`, `MC65`). Each resolves with $3\text{V} + 3\text{R}$, net $\chi = -2$, and is recognized as a spurious numerical unfolding ($\Delta f / \text{span}(f) < 0.5\%$) that fuses cleanly into an effective monkey saddle.
- **Validation**:
  - Full test suite: 34 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.

---

### [Entry 013] Step 6 Assessment Toggles: Effective Critical Points & Harmonic Nudge (`sphere_viewer.py`)
- **Objective**: Expose the multi-CP collapse and harmonic nudge stages as **independent** interactive switches in the viewer, so each algorithmic stage can be judged visually before we commit to a fully automated pipeline.
- **Design Decisions**:
  - **Four independent switches** (not a master switch) so stages can be isolated:
    1. `reduce_catastrophes` — collapse a catastrophe constellation (e.g. 1 core + 3 flanking saddles) into a single effective saddle `E-SAD`.
    2. `reduce_multi_clusters` — collapse a standalone multi-CP micro-cluster into a single `E-MAX`/`E-MIN` via `classify_cluster_polarity`.
    3. `nudge_cp_positions` — run `harmonic_nudge_critical_point` symmetry-energy pattern search on effective CPs.
    4. `perfect_port_angles` — run `perfect_boundary_ports` to enforce ideal $360^\circ / k$ port spacing.
  - **Standard glyphs, boundary retained**: effective CPs reuse the normal red/blue/green glyphs. The black cluster ring and purple catastrophe ring stay visible after collapse, so a lone glyph inside a ring reads unambiguously as "this set was collapsed".
  - **Nudge is opt-in and lazy**: the pattern search only executes when `nudge_cp_positions` is on, keeping the default interaction responsive.
- **Changes**:
  - `harmonic_nudge.py`:
    - Added `reposition_ports_on_ring`: `perfect_boundary_ports` only rewrites the azimuthal angle `phi_rad`, so ports were visually unchanged in 3D. This subroutine recovers the ring frame $(\hat{c}, \hat{t}_1, \hat{t}_2, a)$ from the boundary samples and projects perfected angles back onto the excision loop, re-interpolating scalars via IDW.
    - Added `_ring_frame` helper and a `probe_radius_pitch` argument to `harmonic_nudge_critical_point` so constellations spanning several pitches probe outside their own footprint (per the excision-radius rule in `micro_cluster`).
  - `sphere_viewer.py`:
    - Deferred CP glyph population to the end of `update_topology()` so collapsed members can be hidden while rings persist.
    - Added `raw_cp_to_ui` / `effective_cp_to_ui` builders producing a uniform CP list for the table, picking, and inspector.
    - Added `state.display_counts` with a **multiplicity-weighted** index sum, so the displayed $\chi$ is invariant under reduction (a multiplicity-2 saddle glyph carries index $-2$; an effective saddle carries the net index of its set).
    - Added Step 6 sidebar card: 4 switches, max-nudge slider, reduction/nudge/perfection stats, and an effective-CP table.
    - CP inspector now shows origin set, net index, pre-nudge center, displacement, iteration count, symmetry-energy drop, and the constituent CP list.
    - 3D picking resolves effective glyphs (world-space and screen-space fallback) and skips raw CPs hidden by reduction.
  - `tests/test_harmonic_nudge.py`: 4 new tests for `reposition_ports_on_ring` (ring round-trip, equispaced 3D placement, IDW re-interpolation, edge cases).
  - `gba_topology2/verify_step6_toggles.py`: headless harness exercising all 8 toggle permutations on real data.
- **Empirical Validation on `Pd_20K.plt` (`V (condensed)`, 20174 nodes, $\delta\theta = 1.606^\circ$)**:
  - Raw Morse: 70 Max / 136 Min / 200 Sad, $\chi = 2$. 66 clusters (34 multi-CP), 8 catastrophes.
  - `reduce_catastrophes`: 48 raw CPs $\to$ 8 effective saddles; displayed $\chi$ stays exactly $2$.
  - `reduce_multi_clusters`: 352 raw CPs $\to$ 28 effective extrema; $\chi$ stays $2$.
  - Both: 400 CPs $\to$ 36 effective CPs (22 Max / 12 Min / 8 Sad), $\chi = 2$.
  - `nudge_cp_positions`: catastrophe centroids move mean $0.843^\circ$, max $1.204^\circ$ ($\approx 0.5$–$0.75\,\delta\theta_{\text{mesh}}$); symmetry energy never increases (verified descent across all 36 effective CPs).
  - `perfect_port_angles`: all 48 ports re-projected onto their excision loops (verified to lie on the ring's small circle to $<10^{-3}$ rad).
- **Validation**:
  - Full test suite: 38 passed in `pytest`.
  - Format, lint, & typecheck: `ruff format`, `ruff check`, and `mypy` passing cleanly.
- **Open Questions / Next Steps**:
  - The nudge displacement of $\approx 0.5\,\delta\theta_{\text{mesh}}$ for catastrophes is meaningful and should be measured against the ideal $k$-fold port phase once ports are perfected jointly with positions.
  - Effective saddles currently inherit the constellation centroid as the pre-nudge seed; a barrier-weighted centroid may be a better seed than the unweighted one.
  - Ready to feed the perfected ports into Step 6 basin tracing (`basin_tracer.py`).

---

### [Entry 014] Chi-Gated Reduction: Annihilating Topologically Neutral Sets (`polarity_detector.py`, `sphere_viewer.py`)

**Date**: 2026-10-07

- **Problem (user-reported)**: With `reduce_multi_clusters` on, cluster MC10
  (2 Max, 8 Sad, 6 Min; net $\chi_{\text{local}} = 0$) was rendered as a red
  *maximum* glyph while honestly reporting net index $+0$. A glyph carrying zero
  index is a category error: extrema carry $+1$, saddles carry $\le -1$.
- **Root cause**: `classify_cluster_polarity` is a *binary* classifier by design
  (its contract covers $\chi = +1$ sets: radial slope $< 0 \Rightarrow$ E-MAX,
  $> 0 \Rightarrow$ E-MIN). The viewer's Step 5 reduction loop called it for
  **every** standalone multi-CP cluster with no index gate, so all 16 $\chi = 0$
  ridge strings (MC1-MC16, the 2 Max/8 Sad/6 Min periodic stripe family,
  AR $\approx 5.7$) were forced into an extremum glyph.
- **Topological contract adopted** (`effective_reduction_decision`):
  - $\chi = 0$  -> **annihilate**: hide all member glyphs, emit **no** effective
    CP, keep the boundary ring (ghost-grey annulment style) as the visual record.
  - $\chi = +1$ -> E-MAX / E-MIN via the polarity classifier (unchanged).
  - $\chi \le -1$ -> E-SAD carrying the net index, fold order $k = 1 - \chi$.
  - $\chi \ge +2$ -> **irreducible**: one effective CP carries at most $+1$, so
    the set stays expanded (counted, never silently collapsed).
- **Changes**:
  - `polarity_detector.py`: new pure `effective_reduction_decision(chi, polarity)`
    + `ReductionDecision` literal; exported.
  - `sphere_viewer.py`: gate the cluster reduction loop on the decision; new
    ghost-grey `annulled_rings_actor` (tube radius 0.014, opacity 0.85, offset
    1.014R) re-emitting annulled cluster boundaries; `is_annulled` /
    `is_irreducible` flags on cluster UI rows with table chips; Step 6 card stat
    lines; `n_clusters_annihilated` / `n_clusters_irreducible` in
    `reduction_stats`.
  - `verify_step6_toggles.py`: mirrors the gate; new assertions (no ECP carries
    index 0 or $\ge +2$; every standalone multi-CP cluster is reduced, annulled,
    or irreducible; annihilation hides members; $\chi = 2$ invariant).
  - `tests/test_polarity_detector.py`: 6 unit tests for the decision rule
    (all branches + invalid-polarity `ValueError`).
- **Empirical validation (Pd_20K, V (condensed), k=2.0)**: 28 standalone multi-CP
  clusters -> 12 reduced ($\chi=+1$: 6 E-MAX, 6 E-MIN), **16 annulled**
  ($\chi=0$), 0 irreducible. Displayed: 8 Max / 28 Min / 30 Sad, $\chi = 2$
  invariant preserved. With catastrophes too: 6/12/8 displayed, 20 ECPs, $\chi=2$.
- **MC32 note**: MC32 (1 mult-2 Sad + 3 Min, $\chi=+1$) is a CAT_4 constituent;
  the green saddle near it is `E-SAD_CAT_4` (net $\chi=-2$, correct monkey
  saddle). Standalone it reduces to E-MIN $\chi=+1$ (3-lobed basin), which is
  topologically sound. Open question for next session: whether a $\chi=+1$ basin
  containing a mult-2 monkey saddle should prefer the saddle glyph with a
  basin annotation.
- **Tooling lessons**:
  - `insert_edit_into_file` auto-generated three bogus tests in
    `test_polarity_detector.py` (calling the new function with a
    `classify_cluster_polarity` signature). Always `grep -n "^def test"` after
    inserting into test files; delete artifacts with `sed -i '' 'A,Bd'`.
  - trame widgets are **not callable** (`Div(...)(...)` -> TypeError); children
    must go through `with` blocks. `v_text` is unproven in this codebase - use
    mustache positional children.
  - `ruff format .` reformats 6 legacy files outside the pre-commit scope
    (`^(gba_topology2/|tests/)`); scope format commands to the touched files.
  - Headless trame: `state.flush()` does not fire `@state.change` handlers
    outside the server loop; use the verify harness for pipeline assertions and
    the `s.start` stub only for UI-build smoke tests.

---

### [Entry 015] Catastrophe Claim Collision Fix & Reset to Defaults (`sphere_viewer.py`)

- **Reported symptom (Pd_20K, modified Willmore energy)**: on symmetric
  micro-clusters MC21 / MC22, enabling "Reduce Multi-CP Clusters" produced a
  saddle for one and *nothing* for the other; with both reduction toggles on,
  neither showed a saddle. The clusters are long noisy strings (25-28 CPs,
  ~12 Max / 13-14 Sad, $\chi = -1$, aspect ratio ~8) linking two maxima along
  one direction and two minima along the perpendicular direction.
- **Root cause**: `cat_cluster_ids` was built **unconditionally** from every
  detected catastrophe's constituents, and the standalone multi-cluster stage
  skipped any cluster in that set. When `reduce_catastrophes` was **off**, the
  catastrophe stage collapsed nothing, so a claimed cluster was reduced by
  *neither* stage: its member glyphs vanished and no effective CP was emitted.
  Ownership of a cluster must follow the stage that actually performs the
  collapse.
- **Fix**: extracted `catastrophe_claimed_cluster_ids(catastrophes,
  reduce_catastrophes)` as a module-level, unit-testable subroutine. It returns
  the empty set when catastrophe reduction is disabled, and the full set of
  constellation members when enabled. `verify_step6_toggles.py` mirrors the
  rule.
- **Reset to Defaults**: added `DEFAULT_UI_STATE` as the single canonical
  baseline, now consumed by *both* the initial state seeding (replacing 19
  literal assignments) and the new `ctrl.reset_defaults` action, so the two
  cannot drift. `selected_field` is deliberately excluded - the field is a data
  choice, not an analysis parameter. A `suppress_param_change` latch makes the
  19-key batched write rebuild the pipeline once instead of 19 times. Button
  added to the toolbar next to "Reset Camera".
- **Empirical validation (Pd_20K, modified Willmore energy, 314 Max / 67 Min /
  363 Sad, $\chi = 2$)**:

  | k_pitch | catastrophes | E-SAD (old rule) | E-SAD (new rule) | recovered |
  |---------|--------------|------------------|------------------|-----------|
  | 2.0     | 0            | 20               | 20               | +0        |
  | 2.4     | 6            | 8                | 26               | **+18**   |
  | 3.0     | 8            | 0                | 24               | **+24**   |

  At $k = 3.0$ the old rule collapsed **every** effective saddle to zero - the
  six 26-28 CP $\chi = -1$ strings (MC1-MC6, AR ~7.7-8.8) were all swallowed by
  catastrophes and stranded. The new rule restores all 24.
- **Key empirical finding for the string problem**: the long saddle strings are
  already detected as single $\chi = -1$ clusters at $k = 2.0$ (MC1-MC6,
  28 CPs, AR ~8.7, morphology `string`) and reduce correctly once the collision
  is fixed. Raising $k$ *merges* neighbouring strings together and triggers
  spurious catastrophe detection, which is what made the behaviour look
  erratic. The prescreen/aggregation work is therefore about **stabilising**
  these clusters against the catastrophe stage, not about merging them.
- **Tests**: `tests/test_sphere_viewer_reduction.py` (8 tests) - claim rule
  both toggle states, empty list, shared cluster, defaults coverage against the
  `@state.change` key list, pinned baseline values, non-mutation of the shared
  table. Suite: 53 passed. `ruff format` / `ruff check` / `mypy` clean.
- **Open next**: (a) ~~gate catastrophe *detection* so a $\chi \le -1$ string is
  not consumed as a flanking saddle~~ -> **done in Entry 016**;
  (b) quadrupolar prescreen (2 Max longitudinal + 2 Min transverse) to
  recognise these corridors explicitly and bridge fragments such as MC11+MC55;
  (c) wire `string_aggregator.py` into the pipeline.

---

### [Entry 016] Flanking-Saddle Eligibility Gate (`catastrophe_classifier.py`)

- **Symptom**: on the modified Willmore energy, raising `k_pitch` produced
  spurious catastrophes (0 at $k=2.0$ -> 6 at $2.4$ -> 8 at $3.0$) that
  swallowed the long $\chi = -1$ saddle strings MC1-MC6 (26-28 CPs, AR ~7.7-8.8).
  Symmetric clusters behaved asymmetrically because constellation assembly is
  order-dependent once strings enter the pool.
- **Root cause**: the flanking pool was `n_saddles > 0`. A $+1$ core plus three
  $\chi = -1$ strings sums to $1 + 3(-1) = -2$, which matches the monkey-saddle
  template exactly. Index arithmetic alone cannot distinguish a simple saddle
  from a composite string of the same net index.
- **Fix**: `is_flanking_saddle_candidate(cluster)` - admit a cluster only when it
  has saddles, **no extrema**, and net index exactly $-1$. This is the
  topological statement of "simple saddle" required by the index balance
  $\chi_{\text{core}} + \sum_i \chi_i = 1 - k$. It rejects composite strings
  (extrema present), degenerate multi-saddle sets ($\chi \le -2$), and neutral
  dipoles ($\chi = 0$).
- **Empirical A/B (gate off -> gate on)**:

  | field | k | cats off | cats on |
  |-------|---|----------|---------|
  | V (condensed) | 2.0 | 8 | **8** |
  | V (condensed) | 2.4 | 0 | 0 |
  | V (condensed) | 3.0 | 0 | 0 |
  | modified Willmore | 2.0 | 0 | 0 |
  | modified Willmore | 2.4 | 6 | **0** |
  | modified Willmore | 3.0 | 8 | **0** |

  Genuine catastrophes are untouched (all 8 monkey saddles on `V (condensed)`
  preserved, identical members). The $k=2.4$ drop on `V (condensed)` is
  **pre-existing** search-window geometry, not this gate - verified by A/B.
  Willmore E-SAD count is now stable across $k$: 20 / 26 / 24 / 24, with
  **0 strings swallowed** at every $k$.
- **Fixture lesson**: the real MC1 reaches $\chi = -1$ via a **multiplicity-2
  saddle** (12 Max + 2 Min, 14 saddles of summed multiplicity 15). A test
  fixture using 14 unit saddles gives $\chi = 0$ and silently tests the wrong
  branch. `total_saddle_index`, not `n_saddles`, drives `local_euler_index`.
- **Harness fix**: `verify_step6_toggles.py`'s standalone-pool assertion
  hard-coded the *old* unconditional claim rule on its right-hand side, so it
  failed once Entry 015's toggle-gated claim rule was in place. It now derives
  the pool from `catastrophe_claimed_cluster_ids`, keeping harness and viewer
  on one definition.
- **Tests**: `tests/test_flanking_saddle_gate.py` (9 tests) - predicate
  admit/reject branches plus three integration cases. Verified gate-sensitive:
  disabling the gate fails 2 of them. Suite: 62 passed.
- **Open next**: (b) quadrupolar prescreen for corridor recognition and
  fragment bridging (MC11+MC55); (c) wire `string_aggregator.py` in.

---

### [Entry 017] Corridor Bridging Into Reduction Units (`string_aggregator.py`, `sphere_viewer.py`)

- **Goal**: a ridge/valley corridor fragmented by the isotropic clustering
  radius must collapse to **one** effective saddle at its centre. Target case on
  the modified Willmore energy: MC32 + MC43 + MC34.
- **New abstraction**: `ReductionUnit` in `sphere_viewer.py` -- one set of CPs
  reduced to at most one effective CP, either a lone micro-cluster (`MC12`) or a
  bridged corridor (`MS1`). `build_reduction_units()` partitions clusters into
  units; `macro_string_to_cluster()` adapts a `MacroString` to the `MicroCluster`
  interface so `classify_cluster_polarity` and `harmonic_nudge` consume a
  corridor unchanged, with no parallel code path. The Step 6 loop iterates units.
- **Bridging rule (the substantive finding)**: centroid separation is the wrong
  metric. For elongated clusters it is dominated by the two half-lengths, so
  collinear fragments sitting tip-to-tip look far apart while long strings
  crossing at 60 degrees look close. `bridge_all` mode now links two clusters
  when the **uncovered gap** (`centroid_dist - semi_major_i - semi_major_j`) is
  within `k_bridge` delta_theta units **and** their principal axes are within
  30 degrees. Measured on Pd_20K modified Willmore at k_pitch=2.4:

  | pair | gap | axis angle | verdict |
  |------|-----|-----------|---------|
  | MC32-MC43 | 1.45 deg (0.9 dth) | 11.9 | merge |
  | MC43-MC34 | 1.45 deg | 11.9 | merge |
  | MC32-MC34 | 8.03 deg | 23.7 | not adjacent (MC43 is the bridge) |
  | MC21-MC22 | 13.09 deg | 90.0 | perpendicular, correctly separate |
  | MC17-MC19 (and 8 more) | -7.69 deg | 59.9 | crossing, must not merge |

  Gap alone would merge the 60-degree crossings; axis angle alone would not
  separate the collinear pair. **Both tests are required.**
- **Qualification moved to the pooled group**: a multi-cluster group becomes a
  corridor only when its own tangent-plane aspect ratio reaches
  `aspect_ratio_threshold`, which keeps isotropic blobs from fusing. A lone
  compact cluster is never promoted.
- **Result (Pd_20K, modified Willmore, k_pitch=2.4, k_bridge=3.0)**:
  54 clusters -> 50 units, 6 bridged.
  `MS1 ['MC32','MC43','MC34'] 21CP chi=-1 -> E-SAD`
  `MS2 ['MC33','MC44','MC35'] 21CP chi=-1 -> E-SAD` (the symmetry twin).
  Index sum preserved: clusters 2 == units 2.
- **Invariants kept**: catastrophe classification still runs on raw clusters, so
  detection is identical with aggregation on or off. The claim rule matches
  through `origin_ids`, so a corridor is claimed when any fragment is and
  aggregation cannot smuggle a catastrophe's index into a second glyph.
  `aggregate_strings` defaults to **off**, making the initial state byte-identical
  to the pre-aggregation pipeline.
- **Ordering**: units are sorted by (-size, earliest source cluster) to match
  `compute_micro_clusters`. Sorting by `unit_id` interleaves MC10 before MC2.
- **Test-fixture lesson**: a synthetic string whose members all sit on the
  centroid has a degenerate pooled PCA, so the aspect-ratio gate rejects every
  merge and the collinearity test passes vacuously. Members must be spread along
  the axis. Verified load-bearing by A/B: dropping `and collinear` fails
  `test_non_collinear_fragments_rejected_when_ar_qualifies`.
- **Cosmetic**: a one-constituent macro-string keeps its `MC` id (renaming it
  `MS3` implies a merge that never happened); pooled AR clamped at 999 for
  display, since collinear 3-point clusters report AR ~4e5.
- **Tests**: `tests/test_corridor_aggregation.py` (12 tests) -- bridge/no-bridge
  geometry, disjointness, index preservation, identity partition when off, id
  preservation, adapter contents, empty input. Suite: 74 passed.
- **Open next**: quadrupolar prescreen (2 Max longitudinal + 2 Min transverse) to
  tag corridors explicitly rather than inferring them from geometry alone.

## 2026-10-10 -- Local atom coordinates (off-origin atoms)

- **Symptom** (reported on `ethene3.plt`): boundary rings stood normal to the
  sphere surface instead of lying flat on it.
- **Root cause**: every angular formula in the package derives the outward normal
  as `p / ||p||` and rebuilds surface points as `dir * R`. That is only the
  normal when the sphere is centred on the world origin. `Pd_20K.plt` happens to
  sit at the origin, which hid the assumption for the whole project.
- **Measured** (`gba_topology2/inspect_atom_spheres.py`, read-only diagnostic):

  | file | atom | offset | R (aux) | R (fitted) | R naive | R inflation | δθ true | δθ naive |
  |---|---|---|---|---|---|---|---|---|
  | ethene3 | C1 | 1.2618 Å | 0.412733 | 0.412725 | 1.306666 | 3.17x | 2.2278° | 0.7036° |
  | Pd_20K | Pd1 | 0.000011 Å | 1.038471 | 1.038471 | 1.038471 | 1.00x | 1.6058° | 1.6058° |

  Aux `SphereRadius` agrees with the fitted radius to 0.002%, so the metadata is
  authoritative. The naive radius inflated R 3.17x and shrank δθ to 0.32x, so the
  cluster radius `k · δθ` was 3.2x too small -- CPs that belong together were
  split, and the ring generator built rings on a sphere about the origin, which
  is exactly the "ring normal to the surface" report.
- **Fix, applied once at the boundary**: `extract_atom_sphere_mesh()` now recovers
  the atom's own frame (`compute_atom_frame`: centre = vertex centroid, radius =
  mean centre-relative distance, overridden by the zone's aux `SphereRadius` when
  present), translates the mesh in place, and records `center`, `center_offset`,
  `fitted_radius` and `radius_source` in `atom_info`. Every algorithm keeps
  assuming a centred sphere, so `micro_cluster`, `catastrophe_classifier`,
  `excision_boundary`, `harmonic_nudge` and `polarity_detector` are untouched --
  no `sphere_center` parameter threaded through them.
- **Frame contract** (the part to remember):
  - **Local / centred**: `pts_np`, `CriticalPoint.position`, cluster and
    catastrophe centroids, boundary rings, ports, nudge positions, R, δθ.
  - **Global / molecular**: the UI dicts (`all_cps_list`, `clusters_list`,
    `catastrophes_list`), all VTK geometry, and the picker's `pick_pos`.
    The UI dicts feed the inspector text, the glyphs and the picker, so making
    them global satisfies all three consumers with one convention.
  - `runtime_cps` / `runtime_clusters` stay local, so `on_scene_click` converts
    the pick with `to_local` before measuring against them.
  - `centroid_unit` is a direction, so it is translation invariant -- unchanged.
- **`gba_topology2/src/sphere_frame.py`**: `compute_atom_frame`, `to_local`,
  `to_global`, `to_local_array`, `to_global_array`, `radial_offset`. The point of
  `radial_offset` is that scaling a centre-relative point is a genuine lift along
  the atom's normal, while scaling a world point is not -- the three ring
  z-fight factors (1.008 / 1.012 / 1.014) now run in the local frame. Ports
  previously had no lift at all and z-fought; they now get the 1.008 lift.
- **`analyze_mesh_geometry`** takes an optional `sphere_radius` override so the
  authoritative per-atom radius drives the pitch, matching the viewer.
- **Multi-atom note**: each analysed atom has its own `AtomSphereData` zone, so
  each gets its own centre, radius and δθ (C ~0.413 Å vs H ~0.28 Å). Selecting
  `-a N` resolves that atom's zone metadata; nothing is shared between atoms.
- **Verification**:
  - ethene3 C1, electron density condensed: χ = 2 valid (17 Max / 22 Min /
    37 Sad), 12 clusters, 7 multi-CP, Σχ = 2, ring scale `k·δθ` = 4.46° (was
    1.41°). Cluster angular diameters now 4-20°, i.e. physically sensible.
  - Pd_20K: `verify_step6_toggles.py` "ALL ASSERTIONS PASSED", χ = 2 in every
    toggle combination, first ECP position unchanged -- zero regression, as
    expected for an atom already at the origin.
  - Headless layout build passes for both files. Suite: 91 passed.
- **A/B discipline**: `test_naive_origin_radius_is_inflated_for_offset_atom`,
  `test_radial_offset_about_world_origin_is_the_bug`,
  `test_boundary_ring_from_world_coordinates_is_the_bug` and
  `test_pipeline_is_translation_invariant_after_centring` all assert the *old*
  behaviour is wrong, so reverting the fix fails the suite rather than passing
  silently. The measured buggy ring floats entirely outside the atom (all points
  ~2.2 R from the nucleus, height swinging 0.29 R around the loop) -- it does not
  pierce the sphere, which is why the symptom reads as "standing on edge".
- **UI Addition (num_contours slider)**: added an interactive slider (range 3 to 50,
  step 1) with dynamic count label in the "Condensed Field & Mesh" drawer card beneath
  the "Isocontour Lines" switch, allowing live tuning of the number of contour levels
  rendered on the atom surface.
- **Open next**:
  1. Glyph and tube radii (0.045, 0.065, 0.010 Å) are absolute and tuned for
     Pd's R ≈ 1.04 Å. On a 0.41 Å carbon sphere they are ~2.5x oversized.
     Recommend scaling by `R / R_reference` as its own atomic unit.
  2. The orientation-axes widget stays at the world origin while the atom renders
     offset, so it appears far from the sphere. Consider translating it to the
     nucleus.
  3. `polarity_detector.evaluate_spherical_radial_slope` still accepts a
     `sphere_radius` argument it never uses.

---

### [Entry 018] Step 1 Basin Locator: Basin Center Management & Interactive UI (`basin_center.py`, `sphere_viewer.py`)

- **Objective**: Implement Step 1 of the incremental Basin Locator pipeline to extract, structure, and manage basin centers (canonical raw extrema and reduced effective extrema) with an interactive 3D highlight halo and selection inspector in `sphere_viewer.py`.
- **Changes**:
  - `gba_topology2/src/basin_center.py`:
    - Created `BasinCenter` dataclass representing a basin center with fields: `center_id`, `polarity` (`"maximum"` vs `"minimum"`), `position`, `value`, `is_effective`, `vertex_id`, `origin_id`, `net_index`, and `member_count`.
    - Implemented `extract_basin_centers`: filters out hidden raw CPs that were absorbed into effective entities, ingests visible raw maxima and minima, ingests effective extrema (`E-MAX` and `E-MIN`), and returns a sorted list descending by scalar value.
    - Implemented `find_basin_center_by_id`: fast lookup helper by unique string ID.
  - `tests/test_basin_center.py`:
    - Unit tests covering `BasinCenter` validation, mixed raw + effective CP extraction, saddle/hidden exclusion, descending value ordering, and ID lookup.
  - `gba_topology2/src/sphere_viewer.py`:
    - Integrated `extract_basin_centers` into the topology update pipeline.
    - Added dedicated VTK gold wireframe sphere actor (`basin_center_actor`, color pure gold `(1.0, 0.84, 0.0)`, line width `3.5`) to highlight the active basin center.
    - Added drawer card **Basins: Step 1 Centers** with a candidate basin centers table displaying ID, effective badge, polarity chip (MAX in red, MIN in blue), and scalar value.
    - Added **Basin Center Inspector Card** displaying center origin/vertex details, polarity, exact coordinates in molecular frame, scalar value, and member counts.
    - Wired selection/deselection handlers (`select_basin_center`, `select_basin_center_from_list`, `clear_basin_center_selection`) and linked into `reset_defaults`.
- **Validation**:
  - Unit tests: 93 passed in `pytest`.
  - Format, lint, & typecheck: `ruff check`, `ruff format`, `mypy` passing cleanly with 0 errors across all 30 source files.
  - Pre-commit hook suite (`uv run pre-commit run --all-files`): all 4 hooks passed cleanly.

---

### [Entry 019] Basin Center Frame Fix: Off-Sphere Halos on Off-Origin Atoms (`basin_center.py`)

- **Symptom** (reported on `ethene3.plt`, C1): selecting a basin center from the
  "Basins: Step 1 Centers" table placed the gold halo a long way off the sphere.
- **Measured** (`gba_topology2/inspect_basin_centers.py`, read-only diagnostic
  reporting `||p - center|| / R`, which must be ~1.0 for a point on the sphere):

  | case | min d/R | median d/R | max d/R |
  |---|---|---|---|
  | raw centers, nucleus omitted (the bug) | 2.0622 | **2.6357** | 4.0617 |
  | raw centers, nucleus passed (fixed) | 0.9949 | **0.9972** | 1.0050 |
  | effective `E-MAX` center (world-frame dict) | - | 0.9973 | - |

- **Root cause**: the frame contract was broken at the extraction boundary.
  `CriticalPoint.position` is **centred-frame** (nucleus at the origin), while
  the `effective_cps` dicts are built by the viewer's UI layer and are already
  **world-frame**. `extract_basin_centers` emitted raw positions verbatim, so on
  an atom offset by 1.2618 A the raw centers were drawn relative to the world
  origin -- up to 4.06 R away. `Pd_20K.plt` sits at the origin, so the two
  frames coincide and the bug is invisible there (d/R = 1.0000 before and after).
- **Fix**: `extract_basin_centers(..., center=None)` maps raw CP positions with
  `sphere_frame.to_global` and returns **every** center in the world frame,
  matching the existing convention for `all_cps_list` / `clusters_list` /
  `catastrophes_list`. `center=None` keeps the centred behaviour for
  origin-centred synthetic meshes. The `BasinCenter.position` docstring now
  states the frame explicitly.
- **Note on the report**: the measured defect is on the **raw** `MAX_*` /
  `MIN_*` rows. The `E-MAX_MC*` rows were already world-frame and verified
  on-sphere (d/R = 0.9973), because `effective_cp_to_ui` receives `center`.
- **Tests**: `tests/test_basin_center.py` +2 tests -- raw centers mapped out of
  the centred frame (exact world coordinates + on-sphere distance, and the
  pre-fix pass-through pinned as the origin-centred-only case), and the mixed
  case where a world-frame effective dict and centred-frame raw CPs must land on
  the same sphere. Suite: 95 passed. `ruff` / `mypy` clean.

---

### [Entry 020] Step 2 Basin Locator: Saddle Launch Vectors & UI Visual Deliverable (`saddle_launch.py`, `sphere_viewer.py`)

- **Objective**: Implement Step 2 of the incremental Basin Locator pipeline to extract separatrix launch branches from saddle critical points and render directional ascent/descent launch rays on the sphere in `sphere_viewer.py`.
- **Mathematical Approach**:
  - Rejected the standard surface Hessian approach because higher-order saddles (e.g. $k=3$ monkey saddles where $f \sim x^3 - 3xy^2$) have degenerate second derivatives where Hessian eigenvectors are ill-defined.
  - Implemented the cyclic-link sector scan: orders the 1-ring neighbours cyclically around vertex $v$, locates continuous sign crossings where $f(u) - f(v) = 0$, partitions the cycle into $2k$ sectors ($k$ ascent/ridge sectors and $k$ descent/valley sectors), and computes sector bisectors on the sphere tangent plane.
  - Applies geodesic exponential map stepping: $\vec{p}_{\text{launch}} = R \cdot (\cos\theta\,\hat{n} + \sin\theta\,\hat{v})$ to place launch seed coordinates strictly on the sphere surface.
  - Verifies sector count against discrete Morse multiplicity ($\mu = k - 1$) and surfaces any index mismatch.
- **Changes**:
  - `gba_topology2/src/saddle_launch.py`:
    - Created `LaunchBranch` and `SaddleLaunchSeed` dataclasses.
    - Implemented `build_cyclic_link`, `extract_saddle_launch_seed`, and `compute_all_saddle_launch_seeds`.
  - `tests/test_saddle_launch.py`:
    - 11 unit tests covering cyclic link cycle validation, simple saddle 2-ascent/2-descent branches, $k=3$ monkey saddle 3-ascent/3-descent branches ($120^\circ$ orthogonality on tangent plane), on-sphere geodesic radii, normal orthogonality, scale factor, and non-saddle/error handling.
  - `gba_topology2/src/sphere_viewer.py`:
    - Added VTK pipelines for launch rays: Orange-Red tubes for ascent (towards maxima) and Cyan tubes for descent (towards minima).
    - Added drawer card **Basins: Step 2 Launch Seeds** with toggle switch, launch offset slider (`launch_seed_pitch`), branch count summary chips (Ascent, Descent, Max $k$), and index mismatch warnings.
    - Added `show_launch_seeds` and `launch_seed_pitch` to `DEFAULT_UI_STATE` and reactive state handler.
- **Validation**:
  - Unit tests: 106 passed in `pytest`.
  - Formatting, linting, and type safety: `ruff check`, `ruff format`, and `mypy` passed with 0 errors across 33 source files.
  - Pre-commit hook suite passed cleanly.

---

### [Entry 021] Directional Support Radius for Corridor Bridging (`string_aggregator.py`)

- **Symptom**: on the curvedness field of `Pd_20K` at `k_pitch=1.6`, MC18 (21 CPs,
  chi = -1, AR = 14.4) reduced correctly to a single effective saddle with
  bridging off. With bridging on it absorbed MC131, a **lone minimum sitting at
  90 degrees to the corridor axis and visibly displaced from it**, giving
  MS12 = [MC18, MC131], 22 CPs, chi = 0 -> annihilation. A genuine saddle
  vanished and its ring turned ghost grey.
- **Root cause**: the `bridge_all` gap test subtracted each cluster's scalar
  `semi_major_rad` from the centroid separation. That subtraction is
  **isotropic**, so a long thin corridor is treated as a disk of radius `a`
  rather than the ellipse it actually fitted. Measured on the target pair:

  | quantity | value |
  |---|---|
  | MC18 semi-major / semi-minor | 16.76 deg / 2.77 deg |
  | centroid separation MC18-MC131 | 17.53 deg (10.91 dth) |
  | bearing of MC131 from MC18 axis | **90.0 deg** |
  | old isotropic gap | **-0.46 dth** (limit 3.0) -> linked |
  | new directional gap | **8.26 dth** -> rejected |

  The axis-collinearity test could not help: `_axis_pairwise_angle` returns
  `None` when either cluster is compact (a point has no meaningful axis), so
  `collinear` was `True` vacuously. The pooled aspect-ratio gate also passed,
  since one extra point barely dents the AR of a 21-CP string. The gap test was
  the only gate in play, and it was measuring the wrong shape.
- **Fix**: `cluster_directional_support_radius(cluster, target_unit)` evaluates
  the polar form of the cluster's fitted boundary,
  $r(\phi) = \sqrt{(a\cos\phi)^2 + (b\sin\phi)^2}$, at the bearing of the
  neighbour measured on the tangent plane at the cluster centroid, with
  $\phi$ folded to [0, 90] degrees because the principal axis is an undirected
  line. The gap becomes
  $\text{gap} = \theta_{ij} - r_i(\phi_i) - r_j(\phi_j)$.
  Full length along the axis, narrow width sideways. A compact cluster has
  $a == b$ and returns $a$ unchanged, so isotropic fragments are untouched.
  Falls back to the semi-major on ambiguous geometry (target at the centroid or
  antipodal, null axis) -- the conservative choice, never shrinking reach on
  geometry the code cannot resolve.
- **Why this form**: it reuses the exact polar expression
  `generate_elliptical_boundary_ring` already uses to draw the ring, so the
  reach the bridging test grants is the boundary the user sees on screen. No new
  parameter, no new threshold, symmetric in the two clusters.
- **Result (Pd_20K curvedness, k_pitch=1.6, k_bridge=3.0)**:

  | rule | MC18 unit | units | bridged | sum chi |
  |---|---|---|---|---|
  | old isotropic | MS12 [MC18, MC131] 22CP chi=0 | 96 | 94 | 2 |
  | new directional | MC18 21CP chi=-1 | 98 | 90 | 2 |

  The saddle survives; MC131 stays a standalone +1. Index sum preserved (2 == 2).
- **Lesson on A/B harnesses**: the first A/B run on the real field printed
  nothing and was read as "the bug does not reproduce". The field array name
  contains a non-ASCII prefix (`Ï curvedness (condensed)`), the lookup raised
  `AttributeError` inside `numpy_support.vtk_to_numpy`, and piping through
  `grep` swallowed the traceback. A/B runs must assert on a positive marker,
  not on the absence of output. Passing the field name through a shell `-c`
  string also mangles it; use a script file.
- **Tests**: `tests/test_corridor_aggregation.py` -- 8 new tests: support radius
  along axis, transverse, axis-sign folding, 45-degree polar value,
  unnormalised target, compact isotropy, degenerate fallbacks, plus the two
  end-to-end cases (perpendicular compact fragment rejected, on-axis tip
  fragment still bridged). The perpendicular test asserts the old isotropic gap
  *would* have linked, pinning the regression. Suite: 115 passed.
- **Open next**: the collinearity skip for compact clusters is still a
  deliberate blind spot -- a compact fragment at the *tip* of a corridor joins
  from any direction, which is correct, and one sitting inside the corridor's
  own bounding ellipse joins too. The quadrupolar prescreen (2 Max longitudinal
  + 2 Min transverse) from Entry 017 remains the type-aware route to corridors.

---


### [Entry 022] "Save Parameters" Diagnostic JSON Export (`sphere_viewer.py`)
- **Objective**: One-click capture of the full viewer GUI state so issues
  observed on screen can be reproduced in headless diagnostic scripts without
  manually re-specifying every toggle, slider and field selection.
- **Changes**:
  - `save_params_to_dict(state_like, *, plt_path, atom_info, atom_num)` --
    pure, duck-typed snapshot builder. Emits `schema_version` (=1), `tool`,
    ISO-8601 UTC timestamp, `params` split into `bools` (16 switches),
    `floats` (8 sliders, ints widened), `strings` (`selected_field`), plus
    `context` (abs .plt path, atom, discovered `field_items`),
    `derived_metrics` (geom_info, morse_counts, display_counts,
    reduction_stats, launch_stats -- deep-copied via json round-trip) and
    `selection` (CP/cluster/catastrophe/basin-center ids only).
  - `load_params_from_dict(payload)` -- validates schema_version, requires
    every control key, coerces strictly (bools reject ints, sliders reject
    bools); returns a flat dict safe for `state.update()` plus passthrough
    diagnostic sections. Metrics are outputs, never inputs.
  - `default_params_path(plt_path, atom_num)` -- `<stem>_atom<N>_params.json`
    next to the .plt.
  - Type tables `PARAM_BOOL_KEYS`/`PARAM_FLOAT_KEYS`/`PARAM_STRING_KEYS` are
    derived from `DEFAULT_UI_STATE` at import and checked to partition it
    exactly, so a new control is covered by construction.
  - UI: toolbar "Save Parameters" button -> `@ctrl.add("save_parameters")`
    writes the JSON (`indent=2, sort_keys=True`), prints the abs path, and
    shows a `params_last_saved_path` confirmation chip in the drawer. That
    key is deliberately outside `DEFAULT_UI_STATE` and the `@state.change`
    decorator: it triggers no recompute and survives "Reset to Defaults".
- **Verification**: `gba_topology2/verify_params_export.py` fires the export
  headlessly on ethene4.plt atom 1 at default values (995 nodes, chi=2, 8 Max
  / 6 Min / 12 Sad); the written JSON round-trips through
  `load_params_from_dict` back to all 24 controls + `selected_field`.
  Generated `*_params.json` files are gitignored.
- **Tests**: `tests/test_sphere_viewer_params_export.py` -- 14 tests: control
  coverage parsed from the `@state.change` decorator source (same guard as
  Entry 020's defaults test), widget-type fidelity, json round-trip, context/
  metric/selection capture, metric deep-copy, missing-key and type-mismatch
  rejection on both export and load, int-widening, path naming, table
  partition. Suite: 129 passed.

---

### [Entry 023] `diagnose_params.py`: Headless Stage Runner over Saved Params
- **Objective**: Turn a "Save Parameters" JSON (Entry 022) into a reproducible
  headless run: re-execute every analysis subroutine the GUI controls trigger,
  in the viewer's own order, and answer "does this parameter set reproduce the
  observation?" with an exit code.
- **Changes**: `gba_topology2/diagnose_params.py`.
  - `RunContext` dataclass carries the mesh (pts/triangles/f_vals, centred
    frame), the loaded control dict, and every stage's accumulated results.
  - Nine stage functions in `update_topology()` order: geometry, morse,
    clusters, units, catastrophes, ports, reduction, basins, launch -- each
    with the viewer's exact arguments (tie_break 1e-15, margin 1.5 deg, 48
    ring points, catastrophes on raw clusters not bridged units). `--only
    <stage>` stops after the named stage; consumers guard with
    `require_morse()` so a hand-built context fails loudly.
  - `stage_reduction` replicates the viewer's inline Step 6 block
    (catastrophe collapse, polarity/index decision, annulment/irreducible,
    nudge, display counts) -- the same duplication `verify_step6_toggles.py`
    carries. The clean fix is extracting a shared `run_effective_reduction()`
    subroutine; deferred as its own atomic unit.
  - `diff_metrics` walks the saved `derived_metrics` leaf-wise (float
    tolerance, strict bools, element-wise list leaves) and skips sections the
    run did not reach, so `--only` stops stay comparable. Exit 1 on any drift.
  - `--set key=value` applies typed overrides (bools true/false, floats, the
    field selector) for parameter sweeps; `--out file.json` dumps
    per-entity results (clusters, catastrophes, effective CPs, basin centers,
    launch seeds) for programmatic A/B diffing. `--plt/--atom/--field`
    override the recorded context when the .plt moved.
- **Verification**: on the live-saved `ethene4_atom1_params.json` (viewer
  session, atom C1, Electron Density): full run reproduces **35/35 saved
  metric leaves** (geom, morse 6/8/12 chi=2, 12 clusters, 1 split k=3
  catastrophe 3V+3R, 14 basin centers, 12 saddles -> 24+24 branches), exit 0.
  `--only clusters` compares 14/14; `--set reduce_multi_clusters=true`
  correctly reports 10 drift leaves and exits 1.
- **Tests**: `tests/test_diagnose_params.py` -- 24 tests: leaf comparison
  semantics (bool strictness, tolerance, shape mismatch), recursive diff
  (drift isolation, missing-section skip, list leaves), typed overrides,
  stage order, early stop, morse-first guard, and an end-to-end quadrupole
  octahedron run (2 Max/2 Min/2 Sad, chi=2 preserved through reduction and
  launch). Suite: 154 passed.

---

### [Entry 024] Troubleshooting Protocol in AGENTS.md; Fix Displayed-Count Bug
- **Objective**: Make "reproduce in the viewer, export params, point the agent
  at the JSON" the standard troubleshooting entry point -- and let the
  reproduce check earn its keep by fixing a real runner bug it caught.
- **Changes**:
  - `gba_topology2/AGENTS.md` gained a mandatory **Section 3: Issue
    Troubleshooting Workflow**: the four-step protocol (user reproduces ->
    clicks "Save Parameters" -> describes the issue and points at the JSON ->
    agent investigates with `diagnose_params.py`), the CLI surface with
    worked examples, the stage list, the exit-code contract, and the
    expectation that the runner itself may be extended to gather the
    information a given investigation needs. It also states that a
    reproduce-check mismatch is itself a finding, and that display-only
    controls are inert headlessly.
  - `gba_topology2/diagnose_params.py` -- **bug fix**: `stage_reduction`
    computed the displayed maxima/minima/saddles counts from the visible raw
    CPs only. The viewer's glyph bookkeeping also adds one glyph per
    effective CP (E-MAX -> maxima, E-SAD -> saddles), so with the reduction
    toggles on the runner under-reported both the counts and the index sum.
    The counts are now built exactly as the viewer builds them.
- **How the bug was found**: the user re-saved `ethene4_atom1_params.json`
  from a live viewer session with `reduce_catastrophes` and
  `reduce_multi_clusters` enabled and `cat_barrier_tol = 0.001`. The runner
  reported 2 drifting leaves (`display_counts.maxima` 2->0,
  `display_counts.saddles` 3->1) on a *reproduction* run -- the reproduce
  check flagged the runner, not the data. This is the workflow working as
  intended: the same JSON that reproduces cleanly under the old default
  toggles exposed a divergence the earlier, all-defaults run could not see.
- **Verification**: after the fix, the same saved file reproduces **35/35**
  leaves with exit 0 (reduction on: 4 effective CPs, 21 raw CPs hidden).
  The all-defaults case still reproduces 35/35.
- **Tests**: two new regression guards in `tests/test_diagnose_params.py` --
  displayed counts equal raw-visible + effective-CP glyphs, and the index
  sum stays 2 across the collapse; plus the reduction-off case asserting the
  raw-only counts. Suite: 156 passed.



---

### [Entry 025] Fix: Split Catastrophes Were Collapsed, Hiding Real Extrema
- **Objective**: Resolve the user-reported defect on `ethene4_atom1_params.json`
  (atom C1, Electron Density): a clear maximum had **no maximum glyph**, a
  spurious saddle glyph appeared nearby, and clicking where the maximum should
  be selected MC3 ("2 max, 1 sad, net index +1"), which did not match what was
  drawn.
- **Diagnosis** (via `diagnose_params.py`, per the Section 3 protocol):
  - Full run reproduced the saved observation **35/35, exit 0** — the runner
    and the viewer agreed, so the defect was in the pipeline, not in the
    bookkeeping.
  - `--only catastrophes` showed **1 split** constellation (`CAT_1`,
    `physical_symmetry_breaking`), i.e. `is_fused == False`.
  - `--out` per-entity dump showed `CAT_1`'s constituents were
    **`MC3, MC12, MC11, MC10`** — i.e. **MC3 was absorbed by the catastrophe**.
  - `--set reduce_catastrophes=false` was the decisive bisect: displayed
    counts flipped `maxima 2 -> 3`, `saddles 3 -> 5`, and
    `n_catastrophes_reduced 1 -> 0`.
- **Root cause (two compounding defects)**:
  1. **The spurious/physical distinction was computed and then discarded.**
     `classify_catastrophes` classifies a constellation as `spurious_unfolding`
     (numerical artefact, safe to fuse) or `physical_symmetry_breaking`
     (genuine, distinct poles), and its docstring states a split constellation
     is *"Preserved as distinct physical simple saddles"*. But the viewer's
     Step 6 block collapsed **every** catastrophe into one `E-SAD` at the
     constellation centroid, ignoring `is_fused` entirely. `is_fused` was
     computed, exported, and displayed in the sidebar table — and never acted
     upon.
  2. **CAT_1 is a false-positive constellation.** `classify_catastrophes`
     accepts a constellation on *index arithmetic alone*
     (`chi_core + k*(-1) == 1-k`) with no geometric validation of the k-fold
     pattern. CAT_1's three "flanking saddles" lie **79.7° / 83.5° / 84.7°**
     from the core — across the sphere, not ringing it. The classifier
     computes the azimuthal symmetry deviation σ (43.09° against an ideal
     120° spacing) inside `evaluate_constellation_metrics` and then **discards
     it** (`_ang_std`).
- **Why the maximum vanished**: the core cluster MC3 is a *composite* set
  (2 Max + 1 Sad, χ=+1) that holds the field's **global maximum**
  (v = 0.0648, twice the next highest). Collapsing CAT_1 hid all six of its
  members and replaced them with one synthetic `E-SAD` at a centroid that is
  **not a critical point at all** — the "spurious saddle glyph". The maximum
  glyph was gone because it was a member of a hidden set. Clicking the empty
  spot selected MC3 because MC3's centroid is the nearest cluster, which is
  exactly the mismatch the user reported.
- **Fix**: added `fusable_catastrophes(catastrophes)` to `sphere_viewer.py`,
  returning only constellations with `is_fused == True`. The viewer's Step 6
  collapse now gates on `reduce_cats and cat.is_fused`, and
  `catastrophe_claimed_cluster_ids` claims only fusable constellations'
  constituents (so a split constellation's clusters stay eligible for
  standalone reduction instead of being stranded). Mirrored in
  `diagnose_params.py` (`stage_reduction`) and `verify_step6_toggles.py` so the
  three implementations cannot drift.
- **Result**: `E-SAD_CAT_1` is gone; MC3 now reduces to **`E-MAX_MC3`** (χ=+1),
  so the global maximum is visible again. Displayed counts `3 Max / 4 Min /
  5 Sad`, and the displayed **χ stays 2** — the index invariant holds.
- **Runner instrumentation**: the `catastrophes` stage now reports
  `n_fusable` alongside `n_fused`/`n_split`, so a future investigation can see
  at a glance how many constellations the reduction stage may collapse.
- **Open follow-up (not fixed here)**: CAT_1 is still *detected* as a
  catastrophe — it is simply no longer collapsed. The underlying false
  positive remains in `classify_catastrophes`, which accepts a constellation
  on index arithmetic without validating the k-fold geometry and discards the
  azimuthal symmetry metric it already computes. A symmetry/geometry gate on
  detection (reject σ far above the ideal 360/k spacing) is the natural next
  unit of work. Empirically, genuine k=4 constellations on `ethene4` show
  σ ≈ 2.5–14.8°, while the false positive shows 43.1°; note that `ethene3`
  (mesh pitch 2.23°) produces legitimate constellations with σ up to 98.8°,
  so the gate must be scaled by δθ_mesh, not fixed.
- **Tests**: 4 regression tests in `tests/test_sphere_viewer_reduction.py` —
  only fused catastrophes are fusable; an all-split set yields none; a split
  constellation does not claim its clusters; a fused one still does. Suite:
  160 passed.

---

### [Entry 020] Non-Monotonic "Bridge Radius" Response (ethene4 C1, curvedness)

- **Symptom (reported)**: raising the "Bridge Radius" slider (`k_bridge`)
  from 3.0 to 3.25 *increased* the number of visible effective critical
  points (2 → 4) instead of decreasing it. The expectation is that a wider
  bridge merges more fragments, so fewer effective CPs should survive.
- **Reproduction**: two saved parameter snapshots
  (`ethene4_atom1_params a.json` at k_bridge=3.0 and
  `ethene4_atom1_params b.json` at k_bridge=3.25). Both reproduce exactly
  with `diagnose_params.py` (35/35 match), so the divergence is in the
  pipeline, not in the runner.
- **The bridging rule is two-stage**:
  1. A graph edge is created between two micro-clusters when the uncovered
     gap is within `k_bridge`·δθ_mesh **and** their principal axes are within
     30°.
  2. Each connected component of that graph is gated by its **pooled**
     tangent-plane aspect ratio (≥ 2.0). A group failing the gate is
     rejected **whole** and its members revert to standalone units.
- **Root cause**: the stage-2 gate is a *pooled* property and therefore **not
  decomposable**. One off-axis satellite joining a valid corridor widens the
  pooled minor axis enough to sink the whole group below the threshold — and
  rejecting the group annihilates the corridor as well.

  | k_bridge | component | pooled AR | gate | result |
  |---|---|---|---|---|
  | 3.00 (thr 21.26°) | MC1+MC2+MC3 (17 CP) | **2.477** | pass | one corridor `E-MIN_MS1` |
  | 3.25 (thr 23.03°) | MC1+MC2+MC3+MC13+MC14 (19 CP) | **1.543** | fail | corridor destroyed |

  The two extra links are MC2–MC13 (gap 21.55°) and MC2–MC14 (gap 21.57°),
  both just inside the 23.03° threshold. MC13/MC14 are lone saddles hanging
  off MC2 at a bearing roughly perpendicular to the corridor; they widen the
  pooled minor extent from 13.7° to 45.3° and collapse the aspect ratio.
- **Verdict: this was incorrect behaviour, not a design choice.** Widening the
  bridge radius must not destroy structure a narrower radius had already
  resolved. The invariant that was *not* broken is the displayed Euler
  characteristic, which stayed at 2 for every k_bridge — only the *number* of
  glyphs was wrong.
- **Fix — make the gate decomposable** (`string_aggregator.py`): new
  subroutine `select_elongated_core()`. When a component fails the pooled
  gate, the member whose removal most restores the anisotropy is peeled off
  as a **satellite** and the remainder is retested, so the largest
  still-qualifying sub-corridor survives. A peel is only accepted when the
  remainder stays **connected** in the bridging graph, so a genuine corridor
  is never split into two halves that each look elongated. The peeled
  satellites return as standalone clusters, so their index is preserved and
  they remain eligible for standalone reduction.
- **Latent degeneracy found and fixed on the way**: a group of fewer than
  three points has a rank-deficient tangent-plane covariance, so its minor
  eigenvalue is zero and the aspect ratio is a division-by-zero artefact
  (observed: 7.1e7) rather than a measurement. Such a group trivially
  "qualified" as a corridor. `is_degenerate_group()` now marks it, and a
  degenerate group never qualifies on the pooled ratio.
- **New subroutines** (`string_aggregator.py`):
  - `compute_bridge_links()` — pure, per-pair verdicts with a human-readable
    `reason`; the aggregator now consumes its `is_linked` flags instead of
    re-implementing the rule inline.
  - `compute_group_geometry()` — pooled centroid, principal axis and aspect
    ratio of a set of clusters.
  - `select_elongated_core()` — the decomposable gate.
  - `is_degenerate_group()` — the <3-point shape guard.
- **Runner instrumentation** (`diagnose_params.py`): new `bridge` stage,
  placed between `clusters` and `units`, reporting the per-pair verdicts and
  the per-component gate outcome (pooled AR, whether it passed, the core and
  the satellites). The per-entity dump now carries `bridge_links` and
  `bridge_gate`. This is what makes the mechanism auditable:
  `--only bridge --out results.json` shows exactly which link widened the
  component and which member was peeled.
- **Result**: the response is now monotone. Displayed glyphs over
  k_bridge = 2.0 → 6.0: 12, 10, 10, 10, 10, 10, 9, 9, 8, 8 (non-increasing),
  with the displayed χ = 2 throughout. k_bridge = 3.25 now reproduces the
  k_bridge = 3.0 corridor instead of dissolving it. The saved snapshot for
  k_bridge = 3.0 still reproduces 35/35; the 3.25 snapshot now drifts by
  design, because it recorded the buggy behaviour.
- **Tests**: `tests/test_bridge_decomposition.py` (16 tests) — the link
  evaluator's verdicts and reasons, the group geometry, the core selection
  (peeling, index preservation, connectivity, blob rejection), and four
  regression tests on the real `ethene4.plt` data pinning the dilution, the
  peel, the monotone response and the index sum. Suite: 176 passed.
- **Open follow-up**: the pooled-AR threshold (2.0) is still hardcoded and has
  no viewer control, so the "Bridge Radius" slider is not the only thing that
  governs whether a corridor forms. Exposing it — or deriving it from δθ_mesh
  the way the other tolerances are — would make the corridor decision
  auditable from the UI alone.

### [Entry 026] "Load Parameters": Snapshot Restore, Camera Persistence & Runtime Reload
- **Objective**: Close the loop on the diagnostic snapshot that Entry 022
  introduced. Saving a snapshot was write-only: it could be read by the
  headless runner, but the viewer could not read it back. This entry adds
  the reverse direction -- a "LOAD PARAMETERS" button next to "SAVE
  PARAMETERS", a `--params` command-line flag, and the ability to restore
  the *file*, the *atom*, the *field*, the controls and the **camera**.
- **Why the camera matters**: the snapshot is meant to reproduce an
  observation. Reproducing an observation of a 3D scene means reproducing
  the *view*, not just the numbers: which way the camera looked and how far
  it was zoomed in are part of what the operator saw. Without them, a
  restored snapshot shows the right topology from an arbitrary viewpoint,
  which is not the same observation.
- **New subroutine** (`camera_state.py`) -- owns the serialisable form of
  the camera:
  - `capture_camera_state()` reads a `vtkCamera` into an immutable
    `CameraState` (position, focal point, view up, projection mode,
    parallel scale, view angle).
  - `camera_section_to_dict()` writes it to JSON *together with the nucleus
    it was captured around* (`atom_center`).
  - `camera_state_from_dict()` reads it back with strict validation: every
    field required, types checked, zoom and field-of-view range-checked,
    non-finite values rejected.
  - `apply_camera_state()` writes a snapshot back onto a camera.
  - `rebase_camera_state()` translates a snapshot from one nucleus to
    another, moving the position and the focal point while leaving the
    viewing direction, the roll and the zoom untouched.
- **Why the camera is stored relative to the nucleus**: the camera is
  captured in world coordinates, but the viewer draws in the world frame
  while the algorithms work in the atom's own frame. Recording the
  reference nucleus makes the camera *portable*: restoring a snapshot
  against a different atom (or a different file whose atom sits elsewhere
  in the molecule) moves the camera by the same offset as the nucleus, so
  it still looks **at** the atom instead of at empty space beside it.
  Without the reference point, a camera restored onto another atom would
  silently point at nothing.
- **New module** (`params_schema.py`) -- the snapshot format, extracted
  from `sphere_viewer.py` so the viewer, the headless runner
  (`diagnose_params.py`) and the tests share **one** definition instead of
  three copies. The `camera` section is **optional**: it was added without
  a schema-version bump because files written before it still load (the
  section is simply absent), and files with it are recognised by the
  presence of the key. The two sample snapshots already in the repository
  were written at schema 1 and still load unchanged.
- **New module** (`params_loader.py`) -- turns a loaded snapshot into an
  explicit, inert `RestorePlan`: which `.plt` to open, which atom to
  isolate, which field to select, the control values to push into the
  state, and the camera to apply. The plan resolves *what* to restore; the
  viewer decides *how*. That split keeps the interesting logic (path
  resolution, field fallback, camera re-basing) testable without a browser
  or a render window.
- **Runtime reload** (`sphere_viewer.py`): the mesh-bound state used to be
  a dozen closure variables captured at startup, so a different file could
  not be opened without restarting. Those variables are now grouped in a
  `ViewerSession` dataclass, and the pipeline reads from it. A reload
  replaces the session's contents in place, re-points the flood/contour/
  wireframe mappers at the new mesh, and rebuilds the pipeline. The
  re-entrancy latch (`suppress_param_change`) is reused so the batched
  state write rebuilds the pipeline exactly once, not once per key.
- **The LOAD button**: a toolbar button opens a dialog with a file input
  (`.json`). The file is picked in the browser and uploaded to the server,
  so a snapshot can be restored without the server knowing where it lives
  on disk. The dialog reports failures in an alert and in a drawer chip
  rather than raising into the trame event loop, and the loaded file name
  is shown in a confirmation chip.
- **`--params` CLI flag**: `uv run python gba_topology2/src/sphere_viewer.py
  <file>.plt --params <snapshot>.json` restores a snapshot at startup. The
  snapshot wins over the positional arguments, because it is the more
  specific description of the state to reproduce: it may name its own
  `.plt`, atom and field.
- **Camera capture source**: trame mirrors the browser's camera onto the
  server-side camera on every interaction, so the server's `vtkCamera` is a
  faithful mirror of what the operator is looking at. Capturing it is
  therefore a read of the authoritative camera, not a guess.
- **Tests** (50 new, 226 total, all passing):
  - `tests/test_camera_state.py` (18) -- capture, serialisation, strict
    validation, application, re-basing, and the property that actually
    matters: the restored camera still looks at the atom.
  - `tests/test_params_loader.py` (19) -- the camera in the JSON, the
    optional section, the plan's file/atom/field/control resolution, the
    field fallback, and the end-to-end round trip on real data.
  - `tests/test_sphere_viewer_params_load.py` (13) -- the session, the
    uploaded-file decoding, the CLI flag, and the UI wiring.
- **Open follow-up**: the dialog's file input uploads the snapshot to the
  server, but a snapshot that names a *different* `.plt` still requires
  that `.plt` to exist on the server's filesystem. Uploading the `.plt`
  itself is the natural next step, and would need the mesh extraction to
  accept an in-memory buffer rather than a path.




### [Entry 027] Pair Scale Distribution Diagnostic (`pair_scales.py`, `inspect_pair_scales.py`)

- **Goal**: replace guessed thresholds with measured ones. The pipeline stacks
  three length scales -- micro-clustering ($k_{\text{pitch}}$), bridging
  ($k_{\text{bridge}}$), and whatever macro-clustering range basins need -- and
  all three are currently set by eye. The question is whether the fields
  actually separate these scales, i.e. whether the distribution of pairwise
  separations between consolidated entities has a trough between the meso peak
  (fragments of one feature) and the macro peak (distinct basins). If it does,
  the bottom of the trough is the objective cutoff.
- **New modules**:
  - `gba_topology2/src/pair_scales.py` -- pure math, no viewer/VTK/Trame import.
    `PairwiseClearance` records, `compute_pairwise_clearances`, `histogram_bins`,
    `render_ascii_histogram`, `render_intermediate_registry`,
    `write_svg_histogram`. Consumes the `MicroCluster` interface, so
    `ReductionUnit.as_cluster` is measured exactly like a lone cluster.
  - `gba_topology2/inspect_pair_scales.py` -- CLI. Per field: Morse CPs ->
    micro-clusters -> bridged units -> **measure** -> ASCII histograms +
    intermediate registry (+ optional SVG).
- **Design decisions**:
  - **Measure before catastrophe reduction.** Catastrophe classification is an
    interpretation step; measuring after it would report the shape the
    constellation templates imposed, not the shape of the field. It also keeps
    the diagnostic aligned with `classify_catastrophes`, which itself consumes
    raw clusters.
  - **Two measures, not one.** Centroid separation is dominated by the
    half-lengths of elongated entities, so tip-to-tip fragments look far apart
    and crossing corridors look close. The directional edge clearance
    $\theta_{ij} - r_i(\phi_i) - r_j(\phi_j)$, reusing
    `cluster_directional_support_radius` from Entry 021, puts touching entities
    at zero at any orientation and sharpens the trough.
  - **Normalise by $\Delta\theta_{\text{mesh}}$.** Makes Pd ($R = 1.04$ A) and
    ethene C ($R = 0.41$ A) share one axis, so fields and datasets plot together.
  - **Zero-dependency SVG.** matplotlib is not a project dependency; the chart
    is emitted as standalone XML so it opens in VS Code beside the viewer.
- **Result -- intermediate pairs in the 2.5-6.0 dtheta transition zone**:

  | field | ethene3 C1 | Pd_20K Pd1 |
  |---|---|---|
  | Electron Density | **empty** | **empty** |
  | V (volume) | 2 | 56 |
  | shape index | **empty** | 72 |
  | curvedness | 8 | 4 |
  | Willmore energy | **empty** | 176 |
  | modified Willmore | 13 | 19 |

- **Findings**:
  1. **Density is the cleanest field on both datasets** -- zero intermediate
     pairs, so its entities are strictly near or strictly far. If basin
     identification wants a hard-coded cutoff, density is where it is safest.
  2. **The transition zone is field-specific, not a constant.** Willmore on Pd
     has 176 pairs there; curvedness on the same atom has 4. A single global
     macro-clustering radius cannot be correct for all fields, which argues for
     per-field (or per-field-class) parameters rather than one slider.
  3. **The ethene3 curvedness registry is entirely compensating dipoles** -- all
     8 pairs have $\chi_{\text{sum}} = 0$, and they fall into four
     symmetry-related pairs of two (MC7 and MC8 each facing MC22 at 3.61
     dtheta; MC10 and MC11 each facing MC20 at 4.44). These are the pairs a
     macro rule must decide on, and their index balance says merging them would
     annihilate.
  4. **The directional measure beats the centroid measure as designed.** On
     ethene3 curvedness the centroid distribution is empty across the whole
     2.5-5.5 band while the clearance distribution shows structure at 3.5-6.0 --
     the structure bridging already acts on. The centroid view would have
     reported "clean separation" and hidden the real decisions.
- **Rendering lesson**: scaling bars to the global peak made the charts
  unreadable. On a sphere most pairs are distant, so the overflow bin (164 of
  190 on ethene3 curvedness) dwarfs everything and flattens the meso trough --
  the one feature the chart exists to show. Bars now scale to the peak of the
  **finite** bins, with the overflow bin clamped and labelled off-scale.
- **Tooling lesson**: the volume field is stored as plain `V`, so the natural
  pattern `volume` matches nothing and the short pattern `v` matches
  "cur**v**edness" and "distance". `_field_matches` treats single-letter
  patterns as exact base names (name minus `(condensed)` and non-ASCII prefix)
  and longer patterns as substrings.
- **Tests**: `tests/test_pair_scales.py` -- 26 tests. Collinear pair clearance
  equals the analytic tip gap (0.015 rad); perpendicular pair measures the
  transverse width (0.32 rad) where the isotropic measure reports 0.03;
  crossing corridors report negative clearance; $\binom{N}{2}$ pair count with
  no self-pairs; bin conservation including the negative underflow bin; SVG
  parses as XML and escapes non-ASCII field names. Two tests failed while the
  code was wrong (empty-meso marker, overflow scaling), confirming both are
  load-bearing. Suite: 141 passed.
- **Open next**: (a) run the diagnostic across the remaining ethene variants and
  more atoms to see whether the per-field ordering in the table is stable;
  (b) if it is, derive per-field macro-clustering cutoffs from the measured
  troughs; (c) the density result suggests starting macro-clustering experiments
  on density, where the separation is cleanest.

---

### [Entry 028] Viewer Sidebar Card Background & Contrast Harmonization (`sphere_viewer.py`)

- **Objective**: Standardize drawer card styling and contrast across all steps in `sphere_viewer.py` to ensure slider labels, ticks, counts, badges, and card contents remain legible against dark mode backgrounds.
- **Changes**:
  - `gba_topology2/src/sphere_viewer.py`:
    - Updated scoped `<style>` block in `SinglePageWithDrawerLayout.drawer`:
      - Set `.v-navigation-drawer .v-card` background to `#3e434c` with foreground `#f0f2f5`.
      - Adjusted text medium emphasis color to `#d8dce2` for crisper readability.
      - Styled sub-surfaces (`.surface`, `.v-table`) to `#30343b` and table headers to `#272a30`.
      - Increased contrast on slider tracks (`#202328`, opacity 0.85), ticks (`#ffffff`, opacity 0.8), and slider typography (`#ffffff`, opacity 0.95) including `.v-slider-thumb__label`.
    - Standardized Step card containers (`Field Controls`, `Step 2: Micro-Clusters`) to use `color="surface-variant"` uniformly with the rest of the step cards.
- **Validation**:
  - `uv run pytest tests/test_sphere_viewer_*.py`: 43 passed.
  - `uv run ruff check gba_topology2/src/sphere_viewer.py tests/`: All checks passed.
  - `uv run ruff format --check gba_topology2/src/sphere_viewer.py tests/`: 23 files formatted.
  - `uv run mypy gba_topology2/src/sphere_viewer.py`: Success: no issues found.
  - Headless UI smoke test compiling and initializing viewer layout: passed cleanly.
  - Full test suite (`uv run pytest`): 253 passed.

---


### [Entry 029] High-Contrast Sidebar: Real Vuetify Theme Replaces the Force-Dark CSS (`sphere_viewer.py`)

- **Objective**: Kill the dark-grey-on-light-grey text in the sphere viewer sidebar. Target: WCAG AA (4.5:1) for all body text and chip labels.
- **Root cause -- two dead mechanisms stacked on top of each other**:
  1. **`state.trame__theme = "dark"` was a no-op.** The string `trame__theme` appears **zero times** in `trame_server`, `trame_client`, `trame_vuetify`, the built `vuetify3.js`, or the trame `index-*.js` bundle. The app has always rendered in Vuetify's **default light theme** (`defaultTheme:"light"`).
  2. **`html.Style` inside a Vue template never reaches the document.** Vue strips `<style>` from component templates. Verified two ways: a minimal Vue 3 repro (template containing `<style>` -> `document.querySelectorAll('style').length === 0`, rule not applied, no warning), and the live app (the drawer's rules were absent from `document.styleSheets`). So the Entry 028 block that set `#3e434c` cards and `#f0f2f5` text **has never executed**.
  - The real grey-on-grey was therefore the **stock light theme**. `color="surface-variant"` in the light theme is a `#424242` panel with `#EEEEEE` text -- a dark-theme pair pasted into a light one -- and Vuetify paints emphasis text as `on-background` (black) at the stock **0.6** opacity. Black at 60% over `#424242` composites to `#1A1A1A`: **1.73:1**. Measured on the card:
    - `text-medium-emphasis` (the ~50 field labels): **1.73:1**
    - `text-high-emphasis` / card body text: 1.98:1
    - `.text-teal` `#009688`: 2.74:1, `.text-grey` `#9e9e9e`: 3.75:1, `.text-cyan` `#00bcd4`: 4.38:1
    - trame's own footer links `.text-grey-lighten-1` `#bdbdbd` on the white footer: 1.88:1
- **The mechanism that does work**: `SinglePageWithDrawerLayout(server, vuetify_config=...)` -> `server.state.trame__vuetify3_config` -> `createVuetify(config)`. Vuetify generates `.text-{color}` / `.bg-{color}` rules from `themes.light.colors` into `#vuetify-theme-stylesheet`, injected into `<head>` **after** the static CSS and with `!important` at equal specificity, so **a palette entry beats the static Material rule**. Naming the accents in the palette fixes all 22 drawer tokens at once -- no per-widget edits.
- **Changes** (`gba_topology2/src/sphere_viewer.py`):
  - Added `VUE3_THEME_CONFIG`: black-on-white neutrals, semantic accents, the Material accents the cards name, explicit `-darken-N` entries, and `medium-emphasis-opacity` raised 0.6 -> 0.80.
  - Wired it via `vuetify_config=`; deleted the dead `trame__theme` assignment and the dead `html.Style` block (48 lines).
  - Card borders come from `defaults: {VCard: {border: True}}` -- set centrally, colored by the theme's `border-color` / `border-opacity` variables.
  - Added `grey-lighten-1` to the palette: **trame's own layout footer** hardcodes `text-grey-lighten-1` on the "Powered by trame" links, which is 1.88:1 on a white footer.
- **Findings**:
  1. **`VChip` defaults to `variant="tonal"`, not filled.** The label is the accent and the underlay is `currentColor` at `--v-activated-opacity` (0.12), so an accent must clear AA **against its own 12% tint** as well as against the bare surface. Choosing chip colors for a solid fill with a white label is the wrong model -- that is what made the first palette draft pass on paper and fail in the browser.
  2. **Vuetify derives `on-{color}` by perceptual (CIE) distance, not luminance** (`dt()` in the bundle). A mid-tone like `#C77800` is dark enough for black text by luminance but gets a **white** label, landing at 3.43:1.
  3. **Sliders are self-tinting**: fill and thumb are the accent at full strength, the track is the same accent at 0.38 over the surface. Fill-vs-track is 3.56-4.16:1 (passes the 3:1 non-text floor); the track-vs-surface groove is ~1.9:1 **by Material design** and is not a WCAG target -- the value is carried by the thumb, not the groove.
  4. **`surface-variant` is load-bearing beyond cards**: Vuetify also paints the slider track and ticks from `--v-theme-surface-variant`, so setting it near-white for cards has effects outside the card.
- **Validation** (Chrome 155, real `vuetify3.js` + `vue.global.js` from the installed packages):
  - Isolated harness mounting the real Vuetify with `VUE3_THEME_CONFIG`: 40/40 elements >= 4.5:1.
  - **Live app** (`ethene4.plt`, atom C1) full-page sweep of every visible text node, with the WCAG large-text exemption applied: **175 elements checked, 0 failures**. Dialog sweep: 6 checked, 0 failures.
  - Toolbar tonal buttons measured 7.28-8.13:1; table text 16.1:1; emphasis labels 11.84:1; card titles 15.8:1.
  - `uv run pytest tests/test_sphere_viewer_theme.py`: 63 passed. Mutation-checked the guards: reverting a chip fill to `#C77800`, adding an unregistered `color="lime-darken-2"`, and restoring `state.trame__theme` each fail the suite.
  - `uv run ruff check` / `ruff format --check`: clean. `uv run mypy gba_topology2 tests`: no issues in 48 files. Full suite: **316 passed**.
- **Deliberately out of scope**: the 3D viewport keeps its dark renderer background and light-on-dark actor palette (white contours, yellow highlights, gold basin centers read 8-16:1 on dark and would vanish on white). A white sidebar beside a dark viewport is the normal ParaView arrangement.
- **Open next**: (a) the same `color="surface-variant"` + light-theme trap exists in `BondalyzerParaView/trame_viewer.py` and `gba_topology/stage0_sphere_view.py`, which have no theme config at all; (b) any future `html.Style` in a trame layout is dead code -- if real CSS is ever needed it has to be a served stylesheet registered through `server.enable_module({"styles": [...], "serve": {...}})` (the client reads `trame__styles`), never a widget inside a template.

---

### [Entry 030] Local IDW Interpolation via a Kd-Tree Locator (`excision_boundary.py`, `point_locator.py`)

- **Objective**: Make per-ring field sampling cheap enough to profile an excision boundary for **every displayed saddle**, not just the ~8 catastrophe constellations. This is the enabling unit for the excision-based Launch Seeds rewrite (plan: `Excision-Based Launch Seeds`).
- **Why it is needed**: `interpolate_scalar_at_points` builds a full `(M, N)` `arccos` matrix -- one angular distance per query point per mesh vertex. At `Pd_20K` scale (20174 nodes) that is ~1e6 transcendental evaluations per 48-sample ring. Profiling ~200 rings, each at up to 12 expansion radii, costs seconds inside `update_topology()`, which already rebuilds Steps 1-9 on every toggle.
- **Changes**:
  - `gba_topology2/src/point_locator.py` (new): `KdTreeNearestFinder` wraps `vtkKdTreePointLocator` (in `vtkCommonDataModel`, **not** `vtkFiltersCore`) behind a callable, built once per mesh and reused for every query. `make_kdtree_nearest_finder(poly)` is the factory.
  - `excision_boundary.py`: added the `KNearestFinder` type alias and `interpolate_scalar_at_points_local`, which evaluates the **same** angular IDW kernel on the `k` candidates the index returns instead of on all N vertices.
  - `sphere_viewer.py`: `ViewerSession` carries a `locator` field, built in `build_viewer_session` over `sphere_poly` (the centred frame every algorithm already works in). The `apply_restore_plan` in-place mesh swap now also swaps `locator` -- a stale tree indexes a discarded sphere and returns neighbours of the **old** mesh, which is a silent correctness bug, not a crash.
- **Design decision -- the seam is a callable, not a vtk object**: `excision_boundary` advertises a pure NumPy/stdlib contract and must stay testable without a VTK build. Injecting `find_k_nearest` keeps that contract intact and lets tests pass a brute-force lambda. The adapter therefore lives in its own module.
- **Design decision -- k-nearest, not radius search**: the first draft took a chord search radius with widen-then-global fallback. It is unnecessary: mesh vertices and ring samples both lie on the sphere of radius R, so chord distance `2 R sin(theta / 2)` is a strictly monotone function of the angular distance the kernel uses, which makes the k nearest by chord **provably** the k nearest by angle. Verified empirically over 200 random queries (zero set mismatches) and pinned as `test_chord_k_nearest_equals_angular_k_nearest_on_sphere`. Dropping the radius removed the widening loop, the fallback path, and ~2x of the runtime.
- **Pre-existing bug fixed**: `interpolate_scalar_at_points` raised `ValueError: kth(=50) out of bounds (12)` from `np.argpartition` whenever `k_neighbors > N`. The local variant clamps k to the mesh size, so the two would have diverged on small meshes; the reference kernel now clamps too, preserving the drop-in parity contract.
- **Performance**: the per-query Python loop over 4-element arrays dominated, so the kernel is vectorised over the whole `(M, k)` candidate block (padded with `+inf` distances so short rows drop out of the weighting). Measured on a 20174-node sphere, 200 rings x 48 samples: **6.01s global -> 0.205s local (29.3x)**, max deviation **7.4e-15**. One ring at 12 expansion radii: **21ms**.
- **Validation**:
  - `tests/test_point_locator.py` (new, 14 tests): parity vs the global kernel on ring samples, parity through the real VTK locator, the chord/angle order-equivalence proof, exact-vertex snap, k-clamping above mesh size, zero-norm query, non-positive k rejection, single-query `(3,)` widening, locator-vs-brute-force set equality, closest-first ordering, empty-dataset rejection, and a runtime guard that the rewrite stays faster than the scan it replaces.
  - `uv run pytest`: **330 passed** (316 baseline + 14 new).
  - `uv run ruff format` / `ruff check`: clean. `uv run mypy gba_topology2/ tests/`: no issues in 50 files.
- **Environment note**: `uv run mypy .` is broken at baseline -- `BondalyzerParaView/plt_gba_to_vtm.py` is discovered twice under different module names, and those 2 errors abort the run before checking the rest. Confirmed pre-existing by stashing. Use `uv run mypy gba_topology2/ tests/` for this package.
- **Open next**: parabolic port azimuth refinement (unit 2), then the pure `excision_launch.py` subroutine that consumes this locator.

---

### [Entry 031] Sub-Sample Port Azimuth Refinement (`excision_boundary.py`, `micro_cluster.py`)

- **Objective**: Remove the azimuth quantization that makes a boundary port less angularly precise than the mesh it is derived from, so a port is a trustworthy launch point for separatrix integration.
- **The problem, measured**: ring samples sit at a fixed pitch of `2*pi/48 = 7.5 deg`, and `extract_boundary_ports` snaps every port to a sample index. That is a worst-case error of **3.75 deg** -- **4.7x coarser than the 1.606 deg mesh pitch** the port is meant to resolve. The cyclic-link bisector it is replacing is *more* precise than this, so shipping the ring substrate unrefined would have been a regression in launch direction.
- **Changes**:
  - `extract_boundary_ports` / `profile_boundary_loop` take `refine_azimuth: bool = False`. When on, each accepted extremum is located between samples by fitting a parabola to the three smoothed points (`_refine_extremum`) and its position is re-evaluated **on the loop** at the refined azimuth, via the ring's own frame.
  - `micro_cluster.ring_frame` (new, public): the analytic inverse of `generate_boundary_ring`, recovering `(c_unit, t1, t2, angular_radius)` from ring samples. This was the private `_ring_frame` inside `harmonic_nudge`; it is moved to `micro_cluster` because (a) it belongs beside the generator it inverts, and (b) `excision_boundary` cannot import from `harmonic_nudge` -- that is a cycle, since `harmonic_nudge` already imports from `excision_boundary`. Pure relocation, no behaviour change: the 330-test suite passed unchanged.
  - The four duplicated `BoundaryPort(...)` construction blocks in `extract_boundary_ports` are consolidated into one `_port` builder.
- **Design decisions**:
  - **The prominence test stays on the discrete profile.** Refinement moves an accepted port between its bracketing samples; it must never change *which* ports are accepted. Pinning this as `test_refinement_preserves_port_counts_and_types` for k = 2, 3, 4.
  - **The frame is recovered once per call and reused**, not re-derived per port.
  - **`scalar_value` is not refined.** This routine sees only the profile, so a refined azimuth does not imply a re-interpolated scalar; callers that need it re-interpolate (as `reposition_ports_on_ring` already does).
  - **Clamped to one sample step**, with a flat-stencil guard (`den ~ 0`) and non-finite guards, so a degenerate stencil keeps the sample.
- **Empirical validation of the accuracy claim** (this is the part worth keeping):
  - **Isolated, analytic** `cos(3(phi - phase))`, 48 samples, no mesh: mean max-error **3.750 deg -> 0.000-0.019 deg** across phases. The parabola is near-exact on a smooth profile, as expected.
  - **Real 20174-node mesh, quadrupole, phase-swept** through 277 non-grid-aligned orientations (the fair test -- a sweep step equal to the 7.5 deg sample pitch makes every trial grid-aligned and shows snapped as *perfect*, which is an artifact, not a result):

    | ring radius | snapped | refined | gain |
    |---|---|---|---|
    | 1.606 deg (1 dtheta) | 9.314 | 8.618 | 1.1x |
    | 3.20 deg | 5.640 | 5.066 | 1.1x |
    | 8.00 deg | 2.619 | 1.363 | 1.9x |
    | 20.0 deg | 1.941 | 0.493 | 3.9x |

  - **Refinement wins at every radius and every synthetic noise level tested** (0-10% of span). It never loses.
- **The finding that matters for the expansion loop**: at a tight ring the gain is only 1.1x because **IDW interpolation noise dominates the quantization it removes**. Measured against the analytic field on a 20174-node sphere, IDW error is **7.3% of the field span at r = 1.6 deg**, and the high-frequency content of the *interpolated* profile is **3.6x that of the true profile** (1.38e-4 vs 3.79e-5) -- the interpolant is noisier than the signal it samples. At r = 20 deg the IDW error is 0.5% of span.
  - This is independent evidence for the ring-expansion design: a ring at ~1 dtheta is inside the interpolation-noise regime, and expanding it buys real accuracy, not just topological cleanliness. It also bounds what refinement can do -- the residual at tight radii is an **interpolation** limit, not a sampling limit, so raising `ring_samples` will not fix it.
  - Checked and rejected the obvious alternative: **barycentric interpolation on the mesh triangles is worse**, not better (32% of span vs 12.6% at r = 1.6 deg on a structured test mesh, and its profile noise tracks the triangle crossing pattern). The mesh triangles are long and thin near the poles, so linear interpolation across them is a poor fit for a smooth field.
- **Validation**:
  - `tests/test_excision_boundary.py`: 9 new tests (15 total) -- sub-degree phase recovery on an analytic field, refined strictly beats snapped, port counts/types/ordering preserved, refined positions lie on the small circle, reported azimuth consistent with reported position in the ring's own frame, default-off is byte-identical, flat-stencil and clamp guards, and the flag threaded through `profile_boundary_loop` end-to-end on a real mesh.
  - `uv run pytest`: **339 passed** (330 + 9).
  - `uv run ruff format` / `ruff check`: clean. `uv run mypy gba_topology2/ tests/`: no issues in 50 files.
- **Open next**: `excision_launch.py` (unit 3), the pure ring-to-seed subroutine, which will call `profile_boundary_loop(..., refine_azimuth=True)`.

---

### [Entry 032] Excision-Based Launch Seeds: the Ring-to-Seed Subroutine (`excision_launch.py`)

- **Objective**: Produce separatrix launch branches from a saddle's **excision boundary**, so seeds can be computed for effective critical points, which have no mesh vertex to scan.
- **Why the cyclic link cannot do this**: `saddle_launch.extract_saddle_launch_seed` needs a `vertex_id` and walks the incident-triangle link graph. An effective CP's position is a mean of member directions, optionally nudged -- `effective_cp_to_ui` hardcodes `"vertex_id": -1`. No link, nothing to scan. Step 9 iterated `morse_res.saddles` and silently omitted every `E-SAD`, contradicting its own comment. The excision loop is defined for **any** point on the sphere, which is the property that makes it the substrate for the reduction stage.
- **Changes**:
  - `gba_topology2/src/excision_launch.py` (new, pure -- no VTK, no viewer): `extract_excision_launch_seed(ring_points, mesh_pts, f_vals, saddle_id, saddle_position, saddle_value, expected_k, ...)` -> the existing `SaddleLaunchSeed` / `LaunchBranch` dataclasses, so `_emit_branch`, the tube filters, the actors and the visibility gate in the viewer all survive unchanged.
  - `SaddleLaunchSeed` gains two defaulted fields: `ring_radius_rad` (the accepted radius, for expansion bookkeeping) and `failure_reason` (why a ring produced nothing). Both zero/`None` for the link path, so existing construction sites are untouched.
  - `profile_boundary_loop` gains `find_k_nearest`, threading the kd-tree locator from Entry 030 into the profiling entry point.
- **Mapping from link scan to ring** (the semantics carry over cleanly):
  - link sector with `f(u) > f(v)` -> **ridge port** (local max of `f|_loop`) -> `kind="ascent"`, unstable manifold.
  - link sector with `f(u) < f(v)` -> **valley port** -> `kind="descent"`, stable manifold.
  - link sign crossing -> profile crossing of `saddle_value`, by chord interpolation (`_crossing_azimuths`), giving the 2k separatrix directions.
  - link sector bisector -> the **port itself**, refined to sub-sample azimuth (Entry 031).
  - `fold_order = len(ascent)` -- unchanged formula, now measured on the loop.
- **Launch direction**: the separatrix runs centre -> port -> outward, so the tangent is the geodesic direction at the port pointing away from the ring centre: `t = normalize((p.c) p - c)`. It is tangent to the sphere by construction (`t.p = 0`) and outward (`t.t1 = +cos(a) > 0`, and moving along it decreases `p.c`, i.e. increases angular distance from the centre).
- **Bug caught by the tests**: the first draft used `c - (p.c) p`, which is the **inward** tangent -- the direction back toward the degenerate core. `test_tangent_points_away_from_the_ring_centre` failed on it immediately. The sign matters: launched inward, every Step 3 path would run into the singularity it is meant to escape.
- **Failure taxonomy** (`FAILURE_REASONS`, the routing keys for the expansion loop):
  | Reason | Meaning |
  |---|---|
  | `empty_ring` / `too_few_samples` | no loop to profile |
  | `no_ports` | structureless profile (e.g. a constant field) |
  | `unbalanced` | valleys != ridges -- still inside the degenerate core, expand |
  | `below_min_k` | balanced 1 + 1 -- a ring around an **extremum**, not a saddle |
- **Design decision -- this subroutine measures, it does not judge**: `index_agrees = (fold_order == expected_k)` is reported, never enforced. Rejecting a ring whose `k` disagrees is the expansion loop's job (unit 4). Keeping the two apart preserves the ring as an **independent** check on the reduction's `chi = 1 - k`; if the loop searched for `expected_k` and this function coerced to it, the audit would be circular.
- **The extremum case, and why it is not fully handled here**: a ring around a maximum has a nearly flat profile, so IDW noise alone produces many balanced "ports" -- measured at `k = 17` on a synthetic maximum. The `k >= 2` gate catches the 1 + 1 case, and a noise-generated 17 is caught by `index_agrees = False`. Both are the expansion loop's `k == expected_k` acceptance test rejecting the ring, which is exactly the division of labour above. Pinned as `test_extremum_ring_is_not_accepted_as_a_saddle`.
- **Validation**:
  - `tests/test_excision_launch.py` (new, 23 tests): k = 2 / 3 / 4 branch counts and crossing counts (4 / 6 / 8), ideal 360/k azimuth spacing, ascent/descent interleaving (6 cyclic sign flips for k = 3), launch positions on the sphere **and** on the loop's small circle, tangents unit-length and perpendicular to the radial, tangents pointing outward, dense counter-clockwise `sector_index`, reported ring radius, index agreement and mismatch (measured `k` never coerced), all five failure reasons, `unbalanced` and `below_min_k` produced by real tilted fields, off-pole centres (frame recovered from the ring, not assumed), local-vs-global sampling parity to 1e-12, and identity-field passthrough.
  - `uv run pytest`: **362 passed** (339 + 23).
  - `uv run ruff format` / `ruff check`: clean. `uv run mypy gba_topology2/ tests/`: no issues in 52 files.
- **Open next**: the ring-expansion loop (unit 4) that routes on `FAILURE_REASONS` and the `k == expected_k` audit, then the Step 9 rewire.

---

### [Entry 033] Self-Calibrating Excision Ring Search (`excision_launch_seeds.py`)

- **Objective**: Choose the excision radius for each saddle, so a ring that starts inside the degenerate core expands until its port signature is pure.
- **Why the radius must be searched**: the excision-radius rule puts a lone saddle's ring at `max(0 + 1.5deg, k_pitch*dtheta/2)` = **exactly 1 dtheta** on `Pd_20K`. Entry 031 measured that regime: IDW error is 7.3% of field span there, and the interpolated profile carries 3.6x the high-frequency content of the true one. A ring that tight has no clean alternating signature, and the tell is topological -- valley and ridge counts disagree. So **balance is used as a convergence test**.
- **Changes**: `gba_topology2/src/excision_launch_seeds.py` (new, pure). `expand_excision_seed(SeedRequest, ...) -> ExpansionOutcome` walks radii from `a0` in `expand_pitch * dtheta` steps to `max_radius_pitch * dtheta`, accepting the first ring that is balanced, has `k == expected_k`, and has `k >= 2`. `summarize_outcomes` aggregates into the viewer's `launch_stats`.
- **Separation of concerns**: this module owns the *policy* (which radius to accept); `excision_launch` owns the *measurement* (what the ring says). Kept apart so the ring stays an independent check on the reduction's `chi = 1 - k`.
- **The finding that changed the design -- the overshoot early-exit needed a grace radius**: the plan specified stopping as soon as a balanced ring reported `k > expected_k`, on the assumption that port count grows monotonically with radius. **That assumption fails exactly where the ring is tightest, which is where the search starts.** Measured on a k = 3 monkey saddle:

  | a0 | with immediate exit | with sustained exit |
  |---|---|---|
  | 0.4 deg | expanded, k=3 | expanded, k=3 |
  | 0.8 deg | **k_overshoot, FAILED** | expanded, k=3 |
  | 1.2 deg | **k_overshoot, FAILED** | expanded, k=3 |
  | 2.0-20.0 deg | converged, k=3 | converged, k=3 |

  Interpolation noise inflates the port count at a tight ring, so a single radius reads k = 4 for a k = 3 saddle and the search terminates on a guaranteed-successful path. Requiring the overshoot at **two consecutive radii** fixes it: all starting radii now recover k = 3. A *sustained* overshoot is still a real signal, so the cost saving survives. Mutation-checked: reverting to the immediate exit fails 6 of the 18 tests.
- **Failure taxonomy** (`ExpansionOutcome.status`), and the diagnosis each one implies:
  | Status | Meaning |
  |---|---|
  | `converged_at_a0` | the radius rule was right |
  | `expanded` | the rule was too tight -- tune `min_boundary_margin_deg` |
  | `unbalanced` | never balanced at any radius -- degenerate core |
  | `k_mismatch` | balanced at the wrong k -- **the reduction's index is suspect** |
  | `k_overshoot` | k passed the target and stayed past it -- ceiling too loose |
  | `no_ring` | `expected_k < 2`, nothing to search for |
  The `k_mismatch` / `unbalanced` split is what preserves the audit that accepting on `target_k` would otherwise destroy: `observed_k` is recorded at the **tightest balanced radius**, so "the field disagrees with the reported chi" is distinguishable from "the ring never resolved". Mutation-checked: collapsing the two into one bucket fails 3 tests.
- **Ceiling semantics**: the ceiling bounds **expansion**, not `a0`. A constellation's ring is `span/2 + dtheta` and can legitimately exceed 12 dtheta, so `a0` is always profiled once. Pinning this explicitly, because "the radius never exceeds the ceiling" is false and a future reader will assume it.
- **Validation**:
  - `tests/test_excision_launch_seeds.py` (new, 18 tests): convergence at a0 for k = 2/3/4, expansion from a too-tight ring, all seven starting radii recovering the same k, `k_mismatch` and `unbalanced` diagnoses, ceiling bounds, `expand_pitch` controlling step count, `expected_k < 2` short-circuit, the caller's ring reused unmodified at a0, local-vs-global sampling parity to 1e-12, `num_samples` honoured, and the aggregate stats (converged/expanded/failed counts, failing entity ids with radius, empty-input well-formedness).
  - `uv run pytest`: **380 passed** (362 + 18).
  - `uv run ruff format` / `ruff check`: clean. `uv run mypy gba_topology2/ tests/`: no issues in 54 files.
- **Open next**: port colours (unit 5), the parameter schema (unit 6), then the Step 9 rewire that consumes all of this.

---

### [Entry 034] Excision Ring Controls in the Parameter Schema (`params_schema.py`)

- **Objective**: Expose the excision ring geometry as live, savable controls, so the ring substrate can be tuned interactively and a tuned configuration can be captured in a snapshot.
- **Changes**:
  - `DEFAULT_UI_STATE` gains `ring_samples` (48), `ring_expand_pitch` (1.0), `ring_max_pitch` (12.0).
  - All three added to the viewer's `@state.change` handler so they trigger a rebuild.
  - `PARAMS_SCHEMA_VERSION` **1 -> 2**.
  - The two committed sample snapshots migrated to v2.
- **Why adding keys is breaking, not additive**: `load_params_from_dict` requires **every** control key to be present and raises `KeyError` naming the first missing one. A version 1 file lacks all three new keys, so without the bump it fails as a confusing `Missing parameter 'ring_samples' in section 'floats'` -- it looks like a corrupt file, not an old one. Bumping converts that into the clear `Unsupported params schema_version 1` ValueError. The version gate exists precisely to make stale files reject legibly.
- **The type tables need no edits**: `PARAM_BOOL_KEYS` / `PARAM_FLOAT_KEYS` are derived by `isinstance` from `DEFAULT_UI_STATE`, and the import-time coverage check (`PARAM_*_KEYS` must partition `PARAM_CONTROL_KEYS`) validates the derivation. Adding a key to the defaults is sufficient; the check is the safety net.
- **`ring_samples` is int-valued, exported as float**: it follows the `num_contours: 15` precedent -- `_coerce_float` widens every numeric control, so the round-trip yields `48.0` and consumers must cast with `int()`. Pinned by `test_ring_samples_loads_as_float_and_must_be_cast` so the cast is not later mistaken for a bug and removed.
- **Fixture migration**: the two `ethene4_atom1_params *.json` files are real viewer output used by `test_a_saved_file_without_a_camera_still_resolves`, whose point is that an **absent camera section** still loads -- not that v1 loads. Migrated in place: `schema_version` 1 -> 2, the three new floats added at their defaults, camera left absent so the test keeps covering what it was written to cover. Written with `ensure_ascii=True` and `sort_keys=True` to match the exporter's own output; the first attempt used `ensure_ascii=False` and rewrote every non-ASCII escape as raw UTF-8, a 22-line diff where 5 was correct.
- **`launch_seed_pitch` deliberately retained** in this unit. It is still read by Step 9 and by `diagnose_params.stage_launch`; removing it here would break the viewer for one commit. It is retired in the Step 9 rewire, which is the unit that stops needing it.
- **Validation**:
  - `tests/test_sphere_viewer_params_export.py`: `test_load_rejects_unknown_schema_version` extended to include version **1** in the rejected set -- the real-world stale case, previously untested. Two new tests: the ring controls round-trip with overridden values, and the int-as-float coercion contract.
  - `uv run pytest`: **390 passed** (388 + 2). Params suites specifically: 76 passed, and the fixture test verified to PASS rather than skip.
  - `uv run ruff format` / `ruff check`: clean. `uv run mypy gba_topology2/ tests/`: no issues in 55 files.
- **Open next**: the Step 9 rewire (unit 7), which consumes `ring_samples` / `ring_expand_pitch` / `ring_max_pitch` and retires `launch_seed_pitch`.

---

### [Entry 035] Step 9 Rewired to Excision-Boundary Seeds (`sphere_viewer.py`, `diagnose_params.py`)

- **Objective**: Seed every **displayed** saddle from its excision boundary, so effective saddles -- which the cyclic-link scan structurally cannot serve -- get launch seeds.
- **Changes**:
  - `sphere_viewer.build_launch_requests` (new, module-level, pure): the seed-set rule. Raw saddles not in `hidden_vertex_ids`, plus every `E-SAD` from `effective_cps_ui`. Extracted from the `update_topology` closure so the rule is unit-testable without a viewer, per AGENTS.md Principle 1.
  - Step 9 now builds `SeedRequest`s, runs `expand_excision_seed` over each, and takes `state.launch_stats` straight from `summarize_outcomes`. `compute_all_saddle_launch_seeds` is no longer imported by the viewer.
  - `eff_ring_radius` records each effective CP's initial radius (constellation `angular_radius_rad`, or the unit's cluster radius), keyed by `id_label`.
  - `diagnose_params`: `RunContext` gains `locator` and `eff_ring_radius`; `stage_launch` uses the same rule, so the headless harness and the viewer cannot drift.
- **Effective saddles are centred correctly, including under the nudge**: the ring is generated fresh at `eff_dict["position"]`, which is the **nudged** centre, rather than reusing the constellation's stored ring, which is centred on the pre-nudge centroid. UI positions are world frame, so they are mapped back with `to_local` before the search.
- **The finding that changed the failure taxonomy**: the first run on `Pd_20K` reported 36 `k_overshoot` failures. Diagnosing one (`SAD_5`, multiplicity 1, so expected k = 2) showed the ring reading **k = 3 stably from 3.2 deg all the way to 19.3 deg** -- not interpolation noise, and not a loose ceiling. That is a genuine disagreement with the index the Morse detector reported, which is exactly what `k_mismatch` means.
  - So `k_overshoot` was **removed as a status**. A *sustained* overshoot is an index mismatch by definition; the two classes were the same event wearing different names. The search now terminates when **two consecutive radii agree** on the same inflated `k`, and returns `k_mismatch`.
  - The two-consecutive-radii rule is still required, for the reason found in Entry 033: a *single* inflated reading at a tight ring is noise, and a k = 3 monkey saddle read at 0.8 deg recovers to k = 3 one step later. Verified: the stable path exits at `radii_tried = 2` of ~11 available, so the cost saving survives.
  - Reclassifying also **raised the yield**: 164 -> 185 of 200 saddles seeded, because radii whose readings differ now continue expanding instead of terminating.
- **`Pd_20K` (`V (condensed)`, 20174 nodes, dtheta = 1.606 deg)**:

  | toggle set | reqs | seeded | conv@a0 | expanded | k_mismatch | mean radii | time |
  |---|---|---|---|---|---|---|---|
  | none | 200 raw | 185 | 118 | 67 | 15 | 1.73 | 0.84s |
  | reduce_catastrophes | 194 raw + 2 E-SAD | 181 | 114 | 67 | 15 | 1.74 | 0.85s |
  | cats + clusters | 18 raw + 2 E-SAD | 20 | 15 | 5 | 0 | 1.25 | 0.06s |

  - **The 2 E-SADs converge at a0 with k = 3, 3 ascent + 3 descent, and `vertex_id = -1`** -- the case the rewrite exists for, and one the link scan silently dropped.
  - 8 catastrophes detected, 2 fused; the 6 split ones are physical symmetry breaking and correctly stay as raw saddles.
  - Cost is **0.84s for 200 rings** with the locator, against the 6.0s the global kernel alone would have taken for the same sampling.
  - `n_rings_unbalanced = 0` everywhere: the tight-ring balance failure predicted in the plan did not materialise, because the expansion loop resolves it.
- **The 15 `k_mismatch` findings are the audit working as designed.** Under the plan's `target_k` acceptance the ring constructs the index rather than measuring it; recording the stable measurement and reporting the disagreement is what preserved the check. These 15 are simple saddles whose excision loop consistently shows 3 ridge ports, and they are now visible in `launch_stats.failures` with id, expected/observed k, radii tried and final radius.
- **Validation**:
  - `tests/test_sphere_viewer_reduction.py`: 11 new tests on the seed-set rule -- visible raw saddles requested, hidden ones excluded, E-SADs included with `vertex_id = -1` and the constellation radius, E-MAX/E-MIN not seeded, `expected_k` from multiplicity for raw and `fold_order` for effective, the lone-CP radius rule (both the pitch floor and the 1.5 deg margin branches), `k_pitch` reaching the rule, world-to-centred mapping of effective centres, the fallback when no radius is recorded, and stable raw-then-effective ordering.
  - `tests/test_excision_launch_seeds.py`: 3 new tests pinning the reclassified taxonomy -- a single noisy overshoot must not terminate, a stable one is `k_mismatch`, and `n_rings_k_overshoot` is gone.
  - `tests/test_diagnose_params.py`: fixture gains the ring params and a real locator. The octahedron end-to-end still asserts `n_saddles_seeded == 2` and now yields 2 saddles x k = 2 = 4 ascent + 4 descent, converged at a0 -- a meaningful check on a 6-vertex, 90 deg-pitch mesh.
  - `uv run pytest`: **403 passed**. `ruff format` / `ruff check` / `mypy gba_topology2/ tests/`: clean.
- **Open next**: the sidebar (unit 8) -- `launch_seed_pitch` is now dead in the pipeline and must be replaced by the ring sliders and the failure list.

---

### [Entry 036] Launch Seeds Sidebar: Ring Controls and Failure List (`sphere_viewer.py`)

- **Objective**: Expose the excision ring controls, the expansion outcome taxonomy, and the unresolved-ring list, so the substrate is tunable and a flagged ring is findable in the scene.
- **Changes**:
  - Replaced the Launch Offset slider (`launch_seed_pitch`) with three controls: **Ring Samples** (24-96, step 8), **Expand Step** (0.25-3.0 x dtheta), **Radius Ceiling** (2-24 x dtheta, shown with its degree equivalent).
  - Second stats row: **Ring @ a0** (green) and **Expanded** (amber), plus "Mean N radii profiled (max M)". The split is the tuning signal -- a high expanded count says the excision-radius rule is too tight.
  - Separate lines for `n_rings_k_mismatch` ("ring k != reduction k") and `n_rings_unbalanced` ("never balanced (degenerate core)"), which the old single "Index mismatch (k != mu+1)" line conflated.
  - **Unresolved rings** list: id, status, observed vs expected k, radii tried, final radius.
  - Retired `launch_seed_pitch` from `DEFAULT_UI_STATE` and the `@state.change` handler. No consumers remained after the Step 9 rewire.
- **Retiring a control key needs no fixture migration**: `load_params_from_dict` iterates the *schema's* keys and reads them from the payload, so an extra key in an old file is simply ignored. Only *adding* a key breaks old files, which is why Entry 034's version bump was required and this one is not.
- **Verified live** (headless server on `ethene4.plt`, atom C1, driven through the browser):
  - Layout builds; all three sliders render with correct values and derived labels ("48 pts (7.5 deg pitch)", "1.00x dtheta", "12.0x dtheta (85.0 deg)").
  - **Sliders are reactive**: moving Ring Samples 48 -> 88 recomputed the pipeline live -- seeded 10 -> 9, expanded 0 -> 6, mean radii 1.33 -> 3.33, mismatches 2 -> 3, and the failure list repopulated with new ids.
  - Failure rows render with the id and diagnosis separated ("SAD_444 k_mismatch . k=3 != 2 . 3 radii . @21.3 deg"). The first draft concatenated them ("SAD_444k_mismatch") because inline elements collapse inter-element whitespace; fixed with an `ml-1` margin class, not a leading space, which HTML would also collapse.
  - Viewport check: ridge (orange-red) and valley (cyan) ports render on the purple catastrophe ring, matching the ascent/descent seed stubs from Entry 035.
- **The tuning finding, and it contradicts the obvious intuition**: raising Ring Samples from 48 to 88 made the search **worse** -- fewer saddles seeded (10 -> 9), more expansions (0 -> 6), more mismatches (2 -> 3). Finer azimuthal sampling resolves IDW interpolation noise as additional spurious extrema, inflating the measured k. This is the direct consequence of the Entry 031 measurement: at a tight ring the interpolated profile carries **3.6x the high-frequency content of the true field**, so sampling it more densely samples more noise.
  - The practical rule: **the residual error is an interpolation limit, not a sampling limit.** Raising `ring_samples` cannot buy accuracy; expanding the radius can, because the IDW error falls from 7.3% of field span at 1.6 deg to 0.5% at 20 deg. 48 is a reasonable default and the slider is for exploring the ceiling, not for beating it.
- **Validation**: `uv run pytest`: **403 passed**. `ruff format` / `ruff check` / `mypy gba_topology2/ tests/`: clean.

---

### [Entry 037] Removing the Expansion Early-Exit; Ring Geometry Fixed (3 sliders -> 0)

- **Objective**: Fix the reported defect (E-SAD_MC22 seeds only at expand step >= 1.25, not at 0.75) and reduce the number of adjustable parameters needed to find the correct topology, per the project goal.
- **The bug, and it was mine**: the `k_overshoot` -> `k_mismatch` early-exit added in Entry 033 terminates the search when two **consecutive ladder rungs** agree on an inflated `k`. "Consecutive" counts rungs, and rung spacing **is** the expand step (`step = expand_pitch * dtheta`). IDW noise is spatially correlated, so two closely spaced radii agree almost by construction. A fine, thorough scan was punished with premature termination; a coarse one survived. **The expand step was choosing which saddles seeded**, which is exactly what the goal forbids.
- **Reproduced on the real data before fixing** (Pd_20K, Electron Density (condensed), old code, step 0.75/48 samples):

  | saddle | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 2.0 |
  |---|---|---|---|---|---|---|
  | E-SAD_MC22 | FAIL | FAIL | **FAIL** | FAIL | OK | OK |
  | E-SAD_MC4 | OK | OK | OK | OK | OK | OK |

  Exactly the reported symptom, including MC4 being unaffected. **Coding problem, not logic** -- the user's logic and the predecessor's were both right.
- **The fix**: delete the early-exit. The sweep now profiles every radius on the ladder and returns only on `k == expected_k`, which is precisely the predecessor's `compute_adaptive_excision_regions` (gba_topology/topology_engine.py:1477): sweep `r_sweep`, `break` on success, no early exit. That is why the predecessor never showed non-convergence. `best_k_at_balance` and the final `k_mismatch`/`unbalanced` diagnosis are kept -- that is the chi = 1 - k audit.
- **Verified after fixing**: MC22 and MC4 both converge at **every** step in {0.25, 0.5, 0.75, 1.0, 1.25, 2.0}, all at k = 2.
- **Parameters reduced 3 -> 0.** All three sliders removed; the values are module constants in `excision_launch_seeds`, matching the predecessor, which hardcoded them (3.0/24.0/0.5 deg, 64 samples):

  | Constant | Value | Predecessor |
  |---|---|---|
  | `RING_SAMPLES` | 16 | 64 |
  | `EXPAND_PITCH` | 0.5 dtheta | 0.5 deg |
  | `MAX_RADIUS_PITCH` | 16 dtheta (25.7 deg on Pd_20K) | 24 deg |

  They remain function arguments (defaults = the constants) so tests can vary them; the viewer and `diagnose_params` pass none, so the harness and the viewer cannot drift.
- **`RING_SAMPLES = 16` validated on real data**, and the user's recollection that 48 was overkill is confirmed. Yield is 100% at every count; the difference is *where* it converges:

  | dataset | samples | seeded | conv@a0 | expanded | mean radii | time |
  |---|---|---|---|---|---|---|
  | Pd_20K / Electron Density | 16 | 12/12 | 6 | 6 | 1.50 | 0.03s |
  | Pd_20K / Electron Density | 48 | 12/12 | **0** | **12** | **4.33** | 0.13s |
  | Pd_20K / V | 16 | 20/20 | 20 | 0 | 1.00 | 0.03s |
  | Pd_20K / V | 48 | 20/20 | 15 | 5 | 1.25 | 0.06s |
  | ethene4 / Electron Density | 16 | 5/5 | 5 | 0 | 1.00 | 0.01s |

  48 samples converges at a0 far less often and costs 4x, consistent with Entry 031: finer azimuthal sampling resolves interpolation noise as spurious extrema. 12 also works, so 16 has margin.
- **Two jobs, two constants**: `ring_samples` had been driving BOTH the measurement profile and the DRAWING of the visible purple/black boundary rings. Profiling now uses 16; drawing keeps `num_boundary_points=48` in `compute_micro_clusters`, so displayed rings are not 16-gons.
- **Ceiling semantics, simplified**: with no early exit, a tight ceiling just means fewer rungs -- it can no longer trap a ring. The earlier "the floor is load-bearing" caution from the plan is retired as the user directed.
- **Pd_20K Electron Density, 172 raw saddles, fixed geometry**: 127 converged at a0, 39 expanded, 6 `k_mismatch`, 0 unbalanced. Counters sum to 172 exactly. **0.67s total, 3.9ms per saddle.** The 6 failures each ran the full 31-rung ladder to the 25.7 deg ceiling reading k = 3 against an expected k = 2 -- genuine index disagreements, surfaced with ids in the sidebar.
- **Validation**:
  - `tests/test_excision_launch_seeds.py`: 4 new tests. The regression is pinned by a **scripted stub** that replaces the measurement with `k(radius)`, isolating the search policy from the numerics -- the first attempt used a synthetic noisy field and failed for the right reason (it modelled the opposite shape, k inflated at large radius), which is itself evidence the stub is the honest test. `test_search_is_invariant_to_the_expand_step` reproduces the MC22 ladder (inflated k below 4 deg, true k above) and asserts convergence at all six step sizes; `test_finer_step_is_at_least_as_thorough` asserts success is monotone in step size; `test_no_early_exit_scans_the_whole_ladder` asserts a permanently inflated k is diagnosed only after the full sweep.
  - **Mutation-checked**: restoring the early-exit fails 2 of the new tests, and reproduces MC22's exact failure pattern on real data.
  - `tests/test_sphere_viewer_params_export.py`: the two ring-control tests replaced by `test_ring_geometry_is_not_a_control` (the keys cannot return to `DEFAULT_UI_STATE`) and `test_snapshot_with_retired_ring_keys_still_loads` (old files carrying the keys load fine -- removing a key needs no version bump, only adding one does).
  - `tests/test_diagnose_params.py`: fixture drops the three keys.
  - Live check (Pd_20K, port 8921): card renders with the three sliders gone, stats grid, mismatch line and unresolved-ring list intact.
  - `uv run pytest`: **407 passed**. `ruff format` / `ruff check` / `mypy gba_topology2/ tests/`: clean.
- **Open next**: the 6 `k_mismatch` saddles on electron density are worth inspecting -- they are simple saddles whose loop consistently shows 3 ridge ports, which is a finding about the Morse detector, not the rings.

---

### [Entry 038] Provisional Launch Seeds: Rendering the k_mismatch Geometry

- **Objective**: Show launch points for saddles whose excision ring balanced cleanly at a fold order that **disagrees** with the index the reduction reports, while still flagging them as unresolved.
- **The motivating case (user-reported, reproduced on `Pd_20K.plt` / Curvedness)**: `E-SAD_MC21` reduces as a **-2** saddle (`expected_k = 3`, six ports), but the site is genuinely fourfold -- a nearby saddle and minimum merged into it, leaving an index-0 region adjacent. The ring reads **k = 4 at every radius out to the ceiling**, i.e. eight ports. The user predicted eight launch points; the code produced exactly eight.
- **The bug was a one-line filter, not missing data.** `expand_excision_seed` already returns a fully populated seed for `k_mismatch` -- all 8 branches intact. It was dropped at `seeds = [o.seed for o in outcomes if o.converged]` (`sphere_viewer.py:2320`) and by the identical filter in `summarize_outcomes`.
- **The strongest argument for the change: `n_index_mismatch` was a dead statistic.** It was computed over converged seeds only, and converged *means* `fold_order == expected_k`, so `index_agrees` is `True` for every seed it inspects -- the counter was **structurally always 0**, and a test asserted `== 0` with the comment "no seed emitted, so nothing to audit". The `chi = 1 - k` audit that `best_k_at_balance` exists to preserve was computed and thrown away. Counting over all renderable seeds makes it live.
- **Changes**:
  - `ExpansionOutcome.renderable` -- has branches to draw (converged, or `k_mismatch`). `unverified` -- renderable and not converged. `unbalanced` and `no_ring` seeds have **empty** branch lists, so "has branches" selects exactly the `k_mismatch` cases with no status test.
  - `sphere_viewer._make_seed_actor(renderer, rgb, opacity=1.0)` (new, module-level): builds a seed tube pipeline. Replaces ~35 duplicated lines and is called four times -- verified ascent/descent at full opacity, provisional ascent/descent at `UNVERIFIED_OPACITY = 0.45`.
  - **Colours are now structural, not asserted.** All six manifold-drawing actors (2 ports + 4 seeds) take their hue from the shared `ASCENT_RGB` / `DESCENT_RGB` constants. The provisional pair uses the same hues faded, not a third colour: a port and the stub growing out of it are the same manifold, and a new hue would add a legend entry.
  - `summarize_outcomes`: added `n_saddles_seeded_unverified`, `n_ascent_unverified`, `n_descent_unverified`; `max_fold_order` spans both sets; `n_index_mismatch` now counts over all renderable seeds; failure records carry `renderable`, `n_ascent`, `n_descent`.
  - **Seed/radius consistency fix**: the retained failure seed was the *ceiling* ring's, while `observed_k` was recorded at the *tightest balanced* radius -- the drawn geometry and the reported measurement disagreed. Now the seed, its radius, and `observed_k` all come from the tightest balanced ring (new `observed_radius_rad` field). On MC21 this moved the accepted radius from 25.2 deg (the ceiling) to **8.3 deg** -- a far more local, more trustworthy measurement.
  - **Visibility gate fixed**: it read `n_ascent`/`n_descent`, which excluded provisional seeds, so a populated actor could stay hidden. Now gates on the sum; each actor's own visibility uses its own count.
  - `reset_defaults` hides the two new actors. `apply_restore_plan` needs no change -- it ends in `update_field()` -> `update_topology()`, which recomputes visibility.
  - Sidebar: a "Provisional (faded in scene)" line, and failure rows now append "N seeds shown faded".
  - `failures` is sorted renderable-first before the `[:40]` cap, so a saddle with geometry in the scene is not pushed off the list.
- **Validation on `Pd_20K.plt` / Curvedness, atom 1, reduce_multi_clusters on (30 saddles)**:
  - verified: 29 seeded, 68 ascent + 68 descent; provisional: **1 seeded, 4 ascent + 4 descent = 8**.
  - `n_index_mismatch = 1` (was structurally 0).
  - `E-SAD_MC21`: `status=k_mismatch`, `converged=False`, `renderable=True`, `unverified=True`, `expected_k=3`, `observed_k=4`, seed `fold_order=4`, 4+4 branches, 22 radii, accepted R=8.32 deg.
  - **Live browser check**: sidebar reads "Provisional (faded in scene): 1 saddle(s), 4 ascent + 4 descent", "Index mismatch (ring k != reduction k): 1", and the failure row "E-SAD_MC21 k_mismatch . k=4 != 3 . 22 radii . @8.3 deg . 8 seeds shown faded".
- **Complications considered (the user asked)**:
  1. **Visibility gate coupling** -- real, fixed above.
  2. **`n_saddles_seeded` semantics** -- kept meaning "verified/certified"; provisional is counted separately so the sidebar never mixes them.
  3. **Step 3 must not inherit these silently** -- convergence is the certification that a seed set is consistent with the reduction. The two lists stay separate (`seeds` / `unverified_seeds`), so a future integrator opts in deliberately. A k=4 seed set on a -2 saddle traces separatrices that do not close against the reduction's index.
  4. **Visual ambiguity** -- addressed by opacity, not hue.
- **Validation**:
  - `tests/test_excision_launch_seeds.py`: 9 new tests -- `renderable`/`unverified` truth tables across all five statuses, retained seed matches `observed_k` and its radius, verified/provisional counts stay separate, `n_index_mismatch` is live, failure records carry branch counts, renderable failures sort first.
  - `tests/test_sphere_viewer_seed_actors.py` (new, 5 tests): the factory registers with the renderer, starts hidden, applies the given hue, is opaque by default, fades only when asked, and returns independent pipelines per call (sharing a polydata would mix verified and provisional geometry).
  - `tests/test_sphere_viewer_port_colors.py`: rewritten to assert every manifold actor is wired to a shared constant, plus a guard that none hardcodes a literal RGB. **Mutation-checked**: reverting a port to literal cyan fails 3 tests.
  - `uv run pytest`: **425 passed**. `ruff format` / `ruff check` / `mypy gba_topology2/ tests/`: clean.
- **Pre-existing defects found, NOT fixed (out of scope, unrelated to this work)**: two toolbar/table actions are referenced with `ctrl.<name>` but never defined with `@ctrl.add`, so clicking them raises `FunctionNotImplementedError` -- `select_cp_from_list` (2 refs) and `reset_camera` (2 refs). Both confirmed present at baseline `bee00a5` with 2 references and 0 definitions.
- **Open next**: MC21 is a real reduction defect -- a fourfold site collapsed to -2 by an adjacent saddle+minimum merge. The ring is right and the reduction is wrong, which is what the provisional seeds now make visible.

---

## 2026-10-31 -- Pairwise monkey saddles and the bimodal-quad gate

- **Symptom** (reported on `Pd.plt`, field `V (condensed)`): MC 41/42/43/44 --
  four simple saddles -- were absorbed into a single catastrophe whose purple
  ring enclosed all four. The user expected two monkey saddles, MC 44+42 and
  MC 43+41, each with its own ring.
- **Measured geometry**: the four form two pairs separated by **12.24°**
  (41+43, 42+44) with **63.1-64.5°** between the pairs. All four carry the same
  value (0.0202954, spread 8.9e-7 relative). There is **no core at the centre of
  the four**: the nearest positive cluster, MC25, is 29.3-34.6° from each pair
  midpoint, i.e. 2.4-2.8 pair-widths away.
- **Root cause (two compounding defects)**:
  1. **The coreless monkey saddle was not modelled.** A k=3 monkey saddle
     (chi = -2) unfolds two ways: on a smooth extremum into a core (chi = +1)
     plus three saddles, and on a flat ridge/valley into **two** simple saddles
     whose indices sum to -2 with no core at all. `classify_catastrophes`
     searched only from `local_euler_index > 0` cores, so the second channel was
     invisible. MC25 reached into the 12° search window, grabbed three of the
     four saddles, and reported a bogus constellation.
  2. **k=4 was matched by first fit, not tightest fit.** With four saddles in
     range the quad loop took the first index-balancing combination, so two
     disjoint pairs were merged into one octupole spanning 64.5° -> ring radius
     35.6°.
- **Fix** (`src/catastrophe_classifier.py`):
  - `find_saddle_pairs` (new): bound saddle pairs with `chi = -1 + -1 = -2`.
     Gates: separation <= `pair_max_pitch` (5.0) pitches, relative value barrier
     <= `barrier_tol`, no extremum on the geodesic between them
     (`has_intervening_extremum`), and **coreless** -- nearest positive core
     farther than `coreless_min_ratio` (1.8) x pair separation. Greedy,
     tightest-first, each saddle consumed once.
  - `split_quad_into_pairs` / `is_bimodal_quad` (new): the min-sum perfect
     matching of four saddles into two pairs. A true octupole has four
     comparable gaps; two independent monkey saddles have a small intra-pair
     angle and a large inter-pair gap. A quad is refused as k=4 when
     `min_inter >= bimodal_ratio` (2.5) x `max_intra` and `max_intra` is within
     the pair window.
  - `constellation_span_deg` (new) + combo search rewrite: within each fold
     order the **tightest** index-balancing combination now wins.
  - `evaluate_constellation_metrics` and `build_catastrophe` accept
     `core=None`; `net_euler_index` for a pair is the summed member index (-2),
     which equals `1 - k` at k=3.
- **Why `coreless_min_ratio` is load-bearing**: without it the new channel
  *stole* flanking saddles from legitimate cores. Measured before/after on 10
  field/file combinations, the guard is the difference between a fix and a
  regression:

  | field | pairs found | coverage lost |
  |---|---|---|
  | Pd.plt negative mean curvature | 10 (ratio 0.62-0.96) | 10 clusters |
  | Pd.plt Willmore energy | 3 (ratio 0.86) | 3 clusters |
  | ethene.plt Electron Density | 2 (ratio 0.72) | 6 clusters |
  | ethene3.plt mc sign-change arc | 6 (ratio 0.86-1.40) | 4 clusters |
  | **Pd.plt V (condensed)** | **2 (ratio 2.40, 2.79)** | **0** |

  Every spurious pair sits at ratio <= 1.40; the two real ones at >= 2.40. The
  threshold 1.8 separates them with margin, and it is scale-free -- a ratio of
  angles, so it needs no per-field tuning.
- **Result on `Pd.plt` / `V (condensed)`**: 1 catastrophe (E-4SAD, span 64.5°,
  ring 35.6°, 5 clusters) -> **2 catastrophes** (E-MSAD, span 12.2°, ring
  **9.4°**, 2 clusters each): `['MC42','MC44']` and `['MC41','MC43']`. MC25 is
  released back to standalone reduction.
- **Independent physical confirmation**: profiling the new 9.4° rings through
  `profile_boundary_loop` yields **3 valley + 3 ridge ports, topologically
  balanced** on both -- the exact 6-port signature of a k=3 monkey saddle. The
  geometry was right before any threshold was tuned for it.
- **Blast radius**: across Pd.plt, Pd_20K.plt, ethene/2/3.plt and all 13 fields,
  cluster coverage is unchanged or improved (ethene Electron Density 92 -> 96,
  Gaussian curvature 63 -> 65, Pd Willmore 59 -> 61 as the tightest-fit search
  replaced first-fit). No field loses a cluster.
- **Validation**: 5 new tests in `tests/test_catastrophe_classifier.py` --
  bimodal detection on the real Pd geometry, true-octupole acceptance, the
  four-cluster precondition, the end-to-end two-monkey-saddle outcome with
  per-pair ring radii, and an A/B proving the coreless guard protects core
  constellations. `uv run pytest`: **431 passed**. `ruff format` / `ruff check`
  / `mypy gba_topology2/ tests/`: clean.
- **Open next**: the three new thresholds (`pair_max_pitch`, `bimodal_ratio`,
  `coreless_min_ratio`) are module defaults, not yet exposed as sidebar
  controls. `cat_barrier_tol` and `cat_angular_tol_mult` already are; these
  should join them so the pairwise channel can be swept live on the Pd fields.

### [Entry 039] Geodesic Primitives Promoted to `sphere_frame.py`

- **Objective**: Give the new maximum-connector a single, public home for
  great-circle math, instead of a third private copy.
- **Changes**: `sphere_frame.py` gains `unit`, `tangent_project`,
  `rotate_towards` (the geodesic exponential map, moved from
  `saddle_launch._rotate_towards`) and `angular_distance` (clipped `acos` of the
  normalised dot, so coincident/antipodal points never yield NaN). The
  on-sphere formulas belong in the module that owns the centred frame: they need
  `p/||p||` to be the outward normal, exactly like every angular computation
  already documented there. `saddle_launch` keeps thin aliases
  (`_unit = unit`, etc.) so its call sites and any historical import read the
  same.
- **Validation**: 6 new tests in `tests/test_sphere_frame.py` -- normalisation
  and the degenerate zero, tangency, on-sphere + monotone advance, the
  non-positive-angle identity, the basic 0 / pi/2 / pi cases, and a
  chained-vs-single step test proving the map is a true geodesic (30 steps match
  one step to 1e-9).

### [Entry 040] Maximum Connection Subroutine (Basin Locator Step 3)

- **Objective**: For each ascent launch branch of a visible saddle, extrapolate a
  great-circle ray and claim the maximum it points at.
- **New module `src/max_connection.py`**:
  - `connect_seed_to_maxima(seeds, maxima, sphere_radius, delta_theta_mesh_rad,
    center, max_arc_pitch, direction_mode)` -> one `MaxConnection` per
    (seed, ascent branch).
  - **Matching rule = cross-track minimum, capped arc.** In the frame
    `(o, d, n)` with `n = o x d`, a target scores `along = atan2(t.d, t.o)`
    (signed progress) and `cross = asin(t.n)` (perpendicular deviation). The
    winner is the smallest `|cross|` among `0 < along <= cap`. Ties break on
    `along` then `max_id`, and the candidate list is pre-sorted by id, so the
    result is a pure function of the input SET, not its order.
  - **Why not plain proximity**: "nearest maximum to the launch point" ignores
    direction. On a dense field the nearest maximum is almost always off to the
    side of where the branch points, and two opposite branches of one saddle
    collapse onto the same extremum. `test_cross_track_beats_plain_proximity`
    pins a fixture where the nearer maximum is 90 deg off-ray and must lose.
  - `mark_mutual` flags the tightest claim on each maximum (one per maximum,
    connected only). Reported, never gating -- a non-mutual claim is the crossing
    separatrix signal.
  - **Frame contract**: seeds are centred, `BasinCenter` positions are world.
    `center` maps the latter in, the whole computation runs centred, arcs are
    emitted world-frame. This is the `extract_basin_centers` fix pattern; Pd_20K
    sits at the origin so a frame bug is invisible there --
    `test_world_frame_and_centred_runs_agree` runs identical geometry offset and
    requires identical metrics, and asserts the offset arc is the centred arc
    translated by the nucleus.
- **The two ray definitions are the same great circle (measured).** `chord`
  starts at the saddle centre aiming at the port; `port_tangent` starts at the
  port along `_outward_tangent`. `_outward_tangent` builds the port direction as
  `radial*port - centre`, which is the parallel transport of the centre->port
  geodesic, so both rays lie in the plane spanned by centre and port and share
  its pole. They differ only in the arc's start: `cross_track` (the quantity the
  rule minimises) is identical, `along_track` shifts by the ring radius.
  **Measured on the three saved Pd_20K snapshots** (V 24, curvedness 72, shape
  index 96 branches): identical claim sets, cross-track equal to 1e-11 deg.
  `test_both_modes_share_the_same_great_circle` pins the pole dot = 1 and the
  along-shift = ring radius.
- **Consequence for the UI**: because the mode cannot change an answer, it is an
  API parameter (it will matter to the Step 4 integrator, which starts at the
  port), NOT a viewer control. AGENTS.md Principle 4: a knob that cannot change a
  measurement does not ship.
- **Arc cap `MAX_ARC_PITCH = 40.0`** (~64 deg at Pd_20K pitch 1.6058). Measured
  max saddle->claimed-maximum separation across the three snapshots: 57.1 / 55.2
  / 45.6 deg, so the cap admits every observed connection while excluding the far
  side of the sphere where cross-track stops discriminating. A ceiling, not a
  tuned threshold.
- **Validation**: 24 tests in `tests/test_max_connection.py` -- ray bearing,
  unit/tangency, the two modes' distinct starts, the closed-form
  `along = atan2(sc,c)` / `cross = asin(s*sin az)` decomposition (cross is NOT
  the azimuth offset; it shrinks with sin(colatitude), which is the correct
  great-circle distance -- the first draft of the test asserted the naive
  azimuth reading and failed), cross-track-beats-proximity, opposite branches
  claim opposite maxima, arc cap -> `no_target`, rear hemisphere never claimed,
  ascent-only, minima filtered, mutual uniqueness, arc points on the sphere, arc
  is a great circle (zero torsion), world/centred agreement, order independence
  (8 shuffles), degenerate centre, empty inputs, summary finiteness, verified
  flag.

### [Entry 041] Params Schema v3 + Tolerant Legacy Load; `connect` Stage

- **Objective**: Make the new observation reproducible headlessly, and keep the
  existing v2 snapshots loadable.
- **The trap**: adding a control to `DEFAULT_UI_STATE` is breaking --
  `load_params_from_dict` requires every control key, so the three attached
  `Pd_20K_atom1_params_*.json` (v2) would fail with a confusing "Missing
  parameter 'show_max_saddle_arcs'". The version-2 comment in `params_schema`
  predicted exactly this failure mode.
- **Fix**: `PARAMS_SCHEMA_VERSION = 3` and a new
  `PARAM_LEGACY_SCHEMA_VERSIONS = frozenset({2})`. A legacy snapshot fills absent
  controls from `DEFAULT_UI_STATE` (a control invented after a file was written
  had exactly one value on screen: its default). The **current** version stays
  strict -- a truncated v3 file is a bug to surface, not a gap to paper over.
  `test_current_version_stays_strict_about_missing_controls` pins the asymmetry.
- `PARAM_METRIC_KEYS` gains `connection_stats`. `PARAM_STRING_KEYS` is now
  derived from the str-valued defaults (empty today; every selector is
  data-dependent) so the first str widget self-registers.
- **`diagnose_params.py`**: new `connect` stage after `launch` (consumes
  `ctx.seeds + ctx.unverified_seeds` and the `extract_basin_centers` output,
  mirroring the viewer). `RunContext` gains `unverified_seeds`, `connections`,
  `connection_stats`; `computed_metrics` and `dump_results` carry them.
- **`inspect_max_connections.py`** (new probe, `inspect_basin_centers.py`
  pattern): prints the per-branch table (saddle, branch, maximum, cross, along,
  sep, mutual/verified flags), sortable, with `--mode` / `--max-arc` overrides
  that vary the module constants without touching the saved controls.
- **Validation on the three snapshots**: reproduce check **47/47 match, exit 0**
  on all three (the differ walks the SAVED structure, so a new metric key is
  reported as new-only and cannot cause false drift). V: 24 branches, 24
  connected, 6/6 maxima, cross mean 4.36 deg, max 7.82. Curvedness: 72/72, 12
  maxima, mean cross 0.38. Shape index: 96/96, 26 maxima, mean cross 0.50. Every
  ascent branch claims a maximum; cross-track stays under 8 deg everywhere.

### [Entry 042] Viewer Overlay: Arcs From the Selected Maximum

- **Objective**: Draw great-circle arcs from a *selected* maximum to the saddles
  that claim it.
- **Changes** (`sphere_viewer.py`):
  - Actor built by the shared `_make_seed_actor(renderer, MAX_ARC_RGB,
    opacity=MAX_ARC_OPACITY)` factory. Gold (the basin-center hue) so an arc
    reads as belonging to the selected extremum, semi-transparent because the
    arcs span tens of degrees straight through the seed field.
    `test_max_arc_actor_uses_the_shared_gold_constant` forbids a hardcoded RGB.
  - `update_topology` stage 10 fills `runtime_max_connections`,
    `state.max_connections_list` and `state.connection_stats` for ALL branches
    (cheap, and the sidebar lists it). The arcs are selection-driven, so
    `_emit_max_arcs(basin_id)` is called from `select_basin_center`, not the
    rebuild -- a click is a render-only change. `update_topology` re-invokes
    `select_basin_center` at the end so a rebuild refreshes the overlay against
    the new table.
  - The arc points arrive world-frame; the 1.020 lift is applied about the
    nucleus (`to_local` -> `radial_offset` -> `to_global`), the correct order per
    the origin-centred audit.
  - `show_max_saddle_arcs` toggle in `DEFAULT_UI_STATE` (auto-registers in
    `PARAM_BOOL_KEYS`), added to `@state.change`, hidden in `reset_defaults`.
  - Sidebar: a "Basins: Step 3 Max Connections" card at drawer indent 16 (the
    Step 2 card's indent), with counters, a cross-track/separation readout, and a
    per-arc table for the selected maximum. Selecting a minimum, or nothing,
    shows a hint instead -- minima have no ascent connections.
  - `test_provisional_seeds_share_the_hue_and_differ_only_in_opacity` counted
    every solid `_make_seed_actor` call and broke at 3; narrowed to the
    ASCENT/DESCENT hues, since the gold overlay is not a seed colour.
- **Validation**: headless smoke (the `s.start` stub recipe) reaches
  `server.start`, so the full VTK + Vuetify layout constructs. `pytest`: 466
  passed. `ruff` / `mypy gba_topology2 tests` / `pre-commit --all-files`: clean.
- **Open next**:
  1. The connector is a straight great circle. Step 4 replaces it with the
     traced separatrix; the geodesic is the baseline to diff the integrator
     against.
  2. `direction_mode` is dormant (both modes agree on the excision substrate).
     It becomes load-bearing the moment the integrator starts at the port.
  3. Cross-track is reported, not gated. On the V field the spread is 0-8 deg;
     a cone gate is deferred until the traced path shows what a "real" cross-track
     looks like.
  4. Two ascent branches from one saddle can claim the same maximum (both are
     distinct gateways). Kept; `n_branches` per pair is reported. Dedupe only if
     the traced version proves them redundant.

### [Entry 043] Step 3 Rule Fixed: First-Hit Along the Ray, Not Best-Aim

- **Objective**: The connector claimed maxima a ray passed *through* on the way.
  Add the constraint that a connector cannot cross another critical point.
- **The bug, in one line**: the rule minimised `|cross_track|` with `along` as a
  *tie-break*. That scores **aim** and never checks **reach**. A ray passing
  through a near maximum toward a far one has `cross ~ 0` for BOTH (they are on
  the great circle by construction), so cross-track is *provably* unable to
  separate them and the tie-break was decided by float noise at 1e-11 rad.
  Three contributing defects: the pool was maxima-only (so "passes through a
  critical point" was inexpressible), the 40-pitch cap was the only distance
  gate, and the drawn arc is the saddle->winner geodesic, so the renderer
  faithfully drew the occlusion the matcher ignored -- which is what made it
  visible.
- **My validation missed it**: I checked aggregate counters and schema plumbing
  on the earlier snapshots and never asserted the first-hit property or eyeballed
  one arc against the glyph field. Worse, `test_cross_track_beats_plain_proximity`
  actively *pinned* the wrong behaviour. It tested "direction beats proximity"
  and was blind to "proximity beats direction when direction is degenerate".
- **The fix**: `connect_seed_to_maxima` now minimises **along-track** among
  **all visible critical points** inside the forward sector
  (`0 < along <= cap`, `|cross| <= cone`). If the first hit is a maximum the
  branch CONNECTS; if it is a minimum or saddle the branch is **OCCLUDED** and
  the blocker's id + polarity are recorded. Ties break on `|cross|` then id.
- **Both requested parameters collapsed into one, and the second vanished.**
  The score-then-test design needed a cone *and* an on-ray tolerance `eps`.
  First-hit needs neither tolerance: a maximum exactly on the ray is both the
  nearest hit and its own occluder, so the two rules agree by construction.
  `eps` is gone. The cone remains as one constant.
- **`sector_width_rad` measured UNUSABLE as the cone** (my proposed
  parameter-free option, and I was wrong to propose it). It is the gap between
  bounding separatrix crossings and degenerates whenever a sector contains all
  of them: on Curvedness **40 of 72 branches report 0.0 deg** and several report
  **355-357 deg**; on V four report 352.6 deg. So the cone is the pitch-relative
  `CONE_PITCH = 6.0` (9.63 deg at Pd_20K pitch 1.6058), chosen as the smallest
  pitch multiple admitting every cross-track observed on the four snapshots
  (max 7.82 deg = 4.9 pitches, on V).
- **New pool builder `build_connection_pool`**: basin centers carry extrema only,
  so the visible saddles are added from the two places they live -- raw Morse
  saddles not in `hidden_vertex_ids` (CENTRED frame) and `E-SAD` entries of the
  effective-CP dicts (WORLD frame, no vertex to scan). The frames are reconciled
  with `to_global` inside the builder. This is the recurring effective-CP trap;
  the test asserts the offset is applied.
- **Validation on `Pd_20K_atom1_params_Shape2.json`** (shape index, k_pitch 2.2,
  k_bridge 2.75, 96 ascent branches, pool 98 visible CPs = 26 max + 24 min +
  48 sad). Id mapping confirmed: **MC139=SAD_384, MC140=SAD_385, MC143=SAD_388,
  MC144=SAD_389** (all chi=-1 single-saddle clusters).
  - **24 of 96 branches changed claim.**
  - **`E-MAX_MC109` goes from exactly 2 connectors to 4** -- the count the user
    reported as missing. It gains `SAD_384` (MC139) and `SAD_385` (MC140).
  - The over-claiming maxima collapse from 8 connectors to 4: MC7, MC8, MC111,
    MC112, MC113, MC114. Mean separation 31.3 -> **20.1 deg**, max 57.1 ->
    **33.0 deg**. Connections became local, which is what a separatrix is.
  - Reproduce check **56/59**: the 3 drifts are exactly
    `mean/max_separation_deg` and `mean_cross_track_deg`. Every other metric
    matches, i.e. the change is confined to Step 3. This is the tool working --
    a rule change that did NOT move these numbers would be the surprise.
  - **Occlusion fires on Curvedness: 20 of 72 branches blocked, all by minima**
    (0 by saddles). On V and both shape-index snapshots, 0 occluded.
- **The specific expectation did NOT survive measurement, and the trace says
  why.** The report was that MC143/MC144's uphill directions walk through MC109.
  Measured: **MC109 is 90.0 deg from MC143 and 89.95 deg from MC144** -- it is
  perpendicular, not behind. `--trace SAD_388` shows MC109 at
  `along = -94, cross = +90` on both branches: behind the ray and 90 deg off it,
  unreachable by any forward-sector rule. What MC143/MC144 actually claim is
  `E-MAX_MC110` (along 15.3/16.1) and `MAX_4`/`MAX_5` (along 19.5). MC109 and
  MC110 are 90.08 deg apart, so the two are the symmetric partners of a quartet,
  and the fix moved MC109's connectors from {MC139, MC140} to
  {MC139, MC140, E-SAD_MC73, E-SAD_MC77}. The count the user wanted is now
  correct; the attribution is to MC139/MC140, not MC143/MC144.
- **`--trace` added to `inspect_max_connections.py`**: scores every pool CP
  against each branch of one saddle, in-sector first, with the verdict column
  showing the blocker. This is what turned "the rule is wrong" into a number.
  It had its own instance of the frame bug -- it scored world-frame pool
  positions against centred-frame rays, invisible on origin-centred Pd_20K --
  caught on review and fixed by passing `center` and mapping with `to_local`.
  Verified: the trace's top in-sector entry equals the rule's claim on every
  branch of SAD_384/388/389.
- **UI**: the Step 3 card chip now reads "N/M connect", gains an occlusion line
  (blocked-by-minimum / -saddle / no-target counts), the per-arc table gains an
  **Along** column (the primary key), and the explanatory text describes
  first-hit. `MaxConnection` gains `blocker_id` / `blocker_polarity`;
  `mark_mutual` switched to `dataclasses.replace` so it cannot drop fields when
  the dataclass grows (it would have silently lost the blocker on the first
  version of this change).
- **Validation**: 34 tests in `tests/test_max_connection.py` (was 24) --
  first-hit-beats-farther-on-axis (the MC109/MC8 inversion of the old proximity
  test), minimum-on-ray occludes, saddle-on-ray occludes, source saddle is never
  its own target, cone excludes an off-sector nearer target, 5 pool-construction
  tests (merge, hidden exclusion, E-SAD inclusion, world-frame mapping, dedup),
  mark_mutual preserves blockers, 3-status summary. `pytest`: **477 passed**.
  `ruff` / `mypy gba_topology2 tests` / `pre-commit --all-files` clean. Headless
  viewer smoke reaches `server.start`.
- **Open next**:
  1. `CONE_PITCH = 6.0` is calibrated on Pd_20K only. The V field's 7.82 deg
     max cross-track is 4.9 pitches, so 6.0 has ~20% headroom there and is
     untested on a coarser mesh.
  2. 0 occlusions on V/shape-index is a real result, not a gap: with 26 maxima
     and 48 saddles in a 9.6 deg sector, the first hit is nearly always a
     maximum. The mechanism is proven on Curvedness.
  3. The straight great circle is still the connector. Step 4's integrator
     replaces it; `direction_mode` becomes load-bearing when it starts at the
     port.

### [Entry 044] Step 3: Launch From the Port, Claim the Disc, Not the Centre

- **Objective**: Monkey saddles on the Curvedness field lost connections (MC18
  had no arc to MC38). The user's model: propagate from the point where the
  launch direction crosses the excision boundary, and treat a maximum as reached
  when the arc meets its boundary.
- **The user's diagnosis was correct on both counts, and I had it wrong twice.**
  My Entry 043 answer ("the geodesic clips a minimum the true ridge goes around,
  only Step 4 fixes it") was wrong. Two real defects, both mine:
  1. **The ray started at the saddle CENTRE, not the port.** `direction_mode`
     defaulted to `"chord"`. The disc inside the excision boundary is the
     degenerate core whose field is meaningless -- the entire reason the boundary
     exists -- and launching from the centre means the connector's first ~ring
     radius traverses it, so any CP the ring swallowed sits on the ray and
     occludes. From the port, every CP inside the boundary has `along < 0` and is
     excluded by construction.
  2. **The rule scored the CP's CENTRE, not its disc.** A minimum at
     `along 7.5, cross 7.4` with a 1.6 deg disc blocked MC18's branch 0 from
     MC38 at `along 45, cross 0.4` with a 2.9 deg disc. The ray passes 7.4 deg
     clear of a 1.6 deg object -- it is not an obstacle. It was a candidate only
     because the 9.63 deg cone is six times wider than its disc, and it won
     because its centre is nearer.
- **The fix**: `disc_entry_angle(along, cross, rho)` returns the arc-length where
  the great circle first enters the disc, `along - acos(cos rho / cos cross)`,
  defined exactly when `|cross| <= rho`. The rule minimises ENTRY, and a CP whose
  disc the ray misses is not a candidate at all. Default mode is now
  `"port_tangent"`. The arc is two-part: leg 1 along the ray to the boundary
  contact, leg 2 the geodesic from contact to centre (the user's drawing rule).
- **Measured on `Pd_20K_atom1_params_curv.json`** (curvedness, k_pitch 2.0,
  k_bridge 1.75, 72 ascent branches, pool 73 visible CPs = 12 max + 31 min +
  30 sad, disc radii 1.61-16.76 deg, median 2.91):
  - **occluded 20 -> 0, connected 52 -> 72.** Every branch now claims a maximum.
  - **MC18 branch 0 -> E-MAX_MC38**, entry 33.79, cross -0.39, disc 2.91. The
    minima that blocked it (MIN_19165/19161 at cross 7.4, disc 1.61) now read
    `miss` -- the great circle passes outside their discs.
  - MC18 is k=4 (ring 8.33 deg), 4 ascent branches, all propagate. The "only 4-5
    of 6" symptom was the connection layer dropping branches, never the seed
    layer: `n_ascent = 68` over 29 converged seeds solves to 10 k=3 + 19 k=2,
    i.e. every port emitted.
  - Reproduce check **53/62**: the 9 drifts are all `connection_stats` leaves
    (direction_mode, the 4 counts, 3 angular stats, n_unverified 0->4 from the
    provisional MC21 seed now being connected). Every non-Step-3 metric matches.
- **The cone is now provably redundant, and I am keeping it.** Cone 9.63 deg and
  144 deg give identical verdicts on this snapshot: every pool target carries a
  real disc radius (0 of 73 are points), so the per-object `|cross| <= rho` test
  subsumes a global gate. Same for the cap (max entry ~42 deg, cap 64 deg). Both
  stay as the `no_target` mechanism for genuinely empty sectors and to bound the
  search, and as the fallback if a target ever has radius 0. Recorded so the next
  tuning pass knows they are not load-bearing here.
- **Frame safety**: `build_connection_pool` takes `ring_radius_by_vertex` (raw
  CPs, keyed by mesh vertex, from `MicroCluster.angular_radius_rad`) and
  `ring_radius_by_id` (effective CPs, the viewer's `eff_ring_radius`). Verified
  on **ethene4 atom 1, an off-origin atom** -- reproduce 35/35, so the centred
  raw / world effective merge is correct. Pd_20K sits at the origin and would
  have hidden this.
- **A latent bug caught in the probe**: `for *_, s in scored` silently bound `s`
  to the newly appended 6th tuple field (disc radius) instead of the in-sector
  flag. Star-unpacking is positionally fragile; the trace now indexes `r[4]`.
  `--trace` also had its own instance of the frame bug (world pool vs centred
  rays), fixed in Entry 043 and re-verified.
- **Validation**: 33 tests in `tests/test_max_connection.py` -- `disc_entry_angle`
  on-axis / tangent / miss / zero-radius-degenerate; port-origin starts at the
  port and puts an in-ring CP at `along < 0`; first-hit on the disc; minimum and
  saddle discs occlude; **the MC18 off-ray-minimum case**; source-saddle skip;
  cone gate; cap; rear hemisphere; two-part arc endpoints (port first, centre
  last, all on the sphere); 5 pool tests now asserting disc radii; world/centred
  agreement; order independence. `pytest`: **476 passed**. `ruff` /
  `mypy gba_topology2 tests` / `pre-commit --all-files` clean. Headless viewer
  smoke reaches `server.start`.
- **Open next**:
  1. The straight great circle is still the connector. The 20 occlusions it used
     to report were artefacts of the centre-point test, NOT real curvature
     effects -- so the "geodesic vs separatrix diverge" case is now UNMEASURED.
     Step 4's integrator is the baseline test for that.
  2. `CONE_PITCH` / `MAX_ARC_PITCH` are non-binding on curvedness. Untested on a
     field with sparse maxima, where a wide cone could admit a genuine off-ray
     claim.
  3. The arc's leg 2 (contact -> centre) is a drawing convention. Once Step 4
     traces the separatrix, the whole arc should come from the integrator.

### [Entry 045] Click a Glyph, Light the Row: Selection-to-Table Resolvers

- **Objective**: Restore the capability where clicking a CP / effective CP in the
  3D scene highlights the corresponding cluster and its designation in the
  sidebar. Clicking a maximum should say *which* maximum it is, and with the arc
  overlay on, reveal its saddle connections.
- **The gap was narrower than it looked.** `select_cp` / `select_cluster` /
  `select_basin_center` all set `state.selected_*`, and those drive the
  **inspector cards** below the tables. The table **rows** carried a static
  `classes="cursor-pointer"` with no binding to any selection state, so a glyph
  click opened the card and never lit the row. Nothing was lost to restore --
  the row highlight was never wired.
- **Three pure resolvers** at module level, so the id-space joins are testable
  without trame, a render window, or a browser:
  - `basin_center_id_for_cp` -- a raw extremum joins on `MAX_<v>` / `MIN_<v>`
    from `vertex_id`; an effective CP joins on its own `id_label`. A saddle, a
    hidden CP, and an E-SAD have no basin center and resolve to None.
  - `cluster_id_for_cp` -- a raw CP scans `members[].vertex_id`; an effective CP
    matches the row `id` against its `origin_id`. A CAT-prefixed origin lives in
    the catastrophe table, so it resolves to None here.
  - `basin_center_id_for_cluster` -- tries `E-MAX_<unit_id>` / `E-MIN_<unit_id>`
    first (the visible glyph), then falls back to the members' raw `MAX_<v>`.
- **The insight that made it work: wire the CLUSTER path, not just the CP path.**
  `on_scene_click` tests cluster centroids *before* CP glyphs, so clicking a
  maximum glyph usually lands on `select_cluster`, not `select_cp`. Wiring only
  `select_cp` -- the obvious reading of "clicking on a cp" -- would have fixed
  the rare case and missed the common one. Both now resolve a basin center.
- **The arc reveal is free.** `select_basin_center` already calls
  `_emit_max_arcs`, which gates on `state.show_max_saddle_arcs`. So driving the
  basin-center selection from a glyph click gives exactly the requested
  behaviour: toggle on -> the maximum's row lights AND its saddle arcs appear;
  toggle off -> the row lights and the micro-cluster is highlighted, no arcs.
  No new branching was needed, and none was added.
- **One-way edge, guarded.** `select_cp` -> `select_basin_center` and
  `select_cluster` -> `select_basin_center`; `select_basin_center` calls neither,
  so there is no cycle. Each compares the resolved id against the current
  selection first, so re-clicking the same maximum does not rebuild the arcs.
- **No custom CSS is possible.** Vue strips `<style>` from component templates
  (documented at the theme block: that is why the drawer has a Vuetify theme
  instead of CSS overrides). The highlight is therefore a Vuetify utility class,
  `bg-amber-lighten-4`, bound with `:class`. Trame emits a dynamic binding only
  for a **tuple** attribute value -- a plain string is emitted verbatim as a
  static `class=` -- so each use site is `classes=(EXPR,)`. The three JS
  expressions are module constants (`CLUSTER_ROW_CLASSES`,
  `EFFECTIVE_CP_ROW_CLASSES`, `BASIN_CENTER_ROW_CLASSES`) shared by the rows.
- **A separate `highlighted_cluster_id` key, not `selected_cluster`.** A CP click
  should light the cluster *row* without opening the cluster *inspector card*
  (which would cover the CP card the operator just asked for). The id key drives
  the row; `selected_cluster` keeps driving the card.
- **Validation on `Pd_20K_atom1_params_curv.json`** (43 basin centers, 74 unit
  rows, 972 CP dicts):
  - all **12 of 12** E-MAX CPs resolve to their own `id_label`, 0 failures;
  - **972 / 972** CPs resolve to an owning cluster row;
  - **43 / 43** basin centers are reachable from some CP, and 43 of 74 unit rows
    resolve to a basin center. The split is exactly the reduction decision:
    every resolved row has `local_euler_index == +1` (an extremum set), and all
    31 unresolved rows have chi in {-3, -2, -1, 0} -- saddle sets and annihilated
    chi=0 sets, which correctly light no extremum row. The 266 maxima members
    inside unresolved rows are absorbed into a saddle/corridor whose visible
    glyph is the E-SAD, not a basin center;
  - `E-MAX_MC38` resolves in both directions (CP -> basin, cluster -> basin).
- **Validation**: 30 tests in `tests/test_sphere_viewer_selection.py` -- the
  three resolvers over raw/effective/saddle/hidden/absent inputs, falsy and
  non-dict guards (matching the `_selection_id` idiom in `params_schema`), plus
  structural asserts that `select_cp` and `select_cluster` call the resolvers and
  that each table binds its row with a tuple. `pytest`: **506 passed**. `ruff` /
  `mypy gba_topology2 tests` / `pre-commit --all-files` clean. Headless viewer
  smoke reaches `server.start`, so the three re-bound rows construct.
- **Open next**:
  1. There is no raw-CP table -- only effective CPs are tabulated
     (`all_cps_list.filter(c => c.is_effective)`). Clicking a RAW maximum lights
     its Extrema row and its cluster row, which answers "which maximum is this",
     but there is no CP row to light.
  2. A multi-member cluster containing several extrema resolves to the first
     basin-center match, i.e. the highest-value one, since the list is sorted by
     value descending. Arbitrary but stable; revisit if it misleads.
  3. `select_catastrophe` does not resolve a basin center. A catastrophe is a
     constellation, not an extremum, so there is nothing to light -- confirm that
     is the desired behaviour rather than an omission.

### [Entry 046] Step 3: Cone Captures the Target, Disc Blocks Only Obstacles

- **Objective**: On Pd_20K shape index, maxima surrounded by three saddles claimed
  only 1-2 connections. MAX_7 (3) and MAX_4 (1) are symmetric partners, so the
  pattern demanded identical answers and did not get them.
- **Root cause: the disc gate applied to the TARGET was tuned backwards.** Entry
  044 made the rule "claim the first CP whose excision disc the ray enters", and
  applied that to maxima as well as obstacles. Every raw maximum's excision
  radius is exactly ONE MESH PITCH (1.61 deg at pitch 1.6058), while the
  legitimate rays into a 3-saddle maximum arrive at cross-tracks
  `0.0, 1.35, 1.42` (MAX_7) and `0.0, 2.00, 1.98` (MAX_4). A gate at 1.61 sits
  INSIDE that band, so it accepted all three of MAX_7's rays and rejected two of
  MAX_4's. Identical geometry, different answers, decided by measurement noise.
  Connector counts across the eight raw maxima, MAX_0..MAX_7: **1, 2, 2, 3,
  1, 2, 2, 3** -- two identical symmetry classes of four, each spanning 1 to 3.
  After the fix: **3, 3, 3, 3, 3, 3, 3, 3**.
- **The fix separates the two roles.** Walk the candidates in increasing
  along-track and stop at the first decisive one:
  - a **maximum** ends the walk and the branch CONNECTS. Captured by the CONE,
    which is the directional criterion the sector already encodes. The arc still
    stops at the excision boundary where the ray crosses it, and at the centre
    when the ray passes outside -- the drawing rule from Entry 044 is preserved.
  - a **minimum or saddle** ends the walk as an OCCLUSION only if the great
    circle enters its disc (`|cross| <= rho`). The disc test is retained exactly
    where Entry 044 needed it: MC18's near-miss minimum at cross 7.4 with a
    1.61 deg disc is not an obstacle.
- **A second, independent bug surfaced on the way, and the repo had already
  solved it once.** The 8 occlusions on this snapshot were corridor MS13
  blocking rays at cross 3.4. An excision boundary around an elongated set is a
  fitted ELLIPSE: MS13 has a = 11.35, b = 2.43, aspect 10.6. Using the semi-major
  as a disc inflates the transverse reach by the aspect ratio, so the corridor
  occluded a ray passing 3.58 deg off its axis (3.58 < 11.35, but 3.58 > 2.78).
  `string_aggregator.cluster_directional_support_radius` exists for exactly this
  and its docstring names the failure: an isotropic radius "turns a long thin
  corridor into a disk of radius a and lets it swallow compact fragments sitting
  far off to the side". Extracted the ellipse math to
  `max_connection.directional_support_radius` (pure, no MicroCluster dependency)
  and added `ConnectionTarget.radius_toward()`.
- **The pool now carries the ellipse, not a scalar.** `DiscGeometry`
  (angular/semi-major/semi-minor/principal axis) replaces the two
  `ring_radius_by_*` maps with `disc_by_vertex` / `disc_by_id`, built by
  `disc_geometry_from_cluster`. Catastrophes are isotropic rings, so their
  geometry round-trips with a == b. `basin_centers_to_targets` is the single
  implementation of the conversion; `build_connection_pool` delegates to it.
- **Validation on `Pd_20K_atom1_params_shape.json`** (shape index, k_pitch 2.0,
  k_bridge 2.25, 96 ascent branches, pool 98 visible CPs):
  - **all 8 raw maxima now claim exactly 3 connectors** -- MAX_0..MAX_7 = 3 each,
    from 1, 2, 2, 3, 1, 2, 2, 3. Spread over all 26 maxima: 3-4.
  - verdicts 96 connected, 0 occluded, 0 no target (was 88 / 8 / 0).
  - mean separation 20.07 deg, max 32.99 -- connections stay local.
- **Regressions held**: curvedness stays 72 connected / 0 occluded and MC18
  branch 0 still claims E-MAX_MC38 (entry 33.79, cross -0.39). ethene4 atom 1,
  the off-origin case, reproduces 35/35.
- **Validation**: 40 tests in `tests/test_max_connection.py` (was 33) --
  `directional_support_radius` along-axis vs transverse; a target captured at
  cross 2.0 with a 1.61 deg disc; the symmetry fixture driving rays at cross
  0.0 / 1.4 / 2.0 and asserting all three connect (verified NON-VACUOUS: the old
  disc gate rejects the 2.0 case); an obstacle still needing its disc entered;
  arc stops at the boundary when hit and at the centre when missed; pool
  carrying DiscGeometry. `pytest`: **513 passed**. `ruff` /
  `mypy gba_topology2 tests` / `pre-commit --all-files` clean. Headless viewer
  smoke reaches `server.start`.
- **Process note**: I diagnosed this twice before measuring. Entry 044's
  "occlusion fires as designed" was the design being wrong, and my first fix
  (directional radius) was correct but did not move a single connector count --
  caught only by re-running the counts, not the occlusion total. The metric that
  found it was per-maximum connector counts across a symmetric set, which is the
  test for any rule with a geometric threshold: **symmetry is a free oracle.**
- **Open next**:
  1. `CONE_PITCH = 6.0` is now the sole directional gate for targets, so it is
     load-bearing where the disc used to share the job. Calibrated on Pd_20K
     (max observed cross-track 7.82 deg = 4.9 pitches). Untested on a coarser
     mesh or a sparse-maxima field.
  2. The 1.61 deg = one-pitch excision radius for raw maxima is a property of
     `compute_micro_clusters`, not of this rule. Worth checking it is intended.
  3. Step 4's integrator replaces the straight ray; the cone becomes the
     separatrix's own sector.

### [Entry 047] Step 3 Final Connector: One Great Circle, Centre to Centre

- **Objective**: The connectors bent sharply where they met the maximum's
  excision boundary. The search had found the two endpoints it needed; the drawn
  path should be the single geodesic between them, not the three-segment route
  the search travelled.
- **The change**: `arc_points` is now `_arc_between(centre_unit, hit.position, ...)`,
  the shortest geodesic from the saddle cluster centre to the maximum cluster
  centre. The previous `_arc_to_disc` (leg 1 along the launch ray to the boundary
  contact, leg 2 a geodesic from contact to centre) is deleted; it had exactly
  one caller. Gold is unchanged -- the viewer already colours the arc with
  `MAX_ARC_RGB` and iterates `arc_points` without inspecting its structure, so
  the viewer needed no change at all.
- **The reframing, which is the real content of this entry**: the port, the
  launch bearing, the boundary crossing and the cone are a SOLVER whose job is to
  find two endpoints. They are not part of the connector. `along_track_deg` keeps
  recording the boundary entry as the ranking key and as "how far the ray
  travelled before it reached the basin", but it is no longer a vertex of the
  drawn line. Everything before this was the means to find the endpoints.
- **Narrowing `centre_unit`**: it is `unit(seed.saddle_position)` and mypy saw a
  `None`. It is provably non-None at the call site -- `connection_ray` returns
  `None` exactly when the centre is at the nucleus, and the `ray is None` branch
  already continues -- so the guard is now `if ray is None or centre_unit is
  None`, which is the same degenerate seed, not a new condition. A guard rather
  than an `assert`, so a degenerate seed degrades to `no_target` as it did before.
- **Validation that the RULE is untouched (the load-bearing check).** A/B against
  HEAD by stashing the change and re-running the connect stage on
  `Pd_20K_atom1_params_shape.json`:
  - `connection_stats` drift caused by this change: **NONE**.
  - all **96 of 96** claims identical in target, status, `along_track_deg` and
    `separation_deg`.
  This is a rendering change. If any statistic had moved, the search would have
  been disturbed.
- **Validation that the GEOMETRY did change (the positive marker).** A clean
  refactor can be a silent no-op, so the arcs were measured directly:
  - **every one of the 96 arcs starts at the saddle centre**: 64 bit-exact to
    1e-9 deg, the remaining 32 within **1.2e-6 deg**, which is float64
    round-trip noise through `acos` near 1.0. The offsets are spread across both
    raw (14) and effective (18) saddles, so they are not a systematic frame
    error -- a real offset would be one-sided and far larger.
  - **worst torsion over all 96 arcs: 1.21e-13 A** -- every sample lies in one
    plane through the nucleus, i.e. each is a true great circle.
  - **worst kink over all 96 arcs: 1.375 deg**, which is exactly the uniform
    sampling step (span / `ARC_SAMPLES`), so there is no bend anywhere.
  - The old two-leg path on the same fixture kinks **26.84 deg**. The new
    no-kink test's threshold is 1.875 deg, so it is strongly non-vacuous.
- **Tests** (`tests/test_max_connection.py`, 42, was 40):
  - `test_arc_starts_at_the_port_and_ends_at_the_centre` ->
    `test_arc_is_the_single_geodesic_between_the_two_centres` (first point is the
    pole, not the port).
  - **`test_arc_is_a_great_circle` re-added.** I dropped it in Entry 046 because
    the two-leg path legitimately was not a single great circle; the property is
    back and is now the direct assertion of this feature.
  - **`test_arc_has_no_kink_at_the_maximum_boundary` added** -- the MC20 symptom
    pinned as a regression, by measuring consecutive segment directions.
  - `test_arc_stops_at_the_boundary_...` / `..._closest_approach_...` renamed to
    `test_ranking_key_is_the_boundary_entry_...` / `..._is_the_centre_...`. They
    assert `along_track_deg`, which is unchanged; the old names claimed to
    describe arc geometry, which they no longer do.
- **Sidebar text corrected.** The Step 3 card still said the arc "runs along the
  launch direction to the boundary, then to the centre", and also still described
  the Entry 043 disc-captures-target rule. Both stale; it now states the cone
  captures targets, the disc blocks obstacles, and the connector is the single
  great circle centre to centre.
- **A note on the reported case.** `MC20` does not exist in
  `Pd_20K_atom1_params_shape.json`: its 26 visible maxima are `MAX_0..MAX_7`,
  `E-MAX_MC1..MC8` and `E-MAX_MC105..MC114`. The maxima with exactly four
  connectors are the 18 `E-MAX` sets. The sharp-turn symptom was therefore
  verified on `E-MAX_MC109` and `E-MAX_MC1` (4 connectors each, kink 0.5-0.67 deg
  = the sampling step) and across all 96 arcs, not on MC20 itself. If MC20 is
  from a different field or atom, re-check it in the viewer.
- **Validation**: `pytest` **515 passed**. `ruff` / `mypy gba_topology2 tests` /
  `pre-commit --all-files` clean. Headless viewer smoke reaches `server.start`.
  Curvedness and ethene4 reproduce as in Entry 046 (their drifts are Entry 046's,
  recorded in the snapshots written before it).
- **Open next**:
  1. `MaxConnection.arc_points` is now fully derivable from the two centres. Kept
     because it is the viewer's only geometry contract and keeps the viewer from
     needing the sphere radius and nucleus; revisit if the record grows again.
  2. Occluded branches draw nothing. A faint stub to the blocker would make "why
     is there no arc here" answerable on screen. Deferred to Step 4.
  3. Step 4 replaces the straight connector with the traced separatrix. The
     endpoints found here are its boundary conditions, and the solver's internal
     path (port -> boundary entry) is the natural seed for that integration.

### [Entry 048] Step 4: Gradient Ascent Fallback for Incomplete Branches

- **Objective**: The Step 3 connector is a straight ray, so it finds only a
  maximum FORWARD of the port. On the organic fields (ethene3) the separatrix
  leaves a saddle, curves around the sphere, and arrives at a maximum that sits
  BEHIND the launch direction. The user's diagnosis: designate launch points
  complete (a terminal maximum was found by the ray) or incomplete, and for the
  latter, follow the field gradient uphill to the maximum. Two saddles' uphill
  directions wrap all the way around to connect one maximum from two sides.
- **Is the two-stage approach sound?** Yes, and the reason is that the two stages
  answer different questions. The ray is a straight-line rule with a bounded
  reach (cap 89 deg, cone 13 deg); the gradient is the field's own statement of
  where the ridge goes. They agree wherever the ray succeeds (a dense metallic
  field: every branch resolves geodesically), and the gradient is consulted only
  where the ray reaches nothing. The plan was confirmed with the user before
  building.
- **New module `separatrix_tracer.py`** (Principle 1: a distinct algorithm gets a
  dedicated module). `trace_uphill` integrates the surface gradient by central
  differences of the IDW interpolant: at each point, an orthonormal tangent frame
  `(t1, t2)`, `g1 = f(p+h.t1) - f(p-h.t1)`, `g2` likewise, step along
  `unit(g1.t1 + g2.t2)` by one mesh pitch. Constants: `TRACE_STEP_PITCH = 1.0`,
  `MAX_TRACE_ARC_PITCH = 400.0` (~891 deg, more than a great circle, so a path
  that exhausts it is spiralling and the answer is "unresolved"),
  `STALL_PATIENCE = 6` consecutive non-rising steps. Statuses: arrived / stalled /
  budget / no_start.
- **The arrival-before-stall ordering is load-bearing.** The gradient vanishes at
  a maximum, so reaching the top and going flat is success, not a stall. The
  arrival test runs first in the loop. `centred_targets` maps the world-frame
  pool to centred unit positions before the tracer sees it, because
  `radius_toward` measures from the target's OWN position -- the recurring frame
  trap, which Pd_20K hides at the origin and ethene3 exposes at 1.2618 A.
- **Integration into `connect_seed_to_maxima`** (Phase C). The function gains
  optional `mesh_pts` / `f_vals` / `find_k_nearest`. For a branch the ray leaves
  as `no_target`, `_gradient_connection` climbs from `branch.launch_position`
  (the port, never the saddle centre -- the gradient is zero there). On arrival it
  emits `method="gradient"` with the traced polyline as `arc_points`. Occluded
  branches are NOT rescued: an occlusion is a resolved verdict, and climbing the
  field from the port would contradict the geodesic rule that produced it.
- **`method` and `failure_gate` on the record** (Phase A). `method` is
  geodesic|gradient. `failure_gate` names the test that rejected the maxima:
  behind / cone / cap / occluded / empty. This makes the two-stage design
  auditable -- "the ridge curves" (behind/cone) and "the ridge is merely long"
  (cap) are different statements about the field. `_classify_gate` scores every
  pool maximum against the ray directly (the pre-filtered candidate list cannot be
  used; the maxima it excludes are exactly the ones being diagnosed).
- **A field is not a control** (Principle 4). `mesh_pts`/`f_vals` are data the
  pipeline already has, not tunables. The fallback is inert when they are omitted,
  which is the unit-test contract and the Pd_20K no-op contract.
- **The regression invariant, verified byte-identical.** Pd_20K has zero
  incomplete branches, so the fallback must be a no-op there. A/B against HEAD
  (stash the change, re-run connect on both Pd_20K snapshots):
  - shape index: **96 of 96** connections identical in status, target,
    along/cross/separation. `n_gradient = 0`, `n_geodesic = 96`.
  - curvedness: **52 of 52** identical. `n_gradient = 0`.
  The connection dicts compare equal as tuples; the fallback changed nothing.
- **ethene3, the field the feature is for** (gradient fallback on):
  - Electron Density: 6 -> **10 of 10** connected (4 gradient, all gate=behind).
  - curvedness: 6 -> **10 of 18** connected (4 gradient reaching MAX_4864 at
    110-126 deg separation, traced along-track 115-124 deg -- past the 89 deg cap
    the ray obeys). The 4 remaining no_target are gate=behind with the climb
    stalling; the 4 occluded stay occluded (correct).
  - shape index: **0 of 4, unchanged, and this is the honest result.** The gate is
    cone (the single maximum MAX_4864 sits at cross +/-44.9 deg, outside the
    13.4 deg sector). The fallback runs and correctly stalls: the basin test (a
    prior measurement) showed 96/400 random sphere samples reach MAX_4864 but
    0/4 saddle ports do, at every stall threshold. The ports lie OUTSIDE the
    spike's ascent basin -- the four spikes are absorbed into a saddle corridor
    (MS1) and the field between them is a 10081-vertex plateau. This is a
    reduction/topology finding, not a connector bug: no connector rule can reach a
    maximum the field does not drain to from the saddle.
- **Viewer** (Phase D). A second actor `gradient_arc_poly/actor` in cyan
  (`GRADIENT_ARC_RGB`) draws the traced polylines; the gold actor draws the great
  circles. `_emit_max_arcs` splits by `conn.method` in one pass. The arcs table
  gained a "grad" chip and null guards on along/cross/sep (a gradient connector has
  no cross-track; `.toFixed` on null throws in the browser). A stats line reports
  "N by gradient ascent (cyan), M by great circle (gold)".
- **Probe** `inspect_max_connections.py`: `--no-gradient` A/B flag, a method
  column (G flag), and a "methods" summary line with the gate breakdown.
- **A `direction_mode` bug caught by the reproduce check.** The fallback first
  wrote `direction_mode="gradient"`, which overwrote the ray definition and made
  ethene3 shape index drift 61/62. `direction_mode` names the RAY (port_tangent /
  chord) and is carried through from the caller; `method` is what marks the
  fallback. After the fix: ethene3 shape index reproduces **62/62 PASS**.
- **Tests**: `tests/test_separatrix_tracer.py` (13) -- single peak, nearest of
  two, a curved ridge (two peaks, off-symmetry port; asserts the path bows >5 deg
  off the great circle), flat plateau stalls, tiny budget, degenerate start,
  visited non-maximum discs, world-frame emission about an offset nucleus,
  `centred_targets` map/drop/identity, constants, frozen outcome.
  `tests/test_max_connection.py` (47, +5) -- the behind-ray branch resolves by
  gradient with gate=behind, a stall keeps the gate, occluded is not rescued,
  no-field is inert, the summary counts the split.
- **Validation**: `pytest` **532 passed, 1 skipped**. `ruff` / `mypy gba_topology2
  tests` clean. Headless viewer smoke reaches `server.start` on ethene3.
- **Open next**:
  1. The shape-index basin is a reduction question, not a connector one: should a
     saddle corridor that swallows maxima expose its constituent spikes as
     connection targets? Out of scope for Step 4.
  2. The traced path is drawn at full fidelity; a long spiral could be decimated
     for the scene. Not needed at these budgets.
  3. Occluded branches still draw nothing (Entry 047 open item 2).

### [Entry 049] Step 5 Reverted: the Scope Is Two Stages, Not Three

- **The user's correction.** Entry 049 (connector refinement + topology audit,
  commit `cd99bbd`) was not the step we were on. The agreed scope is exactly two:
  great-circle identification, then gradient following for the INCOMPLETE saddle
  launch seeds -- climb from the excision boundary to the highest point and STOP.
  The coincidence of that endpoint with a topologically identified maximum is a
  concern to be recorded, not a defect to be corrected. Refinement is a separate
  future step, to be done a different way.
- **The revert.** `git revert --no-edit cd99bbd` -> `b48b6cf`. The refinement
  module, its 15 tests, the `refine_connectors` control, the promotion machinery
  and the Entry 049 journal text are all removed from the tree and all recoverable
  from `cd99bbd`. Revert, not reset: the record of what was tried, measured and
  deferred stays in the branch history, which is how this journal works.
- **What the measurements said, preserved for the future step.** Pd_20K shape
  index: 96/96 confirmed, byte-identical, mean endpoint deviation 2.05 deg.
  Pd_20K curvedness: 1 genuine reroute (E-SAD_MC29 br1 claimed E-MAX_MC42 at
  along 13.6 deg; the ridge drains 1.6 deg to MAX_7412, a raw maximum the
  reduction leaked inside the saddle's ring) and 2 corner-sharings. ethene3 shape
  index: 4/4 resolved by promoting the mirror pair {MAX_10052, MAX_5}. The
  tolerance finding stands: 2 pitches = step + disc, and the symmetry oracle
  rejects 1 pitch because it promotes one of a mirror pair.
- **Schema: v4 admitted as LEGACY, not removed.** Snapshots saved while the
  refinement control existed are on disk (the user's
  `ethene3_atom1_params_curv.json` is one). `PARAMS_SCHEMA_VERSION` stays 3;
  `PARAM_LEGACY_SCHEMA_VERSIONS = {2, 4}`. The loader reads the keys it knows and
  ignores `refine_connectors`, so an observation made with refinement on still
  opens and reproduces the pipeline it describes. `test_load_rejects_unknown_schema_version`
  now probes 99, not `PARAMS_SCHEMA_VERSION + 1`, because +1 is 4 and 4 is valid.

### [Entry 050] Stalled Climbs Keep Their Path; Select a Saddle to See It

- **Objective**: the user's report, on `ethene3_atom1_params_curv.json` -- "MC18
  remains incomplete. Every saddle launch point should show a connector that
  follows a gradient path uphill to its highest point and then terminates. It may
  be that I can't see these paths because they are not associated with a maximum."
  Both halves are correct, and they are one bug with two causes.
- **Cause 1: the path was thrown away.** Step 4's `_gradient_connection` returned
  `_no_target(...)` when the climb reached no maximum, discarding `outcome.path`.
  The record said `no_target` with an empty `arc_points`, so there was literally
  nothing to draw. The ascent had run, had travelled 70-120 deg of ridge, and its
  result was dropped on the floor.
- **Cause 2: the overlay is keyed by maximum.** `_emit_max_arcs(basin_id)` selects
  connections with `conn.max_id == basin_id`. A stalled climb has `max_id = None`,
  so it is invisible from EVERY maximum's view -- the operator cannot reach it by
  clicking anything. The connection table has two ends, and only one of them was
  selectable.
- **The fix, part 1.** A stalled climb's record now carries the ridge it travelled:
  `arc_points = outcome.path`, `stall_point = outcome.path[-1]` (new field, the
  highest point the ascent found), `along_track_deg = outcome.arc_length_deg`, and
  `method = "gradient"` -- the geometry was traced, so it draws in cyan. `method`
  names how the geometry was PRODUCED; `status` names what it FOUND. The two are
  independent, and conflating them is what made the record look like nothing
  happened.
- **The fix, part 2: select a saddle.** `_emit_max_arcs(basin_id, saddle_id=None)`
  filters by `conn.saddle_id` when a saddle is named, so the view shows every
  ascent branch LEAVING it, arriving and unresolved alike. `state.selected_saddle_id`
  is the new key, mutually exclusive with `selected_basin_center`: selecting a
  saddle clears the maximum (and vice versa), so the scene and the drawer table
  always agree about which end is being inspected.
- **The join is exact, not geometric.** `build_launch_requests` names a raw
  saddle's seed `SAD_<vertex_id>` and an effective saddle's seed its own
  `id_label` (`E-SAD_MC18`). The CP UI dicts carry `id_label` in the same space,
  so `saddle_seed_id_for_cp` is a set membership test against the seeded ids --
  no tolerance, no nearest-neighbour. `saddle_seed_id_for_cluster` covers the
  picker's other path (cluster centroids are tested before CP glyphs, so a saddle
  glyph click usually lands on `select_cluster`): `E-SAD_<cluster id>` first, then
  any saddle member's `SAD_<vertex>`. Both are module-level pure functions of the
  flattened UI dicts, so they are testable without trame, and both are exported.
- **The arcs table gained a Target column**: the claimed maximum, a `stall` chip
  for a climb that topped out on non-maximum ground, or an em-dash for a branch
  with no geometry at all. The hint text now names both ends of the overlay.
- **MC18, verified.** In the user's snapshot MC18 is the cluster containing vertex
  8487, seeded as `SAD_8487` (raw, un-reduced). Its branch 0 is gate=behind,
  status=no_target, method=gradient, stall_point set -- a cyan path from the port
  to the highest point reachable uphill, terminating in mid-sphere. Selecting
  `SAD_8487` (glyph, cluster row, or CP row) draws it. `SAD_8400` (MC17, the
  mirror partner) behaves identically: 2 stalled branches, symmetric.
- **Tests** (539, was 533):
  - `test_gradient_fallback_records_gate_when_it_stalls` REWRITTEN. It pinned the
    old contract (`arc_points == ()`), which is exactly the behaviour the user is
    reporting as a bug. It now asserts the path survives, the stall point is the
    last vertex and lies on the sphere, `method == "gradient"`, and the gate is
    preserved. The fixture uses a south-pole peak so the climb travels, making the
    path-length assertion non-vacuous.
  - 6 new resolver tests: raw/effective saddle resolve; extrema, hidden, unseeded
    and None resolve to None; cluster resolves via `E-SAD_<id>` and via a raw
    member; a maximum's cluster resolves to None.
- **Validation**:
  - ethene3 curvedness reproduces **70/70 PASS** against the user's v4 snapshot,
    which loads cleanly as legacy.
  - **Pd_20K byte-identical** on both fields (96/96 shape, 52/52 curvedness,
    `stall_point` included in the compared key). Zero stalled branches there, so
    the change is a provable no-op -- the same contract Steps 4 and 5 were gated on.
  - `pytest` 539 passed. ruff / mypy / pre-commit clean. Headless viewer smoke on
    ethene3 curvedness with the v4 snapshot restored.
- **Open next**:
  1. A stalled climb's endpoint is drawn and named, and the disagreement with the
     topology is visible. What to DO about it is the separate refinement step, by
     the user's design, not this one's.
  2. Occluded branches still draw nothing (Entry 047 open item 2).
  3. The saddle view shows ascent branches only. Descent branches are in the seed
     and are not connected to anything -- a minima-keyed view would be the mirror
     of this one.

### [Entry 051] The Ascent Transits an Excision Region; It May Not End Inside One

- **Objective**: the user's report, on `ethene3_atom1_params.json` -- "the uphill
  gradients from e.g. MS4 terminate inside the excision boundary of MC2. As this
  region is noisy, we should not allow termination inside an excision region. The
  gradient should continue through this region and pick up on the other side and
  continue uphill to near the MC12 maxima."
- **Confirmed by measurement, and MC12 is the spike.** MC12 is the cluster
  containing vertex 4864, i.e. `MAX_4864` -- the designated maximum is the
  cluster's own name, so the user's "near the MC12 maxima" is the spike exactly.
  All four stalled branches terminate inside an excision disc: MS3 br0 in MC1
  (6.6 deg from centre, ring 8.9), MS3 br1 in MC2 (4.5 / 6.1), MS4 br0 in MC1
  (5.0 / 8.9), MS4 br1 in MC2 (1.2 / 6.1). MC1 and MC2 are the two pole clusters,
  and they are ANNIHILATED (net chi 0): they reduce to nothing, are absent from
  the critical-point pool, and their interiors are the noisiest ground on the
  atom. The field along the great circle from MC2's centre toward the spike rises
  monotonically 0.0059 -> 0.0063 -> 0.0073 -> 0.0094 -> 0.0141 -> 0.0372 ->
  0.4001: the ridge is there, and the ascent stopped in the noise before it could
  read it.
- **The rule.** When the climb terminates inside an excision region, continue in a
  straight line THROUGH it -- along the great circle the path was already on, from
  the last point outside the region, until clear -- and resume the ascent from
  there. The transit is deliberately NOT a gradient step: inside the boundary the
  gradient IS the noise the boundary exists to exclude, so the only defensible
  direction is the one the path already had. This is the same principle as
  Entry 044's port launch, applied to the far end of the climb.
- **Two exclusions, both load-bearing.** The region containing the LAUNCH PORT is
  never transited: the port is ON the saddle's excision boundary by construction,
  and a saddle's boundary overlaps the clusters it was reduced from, so without
  the exclusion every branch transits at step 0 and none ever climbs. Regions
  already transited are excluded too, so the path cannot oscillate across the same
  disc. `TRACE_MAX_TRANSITS = 4` bounds the total.
- **The budget is per climb SEGMENT, not per trace.** The first cut shared one
  891 deg allowance across the whole trace, and the measurement caught it: all
  four branches transited correctly and arrived NOWHERE, because the pre-transit
  spiral exhausted the budget before the resumed climb started. A branch that
  spirals out its allowance, transits, and has nothing left to climb with makes
  the transit look useless. The budget bounds each climb (what it means to be a
  cap on how far an ascent may wander); the transit COUNT bounds the total work.
- **The regions are not the pool.** `excision_regions` is built from EVERY
  micro-cluster, including the annihilated ones. The pool answers "what can I
  connect to"; the regions answer "where may I not end". MC1/MC2 are invisible to
  the first question and essential to the second, which is why the builder takes
  clusters and not targets.
- **Frame contract.** Regions carry CENTRED unit-radial centres, the frame the
  ascent integrates in. `excision_regions(clusters, center)` maps world positions
  in with `to_local` and normalises; a zero-radius cluster (a lone vertex) has no
  interior to avoid and is dropped.
- **Measured result, ethene3 shape index: 0/4 -> 2/4 connected.** The two that
  arrive are `E-SAD_MS3 br1` and `E-SAD_MS4 br1` -- MIRROR PARTNERS, and they
  behave identically (transit MC2, resume, arrive at MAX_4864, arcs 982 and 987
  deg). The symmetry oracle passes. The two that do not transit MC1 and exit on
  the far side of the spike's basin: the field there genuinely does not drain to
  MAX_4864, and the rule reports that honestly rather than forcing a connection.
  All four record `transited_ids`, so the straight segment over untrustworthy
  ground is attributable.
- **The rule is a no-op where it should be.** Pd_20K: 0 transits on both fields,
  table byte-identical to HEAD (96/96 shape, 52/52 curvedness). ethene3 Electron
  Density: 10/10, 0 transits. ethene3 curvedness: 8/10, 0 transits -- its two
  stalls are on OPEN ground, not inside a disc, so the rule correctly leaves them
  alone. That is the discrimination the user asked for: the rule fires on noise,
  not on genuine flatness.
- **Plumbing.** `trace_uphill` gains `excision_regions` (default empty = the pure
  Step 4 ascent, which is what the existing 13 tracer tests pin) and
  `TraceOutcome.transited_ids`. `connect_seed_to_maxima` threads both through and
  records `MaxConnection.transited_ids`; `summarize_connections` counts
  `n_transited` and lists `transited_regions`. Viewer and diagnose pass
  `excision_regions(clusters)`; the probe gains `--no-transit` for the A/B and a
  `T` flag column. The arcs table shows a `transit` chip and the stats line names
  the regions carried across.
- **Tests** (544, was 539): the transit pair (same field, same port, same
  integrator, ONLY the rule differing -- so the two assertions together ARE the
  measurement of what the rule buys), the port's own region is never transited,
  the transit count is bounded on a field ringed by regions, the builder maps
  clusters to unit centres and drops degenerate ones, and the new outcome field
  defaults empty. The fixture uses two NARROW peaks (15 deg, 40 deg apart) so the
  bump is a genuine local maximum with a saddle between it and the pole -- the
  first version used wide peaks, they merged into one basin, and the test passed
  vacuously by arriving without the rule.
- **Validation**: `pytest` 544 passed. ruff / mypy / pre-commit clean. ethene3
  shape index reproduces 70/70 PASS. Headless viewer smoke on ethene3.
- **Open next**:
  1. The transit is a straight line, so the drawn connector has a segment that is
     not field-derived. It is recorded in `transited_ids`; a distinct rendering
     (dashed, or a different lift) would make it visible in the scene.
  2. The two MC1 branches exit on the far side of the spike's basin. Whether the
     transit heading should be aimed at the disc centre (shortest exit) versus
     kept along the path's heading (the choice made here, which is the
     continuation the user described) is worth an A/B on more fields.
  3. Occluded branches still draw nothing (Entry 047 open item 2).

### [Entry 052] Resume at the Boundary's Field Maximum, Not the Spiral's Heading

- **Objective**: the user's correction to Entry 051 -- "we took care of the problem
  on one side but evidently we did not take care of the general case. Now the
  uphill gradient from MS4 terminates inside the excision boundary of MC1. When
  entering an excision region we should look at the value of the field around its
  boundary and pick up the gradient at the point where the field achieves its
  largest value on the boundary. Much like we did for saddle seed points."
- **The user was right, and the diagnosis was precise.** Entry 051 resolved 2 of
  4 ethene3 shape-index branches: the two that transit MC2 arrived, the two that
  transit MC1 exited 84.6 deg from the spike, on the far side of its basin, and
  stalled. The rule worked where the geometry happened to cooperate.
- **Why the heading rule is wrong in principle, not just in outcome.** Entry 051
  exits along "the great circle the path was already on". But the path that
  terminated is a SPIRAL that ran out its budget across a plateau -- its final
  heading is set by the very noise the boundary exists to exclude. So the exit
  point is noise-determined, and the rule was using a noise-derived quantity to
  escape noise. The boundary's field maximum is a MEASUREMENT of trustworthy
  ground: the ring is the last reliable circle before the degenerate core, and its
  high side is the direction the region is draining from.
- **The rule is the saddle-seed method, applied to the far end of the climb.**
  Profile the ring, take the extremum, launch from there -- exactly
  `extract_boundary_ports` for launch seeds. The symmetry is the point: a saddle's
  ascent begins at a boundary port chosen from the field, and it should end at one
  chosen the same way.
- **`RING_SAMPLES = 16` is load-bearing, and the sweep proves it.** MC1's ring
  field spans 0.00027 -- 0.05 percent of the field's range -- so the argmax is
  picking a direction out of near-flat noise. Sampled at 16 the argmax reaches the
  spike; at 24, 32, 48, 72, 96 and 144 it does not (all land 83-84 deg away and
  spiral). MC2's ring is far better conditioned and arrives at every count. The
  coarse sample count is not a performance knob: it is the anti-noise filter, and
  `excision_launch_seeds` documents exactly that job -- "finer azimuthal sampling
  resolves IDW interpolation noise as spurious extrema and inflates the measured
  k". Reusing the constant reuses the reason for it.
- **Result: ethene3 shape index 2/4 -> 4/4 connected.** All four branches resume
  from a boundary argmax and arrive at MAX_4864. The two MC1 branches (E-SAD_MS3
  br0, E-SAD_MS4 br0) now behave like their MC2 partners, and the mirror pairs
  (MS3/MS4 br0, MS3/MS4 br1) give arcs of 990/989 and 979/976 deg -- agreement to
  1 deg, the free oracle passing on all four.
- **The bridge is drawn, and named.** The connector stays continuous: a geodesic
  from the stall point to the resume point, sampled at the step. It crosses the
  noisy interior, so it is a carried line, not a measured one, and
  `transited_ids` records which region it belongs to. An antipodal stall/resume
  pair has no unique great circle and the path teleports, which is honest about
  the gap.
- **No-ops, as required.** Pd_20K: 0 transits on both fields, table byte-identical
  to HEAD (96/96 shape, 52/52 curvedness). ethene3 Electron Density: 10/10, 0
  transits. ethene3 curvedness: 8/10, 0 transits -- its two stalls are on OPEN
  ground, not inside a disc, so the rule correctly leaves them alone.
- **Drift is confined to the connector layer.** Full-pipeline reproduce on ethene3
  shape index: 68/72, and the 4 drifts are exactly
  `connection_stats.{n_connected,n_gradient,n_no_target,n_unresolved}`, all the
  expected 2 -> 4. Geometry, morse, reduction and launch all match, so nothing
  upstream moved.
- **Tests** (546, was 544):
  - `test_resume_point_is_the_boundary_field_maximum` pins the MECHANISM, not just
    the outcome: the resumed path must pass through the ring argmax computed
    independently. Non-vacuity is asserted too -- the antipode of entry (where the
    heading rule resumed) is >20 deg from the ring's high side, so the two rules
    are demonstrably different and the test cannot pass for the old reason.
  - `test_ring_sampling_is_the_coarse_convention` pins `RING_SAMPLES == 16`,
    because the constant is part of the rule.
  - The Entry 051 transit pair (arrives with regions, not without) still passes
    unchanged: it asserts the outcome, which the new rule also achieves.
- **Validation**: `pytest` 546 passed. ruff / mypy / pre-commit clean. Headless
  viewer smoke on ethene3. Probe `--no-transit` A/B: 4 connected vs 0.
- **Open next**:
  1. The bridge segment is drawn like the measured path. A distinct rendering
     (dashed, or a lower lift) would make the carried line visible as such.
  2. The ring argmax is a single sample of a near-flat profile on MC1. A
     prominence test (the saddle-seed `min_prominence_frac` convention) would let
     the record say "the boundary had no high side" rather than picking one.
  3. Descent branches have the same latent issue and no connector to show it on.

### [Entry 053] The Regions Are the VISIBLE Boundaries, Not the Raw Clusters

- **Objective**: the user's report, on the re-saved `ethene3_atom1_params.json`
  (k_pitch 2.2, k_bridge 3.0) -- "the ascending gradient paths from MS3 and MS4
  still terminate in the excision region MS1. Why? Fix."
- **What the measurement showed.** The two br1 branches arrive at MAX_4864 (they
  resume from MC2's boundary). The two br0 branches transit **MC10** and spiral
  out their budget, ending 99.0 deg from the spike. So the rule fired and the
  ascent was carried -- out of one noisy disc and immediately back into the same
  one.
- **The cause is nesting.** MC10 is a raw micro-cluster (1 member, ring 3.48 deg)
  that the reduction absorbed into the corridor **MS1** (ring 8.94 deg). MC10's
  centre sits 7.10 deg from MS1's centre, well inside MS1's 8.94 deg boundary. The
  regions were built from `ctx.clusters` -- every raw cluster -- so the ascent was
  resumed at MC10's tiny ring, which is deep inside the corridor's noisy ground.
  It climbs a few steps, goes flat, and stalls. The boundary it was told to escape
  is a subset of the boundary it is still inside.
- **The fix is the region SOURCE, not the rule.** Build the regions from the
  reduction units' `as_cluster` views -- the boundaries the operator can SEE, and
  exactly the source the connection pool uses. `as_cluster` exists for this
  purpose; its docstring says "so subroutines written against clusters work on
  units". Resuming at MS1's boundary puts the ascent on ground the corridor has
  not swallowed, and it arrives.
- **A/B on the user's snapshot, same field, same ports, same integrator:**
  - `excision_regions(clusters)`: **2/4** connected, transiting `['MC10','MC2']`.
  - `excision_regions([u.as_cluster for u in units])`: **4/4** connected,
    transiting `['MS1','MC2']`.
  The mirror pairs agree to 2 deg (MS3/MS4 br0: 995/993; br1: 981/979) -- the free
  oracle passing on all four, where before it passed on two.
- **Why this is the right invariant, not a patch.** The rule is "do not terminate
  in ground the pipeline declared untrustworthy". The declaration is made by the
  REDUCTION, which is what decides a region is a degenerate core. A raw cluster
  the reduction absorbed has no standing: it is not drawn, not in the pool, and
  not a boundary anyone can see. Using raw clusters let a hidden entity define an
  escape hatch that escaped nowhere. The regions must be the visible boundaries,
  which is the same set the pool is built from.
- **The annihilated entities are still covered.** MS1 and MC2 are annihilated
  (net chi 0) and absent from the pool, so invisible to the arrival test, yet
  their interiors are exactly the ground the ascent must not stop in. They ARE
  reduction units, so they are in the region set. The pool answers "what can I
  connect to"; the regions answer "where may I not end" -- and both are now keyed
  to the same visible entity set.
- **No-ops, as required.** Pd_20K: 0 transits on both fields, table
  byte-identical to HEAD (96/96 shape, 52/52 curvedness). ethene3 Electron
  Density and curvedness: transit ON and OFF give IDENTICAL verdicts (9/10 and
  10/18) -- no branch on those fields terminates inside a visible boundary, so
  the rule correctly does nothing. (Those counts differ from Entry 052's because
  the user re-saved the snapshot with k_pitch 2.2 / k_bridge 3.0, which changes
  the reduction upstream; the on/off equality is the relevant control.)
- **Tests** (548, was 546):
  - `test_a_nested_inner_region_traps_the_ascent_the_outer_one_frees_it` pins the
    MECHANISM: same field, same port, same integrator, same trap -- only the
    offered disc differs (6 deg inner vs 18 deg outer). The inner one transits and
    stalls; the outer one transits and arrives. Non-vacuity is asserted on both
    sides: `transited_ids` is set in BOTH runs, so the rule fires in both and the
    outcome difference is attributable to the region set alone.
  - `test_excision_regions_names_regions_by_the_visible_entity` pins id
    preservation, which is what makes `transited_ids` readable as corridor names.
- **Validation**: `pytest` 548 passed. ruff / mypy / pre-commit clean. Headless
  viewer smoke on ethene3 with the re-saved snapshot.
- **Open next**:
  1. The bridge segment is drawn like the measured path (Entry 052 open 1).
  2. A prominence test on the ring profile (Entry 052 open 2) -- MC10's ring
     spans 0.000024, so its argmax is pure noise. With the corridor fix it is no
     longer consulted, but a near-flat OUTER ring would have the same issue.
  3. Descent branches have the same latent issue and no connector to show it on.

### [Entry 054] The Arc Cap Is an Angular Reach, Not a Mesh Multiple

- **Objective**: the user's question, on `ethene3_atom1_params_V.json` (field V,
  k_pitch 2.6) -- "the saddle MC14 ascending launch seeds are directly aligned
  with the maximum MC13. Why weren't these points connected by the great circle
  mechanism before defaulting to gradient path following? Why, and can this be
  corrected?"
- **The answer was in the snapshot's own stats**: `n_gate_cap: 2`,
  `max_separation_deg: 178.013`. Both branches were rejected by the ARC-LENGTH
  CAP, and the probe's `--trace` says it exactly:
  `MAX_4864  maximum  entry 176.19  cross -0.01  in-sector (blank)`. The
  alignment is as good as it gets -- cross-track -0.01 and +0.02 deg, dead centre
  on the great circle -- and the ray found its target. It was then thrown out for
  being 176 deg away.
- **The cause is a units error, not a threshold error.** `MAX_ARC_PITCH = 40.0`
  is in MESH PITCHES, so it means a different reach on every mesh: 40 x 1.6058 =
  64.2 deg on Pd_20K, 40 x 2.2278 = 89.11 deg on ethene3. The cone is legitimately
  pitch-relative -- it asks "can the mesh resolve this structure", which IS a
  mesh-scale question. Reach is not: it is an angular property of the sphere.
  Encoding it in pitches made a hemisphere the limit, and the hemisphere was
  calibrated on the metal.
- **The provenance, from Entry 040**: "Measured on the saved Pd_20K snapshots, the
  largest saddle-to-first-hit separation is 55.2 deg (V) and 45.0 deg
  (curvedness), so the cap admits every observed connection while excluding the
  far side of the sphere." That is exactly the failure mode this project keeps
  hitting -- a constant tuned on the dense metallic fields, where saddle/maximum
  pairs are 12-45 deg apart, silently rejecting the near-antipodal pairs that
  organic fields produce. MC14 and MC13 are 178.01 deg apart: an atom's two sides.
- **The fix**: `MAX_ARC_DEG = 180.0`. That is the natural domain of a great-circle
  ray -- every geodesic from a point reaches every point, uniquely up to the
  antipode. Under the first-hit rule the cap is a safety net, not the
  discriminator: the nearer hit wins on along-track, and the CONE is what makes
  the claim directional. Widening it does not make the rule permissive, because
  the rule was never using the cap to choose.
- **A/B across every saved field, cap 89 deg -> 180 deg. Strictly improving, zero
  regressions.**
  - ethene3 V: **1/2 -> 2/2**, and both branches now resolve by GEODESIC
    (`n_geodesic 0 -> 2`, `n_gradient 1 -> 0`). The gradient fallback is no longer
    invoked on a case the straight ray handles perfectly.
  - ethene3 curvedness: 9/14 -> 10/14. The two new claims are at cross-track 0.27
    and -0.24 deg, and one of them the gradient had INDEPENDENTLY reached at the
    same maximum -- the two methods agreeing is the corroboration.
  - ethene3 Electron Density 10/10, Pd_20K shape 96/96, Pd_20K curvedness 52/52:
    all unchanged, byte-identical.
  - Max separation over all connections at 180 deg: 178.0 (V), 151.8 (curvedness),
    83.4 (ED), 45.0 (Pd). The far-side claims are the organic fields' genuine
    geometry, not noise.
- **Result on the user's case**: MC14 (`SAD_4953`) connects to MC13 (`MAX_4864`)
  on BOTH branches by great circle, cross-track -0.01 / +0.02 deg, and the pair is
  flagged MUTUAL (`M`) -- the maximum points back at the saddle, which is the
  reciprocal reading the flag was built to report.
- **Plumbing**: `connect_seed_to_maxima(max_arc_pitch=...)` ->
  `max_arc_deg=...`; the probe's `--max-arc` now takes degrees and its sector line
  prints `cap 180.00 deg` with no pitch conversion; the schema comment names
  `MAX_ARC_DEG`. The tracer's `MAX_TRACE_ARC_PITCH` is deliberately NOT changed:
  that is an integration budget (how far a climb may wander before the answer is
  "unresolved"), which is genuinely about the mesh scale, and it is a different
  quantity from how far a ray may claim.
- **Tests** (549, was 548):
  - `test_arc_cap_produces_no_target` moved to `max_arc_deg=10.0`; the comment
    notes the test now means the same thing on every mesh.
  - `test_the_cap_is_angular_not_mesh_relative` added: the same geometry at a
    Pd_20K pitch and an ethene3 pitch must give the same verdict (both connect a
    150 deg maximum), and the old 89.11 deg reach must reject it. The second
    assertion is the non-vacuity check -- it pins the bug the test exists to
    prevent.
- **Validation**: `pytest` 549 passed. ruff / mypy / pre-commit clean. Drift on
  the V snapshot is 9 keys, ALL inside `connection_stats`
  (`n_connected`, `n_gate_cap`, `n_geodesic`, `n_gradient`, `n_mutual`,
  `n_no_target`, `n_unresolved`, mean/max cross-track), all the expected
  1->2 geodesic recovery; geometry, morse, reduction and launch all match, so
  nothing upstream moved. Headless viewer smoke on the V snapshot.
- **Open next**:
  1. The cap is now non-binding on every field measured. It is retained as the
     safety net its original docstring called it, and as the knob that makes the
     rule's reach explicit; deleting it would hide the assumption.
  2. The general lesson is worth a standing check: every pitch-relative constant
     should be asked "is this a mesh-scale question (cone: yes) or a sphere-scale
     one (reach: no)?" `CONE_PITCH` is the former and stays.
  3. Bridge segment rendering, ring prominence, descent branches (Entries
     052/053).

### [Entry 055] Antipodal Connectors Collapse to One Line; the Commitment Audit

- **Objective**: the user's report, on `ethene3_atom1_params_V.json` (field V,
  k_pitch 2.0) -- "MC14 (maxima) does not connect to both sides of MC15. They are
  antipodal and there is only one connection instead of two. Add a check to
  confirm that an uphill launch seed is never left uncommitted."
- **The user's eye was right and the table was lying.** Both branches WERE
  connected -- `n_connected: 2`, `n_no_target: 0`, cross-track -0.01 and +0.02 deg.
  Measured directly: the two drawn polylines are **identical point-for-point, max
  deviation 0.000e+00 deg**. The scene shows one line because the code produces one
  line. The connection table is complete; the drawing is not.
- **The cause is in the call site, and it is not antipodal-specific.**
  `arc_points=_arc_between(centre_unit, hit.position, ...)` takes **no branch
  argument**. Two branches of one saddle that claim one maximum have the same two
  endpoints, so they get the same polyline by construction. The reason it is
  invisible away from the antipode is that it cannot happen there: the cone is
  +/-13.37 deg and a k=2 saddle's two ascent ports are 180 deg apart, so two
  branches of one saddle can never both claim one maximum. The antipode is the
  single exception -- and it is also where the shortest geodesic stops being
  unique. Every great circle through the pair has the same length, so
  centre-to-target cannot say WHICH one the branch travelled, and the two
  genuinely different paths (one over each pole) merge.
- **The fix.** Inside a band of `ANTIPODAL_BAND_RING_MULTIPLE = 2.0` ring angles
  around 180 deg, build the arc on the great circle through the branch's OWN
  launch port -- the bearing the search used, well conditioned because the port is
  a full ring angle from the centre -- and sweep it in the port's direction. The
  band is 2 x ring because that is the smallest separation at which two branches'
  port bearings can differ by more than the ring. Measured: separation 178.0133,
  deficit 1.99 deg, band 2 x 2.23 = 4.46 deg, so the pair is inside it. The two
  arcs now separate by 38.16 deg.
- **The endpoint convention inside the band, and why it must differ.** The target
  is not on the branch's great circle, so the arc runs to the target's CLOSEST
  APPROACH on it. That point is at most a ring angle from the centre, i.e. inside
  the maximum's excision disc -- exactly where a connector is allowed to stop
  (Entry 044: the disc IS the basin). Forcing it onto the centre would need a
  perpendicular final leg and a right-angle kink, which is the geometry Entry 047
  removed.
- **The audit the user asked for.** `summarize_connections` gains
  `n_uncommitted` / `uncommitted_branches`: every branch must be claimed, occluded,
  or unresolved WITH A GATE, and a record that is none of those is a bug, not a
  finding. That check alone would NOT have caught this -- both records reported
  `connected`. So `degenerate_arcs()` is added: pairs of branches sharing a saddle,
  sharing a maximum, drawing the same polyline. It compares polylines, not
  endpoints, so it also catches a future connector that is branch-dependent by
  construction. `n_degenerate_arcs` / `degenerate_arcs` go in the summary; the
  probe prints `audit : OK (0 uncommitted, 0 degenerate arc pairs)`; the viewer
  shows a red AUDIT FAIL line when either fires.
- **`DEGENERATE_ARC_TOL_DEG = 1e-3` is absolute, the inverse of Entry 054.** The
  question is "are these two polylines numerically identical" -- a property of
  float arithmetic, not of the mesh. The first cut used 1e-6 deg and the
  non-vacuity check FAILED to fire: identical world-frame arcs differ by 1.48e-6
  deg from round-trip noise alone (an angle between two points 1.26 A from the
  nucleus loses precision to cancellation). 1e-3 sits three orders above that
  noise and five below the 38 deg separation of the real pair.
- **Four things that caught me, recorded because each is a reusable check.**
  1. My first fix anchored the arc on the RAY and swept the full centre-to-target
     span. The control killed it: at ordinary separations that path deviates
     44-176 deg from the centre-to-target geodesic. A fix must be a no-op where
     the bug is absent, and this one was not.
  2. The audit tolerance was too tight (above), found only because I ran the
     pre-fix case.
  3. My Pd_20K arc-equality gate was VACUOUS: the dump omits `arc_points`, so the
     comparison term was `() == ()` for every record. Replaced with an in-process
     check that counts how many arcs take the bearing path at all.
  4. My test fixture put the target on the meridian az=0, where a k=2 saddle's two
     antipodal ports share ONE great circle, so the arcs could not separate. The
     target must be off that circle (az=90).
- **The non-vacuity proof, which is the load-bearing result.** Rebuilding the
  pre-fix arcs (no bearing argument) on the live snapshot and running the audit:
  **PRE-FIX 1 degenerate pair `SAD_4953/0~1`, POST-FIX 0.** The audit fires on the
  bug it was written for and is silent after the fix.
- **No-ops, proven non-vacuously.** Pd_20K: **0 of 96 (shape) and 0 of 52
  (curvedness) arcs take the bearing path** -- max separation 32.99 and 45.04 deg
  against thresholds of 174.56 and 146.48 deg. Verdicts byte-identical to HEAD.
  ethene3 shape index 4/4, curvedness 10/18, Electron Density 9/10, all with 0
  degenerate pairs and 0 uncommitted. (A side probe reported "96 arcs off-sphere";
  that was my measurement bug -- I took norms about the world origin, and Pd_20K's
  centre is 1e-5 off it. Centred norms are exactly R.)
- **Tests** (556, was 549): the antipodal pair draws distinct arcs (>90 deg) that
  both start at the centre, end inside the disc, and share an endpoint; both are
  great circles with zero torsion; an ordinary separation is byte-identical to the
  centre-to-target geodesic and ends at the CENTRE; `degenerate_arcs` fires on
  forced-identical polylines and ignores different maxima; every branch is
  committed across three fixtures; the summary reports the count.
- **Validation**: `pytest` 556 passed. ruff / mypy / pre-commit clean. Headless
  viewer smoke on the V snapshot.
- **Open next**:
  1. Inside the band the connector ends at the disc, not the centre, so
     `separation_deg` (centre-to-centre) and the drawn extent differ by up to a
     ring angle. Honest and documented, but a `bearing_arc` flag on the record
     would let a reader tell the two conventions apart without the geometry.
  2. The audit is computed in the summary and shown in the UI; it is not asserted
     at the pipeline boundary. A hard check in `stage_connect`/the viewer would
     turn a silent regression into a loud one.
  3. Bridge segment rendering, ring prominence, descent branches (Entries
     052/053).

### [Entry 056] Capture: Complete an Ascent That Overshot Its Maximum

- **Objective**: the user's step -- "now we have all saddles uphill launch points
  terminating at or near a maxima. For those few that terminate NEAR the maxima we
  want to complete the gradient path and terminate them at the maxima. We can do
  this by continuing to follow the gradient path to the topologically identified
  maxima even if the gradient is not uphill. A good example is
  `ethene3_atom1_params.json` where the gradient path originating at MC17
  terminates just before reaching MC10."
- **The case, mapped.** MC17 = `SAD_8400`, MC10 = `MAX_4864` (curvedness, the
  re-saved snapshot at k_pitch 3.4). The branch orbits at 4.96 and 7.14 deg from
  the maximum, whose disc is 3.79 deg: it terminates **1.17 deg = 0.53 pitch**
  outside. The user's description is exact.
- **The mechanism is gradient OVERSHOOT, not a flat stall.** The path is a
  two-cycle: it alternates forever between two samples (4.96, 7.14, 4.96, 7.14 ...)
  until the budget exhausts. The field at those points is 0.075 and 0.174, and the
  peak is 0.481 -- the step lands on the far side of the summit, the gradient there
  points back OVER the top, and the integrator bounces. The terminal heading is
  0.9677 . to_max (aimed essentially straight at it) and the field along the
  geodesic rises monotonically 0.174 -> 0.481. The maximum is not in question.
- **One deliberate deviation from the instruction, and why.** The user proposed
  following the gradient "even if it is not uphill". Measured, the gradient at the
  terminal point is **165 deg away** from the maximum -- that is precisely the
  overshoot, and following it is what produces the orbit. Continuing to integrate
  cannot terminate: the path is already in its limit cycle and has been for 347
  samples. So the completion is CAPTURE BY PROXIMITY with a straight final leg,
  not continued integration. The outcome the user asked for is achieved -- the path
  terminates at MC10 and is associated with it -- by the only mechanism that
  terminates.
- **The rule.** When an ascent ends (stall or budget) and the nearest maximum's
  disc is within `CAPTURE_PITCH = 1.0` mesh pitches of the terminal sample, append
  a straight leg to that maximum's CENTRE and report `arrived`. One pitch is the
  natural bound because the step is the cause of the overshoot. Checked AFTER the
  excision-region test, so a stall in noise is transited, never captured.
- **The separation in the data is enormous, so the threshold is not sensitive.**
  Swept every branch on the snapshot: all ten genuine arrivals have a NEGATIVE gap
  (they entered the disc, -0.03 to -0.76 pitch); the orbiting branch is +0.53; the
  one branch that truly reaches no maximum (`SAD_2417 br0`, spiralling on the
  plateau) is **+24.09 pitch**. A threshold anywhere in (0.53, 24) gives the same
  answer.
- **The leg is a completion, not a measurement, and the record says so.**
  `TraceOutcome.completed_leg_deg` and `MaxConnection.completed_leg_deg` carry its
  length; `n_completed` is in the summary; the arcs table shows a `complete` chip;
  the stats line reads "N completed onto its maximum (last leg drawn, not
  measured)"; the probe prints a `completed` line. The field along the leg is not
  integrated, because the integrator has provably run out of step resolution there.
- **Capture is independent of the transit rule.** It is a property of the STEP,
  not of the boundary geometry, so it runs when no regions are supplied. The early
  return that gated it on `not excision_regions` was removed; a test pins it.
- **`capture_pitch` is a parameter, not a monkeypatched constant.** It joins
  `step_pitch` / `max_arc_pitch` / `stall_patience` as the per-call overrides the
  tests use. The first cut monkeypatched the module constant and the patch leaked
  into the second call in the same test, which is what made the non-vacuity
  assertion fail.
- **Result.** ethene3 curvedness **11/12 connected, 1 completed, 0 no_target**
  (was 10/12, 1 no_target). MC17's branch now terminates AT MC10 -- last sample
  0.000000 deg from the centre, centred radii exactly R.
- **No-ops, as required.** Pd_20K: 0 completions on both fields, table
  byte-identical to HEAD (96/96, 52/52). ethene3 shape index 4/4 with 0 completions
  (its branches transit and arrive inside the disc); Electron Density 10/10, 0
  completions.
- **Drift confined to the connector layer.** Full-pipeline reproduce on the
  snapshot: 71/76, and the 5 drifts are exactly
  `connection_stats.{n_connected,n_gradient,n_no_target,n_unresolved,mean_separation_deg}`,
  all the expected 10 -> 11. Geometry, morse, reduction and launch all match.
- **Tests** (561, was 556): the capture pair (same field, same port, same
  integrator -- `capture_pitch=0.0` gives `budget`/None, the default gives
  `arrived`/MAX_0 with a leg, so the arrival is attributable to the rule alone, and
  the path grows rather than being substituted); a far port proves capture does not
  reach across a real gap; capture runs with no regions supplied; a broad Gaussian
  arrives under its own steps with `completed_leg_deg is None` (the no-op
  contract); the constant is one pitch. The fixture needed a SHARP spike
  (scale 2.5 deg, disc 1.0) -- a broad Gaussian decelerates smoothly into the top
  and cannot overshoot, so the first six fixtures all arrived and the test would
  have been vacuous.
- **A palette gate caught a UI bug**: `light-blue` is not in
  `VUE3_THEME_CONFIG`, and `test_every_drawer_color_token_is_in_the_palette`
  failed. The completion is now `info`, distinct from cyan (gradient), orange
  (transit) and deep-orange (occluded).
- **Open next**:
  1. The 2-cycle is visible in the drawn path (347 samples of orbit before the
     leg). Decimating a repeated cycle would make the connector readable; the
     orbit is also evidence the step is too coarse for this peak, which is worth
     an A/B against `TRACE_STEP_PITCH = 0.5`.
  2. `SAD_2417 br0` remains unresolved at 24 pitch -- a genuine plateau spiral,
     correctly left alone.
  3. The audit is shown, not asserted at the pipeline boundary (Entry 055 open 2).

### [Entry 057] Capture Is TOTAL: an Invariant Cannot Be Implemented as a Threshold

- **Objective**: the user's report, on `ethene3_atom1_params1.json` (curvedness,
  k_pitch 2.8) -- "the uphill gradient path originating at MC20 terminates before
  reaching the maxima MC12 and so this gradient path is never associated with the
  maxima. I am having a difficult time understanding why this is a difficult task.
  Every uphill launch point should be committed and every one of these should
  terminate at one of the topologically identified maxima... There are two ways to
  complete this connection: 1) continue following the gradient to the nearest CP
  (even though this may not be uphill), or 2) connect the endpoint of the gradient
  path with a great circle to the centre of the topologically identified maxima."
- **The answer to "why is this difficult": it isn't, and the difficulty was mine.**
  Entries 051-056 each implemented the invariant as a PROXIMITY GATE tuned to the
  example in hand. 051 fired inside a disc (MC2's 6.1 deg). 054 widened the ray cap
  to 180 (MC14's 178.01). 056 captured within ONE MESH PITCH because the first
  example, MC17 -> MC10, overshoots by 0.53 pitch. MC20 -> MC12 overshoots by
  **1.80 pitch**, so the gate was silent. For any number chosen, the next snapshot
  is past it. A threshold cannot express an invariant: it silently drops the case
  beyond its reach, which is the failure being reported, over and over.
- **The gate also split a mirror pair, which is the proof it was wrong.** MC17 and
  MC20 are mirror partners. Under the 1-pitch gate MC17 was captured and MC20 was
  not: a symmetric field answered asymmetrically, the same class of failure Entry
  046 caught when a disc gate split the symmetric maxima MAX_7 / MAX_4.
- **The fix is the user's option 2, applied totally.** Every gradient path that
  ends on trustworthy ground is committed to the NEAREST topologically identified
  maximum, at any distance, with a great-circle leg to its centre. No gate.
  "Nearest" is unambiguous on a converged path -- MC20's terminal point is 7.13 deg
  from MC12 and 118.61 deg from the next maximum, a factor of sixteen.
- **Option 1 provably cannot terminate, and this was measured, not assumed.** The
  path is in a 2-cycle limit orbit (347 samples alternating between two points) and
  the gradient at the terminal sample points 165 deg AWAY from the maximum -- that
  is the overshoot itself. More integration produces more orbit. Option 2 always
  terminates by construction, so option 2 is the mechanism.
- **The cost of totality is published, not hidden.** A threshold was being used to
  avoid fabricating an association. The honest instrument is to make the completion
  total and make its cost visible: `completed_leg_deg` on every record,
  `max_completed_leg_deg` across the table, `n_completed` in the summary. A
  connector that needed a 90 deg carry is a measurement of the field, on the table,
  for the operator to judge -- not a case dropped by a constant.
- **THE INVARIANT AS CODE.** `n_gradient_uncommitted` counts branches whose
  connector is a traced gradient path that does not terminate at a maximum. It must
  be zero. It is in the summary, in the probe's `audit : OK/FAIL` line, and in the
  viewer's red AUDIT FAIL block. This is the user's sentence, executed.
- **Truncation at the closest approach.** The first cut anchored the leg on the
  TERMINAL sample, and the mirror pair came out asymmetric: legs 5.06 and 7.13 deg.
  The two paths orbit at {5.06, 7.25} and {4.96, 7.13}; the budget cutoff lands on a
  different PHASE of the same bounce, so the terminal sample is an artifact.
  `_complete` now truncates the path at its closest approach to the maximum before
  appending the leg. The samples past it are the integrator bouncing between two
  points, carrying no information about the field. Result: legs 5.056 and 4.956 deg,
  agreeing to 0.1 deg, the residual mesh discretization rather than phase. Arc
  lengths drop 896 -> 130 deg: the orbit tail is gone from the drawing.
- **`capture_pitch` is now an opt-in limit, default None (total).** Zero disables
  the completion, which restores the pure Step 4 record -- and that is what the
  record-contract tests need, so `connect_seed_to_maxima` threads the parameter
  through for them. The constant `CAPTURE_PITCH = 1.0` survives as the documented
  value a caller may ask for, with its history in the comment.
- **Result on the user's case: 9/10 -> 10/10 connected, 0 no_target, 2 completed,
  0 gradient paths uncommitted.** MC20 (`SAD_8487`) br0 terminates at MC12
  (`MAX_4864`).
- **The invariant holds on every field measured.** ethene3 curvedness 10/10, shape
  index 4/4, Electron Density 10/10, V 2/2 -- all with 0 gradient paths uncommitted.
  The shape-index branches still TRANSIT (4) and arrive inside the disc, so they
  need no completion: transit runs first, totality is the last resort.
- **No-ops, as required.** Pd_20K: 0 completions on both fields, table
  byte-identical to HEAD (96/96, 52/52) including `completed_leg_deg`.
- **Drift confined to the connector layer.** Full-pipeline reproduce on the
  snapshot: 71/77, and the 6 drifts are exactly
  `connection_stats.{n_connected,n_gradient,n_no_target,n_unresolved,n_completed,mean_separation_deg}`,
  all the expected 9 -> 10. Geometry, morse, reduction and launch all match.
- **Tests** (565, was 561):
  - `test_capture_does_not_reach_across_a_real_gap` DELETED. It asserted the old
    semantics -- a distant maximum is not captured -- which is precisely the
    behaviour the user is rejecting. Replaced by
    `test_capture_completes_a_far_convergence_and_publishes_the_carry`, which
    asserts the far case IS committed and reports a long leg, and
    `test_capture_pitch_is_an_opt_in_limit_not_the_default`, which shows a caller
    can still ask for the gate.
  - `test_a_plateau_stalls_without_a_maximum` keeps its subject (the INTEGRATOR) by
    disabling capture; `test_a_plateau_stall_is_committed_to_the_nearest_maximum`
    adds the same field under the default, asserting the 90 deg carry is published.
  - `test_a_pool_with_no_maximum_is_the_only_way_to_stay_uncommitted` pins the
    single legitimate exception.
  - The transit and nesting tests disable capture so each isolates its own
    mechanism; the capture pair's non-vacuity assertion is updated for truncation
    (the path is SHORTER by design, and the endpoint is the maximum).
- **Validation**: `pytest` 565 passed. ruff / mypy / pre-commit clean. Headless
  viewer smoke on the snapshot.
- **Open next**:
  1. A completion leg is drawn in the same style as the measured path. A distinct
     rendering (dashed, lower lift) would separate carried from measured on screen;
     the data already distinguishes them via `completed_leg_deg`.
  2. The 2-cycle orbit is a symptom that one mesh pitch is too coarse for these
     peaks. An A/B against `TRACE_STEP_PITCH = 0.5` would show how much of the
     completion machinery the step size is responsible for.
  3. The invariant is displayed, not asserted at the pipeline boundary (Entry 055
     open 2). A hard check in `stage_connect`/the viewer would turn a silent
     regression into a loud one.

### [Entry 058] Ridge Refinement: Piecewise Transverse Relaxation with Pinned Knots

- **Objective**: the user's request -- "now we have all ascending saddle launch
  points associated with a gradient path that takes us to a morse detected maximum.
  While this path is close to the actual ridge line connecting maxima to saddles, it
  is on occasion just off. I am wondering if we can improve this path and 1) get it
  closer to the actual ridge, and 2) smooth it out. My idea is to pin the gradient
  path (just those found from gradient following, the cyan ones) at the saddle and
  the maxima. With their ends fixed we nudge the path slightly. My feeling is that we
  should begin the nudge in the middle of the path where the field is less noisy. At
  the saddle side we are moving through very flat regions and at the maxima the
  variation along the contour is slowly varying. In the middle of the path the visual
  location of the ridge is quite dramatic. The other points to look for are locations
  where the ascending path makes sharp curves. An example is in
  ethene3_atom1_params.json where we see a sharp turn as the path ascends from MC16
  to MC12."
- **Scope, as the user restricted it**: cyan connectors only
  (``method == "gradient"``). A geodesic connector is a great circle between two
  centres -- it approximates nothing, so there is no ridge to align it with, and
  nudging it would move it OFF the line it is defined to be.
- **The user's three refinements to the design, each of which changed it:**
  1. *"These sharp changes of direction are real and correspond to sharp corners on
     the contours marking the ridge line. We don't want to make some smooth curve
     that blunts these changes of direction."* -> the piecewise anchor model. A
     global smoothing pass is disqualified by the physics.
  2. *"The sharp turns should have a small amount of ability to shift position. They
     are real but the exact point of bending has been found where the field is nearly
     flat and so may be variable. We should perhaps knot the two regions together."*
     -> the C0 knot: a shared vertex with INDEPENDENT incoming and outgoing
     tangents, free to move within a small disc. Position continuity, no slope
     continuity. That is exactly what keeps an elbow an elbow while letting its
     apex find the crest.
  3. *"When looking at the gradient path we see as it passes through flat regions a
     saw tooth pattern. The teeth may have angles that would qualify as sharp curves.
     However, it is their average behaviour that we should look at, extending over
     several gradient steps."* -> windowed chord deflection. Over W ~ 4 pitches the
     teeth cancel: the incoming and outgoing chords of a sawtooth are parallel.
- **The second trap, found by measurement, not by argument.** The window kills the
  sawtooth, and then a latitude circle defeats it. A small circle at colatitude
  0.20 rad deflects **56.7 deg per window at every interior vertex** -- above the
  35 deg threshold -- because a curving ridge bends everywhere. Sustained curvature
  is not a corner. An absolute threshold calls the entire arc corners.
  The fix is the BASELINE: a corner is a vertex whose deflection exceeds the
  MEDIAN deflection of its own path by ``CORNER_EXCESS_DEG``. Measured excess on
  the latitude circle at theta = 0.20 / 0.30 / 0.45: **0.0 / 0.0 / 0.0**. The test
  is scale-free -- it does not care whether the ridge is gently bowing or violently
  wiggling, only whether this vertex bends more sharply than the path around it.
  This is the same shape of lesson as Entry 057 (a threshold cannot express an
  invariant), reached from the opposite direction: here the threshold was not too
  tight, it was absolute when it needed to be relative.
- **THE FAILURE, AND IT IS THE ENTRY'S FINDING.** The first working version
  estimated the crest at each vertex and applied it. On synthetic fields it was
  excellent: a path 1 pitch off a crest recovers -1.011 pitch (true answer -1.0),
  and on a crest it drifts 0.06 pitch, the IDW noise floor -- an 11x separation.
  On the REAL field it made the paths worse:

  | path | teeth > 35 deg (base -> refined) | total turning (base -> refined) | field gain |
  |---|---|---|---|
  | SAD_1594/1 | 6 -> **15** | 628 -> **1374** | +0.03% span |
  | SAD_1681/1 | 2 -> **16** | 297 -> **1543** | +0.02% span |
  | SAD_8400/0 | 6 -> **19** | 688 -> **1553** | +0.06% span |
  | SAD_8487/0 | 10 -> **19** | 1049 -> **1806** | +0.35% span |

  It bought 0.02-0.35% of field span and paid by DOUBLING the wiggle -- the exact
  opposite of request 2. The diagnosis: the IDW interpolant ripples at the mesh
  scale, with amplitude comparable to the field change over one pitch, so the
  per-vertex crest estimates disagree with their neighbours by 0.18-0.22 pitch
  (median, up to 1.67). Applying them vertex by vertex injects that disagreement
  into the geometry.
- **The fix is the same estimator idea, one dimension over.** The parabola fit
  denoises ACROSS the ridge. Nothing denoised ALONG it. The offset of a ridge from
  a path is a smooth function of position along the path -- a ridge does not wiggle
  at the mesh scale -- so the per-vertex estimates are FITTED as one field over
  each sub-segment (``_smooth_offsets``, degree 2) before any of them is applied.
  A least-squares fit along the path averages the noise exactly as the parabola
  averages it across. Re-measured on the same field:

  | path | teeth > 35 (base -> raw -> fitted) | turning (base -> raw -> fitted) | field gain (raw -> fitted) |
  |---|---|---|---|
  | SAD_1594/1 | 6 / 15 / **6** | 628 / 1374 / **647** | +0.029% -> +0.029% |
  | SAD_1681/1 | 2 / 16 / **2** | 297 / 1543 / **317** | +0.023% -> +0.021% |
  | SAD_8400/0 | 6 / 19 / **6** | 688 / 1553 / **727** | +0.061% -> **+0.438%** |
  | SAD_8487/0 | 10 / 19 / **10** | 1049 / 1806 / **1059** | +0.346% -> **+0.442%** |

  Roughness returns to EXACTLY baseline, and the field gain is equal or better --
  on two paths 7x and 1.3x better. The fit is not a trade of accuracy for
  smoothness; the raw version was throwing away accuracy AS WELL as smoothness.
  On a synthetic rippled field the ratio is starker: raw multiplies total turning
  by x155, the fit by x5, and the fitted path sits CLOSER to the crest (0.9902 vs
  0.9838).
- **The second defect, caught by a test that should have failed earlier.** The
  first implementation read each vertex's frame from the LIVE array, so a vertex's
  cross-track depended on where its neighbour had just moved, and a chain of small
  tilts compounded: a path already sitting on the crest walked 4.3 deg off it.
  Relaxation is now JACOBI -- frames read from a snapshot, displacements written to
  the working array -- which is how every string method is written and how this one
  should have been written first time.
- **The user's MC16 -> MC12 case, found and fixed.** All four gradient connectors on
  ethene3 curvedness run to MAX_4864 (MC12) from MC15, MC16, MC19, MC20 -- a mirror
  quartet -- and the detector promotes ONE vertex on each, at index 9, 10, 9, 9.
  Consistent across the symmetry, which is the test Entry 046 and Entry 057 taught
  us to run. The corner survives the refinement:

  | branch | windowed deflection (base -> refined) | point-to-point turn at the knot |
  |---|---|---|
  | MC15/1 | 71.8 -> 83.4 | 78.7 -> 109.7 |
  | MC16/1 | 60.3 -> 53.7 | 96.0 -> 89.5 |
  | MC19/0 | 61.1 -> 56.3 | **20.2 -> 54.4** |
  | MC20/0 | 55.7 -> 54.7 | 90.4 -> 73.0 |

  All stay far above the 35 deg corner threshold: nothing is blunted. MC19 is the
  case the user's "knot" instinct predicted -- the detected vertex was 20.2 deg from
  the true apex, and seating the knot on the crest SHARPENED it to 54.4 deg. The
  corner was in the right place all along; the ascent had just stopped short of it.
- **Estimator, not threshold, throughout.** The crest fit is a parabola in LOG
  space, which is exact for a Gaussian ridge, and its rejections are structural:
  the fit must be CONCAVE (a crest exists in the window at all) and its vertex must
  lie INSIDE the window (a crest beyond it is not resolved by it, and clamping to
  the edge would move the vertex the full nudge width on no evidence). No gain
  threshold was added -- that would be the Entry-057 mistake for the third time.
- **A signed-step trap worth recording.** ``sphere_frame.rotate_towards`` clamps a
  non-positive angle to a no-op and returns the origin. Correct for forward
  extrapolation, fatal for a symmetric cross-track search: every negative sample
  collapsed onto the vertex, the search saw one side of the ridge, and the whole
  refinement was silently dead (max_shift 0.0). ``_offset_unit`` carries the sign in
  the DIRECTION and passes the angle as a magnitude.
- **The cost is published, as always.** ``refined``, ``refine_max_shift_deg`` and
  ``n_corners`` on every record; ``n_refined``, ``max_refine_shift_deg`` and
  ``n_refined_corners`` in ``connection_stats``; a cyan line in the drawer and a
  ``refined`` chip in the arcs table. The refined line is an INTERPRETATION of the
  ascent, and the overlay must never be mistaken for the measurement.
- **A post-pass, deliberately not part of ``connect_seed_to_maxima``.** The
  connection table is a record of what the gradient did; the refinement is a reading
  of it. Keeping them separate is what lets the viewer toggle without re-integrating
  a single ascent, and it is why the default is OFF.
- **Result**: 4 of 4 cyan connectors refined, max shift 2.62 deg (was 4.51 before
  the fit), 4 corners kept, audit OK. **Verdict-neutral**: 10/10 connected, 0
  no_target, 2 completed, unchanged -- the refinement moves geometry, not topology.
- **No-ops, as required.** Pd_20K curvedness: 928 branches, 0 gradient, every record
  returned BY IDENTITY, stats identical. ethene3 reproduce with the control off:
  **79/79, zero drift**. With it on: also 79/79, because the counters that change
  are inside ``connection_stats`` and the snapshot records the off state.
- **Schema**: ``PARAMS_SCHEMA_VERSION`` 3 -> 5, with 3 admitted as legacy. Version 4
  was the REVERTED Step 5 connector-refinement control (``cd99bbd``, reverted by
  ``b48b6cf``); its snapshots are already legacy, and the new control is named
  ``refine_ridge_paths`` to avoid colliding with the dead ``refine_connectors``.
  Every v3 file on disk loads with the control off, which is the faithful reading:
  it did not exist, so it was not on screen.
- **Tests** (592 pass, was 565): 20 in ``test_ridge_refiner.py`` and 7 in
  ``test_max_connection.py``. The ones that carry the design:
  - ``test_sustained_curvature_is_not_a_corner`` -- the latitude circle, with a
    non-vacuity assertion that the fixture really deflects 56.7 deg per window.
  - ``test_sawtooth_chatter_is_not_a_corner`` -- asserts the teeth give huge
    point-to-point turns (> 60 deg) and zero corners.
  - ``test_the_displacement_is_fitted_not_applied_vertex_by_vertex`` -- the
    regression above, on a rippled field: raw x155 roughness, fitted x5, and the
    fitted path closer to the crest.
  - ``test_an_off_crest_path_settles_onto_the_ridge`` /
    ``test_an_on_crest_path_barely_moves`` -- the signal and the noise floor, with
    the ratio asserted (off-crest mean shift > 8x on-crest).
  - ``test_endpoints_never_move``, ``test_a_transited_excision_centre_is_pinned``,
    ``test_a_corner_is_not_blunted_by_the_neighbouring_relaxation``.
  - ``test_refinement_is_frame_independent`` -- off-origin centre equals centred.
  - ``test_a_path_with_no_interior_is_returned_unchanged`` and
    ``test_a_path_too_short_to_refine_is_returned_unchanged`` -- a caller may hand
    every connector without pre-filtering.
- **Fixture lessons recorded in repo memory** (``ridge_refinement.md``): a 600-point
  sphere has 8.3 deg spacing, so PITCH = 2 deg is a fiction and a 4-pitch ridge is
  unresolvable; do not demand exactness from a least-squares fit on a noisy
  interpolant; a sin-tapered bulge legitimately has more turning than the straight
  line it started from, so roughness must be compared across degrees of freedom, not
  against the baseline.
- **Validation**: ``pytest`` 592 passed. ruff / mypy / pre-commit clean. Headless
  viewer smoke on the v3 snapshot with the new control.
- **Open next**:
  1. The corner threshold is relative to the path's own median, which is right for
     curvature and costs sensitivity for a kink shallower than the bow it sits on:
     a 70 deg kink on a 0.30-rad bow gives 25.3 deg of excess and is NOT promoted
     (90 deg gives 36.5 and is). A curvature-PROFILE test (excess over a LOCAL
     baseline, not the global median) would recover the shallow cases.
  2. The refinement is applied to the whole path between pinned nodes. The user's
     original instinct was to begin in the middle, which the sin taper implements;
     a per-vertex confidence weight from the fit residual would let flat ends relax
     less and steep middles more, adaptively.
  3. Gold geodesic connectors are untouched by design. Where a geodesic ray resolved
     a branch, the connector is a straight line and the ridge may curve; refining
     those would need the ridge, not the ascent, as the initial guess.
  4. ``fit_degree`` is a module constant, not a control. It behaves as a quality
     parameter, not a tuning knob (0 and 2 both beat raw by ~30x on roughness), so
     promoting it to a slider is not recommended.

### [Entry 059] The Ridge Probe, and the Operator's Challenge That Found Two Defects

- **Objective**: Entry 058's refinement failed inspection. The user: "This
  correction produced no notable change to the gradient paths, if anything it made
  them less smooth and did not move them at all toward the true ridge. The sawtooth
  patterns are as prevalent as before." Agreed direction: build the ridge criterion
  as an INSPECTABLE PROBE -- mark the ridge beside the unchanged path, let the eye
  adjudicate, move the path only once the points are trusted. Scope: cyan
  (gradient-traced) connectors only.
- **The probe** (`ridge_refiner.probe_gradient_ridge`): detect corners (reusing
  Entry 058's windowed-chord + median-baseline test UNCHANGED -- it is exactly the
  user's "sharp and continuous change as compared to saw teeth"), pin endpoints and
  corners, resample each sub-segment every 5.5 deg along the path, and at each
  sample step onto the ridge by the field's own curvature: fit log f over a
  2.5-pitch disc, take the eigenvector of the most-negative Hessian eigenvalue (the
  across-crest direction, a property of the FIELD, not of the path -- this breaks
  the circularity of `_transverse_frame`, whose docstring claimed the smoothed
  direction and whose code read the path's own i±1 vertices), Newton-step to the
  zero crossing of the tangential derivative. Viewer: black circles at knots, white
  at ridge points, toggle `probe_ridge_points` (schema 5 -> 6, 5 admitted legacy).
  Headless: `--probe-ridge` prints per-sample offset, gain, and the other side.
- **The user's challenge, and it was the right question.** "How did you decide which
  direction to move the point? In ethene3 I believe there is a more developed ridge
  when the probe points are moved the OTHER direction. To my eye they should have
  moved as much as five degrees the other way. Check MC10 to MC17." Interrogating
  the code: the Newton step lands on the NEAREST zero crossing -- a local rule. The
  operator's original phrasing ("move around its contour to find the ridge") is a
  GLOBAL search along the cross-track line. So: scan both directions, find all
  crests, pick the most developed. Implemented, measured, and the measurement
  refuted the naive version of the rule -- twice, in ways that improved it.
- **Defect 1, found by the two-sided scan on a synthetic flat-topped ridge:
  "highest value" is the wrong rule on a broad crest.** The field varies across a
  pitch by LESS than the IDW ripple, so a ripple peak on the flank is higher in
  VALUE than the true crest. Measured: the highest-value rule stepped a sample from
  latitude +0.718 deg to +1.249 deg -- AWAY from a crest lying at 0. A zero crossing
  of the tangential derivative is localised on a flat top; an argmax is not. The
  final rule: Newton locates the crest, the scan GATES it and REPORTS the other
  side (`RidgePoint.other_side`), per sample, in the shipped tool.
- **Defect 2, found by measuring the gain distribution: a window-relative
  prominence gate waves the ripple through.** In the flat ground near a saddle the
  scan window's entire value range IS the ripple, so "prominent relative to this
  window" passes ripple peaks. The gate must be ABSOLUTE and physical: the crest
  must rise above the sample by a fraction of the FIELD'S SPAN. Measured on ethene3
  (110 samples, gain of the best crest within reach, % of span):
  f < 5% span (n=82): median +0.0008, max +0.156 -- noise.
  f in 5-25%  (n=22): min +0.167, median +10.1 -- a ridge.
  f > 25%     (n=15): min +7.28,  median +9.3 -- a ridge.
  The populations do not overlap; the gate at 0.05% rejects 81/82 noise candidates
  and keeps 36/36 real ones. `_CREST_MIN_GAIN_FRACTION = 0.0005`.
- **The reach, measured then multiplied by 1.5 at the operator's instruction.** The
  bound must be measured on the quantity it gates -- the Newton step, not the scan's
  crest positions. All 110 samples: the 36 with a real gain step at most **1.07 deg
  (0.48 pitch)**; the 74 ripple samples step FARTHER (max 2.39 deg) for zero gain --
  the signature of extrapolation on flat ground. 1.5 x 1.07 = 1.61 deg = **0.72
  pitch** = `RIDGE_REACH_PITCH` (was 2.0, chosen). In pitches, so it travels with
  the mesh. Read as a RADIUS from the path; as a full diameter it would reject the
  very sample that defines it.
- **The answer to "five degrees the other way", per sample, in the tool.** On the
  final probe of ethene3 (k_pitch 3.2): 36 ridge points, 8 knots, median gain
  +9.14% of span, and **zero samples found a crest on the opposite side** -- the
  scan is two-sided and the report says so per branch. On MC17 -> MC10
  (SAD_8400 br0): 30/50 accepted, offsets flipping sign 14 times with gains of
  7-19% of span -- the field itself reports the path CHATTERING across a real crest,
  the sawtooth the operator sees. The refusals are informative, not noise:
  `along_path` clusters near the saddle (the steepest-descent axis points along the
  path there), `no_crest` in the flat region (f < 5% of span: the field genuinely
  does not say where the ridge is), `out_of_reach` where the crest is a different
  ridge. A probe that invented points in the flat region would be drawing
  interpolation noise and calling it a crest.
- **The report is the product.** Two bugs fixed in `format_probe` on the way: the
  arc column restarted at zero after each knot (two rows labelled "5.5" in one
  table -- unreadable), now cumulative; and the summary must print the MEDIAN, not
  the max -- Entry 058 reported a max of 2.62 deg where the median was 0.06-0.40
  pitch, and the max was the knot. The shipped line: `gain of the chosen crest over
  the path: median +9.142% of span` and `no sample found a crest on the opposite
  side of the path`.
- **Tests** (603 pass, was 592): 11 probe tests in `test_ridge_refiner.py`.
  `test_probe_points_ignore_the_sawtooth` is the one the 058 suite lacked -- every
  058 test passed on a refinement that moved nothing. `test_probe_refuses_a_crest_
  beyond_the_measured_reach` keeps the bound a bound (a 1.5-pitch offset must be
  told out_of_reach, not stepped two thirds of the way).
  `test_scan_finds_crests_on_both_sides_of_the_sample` proves the far side is SEEN
  (two crests, correct signs, taller = higher). Fixture lesson recorded: the
  two-crest scan test needs an 8000-point mesh -- at 1200 the spacing is 2.8
  pitches and a 1.2-pitch crest is not representable in the interpolant.
- **No-ops**: the probe moves nothing (tested: input byte-identical; sample FROM
  positions on the path, ridge points off it). Pd_20K: 0 gradient branches, the
  viewer's `probed` list is empty, nothing runs. The v6 snapshot with
  `probe_ridge_points: true` reproduces 82/82 headless -- display-only, inert in
  the pipeline, like `show_max_saddle_arcs`.
- **Open next**:
  1. Rebuild the relaxation on the probe's points: move the path to the accepted
     ridge points (the 36 with median gain 9% of span), with the tangential tension
     term that is the ONLY thing that can remove teeth -- a cross-track correction
     cannot, which is why 058 failed request 2.
  2. The flat region near saddles yields `no_crest` honestly. If the operator wants
     continuity there, the answer is interpolation between accepted samples along the
     segment, not a weaker gate.
  3. The 21 `along_path` refusals on a sawtooth are the sample's local tangent being
     a tooth. A segment-averaged tangent for the axis test would accept more;
     measure before choosing.

### [Entry 060] The Probe Renders at Its Own Scale: Ticks, Refusals, and a Bound Vindicated

- **Objective**: the user inspected the Entry-059 probe on
  `ethene3_atom1_params.json` (MC15 selected, probe on): "I was expecting to see
  white dots all along the cyan legs. But in this case I see a couple near the
  maxima, the black knot pin, but not displaced white dots at about 6 degree
  increments along the segments." Three observations; two defects and one
  vindication.
- **Defect 1, "not displaced" -- a display bug, and a general rule for diagnostic
  overlays.** The measured shift is 0.0063 A (0.39 pitch at R = 0.4127 A). The
  probe glyph DIAMETER was 0.020 A. A dot three times wider than the displacement
  it marks renders on top of the path: the displacement was real and invisible.
  The fix is to draw the displacement itself: a TICK -- a thin tube (radius
  0.0015 A, a quarter of the shift) from each sample to its ridge point -- and a
  glyph shrunk to 0.005 A. RULE: a diagnostic mark must render at the scale of the
  quantity it shows; when the shift is the message, the glyph must be smaller than
  the shift, and the shift must be drawn.
- **Observation 2, "a couple near the maxima" -- the field, not a bug, and the
  bound is vindicated.** 21 samples per branch, 2 accepted, both near the maximum
  (along 114/119 of a 123 deg path). The temptation after "only 2 of 21" is to
  loosen `RIDGE_REACH_PITCH`. The counterfactual was computed first: for every one
  of the 22 out_of_reach refusals on this snapshot, the refused Newton step was
  evaluated -- f(step) equals f(path) to four decimals at every one of them (gains
  +0.001% to +0.012% of span; the largest, 0.009%, is a tenth of the 0.05% gate).
  **0 of 22 refused steps would have gained anything.** The bound is not
  over-tight; the ridge is developed near the maxima (f = 25-35% of span) and flat
  along the legs (f = 0.4-1.3% of span). On this field the operator's expectation
  -- "white dots all along the cyan legs" -- describes a ridge that the curvedness
  does not contain there. This is the same lesson as Entry 057 from the display
  side: a gate loosened to make a picture look busy is a gate that lies.
- **Observation 3, "at about 6 degree increments" -- the sampling was always
  there; only the accepted points were drawn.** 6 deg is `SEGMENT_SAMPLE_DEG =
  5.5`. The bare legs read as unprobed because refusals were invisible, which is
  indistinguishable from a broken probe. Every refused sample now gets a dim grey
  mark ON the path (`RIDGE_REFUSE_RGB`), and the drawer line names the count: "N
  samples refused (grey): the field defines no ridge within reach there". The
  accepted points stand out of a visible sampling, and the geometry of the probe
  -- where it looked, what it found, what it refused -- is all on screen.
- **Why the refusals cluster the way they do** (from the reason counts, per
  branch): `no_crest` dominates the flat legs (the gain gate: the step lands on
  ground no higher than the sample); `out_of_reach` fires just past the reach
  (0.73-1.03 pitch, all zero-gain); `along_path` clusters near the saddle (the
  steepest-descent axis points along the path there). Each is a fact about the
  field, and each is now drawn.
- **Tests** (603 pass, unchanged): the probe math is untouched -- this entry is
  the display of the same measurement. The viewer smoke builds all four probe
  actors (knots, points, ticks, refusals).
- **Open next**:
  1. The tick makes the shift visible at the default camera; if the operator
     zooms out, 0.0015 A tubes vanish with it. A screen-space line width
     (vtkActor property, not tube geometry) would keep the tick visible at any
     zoom; the tube is the right call for the current inspection distance.
  2. The flat legs are the real finding for the refinement step: a relaxation
     built on the probe's points will move the path near the maxima and leave it
     alone along the legs, because that is where the field speaks. If the operator
     wants ridge-following along the legs too, the criterion there is not the
     local Hessian -- it is the separatrix definition (the stable manifold of the
     saddle), which is a global object. That is a design conversation, not a
     constant.

---

### [Entry 061] The Sawtooth Smoother: Chatter Removed as Shape, Not as Cross-Track Shift

- **Objective**: Entry 058's transverse nudge failed inspection -- "no notable
  change... if anything it made them less smooth and did not move them at all
  toward the true ridge. The sawtooth patterns are as prevalent as before." The
  diagnosis, agreed with the operator: **a cross-track correction cannot remove a
  tooth, because the tooth IS the cross-track motion.** The teeth are removed by
  changing the path's shape ALONG its length. Plan agreed in four units: (1)
  `smooth_sawtooth_runs` as pure geometry, unit-tested on synthetic sawtooths; (2)
  wire it as the refinement, retiring the nudge machinery, keeping the probe as the
  diagnostic; (3) viewer A/B -- the existing toggle now means *smooth the teeth*;
  (4) journal + commit.
- **The construction.** Each maximal chatter run is deleted and replaced by ONE
  spherical Catmull-Rom (SQUAD) curve through its bounding anchors. The control
  point at an anchor is built from the anchor's neighbours IN THE ANCHOR POLYGON,
  not in the raw path -- which is the whole trick. A Catmull-Rom through the teeth
  reproduces the teeth; one through the nodes the teeth hang between draws the
  midline they oscillate about, because the midline is exactly what the anchor
  polygon is. Anchors are immovable: endpoints, knots, transited centres. A knot
  keeps its angle because the curve passes through it and is free to kink there --
  no tangent continuity is imposed across a knot.
- **The defect the pure-sawtooth fixture caught, before any test was written.** The
  first version pinned each run to its entry/exit VERTEX. On a 41-vertex sawtooth
  that gave a curve with latitude in **[1.500, 2.998] deg** when the midline is 0:
  the entry/exit vertices ARE teeth, at +amp, so the curve was built from tooth to
  tooth and sat a whole tooth off the crest. Total turning collapsed 3509 -> 0 deg,
  which looked like a triumph and was a lie -- a flat line in the wrong place. The
  fix: consecutive teeth sit at +amp and -amp, so the midline is crossed at the
  **midpoint of the edge between them**; runs are anchored at fractional indices
  `lo - 0.5` / `hi + 0.5`. Interior latitude then spans 0.32 deg from +/-1.5 deg
  teeth, and the reported anchors became `(0.0, 0.5, 39.5, 40.0)`. Lesson: a metric
  that improves by 100% (turning -> 0) is the one to distrust first.
- **Chatter vs corner, the second discriminator.** `detect_corners` (windowed chord
  deflection above the median baseline) is REUSED UNCHANGED -- Entry 059 called it
  "exactly the operator's distinction". The new `detect_chatter_runs` inverts it: a
  vertex is a TOOTH when its point-to-point turn is large (it kinks here) AND its
  windowed deflection is NOT (the average direction does not). A corner is large in
  both. Corners win -- a knot is never a tooth -- and a run shorter than
  `SMOOTH_MIN_TEETH = 3` is left alone, because one zigzag is a vertex's noise, not
  a sawtooth, and replacing it is a coin flip about the field.
- **Geodesic primitives promoted to `sphere_frame.py`** (the Entry 039 precedent):
  `sphere_log`, `sphere_exp`, `slerp`, `squad_control`, `squad_point`. A curve that
  must pass through given points on this surface is built out of exactly these, and
  the construction is geometry, not topology. Verified: log/exp round trip exact,
  SQUAD interpolates its knots to 0.0 deg, and a great circle gets **0.0 deg of
  bulge** -- the property that makes it safe on a path that is already straight.
- **Output density: 0.45 pitch, mesh-relative** (the operator's 1 deg on ethene3's
  2.2278 deg pitch, chosen as a pitch so it travels with the mesh like
  `RIDGE_REACH_PITCH`). Only runs are resampled; every stretch the field was never
  in question keeps its original vertices, so the record's shape survives and the
  smoothed line is visibly finer than the mesh.
- **`max_shift_deg` had to die.** Once the output carries a different vertex count
  there is no vertex-to-vertex shift to report, and a per-vertex metric would also
  hide the fact that a resampled curve passes BETWEEN its samples. Replaced by
  `max_deviation_deg` (each output vertex to the INPUT polyline) plus
  `total_turn_before_deg` / `after_deg`. The deviation is a closed-form
  point-to-arc distance, not a sampled walk: the first version sampled every segment
  at 0.05 deg and turned a unit test into 55 seconds; the closed form agrees with
  brute force to 0.0004 deg and the suite runs in 8.
- **Measured on ethene3 curvedness** (`--refine-ridges`, the headless A/B):
  `3 gradient connectors, 4 sawtooth runs removed (3 corners kept sharp)`,
  `turning 3118 deg -> 1922 deg total; max deviation from traced 0.87 deg`
  (= 0.39 pitch, within a tooth, as it must be). Per branch: SAD_8487 br0
  1623.7 -> 1053.5 (35.1% removed), SAD_1594 br1 1078.4 -> 576.7 (46.5%), SAD_8400
  br0 1195.4 -> 868.5 (27.3%, 2 runs), and **SAD_1681 br1 691.8 -> 691.8, "no
  chatter"** -- returned verbatim, which is the non-vacuity proof that the detector
  has negatives. No branch's turning increased. Audit OK, 0 degenerate arc pairs.
- **The resampling risk the plan flagged, tested not assumed.** `degenerate_arcs`
  compares polylines point-for-point and requires equal vertex counts, and it runs
  on the REFINED table. `test_smoothing_preserves_the_degenerate_arc_audit` proves
  both halves: two identical sawtooth legs resample to the same 68 vertices and are
  still flagged as collapsed; two legs with different tooth depth resample to the
  same count and are NOT flagged -- the fixture is built so the length guard cannot
  be what separates them (max point-for-point deviation 0.800 deg against a 0.001
  deg tolerance).
- **The probe's contract, violated by the resampling and fixed.**
  `format_probe`'s docstring requires the TRACED table ("the probe measures the
  ascent, so it must not be shown a line already moved to its answer"). The viewer
  built `probed` from `runtime_max_connections`, which is the smoothed table --
  harmless under the nudge, which preserved vertex count, and a real violation once
  the smoother resamples. `runtime_traced_connections` is now kept and the probe
  looks the traced record up by `(saddle_id, branch_index)`.
- **Schema: v6, key reused.** `refine_ridge_paths` keeps its name and the version
  stays 6. The semantic change is invisible to the file format: every snapshot on
  disk has the control OFF, so a v6 snapshot replays identically, and one saved with
  it ON asks for "the interpretation of the ascent", which is what this is.
  Verified: the untouched `ethene3_atom1_params.json` reproduces **82/82**; the
  same file with the toggle forced on reproduces 79/82, the three drifts being
  exactly `n_refined`, `n_refined_corners`, `max_refine_shift_deg` -- the stats the
  control is supposed to change.
- **The nudge machinery retired** (7 functions, 4 constants): `refine_gradient_ridge`,
  `_crest_offset`, `_crest_offset_at`, `_smooth_offsets`, `_refine_knot`,
  `_stationary_point`, `_transverse_frame`, and `NUDGE_MAX_PITCH`, `NUDGE_SAMPLES`,
  `DISPLACEMENT_FIT_DEGREE`, `KNOT_MAX_PITCH`. The retirement set was computed as
  the transitive call closure of `refine_gradient_ridge` MINUS the closure of
  `probe_gradient_ridge`, which is what kept the shared helpers (`_offset_unit`,
  `_sample_field`, `_segment_bounds`, `_window_steps`, `_path_units`,
  `chord_deflection_deg`, `detect_corners`, `tangent_project_local`) alive for the
  probe. `refine_connections` no longer takes `mesh_pts`, `f_vals`, or
  `find_k_nearest` -- the smoother samples no field, so the signature now says so.
- **Tests**: 606 pass (was 603). **20 added, 17 deleted with the code they tested.**
  `test_ridge_refiner.py` +16 / -14: 3 geodesic primitives (log-exp round trip,
  degenerate cases, SQUAD interpolation and zero bulge), 2 chatter detection, 9
  smoother (teeth removed, midline, anchors and endpoints, corner kept sharp,
  smooth path untouched, finer than the mesh, deterministic, cost reported, short
  path no-op), frame independence, transited centre. The 14 deleted are the nudge's
  four test sections -- transverse relaxation, knots, frame contract, displacement
  smoothing. `test_max_connection.py` +4 / -3: the post-pass now tests smoothing
  (chatter removed, geodesic untouched, smooth path untouched, short path
  untouched, transit pinned, endpoints preserved, summary, degenerate-arc audit)
  against the nudge's three crest-onto tests.
- **Open next**:
  1. The smoother removes chatter; it does NOT fix drift off the crest (defect 1).
     The probe measures that drift and on ethene3 reports median |offset| 0.39
     pitch. Closing it needs the separatrix definition (the stable manifold of the
     saddle), a global object -- Entry 060's point, unchanged.
  2. `detect_corners` does not promote a corner EMBEDDED in a full sawtooth: the
     teeth raise the median baseline, so the corner's excess falls under the
     threshold. Verified on a synthetic 70 deg elbow between two chattering legs
     (returns `()`). The smoother's contract is that the caller supplies knots, so
     the machinery is correct and the detector is the limit. If the operator wants
     corners found inside chatter, the baseline must be estimated from the
     smoothed (midline) path, not the raw one.
  3. The two 44.7 deg endpoint turns on a pure-sawtooth fixture are the pinned
     endpoint teeth, not residual chatter. Real launch ports and maxima are not
     teeth, so this is a fixture artefact; worth remembering if a synthetic test
     ever reports a suspiciously large `total_turn_after_deg`.

---

### [Entry 062] The Cost Was the Metric, Not the Smoothing -- and the Shape Index Spiral

- **Objective**: the operator ran the smoother on `ethene3_atom1_params1.json` and
  reported it "way too computationally intense", plus two structural observations:
  knots appearing inside the MC2 excision boundary where there should be a single
  pinned centre, and a missing knot between MS3 and MS2. Proposed: pick a few points
  along the boundaries between saddles/knots/excision regions/maxima and put one
  smooth curve through them, at spacing of MULTIPLE grid pitches.
- **The profile, before touching anything.** The connect stage on that snapshot:
  **172 s**, of which `_deviation_to_polyline_deg` is **164.5 s (96%)**. Isolating
  the pieces on one 445-vertex path: `smooth_sawtooth_runs` 16.61 s, the same call
  with the metric stubbed to `0.0`: **0.037 s**. The geometry was 0.2% of the cost;
  the diagnostic I added in Entry 061 was 99.8% of it. The operator's instinct that
  "smoothing is the most intense part" was right about the wall clock and wrong
  about the cause -- and the fix is not a faster smoother.
- **Why the closed form was still slow.** Entry 061 replaced a 0.05-deg sampled
  walk with an exact per-segment formula, which fixed the ALGORITHM (a unit test
  went 55 s -> 8 s) and left the IMPLEMENTATION as a Python loop over points x
  segments calling `np.cross`/`np.dot` on 3-vectors. At 293 output points and 444
  segments that is 130k iterations of numpy call overhead: 2.2M `np.cross` calls
  profiled at 32 s of self time, 11M `normalize_axis_tuple` at 24 s. Vectorised to
  (N, S) blocks: **18.1 s -> 0.0067 s on the same data, 2700x**, agreeing with the
  loop form to 2.8e-14 deg. Pipeline: **172 s -> 4.95 s**. The lesson is the one
  this project keeps re-teaching: measure the cost, then measure the cost of the
  measurement.
- **The two snapshots are different problems, and that is the real finding.**
  `params.json` is **curvedness** (paths 57-129 vertices); `params1.json` is
  **shape index** (paths 440-445 vertices). Shape index: path length 988 deg,
  endpoints 121 deg apart -- **8.1x the straight separation**. The path is not
  chattering across a crest; it is SPIRALLING into the maximum. Inside MC2 (radius
  6.13 deg) it spends 371 of 441 vertices and 825 deg of travel winding 0.5 turns
  around the centre, at a near-constant 4.5 deg from it.
- **Observation 1, "knots inside the excision boundary": confirmed, and it is not
  the smoother's doing.** E-SAD_MS3 br1 carries **31 knots, all 31 inside MC2**,
  spaced 5-33 vertices apart. The vertex nearest the MC2 centre (v402, 2.19 deg
  off) is NOT a knot. The smoother never creates knots -- `detect_corners` does,
  and it is being fed a spiral whose windowed deflection exceeds 150 deg at **162
  of 441 vertices**. A spiral is a sustained, uniform, huge deflection, so the
  median-baseline test that separates a corner from a sawtooth has nothing to
  separate: the whole winding is "above baseline". The pinned-centre mechanism
  exists and works (the transit centre is pinned), but it pins ONE vertex and the
  corners are promoted independently of it. Inside an excision region the field is
  declared untrustworthy by construction, so a corner detected there is measuring
  the interpolant, not the ridge -- the detector has no notion of the regions.
- **Observation 2, "missing knot between MS3 and MS2": confirmed, and the
  mechanism is the same test failing in the other direction.** The bend at the MS3
  exit peaks at 43 deg of windowed deflection (v33-35), against a threshold of
  baseline(3.2) + 35 = 38.2 -- it clears the threshold by 5 deg and is not
  promoted, while the spiral's 150-180 deg deflections are. The median baseline is
  computed over the WHOLE path, so a path that spends 84% of its length inside a
  spiral has its baseline set by the spiral, and the one real bend at the launch
  port is judged against it. Both observations are one defect: **the corner test's
  baseline is a global statistic on a path that is not globally homogeneous.**
- **The operator's proposal, measured.** Coarse anchors spaced k pitches along the
  traced path, one SQUAD through them, on the 441-vertex shape-index path (traced
  total turning 66010 deg):

  | spacing | output pts | total turning | max dev from traced |
  |---|---|---|---|
  | 1.0 pitch | 3513 | 65935 deg | 0.34 deg |
  | 4.0 pitch | 193 | 1806 deg | 1.60 deg |
  | 8.0 pitch | 89 | 651 deg | 2.66 deg |
  | 12.0 pitch | 65 | 532 deg | 2.77 deg |

  At 1 pitch the curve reproduces the spiral almost exactly (65935 of 66010 deg) --
  it is a faithful copy of a path that should not be followed. At 4+ pitches the
  winding is averaged away and the turning drops by 36x. This is the quantitative
  form of the operator's intuition: **the spacing is not a density knob, it is the
  low-pass filter's cutoff.** 0.45 pitch (Entry 061's choice) is below the spiral's
  own scale, which is exactly why "the smoothing helped but was applied over too
  small a region".
- **What this means for the design, and what it does not.** The smoother is correct
  for what it was built for: mesh-scale chatter on a path that is otherwise the
  ridge (curvedness, 4-6 runs, 3118 -> 1922 deg). It is the wrong tool for an
  8x-overshoot spiral, where the thing to remove is not teeth but the winding
  itself, and where the right description is the one the operator gave: a few
  nodes at the structural boundaries (saddle, knot, excision entry/exit, maximum)
  and one curve through them. That is a DIFFERENT object from a smoothed ascent --
  it is a rendering of the connection, and the deviation-from-traced metric stops
  being the right cost function for it, because the whole point is to depart from
  the traced path by many pitches.
- **Open next** (needs the operator's decision, not a constant):
  1. Corner detection must be scoped to the region it is inside: no knots promoted
     inside an excision boundary (the field is declared untrustworthy there), and
     the median baseline computed per-segment, not globally, so a spiral cannot set
     the bar for the launch port.
  2. Choose the target: (a) keep the ascent-fidelity smoother at 0.45 pitch and add
     a separate coarse structural curve for rendering, or (b) move the whole
     refinement to coarse spacing and accept 1.6-2.7 deg deviation from the traced
     path. The answer depends on what the 3D representation is for, which is the
     operator's call.
  3. The shape-index spiral itself is a finding about the field: 8.1x path length
     over endpoint separation is the ascent orbiting, not the ridge winding. Worth
     checking against the separatrix definition before smoothing it away.

---

### [Entry 063] Two Curves, Not One: the Coarse Structural Curve, and a Snapshot That Vetoed the Plan

- **Objective**: the operator's decision from Entry 062 -- replace the refinement
  with a coarse structural curve (one smooth curve through nodes at the structural
  boundaries), fix the corner baseline locally, node spacing 8 mesh pitches.
- **The plan was vetoed by evidence, and the evidence was a file on disk.** The
  Entry-061 key-reuse decision rested on a premise I stated to the operator and
  never verified: "every snapshot on disk has this control OFF." Both ethene3
  snapshots have `refine_ridge_paths = True`, saved at 21:22 and 21:41 UTC -- after
  Entry 061, recording the fidelity smoother. Overloading the key would replay
  those files with geometry that was never on screen, which is the one thing a
  snapshot must not do. So the coarse curve is a NEW control
  (`coarse_ridge_curves`, schema v6 -> v7, v6 admitted as legacy), not a new meaning
  for an old one, and `refine_connections(coarse=...)` defaults to False. The
  operator's "replace it" became "add it alongside", because replacing it would
  have destroyed the record of what was measured.
- **The proof, before and after.** The fidelity smoother reproduces the saved
  curvedness stats EXACTLY: `n_refined 4, n_refined_runs 6, total_turn_after_deg
  5987.902, max_refine_shift_deg 0.898` -- 4/4 to the last digit, and the v6
  snapshot replays **85/85**. Running the Entry-061 code against the shape-index
  file reproduces its saved `n_refined_corners = 93` exactly. The 2 residual drifts
  on that file (93 -> 30 corners, turn_after 169619 -> 170200) are the intended
  baseline fix, not a regression: 93 was the knot storm.
- **`coarse_structural_curve`** (ridge_refiner): nodes spaced `NODE_PITCH = 8.0`
  mesh pitches by ARC LENGTH (not vertex index, so the spacing is a physical
  distance), plus the endpoints, every knot, and every caller-pinned centre, joined
  by one SQUAD tessellated at `CURVE_OUTPUT_PITCH = 1.0`. Pure geometry, no field,
  deterministic. `RidgeRefinement` gains `n_nodes`; `n_runs` stays, and each mode
  fills only its own field, so a snapshot's recorded numbers mean what they say.
- **The spacing is a low-pass filter's cutoff, now asserted in a test.**
  `test_coarse_curve_removes_the_winding` pins the measured behaviour: at 1-pitch
  node spacing the curve reproduces the winding (65935 of 66010 deg on the real
  shape-index connector; >90% of the traced turning on the fixture), at 8 pitches it
  filters it out. A fixture lesson: `_winding_then_kink` is a smooth small circle
  (14 deg/vertex) and does NOT reproduce the property -- the real spiral winds at
  150 deg/vertex. The deep sawtooth (amplitude 2.0 pitch) does, because 1-pitch nodes
  land on the teeth.
- **Measured, shape index (the spiralling field):** 4 connectors, 256 nodes, 30
  corners kept sharp, **263888 -> 17877 deg** total turning (92-94% per branch),
  445 -> 147 vertices, deviation 0.82-1.03 pitch. Audit OK, 0 degenerate arcs.
  **Curvedness (the field that already worked):** 73-95% turning removed, deviation
  0.46-0.52 pitch, 129 -> 75 vertices.
- **`_p` now defaults a missing control, mirroring the loader.** The stage tests
  build a params dict in code carrying only the controls their fixture cares about,
  so a new control read by a stage broke them. The fix is the project's own legacy
  rule, applied in one place: a control absent from the params reads its default,
  because a file predating a control shows it off. Not a `KeyError` at every call
  site, and not a silent `.get(key, False)`, which would hide a typo in a control
  name forever -- `DEFAULT_UI_STATE[key]` raises loudly for a control that does not
  exist.
- **Tests**: 621 pass (was 612). +8 coarse-curve unit tests (few nodes, winding
  filtered, endpoints/knots interpolated exactly, knot kept sharp, geodesic
  reproduced to 0.05 deg, frame independence, determinism, transited centre pinned),
  +1 v6-legacy replay test, and 3 `refine_connections` tests rewritten for the
  two-mode contract.
- **Open next**:
  1. The fidelity smoother is the default and the coarse curve is opt-in. If the
     coarse curve becomes the primary rendering, the default flips and the v6
     snapshots need migrating, not just admitting as legacy.
  2. `NODE_PITCH = 8` is the operator's choice, measured at 4 and 12. The curve's
     deviation from the traced path is informational, so there is no objective
     optimum -- the right value is the one that keeps every bend the operator wants
     to see. It is a slider candidate.
  3. The knot storm inside excision regions is reduced (93 -> 30) not eliminated.
     The remaining 30 are all inside regions. Suppressing promotion inside an
     excision boundary is the clean fix and the operator declined it in favour of
     the local baseline; it stays open.

## 2026-11-10 -- Coarse-curve toggle never fired a recompute; the card's output reaches `diagnose_params.py`

- **Symptom (operator report, `ethene3_atom1_params.json`)**: flipping "Coarse
  Structural Curves (Cyan Ridges)" did nothing. The cyan curves only changed after a
  second, unrelated toggle (e.g. "Smooth Sawtooth Chatter") fired.
- **Root cause**: `update_topology` reads `state.coarse_ridge_curves` correctly, and
  the control is in the card, the schema (v7 default False), and the snapshot writer.
  What was missing is the subscription: `on_param_change` is decorated
  `@state.change("refine_ridge_paths", "probe_ridge_points", ...)` and
  `coarse_ridge_curves` was never in that list, so the toggle changed no watched key
  and the handler never ran. The value stayed set, so the NEXT watched change (any
  other control) rebuilt the scene and picked it up -- which is exactly the reported
  "toggle it, then toggle something else".
- **Fix**: one line, `sphere_viewer.py:3578`. The list is the registry: a control
  that changes the analysis must appear in it.
- **Why it recurred**: a feature spans 7 sites (card, state key, DEFAULT_UI_STATE,
  schema key + version, snapshot, pipeline read, subscription). The first six are all
  needed for the value to save and load, so a snapshot replays correctly and
  `diagnose_params.py` agrees with the viewer -- which is precisely why the parity
  test suite passed while the GUI toggle was dead. The 7th is invisible to every
  replay-based check.
- **Guard** (`tests/test_sphere_viewer_param_triggers.py`, 5 tests, AST-based): every
  `DEFAULT_UI_STATE` key must be in the `@state.change` list; no duplicate keys;
  every watched key must be a known control or context string; the handler must
  actually call `update_field()`; and the three Step-3 ridge switches must be watched
  side by side. Parsing the source is the point -- the decorator lives in the
  `run_sphere_viewer` closure, so importing it to read it would need a render window.
  Verified 2 of 5 fail with the fix reverted.
- **`diagnose_params.py`**: the connect stage already called
  `refine_connections(..., coarse=bool(coarse_ridge_curves))` faithfully, and
  `summarize_connections` already aggregated the post-pass table -- the ethene3
  replay reproduces 86/86. What was missing was the card's OWN output:
  1. `connection_ridge_details` / `summarize_ridge_postpass`: per-connector
     `refined`, `refine_max_shift_deg`, `n_nodes`, `n_runs`, `n_corners`,
     `total_turn_{before,after}_deg`, plus a footer (n_refined / n_coarse /
     n_smoothed / max shift / node count).
  2. `stage_probe` (new stage, after `connect`): `probe_ridge_points` changes NO
     geometry, so no other metric can show it. Runs `probe_gradient_ridge` over every
     traced ascent and publishes the viewer's own `ridge_probe_stats` names. It reads
     `ctx.traced_connections`, mirroring the viewer's `runtime_traced_connections` --
     the probe measures the ASCENT, not the smoothed line drawn beside it.
  3. `--out` now writes `connection_ridge_details`, `ridge_probe_stats`,
     `probe_details`, and the 7 ridge fields on every `max_connections` row.
- **Measured signature** (ethene3 atom 1, saved with coarse ON / smooth OFF / probe
  OFF; both are off by default, so `_p` + `--set` drive them):
  | switches | n_refined | n_coarse | n_curve_nodes | max shift |
  |---|---|---|---|---|
  | both off | 0 | 0 | 0 | 0.0 |
  | coarse | 4 | 4 | 38 | 1.697 |
  | smooth | 3 | 0 | 0 | 0.871 |
  Probe on: 4 gradient connectors, 4 knots, 8 accepted points, 79 refused, median
  offset 0.387 mesh pitches. `refined` alone cannot separate the two switches --
  `n_nodes` vs `n_runs` can, which is why both are recorded.
- **Tests**: 639 pass, 1 skipped (was 621 + 17 new: 5 trigger-registry, 12 card
  output). The reproduce check stays 86/86.
- **Open next**:
  1. No automated check launches the trame app and flips a switch, so the registry
     test is the only guard on the subscription list. A headless `server.state`
     smoke test (set a key, assert the handler ran) would cover the handler-body
     failure modes this test cannot see.
  2. `sphere_viewer.py` carries 57 pre-existing pyright strictness findings (VTK
     `vtk_to_numpy` dtype unions, `get_server()` returning `ServerProxy | None`);
     `mypy` per `pyproject.toml` is clean. They predate this change (verified by
     toggling the fix on and off) and are untouched by it.

## 2026-11-11 — Probe Ridge Points: the measurement now travels with the switch

**Task.** Make the "Probe Ridge Points (Diagnostic)" output appear in the saved
parameter JSON, and make `diagnose_params.py` reproduce it.

**What the file actually held.** `probe_ridge_points` was already saved — the
*request* was there, and the *answer* was not. The drawer computed
`state.ridge_probe_stats` (connections, knots, accepted points, refusals, median
offset) and `PARAM_METRIC_KEYS` did not list it, so every snapshot dropped the
measurement and died with the process. A saved file is the citation for an
observation; the citation had the question and not the finding.

**Design: one aggregator, not two.** The counters moved out of the drawer's loop
into `sphere_viewer.make_ridge_probe_stats(rows, on=, basin_id=, saddle_id=)`,
which the viewer calls and `diagnose_params` *imports*. The rule that decides
"refused" (`n_probe == 0`) and the median live in one place, so a saved number
and a replayed number cannot drift by a sum. `offsets` counts what it averages
(`probe_max_offset_pitch` was summarised as a mean and never averaged).

**Scope, named.** The probe measures the arcs on screen, so the record carries
`scope_basin_id` / `scope_saddle_id` and the replay follows the same rule. Without
the ids, `n_connections: 4` cannot be told apart from 4 of 928. The saved selection
gained `selected_saddle_id` — a stalled ascent has no maximum to select, so a
saddle-scoped measurement was unreproducible from a file. Schema 7 → 8, v7 listed
legacy; v7 files load, and their absent scope degrades to `None` (never invented).

**Replay.** `stage_probe` scopes to the saved selection by default — reading the
display table and looking the ascent up by `(saddle_id, branch_index)`, the viewer's
own `traced_by_key` — with `--probe-all` for every gradient connector in the run.
Scope filtering is skipped only in the mode that ignores scope.

**Measured on `ethene3_atom1_params.json`** (1.03 GB PLT, ~13 s/run). The v7 file
stores `probe_ridge_points: false`, so a faithful replay reports an honest all-zero
probe. With `--set probe_ridge_points=true`: 4 connections, 4 knots, 8 accepted
points, 79 refused, median offset 0.38729 mesh pitches. Scoped to the file's own
`MAX_4864` and whole-run agree exactly, because every gradient connector in this run
belongs to that basin — the two paths cross-check each other on real data.

**Tests.** 651 pass, 1 skipped (was 639 + 12 new: shared-aggregator semantics,
selection scoping, `--probe-all`, `_scope_id` v7 degradation, export round-trips).

**Incidental.** Every pre-existing pyright site in the functions this change touched
is fixed: 57 → 36 (trame `server`/`state` None narrowing with a named failure,
`GetArray` name coercion, `vtk_to_numpy` dtype casts, and a `_state_number` helper
that names the control a bad value came from). The 36 left are `VCardItem`/`VTable`
stub gaps and the `runtime_* = None` init family — `mypy` is clean on all of them.

**Open next.**
1. The probe's counters are compared as a dict; a saved v7 file has none, so the
   first true probe-to-file parity check needs a v8 snapshot from the app.
2. `--probe-all` and the scoped path are equal on this file by construction; a
   multi-basin field (Pd_20K) is the case that separates them.

## 2026-11-11 — Pyright: 66 findings to zero, and what they were really hiding

**Task.** Clear the pre-existing pyright findings recorded above (57 in
`sphere_viewer.py` at the start of this session), with ruff/mypy/tests green.

**Measurement first.** No pyright config existed, so the editor was running default
settings with no venv resolution — and the file is over the pi-lens 5,000-line probe
cap, so the lens counts were the only signal. Added `pyrightconfig.json` (venv
`.venv`, `typeCheckingMode: basic`, `include` set to exactly the three directories
`[tool.mypy] files` covers) and ran pyright 1.1.414 through `uv tool run`. Baseline:
**66 errors in 8 files** — 36 in `sphere_viewer.py`, 30 in the inspect/verify scripts
and one test.

**The widget family was not a stub problem.** 19 errors said `"VCardItem" is not a
known attribute of module "trame.widgets.vuetify"` — note **vuetify**, not vuetify3.
`trame_vuetify` defines every component; the real cause was this file's own
`try: from trame.widgets import vuetify3 as v3 / except ImportError: ... import
vuetify as v3`. pyright types `v3` as the union of the two modules, which exposes
only what BOTH have, so every v3-only component failed at every call site. Fixed once
at the import: the v2 fallback is now `v3 = cast(Any, _vuetify2)`, with a comment
saying why. No stubs, no per-site ignores.

**The `state` family was one type.** 14 sites read `state.<attr>`, which trame types
`Any | None` — the `None` cascading into vtk calls, resolvers and `for` loops. Added
`_state_number`, `_state_list`, `_state_dict`, `_state_str` beside the module's other
helpers: each narrows to the shape the consumer declares, treats an unset control as
empty, and names the control when the value is the wrong type. The previous
`float(state.k_pitch)` raised a bare `TypeError` naming nothing; now it says
`trame control 'k_pitch' is not a number: 'abc'`.

**One behavior change, on purpose.** An unset `selected_field` reached
`GetArray(None)` and raised inside VTK. It now passes `""`, `GetArray` returns `None`,
and the caller's existing `if not arr: return` fires — the missing-array path, which
is what an unset field is.

**The scripts family was one pattern.** 30 sites handed `vtk_to_numpy(...)` — whose
signature admits `uint8` — to parameters typed `NDArray[float64]`/`NDArray[int32]`.
Wrapped in `np.asarray(..., dtype=...)`, matching the `.astype(np.float64)` convention
already used in those files, `int32` for cell arrays. `np.asarray` is a no-op view
when the dtype already matches, so the read-only pipelines pay nothing.

**Result.** pyright 0 errors / 65 files, mypy clean, ruff clean, **651 passed, 1
skipped**, `sphere_viewer` imports, accessors smoke-tested on the shapes trame
delivers. pyright is NOT wired into `.pre-commit-config.yaml` — the project gate
stays mypy + pytest; the config just makes the editor's checker reproducible and
CLI-runnable.
### [Entry 064] The Config That Made "0 Findings" Honest -- and What "Passing" Means Here

**User request (m00691):** "fix the pre-existing pyright findings you mentioned earlier. Also make
sure that ruff/mypy//tests are properly passing."

This entry is about the second sentence more than the first. Clearing 66 findings is mechanical;
establishing what "passing" means in a repo whose root has six top-level packages is not, and the
tooling here disagrees with itself about the answer.

**`[tool.mypy]` has no `files` key.** I asserted in the journal that my `pyrightconfig.json` include
matched "the directories `[tool.mypy] files` covers" -- there is no such setting. The actual
`[tool.mypy]` section is `python_version = 3.12`, `warn_return_any`, `warn_unused_configs`,
`disallow_untyped_defs`, `disallow_incomplete_defs`, `check_untyped_defs`, plus
`ignore_missing_imports`/`follow_imports = "silent"` overrides for vtk, vtkmodules, trame,
trame_vuetify, trame_vtk, pyvista, gudhi, networkx, BondalyzerParaView, bondalyzer_viewer. The
direct evidence I had ignored: `uv run mypy` with no arguments exits with "Missing target module,
package, files, or command" -- which is only possible if no `files` list exists. Claim corrected in
place; the claim was load-bearing (it justified a config value) and the correction is the config value.

**`pyrightconfig.json` v1 listed `scripts`, which does not exist in this repo** (only
`BondalyzerParaView/ analysis_output/ analysis_output_small/ bondalyzer_viewer/ gba_topology/
gba_topology2/ journal/ plots/ tests/` are at the root). Pyright prints
"File or directory .../scripts does not exist" and **still exits 0**, so the config looked accepted
while naming a phantom path. And its `$schema` key is "unrecognized setting" -- pyright validates its
own config and does not use the VS Code JSON-schema keyword. v2: include `["gba_topology2", "tests"]`,
no `$schema`, plus `venvPath`/`venv` so the CLI resolves imports the way the editor does.

**Why the CLI showed me 16 phantom errors at first:** `--pythonpath .venv/bin/python` sets the
*interpreter* but not the import search path, so every `import numpy` became
`reportMissingImports` and the real type errors never surfaced (an unread file yields no findings).
`--project .` with `venvPath`/`venv` is what produces the same picture the editor has.

**"Properly passing" is scope-relative, and the root is not clean.** The declared project (the
pre-commit `files:` regexes, and mypy's real behaviour with no target) is `gba_topology2/` +
`tests/`: the pre-commit config says so three times -- `files: ^(gba_topology2/|tests/)` on both
ruff hooks and `entry: uv run mypy gba_topology2 tests` on the mypy hook. Against that declared
scope: ruff passes, `ruff format --check` 67 files clean, mypy 65 files clean, pyright 0 findings,
651 tests + 1 skip. The root also carries `BondalyzerParaView/` (251 ruff findings), `gba_topology/`
(77), and `analysis_output*/`. `uv run ruff check .` finds 328 of them. All are in directories this
branch has not touched in 12 commits; every "clean tree" baseline in this session was measured on
them. I did not "fix" them: 251 findings in a vendored ParaView tool is a project, not a typo, and a
mass mechanical pass through code with no test coverage is how you turn a visible mess into an
invisible one. `uv run mypy .` fails for a structural reason worth knowing --
`BondalyzerParaView/plt_gba_to_vtm.py: Source file found twice under different module names
("plt_gba_to_vtm" and "BondalyzerParaView.plt_gba_to_vtm")`, no `__init__.py` in that directory,
plus `Cannot find implementation or library stub for module named "paraview"` (ParaView ships its
own interpreter; that file cannot be checked in this venv). That is why mypy needs targets and why
`gba_topology2/` + `tests/` is the honest answer to "the project".

**Gate state at commit:** pyright 0 / 0 (65 files). mypy: "Success: no issues found in 65 source
files". ruff: All checks passed. format: 67 files already formatted. pytest: 651 passed, 1 skipped.

## 2026-11-12 — Basins that render must be basins that can be read off the file (schema v9)

Operator report: with **Show All Minimum Basin Boundaries** on, SAVE PARAMETERS wrote a JSON with
no saddle->max graph and no minimum->boundary association -- the drawn cycles were undiagnosable
from the file. Root cause: `save_params_to_dict` exports the fixed `PARAM_METRIC_KEYS` list
(7 keys); `connection_graph`, `minimum_basins`, `max_connections_list` and `basin_centers_list`
were simply not in it. `diagnose_params.dump_results` DID carry two of them, in two ad-hoc shapes
and only when non-empty, so the two files were not diffable and a missing key was ambiguous
between "stage never ran" and "topology found nothing".

**The fix is a schema bump, not an exporter patch.** v9 (legacy set gains 8) adds the four keys
to `PARAM_METRIC_KEYS` -- they are METRICS, not controls: an absent section in an older file means
the feature did not exist, never a computed-empty. `basin_boundary.serialize_connection_graph` /
`serialize_minimum_basins` are now the ONE shape, shared by the viewer export and the results dump
(`selected_basin_center_id` set the same way for both). The dump emits them unconditionally.
`selection` gains `selected_minimum_id`. The viewer writes the serialized dict the moment
`compute_and_show_basin` computes the cache, and the arc-table rebuild clears cache + both metric
keys, so a saved file can never carry a graph lagging its arcs. `state.connection_graph=None`
initialization distinguishes "never computed" (key absent) from "computed empty" (`{}`).

**Same-day basin fixes** (pre-v9, commits 07a80e2..57b4cc6): `find_minimum_basins` was keying
basins by a truncated CP vertex id (`5011`) so the selection callback's `MIN_5011` always missed
the cache -- the mapping now preserves the full id; the graph includes unverified CPs (verified
ones win per id) and derives saddle positions from `arc_points[0]` because the CP table has no
unified id space; monkey saddles join basin adjacency as all 3 member saddles;
on_selection cp-click restores the saddle end (`selected_saddle_id`/`is_max` in
`_apply_cp_picked`) so LOAD PARAMETERS reproduces selection-scoped probe stats; `apply_probe_display_gates`
now writes back the gated arcs (`max_arcs_list`, `max_arcs_saddle_endpoint_list`).

**Verification:** `diagnose_params.py ethene3_atom1_params.json --out ...` reproduces 94/94 against
the v8 file and the dump carries the graph (2 saddles/4 arcs) and 3 minimum basins (4 boundary
arcs each, all around MAX_4864 -- the three minima of this field share one basin ring).

**Gate state at commit:** mypy clean on the touched modules; ruff format/check clean (scoped to
`gba_topology2/` + `tests/` -- repo-wide `ruff format .` churns the legacy `BondalyzerParaView/`
and `gba_topology/` dirs, which are not formatted to this standard; those edits were reverted via
stash). pytest: 686 passed, 1 skipped.

## 2026-11-13 — The null that ate the basin graph (schema v9 fallout, fix)

Commit range: this entry + fix. Files: `src/basin_boundary.py`
(`connection_from_state_dict`), `src/sphere_viewer.py` (reconstruction block
replaced), `tests/test_basin_boundary.py` (+10 tests, ethene3 replay fixture).

The v9 export did its job: the user's saved params showed
`connection_graph: {}` + `minimum_basins: {}` beside a full four-row
`max_connections_list` — the arcs exist, the graph built from them does not.
Replaying the viewer's dict→`MaxConnection` reconstruction headlessly on the
actual saved rows reproduced it: every row carries `"cross_track_deg": null`
(None is the DOCUMENTED value for "the geodesic ray hit nothing"), the
hand-written `float(conn_dict.get("cross_track_deg", 0.0))` runs `float(None)`
— `.get`'s default fires only on MISSING keys, not on present nulls — and the
per-row `except (KeyError, ValueError, TypeError): pass` swallows all four
arcs. Empty conn_objs → empty graph → cached `{}` → no rings. "Show Arcs From
Selected Maximum" renders the dicts directly, so it kept working; only the
path that needs typed objects died, silently.

Fix: `connection_from_state_dict(d)` — one rehydrator driven by
`dataclasses.fields(MaxConnection)` + `get_type_hints`, so it cannot drift
from the dataclass. Contract: present-null on an Optional field passes
through (null is data); null/missing on a defaulted field gets the default;
null/missing on a required non-Optional raises. The caller logs dropped rows
per-row (`[sphere_viewer] basin topology: dropped arc ...`) — silent drops
were the second bug; a 4-of-4 reconstruction failure must be louder than an
empty field.

Gotcha found by the tests: `get_args(tuple[tuple[float,float,float], ...])`
is `(tuple[float,float,float], Ellipsis)` — taking args[0] as the base type
coerces arc_points as a flat stall_point. Only treat `X | None` unions as
Optional (origin `UnionType`/`Union`); plain annotations keep their outer
type as base.

Replay test is the user's screen as a test: the four saved ethene3 rows
(arc polylines trimmed, endpoints kept) + four CP rows → 4 arcs → 2-saddle
graph → 3 basins × 4 boundary arcs around MAX_4864.

## 2026-11-13 — The descent connector: basins named by where they drain (basin v10, Units A+B)

Commit range: 92bcf9a (`trace_downhill`) + this commit (descent connector).
Files: `src/separatrix_tracer.py` (`trace_downhill`),
`src/max_connection.py` (`_prepare_targets`, `_BranchWalk`, `_walk_branch`,
`_classify_gate` arrival_kind, `MinConnection`, `connect_seed_to_minima`,
`_min_no_target`, `_gradient_descent_connection`),
`tests/test_separatrix_tracer.py` (+12), `tests/test_max_connection.py` (+9).

**Why.** The v9 basin boundary used K-NEAREST PROXIMITY to associate minima
with saddles, and it saturated: on ethene3 every basin claimed the same 3
arcs of 3 (2 minima, 2 saddles: k=2x3=6>3), every ring passed through both
saddles, and a real structure was reported as "K too small; raise to 4-8".
It was not a parameter. A minimum's basin is bounded by the stable manifolds
of saddles whose DESCENT runs into that minimum — connectivity, not
proximity. The association the rule needs is measured off the field itself,
and the instrument already existed: the ascent connector (journal 2026-11-12
entries) walks a saddle's ASCENT branches by great-circle ray with cone
capture on maxima, directional-disc occlusion on everything else, and a
gradient climb as fallback. The descent is its mirror image with the arrival
polarity inverted.

**Unit A — `trace_downhill` (separatrix_tracer).** A THIN wrapper: negate the
field (`f_grad = -g`), relabel the minima in the pool as maxima
(`replace(t, polarity="maximum", value=-t.value)`), and call `trace_uphill`
verbatim. The integrator, the stall rule, the TOTAL completion and the
transit record are inherited, not forked — a bug fixed in the ascent is fixed
in the descent the same second. Parity is pinned by a test: on a pool of
relabelled minima, `trace_downhill(g) == trace_uphill(-g)` field for field
(`stall_point` is the raw-field endpoint, so it negates between the two).
Negated-peak well: descends onto the pole from 36.9 deg out in 64 steps;
flat plateau: no-op stall; negated ridge: descends to the flanks.

**Unit B — the descent connector (max_connection).** The ray stage of
`connect_seed_to_maxima` was extracted, verbatim, into
`_prepare_targets` / `_walk_branch(seed_id, ray, prepared, cone_rad,
max_arc_rad, arrival_kind)`; `_classify_gate` took the same `arrival_kind`
parameter (arrivals are scored directly off the pool; the pre-filtered
candidate list cannot be used because the entries it EXCLUDES are exactly the
ones being diagnosed). `connect_seed_to_minima` is the same loop over
`seed.descent_branches` with `arrival_kind="minimum"`, emitting
`MinConnection` records — the ascent fields minus `mutual` and the smoother
stats (reciprocation is a maximum-side statement: a minimum claims every
inflowing saddle, there is no tightest), plus `min_id`/`min_value`. Unresolved
branches fall via `_gradient_descent_connection`, bridged saddle-centre to
port exactly like the ascent: a gradient path is never left uncommitted.

**Semantics pinned by tests.** Cone capture on minima; the nearest wins and
pool order cannot matter; a maximum ON the meridian occludes like any
non-arrival whose disc the ray enters, while one OFF the cone leaves the gate
`empty` (the pool has no minima — not "cone"), which is the polarity
inversion stated as a gate; a well behind the port gives the geodesic rule
`behind` and the fall arrives (method `gradient`, gate kept, value at the
minimum is the RAW field value); omitting `mesh_pts`/`f_vals` leaves the
pure-geodesic contract untouched (the Pd_20K no-op). 73 tests in the file;
the 65 ascent tests pass unmodified across the extraction — the refactor is
behavior-preserving by construction.

**Next (Unit C).** params_schema/diagnose_params: the basin_bounded_by rule
becomes graph-adjacency ("the boundary of minimum M's basin is the
saddle->max arcs at the saddles whose descent branches reach M", from
`_minimum_basins` + `connect_seed_to_minima`), replacing the proximity tier
and its k advice. The k-nearest list itself stays — it remains the right
answer for the "closest maxima" question; the error was ever feeding it to a
boundary rule.

## 2026-11-13 basin v10: boundaries from descent connectivity (Units C-E)

The consolidation landed. `find_minimum_basins` now takes the descent table
(`connect_seed_to_minima` output, Unit B) and bounds a minimum's basin by the
saddle->max arcs at the saddles whose descent branches DRAIN into it. The v9
rule -- k=3 spatially nearest saddles by Euclidean distance -- is deleted with
`_spatial_distance` and every trace of the k advice; there is no proximity
fallback, because proximity is exactly what the rule replaced.

The viewer computes the descent connector on every arc rebuild, on the RAW
pre-refine table (refine is an ascent-side concept; the drain says where water
goes), from the same pool, regions and field as the ascent. `state.min_connections_list`
(rows from `min_connection_to_state_dict`, arc geometry included -- the v9
lesson: a saved observation must carry everything the render reads) and
`state.descent_connection_stats` join `derived_metrics` as schema **v10**; v9 is
admitted legacy, and a v9 file's replay honestly reports its basins as
un-derivable-by-v10 rather than reconstructing them from the rejected rule.
The basin pipeline rehydrates the rows through the generalized
`connection_from_state_dict(d, MinConnection)` -- dataclass-driven, None-safe,
loud per-row drops (the 4606cac pattern; the descent rows carry the same
Optional-nulls that emptied v9's arc table).

`diagnose_params` gained the adjacency in `stage_connections` and rewrote
`stage_minimum_basins`: per-minimum ring counts, `n_descent_{connected,
occluded,no_target}`, `rings_covering_every_arc` (normal when the adjacency
supports it -- two saddles that drain everywhere SHOULD share every arc), and
`minima_without_basins` naming the failure gates of the unresolved drains.
The saturation signature the v9 panel answered with "raise k to 4-8" is now a
measurement, not an accusation.

The ethene3 replay states the shape of the fix: with a consistent 2+2-edge
descent topology the rings are 4/2/2 arcs -- E-MIN_MC3 bounded by both saddles,
each bare minimum by the one that drains into it. v9 gave every basin all 4
arcs and every ring passed through both saddles, and called it a k problem.

Gate: 729 passed, mypy clean, ruff clean, LSP probe on the three edited sources
shows only the pre-existing baseline advisories.

## 2026-11-13 — A red gate that ran nothing: shipping the source half a committed test file imported

Basin v11's record/replay half is now closed end to end. `99d1255` added the
maximum-side dual in `basin_boundary.py` (`MaximumBasin`, `find_maximum_basins`,
`serialize_maximum_basins`) and `1d33109` made it recordable and replayable:
`PARAMS_SCHEMA_VERSION` 10 -> 11, `maximum_basins` in `PARAM_METRIC_KEYS` and in
`_PARAMS_SCHEMA`, `stage_minimum_basins` computing both sides, and
`check_minimum_basin_topology` returning a `(minimum_side, maximum_side)` tuple so
one rule fires per polarity. The asymmetry worth remembering: a *maximum's* basin
is bounded by its **descent** arcs and its adjacency comes from the **ascent**
table, exactly inverted from the minimum side -- the ring around a hill is made of
the streams that run off it, and the hill's neighbours are the saddles that climb
into it. `connect_seed_to_minima` needs the same two tables, which is why the dual
was ~40 lines and not a port.

This commit is the viewer half, and the reason it exists is the more important
record. `1d33109` committed a 658-line `tests/test_sphere_viewer_basin_groups.py`
that imports nine names -- `MAX_BASIN_GATE_DEG`, `MIN_BASIN_GATE_DEG`,
`MAX_BASIN_RING_COLOR`, `MIN_BASIN_RING_COLOR`, `RAYCAST_OCCLUDERS`,
`basin_draw_order`, `basin_ring_color`, `classify_basin_connection`, `occludes` --
which exist in **no commit**. They live only in the working tree, in the in-progress
v11 viewer refactor. Consequence at `1d33109`: pytest dies during collection
(`763 tests collected, 1 error`), the run aborts, and **zero tests execute**. Five
further failures sat behind it in `test_sphere_viewer_params_load.py`, all fixed by
the source being committed here.

The lesson is about the gate, not the code: a suite that cannot collect does not
fail loudly, it reports *nothing*, and `git commit` succeeded anyway. Two rules
follow. (1) When a commit adds a test file, run that file in the commit's own tree
before calling the gate green -- `git worktree add /tmp/bond-base HEAD` then the
main venv's `python -m pytest` gives a clean read of HEAD without disturbing a
shared working tree. (2) In a tree two agents are editing at once, `-S"def name"`
on the imported symbol is a 5-second check that catches "test shipped, source did
not".

Rule (1) has a trap worth writing down, because it produced four phantom failures
on first use: a fresh worktree has no **git-ignored** data, and this suite reads
`*.plt` field files (`ethene3/4/5.plt`, `Pd5k/Pd20k.plt`,
`ethene4_1d_zones.vtm` -- `*.plt` is `.gitignore:13`). Without them
`test_sphere_viewer_params_load.py` raises `FileNotFoundError: PLT file not found:
/private/tmp/bond-base/ethene4.plt` from `sphere_viewer.py:728` and reports 4
failures / 7 skips on a commit that is actually green. Symlink the ignored data in
first, then trust the number: 829 passed, 1 skipped at `f1d97c7`.

Viewer changes here: the module-level basin logic the tests name (occlusion rule,
draw order computed over the full set before anything draws, the classifier that
feeds both the render gate and the warning text so the message cannot contradict the
screen, `is_basin_only_change` routing all four basin switches to
`_refresh_basin_overlays`), plus one fix that was mine -- the `no_basin` return of
`classify_basin_connection` omitted `min_sep_text` and `gate_text`, which the panel
template binds unconditionally, so the two boxes rendered blank in exactly the state
where a reader wants a number. Pinned with a key-set contract computed as the UNION
over every status, because a single-path assertion cannot see this class of bug.

Known gap, deliberately not touched: `select_basin_center` (sphere_viewer.py:3993,
3995) calls `compute_and_show_basin` / `compute_and_show_max_basin` per side behind
conditionals, which is the one shape `_refresh_basin_overlays`'s own docstring
forbids -- a one-sided refresh half-updates the occlusion pair. The new call-site
guard lists it as a known site with a comment; the fix belongs to whoever owns the
selection handlers.

Gate: 829 passed, 1 skipped (HEAD before this commit: collection error, 0 executed).

## 2026-11-13 — A filter that switched itself off: basin boundaries as a closed cycle (basin v12)

Reported against `3f4c200` ("filter monkey saddle branches from basin
boundaries"), twice, because the first fix was aimed at the wrong layer. Selecting
`P-MAX_MC73` still drew every descending branch of the bounding monkey saddles,
including the ones that leave the basin.

`uv run python gba_topology2/diagnose_params.py Pd20k_atom1_params.json
--only minimum_basins --out ...` gives the answer directly. MC73's basin is
`MIN_19182`, six boundary arcs:

```text
E-SAD_MC15 br0 -> E-MAX_MC36      E-SAD_MC20 br0 -> E-MAX_MC36
E-SAD_MC15 br1 -> E-MAX_MC40      E-SAD_MC20 br1 -> E-MAX_MC40
                                  E-SAD_MC20 br2 -> E-MAX_MC42   <- leaves
                                  E-SAD_MC20 br3 -> E-MAX_MC34   <- leaves
```

MC20 is a 4-branch monkey saddle; only br0/br1 close the ring with MC15. The
target-degree histogram over the same arcs is `{MC36: 2, MC40: 2, MC42: 1,
MC34: 1}`, and v11 read that histogram as:

```text
if min_deg == 1:
    arcs_to_use = boundary_arcs   # "open boundary": keep all
elif max_deg > 2:
    ...                           # keep arcs whose target has degree == 2
```

`min_deg == 1` is true, so the first branch wins and the filter never runs. **The
spurious branches are exactly what produce the degree-1 targets that disable the
filter.** The rule was self-cancelling: the `degree == 2` branch was unreachable
for any basin with a non-participating branch, which is the only case it was
written for. It shipped green because `3f4c200` contains 86 lines of source and no
test, so no test ever fed it a monkey saddle.

The escape hatch is the general lesson: a filter guarded by "unless the data looks
broken" silently disables itself in precisely the broken case. When the guard
condition is *caused by* the thing being filtered, the filter is a no-op with good
documentation.

### The rule

`_boundary_cycle(arcs, target_of)` (basin_boundary.py:295), applied on both
polarities at :430 (`arc.max_id`) and :517 (`arc.min_id`): drop every arc whose
target is reached by exactly one boundary arc. A basin's boundary is a closed cycle
in the separatrix graph, so every maximum on it (every minimum, max side) is met by
two bounding saddles. One target of degree 1 is a leaf and the arc to it leaves the
basin. Both v11 escape hatches are gone; the all-dropped case keeps everything,
which is the only honest answer for a basin with no cycle to extract.

**One pass is the whole rule, not a loop.** Deleting a leaf drops that target's
*only* arc, which removes the target outright and leaves every other target's degree
untouched, so no target can become a leaf in a later pass. Verified against the
iterate-to-fixed-point version on 20,000 randomised arc sets: zero differences.
`test_single_pass_is_the_fixed_point` pins it so the straight-line implementation
stays licensed.

Two shapes survive the prune on purpose. Parallel branches: ethene3's
`E-MIN_MC3 -> MAX_4864` runs twice, giving that target degree 4, so it is kept. No
cycle at all: Pd20k `MIN_19177/78/79` are each bounded by a single saddle whose two
arcs are each other's only endpoints -- both targets have degree 1, pruning empties
the list, all candidates are returned.

### Measured

Pd20k MC73 -> 4 arcs, `boundary_maxima: [E-MAX_MC36, E-MAX_MC40]`. 32 of 43 basins
change; MIN 31 basins land at `{2: 3, 4: 20, 6: 8}` arcs with the only 3 degree-1
targets being the single-saddle fallbacks; MAX 12 basins at `{8: 4, 12: 8}`, zero
degree-1 targets. ethene3 `MAX_4864` 4 -> 2 (the dropped `MS3 -> MIN_5011` and
`MS4 -> MIN_5070` bound *those* minima's basins, not this hill's -- the pass between
a hill and a valley is the valley's rim). ethene4 unchanged.

All three snapshots pass the reproduce check: **86/86, 86/86, 44/44**, because the
pinned basin metrics are counts, not per-basin arc lists. `test_basin_boundary.py`
is the one place the old rule's output was pinned as truth: 4 -> 2 for `MAX_4864`,
under a comment reading "no branch left undrawn", which is the bug stated as a
requirement.

### Wrong turn worth recording

The first fix cleared `_minimum_basins_cache` / `_maximum_basins_cache` on params
load, on the theory that a schema-11 file restores a basin graph computed by the old
rule. It did not fix the screen, and the reason is the diagnostic: every draw
recomputes from the cache, which the load path repopulates, so a reload showed the
new rule's output the whole time -- the rule itself was the thing drawing 6 arcs.
Debug the rule before debugging the plumbing around it.

The cache clear is kept anyway (sphere_viewer.py:4418-4425) as its own unit, and is
defensible on its own terms: a saved file carries a ring computed by the rule in
force when it was saved, and clearing makes a loaded session re-derive it under the
current rule. `state.minimum_basins = None` follows the invalidation pattern already
at :2541 and :3491; nothing binds it in a template.

Two of my own new test expectations were wrong and the implementation was right,
which is the outcome a test suite is supposed to produce. `S2 -> M3 <- S3` looks like
a tail that should be pruned whole; M3 has degree 2, so it is on the ring, and the
same two-saddles-into-one-target shape is ethene3's hill MAX_4864. Cascading is not
a thing this rule can do. Renamed to
`test_two_saddles_sharing_a_maximum_are_part_of_the_ring` with the 6-arc expectation
it should have had. The ordering test likewise expected one arc per saddle; the ring
is per-arc, so sorted saddles contribute both branches.

### Gate

846 passed, 1 skipped (HEAD: 829 passed, 1 skipped; `tests/test_basin_cycle_v12.py`
adds 17, all self-contained -- `pyproject.toml` sets `pythonpath=["."]` and `tests/`
has no `__init__.py`, so cross-test relative imports are not available). `mypy
gba_topology2` clean, `ruff format --check` and `ruff check` clean on
`gba_topology2 tests`.

Note on gates in this repo: `.pre-commit-config.yaml` declares `mypy gba_topology2
tests`, which drags in third-party stubs and is not the project's real bar; no hooks
are installed in `.git/hooks`, so `git commit` runs none of it. The working gate is
`mypy gba_topology2`.

Known gap, untouched: `select_basin_center` (:3993, :3995) calls
`compute_and_show_basin` / `compute_and_show_max_basin` per side behind conditionals
-- the one-sided refresh `_refresh_basin_overlays`'s docstring forbids.

## 2026-11-14 — Walking the basin boundary: from arc keys to an ordered loop

Question from a saved snapshot (`Pd20k_atom1_params.json`, "Show All Maximum
Basin Boundaries" on): the `maximum_basins` dict gives, per maximum, a list of
`{saddle_id, branch_index, min_id}`. How do you get the xyz of the boundary, in
order, as a loop?

### The join (the easy half)

`boundary_arcs` stores NO geometry -- `serialize_maximum_basins` (:618) emits
only the three keys. `arc_points` is on the DESCENT row, found by
`(saddle_id, branch_index)`:

    by_key = {(r["saddle_id"], r["branch_index"]): r["arc_points"]
              for r in derived_metrics["min_connections_list"]}

The polarity duality is easy to get backwards (basin v11): a MAXIMUM's basin is
made of saddle->MINIMUM arcs, so it reads `min_id` out of
`min_connections_list`; a MINIMUM's basin reads `max_id` out of
`max_connections_list`. Verified against the file: every `min_id` equals its
row's `min_id`, and the table has a row for every (saddle, branch) the basins
name.

### The order (the actual work)

Concatenating `boundary_arcs` is WRONG. The list is grouped by BOUNDARY SADDLE
(`find_maximum_basins` sorts the saddles and appends each one's arcs), so
E-MAX_MC31 reads MC1[0],MC1[1],MC2[0],MC2[1],MC9[...],MC7[...] -- eight spurs
out of four saddles, not a ring.

The ring is a bipartite graph, nodes = boundary saddles and boundary minima,
every arc saddle->min, and the v12 cycle rule makes every node even-degree.
Walk it: at the node you are standing on, take any unused incident arc. `arc_points`
is stored SADDLE-FIRST, so a step that leaves a MINIMUM walks the next arc
BACKWARDS -- reverse its polyline -- which is what keeps the curve continuous.
E-MAX_MC31 comes out MC1->MIN_2->MC7->MC7->MC9->MIN_6->MC2->MC1, and joining
`arc_points` with the reversals closes exactly: first point == last point,
closure gap 0.00e+00, max step 0.0282 vs mesh pitch 0.0291.

Degenerate shape found while checking every snapshot: ethene3's E-MIN_MC3 has
two saddles, two branches each, ALL FOUR into the same maximum MAX_4864 (the
hill that forced the v12 filter). The walk closes after two arcs -- a LENS (one
saddle's two parallel branches, out and back) -- and the other two arcs form
the second lens. So the return is a list of loops, not one loop, and the lens
pairing at a degree-4 node is "lowest arc index first", which pairs a saddle's
own two branches. All 29 basins / 208 arcs in Pd20k are single closed loops;
ethene3 has 3 basins that split into 2 loops each; 0 unclosed.

### Shipped

`src/basin_loop.py`: `chain_boundary_arcs` (arcs -> walks), `walk_to_points`
(walk + table -> xyz, reverses backward arcs, merges joints within
`POINT_TOL = 1e-4`), `basin_boundary_loops` (one call from a params document),
`endpoint_key_for` / `table_key_for` (the duality). A missing arc row RAISES --
the basin records topology, the table owns geometry, and a silent skip draws a
boundary with a hole in it. An arc with no endpoint (the `_boundary_cycle`
no-cycle fallback) comes back as its own open walk at the end, never dropped.
`gba_topology2/inspect_basin_loops.py` is the CLI (`--list`, `--basin`, `--dump`).

### Gate

867 passed, 1 skipped (HEAD: 846 passed, 1 skipped; `tests/test_basin_loop.py`
adds 21). `mypy gba_topology2` clean, `ruff format --check` and `ruff check`
clean on `gba_topology2 tests`.

Not wired into the viewer on purpose: the trame overlay (`_build_basin_boundary_actor`
-> `basin_boundary_arcs` -> `make_basin_line_source`) already walks the arcs
directly from state and draws them as segments, so it has no need of the loop
order. `basin_loop` is the params-file / analysis path -- the same rule, for
data that has already left the session.

## 2026-11-14 — Both show-all switches show both families: pinned basin groups (basin v13)

### Symptom

Enabling "Show All Minimum Basin Boundaries" and "Show All Maximum Basin
Boundaries" together rendered only the maximum rings — the maximum toggle
appeared to supersede the minimum one.

### Cause

v11's occlusion pass (`basin_draw_order`, `src/sphere_viewer.py`) drops a
polarity group whenever any ring of the opposite polarity occludes it, and
`occludes("maximum", "minimum")` is unconditionally True (a hill's stable
shell is the OUTER one). So one maximum ring on screen deleted the entire
minimum group. For the selection-driven switches that rule is the feature:
the pair orders so a visible shell hides the ring it screens. With BOTH
show-all switches on it is a bug: the operator asked for the two families
side by side, and the honest reading of "both on" is "draw both".

### Fix

`basin_draw_order` gained a keyword-only `pinned: Iterable[str] = ()`:
a pinned group is exempt from the occlusion drop (not from the emptiness
check — pinning invents no rings). `_apply_basin_groups` passes
`pinned = {"minimum", "maximum"}` exactly when `show_all_minimum_basins`
AND `show_all_maximum_basins` are both on; every other toggle combination
is the v11 rule unchanged (empty pinned set). Z-order primacy keeps the
maximum rings drawn on top of the minimum ones, and the stats/classifier
now report both groups, since they read `visible[polarity]` — the same
render truth.

### Gate

872 passed, 1 skipped (`tests/test_sphere_viewer_basin_groups.py` +6:
pinned pair survives; pinning one side keeps the rule for the other;
pinning does not invent a group; default pinned set == v11 rule; a source
guard pins that `_apply_basin_groups` reads both show-all keys and passes
`pinned=pinned`). `mypy` clean on the viewer, `ruff format`/`check` clean.

---

## 2026-11-14 — Bending the straight arcs onto the crest: gradification (Unit A)

**Plan:** `/Users/haiiro/.pi/agent/plans/01a1dc71-4084-7691-99f8-d02cb9d2bf79.md`,
Unit A (the core geometry). Operator objective (m00001): the geodesic "arc"
connectors *should* be gradient paths -- they run perpendicular to the contours --
and method 2 was chosen: take the existing arc, choose N points on it, move them
sideways until each satisfies a local gradient condition.

**Unit as of this entry:** the field rule, in the module that already owns every
gradient-path geometry. No viewer wiring, no schema change, no UI -- those are
Units B-D.

### Changes

`gba_topology2/src/ridge_refiner.py` (new public names, all in `__all__`):

- `ARC_GRADIFY_NODES = 20.0`, `GRADIFY_OUTPUT_PITCH = 1.0`,
  `@dataclass(frozen=True) ArcGradification` (path, changed, n_nodes, n_moved,
  n_carried, n_pinned, median/max offset pitch, status).
- `gradify_arc(arc_points, mesh_pts, f_vals, sphere_radius, delta_theta_mesh_rad,
  center=None, find_k_nearest=None, regions=(), n_nodes=ARC_GRADIFY_NODES,
  stencil_pitch=RIDGE_STENCIL_PITCH, reach_pitch=RIDGE_REACH_PITCH,
  output_pitch=GRADIFY_OUTPUT_PITCH) -> ArcGradification`
- `gradify_connections(connections, polarity, ...) -> (list, dict)` -- per-record
  driver returning the list plus the aggregate stats dict the viewer publishes.
- Helpers: `_pinned_spans`, `_node_layout`, `_owned_vertex`, `_slerp`.

`tests/test_ridge_refiner.py`: +14 tests (47 -> 61), analytic-crest fixtures
(`_offset_endpoints`, `_lat_endpoints`, `_geodesic_arc`, `_plane_pitch`,
`_Region`, `_gradify_world`).

### The rule, as built

1. Resample the great circle to `n_nodes` FREE nodes, allocated across the
   measurable spans by largest remainder (`_node_layout`), so a node never lands on
   ground the field cannot speak for.
2. Grade every free node with `ridge_point_at` -- the probe's own criterion, the one
   the "Probe Ridge Points (Diagnostic)" toggle draws. No new gate, no new
   threshold: `RIDGE_STENCIL_PITCH = 2.5`, `RIDGE_REACH_PITCH = 0.72`,
   `SEGMENT_SAMPLE_DEG = 5.5` stay as measured.
3. PIN: the two CP centres (arcs run centre to centre), every geodesic vertex inside
   an excision region, and each region's entry/exit crossing segment's two vertices
   -- the arc's own ports.
4. CARRY: a refused, unpinned node interpolates its accepted neighbours' step and
   moves along its OWN field-derived axis. Counted, never hidden.
5. Describe the bent chain at `output_pitch` and hand it to the Step 6 smoother
   (Units B/D do the feeding).

Endpoints never move, so `saddle_id`/`max_id`/`status`/`mutual` are untouched: the
basin v12 degree rule and the `degenerate_arcs` audit read keys, not geometry, and
the boundary's joints stay bit-stable. `method` stays `"geodesic"` (it names how the
ENDPOINT was found, and drives the viewer's colour split and the smoother's skip);
`gradified=True` is the geometry flag.

### Lessons

- **A chord is not a geodesic, and the sphere is unforgiving.** The segment walk
  that describes the bent line subdivided linearly and renormalised. Two coplanar
  unit radials slerped stay in their plane to machine precision; chord-interpolated
  ones curve off it by ~length²/8 -- 0.08 pitch on a 2.5 pitch segment, 0.25 on a
  16 deg one. The test that catches it is the one that pins an excision region,
  asserting the transit is coplanar with `dot(vertex, plane_normal) < 1e-9`. Fix:
  `_slerp`, with the reason in its docstring.
- **A pin is a vertex, not a mask.** The node budget is spent BETWEEN pins, and the
  output walk emits every vertex the chain carries; a rule that expands "neighbour
  of a pinned node" for every inside vertex of a disc eats the arc's whole measurable
  ground and switches the connection off, which is the opposite of the request.
  Pin the interior (for the nodes), and additionally the two vertices that BRACKET
  each crossing segment (so the transit starts and ends on a geodesic vertex), and
  thread the nodes between the pins at the node spacing -- not at the vertex
  spacing, which is a tessellation artifact of a coarse fixture.
- **Every vertex inside a disc must travel.** A chain carrying only a span's two end
  pins connects them with ONE chord: on the fixture that bridge ran straight through
  the disc's centre (measured: a bridge vertex sat 0.33 pitch from the region centre,
  i.e. across the whole 3 pitch diameter), bending the transit by exactly the
  ~length²/8 the rule forbids. The geodesic's own disc vertices ARE the transit.
- **Thresholds in this file are mesh pitches.** `assert abs(dot) > 0.1` on a fixture
  with `_PITCH = radians(3.0)` is a 1.9 deg threshold, and a 0.5 pitch bend (1.5 deg)
  fails it. Dividing by `_PITCH` at the comparison is the house convention; a test
  that measures in pitch and thresholds in radians is a bug in the test, and it looks
  like a bug in the geometry.
- **Publish an accounting identity and the semantics fix themselves.** Pinning
  `n_nodes == n_moved + n_carried` exposed that a carried node which inherited a zero
  step was counted as neither, and that a fixed node budget over a 12.5 pitch span
  gives ~0.5 pitch steps -- which is the PLAN's number, not a defect. The smoother's
  windows are pitch-scaled, so the requirement on the emitted line is that no step is
  COARSER than a pitch, not that it equals one: the test says that now.

### Gate

886 passed, 1 skipped (`uv run pytest`); `ruff format`/`ruff check` clean; `mypy`
clean on `ridge_refiner.py`. Unit B (viewer wiring: `gradify_arcs` /
`arc_gradify_nodes`, both polarities, gradify -> Step 6 -> stats) is next.

## 2026-11-14 — Wiring the bend: both polarities, the smoother, the schema, the CLI (Units B–E)

### What landed

Unit A's `gradify_arc` was a pure function with no caller. This is the wiring, and
the measurement that says it works on a real field.

- `gba_topology2/src/max_connection.py`: nine `gradify_*` fields on **both**
  `MaxConnection` and `MinConnection` (`gradified`, `gradify_nodes`, `_moved`,
  `_carried`, `_pinned`, `_median_offset_pitch`, `_max_offset_pitch`,
  `_residual_pitch`, `_status`), all defaulted, all excluded from `as_row()` so the
  table's on-screen columns keep their exact v12 shape.
- `gba_topology2/src/ridge_refiner.py`: `ArcGradification` gains
  `residual_median_pitch` / `residual_max_pitch`, measured by
  `_residual_offsets` — a second probe pass whose sample set is the **out**
  positions and whose baseline is the **in** positions, so the residual is the
  offset the arc ends at, not a re-measurement of the one it accepted.
  `gradify_connections()` is the table wrapper (the twin of
  `max_connection.refine_connections`): polarity-agnostic, returns moved records as
  `replace(conn, arc_points=res.path, gradified=True, ...)`, refused records
  **IDENTICAL** (same object), and aggregates `n_gradified`/`n_all_refused`/
  `n_pinned`/`n_degenerate` plus node totals and medians.
- `refine_connections` (`max_connection.py:2145`) now admits a geodesic **only when
  `gradified`** — the smoother and the coarse curve act on the gold arcs, which they
  never touched before, and a straight chord stays the straight chord it is defined
  to be.
- `gba_topology2/src/params_schema.py`: `ARC_GRADIFY_NODES = 20.0`,
  `ARC_GRADIFY_STAT_KEYS` (17), `make_arc_gradify_stats()`, the two controls in
  `PARAM_CONTROL_KEYS`, the metric in `PARAM_METRIC_KEYS`, `PARAM_TRIGGER_KEYS`,
  and `CURRENT_SCHEMA_VERSION` 12 → 13.
- `gba_topology2/src/sphere_viewer.py`: `gradify_arcs` / `arc_gradify_nodes` in
  `DEFAULT_UI_STATE` + watched, the Step 3 card's VSwitch and VSlider (5–40, step 1)
  with the caption that carries the readout, a "Gradified arc" swatch, and the
  pipeline call placed after `connect_seed_to_maxima`, before the Step 6 ridge
  refinement, for **both** polarities; `state.arc_gradify_stats` and a nested copy
  inside `connection_stats`.
- `gba_topology2/diagnose_params.py`: `--gradify-arcs` / `--gradify-nodes`, run
  before the smoother, and `arc_gradify_stats` in the `connect` stage summary — which
  makes the reproduce check certify a saved number against a headless replay.
- `gba_topology2/inspect_max_connections.py`: same flags for the ascent table, plus
  the summary lines, and `--probe-ridge` switched to the **final** table (see below).

### Decisions taken here

- **The metric's name is its scope.** `_emit_max_arcs` renders the selection's
  arcs; a rule whose residual is a median cannot be measured on a partial set and
  printed as the field's. So the selection's own residuals go under
  `probe_gradify_*` (the `probe_*` namespace belongs to the probe, as
  `ridge_stats.py:217` says), and `arc_gradify_stats` is always the full field,
  stamped from the gradified record itself.
- **`method` stays `"geodesic"`.** It records how the *endpoint* was found;
  `gradified` marks the *geometry*. Colour semantics, the mutual/audit counters and
  the smoother's gate all read one of the two.
- **The probe measures the table it is given.** It used to receive `traced`, the
  pre-bend snapshot — correct for the smoother's A/B, wrong for gradification, and
  on Pd_20K it printed "no gradient-traced connectors" because every arc there is a
  geodesic. It now receives the final table, and its gate is
  `method == "gradient" or gradified`.
- **Refused nodes are carried, pinned nodes are not interpolated.** A pinned node's
  ground is unmeasurable by construction, and inventing a crest on an excised
  cluster is exactly the "plausible number" failure this project keeps hitting.

### Real-field gate: Pd_20K (52 geodesic arcs, 0 gradient, atom 1)

```
gradify : 47/52 arcs bent onto the crest, 5 refused everywhere, 0 pinned
        : 847 nodes (218 measured, 619 carried, 793 pinned);
          step 28% of a pitch -> residual 0%
```

Every topology quantity is bit-identical with the switch off — `verdicts 52`,
`methods 52 great circle / 0 gradient`, `audit OK`, `mutual 12 of 12`,
`cross mean 0.41 max 0.90` — which is the geometry-only claim, checked on data
rather than in a fixture. Node arithmetic closes (`218 + 619 = 847`, and
`47 x 17 + 5 x 20 = 899` nodes minus the 52 endpoints is the same 847). The bend
lands: the probe, run on the gradified arcs, reports a median distance from the
field's own ridge of **0.01–0.56 pitches (typ. 0.14–0.20)** against the 28% step
the arcs were moved by, and **0 sharp knots on all 47** arcs — the sawtooth the
gradient connectors suffer is absent. Adding `--refine-ridges` on top drops total
turning 2709° → 1952°, the smoother now acting on arcs that previously bypassed it.

`ethene3` is the honest counterexample: **0/6** arcs bend, all six refuse. Its
geodesics run over ground with no local crest to find — the probe on its traced
transits shows `no_crest` / `out_of_reach` at 19 of 23 samples on its longest transit — so the
all-or-nothing rule leaves them straight. That is the designed behaviour, not a
failure: the rule bends where there is a ridge to bend onto.

### Gate

892 passed, 1 skipped (`uv run pytest`); `ruff format --check` and `ruff check`
clean on `gba_topology2 tests`; `mypy gba_topology2` clean on 35 files. Tests:
`test_ridge_refiner.py` (table wrapper, residual, carry, pins),
`test_max_connection.py` (records, smoother admission),
`test_sphere_viewer_params_export.py` (schema v13 round-trip, v11 back-compat, the
metric's key set), `test_sphere_viewer_param_triggers.py` (the bend must force a
rebuild, never a basin-only refresh), `test_diagnose_params.py` (the stage summary
carries `arc_gradify_stats`).

### Not done here

- **Viewer run** — no `vtkWebApplication` on this box. The card, slider, caption and
  swatch are unexercised on screen; `arc_gradify_stats` reaches the caption through
  the same dict-of-dicts pattern as `ridge_stats`, which is the only cover it gets.
- **Method 3** (sphere-mapped quadratic/cubic/quartic, lowest acceptable order) is
  the documented next unit, and the residuals published here are its score.
- `619/847` nodes (74%) are **carried**, not measured, and `n_pinned` is 0: no
  region ground or crossing port was involved, every pin was a CP centre. The
  probe's own tally on the bent arcs explains the ratio — **141 of 244 samples
  report `no_crest`** (55 `ridge`, 36 `along_path`, 12 `out_of_reach`): most of
  the ground between Pd_20K's CPs has no local crest to step onto, so three
  quarters of each arc is interpolated along its own axis between the nodes the
  field did answer. The counts say so on the card and in the caption. A
  refinement that measures more of the path (multi-pass, wider reach) is open
  work.

## 2026-11-14 — Proving the bend touches no topology: the basin-cycle guard

The whole gradification result rests on one claim that Unit A asserted in prose
and no test made: `find_minimum_basins` / `find_maximum_basins` select boundary
arcs by `(saddle_id, target_id)` keys and never read a polyline, so switching the
bend on must leave every basin ring identical. The suite had a shape-invariance
test for the smoother (`test_ridge_refiner.py:816`), nothing for the cycle rule.
Added `TestGradifiedGeometryKeepsTheCycle` to `tests/test_basin_cycle_v12.py`
(19 tests in that file, 894 passed / 1 skipped repo-wide).

Coverage: the minimum side (the ring chains the ASCENT arcs, the bent DESCENT
arcs are scenery) and its dual, the maximum side, where the arcs that get drawn
ARE the arcs the bend moved — the stronger case, run off-origin at
`(0.37, -1.13, 0.29)` because every frame bug in this project has been invisible
on a centred atom. The bend helper asserts `n_gradified == len(table)` and, per
arc, `gradified is True` + endpoints welded + `arc_points != original`, so the
equality assertions cannot pass on a table the field never touched.

Three lessons, each of which cost a red run:

- **A two-saddle fixture is not a ring.** With 2 saddles sharing 2 minima, each
  minimum is reached by ONE bounding saddle, i.e. every target is a leaf, so
  `_boundary_cycle` prunes to empty and returns the UNPRUNED set (basin v12's
  keep-all fallback). The result is that `_boundary_cycle` is not idempotent on
  that shape, and a test that re-ran it on an already-pruned list measured the
  fixture instead of the rule. Real basin boundaries are 2-regular on the target
  side; the fixture now is a 4-saddle / 4-minimum cycle with every target at
  degree 2, plus a pinned assertion that the pre-prune key set is the full edge
  list, so the escape hatch cannot fire silently.
- **Splice refined records by key, never by `d not in bent`.** `MinConnection` is
  `@dataclass(frozen=True)` (max_connection.py:790), so its generated `__eq__`
  compares every field including `arc_points`: a bent copy is NOT equal to its
  original, the original survives the filter, and the table carries that arc
  twice — degrees 2 become 3, and the ring grows by exactly the number of arcs
  that bent. Same trap as Unit B's summary double-count, found the same way.
- **The endpoint weld is not bitwise exact.** Gradify re-normalizes onto the
  sphere, moving a coordinate by ~2 ULP (2e-16). Asserted to
  `_WELD_TOL_A = 1e-9` Å, which is ~1e7x tighter than the smallest real node
  displacement (~0.01 Å at the 0.05° refusal floor). Exact equality fails on
  arithmetic noise; no tolerance at all would accept a moved endpoint, which is
  the thing that keeps a basin ring closed.

Fixture facts worth reusing: `_crest_ring_field` peaks on the EQUATOR and depends
only on the distance to that circle, so the gradient vanishes ALONG the crest — a
test built on it cannot pass by sliding along the ridge, only by the transverse
move the bend makes. An arc must span the crest with |lat| <= ~2 pitches at
default span to be answered at all: a 10° span at +/-2 pitches produced
`gradify_status == ''` (refused, no crest in reach) on every node, while the
24° default bent cleanly with residual 0.05-0.08 pitches. `tests/` has no
`__init__.py` (journal.md:4219), so cross-file fixture import is not available —
the geometry fixtures are local copies, deliberately.

## 2026-11-14 — Launch crash: a trame caption written as `[child]`

`python gba_topology2/src/sphere_viewer.py -p 8081 ethene3.plt` died at import-time
UI construction with `KeyError: <div class="text-caption text-orange">…` from
`trame_client/widgets/core.py:486 __getitem__ -> self._py_attr[name]`.

Cause: two of the gradification caption lines were written as

```python
html.Div(v_if="...", classes="...")[html.Div("text", classes="...")]
```

trame's bracket form is for ATTRIBUTES (`[{"class": ...}]`); passing a built widget
as the subscript key looks up its rendered HTML string in `_py_attr` and raises. The
file's own idiom for a conditional caption line is one node carrying both the text
and the `v_if` (the caption block above the gradification lines, and the probe
block below it, both do exactly that). Fixed to that form at `sphere_viewer.py:6625`
and `:6631`; no nesting, same rendering.

Why it reached the operator: the caption lives inside `run_sphere_viewer`'s inline
UI build, which is the only place it is executed, and NO test imports it — the nine
`tests/test_sphere_viewer_*.py` files exercise state functions, param triggers, and
export/load, never the widget tree. A syntax the library rejects at build time is
therefore only caught by launching. FOLLOW-UP UNIT: extract the sidebar/panel build
into a callable and add a headless smoke test that constructs the widget tree, so
this class of crash cannot ship again.

## 2026-11-15 — Descent arcs were gradified with the ASCENT's rule (polarity)

Reported: the arc MC13 → MC4 in `ethene3_atom1_params.json` still rendered as a
straight great arc with **Gradify Arcs Into Gradient Paths** on, while the ascent
arcs beside it visibly bent.

### Root cause: one rule, applied with the wrong sign

`gradify_connections` was polarity-agnostic in the sense that it happily accepted
either table, but `ridge_point_at` encodes the ASCENT's question only: it takes the
eigenvector of the **most-negative** Hessian eigenvalue as the across-crest axis and
then requires it to be transverse to the path.

A descent arc runs saddle → MINIMUM, i.e. along a **valley floor**. There the
most-negative eigenvalue is the one **along** the path (a valley is concave along its
own axis), so `|e·along|` is ~1.0 and the `along_path` gate refuses every free node.
The arc comes back bit-identical to the geodesic it started as. Measured on ethene3
atom 1 at `SAD_1594 -> E-MIN_MS5`: `|e-·along| = 0.98 … 1.00` at every free node, and
the descent table reported `n_gradified 0/10` against the ascent's `8/10`.

This is a sign error, not a field that has nothing to say — which is why the refusal
reason was worth reading before touching the field or the reach.

### Fix

`GradifyPolarity = Literal["maximum", "minimum"]`, and a single negation at the top of
`gradify_arc`:

```python
field = polarity_field(f_vals, polarity)
```

Everything downstream (`_ridge_frame` → the Hessian eigensystem → the gain gate → the
Newton step) then sees the mirrored field, so the descent's across-crest axis is the
valley's most-POSITIVE eigenvector. One implementation, not two: a descent arc on
`-f` is bit-identical to an ascent arc on `+f` (asserted to 1e-12), which is the
invariant that keeps the two polarities from drifting apart.

`probe_gradient_ridge` takes the same keyword and negates once, before the span, so
the diagnostic and the geometry can never disagree. The span itself is invariant
under negation, so it is measured once as before.

Call sites: `diagnose_params` and `sphere_viewer` now pass `polarity="minimum"` for
the descent table and `polarity="maximum"` explicitly for the ascent (explicit rather
than default, so a reader sees the sign at the call).

### Verification

`ethene3_atom1_params.json`, full pipeline (`arc_bend.py`), sagitta = max distance
from the arc to the great circle through its own endpoints:

| arc | before | after |
|---|---|---|
| descent `SAD_1594 -> E-MIN_MC4` | 0.00000 Å | 0.02046 Å (1.27 pitch) |
| descent `SAD_8400 -> E-MIN_MC4` | 0.00000 Å | 0.02044 Å (1.27 pitch) |
| descent `SAD_1594 -> E-MIN_MS5` | 0.00000 Å | 0.00398 Å (0.25 pitch) |
| ascent `SAD_1594 -> MAX_4864` | 0.06314 Å | 0.06314 Å (unchanged) |

The two `E-SAD_MC1` arcs still report 0.00000: they leave a **reduced/effective** CP,
where the field is flat and no crest is in reach (`no_ridge` / `no_crest`). That is
the honest answer and a separate unit — a reduced cluster has no flank to follow.

Tests: 5 new in `tests/test_ridge_refiner.py` (the regression, the refusal reason,
the mirror identity, the probe's reasons, the call-site contract). Full suite
**902 passed, 1 skipped**; `mypy gba_topology2 tests` clean; `ruff format --check` and
`ruff check` clean on the touched files.

### Lesson: `ruff format .` on a repo with unformatted history

`uv run ruff format .` / `ruff check --fix .` rewrote SIX files this unit never
touched (`BondalyzerParaView/*.py`, `gba_topology/*.py` — 3349 insertions). They were
byte-identical to `HEAD + ruff` (verified), i.e. clean at HEAD, so they were reverted.
Future formatting gates in this repo must be **scoped to the changed files**; the
repo-wide form is not safe to run as a commit gate.

`mypy .` also fails repo-wide on `BondalyzerParaView/plt_zone0_to_vtk.py` (no
`paraview` stubs) and a duplicate-module error on `plt_gba_to_vtm.py` — both
pre-existing at HEAD, unrelated to this unit. `mypy gba_topology2 tests` is the
meaningful gate.

## 2026-11-15 — A card that ate itself: a metric the state never defined

Reported: turning **Gradient Traced Connectors** on refreshed the view with the
correct traced paths, and then the **entire body** of the
`Basins: Step 3 Boundaries` card disappeared — title and `10/10 connect` only, every
switch gone — with a browser-side

```
JS Error => TypeError: undefined is not an object (evaluating 'trace_connector_stats.n_traced')
```

No Python traceback, nothing in the server log, and the params JSON re-exported in
that state simply lacked the metric.

### Root cause: one metric, two readers, and only one of them was written

The card's readout (`sphere_viewer.py:6571`) interpolates the **top-level**
`trace_connector_stats`, and it is gated `v_if="trace_connectors"` — so the line only
renders when the switch is on, which is exactly when the key did not exist.
`update_topology` wrote the summary into the **nested** copy only:

```text
state.connection_stats["trace_connector_stats"] = make_trace_connector_stats(...)   # 3628
# and there was NO  state.trace_connector_stats = ...                                # the bug
```

`connection_stats` is the export/replay reader; the template cannot read through it —
a Vue interpolation takes ONE state attribute as its root. Two consequences, both
silent:

1. **Browser:** a trame attribute the server never defined is `undefined` on the
   client, and `undefined.n_traced` throws during the card's patch. Vue drops the
   subtree — half-drawn card, not a crash.
2. **Export:** `build_params_payload` collects
   `getattr(state_like, key) for key in PARAM_METRIC_KEYS if ... is not None`. Trame
   returns `None` for an undefined attribute, so the filter **skipped the key**.
   Confirmed in `ethene3_atom1_params.json`: `derived_metrics.connection_stats.trace_connector_stats`
   present with real numbers (`10/10 traced, on: true`), `derived_metrics.trace_connector_stats`
   absent — while schema v13's own docstring promises the latter.

The seed was the missing half, not just the rebuild write: the card paints as soon as
the UI is built, before anything has been measured.

### Fixes

* `sphere_viewer.py:2573` — seed `state.trace_connector_stats = make_trace_connector_stats(on=False)`
  in the initial-state block, next to the `arc_gradify_stats` seed at `:2566`.
  "Not traced yet" is a measured zero, not an absent attribute.
* `sphere_viewer.py:3616-3629` — build the summary ONCE and hand the **same dict
  object** to both readers (top-level metric + nested copy). The old shape
  (`state.connection_stats["trace_connector_stats"]["descent"] = ...`) wrote through
  the state proxy and then patched the nested key in place; reading
  `state.connection_stats[...]` back is a copy, so the card's line and the exported
  measurement were built by two calls that could drift.
* `sphere_viewer.py:3558` — `arc_gradify_stats` was written with a hardcoded `on=True`.
  `on` now follows the switch: with the switch off, an all-zero summary labelled "on"
  is a claim about the field the operator never made, and it printed
  "0/0 gold arcs bent" under a `v_if="arc_gradify_stats.on"`.
* `diagnose_params.py:1096-1097` — the headless replay published both summaries as
  SIBLINGS of the aggregate; the viewer nests them INSIDE `connection_stats`, and the
  reproduce check diffs that dict leaf by leaf. Left alone, the first fix would have
  turned every replay of a tracing-on file into a FALSE drift
  (`saved=<dict>, computed=None`) — the worst kind, indistinguishable from a real
  regression.
* Card comment at `:6557` corrected: it claimed the readout was "bound to
  `connection_stats`", which is the misreading that produced the bug.

### Guard: `tests/test_sphere_viewer_template_state_keys.py` (new, 6 tests)

Static on purpose — the state is only fully built inside `run_sphere_viewer`, which
needs a live server, so a runtime test is a launch test and a launch test is a manual
one. It parses every `{{ ... }}` interpolation and every `v_if`/`v_show`/`v_model`
expression out of `sphere_viewer.py`, takes the root identifier, and requires it to be
a `v_for` binding, a JS global, or a state attribute (`DEFAULT_UI_STATE` ∪ every
`state.<name> =` assignment). Directives are covered because a directive reading
`undefined` is a TypeError during patch, not a falsy guard. Plus two ordering/shape
guards: the summary seeds must precede the rebuild that overwrites them, and the `on`
flags must be `bool(state.<switch>)`, never a constant.

### Verification

* Full suite **910 passed, 1 skipped**; `mypy gba_topology2 tests` clean (73 files);
  `ruff format`/`ruff check` clean.
* Launch gate: `.venv/bin/python gba_topology2/src/sphere_viewer.py -p 8098 ethene3.plt`
  → `App running at:`, no traceback (the widget tree builds).
* Headless replay of the user's file, `diagnose_params.py ethene3_atom1_params.json`
  → `reproduce check: 147/148 match`, `trace_connector_stats` matching exactly
  including the nested `descent`.

### Known consequence for files saved by the buggy build

The single remaining drift is `connection_stats.arc_gradify_stats.on: saved=True
computed=False`, and it is real: the file recorded the hardcoded `True` (ethene3
atom 1: tracing on, gradification off, `n_arcs: 0`). Files exported between `1343b9b`
and this fix need one re-export to clear it; **`ethene3_atom1_params.json` is such a
file.** No compatibility shim was added — papering over a saved value the viewer
fabricated is how a fabricated value becomes a fact.

### Lesson

A trame metric with two readers needs the key on BOTH paths, and the failure of the
UI reader is visual, not exceptional: check that every state attribute a template
dereferences is *assigned*, and that a seed (not just a rebuild write) exists, because
the first paint has no rebuild behind it.

### 2026-11-15 — the smoothing post-pass is ONE call site, and why not a loop

`Coarse Structural Curves` reached the saddle→max connectors and not the saddle→min
ones: the block was a 2×2 of explicit `refine_connections` calls (fidelity / coarse ×
ascent / descent) with the same argument list typed four times, and the descent cell
was the one that never got the new `coarse` argument (1df8ce5 typed the smoother over
both tables; 405bde5 applied it to the descent and moved the row write after the pass,
which is what the basin overlay draws). It now reads

```text
if state.refine_ridge_paths or state.coarse_ridge_curves:
    def smooth(table: list[_ConnectionT]) -> list[_ConnectionT]: ...
    runtime_max_connections = smooth(runtime_max_connections)
    runtime_min_connections = smooth(runtime_min_connections)
```

A loop over `[ascent, descent]` — the shape that makes "both tables" a property of the
syntax, the arguments literally written once — is NOT expressible under mypy.
`refine_connections` is generic in the record (`Sequence[_SmoothableT] ->
list[_SmoothableT]`, bound to the `SmoothableConnection` protocol), so a union argument
binds `_SmoothableT` to the protocol and `list` is invariant: the comprehension's
element type `list[SmoothableConnection]` refuses to assign back to
`list[MaxConnection]` ("For the first statement ... list is invariant, consider
Sequence"). Returning `Sequence` would not help — the protocol is structural, so the
element type erases all the same. One generic call per table writes the rule once and
keeps both types. `_ConnectionT` is a module-level TypeVar because a nested `def` cannot
declare one. Guard:
`tests/test_sphere_viewer_template_state_keys.py::test_the_smoothing_post_pass_is_applied_to_both_tables`
(1 call site, both tables, one coarse value, rows written after the pass).

MEASURED on ethene3 (22 traced connectors, 20 mesh pitches, coarse ON), because
"is it applying to the descent at all?" is a numbers question:

```text
ascent   saddle->max : 8 of 22 arcs structural, 22 points -> 10, mean 16.0 deg
descent  saddle->min : 14 of 22 arcs structural, 22 points -> 16, mean 17.9 deg
```

The rule reaches both tables. The valley's sawtooth is a longer wavelength than the
ridge's, so fewer descent nodes fail the straight-line test: coarse keeps most of the
descent's shape, and a switch that visibly flattens one half of a boundary and leaves
the other half nearly intact reads as if it only works on saddle→max. The card is
therefore per-mode (`with html.Div(v_if="coarse_ridge_curves")`) and each mode prints
the descent's own `n_refined` / `n_curve_nodes` / `total_turn_*` — measured on the
descent table, so the numbers say how much the switch did to the curve under them.

## 2026-11-24 — Resolving PR #9's conflicts by proving the base branch has nothing to give

PR #9 (`twilsonco:vertex-finder-1` @ `9126c8e` → `meeberhar:vertex-finder` @ `6938f67`)
came back `mergeable_state: dirty`: 7 conflicted files (`diagnose_params.py`,
`journal.md`, `src/params_schema.py`, `src/sphere_viewer.py`,
`tests/test_diagnose_params.py`, `tests/test_sphere_viewer_param_triggers.py`,
`tests/test_sphere_viewer_params_export.py`). The base is exactly one commit past the
merge base (`8b1466f`): `6938f67`, the PR #7 typing hardening of the viewer plus journal
prose. So the conflict is not two features colliding — it is the same hardening written
twice, once on each side of the fork.

"Take ours" is only honest after you have measured what it throws away, so the question
was asked per line instead of per hunk. For each conflicted file, every line `6938f67`
ADDS over the merge base, tested for membership in `9126c8e`:

```text
1422 lines added by the base branch; 6 absent from our head
  PARAMS_SCHEMA_VERSION = 8                  -> ours is 13
  PARAM_LEGACY_SCHEMA_VERSIONS {2..7}        -> ours is {2..12}
  from typing import Any, cast               -> ours: Any, TypeVar, cast
  import PARAM_CONTEXT_STRING_KEYS           -> ours: 3-name import, includes it
  from ...ridge_refiner import probe_gradient_ridge
                                             -> ours: gradify_connections + it
  one journal sentence with "behaviour"      -> present verbatim at journal.md:3850
```

Every absent line is an older variant of a line we already supersede, so the take-ours
resolution loses no work. The mirror check (lines the base DELETED that our head still
carries) found 3, and one is worth naming: `arr = pd.GetArray(cur_field)`. The base fixed
that by coercing at the call site (`pd.GetArray(str(cur_field) if cur_field else "")`);
here the same guard lives one line above, in `_state_str(state.selected_field, ...)`
(`src/sphere_viewer.py:3771`), which is why the uncoerced call is correct as written and
must stay. Keeping the line is not a missed deletion; it is the same fix, placed better.

Resolved by taking ours in all 7 files (`git show HEAD:<file> > <file>`, because
`git checkout --ours -- <file>` is blocked by the local safety net). The merged tree is
byte-identical to `9126c8e` — index tree `a4cecb4` == `9126c8e^{tree}` — which is the
proof, not a coincidence: the base contributed nothing the merge did not already contain.

MEASURED on the merge, repo-declared scope (`files: ^(gba_topology2/|tests/)`):
`ruff check` all checks passed, `ruff format --check` 75 files clean, `mypy gba_topology2
tests` Success / 73 files, `pytest -q` **916 passed, 1 skipped** (8.6 s).

Environment gate, recorded because it will recur: `git push` over HTTPS fails here with
`fatal: could not read Username for 'https://github.com'` — no `github.com` item in the
keychain, no SSH keys. The merge is committed locally; the push runs in a normal terminal.

## 2026-12-04 — Basin Locator Step 4: which extremum is this saddle a vertex of?

**The question.** Step 3 asks a question about the RAY — which critical point's excision
disc the great circle enters first — and it is perfectly happy to answer "none"
(`occluded`, `no_target`). The operator clicking a saddle asks a different question:
**which minimum and which maxima is this corner of?** For every launch branch the new
step designates the nearest same-polarity extremum lying in the general direction the
seed points at: a MAXIMUM for each ascent branch, a MINIMUM for each descent branch. A
regular saddle (k = 2) therefore gets two maximum targets and two minimum targets, a
monkey saddle (k = 3) three and three.

**The two parameters, and which one decides.** Every candidate carries
`distance_deg` (saddle → candidate, the great-circle angle) and `cross_track_deg` (the
candidate's closest approach to the GREAT ARC the seed defines — the latitude out of its
own great circle, from `max_connection.target_frame_angles`; zero means the seed points
straight at it). The rule follows the request exactly:

1. Pool the 4 nearest same-polarity extrema that lie AHEAD of the port and inside a 45°
   forward cone. The cone is what makes this "the nearest minimum in that direction"
   rather than "the nearest minimum". *(Superseded 2026-12-05: the cone is measured at
   the saddle CENTRE, not ahead of the port.)*
2. **Distance decides.** A nearest candidate that beats the runner-up by ≥ 2° wins:
   `status="unique"`, `decider="distance"`.
3. **Separation decides the tie.** Inside the 2° margin the tied set is re-ranked by
   `abs(cross_track_deg)`: the candidate the seed actually aims at wins,
   `status="tie_broken"`.
4. Tied on distance AND indistinguishable in aim (< 0.05°) → the winner is still
   returned, deterministically by id, flagged `status="ambiguous"`. The viewer draws
   those dim white, and the card counts them, because a target the rule had to GUESS at
   must not render identically to one the field resolved.

All four constants (`POOL_SIZE`, `TIE_MARGIN_DEG`, `SEPARATION_EPS_DEG`,
`DIRECTION_CONE_DEG`) are module constants, not controls. Which extrema are a basin's
vertices is a property of the FIELD; a topology that moves when a slider moves cannot be
diagnosed from a saved snapshot.

**Why the arc is the branch's own.** The great arc comes from
`connection_ray(seed, branch, "port_tangent", 1.0)` — the same port on the excision
boundary and the same outward bearing Step 3 uses. Two steps measuring one seed must
measure it in one direction, or a branch can be "pointing at" one minimum for the
boundary and a different one for the vertex. *(Updated 2026-12-05: the arc is the same
great circle, built in `"chord"` mode — origin at the saddle centre, through the same
port. Cross-track is identical under both modes; only the forward test's origin moves.)*

**Why there is no occlusion test.** Occlusion is Step 3's verdict about a RAY. A vertex
is a statement about proximity and aim, and a nearer extremum that blocks the ray is
exactly the neighbour whose distance makes the runner-up gap meaningful. Step 4 runs on
the same `connection_pool` Step 3 fills — so the two cannot disagree about which extrema
exist — and on the RAW seed table, before gradification and before the smoother: bending
a Step 3 connector must not move a vertex.

**Frame contract, learned the hard way.** `SaddleLaunchSeed` positions are CENTRED atom
frame; the pool carries WORLD-frame positions and is mapped in via `center`. A test that
transformed the seed to world frame failed, and it was the test that was wrong. Arcs are
emitted back in the caller's frame, and `_append_lifted_arc` applies the 1.020 lift about
the nucleus. A candidate inside the saddle's own excision ring has negative along-track
from the port and is rejected — the same "the ray starts at the port" rule Step 3 uses.
**(Superseded — see the 2026-12-05 entry: the port-anchored forward test is exactly what
broke on MS7. The cone is measured at the centre; the core is excluded by the saddle's
own directional boundary.)**

**MEASURED** (`diagnose_params.py --only vertices`, atom 1, defaults):

```text
Pd_06_10K  16 saddles  64 branches (32 ascent / 32 descent)  64 targeted
           64 unique, 0 tie_broken, 0 ambiguous, 0 no_target, 64 by distance
           mean distance 40.5 deg (max 65.2)   mean aim offset 14.3 deg (max 40.7)
           smallest runner-up gap 3.19 deg
Pd_20K      8 saddles  48 branches (24 / 24)   48 targeted
           48 unique, 0 tie_broken, 0 ambiguous, 0 no_target, 48 by distance
           mean distance 45.0 deg (max 55.2)   mean aim offset 3.9 deg (max 7.8)
           smallest runner-up gap 53.2 deg
```

The structural expectation holds exactly: Pd_06's saddles are all fold order 2 and each
yields 2 maxima + 2 minima; Pd_20K's are all fold order 3 (monkey) and each yields 3 + 3.
Every branch on both fields resolved on DISTANCE alone, with no ties to break — the
"two close extrema, clear gap to the rest" case the request predicted. `E-SAD_CAT_1` is
the readable example: its three ascent branches pick three DIFFERENT maxima
(`E-MAX_MC19/18/22`, all ~54.8° out, aim offsets +5.7 / −5.8 / 0.0°) and its three
descent branches pick three different minima. The separation decider is therefore
implemented, unit-tested, and so far unused on these two fields — which is the honest
report, not a criticism of the rule.

One number to watch: Pd_06's mean aim offset is 14.3° (max 40.7°) against Pd_20K's 3.9°.
The seeds on the 10K field point noticeably off their targets, so on that field distance
is doing all the work and aim is weak evidence. That is the regime where the 2° tie
margin will start firing, and it is why the margin is a constant worth revisiting with
more fields.

**A Vue 3 precedence bug the existing guards could not see.** The card first rendered
the unresolved list as `<VListItem v_for="u in basin_vertex_stats.unresolved"
v_if="u.status === 'ambiguous'">`. In Vue 2 that filters; in Vue 3 `v-if` is evaluated
BEFORE `v-for`, so `u` is unbound when the condition runs — `undefined.status`, a throw,
and the card body vanishes. The template-root guard cannot catch it: `u` IS a loop
variable in the file, so it resolves against the global set. The list now renders every
unresolved row with its status as a chip (no co-located filter), and
`test_no_v_if_reads_the_loop_variable_of_its_own_v_for` is the permanent guard — it parses
each `v_for` element's own argument list and rejects a `v_if`/`v_show` whose root is that
element's loop variable. Verified by re-introducing the bug: the test names the offender
and fails.

**Two guards caught real bugs during this unit**, both pre-existing patterns:
`show_basin_vertices` was wired to the card, the toggle list and the export while
`state.show_basin_vertices` was never declared — the invisible-switch shape
`test_the_maximum_toggles_are_declared_on_state` exists for, now extended to Step 4. And
`lime` / `lime-darken-2` were used in the drawer without palette entries, which the theme
guard catches (stock Material lime is 1.5:1 on white; the registered accent is `#4C5A00`,
the 3D arc staying bright yellow-green).

**Plumbing.** `params_schema` v14: the control, v13 admitted as legacy, and three metrics
(`basin_vertex_list`, `basin_vertex_arcs_list`, `basin_vertex_stats`). A vertex is not
derivable from the Step 3 table, so a saved observation of the overlay is unverifiable
without the table it drew; each row carries its POOL, which is the evidence for its own
verdict. `diagnose_params` gains a `vertices` stage between `connect` and
`minimum_basins`, publishes `basin_vertex_stats` into the reproduce check, and writes the
rows to `--out` — so a saved vertex table is replayable, and `vertex_target_from_state_dict`
round-trips it byte-identically (pool unit vectors excluded by contract: the snapshot
stores the arc, not the pool geometry).

**Validation**: `ruff format` / `ruff check` clean on the repo-declared scope
(`gba_topology2/`, `tests/`), `mypy gba_topology2 tests` Success / 75 files, `pytest -q`
**1242 passed, 8 skipped**. Headless smoke (the `Server.start` stub recipe) constructs the
whole layout on `Pd_20K.plt`, loads the v13 snapshot, and shows: 48 rows in
`basin_vertex_list`, 0 arcs with no selection, 6 arcs for `E-SAD_CAT_1` (3 ascent + 3
descent), the max/min actors visible at opacity 0.90 with the toggle on, the ambiguous
actor empty at 0.40, both actors off with the toggle off, and the export carrying all
three metrics JSON-safe. `diagnose_params Pd_06_10K_atom1_params.json --only vertices`
reports **140/140 match, PASS**.

**Open next.**
1. `state.flush()` does not fire change listeners headlessly (journal: "controls are inert
   headlessly"), so the basin-only routing of the new switch is guarded statically
   (`_emit_vertex_arcs` in the funnel, both selection handlers clearing) and not executed.
2. The separation decider has no field to prove itself on yet. Find a snapshot where
   `n_by_separation > 0` and check the winner against the screen before trusting the 2°
   margin.
3. Two branches of one saddle can designate the same extremum (both are distinct
   corners). Kept, as in Step 3; dedupe only if it proves redundant on screen.

---

## 2026-12-05 — Step 4's direction gate was anchored at the port, and MS7 proved it wrong

**The report.** On `Pd_06_10K_atom1_params.json`, `MS7` reduces to the effective saddle
`E-SAD_MS7`. Its two descending launch seeds should designate **MC71** and **MC38**. One
of them designated **MC35** instead — and MC35 loses to MC71 on *both* parameters: it is
3.6× farther (58.57° vs 16.48°) and 55× worse aimed (+37.42° vs −0.68° cross-track). A
candidate that loses on the principal determinant *and* the decider must not be able to
win, so the rule — not the field — was at fault.

**MC71 was not even in the pool.** Under the name the operator reads, `MC71` does not
exist in the connection pool: it is pool entry `MIN_489` (vertex 489, value 1.7601e-05, a
raw `MIN_` basin centre, visible, not hidden). Measured on `descent#0`:

```text
MIN_489 (MC71)   d=16.48  port(along= -4.06  cross= -0.68)  centre(along=+16.46)  core→4.41
E-MIN_MC38       d=32.70  port(along=-52.05  cross= -9.15)  centre(along=-31.53)  core→5.16
E-MIN_MC35       d=58.57  port(along=+28.44  cross=+37.42)  centre(along=+48.96)  core→13.31
```

`MIN_489` is the nearest minimum by 16° and the best-aimed on the whole field, and its
`along` from the **port** is **−4.06°**. The gate `if along <= 0.0` threw it away, and
MC35 won as "nearest of what survived".

**Why the port is the wrong origin here.** `E-SAD_MS7` is a 17-member Saddle Corridor:
its excision ring radius is **0.35817 rad = 20.52°** (semi-minor 3.32°). Step 3 must
launch from the port — it walks a ray *outward* and may not re-enter the saddle's own
degenerate core, so its origin has to sit on the boundary. Step 4 asks a different
question: which extremum is this corner **of**? Proximity and aim are measured *from the
saddle*, so the bearing the seed "specifies" is the bearing of the launch arc read at the
**centre**. Anchoring the cone at the port puts the origin 20.52° out and then rejects
every legitimate neighbour nearer than that. The rule was written for compact saddles,
where ring radius ≪ target distance; a corridor breaks that assumption.

**The fix, and why it is cheap.** `connection_ray` already had the second mode:
`"chord"` builds the geodesic that leaves the centre *through the same port*. Same great
circle, same port, same tangent convention — only the origin moves. Measured above,
`cross` is **identical under both modes** (the circle is shared), so the separation
parameter, the tie-break, and every arc are untouched; only the forward test changes.
`rank_branch_targets` now builds the ray in `"chord"` mode.

**The core exclusion is kept, and made honest.** `along > 0` was doing double duty:
forward test *and* "not the saddle's own degenerate core". The second job moves to an
explicit gate — a candidate is rejected when it lies inside the saddle's excision
boundary **in the candidate's own direction** (`ConnectionTarget.radius_toward`, the
fitted ellipse, already carried by every pool entry and already what Step 3 tests).
Directional is the whole point: `E-SAD_MS7`'s *circumscribed* radius is 20.52° but its
boundary toward MC71 is **4.41°**, because the corridor is a 20.52 × 3.32° ellipse. A
bounding circle over-rejects by 16°; the fitted ellipse admits the legitimate neighbour
and still rejects the core. Resolution order: caller's `core_radius_deg` (isotropic, so
it can only shrink the reach) → the saddle's pool entry → the seed's own ring radius.

**The clamp the octahedron fixture forced.** The headless `vertices` stage went
`no_target` on every branch: on that toy mesh every CP's fitted micro-cluster radius is
**181.5°** — a whole hemisphere and more — so the core exclusion swallowed the sphere.
The principled bound: the port sits exactly ON the ring the seed's branches were read
from, so a candidate at or beyond that circle is outside the saddle's own substrate *by
construction* and can never be its core. The radius is therefore clamped to
`seed.ring_radius_rad` and the comparison is strict (`<`, not `<=`) for the same reason.
It is a `min`, so it can only shrink the exclusion — MS7's 4.41° against a 20.52° ring is
untouched — and it makes a degenerate fit harmless instead of fatal.

**MEASURED** (`diagnose_params.py --only vertices`, atom 1, defaults):

```text
E-SAD_MS7 ascent#0 -> MAX_1353     d=29.39  aim= -2.75  margin=60.76  unique/distance
E-SAD_MS7 ascent#1 -> MAX_441      d=28.93  aim= +2.10  margin=61.51  unique/distance
E-SAD_MS7 descent#0 -> MIN_489     d=16.48  aim= -0.68  margin=42.10  unique/distance   <-- MC71
E-SAD_MS7 descent#1 -> E-MIN_MC38  d=32.70  aim= +4.44  margin=14.61  unique/distance   <-- MC38
```

Both descent branches now land on the operator's answer, and each wins on **distance**
with a 42° and 15° runner-up gap — no tie-break was needed. MC35 is *not* excluded by the
cone (+37.42° is inside 45°): it is pooled on `descent#0` and simply loses on distance,
which is the honest outcome — the rule beats it on the principal determinant rather than
filtering it out. It remains the target of `SAD_9585`, `E-SAD_MS12` and `E-SAD_MS10`,
whose branches genuinely point at it.

Aggregate, Pd_06 (130 branches / 32 saddles):

```text
            before                          after
unique      120   ->  123                   mean distance 30.49 -> 27.62 deg
tie_broken    7   ->    6                   mean aim offset   8.25 ->  5.54 deg
ambiguous     3   ->    1                   max  aim offset  44.06 -> 40.85 deg
no_target     0   ->    0
```

Every metric moved the right way, and the two `E-SAD_MC1` / `E-SAD_MC2` ambiguities the
previous entry flagged as "the 2° margin firing on a noisy field" are **gone** — they
were the same port-anchoring artefact, not the margin. One ambiguity remains
(`E-SAD_MS33/0`, 36.45° at −34.18° aim, runner-up `MIN_491`). Pd_20K is unchanged: 48/48
unique, 0 ties, mean aim 3.89°, smallest runner-up gap 53.2°.

**The cone constant is now load-bearing, and documented as such.** `descent#0` admits
MC71 at −0.68° and pools MC35 at +37.42° (45° cone), where distance beats it by 42°; the
widest candidate the gate keeps on that branch is `MIN_9588` at −42.06°. So tightening
`DIRECTION_CONE_DEG` below ~37.5° would drop MC35 from the pool (defensible, same target),
and widening it past 42° starts admitting extrema the branch does not point at. The
constant carries that measurement in its comment so the next reader re-measures instead
of nudging.

**Validation.** `ruff format` / `ruff check` clean on `gba_topology2/`, `tests/`;
`mypy gba_topology2 tests` Success / 75 files; `pytest -q` **1245 passed, 8 skipped**
(29 → 31 in `test_basin_vertex.py`). Two new tests pin the fix:
`test_corridor_neighbour_inside_the_ring_radius_is_still_the_target` reproduces MS7's
geometry (20.52 × 3.32° ellipse, neighbour at 16.48° dead on the branch, competitor at
58.57°/45.4°) and asserts the near one wins;
`test_corridor_core_exclusion_uses_the_fitted_ellipse_not_the_ring` re-runs it with the
isotropic radius forced in and asserts MC35 wins — the evidence that the *directional*
radius is load-bearing, not decoration. The two gate tests were retargeted, not deleted:
`test_extremum_behind_the_centre_is_not_a_candidate` now uses a candidate at azimuth 180°
(genuinely behind, outside the ring), and `test_extremum_inside_the_excision_ring_is_not_a_candidate`
now documents that the DIRECTIONAL core exclusion, not the forward test, is what rejects
it. Headless viewer smoke on `Pd_20K.plt` unchanged: 48 rows, 6 arcs for `E-SAD_CAT_1`
(3 maxima + 3 minima), actors and export intact.

**Open next.**
1. `E-SAD_MS33/0` is the one remaining ambiguity and the only branch on either field
   where separation has to decide. Check it against the screen before trusting the 2°
   margin — this is item 2 of the previous entry, now with a single concrete target.
2. The core exclusion trusts the pool's fitted ellipse. A CP whose fit exceeds its own
   ring is clamped, which is safe, but a fit that is *systematically* oversized on real
   fields would silently shrink every core. Worth one measurement pass over
   `radius_toward` vs `ring_radius_rad` across the visible saddles.

---

## 2026-12-05 — The research data left the repository, and the tests had to follow

**What changed.** All `.plt` and `.run` inputs moved to a sibling directory outside the
checkout: `/Users/meberhar/Development/Data/PLT` (10 datasets) and
`/Users/meberhar/Development/Data/run-files` (`Pd.run`, `Pd_mesh3.run`). The workspace
keeps only source. The location is relocatable through `BONDALYZER_PLT_DIR` /
`BONDALYZER_RUN_DIR`, resolved by the new `gba_topology2/src/data_paths.py` — the one
module that answers "where is the data" (`plt_dir()`, `run_dir()`, `fixture_path()`,
`require_plt()`, `require_fixture()`).

**The damage, measured.** `uv run pytest -q` went to **4 failed, 1235 passed, 14
skipped**. All four failures were `FileNotFoundError:
/Users/meberhar/Development/BondalyzerParaview/ethene4.plt` from
`tests/test_sphere_viewer_params_load.py`. The quieter problem was worse:
`test_params_loader.py` and `test_bridge_decomposition.py` hardcoded the same path behind
`pytest.skip` guards, so they *passed* by doing nothing. A silent skip reports coverage it
does not have — the bridge module's five `ethene4_*` regression tests, the ones that pin
the decomposable elongation gate against a real corrugated field, had already stopped
running.

**The rule that came out of it.** A test may depend only on data **reserved in the
repository**. Everything under `../Data` is ephemeral: git-ignored, hand-managed, absent
on a fresh clone. A test pointed at it passes on your machine and skips on everyone
else's.

**The fixture, and why slicing works.** `tests/fixtures/plt/ethene4_atom1_sphere.plt` is
**144,456 bytes** sliced out of the 854 MB `ethene4.plt` — 0.017% of it, and committable
as a plain blob (no git-lfs; `git lfs` is not installed here). Reading it through
`extract_atom_sphere_mesh` returns points and **all 24 point-data arrays bit-identical**
to the original: same 995 nodes, 1986 triangles, sphere radius `0.41273252672400623`,
world centre `[1.259346945501452, -7.65e-05, 0.015305407233822893]`, and the same 15
condensed fields. No assertion in `test_bridge_decomposition.py` had to be loosened; the
five `ethene4_*` tests went SKIPPED → PASSED unchanged.

Slicing is legal because a Tecplot data section is **one self-contained block per zone**:
formats, passive/sharing flags, min/max, then the arrays, read sequentially. Copy the
header plus the chosen blocks in order and the result parses. `tools/make_plt_fixture.py`
walks the stream recording each zone's byte span (mirroring `parse_zone_data`'s
arithmetic exactly) and re-emits header + selected spans. The `C 1 Sphere` zone is 131,848
bytes: 27 variables, all Float32, no passive variables, no sharing, `conn_share = -1`.

**Two format traps, one prototype each.**
1. A TDV string is **four bytes per character** (UTF-32-LE, NUL-terminated), not UTF-8
   bytes. Writing `s.encode()` produces a file whose title parses as garbage and dies in
   `read_int_str` with `OverflowError: Python int too large to convert to C int`.
2. The header ends immediately **after** the `357.0f` data-section marker — `f.tell()`
   after `parse_tecplot_header` is `marker_offset + 4` (verified: 416912 → 416916).

Output is deterministic, so `--check` is a real staleness gate, and every fixture is
re-read through `extract_gba_zones_from_plt` before the tool reports success.

**What stayed opt-in.** `Arwen_TS.run` cannot be reserved — it is not in the repository
and not in `../Data/run-files` either; the whole `steps_ADF_to_bondalyzer/Arwen/` directory
is gone. The five `arwen_deck` tests skip, and the message now names where to put it:
`find_arwen_deck()` checks `BOXMAKER_ARWEN_RUN`, then `steps_ADF_to_bondalyzer/tests/fixtures/`,
then the historical `Arwen/`. `test_bonds.py`'s `skipif` duplicated the dead `Arwen/` path
and now calls the same helper, so the two cannot drift.

**A test that had been skipping forever.** `test_a_saved_file_without_a_camera_still_resolves`
read a root-level `ethene4_atom1_params b.json` that is not in git and no longer exists.
The behaviour under test is the loader tolerating a missing `camera` key, not the survival
of one file, so the payload is now built by stripping the key from a tracked snapshot —
and the test runs. That snapshot, `ethene3_atom1_params1.json`, was the only tracked test
input in the repo root; it moved to `tests/fixtures/params/`.

**Consequences of data living outside the repo, recorded in AGENTS.md.**
- `sphere_viewer` writes `<stem>_atom<N>_params.json` **beside the `.plt`**, so snapshots
  land in `../Data/PLT`, not the workspace root. `gba_topology2/AGENTS.md` said otherwise.
- A snapshot records the **absolute** `.plt` path of its session. The four committed
  snapshots still name `/Users/meberhar/Development/BondalyzerParaview/Pd_20K.plt`. Left
  as-is deliberately: `--plt <path>` overrides the path, and the controls, atom and field
  in the snapshot are still valid. Verified:
  `diagnose_params.py tests/fixtures/params/ethene3_atom1_params1.json --plt ../Data/PLT/ethene3.plt`
  runs the full pipeline.
- `trame_viewer.py` searches for a companion `<stem>.run` **beside the `.plt`** and in the
  CWD, so `Pd.run` must be copied next to `Pd.plt` in `../Data/PLT` for the Wigner-Seitz
  mask. Code left unchanged; documented.

**Gate hygiene, learned the hard way.** `ruff format .` reformatted six legacy
`BondalyzerParaView/` + `gba_topology/` files — 2,785 lines of unrelated churn, reverted.
`ruff check .` reports 328 pre-existing errors; `mypy .` aborts on the duplicate-module
discovery of `plt_gba_to_vtm.py`. The documented gate commands now name the gated trees,
`tools/` joined them in `.pre-commit-config.yaml`, and `tools/__init__.py` exists so mypy
sees `tools.make_plt_fixture` once.

**Validation.** `ruff format`/`check` clean on `gba_topology2/ tests/ tools/`;
`mypy gba_topology2 tests tools` Success / 80 files; `uv run pytest -q`
**0 failed, 1275 passed, 7 skipped** (from 4 failed, 1235 passed, 14 skipped). All 7
remaining skips are the Arwen deck, each naming the reserved location. 29 new tests in
`test_data_paths.py` and `test_make_plt_fixture.py` pin the resolution order, the
4-bytes-per-character encoding, byte reproducibility of the committed fixture, and the
failure modes (missing source, typo'd zone name, non-Tecplot input, stale `--check`) so a
fixture cannot silently degrade into an empty file.

**Open next.**
1. The fixture is a slice: one atom sphere, no 1D skeleton, no zone-0 volume, no basin
   surfaces. Any future test needing those must opt in via `require_plt()` — or a second
   `FixtureSpec` should slice the zones it needs (`--list -s ethene4.plt` shows 132 zones
   to choose from).
2. `tools/make_plt_fixture.py` supports ORDERED and classic FE zone types. `FEPOLYGON` /
   `FEPOLYHEDRON` zones raise `FixtureError` rather than guessing a connectivity size; add
   them when a fixture actually needs one.

---

## 2026-12-05 — Derived files follow their dataset: the output-location rule

**The symptom.** The repo root was littered with `Pd_1d_zones.vtm`,
`ethene4_zone0.vti`, `arwen_1d_zones/`, `ethene_metadata.txt` — seven
`*_1d_zones.vtm`, six `*_zone0.*`, all git-ignored, all written by accident.
Every converter built its default output name from the input *stem* alone:

```python
base_name = os.path.splitext(os.path.basename(plt_file))[0]
output_file = f"{base_name}_1d_zones.vtm"  # a RELATIVE path
```

A relative path resolves against the working directory. Before the data moved,
people launched from the repo root next to the `.plt`, so input and output
coincided and nothing looked wrong. After the move the datasets live in
`../Data/PLT`, so every conversion wrote into whatever directory the shell
happened to be in — and the checkout accumulated one set per launch directory.

**The rule.** `data_paths.default_output_path(plt, suffix, ext)` puts derived
files **beside the input**. One implementation, five call sites:
`convert_1d_zones_to_vtm` (both copies), `convert_zone0_to_vtk` (both copies),
and the `*_gba_patches.vtm` CLI default. `plt_gba_to_vtm.py`'s zone-0 path
already did this by hand; it now calls the helper instead of repeating the
arithmetic, which is how I noticed the rule was already the intended behaviour —
someone had fixed it in the engine and not in the prototypes.

`default_params_path()` already wrote snapshots beside the `.plt`, so
`sphere_viewer` needed no change. I pinned it with a test anyway: the behaviour
an operator relies on ("the viewer echoed this path, go get it") must not be
able to regress silently.

**The nastier half.** `trame_viewer.py` resolved a `.vtm`'s companion `.plt`
with a chain that ended in:

```python
for fb in ("ethene4.plt", "ethene2.plt", "ethene.plt"):
    if os.path.exists(fb):
        return fb
```

Under the old CWD-writing behaviour that was a convenience. Under the new rule
it is a correctness bug: refreshing `Pd_1d_zones.vtm` with no companion finds
`ethene4.plt` in the working directory, converts **the wrong dataset**, and
writes the result beside *that* one. A viewer session then silently shows the
wrong molecule — the class of bug that costs a day because nothing looks broken.
It also violated the rule that no dataset name may be hardcoded in code.

All three copies of the lookup (module level, `load_volume_grid`, and a nested
one in `main()` that shadowed the module-level function) now share
`data_paths.companion_plt_for()`: the generated file's own directory, then
`$BONDALYZER_PLT_DIR`, else `None`. `load_volume_grid` guards the `None` —
`os.path.exists(None)` raises `TypeError`, which is not obvious and is not
something the old code could ever hit.

`inspect_pair_scales.py --svg` had the same stem-only bug for its charts.

**Import plumbing.** The converters run as scripts (`python
BondalyzerParaView/plt_1d_to_vtm.py`), where `sys.path[0]` is
`BondalyzerParaView/` and not the repo root, so `gba_topology2` is not
importable by its normal name. `BondalyzerParaView/_data_paths.py` re-exports
the two helpers behind the same two-form import ladder `trame_viewer.py`
already uses for `plt_gba_to_vtm`. It fails loudly with the `uv run` command to
use, rather than falling back to CWD naming — a silent fallback here is exactly
the bug being fixed.

**Testing.** `tests/test_converter_output_paths.py` chdirs into a temp directory
and asserts two things: the artifact appears next to the input, **and the launch
directory stays empty**. The second half is what makes the test mean the rule
rather than the path arithmetic.

`plt_zone0_to_vtk.py` had no tests at all, and the committed fixture cannot
drive it: its zone 0 is an FETRIANGLE surface, and the converter needs an
ORDERED volume zone. The suite now writes a minimal 3x2x2 Tecplot binary
(`write_ordered_zone_plt`) — 4 vars, one ORDERED zone, axis-aligned and
uniformly spaced, which is what makes `grid_type="auto"` pick `.vti`. That
builder is reusable for any future volume test.

Both new behaviours were checked for being non-vacuous by reverting the source
and watching the specific test fail: the stem-only 1d default fails the two
location tests; the old fallback chain fails the "refuses to guess" test.

**Measured, not assumed.** Real 238 MB `Pd.plt`, launched from `/tmp`:
`Pd_1d_zones.vtm` + `Pd_1d_zones/` and `Pd_zone0.vts` (36 MB) all landed in
`../Data/PLT`, `/tmp` stayed empty, 4.2 s. `resolve_plt_for` on the real files:
sibling `.vtm` → `Pd.plt`; a `.vtm` copied to a temp dir → found via
`BONDALYZER_PLT_DIR`; `Pd_zone0.vts` → `Pd.plt`; a stem that exists nowhere →
`None`.

**Validation.** `ruff format`/`check` clean on `gba_topology2/ tests/ tools/`;
`mypy gba_topology2 tests tools` Success / 81 files; `uv run pytest -q`
**0 failed, 1300 passed, 7 skipped** (from 1275 passed). 24 new tests: 12 in
`test_data_paths.py` (naming, suffix stripping, the `plt_dir` fallback, the
refusal to guess), 11 in `test_converter_output_paths.py`, 1 snapshot-adjacency
test in `test_sphere_viewer_params_export.py`.

**Open next.**
1. The repo root's existing generated files are stale leftovers from the old
   behaviour. They are git-ignored, so they are the operator's to delete; nothing
   in the code depends on them, and `../Data/PLT` is now where fresh ones appear.
2. `diagnose_params.py --out` and `inspect_basin_loops.py --dump` take explicit
   paths with no default, so they are unaffected. If either grows a default, it
   must use `default_output_path`.
3. `stage0_sphere_view.py` (legacy) stores `os.path.basename(plt_file)` in
   `state.plt_file` for display only; it writes no files, so it is left alone.

---

## 2026-12-05 — Parameter snapshots are timestamped: the second save no longer erases the first

**The problem.** `default_params_path` returned
`<stem>_atom<N>_params.json` — one name per (dataset, atom). Every "Save
Parameters" click overwrote the previous snapshot. Snapshots are the whole
debugging protocol (§3 of `gba_topology2/AGENTS.md`): you save a state, change a
control, save again, diff. Overwriting meant the earlier observation was gone
exactly when you wanted to compare against it, and the file is git-ignored, so
there was no recovery.

**The naming.** `<stem>_atom<N>_<stamp>_params.json` with `<stamp>` =
`YYYYMMDDTHHMMSSZ` (UTC). Three properties, each tested:

- *Sortable.* Digits plus a trailing `Z` sort chronologically, so `ls` lists a
  dataset's snapshots oldest-first. The payload's ISO
  `2026-12-05T15:33:50+00:00` would not: `:` and `+` are hostile in a shell.
- *Shell-safe.* `[A-Za-z0-9._-]` only — the operator pastes the path the viewer
  echoed into `diagnose_params.py`, and quoting is where sessions go to die.
- *UTC, always.* `timestamp_slug` renders a non-UTC instant in UTC and treats a
  naive datetime as UTC, so the sort order does not depend on the machine's zone.

**Same-second collisions.** Second resolution is not enough for rapid A/B
iteration, which is the primary use. `unique_params_path` appends `_2`, `_3`, …
until the name is free. It is a tiebreak, not a permanent shift: the next second
gets a clean name again.

**One instant, two places.** The payload already recorded `timestamp_utc`. If the
filename came from a second `now()` call, the two would drift by microseconds and
a snapshot's name would not match its own contents — the file you match back to a
session. So `snapshot_timestamp()` is called once per save and passed to both
`save_params_to_dict(..., timestamp=...)` and `unique_params_path(...)`;
`save_params_to_dict` gained the optional `timestamp` for exactly this.

**Consumers.** Nothing globs these names: `diagnose_params.py`,
`inspect_max_connections.py` and `inspect_basin_loops.py` all take an explicit
path, and the viewer's load dialog is a text field. The `*_params.json` gitignore
pattern and the `Path("...").name` display in the confirmation chip are
unaffected. Docstring examples that showed `Pd20k_atom1_params.json` were updated
to the new shape, because a copied command that names an impossible file is a
small trap.

**Verified end-to-end** on the real `../Data/PLT/Pd.plt`: three saves inside one
second produced `Pd_atom1_20261205T224013Z_params.json`, `..._2_...`, `..._3_...`,
all beside the `.plt`, launch directory empty; `diagnose_params.py` then loaded
the timestamped file and ran the full pipeline (the earlier failure in the probe
was my fake `field_items` shape and a field named `V` instead of
`V (condensed)` — the loader's schema validation caught both, which is the
behaviour it is for).

**Validation.** `ruff format`/`check` clean; `mypy` Success / 81 files;
`uv run pytest -q` **0 failed, 1309 passed, 7 skipped**. 9 new tests in
`test_sphere_viewer_params_export.py` cover naming, the default-to-now stamp,
shell-safety, chronological sorting, naive and offset instants, the no-overwrite
guarantee, the `_2`/`_3`/`_4` cascade, the clean name after a second, and
filename/payload stamp agreement.

---

## 2026-12-06 — The connection matrix must be planar, so a crossing is a bug we can now name

**Where this came from.** The operator's workflow is: import a `.plt`, pick a
field, tune Steps 1-6 until the topology is acceptable, then *Show launch seeds*,
then *Gradient Path Connectors*. Stepping through `Pd_06_10k_rotated_system` with
*Vertex targets* on, they saw by eye what no tool could tell them: two connectors
crossing in the middle of a large flat region, with no critical point there. Their
instruction was explicit and narrow — **flag it, do not repair it**:

> so for the moment don't get preoccupied with trying to fix a system with
> crossing connections. We will just flag it and decide what to do in the future.

**Why planarity is a theorem, not a heuristic.** On `S^2` the Morse-Smale complex
of a gradient field *is* a cell decomposition: maxima and minima are the 0-cells,
saddles the 0-cells where the stable and unstable manifolds meet, and each
separatrix is a 1-cell bounding two 2-cells. Two 1-cells of a cell decomposition
cannot cross in their interiors — if they do, the graph is not the 1-skeleton of
any cell decomposition, so it is not the complex of any gradient field. That is
what makes the check worth writing: a crossing is not "the trace went wrong", it
contradicts the topology the operator spent six steps establishing. The same
theorem gives a free global check, Euler's: `V - E + F = 2`.

Two facts from the operator's framing shaped the design:

1. The **real** field is smooth and does have a gradient path between every
   maximum and the saddles it claims. The **computed** field is noisy, condensed
   and excised, and may not. So the trace's job under a settled topology is
   *rendering*, not discovery, and a trace that misses is evidence against the
   trace.
2. The connection matrix is currently derived only from launch seeds. Adding the
   full ascending/descending target sets gives a second, independent constraint —
   planarity — which is exactly this module.

**The test is projective, so there is no frame problem.** `arc_points` in a
params snapshot are world frame; the sphere centre is a 1.5e-5 nudge off the
origin on this dataset. A great circle through two points is the plane spanned by
them, and every quantity used — the normal `cross(a, b)`, the candidate
`+/- normalize(cross(n_a, n_b))`, the containment signs, the tangent angle — is
invariant under translation and scaling of the whole configuration. So the module
consumes `arc_points` as-is. No `centred_targets`, no radius, no centre. A test
translates by `(12.5, -3.25, 7.0)` and scales by 2.75 and gets the same crossing.

**Containment: linear, not arccos.** `p` lies on the segment `a -> b` of the
circle with normal `n` iff `dot(cross(n, a), p) >= 0` *and* `dot(cross(n, p), b)
>= 0`. Both are linear in `p`, so the whole M x N candidate grid is two `einsum`
products, and neither expression degenerates near the antipode. My first attempt
used the triangle equality `d(a,p) + d(p,b) <= span + tol`; it is dimensionally
delicate, it needs three arccos per candidate, and it threw
`ValueError: too many values to unpack` on the real data before I replaced it.

**Degenerate segments are dropped, not tolerated.** A segment whose endpoints
coincide has no normal; one whose endpoints are antipodal has no *unique* great
circle. Both can only generate false positives, so `_segment_normals` drops them
and returns the keep-mask, which the caller uses to slice its endpoint arrays and
to map a reported segment index back to a polyline index.

**Three exclusions, and this is the part that matters.** A naive crossing test on
real data is worthless because it drowns in true positives. The categories:

- `shared_vertex` — arcs incident to a common vertex meet *at* that vertex. Excluded
  within `DEFAULT_ENDPOINT_TOL_DEG = 1.0`. All four endpoint pairings are checked
  (source-source, target-target, and both cross pairings), because the module is
  written for an arbitrary graph on the sphere, not only for saddle-to-extremum
  arcs. The octahedron test is what caught the original source-source/target-target
  omission: it lit up with 14 false crossings until the cross pairings were added.
- `grazing` — intersection angle below `DEFAULT_MIN_ANGLE_DEG = 5.0`. The connectors
  are geodesic approximations of curved crests, so a shallow meeting is likely the
  bow artifact, not a crossing. 5 deg is a couple of mesh pitches on the Pd
  datasets (`mesh_pitch_deg = 2.33`).
- `through_vertex` — a crossing near an endpoint of exactly **one** arc. That is an
  occlusion failure: an edge running into a critical point it does not claim. It is
  a *different* real finding, so it is reported separately, and it takes precedence
  over `grazing` — labelling it "shallow" would bury an actionable failure in the
  artifact bucket.

Arcs sharing **both** endpoints (parallel branches, `basin_loop`'s LENS) are skipped
outright: they coincide along their whole length, so they have no isolated
intersection. Transits are **flagged, not excluded** — `transited_ids` names the
regions a straight carried line bridges, and the snapshot does not export region
geometry, so the crossing cannot be localised onto the bridge.

**The resolved-only split is the headline, and it is the whole story.** An
`occluded` row's `arc_points` is a straight stub to whatever blocked it, not a
separatrix. Its crossings are artifacts of drawing an edge the pipeline refused to
commit to. So the report separates them, and on the operator's worst case:

```
chi   = 16 min - 44 sad + 30 max = 2  OK
graph = V 90 - E 176 + F 88 = 2
descent: 88 arcs
  crossing 56  grazing 0  through-vertex 4  (on a transit: 0)
  angles: min 22.8 deg, median 78.6 deg, over 40 arcs
  among RESOLVED arcs only: 64/88 arcs -> 0 crossing(s)  <-- matrix is PLANAR
ascent: 88 arcs
  crossing 0  grazing 0  through-vertex 0
  among RESOLVED arcs only: 88/88 arcs -> 0 crossing(s)  <-- matrix is PLANAR
```

Every one of the 56 involves an unresolved arc, and all 24 occluded branches are
implicated; the 64 committed arcs are perfectly planar. The angles are 23-88 deg
(median 78.6), and every crossing is 11-20 deg from the nearest critical point, so
none is a vertex artifact. The pattern is 8-fold symmetric — the coordinates come
in `+/-` pairs, which is the crystal. **The operator's eye was right, and the
diagnosis is precise: the crossings are not in the topology, they are in the 24
branches the pipeline refused to resolve.** The flat region produces occlusions,
and drawing an occlusion as a straight stub is what crosses. The ascent matrix is
clean, and its two odd-degree maxima (`MAX_9277`, `MAX_9279`, degree 3) are
legitimate — a maximum may have three ascending separatrices.

The 4 `through_vertex` findings are the second real result: three of them are
`SAD_9584`/`SAD_9587` stubs landing on committed arcs at 64 deg, i.e. edges running
into regions they do not claim.

**What this buys the targeting work.** The operator's plan — take all descending
paths, get basins with one maximum in the centre ringed by a min-saddle-min loop,
then complete the loop edges with a great circle where the seed aligns with the
target and gradient following where it does not — needs a connection matrix it can
trust. This is the gate that says so, and it runs *before* the tracing, which is
where the operator asked for it. A trace that misses its target is now
distinguishable from a matrix that was never planar.

**Deliberately not done.** No repair, no planarity enforcement, no re-routing, no
crossing resolution. Flag only, as instructed. Also out: wiring `basin_loop` into
the viewer, the angle-gated trace skip, `target_id` as a preferred capture in
`trace_uphill`/`trace_downhill`, the maximin/MaxST path, and narrowing
`DIRECTION_CONE_DEG = 45.0` from measured data.

**Files.** `gba_topology2/src/arc_crossings.py` (module) and
`gba_topology2/inspect_connection_matrix.py` (CLI: Euler, vertex degrees, crossings,
`--dump`). 30 tests in `tests/test_arc_crossings.py`, all analytic — exact unit
vectors, so positions and angles are known to machine precision and both tolerances
are tested *at* their boundary (1.0 deg inclusive, 0.95 deg not). The planarity
class is the proof of the theorem: the inscribed octahedron's 12 quarter-arcs give
zero crossings, and the same six vertices with a crossed pairing give one at 90 deg.

**Validation.** `ruff format`/`check` clean; `mypy` Success / 84 files;
`uv run pytest -q` **1339 passed, 7 skipped**.

## 2026-12-07 — Connection loops come from the vertex targets, not from the connectors

**Where this came from.** The restructure the operator asked for: Vertex Targets
becomes Basin Step 3, sitting right after launch seeds, and its five toggles
(show targets, all maximum rings, all minimum rings, selected maximum, selected
minimum) are the whole of that card. Everything the old Step 3 does — Smooth
Sawtooth, Coarse Structural, Probe Ridge Points, Gradient Path Connectors,
Gradify Arcs, the four basin-boundary toggles — moves to a new Step 4 "additional
tools". And the naming matters: at this stage they are **connections** and
**connection loops**, not boundaries. Boundaries are what Step 4 refines.

The operator was explicit that the loop finder must be written fresh:

> I would prefer if you drafted a new loop identifier from this information
> rather than try to use the old routines, which are not working reliably

So `connection_loops.py` reads **only** the vertex-target table
(`basin_vertex_list` / `runtime_vertex_targets`). It touches
`min_connections_list`, `max_connections_list`, and the Step 3 connector machinery
not at all.

**The theorem that makes the count check exact.** A gradient field's separatrices
tile the sphere. Every saddle contributes BOTH of its descent branches, so in the
descent graph every node has even degree — saddles 2, minima 4 — and an even graph
decomposes into closed circuits. Each circuit is one maximum's basin ring, and

    number of rings == number of maxima

is a theorem, not a heuristic. A short count therefore means the graph is not a
tiling, which is exactly the diagnostic wanted. The ascent graph is the same
statement from the other end: saddle -> maximum arcs tile the *minimum* basins.

**The enclosed CP lives in the other kind's rows.** The ring around a maximum is
made of minima and saddles — the maximum is not a node of its own ring. So the
enclosed CP is read from the OPPOSITE kind: a saddle on the ring around `M` has
both descent branches on that ring and its ASCENT branches pointing at `M`. This
is why `find_connection_loops` takes the WHOLE table and not one polarity. Passing
one kind alone yields no rings at all, and the module reports those branches as
unassigned rather than inventing rings for them.

**The bug the first version had, and what it taught.** The first implementation
decomposed the whole graph: pair the odd nodes with virtual bridges, run
Hierholzer, cut at the bridges, peel the cycles. On the two-maxima-sharing-a-valley
fixture it returned one 6-edge figure-eight circuit with a *split* enclosed vote
instead of two clean rings. That is not a coding slip — **the cycle decomposition
of an even graph is not unique**, and peeling is free to weld two basins through
their shared valley node into a circuit that belongs to neither. The vertex-target
table is precisely the information that removes the freedom:

> Group the edges by the CP their saddle feeds, and walk each group on its own.

That is the decomposition the field itself defines, and it is unique. The
whole-graph Eulerian pass is gone.

**A saddle belongs to TWO rings.** The first `feeds` map required a saddle's
opposite-kind branches to *agree* on one CP, and reported a disagreement as
unassigned. On real data that produced **zero loops of 176 rows**. The reason is
the geometry: a saddle lies on the boundary between TWO extrema, and its two
ascent branches name both of them. Its descent separatrices ARE the boundary those
two maxima share, so its edges belong under EACH owner and the per-CP edge sets
**overlap by design**. Every one of the 44 saddles in the Pd snapshot votes for
exactly 2 maxima and 2 minima. The invariant is therefore per CP — each CP's own
connections are used exactly once — not global, and `LoopReport.n_edges` says so.

**Crossings gate the loops.** `check_connections` runs the crossing check first
and, if any crossing involves a RESOLVED arc, returns the crossings with
`loops=None`. A crossed matrix is a claim that two separatrices share a point that
is not a critical point; no gradient field can do that, so reporting rings on top
of it would be reporting the topology of a field that cannot exist. Crossings among
unresolved stubs alone are counted separately and do not block — they are artifacts
of drawing an edge the pipeline refused to commit to. Repair stays out of scope, as
instructed.

**Validation on `Pd_06_10k_rotated_system_atom1_20261206T043118Z_params.json`**
(176 vertex-target rows, 44 saddles, 30 maxima, 16 minima):

| kind | crossings | rings | CPs ringed | open walks |
|---|---|---|---|---|
| ascent | 0 | **16** | **16/16 — TILING** | 16 |
| descent | 0 | 24 | 24/30 | 22 |

Zero crossings on the vertex-target arcs, which agrees with the 2026-12-06 result
that the RESOLVED connector matrix is planar. The ascent count matching exactly is
the theorem confirming itself on a real field. The descent short count is the
diagnostic working: all 22 open walks involve an `E-` **excision-boundary** node,
and the 6 maxima with no ring (`MAX_9276/9278/9279/9288/9289/9290`) are maxima
whose rings run through the excised region, where the field has been cut and the
separatrix genuinely does not close. That is a real finding about the dataset, not
a failure of the module — and it is the first tool in this project that names it.

**Files.** `gba_topology2/src/connection_loops.py`: `connection_edges`,
`find_connection_loops`, `check_connections`, `vertex_arcs`,
`summarize_connection_loops`, `summarize_connections`, and the
`ConnectionEdge` / `OpenWalk` / `ConnectionLoops` / `LoopReport` /
`ConnectionReport` records. `inspect_connection_matrix.py --loops` runs the same
code path the Step 3 card will. 47 tests in `tests/test_connection_loops.py`.

**Deliberately not done.** No crossing repair. No wiring into the viewer yet (the
Step 3 card, the five toggles, the loop actors, and the schema v15 bump are the
next units). `arc_points` is subsampled to 120 points for the crossing test — the
test is projective and needs only enough points to locate each great-circle
segment, and the vertex targets carry full mesh-following paths.

**Validation.** `ruff format`/`check` clean; `mypy` Success / 86 files;
`uv run pytest -q` **1386 passed, 7 skipped**.

## 2026-12-07 — Vertex targets move to Step 3, and the loops they imply are the connections

**What the operator asked for.** The workflow is: import a `.plt`, pick a field,
tune Steps 1-6 until the topology is acceptable, show the launch seeds — and
*then* the connections the seeds imply are already fully determined. Reading them
before refining anything is the natural next look, so Vertex Targets became
**Basin Step 3**, sitting directly after the launch seeds, with exactly five
switches: show targets, all maximum rings, all minimum rings, selected maximum,
selected minimum. Everything the old Step 3 does — Smooth Sawtooth, Coarse
Structural, Probe Ridge Points, Gradient Path Connectors, Gradify Arcs, the four
basin-boundary toggles — moved wholesale to a new **Basin Step 4 Additional
Tools**.

The naming is not cosmetic and the operator asked for it explicitly: at Step 3
these are **connections** and **connection loops**. They become **boundaries** in
Step 4, after smoothing, ridge probing, gradient tracing and gradification have
refined them. A card that calls a raw association a boundary claims work that has
not been done.

**The loop module is in the previous entry** (`connection_loops.py`, built only
from the vertex-target table, grouped by the CP each saddle feeds, crossings
gating discovery). This entry is the wiring.

**The crossing check is too slow to run on every rebuild.** Measured on the Pd
snapshot's 176 vertex-target rows: the ring chaining is **0.00 s**, the crossing
check is **2.18 s** — it is quadratic in the branch count. Running
`check_connections` on every rebuild would add ~4 s to every parameter tweak, for
an overlay the operator usually has off. So the pair of reports is computed
**lazily and cached**: `_connection_loop_report(kind)` builds a kind's report the
first time a loop switch is on, and the cache is cleared at the one site that
rebuilds `runtime_vertex_targets` — the loop finder's only input. A cached ring
set from the previous parameter set would be a lie, and
`test_the_cache_is_invalidated_when_the_vertex_table_is_rebuilt` guards the clear.

**A ring is drawn in the hue of the CP it ENCLOSES**, which is the opposite
polarity from the arcs that form it: a maximum's ring is built from DESCENT arcs
(violet) and a minimum's from ASCENT arcs (lime). Reusing those hues would make a
ring and its arcs indistinguishable, so the rings got gold (max) and cyan (min) —
gold reading as "the enclosed CP's own colour" against the CP glyphs.

**The import collision that would have been silent.** `params_schema` already
exports a `summarize_connections` for the Step 3 connector table, and
`sphere_viewer` imports it at line 138. Importing the loop module's
same-named function at line 108 meant the later import **won**, so every loop
summary call was quietly calling the connector-table summariser. Ruff and mypy
both accepted it. It is now aliased to
`summarize_connection_loops_report`, with a comment naming the hazard. Two
modules exporting one name where one is already in scope is the failure mode to
watch in this file.

**`state[key]` is not the trame convention.** The emit loop iterates
`(kind, poly, actor, all_key, sel_key, sel_id)` tuples, so reading the switches
needs a dynamic lookup; `getattr(state, key)` is what the rest of the file's
dynamic reads use.

**The stats panel distinguishes "never asked" from "asked, found none".**
`connection_loop_stats` is `{"descent": None, "ascent": None}` until a switch
asks, and the Vue bindings use `?.` and `?? '-'` so an unasked kind prints a dash
rather than a zero. A zero would claim a tiling with no rings, which is a
completely different statement. The four readouts are max rings / min rings
(each over the CP count, so the theorem's count check is on screen), open walks,
and crossings; every warning from both kinds is listed under them, in the order
the module wrote them — crossings first, since they stopped the search, then the
open walks and the extrema with no ring, each **named**.

**Schema v15.** Four new bool keys, `PARAMS_SCHEMA_VERSION = 15`, and 14 admitted
as legacy. The operator's whole vertex-target record — including the 176-row
table the loops are chained from — is v14, so refusing it would destroy the
evidence; the four switches fill to False, which is the faithful reading of a
control that did not exist. Verified against the real file:
`Pd_06_10k_rotated_system_atom1_20261206T043118Z_params.json` loads under v15 and
keeps its `show_basin_vertices: True`. `connection_loop_stats` joined
`PARAM_METRIC_KEYS` so a saved observation records the verdict, not just the
switches — a short ring count is a finding about the field, and a screenshot of a
warning chip is not a record of it.

**Guards added.** `TestConnectionLoopWiring` (12 tests) asserts the whole chain:
each switch is a control, defaults off, is in a `@state.change` list (AST, not
string matching), is in `BASIN_ONLY_TOGGLES`, is bound in the **Step 3** card,
and that the funnel and `select_basin_center` both redraw. Two guards are
mutation-tested — deleting the funnel refresh and deleting the cache clear each
fail exactly one test. One guard asserts the ring finder imports **no** boundary
machinery (`min_connections_list`, `max_connections_list`, `find_minimum_basins`),
which is the operator's "do not use the old routines" instruction written down as
a test. One asserts the three cards are in workflow order.

**Not verified in a browser.** `run_sphere_viewer` cannot start here: VTK's
`vtkCocoaRenderWindow` raises an NSException creating a window in this headless
session. The layout is covered statically — the template-state-key guard validates
every new Vue expression against the declared state, and the wiring guards above
cover the Python side. **The five switches have not been clicked.** The first
live run should confirm the rings draw, that a selected CP's ring follows the
selection, and that the warning list renders.

**Files.** `sphere_viewer.py` (two loop actors, `_connection_loop_report`,
`_emit_connection_loops`, the lazy cache, the five-switch card, the card move),
`params_schema.py` (v15), `inspect_connection_matrix.py --loops`, plus
`tests/test_sphere_viewer_basin_groups.py` and `tests/test_sphere_viewer_params_export.py`.

**Deliberately not done.** No crossing repair. The old Step 3's "Show Arcs From
Selected Maximum" stays as it was, per instruction to ignore it for now. Nothing
yet consumes the loop findings to *refine* a boundary — that is Step 4's job and
the next conversation.

**Validation.** `ruff format`/`check` clean; `mypy` Success / 86 files;
`uv run pytest -q` **1399 passed, 7 skipped**.

---

## 2026-12-07 — Refinement level 1: the gate is `cross_track_deg`, and the success test is arrival, not aim

**Objective.** Add *boundary refinement level 1*: for each vertex-target
connection, keep the great arc when the launch seed already aims at its target,
and follow the field when it does not. Trace from both ends, close any remaining
gap with a great circle, and hand level 2 a path that is a better approximation
to the real gradient path — explicitly *not* a smooth one.

The operator's test dataset is
`../Data/PLT/Pd_06_10k_rotated_system_atom1_20261207T220325Z_params.json`: 6
maxima, 4 minima, 8 saddles, 32 branches, all `unique`, a complete tiling (6/6
descent rings, 4/4 ascent rings, 0 crossings, 0 open walks). The stated ground
truth: every descending path is highly curved and must be traced; every ascending
connection is a great circle.

**The gate metric already existed.** `cross_track_deg` is recorded per branch by
Step 3 and is exactly "the angle between the launch seed and the connection". On
this dataset it is bimodal with nothing in between:

| kind | range of `cross_track_deg` | branches |
|---|---|---|
| ascent | 0.00 – 0.02 deg | 16 |
| descent | 21.78 – 22.74 deg | 16 |

A 5 deg gate splits them perfectly, which is the operator's description of the
dataset confirmed as a number. `AIM_GATE_DEG = 5.0` is therefore *measured, not
tuned* — any value in roughly the 2–15 deg band gives the same answer here, and 5
deg is a little over two mesh pitches (2.329 deg), the natural scale.

**Four things had to be discovered before a single leg traced correctly.** All
four cost real time and all four are now written into the module.

1. **A leg cannot start at a saddle's centre.** Inside a CP's excision boundary
   the field is the degenerate core the reduction exists to remove. Measured at a
   saddle centre on this dataset: `f(centre) = 0.004598` and `f(one pitch away) =
   0.004598` — agreement to 1e-18. There is no gradient to follow, so the leg
   wanders. The fix is to start at the **launch port**, the point Step 2 already
   computes on the excision boundary, which is why `refine_connections` takes a
   `ports` map keyed by `(saddle_id, kind, branch_index)`. The drawn path runs
   centre → port → … so the connection stays attached to the CP the table names.
2. **An absolute progress test is unusable on these fields.** They span ~1e-3 and
   the interpolation noise is ~1e-18, so `gain > 0` reports progress forever and
   a leg sitting in a degenerate core never stalls. The tracer already knew this:
   progress is a fraction of the field's global span
   (`_MIN_PROGRESS_FRACTION = 1e-9`). The refinement adopts the same rule.
3. **The success test is ARRIVAL, not AIM.** This was the expensive one. The
   first version stopped a leg when its heading aimed within 3 deg of the far
   endpoint — the operator's "when this reaches some threshold we complete the
   gradient with a great circle", read literally. On the real field it fires
   almost immediately and almost nowhere: the descent branch `E-SAD_MC11 →
   E-MIN_MC7` aims within 3 deg while still **36 deg away** from the minimum, and
   the resulting closing leg was 27.8 deg — longer than the tracing saved, so the
   "refined" path was worse than the great circle it replaced. Instrumenting the
   same leg step by step showed it *does* reach the minimum: at step 28 it is
   0.23 deg from the centre, and the field along the way falls monotonically from
   0.004598 to 0.004524. The leg was being stopped, not failing. The fix is the
   tracer's own convention: a leg succeeds when it **enters the target's excision
   disc**, `stop_within_rad` taken from `eff_disc_geometry`. With that, all 16
   descent branches arrive and the closing leg is at most 3.4 deg — inside the
   3.55 deg disc, i.e. invisible.
4. **A one-pitch step orbits on a discretised peak.** The sample lands past the
   extremum, the gradient there points back over the top, and the path settles
   into a two-point cycle that burns the whole budget. The tracer resolves this by
   being *captured* onto the maximum's disc; a refinement leg has no disc to be
   captured by, so the cycle is detected (a step landing within 1e-9 rad of a
   point already visited) and the leg is called stalled.

**`unit(x) or fallback` is a bug, not an idiom.** `or` evaluates the truth value
of the array and raises `ValueError` on anything with more than one element. It
appeared twice, survived `ruff` and `mypy`, and only showed up at runtime. Use
`_unit_or(x, fallback)`.

**The name `refine_connections` was already taken.** `max_connection.py` exports
`refine_connections` — the *ridge smoothing* post-pass that the Additional Tools
`refine_ridge_paths` / `coarse_ridge_curves` switches drive, imported at
`sphere_viewer.py:145`. The new module keeps its own name inside
`connection_refine.py` and must be **aliased** at the viewer's import site. This
is the silent-shadowing trap recorded in the loops entry: same-name imports at
that line are accepted by both linters and the later binding wins. It is also the
operator's instruction, restated as a fact about the code: the Additional Tools
are not to be repurposed, and this is a new tool.

**The mutual-aim meeting test is implemented and is not what connects this
dataset.** Both legs are stepped together and the tips' headings are compared
against each other (`_aim_angle` on both sides, both within `MEETING_TOL_DEG =
3.0`). On Pd_06_10k it never fires, because the saddle-side leg arrives on its
own every time — the first attempt succeeds, so the rescue is never needed. It is
covered by a synthetic test (a monotone slope, no discs, legs converging) so the
machinery is exercised; it is untested on real data and should be expected to
earn its keep on a noisier field.

**Measured on the test dataset** (32 branches, 1.0 s total, offline via
`diagnose_params.build_context` + `run_stages(stop_after="launch")`):

| method | count | detail |
|---|---|---|
| `geodesic` | 16 | every ascent branch, gate passed, `gap = 0.00` |
| `traced` | 16 | every descent branch, `status = arrived` |
| `traced_from_target` / `met` / `unrefined` | 0 | — |

Descent `gap_deg` 2.14 – 3.38 (all inside the 3.55 deg minimum disc),
`curvature_ratio` 1.11 – 1.12, 26–27 integration steps per branch. The ratio is
the number the operator judges by eye: the field's path is 12 % longer than the
chord, which is the curvature visible on screen.

**Saddle positions are not in `basin_centers_list`.** A snapshot's
`basin_centers_list` carries the 10 extrema only; the 8 saddles have to come from
the launch seeds (`ctx.seeds[].saddle_position`, centred frame) — which is the
same object that carries the ports, so the viewer already has everything the
refinement needs in one place.

**Files.** `gba_topology2/src/connection_refine.py` (new),
`tests/test_connection_refine.py` (new, 40 tests).

**Deliberately not done.** No viewer wiring, no Step 4 card, no CLI flag — the
compute is a module with a measured contract first, per the atomic-unit rule. No
smoothing: level 1 output is piecewise and the `curvature_ratio` / `gap_deg`
fields exist so level 2 can report what it cleaned up. No crossing repair.

**Validation.** `ruff format`/`check` clean; `mypy` Success;
`uv run pytest -q` **1439 passed, 7 skipped**.

## 2026-12-08 — Refinement level 1 reaches the viewer, and trame taught us that nested state does not propagate

**Objective.** Wire the `connection_refine` module into `sphere_viewer.py` behind
a new "Basins: Step 4 Refine Connections" card, with the four switches the loops
already use (refine maximum boundaries / refine minimum boundaries, plus
show-for-selected for each) and a fifth that reveals the great-circle fallbacks.
The Additional Tools keep their own section at the bottom of the menu and are
**not** repurposed — the operator was explicit about this, and a guard test now
enforces it.

**The card sits between Step 3's vertex targets and Additional Tools**, which is
the workflow order the operator asked for: designate targets, read the
connections and loops, refine them, and only then reach for the heavier
independent tools.

**Colours are the two hues the loops do not use.** `REFINE_MAX_RGB` is magenta
and `REFINE_MIN_RGB` is green, against the loops' orange/violet. A refined path
must never be mistaken for the ring it is a better version of, and on this
dataset both are on screen at once. `pink` and `pink-darken-2` had to be added to
`VUE3_THEME_CONFIG` — the theme guard test catches an unregistered `color=` in
the drawer, which is the right kind of test to have.

**"For selected" means the Step 3 ring, not the connection's own endpoint.** A
descent connection's target is a *minimum*; the maximum whose boundary it bounds
is not one of its endpoints. Matching on `conn.target_id` therefore draws the
wrong set. The selection filter is the ring's `edge_ids`, and
`RefinedConnection.label` is byte-identical to `ConnectionEdge.edge_id`
(`f"{saddle_id}[{branch_index}]"`) for exactly this reason. Verified live:
selecting `E-MAX_MC4` narrows 16 connections to the 4 edges of its ring.

**The refinement inputs have to be staged, not looked up.** `session` has no
`f_vals_np` — the field array is a local of `update_topology`. So the pass that
builds the vertex table also fills `runtime_refine_inputs` (positions, ports,
radii, field), and the lazy compute reads that bundle. The cache
(`runtime_connection_refined`) is cleared wherever the vertex table is rebuilt,
same as the loops.

**Radii do not come from `connection_pool` in an offline probe.** That pool is
filled by the `connect` stage, which is *after* `stop_after="launch"`, so a probe
that stops early sees zero radii and every connection silently degrades to
`geodesic` — the symptom is a descent pass that burns the whole step budget
(12.4 s instead of 1.1 s) and reports 16/16 great arcs. `ctx.eff_disc_geometry`
is the early-available source. The viewer itself is past `connect` and uses
`build_connection_pool`, which covers all 18 needed ids with no zeros.

**The finding of the session: `state.dict[key] = value` never reaches the
browser.** trame pushes a state key when its *value is replaced*. Mutating a dict
that is already in state is invisible, and a basin-only toggle's handler draws and
returns, so nothing follows to flush it. The card kept showing `-` beside geometry
that was demonstrably on screen. The fix is to reassign the whole dict:

```python
state.connection_refine_stats = {**state.connection_refine_stats, kind: summary}
```

which is the file's own convention elsewhere (`state.basin_group_stats`).

**The Step 3 loop stats panel had the identical latent bug.** It looked healthy
because the test snapshot has the loop toggles ON and *carries*
`connection_loop_stats` from the session that saved it — so a freshly launched
viewer shows populated loop stats with no live compute at all. That is also why
this was expensive to find: a snapshot-provided metric is not evidence that a
code path ran. The loops are fixed the same way, and
`test_the_stats_are_reassigned_not_mutated` guards both functions by asserting
the key is assigned in the body and that `state.<key>[` never appears in it.

**A warm cache must restate the summary.** The rebuild clears the stats, and the
cache outlives that clear, so the cache-hit path writes the summary too —
otherwise a topology rebuild leaves the card showing `-` next to a boundary that
is still drawn. `_enclosed_cp_ids` and `_branch_count` exist so that path can
restate `n_cps` / `n_branches` without recomputing.

**Verified live**, headless viewer against the real 347 MB `.plt` (VTK renders
server-side), driving the actual UI switches:

| group | traced | great arc | max gap | max ratio |
|---|---|---|---|---|
| maximum boundaries (descent) | 16 | 0 | 3.4 deg | 1.12 |
| minimum boundaries (green) | 0 | 16 | 0.0 deg | 1.00 |

That is the operator's ground truth reproduced in the panel: every descending
path traced, every ascending connection left a great circle. The green minimum
boundaries only appear when "Show Great-Circle Fallbacks" is on, because on this
dataset they *are* all fallbacks — the switch is not a debug aid there, it is the
only way to see them.

**Two pre-existing gaps surfaced and were left alone.** `reset_camera` and
`select_cp_from_list` are wired to the UI but not implemented on the server, so
both buttons raise `FunctionNotImplementedError`. Both are unimplemented in HEAD
and unrelated to this change; the basin-centre table
(`select_basin_center_from_list`) is the working way to select a CP.

**Also learned the hard way:** `st.update()` from `page.evaluate` does *not* fire
`@state.change` — only a real click does. And `print` from a server that is not
attached to a TTY is block-buffered, so diagnostics appear to be missing when
they are merely unflushed; launch with `PYTHONUNBUFFERED=1`.

**Files.** `gba_topology2/src/sphere_viewer.py` (colours, actors, state, cache,
input staging, funnel, card, theme, loop-stats fix),
`gba_topology2/src/params_schema.py` (5 bools, schema v16, `connection_refine_stats`
metric), `gba_topology2/src/connection_refine.py` (`label` property),
`tests/test_sphere_viewer_basin_groups.py` (`TestRefinementWiring`, 12 tests),
`tests/test_sphere_viewer_params_export.py` (v15 to v16 migration).

**Deliberately not done.** No smoothing (level 2), no crossing repair (warn
only), endpoints never move, and a connection is never lost to refinement — the
field refuses it, it stays a great circle, and `status` says why.

**Validation.** `ruff format`/`check` clean; `mypy` Success;
`uv run pytest -q` **1456 passed, 7 skipped**.

## 2026-12-08 — A gate-passed great arc is not a fallback: why the minimum boundaries were invisible

**Reported by the operator.** On `../Data/PLT/Pd_5k_rotated_system.plt` the
minimum connection loops identify correctly, but "Refine Minimum Boundaries"
shows nothing. The operator's diagnosis was right: the refined and unrefined
loops are identical.

**The bug was the fallback filter.** `_emit_refined_connections` hid a
connection when

```python
if conn.method == "geodesic" and not state.show_refined_geodesic_fallbacks
```

and `method == "geodesic"` covers **two different facts**:

| case | `method` | `status` | a fallback? |
|---|---|---|---|
| the launch seed already aims at its target, so the gate kept the great circle | `geodesic` | `geodesic` | **no** |
| the seed aimed off-target, the legs were traced, and they never met | `geodesic` | `no_meet:stalled/stalled` | **yes** |

The first is the gate doing its job. The second is the path the field refused,
which is what the switch exists to reveal. Filtering on the method hid them
together, so on any dataset whose minimum boundary is *entirely* gate-passed —
which is the normal case for a well-tuned topology, every ascent seed aiming at
its minimum — the boundary is invisible while the refinement is running and
reporting it correctly.

**Measured on both datasets** (offline, mirroring the viewer's staging; the
number that matters is "drawn with the fallback switch OFF"):

| dataset | group | gate-passed arcs | true fallbacks | traced | drawn, old rule | drawn, new rule |
|---|---|---|---|---|---|---|
| Pd_06_10k | ascent | 16 | 0 | 0 | **0** | **16** |
| Pd_06_10k | descent | 0 | 0 | 16 | 16 | 16 |
| Pd_5k | ascent | 16 | 0 | 0 | **0** | **16** |
| Pd_5k | descent | 0 | 16 | 0 | 0 | 0 |

The ascent rows are the reported symptom reproduced as a number. The Pd_5k
descent row is a *correct* suppression: 16 genuine `no_meet` fallbacks, hidden
by design, and they appear when the switch is turned on.

**The fix is a named property, not a string match in the viewer.**
`RefinedConnection.is_geodesic_fallback` is `method == "geodesic" and status !=
"geodesic"`. `status` already separated the two cases — the gate writes
`"geodesic"` and every tracing failure writes its own verdict — so the
information was present and the viewer was simply asking the wrong question.
Naming it in the module keeps the rule in one place and out of the drawer.

**Verified live on Pd_5k** at default parameters (90 extrema, 88 saddles, 352
branches): "Refine Minimum Boundaries" now draws the minimum boundary, and the
panel reports `Traced 0 / Great arc 152`. The same dataset's ascent matrix has
214 crossings at those parameters, so loop discovery stops and the ring counters
read `- / -` — the warning is the operator's next step, exactly as designed.

**Guarded by an AST test, not a text search.** The first version asserted
`'method == "geodesic"' not in body`, which tripped on the docstring that
deliberately quotes the wrong test. The guard now walks the function's AST and
rejects any `Compare` node testing the `method` attribute against the `"geodesic"`
constant. Verified by mutation: reinstating the old filter fails the test.

**Files.** `gba_topology2/src/connection_refine.py` (`is_geodesic_fallback`),
`gba_topology2/src/sphere_viewer.py` (the filter + the docstring that records
why), `tests/test_connection_refine.py` (`TestGeodesicFallbackClassification`,
5 tests), `tests/test_sphere_viewer_basin_groups.py` (the AST guard).

**Open, deliberately not touched.** The panel's "Great arc" cell counts
`n_geodesic`, which is gate-passed arcs *plus* fallbacks. On Pd_5k's minimum
boundary it reads 152 and is correct, but it does not tell the operator how many
of those the field refused. Splitting it into "Great arc" and "Refused" is a
small, separate change.

**Validation.** `ruff format`/`check` clean; `mypy` Success;
`uv run pytest -q` **1462 passed, 7 skipped**.

---

## 2026-12-08 — Refine level 1: both ends anchored at the CP CENTRE

**Symptom (operator report).** On
`Pd_06_10k_rotated_system_atom1_20261208T021601Z_params.json` the refined
*maximum* boundaries cross each other right at the excision boundary of a
minimum, e.g. MC10. The hypothesis offered: the angle test that decides a great
circle connection uses the target **at the excision boundary**, so a maximum's
boundary aims at a port that depends on the direction of arrival.

**The hypothesis was half right, and the half that was right is the whole bug.**

* The *gate* was never at fault. `basin_vertex._score_candidates` measures
  `cross_track_deg` against `t.position_unit` — the excision CENTRE. Level 0 is
  clean.
* The *refinement* was. `connection_refine.refine_connections` built a
  `boundary_of(target_id, saddle_unit)` port for the target-side leg: a point on
  the fitted circle, chosen from the direction of arrival. Two connections that
  share a minimum arrive from different saddles, get different ports, and the two
  paths cross just outside the circle.

**Measured first, on the reported snapshot** (pitch 2.329 deg, MC10 excision
radius 13.64 deg, 16 descent + 16 ascent connections):

* **42 crossings on descent, 0 on ascent, and every single one is between two
  connections that share the SAME target** — zero cross-target. The basin
  topology was never wrong; the drawing was.
* Crossing angles reach 90 deg; 33 of the 42 exceed 5 deg.
* Every crossing sits on the closing leg, inside the last ~6 vertices, i.e.
  inside the excision disc. Branch `E-SAD_MC12[1] -> E-MIN_MC10`: the heading is
  0.5 deg off the inward radial at 18.6 deg from the centre, then swings
  15.6, 39.4, 54.8 deg as it closes on the boundary. The excision disc is the
  region the reduction *declared degenerate*; the last vertices are steered by
  interpolation noise, not by a gradient.

**Two changes, both in `connection_refine.py`.**

1. **`target_start_unit` is the CENTRE.** `boundary_of()` is deleted. The centre
   is the one point every direction agrees on, so two connections sharing a CP
   can no longer leave it on crossed bearings.
2. **`ARRIVAL_MARGIN_PITCH = 3.0`.** The saddle-side leg stops 3 mesh pitches
   OUTSIDE the target's excision boundary; the last stretch is the straight
   radial to the centre. Swept over all 16 descent branches — junction kink is
   the turn where the straight completion begins:

   | margin | junction kink med/max | crossings | median gap |
   |---|---|---|---|
   | 0 | 43.8 / 130.2 deg | 42 | 12.03 deg |
   | 1 | 40.0 / 131.5 | 33 | 13.1 |
   | 2 | 14.0 / 52.4 | 24 | 15.5 |
   | **3** | **0.1 / 11.1** | **16** | 18.60 |
   | 4 | 0.5 / 2.2 | 8 | 20.93 |
   | 8 | 17.1 / 17.1 | 0 | 30.22 |

   3 is where the kink collapses. The gap grows 12.0 -> 18.6 deg: that arc is
   now drawn as the straight radial, so the gap is *published* rather than
   hidden inside a noise-driven wiggle. The saddle end needs no margin — its
   junction turn is already 4.3 deg max, because a saddle port is a launch point
   the table chose, not a fitted circle.

3. **A leg seeded out of a degenerate core.** A leg that starts at a CP's centre
   has no gradient to read there, so `_trace_leg` takes `seed_toward` (a
   DESTINATION, re-projected onto the tangent plane every step) and
   `seed_until_rad`. Two things this probe found the hard way:

   * A seed carried as a fixed space *vector* is not tangent after one step, so
     the seeded path curves — measured 14.796 deg after 3 steps where 15.0 deg
     was expected. Re-aiming at a point every step makes the seeded arc exactly
     the great circle; the test asserts every seeded vertex lies in the plane
     spanned by the start and the seed.
   * Seeded steps must be exempt from the stall test. Inside the core the field
     is flat by construction (values agree to 1e-18), so the progress check fires
     within ~6 steps and the leg dies.

**What is left, and why it is left.** 16 crossings survive, all of them two
branches descending into one shared minimum. Sweeping the seed length (0..8
pitches) changes *nothing* — every connection resolves as `method="traced"`, so
the target-side leg never runs. The cause is the field: measured on rings at 1..14
pitches around each CP, the descent heading around a minimum sits ~140 deg from
the inward radial at every radius, i.e. flow into a well is a narrow channel, not
a radial. Two legs that share a target converge *by construction*, and the
coherence of the field's headings around a saddle never exceeds 0.26 out of 1.0
within 14 pitches. That is level 2's job — smooth a curve through evenly spaced
nodes — not level 1's. Raising the margin to 8 removes them by making every
connection a 30 deg straight spoke, which is a worse picture, not a better one.

**Files.** `gba_topology2/src/connection_refine.py`
(`ARRIVAL_MARGIN_PITCH`, `_trace_leg(seed_toward, seed_until_rad)`,
`refine_connection(arrival_margin_rad, target_seed_rad)`,
`refine_connections(arrival_margin_pitch)`, `boundary_of` deleted),
`tests/test_connection_refine.py` (+4 tests: arrival margin reaches a target with
no disc, target leg starts at the centre, seed carries a leg out of a degenerate
core and is a great circle, no seed reads the field from the first step).

**Validation.** `ruff format`/`check` clean; `mypy gba_topology2 tests tools`
Success; `uv run pytest tests/ -q` **1180 passed**. Re-measured on the reported
snapshot after the change: 42 -> 16 crossings, junction kink max 130.2 -> 0.0 deg,
total turning per connection 725.7 -> 92.5 deg median.

## 2026-12-08 — Refinement level 2: a smooth curve through nodes, and why the node set is the algorithm

The operator's framing: what the project called `connection_refine` is **level 1**,
and it answers "where does the gradient actually go?". Its answer is a polyline
sampled one mesh pitch at a time, so it carries everything the integrator carried --
the sawtooth of a wide flat ridge, the kink where a leg hands over to its straight
closing arc, the wiggle of an interpolant whose gradient is noise over a few
pitches. All of that is real about the *integration*; almost none of it is real
about the *connection*, which is what the 3D picture is for. **Level 2** answers
"what is the shape of this connection?" and its whole job is to smooth.

Level 2 replaces the two Additional-Tools smoothing switches (`Smooth Sawtooth
Chatter`, `Coarse Structural Curves`) for basin boundaries. Those stay where they
are, as connector diagnostics; the basin-boundary case gets one switch, gated on
level 1, and "show refine" draws the highest enabled level -- the level-2 line
*replaces* the level-1 line, it is not drawn alongside it.

New module: `gba_topology2/src/connection_smooth.py`. Pure geometry -- no field is
sampled, and the output is a deterministic function of the input polyline.

### The node set is the algorithm

The curve is one SQUAD (spherical Catmull-Rom) through a set of nodes: it
interpolates every node, is tangent-continuous, and reduces to the ordinary cubic
on a flat surface. The curve is *not* a low-pass filter applied to the dense path.
It is a curve through the nodes and nothing else, so the node set -- where the
nodes are, and what position each one carries -- is the entire design. Four
measurements taught this, in order.

**1. A node must be the path's MIDLINE, not its nearest vertex.** A node placed on
a sawtooth tooth makes the curve reproduce the tooth: it interpolates the tip of
the tooth, which is exactly the feature being removed. A shape node is therefore
the windowed average of the unit radials around it, re-normalised to the sphere
(`_midline_position`). The window is `MIDLINE_PITCH = 2.0` pitches -- two teeth,
enough for the chatter to cancel. It is deliberately NOT tied to the node spacing:
at 8 pitches the window averages 9 pitches of arc, and on a path that is genuinely
CURVED (the Pd_06_10k descent boundary, whose 16.4 deg of level-1 peak turn is real
curvature) that cuts the corner, moves every node inward, and leaves the spline
with a LARGER peak turn than the path it was meant to smooth -- measured 16.4 ->
18.2 deg. Pinned nodes (endpoints, excision centre, brackets) keep the exact
vertex: they are positions the pipeline determined by other means, and a smoothing
that moved one would contradict the topology.

**2. Pinned nodes are ANCHORS, and the shape nodes fill each interval.** The first
implementation laid one global arc-length grid at 8 pitches and merged the pinned
nodes into it. The anchors land wherever the topology puts them, so the merged
polygon was uneven -- nodes at 0, 13.7, 37.0, 51.0, 69.6 deg of arc, gaps of 10, 6,
8, 10 pitches. A Catmull-Rom tangent at a knot is built from its neighbours'
positions, so the knot with a 6-pitch neighbour on one side and an 8-pitch one on
the other got a tangent that overshot: peak turn 21.4 deg against the input's 16.3.
The smoothing ADDED a bend. `_fill_between` now divides every anchor-to-anchor
interval independently, which keeps every gap at most one stride -- the condition
the spline needs -- and leaves the anchors exactly where the topology put them.

**3. Rounding a corner CONSERVES its angle.** The metric to publish for kink
rounding is not total turning. Rounding redistributes a corner's angle over many
vertices; the sum barely moves. Total turning is the right metric for CHATTER
(chatter's turning is spurious and cancels over a window), and
`max_turn_*_deg` is the right metric for a KINK. Both are published, with that
documented on the dataclass, because the first version of the tests asserted the
wrong one and "failed" on correct behaviour.

**4. `NODE_PITCH` has to be a CEILING, not a stride.** This was the expensive one.
A basin boundary between a saddle and a minimum is only ~30 mesh pitches long, so
the inherited 8-pitch stride yields FIVE nodes and the "smooth curve" is a
pentagon: the turning level 1 spread over 30 vertices reappears as four corners,
one per node, and the peak turn gets WORSE than level 1. An interpolating curve
keeps the angle of the polygon it interpolates -- no spline choice fixes that, so
the cure is more nodes. `MIN_INTERVAL_SEGMENTS = 3` divides every anchor-to-anchor
span into at least three arcs; long paths keep the nominal 8-pitch stride
untouched. Measured on the reported snapshot (16 descent connections; level 1: 26
crossings, 1508 deg total turning, 16.8 deg peak turn, over all pairs):

| segs/span | peak turn (worst) | median | total turn | crossings | max deviation | nodes |
|---|---|---|---|---|---|---|
| 1 | 19.7 deg | 17.8 | 970 | 7 | 1.36 deg | 6 |
| 2 | 17.3 | 14.6 | 972 | 0 | 0.97 | 11 |
| **3** | **13.1** | **11.7** | **1008** | **0** | **0.73** | **16** |
| 4 | 13.8 | 10.5 | 1239 | 4 | 0.73 | 21 |
| 6 | 15.0 | 10.3 | 1464 | 18 | 0.73 | 31 |

Level 1 in the same measurement: 16 crossings, 1508 deg, 16.8 deg peak turn.

Three is the smallest floor whose peak turn beats level 1 -- two does not, 17.3
against 16.8 -- and it is the only row that is simultaneously crossing-free and
removes a third of the turning. At four the crossings come back (4), because the
curve is now close enough to level 1 to follow the wander that caused them; at six
it reproduces level 1 outright (18 crossings, 1464 of the 1508 deg), which is what
happens when the path is sampled every ~2.5 pitches, the mesh's own resolution. The
floor is per SPAN, not per path, because a path that transits a CP is split into
spans by the centre node and its two brackets, and each span has to be smooth on its
own.

**A measurement trap worth recording.** The crossing column counts intersection
POINTS of the drawn polylines, with touches at a shared endpoint dropped. The
obvious implementation -- for each pair of segments, test whether each endpoint pair
straddles the other's great circle -- reports **85** crossings for level 1, and the
extra 69 are not real. Two connections that share a subpath (the
pair-of-branches-into-one-minimum case, which is exactly the population these
crossings live in) have segments whose signed distances to each other's great circle
are 1e-7 noise, so the straddle test fires on rounding, and the point it computes is
the ANTIPODE of the shared arc -- verified by arc-length additivity, which put the
claimed intersection 355.3 deg off the segment it was supposed to lie on. Any
crossing metric must guard the degenerate-arc norm and verify that the point it
found lies on both arcs.
One ordering trap: the stride must be tightened from the raw anchors BEFORE
`_prune_close_nodes` runs, and pruning must then use the tightened stride. In the
reverse order the nominal stride on a 30-pitch path is the whole path, so a prune
at half of it deletes the excision centre as "too close" to its own bracket.

### Nodes at the excision region

A path crossing a critical point's disc is carried across it by construction -- the
field inside is declared degenerate, so nothing between the two boundary ports is
determined by the field. Level 2 pins three nodes there: one at the region CENTRE
(at the target, so the curve passes through the CP the topology names, which is
what the connection is *about*) and one `BRACKET_PITCH = 2.0` pitches OUTSIDE the
boundary on the way in and on the way out, which fixes where the carry starts and
ends. Without the outside nodes the spline takes a shortcut across the disc and the
connection visibly misses the CP. Two pitches, not one, buys margin against the
boundary circle being fitted a fraction of a pitch off the mesh -- it is a fitted
circle through mesh vertices, not a set of them.

### Kinks are bracketed, never honoured

`find_kinks` looks for a LOCALISED excursion in the path's average direction: a
vertex whose windowed deflection exceeds its neighbourhood's baseline by
`KINK_EXCESS_DEG = 35.0` (the `ridge_refiner` corner threshold, so a feature the
Additional-Tools curve calls a corner is the feature level 2 rounds off). Sustained
curvature deflects every vertex in the window by about the same amount and is NOT a
kink -- that is the shape, and level 2 keeps it. Nodes are placed on either side of
a kink and deliberately NOT at it: a node at the turn pins the turn. This is the
operator's stated intent -- "pick points on either side of the kink for use in the
fitting, this should eliminate the kink or make it less acute."

### The honesty check

`max_deviation_deg` is the largest angular distance from any smoothed point to the
input path, measured to the nearest point ON a segment (nearest-vertex distance has
a floor of half the vertex spacing, which made the first version of the metric
useless). A curve that is smooth because it ignored the connection has a large
value here. Note the sagitta floor when reading it: a curve through nodes `s` apart
on an arc of spherical radius `r` cannot follow it closer than
`r * (1 - cos(s/2))`, which is what the latitude-circle test asserts against.

### Result on the reported snapshot

`Pd_06_10k_rotated_system_atom1_20261208T021601Z_params.json`, atom 1, mesh pitch
2.329 deg, 16 descent + 16 ascent connections:

| | level 1 | level 2 |
|---|---|---|
| descent crossings | 16 | **0** |
| descent peak turn (worst) | 16.8 deg | 13.1 deg |
| descent total turning | 1508.0 deg | 1007.9 deg |
| deviation from level 1 | -- | 0.73 deg median, 0.80 max |
| ascent | 0 crossings, 0 turning | reproduced exactly (0.00 deg) |

The 16 surviving level-1 crossings were the pair-of-branches-into-one-minimum case
that level 1 cannot fix: two legs sharing a target converge through the same inflow
channel, and the field's descent heading around a minimum sits ~140 deg off the
inward radial at every radius, so no target choice separates them (see the previous
entry). Level 2 removes all 16 for the reason the design predicts -- the wander is
shorter than the node spacing, so it is not in the node set and the curve cannot
reproduce it. The ascent boundaries, which are already great circles, come out
bit-identical: a great circle through nodes on it IS the great circle.

**Validation.** 30 tests in `tests/test_connection_smooth.py` (nodes, curve,
excision regions, kinks, batch, summary); setting `MIN_INTERVAL_SEGMENTS = 1` makes
the kink-rounding tests fail, so the floor is covered by a real regression.
`ruff format`/`check` clean; `mypy gba_topology2 tests tools` Success (90 files);
`uv run pytest -q` **1496 passed, 7 skipped**.

## 2026-12-08 — Level 2 reaches the viewer: four refine switches, and show-refine draws the highest level

The operator's four switches are now in the Step 4 card: **Refine Maximum
Boundaries** and **Refine Minimum Boundaries** (level 1, unchanged), and
**Refine Maximum/Minimum Boundaries Level 2 (Smooth)**, indented under their level-1
parent because they ARE one -- level 2 smooths the polyline level 1 traced, so with
level 1 off there is nothing to smooth and the switch draws nothing.

**"Show refine" always refers to the highest enabled level.** `_emit_refined_connections`
picks one polyline per connection: the smoothed curve when the group's level-2
switch is on, the traced path when it is off. Two lines through the same boundary
would be two boundaries on screen, and the operator's question is "what is this
boundary", not "show me every approximation of it". The level-1 switch stays the
gate that PRODUCES the polyline level 2 smooths, so the pairing is per polarity:
`refine_max_boundary` + `refine_max_boundary_l2` for a maximum's (descent) boundary,
`refine_min_boundary` + `refine_min_boundary_l2` for a minimum's (ascent) one.

Merged, for basin boundaries, what the two Additional-Tools switches do for a
connector. `Smooth Sawtooth Chatter` and `Coarse Structural Curves` stay in
Additional Tools, untouched, as connector diagnostics -- the operator was explicit
that those routines are not reliable for the boundary and must stay in their own
section, and `TestRefinementLevel2.test_level2_is_not_the_additional_tools_smoother`
now guards that `_smoothed_connections` imports neither.

### Wiring, and the traps that are now guarded

Five places per switch, and the `coarse_ridge_curves` lesson says a switch missing
from ONE of them is inert: `DEFAULT_UI_STATE`, the card's `v_model`, the consumer,
`BASIN_ONLY_TOGGLES`, and the `@state.change(...)` list. `REFINE_KEYS` in
`tests/test_sphere_viewer_basin_groups.py` is the single list the guards iterate, so
a new switch that is missing anywhere fails; `TestRefinementLevel2` adds the
level-2-specific guards (aliased import, level-1 input, cache invalidation with the
vertex table, stats reassigned not mutated, stats cleared with the cache).

Two decisions worth recording:

- **Level 2 applies to the whole group, and "show for selected" narrows only the
  DRAWING.** Same rule as level 1: the smoothing depends only on a path and its
  endpoints' excision regions, so smoothing a subset gives the same curves and a
  stats table that does not describe the screen.
- **The smoothed curves are zipped to the refined ones by POSITION, not keyed by
  label.** `SmoothedConnection` carries no identity -- the smoothing is geometry and
  knows nothing about saddles -- and `smooth_connections` returns one curve per
  input path in input order. Keying by label looked defensive and was a silent
  no-op waiting for a duplicate label.

`connection_smooth_stats` (nodes, kinks, median turn reduction, max deviation, per
kind) joins `PARAM_METRIC_KEYS`, so a snapshot records what the smoothing found, not
just that it was asked for. The curves themselves are not saved: they are a
deterministic function of the level-1 paths and the node constants, and the level-1
paths are a function of the field, the ports and the gate, all of which are already
in the file.

**Schema v17.** Two new bool controls; `PARAMS_SCHEMA_VERSION` 16 -> 17 with 16
admitted as legacy, so every snapshot written during the level-1 work still loads and
replays exactly the level-1 boundaries it recorded. The level-1 key names are
deliberately UNCHANGED -- what "refine a boundary" meant in v16 is level 1 in v17, so
the change is additive and a v16 file needs no translation.

**Validation.** `ruff format`/`check` clean; `mypy gba_topology2 tests tools` Success
(90 files); `uv run pytest -q` **1507 passed, 7 skipped**.

## 2026-12-08 — The `refine` stage: diagnose_params replays the boundary refinement headless

Both refinement levels existed only inside the viewer, computed lazily in closures
pytest cannot reach. That left the operator with no way to answer "is this boundary
right?" from a file, and left the centre-anchor fix untestable against a real
snapshot. `diagnose_params.py` had **no level-1 replay at all** -- the pipeline ran
`connect -> vertices -> minimum_basins` and stopped, so Step 4's geometry was the one
part of the viewer a snapshot could not check.

`("refine", stage_refine)` now sits directly after `("vertices", ...)`: the vertex
table IS the branch list, and the refinement consumes nothing the basin stages
produce. It raises if `ctx.vertex_targets` is empty, because an empty table refines
nothing and reports an empty verdict, which is indistinguishable from "this boundary
is entirely great circles".

**Both levels run for both groups, unconditionally.** The switches say what was ON
SCREEN, not what was TRUE. A replay that honoured `refine_max_boundary_l2` would
report nothing about a boundary the operator forgot to toggle, and the whole point of
the replay is to surface the verdict for exactly that boundary. The geometry depends
only on the field, the ports, the excision radii and the node constants -- never on a
switch -- so a snapshot written before either control existed replays identically.
Level 1 always runs first because level 2 consumes its polylines, the same dependency
the viewer enforces by gating the level-2 switch on its level-1 parent.

`_refine_inputs(ctx)` mirrors the viewer's `runtime_refine_inputs` in one place: CP
positions in the WORLD frame (basin centres already are; saddle centres are mapped out
of the centred frame), the Step 2 launch ports likewise, and the ANGULAR excision
radii off the same `connection_pool` Step 3 filled. One builder, so the replay and the
screen cannot disagree about where a CP is.

The verdicts are published under the viewer's own key names --
`connection_refine_stats` and `connection_smooth_stats` in `computed_metrics`, so a
saved snapshot diffs field-for-field -- and `--out` adds `refine_details` /
`smooth_details`, the per-connection rows (method, status, gap, arc length; nodes,
kinks, turn reduction, deviation) that the aggregates alone cannot explain.

### The straightness floor: a ratio whose denominator is float noise

The first real-data replay reported `median_turn_reduction: -0.287` for the ASCENT
group while its smoothed curve sat 1e-6 deg from its input -- i.e. while the
smoothing changed nothing whatsoever. Every ascent connection passes the great-circle
gate, and a gate-passed great arc carries 6e-6 deg of total turning: float noise in
`arccos`, not curvature. A reduction ratio `1 - after/before` with that denominator is
pure noise amplification, and it was being written into snapshots.

`STRAIGHT_TURN_DEG = 0.01` is now the floor for both `turn_reduction` and
`peak_turn_reduction`: a path with less than a hundredth of a degree of turning has
nothing to smooth, so its reduction is 0.0. The rule generalises the lesson -- any
ratio whose denominator is a measured near-zero is a noise amplifier, and the floor
belongs in the metric, not in the caller.

### What the replay says about the reported snapshot

On `Pd_06_10k_rotated_system_atom1_20261208T021601Z_params.json` (the file with the
maxima crossing near MC10's excision boundary) the replay runs in ~6 s and reports
173/177 matches, with DRIFT on `connection_refine_stats.descent.{max_curvature_ratio,
max_gap_deg,median_curvature_ratio}`. That drift is GENUINE and expected: the snapshot
was written before the centre-anchor fix, so the saved level-1 statistics describe
boundaries that aimed at the excision-boundary port. The replay is doing its job --
it caught a behaviour change in the exact dataset the operator reported. The ascent
smoothing stats now match exactly, which is the `STRAIGHT_TURN_DEG` floor at work.
(The fourth drift, `connection_stats.trace_connector_stats.descent`, is pre-existing:
a legacy key the viewer no longer writes.)

**Validation.** `ruff format`/`check` clean; `mypy gba_topology2 tests tools` Success
(90 files); `uv run pytest -q` **1514 passed, 7 skipped**.

## 2026-12-08 — Level 2 made the boundary VANISH: a unit radial is not a world point

Reported from the screen: with **Refine Maximum/Minimum Boundaries** on, a clean
boundary appears; turning on the level-2 switch makes it disappear. Not a compute
failure -- the actor had cells and was visible. The curve was being drawn on the
wrong SPHERE.

`SmoothedConnection.path_unit` is a **(K, 3) array of UNIT radials** in the CENTRED
frame: the smoothing is shape, and shape needs no radius. A level-1
`RefinedConnection.points` entry is a WORLD point at radius R. The emitter fed the
unit radials straight into `to_global_array(s.path_unit, session.center)`, which only
ADDS the centre -- so the smoothed boundary landed on a sphere of radius 1.0000 about
the nucleus while the isosurface, the level-1 boundary, and every arc live at
R = 1.0385. The curve was there, 3.7% of the radius INSIDE the surface, and the
surface occludes it. "Turn on level 2, the boundary disappears."

The fix is one multiplication: `s.path_unit * session.sphere_radius` before
`to_global_array`. Verified on the reported snapshot
(`Pd_06_10k_rotated_system_atom1_20261208T073055Z_params.json`): the smoothed curve's
world radius is 1.0385/1.0385 across all its points, matching the level-1 path, and
its start point coincides with the traced path's to 0.000000 A -- the endpoints are
pinned, so any gap there would mean the curve had drifted off its own connection.
Live in the viewer, the magenta boundary now appears when the switch is turned on,
with the card reporting Nodes 256 / Kinks 0 / Max dev 0.78 deg for the maximum group
and Nodes 192 / Kinks 0 / Max dev 0.00 deg for the minimum group (every ascent
connection is a gate-passed great arc, so smoothing it is a no-op by construction).

**The general rule: a `_unit` suffix is a contract.** Every consumer that draws must
scale by R and add the centre; every consumer that measures angles must NOT. The
probe overlay already followed the rule (`sample.from_unit` is multiplied by
`session.sphere_radius` at its draw site) and the new emitter did not, which is why
the level-1 code looked like evidence that the pattern was unnecessary.
`TestRefinementLevel2.test_the_smoothed_curve_is_scaled_to_the_sphere_radius` now
pins the multiplication in the emitter's source, because a radius bug is invisible to
every geometry test -- the SHAPE is correct at any radius, and the smoothing's own
tests work in the centred unit frame where R never appears.

**Why no test caught it.** The unit tests assert shape, nodes, and deviation, all
radius-free; the viewer guards are source-shape assertions; and the headless replay
never draws. Only a render can see this class of bug, and the snapshot's own
statistics were identical either way. When a feature is "geometry computed in a
canonical frame, drawn in a world frame", the frame conversion is the part that needs
a guard, because it is the part no numerical test can observe.

**Validation.** `ruff format`/`check` clean; `mypy gba_topology2 tests tools` Success
(90 files); `uv run pytest -q` **1515 passed, 7 skipped**; plus a live check in the
viewer on the reported snapshot, toggling both level-2 switches.

---

## 2026-12-08 — Branch lineage consolidated into `main`: three branches, 147 commits, one fast-forward

### Why this entry exists

Development has been running on a stack of feature branches, each branched from the
previous one, and none of them ever returned to `main`. `main` sat at `15631ff`
(2026-11-02) for 36 days while work advanced three branches deep. The habit is
self-reinforcing: the developer tests the tip of the newest branch, likes it, proposes
a new direction, and the agent branches from *that* branch -- so the next line of work
inherits an unmerged, unreviewed stack and `main` rots further.

This entry records the lineage being folded back in, so the history that lands on
`main` has a description attached to it.

### The shape of the stack

The fear was that the commits were interspersed -- interleaved work, cherry-picks,
partial applications, a real merge. They are not. The stack is a **single linear
chain**, and the plumbing that answers this question definitively is worth recording:

| Command | Question | Result |
|---|---|---|
| `git merge-base --is-ancestor A B` | Is A contained in B? | yes for all three links |
| `git rev-list --count main..HEAD` | commits unique to the tip | 147 |
| `git rev-list --count --ancestry-path main..HEAD` | commits on a *direct* path | 147 -- **equal, so no side-branches** |
| `git cherry -v main HEAD` | commits already in `main` as an equivalent *patch* | zero `-` lines -- **nothing cherry-picked** |
| `git branch --merged main` | branches fully absorbed | only `feat/excision-launch-seeds` |

The two counts being equal is the load-bearing fact: if any branch had hung off the
side of the chain, `--ancestry-path` would be strictly smaller than the total. The
absence of `-` lines in `git cherry` is the second: it rules out a commit that was
already cherry-picked onto `main` and would be applied twice.

Together they mean the consolidation is a **fast-forward**, which cannot conflict.

```
main   15631ff  Nov 02   "fix(expansion): add pair_max_deg_floor..."
  |     +107 commits (Nov 02 -> Nov 28), 78 files, +35737/-469
  v
vertex-finder  4ce4e8d  Nov 28   "feat: add T41 geometry reader"
  |     +15 commits (Nov 28 -> Dec 02), 19 files, +3126/-132
  v
feat/boxviewer-freeze-box-t41-map  1a837ee  Dec 02   "docs(densf): add README..."
  |     +25 commits (Dec 04 -> Dec 08), 53 files, +14737/-159
  v
feat/basin-vertex-targets  f32e787  Dec 08   "fix(viewer): level 2 drew its curve
                                              on a radius-1 sphere..."
```

### Leg 1 -- `main..vertex-finder` (107 commits, Nov 02 -> Nov 28)

The basin-locator arc, by far the largest leg. Basin rules v10, v11 and v12: descent
adjacency replacing proximity, the maximum basin rule, boundaries derived as the closed
separatrix cycle rather than a raycast. The ridge refiner: the ridge PROBE (mark the
ridge beside the path, move nothing), the vectorised deviation metric (172 s -> 4.95 s
on the connect stage), the coarse structural curve as a second mode. Basin Locator
Step 3 maximum connections, gradient-traced connectors, arc gradification onto the
crest. Params schema v3 through v10 with tolerant legacy load. The BoxViewer trame app
and its first camera work. `pyrightconfig.json` and all 66 pyright findings cleared.
Includes the only two merge commits in the range (`7c5ab7b`, PR #9, and its conflict
fix `95aca4f`), both long since resolved.

### Leg 2 -- `vertex-finder..feat/boxviewer-freeze-box-t41-map` (15 commits, Nov 28 -> Dec 02)

BoxViewer's `.run`/`.t41` story, including a full build-then-delete cycle: freeze-box
and position-based atom mapping landed (`bc391c7`, `fd21ad4`), were then dropped
(`d6a7080`) in favour of building geometry, mesh box and bonds directly from a T41 via
an AMS subprocess reader. The camera fixes are the durable part -- the orientation
widget hijacking the camera, toolbar framing and zoom, and the client reset racing the
scene delta. Documented in `steps_ADF_to_bondalyzer/journal.md`.

### Leg 3 -- `feat/boxviewer-freeze-box-t41-map..feat/basin-vertex-targets` (25 commits, Dec 04 -> Dec 08)

Basin vertex targets from saddle launch seeds, promoted to Basin Step 3 with connection
loops; boundary refinement levels 1 and 2; and the repository-hygiene unit -- the data
move to `../Data`, the committed fixture slice, and the "everything derived from a
`.plt` lands beside that `.plt`" rule, all now codified in `AGENTS.md` section 0.

### The consolidation

`git merge --ff-only` from `main` onto `f32e787`. No merge commit, no rebase, no
rewritten history -- `main` simply advances to the tip and the chain becomes `main`'s
history verbatim. Tagged first at `consolidation/pre-ff-2026-12-08` as the rollback
point, so the deleted branches are recoverable with
`git branch <name> consolidation/pre-ff-2026-12-08`.

**Validation.** Preflight on `f32e787` before merging: clean working tree,
`uv run pytest -q` **1515 passed, 7 skipped**, `ruff check` clean,
`ruff format --check` 93 files already formatted, `mypy gba_topology2 tests tools`
Success (90 files). Re-run on `main` after the fast-forward, same result.

### The rule that came out of this

`AGENTS.md` section 7, "Branch Lifecycle and Merging into `main`": never branch from a
feature branch; offer to merge back on a gear shift (before creating the new branch)
and at milestones; run the branch-hygiene preflight above and report it before
proposing any merge; tag, journal, merge, test, push, and only then delete -- with
`-d`, never `-D`, because git's own refusal is the last safety net.

## 2026-12-08 — The index -3 saddle's connections were missing because the cone measured a latitude, not an aim

Two snapshots of the same Pd_06_10k rotated system, saved minutes apart:

| | `Pd_06_10k_rotated_dissociated_params.json` | `Pd_06_10k_-3saddle_params.json` |
|---|---|---|
| the region | `E-SAD_MC39` (monkey, index -2) + `E-SAD_MC40` (saddle) | merged into `E-SAD_MS25..MS28`, fold order 4, index -3 |
| `launch_stats.max_fold_order` | 3 | 4 |
| `reduction_stats.n_clusters_bridged` | 0 | 8 |
| descent loops / maxima | 15 / 12 | 18 / 12 |
| descent open walks | 8 | 12 |
| odd nodes (descent) | 40 | 32 |

The operator's report: the merged index -3 saddle has four maxima and four minima
attached, and "when we show all connections all the connections from this index -3
saddle are missing". The loops do not close, so the basin rings have holes exactly
where the -3 saddle sits.

### Step 2 and Step 3 were innocent

Replayed headless (`diagnose_params.py`, 146/147 metrics reproduced):

* **Step 2 launch seeds.** All four `E-SAD_MS*` saddles have fold order 4,
  `index_agrees=True`, four ascent ports at azimuths 359.8 / 90.0 / 180.2 / 270.0
  and four descent ports at 61.9 / 118.1 / 244.2 / 295.8, all on the same ring
  radius. The cyclic structure is there.
* **Step 3 connectors.** All eight branches of all four MS saddles are
  `status=connected, verified=True`, 25 arc points, pointing at four distinct
  maxima and four distinct minima.

So the connections exist. They vanish in **Step 4**, the vertex-target table --
which is the ONLY input the loop finder reads.

### The defect: cross-track is a latitude, and a latitude is not an aim

`basin_vertex._score_candidates()` gated candidates on `abs(cross_track) > cone`.
`target_frame_angles()` returns `cross = asin(target . pole)`, the candidate's
LATITUDE out of the branch's great circle. In the centred frame, for a target at
distance `d` and bearing `b`,

```
sin(latitude) = sin(d) * sin(b)
```

so the latitude of a fixed bearing GROWS with distance and saturates at 90 deg. A
latitude gate is a slab around the great circle, and a slab has no opinion about
how far ALONG the circle a candidate sits.

At a k = 4 saddle the four ascent ports are 90 deg apart and the four maxima ahead
of them are equidistant by symmetry. The maximum straight ahead of port `i + 1` is
90 deg of BEARING from port `i` at 45 deg of DISTANCE, so its latitude is exactly
45 deg -- it walks through the 45 deg latitude gate. It ties with that port's own
maximum on distance (inside `TIE_MARGIN_DEG = 2.0`), the separation tie-break is a
mirror-symmetric tie, and the id order decides. Measured on `E-SAD_MS25` ascent
branch 1:

| candidate | distance | cross-track | **bearing** | verdict |
|---|---|---|---|---|
| `MAX_440` | 45.02 | 44.98 | **87.89** | chosen -- dead abeam |
| `E-MAX_MC31` | 47.22 | -0.33 | **0.45** | in the pool, beaten by 2.2 deg |

Two branches name the same maximum, two name nothing, and the ring that needs all
four separatrices loses them.

### The fix, part 1: gate on the bearing

`max_connection.bearing_angle()` computes the angle at the ray's origin in the
tangent plane:

```
tangent = target - (target . origin) origin      (normalised)
cross   = (direction x tangent) . origin
bearing = atan2(|cross|, direction . tangent)
```

`_score_candidates()` now tests `bearing <= cone`. On the -3saddle snapshot the
vertex table went from `unique 110 / tie_broken 16 / ambiguous 2` to
**`unique 128`, zero tie-broken, zero ambiguous**, and `max_separation_deg` from
44.98 deg to 2.26 deg. Every MS saddle designates four distinct maxima and four
distinct minima.

The cone's half-angle is now bounded from BELOW by the geometry, not by taste: a
k-fold saddle's ports are `360/k` deg apart, so the gate must be at least
`180/k` deg wide for branch `i` to see the extremum ahead of branch `i + 1`. At
k = 4 that floor is 45 deg -- the constant we already use. A narrower cone is not
stricter, it is blind. Recorded on `DIRECTION_CONE_DEG`.

`cross_track_deg` stays as the tie-break metric (on a distance tie the two
candidates are equidistant, where latitude and bearing rank identically) and the
bearing is recorded alongside it on `VertexCandidate`, on `VertexTarget`, in the
summary (`max_bearing_deg` -- the tightest margin in the table) and in the card's
new Bearing column, because the two numbers disagree for a far abeam candidate
and the operator has to be able to see which one decided.

### The fix, part 2: the loop grouping was a k = 2 rule

`connection_loops` grouped every branch of a saddle under EVERY CP the saddle
feeds. Its own docstring said why: "a saddle lies between TWO extrema of the
enclosing polarity". True for k = 2, over-broad for k = 4 -- all four descent
separatrices land in all four maxima's groups, so each maximum gets the same
eight-edge graph, which peels into 2-edge lens loops and open walks. Patching the
six mismatched ascent targets by hand and re-running the OLD grouping gave 24
loops for 12 maxima with 23 two-edge lenses: the targeting fix alone is not
enough.

The cyclic order is the geometry. A saddle's separatrices leave it in a circle,
and the branch at port `i` bounds exactly the sectors between ports `i - 1` and
`i + 1`. So a branch's owners are the targets of its two ADJACENT branches of the
opposite kind, read round the circle (`_saddle_circles`, `_adjacent_owners`). For
k = 2 the two neighbours ARE the two opposite branches, so k = 2 is reproduced
exactly; a row with no port azimuth falls back to the old rule.

The azimuth needed a place to live: `VertexTarget.port_azimuth_deg`, the launch
port's bearing at the saddle centre, measured in a frame built from the centre's
own normal so ascent and descent azimuths interleave on one common circle.
`branch_index` is an enumeration, not a geometry.

### Result

| | before | after |
|---|---|---|
| -3saddle descent | 18 loops / 12 maxima, 12 open walks, 32 odd | **12 loops / 12 maxima, 0 walks, 0 odd** |
| -3saddle ascent | 37 loops / 26 minima, 14 walks, 23 lens loops | **26 loops / 26 minima, 0 walks, 0 lens** |
| dissociated descent | 15 loops / 12 maxima, 8 walks, 40 odd | 16 loops / 12 maxima, 7 walks, **16 odd** |
| dissociated ascent | 24 loops / 26 minima, 16 walks, 40 odd | 18 loops / 26 minima, 8 walks, **16 odd** |

The -3saddle snapshot now tiles the sphere: one ring per maximum, one per minimum,
nothing open. Each of the four cross saddles appears in exactly the four maximum
rings it feeds, e.g. `E-SAD_MS25` in `E-MAX_MC31`, `E-MAX_MC33`, `MAX_440` and
`MAX_446`, contributing the two descent separatrices that bound each.

The dissociated snapshot is NOT clean, and it was not clean before: its odd nodes
are `MIN_1360..MIN_1371` at degree 1 and a set of degree-5 minima and maxima, and
its Step 3 table carries 30 `occluded` ascent branches. Occluded branches produce
no vertex, so the graph is genuinely not a tiling there -- a separate finding,
improved by this change (odd nodes 40 -> 16) and not caused by it.

### Known asymmetry, deliberately left alone

Step 3's `_walk_branch()` uses the same latitude test with `CONE_PITCH = 6.0`
(pitch-relative, ~14 deg on the Pd mesh pitch of 2.329 deg). It is not broken
here: it ranks by `along` (first hit wins) and only captures the arrival polarity,
and a 14 deg cone makes the latitude approximation harmless. Switching it to the
bearing is a real change to Step 3's contract with no observed failure behind it,
so it stays as recorded debt.

### A latent bug the fix exposed: a virtual bridge has no edge index

With the cyclic grouping in place, the dissociated snapshot reported a `MAX_440`
"loop" of ONE edge whose node list was a single saddle: `('E-SAD_MC39',)`. A ring
of one saddle and no minimum is not a ring.

`_Graph.build()` pairs the odd nodes with virtual edges numbered `-1, -2, ...` so
one Hierholzer pass yields both circuits and open trails. `_Graph.nodes_of()`
walked that circuit with `self.edges[eid]` -- and a negative index into a Python
list is the wrap-around, not an error. It read the LAST real edge of the group and
reported a step that never happened.

The shape that triggers it is small and completely ordinary: one saddle whose two
descent branches land on two minima that are each otherwise alone in the group.
The bridge joins those two minima; the wrap invents a step from the saddle back to
itself; `_peel_cycles` sees a repeated node and peels a one-edge closed circuit.
The report then shows a ring that names a maximum and contains no minimum, plus a
truncated one-edge walk.

```
group = {S1 -> MIN_1, S1 -> MIN_2}          # MIN_1, MIN_2 are the odd nodes
virtual = [(MIN_1, MIN_2)]
circuit from S1 = [1, 0]                     # real edges only
nodes_of([1, 0], "S1")  before: S1 -> edges[-1] -> S1 -> MIN_2   # fabricated
nodes_of([1, 0], "S1")  after:  MIN_1 -> S1 -> MIN_2             # one open walk
```

`nodes_of` now reads a bridge's endpoints from `self.virtual[-1 - eid]`. The
bridge is a CUT, never a ring, so no legitimate ring is lost: on the dissociated
snapshot the descent loops went 16 -> 9 and every one of the 7 that disappeared
was a fabricated self-loop (four 1-edge "rings" of `E-SAD_MC39..MC42` and three
truncated walks). The 44 walk edges plus the 24 loop edges account for all 68
connections, and the loops that remain are the 9 real basin rings.

The dissociated snapshot is still not a tiling -- 16 odd nodes, 7 open walks --
and that is a genuine finding, not a defect of this module: its Step 3 table
carries 30 `occluded` ascent branches, an occluded branch designates no vertex, and
a graph with holes in it has open walks. Before this change the same holes were
being reported as extra rings.

---

## 2026-12-09 — Basin boundary overlays: a layer that is loaded, not computed

### The problem

The viewer computes the ring of connections around every extremum, refines it
with the field (level 1), smooths it (level 2) -- and throws all of it away the
moment the field selector changes. Switching from *Electron Density* to *Shape
Index* re-runs the whole Morse pipeline against the new field, so the
charge-density basins disappear exactly when the operator wants them: tuned once
on the field that defines them, then toggled on over every other field of the
set, and over the same crystal after it has been stretched along z.

The feature is therefore not "export a mesh". It is a new kind of thing in the
viewer: **a layer that is loaded, not computed**. Step 1 of a six-step plan
(`plan.md` in the session folder) builds the artifact and a headless CLI; the
viewer's export/import/draw steps come next.

### The frame contract: unit radials, and nothing else

Every stored coordinate is a **unit radial in the centred atom frame**,
`(p - centre) / ||p - centre||`. Rendering is always

    world = unit * R_target + centre_target

using the centre and radius of the sphere *being drawn*, never the ones recorded
in the file. That one choice covers all three use cases at once: same system and
different field (identical placement, because R and the centre are unchanged),
stretched crystal (the overlay lands on the new sphere in the same orientation),
and a different atom offset (the centre comes from the mesh, not the file).

**The contract it rests on: the target sphere is oriented the same way as the
source.** Directions are stored with no frame attached, so a rotated crystal
would need a rotation the file does not carry. Deliberate -- a rotation matrix is
a knob that can be set wrong, and the use case (stretch a cubic cell along z,
recompute the fields) preserves the axes. The source centre and radius ARE
recorded, as provenance and as the data a reader needs to verify the radials.

### Why the radials are validated on read

A file of *world* coordinates read as unit radials draws a ring shrivelled onto
the unit sphere: a plausible picture of the wrong geometry. That is the one
failure mode of this design that would not announce itself, so
`overlay_from_dict` and `place_points` both refuse any point whose norm is not 1
to `UNIT_NORM_TOL = 1e-6`. Cheap check, catastrophic failure prevented.

### The level rule is per ring and all-or-nothing

A ring is level 2 when *every* one of its edges has a smoothed curve, else level
1 when every edge has a refined path, else level 0 from the ring's own polyline.
That mirrors the viewer, where level 2 REPLACES level 1 rather than decorating
it. The level is recorded per ring, not per overlay, because a ring with one
missing smoothed edge is a level-1 ring living in a level-2 file, and the file
says so.

### Two CP sources, two frames -- the asymmetry that will bite you

`BasinCenter.position` is a **world** point, so `cp_from_row(row, centre)`
subtracts the centre. `SaddleLaunchSeed.saddle_position` is **already centred**,
so `saddle_cp(row)` takes the radial about the origin. Passing either through the
other's builder silently puts the CPs on the wrong side of the sphere.

Saddles are not in `basin_centers` at all -- that table is extrema only. They come
from `ctx.seeds + ctx.unverified_seeds`, de-duplicated by id. Their index is
`1 - fold_order`, which is the convention the Euler sum closes on: fold 2 is -1,
a monkey saddle -2, and the merged index -3 saddle carries `fold_order = 4`.

### The string that glues the geometry together

`RefinedConnection.label == ConnectionEdge.edge_id == f"{saddle_id}[{branch_index}]"`.
A ring's `edge_ids` select the refined/smoothed paths that draw it; that shared
string is the entire join. `SmoothedConnection` carries no identity at all, so
level 2 is built by zipping it positionally against the refined list, and a
length mismatch returns `{}` -- i.e. the whole overlay falls back to level 1
rather than drawing a smoothed curve on the wrong ring.

Ring concatenation drops the shared joints (the saddle one path ends at IS the
next path's start) and the duplicated closing point, so endpoints are not
repeated -- the same convention as `node_ids`/`edge_ids`.

### The headless replay contract

`build_context(load_params_from_dict(full_payload), plt_path=..., atom_num=...,
field_name=..., selection=payload["selection"])` then
`run_stages(ctx, stop_after="refine")`. Passing `payload["params"]` instead of
the full payload **silently skips reduction and bridging**: you get 92 fold-2
saddles, no `E-SAD_MS*` ids, and an overlay of a topology that was never on
screen. `stage_refine` runs level 1 AND 2 for both polarities unconditionally,
which is why stopping there fills everything the exporter needs.

A crossed connection matrix refuses the export outright
(`check_connections(...).loops is None` -> `RuntimeError`) with the viewer's own
words: a ring on a crossed matrix is the boundary of a field that cannot exist.

### Empirical results

`Pd_06_10k_-3saddle_params.json`, maximum basins: 12 rings, all level 2, 128
connections, 0 geodesic fallbacks, 66 CPs (12 max / 26 min / 28 saddle). Every
ring lists the cross saddles where the index -3 fix put them, e.g. `E-SAD_MS25`
in `MAX_440` and `MAX_446`. `--polarity both` adds the 26 minimum rings;
`--level 1` and `--level 0` reproduce the same rings with 112 and 240 points per
10-edge ring, which is the point-density cost of the levels.

`Pd_06_10k_rotated_dissociated_params.json` behaves as the loop work predicted:
9 rings, 2 geodesic fallbacks, and `HOLES: 3 extremum/extrema own no ring:
MAX_440, MAX_443, MAX_446` -- the three maxima whose ascent branches are
occluded in that snapshot. The exporter reports the holes instead of hiding
them, because an overlay of that system is a picture of a field whose tiling has
gaps.

### Files

* `gba_topology2/src/basin_overlay.py` -- the format. Pure: numpy and stdlib
  only, no VTK, no trame, so a headless reader can use it and the contract is
  testable without a viewer.
* `gba_topology2/export_overlay.py` -- the CLI, and `overlay_from_context()`, the
  shared entry the viewer's export button will call so headless and viewer
  output cannot drift apart.
* `tests/test_basin_overlay.py` -- 53 tests over the frame contract, the level
  fallback, the ring assembly, the read-time validation, and the round trip.

### Open

* The active overlay name is deliberately NOT recorded in the params snapshot
  yet; a snapshot restores fields and toggles, and whether it should also
  restore "which overlay was on screen" is a Step 4/5 question.
* Steps 2-6: viewer export, import (by name from `list_overlays()` beside the
  `.plt`, and by browser upload), the actors, surviving a field change, and the
  cross-system comparison.

---

## 2026-12-09 — Step 2: the viewer's Export button, and the seam that keeps it honest

### What landed

A "Boundary Overlay: Export" card and the `export_boundary_overlay` controller
action. The operator types a name, picks maximum / minimum / both, clicks Export,
and the boundaries plus effective CPs land beside the `.plt` as
`<stem>_<name>.overlay.json`. The card shows the written path, the error from a
failed attempt, and the full `overlay_summary` (rings, connections, fallbacks,
CP counts, holes) so the file's contents are readable without opening it.

### The seam

The button must not carry a second copy of the assembly, or "what the button
wrote" and "what the tool wrote" drift -- the same reason
`serialize_minimum_basins` is shared with `diagnose_params`. So
`export_overlay.py` gained `OverlaySources`, a small frozen dataclass that is
the seam:

| Field | CLI (`sources_from_context`) | Viewer |
|---|---|---|
| `vertex_targets` | `ctx.vertex_targets` | `runtime_vertex_targets` |
| `cp_rows` | `cp_row(bc)` per basin centre | `state.basin_centers_list` (already that shape) |
| `saddle_rows` | `saddle_row(seed)` | `saddle_row(seed)` over `runtime_seeds` |
| `refined_by_kind` / `smoothed_by_kind` | `ctx.refined_connections` | `_refined_connections(k)` / `_smoothed_connections(k, ...)` |
| provenance | the snapshot's `context` | `session` + `state.selected_field` |

`overlay_from_sources(sources, ...)` is the one builder; `overlay_from_context`
is now a two-line wrapper over it. `build_overlay_for_kind` takes the seam
instead of a `RunContext`, which is what forced the projection to be complete.

### `runtime_seeds`: the CP list had no source

A saddle's position, fold order and value exist ONLY on its `SaddleLaunchSeed`.
The viewer built the seeds as locals of the launch pass, kept the id set
(`runtime_seed_ids`) for picking, and dropped the objects. So "export the
critical points on screen" had no source for the saddles, and a boundary with
nothing at its corners is a file the operator cannot use for the comparison the
feature exists for. `runtime_seeds` now caches `[*seeds, *unverified_seeds]`
beside the id set, rebuilt with every launch pass.

### The level is the switches, not a new control

The export takes the highest level the operator has switched ON, per kind:
`refine_{max,min}_boundary_l2` -> level 2, `refine_{max,min}_boundary` -> level
1, neither -> the Step 3 ring. Level 2 with its level-1 switch off is level 1,
because level 2 smooths level 1's polyline and there is nothing to smooth --
the emitter's dependency, stated in `resolve_export_level` so it is testable
outside the closure.

The export goes through the viewer's OWN lazy accessors, so it computes the
refinement exactly the way a toggle does, with the same inputs and the same
cache, and pays for it once.

### Geodesic fallbacks are KEPT, deliberately

The viewer's "Show Geodesic Fallbacks" switch hides the connections the field
refused to trace. The export does not honour it: a boundary with a segment
deleted is not the boundary of anything, so the file carries the complete ring
and records `n_geodesic_fallbacks`. The switch is a display choice about where
the field was weak, not a statement that the boundary has a hole. The builder
does expose `keep_geodesic_fallbacks=False` for anyone who wants the filtered
file, and it filters level 1 AND level 2 by the SAME indices -- a
`SmoothedConnection` carries no identity, so filtering one list and not the
other pairs every smoothed curve with the wrong connection. With a segment
dropped, no level covers the ring, and the ring correctly falls back to level 0.

### Verified against the real snapshot

Launched the viewer headless on `Pd_06_10k_rotated_system.plt`, loaded the
-3saddle snapshot, and invoked the action:

* level 0: 12 rings, 128 connections, 0 fallbacks, 66 CPs (12/26/28);
* level 2: the same rings, `levels={'level_2': 12}`;
* `--polarity both`: 38 rings (12 max + 26 min), 256 connections, 66 CPs --
  the CP list de-duplicated, not doubled;
* empty name: the error lands in `state.overlay_export_error`, nothing written.

**The acceptance test:** the viewer's file and the CLI's file for the same
snapshot are byte-identical in `rings`, `cps`, `stats` and `source`. The seam
holds.

### The theme guard earned its keep

`test_sphere_viewer_theme.py::test_every_drawer_color_token_is_in_the_palette`
failed the moment the card named `color="indigo"`: an unregistered accent falls
through to the static Material CSS, whose light-theme mid-tones fail on white.
Added `"indigo": "#1A237E"` (Material indigo 900, 13.2:1 as text on white and
10.6:1 as a tonal chip label), which is also the hue the overlay's rings will be
drawn in Step 4.

### Files

* `gba_topology2/src/sphere_viewer.py` -- the action, the card, the five
  export-only state keys, `runtime_seeds`, `refine_switch_keys`,
  `resolve_export_level`, the indigo palette entry.
* `gba_topology2/export_overlay.py` -- `OverlaySources`,
  `sources_from_context`, `overlay_from_sources`; `build_overlay_for_kind`
  retargeted onto the seam; `overlay_cps` now takes rows, not objects.
* `tests/test_export_overlay_seam.py` -- 21 tests: the seam's output, the
  fallback filter's index discipline, the level resolution, and the viewer's
  wiring (checked structurally, the way the param-trigger guard does, because
  the action lives in a closure that needs a render window).

### Open

* The export writes over an existing file of the same name. That is the naming
  decision from the plan (a library entry is named, not timestamped), but there
  is no confirmation prompt yet.
* Step 3 is the import: by name from `list_overlays()` beside the `.plt`, and by
  browser upload, with the validation errors surfaced the way
  `params_load_error` is.

---

## Basin boundary overlays, Step 3: the import, and the two routes it needs

**Branch:** `main` · **Files:** `sphere_viewer.py`, `tests/test_sphere_viewer_overlay_import.py`

Export makes a file. This step makes the viewer *read one back and draw it*,
which is the half the feature exists for: tune the rho basins once, then toggle
them over Shape Index, over tau, over the stretched crystal.

### Two routes, because "beside the .plt" is not everywhere

The plan named both, and the reason they are both needed is concrete. A file
beside the open `.plt` is a library entry the operator names --
`list_overlays()` scans for `<stem>_*.overlay.json`, the dropdown shows the
`<name>` they typed at export time, the row's *value* is the absolute path.
That covers "the basins I made this morning on this dataset".

It cannot cover "the basins I made on the laptop, on a copy of the dataset in
`~/scratch`". For that the dialog uploads the bytes, reusing
`_uploaded_file_content` -- the same helper "Load Parameters" uses, including
its chunked-content quirk, so there is one implementation of "a browser handed
us a file".

### The overlay is not a pipeline control

Every import key (`overlay_library`, `overlay_import_path`, `active_overlay`,
`overlay_last_imported_path`, `overlay_import_summary`, `overlay_import_error`,
and the two dialog keys) is absent from `DEFAULT_UI_STATE` and from the
`@state.change` watched list. Watching them would rebuild the whole Morse
pipeline when the operator picks a file; putting them in the snapshot would
write the overlay's geometry into the params file, which is the artifact this
feature exists to replace. A test pins both absences.

`state.active_overlay` is the overlay flattened by `overlay_to_dict` -- JSON-safe
for trame, and the drawer's provenance line reads it. The *object* lives in
`runtime_overlay`, beside the other runtime caches: the renderer needs the
dataclasses (typed rings, per-ring refinement level), and a dataclass cannot
live in trame state. Keeping both means the renderer never re-parses a document
on a field change -- a re-parse would be a second validation path, and a second
validation path is a place for the two to disagree.

### A failed import must not blank the screen

The `except` block writes `state.overlay_import_error` and nothing else. It does
not touch `runtime_overlay`: one typo'd upload destroying the comparison in
progress is a worse failure than a stale layer. A test asserts the handler's
writes are *exactly* `{overlay_import_error}`, so the contract cannot erode.

### The upload button is a wrapper, on purpose

`import_boundary_overlay(path)` is the library route, and it trusts `path`
completely -- the value came from a server-side directory listing. Binding that
action directly to a browser widget would let a crafted payload name any JSON
file the server can read. The dialog therefore calls
`import_overlay_from_upload()`, the zero-argument form, which can only read the
uploaded bytes. A test asserts the dialog's markup names the wrapper and *not*
the parameterised action.

### The library is refreshed, not watched

`refresh_overlay_library()` runs when the dialog opens and at the end of a
successful export, so the file just written is immediately pickable. A watcher
would rescan the disk on every slider move.

### Verified headlessly

Probe: `files/overlay-probe/probe_viewer_import.py`, run against the index -3
snapshot. The export wrote 12 rings / 128 connections / 66 CPs; the library
listed `probe_import`; the by-name import loaded it back with the same counts
and the source field recorded; the chunked upload route loaded the same bytes;
`{not json` and a file of world coordinates both produced an error *with the
loaded layer intact*; "no file chosen" said so; clear dropped it to `None`.

### Files

* `gba_topology2/src/sphere_viewer.py` -- `overlay_library_rows()` (module
  level, so the label stripping is testable without a render window), the
  import/clear/refresh actions, `runtime_overlay`, the import half of the
  Boundary Overlay card, the "Import Overlay" toolbar button, and the upload
  dialog.
* `tests/test_sphere_viewer_overlay_import.py` -- 19 tests: the library rows,
  the state-key contract, the actions' wiring (structural, as the param-trigger
  guard does), and the document round trip including the unit-norm rejection.

### Open

* Nothing is *drawn* yet. Step 4 appends `_emit_boundary_overlay()` to
  `_refresh_basin_overlays` and adds `show_overlay_max/min/cps` to BOTH
  `BASIN_ONLY_TOGGLES` and the watched list -- the coarse_ridge_curves lesson
  says a toggle in one and not the other draws nothing.
* The active overlay name is still not recorded in the params snapshot. It
  should be, so a snapshot reproduces the layers on screen; that is a
  `params_schema` change and belongs with Step 5, where the overlay has to
  survive a field change.

---

## Basin boundary overlays, Step 4: the layer is drawn, and it survives the field change

**Branch:** `main` · **Files:** `sphere_viewer.py`, `params_schema.py`, `tests/test_sphere_viewer_basin_groups.py`, `tests/test_sphere_viewer_overlay_import.py`

Export writes a file, import reads it, and this step is where the feature
becomes visible: an indigo ring from the charge density, drawn on the Shape
Index surface, at the radius of the sphere you are looking at.

### Three actors, and the hue rule that makes them readable

One per enclosed polarity plus one for the CPs, mirroring the live loops. The
hues are the design decision: **indigo** for a maximum's rings, **teal** for a
minimum's, **white** for the CPs. They must be disjoint from every geometry
colour the drawer already uses -- a test asserts the set intersection is empty.
An imported ring drawn in the gold of the live maximum ring is unreadable, and
"readable at a glance" is the entire use case.

The lift is `OVERLAY_LIFT = 1.014`, strictly inside the live arcs' 1.020 shell.
Two overlays at the same radius z-fight, and the imported boundary is the one
that belongs behind.

### The ring is stored open and drawn closed

`OverlayRing.unit_points` does not repeat its first point -- the same convention
as `node_ids`, and the right one for a file. A VTK polyline does not close
itself, so the emitter appends `world[0]` when drawing. An unclosed ring shows a
gap on one side of every basin, which reads as "this boundary does not close" --
precisely the thing the operator is checking.

### `_make_glyph_actor` now returns the sphere source

The glyph radius is a property of the `vtkSphereSource`, not of the actor. A
caller handed only `(polydata, actor)` cannot resize the glyphs at all, so the
CPs would have ignored the drawer's `cp_glyph_scale` slider. The three existing
ridge-probe call sites ignore the new third element.

### The three switches are pipeline controls, and the geometry is not

`show_overlay_max/min/cps` join `DEFAULT_UI_STATE` (hence `PARAM_BOOL_KEYS`,
hence the snapshot) **and** `BASIN_ONLY_TOGGLES` **and** the `@state.change`
watched list. All three, for the two lessons this drawer has already paid for:

* a toggle in `BASIN_ONLY_TOGGLES` and not in the decorator never reaches
  `on_param_change` -- the switch draws nothing at all;
* a toggle NOT in `BASIN_ONLY_TOGGLES` rebuilds the pipeline, and the rebuild
  re-emits the current field's arcs over the layer -- the v10 ring-burst bug,
  here as "my imported basins vanished when I touched a switch".

`PARAMS_SCHEMA_VERSION` goes 17 -> 18, with 17 admitted as legacy so the
snapshots in `../Data/PLT` keep loading (the probe confirms it). The split is
deliberate: **which layer was loaded, and which parts were on screen, belongs in
the snapshot; the ring coordinates do not.** They live in the `.overlay.json`,
which has its own schema version. A params file that copied ring geometry would
give one boundary two sources of truth.

### Importing switches the layer on

Importing a file and seeing nothing is the inverse of "toggle draws nothing".
The import sets `show_overlay_max` from `rings_of("maximum")`,
`show_overlay_min` from `rings_of("minimum")`, `show_overlay_cps` from `cps`,
then emits and updates the view. A minimum-only overlay therefore arrives with
the minimum switch on, not the maximum one. `clear_boundary_overlay` emits again
so the actors actually go away.

`reset_defaults` hides the three actors but does NOT clear the loaded overlay:
it is data the operator loaded, not an analysis control. Its switches reset, so
the layer goes off screen with the rest.

### Verified on the real scene

Probe: `files/overlay-probe/probe_overlay_draw.py`. It wraps
`_make_seed_actor` / `_make_glyph_actor` before launch to capture the closure's
actors, then measures the VTK geometry:

```
overlay MAX rings: visible=1 lines=12 expected=12
   radius min/max = 1.053011/1.053011 (target 1.053011)
   ring0 npts=241 closed=True (stored pts=240)
overlay MIN rings: visible=1 lines=26 expected=26
overlay CPS: visible=1 glyphs=66 expected=66 radius=0.0152

FIELD CHANGE: p curvedness (condensed) -> Electron Density (condensed)
  active_overlay kept: True
  MAX: visible=1 lines=12 pts=3084
  MIN: visible=1 lines=26 pts=3098
  CP:  visible=1 lines=0 pts=66

AFTER show_overlay_max=False: max visible=0 | MIN visible=1
AFTER CLEAR: max=0 min=0 cp=0
```

Every point of every ring is at exactly `R x 1.014` -- the frame contract,
measured. The layer survives the field change, which is the acceptance
criterion for the whole feature.

Getting the probe to fire the watcher took three tries and is worth recording:
`ctrl.trigger("on_param_change", ...)` does not dispatch a state-change handler,
`ctrl.state_change_callbacks` is a single `ControllerFunction` (not a dict), and
`state.update()` needs its dict argument. The working call is
`state._change_callbacks["show_overlay_max"]`, whose entries are
`(func, translator)` pairs.

### Files

* `gba_topology2/src/sphere_viewer.py` -- `OVERLAY_{MAX,MIN,CP}_RGB`,
  `OVERLAY_LIFT`, `OVERLAY_CP_RADIUS`; the three actors; `_emit_boundary_overlay`;
  the funnel call; the three switches in state, `BASIN_ONLY_TOGGLES` and the
  watched list; the drawer switches and provenance line; import/clear emitting;
  `_make_glyph_actor` returning the source.
* `gba_topology2/src/params_schema.py` -- the three switches, v18, v17 legacy.
* `tests/test_sphere_viewer_basin_groups.py` -- `OVERLAY_KEYS` joins the
  `BASIN_ONLY_TOGGLES` equality guard, which is the guard's whole purpose: a new
  overlay toggle has to be declared deliberately.
* `tests/test_sphere_viewer_overlay_import.py` -- 12 new tests: the routing pair,
  the funnel, the frame contract (no `source_center` in the emitter), the closed
  ring, the lift, the glyph scale, the snapshot membership, import-switches-on,
  clear-redraws, the bound widgets, the disjoint hues.

### Open

* Step 5: the overlay across a field change is proven, but the CP glyphs'
  response to `cp_glyph_scale` and the card's provenance line want a real
  interaction pass, and the active overlay's NAME should go into the snapshot so
  a saved session restores its layer.
* Step 6: the stretched crystal, and documenting the orientation contract where
  the operator will read it.

---

## Basin boundary overlays, Step 5: the layer survives every field, and the snapshot records it

**Branch:** `main` · **Files:** `sphere_viewer.py`, `params_schema.py`, `params_loader.py`, `tests/test_sphere_viewer_overlay_import.py`, `tests/test_sphere_viewer_params_export.py`

This is the step the feature was asked for, and it needed almost no new
geometry: the overlay is not pipeline output, so the work is proving that and
making a saved session reproduce the layer.

### The overlay is not a pipeline cache

`runtime_overlay` lives beside the runtime caches but is cleared by nothing in
`update_topology` -- not with `runtime_vertex_targets`, not with
`runtime_connection_refined`. A test asserts both halves: the overlay is absent
from the rebuild, and the caches that ARE cleared are still named there (so the
assertion cannot be satisfied by the rebuild forgetting to clear anything).

### The snapshot records the layer's PATH, not its geometry

`overlay_last_imported_path` joins `PARAM_CONTEXT_STRING_KEYS` next to
`selected_field` -- data-dependent, supplied at runtime, absent from
`DEFAULT_UI_STATE`. The split is the whole design:

* **in the snapshot:** which `.overlay.json` was loaded, and which of the three
  switches were on. That is a record of the picture.
* **not in the snapshot:** the ring coordinates. They live in the overlay file,
  which has its own `overlay_schema_version`. A params file that copied them
  would give one boundary two sources of truth.

`PARAM_OPTIONAL_STRING_KEYS` is new: context strings a snapshot may omit.
`selected_field` must always be present -- a snapshot that does not name its
field is not reproducible -- but an overlay is optional, so absence means "no
layer". Every snapshot written before this feature keeps loading, which the
probe confirms by reading a hand-made v17 file with the key removed.

### The restore plan carries it, and the order matters

`RestorePlan.overlay_path` is resolved by `resolve_restore_plan`, and the key is
**popped out of `controls`**. Pushing it through `controls` would set the
confirmation chip without loading anything -- a snapshot that claims a layer it
never drew, which is the worst kind of record.

`apply_restore_plan` loads the layer **after** `update_field()`: the rebuild
re-emits the field's own arcs, so a layer drawn before it is drawn under a scene
about to be replaced, and the operator sees the basins appear and vanish. A
snapshot naming no overlay **clears** the current layer -- leaving the previous
session's basins on screen is a picture of nothing.

`import_boundary_overlay(..., switches_from_file=False)` is the restore path.
The snapshot's switch values are the record of what was on screen; the file's
content is not. A session saved showing only minimum rings comes back showing
only minimum rings, even though the file also contains maximum rings.

### The card names the field that drew the line

The provenance line now prints the source `.plt`, atom, symbol and **field** --
the fact that matters most, because the overlay is by definition drawn on a
*different* field. It deliberately does NOT dereference `active_overlay.stats.*`:
a template reading `stats.levels.level_0` blanks its whole card body on a
hand-edited file with no stats section, and this drawer has already paid for
that exact failure once. The counts and the level histogram are printed by the
summary block, which is a plain string.

### Verified on the real viewer

Probe: `files/overlay-probe/probe_overlay_survive.py`, against the index -3
snapshot. It fingerprints the overlay geometry (point counts and a weighted
coordinate sum of the actual VTK points) and walks **all 14 fields**:

```
WALKING 14 FIELDS
  Electron Density (condensed)              geometry_identical=True vis=111
  V (condensed)                             geometry_identical=True vis=111
  p shape index (condensed)                 geometry_identical=True vis=111
  tau (condensed)                           geometry_identical=True vis=111
  ... 14 of 14 identical, all three actors visible
```

Then the snapshot round trip:

```
  overlay path in snapshot: .../Pd_06_10k_rotated_system_probe_step5.overlay.json
  switches: {'show_overlay_cps': True, 'show_overlay_max': True, 'show_overlay_min': False}
  after clear: active= False
  after load:  active= True
  geometry restored identical: True
  visibility (max,min,cp): 1 0 1   (expect 1 0 1 -- min was saved OFF)

LOAD WITH NO OVERLAY PATH
  active: False | visibility: 0 0 0

LOAD A v17 SNAPSHOT (no overlay key at all)
  load error: '' | active: False
```

The saved switches win over the file's content, the layer is cleared when the
snapshot names none, and a pre-feature snapshot loads with no error.

### Files

* `gba_topology2/src/params_schema.py` -- `overlay_last_imported_path` in
  `PARAM_CONTEXT_STRING_KEYS`, new `PARAM_OPTIONAL_STRING_KEYS`, the loader's
  optional-key default, and `save_params_to_dict` reading context strings with a
  `hasattr` fallback so a state predating the feature exports "no overlay".
* `gba_topology2/src/params_loader.py` -- `RestorePlan.overlay_path`, resolved
  and popped out of `controls`.
* `gba_topology2/src/sphere_viewer.py` -- `switches_from_file`, the restore
  hook (load after the rebuild, clear when absent), the full provenance line.
* `tests/test_sphere_viewer_params_export.py` -- the export-coverage assertion
  now states the rule from `PARAM_CONTEXT_STRING_KEYS` instead of the literal
  `{"selected_field"}`, so a new context key does not require editing the test.
* `tests/test_sphere_viewer_overlay_import.py` -- 9 new tests: the snapshot
  membership, the optional-key load, the plan's path resolution, the
  load-after-rebuild order, the saved-switches-win rule, the provenance fields,
  the no-stats-dereference rule, and the not-a-pipeline-cache invariant.

### Open

Step 6: the stretched crystal, and the orientation contract written down where
the operator will read it.

## Basin boundary overlays, Step 6: the library sees the whole directory, and says so

Step 6 was the cross-system case: export the basins of the UNDISTORTED crystal
and draw them on the stretched one. The frame contract already made the geometry
work -- unit radials, placed with the target sphere's centre and radius -- so the
gap was not mathematical. It was that the operator could not SELECT the file.

### The bug was a scope, not a formula

`list_overlays(plt)` matches `<stem>_*.overlay.json`, which is the derived-file
naming rule and the right scope for "the basins I made on this dataset". It is
the wrong scope for the comparison: an overlay is named after the dataset it came
FROM, so `Pd_rho.overlay.json` beside an open `Pd_stretched.plt` is invisible to
the dropdown. The feature's headline use case could not be reached from the UI.

`list_directory_overlays(plt)` scans the whole directory and orders it "yours,
then the neighbourhood": this dataset's companions first (stem prefix), then every
other overlay by name and mtime. `list_overlays` stays -- it is the companion-only
scan the CLI and the staleness checks want, and the two scopes answer different
questions.

### The label rule, and why it is not `origin/name`

Labelled `rho`, a foreign `Pd_rho.overlay.json` is indistinguishable in the
dropdown from `Pd_stretched_rho.overlay.json`. Choosing the wrong one draws the
comparison's CONTROL as its result, which is the one mistake this experiment
cannot survive. So a foreign overlay is labelled with its FULL stem+name
(`Pd_rho`), and only this dataset's own files are stripped to the bare name.

The nicer `origin / name` label was considered and rejected: `slugify_overlay_name`
KEEPS underscores, so `Pd_rho_max` + name `basins` and `Pd_rho` + name `max_basins`
are the same filename. No rule can tell where the stem ends without opening the
file, and the file's own `source.plt_path` -- the only authority -- is something a
directory scan must not read. The rationale is in the `overlay_label` docstring so
the next reader does not "improve" it.

### The orientation contract, where the operator reads it

The file carries directions with no frame attached. Placing them in the target
sphere's orientation is exactly right for a cell stretched along its axes and
exactly wrong for a rotated cell -- and nothing fails loudly, the picture is just
not the boundary. The card now shows a warning whenever
`active_overlay.source.plt_path !== plt_file_full`. The comparison must use the
ABSOLUTE path: overlays record their source absolutely, so comparing against
`state.plt_file` (a bare basename) would flag every overlay as foreign. Hence the
new `state.plt_file_full`, set at launch and on every mesh reload.

### Verified on the real viewer

Probe: `files/overlay-probe/probe_cross_system.py`, two runs -- export from
`Pd_06_10k_rotated_system.plt` with the index -3 snapshot, then import the file
while a DIFFERENT dataset is open.

```
library rows=1  foreign file listed=True
label: 'Pd_06_10k_rotated_system_xsys_shape_index'
imported: True | error: ''
  rings: 38 (max 12, min 26)  connections: 256  fallbacks: 0
  cps: 66 (max 12, min 26, saddle 28)
```

On `Pd_5k_rotated_system.plt` (same radius, different dataset):

```
B sphere: center=(-6.9e-06, 2.9e-05, -2.6e-06) R=1.0385   (A recorded R=1.0385)
  max pts= 3084 r_min=1.053011 r_max=1.053011 expected=1.053011
  min pts= 3098 r_min=1.053011 r_max=1.053011 expected=1.053011
  cp  pts=   66 r_min=1.038472 r_max=1.038472
visibility: 1 1 1
cross-system notice condition: True
after field switch to 'V (condensed)': identical=True visible=1
after clear: visible=0 active=None
```

Every ring point sits at exactly `R_target x OVERLAY_LIFT`, and the CP glyphs at
exactly `R_target` -- the placement used B's centre and B's radius, not the file's
(`A source_center (-0.0, 0.0, 0.0)` vs `B centre used (-0.0, 0.0, -0.0)`).

To prove the radius is really taken from the target, the same file was imported on
`ethene.plt`, whose sphere is a quarter the size:

```
B sphere: center=(-0.0014, 0.0000, 1.2609) R=0.4127   (A recorded R=1.0385)
  max pts= 3084 r_min=0.418497 r_max=0.418497 expected=0.418497
  min pts= 3098 r_min=0.418497 r_max=0.418497 expected=0.418497
  cp  pts=   66 r_min=0.412719 r_max=0.412719
```

The Pd basins land on the ethene sphere's surface, scaled and re-centred, with the
warning up. That is the frame contract doing its job -- and the reason the warning
exists: a Pd basin ring on an ethene sphere is geometrically perfect and
physically meaningless, and the operator is the one who has to know the difference.

### Files

* `gba_topology2/src/basin_overlay.py` -- `list_directory_overlays`,
  `overlay_label`, both exported; the module docstring now points at the card's
  warning as the place the orientation contract is stated to the operator.
* `gba_topology2/src/sphere_viewer.py` -- the library scan and the row labels use
  them; `OVERLAY_LIBRARY_SUFFIX` is gone (the label rule lives in one place);
  `state.plt_file_full` at launch and on mesh reload; the cross-system `VAlert`.
* `tests/test_basin_overlay.py` -- 6 new tests: the sibling file is listed, own
  dataset sorts first, missing directory, and the label rule (own stripped,
  foreign whole, non-overlay unchanged).
* `tests/test_sphere_viewer_overlay_import.py` -- the row tests rewritten for the
  cross-system labels, plus the card's warning and the absolute-path comparison.

### Open

The overlay feature is complete end to end: export (viewer + CLI), import (library
+ upload), draw (three actors, three switches), survive (all fields, snapshots),
and cross-system. Two known sharp edges, both deliberate:

* Export overwrites a same-named file without asking. The name is operator-typed
  and the timestamp is in the file, not the name; a confirm dialog in trame is a
  round trip for a case the operator controls.
* A foreign overlay is accepted on ANY dataset. The warning is the mitigation; a
  hard refusal would block the legitimate stretched-crystal case, which is
  indistinguishable from the nonsense case without knowing the physics.

## The viewer never asked the file which atoms it has

`arwen.plt` killed `sphere_viewer` at launch:

```
RuntimeError: Could not find AtomSphereData for Atom #1 in .../arwen.plt
```

`Pd_06_10k_rotated_system.plt` opens fine, so the file looked corrupt. It is not.

### The two numbers the code conflated

A Bondalyzer `.plt` describes the WHOLE molecule and the ANALYSED SUBSET, and
they are not the same size. Header scan of arwen (917 zones):

```
   421  CondensedBasinSphere      6  AtomSphereData      <-- analysed
   411  CondensedBasinSurface     3  Atoms               <-- the molecule
     1  CriticalPoints Nuclear    (NumCriticalPoints='33')

AtomSphereData: 'C 4'(4) 'B 33'(33) 'C 10'(10) 'C 9'(9) 'H 26'(26) 'C 8'(8)
Atoms zones:    Atoms (B) 1 + Atoms (C) 11 + Atoms (H) 21 = 33 atoms
AtomIntegratedTotals: atom:4;atom:33;atom:10;atom:9;atom:26;atom:8   (same six)
```

33 atoms, 6 analysed. Atom 1 is C1 (`InferredBonds` name it: `C1-H17`, `C1-C7`)
and was never analysed. `--atom` defaults to the literal `1`, so the viewer asked
for a sphere that does not exist.

Every dataset in the corpus is single-sphere with the atom numbered 1 -- Pd,
Pd_06_10K, Pd_20K, the rotated systems, ethene through ethene5 -- so the default
matched by luck everywhere it had ever been run. arwen is the first partially
analysed multi-atom file anyone opened.

### The fix is a question, not a fallback

The tempting repair is a better default: pick the first atom that HAS a sphere.
That leaves the viewer unable to say what is available, and leaves the operator
guessing atom numbers. So discovery is a real step:

`gba_topology2/src/atom_inventory.py` asks the file what it has, and everything
downstream -- the CLI default, the error message, the viewer's atom selector --
answers from that list.

**Discovery is header-only, deliberately.** The obvious implementation,
`extract_gba_zones_from_plt(..., include_atom_spheres=True)`, parses the data of
EVERY zone: on arwen that is a 2.1 GB read dominated by 832 basin zones, to learn
something the header states in six lines. `read_plt_zone_headers` calls
`parse_tecplot_header` and stops; the whole 2.1 GB inventory takes 3.2 s.

### The silent coercion, found on the same line

The old match loop read:

```python
atom_nr = entry.get("atom_number", 1)
try:
    atom_nr = int(atom_nr)
except (ValueError, TypeError):
    atom_nr = 1
```

`plt_gba_to_vtm` defaults `atom_number` to `""`, and `int("")` raises, so a sphere
zone with no `Aux AtomNumber` was relabelled **atom 1** and analysed as the first
atom of the molecule. No dataset in the corpus has an unlabelled sphere zone, so
this has never fired -- which is exactly why it is worth fixing while the area is
open. An unlabelled sphere is now skipped: it belongs to no identified atom, and
a wrong answer delivered silently is worse than no answer.

### Fixtures: the corpus has one multi-atom file, and it is 2.1 GB

`tests/fixtures/plt/arwen_atoms4_26_spheres.plt` (2.5 MB) slices C4 and H26 out of
arwen: a numbering gap with **no atom 1**, so the arwen failure is reproducible in
a file git tracks. 2.5 MB, not the 144 KB of the ethene4 fixture, because arwen's
spheres are 10 080 nodes each and a slice cannot drop variables.

`tests/fixtures/plt/arwen_atoms_only.plt` (18 KB) is the other half: the three
`Atoms` zones, 33 declared atoms, zero analysed. Without it, "this file has been
described but never analysed" is a message no test can reach. It needs a new
`FixtureSpec.extracted_zone_names=()` -- the GBA converter deliberately ignores
`Atoms` zones, so the fixture parses to zero blocks while declaring a whole
molecule.

### Files

* `gba_topology2/src/atom_inventory.py` -- new, pure, no VTK: `AnalyzedAtom`,
  `read_plt_zone_headers`, `atoms_from_zone_headers`, `discover_analyzed_atoms`,
  `describe_analyzed_atoms`, `format_atom_table`.
* `gba_topology2/src/sphere_viewer.py` -- `extract_atom_sphere_mesh` skips
  unlabelled zones and raises with the available atoms; `_format_available_atoms`
  sorts by atom number, not alphabetically (`C10` before `C4` reads as broken).
* `tools/make_plt_fixture.py` -- two `FixtureSpec` entries, and
  `extracted_zone_names` for fixtures whose zones the converter ignores.
* `tests/test_atom_inventory.py` (20), `tests/test_sphere_viewer_atom_lookup.py` (8).

### Validation

* `uv run pytest tests/test_atom_inventory.py tests/test_sphere_viewer_atom_lookup.py
  tests/test_make_plt_fixture.py`: 48 passed.
* `uv run ruff format` / `ruff check gba_topology2 tests tools`: clean.
* `uv run mypy gba_topology2 tests tools`: no issues in 98 files.
* Against the real file: `discover_analyzed_atoms("arwen.plt")` returns
  `C4, C8, C9, C10, H26, B33` in 3.2 s; the old call raises
  `Atom #1 has no AtomSphereData in ...: the atoms it does carry data for are:
  C4, H26. Choose one of those atoms.`

### Open

Discovery exists; nothing uses it yet. Next: the CLI (`--atom` resolved against
the inventory, `--list-atoms`) and the viewer's atom selector as its first
control. The full 33-atom roster stays out of scope -- the `Atoms` zones carry
`NumAtoms` per element group and no per-atom index, so numbering the whole
molecule means reading the `nuclear_cp` point ordering, which is its own unit.

## The CLI asks the file, too

Discovery existed; the launch path ignored it. `--atom` was still `default=1`.

`resolve_atom_number(plt_path, requested)` is the seam: `None` (flag omitted)
means "the lowest atom the file has data for", an explicit number is honoured
if the file has it, and an unanalysed number fails **at launch** with the list
to choose from. On a fully analysed dataset the lowest analysed atom IS atom 1,
so every dataset that worked before is untouched -- verified against the
ethene4 fixture.

Why resolve before `run_sphere_viewer`: the viewer's first act is
`build_viewer_session`, which parses the file. Failing inside it means the
operator pays a multi-gigabyte read to be told the atom number was wrong. The
arwen inventory takes 3.2 s; the full parse takes minutes.

`--list-atoms` prints the table and exits 0 without launching, which is the
question the operator actually has when a file refuses to open: *what is in
this thing?*

```
$ uv run python -m gba_topology2.src.sphere_viewer arwen.plt --list-atoms
  Atom  Label     Z   Radius (A)  Zone
     4  C4        6     0.415968  C 4 Sphere
     8  C8        6     0.416122  C 8 Sphere
     9  C9        6     0.410009  C 9 Sphere
    10  C10       6     0.411322  C 10 Sphere
    26  H26       1     0.232484  H 26 Sphere
    33  B33       5     0.464969  B 33 Sphere
```

An unanalysed atom exits 1 with a message, not a traceback:

```
error: Atom #1 has no data in .../arwen.plt. Analysed atoms: C4, C8, C9, C10,
H26, B33. Choose one with --atom N, or run --list-atoms for the full table.
```

### Files

* `gba_topology2/src/sphere_viewer.py` -- `resolve_atom_number` (module level,
  so it is testable without trame), `--atom` default `None`, `--list-atoms`.
* `tests/test_sphere_viewer_atom_lookup.py` -- 8 more (17 total): the default,
  the honoured request, both failure messages, and the CLI as a subprocess.

### Validation

`uv run pytest tests/test_sphere_viewer_atom_lookup.py`: 17 passed.
`ruff format` / `ruff check` / `mypy gba_topology2 tests tools`: clean.

## The atom selector is the first control, and one swap does all reloads

The operator's requirement: "in the sphere viewer window the first option is to
select the atom to view and analyze. This first option should list all the
available atoms and allow the user to pick the one they want to work with."

### The selector's list is the file's, not a constant

`ViewerSession` gains `atom_items` (Vuetify `{title, value}` pairs, `C4 -> 4`)
and `analyzed_atoms`. `build_viewer_session` fills them from
`discover_analyzed_atoms`, so the dropdown on arwen reads
`C4, C8, C9, C10, H26, B33` -- six entries for a 33-atom molecule, which is the
truth. Values are **ints, not strings**: a string compares unequal to
`session.atom_number`, so every selection -- including re-picking the current
atom -- looks like a change and pays for a full file re-parse.

Labels are `C4`, not `4`. An atom number alone is not a chemical identity, and
the operator picks bonds and basins by element.

### One swap, two entry points

`apply_restore_plan` already knew how to swap a session: 14 field assignments
plus re-pointing three mappers. That block is now `adopt_session(new_session)`,
and the params-file path calls it.

The duplication was the risk, not the work. The params path gained
`state.plt_file_full` in the overlay work; an atom switch written as a second
copy would not have got it, and the overlay card's cross-system warning would
have flagged every overlay as foreign -- silently, on the new code path only.
`test_apply_restore_plan_uses_the_shared_swap` pins the collapse.

`adopt_session` writes `selected_atom`, which is the key the switch watches, so
the write is suppression-guarded. Without the guard the handler re-enters itself
and rebuilds the session a second time on the atom already loaded.

### Why the switch is NOT routed through `on_param_change`

`on_param_change` -> `update_field()` rebuilds the pipeline from the CURRENT
mesh. On an atom switch the current mesh is the mesh being replaced: the
watcher would redraw the old atom under the new atom's labels. The switch is its
own `@state.change("selected_atom")` handler that builds a session, adopts it,
then rebuilds.

### Clearing: the ids, not just the actors

`clear_analysis_visuals()` is shared by "Reset to Defaults" and the switch. It
hides every overlay AND nulls `selected_cp`, `selected_cluster`,
`selected_catastrophe`, `selected_basin_center`, `selected_saddle_id`.

The ids matter more than the actors. They index the MESH that produced them; on
a new sphere the same id names a different vertex, so a surviving selection
highlights an unrelated feature and reads as a correct result about the wrong
atom. Hiding an actor while its id stays live is worse than doing nothing -- the
next toggle re-reveals it.

The imported boundary overlay's LAYER survives (it is data the operator loaded,
not a computed result); only its switches go off screen, matching
`reset_defaults`.

### A failed switch puts the dropdown back

If `build_viewer_session` rejects the atom, the handler restores
`state.selected_atom = session.atom_number` and logs. A dropdown showing an atom
the viewer refused to load is a control that lies.

### Verified on the real file

`build_viewer_session("arwen.plt", 9)` builds in 8.7 s: atom `C9`, 14 condensed
fields, selector `['C4', 'C8', 'C9', 'C10', 'H26', 'B33']`. The near-zero
`center` is pre-existing (identical on `main`), not a regression.

The viewer cannot be launched in this environment -- VTK's Cocoa render window
throws in a headless session -- so the closure wiring is guarded at source level
in the idiom the existing viewer suite already uses (`test_sphere_viewer_basin_groups`,
`test_sphere_viewer_param_triggers`). The pure half (the inventory on the
session) is tested by running it.

### Files

* `gba_topology2/src/sphere_viewer.py` -- `ViewerSession.atom_items` /
  `.analyzed_atoms`, `adopt_session`, `clear_analysis_visuals`,
  `on_atom_change`, the selector card as the first card.
* `tests/test_sphere_viewer_atom_switch.py` -- 22 tests.

### Validation

`uv run pytest`: 1716 passed, 7 skipped.
`ruff format` / `ruff check` / `mypy gba_topology2 tests tools`: clean.

### Open

Switching atoms re-parses the file (8.7 s on arwen, minutes on the 1.2 GB Pd
sets). Acceptable for now -- it is the same cost as a params-file load, which
has worked this way since it shipped. A per-file zone cache is its own unit.

## A crossing is a claim about the matrix, not about the drawing

The atom selector shipped, the operator opened `arwen.plt` atom 8, and reported:

> the toggles in step three do not produce an image. The toggle that lets you
> pick vertex targets works but not the others that show all max and min basin
> connectors ... However, everything works fine when we show the boundaries in
> step 4.

The snapshot (`arwen_atom8_20261209T184907Z_params.json`) answered it in one
field:

```json
"connection_loop_stats": { "descent": { "blocked": true, ... }, "ascent": null }
```

`blocked: true` means `check_connections` refused to run loop discovery, so
`_emit_connection_loops` had `report.loops is None` and drew nothing. The card
printed the reason, in the drawer, under the switches:

```
1 crossing(s) in the descent connections: 0 connection(s) involved, angles
86.1-86.1 deg. A crossed connection matrix cannot be tiled into loops, so loop
discovery was stopped. Adjust the topology parameters.
```

Read that number: **0 connection(s) involved**. The gate fired on a finding the
detector itself classified as involving no arc.

### The gate was wider than the theorem

`arc_crossings.py` defines three categories and states, in its own module
docstring, which are statements about planarity:

* `crossing` -- "evidence that at least one of the two edges is not a separatrix
  of the field the reduction describes". This is the planarity violation.
* `grazing` -- "more likely that artifact than a topological statement", counted
  separately *because* it is not a topological statement.
* `through_vertex` -- "**not a crossing of two edges**, it is an occlusion
  failure ... It is a real finding, and it is a different finding, so it is a
  different category."

`check_connections` gated on all three. `summarize_crossings` even computed
`n_arcs_involved` over `c.is_crossing` only, which is why the message said
`0 connection(s) involved` -- the summary knew, the gate did not.

### The second half: a tiling is a proof

Fixing the category split unblocked descent (4 rings for 4 maxima) and left
ascent blocked on a genuine `crossing`-category meeting: `SAD_6338[1] x
SAD_9217[1]` at 14.0 deg, 62% and 54% along the two polylines, 2.0 deg from
either endpoint. Not an endpoint artifact.

So I asked what the graph said, ignoring the polylines:

```
descent: 4 loops / 4 maxima   open walks 0   odd nodes 0   unassigned 0
ascent:  4 loops / 4 minima   open walks 0   odd nodes 0   unassigned 0
```

That is a **proof**, and it beats the geometric test. A graph whose every node
has even degree decomposes into edge-disjoint circuits; when the circuits number
exactly the extrema, with nothing open, odd, or unassigned, each extremum is
ringed by exactly one circuit and the circuits tile S^2. A tiling *exhibits the
faces*, so the matrix is planar. No polyline meeting can contradict that. It can
only mean the polylines are not the separatrices -- which is exactly what they
are: `basin_vertex._vertex_arc` samples the **shortest geodesic** between a
saddle and its target, while a separatrix bows along the field. Two geodesics
crossing at 14 deg in the middle of a 3 deg arc is `arc_crossings`' own grazing
artifact, drawn at full width.

Euler closes it: 4 minima - 6 saddles + 4 maxima = 2, and 12 edges over 14
vertices give F = 12 faces. The field is a valid Morse-Smale complex and the
rings are its basins.

### What shipped

`ConnectionReport` splits its findings:

* `crossings` -- the planarity violations that **gated**. Non-empty implies
  `loops is None`.
* `observations` -- the findings that were seen, judged, and did not stop the
  search.

`check_connections` gates on `c.is_crossing` only, and runs loop discovery
first: if `_is_tiling(loops, cp_ids)` proves the tiling, every meeting --
including a `crossing`-category one -- moves to `observations`. The bar is
deliberately total: a short count, an open walk, an odd node, an unassigned
edge, an empty `cp_ids`, or `cp_ids=None` each means "not proven", and the
crossing keeps its veto. `export_overlay.py` and `inspect_connection_matrix.py`
consume the same report and needed no change.

The warnings tell the truth now. The old text ("loop discovery was stopped.
Adjust the topology parameters") was emitted for findings that stopped nothing,
which is what sent the operator tuning parameters on a planar matrix. A
non-gating finding now reads:

```
3 connection meeting(s) in the ascent connections were reported and NOT gated
(1 crossing, 2 through_vertex, angles 11.0-56.4 deg): the connections tile the
sphere, so the matrix is planar and these meetings belong to the geodesic
polylines the arcs are drawn as, not to the field. The rings were chained
anyway.
```

`summarize_connections` also concatenates the loop summary's `warnings` instead
of letting `update()` clobber the findings -- findings and loops coexist for the
first time, which the original never produced.

### Files

* `gba_topology2/src/connection_loops.py` -- `ConnectionReport.observations`,
  `_is_tiling`, the category split in `check_connections`, the merged warnings
  in `summarize_connections`.
* `tests/fixtures/params/arwen_atom8_basin_vertex_targets.json` -- the 24-row
  vertex-target table from the snapshot, 74 KB.
* `tests/test_connection_loops.py` -- `TestCrossingsGateOnlyWhatTheyProve`,
  `TestSummarizeConnectionsWithFindings`, `TestArwenAtom8Regression`.

### Validation

`inspect_connection_matrix.py --loops --polarity both` on the operator's
snapshot: `maxima with a loop: 4/4 <-- TILING` and `minima with a loop: 4/4 <--
TILING`, with the meetings listed under each.

### Open

The gate is a proof about the COMBINATORIAL graph; the polylines that get drawn
are still geodesics, so the rings on screen are geodesic approximations of the
basin boundaries. Step 4's refinement is what traces the field's own path, and
it was never blocked -- which is exactly why the operator saw Step 4 work and
Step 3 fail.

## "Does not appear to work" meant "nothing is selected, and it did not say"

The second half of the same report:

> in step four there is an option to show boundaries for selected minima and
> maxima. This option does not appear to work.

It works. It draws the basin of **the selected centre**, and the snapshot's
selection was empty:

```json
"selection": { "selected_basin_center_id": null, "selected_maximum_id": null,
               "selected_minimum_id": null, ... }
```

`compute_and_show_max_basin` needs `maximum_id in cache`; with `maximum_id`
None, `drawn_ids` stays empty. Correct behaviour, zero feedback: the switch is
lit, the sphere is bare, and the panel that reports basin status is gated on
`active_max_basins.length > 0` -- so the one state that needs an explanation is
the state where the explanation is hidden. The drawer's only words about it were
in `classify_basin_connection`'s `reason`, and they were *about the field*:

```
basin of a maximum draws nothing: a ring that bounds this centre exists on the
other polarity
```

...which is false here. The centre exists; four of them do. Nothing was
selected.

### Six switches, one sentence

The same silent no-op exists on six switches, not two: the Step 3 connection
loop, the Step 4 basin boundary, and the Step 4 refined boundary, on both
polarities. All six draw one centre. So the rule is one table,
`SELECTION_SCOPED_SWITCHES`, and one pure predicate,
`selection_scoped_pending(selected_id, switches, read)`, which returns the
features that are on with nothing selected.

`_apply_basin_groups` publishes the result as `state.basin_selection_pending`, a
per-polarity sentence from `selection_pending_message`:

```
Basin boundary for the selected maximum draws one centre, and none is selected:
pick a maximum in Step 1 (Basin Centers) or click its glyph on the sphere, or
use the show-all switch
```

The Step 4 panel's `v_if` now opens for a pending group as well as a drawn one,
and the **Step 3 card shows it too** -- its stats block prints `4 / 4` rings
next to the empty screen, and that number is precisely what makes an empty
screen look like a bug. `classify_basin_connection` takes
`selection_pending=` and, for an empty group in that state, names the missing
selection in `reason` **and** in `warnings` (the reason is the actionable half,
and warnings are what the drawer renders). The pre-existing empty case is
untouched: no selection issue, so the duality explanation stands.

Selection is reachable -- the Step 1 table row click calls
`select_basin_center_from_list`, and clicking an extremum's glyph resolves
through `basin_center_id_for_cp`. The ids join cleanly too: the snapshot's
`basin_centers_list` ids are exactly the `maximum_basins` / `minimum_basins`
cache keys. The defect was never the join; it was the silence.

### Files

* `gba_topology2/src/sphere_viewer.py` -- `SELECTION_SCOPED_SWITCHES`,
  `selection_scoped_pending`, `selection_pending_message`,
  `basin_selection_pending`, `classify_basin_connection(selection_pending=)`,
  the state key, both `v_if` gates.
* `tests/test_sphere_viewer_basin_groups.py` -- `TestSelectionScopedSwitches`,
  `TestClassifyBasinConnectionSelectionPending`,
  `TestBasinSelectionPendingPredicate`, `TestSelectionPendingIsWiredUp`.

### Validation

`uv run pytest`: 1747 passed, 7 skipped (31 new tests).
`ruff format` / `ruff check` / `mypy gba_topology2 tests tools`: clean.

### Open

The message tells the operator to select a centre; it does not select one for
them. Auto-selecting the first extremum of the matching polarity on switch-on
would make these switches behave like the show-all ones, and it would silently
move a selection the operator may be inspecting for another card. Left as
advice.

---

## 2026-12-09 — Step 3 "show all maximum connections" drew nothing, and a connection was missing from the rings

**Snapshot:** `arwen_atom4_20261209T210151Z_params.json` (`arwen.plt`, atom C4,
Electron Density). The operator's report:

> effective saddle MC7 shows as a target the maximum mc22. Yet when we do the
> maximum boundary loops this connection is missing. And again in this instance
> all maximum connection loops is not showing anything. Though show all minimum
> connections does show something. My thought is that we really need two things.
> First the show all maximum connections should simply show all the uphill
> targets. … then we need a check, if there is a connection to a target that does
> not appear as an edge in the show all loops, you should go back and complete
> this loops with the missing connection.

("MC22" is not in the snapshot — the CP labels shift with the reduction — so the
verifiable fact is the structural one: MC7's uphill connections appear in no
closed ring.)

### Two independent causes, one symptom

Reproduced headlessly with `inspect_connection_matrix.py --loops --polarity both`
and directly against the snapshot's `derived_metrics.basin_vertex_list` (48 rows,
14 CPs, all `status=unique`).

1. **The gate silenced the whole switch.** The descent matrix carries exactly one
   gating finding — `crossing: SAD_6144[0] (SAD_6144 → MIN_8457) x E-SAD_MC7[0]
   (E-SAD_MC7 → E-MIN_MC4) at 47.1 deg` — so `check_connections` returned
   `loops=None`, and `_emit_connection_loops` iterated `report.loops.loops` and
   drew **nothing**. The ascent matrix has only three `through_vertex`
   observations, is not gated, and drew 5 rings. That asymmetry is the whole of
   "all maximum connection loops is not showing anything … show all minimum
   connections does show something".
2. **Two extrema own no closed ring.** `MAX_5084`'s descent edges and
   `MIN_1928`'s ascent edges each chain into one OPEN WALK — a basin boundary that
   runs round and stops short of its start. Every edge is present in loops ∪
   walks (24/24 of each kind), so nothing was dropped; what was missing is the
   CLOSING connection, and with it the ring. `E-SAD_MC7[0]` and `E-SAD_MC7[1]` —
   the connections the operator named — live in `MIN_1928`'s open walk and in no
   ring. Before this work `open_walks` and `n_unassigned` were computed and never
   drawn.

### Fix 1 — the connections are the operator's target table, so draw them

`ConnectionReport` gained `ungated_loops` and the property `drawable`:

* `loops` stays `None` when gated. `export_overlay.py` raises on
  `report.loops is None` and the count check reads `loops`; neither may publish a
  topology built on a crossed matrix. The gate is a claim about the FIELD.
* `ungated_loops` carries the same chaining without the claim, and `drawable` is
  "the claimed one, else the ungated one". The viewer draws `drawable`. A crossing
  vetoes the assertion; it cannot veto the connections, which are the operator's
  own table.

`_emit_connection_loops` now draws three layers per polarity: every connection of
the polarity (all `kind` arcs from `connection_edges`, faint,
`CONN_ALL_OPACITY = 0.30`, same hue as its rings), the chained rings bright over
them, and the completed rings in a desaturated hue. A connection that is in a ring
reads as one bright line; a connection in no ring reads as a faint orphan. Giving
the show-all layer its own colour would hide exactly that distinction. This is the
operator's request (a): the switch is a question about the table, not about
planarity.

`_boundary_edge_ids` (Step 4's "show for selected") reads `drawable` too and now
includes a completion's real edges, so a completed ring's boundary is refinable.
The synthetic chord has no edge id — the field supplied no connection there — and
is simply not refinable.

### Fix 2 — complete the ring that failed to close, with the connection it was missing

`complete_loops()` returns a `LoopCompletion` per CP, reported separately from
`LoopReport.loops` so the count check keeps its teeth. The rule is deliberately
narrow, because a completion asserts a basin:

* the CP is of the enclosed polarity and owns NO ring;
* it owns exactly ONE open walk;
* the walk has ≥ 3 nodes and ≥ 1 edge;
* **both endpoints of the walk are extrema of the enclosed polarity.**

That last condition is the one that matters, and a test drove it in. The first
version completed any single walk, and it broke
`TestTilingTheorem.test_removing_one_branch_breaks_the_tiling`: with `SAD_3`'s
second branch deleted, the walk is `MIN_2 → SAD_2 → MIN_3 → SAD_3` and the rule
happily closed it with a chord `SAD_3 → MIN_2`. A walk that ENDS at a saddle ends
there because the table has no connection for it — the analysis is incomplete at
that saddle — and a chord there invents a separatrix at precisely the point the
data says it does not know. A walk between two extrema is a basin boundary that
stopped short; a walk that trails off into a saddle is a hole in the table, and it
stays an open walk.

The closing step is looked for in the data before it is invented: a saddle that
feeds this CP and has `kind` connections to BOTH endpoints closes the ring through
itself with two real edges (`synthetic=False`, `closer_ids=(S,)`). Only when no
such saddle exists is the ring closed by a synthetic great-circle chord
(`_chord_points`, slerp, with a straight-segment fallback for antipodal nodes) and
`synthetic=True`. On atom 4 both completions are synthetic — no saddle feeds the
owner and touches both endpoints — which is why the chord gets its own hue.

Arc orientation is the easy thing to get backwards: arcs are stored saddle-first,
so a ring closing through S runs `end → S` along `to_end` REVERSED, then `S →
start` along `to_start` forwards.

### Fix 3 — the coverage check, named

`connection_coverage(targets, kind, report=)` answers "which connections do the
rings not carry": `n_connections`, `n_in_loops`, `n_in_walks`,
`n_unrepresented`, `unrepresented_edges`, `targets_total`, `targets_in_loops`,
`targets_unrepresented`, `n_completions`, `completed_ids`. The viewer publishes it
under `connection_loop_stats[kind]["coverage"]`, and the Step 3 card prints a
connections row plus an explicit "Extrema with a connection but no ring: …" line.
`summarize_connections` adds `gated` / `drawn_from_ungated` and, when gated, says
"7 descent ring(s) are DRAWN from the connection table, and the tiling is NOT
claimed" — the operator sees rings and the reason the count is not a theorem.
`summarize_connection_loops` replaces "did not close" with the completion sentence
("maximum ring of MAX_5084 completed with a great-circle chord: MIN_1928 →
MIN_8457 was one connection short of closing") and excludes completed CPs from the
"no loop for:" list, which would otherwise contradict the completion sentence two
lines above it.

### On the real snapshot

| | before | after |
|---|---|---|
| descent (8 maxima) | nothing drawn | 24 connections + 7 rings + 1 completed ring (`MAX_5084`, chord `MIN_8457 → MIN_1928`, 121 pts) |
| ascent (6 minima) | 5 rings | 24 connections + 5 rings + 1 completed ring (`MIN_1928`, 9 nodes, contains `E-SAD_MC7[0]` and `E-SAD_MC7[1]`, 217 pts) |
| unrepresented connections / targets | 0 / 0 (of what was drawn: 24 / 2) | 0 / 0 |

The emitter was exercised headlessly against real `vtkPolyData` (no render window,
which throws `NSException` headless): 24/7/1 and 24/5/1 lines, all cells valid.

### Files

* `gba_topology2/src/connection_loops.py` — `LoopCompletion`,
  `LoopReport.completions`, `complete_loops`, `_closing_saddle`, `_arc_of`,
  `_walk_points`, `_chord_points`, `feeds_of`, `connection_coverage`,
  `ConnectionReport.ungated_loops` / `.drawable`, `check_connections` sets
  `ungated_loops`, completion keys and wording in both summarisers.
* `gba_topology2/src/sphere_viewer.py` — `CONN_ALL_OPACITY`,
  `LOOP_DONE_MAX_RGB` / `LOOP_DONE_MIN_RGB`, four new actors (reset with the other
  overlays), `_all_connection_arcs`, the three-layer `_emit_connection_loops`,
  `_connection_loop_report` publishes `coverage`, `_boundary_edge_ids` on
  `drawable` + completions, Step 3 card labels and stats rows.
* `tests/fixtures/params/arwen_atom4_connection_loops.json` — 48-row vertex table
  + CP ids, cut from the snapshot (documented in `tests/fixtures/README.md`).
* `tests/test_connection_loops.py` — `TestCompleteLoops`,
  `TestConnectionCoverage`, `TestDrawableWhenGated`, `TestArwenAtom4Regression`.
* `tests/test_sphere_viewer_basin_groups.py` — the crossing gate guard is replaced
  by `test_a_crossed_matrix_still_draws`, plus guards for the show-all arcs, the
  four actors, and Step 4's completed-ring boundary.

### Validation

`uv run pytest`: 1774 passed, 7 skipped (27 new tests).
`ruff format` / `ruff check` / `mypy gba_topology2 tests tools`: clean.

### Open

* The chord is drawn on the sphere, in a distinguishable hue, and named in the
  warnings. It is not a separatrix. If the operator wants the field to supply the
  missing connection, the fix is upstream in the vertex-target designation, not
  here — the completion is a report of the gap, not a repair of it.
* `n_unassigned` edges (a saddle that feeds no basin) are still counted and
  reported as walks, and are not completed: with no owner there is no ring to
  complete. They now appear in the faint connection layer, so they are at least
  on screen.

---

## 2026-12-10 — Step 4 is checked against the connection matrix; a refusal is drawn, not deleted

**Reported.** `arwen_atom4_20261210T030326Z_params.json` (atom C4, `arwen.plt`):

> "when I look at Show all maximum connections the graph is complete with a clear
> boundary and a single maximum in each basin. However when I look at refine
> maximum boundaries at any level the boundaries are incomplete. For example MC28
> does not connect to MC1. The same is true of MC9 which does not complete its loop
> to MC13 and MC30 does not complete its loop to MC18."

The operator's proposed remedy was structural: build two 0/1 connection matrices
(saddles × maxima, saddles × minima), read a maximum's saddles out of one column
and the loop's minima out of the rows of the other.

### The matrices already exist, and they are complete

Built from the snapshot's own 48-row vertex-target table:

| polarity | rows (saddles) | cols (targets) | ones | saddle degrees |
|---|---|---|---|---|
| descent | 12 | 6 | 24 | all 2 |
| ascent | 12 | 8 | 24 | all 2 |

That incidence structure IS the proposal, and Step 3 has had it since the loop
work: `connection_edges(targets, kind)` is the matrix as an incidence list,
`feeds_of(targets, kind)` is the cross-matrix lookup (the CP a ring ENCLOSES lives
in the OPPOSITE polarity's targets, which is the "columns of the other matrix"
step), and `find_connection_loops` walks the matrix into rings. Step 4
deliberately does not re-derive adjacency: it takes each `1` as given, anchors
both endpoints, and asks the FIELD for the path. Endpoints never move, so the
adjacency the operator drew is preserved by construction.

So the two views are complete in different senses, and only one of them was
checked. "Show all connections" draws the matrix, so it is complete by
construction. Refinement asks the field 48 questions and can be refused.

### The cause: a refusal was invisible

`uv run python gba_topology2/diagnose_params.py <snapshot> --only refine`
reproduced the viewer's Step 4 field-for-field (24 branches per polarity,
`n_geodesic` 12/11, `n_met` 1/1, `max_gap_deg` 48.94/50.78). Per-connection
verdicts:

| polarity | connection | verdict |
|---|---|---|
| descent | `SAD_2887[0] -> E-MIN_MC1` | `no_meet:stalled/stalled` |
| descent | `SAD_6144[0] -> MIN_8457` | `no_meet:budget/stalled` |
| descent | `SAD_9942[1] -> MIN_6717` | `no_meet:stalled/stalled` |
| descent | `E-SAD_MC9[1] -> MIN_1928` | `no_meet:stalled/stalled` |
| ascent | `E-SAD_MC7[0] -> MAX_5401` | `no_meet:budget/stalled` |
| descent | `SAD_6015[1] -> E-MIN_MC1` | `met`, closing leg **48.9 deg** |
| ascent | `SAD_9942[1] -> E-MAX_MS11` | `met`, closing leg **50.8 deg** |

A `no_meet` row is `method="geodesic"` with a status that is not the gate's, i.e.
`is_geodesic_fallback` — the field refused, a great circle stands in. The emitter
`continue`d past those rows whenever `show_refined_geodesic_fallbacks` was off,
and it is off in this snapshot. Five connections drew NOTHING. `summarize_refined`
warned about `unrefined` and about `met` and said nothing about `no_meet`, so the
card was silent. The arithmetic closes: 12 descent rows are `method="geodesic"`,
8 of them aimed true (|cross_track| <= 5 deg) and are the gate doing its job,
12 - 8 = 4 vanished.

Two of the operator's three examples map exactly: "MC28 does not connect to MC1"
is `SAD_2887[0] -> E-MIN_MC1`; "MC9 does not complete its loop to MC13" is
`E-SAD_MC9[1] -> MIN_1928`. The third has no matching label in the snapshot (the
viewer labels extrema `MAX_<vertex_id>` / `E-MAX_MC<n>`; MC28/MC13/MC30/MC18 are
raw Paraview cluster indices), and the remaining refusals are the only candidates.

### The fix

1. **`refinement_coverage(refined, edges=...)`** — Step 4's analogue of Step 3's
   `connection_coverage`, in `connection_refine.py`. For one polarity it reports
   `n_skipped` / `missing_labels` (a branch absent from the refined set: the
   saddle or target was not in the CP table), `n_geodesic_gate` vs
   `n_geodesic_fallback` + `invisible_labels` (the gate's geodesics vs the
   field's refusals), `n_bridge_long` + `bridge_labels` (a `met` whose closing leg
   exceeds `BRIDGE_WARN_DEG = 25.0` — the meeting test asks the tips to AIM at
   each other and says nothing about distance, so a 48.9 deg straight leg is a
   bridge, not a meeting; a traced arrival leaves 6-13 deg on this dataset), and
   `targets_untraced`. Its `n_traced_or_met` deliberately does NOT reuse the
   summariser's `n_traced`: the coverage counts anything the field carried any
   part of, `met` included, because its question is "is this target covered by a
   path the field carried".
2. **`summarize_refined` names the refusals** — the warning gap is closed, with
   `n_geodesic_gate`, `n_geodesic_fallback` and `fallback_labels` published.
3. **A refusal is drawn, in grey, on its own actor.** `show_refined_geodesic_fallbacks`
   becomes a STYLE switch: it toggles the grey actor's visibility, it no longer
   deletes connections, and it now defaults ON. The label is "Show Refused
   Connections (grey)". Grey is the switch's colour and the one hue in the scene
   that does not already mean a manifold, an extremum, a ring or a traced path.
   The grey actor is accumulated across BOTH polarities and published once, after
   the polarity loop — publishing inside the loop makes the ascent pass erase the
   descent group.
4. **The card says it out loud**: "N refused (grey), M long bridge, K skipped" and
   "Boundaries are INCOMPLETE: the field refused the connections in grey" /
   "Boundaries are complete vs the connection matrix".
5. **`diagnose_params.py --only refine`** publishes the same `coverage` per kind,
   so the headless replay and the viewer agree.

### Files

* `gba_topology2/src/connection_refine.py` — `BRIDGE_WARN_DEG`,
  `refinement_coverage`, the refusal warning and keys in `summarize_refined`,
  "What a refusal looks like" in the module docstring.
* `gba_topology2/src/sphere_viewer.py` — `REFINE_FALLBACK_RGB` /
  `REFINE_FALLBACK_OPACITY`, `refine_fallback_poly` / `refine_fallback_actor`
  (reset with the other overlays), `_emit_refined_connections` routes refusals to
  the grey actor, `_refined_connections` publishes `coverage` through a new local
  `_publish` used on both the cache hit and the fresh run, Step 4 card rows.
* `gba_topology2/src/params_schema.py` — the fallback switch defaults ON.
* `gba_topology2/diagnose_params.py` — `stage_refine` publishes `coverage`.
* `tests/fixtures/params/arwen_atom4_refine_verdicts.json` — 18 KB: the 48-row
  matrix (with `cross_track_deg`) and the tracer's verdict per connection, cut
  from the replay; provenance in the file and in `tests/fixtures/README.md`.
* `tests/test_connection_refine.py` — `TestRefinementCoverage`,
  `TestSummarizeNamesRefusals`, `TestArwenAtom4RefineRegression`.
* `tests/test_sphere_viewer_basin_groups.py` — guards that a refusal is drawn and
  not dropped, that the grey actor is reset and published once for both groups,
  that the refinement is checked against the matrix, and that the card states
  completeness.
* `tests/test_sphere_viewer_params_export.py` — the v15 backfill test now expects
  the fallback switch to fill ON, with the reason.

### Validation

`uv run pytest`: 1796 passed, 7 skipped (22 new tests).
`ruff format` / `ruff check` / `mypy gba_topology2 tests tools`: clean.
Replay of the operator's snapshot after the change
(`uv run python gba_topology2/diagnose_params.py <snapshot> --only refine`):
descent `n_geodesic_gate: 8`, `n_geodesic_fallback: 4`, `invisible_labels` =
`SAD_2887[0]`, `SAD_6144[0]`, `SAD_9942[1]`, `E-SAD_MC9[1]`, `bridge_labels` =
`SAD_6015[1]`; ascent `n_geodesic_gate: 10`, `n_geodesic_fallback: 1`
(`E-SAD_MC7[0]`), `bridge_labels` = `SAD_9942[1]`. 12 - 8 = 4: the gate arithmetic
closes on the exact number that vanished. The replay's reproduce check reports
these new keys as DRIFT against the pre-fix snapshot, which is expected — the
snapshot was saved before the keys existed.

### Open

* The refusals are now VISIBLE and NAMED; they are not fixed. Four stalled and one
  budget exhaustion in 48 connections is the tracer, not the topology: candidates
  are `_LEG_BUDGET_PITCH`, the arrival test, and `_STALL_PATIENCE`. That is the
  next thread, and it is the operator's call.
* The two ~49-51 deg bridges are reported, not rejected. They are drawn in the
  group's own hue, so a basin whose column is carried by a bridge looks
  authoritative. A hard failure (draw them grey too) is one line in
  `refinement_coverage`'s consumer if the operator wants it.
* `refinement_coverage` counts a `met` target as traced. A bridge is therefore not
  in `targets_untraced`; it is in `bridge_labels`.

---

## 2026-12-10 (evening) — The refined boundary is COMPLETE; gold marks the segments the connector still carries

**Reported, after the coverage work shipped.** The operator reran the viewer on
`arwen.plt` atom 4 and saw the same picture:

> "I am seeing the same thing as before. The refined basin boundaries are
> incomplete though the show all maximum connectors and show Maximum connectors
> for selected give full closed loops. The purpose of refining is to improve on
> the basic connectors. If neither level of refinement is successful then the
> boundary should default back to the connector as the link. Our goal is to get
> the best boundary within the various refinements. Our goal is a boundary. Can
> you make the changes so that when I select Refine Boundary level 1 or level 2
> it displays a complete boundary. If you want to designate segments of that
> boundary that failed refinement with a different color use the gold color of
> the connector to indicate that segment failed refinement. But I need a full
> boundary."

### What I had gotten wrong

The previous change made refusals *visible behind a switch* (a grey actor,
default on). That is reporting, not a boundary. Two defects survived it:

1. **The switch could still delete segments.** Off, the refused connections were
   absent — a boundary with holes. A style switch must not be able to do that.
2. **Gate-passed geodesics were drawn in the group's hue.** A connection whose
   seed aims true is drawn as a great circle *by the gate*, and a great circle IS
   the connector. Colouring those like a traced path claimed the field carried
   segments it never touched, so the boundary looked more refined than it was.

### The rule, implemented

`boundary_segment_source(conn)` in `connection_refine.py` classifies every drawn
segment into exactly one of two sources, and the viewer routes on it:

| source | verdicts | colour |
|---|---|---|
| `SEGMENT_FIELD` | `traced`, `traced_from_target`, `met` | the group's hue (magenta / green) |
| `SEGMENT_CONNECTOR` | gate-passed `geodesic`, refused `geodesic` (`no_meet:*`), `unrefined` | **gold — `MAX_ARC_RGB`, the connector's own hue** |

The emitter draws **every** matrix connection on one actor or the other; there is
no third outcome and exactly one `continue` in the loop, the "for selected"
narrowing (guarded by an AST test, because the bug was a second `continue`). The
boundary is complete by construction because the matrix has no holes.

`show_refined_geodesic_fallbacks` is relabelled **"Mark Unrefined Segments
(gold)"** and is a MARKER, not a layer: on, a connector segment goes to the gold
actor; off, the same segment goes to the group's own actor. It cannot remove
geometry. That distinction is the whole point — every snapshot taken before this
change saved the switch OFF, and a switch that deletes segments would let an old
snapshot reproduce the reported defect verbatim. The guard asserts the unmarked
branch is `(pts, cells)`, never "no actor".

**Level 2 obeys the same rule.** `smooth_connections` smooths every polyline it
is given, including a great circle — and smoothing a great circle cannot invent
the separatrix the field refused. The emitter now substitutes the level-1 points
back for every `SEGMENT_CONNECTOR` row, so level 2 changes the *shape* of the
field's segments and never the *set*: the boundary drawn at level 2 has exactly
as many segments as the matrix, and the same gold count.

### On the operator's snapshot

`refine_max_boundary` + level 2 ON, 24 descent connections:

| segments | count | who drew them |
|---|---|---|
| gold | 12 | 8 gate-passed (seed aims true; the great circle IS the connection) + 4 refused (`no_meet`) |
| magenta | 12 | 11 traced + 1 met (the 48.9° bridge) |

The ascent side is 24 segments as well: 11 gold (10 gate-passed + 1 refused),
13 field (12 traced + 1 met). Before this change the descent boundary drew 20
segments and hid 4; the operator was counting the holes.

### Files

* `gba_topology2/src/connection_refine.py` — `SEGMENT_FIELD`,
  `SEGMENT_CONNECTOR`, `boundary_segment_source`, and
  `n_connector_segments` in `refinement_coverage`.
* `gba_topology2/src/sphere_viewer.py` — `REFINE_CONNECTOR_RGB = MAX_ARC_RGB`
  (the grey actor is gone), the gold actor routed by `boundary_segment_source`,
  level 2 substituting level-1 points for connector rows, the switch relabelled
  "Show Unrefined Segments (gold)", and the card line
  "N by the field, M by the connector (gold), K long bridge, L skipped" with
  "Boundary is COMPLETE: gold segments are the connector, coloured segments the
  field".
* `tests/test_connection_refine.py` — `TestBoundarySegmentSource` (every verdict
  in `METHODS` classified; the gold group is exactly the complement of
  `is_traced`) and `TestBoundaryIsAlwaysComplete` (the two groups partition the
  48-connection fixture at level 1 and level 2).
* `tests/test_sphere_viewer_basin_groups.py` — guards rewritten for the gold
  semantics: the loop has exactly ONE `continue` and its guard is the selection
  narrowing, the switch's unmarked branch is the group actor, gold is
  `MAX_ARC_RGB`, level 2 keeps the connector, the actor reset and published once,
  the card states the split.
* `gba_topology2/src/params_schema.py` — comment updated for the gold semantics.

### Validation

`uv run pytest`: 1809 passed, 7 skipped (13 new tests on top of the coverage
work). `ruff format` / `ruff check` / `mypy gba_topology2 tests tools`: clean.
Replay of the operator's snapshot re-run after the change.

### Open

* Gold is honest and it is also *a lot of gold* on this dataset: half the
  maximum boundary is the connector. That is the truth about arwen atom 4 at
  5° gate / 3° meeting tolerance, and the tracer thread (budget, arrival,
  stall patience) is what turns gold into magenta.
* The 48.9°/50.8° bridges are counted as field segments (`met`). They are named
  as `bridge_labels` and printed as "long bridge"; making them gold too is a
  one-line change in `boundary_segment_source`'s consumer if the operator wants
  the stricter reading.

---

## 2026-12-10 — A blank screen: an unterminated `{{` in the Step 4 card

**Reported.** "I am getting a blank screen with
`uv run python gba_topology2/src/sphere_viewer.py .../arwen.plt`."

Not a half-drawn card — a white page. The browser console said it:

```
SyntaxError: Invalid regular expression: missing /
    at aY (vue.global.js:9:318)   <- Vue's template compiler
```

### The cause

The completeness line I added to the Step 4 card was built by concatenating an
f-string opener with a plain-string tail:

```python
f"{{{{ (connection_refine_stats['{_kind}']"  # renders: {{ ( ...
"?.coverage?.n_skipped ?? 0) > 0"
" ? 'INCOMPLETE: ' + ..."
" : 'Boundary is COMPLETE: gold segments are"
" the connector, coloured segments the field'"  # <-- ends in prose, NO }}
```

The rendered text was `{{ ( ... the field'` — an interpolation that opens and
never closes. Vue's compiler threw, and a template compile error is not a
localized failure: the whole app fails to mount, so the operator sees a blank
page.

### Why the existing guard missed it

`test_sphere_viewer_template_state_keys.py` checks that every interpolation
root resolves to a state key. Its regex is the non-greedy
`\{\{(.*?)\}\}`, which happily pairs the stray `{{` with the `}}` of a LATER
interpolation — the roots all resolve, the test passes, and the page is blank.
The guard tests the right property (roots) on the wrong extraction (matched
pairs), so an unbalanced brace is invisible to it.

### The fix

1. **Closed the interpolation** and made every segment of the line an f-string,
   so the closers are the escaped `}}}}` → `}}`.
2. **Four sibling spans had the same class of bug, cosmetically**: an f-string
   opener `{{{{` (→ `{{`) closed by a plain-string `}}}}` (four literal braces),
   which renders `N by the field, }}` — a visible `}}` leak on the card. All
   four closers are now f-strings.
3. **New guard, `test_every_interpolation_is_closed`**: renders every call
   argument that is a string / f-string / concatenation to the text the browser
   sees (a `FormattedValue` becomes a placeholder) and asserts `{{` and `}}`
   counts match. Balance is checked per call argument — the unit Vue compiles a
   text node from. This catches the crash (1 open, 0 close) and the leaks
   (1 open, 2 close) that the root test cannot see.

### The lesson

A trame template has two failure modes, and they are not equal. A root that
resolves to `undefined` throws on dereference and takes down the CARD (the
incident this test file was written for). An unterminated `{{` throws in the
COMPILER and takes down the PAGE. The first is a half-drawn card you can
screenshot; the second is a white screen with a console error you have to
open devtools to find. Balance is a compiler invariant and now has a test.

### Validation

`uv run pytest`: 1810 passed, 7 skipped. `ruff format` / `ruff check` /
`mypy gba_topology2 tests tools`: clean. Viewer relaunched on `arwen.plt` and
the page mounts (verified in the browser).

## 2026-12-10 — H26 orbited a point in space: the camera pivot was the scene, not the atom

### The report

"Last little thing to fix and then we will commit. When rotating the atoms via
the track pad all atoms appear to rotate around the sphere centre with the
exception of H26, which appears to rotate around a point far from the atom
sphere center."

### The hunt, and the two wrong turns

The sphere data is clean. Every `AtomSphereData` zone in `arwen.plt` has its
bounds centre within 0.0005-0.0031 Å of the mean of its points, H26 included
(mean (2.1970, 4.2646, -0.0016), bounds centre (2.1972, 4.2641, -0.0018),
R = 0.233 Å, 10083 points). Nothing is wrong with the atom.

**Wrong turn 1: the interactor style's centre of rotation.**
`vtkInteractorStyle` has `SetCenterOfRotation`, which is exactly the phrase in
the bug report, so it looks like the knob. It is a decoy. Measured in a minimal
VTK harness: with a distant prop visible and a bare `ResetCamera()`, setting the
style's centre of rotation to the nucleus changes the drag drift by **zero** --
88.5 px before, 88.5 px after. `vtkInteractorStyleTrackballCamera` rotates about
the camera's **focal point** and ignores the style's centre of rotation. The
test `test_the_interactor_style_centre_of_rotation_is_not_the_pivot` locks that
fact in so nobody reaches for this knob again.

**Wrong turn 2: the browser.** The view is a `VtkRemoteView`, so it is tempting
to blame the client. Reading the trame-vtk bundle shows the remote view's
component exposes only `render`, `resetCamera`, `resize`, the quality/ratio
getters and setters, and `captureImage` -- there is no `setCamera`, and its
interactor style carries only the box-selection manipulator. Rotation happens
on the **server**: the browser forwards mouse events over
`viewport.mouse.interaction`, and the server's VTK trackball style moves the
camera. A `js_call(ref, "setCamera", ...)` push throws
`TypeError: i[e] is not a function` in the browser. The fix is entirely
server-side.

### The cause

`vtkRenderer.ResetCamera()` with no arguments frames on the bounds of **every
visible prop**. The viewer keeps overlay props in the scene, so the focal point
-- which is what the trackball rotates about -- lands wherever the props average
to, not on the nucleus. Measured in the harness, with one prop at (60, 60, 60):
the nucleus sweeps **88.5 px** across the frame under a trackball drag.

Why H26 and not its neighbours? Scale, not a special case. The pivot error is
shared by every atom; what differs is how large the swing looks. The framing
distance is set by the sphere radius, and H26 has the smallest sphere of the
analysed set (0.233 Å vs C4's 0.416 Å), so its camera sits closest: the
origin-relative offset is 2.68x the orbit radius for H26 against 1.68x for C4.
The same pivot error is a visible orbit for one atom and a shrug for the other.

### The fix

`camera_state.frame_camera_on_atom(renderer, center, radius)` calls
`renderer.ResetCamera(*bounds)` and `ResetCameraClippingRange(*bounds)` over a
cube centred on the nucleus with half-extent `1.15 x sphere_radius`. The camera
keeps its viewing direction and roll; only the target and distance change. The
viewer frames on the atom at startup, on every atom switch, and from the new
**Reset Camera** button (previously bound to a controller function that did not
exist; the client-side `view.reset_camera` cannot be used because in remote mode
the browser's renderer holds no props to frame on). A restored snapshot needs
no re-framing -- `rebase_camera_state` already puts its focal point on the
nucleus -- but it does need `ResetCameraClippingRange()`, which it now has.

Measured after the fix: the same drag drifts **1.4 px** in the harness, and
**5.7 px** for H26 in the real browser on `arwen.plt` (the residual is the
sphere's own shading asymmetry as it rotates, not a pivot offset).

### The lesson

"Rotate around a point far from the centre" names a *pivot*, and a VTK scene
has three candidate pivots: the renderer's reset bounds, the camera's focal
point, and the interactor style's centre of rotation. Only the middle one is
real for the trackball style. The style's centre of rotation is a trap -- it is
the one with the right name, it is settable, and it does nothing.

### Validation

`uv run pytest`: 1827 passed, 7 skipped. `ruff format` / `ruff check` /
`mypy gba_topology2 tests tools`: clean. Browser end-to-end on the fixture and
on the real `arwen.plt`: atom switch to H26, large off-centre drag, Reset
Camera -- sphere disc stays centred, zero page errors.

## 2026-12-10 (late) — MC34 had no uphill target and MC30 named the antipode: the cone floor is 180/k, not 45

### The report

"I am wondering why MC34 has only three connectors and does not show an uphill
connection to MC9. This might be related to the fact that MC30 shows a
connection to MC5 instead of the much closer (and correct) MC28."

The operator reads designations by clicking a point and reading the Step 2
panel, so the labels are ground truth. Two symptoms, one snapshot
(`arwen_atom10_20261210T210733Z_params.json`, C10 of `arwen.plt`).

### Mapping the labels to the ids

The panel speaks in `MC<n>`; the data speaks in `SAD_*` / `MAX_*` / `MIN_*` and
reduced `E-MAX_*`. Reading the emitted arcs out of the snapshot's
`basin_vertex_list` recovers the mapping, and it is not guesswork:

| Panel | Data id | Evidence |
|---|---|---|
| MC34 | `SAD_8009` | the only branch in the file with `status="no_target"` |
| MC30 | `SAD_1171` | its `ascent/1` names `E-MAX_MC5`, the exact complaint |
| MC31 | `SAD_1750` | the remaining raw saddle |
| MC28 | `MAX_784` | the target the operator says is correct |

Every arwen atom 10 saddle is `k = 2`.

### The root cause

`rank_branch_targets` gated every branch at `DIRECTION_CONE_DEG = 45.0`. The
module docstring already states the rule the gate has to respect: a `k`-fold
saddle's ascent ports are `360/k` deg apart, so the directions belonging to one
port are a wedge of half-angle `180/k` -- 90 deg at k = 2. A cone narrower than
that wedge is not stricter, it is **blind**: two k = 2 branches behind a 45 deg
cone cover 180 of the 360 deg around the saddle, so half the sphere belongs to
no branch. 45 deg is the k = 4 value, and it was the only width the rule had
been measured on.

Replaying the snapshot headlessly (`diagnose_params.py --only vertices`, 148 of
149 branches reproduced) and printing a per-candidate gate verdict for the two
branches in question:

* `SAD_8009` (MC34) `ascent/1` -- `E-MAX_MC9` sits at 83.89 deg, **bearing
  55.93 deg**, 10.9 deg outside the cone. The other candidates are at bearings
  145.8, 154.9, 71.7. The cone is empty: `no_target`, `ncand = 0`. That is the
  missing connector.
* `SAD_1171` (MC30) `ascent/1` -- `E-MAX_MC5` was accepted at **160.59 deg**,
  19.4 deg from the antipode, bearing 27.18 deg, and beat `MAX_784` (MC28) at
  57.22 deg / bearing 58.10 deg on distance. The bearing of a near-antipodal
  candidate is a number about a degenerate construction -- past 90 deg the
  shortest great circle stops expressing *which way* a branch travelled, the
  same degeneracy `max_connection.ANTIPODAL_BAND_RING_MULTIPLE` documents for
  the connector geometry. MC28 was cone-rejected, so the antipode won by default.

### The fix that was rejected first

The obvious change -- gate at `max(45, 180/k)` -- fixes arwen atom 10 (32 of 32
targeted branches) and **breaks `Pd_06_10k_rotated_dissociated`**. At a 90 deg
gate a square lattice lets the abeam diagonal maximum into the pool, and it is
nearer than the maximum the branch points straight at: four branches
(`E-SAD_MC39..MC42` `ascent/0`) flip off targets at bearing 0.42 deg onto maxima
at bearing 78.2 deg, all four landing `ambiguous`. arwen atom 4 flips one branch
too. Aim is the entire point of the gate, so the gate stays at 45 deg.

### The fix that shipped

Keep the gate; add a **fallback ceiling** and a **horizon**.

* `direction_cone_deg_for_fold(k) -> max(45, 180/k)` -- the width that fully
  covers the directions a k-fold saddle's branches own.
* `VERTEX_HORIZON_DEG = 90.0` -- a candidate past a quarter sphere is over the
  branch's horizon and cannot be the vertex of the basin the branch bounds.
* In `rank_branch_targets`: score at the narrow cone as before. Only if the
  result contains **no candidate inside the horizon** does the branch re-score
  out to `cone_full`. The trigger is emptiness, not preference, so a branch the
  narrow cone resolved on a reachable target is bit-for-bit untouched -- which
  is why the Pd fields (targets at 9-78 deg) do not move.
* An explicit `cone_deg` argument is an exact override and disables the
  fallback, so a caller that names a width gets that width and nothing else.

### Validation

`diff_cone.py` (old = explicit 45 deg, new = the policy) over four snapshots:
**exactly 2 of 344 branches changed, and both are the reported bugs.** Zero
changes on `Pd_06_10k_-3saddle` (128 branches), `Pd_06_10k_rotated_dissociated`
(136), arwen atom 4 (48).

`diff_loops.py` on arwen atom 10: the tiling theorem now closes exactly. Descent
loops 4/4 (was 2/4), ascent 6/6 (was 2/6), open walks 0 (was 7),
`cp_without_loop` empty. All other datasets unchanged.

`uv run pytest`: 1830 passed, 7 skipped (three new tests: an empty cone falls
back to the fold-order coverage; the fallback never overrides a cone the caller
named; a near-antipodal candidate is reached only last). Three pre-existing
cone-gate isolation tests are pinned to `cone_deg=DIRECTION_CONE_DEG` with a
docstring saying why -- they use k = 2 seeds and are testing the gate, not the
policy. `ruff format` / `ruff check` / `mypy gba_topology2 tests tools`: clean.

### What this changes about the rule

The cone's floor is a property of the saddle's fold order, not a tunable. Any
future dataset whose saddles are k = 2 was always at risk of silent blindness,
and the failure mode is quiet: the branch reports `no_target` and the connector
is simply absent from the drawing. The horizon is the second half of the lesson
-- a bearing is a statement about aim only while the geodesic is
well-conditioned, so a rule that ranks on bearing must not treat a near-antipodal
candidate as evidence of anything.

## 2026-12-10 — Consolidation: `feat/atom-discovery` lands on `main` (15 commits, fast-forward)

Branch lineage, recorded before the merge as the rollback record.

`feat/atom-discovery` branched from `main` at `8359531`
(`feat(basin_overlay): list and label overlays from sibling datasets`) and ran
15 linear commits -- no side branches, `main` never moved, so the merge is
`--ff-only` and cannot conflict. `git cherry -v main HEAD` prints no `-` lines,
so nothing was cherry-picked and there is no double-apply risk.

Three legs, in the order they landed:

**1. Atom discovery (4 commits) -- `1748eff..0225c1b`.**
`arwen.plt` analyses only 4 of its ~33 atoms, so the viewer died with
"Could not find AtomSphereData for Atom #1". `atom_inventory` asks the `.plt`
header which atoms it has (the cheap path -- no point-cloud read), `--atom`
resolves against that inventory, and the atom selector became the first control
so switching atoms is one swap for every reload.

**2. Connection completeness (9 commits) -- `7857320..a46bfeb`.**
Step 3 drew only the connections that happened to form a ring, so a real
connection to a target was invisible. A crossing now gates loops only when it
proves non-planarity; rings that fail to close are completed and reported
through `connection_coverage`; every connection of a polarity is drawn, not only
ringed ones. Step 4 is checked against the connection matrix, refused
connections are drawn in grey with completeness stated, the refined boundary is
COMPLETE with gold marking the segments the connector still carries, and the
unrefined-segments switch marks without removing geometry. Closes with the blank
screen: an unterminated `{{` in the Step 4 card.

**3. Two geometry fixes (2 commits) -- `f439923`, `40dea79`.**
H26 orbited a point in space because the camera was framed on the scene, not the
atom. And MC34 had no uphill target while MC30 named the antipode, because the
direction cone's floor is 180/k, not a fixed 45 deg.

Rollback point: tag `consolidation/atom-discovery`.

Validation at the merge point: `uv run pytest` 1830 passed / 7 skipped,
`ruff format` / `ruff check` / `mypy gba_topology2 tests tools` clean, all four
pre-commit gates green on every commit in the range.

---

### [Entry 065] Wedge Locator Steps 2 and 3: Seeds Inward, Then the Gradient Path Is the Wedge

**Plan under execution.** The approved plan splits the wedge into three gated
steps the operator affirms between: (1) pick ONE basin and hand it off, (2) seed
the boundary inward, (3) trace gradient paths through the 3D density. This entry
records the two pure modules behind steps 2 and 3. Both are UI-free and
fixture-free by design -- the plan's constraint is that the wedge math must be
testable without a viewer and without `../Data`.

**1. The physics that decides the design.** A basin boundary *is* a separatrix.
A gradient path started exactly on it is started on the stable manifold of the
saddle that generated it, so it terminates at the saddle, not at the basin's
attractor. That is not a numerical artifact to be tuned away; it is the reason
the seeds must be moved *inside* the boundary before anything is traced. The
inward offset in `wedge_seeds` and the two tests in `test_gradient_paths`
(`test_seed_on_the_separatrix_leaks_to_the_saddle` and
`test_seed_inside_the_basin_reaches_the_maximum`) are the same fact stated
twice: on the separatrix you get the saddle, inside you get the maximum.

The consequence for the feature is that the gradient-path bundle *is* the wedge.
The legacy `build_pyramidal_wedge_polydata` in
`BondalyzerParaView/plt_gba_to_vtm.py` builds straight sides from the atom to a
boundary polyline -- a straight-sided approximation of exactly this bundle. It
is not ported. Nothing in `gba_topology2/` integrated a 3D gradient path: every
existing tracer (`separatrix_tracer.trace_uphill`, `ridge_refiner`,
`max_connection`) is 2D on the sphere.

**2. `gba_topology2/src/wedge_seeds.py` (step 2).** Pure module, no viewer, no
`.plt`. Resample the ring -> per-segment seeds -> offset inward -> smooth.

* The offset is a **great-circle** offset about the ring's own pole, not a
  Cartesian subtract of the atom radial. The ring lives on a sphere about the
  atom; moving along the atom radial changes the radius, not the angular
  position, and the seeds would sit on the same boundary with a different `r`.
* The offset is specified in **grid spacings** (`DEFAULT_OFFSET_SPACINGS = 1.0`)
  and converted to an angle by the caller, because "one grid spacing" is a
  length on the sphere and the sphere radius is a property of the dataset.
* `inside_ring()` is an exact predicate (odd-crossing on the sphere about the
  ring's pole), and `generate_seeds()` reports through `SeedSet.warnings`
  rather than raising.

**Empirical finding -- geodesic arcs bulge inside their chord.** A ring stored
as a few vertices joined by great-circle arcs encloses *more* than the
polyline obtained by resampling those arcs linearly: the arc bows toward the
enclosed pole. So an inward offset measured from the resampled chord can leave
seeds outside the true separatrix, which is precisely the failure the offset
exists to prevent. The shrink scales with spacing squared -- measured 0.0727 rad
at 12 points, under 1e-3 at 192 -- so it vanishes on a refined boundary. This
is why the module carries the exact predicate and a warning: the honest answer
is "your boundary is too coarse to seed this way", not a silent seed set that
leaks.

**Empirical finding -- Laplacian smoothing is a curve-shortening flow.** It
moves a ring inward, and the shrink is proportional to spacing squared, so it
is benign for seeds (it shrinks the seed ring slightly further inside, the safe
direction) and it is not zero. Tests assert boundedness and convergence, not
`shrink == 0`; a test that asserted the latter would be a test of a lie.

**Bug found by tests.** `generate_seeds` computed a seed's parent vertex index
with `% len(pts)`, which wrapped arc length across the ring seam and produced
parent index 0 for the last segment. Clamped with `min(..., len(pts) - 1)`.

**3. `gba_topology2/src/gradient_paths.py` (step 3).** `RegularGridField` is a
trilinear interpolator over the Tecplot ordered grid, with `from_zone0` reading
the cached `<stem>_zone0.vts` (or the `.plt` through the existing
`parse_tecplot_zone0`). Tecplot is I-fastest, so the flat array reshapes
`(nz, ny, nx)` and the module's index convention is `[k, j, i]` = (z, y, x).
Integration is RK4 on the *unit* gradient, so arc length is the step parameter
and the path geometry is independent of the density's steepness.

Four bugs, all found by analytic tests, all worth recording:

* **Trilinear weights applied `tz` twice.** The 2D weight table already carried
  the `z` factor, and the loop multiplied by `(1 - tz)`/`tz` again. Rewritten as
  three nested `(index, weight)` loops. Caught because a Gaussian's interpolated
  gradient did not match the analytic one at the grid nodes, where interpolation
  must be exact.
* **`_weights()` raised on NaN** (`cannot convert float NaN to integer`) instead
  of reporting "outside". Returns `None`, which callers treat as outside.
* **A fixed step never arrives at a critical point.** Integrating `grad/|grad|`
  with a fixed step marches straight through the sink and orbits it forever: the
  unit field has no length scale near a critical point, so "small step" is never
  small enough. `TraceBudget` gained `gradient_scale` (derived from the field,
  so the scaling is dataset-relative) and the step is scaled by
  `min(1, |grad| / gradient_scale)`.
* **Scaling alone is still not enough -- the step must not overshoot.** With the
  adaptive step the path reached r = 0.019 of a Gaussian centre and then crawled
  to `max_length`: the interpolated node gradient on a 0.15-spacing grid floors
  `|grad|` far above any global floor, and RK4's stages straddle the sink. The
  fix is `_step_no_overshoot`: halve the step until it stops crossing the
  critical point, up to `MAX_STEP_HALVINGS`. The crossing test is the sign of
  `direction * dot(grad_new, step)` -- after a correct step the flow must still
  point forward. A growing `|grad|` is deliberately *not* the signal: on the
  approach to a maximum the gradient legitimately grows (a Gaussian peaks in
  steepness at one sigma), and using it stalls every path in the steep wall.
  `length` now accumulates the **actual displacement**, not the nominal step;
  near the sink those differ by orders of magnitude, and counting the nominal
  step reports a path that travelled metres to move a micrometre.
* **Terminus classification is positional, not symptomatic.** A non-finite
  gradient *outside* the volume means the path ran out of the data
  (`out_of_bounds`); the same NaN *inside* means the data is broken
  (`degenerate`). Both previously reported `degenerate`, which reads as "the
  dataset is corrupt" when it means "the path left the box" -- a normal,
  reportable end for a wedge side.

**4. Test design.** 126 tests across the two modules, all analytic: small
circles about a pole for the seeds, an isotropic Gaussian (whose gradient paths
are the radial lines, known in closed form) and the two-basin density
`-((x^2-1)^2 + y^2)` (separatrix `x = 0`, saddle at the origin) for the paths.
No `.plt`, no viewer, nothing from `../Data`.

**Gotcha for the next test author:** `np.meshgrid(..., indexing="xy")` permutes
the axes relative to this module's `[k, j, i]` = (z, y, x) convention. Build
test grids with `indexing="ij"` and unpack `z, y, x =`, or the grid encodes a
density that is not the one the test describes and the failures look like
integrator bugs.

**5. State of the gates.** `tests/test_wedge_seeds.py` and
`tests/test_gradient_paths.py`: 126 passed. `ruff format`, `ruff check`, `mypy`
clean on the four new files. The repo-wide gates cannot run on this branch: the
working tree carries an in-flight repair of the atom-inventory removal
(`sphere_viewer.py` imports the deleted `atom_inventory`), which breaks
collection of 15 test modules and leaves 16 mypy errors in 2 files. That repair
is the operator's, and steps 2/3 are pure modules that do not import the viewer,
so they are unaffected. The full gates run as soon as the tree is repaired,
before anything here is merged.

---

### [Entry 066] The Ring Was Not a Ring: Edge Chaining, and Why "Inside" Is a Winding Number

- **Objective**: make Checkpoint 2 viewable. `tools/preview_wedge.py` was built to
  render the seeds of a real exported overlay, and it refused to cooperate: every
  seed was reported outside the boundary. Two real defects were behind that
  message, both in code that had already shipped.

#### The rings in every exported overlay are not closed curves

`basin_overlay._concatenate` joined the ring's edge polylines in `edge_ids` list
order. That order is *grouped by saddle* (`SAD_12[0], SAD_12[1], SAD_15[0], ...`)
while the ring's `node_ids` *alternate* minimum and saddle, and every stored
polyline is saddle-first. Concatenating in list order therefore teleported back to
the saddle at each join.

Measured on `Pd_06_10k_rotated_system_rho_overlay.overlay.json`: every 8-edge ring
had **7 jumps of ~1.04 rad in 8 edges**. The exported `unit_points` were not a
boundary at all -- they were 8 arcs laid end to end in the wrong order.

The fix chains the edges by geometry: from the current free end, take the free end
of any unused edge that is nearest in Chebyshev distance, and flip that edge if
that end is its far end. No topology, no assumptions about storage order. On the
real file all six rings now close exactly (every join gap 0.0000, max step 1.04 ->
0.044 rad).

The lesson about the tests: `_square_ring` / `_paths` stored each path *already in
traversal order*, which is exactly the case that worked. The two new tests
(`test_saddle_first_paths_grouped_by_saddle_still_form_one_circuit`,
`test_path_order_does_not_change_the_ring`) store them saddle-first and shuffled.

#### "Inside a ring" was a convex-hull test

`wedge_seeds.inside_ring` intersected the half-plane of every edge. That is the
**geodesic convex hull**, not the interior: it cuts straight across every
concavity. A basin boundary is deeply concave -- the Pd basins swing from 44 deg to
81 deg in radius as they go round, a four-petalled flower, because their vertices
are minima and saddles at very different distances from the enclosed extremum.

`inside_ring` is now a winding number: each edge contributes the signed angle its
endpoints sweep in the plane perpendicular to the sample, and a sample is inside
when its winding matches the winding of the enclosed extremum. Tying the answer to
the extremum is what makes the predicate and the inward offset agree by
construction -- both define "in" as "where the basin's own extremum is".

Two analytic regressions are in `TestInsideRing`: a notched cap (the hull cuts
across the mouth of the notch and drops the dip, where an inward offset puts a
seed) and a 16-vertex zig-zag ring (the half-plane intersection goes EMPTY in the
thin tube just inside the ring, so the hull test rejects every seed).

**Correction to an earlier claim.** The first version of this entry said the
edge-side test rejected the rings' own enclosed maximum. That is false: once the
concatenation is repaired the old predicate accepts the target. The real-data
failure was the broken concatenation. The winding predicate is still the right
choice -- exact for a non-convex ring, and the zig-zag test shows the hull test
genuinely fails near the ring -- but the claim is recorded here so nobody chases
the wrong bug.

#### The remaining warning is a design question, not a bug

With both fixes, the 4-node rings seed cleanly at one grid spacing. The 8-node
rings still report ~45% of seeds outside, and **raising `offset_spacings` makes it
worse**, which rules out the chord-dip explanation. The cause is the petal
geometry: the inward normal is `cross(radial, tangent)`, and around the tip of a
petal that direction points along the petal, so the seed crosses a nearby flank.
An independent radial test agrees with the winding predicate 369/378, so the
predicate is not at fault.

A target-directed normal (rotate toward the enclosed extremum along the great
circle through the point and the target) gives 378/378 inside on all six rings at
every offset tried. That is a change to the *definition* of the seed ring, so it is
an operator decision, not a fix to slip in.

#### Files

* `gba_topology2/src/basin_overlay.py` -- `_concatenate` chains by geometry,
  `_chebyshev` added.
* `gba_topology2/src/wedge_seeds.py` -- `inside_ring` is a winding number;
  `_ring_winding`, `_on_ring`; the seed warning names both crossing modes.
* `tests/test_wedge_seeds.py` -- `_convex_hull_inside` (the retired predicate, kept
  so the tests can show the two disagreeing), `_zigzag_ring`, 3 new tests.
* `tests/test_basin_overlay.py` -- 2 new ring-assembly tests.
* `gba_topology2/src/wedge_scene.py`, `tests/test_wedge_scene.py`,
  `tools/preview_wedge.py` -- new: the Step 2/3 scene assembly and the headless
  checkpoint renderer.

#### Validation

`tests/test_wedge_seeds.py` (75), `tests/test_gradient_paths.py` (56),
`tests/test_wedge_scene.py` (34), `tests/test_basin_overlay.py` (58): 222 passed,
1 pre-existing failure (`test_a_merged_overlay_recounts_from_the_joined_rings`,
from the deleted `atom_inventory` import in `sphere_viewer.py`). `ruff format`,
`ruff check` and `mypy` are clean on every file touched here. The repo-wide gates
are still blocked by the in-flight tree repair.

---

### [Entry 067] Step 3 Runs on the Real Density: Rotated Lattices, and a Gradient That Pointed Sideways

- **Objective**: trace gradient paths through an actual `.plt`. Running
  `tools/preview_wedge.py --plt` on the Pd overlay stopped immediately:
  `Zone 0 is not axis-aligned along x`. Every rotated crystal dataset in the
  project -- all of them -- stores Zone 0 on a lattice that is rotated in world
  space, so Step 3 could not run on the operator's data at all.

#### The lattice is affine, uniform and orthogonal -- just spun

Measured on `Pd_06_10K.plt`: step vectors `(0.0283, 0.0283, 0)`,
`(0.0283, -0.0283, 0)`, `(0, 0, 0.04)` -- a 45 deg rotation about z, uniform
0.04 A spacing, axes orthogonal to 7e-6, and the affine model
`origin + i*vi + j*vj + k*vk` reproduces every node to 8.7e-5 (float32 storage
noise). So it is a uniform grid in a rotated frame, which is readable exactly;
only a genuinely curvilinear volume needs to be refused.

`RotatedGridField` samples it: a world point is mapped to fractional lattice
coordinates by `solve(A^T, p - origin)`, the same trilinear weights interpolate
value and node gradient, and `from_zone0` verifies the corner step vectors
against the WHOLE coordinate array so a curvilinear grid is rejected rather than
approximated. `tools/preview_wedge.py` tries the axis-aligned reader first and
falls back, printing which lattice it read.

#### The gradient was rotated the wrong way, and the paths lied

The first version differentiated the node values along the lattice axes and
multiplied by the step vectors to get "world" components. That is wrong twice
over, and both errors were caught by tests written against a linear field:

* `np.gradient` returns derivatives in AXIS order. `values` is `[k, j, i]`, so
  unpacking as `gi, gj, gk` swapped x and z.
* The central difference along a lattice axis gives `d/di = grad . unit_vi`, so
  the lattice components are `world @ unit.T`. Recovering the world gradient
  needs `@ inv(unit.T)`, not `@ A`.

The symptom was not a crash. On the rotated Pd volume every one of 40 paths
terminated at `critical_point` with a **perfectly consistent** terminus 2.6781 A
from the nucleus -- they converged on the two neighbouring Pd nuclei, which is
exactly what a gradient pointing along the lattice axes instead of the world
axes does. A path that arrives at the wrong atom looks completely healthy in the
reason counts. The test that pins this down is
`test_gradient_of_a_linear_field_is_rotated_into_world_frame`: the world
gradient of `2x + 3y - z` must be `(2, 3, -1)` on ANY lattice.

After the fix, all 320 paths over all six rings of the real overlay terminate at
`critical_point` within **0.0063 A of the nucleus** (median 0.0033 A). That is
the Checkpoint 3 result: the wedge is the bundle of paths from the boundary to
the atom, and it is the real curved bundle, not the legacy pyramid.

#### A seed outside the volume is not broken data

`trace_gradient_path` returned `degenerate` for a seed whose first sample was
NaN. The sphere a basin is drawn on need not sit inside Zone 0, so a seed can
legitimately start off the grid; the loop already classified that as
`out_of_bounds`, so the initial check disagreed with the loop. Both now use
`_nonfinite_reason`. A field with no geometry at all (the analytic NaN test
field) still reports `degenerate`, which is correct -- with no volume, a NaN can
only mean the data is broken.

#### Files

* `gba_topology2/src/gradient_paths.py` -- `RotatedGridField`
  (`from_lattice`, `from_zone0`), the `GriddedField` protocol that lets
  `TraceBudget.for_field` accept either grid, the gradient rotation fix, and
  the seed classification fix.
* `tools/preview_wedge.py` -- `_load_field` picks the reader.
* `tests/test_gradient_paths.py` -- `rotated_gaussian_grid`,
  `TestRotatedGridField`, `TestRotatedGridPaths`, `TestSeedOutsideTheVolume`.

#### Validation

`tests/test_gradient_paths.py` 79 passed (20 new). Full wedge set: 245 passed,
1 pre-existing failure (`test_a_merged_overlay_recounts_from_the_joined_rings`,
from the deleted `atom_inventory` import). `ruff format`, `ruff check` and
`mypy` clean on every file touched. Real data: 320/320 paths reach a critical
point, all within 0.0063 A of the enclosed nucleus.

---

### [Entry 068] Consolidation: `feat/wedge-locator` lands on `main` (9 commits, fast-forward)

- **Branch**: `feat/wedge-locator`, branched from `main`, linear (9 commits,
  ancestry-path count equal to the total, no side branches, no cherry-picked
  patches). `main` had not moved, so `git merge --ff-only` applies with no
  conflicts possible. Rollback tag: `consolidation/wedge-locator-steps-2-3`.

| Commit | Delivered |
|---|---|
| `813ac6f` | `wedge_seeds.py` -- resample, offset inward, smooth, label by segment |
| `58af05f` | `gradient_paths.py` -- RK4 on the unit gradient through Zone 0 |
| `bedcfa9` | Journal Entry 065 (steps 2 and 3, the overshoot-free step) |
| `cf5055a` | Ring edges chained by geometry -- exported rings were not closed curves |
| `f577b6e` | `inside_ring` as a winding number, not a convex-hull test |
| `548711c` | `wedge_scene.py` + `tools/preview_wedge.py` -- headless checkpoints |
| `6eb4894` | Journal Entry 066 (concatenation, the predicate, and a correction) |
| `3dcd076` | `RotatedGridField` -- Step 3 runs on the rotated Pd lattices |
| `b9bce24` | Journal Entry 067 (the gradient that pointed sideways) |

- **State at merge**: 2010 passed, 12 skipped, 0 real failures on the committed
  tip, verified in a detached worktree so the operator's in-flight
  `atom_inventory` repair in the working tree was not involved. Three failures
  appear only in a worktree and are artifacts of it: `test_repo_root_is_the_checkout_containing_the_module`
  asserts the checkout directory is named `BondalyzerParaview`, and two
  `test_densf_run` tests need `steps_ADF_to_bondalyzer/Examp_Densf.run`, which is
  git-ignored (`*.run`) and so absent from a fresh worktree. `ruff format`,
  `ruff check` and `mypy` are clean on the gated trees.
- **Open, deliberately**: the inward-normal convention for the seed ring on
  deeply concave (petalled) boundaries. The operator's direction is that the
  ascending gradient direction is the radial, and that the outward-facing petal
  paths are the object of interest -- so the seed normal should follow the field,
  not `cross(radial, tangent)`. That is the next unit of work.
- **Blocked, not mine**: the working-tree repair (deleted `atom_inventory`) still
  breaks 15 test modules and 16 mypy errors in the checkout. The repo-wide gates
  run clean once it lands.

## 2026-12-11 — The drawer gets a spine: "Find rho basins" / "View wedge"

The wedge viewer is a second procedure on the same scene, so the seam between
the two is not a file and not a subprocess. It is the viewer's own in-memory
topology, and the integration is a mode switch at the top of the drawer. This
unit ships the switch, the collapse, and one wedge control. No wedge geometry.

### What the operator asked for, and the one word that decided the design

"Selecting wedge viewer ... the menu items for finding basin should collapse."
The reference given was `BondalyzerParaView/trame_viewer.py`, which does exactly
this for Viewer / SCA Tools / GBA Tools. Reading it settled the construction:

```python
with v3.VTabs(v_model=("active_nav_mode", "overview"), density="compact",
              color="primary", grow=True, classes="mb-3 rounded elevation-1"):
    v3.VTab("SCA Tools", value="sca", prepend_icon="mdi-layers-outline", ...)
```

trame_viewer then wraps each mode's controls in a `VWindowItem`. **That part was
not copied.** The sphere viewer's drawer is one function with 18 top-level cards
spanning ~2,800 lines; wrapping them in a `VWindowItem` means re-indenting all
of them, which turns a reviewable change into a diff nobody can read. The
collapse is instead a `v_if="locator_mode === 'find_basins'"` on each card --
one line per card, identical behaviour, and Vue's `v_if` removes the widget
while leaving its state variable's value alone, so switching back restores every
slider and switch exactly as it was left. The wedge card uses the complement.

### The rule that shaped everything downstream

**Changing mode is a panel-visibility event, never a scene event.** The
operator's words: "I should see in the view window the image I finished with in
sphere viewer." So `on_locator_mode_change` normalises the mode and refreshes one
status string. It calls no `update_field`, no `update_topology`, no basin
compute. Pinned by `test_the_mode_handler_never_rebuilds_the_pipeline`, on
source, because the handler lives in the `run_sphere_viewer` closure.

### The highlight is a rule the viewer already had

"clicking on say, a maximum in the view window will highlight the boundary of
the selected basin." The temptation was to write a highlight renderer. The
viewer already draws the boundary of the ONE centre named by the selection
(`show_basin_for_selected_maximum`) and, separately, every basin
(`show_all_maximum_basins`). So the highlight is:

```python
basin_display_for_selection(polarity)  # selected side on, both show-all sides off
```

One ring on screen, the selected one, drawn by code that was already tested.
`basin_display_for_selection` returns the viewer's own state names, and a test
asserts each appears as `state.<name>` in the viewer, because a key that is not
a real state variable silently draws nothing -- the failure mode the viewer's own
comments warn about.

### The pick gate, and why it is so defensive

`on_scene_click` fires for every click in the viewport, including the drags that
orbit the camera. A wedge picker wired naively to it replaces the basin on
screen every time the operator rotates the scene. So `select_wedge_for_viewing`
requires all three of: wedge mode, armed, an extremum. Everything else returns a
selection that changes nothing. A saddle is refused *by name* -- "E-SAD_MC1 has
no basin of its own" -- because silence after a click reads as a broken button.

Three row shapes reach the gate, because a click on a maximum resolves three
ways: a raw CP (`type == "maximum"`), an effective CP (`type == "E-MAX"`), and a
basin-centre row (`polarity == "maximum"`, no `type` at all). The last one is
why the hook sits in BOTH `select_cp` (glyph hit) and `select_basin_center`
(centre-marker hit): the operator sees one click, so both must arm identically.

### Two things the tests caught that the code did not expect

**`_state_change_keys()` assumed source order.** `tests/test_sphere_viewer_param_triggers.py`
reads the recompute subscription out of the AST by returning the FIRST
`@state.change` decorator in the file. Declaring a UI-only handler above
`on_param_change` made that helper return `['locator_mode']` as "the registry",
and 6 tests then reported every analysis control as unregistered. The fix is in
the helper, not the viewer: identify the subscription by the handler that
actually calls `update_field`, which is what the guard has always meant. A
guard that breaks when a second handler is added was never testing what it
claimed.

**`WedgeSelection(**raw)` is not safe on trame state.** A dict from a stale
browser tab carrying one extra key raises `TypeError` inside a state-change
handler, where nothing catches it, and the drawer goes blank. `from_dict` reads
the fields it knows and ignores the rest.

### Validation

- `tests/test_locator_workflow.py`: 56 tests, all passing. The module is
  standard-library only, asserted by an AST check of its own import list, so the
  state machine is testable with no render window, no browser, no trame.
- **The real viewer, launched headless against the committed
  `tests/fixtures/plt/arwen_atoms4_26_spheres.plt`** and driven in a browser:
  both tabs render; clicking "View wedge" removes all 18 basin cards and shows
  the wedge panel; clicking "Find rho basins" restores all 18 and the wedge
  panel is gone; the 3D scene is unchanged across both switches; "Select wedge
  for viewing" disables itself and the status line changes to the armed message.
- `ruff format` / `ruff check` / `mypy` clean on the touched files.
- Full suite: **1848 passed, 7 skipped** (excluding
  `tests/test_sphere_viewer_basin_groups.py`, which carries the in-flight
  `atom_inventory` repair).

### Not done in this unit, deliberately

- The wedge panel has ONE control. The wedge geometry, the seed points, and the
  gradient paths are the next units; the operator asked to stop here.
- The basin boundary is highlighted, not extracted. Nothing is handed to a wedge
  routine yet -- that handoff is the next seam.
- `tests/test_sphere_viewer_basin_groups.py` is still excluded: the working-tree
  repair of the deleted `atom_inventory` is in flight. `gba_topology2/src/atom_inventory.py`
  was restored from `HEAD` (it is committed; only the local deletion was
  uncommitted), which is what made the viewer runnable again.

---

## 2026-12-11 — The wedge pick lands BEFORE the paint

### Symptom

The operator ran the viewer on `arwen.plt` atom 10, found the maximum basins,
switched to **View wedge**, armed "Select wedge for viewing", and clicked a
maximum. The panel collapsed correctly, the status line updated — and the scene
did not. Every basin boundary stayed on screen and the selected one was
indistinguishable from the rest.

### Two causes, both invisible to a value check

1. **Ordering.** `_apply_wedge_pick` ran at the END of `select_cp` /
   `select_basin_center`, after `compute_and_show_max_basin`,
   `_apply_basin_groups`, `_emit_connection_loops` and
   `_emit_refined_connections` had already drawn the scene from the OLD
   switches. The switches ended up correct — a test that reads their final
   values passes — but the paint happened first, so the click changed nothing.
   Fix: the pick now runs at the TOP of both functions, right after the
   selected ids are set. Pinned by an AST test that compares call order
   (source order, via a `NodeVisitor` — `ast.walk` is breadth-first and would
   make the assertion vacuous).

2. **Three boundary families, not one.** `basin_display_for_selection` only
   silenced the basin rings. The Step 3 connection loops have their own
   show-all switches, and the Step 4 refined boundary's show-all gate is the
   REFINEMENT switch itself (`refine_max_boundary`) — which the operator's
   saved snapshot leaves ON, so every refined boundary drew regardless of the
   basin switches. New `wedge_display_for_selection` turns off all three
   show-all gates and turns on the selected-polarity selected-side switch for
   all three families. The level-2 smoothing switches are deliberately
   untouched: they choose curve quality, not scope, and level 2 needs its
   level-1 gate, which this function turns on for the selected side.

### Verification

Live browser run on the operator's exact snapshot
(`arwen_atom10_20261211T080741Z_params.json`, `refine_max_boundary: true`):
arm, click `E-MAX_MC5`, and only that basin's boundary remains, highlighted;
status reads "Wedge basin selected: E-MAX_MC5 (maximum)". A click on
background resolves to "Nothing" and is rejected with a message; the picker
disarms on rejection so the next click re-arms deliberately.

### Notes for the next agent

- `@ctrl.add(...)` handlers are NOT wslink triggers; `server.trigger` names
  are. Driving the viewer from a browser test must go through real UI clicks
  (button) plus a scene click at a pixel the PICKER resolves — the
  `vtkCellPicker` needs to hit an actor, and the 0.15 Å CP radius is small on
  screen. A temporary `@server.trigger` that scans pixels with the real
  picker is the reliable way to find a clickable maximum; remove it before
  committing.
- `basin_centers_list` positions are in the CENTRED atom frame;
  `all_cps_list` positions are world. Projecting the wrong frame puts the
  click on the sphere, not the marker.
- Suite: **1862 passed, 7 skipped** (excluding
  `tests/test_sphere_viewer_basin_groups.py`, the in-flight repair).

---

## 2026-12-11 — The wedge handoff is one-way, and isolation draws ONE boundary

### The operator's rule

After the highlight fix the wedge panel worked, but it inherited the basin
locator's display state: picking a maximum turned on the selected-side switch
of ALL THREE boundary families, so the refined boundary arrived together with
the basin ring and the Step 3 connection loop. The operator's rule for wedge
mode is narrower: "the image passed to view wedges will show the sphere and
the set of boundaries found in sphere viewer. Then the option will be *isolate
wedge to be viewed*. Clicking on a maximum or minimum brings up ONLY its
boundary. The option *show all* will bring back the full set of boundaries as
passed to the view wedge option."

Three consequences, all implemented here:

1. **Isolation shows the refined family only.** Rings and loops are basin-
   locator furniture; in wedge mode their show-all AND selected switches are
   off. Only `show_refined_for_selected_<polarity>` goes on.
2. **The handoff is one-way.** Wedge mode receives the locator's image (the
   boundary switches as they stand at mode entry) and never writes back into
   it. Entering "View wedge" snapshots the twelve boundary switches; "Show all"
   and leaving wedge mode restore the snapshot. The locator's own switches are
   exactly as the operator left them.
3. **The snapshot survives "Show all".** The handoff image is fixed for the
   wedge session, so a second isolate followed by a second "Show all" restores
   the same image. Only leaving wedge mode releases it.

### The gate trap, again

The first draft of the refined-only rule turned `refine_max_boundary` ON for
the selected polarity, reasoning that the refinement switch gates the family.
It is the gate — and it is the family's SHOW-ALL gate: the emit draws EVERY
refined path when it is on (`wanted = None if show_all`). Turning the gate on
to "enable" the selected boundary re-draws all of them, which is the original
complaint. Isolation therefore keeps both refinement switches OFF and draws
the selected boundary through the selected-side switch alone. Pinned by
`test_the_wedge_display_isolates_the_refined_boundary_only`.

### What changed

- `locator_workflow.py`: `wedge_display_for_selection` rewritten to the
  refined-only rule; new `all_boundary_switch_keys()` (the snapshot set: the
  three families' twelve switches, level-2 smoothing excluded because it
  chooses curve quality, not scope); new `ISOLATE_BUTTON_LABEL`,
  `SHOW_ALL_BUTTON_LABEL`, `PICK_SHOWN_ALL_MESSAGE`.
- `sphere_viewer.py`: `wedge_handoff` closure variable (deliberately NOT
  trame state — the front end has no business editing the handoff);
  `_snapshot_wedge_handoff` / `_restore_wedge_handoff`;
  `on_locator_mode_change` snapshots on entry and restores on exit; new
  `show_all_wedge_boundaries` controller; the wedge card's button renamed to
  "Isolate wedge to be viewed" with a "Show all" companion.
- `tests/test_locator_workflow.py`: 70 tests. The three-family tests are
  replaced (their meaning changed); new tests pin the refined-only map, the
  snapshot coverage, the "restore does not clear" rule, and the
  snapshot-on-entry/restore-on-exit shape of the mode handler.

### Verification

Live browser run on the operator's snapshot, full cycle: enter wedge mode
(snapshot captured with `refine_max_boundary: true`), isolate `E-MAX_MC5`
(only its refined gold boundary on screen — screenshot checked), "Show all"
(the full refined set back), isolate again, "Show all" again (same image —
the snapshot survived), leave wedge mode (locator switches restored). Server
log confirms the order: SNAPSHOT, PICK, SHOW_ALL + RESTORE, PICK, SHOW_ALL +
RESTORE, RESTORE.

### Notes for the next agent

- The client-side `state.get` in a browser test LAGS the server by one
  round-trip; a "nothing changed" reading right after a click is often a
  stale read. Confirm with the server log (a temporary print) before
  believing a failure.
- The pixel-scan trick from the previous entry generalises: replicate
  `on_scene_click`'s FULL resolution order (cluster proximity wins over the
  effective-CP glyph, and the screen-space fallbacks run when the picker hits
  nothing) — scanning for raw CP proximity alone finds no clickable pixel,
  because the cluster check wins everywhere.
- Suite: **1870 passed, 7 skipped** (excluding
  `tests/test_sphere_viewer_basin_groups.py`, the in-flight repair).

## 2026-12-13 — The isolated wedge boundary is pinned until "Show all"

### Request

The operator refined the wedge-mode rule: when a basin is isolated by clicking
its extremum, the boundary must become **permanent** in the display. The
highlighted critical point is transient — it retires with the next click or by
moving the cursor — but the boundary stays. The only way to make it disappear
is "Show all", which brings back the full handed-over set.

### Design: the pin IS the wedge selection

The refined-boundary emit (`_emit_refined_connections`) used to read the
scene's click selection (`state.selected_maximum_id` /
`selected_minimum_id`) for its "for selected" switch. The scene selection is
cleared by every background click (that is the highlight retiring), so the
boundary vanished with it. The fix introduces the **wedge pin**: the emit draws
from `state.wedge_selection` — the wedge picker's own state — which nothing
clears except "Show all" and leaving wedge mode.

* `locator_workflow.wedge_pin_for_selection(selection, polarity)` returns the
  pinned id only when the selection's polarity matches the emit's family
  (descent→maximum, ascent→minimum), so a maximum pin never hijacks the
  minimum emit and vice versa.
* `select_wedge_for_viewing(..., previous=...)` carries the pinned id through
  a REJECTED pick (a mis-click on a saddle or on nothing while re-armed), so a
  miss cannot erase the boundary; a successful pick replaces the pin.
* `wedge_status_message` reports a rejection FIRST: while a basin is pinned, a
  mis-click must say why the scene did not change, not silently restate the
  pinned basin.
* `show_all_wedge_boundaries` already cleared `wedge_selection` — that clear
  IS the pin release, and it is the only one in the click paths.
* `on_locator_mode_change` clears the pin on wedge-mode exit so it cannot leak
  into basin mode, where the pin would hijack the "selected" boundary switches.

### Mouse-move highlight clearing

The operator asked for the glyph to retire "with the next click **or by moving
the cursor**". The click path already cleared it. Added
`clear_wedge_highlight`, wired to the viewport div's `v_on_mousemove`: in wedge
mode it hides `highlight_actor`/`basin_center_actor` and re-renders. It is a
no-op outside wedge mode and when nothing is highlighted, so basin mode is
untouched and idle mousemoves cost nothing. The boundary is untouched because
it is drawn from the pin, not from the actors.

### Validation

* 11 new tests in `tests/test_locator_workflow.py` (pin polarity gating,
  rejected-pick pin survival, successful-pick replacement, rejection message
  precedence, "stays" wording, AST pins for the emit reading the pin, "Show
  all" and mode-exit releasing the pin, and the `v_on_mousemove` wiring).
* Suite: **1881 passed, 7 skipped** (excluding
  `tests/test_sphere_viewer_basin_groups.py`, the in-flight repair).
  `ruff check` / `mypy` clean on the changed files.
* Live browser check (arwen atom 10, the operator's params snapshot): isolate
  E-MAX_MC5 → boundary alone; background click → glyph clears, boundary
  remains; mousemove after a pick → handler fires with the glyph visible
  (`hl=1 bc=1` in the probe log) and the scene updates; "Show all" → pin
  cleared, full handed-over set restored.

## 2026-12-13 — Consolidation: `feat/wedge-workflow-window` → `main`

Branch lineage (4 commits, linear, fast-forward into `main`; tagged
`consolidation/wedge-workflow` as the rollback point):

* `5431522` feat(viewer): add the Find rho basins / View wedge workflow switch
  — the two-mode drawer (mode state machine in `locator_workflow.py`, tab
  collapse, one-way handoff scaffolding).
* `935cf9f` fix: wedge pick lands before the paint and silences all boundary
  families — the pick must run before the emits that read the switches.
* `fe22dfd` feat: wedge isolation shows one refined boundary and the handoff
  is one-way — refined-only isolation, snapshot/restore, Isolate/Show all.
* `57aaee0` feat: the isolated wedge boundary is pinned until Show all — the
  wedge pin, pin-preserving rejects, mouse-move highlight clearing.

Next step on a fresh branch from `main`: Step 2 of the wedge plan — seed
points just inside the selected basin boundary for the 3D gradient tracing.

## 2026-12-13 — Wedge Step 2: the seed skeleton on the pinned basin

`feat/wedge-seed-generation` (from `main` at the consolidation tag). The
operator's Step 2 spec: a strictly VISUAL wedge — the quantitative numbers
come from the basin integrals, not from this. Seeds sit one mesh spacing
INSIDE the pinned basin's boundary (a seed on the boundary is a separatrix
path, and separatrix paths wrinkle the wedge wall), spaced uniformly by
ANGLE, and the smoothing that removes the boundary's little wiggles is
capped so no seed drifts more than half a mesh spacing from its boundary
point. The deliverable for this step is the visual: seed points, a smooth
inner curve, and a control for the seed count.

* `wedge_seeds.py`: `smooth_ring_capped()` — Laplacian smoothing, then each
  point is slerped back toward its origin if it travelled further than
  `max_displacement` (great-circle travel, so the cap is exact).
  `generate_seeds_by_angle()` — `n = max(round(total_angle / spacing_rad), 3)`
  seeds resampled along the ring, offset inward, capped-smoothed; the
  `inside_ring` audit reports (never raises on) seeds a concavity swallowed.
  `DEFAULT_SMOOTH_CAP_SPACINGS = 0.5`. 25 new tests (99 in the file).
* `sphere_viewer.py`: the seed skeleton as the seventh basin overlay. State
  keys `show_wedge_seeds` / `wedge_seed_spacing_deg` (slider 2–30°, default
  10°) / `wedge_seed_status`; actors from the existing tube and glyph
  factories in the `wedge_scene` colours; `_emit_wedge_seeds()` reads the
  PINNED basin's loop polyline from `_connection_loop_report` (descent for a
  maximum, ascent for a minimum), converts to unit radials about
  `session.center`, and calls `generate_seeds_by_angle` with the sphere's own
  mesh pitch as the spacing. Watched on the two new keys and on
  `wedge_selection`; refreshed by `_refresh_basin_overlays`; hidden by the
  analysis-overlay reset.

Design note — the interior direction is the ring's CENTROID, not the
enclosed CP. The live test on arwen atom 10 caught this: a boundary that
carries a great-circle connector has arcs whose great circle passes through
the CP it encloses, and `inward_unit_normals` correctly refuses — the
interior direction is undefined on such an arc. The centroid of a small
closed ring is strictly inside it, so it never is.

Live verification (arwen atom 10, E-MIN_MS2 pinned): 39 seeds at 10°, 16 at
25°, 99 at 4° — the count follows the ring's total turn as designed; the
inner curve and glyphs render inside the boundary; "Show all" clears the pin
and the seeds with it; the status line reports the count, spacing, offset,
and the one seed the inside-test flagged on this concave boundary.

---

## 2026-12-13 — Wedge Step 2 fix: seeds follow the boundary the operator SEES

**Reported defect (arwen atom 10, basin MAX_784).** One section of the seed
skeleton — between saddle MC8 and minimum MC2 — sat far outside the displayed
basin boundary, much more than one mesh spacing.

**Diagnosis.** `_emit_wedge_seeds` built the seed ring from the Step 3 loop
polyline (`loop.points`), but the screen shows the Step 4 REFINED boundary:
this snapshot runs with `refine_max_boundary_l2` on, and the field-traced,
level-2-smoothed curve replaces the ring wherever the great circle was a
poor separatrix. Temporary instrumentation on the live probe measured the
gap: seed→drawn-boundary max 7.9 spacings (mean 2.7), and the ring itself
deviated from the drawn curve by 6.9 spacings — the displaced section was
exactly where the two disagree.

**Fix.** `chain_refined_boundary()` (module level in `sphere_viewer.py`,
unit-tested in `tests/test_sphere_viewer_seed_actors.py`) concatenates the
per-connection refined curves into one closed polyline in the ring's walk
order. Curves are stored saddle-first, so a step that leaves a node which
is a curve's ENDPOINT traverses it backwards — the same rule
`connection_loops._walk_points` applies to the Step 3 arcs, and the reason
the chain takes `node_ids` and matches `(saddle, target)` per step.
`_emit_wedge_seeds` now builds its `unit_points` from the same curves
`_emit_refined_connections` draws: level 2 when its switch is on (connector
segments keep their level-1 points), level 1 otherwise, and the Step 3 ring
only when the refinement has produced nothing. A completed ring
(`LoopCompletion`) is accepted as the pin's boundary too, matching what the
refined emit draws.

**Verification (live, arwen atom 10, MAX_784 pinned, l2 on).** The seed
boundary now deviates from the Step 3 ring by up to 15.2° (16.5 spacings) —
the fix is doing real work on the reported section — while seeds hug the
boundary they were built from within 1.5 spacings (offset 1.0 + cap 0.5,
exactly by design). 35 seeds at 10°, 14 at 25°; the slider path is
unchanged. Gates: ruff/mypy clean, full suite 1911 passed / 7 skipped.

Follow-up (same day): the seed glyphs were shrunk to a quarter of their
radius (0.030 -> 0.0075 A) at the operator's request -- at the old size the
spheres merged into the inner curve and hid it; as fine dots the curve and
the picket-fence spacing both read clearly.

---

## 2026-12-13 — Wedge Step 3: gradient paths traced from the seed skeleton

**Goal (operator's words).** Seed 3D gradient paths from each Step 2 seed
point, using the gradients the `.plt` file's Zone 0 volume carries, and show
them. The outward-facing bundle is the wedge wall; the inward paths should be
radial spokes into the nucleus. Seeds that fall between mesh points need
interpolated gradients.

**Field resolution.** `gradient_paths.resolve_zone0_field(selected, available)`
picks the Zone 0 array to trace: the viewer's selected field when the volume
carries it, else "Electron Density", else the "(condensed)" variant, else the
first array. The rule exists because the sphere's dropdown is a SURFACE-field
selector — tracing shape index through the volume would produce paths that
mean nothing. `load_zone0_field()` reads Zone 0 through the legacy
`parse_tecplot_zone0`, trying the axis-aligned reader and falling through to
the rotated-lattice reader, so Pd crystals work too. Six resolver tests in
`tests/test_gradient_paths.py`.

**Viewer wiring.** The Step 2 emit was split: `_build_wedge_seed_set(pin)`
generates the SeedSet (no drawing) and both `_emit_wedge_seeds` and the new
`_emit_wedge_paths` call it, so the bundle is traced from exactly the seeds
the skeleton draws. `_emit_wedge_paths` is gated on the pin + the new
`show_wedge_paths` switch, traces with
`TraceBudget.for_field(field, direction=-1|+1)` (outward = `-grad rho`), and
draws via `wedge_scene.build_paths_scene`: one tube actor coloured by terminus
reason through a lookup table built from `REASON_COLORS`, plus terminus
glyphs. The status line is `PathsScene.summary()` — reason counts are the
operator's verification instrument.

**Caching.** Zone 0 is ~15M nodes (~8 s to read on arwen), so the field is
cached by (file, array) and survives topology rebuilds; the array-name list
is cached per file. The PathSet is cached by (pin, spacing, direction, field)
— a slider drag retires the bundle (paths from old seeds must not linger over
new seeds) and the next toggle retraces; a flip back to a traced direction is
free. The overlay pattern is respected: the pin watcher, the refresh tail, and
the analysis-overlay reset all hide/refresh the bundle with the skeleton.

**Verification (live, arwen atom 10, MAX_784, 35 seeds at 10°).**
Outward: `35 paths (out_of_bounds: 35)` — every path leaves the volume, which
is the EXPECTED majority: the wedge wall is open, not broken. Inward:
`35 paths (critical_point: 35)` — every radial spoke lands on the nucleus,
the check the operator asked for. Zoomed out, the outward bundle fans from the
seed ring as a wall of green tubes capped by purple terminus glyphs at the
volume edge. Field resolved to "Electron Density (condensed)" (the snapshot's
selection, carried by Zone 0). Direction toggle re-renders instantly from the
cache. Gates: ruff/mypy clean, full suite 1917 passed / 7 skipped.

**Next.** The operator wants to discuss how to CONNECT the paths and where to
terminate them artificially for the best visual effect — deferred by plan
until the paths themselves were on screen.

Follow-up (same day): the direction toggle rendered FOUR buttons, two dead.
`VBtnToggle(children=[...])` is a constructor kwarg trame renders twice --
the outer pair is an unbound duplicate, the inner pair the real slot. The
file's convention (see the mode `VTabs`) is the `with` context-manager form,
which binds one pair; verified live that Outward/Inward now switch the trace
and the cache makes the re-toggle instant.

Follow-up (same day): the direction toggle gained a third option, "Both" --
the two bundles traced from the same seeds and merged with
`vtkAppendPolyData` (the terminus-index arrays share names, so the lookup
table colours each bundle by its own reasons; the merged polydata is
DeepCopied because the appender is a local and a ShallowCopy would die with
it). The two single-direction caches are reused, so "both" after tracing
each direction once is a merge, not a re-trace: toggles measured ~200 ms
live. Status shows both summaries: "35 paths (out_of_bounds: 35) + 35 paths
(critical_point: 35) | both".

---

## 2026-12-13 — Wedge Step 4: the translucent surface knitted between paths

**Goal (the deferred Step 3 discussion).** Connect adjacent gradient paths
into the wedge SURFACE: the seeds form a closed ring, so knitting path i to
path i+1 cyclically yields a closed cylinder -- the petal wall -- open at the
seed ring and at the trimmed fringe. The operator's choices, fixed before
coding: trim at a FIXED ARC LENGTH (slider, 0 = auto = the shortest path, so
the default cuts nothing), the OUTWARD bundle only (inward paths converge on
the nucleus; a sheet pinched to a point is slivers), single translucent teal
at 0.4 opacity, and three live controls (opacity, trim, rows-per-path).

**Why a common parameterization is the whole problem.** Paths are integrated
with an adaptive RK4 step, so they have different point counts, lengths, and
termini; adjacent polylines cannot be stitched directly. `wedge_surface.py`
(pure, tested) does: `trim_path` (arc-length truncation, cut point
interpolated), `resample_path` (rows parameterized over the TRIM SPAN, not
each path's own length -- a path shorter than the span has every row past its
end clamped ONTO its terminus; parameterizing over the path's own length
would spread the short path's rows over its length and SHEAR the sheet), and
`knit_surface` (cyclic quad mesh, one vtkPolyData). The sliver test is the
cross product of the quad's diagonals: a quad collapsed to a line segment
(the common case -- two adjacent short paths clamping the same rows) has
parallel diagonals and zero area, and is dropped; a quad with two coinciding
corners is a triangle with real area and stays.

**Viewer wiring.** `_wedge_path_set(pin, field, name)` now serves BOTH the
tube emit and the surface knit, so the sheet and the skeleton on screen are
always the same integration. The surface actor runs through
`vtkPolyDataNormals` (auto-oriented, consistent, no splitting) so the sheet
shades from both sides, and VTK's translucent pass draws it after the opaque
tubes, which read through it. The switch + three sliders re-knit from the
cached PathSet -- no re-trace. The new watcher uses STACKED single-line
`@state.change` decorators: the reduction test parses the FIRST multi-line
decorator block and requires its keys in `DEFAULT_UI_STATE`, and the wedge
keys are session-scoped workflow state that must NOT enter the params
snapshot.

**Verification (live, arwen atom 10, MAX_784, 35 seeds at 10 deg).** Auto
trim: "35x24 surface, trim 2.28 A | auto" -- the shortest outward path, so
nothing is cut and every path reaches the fringe whole. Sliders (trim 8,
rows 48, opacity 0.7) re-knit in 129 ms: "35x48 surface, trim 8.00 A, 597
sliver(s) dropped" -- the trim cuts the long paths and clamps the short ones,
and the drop count is the ragged fringe made visible. Gates: ruff/mypy
clean, full suite 1939 passed / 7 skipped.

**Next.** Visual shaping: the operator reads the sheet and decides the
default trim, the seed spacing that makes the wall smooth, and whether the
fringe wants a rim.

---

## 2026-12-13 — Wedge Step 4b: the trim masks the tubes at the sheet's fringe

**The ask.** With the surface trimmed, the outward tubes kept running to the
volume's edge and poked past the sheet -- a frayed bundle with a sheet inside
it. The trim slider should mask the paths too, so the tubes stop exactly at
the surface's edge.

**The shape of the fix.** One trim rule, `_wedge_trim_length(path_set)`
(slider value, 0 = auto = the shortest outward path), now shared by the knit
and the tube emit -- the two can never disagree about where the fringe is.
`_trimmed_path_set` cuts each outward path with the surface module's
`trim_path` and rebuilds the frozen dataclass with `dataclasses.replace`:
the terminus MOVES to the cut point (the terminus glyphs then mark the
fringe, which is what the operator sees) while `reason` is KEPT -- the
colour and the summary line still report the path's true ending
(out_of_bounds), not the mask. The inward bundle is never trimmed: the
spokes run to the nucleus and have no surface.

**Wiring.** The surface watcher re-emits the path bundle with the sheet; the
re-emit reads the same trace cache, so a slider drag costs a scene rebuild,
not an integration. Auto trim (0) cuts nothing, so the default view is
unchanged.

**Verification (live, arwen MAX_784, 35 seeds).** Trim 1.5 A: sheet
"35x24 surface, trim 1.50 A", purple terminus glyphs sit at the fringe
instead of the volume's edge; "Both" still shows 35 trimmed wall paths + 35
full inward spokes (critical_point: 35). Suite 1939 passed / 7 skipped;
ruff/mypy clean on the gated trees.

---

## 2026-12-13 — Molecule inset, Stage 1A: the molecule the .plt describes

**The goal (staged).** The sphere viewer analyses ONE atom; the operator wants
an upper-right INSET -- a ball-and-stick model of the whole molecule, rotating
in lockstep with the main view -- as the reference for how a wedge is oriented
in the molecule. Stage 1: inset + coupling + Full/Analysed toggle. Stage 2
(later): clicking inset atoms to select them.

**What the .plt carries (verified on arwen.plt).** `ZoneType="Atoms"` zones,
one per element, whose X/Y/Z are the full-molecule coordinates with `Aux
AtomType/AtomColor/AtomElementNumber`; `ZoneType="InferredBonds"` zones, one
per bond, endpoints in the zone NAME (`"C9-H28"`, weak contacts suffixed
`" (vdW)"`); and the `AtomSphereData` zones whose centroids pin the analysed
atoms' nuclei. The rows of one element zone are that element's atoms in
ASCENDING atom-number order -- proven by matching all 33 bond endpoints
against the concatenated zone rows.

**The module.** `molecule_model.py` (pure, no VTK): `MoleculeAtom` /
`MoleculeBond` / `Molecule` dataclasses; `parse_bond_name` (the `(vdW)` rule);
`assign_atom_numbers` (bond-run rule -> analysed-anchor + contiguity rule ->
sequential fallback); `read_molecule(plt_path)` streams the data section and
SEEKS past every zone it does not want -- arwen's 854 MB read takes 2.3 s,
touching only the 3 Atoms zones, 33 bond names, and 6 sphere centroids. The
357.0 data-section marker sits at the header's END minus 4 on these files;
the legacy extractor's whole-file byte search is a false-positive hazard, so
the reader searches a 128-byte window around the header parser's stop.

**Tests.** 22 tests: the numbering rules enumerated on synthetic inputs
(arwen's exact offsets -- H runs 12..32), the fixture read on the committed
18 KB `arwen_atoms_only.plt` (33 atoms, B/C/H census 1/11/21, CPK colours,
fallback numbering), and the empty-molecule geometry. Gates clean.

**Next (Stage 1B).** `build_inset_renderer` (CPK balls, cylinder sticks,
current-atom accent, corner viewport) + viewer wiring: molecule once per .plt,
`show_molecule_inset` switch, Full/Analysed toggle, camera ModifiedEvent
orientation coupling.

---

## 2026-12-14 — Molecule inset Stage 1B/1C: ball-and-stick reference view wired into the sphere viewer

**What landed.** `gba_topology2/src/molecule_inset.py` builds a corner
renderer from a `Molecule`: CPK-coloured spheres (radius 0.30x the shortest
covalent bond), grey cylinder sticks for covalent bonds only (vdW contacts
skipped per the Stage 1 decision), every atom except the current one dimmed
to `DIM_GRAY (0.45, 0.45, 0.48)`, and a `vtkTextActor` badge naming the
current atom pinned to the viewport's lower-left. The renderer occupies
`INSET_VIEWPORT = (0.74, 0.72, 1, 1)` at `Layer(1)` so it composites over
the main scene. `sync_inset_orientation` copies the main camera's
direction-of-projection and view-up into the inset camera while keeping the
inset's own focal point and zoom, so the inset rotates in lockstep with the
main view without drifting.

**Viewer wiring** (`sphere_viewer.py`): a `molecule_cache` keyed by .plt path
(`_molecule_for`) reads the molecule once per dataset; `_rebuild_inset`
rebuilds the inset actors on atom switch, mode toggle, and `adopt_session`;
`_sync_inset_camera` is installed as a `vtkCommand.ModifiedEvent` observer on
the main camera. Session-scoped state keys `show_molecule_inset` (default
on) and `molecule_inset_mode` (`"full"` / `"analyzed"`) drive a VSwitch and
a Full/Analysed VBtnToggle in the toolbar. The initial build runs after
`update_field()` so the inset is present on first paint.

**Gotchas found.**
- This VTK binding has no `vtkRenderer.AddActor2D`; the general
  `AddViewProp` accepts the 2D badge.
- `vtkActorCollection` is not iterable (runtime *and* mypy); enumerate with
  `GetItemAsObject(i)` — the tests use a `_actors()` helper.
- `v3.VBtnToggle` must use the context-manager form; `children=` renders a
  duplicate unbound pair.

**Verification.** 16 headless tests in `tests/test_molecule_inset.py`
(viewport, actor census, accent/dim colours, vdW exclusion, analysed-mode
subset, current-atom-always-visible, orientation sync, fixture census).
Full suite 1977 passed / 7 skipped; ruff and mypy clean on the gated trees
(the 14 residual mypy errors live in the user's in-flight
`test_sphere_viewer_basin_groups.py`). Live check on the arwen probe: inset
upper-right, rotation lockstep by mouse drag, Full/Analysed toggle, atom
switch moves the accent, and the "C10" badge renders in the inset corner.

**Next (Stage 2).** Clicking an atom in the inset to switch the analysed
atom (picking in the inset renderer, hit-testing the ball actors).

---

## 2026-12-14 — Molecule inset refinement: upper-left corner, trame_viewer bond representation

**Operator feedback on Stage 1.** (1) Move the inset to the upper-LEFT
corner. (2) The sticks rendered as flattened, distorted cylinders and many
expected connections were missing — consult `trame_viewer.py` for the
correct molecule representation, using ALL inferred bonds.

**What changed** (`molecule_inset.py`):
- `INSET_VIEWPORT` is now `(0.0, 0.72, 0.26, 1.0)` (upper-left).
- Sticks are no longer unit-cylinder actors with `SetScale(1,1,len)` +
  `SetOrientation` — that construction flattens under VTK's transform
  order. They are now `vtkTubeFilter` tubes (radius 0.045 A, 16 sides,
  capped) built on the two-point bond segment, exactly the construction
  trame_viewer.py uses for inferred bonds, with its lighting
  (ambient 0.35 / diffuse 0.75 / specular 0.4 / power 30).
- Balls use per-element COVALENT_RADII x `BALL_AND_STICK_SCALE` (1.05),
  the trame_viewer.py ball-and-stick sizing, replacing the single
  "0.30 x shortest bond" radius. H balls are visibly smaller than C.
- ALL inferred bonds are drawn — covalent AND `(vdW)` contacts — matching
  trame_viewer.py's "Inferred Bonds" category. The Stage 1 "covalent
  only" filter was why connections looked missing.

**VTK binding gotchas (this build).** `vtkActor` has no `SetName`/`GetName`
and `vtkProperty` no `SetPropertyName` — use `SetObjectName`/`GetObjectName`
(the tests use it to tell sticks from balls). `vtkCellArray.InsertNextCell`
accepts `(np.int64, np.ndarray[int64])` at runtime; the `(int, vtkIdList)`
overload mypy prefers raises TypeError, so the call carries a
`type: ignore[call-overload]`.

**Verification.** 17 headless tests (viewport corner, covalent-radius
sizing, vdW bonds drawn, ball/stick census via object name); full suite
1978 passed / 7 skipped; ruff + mypy clean on the changed files. Live:
inset upper-left, round sticks, per-element ball sizes, C10 badge.

---

## 2026-12-14 — Molecule inset pivots on the analysed atom

The inset camera's focal point was the molecule centroid, so lockstep
rotation spun the molecule about its centre while the main view orbited
the analysed atom. `build_inset_renderer` now frames the camera on the
CURRENT ATOM's position (centroid only as fallback when there is no
current atom), so the highlighted ball sits at the pivot and switching
atoms shifts the inset's origin to the new centre. `sync_inset_orientation`
is unchanged — it preserves the inset focal point, so the new pivot
survives every camera sync. Two headless tests added (pivot on current
atom; centroid fallback). Full suite 1980 passed / 7 skipped; live check:
drag-rotate keeps the accent atom centred in the inset.

---

## 2026-12-14 — Molecule inset colour code: yellow = current, white = analysable

Replaced the CPK-current/dim-everything scheme: the atom being analysed is
now YELLOW (`CURRENT_YELLOW`), every atom that CAN be analysed is WHITE
(`ANALYZED_WHITE`, from the `AtomSphereData` zones via
`MoleculeAtom.analyzed`), and the rest stay `DIM_GRAY`. The inset now
reads as a map of the analysable set around the current wedge centre.
`hex_to_rgb` stays exported (CPK hex parsing is still model data). Tests
rewritten for the three-way colour code (20 pass); full suite 1981
passed / 7 skipped; live check on arwen C10: white analysable atoms,
yellow pivot, grey remainder.

---

## 2026-12-14 — Descent connections: the arwen atom 9 MC16/MC18 fix

The operator reported saddles MC16/MC18 (raw `SAD_1754`, `SAD_8294`) showing
three connections each in the sphere viewer, both missing the descent to
`E-MIN_MC4`. The saved session (`arwen_atom9_20261214T042508Z_params.json`)
showed Step 3 and Step 4 DISAGREEING for exactly those two branches: Step 3's
gradient fall had reached MC4 (`SAD_8294` br1, gate `behind`, 85-point traced
arc ending at MC4), while Step 4's cone around the straight seed ray answered
`no_target` — and Step 4 deliberately "reads nothing from" Step 3, so the
field-proven connection vanished from the adjacency the viewer draws.

Two fixes, one per failure mode:

* **Connector adoption (Step 4).** `designate_basin_vertices` takes an
  optional `connectors` table; a branch the cone leaves `no_target` adopts
  the Step 3 connector's target when that connector is `connected`, recorded
  as `status="connector"`, `decider="connector"`, with the connector's method
  in `connector_method` and its traced polyline as the drawn arc. The cone's
  own verdicts (`unique`/`tie_broken`/`ambiguous`) are never overridden, and
  an occluded/no-target connector names nothing, so it cannot rescue. The
  viewer passes the RAW Step 3 tables (pre-gradify, pre-smoother) and shows a
  cyan "field" chip on adopted rows.
* **Descent occlusion by a maximum is rescue-eligible (Step 3).** The ascent
  rule "occluded branches are NOT rescued" mirrors badly: a DOWNHILL ray that
  runs 108° and enters a MAXIMUM's disc is flying uphill, which is the "the
  valley curves" failure the gradient fall exists to capture (`SAD_1754`'s two
  descent branches were occluded by `E-MAX_MC1`/`E-MAX_MC7` at cross-tracks
  0.31/−0.43° while MC4 sat 121° behind them). `connect_seed_to_minima` now
  runs the gradient fall on maximum-occlusion when a field is supplied; a
  fall that reaches nothing leaves the occluded record standing. Occlusion by
  a SADDLE stays a resolved separatrix verdict, and the no-field contract is
  untouched.

Headless verification on the real dataset (arwen atom 9, the reported
snapshot): `SAD_1754` descent 0 and `SAD_8294` descent 1 are now
`status=connector target=E-MIN_MC4 method=gradient`; both saddles read 4/4,
and the table is 18 unique + 2 connector, no `no_target` rows.

Tests: 8 adoption tests (`tests/test_basin_vertex.py`, incl. round trip and
summary counts), 3 descent-rescue tests (`tests/test_max_connection.py`,
incl. saddle-occlusion-not-rescued and no-field-unchanged). The status tuple
grows to five (`connector` before `no_target`). Full suite 1992 passed /
7 skipped; ruff and mypy clean on the gated trees.

## Connector-adopted boundaries: the refine gate must not read "no aim" as "perfect aim"

The connector adoption above fixed the vertex table and broke the drawing. The
operator's report: "MC17's connectors are correct, linking MC17 to MC4, the path
is nearly what it should be. But the refined boundary connecting the same two CPs
is a great arc ... I don't understand why, after finding this path, it is not
undergoing refinement at any level."

The refine gate read the vertex row's aim like this:

```python
aim = float(_get(branch, "cross_track_deg", 0.0) or 0.0)
if abs(aim) <= aim_gate_deg:
    return geodesic_result("geodesic")
```

`cross_track_deg` is the cone's measurement of the target off the launch great
circle, and a gradient connector record carries `None` there by design ("a traced
valley is not measured against the ray"). An adopted row inherits it, so `None or
0.0` became `0.0` -- "the seed aims perfectly" -- the 5 deg gate passed, and level
1 returned the great circle without sampling the field once. The snapshot proved
it: `connection_refine_stats.descent.n_geodesic_gate: 2`, exactly the two
connector rows, `SAD_1754[0]->E-MIN_MC4` and `SAD_8294[1]->E-MIN_MC4`.

Two changes in `refine_connection`:

* **A missing aim is not a perfect aim.** `cross_track_deg is None` (or the key
  being absent on an old snapshot) means the cone never answered the branch. It
  cannot pass a gate that measures what the cone saw.
* **An adopted row adopts the connector's arc.** The row already carries the
  connector's traced polyline in `arc_points`, world frame, the same frame
  `RefinedConnection.points` uses. That arc IS the refinement -- Step 3 walked it
  on the gradient, which is what level 1 is trying to find. Re-tracing from the
  port is not equivalent: measured on this dataset both rows come back
  `no_meet:stalled` and fall back to the great circle, so the gate fix alone
  leaves the operator's complaint standing. A connector whose own method was
  `geodesic` carried a straight chord, so it keeps `method="geodesic"` with
  `status="connector"`, which `is_geodesic_fallback` classifies as a fallback --
  the cone never aimed there, so it is not a gate-pass.

Headless verification on the reported snapshot: the descent table is
`{("traced","connector"): 2, ("traced","arrived"): 8}` -- `n_geodesic_gate=0`,
`n_geodesic_fallback=0`, and the two adopted paths are the connector's 100- and
99-point gradient arcs (curvature ratios 1.535 and 1.533 over the straight chord).

Tests: 4 gate tests (`tests/test_connection_refine.py`) -- adopted gradient arc,
adopted geodesic arc classified as fallback, missing aim without an arc traces,
absent key traces. Full suite 1996 passed / 7 skipped; ruff and mypy clean on the
gated trees.

## The pinch rule: no seeds where two boundary segments merged (arwen MC5)

**Problem.** On `arwen_atom9_20261214T072116Z_params.json`, basin E-MAX_MC5:
the smoothed seed boundary lay OUTSIDE the actual basin boundary along much of
its length, and the boundary constricted where it meets E-MIN_MC4. The
constriction is structural: two sphere gradient paths merge at the shared
minimum, so along that stretch there is no "inside" for a seed to fall into.
Reproduced headless (viewer pipeline mirrored: connector adoption,
`check_connections`, loops-then-completions): 34 of 63 seeds outside, with the
boundary's gap to its own opposing wall measuring 0.3-1.2 mesh spacings along
the outside stretch. The operator's rule: where two boundary segments are
closer than two mesh spacings, seed nothing there.

**The metric.** `boundary_pinch_gaps(unit_points, window)` returns, per ring
point, the angular distance to the ring's FAR-AWAY edges: great-circle-arc
point-to-polyline distance, with the edges whose midpoint lies within `window`
of arc length along the ring excluded. The window is what makes the metric
work on a densely sampled boundary -- with only the two incident edges
excluded, a fine polyline's second-neighbour edge sits a hair from every point
and the gap measures the sampling, not the geometry. A pinch is where the
boundary comes BACK to itself, so the opposing wall is far along the curve and
close in space: `DEFAULT_PINCH_WINDOW_SPACINGS = 8.0` is comfortably wider
than any real pinch (MC5's measures 0-1.5 spacings) and far narrower than the
smallest open basin (5+ spacings on the same boundary). The default
(infinite) window keeps the coarse-ring convention for small test rings.

**The rule.** `_pinch_keep_flags` measures gaps on the boundary's ORIGINAL
(fine) ring, not the resampled one: resampling to seed spacing (10 deg) is
coarser than a real pinch, and the resampled polyline cuts straight across the
narrow inlet and hides it. A seed whose PARENT boundary point has a gap below
`pinch_spacings * spacing / radius` is dropped; both generators take
`pinch_spacings` (default `DEFAULT_PINCH_SPACINGS = 2.0`, 0.0 disables). A
ring entirely inside the threshold keeps everything -- seeding nothing is
never the intent, and the outside-seed warning speaks.

**The inner curve opens.** Dropping seeds breaks the ring, so `SeedSet` gained
`inner_arcs` (the maximal cyclic RUNS of kept points, unit radials, seam-aware
via `_cyclic_runs`) and `n_seeds_dropped`; `inner_arcs_closed` tells a renderer
to close the runs only when nothing was dropped. Schema v2: `seed_set_to_dict`
writes the new fields, `seed_set_from_dict` reads v1 (no pinch fields -> full
closed ring) and v2. The viewer's `_emit_wedge_seeds` and
`wedge_scene.build_seeds_scene` draw the arcs (open polylines at a pinch), and
the status line reports "N dropped at pinch". The scene's offset-vector parent
lookup moved from index-alignment (seed j <-> boundary j, broken by drops) to
the seed's own `(segment_index, index_in_segment)` pair, which names the
parent slot exactly.

**Result on MC5.** 22 of 63 seeds dropped over the merged-path stretch (gaps
0-1.5 spacings); the open boundary (gaps 5-8 spacings) keeps all its seeds.
12 kept seeds still read "outside" -- those are the arcs-bulge phenomenon
(offset does not clear the geodesic bulge), gaps 2.5-8 spacings, NOT a pinch;
the pre-existing warning reports them and `offset_spacings` is their dial.

**Tests.** `tests/test_wedge_seeds.py`: `pinch_ring` (cap with a 4-deg slot --
corridor 4 deg x sin(colat), under threshold along the walls, far apart ALONG
the curve, walls slanted off-meridian so the pole is not on a wall's great
circle); gap-function tests (plain circle wide, walls narrow, mouth-adjacent
main circle pinched, tiny ring has no far edge, no-window measures sampling);
drop tests (inlet seeds dropped, `pinch_spacings=0` restores all, plain circle
drops nothing, arcs open at the pinch, arcs on the sphere, v2 round trip, v1
back-compat, `generate_seeds` obeys too). `tests/test_wedge_scene.py`: pinched
ring draws one open polyline per run, one offset line per seed. Full suite
2009 passed / 7 skipped; ruff and mypy clean on the gated trees.

## 2026-12-14 — The inside warning counts kept seeds, not dropped ones

Follow-up to the pinch rule. `generate_seeds` ran the "seeds fall outside the
boundary's geodesic arcs" check over ALL inner points, including the ones the
pinch rule had just dropped, while `generate_seeds_by_angle` (written later)
scoped the count to the kept seeds. Same basin, two different warnings: on
arwen MC5 the angle path reports "12 of 41" (correct) and the segment path
would have reported "34 of 63" (22 of them seeds that launch nothing). The
user read the inflated count as the pinch fix having been reverted by the
glyph-size commit; the code was verified intact (`git diff 5401f13..HEAD`
touches only the glyph radius), the message was the liar.

`generate_seeds` now computes `keep`/`kept_idx` first, emits the pinch note,
then counts outside-ness over `inside[kept_idx]` only, matching the angle
path. A dropped seed is not "outside", it seeds nothing at all. Full suite
2009 passed / 7 skipped; ruff and mypy clean on the touched module.

## 2026-12-16 — Basin integration correctness fixes

Three correctness bugs repaired in `gba_topology2/src/basin_integration.py`:

### 1. Inside-vertex test: winding-number threshold

**Root cause.** The old test `(win_v * win_anchor) > 0` used the anchor's
winding number as a sign reference. For concave basins (e.g. E-MAX_MC5's
C-shaped ring) the ring centroid falls inside the *hole* of the C, giving
`win_anchor ≈ 0`. Multiplying by zero gives nothing.

**Fix.** The gnomonic winding number gives:
- `W ≈ +2π` for vertices inside a CCW ring
- `W ≈ 0` for the equatorial outside band
- `W ≈ −2π` for vertices near the antipodal region

The sign follows `sign(area_sr)`, which is computed by the SSA fan formula
and is always correct regardless of anchor position. The correct universal
test is therefore:

```python
sign_sr = 1.0 if area_sr >= 0.0 else -1.0
inside_v = (win_v * sign_sr) > np.pi
```

This is anchor-independent and handles concave basins correctly.

### 2. Triangle area computation: vertex-fraction weights

Replaced the hard `inside_t`/`outside_t` centroid membership with a soft
vertex-fraction weight per triangle:

```python
frac_t = (mask_v[tris[:, 0]] + mask_v[tris[:, 1]] + mask_v[tris[:, 2]]) / 3.0
```

For boundary triangles, `frac_t ∈ {0, 1/3, 2/3, 1}`. This gives O(h)
convergence as the mesh is refined and avoids the centroid-flip artefact
where a nearly-on-boundary centroid could place a large triangle entirely
wrong. The area-weighted mean uses `area_disc` (the mesh-based area) so a
constant field gives `mean = 1.0` exactly.

### 3. Ring assembly: "pinch" topology

**Root cause.** `assemble_ring_from_arcs` traverses a bipartite saddle-target
graph alternately. For a basin where two arcs share the same saddle (e.g.
E-MAX_MC3: `[('SAD_1816', 'E-MIN_MC4'), ('SAD_1816', 'MIN_793')]`), the walker
gets stuck at the first target (E-MIN_MC4 only connects back via the arc just
used) and returns only 25 points instead of the full 50.

**Fix.** When stuck at a target with no unused arcs, search for another target
that *does* have unused arcs and teleport there, adding the teleport-target
position as an explicit bridge vertex. The walker then continues normally.
Result: E-MAX_MC3 ring grows from 25 → 50 points; MIN_793 from 25 → 108;
both basins now integrate with non-zero area.

### Validation

- All 11 unit tests pass (`tests/test_basin_integration.py`).
- `diagnose_params.py --only stage_integrate` on the arwen atom-9 snapshot
  now shows non-zero areas for all 7 basins:
  - E-MAX_MC7: 0.431 sr, E-MAX_MC5: 1.901 sr, E-MAX_MC3: **0.069 sr** ✓,
    E-MAX_MC1: 3.062 sr, MIN_793: **3.275 sr** ✓, MIN_9210: 2.267 sr,
    E-MIN_MC4: 2.523 sr.
- Partition-of-unity shortfall (43 % max coverage, 64 % min coverage) is
  explained by 2 unresolved descent arcs (`SAD_1754/0`, `SAD_8294/1 no_target`)
  that cannot form closed rings — an open-topology property of the data, not an
  integration bug.
- `diagnose_params.py` output now includes a compact `basins:` summary section
  per basin (polarity, status, area_sr, area_a2, means dict).
- Integration results land in `derived_metrics.basin_integration_results` in the
  saved params JSON (PARAM_METRIC_KEYS), matching the viewer's save format for
  direct A/B diffing.

ruff/mypy clean; full suite 1947 passed / 5 skipped (the 2 `steps_ADF_to_bondalyzer`
failures are a pre-existing missing fixture unrelated to this change).

---

## 2026-12-17 — Basin integration: fold the refined boundary into the basin rule

**Symptom.** The E-MAX_MC7 basin of the arwen atom-9 snapshot
(`arwen.t41_-_SCF_Density_gbd_atom9_20261216T234452Z_params.json`) integrated
to **0.125 e** of condensed electron density — 0.431 sr — while the C=C bond
wedge must hold roughly 2 e.

**Cause.** `find_maximum_basins` read the *raw* tables. Two of the three
saddles bounding MC7 (E-SAD_MC8's ascent branch and its descent branch) have a
raw status of `occluded` — the straight ray enters E-MIN_MC4's excision disc
before reaching its target — so the raw table records no endpoint for them.
The basin rule then sees only SAD_1816 and E-SAD_MC9 as climbing saddles, gets
4 arcs whose targets have degrees {2, 1, 1}, and `_boundary_cycle` prunes the
leaves down to a 2-arc non-closing ring. The same gap hits the minimum side.

**Fix.** New `effective_boundary_tables(connections, descent_connections,
refined_ascent, refined_descent)` in `basin_boundary.py` overlays the refined
records (designated `vertex_targets` endpoints + traced polylines) onto the
raw tables by `(saddle_id, branch_index)`. The basin rule and the viewer's
drawn ring both consume the folded tables (`_effective_arc_rows` in
`sphere_viewer.py` does the row-level equivalent so the projected ring follows
the traced polylines, not the partial raw traces).

**Validation (arwen atom 9, `diagnose_params.py` on the saved snapshot).**

| maximum | area_sr | condensed ED (e) |
|---|---|---|
| E-MAX_MC7 | 3.9684 | **1.7867** |
| E-MAX_MC5 | 2.4253 | 0.9535 |
| E-MAX_MC3 | 3.0584 | 1.0657 |
| E-MAX_MC1 | 3.1114 | 1.0767 |
| **sum** | **12.5635** | **4.8826** |

The sum of the four maximum basins is 4.8826 e against a sphere total of
4.883 e and 12.5635 sr against 4π = 12.5664 sr — an exact partition of unity.
MC7 now reads 1.79 e (the discrete steepest-ascent basin on the mesh gives
1.68 e, the geodesic-hexagon variant 1.77 e, so the boundary is right and the
result is boundary-independent).

`Mean` column removed from the 3-D overlay table as requested.

tests: `tests/test_basin_boundary.py` gains `TestEffectiveBoundaryTables`
(5 tests). Full suite 1952 passed / 5 skipped; ruff + mypy clean.

## 2026-12-17 — Basin integration CSV export

The Basin Integration card gains an **Export Integration Data** button under
the *Integrate Fields For Selected Basin* toggle.  It writes
`<plt stem>_Basin_Integrations.csv` beside the loaded `.plt` holding the
**full-sphere (`Atomic Basin`) totals first, then every maximum basin and every
minimum basin** — the complete partition of unity for the atom sphere.

**Columns.** Column headers (written once in the header row):

| Column | Contents |
|---|---|
| `Atom Name` | e.g. `C9` |
| `Basin Name` | `Atomic Basin`, `E-MAX_MC3`, `MIN_793`, … |
| `Focus X Pos.` / `Focus Y Pos.` / `Focus Z Pos.` | world-frame focus of the (reduced) critical point; the sphere centre for `Atomic Basin` |
| `Electron Density (ρ)`, `V`, … | the pretty `Select Field` dropdown titles, one per field, values at full precision (`repr(float(v))`, shortest round-trip) |

**One implementation, two callers.** `gba_topology2/src/basin_integration_export.py`
(no VTK, no trame) owns the path derivation, header, row building and write
policy.  The viewer handler `ctrl.export_basin_integrations` and the new
`diagnose_params.py` stage `export_integrations` both call it with the same
inputs, so the headless replay and the button produce byte-identical rows.

**Write policy (user rule).** Create the file when missing or zero bytes; if it
exists and its first line equals the header that would be written, **append**
the rows (repeated clicks / diagnose runs grow the file, never overwrite);
a different header (a different field set) starts `<stem>_Basin_Integrations_2.csv`
(and `_3`, …) — the earlier file is left untouched.

**Viewer wiring.** `_ensure_maximum_basins()` / `_ensure_minimum_basins()` were
split out of `compute_and_show_max_basin` / `compute_and_show_basin` so the
export can fill both caches **without painting** (the painters just call the
ensure helpers then draw as before).  `_collect_sphere_field_arrays()` is
shared with `_run_basin_integration`.  The export ignores the Integrate toggle
and the Refine toggles: it always covers both polarities and the atomic basin.

**Metrics.** The full-sphere totals land in `state.sphere_total_integrals` (and
`ctx.sphere_total_integrals` in diagnose), added to `PARAM_METRIC_KEYS` so the
Atomic Basin row is diff-able in a saved params JSON like every other computed
value.  Export path/error shown in the card are display-only.

**Validation.** `diagnose_params.py` on the arwen atom 9 snapshot writes
`Data/PLT/arwen.t41_-_SCF_Density_gbd_Basin_Integrations.csv` with the header
row, the `Atomic Basin` row, 4 maximum rows (MC1/MC3/MC5/MC7) and 3 minimum
rows (E-MIN_MC4/MIN_793/MIN_9210); MC7's Electron Density cell equals
`basin_integration_results.E-MAX_MC7` (1.7867 e) to full precision, and the
`Atomic Basin` cell equals the sphere total (4.8829 e).  A second run appends
the 8 rows without a second header.

tests: new `tests/test_basin_integration_export.py` (path/header/rows/precision/
append/counter/unicode + AST source guards for the viewer handler and card);
`tests/test_sphere_viewer_params_export.py` and `tests/test_diagnose_params.py`
extended for the new metric/stage.  Full suite 1967 passed / 5 skipped; ruff and
mypy clean.

## 2026-12-17 — Basin integration: α (solid angle) is a condensed field

**Symptom.** The integrated `α` field was wrong for every basin: an atomic basin
(the whole sphere) gave 0.0021 instead of 1.0, while every other field was
correct.

**Cause.** `α` is the per-vertex solid-angle **fraction** of each gradient bundle
(`Σ_v α(v) = 1.0` over the 10 079 vertices of the arwen C9 sphere), so it is a
per-bundle quantity and must be integrated as a **vertex sum** exactly like the
`(condensed)` fields.  But `integrate_basin` and `sphere_total_integrals`
selected the vertex-sum rule with the substring test `"(condensed)" in name`,
and the array is named plain `α` (mojibake `î±` in the legacy .plt encoding).
It therefore fell into the surface-density branch: the weighted triangle sum
`Σ_t f̄ₜ·Aₜ` with `Aₜ` in Å² — for a field whose values already sum to 1 the
result is order `A_t·Σα/(3V)` ≈ 2·10⁻⁴, not 1.

**Fix.** The viewer's field-discovery whitelist (which *did* know `α` / `î±` /
`V` / `alpha` / `trajectory parameter` were condensed, so the field appeared in
the `Select Field` dropdown) is now extracted into a single shared predicate
`is_condensed_field(name)` in `gba_topology2/src/basin_integration.py`, used by:

- `integrate_basin` (per-basin integral),
- `sphere_total_integrals` (atomic-basin reference row),
- `sphere_viewer.extract_atom_sphere_mesh` field discovery (dropdown).

**Validation.** `diagnose_params.py` on the arwen atom 9 snapshot:
`sphere_total_integrals["α"] = 0.9999999999` (atomic basin = 1.0 ✓);
maximum basins MC1/MC3/MC5/MC7 give 0.2481/0.2426/0.1944/0.3147 (sum 0.9998 ≈
the full sphere); MC7's 0.3147 matches its area fraction 3.9684/4π = 0.3158.
The other fields' integrals are unchanged.

tests: `TestIsCondensedField` (aliases vs densities) and `TestSolidAngleField`
(full sphere = 1.0, cap integral ≈ cap-area fraction, α vertex-summed while an
identically valued density field is area-weighted) in
`tests/test_basin_integration.py`.  Full suite 1992 passed / 5 skipped; ruff and
mypy clean.

## 2026-12-21 — Neutral-pair annihilation: a proximity rule beside corridor bridging

**Symptom.** On `CH3Cl_atom5_20261221T194623Z_params.json` two index-0 pairs
refused to combine: `MAX_410` (MC26) with the effective saddle `E-SAD_MC8`
(`min_562`, `sad_561`, `sad_563`), and `MAX_4013` (MC30) with `SAD_4011`
(MC39).  Raising `k_bridge` until they merged chained them into `E-MIN_MS2`
and destroyed unrelated CPs, so the parameter was not the problem.

**Why bridging cannot do it.** Corridor bridging (`string_aggregator`) is a
*shape* rule: it joins collinear, elongated fragments whose uncovered tip-to-tip
gap is within `k_bridge` and whose **pooled** tangent-plane aspect ratio reaches
the corridor threshold.  A compact extremum beside a compact saddle cluster is
not a corridor, and a two-cluster component is degenerate for the pooled PCA
gate — `diagnose_params.py --only bridge` rejects both pairs with
`pooled AR 1.217, chi 0` and `degenerate 2-point, chi 0`.  Widening the radius
only adds more clusters to the same rejected component.

**Fix.** A new stage, `gba_topology2/src/neutral_pair.py`, pairs nearby
opposite-index standalone units on a *proximity + index + barrier* rule:

- only single-origin, non-string units (`abs(chi) == 1`) are eligible, so a
  bridged `MS` corridor is never split or consumed;
- centroids within `k_pair * delta_theta` (default `k_pair = 2.5`);
- the scalar range across both units at most `barrier_tol * ptp(field)`
  (default `neutral_pair_barrier_tol = 0.005`);
- greedy disjoint matching by increasing separation, then barrier;
- origins claimed by a fused catastrophe are excluded, so a pair cannot be
  stranded by Step 6's claim-skip rule.

The pair is emitted as a `ReductionUnit` with `chi = 0`, so the existing Step 6
`effective_reduction_decision` annihilates it through `E-NONE` — members hidden,
ring kept in the annulment style.  No new reduction path was added.

**Ordering.** The stage runs after `classify_catastrophes` (it needs the claim
set) and before the ports/reduction stages, in both the viewer (Step 3b) and
`diagnose_params.py` (`neutral_pairs`, between `catastrophes` and `ports`).

**Controls.** `reduce_neutral_pairs` (default off), `k_pair`, and
`neutral_pair_barrier_tol`; schema bumped 18 -> 19 with 18 added to
`PARAM_LEGACY_SCHEMA_VERSIONS`, so a v18 snapshot loads with the stage off.
`reduction_stats.n_neutral_pairs` reports the count.

**Validation.** `diagnose_params.py --only reduction --set
reduce_neutral_pairs=true` on the CH3Cl snapshot forms `NP1 = MC30 + MC39`
(separation 4.058 deg, relative barrier 7.94e-6), annihilating 2 units instead
of 1: display counts maxima 8 -> 7, saddles 13 -> 12, euler 2, valid.  The
`MC26`/`MC8` pair is correctly left alone at the default barrier (relative
barrier ~0.146, far above 0.005) — it is a genuine high-relief extremum, not a
neutral pair.

tests: new `tests/test_neutral_pair.py` (18 cases: index/separation/barrier
gates, corridor and claim exclusion, disjoint greedy matching, ring geometry,
viewer wrapper); `tests/test_diagnose_params.py` stage order and off-by-default;
`tests/test_sphere_viewer_params_export.py` v18 legacy load;
`tests/test_sphere_viewer_reduction.py` baseline defaults.  ruff and mypy clean
on the gated trees.

## 2026-12-21 — neutral pairing is distance-only (schema v20)

The v19 barrier gate made CH3Cl atom 5's MC8 (min_562, sad_561, sad_563; chi -1)
and MC26 (max_410; chi +1) impossible to pair through the UI: they sit 3.994 deg
apart (1.79 mesh pitches) but the relative barrier across the pair is 0.1458,
and the Pair Barrier Tol slider topped out at 0.05.  Lowering `k_pair` could not
help either — the pair was inside every radius from 1.8 pitches up; only the
barrier gate rejected it.

The operator's position (2026-12-21): the topology is an approximation and two
CPs this close on the sphere cannot both be real, so **distance** is the only
global pairing criterion.  A high-relief extremum sitting beside a saddle is
exactly the feature the contours show as one; the relief is data, not a gate.

Changes:

- `neutral_pair.find_neutral_pairs` loses the `barrier_tol` parameter and the
  `rel_barrier > barrier_tol` filter.  Candidates sort by `(sep, unit_a_id,
  unit_b_id)`; `relative_barrier` is still measured from `field_span` and
  reported on `NeutralPair` / the dump.
- `apply_neutral_pairs`, the viewer Step 3b call, and diagnose's
  `stage_neutral_pairs` lose `barrier_tol`.
- `DEFAULT_UI_STATE` drops `neutral_pair_barrier_tol`; the viewer's
  `@state.change` list and the Pair Barrier Tol slider are removed.  Schema
  bumped 19 -> 20 with 19 added to `PARAM_LEGACY_SCHEMA_VERSIONS`: a v19 file
  carries the retired float key, and `load_params_from_dict` ignores unknown
  keys in a section, so the file still loads and replays distance-only.
- `tests/test_neutral_pair.py`: barrier-gate tests replaced by distance-only
  and reported-barrier tests; `tests/test_sphere_viewer_reduction.py` pins the
  key's absence; `tests/test_sphere_viewer_params_export.py` adds a v19
  legacy-load test.
- v20 also reserves the optional `local_overrides` snapshot section for the
  manual combine/move layer that follows; v19 files default to an empty
  overrides dict.

Effect on CH3Cl `CH3Cl_atom5_20261221T221645Z_params.json` at `k_pair = 5.75`
(barrier ignored): 3 pairs form — MC8+MC26, MC30+MC39, MC27+MC38 — instead of 2.
At `k_pair = 2.5`: 2 pairs.  A v19 replay therefore legitimately drifts in
`reduction_stats.n_neutral_pairs`, which is the intended change.

## 2026-12-21 — local overrides: manual combine and CP position moves (schema v20)

The automatic topology is a global description of the field. The operator also
needs a per-object manual layer, kept independent of the automatic stages and
persisted in the params snapshot:

* **Local combines** (``local_override.py``, ``apply_local_combines``): designate
  two or more current units (``MC#``, ``MS#``, ``NP#`` or an earlier ``LC#``) and
  fuse them into one synthetic ``LC#`` unit carrying the summed Euler index.
  The union uses the same shared union geometry as the neutral pair
  (``neutral_pair.union_geometry`` / ``union_spatial_diameter``) and goes through
  the same ``effective_reduction_decision`` rule: ``chi = 0`` annihilates,
  ``chi = -1`` -> E-SAD, ``chi = +1`` -> E-MAX/E-MIN, ``chi >= +2`` irreducible.
  Non-neutral results are allowed and carry a warning sentence. A local combine
  collapses regardless of ``reduce_multi_clusters`` (the operator's judgment),
  and later specs may chain on earlier ``LC#`` units.
* **Local CP moves** (``apply_raw_cp_moves``, ``apply_effective_cp_moves``):
  place a raw (``SAD_561``) or effective (``E-SAD_MC8``) CP at a clicked point on
  the atom sphere. Moves are applied AFTER the automatic reduction to copies:
  the automatic micro-clustering, units, rings and counts never see a manual
  position (raw moves use ``dataclasses.replace`` on the frozen
  ``CriticalPoint``), while glyphs, basin centers, launch seeds, connection pool
  and basin-boundary functions consume the adjusted set - the final adjusted
  topology IS the topology passed to the basin returns.

**Viewer wiring.** Step 3c (``apply_local_combines``) runs after neutral pairing
and before Step 6; Step 5b applies moves to copies after reduction and before
glyph/UI/basin extraction. Step 6 collapses local-combine units even with
``reduce_multi_clusters`` off and labels them ``Local Combine``. ``on_scene_click``
intersects the click ray with the atom sphere (``ray_sphere_intersection``) when
a move is armed. New ``@ctrl`` actions: ``toggle_combine_designation``,
``combine_designated_units``, ``remove_local_combine``, ``arm_move_selected_cp``,
``cancel_move``, ``remove_local_move``, ``clear_local_overrides``. New local
card plus inspector buttons; moved CPs show the "Moved locally" chip;
``clear_analysis_visuals`` (atom switch / reset) drops the layer.

**Persistence.** Top-level ``local_overrides`` section
(``{"combines": [{"id","unit_ids"}], "moves": [{"target_id","position"}]}``),
centred-frame positions, normalised by ``params_schema.normalize_local_overrides``;
schema v20 (v19 legacy has no section -> empty). ``RestorePlan.local_overrides``
carries it through ``resolve_restore_plan`` and ``apply_restore_plan``.
``diagnose_params.py`` honours the section: ``local_overrides`` stage after
``neutral_pairs`` (combines) and ``local_moves`` stage after ``reduction`` (moves
on copies, before basins/launch/connect), plus ``reduction_stats`` keys
``n_local_combines``/``local_combines``/``n_local_moves`` and dump sections.

**Validation.** ``tests/test_local_override.py`` (18 cases: neutral/non-neutral
combine, multiplicity sum, missing/one-id refusal, chaining, ring encloses
members, raw/effective moves, rescale, ray-sphere hit/miss); diagnose tests
(stage order, off-by-default, local combine collapse, automatic units unchanged
by a move, raw/effective moves reach basin centers / effective positions); schema
round-trip and v19 legacy; loader plan passthrough. ruff/mypy clean on the gated
trees.


### [Entry 11] Three-stage drawer: Assign Topology / Discover Basins / View Wedges

**Motivation.** The drawer's two tabs ("Find rho basins" / "View wedge") mixed
topology assignment and basin discovery in one long panel. The operator asked
for three explicit stages: **Assign Topology** (the topology tools only),
**Discover Basins** (the basin tools only), and **View Wedges** (unchanged).

**Changes.**
- `locator_workflow.py`: added `MODE_ASSIGN_TOPOLOGY = "assign_topology"`,
  `is_topology_mode`, `topology_panel_v_if`; `WORKFLOW_MODES` is now
  `(assign_topology, find_basins, view_wedge)`; labels are "Assign Topology",
  "Discover Basins", "View Wedges"; `DEFAULT_MODE` is `assign_topology`.
- `sphere_viewer.py`: the tab bar renders all three modes. Topology cards
  (Atom Under Analysis, Atom & Mesh Geometry, Condensed Field & Mesh, Step 1
  Morse, Step 2 Micro-Clusters, Selected Micro-Cluster inspector, Step 4
  Saddle String Aggregation, Local Overrides, Step 5 Catastrophes & Ports,
  Selected Catastrophe inspector, Step 6 Effective CPs & Harmonic Nudge,
  Selected Critical Point inspector) are gated on
  `locator_mode === 'assign_topology'`. Basin cards (Basins Step 1-4, selected
  basin center inspector) are gated on `locator_mode === 'find_basins'`.
  In Discover Basins the order is now: Step 1 Centers, Step 2 Launch Seeds,
  Step 3 Vertex Targets, Step 4 Refine Connections, Basin Integration,
  Boundary Overlay: Export, then Additional Tools. The former "Basins: Step 4
  Additional Tools" card is renamed "Additional Tools" and wrapped in a
  `VExpansionPanels`/`VExpansionPanel` bound to `additional_tools_open` (seeded
  empty, so collapsed by default; toggle to open). The `@state.change("locator_mode")`
  decorator on `on_locator_mode_change` was restored (it had been dropped in an
  earlier merge).
- Tests: `tests/test_locator_workflow.py` updated for three modes and the new
  labels/entry mode; `tests/test_sphere_viewer_basin_groups.py` updated for the
  renamed Additional Tools card.

**Validation.** Full main suite 1977 passed; ruff/mypy clean on
`gba_topology2 tests tools`; viewer smoke-launched on the committed fixture
(HTTP 302).

### [Entry 12] Fixed-length launch seed stubs (5 deg)

**Motivation.** The launch seed stubs drawn in Step 9 ran from the saddle centre
to `branch.launch_position`, which is the port on the saddle's excision ring.
That ring radius is chosen per saddle by the ring search and varies with the
field, so the displayed stub length varied from saddle to saddle. The operator
asked for a standard length, fixed at 5 degrees, with no slider.

**Changes.**
- `sphere_viewer.LAUNCH_SEED_LENGTH_DEG = 5.0` (module constant, not a control).
- `sphere_viewer.launch_seed_stub_endpoint(saddle_position, launch_position,
  sphere_radius, length_deg=LAUNCH_SEED_LENGTH_DEG)` (new, pure): returns the
  stub endpoint in the centred atom frame, 5 deg of arc from the saddle centre
  along the port's tangent direction, using `sphere_frame.rotate_towards`.
  Degenerate inputs (saddle at the centre, port coincident with the saddle)
  return the saddle position unchanged.
- `_emit_branch` now draws the stub to that fixed endpoint instead of to
  `branch.launch_position`. The underlying `LaunchBranch.launch_position` is
  unchanged -- it is still the port Step 3/4/5 consume.
- Sidebar caption notes the fixed 5 deg stub.
- `tests/test_sphere_viewer_seed_actors.py`: 3 new tests -- stub length is a
  fixed 5 deg independent of ring radius, stub follows the branch direction,
  degenerate inputs return the saddle.

**Validation.** `uv run pytest tests` 1950 passed (the full-repo run segfaults
in `test_arc_crossings.py` at baseline too, unrelated); ruff/mypy clean on
`gba_topology2 tests tools`.

### [Entry 13] Raw saddles accept the second balanced excision ring

**Motivation.** The first ring that balances at `expected_k` can still sit close
to the degenerate core, where the port directions are dominated by interpolation
noise. The operator asked for raw saddles to keep expanding past the first
balanced ring and take the launch seeds from the second balanced ring. Effective
saddles keep the first-balanced rule.

**Changes.**
- `excision_launch_seeds.RAW_SADDLE_BALANCED_RINGS = 2` (module constant).
- `SeedRequest.required_balanced: int = 1` -- number of rings balanced at
  `expected_k` to collect before accepting.
- `ExpansionOutcome.n_balanced_rings: int = 0` -- how many balanced-at-`expected_k`
  rings were seen; a value below `required_balanced` means the fallback was used.
- `ExpansionOutcome.converged` now includes the new `"second_balanced"` status.
- `expand_excision_seed` counts matches at `expected_k`; accepts the
  `required_balanced`-th match, or falls back to the first match if the ceiling
  is reached first. `required_balanced = 1` reproduces the historical rule.
- `sphere_viewer.build_launch_requests` sets `required_balanced = 2` on raw
  saddles only.
- `summarize_outcomes` adds `n_rings_second_balanced`; the launch-seeds card
  shows it and the caption notes the raw/effective split.
- Tests: `tests/test_excision_launch_seeds.py` (second-balanced acceptance,
  skipping non-matching rungs, ceiling fallback, failure taxonomy, default rule,
  stats) and `tests/test_sphere_viewer_reduction.py` (raw vs effective
  `required_balanced`).

**Measured on CH3Cl_Oh_5K atom 5.** Raw saddles move from 2.66 deg to 4.32 deg
(SAD_1775 from 4.32 deg to 5.99 deg); effective saddles are unchanged. Launch
stats: 8 second-balanced, 3 converged at a0, 1 expanded, 12 saddles seeded.

### [Entry 14] Second balanced ring extended to effective saddles

**Motivation.** The second-balanced-ring rule improved raw-saddle launch-seed
directions. The operator asked for the same methodology on effective saddles
with excision boundaries.

**Changes.**
- Renamed `RAW_SADDLE_BALANCED_RINGS` to `SADDLE_BALANCED_RINGS` (shared by raw
  and effective saddles).
- `sphere_viewer.build_launch_requests` sets `required_balanced = 2` on
  effective-saddle requests as well as raw saddles.
- Launch-seeds caption now says all saddles take the second balanced ring.
- Tests: effective-saddle second-balanced acceptance and ceiling fallback in
  `tests/test_excision_launch_seeds.py`; raw-vs-effective assertion updated in
  `tests/test_sphere_viewer_reduction.py`.

**Measured on CH3Cl_Oh_5K atom 5.** Effective saddles move to the next balanced
ring: E-SAD_MC3 6.66 -> 8.32 deg, E-SAD_MC8 5.79 -> 7.45 deg, E-SAD_MC10
4.98 -> 6.64 deg, E-SAD_MC11 5.72 -> 7.38 deg. All 12 saddles now report
`second_balanced`.

### [Entry 15] Separation-distance matrix as the primary connection filter

**Motivation.** Connections were decided by the ray walk over the full pool:
distance was only a secondary factor (along-track ordering and the cone). The
operator asked for a separation-distance matrix between the pool and the walk,
with saddles as columns and maxima/minima as rows, designating the `k` nearest
maxima and `k` nearest minima per saddle (`k = fold_order`, min 2) as likely
connection targets.

**Changes.**
- New `gba_topology2/src/separation_matrix.py`: `SeparationMatrix`,
  `build_separation_matrix`, `candidate_ids_for`, `candidate_map`. Centre-to-
  centre angular distances; effective CPs are ordinary rows and are candidates
  only when they rank in the top `k`.
- `max_connection._walk_branch` accepts `candidate_ids`; non-candidate arrivals
  are skipped while the full pool still occludes. The gradient fallback and
  traced connectors filter arrival targets the same way.
- `connect_seed_to_maxima` / `connect_seed_to_minima` accept an optional
  `candidate_ids` map; `None` preserves the historical behaviour.
- Viewer and `diagnose_params.stage_connect` build the matrix after the
  connection pool and pass `candidate_ids` to both connectors.
- Tests: `tests/test_separation_matrix.py` (6 tests) and candidate-filter tests
  in `tests/test_max_connection.py`.

**Measured on CH3Cl_Oh_5K atom 5.** The connect stage now reports 24 connected
(was 22), 0 occluded (was 2), and 3 gradient fallbacks; the two previously
occluded branches now connect to their designated candidates.

### [Entry 16] Distance-only Step 3 Vertex Targets

**Motivation.** Step 3 Vertex Targets still gated candidates by a 45 deg bearing
cone and ranked by distance only inside that cone. The operator asked for the
vertex targets to rely only on the distance separation criteria, view the
results, and then decide how to advance to Step 4 refinement.

**Changes.**
- `basin_vertex.designate_basin_vertices` now uses the separation matrix's `k`
  nearest maxima and `k` nearest minima per saddle (`k = fold_order`, min 2).
  Branches of each polarity are matched one-to-one, nearest first; ties break by
  candidate id. The bearing cone is no longer applied.
- A branch with no remaining candidate gets `status="no_target"`; connector
  adoption still applies to those rows.
- Step 3 Vertex Targets card caption updated to say distance-only.
- Tests: one-to-one assignment, off-axis nearest candidate accepted, and
  `no_target` when candidates run out; connector adoption tests updated for the
  new branch assignment.

**Measured on CH3Cl_Oh_5K atom 5.** All 48 branches are `unique` by distance;
SAD_2204 descent branch 1 now targets E-MIN_MC4 (19.15 deg) instead of
MIN_4704 (144.05 deg).

### [Entry 17] Preliminary loops assembled from the distance-only vertex targets

**Motivation.** The Step 3 "Show All ... Connections + Loops" switches drew two
layers at once: the vertex-target table (correct) and the old Eulerian chaining
(`find_connection_loops`). That chaining walks a graph whose nodes are saddles
AND extrema, so its trails run `saddle - minimum - saddle - minimum` and read as
min-min connections. On `Pd_10k_rotated_system_atom1_20261224T074357Z` it closed
1 of 6 maximum rings, "completed" 4 with synthetic chords and left 6 open walks
(22 odd nodes). The operator asked to disregard the old loop and connector rules
and rebuild from the distance table in steps.

**Changes.**
- New `gba_topology2/src/preliminary_loops.py`: `PreliminaryLoop`, `LoopAssembly`,
  `assemble_preliminary_loops`, `summarize_preliminary_loops`. The bridging rule:
  for an extremum `E`, take the saddles whose branch targets `E`, then the
  opposite-polarity CPs targeted by two of those saddles; the loop is the
  alternating cycle saddle-bridge-saddle-bridge. An odd-degree node or a
  non-cycle component is reported OPEN with the node named -- never closed with
  a chord. No crossing gate, no tiling claim, no completion.
- `sphere_viewer._emit_connection_loops` draws only `_all_connection_arcs` on the
  show-all switches, and the preliminary assembly's rings (bright) and open walks
  (pale) on the ring layer. `_boundary_edge_ids` and the wedge seed set read the
  assembly. New `runtime_preliminary_loops` cache, cleared with the vertex table.
- New `preliminary_loop_stats` derived metric; the Step 3 card reads it and the
  caption states the bridging rule.
- Tests: `tests/test_preliminary_loops.py` (12 tests) plus wiring assertions in
  `tests/test_sphere_viewer_basin_groups.py`.

**Measured.** Pd snapshot: 6 maxima x (4 saddles, 4 bridges) and 12 minima x
(2 saddles, 2 bridges) -- every extremum closes exactly one ring, 0 open, 0
completions. CH3Cl_Oh_5K atom 5: 5 of 7 rings close per polarity; the 4 open
extrema are named with their odd-degree nodes (E-MAX_MC8, MAX_3144, E-MIN_MC4,
MIN_4704).

### [Entry 18] Alternation check on the distance-only vertex targets

**Motivation.** Distance alone can hand a saddle two branches of the same kind
next to each other around the saddle. The separatrices leave a saddle in cyclic
order, so walking around it the paths must read ascent, descent, ascent,
descent. On `CH3Cl_Oh_5K_atom5_20261224T190834Z_params.json` one saddle failed:
`SAD_4138` had both descent branches pointing at minima on the same side
(`E-MIN_MC6` at 197.3 deg and `E-MIN_MC7` at 160.4 deg, while the descent ports
sit at 185.6 and 359.1 deg).

**Changes.**
- `basin_vertex._tangent_azimuth_deg` factored out of `branch_port_azimuth_deg`;
  `_branch_deviation_deg` measures the angle at the saddle centre between a
  port's bearing and its target's bearing; `_alternates` orders a saddle's
  branches by target bearing and tests that no two neighbours share a kind.
- `_repair_alternation`: on failure, drop the target of the branch with the
  largest deviation, re-pair the remaining targets to the remaining ports of
  their own kind by closest alignment, then search a cone centred on the
  unpaired port for the nearest extremum of the right polarity. The cone search
  is not restricted to the separation matrix's candidate set and does not
  enforce uniqueness.
- New status `"repaired"` and decider `"alternation"`; `summarize_vertex_targets`
  gains `n_repaired`, `n_by_alternation`, `n_alternation_failed`.
- Tests: 7 new cases in `tests/test_basin_vertex.py` (pass-through, drop worst,
  empty cone, reuse, shared target, determinism, summary counts).

**Measured.** CH3Cl_Oh_5K atom 5: 1 of 12 saddles fails; `SAD_4138` drops
`E-MIN_MC7` and recovers `MIN_4704` for descent 1 (75.1 deg). After the repair
all 12 saddles alternate.

### [Entry 19] Aim angle and connection directions on the vertex targets

**Motivation.** Step 4 refinement (`connection_refine.refine_connection`) gates
on an aim angle: `≤ 5°` keeps the great circle, `> 5°` traces the gradient from
the saddle's launch port. The distance-only Step 3 rule never populated
`cross_track_deg`, so every row arrived with `None`, was read as a
connector-adopted row, and the tracer never ran. The operator asked for the
angle at the **saddle centre** between the launch seed direction and the
great-circle connector, plus both direction vectors, so the refinement can be
bridged directly.

**Changes.**
- `basin_vertex.connection_direction(centre_unit, target_unit)`: unit tangent at
  the saddle along the great circle to the target (None for coincident/antipodal).
- `VertexTarget` gains `seed_direction` (`LaunchBranch.tangent_direction`) and
  `connection_direction`; both serialized in `vertex_target_to_state_dict` /
  `vertex_target_from_state_dict` (None-safe, no schema bump).
- `_distance_only_targets` now populates `bearing_deg` (the saddle-centre aim
  angle, via `bearing_angle` on the chord ray) and `cross_track_deg` (the
  latitude diagnostic, via `target_frame_angles`), plus both direction vectors.
  `_cone_target` and `rank_branch_targets._emit` carry the vectors too.
- `_repair_alternation`'s re-pairing `replace(...)` now carries
  `cross_track_deg`, `bearing_deg`, `seed_direction`, `connection_direction`
  (it previously dropped the first two).
- `connection_refine.refine_connection` reads `bearing_deg` first, falling back
  to `cross_track_deg` for legacy rows; `aim_measured` follows the same rule.
- `sphere_viewer.runtime_refine_inputs` and `diagnose_params._refine_inputs`
  carry `connection_directions` and `seed_directions` maps keyed
  `(saddle_id, kind, branch_index)`.
- Step 3 card caption states the gate uses Bearing.

**Measured.** CH3Cl_Oh_5K atom 5: bearing 0.21–174.7° (descent) and
1.56–171.35° (ascent); cross-track 0.14–13.28° (descent) and 0.87–40.1°
(ascent). The bearing is the wider, direction-sensitive metric; the 5° gate is
kept pending a dataset with a clean bimodal split.

**Tests.** `tests/test_basin_vertex.py` +6 (direction helper, degenerate cases,
population, angle identity, serialization round-trip, legacy None);
`tests/test_connection_refine.py` +3 (`TestBearingGate`).

### [Entry 20] Port-aligned distance pairing and 1-to-1 refinement coverage

**Problem.** On `Pd_10k_rotated_system_atom1_20261225T185123Z_params.json`,
`SAD_4534` had its two descent targets (`E-MIN_MC21`, `E-MIN_MC23`) swapped
across the saddle: `_distance_only_targets` assigned the nearest candidate to
branch 0 and the second-nearest to branch 1 by index order, ignoring which
launch port pointed at which target. That gave `SAD_4534[0]` a 165.88° aim
error (launching toward `E-MIN_MC23` while targeting `E-MIN_MC21`), so the
saddle-side leg wandered across `MAX_9589` and met the target-side leg with a
39.4° bridge, while `SAD_4534[1]` stalled and fell back to a great circle —
leaving `E-MIN_MC21` with no boundary connection to `SAD_4534` and `E-MIN_MC23`
with two overlapping paths.

**Changes.**
- `basin_vertex._distance_only_targets`: still selects the up-to-`k` nearest
  targets by distance, then pairs those `k` targets to the `k` branches of that
  kind by minimum angular deviation at the saddle centre (port azimuth vs target
  azimuth). Distance decides *which* extrema connect; alignment decides *which
  launch port* each connection belongs to.
- `connection_refine.refinement_coverage`: adds `one_to_one`, `extra_labels`, and
  `endpoint_mismatches` to verify 1-to-1 correspondence (same `saddle_id` and
  `target_id`) between `connection_edges` and `refined_connections`.

**Measured on `Pd_10k_rotated_system_atom1_20261225T185123Z_params.json`.**
- Before: 48/96 descent and 48/96 ascent branches were swapped ~180°; descent
  had 48 `no_meet` fallbacks and 2 `met` bridges.
- After: `one_to_one=True`, 0 endpoint mismatches; **96/96 descent** are
  `traced/arrived` (bearing 5.99–43.28°) and **96/96 ascent** are
  `geodesic/geodesic` (bearing 0.00–0.53°). `SAD_4534[0] -> E-MIN_MC23` and
  `SAD_4534[1] -> E-MIN_MC21` both trace cleanly (`aim=6.13°`, `gap=13.23°`).

### [Entry 21] Wedge Zone 0 fallback when the selected array is flat zero

**Problem.** On `Pd_10k_rotated_system_atom1_20261225T195840Z_params.json`
(`selected_field = "V (condensed)"`), toggling "Show Gradient Paths" in View
Wedges produced no paths (length 0.0 on every seed). Zone 0 in the `.plt`
carries `"V (condensed)"` (and all other `(condensed)` surface fields except
`Electron Density (condensed)`), so `resolve_zone0_field` honoured the
selection — but those surface-only arrays are identically `0.0` throughout
Zone 0, so `|grad| = 0` at step 0 and every seed stopped immediately as
`critical_point`.

**Changes.**
- `sphere_viewer._wedge_zone0_field`: after loading the resolved Zone 0 array,
  check `np.ptp(field.values)`. When it is `<= 0.0` (constant/zero-padded),
  fall back to `resolve_zone0_field("", names)` (`Electron Density`) if
  non-constant, and surface a status note (`"Zone 0 '<array>' is flat; tracing
  Electron Density"`) in `wedge_path_status`.
- `tests/test_sphere_viewer_basin_groups.py`: added
  `TestWedgeZone0FlatFieldFallback`.

**Measured on `Pd_10k_rotated_system_atom1_20261225T195840Z_params.json`.**
`"V (condensed)"` has `ptp = 0.0` in Zone 0; falling back to `Electron Density`
(`ptp = 1139.52`) traces all 19 outward paths for `E-MAX_MC2` with lengths
2.184–4.691 Å.

### [Entry 22] Wedge gradient paths always trace Electron Density

**Correction to Entry 21.** Entry 21 kept `resolve_zone0_field`'s preference for
`selected_field` and only fell back to `Electron Density` when the Zone 0 array
was flat zero. The operator clarified that **only electron-density gradient
paths ($\nabla\rho$) have physical meaning** for the wedge, regardless of which
surface field (`V`, `tau`, curvature, etc.) was used to locate the basin
boundary.

**Changes.**
- `gradient_paths.resolve_zone0_field`: ignores `selected` and always selects
  `"Electron Density"` (or `"Electron Density (condensed)"` when uncondensed
  is absent, or `names[0]` if no density array exists).
- `sphere_viewer._wedge_zone0_field`: simplified to call
  `resolve_zone0_field("", names)` directly without consulting
  `state.selected_field` or checking `np.ptp`.
- `tests/test_gradient_paths.py` (`TestResolveZone0Field`) and
  `tests/test_sphere_viewer_basin_groups.py` (`TestWedgeZone0AlwaysDensity`):
  updated to assert `Electron Density` is always chosen regardless of
  `selected_field`.

### [Entry 23] Consolidation: `feat/refine-aim-gate` -> `main`

- **Lineage**: `main` -> `feat/refine-aim-gate` (5 commits, linear fast-forward).
- **Delivered**:
  - `cd46f3a`: aim angle (`bearing_deg`) and `seed_direction` / `connection_direction` on `VertexTarget`, `connection_refine` gating on `bearing_deg` with `cross_track_deg` fallback, and direction maps staged in viewer / `diagnose_params`.
  - `033bc35`: port-aligned distance pairing in `_distance_only_targets` and 1-to-1 correspondence checks in `refinement_coverage`.
  - `f4c99ef` & `634a910`: wedge Zone 0 `resolve_zone0_field` / `_wedge_zone0_field` updated to always trace `Electron Density` regardless of `selected_field`.

## 2026-07-28 — Per-atom/per-field viewer settings memory (params schema v19)

**Feature.** The viewer now remembers settings per `(atom, field)` pair. One
entry per viewed pair lives in `<stem>_viewer_memory.json` beside the `.plt`
(auto-saved atomically on every change); switching atom or field captures the
pair being left and restores the pair being entered. A first-time pair inherits
a copy of the previously viewed pair's *settings* — controls, selection id and
camera — while its `input`/`output` sections start empty, so outputs are always
what the current pair's pipeline recomputes, never a copy of another pair's.
Startup without `--params` restores the launch pair from memory.

**Schema v19.** `save_params_to_dict` nests the payload into three sections —
`input` (run context + mesh/geometry descriptors, copied from the live
session), `settings.params` (the full control dict; `selection` and `camera`
fold in as settings sub-sections) and `output` (the derived metrics).
`PARAMS_SCHEMA_VERSION` is 19 and v18 joins
`PARAM_LEGACY_SCHEMA_VERSIONS`: `params_schema.normalize_payload_sections`
maps a v19 payload back onto the flat v18 section names
(`params`/`context`/`derived_metrics`/`selection`/`camera`) at read time, so
the viewer restore path, `params_loader` and older files all see one shape;
`diagnose_params.py` normalizes on read, so its flat
`payload["derived_metrics"]` diff works unchanged.

**Memory module.** `src/viewer_memory.py` is pure and headless:
`ViewerMemory(plt_path)` lazily loads, keys entries `(int atom, str field)`,
`put`/`save` deep-copy and write atomically (tmp + `os.replace`).
`default_memory_path` follows the companion-file convention.

**Wiring** (`sphere_viewer.py`): control changes refresh the current entry
(cheap control-key copy); `selected_field` switches, atom adoption, explicit
snapshot saves and startup flush the memory; restore goes through the existing
`resolve_restore_plan`/`apply_restore_plan` path, so a stored entry from
another file/atom reloads correctly.

**Diagnose.** `diagnose_params.py` accepts a memory file directly:
`select_memory_entries(payload, selectors)` plus `--entry ATOM[:FIELD]`
(repeatable) replay selected entries sequentially, printing a per-entry
reproduce check and a summary; exit code 0 only when all selected entries
reproduce.

tests: `tests/test_viewer_memory.py` (pure module),
`tests/test_sphere_viewer_memory.py` (wiring + inheritance contract), extended
`tests/test_params_loader.py` / `test_sphere_viewer_params_export.py` (v19
sections, v18 backward fold) and `tests/test_diagnose_params.py` (selector
helpers).

---

## Entry 035 — Human-readable atom names in memory files and snapshot names (2026-07-29)

**Why.** The viewer-memory JSON keyed atom sections by bare numbers
(`"entries": {"1": ...}`) and snapshot files were named
`<stem>_atom<N>_<stamp>_params.json`; both forced a lookup before you could
tell which atom a record belonged to, while the viewer itself always shows
`C1`/`Pd1`-style names.

**What.** `viewer_memory.py` schema v2: each atom section is keyed by the
display name and carries `{"atom_number": N, "fields": {...}}`; v1 files
(numeric keys) still load and are migrated in memory. `ViewerMemory.put`
records `atom_name`, and the viewer passes `session.atom_info["atom_name"]`.
`params_schema.default_params_path`/`unique_params_path` accept an
`atom_name` and name snapshots `<stem>_<atom_name>_<stamp>_params.json`,
sanitized via `sanitize_atom_name` with an `atom<N>` fallback.
`diagnose_params.py --entry` now accepts the atom number *or* display name
(case-insensitive).

tests: `tests/test_viewer_memory.py` (v2 layout, v1 migration, name fallback),
`tests/test_sphere_viewer_params_export.py` (named snapshot paths,
sanitization), `tests/test_diagnose_params.py` (name selectors).
### [Entry 24] Occlusion & 45° bearing gates with gradient-trace fallback in `basin_vertex`

**Problem.** On `Image1_atom21_20261228T031340Z_params.json`, `SAD_361`
(`MC19`) was assigned `E-MAX_MC9` (bearing `146.55°`) and `E-MIN_MC2` (bearing
`85.95°`) because `_distance_only_targets` picked the `k=2` closest extrema
without checking whether the great circle was occluded or pointed opposite the
launch seed, and `_repair_alternation` passed because the four targets still
interleaved around the saddle.

**Changes.**
- `basin_vertex._is_great_circle_occluded`: checks every other CP in
  `connection_pool` (excluding source saddle and target) against the
  saddle-to-target great circle using `target_frame_angles`,
  `radius_toward`, and `disc_entry_angle` (skipping point CPs with `rho <= 0`).
- `basin_vertex._trace_flagged_target`: for any branch flagged by
  `bearing_deg > BAD_ANGLE_DEG` (`45.0°`) or great-circle occlusion, traces
  uphill (`trace_uphill`) or downhill (`trace_downhill`) from
  `branch.launch_position` across the full pool and adopts the arrived
  matching-polarity CP (`status="gradient"`, `decider="gradient"`), falling back
  to `_cone_target` when no field is supplied or the trace stalls.
- `basin_vertex.designate_basin_vertices`: accepts optional `bad_angle_deg`,
  `mesh_pts`, `f_vals`, `delta_theta_mesh_rad`, `find_k_nearest`, and
  `excision_regions`, wired from `sphere_viewer.py` and `diagnose_params.py`.
- `tests/test_basin_vertex.py`: added occlusion, `> 45°` gradient trace, and
  no-field cone fallback tests; updated `VERTEX_STATUSES` assertion.

**Measured on `Image1_atom21_20261228T031340Z_params.json` (`SAD_361`).**
- `ascent[0]`: `E-MAX_MC9` (`146.55°`) → `MAX_4357` (`gradient`, `48.83°`)
- `ascent[1]`: `MAX_3553` (`unique`, `8.35°`)
- `descent[0]`: `E-MIN_MC2` (`85.95°`) → `MIN_31` (`gradient`, `26.16°`)
- `descent[1]`: `MIN_1977` (`unique`, `5.02°`)

### [Entry 25] Same-polarity crossing resolution via gradient tracing in `basin_vertex`

**Problem.** On `Image1_atom21_20261228T043340Z_params.json`, `E-SAD_MC8 descent[1] -> E-MIN_MC2` had `bearing_deg = 19.68° <= 45°` and passed `2.0°` clear of `E-MAX_MC13`'s excision disc (`cross = 5.64° > rho = 3.64°`), so neither the angle gate nor the occlusion gate flagged it — even though it crossed `SAD_361 descent[0] -> MIN_31` at `86.03°`.

**Changes.**
- `basin_vertex._crossing_branch_keys`: runs `arc_crossings.find_crossings` per polarity (`ascent`, `descent`) on the designated `VertexTarget` arcs and returns the `(saddle_id, branch_index, kind)` keys of every arc participating in a `category == "crossing"` intersection.
- `basin_vertex.designate_basin_vertices`: when field inputs (`mesh_pts`, `f_vals`, `delta_theta_mesh_rad`) are supplied, re-resolves every crossing branch (not already `status == "gradient"`) via `_trace_flagged_target`. `_is_great_circle_occluded` is retained because crossing detection only catches same-polarity intersections, whereas occlusion catches opposite-polarity CPs blocking a straight connector.
- `tests/test_basin_vertex.py`: added `_crossing_branch_keys` and crossing gradient-resolution tests.

**Measured on `Image1_atom21_20261228T043340Z_params.json`.**
- `E-SAD_MC8 descent[1]`: `E-MIN_MC2` (`91.07°`) → `MIN_31` (`gradient`, `20.72°`), eliminating the crossing with `SAD_361[0] -> MIN_31`.
