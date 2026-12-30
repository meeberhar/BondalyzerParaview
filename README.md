# BondalyzerParaView

A modern Python toolkit for visualizing Quantum Theory of Atoms in Molecules (QTAIM) and Gradient Bundle Analysis (GBA) topological data from Tecplot binary format in the VTK/ParaView ecosystem.

## Features

- **Tecplot PLT File Conversion**: Convert QTAIM Tecplot binary data to standard VTK formats
- **Interactive 3D Visualization**: Browser-based viewer using Trame and VTK
- **Molecular Skeleton Analysis**: Visualize atoms, bonds, critical points, and bond paths
- **Scalar Field Analysis (SCA)**: Interactive cutplane contours and isosurfaces for 3D scalar fields
- **Gradient Bundle Analysis (GBA)**: Atomic basin patches and condensed field visualization
- **Chemistry-Centric Interface**: Specialized GUI designed for chemists, not generic 3D visualization

## Quick Start

### 1. Install Dependencies with `uv`

```bash
# Clone the repository
git clone <repository-url>
cd BondalyzerParaview

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

### 2. Run the Visualization Applications

#### Input data

The Tecplot datasets are **not stored in this repository**. They live in a sibling
directory, and you pass them to the viewers as a path:

```
../Data/PLT/*.plt        ethene4.plt, Pd_20K.plt, arwen.plt, ...
../Data/run-files/*.run  Pd.run, ...
```

Set `BONDALYZER_PLT_DIR` / `BONDALYZER_RUN_DIR` if yours are elsewhere. Tests do
not read these files; they use the committed fixtures in `tests/fixtures/`
(see [AGENTS.md](AGENTS.md)).

#### Console commands

`uv sync` installs three console commands into the project venv
(`pyproject.toml` → `[project.scripts]`). Run them with `uv run <name>` from
anywhere inside the repository, or directly via `.venv/bin/<name>` from any
directory. Each accepts `--help` for the full option list.

| Command | Source | Purpose |
|---|---|---|
| `trame-viewer` | `BondalyzerParaView/trame_viewer.py` | Main interactive molecule, SCA, and GBA viewer |
| `sphere-viewer` | `gba_topology2/src/sphere_viewer.py` | Step 2 isolated atom-sphere / micro-cluster viewer |
| `box-viewer` | `steps_ADF_to_bondalyzer/BoxViewer.py` | ADF/AMS `.run` box setup and TAPE41 atom selection |

**`trame-viewer`** — main browser-based viewer for the full molecular
skeleton, critical points, 3D scalar fields (SCA), and GBA basin patches.
Takes a `.plt` (converted on first open, cached beside it) or a pre-converted
`.vtm`:

```bash
uv run trame-viewer ../Data/PLT/ethene4.plt   # open a dataset at startup
uv run trame-viewer                            # start empty, Open File from the toolbar
uv run trame-viewer ../Data/PLT/Pd.plt -p 8081 --server   # fixed port, no browser popup
uv run trame-viewer ../Data/PLT/Pd.plt --force-convert     # ignore cached conversions
```

**`sphere-viewer`** — gba_topology2 Step 2: inspect the condensed field on an
isolated atom sphere (Morse critical points, level-set isocontours). Derived
files and parameter snapshots are written beside the `.plt`:

```bash
uv run sphere-viewer ../Data/PLT/ethene4.plt            # lowest analysed atom
uv run sphere-viewer ../Data/PLT/ethene4.plt --list-atoms  # show analysable atoms, exit
uv run sphere-viewer ../Data/PLT/ethene4.plt -a 2       # isolate atom #2
uv run sphere-viewer --params ../Data/PLT/ethene4_atom1_20261205T153350Z_params.json
                                                        # restore a saved snapshot
```

The viewer keeps a **per-atom/per-field settings memory** (schema v19,
`<stem>_viewer_memory.json` beside the `.plt`): switching atom or field
restores that pair's stored settings, a first-time pair inherits the previous
pair's settings, and `diagnose_params.py` can replay the whole memory file or
selected pairs (`--entry ATOM[:FIELD]`). See `gba_topology2/AGENTS.md` §3.

**`box-viewer`** — two stages on the path to a Bondalyzer input file: view an
ADF/AMS `.run` with the BoxMaker box around the `densfsetup` subset and write
a `densf` run script; or (`--t41`) review a TAPE41 molecule/mesh and pick the
atoms to hand to Bondalyzer. Falls back to a native VTK window when trame is
unavailable (`--native` forces it):

```bash
uv run box-viewer ../Data/run-files/Pd.run ../Data/run-files/Pd_densfsetup
uv run box-viewer --t41 ../Data/run-files/TAPE41    # Bondalyzer selection stage
uv run box-viewer --native ../Data/run-files/Pd.run ../Data/run-files/Pd_densfsetup
```

#### Legacy sandbox script (`stage0_sphere_view.py`)

Sandbox tool for inspecting condensed fields on isolated atomic bounding spheres with Morse critical point detection and level-set isocontours:

```bash
uv run python gba_topology/stage0_sphere_view.py ../Data/PLT/ethene4.plt
```

Optional flags:
```bash
# Isolate a specific atom (e.g., C2 / Atom #2)
uv run python gba_topology/stage0_sphere_view.py ../Data/PLT/ethene4.plt -a 2

# Specify a custom port or run headless/server mode
uv run python gba_topology/stage0_sphere_view.py ../Data/PLT/ethene4.plt -p 8081 --server
```

The application will start at: **http://localhost:8080/**

### 3. Browse the Interface

- **Overview Tab**: Explore molecular skeleton (atoms, bonds, critical points)
- **SCA Tools**: Analyze 3D scalar fields with interactive contours and isosurfaces
- **GBA Tools**: Visualize atomic basins and condensed field data
- **3D View**: Click any atom or critical point to inspect properties

## Files Overview

| File | Purpose |
|------|---------|
| `BondalyzerParaView/trame_viewer.py` | Main interactive molecule, SCA, and GBA viewer (console command: `trame-viewer`) |
| `gba_topology2/src/sphere_viewer.py` | Step 2 atom-sphere viewer (console command: `sphere-viewer`) |
| `steps_ADF_to_bondalyzer/BoxViewer.py` | ADF/AMS box setup & TAPE41 selection (console command: `box-viewer`) |
| `gba_topology/stage0_sphere_view.py` | Isolated atomic sphere condensed field & topological critical point visualizer |
| `gba_topology/topology_engine.py` | Spherical topological analysis, Morse critical points, and persistence simplification |
| `BondalyzerParaView/plt_1d_to_vtm.py` | Convert 1D zones (molecular skeleton) to VTK MultiBlock format |
| `BondalyzerParaView/plt_zone0_to_vtk.py` | Convert 3D volume data to VTK ImageData/RectilinearGrid |
| `BondalyzerParaView/plt_gba_to_vtm.py` | Extract and convert GBA basin patches |
| `inspect_plt.py`, `inspect_plt2.py` | Tools for examining Tecplot file structure |
| `gba_topology2/src/data_paths.py` | Resolve where input data lives (`../Data`, `BONDALYZER_PLT_DIR`) and where derived files go (beside the `.plt`) |
| `gba_topology2/src/basin_overlay.py` | Basin boundary overlay format: boundary rings + effective critical points as unit radials, exportable and re-importable over any field |
| `gba_topology2/export_overlay.py` | Headless overlay exporter (`--params <snapshot> --name <name> --polarity ...`) that writes the `<stem>_<name>.overlay.json` beside the `.plt` |
| `tools/make_plt_fixture.py` | Slice committed test fixtures out of the research `.plt` files |
| `tests/fixtures/` | Committed test inputs — the only data files tracked by git |

## Requirements

- **Python 3.10+**
- **uv** (recommended) or pip
- Dependencies: numpy, vtk, trame, trame-vuetify, trame-vtk (see `requirements.txt`)

See [SETUP.md](SETUP.md) for detailed setup instructions.

## Data Format

Input: **Tecplot binary files** (`.plt`) containing:
- 3D volume grids with scalar fields (electron density, curvature, etc.)
- 1D point/line zones (atoms, bonds, critical points, gradient paths)
- 2D surface patches (atomic basins, finite element surfaces)

Output: **VTK formats** (`.vti`, `.vtr`, `.vtm`, `.vtp`), written **beside the
input `.plt`** — a conversion of `../Data/PLT/Pd.plt` produces
`../Data/PLT/Pd_1d_zones.vtm`, never a file in the checkout. Pass `-o/--output`
to put one somewhere else.

Input files are supplied from outside the repository (`../Data/PLT` by default).
The repository tracks only the small test fixtures in `tests/fixtures/`, which
`uv run python tools/make_plt_fixture.py` slices out of the real datasets.

## Architecture

The toolkit uses a two-stage pipeline:

1. **Conversion Stage** (Python + struct binary parsing)
   - Parse Tecplot TDV format headers and binary data
   - Restructure into standard VTK arrays and metadata
   - Save as portable XML-based VTK formats

2. **Visualization Stage** (Trame + VTK)
   - Load multi-block VTK datasets
   - Render molecular skeleton with element-aware styling
   - Provide interactive filtering and scalar field analysis

## Contributing

See [AGENTS.md](AGENTS.md) for architecture and development guidelines.

## License

[Include your license here]

## References

- **Tecplot Binary Format**: TDV112 specification
- **QTAIM**: Bader, R. F. W. (1990). *Atoms in Molecules: A Quantum Theory*
- **VTK**: https://www.vtk.org/
- **Trame**: https://kitware.github.io/trame/
