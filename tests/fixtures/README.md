# Test fixtures

**These are the only data files a test is allowed to depend on.**

The research datasets live outside the repository, in a sibling `Data` directory
(`../Data/PLT/*.plt`, `../Data/run-files/*.run`), and are treated as ephemeral:
a fresh clone has none of them and any of them can move or disappear. A test
that reads them is a test that silently skips on someone else's machine, so
tests read the files in this directory instead.

| File | Size | Contents |
|---|---|---|
| `plt/ethene4_atom1_sphere.plt` | 144 KB | Atom #1 (C1) scalar-field sphere sliced from `ethene4.plt`: 995 nodes, 1986 FETRIANGLE elements, 15 condensed fields, 24 point-data arrays. |
| `plt/arwen_atoms4_26_spheres.plt` | 2.5 MB | Two atom spheres (C4, H26) sliced from `arwen.plt`: a multi-atom dataset with a numbering gap and **no atom #1**. |
| `plt/arwen_atoms_only.plt` | 18 KB | The three `Atoms` zones of `arwen.plt` (1 B + 11 C + 21 H = 33 atoms) and no sphere zones: a molecule described but never analysed. |
| `params/ethene3_atom1_params1.json` | 6.5 KB | A real `sphere_viewer` parameter snapshot (schema 6, curvedness, C1) used by the loader tests. |
| `params/arwen_atom8_basin_vertex_targets.json` | 74 KB | The basin vertex-target table (24 rows) and enclosed CP ids from `arwen.plt` atom 8 (C8), Electron Density. Reproduces the Step 3 connection-loop defect: both matrices tile 4 rings for 4 extrema, and both drew nothing. |

## Provenance

`plt/ethene4_atom1_sphere.plt` is a byte-exact slice of the `C 1 Sphere` zone of
`ethene4.plt`, plus the file header, dataset aux, variable aux and zone aux it
needs to parse. It is not a synthetic mesh: reading it through
`extract_atom_sphere_mesh` returns points and **all 24 point-data arrays
bit-identical** to the ones read from the 854 MB original, with the same sphere
radius (`0.41273252672400623`) and the same 15 condensed field names.

The two `arwen_*` fixtures exist because `arwen.plt` is the only dataset in the
corpus with more than one analysed atom, and it is the file that exposed the
"every atom has a sphere" assumption: its molecule has **33 atoms** and only
**6 analysed** (4, 8, 9, 10, 26, 33), so the viewer's default `--atom 1` died
with `Could not find AtomSphereData for Atom #1`. Every other dataset is
single-sphere with the atom numbered 1, which is why the default looked correct.

- `arwen_atoms4_26_spheres.plt` reproduces that failure in a file git tracks:
  atoms 4 and 26, a gap, no atom 1. It is 2.5 MB because arwen's spheres are
  10 080 nodes each (the ethene4 fixture's 995 nodes are 144 KB), and the
  variables are not droppable — a slice keeps the full variable table.
- `arwen_atoms_only.plt` is the other half: 33 declared atoms, zero analysed,
  so the "nothing in this file has been analysed" message is testable too.
  The GBA converter deliberately ignores `Atoms` zones, so this fixture
  declares `extracted_zone_names=()` in its `FixtureSpec`.

## Regenerating

```bash
uv run python tools/make_plt_fixture.py            # rebuild every fixture
uv run python tools/make_plt_fixture.py --check    # verify, write nothing
uv run python tools/make_plt_fixture.py --list -s ethene4.plt   # zone names to slice
```

The generator reads the research datasets from `$BONDALYZER_PLT_DIR`, defaulting
to `<repo>/../Data/PLT`. Output is deterministic: regenerating from the same
source yields the same bytes, which is what `--check` asserts.

## Adding a fixture

1. Find the zone you need: `--list -s <dataset>.plt`.
2. Add a `FixtureSpec` to `FIXTURES` in `tools/make_plt_fixture.py`.
3. Run the generator, then commit the new `.plt`.

Keep them small. A slice of a few zones is tens of kilobytes; a whole dataset is
hundreds of megabytes and does not belong in git.

## What is *not* here

The slice carries one atom sphere only — no 1D molecular skeleton, no zone-0
volume grid, no basin surfaces. Tests that genuinely need those must opt in to a
research dataset explicitly:

```python
from gba_topology2.src.data_paths import require_plt


@pytest.fixture
def full_ethene4() -> Path:
    try:
        return require_plt("ethene4.plt")
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
```

and skip cleanly when it is missing. A test that silently skips is worse than one
that fails: it reports coverage it does not have.
