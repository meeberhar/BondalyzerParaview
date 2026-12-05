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
| `params/ethene3_atom1_params1.json` | 6.5 KB | A real `sphere_viewer` parameter snapshot (schema 6, curvedness, C1) used by the loader tests. |

## Provenance

`plt/ethene4_atom1_sphere.plt` is a byte-exact slice of the `C 1 Sphere` zone of
`ethene4.plt`, plus the file header, dataset aux, variable aux and zone aux it
needs to parse. It is not a synthetic mesh: reading it through
`extract_atom_sphere_mesh` returns points and **all 24 point-data arrays
bit-identical** to the ones read from the 854 MB original, with the same sphere
radius (`0.41273252672400623`) and the same 15 condensed field names.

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
