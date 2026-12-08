# Agent Context: `steps_ADF_to_bondalyzer`

The path from an ADF/AMS calculation to a Bondalyzer input:

```
.run  ──(BoxMaker / BoxViewer stage 1)──▶  box + densf.run  ──(densf)──▶  .t41
.t41  ──(BoxViewer stage 2)──────────────────────────────────────────────▶  Bondalyzer atom list
```

The two stages are **independent** and share no state. Stage 2 never reads a `.run`:
coordinates, atom numbering and the mesh all come from the `.t41`, because that is
the file Bondalyzer interrogates. Do not reintroduce coupling between them (a
position-based `.run`↔`.t41` map and a "freeze box" toggle were both built and then
deliberately removed — see `journal.md`, 2026-11-29).

Package-level detail lives in [boxmaker/AGENTS.md](boxmaker/AGENTS.md) and
[boxviewer/AGENTS.md](boxviewer/AGENTS.md).

---

## 1. Layout

| Path | What it is |
|---|---|
| `BoxMaker.py` | CLI entry point: `.run` + `densfsetup` → padded box file. Thin shim over `boxmaker.cli`. |
| `BoxViewer.py` | CLI entry point for the trame viewer; `--t41` selects stage 2, `--native` forces the desktop VTK window. |
| `read_t41.py` | RKF/TAPE41 geometry reader. **Must run under `$AMSBIN/amspython`** — it needs AMS's `scm.plams.KFReader`. `--json` emits the record set BoxViewer consumes. |
| `boxmaker/` | Pure-geometry package: parse `.run`, parse `densfsetup`, select atoms, fit the box, write it. Never calls ADF/`densf`, never opens an RKF. |
| `boxviewer/` | trame + VTK viewer for both stages, plus the `amspython` subprocess bridge. |
| `tests/` | The shared pytest suite for both packages (see §5). |
| `journal.md` | Append-only engineering history: every increment's goal, measured facts, decisions with rationale, verification. |
| `densftest.text` | Tracked example `densfsetup` parameter file (the BoxMaker/BoxViewer input format). |
| `densftest_box.grid` | Tracked example BoxMaker output, checked in as a format reference. |
| `Examp_Densf.run` | **Untracked** (`*.run` is git-ignored) stock densf deck used as the *template* by `boxviewer/densf_run.py`. See the trap in §4. |
| `logfile` | Tracked `densf` run log, kept as evidence that generated decks execute. |
| `Denftest.txt` | Scratch `densfsetup` variant. Untracked (`*.txt` is git-ignored). |

### ⚠️ `README.md` documents a tool that no longer exists

The top-level [README.md](README.md) is the **legacy `DensfMaker`** document.
`DensfMaker.py` and `test_DensfMaker.py` were deleted (journal, 2026-11-25); the
`python3 DensfMaker.py ...` invocations and
`python3 -m unittest test_DensfMaker` in that file are dead commands. Do not
"fix" code to match them, and do not cite them as the way to run anything.

What the README *is* good for — it remains the best reference in the directory for
`densf` **format** facts, and `boxmaker`/`boxviewer` implement these rules:

- the `GRID` block semantics and the trap in `Examp_Densf.run` (§3),
- the field bundles (`default`, `bondalyzer`, `nci`, `sedd`, …),
- the box-fitting math (projection, padding, flat-fragment centring — the centring
  is live, the `flattol` knob described alongside it is not, see §3 invariant 10),
- the `densf` gotchas (a pre-existing `outputfile` silently wins over `GRID`;
  `cubeout`/`outputfile` are mutually exclusive; cost scales as `h⁻³`).

`boxmaker/README.md` and `boxviewer/README.md` are current and describe the live
tools in full — they are the authoritative usage docs.

---

## 2. Data locations (read before looking for an input file)

Research inputs are **not in this repository**:

| Location | Contents |
|---|---|
| `../Data/run-files/` | ADF/AMS decks (`Pd.run`, `Pd_mesh3.run`); relocatable with `BONDALYZER_RUN_DIR` |
| `../Data/PLT/` | Tecplot datasets, consumed by the sibling `gba_topology2` project |

`*.run`, `*.t41`, `*.t41.geometry.json` and `*.txt` are all git-ignored. The
historical `Arwen/` working directory (`Arwen_TS.run`, `Arwen.t41`,
`arwen_propenyl.conf`) is gone from the checkout and exists nowhere on a fresh
clone; the `Arwen/...` paths in the legacy README are illustrative, not resolvable.

**The fixtures rule** (root `AGENTS.md` §0): a test may depend only on data
reserved in the repository. Here that means:

- The suite's primary input is the **synthetic four-atom deck** `MINI_DECK` in
  `tests/conftest.py`, written to `tmp_path`. 286 of 293 tests need no files.
- `steps_ADF_to_bondalyzer/tests/fixtures/` is the reserved location for real
  decks and is explicitly un-ignored, so a deck placed there is tracked. Keep it
  small (a `.run` deck is ~700 bytes).
- The 6 `arwen_deck` integration tests are **opt-in**: `find_arwen_deck()` checks
  `BOXMAKER_ARWEN_RUN`, then `tests/fixtures/Arwen_TS.run`, then the dead `Arwen/`
  path. When absent they **skip with a message naming the directory to reserve the
  file in** — that is the intended behaviour. Never convert the skip to a failure
  and never point a test at `../Data`.

---

## 3. Invariants (breaking these silently corrupts the science)

1. **Atom numbering is per-file and the two do not match.** In a `.run`, the index
   is the 1-based order of appearance in the `Atoms` block — the same numbering
   `BondOrders` uses. A TAPE41 lists nuclei in **its own order, grouped by
   element**: `B33 (.t41)` is `B23 (.run)`. Stage 2 labels are `.t41` numbering
   only, because that is what the Bondalyzer input takes. AMSview's numbering is a
   third convention. Never conflate them, and never add a positional map between
   `.run` and `.t41`.
2. **Units: `.run` is Angstrom, and bohr is refused, not converted.** A deck with
   `Units` → `length bohr` raises a message naming the missing conversion;
   assuming Angstrom there yields a box ~1.9× too large, which is invisible until
   the field data is nonsense. A TAPE41 stores **Bohr** (`Geometry/unit of length`
   = 1.0) and is scaled to Angstrom for display.
3. **The `GRID` block is not what it looks like.** Row 1 is the **origin corner**
   (not a spacing), row 2 is the **number of points** (intervals = n−1), rows 3–5
   are direction + **total length** (not a step). In `Examp_Densf.run`,
   `0.0125 0.0125 0.0125` is the origin and the real step is
   `3.0/119 ≈ 0.025210` Å. `densf_run.py` therefore writes the origin on line 7 and
   lets `densf` derive spacing from extent ÷ point count.
4. **Frame vectors are normalised, never re-orthogonalised** (in `boxmaker`).
   Gram-Schmidt would silently build a box whose axes are not the ones the user
   typed; a non-orthogonal triple is a hard error reporting the deviation, with
   `orthotol` (default `1e-8`) as the escape hatch for hand-typed vectors.
5. **Comment characters differ by file.** `densfsetup`: `#` and `;` only — `!` is
   the atom-list **exclusion** marker and must survive parsing. `.run`: `!` *is*
   AMS's comment marker.
6. **Block parsers must be depth-aware.** The first `.run` parser truncated the
   `Atoms` block at the first `End` it saw, which breaks any deck with a nested
   `Fragment … End`. `boxviewer/bonds.py` keeps the same nesting discipline.
7. **Geometry value objects store `Vec3` tuples, not ndarrays.** A frozen
   dataclass holding an `ndarray` is not hashable and `==` returns an array, so
   `assert box1 == box2` raises `ValueError: truth value is ambiguous`. Convert to
   arrays only inside the linear algebra.
8. **Box files are byte-stable.** Fixed `%.8f` formatting and `-0.0` normalisation
   make identical inputs produce identical bytes, which is what lets tests diff
   text. The extension is `.grid` because `*.run`/`*.txt` are git-ignored and a
   result invisible to `git status` is a result that gets lost.
9. **These packages are not installed distributions.** `BoxMaker.py`,
   `BoxViewer.py` and `tests/conftest.py` each insert this directory on
   `sys.path`. Keep that shim when adding an entry point, and keep imports
   absolute (`from boxmaker.box import …`).
10. **Extrema come from the selected subset only**, and a zero span gives width
    `2*pad` centred on the axis — the intended behaviour for linear and planar
    fragments, not a special case to remove. It falls out of `min − pad` /
    `max + pad` with no branch, which is why there is no "flat axis" code to find.
    (`flattol`, the legacy README's near-zero-extent snapping, belongs to the
    removed `DensfMaker` and is **not** in the live code.)

---

## 4. Commands

```bash
# Stage 1 CLI: fit the box (exit 0, or 1 with one clear message)
uv run python steps_ADF_to_bondalyzer/BoxMaker.py \
    ../Data/run-files/Pd.run steps_ADF_to_bondalyzer/densftest.text
#   -o PATH   override the output path (default <run dir>/<run stem>_box.grid)
#   -q        write the file, print nothing

# Stage 1 viewer (browser; vtk.js renders client-side)
uv run python steps_ADF_to_bondalyzer/BoxViewer.py \
    ../Data/run-files/Pd.run steps_ADF_to_bondalyzer/densftest.text
#   --server  no browser   --port N   --native  desktop VTK window instead

# Stage 2 viewer: Bondalyzer atom list from a TAPE41
uv run python steps_ADF_to_bondalyzer/BoxViewer.py --t41 /path/to/Arwen.t41

# Native window under ParaView's Python (no trame needed)
/Applications/ParaView-6.2.0-RC1.app/Contents/bin/pvpython \
    steps_ADF_to_bondalyzer/BoxViewer.py <run> <setup>

# Read a TAPE41 directly — needs AMS's interpreter, not the project venv
"$AMSBIN/amspython" steps_ADF_to_bondalyzer/read_t41.py /path/to/Arwen.t41
"$AMSBIN/amspython" steps_ADF_to_bondalyzer/read_t41.py --json /path/to/Arwen.t41
```

BoxViewer finds `amspython` in this order: `$AMSPYTHON`, `$AMSBIN/amspython`, then
the macOS `AMS*.app/Contents/Resources/amshome/bin/amspython` bundle layout. If
none is found the drawer says so — set one of the variables.

**Trap: `Examp_Densf.run` is git-ignored but is a test dependency.**
`boxviewer/densf_run.py` uses it as the densf template, and
`tests/test_densf_run.py` reads `DENSF_TEMPLATE_PATH` directly, so 8 tests need
that untracked file to exist on disk. It is not in git and not in `../Data`. On a
fresh clone those tests fail; restore the stock 19-line densf deck (see
`boxviewer/README.md` for the exact line layout) rather than deleting the tests.

---

## 5. Quality gates — this directory is NOT covered by pre-commit

`.pre-commit-config.yaml` scopes ruff to `^(gba_topology2/|tests/|tools/)` and
runs `mypy gba_topology2 tests tools`. **Nothing here is gated automatically**, so
run the four commands by hand before committing:

```bash
uv run pytest steps_ADF_to_bondalyzer/tests -q
uv run ruff format steps_ADF_to_bondalyzer
uv run ruff check steps_ADF_to_bondalyzer
uv run mypy steps_ADF_to_bondalyzer/boxmaker steps_ADF_to_bondalyzer/boxviewer \
            steps_ADF_to_bondalyzer/tests
```

Baselines as of 2026-12-08:

- `pytest`: **286 passed, 7 skipped** (6 `arwen_deck` + 1 real-TAPE41 sidecar).
  The skips are expected; a growing skip count means data went missing, not that
  the suite is healthy.
- `ruff format --check`: clean (43 files).
- `ruff check`: **one pre-existing failure**, `I001` (unsorted imports) in
  `tests/test_bonds.py`. Do not treat it as caused by your change; do not add new
  ones.
- `mypy`: clean, under the project settings (`disallow_untyped_defs` is on, so
  every new function needs full annotations). `uv run mypy .` is broken at
  baseline repo-wide — scope the command as above.

Tests live in `steps_ADF_to_bondalyzer/tests/` and follow the root rules: pytest,
subroutines testable in isolation, no viewer execution required. `test_scene.py`
and `test_native.py` exercise the VTK scene headlessly; `test_app_ui.py` skips
when trame is absent; `test_t41_bridge.py` injects a fake subprocess so the suite
runs without AMS installed. Keep it that way — a test that shells out to real
`amspython` makes the suite unrunnable on a machine without AMS.

---

## 6. Journal discipline

`journal.md` is the durable record and is append-only. Add an entry per atomic unit
with the established shape: **Goal → Facts established (measured, with numbers) →
Decisions and rationale → Verification (exact commands and their output counts) →
Open items.** Record the measured values (extrema, point counts, file sizes, test
counts), not just conclusions — later entries cite them.

Record the *why* for anything a reader might "clean up": the removed
`.run`↔`.t41` mapping, the refusal to convert bohr, the build-then-delete cycle of
the freeze-box increment. Those notes are what stop a future agent from
reintroducing a deliberate deletion.

## 7. Open items carried in the journal

- **Bohr input** for `boxmaker` is refused, not implemented; `ANGSTROM_PER_BOHR`
  exists for the increment that adds it.
- **The box file is an intermediate, not a `densf` deck.** Its `ORIGIN` +
  `ux uy uz length` layout is self-describing and only partly mirrors the `GRID`
  block; reconciling the two is the standing follow-up.
- **Pre-commit does not cover this directory.** Extending
  `.pre-commit-config.yaml` to include `steps_ADF_to_bondalyzer/` is a repo-wide
  change left to the developer.
