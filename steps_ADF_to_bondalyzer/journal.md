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
