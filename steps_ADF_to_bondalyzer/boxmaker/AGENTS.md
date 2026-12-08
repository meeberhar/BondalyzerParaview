# Agent Context: `boxmaker`

Fit a padded box, aligned with user-supplied directions `v1, v2, v3`, around a
**subset** of the atoms of an ADF/AMS `.run` file, and write the result as a
self-describing box file. This is step 1 of the ADF → `densf` workflow: it decides
*where* the grid will live.

**It is pure geometry.** Nothing in this package calls ADF or `densf`, opens an RKF
file, imports VTK, or touches the network. Keep it that way — the package is the
part of the pipeline that is trivially testable, and `boxviewer` imports its
parsers and box maths rather than duplicating them.

Full usage, the complete token grammar and the output format are in
[README.md](README.md). Cross-cutting rules (data locations, quality gates, the
`.run`↔`.t41` numbering trap) are in [../AGENTS.md](../AGENTS.md).

---

## Module map

| Module | Single responsibility | Key names |
|---|---|---|
| `runfile.py` | `Atoms` block of a `.run` → `Atom(index, symbol, xyz, line)` | `parse_runfile`, `parse_atoms`, `strip_comment`, `RunfileGeometry`, `RunfileError`, `ANGSTROM_PER_BOHR` |
| `setupfile.py` | `densfsetup` parameter file → `Setup` | `parse_setup`, `Setup`, `SetupFileError` |
| `atoms.py` | atom-list expression → the selected subset | `parse_atom_list`, `resolve_atoms`, `AtomSelection`, `AtomSelectionError` |
| `box.py` | frame construction and box fitting — **no I/O at all** | `make_frame`, `compute_box`, `Frame`, `Box`, `BoxGeometryError`, `DEFAULT_ORTHOTOL`, `AXIS_NAMES` |
| `report.py` | text rendering and the box-file writer | `summary_text`, `box_file_text`, `write_box_file`, `default_box_path`, `NUMBER_FORMAT`, `DEFAULT_BOX_SUFFIX` |
| `cli.py` | argument parsing, the pipeline, exit codes | `run`, `main`, `build_parser`, `BoxMakerError`, `USER_ERRORS` |
| `elements.py` | element-symbol table for syntax checking only | `ELEMENT_SYMBOLS`, `normalise_element` |
| `numeric.py` | vector/matrix aliases and coercion helpers | `Vec3`, `Vector`, `Matrix`, `as_vector`, `as_tuple3` |

`__init__.py` re-exports the public API; add new public names there and to
`__all__`. The package is imported as top-level `boxmaker` (the parent directory is
put on `sys.path` by `BoxMaker.py` and `tests/conftest.py`) — it is not an
installed distribution.

---

## Format facts to know before touching a parser

- A `.run` file is a **shell heredoc** (`#!/bin/sh`, `"$AMSBIN/ams" << eor` … `eor`).
  Everything outside the `Atoms` block is ignored; the parser must not choke on the
  shell lines, `Task`, `Engine ADF … EndEngine`, etc.
- Atom **index = 1-based order of appearance** in `Atoms`, the same numbering
  `BondOrders` uses. This is the convention the whole directory depends on.
- Coordinates are whitespace-separated `<Symbol> <x> <y> <z>` and the real files
  contain exponent notation (`-2.220446049250313e-16`) and `-0.0`; both must parse.
- No `Units` block ⇒ Angstrom (the AMS default). `Units` → `length bohr` is
  **refused with a message**, not converted — see `ANGSTROM_PER_BOHR`, kept for the
  increment that adds the conversion.
- `!` is a comment marker in a `.run` (AMS convention) and the **exclusion** marker
  in a `densfsetup` atom list. `densfsetup` comments are `#` and `;` only.
- `densfsetup` keys are case-insensitive, order-free, and `atom list` / `atomlist`
  / `atom-list` are the same key. Required: `atom list`, `v1`, `v2`, `v3`.
  Optional: `pad` (default 1.0 Å), `output`, `orthotol` (default 1e-8).

---

## Design rules

1. **Fail loudly on anything ambiguous.** Unknown keys, duplicate keys, missing
   required keys, unparseable values, out-of-range indices, and element/index
   mismatches (`B25` when index 25 is an H) are all hard errors. A typo in a
   parameter file must never silently change a box.
2. **An element symbol in front of an index is a cross-check**, not decoration:
   `B23` means "atom 23, which must be boron". That catches the
   copy-paste-between-files class of bug, which is the whole reason the labels
   exist.
3. **Normalise, never re-orthogonalise.** A non-orthogonal `(v1, v2, v3)` is an
   error that reports the deviation; Gram-Schmidt would silently build a different
   box than the one requested.
4. **The maths, step by step** (all of it in `box.py`): normalise the vectors →
   project the selected atoms (`x1 = r·u1`, …, a pure rotation about a shared
   origin) → extrema over the **subset** → corner `o = min − pad`, far corner
   `h = max + pad` → lengths `L_k = h_k − o_k`, with a zero span giving `2*pad` →
   map the corner back to the native frame with `origin = Σ o_k u_k`, i.e. the
   transpose of the row-basis matrix.
5. **`box.py` stays free of I/O and of numpy in its data model.** `Atom`, `Frame`
   and `Box` hold `Vec3` tuples so they are hashable and compare with `==`;
   arrays appear only inside the linear algebra.
6. **Output is byte-stable.** `NUMBER_FORMAT` is a fixed `%.8f` and `-0.0` is
   normalised, so identical inputs give identical bytes and tests can diff text.
   Default destination is `<dir of .run>/<stem>_box.grid`; the `.grid` extension is
   deliberate because `*.run` and `*.txt` are git-ignored.
7. **Two renderings, one pipeline.** `summary_text` is the human stdout summary
   (subset, extrema, frame, handedness, origin, lengths); `write_box_file` is the
   machine-readable `ORIGIN` + one `ux uy uz length` line per edge. The unit
   directions are written next to the lengths because a length without its axis is
   meaningless.
8. **Exit codes: `0` success, `1` for any user-facing failure**, reported as a
   single clear message on stderr. `cli.run()` returns
   `(geometry, setup, selection, box, written_path)` and wraps every failure type
   listed in `USER_ERRORS` in one `BoxMakerError`, so callers have one thing to
   catch.

---

## Tests

```bash
uv run pytest steps_ADF_to_bondalyzer/tests/test_runfile.py \
              steps_ADF_to_bondalyzer/tests/test_setupfile.py \
              steps_ADF_to_bondalyzer/tests/test_atoms.py \
              steps_ADF_to_bondalyzer/tests/test_box.py \
              steps_ADF_to_bondalyzer/tests/test_report_cli.py -q
```

- Primary input is the synthetic four-atom deck `MINI_DECK` in `tests/conftest.py`
  (written to `tmp_path`), plus `MINI_SETUP` selecting its bonded C pair. No
  research data is required.
- The real `Arwen_TS.run` tests are opt-in (`arwen_deck` fixture) and skip with a
  message naming `tests/fixtures/` and `BOXMAKER_ARWEN_RUN`.
- Keep the geometry tests analytic: the checks that matter are hand-computable
  (identity frame ⇒ origin `(-1,-1,-1)` for `pad = 1` on a subset whose extrema are
  `0..L`), rotated-frame round trips, and the nested-`End` non-truncation case.
- Gates for this package: `uv run ruff format steps_ADF_to_bondalyzer`,
  `uv run ruff check steps_ADF_to_bondalyzer`,
  `uv run mypy steps_ADF_to_bondalyzer/boxmaker` — none of which run in
  pre-commit (see [../AGENTS.md](../AGENTS.md) §5).
