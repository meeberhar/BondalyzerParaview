# BoxMaker

Fit a padded box, aligned with user-supplied directions, around a **subset** of
the atoms of an ADF/AMS `.run` file.

This is the first step of the ADF -> `densf` workflow: it decides *where* the
grid will live.  It reads geometry and writes a box description; it never calls
ADF, `densf`, or touches an RKF file.

```
<job>.run  +  densfsetup  ──►  BoxMaker  ──►  <job>_box.grid
  atoms        atoms, v1/v2/v3,               origin (native xyz)
               pad                            edge lengths along v1/v2/v3
```

## Usage

Two positional arguments: the `.run` file and the parameter file.

```bash
uv run python steps_ADF_to_bondalyzer/BoxMaker.py Arwen/Arwen_TS.run densfsetup
```

```
python BoxMaker.py <path-to-.run> <path-to-densfsetup> [-o OUT] [-q]
```

| Flag | Meaning |
|---|---|
| `-o`, `--output` | box file to write; overrides the `output` key |
| `-q`, `--quiet` | write the file, print nothing to stdout |

Exit status is `0` on success and `1` with a single clear message on any user
error (unreadable file, no `Atoms` block, bad atom index, non-orthogonal frame).

## The `densfsetup` file

`key = value`, one per line.  `#` and `;` start comments; blank lines are
ignored; keys are case-insensitive (`Atom List`, `atomlist`, `atom-list` are the
same key) and order is free.  `!` is **not** a comment character, because the
atom list uses it for exclusions.

```ini
atom list = B23, C26, C28, C30   # required
v1 = 1 0 0                       # required, box edge direction
v2 = 0 1 0                       # required
v3 = 0 0 1                       # required
pad = 1.0                        # optional, default 1.0 angstrom
# output = ./mybox.grid          # optional
# orthotol = 1e-8                # optional, frame orthogonality tolerance
```

Unknown keys, duplicate keys, missing required keys, and unparseable values are
all hard errors -- a typo in a parameter file should not silently change a box.

### Atom list tokens

The number in a token is the **1-based global index** of the atom in the
`Atoms` block, i.e. the same numbering the `BondOrders` block uses.  An element
symbol in front of it is a cross-check against the file, so a stale index copied
from another structure is caught instead of silently gridding the wrong atom.

| Token | Meaning |
|---|---|
| `B23` | atom 23, which must be boron |
| `23` | atom 23, element unchecked |
| `C28-30` | atoms 28, 29, 30, each of which must be carbon |
| `26-30` | atoms 26 through 30 (inclusive, either direction) |
| `B` | every boron atom in the file |
| `all` | every atom in the file |
| `!17`, `all !1-17` | exclusion, applied after the inclusions |

Tokens are separated by whitespace, commas, or semicolons.  Duplicates collapse
and the result is sorted by index; an empty selection is an error.

## What it computes

The native frame is the `xyz` frame the `.run` coordinates are written in.  The
box is axis aligned in a second frame built from `v1, v2, v3`, normalised to
unit vectors `u1, u2, u3` (the vectors are **not** re-orthogonalised; a
non-orthogonal triple is an error).

1. Project the selected atoms into the new frame (a pure rotation -- the frames
   share an origin): `x1 = r·u1`, `y1 = r·u2`, `z1 = r·u3`.
2. Take the extrema over the **subset**: `x1min..z1max`.
3. Lower-back-left corner `o = (x1min-pad, y1min-pad, z1min-pad)`;
   far corner `h = (x1max+pad, y1max+pad, z1max+pad)`.
4. Edge lengths `L_k = h_k - o_k` (a zero span gives `2*pad`).
5. Map the corner back to native `xyz`: `origin = o1*u1 + o2*u2 + o3*u3`
   (the inverse of an orthonormal basis is its transpose).

## Output

The box file mirrors the `GRID` block of `Examp_Densf.run`: an `ORIGIN` line,
then one line per edge with its unit direction and length.

```
# from Arwen_TS.run | atom list = B23, C26 | atoms B23 C26 | pad = 1.00000000
# BoxMaker box: origin and edge lengths in angstrom.
# Each direction row is 'ux uy uz length' with (ux, uy, uz) a unit vector.
ORIGIN  -1.00000000   -1.00000000   -1.00000000
  1.00000000    0.00000000    0.00000000    4.20954395
  0.00000000    1.00000000    0.00000000    3.85440580
  0.00000000    0.00000000    1.00000000    3.22090121
```

Default path is `<dir of .run>/<stem of .run>_box.grid`.  Numbers use a fixed
`%.8f` format and `-0.0` is normalised, so identical inputs give byte-identical
files.

## Modules

| Module | Responsibility |
|---|---|
| `runfile.py` | `Atoms` block -> `Atom(index, symbol, xyz, line)` |
| `setupfile.py` | `densfsetup` -> `Setup` |
| `atoms.py` | atom-list expression -> subset |
| `box.py` | frame construction and box fitting (pure, no I/O) |
| `report.py` | text rendering and the box file writer |
| `cli.py` | argument parsing, pipeline, exit codes |
| `elements.py` | element symbol table and case normalisation |
| `numeric.py` | `Vec3` tuples, `as_vector` / `as_tuple3` helpers |

## Tests

```bash
uv run pytest steps_ADF_to_bondalyzer/tests/ -q
```

The primary fixture is a synthetic four-atom deck written to `tmp_path`.  The
real `Arwen_TS.run` is git-ignored, so the integration tests skip when it is
absent; point `BOXMAKER_ARWEN_RUN` at a copy to run them.

## Not here yet

Grid spacing and point counts, the full `densf` script (`ADFFILE`,
`OUTPUTFILE`, `Density SCF`, ...), bohr input, and running `densf`.
