# DensfMaker

Build a [`densf`](https://www.scm.com/doc/ADF/Input/Densf.html) input script that
evaluates real-space fields on a rectangular grid covering **only a chosen
sub-region of a molecule**, starting from an ADF/AMS `.run` file.

The point is to grid a *fragment* — a reacting B–H unit, one side of a transition
state, a non-covalent contact — at fine spacing, without paying for the whole
molecule. The box can be **rotated** to line up with the fragment.

```
ADF .run  +  parameter file  ──►  DensfMaker  ──►  <job>.densf.run  ──►  densf  ──►  TAPE41 / .cub
  atoms        atoms, spacing,                        GRID + fields       fields
               pad, box orientation
```

## Where the input files live

The ADF/AMS decks (`.run`), TAPE41 files (`.t41`) and the `Arwen/` working
directory are **not stored in this repository** — `*.run` and `*.t41` are
git-ignored. The research decks live in the sibling `../Data` directory
(`../Data/run-files/` for `.run` files, relocatable with `BONDALYZER_RUN_DIR`).

Pass paths to the tools as arguments. The `Arwen/...` paths in the examples below
are the historical working location; substitute wherever your deck lives, e.g.
`../Data/run-files/Arwen_TS.run`.

For the tests: the BoxViewer/BoxMaker suite uses a synthetic deck and needs no
data. The opt-in `arwen_deck` integration tests look for `Arwen_TS.run` in
`steps_ADF_to_bondalyzer/tests/fixtures/` (the reserved location) or at
`$BOXMAKER_ARWEN_RUN`, and skip with that message when it is absent.

## Requirements

- Python 3.9+, standard library only.
- AMS/ADF with `$AMSBIN` set, only for `--validate` / `--run`. Plain script
  generation is standalone.

## Usage

Everything is configured in one editable text file.

```bash
python3 DensfMaker.py --make-config myjob.conf   # write a commented template
$EDITOR myjob.conf
python3 DensfMaker.py myjob.conf --list-atoms    # find the atom indices
python3 DensfMaker.py myjob.conf                 # generate the densf script
python3 DensfMaker.py myjob.conf --validate      # check it with the real parser
python3 DensfMaker.py myjob.conf --run           # generate and run densf
```

There are no per-setting command-line flags; the parameter file is the single
source of truth.

## The parameter file

`key = value`, one per line, `#` or `!` to comment.

```ini
runfile = Arwen_TS.run      # the ADF/AMS input to read atoms from
atomList = 26-33            # indices, ranges, elements, all, !exclusions
spacing = 0.08              # grid step; 1 value = isotropic, 3 = per axis
pad = 1.5                   # empty margin on every side
box = xyz                   # grid orientation (see below)
units = angstrom            # angstrom | bohr
fields = default            # quantities to grid
snap = no                   # yes = uniform step, AMSview-safe
flattol = 1e-6              # extent below this counts as zero
savepoints = yes            # no = omit "save" from GRID
#adffile = ...              # default: <runfile>.results/adf.rkf
#outputfile = ...           # default: <rundir>/<stem>_densf.t41
#output = ...               # default: <rundir>/<stem>_<atoms>.densf.run
#cubeout = ...              # cube files instead of a TAPE41
#auto = fine                # densf's whole-molecule grid, no box
#extend = 6.0               # EXTEND, for auto
shellvar = no               # yes = OUTPUTFILE ./$1.t41, like Examp_Densf.run
```

Relative paths are resolved against the parameter file's directory, so a `.conf`
can sit next to the job it describes.

### `atomList`

Comma-separated terms, unioned; `!` excludes. Indices are **1-based, in `Atoms`
block order** — use `--list-atoms`, because AMSview's numbering differs.

| Term | Meaning |
|---|---|
| `26` | atom 26 |
| `26-33` | atoms 26 through 33 |
| `C` | every carbon |
| `all` | every atom |
| `all,!1-17` | everything except 1–17 |

### `box` — grid orientation

The `.run` coordinates are in a lab frame xyz. `box` gives the grid frame
X1Y1Z1 as **three direction vectors expressed in xyz**, one per line:

```ini
box =
  1 1 0
 -1 1 0
  0 0 1
```

`box = xyz` (the default) means no rotation. The vectors are normalised, so
`1 1 0` and `2 2 0` are the same axis; braces and commas are optional, so
`box = {1,0,0},{0,1,0},{0,0,1}` also works, and is copy-pasteable from a densf
file.

- Vectors that are not quite perpendicular are orthogonalised by Gram-Schmidt
  and the result is reported.
- Parallel or duplicate vectors are an error — they cannot span 3-D.
- Handedness is preserved and reported, never silently flipped.

## How the box is built

With $R$ the matrix whose **rows** are the orthonormalised axes
$\hat{e}_1,\hat{e}_2,\hat{e}_3$, a point's grid coordinate is a projection,
$c_i = \hat{e}_i \cdot \mathbf{p}$. Over the selected atoms:

$$m_i = \min_a \hat{e}_i \cdot \mathbf{p}_a, \qquad M_i = \max_a \hat{e}_i \cdot \mathbf{p}_a$$

$$L_i = (M_i - m_i) + 2\,\text{pad}, \qquad \mathbf{o}_{\text{grid}} = (m_1-\text{pad},\; m_2-\text{pad},\; m_3-\text{pad})$$

densf wants the origin in the **lab** frame, and $\mathbf{p}_{\text{lab}} =
R^{\mathsf T}\mathbf{p}_{\text{grid}}$ for an orthogonal $R$:

$$\mathbf{o}_{\text{lab}} = \sum_i o_{\text{grid},i}\,\hat{e}_i$$

The `GRID` block is then $\mathbf{o}_{\text{lab}}$, the $n_i$, and the rows of
$R$ paired with the $L_i$.

### Linear and planar fragments

If the fragment has no extent along an axis — a linear molecule perpendicular to
it, or any axis of a planar group — the rule is that the box be $2\,\text{pad}$
wide with the axis centred. **This needs no special case**: set $M_i - m_i = 0$
in the formulas above and $L_i = 2\,\text{pad}$, with the axis at
$\tfrac{1}{2}(m_i + M_i)$, exactly the middle of the slab.

The only code is `flattol`: extents at or below it are snapped to *exactly* zero,
so a nominally linear fragment is centred to machine precision rather than offset
by $10^{-9}$ Å of coordinate noise. The summary marks such axes. Atoms 23 and 24
are the B and its bridging H, gridded with X1 along the B–H bond:

```
  grid frame: X1Y1Z1 (right-handed)
    X1: (  0.945083,   0.326829,  -0.000791)  length    3.230254  npoints    34  step 0.097886
    Y1: (  0.326829,  -0.945083,  -0.000000)  length    2.000000  npoints    21  step 0.100000   <- flat: centred, width = 2*pad
    Z1: ( -0.000747,  -0.000258,  -1.000000)  length    2.000000  npoints    21  step 0.100000   <- flat: centred, width = 2*pad
  padding: 1 angstrom
  center:       (0.581346, 2.055447, -0.000486)
```

Both flat widths are exactly $2\,\text{pad} = 2.0$, and the centre is the B–H
midpoint, $\tfrac{1}{2}[(0, 1.854406, 0) + (1.162692, 2.256489, -0.000973)]$ —
the bond axis sits dead centre in the slab, as required.

### `snap` and the realised step

densf places $n_i$ points along a length $L_i$, so the step is

$$h_i = \frac{L_i}{n_i - 1}$$

With the exact lengths above, the three $h_i$ differ slightly, and **AMSview
requires one step size on all three axes**. `snap = yes` grows each length to a
whole number of steps, added symmetrically about the centre, so all $h_i$ equal
the requested spacing; it costs up to one extra step per axis. `snap = no`, the
default, keeps the exact padded box and reports `uniform step: NO`.

## The `GRID` block, for the record

The syntax is easy to misread, and both common misreadings give a silently wrong
grid (AMS manual, `ADF/Input/Densf`):

```
GRID save
 x0 y0 z0              <- row 1: the ORIGIN, a corner. NOT a spacing.
 n1 n2 n3              <- row 2: number of POINTS. Intervals = n-1.
 v1x v1y v1z length1   <- rows 3-5: direction + total LENGTH. NOT a step.
 v2x v2y v2z length2
 v3x v3y v3z length3
END
```

`Examp_Densf.run` in this repo is a live instance of the trap. Its row 1
`0.0125 0.0125 0.0125` looks like a spacing and `3.0 / 2.5 / 2.0` look like
origin offsets. They are not: that grid is a 3.0×2.5×2.0 Å box with origin
(0,0,0) and steps $3.0/119 = 0.025210$, $2.5/99 = 0.025253$, $2.0/79 =
0.025316$ Å — about 0.025 Å, not 0.0125 Å. `TestReproduceExample` rebuilds it
exactly.

## Fields

`fields` takes bundles or a comma list.

| Bundle | Expands to |
|---|---|
| `default` | `Density SCF`, `KinDens SCF` |
| `bondalyzer` | density, kindens, laplacian, dengrad, denhess |
| `nci` | density, laplacian, dengrad, denhess, `NCI` |
| `ncifit` | as `nci`, fitted density |
| `sedd` | density, `SEDD`, `DualDescriptor` |
| `potentials` | density, `Potential coul scf` |
| `full` | everything above |

Individual: `density`, `fitdensity`, `fragdensity`, `orthodensity`,
`coredensity`, `kindens`, `laplacian`, `laplacianfit`, `dengrad`, `denhess`,
`coregrad`, `corehess`, `coulpot`, `nci`, `ncifit`, `sedd`, `dualdescriptor`,
`fod`.

## Example

`Arwen/arwen_propenyl.conf` (a working file, not in the repository) grids atoms
26–33 of the Arwen transition state (`snap = yes`, so the step is uniform):

```
$ python3 DensfMaker.py Arwen/arwen_propenyl.conf
wrote .../Arwen/Arwen_TS_2633.densf.run
  ADFFILE .../Arwen/Arwen_TS.results/adf.rkf
  fields: Density SCF, KinDens SCF
  selected atoms [8]: 26(C), 27(H), 28(C), 29(H), 30(C), 31(H), 32(H), 33(H)
  grid frame: xyz (right-handed)
    x: (  1.000000,   0.000000,   0.000000)  length    6.480000  npoints    82  step 0.080000
    y: (  0.000000,   1.000000,   0.000000)  length    4.800000  npoints    61  step 0.080000
    z: (  0.000000,   0.000000,   1.000000)  length    6.160000  npoints    78  step 0.080000
  padding: 1.5 angstrom
  origin (lab): (-1.983035, -2.159756, -2.492148)
  total points: 390,156
  uniform step (AMSview-safe): yes
```

The same fragment in a frame whose X1 axis is the C26→C30 bond direction, with
`snap = no` so the lengths are exactly `end - origin`:

```ini
box =
  0.867036 0.136833 0.479088
  0.155888 -0.987775 0.000000
  0.473231 0.074684 -0.877767
```

```
$ python3 DensfMaker.py bond.conf
  grid frame: X1Y1Z1 (right-handed)
    X1: (  0.867036,   0.136833,   0.479088)  length    6.205021  npoints    64  step 0.098492
    Y1: (  0.155888,  -0.987775,  -0.000000)  length    3.681478  npoints    38  step 0.099499
    Z1: (  0.473231,   0.074684,  -0.877767)  length    4.813827  npoints    50  step 0.098241
  padding: 1 angstrom
  origin (lab): (-2.878459, 1.200703, 0.905260)
  far corner:   (5.353466, -1.227200, -0.347407)
  total points: 121,600
  uniform step (AMSview-safe): NO
```

The origin and far corner are in the **lab** frame, as densf requires. The
corner's y is *below* the origin's, which is right: $\hat{e}_2$ points in $-y$,
so the box extends that way.

Vectors that are not quite perpendicular are corrected, and the tool says so on
stderr without changing the exit code:

```
DensfMaker: WARNING: box directions were not orthogonal (max |cos| = 8.518e-03);
orthogonalised by Gram-Schmidt: X1 -> (0.938822, 0.259289, 0.226678); Y1 ->
(-0.265858, 0.964011, -0.001605); Z1 -> (-0.218936, -0.058758, 0.973969)
```

and the emitted grid carries the corrected axes:

```
GRID save
  -0.4949487785  -2.5583609769  -2.6916753009
             63             38             52
 0.9388218598  0.259288893 0.2266777128   6.1002638797
 -0.2658582704  0.964010791 -0.0016046347   3.6079476958
 -0.2189358252 -0.0587576785 0.9739685004   5.0559577342
END
```

## Gotchas

- **A pre-existing `outputfile` wins.** If the TAPE41 exists, densf reads the
  grid from it and **ignores `GRID` entirely**. `--run` deletes a stale file and
  says so; a bare `densf` invocation will not warn you.
- **`cubeout` and `outputfile` are mutually exclusive** in densf; only one is
  emitted.
- **`units = bohr` converts coordinates.** `.run` atom blocks are always in Å;
  they are rescaled so `spacing`/`pad` in bohr are consistent with the box.
- **`shellvar = yes` with `--run`** has no shell to expand `$1`, so the path is
  resolved to `outputfile` first.
- **Grid cost scales as $h^{-3}$**: halving `spacing` multiplies the points by
  8. The summary prints the count for a reason.

## Tests

```bash
python3 -m unittest test_DensfMaker -v
```

100 tests, standard library only.

The central one is `test_encloses_all_atoms_random_rotations`: over 200 random
frames, every selected atom is projected onto each grid axis and checked against
the box faces. It exercises the projection, the padding and the frame→lab
back-transform together, so a sign error anywhere in the rotation fails it.

`TestAgainstRealDensf` shells out to the installed AMS `input_parser` to confirm
12 variants — oriented, bohr, auto-grid, cube, flat fragments — are accepted by
the real densf grammar, and that a bogus keyword is *rejected*, which is what
gives the check teeth. `test_oriented_grid_round_trips_through_densf` runs densf
for real on a 45° box and reads the grid back out of TAPE41 with `dmpkf`,
comparing `Start_point`, the three vectors and the point counts against the
generated input in bohr. It skips itself when `$AMSBIN` is unset.

## Inspecting a T41 geometry

`read_t41.py` prints the `Geometry/labels` and `Geometry/xyznuc` records from
an AMS/ADF `.t41` or other RKF file. It uses AMS's PLAMS `KFReader`, so run it
with AMS's Python interpreter. From a separate Terminal window, go to the
repository root and run:

```bash
cd /path/to/BondalyzerParaview
"$AMSBIN/amspython" steps_ADF_to_bondalyzer/read_t41.py \
  /path/to/Arwen.t41
```

The output lists the atom labels and then every `xyznuc` triple in file order.
Coordinates are displayed as stored in the RKF file, without unit conversion.
When the file contains a `Grid` section, the report also shows `Start_point`
(the first grid point), point counts, and each grid-box side length. Side
lengths are computed from the grid step-vector magnitude times the number of
intervals (`point count - 1`), and are reported in the stored units.
For `Arwen.t41`, `Geometry/unit of length` is `1.0` and these values are in
Bohr.
For another file, replace the final argument with its path. If your terminal
does not have `AMSBIN` set, initialize the AMS environment first, or invoke the
`amspython` executable using its full path. The reader does not modify the
input file.

Add `--json` to get the same records as one JSON object, which is the form
BoxViewer's T41 bridge reads:

```bash
"$AMSBIN/amspython" steps_ADF_to_bondalyzer/read_t41.py --json \
  /path/to/Arwen.t41
```

```json
{"grid": {"origin": [0.0567, 0.0567, 0.0567], "point_counts": [271, 256, 109],
          "side_lengths": [15.3635, 14.5131, 6.1794], "step_vectors": ["..."]},
 "labels": ["C", "..."], "nnuc": 33, "source": "...", "unit_of_length": 1.0,
 "xyznuc": [-5.27, 2.72, -0.03, "..."]}
```

The reader can also be called from Python running inside the AMS environment:

```python
from steps_ADF_to_bondalyzer.read_t41 import read_geometry

geometry = read_geometry("molecule.t41")
print(geometry.labels)
print(geometry.xyznuc)
```

Focused tests:

```bash
uv run pytest steps_ADF_to_bondalyzer/tests/test_t41_reader.py -q
```
