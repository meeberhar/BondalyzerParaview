"""Build viewer inputs from a TAPE41: geometry, mesh box, and bonds.

The Bondalyzer-selection stage works **only** with the coordinates stored in
the ``.t41`` file, and atoms are identified by their position in that file
(``Geometry/labels`` order), never by a ``.run`` deck index.  A TAPE41 lists
nuclei in its own order -- on Arwen all C, then all H, then B -- so the
``.t41`` numbering is its own and must not be confused with the deck's.

The mesh is read from the file's own ``Grid`` records, so the box shown here is
the box ``densf`` actually sampled.  It is **not** a fit to the atoms: the mesh
covers a sub-region of the molecule (on Arwen only 4 of 33 atoms lie inside
it), which is exactly why clicking atoms in this stage must never refit it.
"""

from __future__ import annotations

import math
from typing import Final

from boxmaker.box import Box, make_frame
from boxmaker.elements import normalise_element
from boxmaker.numeric import as_tuple3, as_vector
from boxmaker.runfile import ANGSTROM_PER_BOHR, Atom, RunfileGeometry

from boxviewer.bonds import detect_bonds
from boxviewer.t41_bridge import T41Atoms, T41BridgeError, T41Grid

__all__ = [
    "t41_atoms_inside_box",
    "t41_bonds",
    "t41_box",
    "t41_coordinates_angstrom",
    "t41_geometry",
]

#: ``Geometry/unit of length`` value that means the file is already in Angstrom.
BOHR_IN_ANGSTROM: Final[float] = ANGSTROM_PER_BOHR

#: Tolerance for recognising an Angstrom-stored file, absolute.
_UNIT_MATCH_ABS: Final[float] = 1e-9


def _unit_scale(atoms: T41Atoms) -> float:
    """Return the factor that turns stored coordinate values into Angstrom.

    A TAPE41 normally stores ``unit of length = 1.0``, meaning the stored unit
    is the Bohr, so the scale is ``unit_of_length * ANGSTROM_PER_BOHR``.  A
    file that stores the Bohr itself as its unit is already in Angstrom.

    Raises:
        T41BridgeError: If the recorded unit is missing a value or not positive.
    """
    unit = 1.0 if atoms.unit_of_length is None else float(atoms.unit_of_length)
    if not math.isfinite(unit) or unit <= 0.0:
        raise T41BridgeError(
            f"{atoms.source}: unit of length must be positive, got {unit:g}"
        )
    if abs(unit - BOHR_IN_ANGSTROM) <= _UNIT_MATCH_ABS:
        return 1.0
    return unit * ANGSTROM_PER_BOHR


def t41_coordinates_angstrom(atoms: T41Atoms) -> tuple[tuple[float, float, float], ...]:
    """Return the TAPE41 nuclear positions as Angstrom triples.

    Args:
        atoms: Geometry read from a TAPE41/RKF file.

    Returns:
        One ``(x, y, z)`` tuple per atom, in TAPE41 file order.

    Raises:
        T41BridgeError: If the coordinate count is not three per atom, a value
            is not finite, or the recorded unit of length is unusable.
    """
    if len(atoms.xyznuc) != 3 * len(atoms.labels):
        raise T41BridgeError(
            f"{atoms.source}: {len(atoms.xyznuc)} coordinate values for "
            f"{len(atoms.labels)} labels"
        )
    if any(not math.isfinite(value) for value in atoms.xyznuc):
        raise T41BridgeError(f"{atoms.source}: a coordinate value is not finite")

    scale = _unit_scale(atoms)
    return tuple(
        (
            atoms.xyznuc[3 * i] * scale,
            atoms.xyznuc[3 * i + 1] * scale,
            atoms.xyznuc[3 * i + 2] * scale,
        )
        for i in range(len(atoms.labels))
    )


def _symbol(label: str, index: int, source: object) -> str:
    """Return the canonical element symbol for one TAPE41 label.

    Raises:
        T41BridgeError: If the label is not a known element.
    """
    symbol = normalise_element(label)
    if symbol is None:
        raise T41BridgeError(f"{source}: atom {index} has unrecognised label {label!r}")
    return symbol


def t41_geometry(atoms: T41Atoms) -> RunfileGeometry:
    """Express a TAPE41 geometry in the viewer's ``RunfileGeometry`` form.

    Atom indices are the TAPE41's own 1-based order, so a label such as ``B33``
    means the 33rd nucleus in the file.  Coordinates are converted to Angstrom,
    which is the unit the scene, the box maths, and the covalent radii use.

    Args:
        atoms: Geometry read from a TAPE41/RKF file.

    Returns:
        A geometry whose ``source`` is the TAPE41 path.

    Raises:
        T41BridgeError: If a label is not a known element, or the coordinates
            or unit of length are unusable.
    """
    coordinates = t41_coordinates_angstrom(atoms)
    return RunfileGeometry(
        atoms=tuple(
            Atom(
                index=index,
                symbol=_symbol(label, index, atoms.source),
                xyz=xyz,
                line=0,
            )
            for index, (label, xyz) in enumerate(
                zip(atoms.labels, coordinates, strict=True), start=1
            )
        ),
        units="Angstrom",
        source=atoms.source,
    )


def t41_box(atoms: T41Atoms) -> Box:
    """Return the mesh box stored in the TAPE41's ``Grid`` section.

    The box is the grid ``densf`` sampled: origin at ``Start_point``, edge
    lengths from the step vectors and point counts.  It is returned in Angstrom
    and is **not** fitted to the atoms.

    Args:
        atoms: Geometry read from a TAPE41 that carries a ``Grid`` section.

    Returns:
        The mesh :class:`~boxmaker.box.Box`, with ``pad`` zero and
        ``atom_indices`` listing the atoms it encloses.

    Raises:
        T41BridgeError: If the file has no grid, its vectors are not
            orthogonal, or its coordinates/unit are unusable.
    """
    grid = atoms.grid
    if grid is None:
        raise T41BridgeError(
            f"{atoms.source}: file has no Grid section, so the mesh box is unknown"
        )

    scale = _unit_scale(atoms)
    frame = make_frame(*grid.step_vectors)
    origin = as_tuple3(tuple(component * scale for component in grid.origin))
    lengths = as_tuple3(tuple(length * scale for length in grid.side_lengths))
    origin_local = as_tuple3(frame.to_frame(origin)[0])
    far_local = as_tuple3(as_vector(origin_local) + as_vector(lengths))

    return Box(
        origin=origin,
        lengths=lengths,
        frame=frame,
        origin_local=origin_local,
        far_local=far_local,
        local_min=origin_local,
        local_max=far_local,
        pad=0.0,
        atom_indices=t41_atoms_inside_box(atoms, grid),
    )


def t41_atoms_inside_box(atoms: T41Atoms, grid: T41Grid) -> tuple[int, ...]:
    """Return the 1-based TAPE41 indices of the atoms the mesh encloses.

    The mesh is normally a sub-region of the molecule, so this is typically far
    smaller than the atom count; the viewer reports it so that is visible
    rather than mysterious.

    Args:
        atoms: Geometry read from a TAPE41/RKF file.
        grid: The mesh to test against.

    Returns:
        Matching indices, ascending.

    Raises:
        T41BridgeError: If the coordinates or unit of length are unusable.
    """
    scale = _unit_scale(atoms)
    low = tuple(component * scale for component in grid.origin)
    high = tuple(
        (grid.origin[axis] + grid.side_lengths[axis]) * scale for axis in range(3)
    )
    inside: list[int] = []
    for index, xyz in enumerate(t41_coordinates_angstrom(atoms), start=1):
        if all(low[axis] - 1e-9 <= xyz[axis] <= high[axis] + 1e-9 for axis in range(3)):
            inside.append(index)
    return tuple(inside)


def t41_bonds(geometry: RunfileGeometry) -> list[tuple[int, int]]:
    """Return bonds inferred from geometry for a TAPE41-derived molecule.

    A TAPE41 carries no ``BondOrders`` block, so connectivity comes from the
    covalent-radius distance rule in :func:`boxviewer.bonds.detect_bonds`.

    Args:
        geometry: Geometry built by :func:`t41_geometry`.

    Returns:
        ``(i, j)`` index pairs with ``i < j``, sorted.
    """
    return detect_bonds(geometry.atoms)
