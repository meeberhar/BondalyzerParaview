"""The whole molecule a Bondalyzer ``.plt`` describes, as a ball-and-stick model.

The sphere viewer analyses ONE atom, but the ``.plt`` describes the whole
molecule that atom belongs to, and the header states which atoms the analysis
reached (see :mod:`atom_inventory`). The viewer's molecule inset -- the
upper-right reference view that shows how a wedge is oriented in the molecule
-- needs exactly three things, and all three are in the file:

``ZoneType="Atoms"`` zones
    One per element (``"Atoms (C)"``), scatter zones whose X/Y/Z variables are
    the atom coordinates. ``Aux AtomType`` names the element, ``Aux AtomColor``
    carries the CPK colour Tecplot draws it with. Verified on ``arwen.plt``:
    the rows of one element zone are that element's atoms in ASCENDING
    ATOM-NUMBER order (33/33 ``InferredBonds`` zones have endpoints that match
    this reading exactly).

``ZoneType="InferredBonds"`` zones
    One per bond; the endpoints are encoded in the zone NAME
    (``"C9-H28"``, ``"C9-C10"``), and weak contacts carry a ``" (vdW)"``
    suffix (``"C10-C11 (vdW)"``). The zone data is a 3-point polyline; the
    name is authoritative and free, so the data is never read.

``ZoneType="AtomSphereData"`` zones
    The analysed subset (``atom_inventory``), with ``Aux AtomNumber``. The
    sphere mesh is centred on the nucleus, so the zone's centroid pins the
    atom's position -- the anchor that maps an ``AtomNumber`` onto an
    ``Atoms``-zone row when the bond names do not cover every atom.

Reading is deliberately **streaming with seeks**: the data section is a
sequential stream, so the reader walks the zone data headers and ``seek``s
PAST every zone it does not want. On ``arwen.plt`` (854 MB, 880 zones) the
inset read touches the three Atoms zones, the 33 bond names (header-only),
and the six small sphere zones; the basin data is skipped by arithmetic,
never read.

Atom numbering: the file gives no explicit number per ``Atoms`` row, so
:func:`assign_atom_numbers` derives it -- bond names first (their referenced
numbers per element must form a contiguous run matching the row count), then
analysed-atom centroids as anchors, then a sequential fallback. The result is
the numbering the bond names imply, which is the numbering the viewer's atom
selector and the sphere zones use.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Molecule",
    "MoleculeAtom",
    "MoleculeBond",
    "assign_atom_numbers",
    "parse_bond_name",
    "read_molecule",
]

#: Tecplot auxiliary key naming the zone's role.
AUX_ZONE_TYPE = "ZoneType"

#: ``Aux ZoneType`` value of the per-element coordinate zones.
ATOMS_ZONE_TYPE = "Atoms"

#: ``Aux ZoneType`` value of the per-bond zones.
BONDS_ZONE_TYPE = "InferredBonds"

#: ``Aux ZoneType`` value of the analysed-atom sphere zones.
SPHERE_ZONE_TYPE = "AtomSphereData"

#: Suffix marking an ``InferredBonds`` zone as a weak contact, not a bond.
VDW_SUFFIX = " (vdW)"

#: Tecplot data-section marker (float32 357.0), written at the header's end.
DATA_SECTION_MARKER = 357.0

#: Tecplot zone-data marker (float32 299.0), written before each zone's data.
ZONE_DATA_MARKER = 299.0

#: Tecplot variable format codes to (numpy dtype suffix, item size).
_FORMAT_DTYPES: dict[int, tuple[str, int]] = {
    1: ("f4", 4),
    2: ("f8", 8),
    3: ("i4", 4),
    4: ("i2", 2),
    5: ("u1", 1),
}

#: Nodes per element for the connectivity-bearing FE zone types.
_NODES_PER_ELEMENT: dict[str, int] = {
    "FELINESEG": 2,
    "FETRIANGLE": 3,
    "FEQUADRILATERAL": 4,
    "FETETRAHEDRON": 4,
    "FEBRICK": 8,
}

#: Bond zone names look like ``"C9-H28"``: element symbol + number, twice.
_BOND_NAME_RE = re.compile(r"^([A-Z][a-z]?)(\d+)-([A-Z][a-z]?)(\d+)$")


@dataclass(frozen=True)
class MoleculeAtom:
    """One atom of the molecule.

    Attributes:
        atom_number: 1-based molecule-wide number (the numbering the bond
            names and the sphere zones use).
        symbol: Element symbol from ``Aux AtomType`` (e.g. ``"C"``).
        element_number: Atomic number from ``Aux AtomElementNumber``; ``0``
            when the zone does not declare one.
        position: Nucleus position, world units (Angstrom).
        color_hex: Tecplot's CPK colour, e.g. ``"#909090"``; ``""`` when the
            zone omits it.
        analyzed: True when the analysis reached this atom (it has an
            ``AtomSphereData`` zone), i.e. the sphere viewer can work on it.
    """

    atom_number: int
    symbol: str
    element_number: int
    position: NDArray[np.float64]
    color_hex: str
    analyzed: bool

    @property
    def label(self) -> str:
        """Display label, e.g. ``"C10"``."""
        return f"{self.symbol}{self.atom_number}"


@dataclass(frozen=True)
class MoleculeBond:
    """One inferred bond between two atoms of the molecule.

    Attributes:
        i: Atom number of the first endpoint.
        j: Atom number of the second endpoint.
        covalent: False for weak contacts (the ``" (vdW)"`` zones).
    """

    i: int
    j: int
    covalent: bool


@dataclass(frozen=True)
class Molecule:
    """The molecule: its atoms, its bonds, and cheap lookups over both.

    Attributes:
        atoms: All atoms, ordered by element zone then atom number.
        bonds: All inferred bonds, covalent and weak.
    """

    atoms: tuple[MoleculeAtom, ...] = ()
    bonds: tuple[MoleculeBond, ...] = ()

    @property
    def n_atoms(self) -> int:
        """Number of atoms."""
        return len(self.atoms)

    @property
    def analyzed_atoms(self) -> tuple[MoleculeAtom, ...]:
        """The atoms the analysis reached, in molecule order."""
        return tuple(a for a in self.atoms if a.analyzed)

    def by_number(self) -> dict[int, MoleculeAtom]:
        """``{atom_number: atom}`` for O(1) lookup by number."""
        return {a.atom_number: a for a in self.atoms}

    def center(self) -> NDArray[np.float64]:
        """Centroid of all atoms; the inset's fallback pivot (no current atom).

        Returns:
            ``(3,)`` array; the origin when the molecule is empty.
        """
        if not self.atoms:
            return np.zeros(3, dtype=np.float64)
        pts = np.stack([a.position for a in self.atoms])
        return pts.mean(axis=0)

    def radius(self) -> float:
        """Largest distance from :meth:`center` to an atom.

        Returns:
            The radius in world units; ``0.0`` for an empty molecule.
        """
        if not self.atoms:
            return 0.0
        c = self.center()
        return float(max(float(np.linalg.norm(a.position - c)) for a in self.atoms))


def parse_bond_name(name: str) -> tuple[int, int, bool] | None:
    """Decode an ``InferredBonds`` zone name into its endpoints.

    Args:
        name: Zone name, e.g. ``"C9-H28"`` or ``"C10-C11 (vdW)"``.

    Returns:
        ``(i, j, covalent)`` atom numbers (element prefixes are ignored --
        the numbers are molecule-wide), with ``covalent=False`` for the
        ``" (vdW)"`` suffix; ``None`` when the name is not a bond name.
    """
    core = name
    covalent = True
    if core.endswith(VDW_SUFFIX):
        core = core[: -len(VDW_SUFFIX)]
        covalent = False
    match = _BOND_NAME_RE.match(core.strip())
    if match is None:
        return None
    return int(match.group(2)), int(match.group(4)), covalent


def assign_atom_numbers(
    rows_by_element: dict[str, int],
    bond_refs: dict[str, set[int]],
    anchors: dict[str, dict[int, NDArray[np.float64]]],
    positions_by_element: dict[str, NDArray[np.float64]],
) -> dict[str, list[int]]:
    """Derive the atom number of every ``Atoms``-zone row, per element.

    Rows of one element zone are that element's atoms in ascending number
    order (verified against the bond endpoints), so the task is to find the
    FIRST number of each element. Three rules, in order:

    1. **Bond names**: the numbers the bonds reference for the element must
       form a contiguous run whose length equals the row count -- the run
       starts at the first number. (On arwen every atom is bonded, so this
       settles all three elements.)
    2. **Analysed anchors**: an ``AtomSphereData`` zone names its atom and its
       centroid is the nucleus; the row nearest each anchor takes its number,
       and the run is extended by contiguity to cover the remaining rows.
    3. **Sequential fallback**: rows number ``1..k`` within the element. The
       inset still draws; only cross-referencing by number (bonds, selection)
       degrades, and bonds whose endpoints fall outside the assigned numbers
       are dropped by the caller.

    Args:
        rows_by_element: ``{symbol: row count}`` from the Atoms zones.
        bond_refs: ``{symbol: atom numbers referenced by bond names}``.
        anchors: ``{symbol: {atom_number: nucleus position}}`` from sphere
            zone centroids.
        positions_by_element: ``{symbol: (k, 3) positions}`` from the Atoms
            zones, in row order.

    Returns:
        ``{symbol: [number per row, in row order]}``.
    """
    out: dict[str, list[int]] = {}
    for symbol, count in rows_by_element.items():
        refs = sorted(bond_refs.get(symbol, ()))
        if refs and refs[-1] - refs[0] + 1 == count:
            out[symbol] = list(range(refs[0], refs[0] + count))
            continue
        anchor_map = anchors.get(symbol, {})
        pos = positions_by_element.get(symbol)
        numbers: list[int | None] = [None] * count
        if anchor_map and pos is not None and len(pos) == count:
            for number, nucleus in anchor_map.items():
                row = int(np.argmin(np.linalg.norm(pos - np.asarray(nucleus), axis=1)))
                numbers[row] = number
            anchored = [(r, n) for r, n in enumerate(numbers) if n is not None]
            if anchored:
                # Extend by contiguity: row r takes anchor_n + (r - anchor_r).
                base_row, base_num = anchored[0]
                numbers = [
                    n if n is not None else base_num + (r - base_row)
                    for r, n in enumerate(numbers)
                ]
        if all(n is None for n in numbers):
            out[symbol] = list(range(1, count + 1))
        else:
            out[symbol] = [int(n) if n is not None else 0 for n in numbers]
    return out


def _zone_n_points(zone_info: dict[str, Any]) -> int:
    """Number of points in one zone, from its parsed header.

    Args:
        zone_info: Parsed zone header.

    Returns:
        The point count (ORDERED: ``i*j*k``; FE: ``imax`` nodes).
    """
    if zone_info["zone_type"] == "ORDERED":
        return int(zone_info["imax"]) * int(zone_info["jmax"]) * int(zone_info["kmax"])
    return int(zone_info["imax"])


def _read_zone_header(
    handle: Any, var_names: list[str], endian: str
) -> tuple[list[int], list[int], list[int], int]:
    """Read one zone's data header, positioned at its 299.0 marker.

    Consumes the marker, the per-variable formats, the passive/sharing flags,
    the connectivity-sharing flag, and the min/max pairs, leaving the stream
    at the first payload value.

    Args:
        handle: Binary file at the zone's 299.0 marker.
        var_names: Dataset variable names.
        endian: ``"<"`` or ``">"``.

    Returns:
        ``(formats, passive_flags, sharing_flags, conn_share)``.

    Raises:
        ValueError: The 299.0 marker is missing (stream desynchronised).
    """
    start = handle.tell()
    marker = struct.unpack(f"{endian}f", handle.read(4))[0]
    if abs(marker - ZONE_DATA_MARKER) > 1e-4:
        handle.seek(start)
        raise ValueError(f"Zone data marker is {marker}, expected 299.0")
    n = len(var_names)
    fmts = [struct.unpack(f"{endian}i", handle.read(4))[0] for _ in range(n)]
    has_passive = struct.unpack(f"{endian}i", handle.read(4))[0]
    passive = (
        [struct.unpack(f"{endian}i", handle.read(4))[0] for _ in range(n)]
        if has_passive
        else [0] * n
    )
    has_sharing = struct.unpack(f"{endian}i", handle.read(4))[0]
    sharing = (
        [struct.unpack(f"{endian}i", handle.read(4))[0] for _ in range(n)]
        if has_sharing
        else [0] * n
    )
    conn_share = struct.unpack(f"{endian}i", handle.read(4))[0]
    for i in range(n):
        if sharing[i] == 0:
            handle.read(16)  # min/max float64 pair
    return fmts, passive, sharing, conn_share


def _zone_data_size(
    handle: Any, zone_info: dict[str, Any], num_vars: int, endian: str
) -> int:
    """Byte size of one zone's data block, positioned AT its data marker.

    Reads the block's small integer header and computes the payload sizes, so
    the caller can ``seek`` past zones it does not want. Mirrors the layout
    ``plt_gba_to_vtm.parse_zone_data`` consumes. The stream is left where it
    was found (at the marker).

    Args:
        handle: Binary file positioned at the zone's 299.0 marker.
        zone_info: Parsed zone header.
        num_vars: Number of dataset variables.
        endian: ``"<"`` or ``">"``.

    Returns:
        Total bytes of the data block, marker included.

    Raises:
        ValueError: The 299.0 marker is missing (stream desynchronised).
    """
    start = handle.tell()
    fmts, passive, sharing, conn_share = _read_zone_header(
        handle, [""] * num_vars, endian
    )
    # The header read consumed the marker, flags, AND the min/max pairs, so
    # the tell-difference already includes them; only the payloads are added.
    size: int = handle.tell() - start
    n_points = _zone_n_points(zone_info)
    for i in range(num_vars):
        if passive[i] != 0 or sharing[i] != 0:
            continue
        _, itemsize = _FORMAT_DTYPES.get(fmts[i], ("f4", 4))
        size += n_points * itemsize
    nodes = _NODES_PER_ELEMENT.get(str(zone_info["zone_type"]), 0)
    if nodes and conn_share <= 0:
        size += int(zone_info["jmax"]) * nodes * 4
    handle.seek(start)
    return size


def _read_atoms_zone(
    handle: Any, zone_info: dict[str, Any], var_names: list[str], endian: str
) -> NDArray[np.float64]:
    """Read the ``(n, 3)`` coordinates of one Atoms zone, at its marker.

    Args:
        handle: Binary file at the zone's 299.0 marker.
        zone_info: Parsed zone header.
        var_names: Dataset variable names; ``X``/``Y``/``Z`` are read.
        endian: ``"<"`` or ``">"``.

    Returns:
        The coordinates as ``(n_points, 3)`` float64.

    Raises:
        ValueError: The marker is missing, or X/Y/Z are absent.
    """
    fmts, passive, sharing, _conn = _read_zone_header(handle, var_names, endian)
    n_points = _zone_n_points(zone_info)
    coords: dict[str, NDArray[np.float64]] = {}
    for i, vname in enumerate(var_names):
        if passive[i] != 0 or sharing[i] != 0:
            continue
        dt_str, itemsize = _FORMAT_DTYPES.get(fmts[i], ("f4", 4))
        if vname in ("X", "Y", "Z"):
            arr = np.fromfile(
                handle, dtype=np.dtype(f"{endian}{dt_str}"), count=n_points
            )
            coords[vname] = np.asarray(arr, dtype=np.float64)
        else:
            handle.seek(n_points * itemsize, 1)
    missing = {"X", "Y", "Z"} - set(coords)
    if missing:
        raise ValueError(f"Atoms zone lacks coordinate variables: {sorted(missing)}")
    return np.stack([coords["X"], coords["Y"], coords["Z"]], axis=1)


def _read_sphere_centroid(
    handle: Any, zone_info: dict[str, Any], var_names: list[str], endian: str
) -> NDArray[np.float64]:
    """The centroid of one AtomSphereData zone: its atom's nucleus position.

    The sphere mesh is centred on the nucleus, so the mean of its points is
    the nucleus to mesh resolution. Only X/Y/Z are read; the density
    variables are skipped by seek arithmetic.

    Args:
        handle: Binary file at the zone's 299.0 marker.
        zone_info: Parsed zone header.
        var_names: Dataset variable names.
        endian: ``"<"`` or ``">"``.

    Returns:
        The ``(3,)`` centroid.

    Raises:
        ValueError: The marker is missing, or X/Y/Z are absent.
    """
    fmts, passive, sharing, conn_share = _read_zone_header(handle, var_names, endian)
    n_points = _zone_n_points(zone_info)
    sums = np.zeros(3, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    for i, vname in enumerate(var_names):
        if passive[i] != 0 or sharing[i] != 0:
            continue
        dt_str, itemsize = _FORMAT_DTYPES.get(fmts[i], ("f4", 4))
        if vname in ("X", "Y", "Z"):
            arr = np.fromfile(
                handle, dtype=np.dtype(f"{endian}{dt_str}"), count=n_points
            )
            axis = ord(vname) - ord("X")
            sums[axis] += float(np.asarray(arr, dtype=np.float64).sum())
            counts[axis] = n_points
        else:
            handle.seek(n_points * itemsize, 1)
    nodes = _NODES_PER_ELEMENT.get(str(zone_info["zone_type"]), 0)
    if nodes and conn_share <= 0:
        handle.seek(int(zone_info["jmax"]) * nodes * 4, 1)
    if np.any(counts == 0):
        raise ValueError("Sphere zone lacks coordinate variables")
    return sums / counts


def read_molecule(plt_path: str) -> Molecule:
    """Read the molecule (atoms, bonds, analysed flags) from a ``.plt``.

    Streams the data section with seeks: only the Atoms zones, the bond zone
    NAMES (from the headers), and the small AtomSphereData centroids are read;
    every other zone's bytes are skipped by size arithmetic.

    Args:
        plt_path: Path to the Tecplot binary ``.plt``.

    Returns:
        The :class:`Molecule`. A file with no Atoms zones yields an empty
        molecule (the inset then has nothing to draw, which is the truth).

    Raises:
        FileNotFoundError: If ``plt_path`` does not exist.
        ValueError: If the file is not a Tecplot binary file.
        RuntimeError: If the data-section marker is missing.
    """
    abs_plt = os.path.abspath(plt_path)
    if not os.path.exists(abs_plt):
        raise FileNotFoundError(f"PLT file not found: {abs_plt}")

    # Lazy import: the converter module pulls in VTK at import time.
    from BondalyzerParaView.plt_gba_to_vtm import parse_tecplot_header

    with open(abs_plt, "rb") as handle:
        magic = handle.read(8)
        if not magic.startswith(b"#!TDV"):
            raise ValueError(f"Not a valid Tecplot binary file (Magic: {magic!r})")
        endian = "<" if struct.unpack("<I", handle.read(4))[0] == 1 else ">"
        _, var_names, zones, _, _ = parse_tecplot_header(handle, endian)

        # The 357.0 marker sits at the header's end; search a window around
        # the parser's stop position (it consumes the marker on some files,
        # stops before it on others).
        header_end = handle.tell()
        window_start = max(0, header_end - 64)
        handle.seek(window_start)
        window = handle.read(128)
        at = window.find(struct.pack(f"{endian}f", DATA_SECTION_MARKER))
        if at == -1:
            raise RuntimeError("Could not find data section marker (357.0) in file.")
        handle.seek(window_start + at + 4)

        positions: dict[str, NDArray[np.float64]] = {}
        aux_by_element: dict[str, dict[str, Any]] = {}
        anchors: dict[str, dict[int, NDArray[np.float64]]] = {}
        bond_names: list[str] = []
        for zone in zones:
            aux = zone.get("aux", {})
            ztype = aux.get(AUX_ZONE_TYPE, "")
            if ztype == ATOMS_ZONE_TYPE:
                symbol = str(aux.get("AtomType", "?"))
                positions[symbol] = _read_atoms_zone(handle, zone, var_names, endian)
                aux_by_element[symbol] = aux
            elif ztype == BONDS_ZONE_TYPE:
                bond_names.append(str(zone.get("name", "")))
                handle.seek(_zone_data_size(handle, zone, len(var_names), endian), 1)
            elif ztype == SPHERE_ZONE_TYPE:
                number = int(str(aux.get("AtomNumber", "0")).strip() or 0)
                symbol = str(aux.get("AtomType", "?"))
                if number > 0:
                    anchors.setdefault(symbol, {})[number] = _read_sphere_centroid(
                        handle, zone, var_names, endian
                    )
                else:
                    handle.seek(
                        _zone_data_size(handle, zone, len(var_names), endian), 1
                    )
            else:
                handle.seek(_zone_data_size(handle, zone, len(var_names), endian), 1)

    rows_by_element = {s: len(p) for s, p in positions.items()}
    bonds: list[MoleculeBond] = []
    bond_refs: dict[str, set[int]] = {}
    for name in bond_names:
        parsed = parse_bond_name(name)
        if parsed is None:
            continue
        bonds.append(MoleculeBond(i=parsed[0], j=parsed[1], covalent=parsed[2]))
        core = name.removesuffix(VDW_SUFFIX)
        match = _BOND_NAME_RE.match(core.strip())
        if match is not None:
            bond_refs.setdefault(match.group(1), set()).add(int(match.group(2)))
            bond_refs.setdefault(match.group(3), set()).add(int(match.group(4)))

    numbers = assign_atom_numbers(rows_by_element, bond_refs, anchors, positions)

    analyzed_numbers = {n for by_symbol in anchors.values() for n in by_symbol}
    atoms: list[MoleculeAtom] = []
    for symbol, pos in positions.items():
        aux = aux_by_element.get(symbol, {})
        element_number = int(str(aux.get("AtomElementNumber", "0")).strip() or 0)
        color_hex = str(aux.get("AtomColor", "") or "")
        for row, number in enumerate(numbers.get(symbol, [])):
            atoms.append(
                MoleculeAtom(
                    atom_number=number,
                    symbol=symbol,
                    element_number=element_number,
                    position=pos[row],
                    color_hex=color_hex,
                    analyzed=number in analyzed_numbers,
                )
            )

    known = {a.atom_number for a in atoms}
    kept_bonds = tuple(b for b in bonds if b.i in known and b.j in known)
    return Molecule(atoms=tuple(atoms), bonds=kept_bonds)
