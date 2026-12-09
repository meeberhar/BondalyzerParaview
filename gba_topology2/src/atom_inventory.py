"""Which atoms a Tecplot ``.plt`` file actually carries data for.

A Bondalyzer ``.plt`` describes the *whole* molecule and the *analysed subset*.
The molecule is easy to count -- ``ZoneType="Atoms"`` zones grouped by element,
and a ``nuclear_cp`` zone whose ``NumCriticalPoints`` equals the atom count --
but only the atoms the analysis reached get a ``ZoneType="AtomSphereData"``
zone, and that is the only set the sphere viewer can work on.

The two sets are not the same size, and the viewer used to behave as if they
were. ``sphere_viewer`` took an atom number (defaulting to the literal ``1``)
and searched for a matching sphere zone; on ``arwen.plt`` -- 33 atoms, 6 of them
analysed (4, 8, 9, 10, 26, 33) -- atom 1 is a carbon that was never analysed, so
the search came up empty and the viewer died with

    RuntimeError: Could not find AtomSphereData for Atom #1 in .../arwen.plt

Single-atom datasets hid the defect: ``Pd_06_10k_rotated_system.plt`` has exactly
one sphere zone and its atom happens to be numbered 1, so the default matched by
luck. The fix is to ask the file what it has *before* picking an atom, which is
what this module does.

Discovery is deliberately **header-only**. It reads the Tecplot header via
``parse_tecplot_header`` and stops, because the alternative
(``extract_gba_zones_from_plt``) parses the data of every zone: on ``arwen.plt``
that is a 2.1 GB read dominated by 421 basin-sphere and 411 basin-surface zones,
for information the header already states. Keeping this module free of VTK also
keeps it importable from a CLI that only wants to list atoms.

A zone whose ``Aux AtomNumber`` is missing or unparsable is **skipped**, never
read as atom 1. The legacy behaviour coerced such a zone to atom 1, which
analysed an unidentified sphere as if it were the first atom of the molecule.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AnalyzedAtom",
    "analyzed_atom_numbers",
    "atoms_from_zone_headers",
    "describe_analyzed_atoms",
    "discover_analyzed_atoms",
    "format_atom_table",
    "read_plt_zone_headers",
]

#: Tecplot auxiliary key naming the atom a zone belongs to.
AUX_ATOM_NUMBER = "AtomNumber"

#: Tecplot auxiliary key naming the zone's role; sphere zones carry this value.
AUX_ZONE_TYPE = "ZoneType"

#: Value of ``Aux ZoneType`` on the zones that hold an atom's sphere data.
ATOM_SPHERE_ZONE_TYPE = "AtomSphereData"


@dataclass(frozen=True)
class AnalyzedAtom:
    """One atom the analysis reached, as declared by its sphere zone header.

    Attributes:
        atom_number: The atom's 1-based number from ``Aux AtomNumber``.
        atom_symbol: Element symbol from ``Aux AtomType`` (e.g. ``"C"``).
        element_number: Atomic number from ``Aux AtomElementNumber``; ``0`` when
            the zone does not declare one.
        zone_name: Tecplot zone name, e.g. ``"C 4 Sphere"``.
        sphere_radius: ``Aux SphereRadius`` in Angstrom, or ``None`` when the
            zone omits it or stores a non-positive/unparsable value.
    """

    atom_number: int
    atom_symbol: str
    element_number: int
    zone_name: str
    sphere_radius: float | None

    @property
    def label(self) -> str:
        """Return the short display label, e.g. ``"C4"``.

        Returns:
            The element symbol immediately followed by the atom number.
        """
        return f"{self.atom_symbol}{self.atom_number}"


def _parse_radius(aux: dict[str, Any]) -> float | None:
    """Read a strictly positive sphere radius from a zone's auxiliary metadata.

    Args:
        aux: Zone auxiliary key/value map from the Tecplot header.

    Returns:
        The radius in Angstrom, or ``None`` when absent, unparsable, or not
        strictly positive.
    """
    raw = aux.get("SphereRadius")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0.0 else None


def _parse_element_number(aux: dict[str, Any]) -> int:
    """Read the atomic number from a zone's auxiliary metadata.

    Args:
        aux: Zone auxiliary key/value map from the Tecplot header.

    Returns:
        The atomic number, or ``0`` when absent or unparsable.
    """
    try:
        return int(str(aux.get("AtomElementNumber", "")).strip() or 0)
    except (TypeError, ValueError):
        return 0


def read_plt_zone_headers(plt_path: str) -> list[dict[str, Any]]:
    """Parse the zone headers of a Tecplot binary ``.plt`` without reading data.

    Args:
        plt_path: Path to the ``.plt`` file.

    Returns:
        One header dictionary per zone, in file order. Each carries at least
        ``name`` and the ``aux`` key/value map.

    Raises:
        FileNotFoundError: If ``plt_path`` does not exist.
        ValueError: If the file is not a Tecplot binary file.
        RuntimeError: If the header has no data-section marker.
    """
    abs_plt = os.path.abspath(plt_path)
    if not os.path.exists(abs_plt):
        raise FileNotFoundError(f"PLT file not found: {abs_plt}")

    # Imported lazily: the converter module pulls in VTK at import time, and a
    # caller that only wants the atom list should not pay for it.
    from BondalyzerParaView.plt_gba_to_vtm import parse_tecplot_header

    with open(abs_plt, "rb") as handle:
        magic = handle.read(8)
        if not magic.startswith(b"#!TDV"):
            raise ValueError(f"Not a valid Tecplot binary file (Magic: {magic!r})")
        endian = "<" if struct.unpack("<I", handle.read(4))[0] == 1 else ">"
        _, _, zones, _, _ = parse_tecplot_header(handle, endian)
    return zones


def atoms_from_zone_headers(zones: list[dict[str, Any]]) -> list[AnalyzedAtom]:
    """Apply the discovery rules to already-parsed zone headers.

    Separated from :func:`discover_analyzed_atoms` so the rules can be exercised
    against synthetic headers; the research datasets that produce real ones are
    gigabytes each and are not repository assets.

    Zones whose ``Aux AtomNumber`` is missing or unparsable are skipped: an
    unlabelled sphere cannot be attributed to an atom, and silently treating it
    as atom 1 is the bug this module exists to prevent.

    Args:
        zones: Parsed zone header dictionaries, as returned by
            :func:`read_plt_zone_headers`.

    Returns:
        The analysed atoms, sorted by ascending atom number, de-duplicated by
        atom number. Empty when no zone carries a usable sphere declaration.
    """
    atoms: list[AnalyzedAtom] = []
    seen: set[int] = set()

    for zone in zones:
        aux = zone.get("aux") or {}
        if aux.get(AUX_ZONE_TYPE) != ATOM_SPHERE_ZONE_TYPE:
            continue
        raw_number = str(aux.get(AUX_ATOM_NUMBER, "")).strip()
        try:
            atom_number = int(raw_number)
        except (TypeError, ValueError):
            continue
        if atom_number in seen:
            continue
        seen.add(atom_number)
        atoms.append(
            AnalyzedAtom(
                atom_number=atom_number,
                atom_symbol=str(aux.get("AtomType", "") or "?"),
                element_number=_parse_element_number(aux),
                zone_name=str(zone.get("name", "")),
                sphere_radius=_parse_radius(aux),
            )
        )

    return sorted(atoms, key=lambda atom: atom.atom_number)


def discover_analyzed_atoms(plt_path: str) -> list[AnalyzedAtom]:
    """List every atom the file carries sphere data for.

    Reads the zone headers only -- see the module docstring for why this must
    not go through ``extract_gba_zones_from_plt``.

    Args:
        plt_path: Path to the Tecplot ``.plt`` file.

    Returns:
        The analysed atoms, sorted by ascending atom number. Empty when the
        file has no usable sphere zones.

    Raises:
        FileNotFoundError: If ``plt_path`` does not exist.
        ValueError: If the file is not a Tecplot binary file.
    """
    return atoms_from_zone_headers(read_plt_zone_headers(plt_path))


def analyzed_atom_numbers(atoms: list[AnalyzedAtom]) -> list[int]:
    """Return the atom numbers of an inventory.

    Args:
        atoms: Inventory from :func:`discover_analyzed_atoms`.

    Returns:
        The atom numbers, in the inventory's ascending order.
    """
    return [atom.atom_number for atom in atoms]


def describe_analyzed_atoms(atoms: list[AnalyzedAtom]) -> str:
    """Render an inventory as a compact inline list for messages.

    Args:
        atoms: Inventory from :func:`discover_analyzed_atoms`.

    Returns:
        A comma-separated list of labels (``"C4, C8, H26"``), or the word
        ``"none"`` for an empty inventory.
    """
    if not atoms:
        return "none"
    return ", ".join(atom.label for atom in atoms)


def format_atom_table(atoms: list[AnalyzedAtom], plt_name: str = "") -> str:
    """Render an inventory as an aligned text table.

    Args:
        atoms: Inventory from :func:`discover_analyzed_atoms`.
        plt_name: Optional file name for the banner.

    Returns:
        A human-readable table, one row per atom. The table states explicitly
        when the inventory is empty, so an empty file is not mistaken for a
        silent success.
    """
    banner = f"ANALYSED ATOMS: {plt_name}" if plt_name else "ANALYSED ATOMS"
    lines = [banner, "=" * max(len(banner), 40)]

    if not atoms:
        lines.append(
            "No AtomSphereData zones: this file carries no analysed atoms.\n"
            "Run the Bondalyzer analysis on it before launching the viewer."
        )
        return "\n".join(lines)

    lines.append(f"{len(atoms)} atom(s) of the molecule carry sphere data.")
    lines.append("")
    lines.append(f"{'Atom':>6}  {'Label':<6}  {'Z':>3}  {'Radius (A)':>11}  Zone")
    for atom in atoms:
        radius = (
            f"{atom.sphere_radius:.6f}" if atom.sphere_radius is not None else "n/a"
        )
        lines.append(
            f"{atom.atom_number:>6}  {atom.label:<6}  "
            f"{atom.element_number:>3}  {radius:>11}  {atom.zone_name}"
        )
    return "\n".join(lines)
