"""Element symbols recognised when validating ``.run`` geometry and atom lists.

Used only for syntax checking -- the geometry code never needs atomic numbers.
"""

from __future__ import annotations

__all__ = ["ELEMENT_SYMBOLS", "normalise_element"]

#: All element symbols, upper case, plus the two AMS pseudo-elements.
ELEMENT_SYMBOLS: frozenset[str] = frozenset(
    {
        "H",
        "HE",
        "LI",
        "BE",
        "B",
        "C",
        "N",
        "O",
        "F",
        "NE",
        "NA",
        "MG",
        "AL",
        "SI",
        "P",
        "S",
        "CL",
        "AR",
        "K",
        "CA",
        "SC",
        "TI",
        "V",
        "CR",
        "MN",
        "FE",
        "CO",
        "NI",
        "CU",
        "ZN",
        "GA",
        "GE",
        "AS",
        "SE",
        "BR",
        "KR",
        "RB",
        "SR",
        "Y",
        "ZR",
        "NB",
        "MO",
        "TC",
        "RU",
        "RH",
        "PD",
        "AG",
        "CD",
        "IN",
        "SN",
        "SB",
        "TE",
        "I",
        "XE",
        "CS",
        "BA",
        "LA",
        "CE",
        "PR",
        "ND",
        "PM",
        "SM",
        "EU",
        "GD",
        "TB",
        "DY",
        "HO",
        "ER",
        "TM",
        "YB",
        "LU",
        "HF",
        "TA",
        "W",
        "RE",
        "OS",
        "IR",
        "PT",
        "AU",
        "HG",
        "TL",
        "PB",
        "BI",
        "PO",
        "AT",
        "RN",
        "FR",
        "RA",
        "AC",
        "TH",
        "PA",
        "U",
        "NP",
        "PU",
        "AM",
        "CM",
        "BK",
        "CF",
        "ES",
        "FM",
        "MD",
        "NO",
        "LR",
        "RF",
        "DB",
        "SG",
        "BH",
        "HS",
        "MT",
        "DS",
        "RG",
        "CN",
        "NH",
        "FL",
        "MC",
        "LV",
        "TS",
        "OG",
        # AMS pseudo-elements.
        "X",  # ghost / dummy atom
        "E",  # electron (used in some ADF inputs)
    }
)


#: Lookup from the upper-cased symbol to its conventional capitalisation.
_CANONICAL_BY_UPPER: dict[str, str] = {
    sym: (sym[0] + sym[1:].lower() if len(sym) > 1 else sym)
    for sym in sorted(ELEMENT_SYMBOLS)
}


def normalise_element(symbol: str) -> str | None:
    """Return the canonical element spelling of ``symbol``, or ``None`` if unknown.

    Matching is case-insensitive, so ``"c"``, ``"C"`` and ``"cl"`` map to ``"C"``,
    ``"C"`` and ``"Cl"``.

    Args:
        symbol: Raw symbol text of any casing.

    Returns:
        The canonical symbol, or ``None`` when it is not a known element.
    """
    return _CANONICAL_BY_UPPER.get(symbol.strip().upper())
