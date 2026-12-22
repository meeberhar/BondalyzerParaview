"""Locator Workflow: the three-mode state machine that fronts the sphere viewer.

Why this module exists
----------------------
The sphere viewer grew one long drawer of controls for finding basins on the
atom sphere. The workflow now has three stages: assign the critical-point
topology, discover the basins of that topology, and view the wedges of those
basins. Each stage needs the same scene -- the same ``.plt``, the same atom,
the same field, the topology and boundaries just produced -- so the seam
between them is not a file and not a subprocess; it is the viewer's own
in-memory state.

So the integration is a mode switch at the top of the drawer, built the way
``BondalyzerParaView/trame_viewer.py`` builds its Viewer / SCA Tools / GBA Tools
selector: a Vuetify tab bar bound to one state variable, with each mode's
controls shown by a ``v_if`` on that variable. This module owns the *state* of
that switch and every decision the switch implies; the viewer supplies the
widgets. Splitting it this way is what makes the workflow testable -- the whole
state machine runs with no render window, no browser, and no trame state.

The one rule that matters
-------------------------
**Changing mode is a panel-visibility event, never a scene event.** Clicking
"View Wedges" collapses the topology and basin controls and must leave the 3D
view exactly as the operator left it: same rings, same glyphs, same camera. The wedge panel
starts with one control, "Isolate wedge to be viewed", and the scene changes
only when the operator *uses* it. A mode switch that redrew the scene would
destroy the image the operator is looking at, which is the image they wanted to
keep.

The handoff is one-way
----------------------
What "View Wedges" receives from the basin locator is the *image*: the sphere
with the set of boundaries the locator had on screen. The wedge viewer treats
that image as its starting point and never writes back into it. Isolation
rewrites the boundary switches, so the viewer snapshots them at mode entry and
restores the snapshot on "Show all" and on leaving wedge mode -- the basin
locator's own switches are exactly as the operator left them. Inside wedge mode
the display rule is the refined boundary and nothing else: no basin rings, no
Step 3 connection loops. And the isolated boundary is PINNED, not a transient
highlight: it survives every later click (the scene selection is free to move,
the wedge boundary is not) and is released only by "Show all" -- see
:func:`wedge_pin_for_selection`.

Purity contract
---------------
Standard library only: no numpy, no VTK, no trame, no file reads. Every
function is a pure function of its arguments, so the state machine is testable
in isolation (AGENTS.md section 4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MODE",
    "ISOLATE_BUTTON_LABEL",
    "MODE_ASSIGN_TOPOLOGY",
    "MODE_FIND_BASINS",
    "MODE_ICONS",
    "MODE_LABELS",
    "MODE_VIEW_WEDGE",
    "PICK_ARMED_MESSAGE",
    "PICK_IDLE_MESSAGE",
    "PICK_REJECTED_MESSAGE",
    "PICK_SELECTED_MESSAGE",
    "PICK_SHOWN_ALL_MESSAGE",
    "SHOW_ALL_BUTTON_LABEL",
    "WORKFLOW_MODES",
    "WedgeSelection",
    "all_boundary_switch_keys",
    "basin_display_for_selection",
    "basin_panel_v_if",
    "cp_label",
    "is_basin_mode",
    "is_topology_mode",
    "is_valid_mode",
    "is_wedge_mode",
    "mode_label",
    "normalize_mode",
    "polarity_of",
    "select_wedge_for_viewing",
    "topology_panel_v_if",
    "wedge_display_for_selection",
    "wedge_panel_v_if",
    "wedge_pin_for_selection",
    "wedge_status_message",
]

#: The drawer's first mode: assign the critical-point topology.
MODE_ASSIGN_TOPOLOGY = "assign_topology"

#: The second mode: discover the basins of the assigned topology.
MODE_FIND_BASINS = "find_basins"

#: The third mode: the wedge viewer, which consumes the basins just found.
MODE_VIEW_WEDGE = "view_wedge"

#: The modes, in tab order.
WORKFLOW_MODES: tuple[str, ...] = (
    MODE_ASSIGN_TOPOLOGY,
    MODE_FIND_BASINS,
    MODE_VIEW_WEDGE,
)

#: Tab labels, in the operator's words.
MODE_LABELS: dict[str, str] = {
    MODE_ASSIGN_TOPOLOGY: "Assign Topology",
    MODE_FIND_BASINS: "Discover Basins",
    MODE_VIEW_WEDGE: "View Wedges",
}

#: Tab icons, matching the viewer's existing ``mdi-*`` vocabulary.
MODE_ICONS: dict[str, str] = {
    MODE_ASSIGN_TOPOLOGY: "mdi-sitemap",
    MODE_FIND_BASINS: "mdi-target",
    MODE_VIEW_WEDGE: "mdi-shape-polygon-plus",
}

#: The mode the drawer opens in. A basin needs a topology first, so the
#: topology-assignment stage is the entry point.
DEFAULT_MODE: str = MODE_ASSIGN_TOPOLOGY

#: The wedge panel's message before a pick has been armed.
PICK_IDLE_MESSAGE = (
    "Select a basin to view its wedge: press the button, then click the "
    "extremum in the 3D view."
)

#: The wedge panel's message while the picker is armed.
PICK_ARMED_MESSAGE = "Click a maximum (or minimum) in the 3D view to select its basin."

#: The wedge panel's message after a successful pick. ``{label}`` and
#: ``{polarity}`` are filled by :func:`wedge_status_message`.
PICK_SELECTED_MESSAGE = (
    "Wedge basin selected: {label} ({polarity}). Its refined boundary stays "
    "on screen; press Show all to bring back the full set."
)

#: The wedge panel's message when the click landed on something with no basin.
PICK_REJECTED_MESSAGE = "{what} has no basin of its own. Click a maximum or a minimum."

#: The wedge panel's message after "Show all" restored the handoff image.
PICK_SHOWN_ALL_MESSAGE = "Showing every boundary the basin locator handed over."

#: The wedge panel's primary control.
ISOLATE_BUTTON_LABEL = "Isolate wedge to be viewed"

#: The wedge panel's secondary control, which restores the handoff image.
SHOW_ALL_BUTTON_LABEL = "Show all"


def is_valid_mode(mode: Any) -> bool:
    """Whether ``mode`` is one of the workflow's modes.

    Args:
        mode: Candidate value; anything at all, since trame hands back whatever
            the front end sent.

    Returns:
        ``True`` when ``mode`` names a mode.
    """
    return mode in WORKFLOW_MODES


def normalize_mode(mode: Any) -> str:
    """Coerce a mode value to a known mode.

    Trame state can be ``None`` before the front end first syncs, and a stale
    browser tab can send a string from an older build. Both must degrade to the
    entry mode rather than to a drawer that shows no controls at all.

    Args:
        mode: Candidate value.

    Returns:
        The named mode, or :data:`DEFAULT_MODE`.
    """
    return mode if is_valid_mode(mode) else DEFAULT_MODE


def is_topology_mode(mode: Any) -> bool:
    """Whether topology-assignment controls belong on screen.

    Args:
        mode: The current mode.

    Returns:
        ``True`` in :data:`MODE_ASSIGN_TOPOLOGY`.
    """
    return normalize_mode(mode) == MODE_ASSIGN_TOPOLOGY


def is_basin_mode(mode: Any) -> bool:
    """Whether basin-finding controls belong on screen.

    Args:
        mode: The current mode.

    Returns:
        ``True`` in :data:`MODE_FIND_BASINS`.
    """
    return normalize_mode(mode) == MODE_FIND_BASINS


def is_wedge_mode(mode: Any) -> bool:
    """Whether wedge controls belong on screen.

    Args:
        mode: The current mode.

    Returns:
        ``True`` in :data:`MODE_VIEW_WEDGE`.
    """
    return normalize_mode(mode) == MODE_VIEW_WEDGE


def mode_label(mode: Any) -> str:
    """The operator-facing label for a mode.

    Args:
        mode: The mode to name.

    Returns:
        Its label; the entry mode's label for an unknown value.
    """
    return MODE_LABELS[normalize_mode(mode)]


def topology_panel_v_if(mode_var: str = "locator_mode") -> str:
    """The ``v_if`` expression that keeps a topology panel on screen.

    Args:
        mode_var: Name of the trame state variable holding the mode.

    Returns:
        A JavaScript expression string for Vuetify's ``v_if``.
    """
    return f"{mode_var} === {MODE_ASSIGN_TOPOLOGY!r}"


def basin_panel_v_if(mode_var: str = "locator_mode") -> str:
    """The ``v_if`` expression that keeps a basin panel on screen.

    Applied to every control group the basin locator owns, this is the whole
    collapse: Vue removes the panel from the drawer when the expression is
    false, and the widget's state variable keeps its value, so switching back
    restores the panel with the parameters exactly as they were left.

    Args:
        mode_var: Name of the trame state variable holding the mode.

    Returns:
        A JavaScript expression string for Vuetify's ``v_if``.
    """
    return f"{mode_var} === {MODE_FIND_BASINS!r}"


def wedge_panel_v_if(mode_var: str = "locator_mode") -> str:
    """The ``v_if`` expression that keeps a wedge panel on screen.

    Args:
        mode_var: Name of the trame state variable holding the mode.

    Returns:
        A JavaScript expression string for Vuetify's ``v_if``.
    """
    return f"{mode_var} === {MODE_VIEW_WEDGE!r}"


def polarity_of(cp: Mapping[str, Any] | None) -> str | None:
    """The basin polarity of a selected row, if it has one.

    Accepts every row shape a click in the viewer can resolve to, because the
    wedge picker must gate them identically:

    - a raw CP carries ``type == "maximum"``;
    - an effective CP carries ``type == "E-MAX"``;
    - a basin-centre row carries ``polarity == "maximum"`` outright.

    A saddle is not a basin centre, so it has no polarity here.

    Args:
        cp: A row from ``all_cps_list``, ``effective_cps_list`` or
            ``basin_centers_list``, or ``None``.

    Returns:
        ``"maximum"``, ``"minimum"``, or ``None`` when the row is absent or is
        not an extremum.
    """
    if not cp:
        return None
    stated = str(cp.get("polarity") or "").strip().lower()
    if stated in {"maximum", "minimum"}:
        return stated
    kind = str(cp.get("type") or "").strip().upper()
    if kind in {"MAXIMUM", "MAX", "E-MAX", "E-MAXIMUM"}:
        return "maximum"
    if kind in {"MINIMUM", "MIN", "E-MIN", "E-MINIMUM"}:
        return "minimum"
    return None


def cp_label(cp: Mapping[str, Any] | None) -> str:
    """The display name of a selected row.

    Args:
        cp: A CP or basin-centre row, or ``None``.

    Returns:
        Its ``id_label``, falling back to ``id`` (basin-centre rows), then
        ``vertex_id``, then ``"?"``.
    """
    if not cp:
        return "?"
    for key in ("id_label", "id"):
        value = cp.get(key)
        if value:
            return str(value)
    vertex_id = cp.get("vertex_id")
    return f"CP {vertex_id}" if vertex_id is not None else "?"


@dataclass(frozen=True)
class WedgeSelection:
    """The wedge the operator has selected, and how it got there.

    Attributes:
        cp_id: Id of the selected extremum, or ``None`` when nothing is
            selected.
        polarity: ``"maximum"`` / ``"minimum"``, or ``None``.
        armed: Whether the picker is waiting for a click.
        rejected: A row naming what the last click landed on that has no basin,
            for the panel to report. ``""`` when the last click was fine.
    """

    cp_id: str | None = None
    polarity: str | None = None
    armed: bool = False
    rejected: str = ""

    @property
    def has_selection(self) -> bool:
        """Whether a basin is selected.

        Returns:
            ``True`` when both an id and a polarity are set.
        """
        return bool(self.cp_id) and bool(self.polarity)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe view for trame state and the panel's mustache strings.

        Returns:
            A plain dict of the four fields.
        """
        return {
            "cp_id": self.cp_id,
            "polarity": self.polarity,
            "armed": self.armed,
            "rejected": self.rejected,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> WedgeSelection:
        """Rebuild a selection from the dict carried in trame state.

        Read-modify-write on state goes through this, never ``cls(**raw)``:
        trame hands back whatever the front end last sent, and a dict carrying
        an extra key (a field a newer build added, a key a browser tab restored)
        would raise a ``TypeError`` inside a state-change handler, where nothing
        catches it.

        Args:
            raw: The dict from state; anything else yields an empty selection.

        Returns:
            The selection those fields describe.
        """
        if not isinstance(raw, Mapping):
            return cls()
        cp_id = raw.get("cp_id")
        polarity = raw.get("polarity")
        return cls(
            cp_id=str(cp_id) if cp_id else None,
            polarity=str(polarity) if polarity else None,
            armed=bool(raw.get("armed")),
            rejected=str(raw.get("rejected") or ""),
        )


def select_wedge_for_viewing(
    cp: Mapping[str, Any] | None,
    mode: Any = MODE_VIEW_WEDGE,
    armed: bool = True,
    previous: WedgeSelection | None = None,
) -> WedgeSelection:
    """Decide what a click in the wedge panel's pick mode selects.

    The gate is deliberately strict, because the click handler runs for every
    click in the scene: a click must select a basin only in wedge mode, only
    while the picker is armed, and only on an extremum. Anything else returns a
    selection that changes nothing, so an unarmed click in wedge mode cannot
    silently redraw the operator's basin.

    A pick that selects nothing (background, saddle) carries the ``previous``
    selection's basin forward: the isolated boundary is PINNED and is released
    only by "Show all", so a mis-click while re-arming must not erase the
    wedge the operator is working on.

    Args:
        cp: The CP row nearest the click, or ``None`` when the click hit no CP.
        mode: The current workflow mode.
        armed: Whether "Isolate wedge to be viewed" is armed.
        previous: The selection before this click, whose basin survives a
            rejected pick.

    Returns:
        The new :class:`WedgeSelection`. ``cp_id`` is ``None`` when the click
        selected nothing and nothing was pinned before; ``rejected`` names the
        thing that has no basin.
    """
    pinned = (previous.cp_id, previous.polarity) if previous else (None, None)
    if not is_wedge_mode(mode) or not armed:
        return WedgeSelection(armed=bool(armed))
    if cp is None:
        return WedgeSelection(
            cp_id=pinned[0], polarity=pinned[1], armed=False, rejected="Nothing"
        )
    polarity = polarity_of(cp)
    if polarity is None:
        return WedgeSelection(
            cp_id=pinned[0], polarity=pinned[1], armed=False, rejected=cp_label(cp)
        )
    return WedgeSelection(
        cp_id=cp_label(cp),
        polarity=polarity,
        armed=False,
    )


#: Every switch family that draws basin boundaries, as
#: ``(show_all_keys, selected_key_by_polarity)``.
#:
#: Three families draw a boundary, and a wedge selection must silence the
#: "show all" gate of EACH of them. Leaving one on leaves every other boundary on
#: screen, which is exactly the "the selected basin is indistinguishable" symptom:
#:
#: - the basin rings (``show_all_maximum_basins``),
#: - the Step 3 connection loops (``show_all_max_connection_loops``),
#: - the Step 4 refined boundary, whose show-all gate is the REFINEMENT switch
#:   itself (``refine_max_boundary``), not a ``show_all_*`` key. A snapshot with
#:   the refinement on therefore draws every refined boundary no matter what the
#:   basin switches say.
_BOUNDARY_FAMILIES: tuple[tuple[str, str, str], ...] = (
    ("show_all_maximum_basins", "show_all_minimum_basins", "show_basin_for_selected"),
    (
        "show_all_max_connection_loops",
        "show_all_min_connection_loops",
        "show_connection_loops_for_selected",
    ),
    (
        "refine_max_boundary",
        "refine_min_boundary",
        "show_refined_for_selected",
    ),
)


def all_boundary_switch_keys() -> tuple[str, ...]:
    """Every display switch that draws a boundary, in family order.

    This is the set the wedge viewer snapshots when the handoff happens: the
    switches that together ARE the image the basin locator hands over. The
    level-2 smoothing switches are excluded -- they choose the quality of a
    drawn curve, not which boundaries are drawn, and isolation never writes
    them, so there is nothing to restore.

    Returns:
        The twelve viewer state keys, keyed by the viewer's own names.
    """
    keys: list[str] = []
    for max_key, min_key, selected_prefix in _BOUNDARY_FAMILIES:
        keys.extend(
            (
                max_key,
                min_key,
                f"{selected_prefix}_maximum",
                f"{selected_prefix}_minimum",
            )
        )
    return tuple(keys)


def basin_display_for_selection(polarity: str | None) -> dict[str, bool]:
    """The basin-ring switches that draw exactly one basin boundary.

    This is the highlight, and it reuses the viewer's existing display rule
    rather than inventing a second one: ``show_basin_for_selected_*`` draws the
    boundary of the ONE centre named by the current selection, and the
    ``show_all_*`` switches draw every basin. Turning the selected side on and
    the show-all side off for both polarities leaves a single ring on screen --
    the selected basin, highlighted by being the only thing drawn.

    Args:
        polarity: The selected basin's polarity, or ``None`` to draw none.

    Returns:
        The four basin-ring switch values, keyed by the viewer's own state names.
    """
    return {
        "show_basin_for_selected_maximum": polarity == "maximum",
        "show_basin_for_selected_minimum": polarity == "minimum",
        "show_all_maximum_basins": False,
        "show_all_minimum_basins": False,
    }


def wedge_display_for_selection(polarity: str | None) -> dict[str, bool]:
    """Every viewer switch needed to isolate ONE refined boundary.

    The wedge viewer's display rule, in the operator's words: the image handed
    over shows the sphere and the locator's boundaries, and isolating a basin
    shows ONLY that basin's refined boundary -- the Step 4 curves that the wedge
    is traced from. The basin rings and the Step 3 connection loops are locator
    furniture and go dark, so the rule is narrower than "narrow every family to
    the selection": in the refined family the selected side goes on, and in the
    other two families everything goes off.

    So the map is: every switch off, except the selected polarity's
    ``show_refined_for_selected_*``, which goes on. The refinement switches
    themselves stay OFF -- they are the refined family's show-all gate, and the
    emit code draws EVERY refined path when the gate is on
    (``wanted = None if show_all``), so turning the gate on to "enable" the
    selected boundary is exactly what re-draws all of them. The selected-side
    switch alone narrows the drawing to the boundary of the centre on screen.
    The level-2 smoothing switches are deliberately NOT touched: they choose
    the quality of the drawn curve, not which boundaries are drawn.

    Args:
        polarity: The selected basin's polarity, or ``None`` to draw nothing.

    Returns:
        The switch values, keyed by the viewer's own state variable names.
    """
    switches: dict[str, bool] = {}
    for max_key, min_key, selected_prefix in _BOUNDARY_FAMILIES:
        refined = selected_prefix == "show_refined_for_selected"
        switches[max_key] = False
        switches[min_key] = False
        switches[f"{selected_prefix}_maximum"] = refined and polarity == "maximum"
        switches[f"{selected_prefix}_minimum"] = refined and polarity == "minimum"
    return switches


def wedge_pin_for_selection(selection: WedgeSelection, polarity: str) -> str | None:
    """The extremum whose refined boundary wedge mode KEEPS on screen.

    Isolation is not a transient highlight: the selected boundary IS the wedge
    viewer's working image, and it must survive every later click -- clicking
    the background (which clears the scene selection), inspecting a CP,
    selecting a saddle. The wedge selection is the pin, and it is released
    only by "Show all" (and by leaving wedge mode), so the refined-boundary
    emit draws the PINNED extremum's boundary whenever a pin exists, and the
    scene's own selection the rest of the time.

    Args:
        selection: The current wedge selection.
        polarity: Which polarity's refined emit is asking (``"maximum"`` for
            the descent group, ``"minimum"`` for the ascent group).

    Returns:
        The pinned extremum's id when a basin of that polarity is selected,
        else ``None`` -- meaning "no pin, use the viewer's own selection".
    """
    if selection.has_selection and selection.polarity == polarity:
        return selection.cp_id
    return None


def wedge_status_message(selection: WedgeSelection) -> str:
    """The sentence the wedge panel shows for a selection.

    A rejection is reported FIRST: while a basin is pinned, a mis-click on a
    saddle must say why the scene did not change, not silently restate the
    pinned basin. A successful pick carries ``rejected == ""``, so it falls
    through to the selection message.

    Args:
        selection: The current wedge selection.

    Returns:
        One of the ``PICK_*`` messages, formatted.
    """
    if selection.rejected:
        return PICK_REJECTED_MESSAGE.format(what=selection.rejected)
    if selection.has_selection:
        return PICK_SELECTED_MESSAGE.format(
            label=selection.cp_id, polarity=selection.polarity
        )
    if selection.armed:
        return PICK_ARMED_MESSAGE
    return PICK_IDLE_MESSAGE
