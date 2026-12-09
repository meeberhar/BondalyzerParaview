"""Unit tests for the viewer's atom selector: the inventory on the session,
the switch that rebuilds on a new atom, and the card that renders it.

Why the selector is the FIRST control in the panel: a Bondalyzer ``.plt``
carries ``AtomSphereData`` only for the atoms the analysis reached, so on a
partially analysed molecule the operator must choose from a subset. arwen.plt
has 33 atoms and data for 6 (4, 8, 9, 10, 26, 33); the viewer used to open with
a hardcoded atom 1 and die. The committed fixture
``arwen_atoms4_26_spheres.plt`` reproduces that -- atoms 4 and 26, no atom 1 --
so the selector's list, its switch, and its rejection of an unanalysed atom are
all testable on a fresh clone.

The switch itself lives in the ``run_sphere_viewer`` closure, which needs a live
trame server, so its wiring is checked at source level in the idiom the rest of
the viewer suite uses. The parts that are pure -- the inventory on the session,
the label formatting -- are tested by running them.
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gba_topology2.src.sphere_viewer as sv
from gba_topology2.src.data_paths import require_fixture

GAP_FIXTURE = str(require_fixture("plt", "arwen_atoms4_26_spheres.plt"))
SINGLE_FIXTURE = str(require_fixture("plt", "ethene4_atom1_sphere.plt"))
_VIEWER = REPO_ROOT / "gba_topology2" / "src" / "sphere_viewer.py"


def _body_src(func_name: str) -> str:
    """Return the source of a function defined inside ``run_sphere_viewer``.

    The viewer's actions are closures, so they are located by name in the
    syntax tree rather than imported.

    Args:
        func_name: Name of the function to extract.

    Returns:
        The function's own source text.

    Raises:
        AssertionError: If no function with that name exists.
    """
    tree = ast.parse(_VIEWER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return (
                ast.get_source_segment(_VIEWER.read_text(encoding="utf-8"), node) or ""
            )
    raise AssertionError(f"{_VIEWER.name} defines no function {func_name!r}")


# ---------------------------------------------------------------------------
# The inventory on the session
# ---------------------------------------------------------------------------


def test_session_lists_every_atom_the_file_can_show() -> None:
    """The selector's items come from the file, not from a constant."""
    session = sv.build_viewer_session(GAP_FIXTURE, 4)

    assert session.atom_items == [
        {"title": "C4", "value": 4},
        {"title": "H26", "value": 26},
    ]
    assert [a.label for a in session.analyzed_atoms] == ["C4", "H26"]


def test_session_atom_values_are_integers() -> None:
    """The selector's value feeds ``--atom``-style int arithmetic.

    A string value would compare unequal to ``session.atom_number`` and make
    every selection look like a change, rebuilding the session on a no-op.
    """
    session = sv.build_viewer_session(GAP_FIXTURE, 4)

    assert all(isinstance(item["value"], int) for item in session.atom_items)


def test_session_of_a_single_atom_file_offers_one_atom() -> None:
    """A fully analysed single-atom dataset offers exactly what it has."""
    session = sv.build_viewer_session(SINGLE_FIXTURE, 1)

    assert session.atom_items == [{"title": "C1", "value": 1}]


def test_session_offers_the_atom_it_was_launched_with() -> None:
    """The launched atom is always in the list, so the selector can render it."""
    session = sv.build_viewer_session(GAP_FIXTURE, 26)

    assert session.atom_number in [i["value"] for i in session.atom_items]
    assert session.atom_info["atom_name"] == "H26"


def test_selector_labels_carry_symbol_and_number() -> None:
    """``C4``, not ``4``: an atom number alone is not a chemical identity."""
    session = sv.build_viewer_session(GAP_FIXTURE, 4)

    titles = [str(item["title"]) for item in session.atom_items]

    assert titles == ["C4", "H26"]
    assert all(t[0].isalpha() for t in titles)


# ---------------------------------------------------------------------------
# The switch: source-level guards
# ---------------------------------------------------------------------------


def test_the_atom_selector_is_the_first_card_in_the_panel() -> None:
    """The operator's first decision is which atom to work with.

    Pinned by document order: the selector card must precede the Atom & Mesh
    Geometry card it selects for.
    """
    src = _VIEWER.read_text(encoding="utf-8")
    selector = src.index('html.Span("Atom Under Analysis")')
    geometry = src.index("# Atom & Mesh Geometry Card")

    assert selector < geometry


def test_the_selector_binds_the_items_and_the_model() -> None:
    """The VSelect reads ``atom_items`` and writes ``selected_atom``."""
    src = _VIEWER.read_text(encoding="utf-8")
    card = src[src.index('html.Span("Atom Under Analysis")') :]
    block = card[: card.index("# Atom & Mesh Geometry Card")]

    assert 'label="Select Atom"' in block
    assert 'items=("atom_items",)' in block
    assert 'v_model=("selected_atom",)' in block


def test_selected_atom_is_seeded_at_launch() -> None:
    """An unseeded state key is ``undefined`` in the browser, not empty.

    The template would render an empty selector on a file that has atoms, which
    is the half-drawn-card failure ``test_sphere_viewer_template_state_keys``
    exists to catch.
    """
    src = _VIEWER.read_text(encoding="utf-8")

    assert "state.atom_items = session.atom_items" in src
    assert "state.selected_atom = session.atom_number" in src
    assert "state.analyzed_atom_count = len(session.analyzed_atoms)" in src


def test_the_switch_is_watched_on_the_state_key() -> None:
    """An unwatched key means the dropdown changes and nothing happens."""
    src = _VIEWER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "on_atom_change":
            decorators = "\n".join(
                ast.get_source_segment(src, dec) or "" for dec in node.decorator_list
            )
            break
    else:
        raise AssertionError("sphere_viewer defines no on_atom_change")

    # ast.get_source_segment renders the decorator without its leading "@".
    assert decorators.startswith("state.change("), decorators
    assert '"selected_atom"' in decorators


def test_the_switch_rebuilds_the_session_rather_than_the_pipeline() -> None:
    """A new atom is a new mesh; ``update_field`` alone redraws the old one.

    ``on_param_change`` rebuilds from the CURRENT mesh, which is the mesh being
    replaced, so the switch must build a session and adopt it.
    """
    body = _body_src("on_atom_change")

    assert "build_viewer_session(" in body
    assert "adopt_session(" in body


def test_the_switch_ignores_a_selection_that_did_not_change() -> None:
    """Re-picking the current atom must not pay for a full file re-parse."""
    body = _body_src("on_atom_change")

    assert "if target_atom == session.atom_number:" in body


def test_the_switch_is_reentrancy_guarded() -> None:
    """``adopt_session`` writes ``selected_atom``, which is the watched key.

    Without the suppression guard the write re-enters the handler and rebuilds
    the session a second time, on the atom that is already loaded.
    """
    assert "if suppress_param_change:" in _body_src("on_atom_change")
    assert "suppress_param_change = True" in _body_src("adopt_session")


def test_a_failed_switch_restores_the_selection() -> None:
    """The dropdown must not display an atom the viewer refused to load."""
    body = _body_src("on_atom_change")

    assert "state.selected_atom = session.atom_number" in body
    assert "Atom switch to" in body


def test_the_switch_clears_the_previous_atom_s_analysis() -> None:
    """Critical-point ids index a MESH; on a new sphere they name new vertices.

    A surviving selection would highlight an unrelated feature of the new atom,
    which reads as a correct result about the wrong atom.
    """
    body = _body_src("on_atom_change")

    assert "clear_analysis_visuals()" in body


def test_the_switch_re_resolves_the_selected_field() -> None:
    """Fields are per-mesh, so the current one may not exist on the new atom."""
    body = _body_src("on_atom_change")

    assert "session.field_items" in body
    assert "state.selected_field" in body


def test_adopt_session_repoints_every_mesh_bound_thing() -> None:
    """One swap site for the whole mesh, so a new field cannot be forgotten.

    The kd-tree locator and the three mappers are the classic omissions: a stale
    tree returns neighbours of a discarded sphere, and an unmoved mapper draws
    the previous atom under the new atom's labels.
    """
    body = _body_src("adopt_session")

    for field in (
        "session.sphere_poly = new_session.sphere_poly",
        "session.pts_np = new_session.pts_np",
        "session.locator = new_session.locator",
        "session.atom_items = new_session.atom_items",
    ):
        assert field in body
    for mapper in ("flood_mapper", "contour_filter", "sphere_wire_mapper"):
        assert f"{mapper}.SetInputData(session.render_poly)" in body


def test_apply_restore_plan_uses_the_shared_swap() -> None:
    """A params-file load and an atom switch must not be two swap impls.

    The duplicated block is what drifts: the params path gained
    ``plt_file_full`` and the atom path would have silently not got it.
    """
    body = _body_src("apply_restore_plan")

    assert "adopt_session(build_viewer_session(" in body
    assert "flood_mapper.SetInputData" not in body


def test_reset_defaults_and_the_switch_share_the_clearing() -> None:
    """Two entry points, one list of overlays, so neither forgets one."""
    assert "clear_analysis_visuals()" in _body_src("reset_defaults")
    assert "clear_analysis_visuals()" in _body_src("on_atom_change")


def test_clearing_drops_the_selections_that_index_the_old_mesh() -> None:
    """The ids, not just the actors: a hidden actor with a live id reappears."""
    body = _body_src("clear_analysis_visuals")

    for key in (
        "state.selected_cp = None",
        "state.selected_cluster = None",
        "state.selected_catastrophe = None",
        "state.selected_basin_center = None",
        "state.selected_saddle_id = None",
    ):
        assert key in body


# ---------------------------------------------------------------------------
# The state keys the card's template reads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["atom_items", "selected_atom", "analyzed_atom_count"])
def test_the_card_reads_only_seeded_state_keys(key: str) -> None:
    """Every key the selector's card interpolates is written at launch."""
    src = _VIEWER.read_text(encoding="utf-8")

    assert f"state.{key} = " in src
