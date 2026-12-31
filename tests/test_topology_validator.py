"""Unit tests for :mod:`gba_topology2.src.topology_validator`.

Synthetic connection tables only -- the validator is pure graph maths over
records the basin rule already produces, so the fixtures mirror
``tests/test_basin_cycle_v12.py``'s ``_conn``/``_desc`` helpers.
"""

from gba_topology2.src.basin_boundary import (
    MaximumBasin,
    MinimumBasin,
    find_minimum_basins,
)
from gba_topology2.src.basin_center import BasinCenter
from gba_topology2.src.max_connection import MaxConnection, MinConnection
from gba_topology2.src.topology_validator import (
    validate_basin_topology,
    validate_maximum_basin,
    validate_minimum_basin,
)


def _conn(saddle_id: str, max_id: str | None, branch_index: int = 0) -> MaxConnection:
    """An ascending saddle -> maximum branch."""
    return MaxConnection(
        saddle_id=saddle_id,
        branch_index=branch_index,
        max_id=max_id,
        status="connected",
        direction_mode="ray",
        cross_track_deg=0.0,
        along_track_deg=1.0,
        separation_deg=10.0,
        mutual=True,
        arc_points=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        saddle_value=0.5,
        max_value=1.0 if max_id else None,
        verified=True,
    )


def _desc(saddle_id: str, min_id: str | None, branch_index: int = 0) -> MinConnection:
    """A descending saddle -> minimum branch."""
    return MinConnection(
        saddle_id=saddle_id,
        branch_index=branch_index,
        min_id=min_id,
        status="connected",
        direction_mode="port_tangent",
        cross_track_deg=0.0,
        along_track_deg=1.0,
        separation_deg=10.0,
        arc_points=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        saddle_value=0.5,
        min_value=0.1 if min_id else None,
        verified=True,
    )


def _center(center_id: str, polarity: str) -> BasinCenter:
    """A critical point record; the validator never looks at positions."""
    z = -1.0 if polarity == "minimum" else 1.0
    return BasinCenter(
        center_id=center_id,
        polarity=polarity,
        position=(0.0, 0.0, z),
        value=z,
        is_effective=True,
        vertex_id=-1,
        origin_id=None,
        net_index=1,
        member_count=1,
    )


# A canonical valid minimum basin: centre MIN_A bounded by saddles S1..S3
# over maxima M1..M3, with the descent chain MIN_A <- S1 ... S1,S2 -> MIN_B,
# S2,S3 -> MIN_C, S3,S1 -> MIN_A closing at the centre.
_ASCENT = [
    _conn("SAD_1", "MAX_1", 0),
    _conn("SAD_2", "MAX_1", 0),
    _conn("SAD_2", "MAX_2", 0),
    _conn("SAD_3", "MAX_2", 0),
    _conn("SAD_3", "MAX_3", 0),
    _conn("SAD_1", "MAX_3", 0),
]
_DESCENT = [
    _desc("SAD_1", "MIN_A", 0),
    _desc("SAD_3", "MIN_A", 1),
    _desc("SAD_1", "MIN_B", 1),
    _desc("SAD_2", "MIN_B", 1),
    _desc("SAD_2", "MIN_C", 1),
    _desc("SAD_3", "MIN_C", 0),
]


def _min_basin(arcs: list[MaxConnection]) -> MinimumBasin:
    return MinimumBasin(minimum_id="MIN_A", boundary_arcs=arcs)


class TestMinimumBasinCycle:
    def test_valid_canonical_basin(self) -> None:
        basin = _min_basin(list(_ASCENT))
        verdict = validate_minimum_basin(basin, _DESCENT)
        assert verdict["valid"] is True
        assert verdict["reasons"] == []
        cycle = verdict["cycle"]
        # Alternating saddle/max, starting at a saddle, length 6.
        assert cycle[0] == "SAD_1"
        assert len(cycle) == 6
        assert cycle[::2] == ["SAD_1", "SAD_2", "SAD_3"] or cycle[::2] == [
            "SAD_1",
            "SAD_3",
            "SAD_2",
        ]

    def test_dangling_endpoint_is_invalid(self) -> None:
        arcs = list(_ASCENT)
        arcs[0] = _conn("SAD_1", None, 0)
        verdict = validate_minimum_basin(_min_basin(arcs), _DESCENT)
        assert not verdict["valid"]
        assert any("no maximum endpoint" in r for r in verdict["reasons"])

    def test_repeated_saddle_endpoint_is_invalid(self) -> None:
        # SAD_1 carries three arcs: degree 3 breaks the closed-boundary law.
        arcs = [
            _conn("SAD_1", "MAX_1", 0),
            _conn("SAD_2", "MAX_1", 0),
            _conn("SAD_2", "MAX_2", 0),
            _conn("SAD_3", "MAX_2", 0),
            _conn("SAD_3", "MAX_3", 0),
            _conn("SAD_1", "MAX_3", 0),
            _conn("SAD_1", "MAX_3", 1),
        ]
        verdict = validate_minimum_basin(_min_basin(arcs), _DESCENT)
        assert not verdict["valid"]
        assert any(
            "boundary saddle SAD_1 carries 3 boundary arc(s)" in r
            for r in verdict["reasons"]
        )

    def test_open_chain_far_degree_one_is_invalid(self) -> None:
        arcs = [_conn("SAD_1", "MAX_1", 0), _conn("SAD_2", "MAX_2", 0)]
        verdict = validate_minimum_basin(_min_basin(arcs), _DESCENT)
        assert not verdict["valid"]
        assert any("requires exactly 2" in r for r in verdict["reasons"])

    def test_two_disjoint_cycles_are_invalid(self) -> None:
        arcs = [
            _conn("SAD_1", "MAX_1", 0),
            _conn("SAD_1", "MAX_1", 1),
            _conn("SAD_2", "MAX_2", 0),
            _conn("SAD_2", "MAX_2", 1),
            _conn("SAD_3", "MAX_3", 0),
            _conn("SAD_3", "MAX_3", 1),
        ]
        verdict = validate_minimum_basin(_min_basin(arcs), _DESCENT)
        assert not verdict["valid"]
        assert any("more than one cycle" in r for r in verdict["reasons"])

    def test_degenerate_two_arc_cycle_is_valid(self) -> None:
        # Two parallel branches of one saddle onto one maximum: a legal
        # 2-cycle (every vertex degree 2).
        arcs = [_conn("SAD_1", "MAX_1", 0), _conn("SAD_1", "MAX_1", 1)]
        descent = [_desc("SAD_1", "MIN_A", 0)]
        verdict = validate_minimum_basin(_min_basin(arcs), descent)
        assert verdict["valid"], verdict["reasons"]

    def test_broken_cross_table_closure_is_invalid(self) -> None:
        # Descent table missing the S2/S3 shared minimum MIN_C.
        broken = [d for d in _DESCENT if d.min_id != "MIN_C"]
        verdict = validate_minimum_basin(_min_basin(list(_ASCENT)), broken)
        assert not verdict["valid"]
        assert any("share no common connected branch" in r for r in verdict["reasons"])

    def test_boundary_not_closing_at_center_is_invalid(self) -> None:
        # Remove SAD_3's branch into the centre MIN_A.
        broken = [
            d for d in _DESCENT if not (d.saddle_id == "SAD_3" and d.min_id == "MIN_A")
        ]
        verdict = validate_minimum_basin(_min_basin(list(_ASCENT)), broken)
        assert not verdict["valid"]
        assert any("does not close at minimum MIN_A" in r for r in verdict["reasons"])


class TestMaximumBasinCycle:
    def test_valid_dual_basin(self) -> None:
        # Centre MAX_1 bounded by a 4-arc descent ring over minima MIN_B/MIN_C,
        # ascent closure through the shared maximum MAX_1.
        boundary = [
            _desc("SAD_1", "MIN_B", 0),
            _desc("SAD_2", "MIN_B", 0),
            _desc("SAD_2", "MIN_C", 1),
            _desc("SAD_1", "MIN_C", 1),
        ]
        ascent = [_conn("SAD_1", "MAX_1", 0), _conn("SAD_2", "MAX_1", 0)]
        basin = MaximumBasin(maximum_id="MAX_1", boundary_arcs=boundary)
        verdict = validate_maximum_basin(basin, ascent)
        assert verdict["valid"], verdict["reasons"]

    def test_missing_ascent_closure_is_invalid(self) -> None:
        boundary = [
            _desc("SAD_1", "MIN_B", 0),
            _desc("SAD_2", "MIN_B", 0),
            _desc("SAD_2", "MIN_C", 1),
            _desc("SAD_1", "MIN_C", 1),
        ]
        basin = MaximumBasin(maximum_id="MAX_1", boundary_arcs=boundary)
        verdict = validate_maximum_basin(basin, [])
        assert not verdict["valid"]
        assert any("does not close at maximum MAX_1" in r for r in verdict["reasons"])


class TestAggregator:
    def test_report_shape_and_global_verdict(self) -> None:
        # Self-contained ring: MIN_A bounded by SAD_1/SAD_2 over MAX_1/MAX_2,
        # both boundary saddles draining into the centre.
        ascent = [
            _conn("SAD_1", "MAX_1", 0),
            _conn("SAD_2", "MAX_1", 0),
            _conn("SAD_2", "MAX_2", 0),
            _conn("SAD_1", "MAX_2", 0),
        ]
        descent = [_desc("SAD_1", "MIN_A", 0), _desc("SAD_2", "MIN_A", 0)]
        minima = find_minimum_basins(ascent, [_center("MIN_A", "minimum")], descent)
        maxima: dict = {}
        report = validate_basin_topology(minima, maxima, ascent, descent)
        assert report["minimum"]["n_basins"] == len(minima) == 1
        assert report["minimum"]["per_basin"]["MIN_A"]["valid"] is True
        assert report["maximum"]["n_basins"] == 0
        assert report["valid"] is True


class TestSphereViewerOptInToggle:
    """The viewer's ``Check Valid Basins`` toggle defaults to off and gates validation."""

    def test_viewer_toggle_defaults_off_and_gates_validation(self) -> None:
        import ast
        import pathlib

        src = (
            pathlib.Path(__file__).resolve().parent.parent
            / "gba_topology2"
            / "src"
            / "sphere_viewer.py"
        ).read_text(encoding="utf-8")

        assert "state.validate_basin_topology_enabled = False" in src
        assert "state.validate_basin_topology_enabled = True" not in src
        assert 'v_model=("validate_basin_topology_enabled",)' in src
        assert 'v_if="validate_basin_topology_enabled"' in src

        # Both _ensure_maximum_basins and _ensure_minimum_basins must gate
        # validate_basin_topology(...) behind ``if state.validate_basin_topology_enabled:``.
        tree = ast.parse(src)
        for fn_name in ("_ensure_maximum_basins", "_ensure_minimum_basins"):
            fn = next(
                (
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == fn_name
                ),
                None,
            )
            assert fn is not None, f"{fn_name} not found"
            guarded = any(
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Attribute)
                and node.test.attr == "validate_basin_topology_enabled"
                and any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "validate_basin_topology"
                    for call in ast.walk(node)
                )
                for node in ast.walk(fn)
            )
            assert guarded, (
                f"{fn_name} must gate validate_basin_topology() on "
                "state.validate_basin_topology_enabled"
            )
