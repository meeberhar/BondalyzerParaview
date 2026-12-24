"""Unit tests for the separation-distance matrix."""

import math

import numpy as np

from gba_topology2.src.max_connection import ConnectionTarget
from gba_topology2.src.saddle_launch import SaddleLaunchSeed
from gba_topology2.src.separation_matrix import (
    build_separation_matrix,
    candidate_ids_for,
    candidate_map,
)


def _seed(saddle_id: str, fold_order: int = 2) -> SaddleLaunchSeed:
    return SaddleLaunchSeed(
        saddle_id=saddle_id,
        saddle_position=(0.0, 0.0, 1.0),
        saddle_value=0.0,
        vertex_id=-1,
        multiplicity=fold_order - 1,
        fold_order=fold_order,
        index_agrees=True,
    )


def _target(
    cp_id: str, polarity: str, colat_deg: float, az_deg: float
) -> ConnectionTarget:
    t = math.radians(colat_deg)
    p = math.radians(az_deg)
    return ConnectionTarget(
        cp_id=cp_id,
        polarity=polarity,
        position=np.array(
            [math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)],
            dtype=np.float64,
        ),
        value=0.0,
    )


def test_simple_saddle_gets_two_nearest_maxima_and_minima() -> None:
    """A k = 2 saddle designates the two closest maxima and two closest minima."""
    targets = [
        _target("MAX_A", "maximum", 10.0, 0.0),
        _target("MAX_B", "maximum", 20.0, 0.0),
        _target("MAX_C", "maximum", 30.0, 0.0),
        _target("MIN_A", "minimum", 15.0, 90.0),
        _target("MIN_B", "minimum", 25.0, 90.0),
        _target("MIN_C", "minimum", 35.0, 90.0),
    ]
    matrix = build_separation_matrix([_seed("SAD_1", 2)], targets)
    assert matrix.max_candidates["SAD_1"] == ("MAX_A", "MAX_B")
    assert matrix.min_candidates["SAD_1"] == ("MIN_A", "MIN_B")


def test_higher_fold_order_gets_more_candidates() -> None:
    """A k = 3 saddle designates three maxima and three minima."""
    targets = [
        _target("MAX_A", "maximum", 10.0, 0.0),
        _target("MAX_B", "maximum", 20.0, 0.0),
        _target("MAX_C", "maximum", 30.0, 0.0),
        _target("MAX_D", "maximum", 40.0, 0.0),
        _target("MIN_A", "minimum", 15.0, 90.0),
        _target("MIN_B", "minimum", 25.0, 90.0),
        _target("MIN_C", "minimum", 35.0, 90.0),
        _target("MIN_D", "minimum", 45.0, 90.0),
    ]
    matrix = build_separation_matrix([_seed("SAD_1", 3)], targets)
    assert matrix.max_candidates["SAD_1"] == ("MAX_A", "MAX_B", "MAX_C")
    assert matrix.min_candidates["SAD_1"] == ("MIN_A", "MIN_B", "MIN_C")


def test_effective_cp_is_included_only_when_it_ranks_in_top_k() -> None:
    """An effective CP is an ordinary row; it is a candidate only if it ranks."""
    targets = [
        _target("MAX_A", "maximum", 10.0, 0.0),
        _target("E-MAX_MC1", "maximum", 15.0, 0.0),
        _target("MAX_B", "maximum", 20.0, 0.0),
        _target("MAX_C", "maximum", 30.0, 0.0),
    ]
    matrix = build_separation_matrix([_seed("SAD_1", 2)], targets)
    assert matrix.max_candidates["SAD_1"] == ("MAX_A", "E-MAX_MC1")


def test_ties_break_deterministically_by_id() -> None:
    """Equal distances resolve by id, independent of input order."""
    targets = [
        _target("MAX_B", "maximum", 20.0, 0.0),
        _target("MAX_A", "maximum", 20.0, 0.0),
    ]
    matrix = build_separation_matrix([_seed("SAD_1", 2)], targets)
    assert matrix.max_candidates["SAD_1"] == ("MAX_A", "MAX_B")


def test_empty_pool_yields_empty_candidates() -> None:
    """No extrema means no candidates, not a crash."""
    matrix = build_separation_matrix([_seed("SAD_1", 2)], [])
    assert matrix.max_candidates["SAD_1"] == ()
    assert matrix.min_candidates["SAD_1"] == ()
    assert matrix.max_ids == ()
    assert matrix.min_ids == ()


def test_candidate_helpers_return_the_right_polarity() -> None:
    """candidate_ids_for and candidate_map expose the matrix by polarity."""
    targets = [
        _target("MAX_A", "maximum", 10.0, 0.0),
        _target("MIN_A", "minimum", 15.0, 90.0),
    ]
    matrix = build_separation_matrix([_seed("SAD_1", 2)], targets)
    assert candidate_ids_for(matrix, "SAD_1", "maximum") == frozenset({"MAX_A"})
    assert candidate_ids_for(matrix, "SAD_1", "minimum") == frozenset({"MIN_A"})
    assert candidate_ids_for(matrix, "SAD_1", "saddle") == frozenset()
    assert candidate_map(matrix, "maximum") == {"SAD_1": frozenset({"MAX_A"})}
    assert candidate_map(matrix, "minimum") == {"SAD_1": frozenset({"MIN_A"})}
