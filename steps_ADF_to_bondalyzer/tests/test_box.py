"""Tests for :mod:`boxmaker.box` -- the frame transform and box fitting."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from boxmaker.box import (
    DEFAULT_ORTHOTOL,
    Box,
    BoxGeometryError,
    Frame,
    compute_box,
    make_frame,
)
from boxmaker.numeric import Vec3
from boxmaker.runfile import Atom, parse_runfile

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def atom(index: int, symbol: str, x: float, y: float, z: float) -> Atom:
    """Build an :class:`Atom` for the tests."""
    return Atom(index=index, symbol=symbol, xyz=(x, y, z), line=index + 7)


CUBE = (
    atom(1, "C", 0.0, 0.0, 0.0),
    atom(2, "C", 2.0, 0.0, 0.0),
    atom(3, "C", 0.0, 3.0, 0.0),
    atom(4, "C", 0.0, 0.0, 4.0),
)


# --------------------------------------------------------------------------- frame


def test_make_frame_normalises() -> None:
    """Non-unit input vectors are normalised to unit length."""
    frame = make_frame((2, 0, 0), (0, 3, 0), (0, 0, 4))
    for unit in frame.units:
        assert math.isclose(np.linalg.norm(np.asarray(unit)), 1.0, rel_tol=1e-12)
    assert frame.u1 == (1.0, 0.0, 0.0)
    assert frame.u2 == (0.0, 1.0, 0.0)
    assert frame.u3 == (0.0, 0.0, 1.0)


def test_make_frame_direction_is_preserved() -> None:
    """Normalising keeps the direction, including signs."""
    frame = make_frame((-2, 0, 0), (0, 0, 5), (0, 1, 0))
    assert frame.u1 == (-1.0, 0.0, 0.0)
    assert frame.u2 == (0.0, 0.0, 1.0)
    assert frame.u3 == (0.0, 1.0, 0.0)


def test_make_frame_orthogonality_measure_is_reported() -> None:
    """An exactly orthogonal triple reports zero off-diagonal dot product."""
    assert make_frame(*IDENTITY).max_offdiag_dot == 0.0


def test_make_frame_rejects_non_orthogonal() -> None:
    """A 45-degree pair is refused, naming the vectors."""
    with pytest.raises(BoxGeometryError, match="v1 and v2 are not orthogonal"):
        make_frame((1, 0, 0), (1, 1, 0), (0, 0, 1))


def test_make_frame_rejects_zero_vector() -> None:
    """A zero-length vector cannot define an edge."""
    with pytest.raises(BoxGeometryError, match="v2 has zero length"):
        make_frame((1, 0, 0), (0, 0, 0), (0, 1, 0))


def test_make_frame_rejects_non_finite() -> None:
    """NaN and inf components are refused."""
    with pytest.raises(BoxGeometryError, match="non-finite"):
        make_frame((float("nan"), 0, 0), (0, 1, 0), (0, 0, 1))


def test_make_frame_rejects_bad_tolerance() -> None:
    """A non-positive orthogonality tolerance is an error."""
    with pytest.raises(BoxGeometryError, match="orthotol must be > 0"):
        make_frame(*IDENTITY, orthotol=0.0)


def test_make_frame_tolerance_is_configurable() -> None:
    """A loose tolerance accepts a slightly skewed triple."""
    skewed = 1e-4
    frame = make_frame((1, 0, 0), (skewed, 1, 0), (0, 0, 1), orthotol=1e-2)
    assert frame.max_offdiag_dot == pytest.approx(skewed / math.sqrt(1 + skewed**2))
    with pytest.raises(BoxGeometryError):
        make_frame((1, 0, 0), (skewed, 1, 0), (0, 0, 1), orthotol=1e-9)


def test_default_orthotol_accepts_hand_typed_triples() -> None:
    """The shipped default is 1e-4: hand-typed vectors must pass.

    A (1,1,1)-family frame typed to six decimals has off-diagonal dot
    products near 5e-7; the old 1e-8 default refused it.
    """
    assert DEFAULT_ORTHOTOL == 1e-4
    v1 = (0.788675, -0.211325, -0.57735)
    v2 = (-0.211325, 0.788675, -0.57735)
    v3 = (0.57735, 0.57735, 0.57735)
    frame = make_frame(v1, v2, v3)
    assert frame.max_offdiag_dot < DEFAULT_ORTHOTOL


def test_default_orthotol_still_refuses_skewed_frames() -> None:
    """Loosening the default to 1e-4 must not admit real skew."""
    with pytest.raises(BoxGeometryError, match="not orthogonal"):
        make_frame((1.0, 0.0, 0.0), (1e-3, 1.0, 0.0), (0.0, 0.0, 1.0))


def test_frame_handedness() -> None:
    """Right- and left-handed triples are distinguished."""
    assert make_frame(*IDENTITY).is_right_handed
    assert not make_frame((1, 0, 0), (0, 1, 0), (0, 0, -1)).is_right_handed


def test_frame_round_trip() -> None:
    """``to_native`` inverts ``to_frame`` for an orthonormal frame."""
    frame = make_frame((0, 0, 1), (1, 0, 0), (0, 1, 0))
    point = np.array([1.5, -2.25, 3.125])
    back = np.asarray(frame.to_native(frame.to_frame(point)[0]))
    assert np.allclose(back, point, atol=1e-12)


def test_frame_to_frame_is_the_dot_product() -> None:
    """The new coordinates are the projections onto the unit vectors."""
    frame = make_frame((0, 0, 1), (1, 0, 0), (0, 1, 0))
    local = frame.to_frame([1.0, 2.0, 3.0])
    assert np.allclose(local, [[3.0, 1.0, 2.0]])


# ------------------------------------------------------------------------ identity


def test_identity_frame_matches_componentwise_min_max() -> None:
    """With v=xyz the box is the componentwise extrema, padded on each side."""
    box = compute_box(CUBE, *IDENTITY, pad=1.0)
    assert box.local_min == (0.0, 0.0, 0.0)
    assert box.local_max == (2.0, 3.0, 4.0)
    assert box.origin_local == (-1.0, -1.0, -1.0)
    assert box.far_local == (3.0, 4.0, 5.0)
    assert box.lengths == (4.0, 5.0, 6.0)
    # Identity frame: native origin equals the local origin.
    assert box.origin == (-1.0, -1.0, -1.0)


def test_length_is_span_plus_two_pad() -> None:
    """Each edge is the atom span plus padding on both sides."""
    for pad in (0.0, 0.25, 1.0, 7.5):
        box = compute_box(CUBE, *IDENTITY, pad=pad)
        expected = tuple(span + 2 * pad for span in (2.0, 3.0, 4.0))
        assert box.lengths == pytest.approx(expected)
        assert box.origin == pytest.approx((-pad, -pad, -pad))


def test_pad_zero_gives_a_tight_box() -> None:
    """Zero padding puts the origin exactly on the minima."""
    box = compute_box(CUBE, *IDENTITY, pad=0.0)
    assert box.origin == (0.0, 0.0, 0.0)
    assert box.lengths == (2.0, 3.0, 4.0)


def test_negative_pad_is_rejected() -> None:
    """Negative padding would invert the box and is refused."""
    with pytest.raises(BoxGeometryError, match="pad must be >= 0"):
        compute_box(CUBE, *IDENTITY, pad=-0.1)


def test_non_finite_pad_is_rejected() -> None:
    """An infinite padding is refused."""
    with pytest.raises(BoxGeometryError, match="pad must be finite"):
        compute_box(CUBE, *IDENTITY, pad=float("inf"))


def test_empty_atom_list_is_rejected() -> None:
    """A box cannot be fitted to no atoms."""
    with pytest.raises(BoxGeometryError, match="no atoms supplied"):
        compute_box((), *IDENTITY, pad=1.0)


def test_atom_indices_are_sorted() -> None:
    """The fitted atom indices are recorded in ascending order."""
    box = compute_box((CUBE[3], CUBE[0], CUBE[2]), *IDENTITY, pad=1.0)
    assert box.atom_indices == (1, 3, 4)


# ------------------------------------------------------------------- single atom


def test_single_atom_gives_a_cube_of_twice_the_pad() -> None:
    """A one-atom subset has zero span, so every edge is ``2 * pad``."""
    box = compute_box((atom(1, "B", 1.0, 2.0, 3.0),), *IDENTITY, pad=1.5)
    assert box.lengths == pytest.approx((3.0, 3.0, 3.0))
    assert box.origin == pytest.approx((-0.5, 0.5, 1.5))
    assert box.local_span == (0.0, 0.0, 0.0)


def test_single_atom_without_pad_is_degenerate() -> None:
    """Zero pad on one atom gives a zero-volume box, which is legal."""
    box = compute_box((atom(1, "B", 1.0, 2.0, 3.0),), *IDENTITY, pad=0.0)
    assert box.lengths == (0.0, 0.0, 0.0)
    assert box.volume == 0.0
    assert box.origin == (1.0, 2.0, 3.0)


# ------------------------------------------------------------------- rotated box


def test_rotated_frame_is_a_rigid_rotation_of_the_same_box() -> None:
    """Permuting the axes preserves volume and maps the origin consistently."""
    box = compute_box(CUBE, *IDENTITY, pad=1.0)
    # x1 -> z, y1 -> x, z1 -> y is a proper rotation (right handed).
    rotated = compute_box(CUBE, (0, 0, 1), (1, 0, 0), (0, 1, 0), pad=1.0)
    assert rotated.frame.is_right_handed
    assert rotated.volume == pytest.approx(box.volume)
    assert sorted(round(value, 9) for value in rotated.lengths) == sorted(
        round(value, 9) for value in box.lengths
    )
    # The local origin maps back to the reported native origin.
    assert np.allclose(
        np.asarray(rotated.frame.to_native(rotated.origin_local)),
        np.asarray(rotated.origin),
        atol=1e-12,
    )


def test_origin_projection_round_trip() -> None:
    """Projecting the native origin back into the frame gives ``origin_local``."""
    cases: list[tuple[Vec3, Vec3, Vec3]] = [
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 0.0, 1.4142135623730951)),
    ]
    for frame_vectors in cases:
        box = compute_box(CUBE, *frame_vectors, pad=0.7)
        local = box.frame.to_frame(np.asarray(box.origin))[0]
        assert np.allclose(local, np.asarray(box.origin_local), atol=1e-12)


def test_box_encloses_every_selected_atom() -> None:
    """Every atom lies inside the padded box, in the box frame."""
    rng = np.random.default_rng(20261125)
    points = rng.normal(scale=5.0, size=(40, 3))
    atoms = tuple(atom(i + 1, "C", *coords) for i, coords in enumerate(points.tolist()))
    frame_vectors = ((1, 1, 0), (1, -1, 0), (0, 0, 1.4142135623730951))
    box = compute_box(atoms, *frame_vectors, pad=1.0)
    local = box.frame.to_frame(points)
    low = np.asarray(box.origin_local)
    high = np.asarray(box.far_local)
    assert np.all(local >= low - 1e-12)
    assert np.all(local <= high + 1e-12)
    # The box is tight: each face is exactly one pad away from an atom.
    assert np.any(np.isclose(local.min(axis=0), low + 1.0, atol=1e-12))
    assert np.any(np.isclose(local.max(axis=0), high - 1.0, atol=1e-12))


def test_negative_coordinates() -> None:
    """A subset entirely in the negative octant is handled."""
    atoms = (atom(1, "C", -5.0, -6.0, -7.0), atom(2, "C", -1.0, -2.0, -3.0))
    box = compute_box(atoms, *IDENTITY, pad=1.0)
    assert box.origin == pytest.approx((-6.0, -7.0, -8.0))
    assert box.lengths == pytest.approx((6.0, 6.0, 6.0))


def test_planar_subset_is_not_an_error() -> None:
    """A flat subset gives a zero span on the normal, and length ``2 * pad``."""
    atoms = (
        atom(1, "C", 0.0, 0.0, 0.0),
        atom(2, "C", 2.0, 0.0, 0.0),
        atom(3, "C", 0.0, 2.0, 0.0),
    )
    box = compute_box(atoms, *IDENTITY, pad=0.5)
    assert box.lengths == pytest.approx((3.0, 3.0, 1.0))


def test_scaled_vectors_do_not_change_the_box() -> None:
    """Edge lengths come from the atom span, not the magnitude of v."""
    tight = compute_box(CUBE, (1, 0, 0), (0, 1, 0), (0, 0, 1), pad=1.0)
    scaled = compute_box(CUBE, (7, 0, 0), (0, 0.25, 0), (0, 0, 99), pad=1.0)
    assert scaled.lengths == pytest.approx(tight.lengths)
    assert scaled.origin == pytest.approx(tight.origin)


def test_flipping_an_axis_moves_the_origin() -> None:
    """Reversing one direction flips which end of that axis is the origin."""
    forward = compute_box(CUBE, (1, 0, 0), (0, 1, 0), (0, 0, 1), pad=1.0)
    flipped = compute_box(CUBE, (-1, 0, 0), (0, 1, 0), (0, 0, 1), pad=1.0)
    assert flipped.lengths == pytest.approx(forward.lengths)
    # The new origin is the old far corner reflected on axis 1.
    assert flipped.origin[0] == pytest.approx(forward.far_local[0])
    assert flipped.origin[1] == pytest.approx(forward.origin[1])


# ------------------------------------------------------------------- derived data


def test_centre_is_the_box_middle() -> None:
    """The centre is the origin plus half of each edge."""
    box = compute_box(CUBE, *IDENTITY, pad=1.0)
    assert box.centre == pytest.approx((1.0, 1.5, 2.0))


def test_volume_is_the_product_of_edges() -> None:
    """Volume multiplies the three edge lengths."""
    box = compute_box(CUBE, *IDENTITY, pad=1.0)
    assert box.volume == pytest.approx(4.0 * 5.0 * 6.0)


def test_corners_include_origin_and_far_corner() -> None:
    """The corner list starts at the origin and contains the far corner."""
    box = compute_box(CUBE, *IDENTITY, pad=1.0)
    corners = box.corners()
    assert corners.shape == (8, 3)
    assert np.allclose(corners[0], np.asarray(box.origin))
    assert np.allclose(corners[-1], np.asarray(box.far_local))
    assert np.allclose(corners[:, 0].min(), box.origin[0], atol=1e-12)
    assert np.allclose(corners[:, 0].max(), box.far_local[0], atol=1e-12)


def test_box_is_an_immutable_value_object(mini_deck: Path) -> None:
    """Boxes compare by value, so results can be asserted directly."""
    atoms = parse_runfile(mini_deck).atoms
    first = compute_box(atoms, *IDENTITY, pad=1.0)
    second = compute_box(atoms, *IDENTITY, pad=1.0)
    assert first == second
    assert isinstance(first, Box)
    assert first.frame == second.frame
    with pytest.raises(FrozenInstanceError):
        first.pad = 3.0  # type: ignore[misc]


def test_frame_defaults_are_documented() -> None:
    """A hand-built Frame defaults its orthogonality measure to zero."""
    frame = Frame(u1=(1.0, 0.0, 0.0), u2=(0.0, 1.0, 0.0), u3=(0.0, 0.0, 1.0))
    assert frame.max_offdiag_dot == 0.0
    assert np.allclose(frame.rows, np.eye(3))
