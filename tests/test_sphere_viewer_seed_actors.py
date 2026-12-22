"""Unit tests for the launch-seed actor factory.

The factory exists because the scene now draws two sets of seed stubs: verified
seeds at full opacity, and provisional seeds (a ring that balanced cleanly at a
fold order disagreeing with the reduction's index) faded. Both must share the
ascent/descent hues, so the colour is a parameter and the only visual difference
is opacity.

Headless: builds a real vtkRenderer and inspects the actors, no render window.
"""

import math

import numpy as np
import pytest
from vtkmodules.vtkRenderingCore import vtkRenderer

from gba_topology2.src.sphere_frame import angular_distance
from gba_topology2.src.sphere_viewer import (
    ASCENT_RGB,
    DESCENT_RGB,
    LAUNCH_SEED_LENGTH_DEG,
    UNVERIFIED_OPACITY,
    _make_seed_actor,
    launch_seed_stub_endpoint,
)


def test_actor_is_registered_and_hidden_by_default() -> None:
    """Nothing is drawn until Step 9 fills the polydata and opens the gate."""
    renderer = vtkRenderer()
    assert renderer.GetActors().GetNumberOfItems() == 0

    poly, actor = _make_seed_actor(renderer, ASCENT_RGB)

    assert renderer.GetActors().GetNumberOfItems() == 1
    assert not actor.GetVisibility()
    assert poly.GetNumberOfPoints() == 0


def test_actor_uses_the_given_colour() -> None:
    """Ascent and descent actors take their hues from the shared constants."""
    renderer = vtkRenderer()
    _, ascent = _make_seed_actor(renderer, ASCENT_RGB)
    _, descent = _make_seed_actor(renderer, DESCENT_RGB)

    assert ascent.GetProperty().GetColor() == pytest.approx(ASCENT_RGB, abs=1e-6)
    assert descent.GetProperty().GetColor() == pytest.approx(DESCENT_RGB, abs=1e-6)


def test_verified_actor_is_opaque() -> None:
    """The default is solid: a converged seed is certified, not provisional."""
    _, actor = _make_seed_actor(vtkRenderer(), ASCENT_RGB)
    assert actor.GetProperty().GetOpacity() == pytest.approx(1.0, abs=1e-6)


def test_provisional_actor_is_faded() -> None:
    """Unverified seeds differ only in opacity, not hue."""
    _, actor = _make_seed_actor(vtkRenderer(), ASCENT_RGB, opacity=UNVERIFIED_OPACITY)
    assert actor.GetProperty().GetOpacity() == pytest.approx(
        UNVERIFIED_OPACITY, abs=1e-6
    )
    assert actor.GetProperty().GetColor() == pytest.approx(ASCENT_RGB, abs=1e-6)


def test_each_call_returns_an_independent_pipeline() -> None:
    """Filling one actor's polydata must not touch the others.

    The four seed actors are filled from separate point/cell arrays in Step 9;
    sharing a polydata between them would mix verified and provisional geometry.
    """
    renderer = vtkRenderer()
    poly_a, actor_a = _make_seed_actor(renderer, ASCENT_RGB)
    poly_b, actor_b = _make_seed_actor(renderer, ASCENT_RGB)

    assert poly_a is not poly_b
    assert actor_a is not actor_b
    assert renderer.GetActors().GetNumberOfItems() == 2


def test_launch_seed_stub_length_is_fixed_five_degrees() -> None:
    """The stub is a fixed 5 deg arc from the saddle, not the ring radius."""
    assert LAUNCH_SEED_LENGTH_DEG == pytest.approx(5.0)
    radius = 0.4127
    saddle = np.array([0.0, 0.0, radius])
    # Two ports at very different ring radii, same direction: the stub endpoint
    # must be the same point, 5 deg from the saddle.
    near = np.array([0.0, math.sin(math.radians(2.0)), math.cos(math.radians(2.0))])
    far = np.array([0.0, math.sin(math.radians(20.0)), math.cos(math.radians(20.0))])
    end_near = np.array(
        launch_seed_stub_endpoint(saddle, near * radius, radius), dtype=np.float64
    )
    end_far = np.array(
        launch_seed_stub_endpoint(saddle, far * radius, radius), dtype=np.float64
    )
    assert np.allclose(end_near, end_far, atol=1e-12)
    assert angular_distance(end_near, saddle) == pytest.approx(
        math.radians(5.0), abs=1e-9
    )
    assert np.linalg.norm(end_near) == pytest.approx(radius, rel=1e-12)


def test_launch_seed_stub_follows_the_branch_direction() -> None:
    """The stub points along the port's tangent direction from the saddle."""
    radius = 1.0
    saddle = np.array([0.0, 0.0, radius])
    port = np.array([math.sin(math.radians(15.0)), 0.0, math.cos(math.radians(15.0))])
    end = np.array(
        launch_seed_stub_endpoint(saddle, port * radius, radius), dtype=np.float64
    )
    # The endpoint lies in the x-z plane on the +x side of the saddle.
    assert end[1] == pytest.approx(0.0, abs=1e-12)
    assert end[0] > 0.0
    assert angular_distance(end, saddle) == pytest.approx(
        math.radians(LAUNCH_SEED_LENGTH_DEG), abs=1e-9
    )


def test_launch_seed_stub_degenerate_inputs_return_saddle() -> None:
    """A saddle at the centre or a port coincident with it is a no-op."""
    radius = 1.0
    saddle = np.array([0.0, 0.0, radius])
    assert launch_seed_stub_endpoint(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), radius
    ) == pytest.approx((0.0, 0.0, 0.0))
    assert launch_seed_stub_endpoint(saddle, saddle, radius) == pytest.approx(
        tuple(saddle)
    )


def test_chain_refined_boundary_walks_ring_order() -> None:
    """Curves are saddle-first; a step leaving a curve's ENDPOINT reverses it.

    The ring 0 -> 1 -> 2 -> 0 is chained from three curves. Two are stored in
    walk direction (saddle == src) and one backwards (saddle == dst), which is
    the convention ``_walk_points`` uses for the Step 3 arcs: the chain must
    reverse that curve to stay continuous.
    """
    from gba_topology2.src.sphere_viewer import chain_refined_boundary

    curves = [
        ("S1[0]", "S1", "T1", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        ("S2[0]", "T1", "S2", [[0.0, 1.0, 0.0], [0.1, 0.9, 0.0]]),  # stored T1->S2
        ("S3[0]", "S3", "S2", [[-1.0, 0.0, 0.0], [0.1, 0.9, 0.0]]),  # stored S3->S2
    ]
    # The ring is the node walk; edge i joins node i to node i+1 (cyclically).
    nodes = ["S1", "T1", "S2", "S3"]
    edges = ["S1[0]", "S2[0]", "S3[0]"]
    # Steps: S1->T1 (curve stored S1-first: forward), T1->S2 (stored T1-first:
    # forward), S2->S3 (stored S3-first: REVERSED to stay continuous). Each
    # curve after the first shares its first point with the walk so far, and
    # the chain drops that duplicate -- the same rule _walk_points applies.
    out = chain_refined_boundary(nodes, edges, curves)
    assert out == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.9, 0.0], [-1.0, 0.0, 0.0]]


def test_chain_refined_boundary_reverses_backwards_curve() -> None:
    """A curve whose saddle is the step's DESTINATION is traversed backwards."""
    from gba_topology2.src.sphere_viewer import chain_refined_boundary

    curves = [("S1[0]", "S1", "T0", [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])]
    out = chain_refined_boundary(["T0", "S1", "X"], ["S1[0]"], curves)
    assert out == [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]


def test_chain_refined_boundary_skips_missing_and_short() -> None:
    """A synthetic chord (no curve) and a 1-point curve leave gaps, not crashes."""
    from gba_topology2.src.sphere_viewer import chain_refined_boundary

    curves = [
        ("S1[0]", "S1", "T0", [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]),
        ("S2[0]", "S2", "T1", [[0.0, 1.0, 0.0]]),  # too short
    ]
    nodes = ["S1", "T0", "S2", "T1"]
    edges = ["S1[0]", "chord:T0->S2", "S2[0]"]
    out = chain_refined_boundary(nodes, edges, curves)
    assert out == [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]


def test_chain_refined_boundary_empty_inputs() -> None:
    """Degenerate rings (fewer than 3 nodes) chain to nothing."""
    from gba_topology2.src.sphere_viewer import chain_refined_boundary

    assert chain_refined_boundary([], [], []) == []
    assert (
        chain_refined_boundary(["A", "B"], ["e"], [("e", "A", "B", [[0, 0, 1]])]) == []
    )
