"""Refinement level 2: a smooth curve through evenly spaced nodes of a level-1 path.

Level 1 (:mod:`gba_topology2.src.connection_refine`) follows the field. It answers
"where does the gradient actually go?", and the answer it returns is a polyline
sampled one mesh pitch at a time -- so it carries everything the integrator
carried: the sawtooth of a wide flat ridge, the kink where a leg hands over to its
straight closing arc, the wiggle of an interpolant whose gradient is noise over a
few pitches. All of that is real about the *integration*. Almost none of it is
real about the *connection*, which is what the 3D picture is for.

Level 2 throws the integration away and keeps the geometry. It takes the level-1
polyline, picks a small set of nodes that say where the connection GOES, and
replaces everything between them with one smooth spherical curve. The node spacing
is a low-pass filter's cutoff: features longer than it survive, features shorter
than it are interpolation noise and are removed.

Three kinds of node, and the reason each exists:

- **Evenly spaced** along the arc, every :data:`NODE_PITCH` mesh pitches -- a
  ceiling, tightened so every span between pinned nodes is divided into at least
  :data:`MIN_INTERVAL_SEGMENTS` arcs. These carry the shape: a connection that bows
  across a basin is sampled where the bow is, not where the integrator happened to
  stop.
- **At the centre of every excision region the path transits**, plus a node a
  pitch or two OUTSIDE the region on the way in and on the way out. A path crossing
  a critical point's disc is carried across it by construction -- the field inside
  is declared degenerate, so nothing between the two boundary ports is determined
  by the field. Pinning the centre makes the curve pass through the CP the topology
  names (the connection is *about* that point), and pinning the two outside points
  fixes where the carry starts and ends. Without the outside nodes the spline
  takes a shortcut across the disc and the connection visibly misses the CP.
- **Bracketing every kink**: nodes on either side of a sharp turn, and deliberately
  NOT one at the turn. A kink is where the level-1 path changed direction
  abruptly; a node AT the kink pins the kink and the curve reproduces it. Nodes on
  either side make the fit pass through the two legs and round the corner between
  them, which removes the kink or makes it less acute -- the operator's stated
  intent, and the reason level 2 is a smoothing and not a resampling.

The curve is a single SQUAD (spherical Catmull-Rom) through the node polygon: it
interpolates every node, is tangent-continuous through all of them, and reduces to
the ordinary cubic on a flat surface. Unlike the Additional-Tools structural curve
there are no pinned sharp knots -- level 2's whole job is to remove sharpness, so
a kink is bracketed, never honoured.

Pure geometry: no field is sampled, and the output is a deterministic function of
the input polyline and the node parameters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt

from gba_topology2.src.ridge_refiner import (
    CURVE_OUTPUT_PITCH,
    NODE_PITCH,
    chord_deflection_deg,
    point_turn_deg,
)
from gba_topology2.src.sphere_frame import (
    angular_distance,
    squad_control,
    squad_point,
    unit,
)

__all__ = [
    "BRACKET_PITCH",
    "CURVE_OUTPUT_PITCH",
    "KINK_EXCESS_DEG",
    "KINK_WINDOW_PITCH",
    "MIDLINE_PITCH",
    "MIN_INTERVAL_SEGMENTS",
    "NODE_PITCH",
    "STRAIGHT_TURN_DEG",
    "SmoothedConnection",
    "find_kinks",
    "smooth_connection",
    "smooth_connections",
    "summarize_smoothed",
]

#: Node spacing along the arc, in mesh pitches. Imported from
#: :mod:`ridge_refiner`, where the measurement lives: on the ethene3 connector that
#: spirals half a turn inside MC2, total turning is 65935 deg at 1 pitch (a faithful
#: copy of a path that should not be followed), 1806 at 4, and 651 at 8. Eight
#: pitches keeps the bends and discards the winding, which is the same contract
#: level 2 needs.
#:
#: Output tessellation spacing, also in mesh pitches. One pitch is finer than the
#: mesh, so the smoothed line is visibly smoother than the traced line it replaces.

#: How far outside an excision boundary the bracketing nodes sit, in mesh pitches.
#:
#: The nodes have to be OUTSIDE the disc, because inside it the field is degenerate
#: by construction and the level-1 path there is a carry, not a measurement. One
#: pitch is the mesh's own resolution: the nearest sample that is unambiguously
#: outside. Two pitches buys margin against the boundary circle being fitted a
#: fraction of a pitch off the mesh, which it is -- the boundary is a fitted circle
#: through mesh vertices, not a set of them.
BRACKET_PITCH = 2.0

#: Half-width of the kink-detection window, in mesh pitches. A kink is a LOCALISED
#: excursion in the path's average direction, so it is found by comparing a
#: vertex's windowed deflection with the deflection of its neighbourhood: a ridge
#: that curves smoothly deflects every vertex in the window by about the same
#: amount, and that is curvature, which level 2 keeps.
KINK_WINDOW_PITCH = 4.0

#: Half-width of the midline window that a shape node is averaged over, in mesh
#: pitches.
#:
#: The window has to span several sawtooth teeth for the averaging to cancel them
#: -- a tooth is one mesh pitch long, so two pitches covers two teeth and four
#: covers four. It must NOT be tied to the node spacing: at 8 pitches the window
#: averages 9 pitches of arc, and on a path that is genuinely CURVED (the Pd_06_10k
#: descent boundary, whose level-1 peak turn is 16.4 deg of real curvature) that
#: cuts the corner, moves every node inward, and leaves the spline with a LARGER
#: peak turn than the path it was meant to smooth -- measured 16.4 -> 18.2 deg.
#: Two pitches cancels the chatter and leaves a curve that is curved alone.
MIDLINE_PITCH = 2.0

#: Minimum number of SHAPE nodes in every anchor-to-anchor interval.
#:
#: :data:`NODE_PITCH` is a CEILING on the spacing, not a fixed stride. A basin
#: boundary between a saddle and a minimum is only ~30 mesh pitches long in the
#: Pd_06_10k dataset, so a fixed 8-pitch stride yields five nodes and the curve is
#: a pentagon: the turning that level 1 spread over 30 vertices reappears as four
#: corners, one per node, and the PEAK turn gets worse than level 1. An
#: interpolating curve keeps the angle of the polygon it interpolates, so the cure
#: for a cornered curve is more nodes, not a different spline.
#:
#: The floor is per INTERVAL, not per path, because a path that transits a CP is
#: split into spans by the centre node and its two brackets, and each span is a
#: curve that has to be smooth on its own -- a global count would give each short
#: span one node and corner it.
#:
#: Measured on that dataset (16 descent connections, each split into spans by its
#: centre and two bracket anchors; level 1 is 16 crossings, 1508 deg of total
#: turning, and a 16.8 deg peak turn, counted over all pairs of connections):
#:
#: ======  =========  ======  ==========  =========  ==========  =====
#: segs    peak turn  median  total turn  crossings   max dev     nodes
#: /span    (worst)                                      (deg)    total
#: ======  =========  ======  ==========  =========  ==========  =====
#: 1       19.7 deg  17.8       970            7        1.36        6
#: 2       17.3      14.6       972            0        0.97       11
#: 3       13.1      11.7      1008            0        0.73       16
#: 4       13.8      10.5      1239            4        0.73       21
#: 6       15.0      10.3      1464           18        0.73       31
#: ======  =========  ======  ==========  =========  ==========  =====
#:
#: Three is the smallest floor whose peak turn beats level 1 -- two does not, 17.3
#: against 16.8 -- and it is the only row that is simultaneously crossing-free and
#: removes a third of the turning. At four the crossings come back (4), because the
#: curve is now close enough to level 1 to follow the wander that caused them; at
#: six it reproduces level 1 outright (18 crossings, 1464 of the 1508 deg), which is
#: what happens when the path is sampled every ~2.5 pitches, the mesh's own
#: resolution. Long paths are unaffected -- they keep the nominal 8-pitch stride.
#:
#: The crossing count is the honest one: intersection POINTS of the drawn polylines,
#: with touches at a shared endpoint dropped. Counting it by the signed
#: side-of-great-circle test inflates level 1 to 85, because two connections that
#: share a subpath (the pair-of-branches-into-one-minimum case) have segments whose
#: signed distances are 1e-7 noise, and the test then reports an intersection at the
#: ANTIPODE of the shared arc. Any crossing metric must verify that the point it
#: found lies on both arcs.
MIN_INTERVAL_SEGMENTS = 3

#: Total turning, in degrees, below which a path is treated as STRAIGHT.
#:
#: The floor the reduction ratios are measured against. A gate-passed great circle
#: (every ascent connection on the Pd snapshot) carries 6e-6 deg of total turning --
#: float noise in ``arccos``, not curvature -- and a ratio whose denominator is that
#: small amplifies the noise into a number: the ascent group reported a median turn
#: REDUCTION of -29% while its smoothed curve sat 1e-6 deg from the input, i.e. while
#: the smoothing changed nothing at all. Any path with less than a hundredth of a
#: degree of turning has nothing to smooth, so its reduction is reported as 0.0.
STRAIGHT_TURN_DEG = 0.01

#: Rise above the local baseline, in degrees, that makes a vertex a kink.
#:
#: 35 deg is the value :mod:`ridge_refiner` measures for corner detection: the
#: real bend at a launch port is 43 deg against a neighbourhood baseline of a few
#: degrees, while sustained curvature on a latitude-circle ridge sits at the
#: baseline everywhere. Level 2 uses the same number so that a feature the
#: Additional-Tools curve calls a corner is the feature level 2 rounds off.
KINK_EXCESS_DEG = 35.0


@dataclass(frozen=True)
class SmoothedConnection:
    """One level-2 connection: the smooth curve, and the nodes that define it.

    Attributes:
        path_unit: (K, 3) unit radials of the smoothed curve, CENTRED frame, in the
            same endpoint order as the input path.
        node_indices: Ascending vertex indices of the input path that became nodes.
            Endpoints first-class: index 0 and the last index are always present.
        node_positions: The unit radial the curve was fitted THROUGH at each index
            in ``node_indices``. Not always ``path_unit[i]``: a shape node is the
            path's midline around vertex ``i``, because a node placed on a
            sawtooth tooth makes the curve reproduce the tooth. Pinned nodes --
            the endpoints, an excision centre, a kink bracket -- are the vertex
            itself.
        centre_indices: The subset of ``node_indices`` pinned at an excision centre.
        bracket_indices: The subset pinned outside an excision boundary, or
            bracketing a kink.
        kink_indices: Path vertices identified as kinks. They are NOT nodes -- the
            whole point is that the curve does not pass through them.
        total_turn_before_deg: Sum of point-to-point turning on the input path.
        total_turn_after_deg: The same on the smoothed curve. Smaller means chatter
            was removed -- chatter's turning is spurious and cancels over a window.
            It is NOT the measure of kink rounding: rounding a corner REDISTRIBUTES
            its angle over many vertices and conserves the sum. Use
            ``max_turn_after_deg`` for that.
        max_turn_before_deg: Largest single point-to-point turn on the input path.
        max_turn_after_deg: The same on the smoothed curve. This is the number that
            says a kink was rounded: a 62 deg corner bracketed at 2 pitches comes
            out at 15.5 deg, while the total turning stays near 62 deg because the
            corner's angle has to go somewhere.
        max_deviation_deg: Largest angular distance from any smoothed point to the
            input path. The honesty check: a curve that is smooth because it ignored
            the connection has a large value here.
    """

    path_unit: npt.NDArray[np.float64]
    node_indices: tuple[int, ...] = field(default_factory=tuple)
    node_positions: tuple[npt.NDArray[np.float64], ...] = field(default_factory=tuple)
    centre_indices: tuple[int, ...] = field(default_factory=tuple)
    bracket_indices: tuple[int, ...] = field(default_factory=tuple)
    kink_indices: tuple[int, ...] = field(default_factory=tuple)
    total_turn_before_deg: float = 0.0
    total_turn_after_deg: float = 0.0
    max_turn_before_deg: float = 0.0
    max_turn_after_deg: float = 0.0
    max_deviation_deg: float = 0.0

    @property
    def n_nodes(self) -> int:
        """How many nodes the curve was fitted through."""
        return len(self.node_indices)

    @property
    def turn_reduction(self) -> float:
        """Chatter removed, as a fraction of the input's total turning.

        0.0 is no change. Valid as a smoothing score for CHATTER only: a sawtooth's
        turning cancels over a window, so removing it lowers the sum. A rounded
        corner conserves the sum by construction, so this reads near zero (or
        negative, from the bow) on a path whose only feature is a bend.
        """
        if self.total_turn_before_deg <= STRAIGHT_TURN_DEG:
            return 0.0
        return 1.0 - self.total_turn_after_deg / self.total_turn_before_deg

    @property
    def peak_turn_reduction(self) -> float:
        """Sharpest turn removed, as a fraction of the input's. 0.0 is no change.

        The kink metric. A corner is one vertex's worth of angle; smoothing spreads
        that angle over the arc between the brackets, so the peak falls and the sum
        does not.
        """
        if self.max_turn_before_deg <= STRAIGHT_TURN_DEG:
            return 0.0
        return 1.0 - self.max_turn_after_deg / self.max_turn_before_deg


def _cumulative_arc(path_unit: npt.NDArray[np.float64]) -> list[float]:
    """Arc length from the start at every vertex, in radians."""
    cum = [0.0]
    for i in range(len(path_unit) - 1):
        cum.append(cum[-1] + angular_distance(path_unit[i], path_unit[i + 1]))
    return cum


def _window_steps(
    m: int, cum: Sequence[float], window_pitch: float, pitch: float
) -> int:
    """Vertex count that spans ``window_pitch`` mesh pitches of arc."""
    if m < 3 or pitch <= 0.0:
        return 0
    want = window_pitch * pitch
    total = cum[-1]
    if total <= 0.0:
        return 0
    return max(1, round((m - 1) * want / total))


def find_kinks(
    path_unit: npt.NDArray[np.float64],
    delta_theta_mesh_rad: float,
    window_pitch: float = KINK_WINDOW_PITCH,
    excess_deg: float = KINK_EXCESS_DEG,
    baseline_mult: float = 3.0,
) -> tuple[int, ...]:
    """Vertices where the path's AVERAGE direction changes abruptly.

    The test is the windowed chord deflection against a LOCAL baseline: a vertex is
    a kink when its deflection exceeds the median deflection of its neighbourhood
    by ``excess_deg``, and is the largest deflection in its own window (so one bend
    promotes one vertex, at the apex). Sustained curvature -- a ridge that bows --
    sits at its own baseline everywhere and is not a kink, which is what lets level
    2 keep a bow and remove a jerk.

    Args:
        path_unit: (M, 3) unit radials, centred frame.
        delta_theta_mesh_rad: Intrinsic angular mesh pitch, to size the window.
        window_pitch: Window half-width in mesh pitches.
        excess_deg: Required rise above the baseline, in degrees.
        baseline_mult: Half-width of the baseline neighbourhood, in windows.

    Returns:
        Ascending indices. Empty when the path is too short to carry a window.
    """
    m = len(path_unit)
    if m < 5:
        return ()
    cum = _cumulative_arc(path_unit)
    w = _window_steps(m, cum, window_pitch, delta_theta_mesh_rad)
    if w < 1:
        return ()
    defl = chord_deflection_deg(path_unit, w)
    # The W vertices at each end have no complete chord pair and are reported as
    # 0.0, so they are excluded from both the candidate set and the baseline.
    vals = [(i, d) for i, d in enumerate(defl) if w <= i < m - w]
    if not vals:
        return ()
    out: list[int] = []
    span = max(1, int(baseline_mult * w))
    for j, (idx, d) in enumerate(vals):
        lo = max(0, j - span)
        hi = min(len(vals), j + span + 1)
        neigh = sorted(v for _, v in vals[lo:hi])
        base = neigh[len(neigh) // 2]
        if d < base + excess_deg:
            continue
        # Local maximum of the deflection inside its own window: one bend promotes
        # one vertex, at the apex, not a run of them.
        a = max(0, j - w)
        b = min(len(vals), j + w + 1)
        if d < max(v for _, v in vals[a:b]):
            continue
        out.append(idx)
    return tuple(out)


def _region_nodes(
    path_unit: npt.NDArray[np.float64],
    centre: npt.NDArray[np.float64],
    radius_rad: float,
    bracket_rad: float,
) -> tuple[int, int, int] | None:
    """The centre node and its two outside brackets for one excision region.

    Returns:
        ``(centre_index, entry_index, exit_index)`` when the path enters the disc,
        else None. ``entry_index`` is the last vertex at least ``bracket_rad``
        OUTSIDE the boundary before the path goes in; ``exit_index`` the first one
        outside after it comes out. When the path starts (or ends) inside the disc
        -- the normal case, because a connection is anchored at the CP's centre --
        the corresponding bracket is the endpoint itself, which is already a node.
    """
    m = len(path_unit)
    dist = [angular_distance(p, centre) for p in path_unit]
    inside = [i for i in range(m) if dist[i] <= radius_rad]
    if not inside:
        return None
    centre_index = min(range(m), key=lambda i: dist[i])
    first, last = inside[0], inside[-1]
    entry = 0
    if first > 0:
        entry = first
        while entry > 0 and dist[entry] < radius_rad + bracket_rad:
            entry -= 1
    exit_ = m - 1
    if last < m - 1:
        exit_ = last
        while exit_ < m - 1 and dist[exit_] < radius_rad + bracket_rad:
            exit_ += 1
    return centre_index, entry, exit_


def _squad_arc(
    a: npt.NDArray[np.float64],
    qa: npt.NDArray[np.float64],
    qb: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    step_rad: float,
) -> list[npt.NDArray[np.float64]]:
    """The SQUAD curve from ``a`` to ``b`` sampled at ``step_rad`` arc spacing.

    The sample count comes from the GEODESIC distance, so the physical spacing is
    fixed and a long segment simply gets more vertices. ``a`` is excluded (the
    caller emitted it), ``b`` is included and snapped exactly onto the node.
    """
    span = angular_distance(a, b)
    if span <= 0.0 or step_rad <= 0.0:
        return []
    n = max(2, math.ceil(span / step_rad))
    out: list[npt.NDArray[np.float64]] = []
    for k in range(1, n + 1):
        p = squad_point(a, qa, qb, b, k / n)
        if p is None:
            continue
        u = unit(p)
        if u is not None:
            out.append(u)
    if not out:
        return []
    b_unit = unit(b)
    if b_unit is not None:
        out[-1] = b_unit
    return out


def _midline_position(
    path_unit: npt.NDArray[np.float64],
    cum: Sequence[float],
    i: int,
    half_window_rad: float,
) -> npt.NDArray[np.float64]:
    """The path's AVERAGE position around vertex ``i``.

    A sawtooth's teeth are one pitch long and sit at +amp and -amp about a straight
    line, so the mean of the vertices in a window spanning several teeth lands on
    the line they oscillate about. That is the node the fit wants: a node placed at
    the nearest VERTEX is a node placed on a tooth, and a curve through the teeth
    reproduces the teeth. Averaging is what makes a low-pass filter out of node
    spacing.

    The mean of unit vectors is re-projected onto the sphere. On a curved path that
    is the right operation, not an approximation: the mean of unit vectors along an
    arc points at the arc's midpoint, so re-normalising puts the node where the
    midline is.

    Args:
        path_unit: (M, 3) unit radials.
        cum: Cumulative arc length at every vertex.
        i: Centre vertex of the window.
        half_window_rad: Window half-width in arc length.

    Returns:
        The (3,) unit radial of the averaged position.
    """
    m = len(path_unit)
    lo, hi = i, i
    while lo > 0 and cum[i] - cum[lo] <= half_window_rad:
        lo -= 1
    while hi < m - 1 and cum[hi] - cum[i] <= half_window_rad:
        hi += 1
    mean = np.mean(path_unit[lo : hi + 1], axis=0)
    u = unit(mean)
    return path_unit[i] if u is None else u


def _fill_between(
    anchors: Sequence[int],
    cum: Sequence[float],
    step_rad: float,
) -> list[int]:
    """Indices that divide each anchor-to-anchor interval into ``step_rad`` arcs.

    The pinned nodes -- endpoints, excision centres and their brackets, kink
    brackets -- are ANCHORS, and the evenly spaced shape nodes are laid out
    INDEPENDENTLY IN EVERY INTERVAL between them. One global arc-length grid does
    not work: the anchors land wherever the topology puts them, so the grid and the
    anchors interleave into an uneven polygon. Measured on a Pd_06_10k descent
    connection, a global 8-pitch grid plus four anchors gave nodes at 0, 13.7,
    37.0, 51.0, 69.6 deg of arc -- gaps of 10, 6, 8, 10 pitches -- and the
    Catmull-Rom tangent at a knot is built from its neighbours' positions, so the
    knot with a 6-pitch neighbour on one side and an 8-pitch one on the other got a
    tangent that overshot: the smoothed curve's peak turn was 21.4 deg against the
    input's 16.3 deg. The smoothing ADDED a bend.

    Filling each interval separately keeps every gap at most ``step_rad``, which is
    the condition the spline needs, and leaves the anchors exactly where the
    topology put them.

    Args:
        anchors: Ascending, strictly increasing indices.
        cum: Cumulative arc length at every path vertex.
        step_rad: Target spacing between consecutive nodes.

    Returns:
        Ascending indices including every anchor, no duplicates.
    """
    if len(anchors) < 2:
        return list(anchors)
    out: list[int] = [anchors[0]]
    for a, b in pairwise(anchors):
        span = cum[b] - cum[a]
        if step_rad <= 0.0 or span <= 0.0:
            out.append(b)
            continue
        n = max(1, round(span / step_rad))
        i = a
        for k in range(1, n):
            target = cum[a] + k * span / n
            while i < b - 1 and abs(cum[i + 1] - target) <= abs(cum[i] - target):
                i += 1
            if i > out[-1]:
                out.append(i)
        out.append(b)
    return out


def _prune_close_nodes(
    keys: list[int],
    cum: Sequence[float],
    min_gap_rad: float,
    pinned: dict[int, npt.NDArray[np.float64]],
) -> list[int]:
    """Drop nodes that sit closer than ``min_gap_rad`` along the arc.

    A Catmull-Rom through UNEVENLY spaced knots overshoots: the tangent at a knot
    is built from its neighbours' positions, so a knot with one neighbour a hair
    away and the next a long way off gets a tangent scaled by the long gap and
    thrown wide of the path. Measured on a 62 deg corner bracketed at 2 pitches:
    the node polygon came out 0, 26, 32, 46, 52, 77, 78 -- gaps of 26, 6, 14, 6,
    25, 1 vertices -- and the curve's largest turn was 24 deg, i.e. the smoothing
    added a kink while removing one.

    Pinned nodes win. A pinned node is a position the topology vouches for -- an
    excision centre, a kink bracket, an endpoint -- so when a pinned node and a
    shape node collide, the shape node goes. When two pinned nodes collide the
    earlier one is kept, which preserves the entry bracket ahead of the centre.

    Args:
        keys: Ascending node indices.
        cum: Cumulative arc length at every path vertex.
        min_gap_rad: Minimum arc length between consecutive nodes.
        pinned: Indices that are pinned.

    Returns:
        Ascending indices, at least two, first 0 and last the final index.
    """
    if len(keys) < 3:
        return keys
    out: list[int] = [keys[0]]
    for k in keys[1:-1]:
        prev = out[-1]
        if cum[k] - cum[prev] >= min_gap_rad:
            out.append(k)
            continue
        # Collision: keep the pinned one. Both pinned -> keep the earlier.
        if k in pinned and prev not in pinned:
            out[-1] = k
    last = keys[-1]
    if cum[last] - cum[out[-1]] >= min_gap_rad or len(out) == 1:
        out.append(last)
    else:
        out[-1] = last
    return out


def _max_deviation_deg(
    curve: npt.NDArray[np.float64], path_unit: npt.NDArray[np.float64]
) -> float:
    """Largest angular distance from any curve point to the input polyline.

    Distance is to the nearest point ON a segment, not to the nearest vertex. The
    difference is not cosmetic: a straight path sampled at 0.83 deg has a
    nearest-VERTEX floor of 0.42 deg, so a curve that reproduces the path exactly
    would report 0.42 deg of deviation. The measure has to be able to say "zero",
    because the number's whole job is to catch a curve that is smooth by ignoring
    the connection.
    """
    if len(curve) == 0 or len(path_unit) == 0:
        return 0.0
    if len(path_unit) == 1:
        return math.degrees(
            float(np.arccos(np.clip(curve @ path_unit[0], -1.0, 1.0)).max())
        )
    worst = 0.0
    chunk = 2048
    for s in range(0, len(curve), chunk):
        block = curve[s : s + chunk]
        best = np.full(len(block), np.inf)
        for i in range(len(path_unit) - 1):
            a, b = path_unit[i], path_unit[i + 1]
            n = np.cross(a, b)
            nn = float(np.linalg.norm(n))
            d_ab = angular_distance(a, b)
            d_ap = np.arccos(np.clip(block @ a, -1.0, 1.0))
            d_bp = np.arccos(np.clip(block @ b, -1.0, 1.0))
            if nn < 1e-12 or d_ab < 1e-12:
                best = np.minimum(best, np.minimum(d_ap, d_bp))
                continue
            # Cross-track distance to the great circle, valid only where the
            # projection falls INSIDE the segment; the endpoints bound it there.
            cross = np.arcsin(np.clip(np.abs(block @ (n / nn)), 0.0, 1.0))
            inside = (d_ap * d_ap < d_ab * d_ab + d_bp * d_bp) & (
                d_bp * d_bp < d_ab * d_ab + d_ap * d_ap
            )
            best = np.minimum(best, np.where(inside, cross, np.minimum(d_ap, d_bp)))
        worst = max(worst, float(best.max()))
    return math.degrees(worst)


def smooth_connection(
    path_unit: npt.NDArray[np.float64],
    delta_theta_mesh_rad: float,
    regions: Sequence[tuple[npt.NDArray[np.float64], float]] = (),
    node_pitch: float = NODE_PITCH,
    output_pitch: float = CURVE_OUTPUT_PITCH,
    bracket_pitch: float = BRACKET_PITCH,
    window_pitch: float = KINK_WINDOW_PITCH,
    excess_deg: float = KINK_EXCESS_DEG,
    midline_pitch: float = MIDLINE_PITCH,
) -> SmoothedConnection:
    """Replace a level-1 polyline with one smooth curve through its nodes.

    Args:
        path_unit: (M, 3) unit radials, CENTRED frame, in the level-1 order (a
            :class:`connection_refine.RefinedConnection` emits saddle first).
        delta_theta_mesh_rad: Intrinsic angular mesh pitch. Every spacing here is
            expressed in pitches of it, so the module is resolution-independent.
        regions: ``(centre_unit, radius_rad)`` for every excision region the path
            may transit -- normally the two endpoints' CPs, and any CP the path
            passes through. A region the path never enters contributes nothing.
        node_pitch: Even spacing of the shape nodes, in mesh pitches. The cutoff.
        output_pitch: Tessellation of the emitted curve, in mesh pitches.
        bracket_pitch: How far outside an excision boundary the bracket nodes sit,
            in mesh pitches.
        window_pitch: Kink-detection window half-width, in mesh pitches.
        excess_deg: Kink threshold above the local baseline, in degrees.
        midline_pitch: Half-width of the window a shape node is averaged over, in
            mesh pitches. See :data:`MIDLINE_PITCH`.

    Returns:
        A :class:`SmoothedConnection`. A path too short to carry a node pair is
        returned unchanged, so a caller can hand this every connection it has.
    """
    path = np.asarray(path_unit, dtype=np.float64)
    m = len(path)
    turns_in = point_turn_deg(path) if m >= 3 else []
    before = sum(turns_in)
    peak_before = max(turns_in, default=0.0)
    if m < 3 or delta_theta_mesh_rad <= 0.0:
        return SmoothedConnection(
            path_unit=path.copy(),
            node_indices=tuple(range(m)),
            total_turn_before_deg=before,
            total_turn_after_deg=before,
        )

    cum = _cumulative_arc(path)

    centre_nodes: set[int] = set()
    bracket_nodes: set[int] = set()
    # Pinned node positions, by index. A pinned node is the path's OWN vertex: it
    # is a position the pipeline determined by other means -- an excision centre,
    # the edge of a degenerate disc, the leg beside a corner -- and a smoothing
    # that moved it would contradict the topology. The evenly spaced shape nodes
    # have no such guarantee and are averaged (see ``_midline_position``).
    pinned: dict[int, npt.NDArray[np.float64]] = {0: path[0], m - 1: path[m - 1]}
    bracket_rad = bracket_pitch * delta_theta_mesh_rad
    for centre, radius in regions:
        c = unit(np.asarray(centre, dtype=np.float64))
        if c is None:
            continue
        got = _region_nodes(path, c, float(radius), bracket_rad)
        if got is None:
            continue
        ci, ei, xi = got
        centre_nodes.add(ci)
        bracket_nodes.add(ei)
        bracket_nodes.add(xi)
        # Pinned: a region the path transits contributes its centre and its two
        # outside brackets, so the curve passes through the CP the topology names
        # and starts its carry where the field stops being trusted.
        pinned.update({ci: path[ci], ei: path[ei], xi: path[xi]})

    kinks = find_kinks(path, delta_theta_mesh_rad, window_pitch, excess_deg)
    for k in kinks:
        # Bracket the kink, never node it: a node AT the turn pins the turn, and
        # the fit reproduces it. Nodes on either side make the curve pass through
        # both legs and round the corner between them.
        for sign in (-1, 1):
            target = cum[k] + sign * bracket_pitch * delta_theta_mesh_rad
            j = k
            while 0 < j < m - 1 and (cum[j] - target) * sign < 0.0:
                j += sign
            bracket_nodes.add(j)
            pinned[j] = path[j]

    # The pinned indices are the anchors; the shape nodes fill each interval
    # between them at even spacing (see ``_fill_between`` -- an uneven node polygon
    # makes the spline overshoot and ADD a bend).
    #
    # The stride is applied per interval, so the node-count floor is expressed as
    # a per-interval cap: the tightest anchor-to-anchor span gets at least
    # ``MIN_INTERVAL_SEGMENTS`` shape nodes of its own, and wider spans get
    # proportionally more. A path that transits a CP is split into spans by the
    # centre node and its brackets, and each span is a curve that has to be smooth
    # on its own -- a global count would give each short span one node and corner
    # it.
    #
    # The floor is computed BEFORE pruning, and pruning then uses the tightened
    # stride. In that order, because the reverse destroys the region anchors: on a
    # 30-pitch path the nominal stride is the whole path, so a prune at half of it
    # deletes the excision centre as "too close" to its own bracket.
    stride = node_pitch * delta_theta_mesh_rad
    raw_anchors = sorted(pinned)
    if len(raw_anchors) >= 2:
        tightest = min(cum[b] - cum[a] for a, b in pairwise(raw_anchors))
        stride = min(stride, tightest / max(1, MIN_INTERVAL_SEGMENTS))
    anchors = _prune_close_nodes(raw_anchors, cum, 0.5 * stride, pinned)
    keys = _fill_between(anchors, cum, stride)
    half = max(1e-9, midline_pitch * delta_theta_mesh_rad)
    positions = [
        pinned[i] if i in pinned else _midline_position(path, cum, i, half)
        for i in keys
    ]
    if len(positions) < 2:
        return SmoothedConnection(
            path_unit=path.copy(),
            node_indices=tuple(keys),
            centre_indices=tuple(sorted(centre_nodes)),
            bracket_indices=tuple(sorted(bracket_nodes & set(keys))),
            kink_indices=kinks,
            total_turn_before_deg=before,
            total_turn_after_deg=before,
            max_turn_before_deg=peak_before,
            max_turn_after_deg=peak_before,
        )

    controls: list[npt.NDArray[np.float64]] = []
    for j in range(len(positions)):
        prev = positions[j - 1] if j > 0 else positions[j]
        nxt = positions[j + 1] if j < len(positions) - 1 else positions[j]
        q = squad_control(prev, positions[j], nxt)
        controls.append(q if q is not None else positions[j])

    step_rad = max(1e-6, output_pitch * delta_theta_mesh_rad)
    out: list[npt.NDArray[np.float64]] = [positions[0]]
    for j in range(len(positions) - 1):
        arc = _squad_arc(
            positions[j], controls[j], controls[j + 1], positions[j + 1], step_rad
        )
        out.extend(arc if arc else [positions[j + 1]])

    curve = np.array(out, dtype=np.float64)
    turns_out = point_turn_deg(curve) if len(curve) >= 3 else []
    after = sum(turns_out)
    peak_after = max(turns_out, default=0.0)
    return SmoothedConnection(
        path_unit=curve,
        node_indices=tuple(keys),
        node_positions=tuple(p.copy() for p in positions),
        centre_indices=tuple(sorted(centre_nodes & set(keys))),
        bracket_indices=tuple(sorted(bracket_nodes & set(keys))),
        kink_indices=kinks,
        total_turn_before_deg=before,
        total_turn_after_deg=after,
        max_turn_before_deg=peak_before,
        max_turn_after_deg=peak_after,
        max_deviation_deg=_max_deviation_deg(curve, path),
    )


def smooth_connections(
    paths: Sequence[Sequence[Sequence[float]]],
    centers_by_id: Mapping[str, Sequence[float]],
    radii_by_id: Mapping[str, float],
    delta_theta_mesh_rad: float,
    endpoint_ids: Sequence[tuple[str, str]] = (),
    center: Sequence[float] | None = None,
    node_pitch: float = NODE_PITCH,
    output_pitch: float = CURVE_OUTPUT_PITCH,
    bracket_pitch: float = BRACKET_PITCH,
    window_pitch: float = KINK_WINDOW_PITCH,
    excess_deg: float = KINK_EXCESS_DEG,
    midline_pitch: float = MIDLINE_PITCH,
) -> list[SmoothedConnection]:
    """Smooth a batch of world-frame polylines.

    The convenience layer the viewer wants: it converts world points to centred
    unit radials, feeds each path the excision regions of its own two endpoints,
    and leaves the caller to scale the result back.

    Args:
        paths: One polyline per connection, world frame, as point triples.
        centers_by_id: CP id -> world position, for the excision regions.
        radii_by_id: CP id -> excision radius in radians.
        delta_theta_mesh_rad: Intrinsic angular mesh pitch.
        endpoint_ids: ``(saddle_id, target_id)`` per path, naming the regions to
            offer. A path shorter than this list gets no regions, which is a
            caller bug, not a data condition.
        center: Sphere centre to subtract. ``None`` means the points are already
            centred.
        node_pitch: Even node spacing in mesh pitches.
        output_pitch: Curve tessellation in mesh pitches.
        bracket_pitch: Excision bracket distance in mesh pitches.
        window_pitch: Kink window half-width in mesh pitches.
        excess_deg: Kink threshold in degrees.
        midline_pitch: Half-width of the midline window, in mesh pitches.

    Returns:
        One :class:`SmoothedConnection` per input path, in order, on centred unit
        radials.
    """
    origin = (
        np.zeros(3, dtype=np.float64)
        if center is None
        else np.asarray(center, dtype=np.float64)
    )
    out: list[SmoothedConnection] = []
    for i, pts in enumerate(paths):
        arr = np.asarray(pts, dtype=np.float64) - origin
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            unit_pts = np.where(
                norms > 0.0, arr / np.where(norms > 0.0, norms, 1.0), 0.0
            )
        regions: list[tuple[npt.NDArray[np.float64], float]] = []
        if i < len(endpoint_ids):
            for cid in endpoint_ids[i]:
                pos = centers_by_id.get(cid)
                if pos is None:
                    continue
                c = unit(np.asarray(pos, dtype=np.float64) - origin)
                if c is None:
                    continue
                regions.append((c, float(radii_by_id.get(cid, 0.0))))
        out.append(
            smooth_connection(
                unit_pts,
                delta_theta_mesh_rad,
                regions=regions,
                node_pitch=node_pitch,
                output_pitch=output_pitch,
                bracket_pitch=bracket_pitch,
                window_pitch=window_pitch,
                excess_deg=excess_deg,
                midline_pitch=midline_pitch,
            )
        )
    return out


def summarize_smoothed(items: Sequence[SmoothedConnection]) -> dict[str, Any]:
    """Aggregate numbers for the viewer card.

    Args:
        items: The smoothed connections of one boundary group.

    Returns:
        Counts plus the median turning removed and the worst deviation, all floats
        so the card can format them without deciding what is missing.
    """
    if not items:
        return {
            "n": 0,
            "n_nodes": 0,
            "n_kinks": 0,
            "median_turn_reduction": 0.0,
            "median_peak_turn_reduction": 0.0,
            "max_deviation_deg": 0.0,
        }
    reds = sorted(i.turn_reduction for i in items)
    peaks = sorted(i.peak_turn_reduction for i in items)
    return {
        "n": len(items),
        "n_nodes": sum(i.n_nodes for i in items),
        "n_kinks": sum(len(i.kink_indices) for i in items),
        "median_turn_reduction": reds[len(reds) // 2],
        "median_peak_turn_reduction": peaks[len(peaks) // 2],
        "max_deviation_deg": max(i.max_deviation_deg for i in items),
    }
