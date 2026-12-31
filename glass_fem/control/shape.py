"""Measurements of a piece, starting gathers and goal curves."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from ..energies import quadrature as Q
from ..failure import tier_b
from ..mesh.generate import Segment, line, mesh_region
from ..state import AXIS, BONDED, CAVITY, FREE, PIPE, make_state

trapezoid = getattr(np, "trapezoid", None) or np.trapz      # NumPy 2 renamed it


def gather(diameter, length, bubble, T, h):
    """A round-ended gather on the pipe: tip at z = 0, pipe at z = length. Meters and deg C.

    bubble is the diameter of the starting bubble, which opens into the pipe.
    """
    a, b = 0.5 * bubble, 0.5 * diameter
    if not (0 < a < b < length):
        raise ValueError("a gather needs 0 < bubble < diameter, and length above half its diameter")

    def cap(r, rev=False):
        def f(s):
            t = 0.5 * np.pi * (1 - np.asarray(s) if rev else np.asarray(s))
            return np.column_stack([r * np.sin(t), b - r * np.cos(t)])
        return f
    n = lambda size: max(2, round(size / h))
    return make_state(mesh_region([
        Segment(cap(b), n(1.57 * b), FREE), Segment(line([b, b], [b, length]), n(length - b), FREE),
        Segment(line([b, length], [a, length]), n(b - a), BONDED, PIPE),
        Segment(line([a, length], [a, b]), n(length - b), CAVITY),
        Segment(cap(a, True), n(1.57 * a) + 2, CAVITY),
        Segment(line([0, b - a], [0, 0]), n(b - a), BONDED, AXIS)], 0.6 * h * h), T=T)


def surface(state, tag=FREE, samples=7):
    """(points (k, 2), temperatures (k,)) along the outer face, or along a cavity face."""
    e = state.edges[state.edge_tag == tag]
    t = np.linspace(-1, 1, samples)
    N = np.stack([t * (t - 1) / 2, t * (t + 1) / 2, 1 - t**2], 1)
    return np.einsum("qa,eai->eqi", N, state.x[e]).reshape(-1, 2), (state.T[e] @ N.T).ravel()


def outer_nodes(state):
    """Nodes along the outer face, from the pipe to the tip."""
    nxt = {int(e[0]): e for e in state.edges[state.edge_tag == FREE]}
    node, path = (set(nxt) - {int(e[1]) for e in nxt.values()}).pop(), []
    while node in nxt:
        e = nxt[node]
        path += [int(e[0]), int(e[2])]
        node = int(e[1])
    path = np.array(path + [node])
    return path if state.x[path[0], 1] > state.x[path[-1], 1] else path[::-1]


def outer_profile(state, n):
    """(n, 2) outer face from the pipe to the tip at equal arc length: (radius, distance below the pipe)."""
    p = state.x[outer_nodes(state)]
    p = np.column_stack([p[:, 0], ends(state)[1] - p[:, 1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    u = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(u, s, p[:, i]) for i in range(2)])


def wall_profile(state, n):
    """(n,) wall thickness at the points of outer_profile: distance to the nearest cavity face, m."""
    inner = surface(state, CAVITY, 25)[0]
    if len(inner) == 0:
        raise ValueError("the piece has no bubble, so it has no wall to measure")
    p = outer_profile(state, n)
    return cKDTree(np.column_stack([inner[:, 0], ends(state)[1] - inner[:, 1]])).query(p)[0]


def direction(profile):
    """Direction of a curve (k, 2) along its length, rad, without jumps of a full turn.

    Its derivative along the curve is the curvature. So the mean absolute difference between two of
    these, each taken at equal steps of its own length, is the transport (W1) distance between the
    two curvatures, with distance counted as a share of the length.
    """
    return np.unwrap(np.arctan2(*np.diff(profile, axis=0).T[::-1]))


def volume(points):
    """Volume enclosed by a face given as points in the r-z plane."""
    r, z = points[np.argsort(points[:, 1])].T
    return float(np.pi * trapezoid(r**2, z))


def area(points):
    """Area of the face swept by consecutive points, skipping jumps between separate edges."""
    d = np.hypot(*np.diff(points, axis=0).T)
    d[d > 0.003] = 0
    return float(2 * np.pi * (d * 0.5 * (points[1:, 0] + points[:-1, 0])).sum())


def ends(state):
    """Heights of the tip and of the pipe, or of the rim once the piece is off the pipe."""
    on = (state.node_tag & PIPE) > 0
    return float(state.x[:, 1].min()), float(state.x[on, 1].mean() if on.any() else state.x[:, 1].max())


def height(state, fraction):
    """Height at a fraction of the way from the tip (0) to the pipe (1)."""
    tip, pipe = ends(state)
    return tip + fraction * (pipe - tip)


def radius_near(state, z, reach):
    """Smallest and largest outer radius within `reach` of height z."""
    p, _ = surface(state)
    near = np.abs(p[:, 1] - z) <= reach
    if not near.any():
        near = np.abs(p[:, 1] - z) == np.abs(p[:, 1] - z).min()
    return float(p[near, 0].min()), float(p[near, 0].max())


def tension(state):
    """Largest tensile principal stress anywhere in the glass, Pa."""
    return float(max(tier_b.principal(tier_b.corner_stress(state)).max(), 0.0))


@dataclass(frozen=True)
class Goal:
    """An outer profile to reach. points: (k, 2) distance below the pipe and radius, in meters.

    An outline alone leaves the wall open, and two pieces with the same outline can differ a great
    deal in their walls. So a goal may also give the wall at its points, and a limit on how far the
    direction of the outline may differ from the curve's on average.
    """
    points: np.ndarray          # None: the outline is not judged
    tolerance: np.ndarray       # (k,) m, interpolated between the points
    wall: np.ndarray = None     # (k,) m at the points, NaN where it is not judged; None: not judged
    wall_tolerance: float = 0.2     # as a log ratio, so 0.2 is about 20%
    turning_tolerance: float = None     # rad; None: reported but not judged
    stress: float = None        # Pa, the most tension the glass may hold anywhere; None: not judged

    @classmethod
    def of(cls, state, tolerance=2e-3, wall_tolerance=0.2, n=40, unjudged=0.08):
        """The goal that a given piece meets exactly: its outline and its wall.

        The wall is left unjudged over a share of the outline next to the pipe, where the glass is
        cut away later.
        """
        p, wall = outer_profile(state, n), wall_profile(state, n)
        wall = np.where(np.arange(n) < unjudged * n, np.nan, wall)
        return cls(p[:, ::-1].copy(), np.full(n, tolerance), wall, wall_tolerance)

    def curve(self, n=200):
        """(points (n, 2) as (radius, distance below the pipe), tolerance (n,))."""
        d, r = self.points.T
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d), np.diff(r)))])
        u = np.linspace(0, s[-1], n)
        # Shape-preserving, so the curve never overshoots the given points.
        return (np.column_stack([PchipInterpolator(s, r)(u), PchipInterpolator(s, d)(u)]),
                np.interp(u, s, self.tolerance))

    def error(self, state):
        """(worst distance m, worst distance / tolerance, height below the pipe of the latter)."""
        c, tol = self.curve()
        p, _ = surface(state)
        p = np.column_stack([p[:, 0], ends(state)[1] - p[:, 1]])
        a, e = p[:-1], np.diff(p, axis=0)
        w = c[:, None] - a[None]
        t = np.clip((w * e).sum(-1) / np.maximum((e**2).sum(-1), 1e-30), 0, 1)
        gap = np.hypot(*np.moveaxis(w - t[..., None] * e, -1, 0))
        # Segments that join the ends of two separate edges are longer than any sample spacing.
        gap[:, np.hypot(*e.T) > 0.003] = np.inf
        dist = gap.min(axis=1)
        i = int((dist / tol).argmax())
        return float(dist.max()), float(dist[i] / tol[i]), float(c[i, 1])

    def wall_error(self, state, n=200):
        """(worst log ratio of the wall to the goal's, the same over its tolerance, height below the pipe).

        The wall is read where the piece is nearest each point of the curve.
        """
        d, r = self.points.T
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d), np.diff(r)))])
        want = np.interp(np.linspace(0, s[-1], n), s, self.wall)
        c = self.curve(n)[0]
        _, near = cKDTree(outer_profile(state, 2 * n)).query(c)
        off = np.abs(np.log(wall_profile(state, 2 * n)[near] / want))
        if np.isnan(off).all():
            raise ValueError("the goal's wall is not given anywhere")
        i = int(np.nanargmax(off))
        return float(off[i]), float(off[i] / self.wall_tolerance), float(c[i, 1])

    def turning(self, state, n=300):
        """Mean difference in direction between the piece's outline and the curve, rad."""
        return float(np.abs(direction(outer_profile(state, n)) - direction(self.curve(n)[0])).mean())

    def score(self, state):
        """Largest miss over its tolerance, of whatever the goal judges: at most 1 if it is met."""
        parts = []
        if self.points is not None:
            parts.append(self.error(state)[1])
            if self.wall is not None:
                parts.append(self.wall_error(state)[1])
            if self.turning_tolerance is not None:
                parts.append(self.turning(state) / self.turning_tolerance)
        if self.stress is not None:
            parts.append(tension(state) / self.stress)
        return max(parts)
