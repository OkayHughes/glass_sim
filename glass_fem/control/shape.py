"""Measurements of a piece, starting gathers and goal curves."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..energies import quadrature as Q
from ..mesh.generate import Segment, line, mesh_region
from ..state import AXIS, BONDED, CAVITY, FREE, PIPE, make_state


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


def surface(state, tag=FREE):
    """(points (k, 2), temperatures (k,)) along the outer face, or along a cavity face."""
    e = state.edges[state.edge_tag == tag]
    t = np.linspace(-1, 1, 7)
    N = np.stack([t * (t - 1) / 2, t * (t + 1) / 2, 1 - t**2], 1)
    return np.einsum("qa,eai->eqi", N, state.x[e]).reshape(-1, 2), (state.T[e] @ N.T).ravel()


def outer_profile(state, n):
    """(n, 2) outer face from the pipe to the tip at equal arc length: (radius, distance below the pipe)."""
    nxt = {int(e[0]): e for e in state.edges[state.edge_tag == FREE]}
    node, path = (set(nxt) - {int(e[1]) for e in nxt.values()}).pop(), []
    while node in nxt:
        e = nxt[node]
        path += [state.x[e[0]], state.x[e[2]]]
        node = int(e[1])
    p = np.array(path + [state.x[node]])
    if p[0, 1] < p[-1, 1]:
        p = p[::-1]
    p = np.column_stack([p[:, 0], ends(state)[1] - p[:, 1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    u = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(u, s, p[:, i]) for i in range(2)])


def volume(points):
    """Volume enclosed by a face given as points in the r-z plane."""
    r, z = points[np.argsort(points[:, 1])].T
    return float(np.pi * np.trapezoid(r**2, z))


def area(points):
    """Area of the face swept by consecutive points, skipping jumps between separate edges."""
    d = np.hypot(*np.diff(points, axis=0).T)
    d[d > 0.003] = 0
    return float(2 * np.pi * (d * 0.5 * (points[1:, 0] + points[:-1, 0])).sum())


def ends(state):
    """Heights of the tip and of the pipe."""
    return float(state.x[:, 1].min()), float(state.x[(state.node_tag & PIPE) > 0, 1].mean())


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


@dataclass(frozen=True)
class Goal:
    """An outer profile to reach. points: (k, 2) distance below the pipe and radius, in meters."""
    points: np.ndarray
    tolerance: np.ndarray       # (k,) m, interpolated between the points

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
