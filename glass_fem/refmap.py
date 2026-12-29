"""The reference map of a solid state, in both directions.

Glass now at (r, theta, z) was born at (R, theta - twist + refX[1], Z), with twist, R and Z smooth
functions of (r, z). Twist is a plain angle, so any number of turns is carried without the map
itself steepening in R or Z, and no re-anchoring is needed while the piece is axisymmetric.
"""
import numpy as np
from scipy.spatial import cKDTree

from .energies import quadrature as Q
from .mesh.remesh import RemeshError, locate


class MapError(RuntimeError):
    pass


def cylindrical(p):
    p = np.asarray(p, float)
    return np.stack([np.hypot(p[..., 0], p[..., 1]), np.arctan2(p[..., 1], p[..., 0]), p[..., 2]], -1)


def cartesian(c):
    c = np.asarray(c, float)
    return np.stack([c[..., 0] * np.cos(c[..., 1]), c[..., 0] * np.sin(c[..., 1]), c[..., 2]], -1)


def outline(state, per_edge=8, x=None):
    """Closed boundary polygon (k, 2), glass on the left. x replaces the node positions."""
    nxt = {int(e[0]): e for e in state.edges}
    e, loop = state.edges[0], []
    for _ in range(len(state.edges)):
        loop.append(e)
        e = nxt[int(e[1])]
    if e[0] != state.edges[0, 0] or len(loop) != len(state.edges):
        raise NotImplementedError("the section must have a single boundary loop")
    t = np.linspace(-1, 1, per_edge, endpoint=False)
    N = np.stack([t * (t - 1) / 2, t * (t + 1) / 2, 1 - t**2], 1)
    return np.einsum("qa,eai->eqi", N, (state.x if x is None else x)[np.array(loop)]).reshape(-1, 2)


class RefMap:
    def __init__(self, state):
        if len(np.unique(state.chart)) > 1:
            raise NotImplementedError("one chart per map")
        self.x, self.tri = state.x, state.tri
        self.X = state.refX[:, [0, 2]]
        self.angle = state.twist - state.refX[:, 1]     # current minus reference angle
        J = np.einsum("eai,qaj->eqij", self.X[self.tri], Q.DN)
        if np.linalg.det(J).min() <= 0:
            raise MapError("the reference map folds over: rerun with a finer mesh")
        self.poly, self.ref_poly = outline(state), outline(state, x=self.X)
        self.size = np.ptp(self.x, axis=0).max()

    def _carry(self, x, poly, q, values, slack):
        """Interpolate at q in the mesh x. Points outside move to the nearest surface point."""
        q = np.array(q, float)
        d, nearest = _to_polygon(poly, q)
        if (d > slack).any():
            raise MapError(f"{(d > slack).sum()} of {len(q)} points lie outside the glass, for "
                           f"example (r, z) = {q[d.argmax()]}, by {d.max():.2g} m")
        q[d > 0] = nearest[d > 0]
        out = np.empty((len(q), values.shape[1]))
        todo, miss = np.arange(len(q)), None
        for candidates in (12, 48, len(self.tri)):      # flat elements can hide the right one
            try:
                elem, bary = locate(x, self.tri, q[todo], candidates)
            except RemeshError:
                continue
            N, nodes = Q.p2(bary)[0], self.tri[elem]
            miss = np.linalg.norm(np.einsum("na,nak->nk", N, x[nodes]) - q[todo], axis=1)
            out[todo] = np.einsum("na,nak->nk", N, values[nodes])
            todo = todo[miss > 1e-4 * self.size]
            if len(todo) == 0:
                return out
        raise MapError(f"{len(todo)} of {len(q)} points could not be placed in the mesh")

    def to_reference(self, rz, slack=1e-4):
        """(R, Z, angle) for current points (n, 2). The reference angle is theta - angle.

        Points up to `slack` outside the glass take the nearest surface point's values; others raise
        MapError.
        """
        return self._carry(self.x, self.poly, rz, np.column_stack([self.X, self.angle]), slack)

    def to_current(self, RZ, slack=1e-4):
        """(r, z, angle) for reference points (n, 2). The current angle is Theta + angle."""
        return self._carry(self.X, self.ref_poly, RZ, np.column_stack([self.x, self.angle]), slack)

    def carry(self, points, slack=1e-4):
        """Current Cartesian positions of material points given in reference Cartesian (n, 3)."""
        c = cylindrical(points)
        r, z, a = self.to_current(c[:, [0, 2]], slack).T
        return cartesian(np.column_stack([np.maximum(r, 0), c[:, 1] + a, z]))


def _to_polygon(poly, q):
    """(signed distance, nearest point) from points to a closed polygon. Negative inside."""
    a, e = poly, np.roll(poly, -1, axis=0) - poly
    # The nearest edge has an end within half an edge length of the nearest vertex's distance.
    _, near = cKDTree(a).query(q, k=min(8, len(a)))
    d, best = np.full(len(q), np.inf), np.zeros_like(q)
    for k in np.concatenate([near.T, (near.T - 1) % len(a)]):
        w = q - a[k]
        t = np.clip((w * e[k]).sum(1) / np.maximum((e[k] ** 2).sum(1), 1e-300), 0, 1)
        p = a[k] + t[:, None] * e[k]
        dist = np.hypot(*(q - p).T)
        better = dist < d
        d[better], best[better] = dist[better], p[better]
    inside = np.zeros(len(q), bool)
    b = a + e
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = e[:, 0] / e[:, 1]
        for s in range(0, len(q), 20000):
            p = q[s:s + 20000]
            up = (a[None, :, 1] > p[:, 1, None]) != (b[None, :, 1] > p[:, 1, None])
            cut = a[:, 0] + (p[:, 1, None] - a[:, 1]) * slope
            inside[s:s + 20000] = ((up & (p[:, 0, None] < cut)).sum(1) % 2).astype(bool)
    return np.where(inside, -d, d), best


def signed_distance(poly, q):
    """Distance from points to a closed polygon, negative inside."""
    return _to_polygon(poly, np.asarray(q, float))[0]
