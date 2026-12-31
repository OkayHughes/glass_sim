"""Full r-z remesh: resample the boundary, rebuild the interior, transfer the fields.

The boundary is cut into runs at tag changes and sharp corners. Each run becomes a cubic spline,
resampled by a size field, then nudged along its normal so glass and cavity volumes are unchanged.
"""
from typing import NamedTuple

import numpy as np
import triangle
from scipy.interpolate import CubicSpline, RBFInterpolator
from scipy.spatial import cKDTree

from .. import tools as tl
from ..energies import contact
from ..energies import quadrature as Q
from ..failure import tier_b
from ..state import AXIS, BONDED, CAVITY, FREE, PIPE, SYMMETRY, bucket, pad, replace
from .generate import _finish

def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


_NODES = Q.p2(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]]))[1]


class RemeshOptions(NamedTuple):
    h_max: float                  # largest edge length
    min_thickness: float = 1e-4   # a thinner wall, or a neck of smaller radius, is a rupture
    layers: float = 2.0           # elements across a wall, or from the surface to the axis
    max_turn: float = 0.3         # largest turning angle of a boundary edge, rad
    grading: float = 0.3          # largest growth of element size per unit distance
    corner_angle: float = 0.6     # sharper corners than this are kept, rad
    min_quality: float = 0.25     # remesh below this element quality
    h_surface: float = np.inf     # cap on surface element size, to resolve a chilled skin
    max_stretch: float = 2.0      # remesh when an edge exceeds its target by this factor
    poor_quality: float = 0.1     # accept down to this if it still improves on the old mesh
    max_reach: float = np.inf     # a piece on a pipe that is longer than this, by `reach`, has run away


class RemeshError(RuntimeError):
    pass


def quality(state):
    """Worst element quality in [0, 1]: triangle shape, and evenness of the P2 Jacobian."""
    X = state.x[state.tri]
    d = np.linalg.det(np.einsum("eai,qaj->eqij", X, _NODES))
    if d.min() <= 0:
        return 0.0
    c = X[:, :3]
    l2 = ((c - np.roll(c, -1, axis=1)) ** 2).sum((1, 2))
    a, b = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    shape = 2 * np.sqrt(3) * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / l2
    return float(min(shape.min(), (d.min(1) / d.max(1)).min()))


def _ordered_edges(state):
    nxt = {int(e[0]): i for i, e in enumerate(state.edges)}
    order = [0]
    while state.edges[order[-1], 1] != state.edges[0, 0]:
        order.append(nxt[int(state.edges[order[-1], 1])])
    if len(order) != len(state.edges):
        raise NotImplementedError("remeshing supports a single boundary loop")
    return np.array(order)


class _Run:
    """A smooth piece of boundary with one edge tag and one node tag."""

    def __init__(self, pts, edge_tag, node_tag, ends):
        self.edge_tag, self.node_tag = edge_tag, node_tag
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        self.length = s[-1]
        # A free surface meets the axis and the symmetry plane at a right angle.
        bc, self.pinned = [], []
        for k, tag in enumerate(ends):
            t = (pts[1] - pts[0]) if k == 0 else (pts[-1] - pts[-2])
            t = t / np.linalg.norm(t)
            ax = 0 if tag & AXIS else 1 if tag & SYMMETRY else None
            square = ax is not None and edge_tag != BONDED and abs(t[ax]) > 0.94
            self.pinned.append(not square)
            bc.append((1, np.sign(t[ax]) * np.eye(2)[ax]) if square else None)
        if len(pts) < 4:
            bc = [b or (2, np.zeros(2)) for b in bc]
        else:
            natural = (2, np.zeros(2))
            bc = [b or natural for b in bc] if any(bc) else "not-a-knot"
        self.f = CubicSpline(s, pts, bc_type=bc)

    def normal(self, s):
        t = self.f(s, 1)
        return np.column_stack([t[:, 1], -t[:, 0]]) / np.linalg.norm(t, axis=1)[:, None]

    def curvature(self, s):
        a, b = self.f(s, 1), self.f(s, 2)
        return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.linalg.norm(a, axis=1) ** 3

    def weight(self, s):
        """Shape of the volume correction: zero at ends that must stay put."""
        u = s / self.length
        w = np.ones_like(u)
        if self.pinned[0]:
            w *= np.minimum(1, 4 * u)
        if self.pinned[1]:
            w *= np.minimum(1, 4 * (1 - u))
        return w


def _runs(state, opt):
    order = _ordered_edges(state)
    E = state.edges[order]
    etag, ntag = state.edge_tag[order], state.node_tag[E[:, 2]]
    x = state.x
    t_in = 3 * x[E[:, 1]] + x[E[:, 0]] - 4 * x[E[:, 2]]     # end tangents of each P2 edge
    t_out = 4 * x[E[:, 2]] - 3 * x[E[:, 0]] - x[E[:, 1]]
    a, b = np.roll(t_in, 1, axis=0), t_out
    turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    cut = ((etag != np.roll(etag, 1)) | (ntag != np.roll(ntag, 1)) | (turn > opt.corner_angle))
    starts = np.flatnonzero(cut)
    if len(starts) == 0:
        raise NotImplementedError("the boundary loop needs at least one corner")
    runs = []
    for i, j in zip(starts, np.append(starts[1:], starts[0] + len(E))):
        k = np.arange(i, j) % len(E)
        ids = np.append(E[k][:, [0, 2]].ravel(), E[k[-1], 1])
        runs.append(_Run(x[ids], int(etag[i]), int(ntag[i]),
                         (int(state.node_tag[ids[0]]), int(state.node_tag[ids[-1]]))))
    return runs


def _ray_distance(p, d, a, b):
    """Distance from each p along d to the nearest segment a-b where the ray leaves the glass.

    den = d . (outward normal) |e|, so requiring it positive rejects the ray's own surface.
    """
    e = b - a
    w = a[None] - p[:, None]
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    hit = (den > 0.3 * np.linalg.norm(e, axis=1)) & (t > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)
    return np.where(hit, t, np.inf).min(axis=1)


class SizeField(NamedTuple):
    """Graded edge-length targets carried by samples along the boundary."""
    points: np.ndarray
    h: np.ndarray
    grading: float
    h_max: float
    thickness: float          # thinnest wall or neck radius
    where: np.ndarray         # its surface location

    def __call__(self, q):
        out = np.empty(len(q))
        for i in range(0, len(q), 2000):
            d = np.linalg.norm(q[i:i + 2000, None] - self.points[None], axis=2)
            out[i:i + 2000] = np.minimum(self.h_max, (self.h + self.grading * d).min(axis=1))
        return out


class WallSamples(NamedTuple):
    points: np.ndarray     # (k, 2) on free and cavity surfaces
    glass: np.ndarray      # thickness of glass behind each point, or distance to the axis
    hit_r: np.ndarray      # radius where that ray ends: 0 on the axis
    air: np.ndarray        # clear distance in front of it, inf if nothing faces it


def wall_samples(state, opt):
    """Glass thickness and air gaps around the surface, along its normals."""
    runs = _runs(state, opt)
    segs, solid = [], []
    for r in runs:
        s = np.linspace(0, r.length, max(8, 2 * (len(r.f.x) - 1)) + 1)
        if r.edge_tag != BONDED:
            segs.append((r, s))
        elif r.node_tag & AXIS:
            solid.append(r.f(s))
    walls = [r.f(s) for r, s in segs]
    A, B = (np.concatenate([w[a:b] for w in walls + solid]) for a, b in ((0, -1), (1, None)))
    Aw, Bw = (np.concatenate([w[a:b] for w in walls]) for a, b in ((0, -1), (1, None)))
    mid = [0.5 * (s[:-1] + s[1:]) for _, s in segs]
    P = np.concatenate([r.f(s) for (r, _), s in zip(segs, mid)])
    N = np.concatenate([r.normal(s) for (r, _), s in zip(segs, mid)])
    glass = _ray_distance(P, -N, A, B)
    hit = np.where(np.isfinite(glass), P[:, 0] - np.where(np.isfinite(glass), glass, 0) * N[:, 0], np.inf)
    hit = np.where(np.abs(hit) < 1e-6 * np.ptp(state.x[:, 0]), 0.0, hit)
    air = _ray_distance(P, N, Bw, Aw)           # reversed segments: rays entering glass
    with np.errstate(divide="ignore", invalid="ignore"):
        across = np.where(N[:, 0] < -0.3, -2 * P[:, 0] / N[:, 0], np.inf)    # through the axis
    return WallSamples(P, glass, hit, np.minimum(air, across))


def _tool_size(points, opt, tools):
    """Edge length that lets the surface wrap around nearby tools."""
    rows, centers = tools
    d = np.maximum(np.asarray(contact.point_gaps(rows, centers, pad(points, bucket(len(points)))))
                   [:, :len(points)], 0)
    return (opt.max_turn * tl.get(rows, "radius")[:, None] + opt.grading * d).min(axis=0)


def size_field(state, opt, runs=None, tools=None):
    runs = _runs(state, opt) if runs is None else runs
    P, H, TH, A, B = [], [], [], [], []
    samples = []
    for r in runs:
        n = max(8, 2 * (len(r.f.x) - 1))
        s = np.linspace(0, r.length, n + 1)
        pts = r.f(s)
        if r.edge_tag != BONDED or r.node_tag & AXIS:
            A.append(pts[:-1])
            B.append(pts[1:])
        samples.append((r, 0.5 * (s[:-1] + s[1:])))
    A, B = np.concatenate(A), np.concatenate(B)
    for r, s in samples:
        p = r.f(s)
        h, th = np.full(len(s), opt.h_max), np.full(len(s), np.inf)
        if r.edge_tag != BONDED:
            th = _ray_distance(p, -r.normal(s), A, B)
            h = np.minimum(np.minimum(h, opt.h_surface), th / opt.layers)
            h = np.minimum(h, opt.max_turn / np.maximum(r.curvature(s), 1e-30))
            if tools is not None and r.edge_tag == FREE:
                h = np.minimum(h, _tool_size(p, opt, tools))
        P.append(p)
        H.append(np.maximum(h, 0.5 * opt.min_thickness / opt.layers))
        TH.append(th)
    P, H, TH = np.concatenate(P), np.concatenate(H), np.concatenate(TH)
    i = int(TH.argmin())
    return SizeField(P, H, opt.grading, opt.h_max, float(TH[i]), P[i])


def needs_remesh(state, opt, size):
    if quality(state) < opt.min_quality:
        return True
    e = state.x[state.edges]
    length = np.linalg.norm(e[:, 1] - e[:, 0], axis=1)
    return bool((length > opt.max_stretch * size(e[:, 2])).any())


def crossing(state):
    """Where the boundary crosses itself: ((r, z), tags of the two edges), or None if it does not.

    Each quadratic edge is tested as its two chords. Glass that folds onto itself, or runs over
    the end of the pipe and across its face, leaves no region to mesh.
    """
    E = state.edges
    a = state.x[np.column_stack([E[:, 0], E[:, 2]]).ravel()]
    b = state.x[np.column_stack([E[:, 2], E[:, 1]]).ravel()]
    d, w = b - a, a[None] - a[:, None]                    # w[i, j] = a[j] - a[i]
    den = d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * d[None, :, 1] - w[..., 1] * d[None, :, 0]) / den
        u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    eps = 1e-9
    hit = (t > eps) & (t < 1 - eps) & (u > eps) & (u < 1 - eps)
    if not hit.any():
        return None
    i, j = np.argwhere(hit)[0]
    return a[i] + t[i, j] * d[i], (int(state.edge_tag[i // 2]), int(state.edge_tag[j // 2]))


def reach(state):
    """How far a piece on a pipe has run from it: (ratio, (r, z) of its far end).

    The ratio is the distance from the pipe's face to the farthest glass, over the diameter of the
    sphere that holds what the outer surface encloses. A gather is near 1.2 and a round vessel
    near 1; glass running off the pipe passes 3 within seconds. (nan, None) if no node is on a
    pipe.
    """
    on = (state.node_tag & PIPE) > 0
    if not on.any():
        return np.nan, None
    z = state.x[:, 1] - state.x[on, 1].mean()
    far = np.abs(z).argmax()
    E = state.edges[state.edge_tag == FREE]
    a, b = state.x[np.concatenate([E[:, 0], E[:, 2]])], state.x[np.concatenate([E[:, 2], E[:, 1]])]
    V = abs(np.pi / 3 * np.sum((a[:, 0]**2 + a[:, 0] * b[:, 0] + b[:, 0]**2) * (b[:, 1] - a[:, 1])))
    if V <= 0:
        return np.nan, None
    return float(abs(z[far]) / (6 * V / np.pi) ** (1 / 3)), np.array([0.0, state.x[far, 1]])


def _revolved(e):
    """pi * integral of r^2 dz over P2 edges (k, 3, 2). Over a closed loop this is the volume."""
    return np.pi * np.sum(Q.WS * (e[:, :, 0] @ Q.NE.T) ** 2 * (e[:, :, 1] @ Q.DNE.T))


def _resample(runs, size, shrink):
    """Edge-end and midside parameters per run, equidistributing the size field."""
    out = []
    for r in runs:
        s = np.linspace(0, r.length, max(200, 8 * len(r.f.x)))
        rho = 1.0 / (shrink * size(r.f(s)))
        c = np.concatenate([[0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(s))])
        n = max(2, int(np.ceil(c[-1])))
        k = np.interp(np.linspace(0, c[-1], n + 1), c, s)
        k[-1] = r.length
        out.append((k, 0.5 * (k[1:] + k[:-1])))
    return out


def _boundary_points(runs, params, delta):
    """Run nodes and midsides, displaced along the normal by delta times the run weight."""
    out = []
    for r, (k, m), d in zip(runs, params, delta):
        def f(s):
            return r.f(s) + d * r.weight(s)[:, None] * r.normal(s)
        out.append([f(k), f(m)])
    for i in range(len(out)):          # neighbors share end nodes exactly
        j = (i + 1) % len(out)
        moved = i if runs[i].edge_tag != BONDED else j
        end = out[i][0][-1] if moved == i else out[j][0][0]
        out[i][0][-1] = out[j][0][0] = end.copy()
    for r, (k, m) in zip(runs, out):   # straight constrained runs stay on their line
        if r.node_tag & AXIS:
            k[:, 0] = m[:, 0] = 0.0
            m[:, 1] = 0.5 * (k[1:, 1] + k[:-1, 1])
    return out


def _edges_of(pts):
    k, m = pts
    return np.stack([k[:-1], k[1:], m], axis=1)


def _corrected_boundary(state, runs, params):
    """Offset the cavity walls, then the outer surface, to restore every volume."""
    old = state.x[state.edges]
    delta = np.zeros(len(runs))
    tags = sorted({r.edge_tag for r in runs if r.edge_tag >= CAVITY})
    groups = [(t, _revolved(old[state.edge_tag == t]), t) for t in tags]
    if any(r.edge_tag == FREE for r in runs):
        groups.append((FREE, _revolved(old), None))
    scale = abs(_revolved(old))
    for tag, target, only in groups:
        idx = [i for i, r in enumerate(runs) if r.edge_tag == tag]

        def miss(d):
            delta[idx] = d
            pts = _boundary_points(runs, params, delta)
            use = [p for p, r in zip(pts, runs) if only is None or r.edge_tag == only]
            return sum(_revolved(_edges_of(p)) for p in use) - target

        d0, f0 = 0.0, miss(0.0)
        d1 = 1e-6 * max(runs[i].length for i in idx)
        for _ in range(20):
            if abs(f0) < 1e-14 * scale:
                break
            f1 = miss(d1)
            if f1 == f0:
                break
            d0, f0, d1 = d1, f1, d1 - f1 * (d1 - d0) / (f1 - f0)
        delta[idx] = d0
        if abs(miss(d0)) > 1e-10 * scale:
            raise RemeshError("volume correction did not converge")
    return _boundary_points(runs, params, delta)


def _split_corners(x, tri3, bedges):
    """Flip the interior edge of any triangle holding two boundary edges.

    Such a triangle flattens when its corner opens, and it cannot represent the corner pressure.
    """
    tri3 = tri3.copy()
    bset = {tuple(sorted(e)) for e in bedges.tolist()}
    area = lambda t: _cross(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]])
    owner = {}
    for i, t in enumerate(tri3.tolist()):
        for k in range(3):
            owner.setdefault(tuple(sorted((t[k], t[(k + 1) % 3]))), set()).add(i)
    for i in range(len(tri3)):
        t = tri3[i].tolist()
        inner = [k for k in range(3) if tuple(sorted((t[k], t[(k + 1) % 3]))) not in bset]
        if len(inner) != 1:
            continue
        k = inner[0]
        a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        j = next(iter(owner[tuple(sorted((a, b)))] - {i}), None)
        if j is None:
            continue
        d = next(v for v in tri3[j].tolist() if v not in (a, b))
        n1, n2 = [c, a, d], [c, d, b]
        if min(area(n1), area(n2)) < 0.15 * (area(t) + area(tri3[j].tolist())):
            continue
        for e, was, now in (((a, d), j, i), ((b, c), i, j)):
            owner[tuple(sorted(e))].discard(was)
            owner[tuple(sorted(e))].add(now)
        owner[tuple(sorted((c, d)))] = {i, j}
        del owner[tuple(sorted((a, b)))]
        tri3[i], tri3[j] = n1, n2
    return tri3


def _triangulate(pts, runs, size, shrink):
    k = np.concatenate([p[0][:-1] for p in pts])
    m = np.concatenate([p[1] for p in pts])
    counts = [len(p[1]) for p in pts]
    n = len(k)
    bedges = np.column_stack([np.arange(n), (np.arange(n) + 1) % n])
    scale = np.ptp(k, axis=0).max()
    mesh = triangle.triangulate({"vertices": k / scale, "segments": bedges}, "pq30YY")
    for _ in range(3):
        c = mesh["vertices"][mesh["triangles"]].mean(axis=1) * scale
        target = 0.6 * (shrink * size(c)) ** 2 / scale**2
        t = mesh["vertices"][mesh["triangles"]]
        a = 0.5 * np.abs(_cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        if (a <= 1.2 * target).all():
            break
        mesh = triangle.triangulate(
            {"vertices": mesh["vertices"], "triangles": mesh["triangles"], "segments": bedges,
             "triangle_max_area": target[:, None]}, "rpq30aYY")
    x = mesh["vertices"] * scale
    x[:n] = k
    tri3 = _split_corners(x, np.asarray(mesh["triangles"], np.int64), bedges)
    return _finish(x, tri3, bedges, m, np.repeat([r.edge_tag for r in runs], counts),
                   np.repeat(np.array([r.node_tag for r in runs], np.int64), counts))


def locate(x, tri, q, candidates=12):
    """Containing element and barycentric coordinates of points q in a curved P2 mesh.

    Points slightly outside get the nearest element, with coordinates clipped to it.
    """
    X = x[tri]
    _, near = cKDTree(X[:, 3:].mean(axis=1)).query(q, k=min(candidates, len(tri)))
    near = near.reshape(len(q), -1)
    best = np.full(len(q), -np.inf)
    elem, bary = np.zeros(len(q), np.int64), np.zeros((len(q), 3))
    for e in near.T:
        todo = np.flatnonzero(best < -1e-10)
        if len(todo) == 0:
            break
        Xe, l = X[e[todo]], np.full((len(todo), 3), 1 / 3)
        for _ in range(12):
            N, dN = Q.p2(l)
            res = q[todo] - np.einsum("na,nai->ni", N, Xe)
            J = np.einsum("nai,naj->nij", Xe, dN)
            det = np.linalg.det(J)
            J[np.abs(det) < 1e-300] = np.eye(2)
            d = np.clip(np.linalg.solve(J, res[..., None])[..., 0], -0.5, 0.5)
            l[:, 1:] += d
            l[:, 0] = 1 - l[:, 1] - l[:, 2]
        N, _ = Q.p2(l)
        miss = np.linalg.norm(q[todo] - np.einsum("na,nai->ni", N, Xe), axis=1)
        size = np.linalg.norm(Xe[:, 1] - Xe[:, 0], axis=1)
        score = np.where(miss < 1e-6 * size, l.min(axis=1), -np.inf)
        better = score > best[todo]
        k = todo[better]
        best[k], elem[k], bary[k] = score[better], e[k], l[better]
    lost = ~np.isfinite(best)
    if lost.any():
        raise RemeshError(f"{lost.sum()} points could not be located in the old mesh")
    bary = np.maximum(bary, 0)
    return elem, bary / bary.sum(axis=1, keepdims=True)


def smooth_transfer(x, values, q, neighbors=32):
    """Interpolate smooth nodal fields, exact for cubic polynomials (fourth order)."""
    k = min(neighbors, len(x))
    try:
        return RBFInterpolator(x, values, neighbors=k, kernel="quintic", degree=3)(q)
    except np.linalg.LinAlgError:
        return RBFInterpolator(x, values, neighbors=k, kernel="quintic", degree=2)(q)


def remesh(state, opt, size=None):
    """A new state on a fresh mesh. Pure; time, gas and reservoirs are unchanged."""
    if len(np.unique(state.glass)) > 1 or len(np.unique(state.chart)) > 1:
        raise NotImplementedError("remeshing across glass or chart interfaces")
    runs = _runs(state, opt)
    size = size_field(state, opt, runs) if size is None else size
    best, best_q = None, 0.0
    for shrink in (1.0, 0.7, 0.5):
        pts = _corrected_boundary(state, runs, _resample(runs, size, shrink))
        x, tri, edges, etag, ntag = _triangulate(pts, runs, size, shrink)
        new = replace(state, x=x, tri=tri, edges=edges, edge_tag=etag, node_tag=ntag)
        q = quality(new)
        if best is None or q > best_q:
            best, best_q = (new,), q
        if q > opt.min_quality:
            break
    # A thin wedge, as where glass peels from the pipe's lip, may allow no good mesh.
    if best_q <= opt.min_quality and not best_q > max(opt.poor_quality, quality(state)):
        raise RemeshError(f"could not build an acceptable mesh: element quality {best_q:.3g}")
    new = best[0]
    return transfer(state, new.x, new.tri, new.edges, new.edge_tag, new.node_tag)


def transfer(state, x, tri, edges, etag, ntag):
    """The state's fields carried to another mesh of the same piece."""
    new = replace(state, x=x, tri=tri, edges=edges, edge_tag=etag, node_tag=ntag)
    elem, bary = locate(state.x, state.tri, x)
    N, _ = Q.p2(bary)
    old = state.tri[elem]
    # Temperature: quadratic, limited to the range of the containing element.
    Te = state.T[old]
    T = np.clip(np.einsum("na,na->n", N, Te), Te.min(axis=1), Te.max(axis=1))
    p = np.zeros(len(x))
    corner = np.unique(tri[:, :3])
    p[corner] = np.einsum("na,na->n", bary, state.p[old[:, :3]])[corner]
    smooth = smooth_transfer(state.x, np.column_stack([state.refX, state.twist]), x)
    smooth[(ntag & AXIS) > 0, 0] = 0.0
    at, where = locate(state.x, state.tri, np.einsum("qa,eai->eqi", Q.N, x[tri]).reshape(-1, 2))
    stress, fast = tier_b.transfer(state, at, where)
    stress, fast = stress.reshape(len(tri), -1, 4), fast.reshape(len(tri), -1, *fast.shape[1:])
    nearest = old[np.arange(len(x)), N.argmax(axis=1)]
    n = len(x)
    return replace(new, glass=np.full(len(tri), state.glass[0]), T=T, p=p, twist=smooth[:, 3],
                   chart=np.full(n, state.chart[0]), refX=smooth[:, :3],
                   T_freeze=state.T_freeze[nearest], stress=stress, stress_fast=fast,
                   diag=replace(state.diag, reaction=np.zeros((n, 2)), torque=np.zeros(n)))
