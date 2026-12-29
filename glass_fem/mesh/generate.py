"""Quadratic triangle meshes of the r-z half plane, with boundary nodes on the true curves.

Every generator returns (x, tri, edges, edge_tag, node_tag). Boundary loops run
counterclockwise in (r, z), so the glass is on the left of each edge.
"""
from typing import Callable, NamedTuple

import numpy as np
import triangle

from ..state import AXIS


class Segment(NamedTuple):
    curve: Callable   # maps s in [0, 1] to (r, z); vectorized over s
    n: int            # number of element edges
    edge_tag: int
    node_tag: int = 0


def line(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return lambda s: a + np.asarray(s)[..., None] * (b - a)


def _finish(corners, tri3, bedges, bmid, btag, bnode):
    """Add midside nodes. bmid gives the exact midside position of each boundary edge."""
    e = np.concatenate([tri3[:, [0, 1]], tri3[:, [1, 2]], tri3[:, [2, 0]]])
    uniq, inv = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    mids = corners[uniq].mean(axis=1)
    n, m = len(corners), len(tri3)
    tri = np.column_stack([tri3, n + inv.reshape(3, m).T])
    lookup = {tuple(k): i for i, k in enumerate(uniq)}
    idx = np.array([lookup[tuple(sorted(k))] for k in bedges])
    mids[idx] = bmid
    x = np.concatenate([corners, mids])
    edges = np.column_stack([bedges, n + idx])
    node_tag = np.zeros(len(x), dtype=np.int64)
    for k in range(3):
        np.bitwise_or.at(node_tag, edges[:, k], bnode)
    return x, tri.astype(np.int64), edges.astype(np.int64), np.asarray(btag, np.int64), node_tag


def mesh_region(segments, max_area, min_angle=30):
    """Mesh the region enclosed by a closed counterclockwise loop of segments."""
    pts, mids, tags, ntags = [], [], [], []
    for seg in segments:
        s = np.linspace(0.0, 1.0, seg.n + 1)
        pts.append(seg.curve(s[:-1]))
        mids.append(seg.curve(0.5 * (s[:-1] + s[1:])))
        tags += [seg.edge_tag] * seg.n
        ntags += [seg.node_tag] * seg.n
    pts, mids = np.concatenate(pts), np.concatenate(mids)
    n = len(pts)
    bedges = np.column_stack([np.arange(n), (np.arange(n) + 1) % n])
    # YY: never split boundary edges, so the loop resolution stays under the caller's control.
    # Coordinates are normalized because Triangle parses max_area from decimal text.
    scale = np.ptp(pts, axis=0).max()
    out = triangle.triangulate({"vertices": pts / scale, "segments": bedges},
                               f"pq{min_angle}a{max_area / scale**2:.12f}YY")
    corners = out["vertices"] * scale
    corners[:n] = pts
    x, *rest, node_tag = _finish(corners, out["triangles"], bedges, mids, tags,
                                 np.array(ntags, np.int64))
    x[(node_tag & AXIS) > 0, 0] = 0.0
    return x, *rest, node_tag


def mesh_mapped(f, nu, nv, sides):
    """Structured mesh of f(u, v) on the unit square; f must preserve orientation.

    sides holds (edge_tag, node_tag) for v=0, u=1, v=1, u=0.
    """
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    uv = np.column_stack([u.ravel(), v.ravel()])
    idx = np.arange(len(uv)).reshape(nu + 1, nv + 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    even = (np.add.outer(np.arange(nu), np.arange(nv)) % 2 == 0)[..., None]
    t1 = np.where(even, np.stack([a, b, c], -1), np.stack([a, b, d], -1))
    t2 = np.where(even, np.stack([a, c, d], -1), np.stack([b, c, d], -1))
    tri3 = np.concatenate([t1.reshape(-1, 3), t2.reshape(-1, 3)])
    loops = [idx[:, 0], idx[-1, :], idx[::-1, -1], idx[0, ::-1]]
    bedges = np.concatenate([np.column_stack([q[:-1], q[1:]]) for q in loops])
    lens = [len(q) - 1 for q in loops]
    btag = np.repeat([s[0] for s in sides], lens)
    bnode = np.repeat(np.array([s[1] for s in sides], np.int64), lens)
    xy = lambda q: np.column_stack(f(q[:, 0], q[:, 1]))
    x, tri, edges, et, nt = _finish(uv, tri3, bedges, uv[bedges].mean(axis=1), btag, bnode)
    # _finish built everything in parameter space; map all nodes, interior midsides included.
    x = xy(np.concatenate([uv, x[len(uv):]]))
    x[(nt & AXIS) > 0, 0] = 0.0
    return x, tri, edges, et, nt
