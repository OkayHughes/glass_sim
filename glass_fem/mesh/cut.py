"""Cracking a piece off the pipe: everything on the pipe's side of a height is removed.

What is left is an open vessel. Its outer face and its new rim are FREE, and its inner face stays a
CAVITY face, now open to the room: give it a gauge pressure of zero instead of sealing it. No node
is on a pipe any more, so the piece has to stand on something.
"""
import numpy as np

from ..state import AXIS, BONDED, CAVITY, FREE, MAX_CAVITIES, PIPE, R_GAS, replace
from .generate import Segment, mesh_region
from .remesh import RemeshError, _ordered_edges, remesh, transfer, wall_samples

_T = np.linspace(-1, 1, 9)[:-1]
_N = np.stack([_T * (_T - 1) / 2, _T * (_T + 1) / 2, 1 - _T**2], 1)


def _faces(state):
    """Polylines of the outer face (tip to pipe), the inner face (pipe to axis) and the axis (to the tip)."""
    order = _ordered_edges(state)
    E, tag = state.edges[order], state.edge_tag[order]
    on_axis = np.all(state.x[E[:, :2], 0] == 0, axis=1)
    kind = np.where(tag == FREE, 0, np.where(tag == CAVITY, 1, np.where(on_axis, 2, 3)))
    if np.any(tag > CAVITY) or not {0, 1, 2, 3} <= set(kind):
        raise NotImplementedError("cracking off needs one bubble that opens into a pipe")
    start = np.flatnonzero(kind != np.roll(kind, 1))
    if len(start) != 4:
        raise NotImplementedError("cracking off needs an outer face, a pipe, an inner face and an axis, once each")
    lines = {}
    for a, b in zip(start, np.roll(start, -1)):
        idx = np.arange(a, b if b > a else b + len(E)) % len(E)
        pts = np.einsum("qa,eai->eqi", _N, state.x[E[idx]]).reshape(-1, 2)
        lines[int(kind[a])] = np.vstack([pts, state.x[E[idx[-1], 1]]])
    return lines[0], lines[1], lines[2]


def _crossing(line, z, what):
    """(index of the segment, point) where a polyline crosses the height z, which it must do once."""
    d = line[:, 1] - z
    hit = np.flatnonzero(d[:-1] * d[1:] <= 0)
    hit = hit[np.append(True, np.diff(hit) > 1)[:len(hit)]]      # a point exactly on the line counts once
    if len(hit) != 1:
        raise ValueError(f"the {what} face crosses the cut {len(hit)} times; it must cross once")
    i = int(hit[0])
    t = d[i] / (d[i] - d[i + 1]) if d[i] != d[i + 1] else 0.0
    return i, line[i] + t * (line[i + 1] - line[i])


def _curve(line):
    s = np.append(0, np.cumsum(np.hypot(*np.diff(line, axis=0).T)))
    return (lambda u: np.column_stack([np.interp(np.asarray(u) * s[-1], s, line[:, k]) for k in (0, 1)])), s[-1]


def crack_off(state, z, opt):
    """The piece below the height z, on a fresh mesh, with the fields it had there.

    Raises ValueError if either face crosses that height more than once: the cut would then free
    more than one piece.
    """
    outer, inner, axis = _faces(state)
    if outer[0, 1] > outer[-1, 1]:
        raise NotImplementedError("the tip is expected below the pipe")
    i, po = _crossing(outer, z, "outer")
    j, pi = _crossing(inner, z, "inner")
    outer, inner = np.vstack([outer[:i + 1], po]), np.vstack([pi, inner[j + 1:]])
    h = min(opt.h_max, max(wall_samples(state, opt).glass.min(), np.hypot(*(po - pi))) / opt.layers)
    segments = []
    for line, edge_tag, node_tag in ((outer, FREE, 0), (np.array([po, pi]), FREE, 0), (inner, CAVITY, 0),
                                     (axis, BONDED, AXIS)):
        f, length = _curve(line)
        segments.append(Segment(f, max(2, round(length / h)), edge_tag, node_tag))
    new = transfer(state, *mesh_region(segments, 0.6 * h * h))
    a, b = inner[:-1], inner[1:]
    V = abs(np.pi / 3 * np.sum((a[:, 0]**2 + a[:, 0] * b[:, 0] + b[:, 0]**2) * (b[:, 1] - a[:, 1])))
    gas = np.zeros(MAX_CAVITIES)
    gas[0] = 101325.0 * V / (R_GAS * state.gas_T[0])
    new = replace(new, gas_n=gas, reservoir=np.zeros(MAX_CAVITIES))
    try:
        return remesh(new, opt)
    except RemeshError:
        return new


def standing(state):
    """Whether the piece is off the pipe."""
    return not np.any(state.node_tag & PIPE)
