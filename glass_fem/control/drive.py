"""What the tools can drive: the flow a piece starts under air pressure or a tool's push.

Each response is one linear solve on the piece as it stands (step.flow_response), so it sees the
whole piece: a cold band moves less and shields its neighbors, and squeezing a sealed bubble
swells the rest of it. It is a first-order picture. The piece changes shape and cools as it is
worked, and the responses change with it.
"""
from typing import NamedTuple

import numpy as np

from ..state import MAX_CAVITIES, PIPE, Controls, Params, boundary_condition, replace
from ..step import flow_response
from . import shape


class Effects(NamedTuple):
    """Change per unit of load and time, at equal steps of length along the outer face."""
    outline: np.ndarray     # (k, n, 2) m: (radius, distance below the pipe)
    wall: np.ndarray        # (k, n) log of the wall thickness


def ring_load(state, height, width=3e-3):
    """Nodal forces (n, 2) of 1 N pressing the outer face toward the axis around a height."""
    nodes = shape.outer_nodes(state)
    x = state.x[nodes]
    span = np.hypot(*(x[2::2] - x[:-2:2]).T)        # quadratic edges: end, middle, end
    w = np.zeros(len(nodes))
    np.add.at(w, np.arange(0, len(nodes) - 2, 2), span / 6)
    np.add.at(w, np.arange(2, len(nodes), 2), span / 6)
    w[1::2] += 4 * span / 6
    w *= x[:, 0] * np.exp(-0.5 * ((x[:, 1] - height) / width) ** 2)
    f = np.zeros_like(state.x)
    f[nodes, 0] = -w / w.sum()
    return f


def responses(state, glasses, heights, seconds):
    """Velocities (1 + len(heights), n, 2): per Pa in the bubble, then per N of a tool at each height.

    The pipe is held. The bubble is sealed while a tool pushes, and over `seconds` its air pushes back.
    """
    hold = boundary_condition(PIPE, vr=0, vz=0, spin=0)[None]
    sealed = np.append(np.nan, np.zeros(MAX_CAVITIES - 1))
    c = lambda gauge: Controls(dt=np.array(float(seconds)), bcs=hold, gauge=gauge)
    air = flow_response(state, c(np.zeros(MAX_CAVITIES)), Params(glasses), pressure=[0])
    push = flow_response(state, c(sealed), Params(glasses), [ring_load(state, h) for h in heights])
    return np.concatenate([air, push])


def effects(state, velocities, n, travel=1e-4):
    """What each flow does to the outline and the wall, measured as results are measured."""
    p0, w0 = shape.outer_profile(state, n), shape.wall_profile(state, n)
    out, wall = [], []
    for v in velocities:
        eps = travel / np.abs(v).max()
        moved = replace(state, x=state.x + eps * v)
        out.append((shape.outer_profile(moved, n) - p0) / eps)
        wall.append(np.log(shape.wall_profile(moved, n) / w0) / eps)
    return Effects(np.array(out), np.array(wall))
