"""Mistakes written into a piece's fields, for what the simulator's tools cannot do.

Each edit is one table in a catalog entry's `edit` list:

    {heat = {amount = -150, at = 0.35, width = 3}}     K, in a band (mm) at a height (0 tip, 1 pipe)
    {heat = {amount = -40}}                            K, everywhere
    {heat = {amount = 50, gradient = true}}            tip cooler by 50 K, pipe end warmer by 50 K
    {through = 50}                  skin 50 K hotter and inside face 50 K cooler, mean unchanged
    {air = 0.7}                     the bubble keeps this share of its air
    {match_stiffness = true}        temperatures changed until viscosity times wall follows the
                                    nominal piece's pattern along the wall
"""
import numpy as np
from scipy.spatial import cKDTree

from .. import materials
from ..control import shape
from ..energies import quadrature as Q
from ..state import CAVITY, replace


def _along(state, n=800):
    """(distance along the outer face from the pipe to the point nearest each node, the face)."""
    curve = shape.outer_profile(state, n)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(curve, axis=0).T))])
    _, i = cKDTree(curve).query(np.column_stack([state.x[:, 0], shape.ends(state)[1] - state.x[:, 1]]))
    return s[i], (s, curve)


def volume_mean(state, nodal):
    """Mean of a nodal field over the glass."""
    X = state.x[state.tri]
    a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    r = np.einsum("qa,ea->eq", Q.N, X[..., 0])
    w = r * Q.W * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None]
    return float((w * np.einsum("qa,ea->eq", Q.N, nodal[state.tri])).sum() / w.sum())


def heat(state, amount, at=None, width=None, gradient=False):
    """Change the temperature everywhere, as a tip-to-pipe gradient, or in a band along the wall."""
    tip, pipe = shape.ends(state)
    if gradient:
        dT = amount * (2 * (state.x[:, 1] - tip) / (pipe - tip) - 1)
    elif at is None:
        dT = np.full(len(state.x), float(amount))
    else:
        mine, (s, curve) = _along(state)
        s0 = s[np.argmax(curve[:, 1] >= pipe - shape.height(state, at))]
        dT = amount * np.exp(-0.5 * ((mine - s0) / width) ** 2)
    return replace(state, T=state.T + dT)


def through(state, amount):
    """Skin hotter by `amount` and the inside face cooler by as much, with the mean unchanged."""
    out = cKDTree(shape.surface(state, samples=25)[0]).query(state.x)[0]
    inn = cKDTree(shape.surface(state, CAVITY, 25)[0]).query(state.x)[0]
    dT = amount * (1 - 2 * out / np.maximum(out + inn, 1e-12))
    return replace(state, T=state.T + dT - volume_mean(state, dT))


def air(state, share):
    return replace(state, gas_n=state.gas_n * np.where(np.arange(len(state.gas_n)) == 0, share, 1.0))


def match_stiffness(state, nominal, glasses, rounds=3):
    """Shift temperatures so that viscosity times wall has the nominal pattern along the wall.

    Only the pattern is matched. The piece keeps its own overall level, and its own shape and wall.
    """
    from ..control.transport import chain
    want = chain(nominal, glasses)
    want = np.log(want.viscosity * want.thickness)
    for _ in range(rounds):
        c = chain(state, glasses)
        gap = want - np.log(c.viscosity * c.thickness)
        gap -= np.median(gap)
        mine, _ = _along(state)
        shift = np.interp(mine, c.along, gap)
        log_eta = np.asarray(materials.log10_viscosity(glasses, 0, state.T)) + shift / np.log(10)
        state = replace(state, T=np.asarray(materials.temperature_at(glasses, 0, log_eta)))
    return state


def apply(state, edit, nominal=None, glasses=None):
    (kind, value), = edit.items()
    if kind == "heat":
        value = dict(value)
        if "width" in value:
            value["width"] *= 1e-3
        return heat(state, **value)
    if kind == "through":
        return through(state, value)
    if kind == "air":
        return air(state, value)
    if kind == "match_stiffness":
        if nominal is None:
            raise ValueError("match_stiffness needs the nominal piece at the same station")
        return match_stiffness(state, nominal, glasses or materials.system96())
    raise ValueError(f"unknown edit {kind!r}")
