"""Viscous transport: the least viscous work that turns a piece into a goal shape.

Optimal transport, in its dynamic form, asks for the cheapest flow that carries one distribution
into another. Here the price of a flow is its viscous dissipation instead of its kinetic energy.
Cold glass is then expensive to move, and glass that need not strain costs nothing.

The piece is read as a chain of rings of equal glass volume along its wall. A ring that goes from
radius r0 and length s0 to r1 and s1, at steady rates over a time tau, dissipates

    4 eta V (Es^2 + Es Et + Et^2) / tau,     Et = ln(r1 / r0),   Es = ln(s1 / s0).

No other path is cheaper for that ring: the dissipation is a fixed quadratic in the rates of log
strain. A goal that is an outline leaves open how the glass is shared out along it, and the work is
minimized over that sharing, which is the transport plan. The result is in J.s. Divided by the time
allowed it is the energy needed; divided by the work the tools can deliver it is the least time.

Simplifications, all of which make this an estimate and not a bound:
- membrane kinematics: no bending and no shear through the wall, so thick walls and the glass under
  a tool are approximate;
- viscosity is frozen at its starting value, averaged through the wall;
- the goal curve is a mid-surface, though goals are drawn as outer faces;
- shapes on the way are not checked for being surfaces of revolution.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from ..energies import quadrature as Q
from ..materials import log10_viscosity
from . import shape


class Chain(NamedTuple):
    """Rings of glass from the pipe to the tip."""
    x: np.ndarray           # (k, 2) centroids (r, z)
    volume: np.ndarray      # (k,) m^3
    length: np.ndarray      # (k,) m along the wall
    T: np.ndarray           # (k,) deg C, mean over the ring
    viscosity: np.ndarray   # (k,) Pa.s, mean over the ring: resistance to stretching adds up
    along: np.ndarray = None    # (k,) m, where the ring sits along the outer face, from the pipe

    @property
    def thickness(self):
        return self.volume / (2 * np.pi * self.x[:, 0] * self.length)


class Curve(NamedTuple):
    """A goal mid-surface: radius against distance along it from the pipe."""
    s: np.ndarray
    r: np.ndarray


class Work(NamedTuple):
    total: float            # J.s
    rings: np.ndarray       # (k,) J.s, where the work goes
    length: np.ndarray      # (k,) m, the length each ring takes up on the goal
    strain: np.ndarray      # (k, 2) log strain along the wall and around the axis


def chain(state, glasses, rings=60):
    """Read a solid piece as rings of equal volume, ordered by the nearest point of its outer face."""
    X = state.x[state.tri]
    P = np.einsum("qa,eai->eqi", Q.N, X).reshape(-1, 2)
    a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    w = (2 * np.pi * P[:, 0].reshape(-1, len(Q.W)) * Q.W * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None]).ravel()
    T = np.einsum("qa,ea->eq", Q.N, state.T[state.tri]).ravel()
    eta = 10.0 ** np.asarray(log10_viscosity(glasses, 0, T))
    pipe = shape.ends(state)[1]
    face = shape.outer_profile(state, 800)
    _, along = cKDTree(face).query(np.column_stack([P[:, 0], pipe - P[:, 1]]))
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(face, axis=0).T))])[along]
    order = np.argsort(along, kind="stable")
    filled = np.cumsum(w[order]) - 0.5 * w[order]
    ring = np.minimum((filled / w.sum() * rings).astype(int), rings - 1)
    total = lambda v: np.bincount(ring, w[order] * v[order], rings)
    V = total(np.ones(len(w)))
    x = np.column_stack([total(P[:, 0]), total(P[:, 1])]) / V[:, None]
    edge = np.vstack([1.5 * x[0] - 0.5 * x[1], 0.5 * (x[1:] + x[:-1]), 1.5 * x[-1] - 0.5 * x[-2]])
    return Chain(x, V, np.hypot(*np.diff(edge, axis=0).T), total(T) / V, total(eta) / V, total(arc) / V)


def goal_curve(target):
    """The mid-surface of a piece (as a Chain) as a goal. Its far end closes on the axis."""
    s = np.cumsum(target.length) - 0.5 * target.length
    first = max(1.5 * target.x[0, 0] - 0.5 * target.x[1, 0], 1e-6)
    return Curve(np.concatenate([[0], s, [target.length.sum()]]), np.concatenate([[first], target.x[:, 0], [0]]))


@jax.jit
def _cost(u, r0, s0, weight, gs, gr):
    length = gs[-1] * jax.nn.softmax(u)
    r1 = jnp.interp(jnp.cumsum(length) - 0.5 * length, gs, gr)
    Et, Es = jnp.log(jnp.maximum(r1, 1e-7) / r0), jnp.log(length / s0)
    return weight * (Es**2 + Es * Et + Et**2), length, jnp.stack([Es, Et], 1)


_value_and_grad = jax.jit(jax.value_and_grad(lambda u, *a: _cost(u, *a)[0].sum()))


def viscous_work(start, goal, length=None):
    """Least viscous work to carry a Chain onto a Curve. With `length`, the sharing is given."""
    weight = 4 * start.viscosity * start.volume
    args = (start.x[:, 0], start.length, weight / weight.sum(), goal.s, goal.r)
    if length is not None:
        u = np.log(length)
    else:
        def f(u):
            v, g = _value_and_grad(u, *args)
            return float(v), np.asarray(g)
        even = np.full(len(weight), goal.s[-1] / len(weight))
        tries = [minimize(f, np.log(u0), jac=True, method="L-BFGS-B",
                          options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-10))
                 for u0 in (start.length, even)]
        u = min(tries, key=lambda t: t.fun).x
    rings, length, strain = (np.asarray(v) for v in _cost(u, *args))
    rings = rings * weight.sum()
    return Work(float(rings.sum()), rings, length, strain)
