"""Tool contact on free-surface edges: normal barrier and slip dissipation."""
import jax
import jax.numpy as jnp
import numpy as np

from .. import tools as tl
from . import quadrature as Q

# Contact is sampled more densely than the other edge terms, so little can slip between points.
_G, _W = np.polynomial.legendre.leggauss(8)
_N = np.stack([_G * (_G - 1) / 2, _G * (_G + 1) / 2, 1 - _G**2], 1)
_DN = np.stack([_G - 0.5, _G + 0.5, -2 * _G], 1)
_S = np.linspace(-1, 1, 13)
_DENSE = np.stack([_S * (_S - 1) / 2, _S * (_S + 1) / 2, 1 - _S**2], 1)


def _gaps(points, row, center):
    return jax.vmap(lambda p: tl.signed_distance(row, center, p))(points)


def _surface(X):
    t = _DN @ X
    J = jnp.sqrt((t**2).sum(1))
    return 2 * jnp.pi * _W * (_N @ X[:, 0]) * J, t / J[:, None]


def _energy(x, X, rows, c0, c1, dt):
    """Area and contact weight are lagged to the start of the step, so friction is quadratic."""
    area, tangent = _surface(X)

    def one(row, a, b):
        g = lambda name: tl.get(row, name)
        press = tl.barrier(_gaps(_N @ x, row, b), g("reach"), g("stiffness"))
        w = tl.contact_weight(_gaps(_N @ X, row, a), g("reach"), g("stiffness"))
        slip = jnp.sum((_N @ (x - X) - (b - a)) * tangent, axis=1) / dt
        return area @ (press + 0.5 * dt * g("fraction") * g("slip") * w * slip**2)

    return jnp.sum(jax.vmap(one)(rows, c0, c1))


def _derivatives(x, X, rows, c0, c1, dt):
    f = lambda q: _energy(q.reshape(3, 2), X, rows, c0, c1, dt)
    q = x.reshape(-1)
    return jax.grad(f)(q), jax.hessian(f)(q)


def _report(x, rows, c):
    """Per tool: smallest gap at quadrature points, smallest on a dense sample, normal load."""
    area, _ = _surface(x)

    def one(row, a):
        gaps = _gaps(_N @ x, row, a)
        push = tl.pressure(gaps, tl.get(row, "reach"), tl.get(row, "stiffness"))
        return gaps.min(), _gaps(_DENSE @ x, row, a).min(), area @ push

    return jax.vmap(one)(rows, c)


def _exchange(x, rows, c):
    """At quadrature points: covered fraction, conductance and conductance times tool T."""
    def one(row, a):
        w = tl.get(row, "fraction") * tl.contact_weight(
            _gaps(Q.NE @ x, row, a), tl.get(row, "reach"), tl.get(row, "stiffness"))
        h = w * tl.get(row, "conductance")
        return jnp.stack([w, h, h * tl.get(row, "T")])
    s = jnp.sum(jax.vmap(one)(rows, c), axis=0)
    return s.at[0].set(jnp.minimum(s[0], 1.0))


def _drag(x, rows, c, dt):
    """Azimuthal friction: nodal matrix on the twist increment, and vector per unit dt * omega."""
    area, _ = _surface(x)

    def one(row, a):
        w = tl.contact_weight(_gaps(_N @ x, row, a), tl.get(row, "reach"),
                              tl.get(row, "stiffness"))
        k = area * (_N @ x[:, 0]) ** 2 * w * tl.get(row, "fraction") * tl.get(row, "slip") / dt
        k = k * (1 - tl.get(row, "roll"))
        return jnp.einsum("q,qa,qb->ab", k, _N, _N), k @ _N

    K, f = jax.vmap(one)(rows, c)
    return K.sum(0), f.sum(0)


energy = jax.jit(jax.vmap(_energy, (0, 0, None, None, None, None)))
derivatives = jax.jit(jax.vmap(_derivatives, (0, 0, None, None, None, None)))
report = jax.jit(jax.vmap(_report, (0, None, None)))
exchange = jax.jit(jax.vmap(_exchange, (0, None, None)))
drag = jax.jit(jax.vmap(_drag, (0, None, None, None)))
point_gaps = jax.jit(jax.vmap(jax.vmap(tl.signed_distance, (None, None, 0)), (0, 0, None)))
