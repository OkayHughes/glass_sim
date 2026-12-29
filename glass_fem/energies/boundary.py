"""Boundary edge terms: free-surface area and the volume enclosed by cavity edges."""
import jax
import jax.numpy as jnp

from . import quadrature as Q


def area(x):
    t = Q.DNE @ x
    return 2.0 * jnp.pi * jnp.sum(Q.WS * (Q.NE @ x[:, 0]) * jnp.sqrt(jnp.sum(t**2, axis=1)))


def cavity_volume(x):
    """Contribution to the volume on the right of the edge.

    Closures at constant z, and along the axis, contribute zero, so they need no edges.
    """
    return -jnp.pi * jnp.sum(Q.WS * (Q.NE @ x[:, 0]) ** 2 * (Q.DNE @ x[:, 1]))


def _derivatives(x):
    q = x.reshape(-1)
    A = lambda y: area(y.reshape(3, 2))
    V = lambda y: cavity_volume(y.reshape(3, 2))
    return jax.grad(A)(q), jax.hessian(A)(q), jax.grad(V)(q), jax.hessian(V)(q)


derivatives = jax.jit(jax.vmap(_derivatives))
values = jax.jit(jax.vmap(lambda x: (area(x), cavity_volume(x))))
