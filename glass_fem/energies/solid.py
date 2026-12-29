"""Solid r-z element: viscous dissipation, body forces and the end-of-step volume constraint."""
import jax
import jax.numpy as jnp

from . import quadrature as Q

TWO_PI = 2.0 * jnp.pi


def _geometry(X):
    J = jnp.einsum("ai,qaj->qij", X, Q.DN)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    return J, det, Q.N @ X[:, 0]


def _strain(x, X):
    """Strain increment (rr, zz, theta-theta, rz), linear in the displacement."""
    J, det, R = _geometry(X)
    inv = jnp.stack([jnp.stack([J[:, 1, 1], -J[:, 0, 1]], -1),
                     jnp.stack([-J[:, 1, 0], J[:, 0, 0]], -1)], 1) / det[:, None, None]
    u = x - X
    G = jnp.einsum("ai,qaj,qjk->qik", u, Q.DN, inv)
    return jnp.stack([G[:, 0, 0], G[:, 1, 1], Q.N @ u[:, 0] / R, 0.5 * (G[:, 0, 1] + G[:, 1, 0])], 1)


def energy(x, X, eta, rho, dt, g, omega):
    """dt * Psi(u / dt) + gravity + centrifugal potential, for one element."""
    _, det, R = _geometry(X)
    D = _strain(x, X)
    DD = D[:, 0] ** 2 + D[:, 1] ** 2 + D[:, 2] ** 2 + 2.0 * D[:, 3] ** 2
    r, z = Q.N @ x[:, 0], Q.N @ x[:, 1]
    w = TWO_PI * Q.W * R * det
    return jnp.sum(w * (eta * DD / dt - rho * (g * z + 0.5 * omega**2 * r**2)))


def constraint(x, X):
    """Volume change weighted by each pressure shape. Exact by quadrature degree."""
    _, d1, r1 = _geometry(x)
    _, d0, r0 = _geometry(X)
    return TWO_PI * (Q.W * (r1 * d1 - r0 * d0)) @ Q.L


def _derivatives(x, X, p, eta, rho, dt, g, omega):
    def E(q):
        return energy(q.reshape(6, 2), X, eta, rho, dt, g, omega)

    def C(q):
        return constraint(q.reshape(6, 2), X)

    q = x.reshape(-1)
    return jax.grad(E)(q), C(q), jax.jacfwd(C)(q), jax.hessian(lambda y: E(y) - p @ C(y))(q)


def _values(x, X, eta, rho, dt, g, omega):
    det = _geometry(x)[1] / _geometry(X)[1]
    return energy(x, X, eta, rho, dt, g, omega), constraint(x, X), det.min()


def _swirl(x, eta, dt):
    """Stiffness of the twist increment: the dissipation is eta r^2 |grad Omega|^2 / 2."""
    J, det, r = _geometry(x)
    inv = jnp.linalg.inv(J)
    G = jnp.einsum("qaj,qjk->qak", Q.DN, inv)
    return jnp.einsum("q,qak,qbk->ab", TWO_PI * Q.W * det * r**3 * eta / dt, G, G)


derivatives = jax.jit(jax.vmap(_derivatives, (0, 0, 0, 0, 0, None, None, None)))
values = jax.jit(jax.vmap(_values, (0, 0, 0, 0, None, None, None)))
swirl = jax.jit(jax.vmap(_swirl, (0, 0, None)))
strain = jax.jit(jax.vmap(_strain))
volume = jax.jit(jax.vmap(lambda x: jnp.sum(TWO_PI * Q.W * _geometry(x)[1] * _geometry(x)[2])))
