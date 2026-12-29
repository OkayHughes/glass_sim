"""Backward-Euler heat step on the solid r-z mesh: conduction and two-band radiation.

Long wavelengths are exchanged at the surface. In the short, semi-transparent band the incident
radiation G follows the P1 approximation with a black exterior (Marshak condition):

    -div(grad G / (3 kappa)) + kappa (G - 4 E_short(T)) = 0,

which is volumetric emission in thin walls and Rosseland diffusion in thick glass. Refraction
and internal reflection are ignored.

Walls of a cavity see each other through its area-mean radiosity, so they exchange no net
radiation with the gas. The means and the gas temperature are extra unknowns of the solve.
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from .. import linalg
from ..energies import contact
from ..energies import quadrature as Q
from ..state import BONDED, CAVITY, MAX_CAVITIES, bucket, pad
from .environment import sample
from .radiation import ZERO_C, emission

CP_GAS = 29.1       # J/mol/K, air at constant pressure
TOL = 1e-7          # Newton increment, K
TWO_PI = 2 * jnp.pi


def _element(y, X, Told, prop, dt):
    T, G = y[:6], y[6:]
    rho_cp, k, kappa, edge = prop
    J = jnp.einsum("ai,qaj->qij", X, Q.DN)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    inv = jnp.stack([jnp.stack([J[:, 1, 1], -J[:, 0, 1]], -1),
                     jnp.stack([-J[:, 1, 0], J[:, 0, 0]], -1)], 1) / det[:, None, None]
    B = jnp.einsum("qaj,qjk->qak", Q.DN, inv)
    w = TWO_PI * Q.W * det * (Q.N @ X[:, 0])
    net = kappa * (4 * emission(Q.N @ T, edge)[0] - Q.N @ G)
    rT = (w * (rho_cp * (Q.N @ (T - Told)) / dt + net)) @ Q.N
    rT = rT + k * jnp.einsum("q,qak,qbk,b->a", w, B, B, T)
    rG = -(w * net) @ Q.N + jnp.einsum("q,qak,qbk,b->a", w, B, B, G) / (3 * kappa)
    return jnp.concatenate([rT, rG])


def _edge(y, X, prop, is_cavity, touch, env):
    """Rows: T (3), G (3), cavity mean short radiosity, mean long radiosity, gas heat."""
    T, G, short, long, Tgas = y[:3], y[3:6], y[6], y[7], y[8]
    emissivity, edge = prop
    t = Q.DNE @ X
    w = TWO_PI * Q.WS * (Q.NE @ X[:, 0]) * jnp.sqrt((t**2).sum(1))
    Tq, Gq = Q.NE @ T, Q.NE @ G
    out = sample(env, Q.NE @ X[:, 1], edge)
    inside = jnp.stack([short, long, env.cavity_h, env.cavity_h * Tgas])
    s, l, h, hT = jnp.where(is_cavity, inside, out).T
    E_long = emission(Tq, edge)[1]
    covered, h_tool, hT_tool = touch      # a tool shades the surface it covers
    open_ = 1 - covered
    conv = open_ * (h * Tq - hT) + h_tool * Tq - hT_tool
    rT = (w * (open_ * emissivity * (E_long - l) + conv)) @ Q.NE
    rG = (w * open_ * 0.5 * (Gq - 4 * s)) @ Q.NE
    means = jnp.stack([w @ (Gq / 4 - short), w @ (E_long - long), -w @ conv])
    return jnp.concatenate([rT, rG, jnp.where(is_cavity, means, 0.0)])


def _with_jacobian(f, axes):
    return jax.jit(jax.vmap(lambda *a: (f(*a), jax.jacfwd(f)(*a)), axes))


_elements = _with_jacobian(_element, (0, 0, 0, 0, None))
_edges = _with_jacobian(_edge, (0, 0, 0, 0, 0, None))
_heat = jax.jit(jax.vmap(lambda X, T, c: c * jnp.sum(
    TWO_PI * Q.W * (Q.N @ X[:, 0]) * jnp.linalg.det(jnp.einsum("ai,qaj->qij", X, Q.DN)) * (Q.N @ T))))


def heat_content(state, params):
    """Integral of rho c_p T, relative to 0 C."""
    g = params.glasses
    c = (g.rho * g.cp)[state.glass]
    return float(np.sum(_heat(state.x[state.tri], state.T[state.tri], c)))


def heat_step(state, env, params, dt, added_gas, tools=None):
    """New (T, gas_T in K, converged) on the current geometry. added_gas: mol of breath.

    tools: (parameter rows, positions) of tools that may touch the free surface.
    """
    g, n, K = params.glasses, len(state.x), MAX_CAVITIES
    gid = state.glass
    prop = np.column_stack([(g.rho * g.cp)[gid], g.k[gid], g.kappa[gid], g.band_edge[gid]])
    owner = np.zeros(n, np.int64)
    owner[state.tri[:, 3:]] = np.arange(len(gid))[:, None]
    on = state.edge_tag != BONDED
    edges, cav = state.edges[on], state.edge_tag[on] - CAVITY
    eg = gid[owner[edges[:, 2]]]
    eprop = np.column_stack([g.emissivity[eg], g.band_edge[eg]])
    # Unknowns: T (n), G (n), then short mean, long mean and gas temperature per cavity, then one
    # dummy that absorbs the unused cavity columns of outer edges.
    base = 2 * n
    slot = np.where(cav[:, None] >= 0, base + 3 * cav[:, None] + np.arange(3), base + 3 * K)
    edof = np.column_stack([edges, n + edges, slot])
    tdof = np.column_stack([state.tri, n + state.tri])
    size = base + 3 * K + 1
    used = np.isin(np.arange(K), cav)

    n_gas = np.asarray(state.gas_n)
    before = n_gas - added_gas
    mixed = (before * (state.gas_T - ZERO_C) + added_gas * float(env.breath_T)) \
        / np.where(n_gas > 0, n_gas, 1.0)
    Tgas0 = np.where(n_gas > 0, mixed, state.gas_T - ZERO_C)
    C = n_gas * CP_GAS / dt
    y = np.zeros(size)
    y[:n] = state.T
    edge_of = np.zeros(n)
    edge_of[state.tri] = g.band_edge[gid][:, None]
    s, l = (np.asarray(a) for a in emission(state.T, edge_of))
    y[n:base] = 4 * s
    gas = base + 3 * np.arange(K) + 2
    for k in np.flatnonzero(used):
        nodes = edges[cav == k]
        y[base + 3 * k:gas[k]] = s[nodes].mean(), l[nodes].mean()
    y[gas] = Tgas0
    idle = np.append((base + 3 * np.arange(K)[:, None] + np.arange(3))[~used].ravel(), size - 1)

    me, mb = bucket(len(tdof)), bucket(max(len(edof), 1))
    Xe, Te, Xb = state.x[state.tri], state.T[state.tri], state.x[edges]
    touch = np.zeros((len(edges), 3, len(Q.WS)))
    outer = cav < 0
    if tools is not None and outer.any():
        near = contact.exchange(pad(Xb[outer], bucket(outer.sum())), *tools)
        touch[outer] = np.asarray(near)[:outer.sum()]
    done = False
    for _ in range(25):
        r1, J1 = _elements(pad(y[tdof], me), pad(Xe, me), pad(Te, me), pad(prop, me), dt)
        parts = [(tdof, np.asarray(r1)[:len(tdof)], np.asarray(J1)[:len(tdof)])]
        if len(edof):
            r2, J2 = _edges(pad(y[edof], mb), pad(Xb, mb), pad(eprop, mb), pad(cav >= 0, mb),
                            pad(touch, mb), env)
            parts.append((edof, np.asarray(r2)[:len(edof)], np.asarray(J2)[:len(edof)]))
        r = sum(np.bincount(d.ravel(), q.ravel(), size) for d, q, _ in parts)
        rows = np.concatenate([np.repeat(d, d.shape[1], axis=1).ravel() for d, _, _ in parts])
        cols = np.concatenate([np.tile(d, (1, d.shape[1])).ravel() for d, _, _ in parts])
        vals = np.concatenate([q.ravel() for _, _, q in parts])
        diag = np.zeros(size)
        live = gas[used]
        r[live] += C[used] * (y[live] - Tgas0[used])
        diag[live] = C[used]
        r[idle], diag[idle] = 0.0, 1.0
        A = sp.csr_matrix((vals, (rows, cols)), shape=(size, size)) + sp.diags(diag)
        scale = 1 / np.sqrt(np.maximum(np.abs(A.diagonal()), 1e-300))
        S = sp.diags(scale)
        dy = -scale * linalg.solve(S @ A @ S, scale * r)
        if not np.all(np.isfinite(dy)):
            break
        # Limit temperature changes per iteration; the T^4 terms are convex, so this is enough.
        temps = np.concatenate([dy[:n], dy[live]])
        y += dy * min(1.0, 200.0 / max(np.abs(temps).max(), 1e-300))
        if np.abs(temps).max() < TOL:
            done = True
            break
    gas_T = np.where(used, y[gas], state.gas_T - ZERO_C) + ZERO_C
    return y[:n], gas_T, done
