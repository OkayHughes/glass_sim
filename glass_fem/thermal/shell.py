"""Backward-Euler heat step on shell columns.

Each meridian node carries a column of NL temperatures at fixed material depths. Conduction runs
through the wall and along each level. Radiation uses the solid model's two bands and P1 field
(see thermal/solid.py), so differences between the models come from the geometry alone.
Everything is solved together, with volumes lumped at the levels.
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from .. import linalg
from ..energies import shell as K
from ..tools import FIELDS
from .environment import sample
from .radiation import ZERO_C, emission
from .solid import CP_GAS, TOL


@jax.jit
def _emit(T, edge):
    f = lambda t: jnp.stack(emission(t, edge))
    return jax.jvp(f, (T,), (jnp.ones_like(T),))


def heat_content(state, params):
    """Integral of rho c_p T, relative to 0 C."""
    from ..step import _batched
    g = params.glasses
    vol = _batched(K.columns, state.elements, np.zeros((1, len(FIELDS))), np.zeros((1, 2)))[0]
    c = (g.rho * g.cp)[state.glass][:, None, None]
    return float(np.sum(c * vol * np.stack([state.T[:-1], state.T[1:]], 1)))


def heat_step(state, env, params, dt, added_gas, rows, pose):
    """New (T, gas_T in K, converged) on the current geometry."""
    from ..step import _batched
    g, n, NL = params.glasses, len(state.x), K.NL
    gid = state.glass
    if len(np.unique(gid)) > 1:
        raise NotImplementedError("one glass per shell")
    pick = lambda f: float(f[gid[0]])
    rho_cp, cond, kappa, edge, emissivity = (pick(f) for f in (
        g.rho * g.cp, g.k, g.kappa, g.band_edge, g.emissivity))
    vol, through, lateral, area, weight, height, touch = _batched(
        K.columns, state.elements, rows, pose)
    ends = np.stack([np.arange(n - 1), np.arange(1, n)], 1)

    def gather(a):
        out = np.zeros((n,) + a.shape[2:])
        np.add.at(out, ends, a)
        return out

    vol, through, area = gather(vol), gather(through), gather(area)
    s, l, h, hT = np.moveaxis(np.asarray(sample(env, height, edge)), -1, 0)
    covered, h_tool, hT_tool = np.moveaxis(touch, 1, 0)
    face = lambda f: gather(np.einsum("eq,eqa->ea", f, weight))
    open_ = 1 - covered
    Ao, S_o, L_o = face(open_), face(open_ * s), face(open_ * l)
    H_o, HT_o = face(open_ * h + h_tool), face(open_ * hT + hT_tool)
    Ai, At = area[:, 0], area[:, 0].sum()

    # Unknowns: T (n NL), G (n NL), then mean short and long radiosity and gas temperature.
    N = n * NL
    idx = np.arange(N).reshape(n, NL)
    i = np.concatenate([idx[:, :-1].ravel(), idx[:-1].ravel()])
    j = np.concatenate([idx[:, 1:].ravel(), idx[1:].ravel()])
    c = np.concatenate([through.ravel(), lateral.ravel()])
    L = sp.csr_matrix((np.concatenate([c, c, -c, -c]), (np.concatenate([i, j, i, j]),
                       np.concatenate([i, j, j, i]))), shape=(N, N))
    v = vol.ravel()
    inner, outer = idx[:, 0], idx[:, -1]
    size = 2 * N + 3
    ms, ml, mg = 2 * N, 2 * N + 1, 2 * N + 2
    hc = float(env.cavity_h)
    n_gas = float(state.gas_n[0])
    Tgas0 = float(state.gas_T[0]) - ZERO_C
    if n_gas > 0:
        Tgas0 = ((n_gas - added_gas) * Tgas0 + added_gas * float(env.breath_T)) / n_gas
    Cg = n_gas * CP_GAS / dt

    r_, c_, d_ = [], [], []

    def put(a, b, val):
        a, b, val = np.broadcast_arrays(a, b, val)
        r_.append(a.ravel()), c_.append(b.ravel()), d_.append(val.ravel())

    allT, allG = np.arange(N), N + np.arange(N)
    put(allT, allT, rho_cp * v / dt)
    put(allT, allG, -kappa * v)
    put(allG, allG, kappa * v)
    put(outer, outer, H_o)
    put(N + outer, N + outer, 0.5 * Ao)
    put(inner, inner, hc * Ai)
    put(inner, mg, -hc * Ai)
    put(inner, ml, -emissivity * Ai)
    put(N + inner, N + inner, 0.5 * Ai)
    put(N + inner, ms, -2 * Ai)
    put(ms, N + inner, Ai / 4)
    put(ms, ms, -At)
    put(ml, ml, -At)
    put(mg, mg, Cg + hc * At)
    put(mg, inner, -hc * Ai)
    fixed = sp.csr_matrix((np.concatenate(d_), (np.concatenate(r_), np.concatenate(c_))),
                          shape=(size, size)) + sp.block_diag(
        [cond * L, L / (3 * kappa), sp.csr_matrix((3, 3))], format="csr")
    load = np.zeros(size)
    load[:N] = rho_cp * v / dt * state.T.ravel()
    load[outer] += HT_o + emissivity * L_o
    load[N + outer] += 2 * S_o
    load[mg] = Cg * Tgas0

    T0 = state.T.ravel()
    es, el = np.asarray(_emit(T0, edge)[0])
    y = np.concatenate([T0, 4 * es, [Ai @ es[inner] / At, Ai @ el[inner] / At, Tgas0]])
    for _ in range(25):
        (es, el), (ds, dl) = (np.asarray(a) for a in _emit(y[:N], edge))
        r = fixed @ y - load
        r[:N] += 4 * kappa * v * es
        r[N:2 * N] -= 4 * kappa * v * es
        r[outer] += emissivity * Ao * el[outer]
        r[inner] += emissivity * Ai * el[inner]
        r[ml] += Ai @ el[inner]
        rad = 4 * kappa * v * ds
        surf = np.zeros(N)
        surf[outer] += emissivity * Ao * dl[outer]
        surf[inner] += emissivity * Ai * dl[inner]
        J = fixed + sp.csr_matrix(
            (np.concatenate([rad + surf, -rad, Ai * dl[inner]]),
             (np.concatenate([allT, allG, np.full(n, ml)]), np.concatenate([allT, allT, inner]))),
            shape=(size, size))
        scale = 1 / np.sqrt(np.maximum(np.abs(J.diagonal()), 1e-300))
        S = sp.diags(scale)
        dy = -scale * linalg.solve(S @ J @ S, scale * r)
        if not np.all(np.isfinite(dy)):
            break
        big = max(np.abs(dy[:N]).max(), abs(dy[mg]))
        y += dy * min(1.0, 200.0 / max(big, 1e-300))
        if big < TOL:
            gas_T = np.array(state.gas_T, float)
            gas_T[0] = y[mg] + ZERO_C
            return y[:N].reshape(n, NL), gas_T, True
    return state.T, state.gas_T, False
