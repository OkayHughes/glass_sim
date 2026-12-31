"""Tier B monitor: thermoelastic stress in cold glass, and a Weibull risk of cracking.

Stress is accumulated step by step on the solid mesh and never feeds back on the flow:

    s_k,new = f_k (s_k,old + w_k C : (de - alpha dT)),      f_k = 1 / (1 + dt / tau_k(T)),

summed over relaxation modes k, with static equilibrium against gravity, cavity pressure and tool
pressure. f_k is the fraction of a mode's stress that survives viscous relaxation over the step.
It is 1 in cold glass; in hot glass the update turns into viscous flow, so stress vanishes on
reheating without any threshold. Strain is measured from when the glass froze, so cooling through
the band leaves permanent stress, which a record of freeze-in temperature alone cannot do.

Glass relaxes over a spread of times, and that spread sets how long an annealer must hold a piece.
The modes share the stiffness by the weights w_k and have times tau_k = rho_k eta(T) / G. The
weights and the ratios rho_k are those of soda-lime glass (SPECTRUM); their mean is 1, so the
viscosity they imply is the flow model's own at every temperature. With one mode of weight 1 this
is a single Maxwell element.

Simplifications: the whole stress relaxes with the shear spectrum (the bulk response has its own
and never relaxes fully), no structural relaxation (the glass's volume follows temperature at
once, so this is not a model of temper stress), one expansion coefficient per glass (the liquid's
is larger), no shear from twisting, and no force from the pipe other than holding the piece
axially.
"""
from typing import NamedTuple

import numpy as np

from .. import linalg
from .. import tools as tl
from ..energies import boundary, contact
from ..energies import quadrature as Q
from ..materials import SHEAR_MODULUS, log10_viscosity
from ..state import BONDED, FREE, GRIP_A, GRIP_B, PIPE, STRESS_MODES, SYMMETRY, bucket, pad

RELAXED = 1e-2      # s; with every relaxation time below this, there is no stress to follow
# Shear relaxation of soda-lime-silica glass as six Maxwell modes: (stiffness in GPa, time in s at 869 K), fastest
# first. PROVISIONAL AND UNCHECKED: the tempering-model values of Carre and Daudeville (1999), which Nielsen et al.
# (2010) also use, written down from memory because the papers could not be fetched. Check them against the paper
# before relying on a kiln schedule. As written they sum to 28.7 GPa, give 2.9e10 Pa.s at 869 K, and are close to a
# stretched exponential of exponent 0.39 (within 0.03). Only the shares and the ratios of the times are used.
_SODA_LIME = np.array([[1.5845, 6.658e-5], [2.3539, 1.197e-3], [3.4857, 1.514e-2], [6.5582, 1.672e-1],
                       [8.2049, 7.497e-1], [6.4980, 3.292]])


def spectrum(stiffness, times):
    """(weights, time ratios) of relaxation modes, scaled so that the weights sum to 1 and the mean ratio is 1."""
    w = np.asarray(stiffness, float) / np.sum(stiffness)
    return w, np.asarray(times, float) / np.sum(w * times)


SPECTRUM = spectrum(*_SODA_LIME.T)
SINGLE = spectrum([1.0], [1.0])
MODES = len(SPECTRUM[0])
assert MODES == STRESS_MODES


def relaxation(t, spec=SPECTRUM):
    """Share of a stress that is left after time t, in units of the mean relaxation time eta / G."""
    w, rho = spec
    return np.sum(w * np.exp(-np.multiply.outer(t, 1 / rho)), axis=-1)
SOFTEST = 1e-9      # floor on f, for conditioning
_W = np.diag(Q.W)
FIT = np.linalg.solve(Q.L.T @ _W @ Q.L, Q.L.T @ _W)     # (3, 7) point values to corner values
SMOOTH = Q.L @ FIT                                      # (7, 7) projection on linear fields


class Strength(NamedTuple):
    """Weibull surface strength. All PROVISIONAL: handled glass, not calibrated."""
    sigma0: float = 50e6     # Pa, scale stress for an area A0
    m: float = 7.0
    A0: float = 1e-3         # m^2


class TierB(NamedTuple):
    risk: float              # probability of a crack, 0 to 1
    margin: float            # smooth: 1 - equivalent stress / strength; negative past 63% risk
    peak: float              # Pa, largest tensile principal stress on the surface of cold glass
    where: np.ndarray        # (r, z) of the largest contribution to the risk
    points: np.ndarray       # (k, 2) surface samples
    tension: np.ndarray      # (k,) Pa, tensile principal stress there, weighted by coldness


def relaxation_time(params, gid, T):
    """eta / G in seconds, from the uncapped viscosity."""
    return 10.0 ** (np.asarray(log10_viscosity(params.glasses, gid, T)) - np.log10(SHEAR_MODULUS))


def _elastic(params, gid):
    """(m, 4, 4) stiffness for strains (rr, zz, theta theta, 2 rz)."""
    E, nu = params.glasses.E[gid], params.glasses.nu[gid]
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.zeros((len(gid), 4, 4))
    C[:, :3, :3] = lam[:, None, None]
    C[:, range(3), range(3)] += 2 * mu[:, None]
    C[:, 3, 3] = mu
    return C


def _strain_operator(X):
    """(B (m, 7, 4, 12), weights (m, 7)) of P2 elements."""
    J = np.einsum("eai,qaj->eqij", X, Q.DN)
    G = np.einsum("qaj,eqjk->eqak", Q.DN, np.linalg.inv(J))
    r = np.einsum("qa,ea->eq", Q.N, X[:, :, 0])
    B = np.zeros(J.shape[:2] + (4, 12))
    B[..., 0, 0::2] = G[..., 0]
    B[..., 1, 1::2] = G[..., 1]
    B[..., 2, 0::2] = Q.N / r[..., None]
    B[..., 3, 0::2] = G[..., 1]
    B[..., 3, 1::2] = G[..., 0]
    return B, 2 * np.pi * Q.W * r * np.linalg.det(J)


def _surface_load(state, controls):
    """Nodal forces (n, 2) of cavity gauge pressure and of tool pressure."""
    F = np.zeros_like(state.x)
    on = state.edge_tag >= 10
    if on.any():
        e = state.edges[on]
        gV = np.asarray(boundary.derivatives(pad(state.x[e], bucket(len(e))))[2])[:len(e)]
        p = np.asarray(state.diag.cavity_gauge)[state.edge_tag[on] - 10]
        np.add.at(F, e, p[:, None, None] * gV.reshape(-1, 3, 2))
    rows = np.asarray(controls.tools)
    e = state.edges[state.edge_tag == FREE]
    if len(e) and np.any(tl.get(rows, "kind")):
        c, x = tl.pose(rows, float(state.t)), pad(state.x[e], bucket(len(e)))
        g = np.asarray(contact.derivatives(x, x, rows, c, c, 1.0)[0])[:len(e)]
        np.add.at(F, e, -g.reshape(-1, 3, 2))
    return F


def parts(state, spec=SPECTRUM):
    """(m, 7, 4, k) stress carried by each mode, fastest first. The slowest carries what the others do not."""
    k = len(spec[0])
    fast = state.stress_fast[..., :k - 1] if k <= MODES else np.zeros(state.stress.shape + (k - 1,))
    return np.concatenate([fast, (state.stress - fast.sum(-1))[..., None]], axis=-1)


def update_stress(state, T_old, controls, params, dt, spec=SPECTRUM):
    """(stress (m, 7, 4), its faster parts (m, 7, 4, MODES - 1)) at the quadrature points after a step.

    state has the new x and T.
    """
    from ..step import _assemble
    tri, gid = state.tri, state.glass
    tau = relaxation_time(params, gid[:, None], state.T[tri] @ Q.N.T)
    if tau.max() < RELAXED:
        return np.zeros_like(state.stress), np.zeros_like(state.stress_fast)
    weight, ratio = spec
    fk = weight / (1 + dt / (tau[..., None] * ratio))                # (m, 7, k): share times survival
    f = np.maximum(fk.sum(-1), SOFTEST)
    keep = fk / weight                                                 # survival of each mode's old stress
    C = _elastic(params, gid)
    B, w = _strain_operator(state.x[tri])
    # Strains of P2 displacements are linear, so the thermal strain is made linear to match.
    dT = (state.T - T_old)[tri] @ (SMOOTH @ Q.N).T
    thermal = (params.glasses.alpha[gid][:, None] * dT)[..., None] * np.array([1.0, 1, 1, 0])
    old = parts(state, spec)
    drive = np.einsum("eij,eqj->eqi", C, thermal)
    held_k = keep[:, :, None, :] * old - fk[:, :, None, :] * drive[..., None]
    held = held_k.sum(-1)
    CB = np.einsum("eij,eqjb->eqib", C, B)
    K = np.einsum("eq,eqia,eqib->eab", w * f, B, CB, optimize=True)
    dof = (2 * tri[:, :, None] + np.arange(2)).reshape(-1, 12)
    nd = 2 * len(state.x)
    F = _surface_load(state, controls)
    rho = params.glasses.rho[gid][:, None]
    r = np.einsum("qa,ea->eq", Q.N, state.x[tri][:, :, 0])
    np.add.at(F[:, 0], tri, np.einsum("eq,qa->ea", w * rho * float(controls.omega) ** 2 * r, Q.N))
    np.add.at(F[:, 1], tri, np.einsum("eq,qa->ea", w * rho * float(controls.g_axial), Q.N))
    rhs = F.ravel() - np.bincount(dof.ravel(), np.einsum("eq,eqia,eqi->ea", w, B, held).ravel(), nd)

    fixed = np.zeros((len(state.x), 2), bool)
    fixed[state.x[:, 0] == 0, 0] = True
    # The ends are held axially but may shrink radially: the pipe's own contraction is unknown.
    fixed[(state.node_tag & (SYMMETRY | PIPE)) > 0, 1] = True
    if not fixed[:, 1].any():       # a piece that stands free is held where its base meets the axis
        grip = np.flatnonzero(state.node_tag & (GRIP_A | GRIP_B))
        fixed[grip[0] if len(grip) else np.lexsort((state.x[:, 1], state.x[:, 0] != 0))[0], 1] = True
    free = np.flatnonzero(~fixed.ravel())
    A = _assemble([(dof, K)], nd)[free][:, free]
    s = 1 / np.sqrt(A.diagonal())
    du = np.zeros(nd)
    S = A.multiply(s[:, None]).multiply(s[None, :]).tocsc()
    du[free] = s * linalg.solve(S, s * rhs[free])
    grown = np.einsum("eqib,eb->eqi", CB, du[dof])
    new = held_k + fk[:, :, None, :] * grown[..., None]
    fast = np.zeros_like(state.stress_fast)
    fast[..., :len(weight) - 1] = new[..., :-1]
    return held + f[..., None] * grown, fast


def corner_stress(state):
    """(m, 3, 4) stress at element corners."""
    return np.einsum("cq,eqi->eci", FIT, state.stress)


def principal(s):
    """In-plane principal stresses and the hoop stress, (..., 3)."""
    mean, half = 0.5 * (s[..., 0] + s[..., 1]), 0.5 * (s[..., 0] - s[..., 1])
    rad = np.sqrt(half**2 + s[..., 3] ** 2)
    return np.stack([mean + rad, mean - rad, s[..., 2]], -1)


def evaluate(state, params, strength=Strength()):
    """Crack risk of the glass surface. Glass that relaxes within about a second does not count."""
    on = np.flatnonzero(state.edge_tag != BONDED)
    e = state.edges[on]
    owner = np.zeros(len(state.x), np.int64)
    owner[state.tri[:, 3:]] = np.arange(len(state.tri))[:, None]
    el = owner[e[:, 2]]
    corners = corner_stress(state)[el]
    ends = np.stack([corners[state.tri[el, :3] == e[:, [k]]] for k in (0, 1)], 1)
    lin = np.stack([0.5 * (1 - Q.S), 0.5 * (1 + Q.S)], 1)
    s = np.einsum("qa,eai->eqi", lin, ends)
    x = np.einsum("qa,eai->eqi", Q.NE, state.x[e])
    t = np.einsum("qa,eai->eqi", Q.DNE, state.x[e])
    area = 2 * np.pi * Q.WS * x[..., 0] * np.hypot(t[..., 0], t[..., 1])
    tau = relaxation_time(params, state.glass[el][:, None], state.T[e] @ Q.NE.T)
    pull = np.maximum(principal(s), 0) * (tau / (1 + tau))[..., None]
    share = ((pull / strength.sigma0) ** strength.m).sum(-1) * area / strength.A0
    H = float(share.sum())
    i = np.unravel_index(share.argmax(), share.shape)
    top = pull.max(-1)
    return TierB(-np.expm1(-H), 1 - H ** (1 / strength.m), float(top.max()), x[i],
                 x.reshape(-1, 2), top.ravel())


def transfer(old, elem, tri_bary):
    """(stress (n, 4), its faster parts (n, 4, MODES - 1)) of an old state at points given by element and
    barycentric coordinates."""
    fast = np.einsum("cq,eqik->ecik", FIT, old.stress_fast)
    return (np.einsum("nc,nci->ni", tri_bary, corner_stress(old)[elem]),
            np.einsum("nc,ncik->nik", tri_bary, fast[elem]))
