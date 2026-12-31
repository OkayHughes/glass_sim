"""Shell-of-revolution model: state, construction and the incremental-potential step.

It shares Controls, Params, tools and the `advance` driver with the solid model. The inner face
always bounds cavity 0. Boundary rows work as in the solid model, but only at the two ends of the
meridian, where any prescribed component also clamps the rotation.
"""
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline

from . import linalg
from . import tools as tl
from .energies import shell as K
from .failure import tier_a
from .materials import viscosity
from .state import (AXIS, MAX_CAVITIES, R_GAS, Diagnostics, _pytree, replace)

LAYERED, BASIC = 1.0, 0.0


@_pytree
class ShellState:
    t: np.ndarray
    x: np.ndarray          # (n, 4) meridian nodes: r, z and their derivatives by s
    s: np.ndarray          # (n,) fixed material parameter (initial arc length)
    W: np.ndarray          # (n-1, NQ, 2) constant glass volume inside and outside, per dxi, 2 pi
    layered: np.ndarray    # (n-1,) 1 for layer-by-layer dissipation, 0 for the basic moments
    node_tag: np.ndarray   # (n,) bitmask
    glass: np.ndarray      # (n-1,) glass ID per element
    T: np.ndarray          # (n, NL) temperature, inner face first
    twist: np.ndarray      # (n,)
    T_freeze: np.ndarray   # (n, NL)
    gas_n: np.ndarray
    gas_T: np.ndarray
    reservoir: np.ndarray
    diag: Diagnostics

    @property
    def elements(self):
        return np.stack([self.x[:-1], self.x[1:]], 1), np.diff(self.s), self.W

    def faces(self, xi=K.SAMPLE):
        """(inner, outer, meridian, normal), each (elements, len(xi), 2)."""
        return K.faces(*self.elements, xi)

    def thickness(self, xi=K.SAMPLE):
        a, b, _, _ = self.faces(xi)
        return np.linalg.norm(b - a, axis=-1)


def make_shell(curve, thickness, n, tags=(AXIS, 0), T=960.0, glass=0, gas_T=293.15, reservoir=0.0,
               dissipation=LAYERED):
    """Shell around a mid-surface curve(u), u in [0, 1], running from the bottom to the pipe.

    curve returns (k, 2) points. thickness is a number or a function of u. Nodes are equally
    spaced in arc length.
    """
    u = np.linspace(0, 1, 40 * n + 1)
    pts = np.asarray(curve(u), float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    nodes = np.linspace(0, s[-1], n + 1)
    spline = CubicSpline(s, pts)
    x = np.column_stack([spline(nodes), spline(nodes, 1)])
    x[np.abs(x) < 1e-9 * s[-1]] = 0.0
    slope = x[:, 2:]
    slope[np.abs(slope) < 1e-3] = 0.0
    tag = np.zeros(n + 1, np.int64)
    tag[0], tag[-1] = tags
    q, ds = np.stack([x[:-1], x[1:]], 1), np.diff(nodes)
    sq = nodes[:-1, None] + ds[:, None] * K.XI
    h = thickness(np.interp(sq, s, u)) if callable(thickness) else np.full(sq.shape, thickness)
    W = np.empty(sq.shape + (2,))
    for e in range(n):
        p, _, _, m, ks, kt = (np.asarray(a) for a in K.meridian(q[e], ds[e]))
        for j, d in enumerate((0.5 * h[e], -0.5 * h[e])):
            v = p[:, 0] * m * (d + 0.5 * (ks + kt) * d**2 + ks * kt * d**3 / 3)
            W[e, :, 1 - j] = np.abs(v)
    zeros = np.zeros(MAX_CAVITIES)
    diag = Diagnostics(np.array(True), np.array(0), np.array(0.0), np.array(0.0), np.array(0.0),
                       zeros, zeros, np.zeros((n + 1, 2)), np.zeros(n + 1),
                       np.full(tl.MAX_TOOLS, tl.FAR), np.zeros(tl.MAX_TOOLS))
    return ShellState(
        t=np.array(0.0), x=x, s=nodes, W=W, layered=np.full(n, float(dissipation)), node_tag=tag,
        glass=np.broadcast_to(np.asarray(glass, np.int64), (n,)).copy(),
        T=np.broadcast_to(np.asarray(T, float), (n + 1, K.NL)).copy(), twist=np.zeros(n + 1),
        T_freeze=np.full((n + 1, K.NL), np.nan), gas_n=zeros.copy(),
        gas_T=np.full(MAX_CAVITIES, float(gas_T)),
        reservoir=np.broadcast_to(np.asarray(reservoir, float), (MAX_CAVITIES,)).copy(), diag=diag)


def glass_volume(state):
    return 2 * np.pi * float(np.sum(K.WX[:, None] * state.W))


def cavity_volume(state):
    q, ds, W = state.elements
    e = sum(float(K._enclosed(a, b)) for a, b in zip(q, ds))
    return e - 2 * np.pi * float(np.sum(K.WX * W[:, :, 0])) + float(state.reservoir[0])


def tool_report(state, rows, pose):
    from .step import _batched
    q, dense, load = _batched(K.report, state.elements, rows, pose)
    return q.min(axis=0), dense.min(axis=0), load.sum(axis=0)


class _Problem:
    def __init__(self, state, controls, params):
        from .step import _batched
        self.batched = _batched
        g = params.glasses
        self.X, self.n = state.x, len(state.x)
        _, self.ds, self.W = state.elements
        self.dt = float(controls.dt)
        Te = np.stack([state.T[:-1], state.T[1:]], 1)
        Tq = np.einsum("qa,eak,jk->eqj", K.LIN, Te, K.DEPTH_SHAPES)
        self.eta = np.asarray(viscosity(g, state.glass[:, None, None], Tq, self.dt))
        self.data = [self.ds, self.W, self.eta, g.rho[state.glass], g.gamma[state.glass],
                     state.layered]
        self.body = (self.dt, float(controls.g_axial), float(controls.omega))
        self.dof = (4 * np.stack([np.arange(self.n - 1), np.arange(1, self.n)], 1)[:, :, None]
                    + np.arange(4)).reshape(-1, 8)
        self.p_atm, self.gauge = float(params.p_atm), float(np.asarray(controls.gauge)[0])
        self.sealed = np.isnan(self.gauge)
        self.nRT = float(state.gas_n[0]) * R_GAS * float(state.gas_T[0])
        self.offset = float(state.reservoir[0]) - 2 * np.pi * float(
            np.sum(K.WX * self.W[:, :, 0]))
        self.tools = np.asarray(controls.tools)
        self.touching = bool(np.any(tl.get(self.tools, "kind")))
        self.pose0 = tl.pose(self.tools, float(state.t))
        self.pose1 = tl.pose(self.tools, float(state.t) + self.dt)
        self.V0 = self.merit(state.x, first=True)

    def el(self, x):
        return np.stack([x[:-1], x[1:]], 1)

    def pressure(self, V):
        return self.nRT / V - self.p_atm if self.sealed else self.gauge

    def merit(self, x, first=False):
        """Energy, or None if the shape is inverted. With `first`, the cavity volume."""
        e, v, ok = self.batched(K.values, [self.el(x), self.el(self.X), *self.data], *self.body)
        V = v.sum() + self.offset
        if first:
            return V
        if not ok.min() > 0.05 or (self.sealed and V <= 0):
            return None
        E = e.sum()
        E += (self.p_atm * (V - self.V0) - self.nRT * np.log(V / self.V0)) if self.sealed \
            else -self.gauge * (V - self.V0)
        if self.touching:
            E += self.batched(lambda *a: (K.contact(*a),), [self.el(x), self.el(self.X), self.ds,
                              self.W], self.tools, self.pose0, self.pose1, self.dt)[0].sum()
        self.V = V
        return E

    def linearize(self, x):
        g, H, gv, Hv = self.batched(K.derivatives, [self.el(x), self.el(self.X), *self.data],
                                    *self.body)
        V = self.batched(K.values, [self.el(x), self.el(self.X), *self.data], *self.body)[1].sum() \
            + self.offset
        p = self.pressure(V)
        g, H = g - p * gv, H - p * Hv
        if self.touching:
            gc, Hc = self.batched(K.contact_derivatives, [self.el(x), self.el(self.X), self.ds,
                                  self.W], self.tools, self.pose0, self.pose1, self.dt)
            g, H = g + gc, H + Hc
        nd = 4 * self.n
        return (np.bincount(self.dof.ravel(), g.ravel(), nd), H,
                np.bincount(self.dof.ravel(), gv.ravel(), nd), V)


def _constraints(state, controls):
    """Fixed mask (n, 4), prescribed velocity (n, 4), and the same for twist."""
    fixed, vel = np.zeros((len(state.x), 4), bool), np.zeros((len(state.x), 4))
    spin, rate = np.zeros(len(state.x), bool), np.zeros(len(state.x))
    clamp = (state.node_tag & AXIS) > 0
    fixed[clamp, 0] = True
    for row in np.asarray(controls.bcs).reshape(-1, 7):
        nodes = (state.node_tag & int(row[0])) > 0
        for k in range(2):
            if row[1 + k]:
                fixed[nodes, k], vel[nodes, k] = True, row[4 + k]
                clamp = clamp | nodes
        if row[3]:
            spin[nodes], rate[nodes] = True, row[6]
    for i in np.flatnonzero(clamp):
        zero = state.x[i, 2:] == 0.0
        if not zero.any():
            raise ValueError("a clamped end needs a tangent along r or along z")
        fixed[i, 2:] = zero
    return fixed, vel, spin, rate


def _direction(prob, H, gV, V, grad, free):
    from .step import _assemble
    nd = 4 * prob.n
    A = _assemble([(prob.dof, H)], nd)[free][:, free]
    s = 1 / np.sqrt(np.maximum(np.abs(A.diagonal()), 1e-300))
    A = sp.diags(s) @ A @ sp.diags(s)
    rhs = -grad[free] * s
    if prob.sealed:     # bordered unknown: the pressure drop from expansion
        b = gV[free] * s
        c = 1 / np.linalg.norm(b)
        A = sp.bmat([[A, sp.csr_matrix(b * c)[:].T],
                     [sp.csr_matrix(b * c), sp.csr_matrix([[-V**2 / prob.nRT * c**2]])]])
        rhs = np.append(rhs, 0.0)
    y = linalg.solve(A.tocsc(), rhs)
    dx = np.zeros(nd)
    dx[free] = y[:len(s)] * s
    return dx


def _minimize(prob, fixed, disp):
    from .step import MAX_NEWTON, STEP_TOL, _project_psd
    free = np.flatnonzero(~fixed.ravel())
    size = np.ptp(prob.X[:, :2], axis=0).max()
    scale = np.tile([1, 1, prob.ds.mean(), prob.ds.mean()], prob.n)
    x = prob.X + np.where(fixed, disp, 0.0)
    now, done, it = prob.merit(x), False, 0
    while now is not None and not done and it < MAX_NEWTON:
        it += 1
        grad, H, gV, V = prob.linearize(x)
        accepted = False
        for project in (False, True):
            try:
                dx = _direction(prob, _project_psd(H) if project else H, gV, V, grad, free)
            except RuntimeError:
                continue
            slope = grad @ dx
            small = np.abs(dx * scale).max() < STEP_TOL * size
            if not np.all(np.isfinite(dx)) or (slope > 0 and not small):
                continue
            alpha = 1.0
            while alpha > 1e-4:
                trial = prob.merit(x + alpha * dx.reshape(-1, 4))
                if trial is not None and (small or trial <= now + 1e-4 * alpha * slope
                                          + 1e-12 * abs(now)):
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
        if not accepted:
            break
        x, now, done = x + alpha * dx.reshape(-1, 4), trial, small
    grad = prob.linearize(x)[0].reshape(-1, 4)
    return x, it, done, np.where(fixed, grad, 0.0)[:, :2]


def _swirl(prob, x, fixed, dtheta, omega):
    from .step import _assemble
    if not fixed.any():
        return np.zeros(prob.n), np.zeros(prob.n)
    pairs = np.stack([np.arange(prob.n - 1), np.arange(1, prob.n)], 1)
    k = prob.batched(lambda *a: (K.swirl(*a),), [prob.el(x), prob.ds, prob.W, prob.eta], prob.dt)[0]
    load = np.zeros(prob.n)
    if prob.touching:
        kd, f = prob.batched(K.drag, [prob.el(x), prob.ds, prob.W], prob.tools, prob.pose1, prob.dt)
        k = k + kd
        load = -omega * prob.dt * np.bincount(pairs.ravel(), f.ravel(), prob.n)
    A = _assemble([(pairs, k)], prob.n)
    d = np.where(fixed, dtheta, 0.0)
    free = np.flatnonzero(~fixed)
    s = 1 / np.sqrt(A.diagonal()[free])
    d[free] = s * linalg.solve(sp.diags(s) @ A[free][:, free] @ sp.diags(s), s * (load - A @ d)[free])
    return d, np.where(fixed, A @ d - load, 0.0)


def step(state, controls, params):
    """Advance one time step, with the same contract as the solid model's step."""
    from .thermal.shell import heat_step
    dt, state_in = float(controls.dt), state
    fail = lambda it: replace(state_in, diag=replace(
        state_in.diag, converged=np.array(False), newton_iters=np.array(it)))
    state = replace(state, gas_n=state.gas_n + dt * np.asarray(controls.breath))
    prob = _Problem(state, controls, params)
    fixed, vel, spin, rate = _constraints(state, controls)
    x, it, ok, reaction = _minimize(prob, fixed, dt * vel)
    if not ok:
        return fail(it)
    out = replace(state, t=state.t + dt, x=x)
    gap = np.full(tl.MAX_TOOLS, tl.FAR)
    load = np.zeros(tl.MAX_TOOLS)
    if prob.touching:
        gap_q, gap, load = tool_report(out, prob.tools, prob.pose1)
        if gap_q.min() <= 0:
            return fail(it)
    dtheta, torque = _swirl(prob, x, spin, dt * rate, float(controls.omega))
    strain = prob.batched(lambda *a: (K.strain_size(*a),), [prob.el(x), prob.el(prob.X), prob.ds,
                                                            prob.W, state.layered])[0].max()
    V, P = np.zeros(MAX_CAVITIES), np.zeros(MAX_CAVITIES)
    V[0], P[0] = prob.V, prob.pressure(prob.V)
    diag = Diagnostics(np.array(True), np.array(it), np.array(strain), np.array(0.0),
                       np.array(glass_volume(state)), V, P, reaction, torque, gap, load)
    out = replace(out, twist=state.twist + dtheta, diag=diag)
    if controls.env is not None:
        T, gas_T, ok = heat_step(out, controls.env, params, dt, dt * float(controls.breath[0]),
                                 prob.tools, prob.pose1)
        if not ok:
            return fail(it)
        out = replace(out, T=T, gas_T=gas_T,
                      diag=replace(diag, max_dT=np.array(np.abs(T - state.T).max())))
    return replace(out, T_freeze=tier_a.update_freeze_record(out, params))
