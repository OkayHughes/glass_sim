"""Incremental-potential Newton step for the solid axisymmetric model.

The end-of-step positions minimize dissipation + gravity + surface + cavity energy subject to
end-of-step volume conservation, one weak condition per pressure node. The Lagrangian is
L = E - p . c, so p is the physical pressure. Sealed cavities add a dense rank-one Hessian term,
carried by one bordered unknown per cavity so the factorization stays sparse.
"""
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

from . import linalg
from . import tools as tl
from . import shell
from .energies import boundary, contact, solid
from .failure import tier_a, tier_b
from .materials import viscosity
from .energies.quadrature import N as SHAPE
from .mesh.remesh import RemeshError, crossing, needs_remesh, quality, reach, size_field
from .mesh.remesh import remesh as rebuild
from .thermal.solid import heat_step
from .state import (BONDED, CAVITY, FREE, MAX_CAVITIES, R_GAS, Diagnostics, bucket, pad, replace)

MAX_NEWTON = 30
STEP_TOL = 1e-9      # Newton increment relative to the piece size
VOLUME_TOL = 1e-11   # constraint residual relative to the glass volume
TARGET_STRAIN = 0.1
TARGET_DT = 15.0     # K per step
TOOL_TRAVEL = 5e-4   # m per step near the glass; half the gap when that is larger


class StepFailure(RuntimeError):
    """The driver could not complete a step at the smallest allowed dt."""

    def __init__(self, message, state):
        super().__init__(message)
        self.state = state


class Rupture(StepFailure):
    """A wall, or the radius of a neck, fell below the minimum thickness."""

    def __init__(self, state, thickness, where):
        super().__init__(f"thickness {thickness:.3g} m at (r, z) = ({where[0]:.4g}, {where[1]:.4g}), "
                         f"t={float(state.t):.6g}", state)
        self.thickness, self.where = thickness, where


class RunAway(StepFailure):
    """The glass has run off the pipe: the piece is far longer than its volume would make a vessel."""

    def __init__(self, state, ratio, where):
        self.ratio, self.where = ratio, where
        super().__init__(f"the glass has run away from the pipe: its far end, at z = {where[1]:.4g}, is "
                         f"{ratio:.1f} times the piece's own diameter away, t={float(state.t):.6g}", state)


class SelfContact(StepFailure):
    """The surface of the piece has crossed itself, or the face of the pipe."""

    def __init__(self, state, where, tags):
        self.where, self.tags = where, tags
        what = "the glass has run over the end of the pipe" if BONDED in tags else "the glass has folded onto itself"
        super().__init__(f"{what}: its surface crosses at (r, z) = ({where[0]:.4g}, {where[1]:.4g}), "
                         f"t={float(state.t):.6g}", state)


def _batched(kernel, arrays, *shared):
    """Evaluate a vmapped kernel on bucket-padded arrays, so remeshing rarely recompiles."""
    n = len(arrays[0])
    size = bucket(n)
    return [np.asarray(a)[:n] for a in kernel(*(pad(a, size) for a in arrays), *shared)]


def _project_psd(H):
    lam, V = np.linalg.eigh(H)
    return np.einsum("eik,ek,ejk->eij", V, np.maximum(lam, 0.0), V)


class _Problem:
    """Element data that stays fixed during one step."""

    def __init__(self, state, controls, params):
        g = params.glasses
        self.X, self.tri, self.n = state.x, state.tri, len(state.x)
        self.dt = float(controls.dt)
        self.body = (self.dt, float(controls.g_axial), float(controls.omega))
        Tq = state.T[self.tri] @ SHAPE.T
        self.eta = np.asarray(viscosity(g, state.glass[:, None], Tq, self.dt))
        self.rho = g.rho[state.glass]
        free = state.edge_tag != BONDED
        self.edges = state.edges[free]
        self.cav = state.edge_tag[free] - CAVITY
        owner = np.zeros(self.n, dtype=np.int64)
        owner[self.tri[:, 3:]] = np.arange(len(self.tri))[:, None]
        self.gamma = g.gamma[state.glass[owner[self.edges[:, 2]]]]
        self.corners = np.unique(self.tri[:, :3])
        self.pid = np.full(self.n, -1)
        self.pid[self.corners] = np.arange(len(self.corners))
        self.ptri = self.pid[self.tri[:, :3]]
        self.udof = (2 * self.tri[:, :, None] + np.arange(2)).reshape(-1, 12)
        self.edof = (2 * self.edges[:, :, None] + np.arange(2)).reshape(-1, 6)
        self.volume = float(np.sum(self._vol(state.x)))
        # Tools
        self.tools = np.asarray(controls.tools)
        self.outer = self.edges[self.cav < 0]
        self.odof = (2 * self.outer[:, :, None] + np.arange(2)).reshape(-1, 6)
        self.touching = len(self.outer) > 0 and bool(np.any(tl.get(self.tools, "kind")))
        self.pose0 = tl.pose(self.tools, float(state.t))
        self.pose1 = tl.pose(self.tools, float(state.t) + self.dt)
        # Cavities
        self.p_atm = float(params.p_atm)
        self.gauge = np.asarray(controls.gauge, float)
        present = np.isin(np.arange(MAX_CAVITIES), self.cav)
        self.sealed = [k for k in range(MAX_CAVITIES) if present[k] and np.isnan(self.gauge[k])]
        self.nRT = np.asarray(state.gas_n) * R_GAS * np.asarray(state.gas_T)
        self.reservoir = np.asarray(state.reservoir)
        self.V0 = self.cavity_volumes(self._edge_values(state.x)[1])

    def _vol(self, x):
        return np.asarray(solid.volume(pad(x[self.tri], bucket(len(self.tri)))))[:len(self.tri)]

    def _edge_values(self, x):
        if len(self.edges) == 0:
            return np.zeros(0), np.zeros(0)
        return _batched(boundary.values, [x[self.edges]])

    def cavity_volumes(self, ve):
        on = self.cav >= 0
        return self.reservoir + np.bincount(self.cav[on], ve[on], MAX_CAVITIES)

    def cavity_pressure(self, V):
        p = np.where(np.isnan(self.gauge), 0.0, self.gauge)
        for k in self.sealed:
            p[k] = self.nRT[k] / V[k] - self.p_atm
        return p

    def tool_report(self, x):
        """(gap at quadrature points, gap on a dense sample, normal load) per tool."""
        if not self.touching:
            return np.full(tl.MAX_TOOLS, tl.FAR), np.full(tl.MAX_TOOLS, tl.FAR), np.zeros(tl.MAX_TOOLS)
        q, dense, load = _batched(contact.report, [x[self.outer]], self.tools, self.pose1)
        return q.min(axis=0), dense.min(axis=0), load.sum(axis=0)

    def merit_terms(self, x):
        """(energy, constraint vector), or None when an element or a cavity is inverted."""
        e, c, ratio = _batched(solid.values, [x[self.tri], self.X[self.tri], self.eta, self.rho],
                               *self.body)
        if not ratio.min() > 0.05 or x[:, 0].min() < -1e-14:
            return None
        a, v = self._edge_values(x)
        V = self.cavity_volumes(v)
        E = e.sum() + self.gamma @ a
        for k in range(MAX_CAVITIES):
            if k in self.sealed:
                if V[k] <= 0:
                    return None
                E += self.p_atm * (V[k] - self.V0[k]) - self.nRT[k] * np.log(V[k] / self.V0[k])
            else:
                E -= self.gauge[k] * (V[k] - self.V0[k])
        if self.touching:
            E += _batched(lambda *q: (contact.energy(*q),), [x[self.outer], self.X[self.outer]],
                          self.tools, self.pose0, self.pose1, self.dt)[0].sum()
        return E, np.bincount(self.ptri.ravel(), c.ravel(), len(self.corners))

    def linearize(self, x, p):
        ge, c, C, H = _batched(solid.derivatives, [x[self.tri], self.X[self.tri], p[self.ptri],
                                                   self.eta, self.rho], *self.body)
        nd, npr = 2 * self.n, len(self.corners)
        grad = np.bincount(self.udof.ravel(), ge.ravel(), nd)
        blocks = [(self.udof, H)]
        gV = np.zeros((MAX_CAVITIES, nd))
        V = self.V0
        if len(self.edges):
            ga, Ha, gv, Hv = _batched(boundary.derivatives, [x[self.edges]])
            V = self.cavity_volumes(self._edge_values(x)[1])
            on = self.cav >= 0
            press = np.where(on, self.cavity_pressure(V)[np.maximum(self.cav, 0)], 0.0)
            f = self.gamma[:, None] * ga - press[:, None] * gv
            grad += np.bincount(self.edof.ravel(), f.ravel(), nd)
            blocks.append((self.edof, self.gamma[:, None, None] * Ha - press[:, None, None] * Hv))
            np.add.at(gV, (np.repeat(self.cav[on], 6), self.edof[on].ravel()), gv[on].ravel())
        if self.touching:
            gt, Ht = _batched(contact.derivatives, [x[self.outer], self.X[self.outer]],
                              self.tools, self.pose0, self.pose1, self.dt)
            grad += np.bincount(self.odof.ravel(), gt.ravel(), nd)
            blocks.append((self.odof, Ht))
        cvec = np.bincount(self.ptri.ravel(), c.ravel(), npr)
        rows = np.repeat(self.ptri, 12, axis=1).ravel()
        cols = np.tile(self.udof, (1, 3)).ravel()
        Cmat = sp.csr_matrix((C.ravel(), (rows, cols)), shape=(npr, nd))
        # Bordered unknown y = (nRT / V^2) grad(V) . dx, the pressure drop from expansion.
        G = sp.csr_matrix(gV[self.sealed])
        compliance = np.array([V[k] ** 2 / self.nRT[k] for k in self.sealed])
        return grad, blocks, cvec, Cmat, G, compliance


def _assemble(blocks, nd):
    r = np.concatenate([np.repeat(d, d.shape[1], axis=1).ravel() for d, _ in blocks])
    c = np.concatenate([np.tile(d, (1, d.shape[1])).ravel() for d, _ in blocks])
    v = np.concatenate([h.ravel() for _, h in blocks])
    return sp.csr_matrix((v, (r, c)), shape=(nd, nd))


def _solve_kkt(H, C, G, compliance, grad, c, free):
    """Newton direction with symmetric scaling. Returns (dx, new pressure)."""
    H, C, G = H[free][:, free], C[:, free], G[:, free]
    su = 1.0 / np.sqrt(np.maximum(np.abs(H.diagonal()), 1e-300))
    B = sp.vstack([-C, G]).tocsr() @ sp.diags(su)
    sb = 1.0 / np.sqrt(np.maximum(np.asarray(B.multiply(B).sum(axis=1)).ravel(), 1e-300))
    B = sp.diags(sb) @ B
    low = np.concatenate([np.zeros(len(c)), -compliance]) * sb**2
    K = sp.bmat([[sp.diags(su) @ H @ sp.diags(su), B.T], [B, sp.diags(low)]], format="csc")
    rhs = np.concatenate([-grad[free] * su, np.concatenate([c, np.zeros(len(compliance))]) * sb])
    y = linalg.solve(K, rhs)
    nf = len(su)
    dx = np.zeros(len(grad))
    dx[free] = y[:nf] * su
    return dx, (y[nf:] * sb)[:len(c)]


def _constraints(state, controls):
    """Fixed masks (n, 3) and prescribed velocities (n, 3) for r, z and twist."""
    fixed = np.zeros((len(state.x), 3), bool)
    vel = np.zeros((len(state.x), 3))
    for row in np.asarray(controls.bcs).reshape(-1, 7):
        nodes = (state.node_tag & int(row[0])) > 0
        for k in range(3):
            if row[1 + k]:
                fixed[nodes, k], vel[nodes, k] = True, row[4 + k]
    fixed[state.x[:, 0] == 0.0, 0] = True   # the axis is always a symmetry line
    return fixed, vel


class _Newton(NamedTuple):
    x: np.ndarray
    p: np.ndarray
    iters: int
    converged: bool
    reaction: np.ndarray


def _minimize(prob, p, fixed, disp):
    free = np.flatnonzero(~fixed.ravel())
    size = np.ptp(prob.X, axis=0).max()
    x = prob.X + np.where(fixed, disp, 0.0)
    now = prob.merit_terms(x)
    if now is None:
        return _Newton(prob.X, p, 0, False, np.zeros_like(x))
    done, it = False, 0
    while it < MAX_NEWTON and not done:
        it += 1
        grad, blocks, c, C, G, comp = prob.linearize(x, p)
        accepted = False
        for project in (False, True):   # exact Hessian first, projected as the fallback
            use = [(d, _project_psd(h)) for d, h in blocks] if project else blocks
            try:
                dx, pnew = _solve_kkt(_assemble(use, 2 * prob.n), C, G, comp, grad, c, free)
            except RuntimeError:        # singular factorization
                continue
            if not np.all(np.isfinite(dx)):
                continue
            mu = 1.1 * np.abs(pnew).max()
            small = np.abs(dx).max() < STEP_TOL * size
            c1 = np.abs(c).sum()
            slope = grad @ dx - mu * c1
            if slope > 0 and not small:
                continue
            phi0 = now[0] + mu * c1
            noise = 1e-12 * (abs(now[0]) + mu * prob.volume)
            alpha = 1.0
            while alpha > 1e-4:
                trial = prob.merit_terms(x + alpha * dx.reshape(-1, 2))
                if trial is not None:
                    phi = trial[0] + mu * np.abs(trial[1]).sum()
                    if small or phi <= phi0 + 1e-4 * alpha * slope + noise:
                        accepted = True
                        break
                alpha *= 0.5
            if accepted:
                break
        if not accepted:
            break
        x = x + alpha * dx.reshape(-1, 2)
        p = p + alpha * (pnew - p)
        now = trial
        done = small and np.abs(now[1]).sum() < VOLUME_TOL * prob.volume
    grad, _, _, C, _, _ = prob.linearize(x, p)
    reaction = np.where(fixed, (grad - C.T @ p).reshape(-1, 2), 0.0)
    return _Newton(x, p, it, done, reaction)


def _swirl(prob, x, fixed, dtheta, omega):
    """Twist increment and nodal torque. Decoupled from the r-z flow for a Newtonian fluid."""
    if not fixed.any():
        return np.zeros(prob.n), np.zeros(prob.n)
    K = _batched(lambda a, b: (solid.swirl(a, b, prob.dt),), [x[prob.tri], prob.eta])[0]
    blocks, load = [(prob.tri, K)], np.zeros(prob.n)
    if prob.touching:   # tools held still drag on the piece, which turns at omega in their frame
        Kd, f = _batched(contact.drag, [x[prob.outer]], prob.tools, prob.pose1, prob.dt)
        blocks.append((prob.outer, Kd))
        load = -omega * prob.dt * np.bincount(prob.outer.ravel(), f.ravel(), prob.n)
    K = _assemble(blocks, prob.n)
    d = np.where(fixed, dtheta, 0.0)
    free = np.flatnonzero(~fixed)
    s = 1.0 / np.sqrt(K.diagonal()[free])
    Kff = sp.diags(s) @ K[free][:, free] @ sp.diags(s)
    d[free] = s * linalg.solve(Kff, s * (load - K @ d)[free])
    return d, np.where(fixed, K @ d - load, 0.0)


def flow_response(state, controls, params, forces=(), pressure=()):
    """Flow that extra loads would start, linearized about the state: velocities (k, n, 2).

    forces: nodal force fields (n, 2), in N on the whole ring. pressure: cavities that get 1 Pa
    more. The piece is held as in `controls` and keeps its volume. A sealed bubble answers as a
    gas spring over controls.dt. Loads already on the piece are left out: the answer is the change
    they would make to its flow. One factorization per load.
    """
    prob = _Problem(state, controls, params)
    fixed, _ = _constraints(state, controls)
    free = np.flatnonzero(~fixed[:, :2].ravel())
    _, blocks, c, C, G, comp = prob.linearize(prob.X, state.p[prob.corners])
    H = _assemble(blocks, 2 * prob.n)
    loads = [np.asarray(f, float).ravel() for f in forces]
    if len(pressure):
        gv = _batched(boundary.derivatives, [prob.X[prob.edges]])[2]
        for k in pressure:
            on = prob.cav == k
            loads.append(np.bincount(prob.edof[on].ravel(), gv[on].ravel(), 2 * prob.n))
    return np.array([_solve_kkt(H, C, G, comp, -f, np.zeros_like(c), free)[0].reshape(-1, 2) / prob.dt
                     for f in loads]).reshape(-1, prob.n, 2)


def step(state, controls, params):
    """Advance one time step: flow, then heat, then the freeze-in record and stress. Pure and deterministic.

    If Newton does not converge the input state is returned with diag.converged False.
    """
    dt = float(controls.dt)
    state_in = state
    state = replace(state, gas_n=state.gas_n + dt * np.asarray(controls.breath))
    prob = _Problem(state, controls, params)
    fixed, vel = _constraints(state, controls)
    sol = _minimize(prob, state.p[prob.corners], fixed[:, :2], dt * vel[:, :2])
    gap_q, gap, load = prob.tool_report(sol.x)
    if not sol.converged or gap_q.min() <= 0:
        return replace(state_in, diag=replace(state_in.diag, converged=np.array(False),
                                              newton_iters=np.array(sol.iters)))
    dtheta, torque = _swirl(prob, sol.x, fixed[:, 2], dt * vel[:, 2],
                            float(controls.omega))
    p = np.zeros(prob.n)
    p[prob.corners] = sol.p
    D = _batched(lambda a, b: (solid.strain(a, b),), [sol.x[prob.tri], prob.X[prob.tri]])[0]
    strain = np.sqrt((D[..., :3] ** 2).sum(-1) + 2 * D[..., 3] ** 2).max()
    V = prob.cavity_volumes(prob._edge_values(sol.x)[1])
    diag = Diagnostics(np.array(True), np.array(sol.iters), np.array(strain), np.array(0.0),
                       np.array(prob._vol(sol.x).sum()), V, prob.cavity_pressure(V),
                       sol.reaction, torque, gap, load)
    out = replace(state, t=state.t + dt, x=sol.x, p=p, twist=state.twist + dtheta, diag=diag)
    if controls.env is not None:
        T, gas_T, ok = heat_step(out, controls.env, params, dt, dt * np.asarray(controls.breath),
                                 (prob.tools, prob.pose1) if prob.touching else None)
        if not ok:
            return replace(state_in, diag=replace(state_in.diag, converged=np.array(False)))
        out = replace(out, T=T, gas_T=gas_T,
                      diag=replace(diag, max_dT=np.array(np.abs(T - state.T).max())))
    stress, fast = tier_b.update_stress(out, state.T, controls, params, dt)
    return replace(out, T_freeze=tier_a.update_freeze_record(out, params), stress=stress, stress_fast=fast)


def advance(state, controls, params, t_end, dt_min=1e-6, callback=None, remesh=None,
            max_strain=TARGET_STRAIN):
    """Adaptive driver: controls.dt is the first step size. Returns the state at t_end.

    Takes a solid State or a ShellState. max_strain is the strain increment aimed at per step.

    With remesh options, the mesh is rebuilt when it degrades, and a wall or neck thinner than
    options.min_thickness raises Rupture.
    """
    dt = float(controls.dt)
    take = shell.step if isinstance(state, shell.ShellState) else step
    state, fresh = _maintain(state, remesh, False, controls)
    while float(state.t) < t_end * (1 - 1e-12):
        trial_dt = min(dt, t_end - float(state.t), _tool_dt(state, controls))
        new = take(state, replace(controls, dt=np.array(trial_dt)), params)
        ok = bool(new.diag.converged)
        load = max(float(new.diag.max_strain) / max_strain, float(new.diag.max_dT) / TARGET_DT)
        if not ok or load > 1.5:
            dt = trial_dt * (0.5 if not ok else max(0.2, 0.8 / load))
            if dt < dt_min:
                if remesh is None or fresh:
                    raise StepFailure(
                        f"no acceptable step above dt_min at t={float(state.t):.6g}", state)
                state, fresh = _maintain(state, remesh, True, controls)
                dt = float(controls.dt)
            continue
        state, fresh = _maintain(new, remesh, False, controls)
        if callback:
            callback(state)
        grow = 0.9 / max(load, 1e-12)
        if int(new.diag.newton_iters) > 10:
            grow = min(grow, 0.7)
        # A step cut short by a tool or by t_end says little about dt: allow a return to it.
        dt = max(trial_dt * float(np.clip(grow, 0.3, 1.5)), min(dt, trial_dt * grow))
    return state


def _tool_dt(state, controls):
    """Largest dt that keeps tools from jumping into the glass or past a change of motion."""
    rows = np.asarray(controls.tools)
    if not np.any(tl.get(rows, "kind")):
        return np.inf
    t = float(state.t)
    if isinstance(state, shell.ShellState):
        gap = shell.tool_report(state, rows, tl.pose(rows, t))[1]
    else:
        edges = state.edges[state.edge_tag == FREE]
        if len(edges) == 0:
            return np.inf
        gap = _batched(contact.report, [state.x[edges]], rows, tl.pose(rows, t))[1].min(axis=0)
    out = np.inf
    for row, g in zip(rows, gap):
        v, a = (np.array([tl.get(row, k + "r"), tl.get(row, k + "z")]) for k in "va")
        run = np.clip(t, tl.get(row, "t0"), tl.get(row, "t1")) - tl.get(row, "t0")
        left = tl.get(row, "t1") - tl.get(row, "t0") - run
        speed = np.linalg.norm(v + run * a)
        if a.any():     # the fastest it gets in this window
            speed = max(speed, np.linalg.norm(v + (run + left) * a))
        if tl.get(row, "kind") == tl.NONE or speed == 0:
            continue
        eps = 1e-9 * max(1.0, abs(t))
        out = min([out] + [e - t for e in (tl.get(row, "t0"), tl.get(row, "t1")) if e > t + eps])
        if tl.get(row, "t0") <= t + eps and t + eps < tl.get(row, "t1"):
            out = min(out, max(TOOL_TRAVEL, 0.5 * g) / speed)
    return out


def _maintain(state, options, force, controls):
    """Check for rupture and remesh if needed. Returns (state, whether it was remeshed)."""
    if options is None:
        return state, False
    if isinstance(state, shell.ShellState):     # the meridian is never remeshed
        h = state.thickness()
        if h.min() < options.min_thickness:
            e, q = np.unravel_index(h.argmin(), h.shape)
            raise Rupture(state, h.min(), state.faces()[2][e, q])
        return state, True
    rows = np.asarray(controls.tools)
    tools = (rows, tl.pose(rows, float(state.t))) if np.any(tl.get(rows, "kind")) else None
    size = size_field(state, options, tools=tools)
    if size.thickness < options.min_thickness:
        raise Rupture(state, size.thickness, size.where)
    crossed = crossing(state)
    if crossed is not None:
        raise SelfContact(state, *crossed)
    ratio, far = reach(state)
    if ratio > options.max_reach:
        raise RunAway(state, ratio, far)
    if not (force or needs_remesh(state, options, size)):
        return state, False
    try:
        return rebuild(state, options, size), True
    except RemeshError as err:
        if not force and quality(state) >= options.min_quality:
            return state, False         # the mesh in hand still serves
        raise StepFailure(f"remeshing failed at t={float(state.t):.6g}: {err}", state) from err
