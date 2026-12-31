"""Run a problem: simulate every stage, and compare the result of each with its goal."""
from functools import lru_cache
from typing import Callable, NamedTuple

import jax
import numpy as np

from .. import materials
from .. import tools as tl
from ..failure import events, tier_b
from ..mesh import cut
from ..mesh.remesh import RemeshOptions, wall_samples
from ..state import MAX_CAVITIES, PIPE, R_GAS, Controls, Params, boundary_condition, bucket, replace
from ..step import advance
from ..thermal import environment
from . import shape
from .primitives import FIRM_GAP, P_ATM, PRIMITIVES, viscosity_window

G = 9.81
_RZ = [tl.FIELDS.index("r"), tl.FIELDS.index("z")]


class Breach(NamedTuple):
    """A primitive left its regime of validity."""
    t: float
    stage: str
    primitive: str
    limit: str
    value: float
    allowed: object


class StageResult(NamedTuple):
    stage: object
    state: object           # at the end of the stage
    error: float            # m, worst distance from the goal curve; NaN without a goal
    score: float            # worst miss over its tolerance; at most 1 if the goal was met
    wall: float = np.nan    # worst log ratio of the wall to the goal's; NaN if the goal gives none
    turning: float = np.nan     # rad, mean difference in direction from the goal curve


class Result(NamedTuple):
    problem: object
    start: object           # the gather
    stages: list
    breaches: list
    events: list
    monitor: object
    log: list               # one dict per control interval


class _Active:
    """A running task and its tool, which moves as a point with an acceleration input."""

    def __init__(self, task, state, glasses, t0):
        self.task, self.t0 = task, t0
        self.prim = PRIMITIVES[task.primitive]
        self.plan = self.prim.begin(task.params, task.seconds, state, glasses)
        self.command = self.prim.controllers[task.controller]
        self.q = None if self.plan.row is None else np.array(self.plan.q0, float)
        self.v = np.zeros(2)
        # Controllers steer the working face; a tool row may store another point, such as its center.
        self.offset = None if self.q is None else self.plan.row[_RZ] - self.q

    def act(self, state, dt):
        a = self.command(self.plan, state, self.q, self.v, float(state.t) - self.t0, dt)
        if self.plan.row is None:
            return a, None
        row = self.plan.row.copy()
        t = float(state.t)
        for name, value in zip(("r", "z", "vr", "vz", "ar", "az", "t0", "t1"),
                               (*(self.q + self.offset), *self.v, *a.accel, t, t + dt)):
            row[tl.FIELDS.index(name)] = value
        self.q = self.q + dt * self.v + 0.5 * dt**2 * a.accel
        self.v = self.v + dt * a.accel
        return a, row


def _distance(row, center, x):
    """Distance from points x (k, 2) to a tool. Padded, so a new mesh does not recompile it."""
    n = bucket(len(x))
    full = np.vstack([x, np.full((n - len(x), 2), 1e3)])
    return np.asarray(_distances(row, center, full))[:len(x)]


_distances = jax.jit(jax.vmap(tl.signed_distance, (None, None, 0)))
_CURVE_T = np.linspace(0, 1500, 3001)


@lru_cache(maxsize=8)
def _viscosity_curve(key):
    return np.asarray(materials.log10_viscosity(key.glasses, 0, _CURVE_T))


class _ById:
    """Lets a table of arrays be a cache key."""

    def __init__(self, glasses):
        self.glasses = glasses

    def __hash__(self):
        return id(self.glasses)

    def __eq__(self, other):
        return self.glasses is other.glasses


def _measure(state, active, slot, glasses):
    """What a primitive's limits are compared with."""
    p, T = shape.surface(state)
    lim = active.task.limits
    out = {}
    if "log_viscosity" in lim:
        if slot is not None:        # glass within a few mm of the tool
            c = active.q + active.offset
            d = _distance(active.plan.row, c, p[::3])
            T = T[::3][d < max(2e-3, d.min() + 1e-3)] if d.min() < 5e-4 else T[:0]
        out["log_viscosity"] = np.interp(T, _CURVE_T, _viscosity_curve(_ById(glasses)))
    if "load" in lim and slot is not None:
        out["load"] = float(state.diag.tool_load[slot])
    if "pressure" in lim:
        out["pressure"] = float(state.diag.cavity_gauge[0]) / 1e3
    if "wall" in lim:
        out["wall"] = 1e3 * float(wall_samples(state, RemeshOptions(h_max=np.inf)).glass.min())
    if "risk" in lim:
        out["risk"] = tier_b.evaluate(state, Params(glasses)).risk
    return out


def _breaches(state, active, slot, glasses, stage):
    out = []
    for k, v in _measure(state, active, slot, glasses).items():
        limit = active.task.limits[k]
        if k == "log_viscosity":
            if len(v) and (v.mean() > limit[1] or v.mean() < limit[0]):
                out.append(Breach(float(state.t), stage, active.task.primitive, k, float(v.mean()), limit))
        elif (v < limit) if k == "wall" else (v > limit):
            out.append(Breach(float(state.t), stage, active.task.primitive, k, v, limit))
    return out


STAND_HOLD = 60.0           # s, longest that inputs are held once the piece stands by itself
SHELF_HALF = 0.003          # m, half the thickness of what it stands on
SHELF_CONDUCTANCE = 100.0   # W/m^2/K into the shelf or bench. PROVISIONAL


def _shelf_height(state):
    """Height of the center of a plate that just carries the piece's base."""
    return float(state.x[:, 1].min()) - SHELF_HALF - FIRM_GAP


def _gather(g, h):
    s = shape.gather(g["diameter"], g["length"], g["bubble"], g["temperature"], h)
    a = 0.5 * g["bubble"]
    air = np.pi * a**2 * (g["length"] - 0.5 * g["diameter"]) + 2 / 3 * np.pi * a**3
    hot = g["temperature"] + 273.15     # air already in the gather is as hot as the glass
    return replace(s, gas_n=np.array([P_ATM * air / (R_GAS * hot), 0, 0, 0]), gas_T=np.full(MAX_CAVITIES, hot))


def starting_piece(problem, h=0.003):
    """The problem's gather, with its own air, before anything is done to it."""
    return _gather(problem.gather, h)


def simulate(problem, h=0.003, interval=0.1, glasses=None, say: Callable = lambda text: None,
             start=None):
    """Run every stage. h: element size, m. interval: how long each control input is held, s.

    start: a state to begin from instead of the problem's gather.
    """
    glasses = glasses or materials.system96()
    params = Params(glasses)
    s = _gather(problem.gather, h) if start is None else start
    monitor = events.Monitor(params)
    # Past the limit the run is flagged and carries on; half as far again and it is stopped, because
    # glass that is running away outruns any time step.
    start, options = s, RemeshOptions(h_max=h, max_reach=1.5 * monitor.limits.reach)
    done, breaches, log = [], [], []
    hold = boundary_condition(PIPE, vr=0, vz=0, spin=0)[None]
    gauge = np.append(np.nan, np.zeros(MAX_CAVITIES - 1))
    last = [float(s.t), 0.02]       # time and size of the latest solver step

    def after(state):
        last[:] = float(state.t), max(float(state.t) - last[0], 1e-4)
        monitor(state)

    shelf = _shelf_height(s) if cut.standing(s) else None
    for stage in problem.stages:
        t0, end = float(s.t), float(s.t) + stage.seconds
        marks = sorted({t0 + x for t in stage.tasks for x in (t.start, t.start + t.seconds)})
        active, seen = {}, set()
        while float(s.t) < end - 1e-9:
            t = float(s.t)
            for i, task in enumerate(stage.tasks):
                begins = t0 + task.start
                if i not in active and begins <= t + 1e-9 < begins + task.seconds:
                    if shelf is not None and task.primitive not in ("wait", "kiln"):
                        raise ValueError(f"stage {stage.name!r}, {task.primitive}: the piece is off the pipe")
                    try:
                        active[i] = _Active(task, s, glasses, begins)
                    except ValueError as err:
                        raise ValueError(f"stage {stage.name!r}, {task.primitive}: {err}") from err
            now = {i: x for i, x in active.items() if t + 1e-9 < x.t0 + x.task.seconds}
            # A piece that stands by itself has nothing to steer, so its inputs are held for longer.
            dt = min([interval if shelf is None else STAND_HOLD] + [m - t for m in marks if m > t + 1e-9])
            rows, slots, breath, inside, zone, vent = [], {}, 0.0, 0.0, None, False
            for i, x in now.items():
                act, row = x.act(s, dt)
                breath, inside = breath + act.breath, max(inside, act.inserted)
                zone, vent = act.zone if act.zone is not None else zone, vent or act.vent
                if act.cut is not None and shelf is None:
                    s = cut.crack_off(s, shape.height(s, act.cut), options)
                    shelf, last[1] = _shelf_height(s), 0.02
                    say(f"  {t:6.1f} s  cracked off {1e3 * (shape.ends(s)[1] - shape.ends(s)[0]):.1f} mm above the "
                        f"base, at {shape.surface(s)[1].mean():.0f} C")
                if row is not None:
                    slots[i] = len(rows)
                    rows.append(row)
            env = environment.uniform(environment.BENCH if zone is None else np.array(zone, float))
            if inside > 0:
                env = environment.Environment(environment.GLORY_HOLE, environment.BENCH,
                                              z_edge=np.array(shape.height(s, inside)))
            if shelf is None:
                c = Controls(dt=np.array(min(dt, 1.5 * last[1])), bcs=hold,
                             g_axial=np.array({"level": 0.0, "down": -G, "up": G}[stage.pipe]),
                             omega=np.array(2 * np.pi * stage.rpm / 60),
                             gauge=np.zeros(MAX_CAVITIES) if vent else gauge,
                             breath=np.array([breath, 0, 0, 0]), tools=tl.toolset(*rows), env=env)
            else:       # standing on its base, open to the room: on the annealer's shelf, or on the bench
                under = tl.paddle([0.0, shelf], length=0.4, thickness=2 * SHELF_HALF, T=float(env.tip[0]),
                                  conductance=SHELF_CONDUCTANCE)
                c = Controls(dt=np.array(min(dt, 1.5 * last[1])), bcs=np.zeros((0, 7)), g_axial=np.array(-G),
                             gauge=np.zeros(MAX_CAVITIES), tools=tl.toolset(under), env=env)
            s = advance(s, c, params, t + dt, callback=after, remesh=options)
            if vent:        # air came or went through the pipe: the bubble holds what the room's pressure allows
                s = replace(s, gas_n=np.append(P_ATM * float(s.diag.cavity_volume[0]) / (R_GAS * float(s.gas_T[0])),
                                               s.gas_n[1:]))
            for i, x in now.items():
                for b in _breaches(s, x, slots.get(i), glasses, stage.name):
                    if (i, b.limit) not in seen:
                        seen.add((i, b.limit))
                        breaches.append(b)
                        say(f"  {b.t:6.1f} s  {b.primitive} outside its limits: {b.limit} "
                            f"{b.value:.3g}, allowed {b.allowed}")
            p, T = shape.surface(s)
            tip, pipe = shape.ends(s)
            log.append(dict(t=float(s.t), stage=stage.name, widest=2 * float(p[:, 0].max()),
                            length=pipe - tip, coldest=float(s.T.min()), hottest=float(s.T.max()),
                            gauge=float(s.diag.cavity_gauge[0]), load=float(np.sum(s.diag.tool_load)),
                            inside=inside, breath=breath, tension=shape.tension(s),
                            around=float(env.tip[0]), standing=shelf is not None,
                            tools=[(x.task.primitive, *x.q, *x.v) for x in now.values() if x.q is not None]))
        outline = stage.goal is not None and stage.goal.points is not None
        err, score, at = stage.goal.error(s) if outline else (np.nan, np.nan, np.nan)
        wall, turn, extra = np.nan, np.nan, ""
        if stage.goal and not outline:
            score = stage.goal.score(s)
        if outline:
            turn, score = stage.goal.turning(s), stage.goal.score(s)
            extra = f", direction off by {np.rad2deg(turn):.1f} deg on average"
            if stage.goal.wall is not None:
                wall, _, low = stage.goal.wall_error(s)
                extra = f", wall off by up to {np.expm1(wall):.0%} ({1e3 * low:.0f} mm below the pipe)" + extra
        done.append(StageResult(stage, s, err, score, wall, turn))
        say(f"{stage.name}: {stage.seconds:.0f} s, widest {2e3 * s.x[:, 0].max():.1f} mm, "
            f"length {1e3 * log[-1]['length']:.1f} mm, {s.T.min():.0f} to {s.T.max():.0f} C"
            + ("" if not outline else
               f"; off its curve by up to {1e3 * err:.1f} mm ({1e3 * at:.0f} mm below the pipe){extra}")
            + ("" if stage.goal is None or stage.goal.stress is None else
               f"; holds up to {shape.tension(s) / 1e6:.1f} MPa of tension, {stage.goal.stress / 1e6:.1f} allowed")
            + ("" if stage.goal is None else
               f"; goal {'met' if score <= 1 else 'MISSED'} ({score:.2f} of tolerance)"))
    return Result(problem, start, done, breaches, monitor.events, monitor, log)
