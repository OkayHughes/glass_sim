"""Event detectors: crack, blowout, drop-off, collapse and runaway.

`evaluate` looks at one state. `Monitor` is a callback for `advance` that records margins at every
step and logs an event each time a detector is triggered; the run carries on as if unbroken.
"""
from typing import NamedTuple

import numpy as np

from ..mesh.remesh import RemeshOptions, reach, wall_samples
from ..state import CAVITY, MAX_CAVITIES
from . import tier_a, tier_b

SHARP = 40.0


class Limits(NamedTuple):
    """Trigger levels. PROVISIONAL."""
    risk: float = 0.5          # crack probability
    wall: float = 2e-4         # m, glass thickness beside a cavity
    neck: float = 5e-4         # m, radius of solid glass
    gap: float = 2e-4          # m, air between facing surfaces
    volume: float = 1e-9       # m^3 of a cavity
    reach: float = 3.0         # length from the pipe over the piece's own diameter (see remesh.reach)


class Reading(NamedTuple):
    kind: str
    margin: float              # smooth; near or below zero when triggered
    value: float               # the quantity that is compared with the limit
    where: np.ndarray          # (r, z)
    triggered: bool


class Event(NamedTuple):
    t: float
    kind: str
    where: np.ndarray
    value: float


def _nearest(kind, sizes, limit, points):
    """Smallest of several lengths, with a smooth soft minimum as the margin."""
    ok = np.isfinite(sizes)
    if not ok.any():
        return Reading(kind, np.inf, np.inf, np.full(2, np.nan), False)
    s, p = np.maximum(sizes[ok], 1e-12) / limit, points[ok]
    low = s.min()
    soft = low * np.mean((s / low) ** -SHARP) ** (-1 / SHARP)
    return Reading(kind, float(soft - 1), float(low * limit), p[s.argmin()], bool(low < 1))


def evaluate(state, params, strength=tier_b.Strength(), limits=Limits()):
    """Readings of all detectors, keyed by kind."""
    b = tier_b.evaluate(state, params, strength)
    w = wall_samples(state, RemeshOptions(h_max=np.inf))
    solid = w.hit_r < 1e-9
    out = [Reading("crack", b.margin, b.risk, b.where, b.risk >= limits.risk),
           _nearest("blowout", np.where(solid, np.inf, w.glass), limits.wall, w.points),
           _nearest("drop-off", np.where(solid, w.glass, np.inf), limits.neck, w.points)]
    gap = _nearest("collapse", w.air, limits.gap, w.points)
    used = np.isin(np.arange(MAX_CAVITIES) + CAVITY, state.edge_tag)
    V = np.asarray(state.diag.cavity_volume)[used] - np.asarray(state.reservoir)[used]
    if len(V) and float(state.t) > 0 and V.min() < limits.volume:
        gap = gap._replace(margin=min(gap.margin, float(V.min() / limits.volume - 1)), triggered=True)
    out.append(gap)
    ratio, far = reach(state)
    out.append(Reading("runaway", np.inf, np.nan, np.full(2, np.nan), False) if far is None else
               Reading("runaway", 1 - ratio / limits.reach, ratio, far, ratio > limits.reach))
    return {r.kind: r for r in out}


class Monitor:
    """Use as advance(..., callback=monitor). `then` is called with each state afterwards."""

    def __init__(self, params, strength=tier_b.Strength(), limits=Limits(), then=None):
        self.params, self.strength, self.limits, self.then = params, strength, limits, then
        self.t, self.margins, self.events = [], [], []
        self._on = set()

    def __call__(self, state):
        t = float(state.t)
        readings = evaluate(state, self.params, self.strength, self.limits)
        a = tier_a.evaluate(state, self.params)
        self.t.append(t)
        self.margins.append({k: r.margin for k, r in readings.items()} | {"tier A": float(a.margin)})
        on = {k for k, r in readings.items() if r.triggered}
        for k in sorted(on - self._on):
            self.events.append(Event(t, k, readings[k].where, readings[k].value))
        self._on = on
        if self.then:
            self.then(state)

    def history(self, kind):
        """(times, margins) of one detector or of 'tier A'."""
        return np.array(self.t), np.array([m[kind] for m in self.margins])
