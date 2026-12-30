"""Physical norms: several unlike ways to say how far a piece is from the one it should be.

No one of them is "the" distance. They are meant to disagree: a narrow cold spot is small in the
mean and large at its peak and in its slope; a piece with too little glass can have the right
outline; a chilled and reheated piece can have the right temperatures and the wrong stress. A
library whose examples spread over these is a test of any single measure.

Fields are compared at matched glass, on RINGS rings of equal volume along the wall
(transport.chain), and outlines at the pipe. The rings are kept coarser than the mesh: with 60 of
them the same process on a slightly different mesh was 4 units off in `T slope` and 2 in `wall max`;
with 20 nothing is more than half a unit off, and a band 3 mm wide loses a tenth of its peak.

UNIT holds one unit of each norm: about what a glassblower would notice. The units are judgments,
PROVISIONAL, and only set the scale on which examples are compared.
"""
import numpy as np

from ..control import shape
from ..control.transport import chain, goal_curve, viscous_work
from ..failure import tier_b
from ..state import CAVITY, R_GAS, Params
from .edits import volume_mean

RINGS = 20

UNIT = {
    "T mean": 40.0,             # K, mean over the glass, signed
    "T rms": 40.0,              # K, root mean square over the glass
    "T peak": 80.0,             # K, largest difference of any ring
    "T pattern": 40.0,          # K, root mean square once the mean difference is taken out
    "T slope": 4.0,             # K/mm, root mean square slope of the difference along the wall
    "T tilt": 40.0,             # K, trend of the difference from the pipe end to the tip, signed (tip hotter +)
    "T skin": 20.0,             # K, change in how much hotter the skin is than the glass on average
    "outline max": 2.0,         # mm, largest distance between the outlines, either way
    "outline mean": 1.0,        # mm
    "length": 2.0,              # mm, signed
    "widest": 2.0,              # mm of diameter, signed
    "turning": 3.0,             # deg, mean difference in direction along the outline
    "wall max": 0.2,            # log ratio of wall thickness, largest
    "wall rms": 0.1,            # log ratio
    "wall mean": 0.1,           # log ratio, signed
    "wall tilt": 0.2,           # log ratio, trend from the pipe end to the tip, signed (tip thicker +)
    "glass": 0.05,              # log ratio of glass volume, signed
    "stiffness mean": 0.7,      # log ratio of viscosity times wall, median, signed
    "stiffness pattern": 0.3,   # log ratio, root mean square about the median
    "work": 0.1,                # least viscous work to the nominal piece at matched glass, over `scale`
    "stress": 5.0,              # MPa, change in peak surface tension in cold glass
    "air": 0.05,                # log ratio of the moles of air in the bubble, signed
    "pressure": 500.0,          # Pa, change in the bubble's gauge pressure at rest, signed
}


def _between(a, b):
    """Distance from each point of polyline a to polyline b."""
    p, e = b[:-1], np.diff(b, axis=0)
    w = a[:, None] - p[None]
    t = np.clip((w * e).sum(-1) / np.maximum((e**2).sum(-1), 1e-30), 0, 1)
    return np.hypot(*np.moveaxis(w - t[..., None] * e, -1, 0)).min(1)


def _tilt(values, weight):
    """Trend of values from the first ring to the last: the rise of their weighted least-squares line.

    The other norms of a field do not see where along the piece a flaw sits; this one does, to first order.
    """
    u = (np.cumsum(weight) - 0.5 * weight) / weight.sum()
    du = u - weight @ u / weight.sum()
    return float(weight @ (du * values) / (weight @ du**2))


def gauge(state):
    """Gauge pressure of the bubble's air at rest in its present volume, Pa."""
    V = shape.volume(shape.surface(state, CAVITY, 25)[0]) + float(state.reservoir[0])
    return float(state.gas_n[0]) * R_GAS * float(state.gas_T[0]) / V - 101325.0


def work_between(a, b, glasses):
    """Least viscous work to carry piece a onto piece b with its glass shared out as b's is, J.s."""
    ca, cb = chain(a, glasses, RINGS), chain(b, glasses, RINGS)
    return viscous_work(ca, goal_curve(cb), length=cb.length).total


def norms(state, nominal, glasses, scale=1.0, n=120):
    """Every norm of a piece against its nominal twin, in the units given in UNIT.

    scale: a viscous work in J.s that `work` is divided by, such as that of making the whole piece.
    """
    c, m = chain(state, glasses, RINGS), chain(nominal, glasses, RINGS)
    dT = c.T - m.T
    weight = m.volume / m.volume.sum()
    mean = float(weight @ dT)
    s = np.cumsum(m.length) - 0.5 * m.length
    skin = lambda q: float(shape.surface(q)[1].mean()) - volume_mean(q, q.T)
    p, q = shape.outer_profile(state, n), shape.outer_profile(nominal, n)
    apart = np.concatenate([_between(q, p), _between(p, q)])
    wall = np.log(c.thickness / m.thickness)[1:-1]          # the end rings are poorly defined
    stiff = np.log(c.viscosity * c.thickness / (m.viscosity * m.thickness))
    peak = lambda piece: tier_b.evaluate(piece, Params(glasses)).peak
    return {
        "T mean": mean,
        "T rms": float(np.sqrt(weight @ dT**2)),
        "T peak": float(np.abs(dT).max()),
        "T pattern": float(np.sqrt(weight @ (dT - mean) ** 2)),
        "T slope": float(np.sqrt(np.mean((np.diff(dT) / np.diff(s)) ** 2))) * 1e-3,
        "T tilt": _tilt(dT, m.volume),
        "T skin": skin(state) - skin(nominal),
        "outline max": 1e3 * float(apart.max()),
        "outline mean": 1e3 * float(apart.mean()),
        "length": 1e3 * (np.subtract(*shape.ends(nominal)) - np.subtract(*shape.ends(state))),
        "widest": 2e3 * float(state.x[:, 0].max() - nominal.x[:, 0].max()),
        "turning": float(np.rad2deg(np.abs(shape.direction(p) - shape.direction(q)).mean())),
        "wall max": float(np.abs(wall).max()),
        "wall rms": float(np.sqrt(np.mean(wall**2))),
        "wall mean": float(wall.mean()),
        "wall tilt": _tilt(wall, m.volume[1:-1]),
        "glass": float(np.log(c.volume.sum() / m.volume.sum())),
        "stiffness mean": float(np.median(stiff)),
        "stiffness pattern": float(np.sqrt(np.mean((stiff - np.median(stiff)) ** 2))),
        "work": viscous_work(c, goal_curve(m), length=m.length).total / scale,
        "stress": 1e-6 * (peak(state) - peak(nominal)),
        "air": float(np.log(state.gas_n[0] / nominal.gas_n[0])),
        "pressure": gauge(state) - gauge(nominal),
    }


def in_units(values):
    """Norms as multiples of their units, in the order of UNIT."""
    return np.array([values[k] / UNIT[k] for k in UNIT])
