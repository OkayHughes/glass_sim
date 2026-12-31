"""Control primitives and the controllers that carry them out.

A primitive turns its parameters and the state at its start into a Plan. A controller is a pure
function

    command(plan, state, q, v, tau, dt) -> Action

called at the start of every control interval, with the tool's position q and velocity v, the time
tau since the primitive began, and the interval's length dt. The Action is held over the interval.
Tool acceleration is the input, as in a finite-horizon control problem on (state, q, v).
"""
from typing import Callable, NamedTuple

import numpy as np

from .. import tools as tl
from ..materials import temperature_at
from ..mesh.cut import standing
from ..state import CAVITY, R_GAS
from . import shape

CLEAR = 1e-3        # m, distance from the glass at which a tool starts
FIRM_GAP = 1.7e-4   # m, usual distance of glass from a tool in firm contact
BREATH_K = 293.15
FLASH = 3.0         # s
P_ATM = 101325.0


class Param(NamedTuple):
    """A parameter in the units of the problem file. `scale` converts it to SI."""
    low: float
    high: float
    default: object = None      # None: must be given
    scale: float = 1.0
    about: str = ""


class Action(NamedTuple):
    accel: np.ndarray = np.zeros(2)     # m/s^2 of the primitive's tool
    breath: float = 0.0                 # mol/s into the bubble
    inserted: float = 0.0               # fraction of the piece in the glory hole
    zone: tuple = None                  # (radiant deg C, air deg C, W/m^2/K) around the piece; None: the bench
    cut: float = None                   # crack off here, as a fraction of the way from tip to pipe
    vent: bool = False                  # the pipe is open, so the bubble is at the room's pressure


class Plan(NamedTuple):
    params: dict                        # SI
    seconds: float
    row: np.ndarray = None              # tool parameters; None without a tool
    q0: np.ndarray = None               # where the tool starts
    q1: np.ndarray = None               # where it is meant to end its push
    data: dict = {}


class Primitive(NamedTuple):
    about: str
    params: dict
    uses: frozenset                     # "tool", "breath", "place" or "cut"
    begin: Callable                     # (params, seconds, state, glasses) -> Plan
    controllers: dict                   # name -> command; the first is the default
    regime: dict                        # default limits, see LIMITS


# Limits that a primitive or a problem file may set. Checked at every control interval.
LIMITS = {
    "log_viscosity": "range of log10 viscosity (Pa.s) of the glass worked on",
    "load": "largest tool force, N",
    "pressure": "largest gauge pressure in the bubble, kPa",
    "wall": "thinnest wall, mm",
    "risk": "largest crack probability",
}


# Tool motion -----------------------------------------------------------------------------------
PUSH, HOLD = 0.75, 0.85     # shares of the time by which the push and the hold end


def _smooth(s):
    """Minimum-jerk progress and its rate, for s in [0, 1]."""
    s = np.clip(s, 0, 1)
    return s**3 * (10 - 15 * s + 6 * s**2), 30 * s**2 * (1 - s) ** 2


def _track(v_next, q_want, q, v, dt):
    """Acceleration that reaches velocity v_next after dt, correcting drift in position."""
    return (v_next + 2.0 * (q_want - q) - v) / dt


def _reference(plan, tau):
    T, path = plan.seconds, plan.q1 - plan.q0
    if tau < HOLD * T:
        x, r = _smooth(tau / (PUSH * T))
        return plan.q0 + x * path, r * path / (PUSH * T)
    x, r = _smooth((tau - HOLD * T) / ((1 - HOLD) * T))
    return plan.q1 - x * path, -r * path / ((1 - HOLD) * T)


def planned_motion(plan, state, q, v, tau, dt):
    """Open loop: minimum-jerk push, hold and retreat, whatever the glass does."""
    return Action(accel=_track(_reference(plan, tau + dt)[1], _reference(plan, tau)[0], q, v, dt))


def guided_motion(plan, state, q, v, tau, dt):
    """Closed loop: push until the glass measures right, easing off as the force nears its limit."""
    T, path = plan.seconds, plan.q1 - plan.q0
    length = np.linalg.norm(path)
    u = path / length
    if tau + dt > HOLD * T:
        ref, vel = _reference(plan, tau)[0], _reference(plan, tau + dt)[1]
        back = np.clip(1.5 * (q - plan.q0) @ u / length, 0, 1)      # it may not have gone all the way
        return Action(accel=_track(vel * back, q, q, v, dt))
    fastest = 1.875 * length / (PUSH * T)       # peak speed of the planned motion
    left = plan.data["left"](state, q)
    load = float(np.max(np.asarray(state.diag.tool_load)))
    ease = np.clip(2 * (1 - load / plan.data["force"]), 0, 1)
    speed = min(fastest, 3.0 * max(left, 0.0)) * ease
    speed = min(speed, v @ u + dt * 6 * fastest / T)         # gentle start
    return Action(accel=(speed * u - v) / dt)


# Marver, jack, paddle --------------------------------------------------------------------------
def _side_tool(make, p, seconds, state, half, face):
    """Plan for a tool pushed in from the side. face: from its reference point to its surface."""
    z = shape.height(state, p["height"])
    _, widest = shape.radius_near(state, z, half + 1e-3)
    target = 0.5 * p["to_diameter"]
    q0 = np.array([widest + face + CLEAR, z])
    q1 = np.array([target + face + FIRM_GAP, z])
    if q1[0] >= q0[0]:
        raise ValueError(f"already within {2e3 * target:.1f} mm there (now {2e3 * widest:.1f} mm)")

    def left(s, q):
        measured = shape.radius_near(s, q[1], max(0.5 * half, 5e-4))
        reached = measured[0] if half < 0.004 else measured[1]
        return max(reached - target, q[0] - face - reached - FIRM_GAP)
    return Plan(p, seconds, make(q0), q0, q1, dict(left=left, force=p["force"]))


def _marver(p, seconds, state, glasses):
    return _side_tool(lambda q: tl.marver(q, length=p["length"]), p, seconds, state,
                      0.5 * p["length"], 0.0)


def _jack(p, seconds, state, glasses):
    r = 0.5 * p["blade"]
    return _side_tool(lambda q: tl.jacks(q, radius=r), p, seconds, state, r, r)


def _paddle(p, seconds, state, glasses):
    tip, _ = shape.ends(state)
    half = 0.003
    q0 = np.array([0.0, tip - half - CLEAR])
    q1 = q0 + [0, CLEAR - FIRM_GAP + p["press"]]

    def left(s, q):
        return q1[1] - q[1]
    return Plan(p, seconds, tl.paddle(q0, length=0.08, thickness=2 * half), q0, q1,
                dict(left=left, force=p["force"]))


# Breath ----------------------------------------------------------------------------------------
def _blow(p, seconds, state, glasses):
    if p["air"] is None and p["to_diameter"] is None:
        raise ValueError("blow needs air (mL) or to_diameter (mm)")
    return Plan(p, seconds)


def steady_breath(plan, state, q, v, tau, dt):
    """Open loop: a fixed amount of air, blown evenly."""
    if plan.params["air"] is None:
        raise ValueError("the steady controller needs air (mL)")
    return Action(breath=P_ATM * plan.params["air"] / (R_GAS * BREATH_K) / plan.seconds)


def guided_breath(plan, state, q, v, tau, dt):
    """Closed loop: blow at `rate`, within lung pressure, until the piece is due to end up right.

    Breath enters at room temperature and expands about fourfold as the glass heats it, so the
    bubble keeps growing after the blowing stops. This stops early by that much.
    """
    p = plan.params
    if p["to_diameter"] is None:
        raise ValueError("the guided controller needs to_diameter (mm)")
    p_in, T_in = shape.surface(state, CAVITY)
    p_out, _ = shape.surface(state)
    settled = float(state.gas_n[0]) * R_GAS * (T_in.mean() + 273.15) / P_ATM      # its final volume
    to_come = max(settled - shape.volume(p_in), 0.0)
    widest = 2 * (state.x[:, 0].max() + to_come / shape.area(p_out))
    want = np.clip((p["to_diameter"] - widest) / (0.1 * p["to_diameter"]), 0, 1)
    ease = np.clip(4 * (1 - float(state.diag.cavity_gauge[0]) / p["puff"]), 0, 1)
    return Action(breath=want * ease * P_ATM * p["rate"] / (R_GAS * BREATH_K))


# Heat ------------------------------------------------------------------------------------------
def _just(p, seconds, state, glasses):
    return Plan(p, seconds)


def timed_heat(plan, state, q, v, tau, dt):
    """Open loop: in the glory hole for the whole time."""
    return Action(inserted=plan.params["insert"])


def guided_heat(plan, state, q, v, tau, dt):
    """Closed loop: heat until the surface averages `to_temperature`, then flash to keep it there.

    Flashing puts the piece fully in for part of every FLASH seconds. Drawing it back slowly instead
    would leave only the tip in the heat.
    """
    p = plan.params
    if p["to_temperature"] is None:
        raise ValueError("the guided controller needs to_temperature (deg C)")
    x, T = shape.surface(state)
    inside = x[:, 1] < shape.height(state, p["insert"])
    share = (p["to_temperature"] - T[inside].mean()) / 20
    return Action(inserted=p["insert"] if tau % FLASH < share * FLASH else 0.0)


def nothing(plan, state, q, v, tau, dt):
    return Action()


def open_pipe(plan, state, q, v, tau, dt):
    return Action(vent=True)


# Leaving the pipe, and the annealer ---------------------------------------------------------------
KILN_AIR = 10.0     # W/m^2/K, still air in an annealer. PROVISIONAL


def crack(plan, state, q, v, tau, dt):
    """Cut once, at the start. The run does the cutting and stands the piece on its base."""
    return Action() if standing(state) else Action(cut=plan.params["height"])


def kiln(plan, state, q, v, tau, dt):
    """The annealer holds `temperature`, or moves evenly from it to `to_temperature` over the time given."""
    p = plan.params
    end = p["temperature"] if p["to_temperature"] is None else p["to_temperature"]
    T = p["temperature"] + (end - p["temperature"]) * min(1.0, (tau + 0.5 * dt) / plan.seconds)
    return Action(zone=(T, T, KILN_AIR))


_mm = 1e-3
_SIDE = dict(height=Param(0, 1, about="fraction of the way from tip to pipe"),
             to_diameter=Param(1, 500, scale=_mm, about="mm"),
             force=Param(0.01, 200, 10.0, about="N, where the guided controller stops pushing"))

PRIMITIVES = {
    "marver": Primitive(
        "Roll the side against a flat plate.",
        _SIDE | dict(length=Param(12, 300, 30.0, _mm, "mm of plate along the pipe")),
        frozenset({"tool"}), _marver, dict(guided=guided_motion, planned=planned_motion),
        dict(log_viscosity=(2.5, 6.5), load=20.0, wall=0.5)),
    "jack": Primitive(
        "Close the jacks to cut in a neck.",
        _SIDE | dict(blade=Param(2, 20, 6.0, _mm, "mm, thickness of the blade")),
        frozenset({"tool"}), _jack, dict(guided=guided_motion, planned=planned_motion),
        dict(log_viscosity=(3.0, 6.5), load=10.0, wall=0.5)),
    "paddle": Primitive(
        "Flatten the base.",
        dict(press=Param(0.1, 50, scale=_mm, about="mm to push past first touch"),
             force=_SIDE["force"]),
        frozenset({"tool"}), _paddle, dict(guided=guided_motion, planned=planned_motion),
        dict(log_viscosity=(3.0, 6.5), load=10.0, wall=0.5)),
    "blow": Primitive(
        "Blow into the bubble. The pipe stays capped, so the air stays in.",
        dict(to_diameter=Param(1, 500, False, _mm, "mm, at the widest point"),
             air=Param(0.01, 5000, False, 1e-6, "mL at room conditions"),
             rate=Param(0.1, 500, 10.0, 1e-6, "mL/s"),
             puff=Param(0.1, 20, 6.0, 1e3, "kPa, where the guided controller stops blowing")),
        frozenset({"breath"}), _blow, dict(guided=guided_breath, steady=steady_breath),
        dict(log_viscosity=(2.5, 7.0), pressure=10.0, wall=0.5)),
    "reheat": Primitive(
        "Put the tip end in the glory hole.",
        dict(insert=Param(0.05, 2, 1.0, about="fraction of the piece inside, from the tip"),
             to_temperature=Param(100, 1300, False, about="deg C, average of the inserted surface")),
        frozenset({"place"}), _just, dict(timed=timed_heat, guided=guided_heat), {}),
    "wait": Primitive("Keep turning on the bench, or stand on it once off the pipe.", {}, frozenset(), _just,
                      dict(wait=nothing), {}),
    "rest": Primitive(
        "Keep turning on the bench with the pipe open: the bubble holds no pressure as its air cools.",
        {}, frozenset({"breath"}), _just, dict(open=open_pipe), {}),
    "crack off": Primitive(
        "Crack the piece off the pipe at a height. What is left stands on its base, open at the top.",
        dict(height=Param(0.05, 0.98, about="fraction of the way from tip to pipe")),
        frozenset({"cut"}), _just, dict(cut=crack), dict(log_viscosity=(8.0, 31.0))),
    "kiln": Primitive(
        "Stand in the annealer while it holds a temperature or ramps evenly to another.",
        dict(temperature=Param(20, 700, about="deg C"),
             to_temperature=Param(20, 700, False, about="deg C at the end; the same if not given")),
        frozenset({"place"}), _just, dict(timed=kiln), {}),
}


def viscosity_window(glasses, limits):
    """(coldest, hottest) allowed temperatures."""
    lo, hi = limits["log_viscosity"]
    return tuple(float(temperature_at(glasses, 0, v)) for v in (hi, lo))
