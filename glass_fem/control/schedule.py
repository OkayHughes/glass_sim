"""Problem files: read a TOML description of a piece and check it before anything runs."""
import os
import tomllib
from typing import NamedTuple

import numpy as np

from .primitives import LIMITS, PRIMITIVES
from .shape import Goal


class ProblemError(ValueError):
    pass


class Task(NamedTuple):
    """One use of a primitive within a stage."""
    primitive: str
    controller: str
    start: float            # s after the stage begins
    seconds: float
    params: dict            # SI
    limits: dict


class Stage(NamedTuple):
    name: str
    tasks: tuple
    goal: Goal              # or None
    rpm: float
    pipe: str               # "level", "down" or "up"

    @property
    def seconds(self):
        return max(t.start + t.seconds for t in self.tasks)


class Problem(NamedTuple):
    name: str
    gather: dict            # SI
    stages: tuple


def _number(where, key, value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProblemError(f"{where}: {key} must be a number, not {value!r}")
    if not low <= value <= high:
        raise ProblemError(f"{where}: {key} = {value} is outside {low} to {high}")
    return float(value)


def _known(where, given, allowed):
    extra = sorted(set(given) - set(allowed))
    if extra:
        raise ProblemError(f"{where}: unknown {', '.join(extra)}. Known here: {', '.join(sorted(allowed))}")


def _limits(where, given):
    _known(where + " limits", given, LIMITS)
    out = {}
    for k, v in given.items():
        if k == "log_viscosity":
            if not (isinstance(v, list) and len(v) == 2):
                raise ProblemError(f"{where}: limit log_viscosity needs [lowest, highest]")
            out[k] = tuple(_number(where, k, x, 0, 20) for x in v)
        else:
            out[k] = _number(where, "limit " + k, v, 0, 1e6)
    return out


def _task(where, d, after):
    if "do" not in d:
        raise ProblemError(f"{where}: every step needs do = \"...\"")
    name = d["do"]
    if name not in PRIMITIVES:
        raise ProblemError(f"{where}: unknown primitive {name!r}. Known: {', '.join(PRIMITIVES)}")
    prim, where = PRIMITIVES[name], f"{where}, {name}"
    _known(where, d, {"do", "seconds", "start", "controller", "limits", *prim.params})
    if "seconds" not in d:
        raise ProblemError(f"{where}: seconds is missing")
    controller = d.get("controller", next(iter(prim.controllers)))
    if controller not in prim.controllers:
        raise ProblemError(f"{where}: unknown controller {controller!r}. Known: {', '.join(prim.controllers)}")
    params = {}
    for key, p in prim.params.items():
        value = d.get(key, p.default)
        if value is None:
            raise ProblemError(f"{where}: {key} is missing ({p.about})")
        params[key] = None if value is False and key not in d else \
            _number(where, key, value, p.low, p.high) * p.scale
    return Task(name, controller, _number(where, "start", d.get("start", after), 0, 1e6),
                _number(where, "seconds", d["seconds"], 0.1, 1e6), params,
                prim.regime | _limits(where, d.get("limits", {})))


def _goal(where, d):
    _known(where + " goal", d, {"curve", "tolerance", "wall", "wall_tolerance", "turning_tolerance", "stress"})
    stress = d.get("stress")
    if stress is not None:
        stress = _number(where, "stress", stress, 0.01, 1000) * 1e6
    c = d.get("curve")
    if c is None and stress is not None:
        if set(d) - {"stress"}:
            raise ProblemError(f"{where} goal: without a curve, only stress can be judged")
        return Goal(None, None, stress=stress)
    if not (isinstance(c, list) and len(c) >= 2 and all(isinstance(p, list) and len(p) in (2, 3) for p in c)):
        raise ProblemError(f"{where} goal: curve needs points [mm below the pipe, diameter in mm] "
                           "and optionally a tolerance in mm")
    default = _number(where, "tolerance", d.get("tolerance", 2.0), 0.01, 1000)
    rows = np.array([[_number(where, "curve", v, 0, 5000) for v in p] + [default] * (3 - len(p)) for p in c])
    if (np.diff(rows[:, 0]) < 0).any():
        raise ProblemError(f"{where} goal: list the curve from the pipe to the tip")
    if (np.hypot(np.diff(rows[:, 0]), np.diff(rows[:, 1])) == 0).any() or (rows[:, 2] <= 0).any():
        raise ProblemError(f"{where} goal: repeated points or a zero tolerance")
    wall = d.get("wall")
    if wall is not None:
        if not (isinstance(wall, list) and len(wall) == len(c)):
            raise ProblemError(f"{where} goal: wall needs one thickness in mm for each point of the curve, "
                               "or 0 where the wall is not judged")
        wall = np.array([_number(where, "wall", v, 0, 1000) for v in wall]) * 1e-3
        if not (wall > 0).any():
            raise ProblemError(f"{where} goal: wall is 0 everywhere, so it judges nothing")
        wall = np.where(wall > 0, wall, np.nan)
    turn = d.get("turning_tolerance")
    return Goal(rows[:, :2] * [1e-3, 0.5e-3], rows[:, 2] * 1e-3, wall,
                _number(where, "wall_tolerance", d.get("wall_tolerance", 20), 0.1, 1000) / 100,
                None if turn is None else np.deg2rad(_number(where, "turning_tolerance", turn, 0.01, 180)), stress)


def _check_overlap(where, tasks):
    for i, a in enumerate(tasks):
        for b in tasks[i + 1:]:
            both = PRIMITIVES[a.primitive].uses & PRIMITIVES[b.primitive].uses - {"tool"}
            if both and a.start < b.start + b.seconds and b.start < a.start + a.seconds:
                raise ProblemError(f"{where}: {a.primitive} and {b.primitive} overlap, and both control "
                                   f"the {' and '.join(sorted(both))}")


def parse(data, before=None):
    """before: the Problem that this one carries on from, when the file says `after = "..."`."""
    _known("file", data, {"name", "gather", "stage", "after"})
    if ("after" in data) != (before is not None):
        raise ProblemError("a file that carries on `after` another is read with load(), which reads that one too")
    if before is not None:
        if "gather" in data:
            raise ProblemError("a file that carries on after another takes its gather from that one")
        data = data | {"gather": {k: v * (1 if k == "temperature" else 1e3) for k, v in before.gather.items()}}
    g = data.get("gather", {})
    ranges = dict(diameter=(5, 500), length=(5, 1000), bubble=(1, 400), temperature=(600, 1200))
    _known("gather", g, ranges)
    size = {}
    for key, r in ranges.items():
        if key not in g:
            raise ProblemError(f"gather: {key} is missing")
        size[key] = _number("gather", key, g[key], *r) * (1 if key == "temperature" else 1e-3)
    stages = []
    for i, d in enumerate(data.get("stage", [])):
        name = d.get("name", f"stage {i + 1}")
        where = f"stage {name!r}"
        _known(where, d, {"name", "goal", "step", "rpm", "pipe"})
        tasks, after = [], 0.0
        for s in d.get("step", []):
            tasks.append(_task(where, s, after))
            after = tasks[-1].start + tasks[-1].seconds
        if not tasks:
            raise ProblemError(f"{where}: needs at least one [[stage.step]]")
        _check_overlap(where, tasks)
        pipe = d.get("pipe", "level")
        if pipe not in ("level", "down", "up"):
            raise ProblemError(f"{where}: pipe must be level, down or up")
        stages.append(Stage(name, tuple(tasks), _goal(where, d["goal"]) if "goal" in d else None,
                            _number(where, "rpm", d.get("rpm", 30), 0, 600), pipe))
    if not stages:
        raise ProblemError("the file has no [[stage]]")
    if before is not None:
        stages = list(before.stages) + stages
    if len({s.name for s in stages}) < len(stages):
        raise ProblemError("stage names must differ")
    return Problem(str(data.get("name", "piece")), size, tuple(stages))


def load(path):
    """Read a problem file. With `after = "other.toml"` its stages follow that file's, on that file's gather."""
    with open(path, "rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as err:
            raise ProblemError(f"{path}: {err}") from err
    before = None
    if "after" in data:
        if not isinstance(data["after"], str):
            raise ProblemError(f"{path}: after needs the name of a problem file")
        before = load(os.path.join(os.path.dirname(os.path.abspath(path)), data["after"]))
    return parse(data, before)
