"""An opt-in library of flawed pieces: common glassblowing mistakes, made in the simulator.

Nothing else in the package depends on this. It exists to test frameworks with: measures of how far
a piece is from where it should be, checks of whether a strategy still applies, controllers and
planners that must recover. Each example is the nominal vase (pieces/vase.toml) with one mistake
made on the way, handed over at a station: the end of one of the vase's stages, or "gather" for the
piece before any of them.

    from glass_fem import mistakes
    mistakes.names(station="first blow")
    ex = mistakes.load("blew with a hot tip")     # needs the built library, see studies/mistakes.py
    ex.state, ex.nominal, ex.next, ex.goal

The catalog (catalog.toml) says, for each example, what the glassblower did wrong and how the
nominal process is changed to do the same. Most mistakes are made by running the changed process.
A few cannot be made by the tools the simulator has (a torch, a wet tool) and are written into the
fields of the piece instead; those are marked `synthetic`. Mistakes that break axial symmetry, such
as a piece that sags off center, are outside what an axisymmetric model can hold.
"""
import copy
import os
import tomllib
from functools import lru_cache
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
PIECE = os.path.join(ROOT, "pieces", "vase.toml")
BUILT = os.path.join(ROOT, "library", "mistakes")
KEYS = {"name", "family", "station", "mistake", "expect", "change", "edit", "until", "builds_on", "pair"}
slug = lambda name: "".join(c if c.isalnum() else "_" for c in name)


class Example(NamedTuple):
    name: str
    info: dict              # its catalog entry
    state: object           # the flawed piece at the hand-over
    nominal: object         # the piece the nominal process hands over at the same station
    next: object            # Problem holding the vase's next stage; None for a finished piece
    goal: object            # Goal with a wall: what the nominal process makes of the nominal piece next
    finished: object        # the nominal finished vase


@lru_cache(maxsize=1)
def _piece():
    with open(PIECE, "rb") as f:
        data = tomllib.load(f)
    for s in data["stage"]:
        s.pop("goal", None)
    return data


def stations():
    """Where a piece can be handed over: before the first stage, then after each one."""
    return ["gather"] + [s["name"] for s in _piece()["stage"]]


@lru_cache(maxsize=1)
def catalog():
    """name -> entry, checked: every recipe must give a problem the scheduler accepts."""
    with open(os.path.join(HERE, "catalog.toml"), "rb") as f:
        entries = tomllib.load(f)["example"]
    out = {}
    for e in entries:
        extra = set(e) - KEYS
        if extra or not {"name", "family", "station", "mistake", "expect"} <= set(e):
            raise ValueError(f"catalog entry {e.get('name')!r}: unknown {sorted(extra)} or a missing field")
        if e["name"] in out or e["station"] not in stations():
            raise ValueError(f"catalog entry {e['name']!r}: repeated name or unknown station")
        out[e["name"]] = e
    for e in out.values():
        for other in (e.get("builds_on"), e.get("pair")):
            if other is not None and other not in out:
                raise ValueError(f"catalog entry {e['name']!r} refers to {other!r}, which is not in the catalog")
    return out


def names(station=None, family=None):
    return [n for n, e in catalog().items()
            if station in (None, e["station"]) and family in (None, e["family"])]


def synthetic(name):
    """Whether any part of the mistake was written into the piece instead of being made by a tool."""
    e = catalog()[name]
    return bool(e.get("edit")) or (e.get("builds_on") is not None and synthetic(e["builds_on"]))


def _apply(data, ops):
    stages = data["stage"]

    def find(name):
        hits = [i for i, s in enumerate(stages) if s["name"] == name]
        if not hits:
            raise ValueError(f"no stage named {name!r}; there are {[s['name'] for s in stages]}")
        return hits[0]
    for op in ops:
        if "gather" in op:
            data["gather"].update(op["gather"])
        elif "insert" in op:
            stages.insert(find(op["before"]) if "before" in op else find(op["after"]) + 1, copy.deepcopy(op["insert"]))
        elif "remove" in op:
            stages.pop(find(op["remove"]))
        else:
            stage = stages[find(op["stage"])]
            if "steps" in op:
                stage["step"] = copy.deepcopy(op["steps"])
            elif "step" in op:
                stage["step"][op["step"]].update(op["set"])
                for key in op.get("unset", []):
                    stage["step"][op["step"]].pop(key)
            else:
                stage.update(op["set"])
    return data


def _ops(name):
    e = catalog()[name]
    return (_ops(e["builds_on"]) if e.get("builds_on") else []) + e.get("change", [])


def recipe(name):
    """(gather, stages to run, start): the changed process from `start` to the hand-over.

    start is the name of the example this one carries on from, or None for a fresh gather.
    """
    e = catalog()[name]
    data = _apply(copy.deepcopy(_piece()), _ops(name))
    order = [s["name"] for s in data["stage"]]
    until, parent = e.get("until", e["station"]), e.get("builds_on")
    first = 0
    if parent is not None:      # carry on from where the earlier example was handed over
        done = catalog()[parent].get("until", catalog()[parent]["station"])
        first = 0 if done == "gather" else order.index(done) + 1
    last = 0 if until == "gather" else order.index(until) + 1
    if last < first:
        raise ValueError(f"{name!r} is handed over before the example it builds on")
    return data["gather"], data["stage"][first:last], parent


def problem(gather, stages):
    from ..control import schedule
    return schedule.parse(dict(gather=gather, stage=stages))


def remaining(station):
    """Problem with the vase's stages after a station, or None after the last."""
    stages = _piece()["stage"][stations().index(station):]
    return problem(_piece()["gather"], copy.deepcopy(stages)) if stages else None


def make(name, start=None, nominal=None, h=0.003, glasses=None):
    """Make an example in the simulator. Returns (state, trouble met on the way).

    start: the built state of the example it builds on, if any. nominal: the nominal piece at its
    station, needed only by the edits that refer to it.
    """
    from ..control import run
    from . import edits
    e = catalog()[name]
    gather, stages, parent = recipe(name)
    if (parent is None) != (start is None):
        raise ValueError(f"{name!r} builds on {parent!r}: pass that example's state as start, and only then")
    state, trouble = start, []
    if not _ops(name) and start is None and nominal is not None:
        state = nominal         # nothing in the process is changed: the mistake is all in the edits
    elif stages:
        res = run.simulate(problem(gather, stages), h=h, glasses=glasses, start=start)
        state = res.stages[-1].state
        trouble = sorted({ev.kind for ev in res.events} | {f"{b.primitive} {b.limit}" for b in res.breaches})
    elif start is None:
        state = run.starting_piece(problem(gather, _piece()["stage"][:1]), h)
    for edit in e.get("edit", []):
        state = edits.apply(state, edit, nominal, glasses)
    return state, trouble


def nominal_states(h=0.003, glasses=None):
    """station -> the nominal piece there, from one run of the unchanged vase."""
    from ..control import run
    p = problem(_piece()["gather"], copy.deepcopy(_piece()["stage"]))
    res = run.simulate(p, h=h, glasses=glasses)
    return dict(zip(stations(), [res.start] + [r.state for r in res.stages]))


def load(name, built=BUILT):
    """An example from the built library (studies/mistakes.py build)."""
    from ..control import shape
    from ..state import load_snapshot
    e = catalog()[name]
    path = os.path.join(built, slug(name) + ".npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name!r} is not built in {built}. Run: uv run python studies/mistakes.py build")
    order = stations()
    at = lambda station: load_snapshot(os.path.join(built, "nominal", slug(station) + ".npz"))
    k = order.index(e["station"])
    after = at(order[k + 1]) if k + 1 < len(order) else None
    nxt = None if after is None else problem(_piece()["gather"], copy.deepcopy(_piece()["stage"][k:k + 1]))
    return Example(name, e, load_snapshot(path), at(e["station"]), nxt,
                   None if after is None else shape.Goal.of(after), at(order[-1]))
