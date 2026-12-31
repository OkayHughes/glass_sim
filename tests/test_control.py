"""Problem files, primitives, controllers and the driver."""
import copy
import os
import tomllib

import numpy as np
import pytest

from glass_fem.control import run, schedule, shape
from glass_fem.control.primitives import PRIMITIVES
from glass_fem.state import CAVITY, R_GAS

VASE = os.path.join(os.path.dirname(__file__), "..", "pieces", "vase.toml")
GATHER = dict(diameter=30, length=46, bubble=10, temperature=980)


def problem(*steps, **stage):
    return schedule.parse(dict(gather=GATHER, stage=[dict(name="only", step=list(steps), **stage)]))


def test_the_vase_file_is_valid_and_in_si():
    p = schedule.load(VASE)
    assert [s.name for s in p.stages] == ["marver", "first blow", "neck", "reheat", "shape"]
    assert p.gather["diameter"] == pytest.approx(0.03)
    jack = p.stages[2].tasks[0]
    assert jack.controller == "guided" and jack.params["to_diameter"] == pytest.approx(0.024)
    assert [t.start for t in p.stages[-1].tasks] == [0, 6]      # one after the other


@pytest.mark.parametrize("change, message", [
    (lambda d: d["stage"][0]["step"][0].update(do="marvel"), "unknown primitive"),
    (lambda d: d["stage"][0]["step"][0].update(diameter=20), "unknown diameter"),
    (lambda d: d["stage"][0]["step"][0].pop("to_diameter"), "to_diameter is missing"),
    (lambda d: d["stage"][0]["step"][0].update(height=1.5), "outside 0 to 1"),
    (lambda d: d["stage"][0]["step"][0].update(controller="magic"), "unknown controller"),
    (lambda d: d["stage"][0]["goal"].update(curve=[[5, 30], [0, 20]]), "from the pipe to the tip"),
    (lambda d: d["stage"][1]["step"].append(dict(do="blow", seconds=2, start=1, air=5)), "overlap"),
    (lambda d: d["stage"][0]["goal"].update(wall=[3, 3]), "one thickness in mm for each point"),
    (lambda d: d["stage"][0]["goal"].update(wall=[0] * 7), "judges nothing"),
    (lambda d: d["gather"].pop("bubble"), "bubble is missing"),
])
def test_mistakes_are_caught_before_running(change, message):
    with open(VASE, "rb") as f:
        data = copy.deepcopy(tomllib.load(f))
    change(data)
    with pytest.raises(schedule.ProblemError, match=message):
        schedule.parse(data)


def test_gather_starts_balanced_with_its_own_air():
    s = run._gather(schedule.load(VASE).gather, 0.003)
    V = shape.volume(shape.surface(s, CAVITY)[0])
    assert V == pytest.approx(np.pi * 0.005**2 * 0.031 + 2 / 3 * np.pi * 0.005**3, rel=0.01)
    assert shape.area(shape.surface(s)[0]) == pytest.approx(2 * np.pi * 0.015 * 0.046, rel=0.01)
    assert s.gas_n[0] * R_GAS * s.gas_T[0] / V == pytest.approx(101325, rel=0.01)


def test_goal_error_is_the_distance_to_the_outer_face():
    s = shape.gather(0.03, 0.046, 0.01, 980.0, 0.003)
    a = np.linspace(0, np.pi / 2, 30)
    exact = np.vstack([[[0, 0.015]], np.column_stack([0.031 + 0.015 * np.sin(a), 0.015 * np.cos(a)])])
    worst, score, _ = shape.Goal(exact, np.full(31, 1e-3)).error(s)
    assert worst < 1e-4 and score < 0.1
    wide = exact + [0, 0.002]
    worst, score, at = shape.Goal(wide, np.linspace(1e-3, 4e-3, 31)).error(s)
    assert worst == pytest.approx(0.002, rel=0.05) and score == pytest.approx(2.0, rel=0.05)
    assert at < 0.032                                           # judged where the tolerance is tight


def test_goal_judges_the_wall_and_the_direction():
    """The gather's wall is 10 mm everywhere: its two caps share a center."""
    s = shape.gather(0.03, 0.046, 0.01, 980.0, 0.003)
    a = np.linspace(0, np.pi / 2, 30)
    exact = np.vstack([[[0, 0.015]], np.column_stack([0.031 + 0.015 * np.sin(a), 0.015 * np.cos(a)])])
    tol = np.full(31, 1e-3)
    g = shape.Goal(exact, tol, wall=np.full(31, 0.010))
    off, score, _ = g.wall_error(s)
    assert off < 0.02 and g.turning(s) < 0.03 and g.score(s) < 0.1
    thin = shape.Goal(exact, tol, wall=np.full(31, 0.008))
    off, score, _ = thin.wall_error(s)
    assert off == pytest.approx(np.log(10 / 8), abs=0.02) and thin.score(s) == pytest.approx(score)
    assert score == pytest.approx(np.log(10 / 8) / 0.2, abs=0.1)
    part = shape.Goal(exact, tol, wall=np.where(np.arange(31) < 3, 0.010, np.nan))      # judged near the pipe only
    assert part.wall_error(s)[0] < 0.02
    tilted = shape.Goal(exact, tol, turning_tolerance=0.01)
    assert tilted.score(s) == pytest.approx(tilted.turning(s) / 0.01) and shape.Goal(exact, tol).score(s) < 0.1


def test_a_goal_file_may_give_the_wall():
    with open(VASE, "rb") as f:
        data = copy.deepcopy(tomllib.load(f))
    data["stage"][0]["goal"].update(wall=[0, 8, 8, 8, 8, 0, 9], wall_tolerance=25, turning_tolerance=5)
    g = schedule.parse(data).stages[0].goal
    assert np.isnan(g.wall[[0, 5]]).all() and g.wall[1] == pytest.approx(0.008)
    assert g.wall_tolerance == pytest.approx(0.25) and g.turning_tolerance == pytest.approx(np.deg2rad(5))


def test_planned_tool_motion_lands_on_its_target():
    """Acceleration inputs, integrated exactly, follow the minimum-jerk push and come back."""
    s = shape.gather(0.03, 0.046, 0.01, 980.0, 0.003)
    p = problem(dict(do="jack", seconds=4, height=0.6, to_diameter=20, controller="planned"))
    x = run._Active(p.stages[0].tasks[0], s, None, 0.0)
    path = []
    for i in range(40):
        a = x.command(x.plan, s, x.q, x.v, 0.1 * i, 0.1)
        x.q, x.v = x.q + 0.1 * x.v + 0.005 * a.accel, x.v + 0.1 * a.accel
        path.append(x.q[0])
    assert min(path) == pytest.approx(x.plan.q1[0], abs=1.5e-4)
    assert path[-1] == pytest.approx(x.plan.q0[0], abs=5e-4)
    assert np.ptp(x.q[1] - x.plan.q0[1]) == 0


def test_guided_jack_reaches_its_diameter_and_leaves():
    r = run.simulate(problem(dict(do="jack", seconds=4, height=0.6, to_diameter=24)))
    s = r.stages[0].state
    assert r.log[-1]["tools"][0][1] > 0.017                      # blades are clear of the glass
    narrow = shape.radius_near(s, r.log[-1]["tools"][0][2], 1e-3)[0]
    assert 2 * narrow == pytest.approx(0.024, abs=0.0015)
    assert not r.events


def test_a_gather_held_pipe_down_is_stopped_as_run_away():
    from glass_fem.step import RunAway
    hang = schedule.parse(dict(gather=GATHER, stage=[dict(name="hang", pipe="down",
                                                          step=[dict(do="wait", seconds=9)])]))
    with pytest.raises(RunAway) as info:
        run.simulate(hang)
    s = info.value.state
    assert 2.0 < float(s.t) < 3.5 and 4.5 < info.value.ratio < 6 and len(s.x) < 2000
    # Two seconds of it is flagged by no one: the piece is long, not gone.
    brief = schedule.parse(dict(gather=GATHER, stage=[dict(name="hang", pipe="down",
                                                           step=[dict(do="wait", seconds=2)])]))
    r = run.simulate(brief)
    longest = 3.0 * (1 - r.monitor.history("runaway")[1].min())       # the margin is 1 - ratio / 3
    assert not r.events and 2.0 < longest < 3.0


@pytest.mark.parametrize("step", [
    dict(do="blow", seconds=2, to_diameter=36), dict(do="blow", seconds=2, controller="steady", air=4)])
def test_blowing_guided_and_steady(step):
    r = run.simulate(problem(step))
    if "to_diameter" in step:
        assert r.log[-1]["widest"] == pytest.approx(0.036, abs=0.002)   # 40 if expansion is ignored
    else:
        gained = r.stages[0].state.gas_n[0] - r.start.gas_n[0]
        assert gained == pytest.approx(101325 * 4e-6 / (R_GAS * 293.15), rel=1e-6)
        assert r.log[-1]["widest"] > 0.031


def test_guided_reheat_flashes_the_whole_piece():
    act = PRIMITIVES["reheat"].controllers["guided"]
    s = shape.gather(0.03, 0.046, 0.01, 890.0, 0.003)
    p = problem(dict(do="reheat", seconds=9, controller="guided", insert=0.7, to_temperature=900))
    x = run._Active(p.stages[0].tasks[0], s, None, 0.0)
    seen = [act(x.plan, s, None, None, 0.1 * i + 0.05, 0.1).inserted for i in range(90)]
    assert set(seen) == {0.0, 0.7} and np.mean(np.array(seen) > 0) == pytest.approx(0.5, abs=0.05)


def test_parallel_steps_and_limits():
    """Blow while the marver holds the side; working cold glass is reported, not stopped."""
    r = run.simulate(problem(
        dict(do="marver", seconds=2, height=0.42, to_diameter=29, length=30,
             limits=dict(log_viscosity=[0, 2.0])),
        dict(do="blow", seconds=1, start=0.5, to_diameter=34)))
    assert r.stages[0].stage.seconds == 2
    both = [e for e in r.log if e["tools"] and e["breath"] > 0]
    assert both
    assert [(b.primitive, b.limit) for b in r.breaches] == [("marver", "log_viscosity")]


def test_a_run_repeats_exactly_and_can_start_from_a_state():
    p = problem(dict(do="wait", seconds=0.5))
    a, b = run.simulate(p), run.simulate(p)
    np.testing.assert_array_equal(a.stages[0].state.x, b.stages[0].state.x)
    c = run.simulate(p, start=a.stages[0].state)
    assert float(c.stages[0].state.t) == pytest.approx(1.0)


def test_every_primitive_declares_a_complete_interface():
    for name, p in PRIMITIVES.items():
        assert p.controllers and p.about, name
        for q in p.params.values():
            assert q.low < q.high and q.about
