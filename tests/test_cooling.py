"""Leaving the pipe and cooling: the cut, the shelf, the annealer and what stress they leave."""
import numpy as np
import pytest

from glass_fem import materials
from glass_fem.control import run, schedule, shape
from glass_fem.mesh import cut
from glass_fem.mesh.remesh import RemeshOptions, crossing, quality
from glass_fem.state import AXIS, BONDED, CAVITY, FREE, PIPE, replace

GATHER = dict(diameter=30, length=46, bubble=10, temperature=980)
OPT = RemeshOptions(h_max=0.003)


def gather(T=980.0):
    return shape.gather(0.030, 0.046, 0.010, T, 0.003)


def glass_volume(s):
    X = s.x[s.tri[:, :3]]
    a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    return float(np.pi * (np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * X[..., 0].mean(1)).sum())


def test_cracking_off_leaves_an_open_vessel_with_the_fields_it_had():
    s = gather()
    s = replace(s, T=900.0 + 2000.0 * s.x[:, 1])              # 900 C at the tip, 992 C at the pipe
    c = cut.crack_off(s, 0.036, OPT)
    assert cut.standing(c) and not cut.standing(s) and not np.any(c.node_tag & PIPE)
    assert set(np.unique(c.edge_tag)) == {BONDED, FREE, CAVITY} and crossing(c) is None and quality(c) > 0.3
    assert np.all(c.x[c.edges[c.edge_tag == BONDED][:, :2], 0] == 0)          # only the axis is not a surface
    assert np.all((c.node_tag[c.x[:, 0] == 0] & AXIS) > 0)
    assert c.x[:, 1].max() == pytest.approx(0.036, abs=1e-12) and c.x[:, 1].min() == pytest.approx(0, abs=1e-9)
    rim = c.x[np.isclose(c.x[:, 1], 0.036)]
    assert rim[:, 0].min() == pytest.approx(0.005, abs=1e-6) and rim[:, 0].max() == pytest.approx(0.015, abs=1e-6)
    # A 10 mm ring of wall went with the pipe; midsides on the round ends make the meshes differ a little.
    gone = np.pi * (0.015**2 - 0.005**2) * 0.010
    assert glass_volume(s) - glass_volume(c) == pytest.approx(gone, rel=0.01)
    assert c.T == pytest.approx(900.0 + 2000.0 * c.x[:, 1], abs=0.5)
    assert float(c.t) == float(s.t) and not c.reservoir.any()
    assert shape.ends(c) == pytest.approx((0.0, 0.036), abs=1e-9)             # the rim stands in for the pipe
    # A cut that misses the piece frees nothing.
    for z in (0.050, -0.001):
        with pytest.raises(ValueError, match="crosses the cut 0 times"):
            cut.crack_off(s, z, OPT)


def test_capped_glass_strains_no_more_in_a_long_step_than_in_a_short_one():
    g = materials.system96()
    cold, hot = np.array([300.0]), np.array([1000.0])
    short, long_ = (float(materials.viscosity(g, np.array([0]), cold, dt)[0]) for dt in (0.1, 60.0))
    assert short == pytest.approx(1e8, rel=1e-3) and long_ == pytest.approx(6e10, rel=1e-3)
    assert float(materials.viscosity(g, np.array([0]), cold, 0.01)[0]) == pytest.approx(short)
    soft = [float(materials.viscosity(g, np.array([0]), hot, dt)[0]) for dt in (0.1, 60.0)]
    assert soft[1] == pytest.approx(soft[0], rel=1e-4) and soft[0] < 1e4


HERE = __import__("os").path.dirname(__file__)
PIECES = __import__("os").path.join(HERE, "..", "pieces")


def test_a_problem_file_may_carry_on_after_another(tmp_path):
    import os
    vase = schedule.load(os.path.join(PIECES, "vase.toml"))
    p = schedule.load(os.path.join(PIECES, "vase_annealed.toml"))
    assert p.gather == vase.gather and [(s.name, s.seconds) for s in p.stages[:5]] == [(s.name, s.seconds) for s in vase.stages]
    assert [s.name for s in p.stages[5:]] == ["stiffen", "soak", "anneal", "cool"]
    assert [t.primitive for t in p.stages[6].tasks] == ["crack off", "kiln"] and p.stages[6].tasks[1].start == 1
    ramp = p.stages[7].tasks[0]
    assert ramp.params == dict(temperature=510, to_temperature=370) and p.stages[6].tasks[1].params["to_temperature"] is None
    goal = p.stages[-1].goal
    assert goal.points is None and goal.stress == pytest.approx(2e6)
    # The file that carries on has no gather of its own, and its stage names must not repeat the other's.
    base = os.path.abspath(os.path.join(PIECES, "vase.toml"))
    step = '[[stage]]\nname = "{}"\n[[stage.step]]\ndo = "wait"\nseconds = 1\n'
    for text, message in ((f'after = "{base}"\n[gather]\ndiameter = 30\n' + step.format("more"), "takes its gather"),
                          (f'after = "{base}"\n' + step.format("shape"), "stage names must differ"),
                          ("after = 3\n" + step.format("more"), "name of a problem file")):
        path = tmp_path / "next.toml"
        path.write_text(text)
        with pytest.raises(schedule.ProblemError, match=message):
            schedule.load(path)
    with pytest.raises(schedule.ProblemError, match="read with load"):
        schedule.parse(dict(after="vase.toml", stage=[dict(name="more", step=[dict(do="wait", seconds=1)])]))
    with pytest.raises(schedule.ProblemError, match="only stress can be judged"):
        schedule.parse(dict(gather=GATHER, stage=[dict(name="x", goal=dict(stress=2, tolerance=1),
                                                        step=[dict(do="wait", seconds=1)])]))


def cooled(*stages, T=540.0):
    p = schedule.parse(dict(gather=GATHER, stage=list(stages)))
    return run.simulate(p, start=gather(T))


CRACK = dict(do="crack off", seconds=1, height=0.75)


def test_a_cracked_off_piece_stands_on_its_base_and_annealing_spares_it_stress():
    slow = cooled(dict(name="soak", step=[CRACK, dict(do="kiln", seconds=600, temperature=510)]),
                  dict(name="cool", goal=dict(stress=3), step=[
                      dict(do="kiln", seconds=3600, temperature=510, to_temperature=30),
                      dict(do="kiln", seconds=1800, temperature=30)]))
    s = slow.stages[-1].state
    assert cut.standing(s) and np.ptp(s.x[:, 1]) == pytest.approx(0.75 * 0.046, abs=5e-5)     # no creep, no slump
    weight = 2500 * 9.81 * glass_volume(s)
    assert slow.log[-1]["load"] == pytest.approx(weight, rel=0.02) and slow.log[-1]["standing"]
    assert not slow.log[0]["standing"] or slow.log[0]["t"] > 0
    assert slow.log[-1]["around"] == 30 and s.T.max() < 50
    assert [q["around"] for q in slow.log if q["stage"] == "soak"][-1] == 510
    assert len(slow.log) < 150                                   # inputs are held for a minute at a time
    assert slow.stages[-1].score <= 1 and shape.tension(s) < 3e6 and not slow.events
    # The same piece left to cool on the bench keeps several times the tension.
    fast = cooled(dict(name="bench", goal=dict(stress=3), step=[CRACK, dict(do="wait", seconds=5400)]))
    q = fast.stages[-1].state
    assert q.T.max() < 50 and shape.tension(q) > 4 * shape.tension(s) and fast.stages[-1].score > 1


def test_nothing_can_be_done_to_a_piece_that_is_off_the_pipe():
    with pytest.raises(ValueError, match="marver: the piece is off the pipe"):
        cooled(dict(name="soak", step=[CRACK]),
               dict(name="again", step=[dict(do="marver", seconds=3, height=0.5, to_diameter=27)]))
    # Hot glass is too soft to crack off: the primitive is outside its limits, and says so.
    r = run.simulate(schedule.parse(dict(gather=GATHER, stage=[dict(name="soak", step=[CRACK])])))
    assert [(b.primitive, b.limit) for b in r.breaches] == [("crack off", "log_viscosity")]


def test_resting_with_the_pipe_open_keeps_the_bubble_at_the_rooms_pressure():
    from glass_fem.state import R_GAS
    stage = lambda do: schedule.parse(dict(gather=GATHER, stage=[dict(name="x", step=[dict(do=do, seconds=2)])]))
    shut, open_ = run.simulate(stage("wait")), run.simulate(stage("rest"))
    assert max(abs(q["gauge"]) for q in open_.log) == 0 and min(abs(q["gauge"]) for q in shut.log) > 1
    s = open_.stages[-1].state
    assert s.gas_n[0] == pytest.approx(101325 * float(s.diag.cavity_volume[0]) / (R_GAS * float(s.gas_T[0])))
    assert s.gas_n[0] != pytest.approx(shut.stages[-1].state.gas_n[0], rel=1e-3)
