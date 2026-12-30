"""The opt-in library of mistakes: its catalog, recipes, edits, norms and the tools that choose from it."""
import os
import shutil
import sys

import numpy as np
import pytest

from glass_fem import materials, mistakes
from glass_fem.control import run, shape
from glass_fem.mistakes import edits
from glass_fem.mistakes.norms import UNIT, in_units, norms
from glass_fem.state import CAVITY, replace, save_snapshot

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "studies"))
GLASSES = materials.system96()


@pytest.fixture(scope="module")
def piece():
    """The nominal gather: thick glass around a small bubble."""
    return mistakes.make("gather too cold", h=0.004)[0]


def test_the_catalog_is_valid_and_within_its_size():
    cat = mistakes.catalog()
    assert 0 < len(cat) <= 100
    assert mistakes.stations() == ["gather", "marver", "first blow", "neck", "reheat", "shape"]
    assert all(mistakes.names(station=s) for s in mistakes.stations())      # something at every station
    assert sum(mistakes.synthetic(n) for n in cat) < 0.25 * len(cat)        # most are made with the tools


def test_every_recipe_is_a_process_the_scheduler_accepts():
    for name in mistakes.catalog():
        gather, stages, parent = mistakes.recipe(name)
        if stages:
            mistakes.problem(gather, stages)
        assert parent is None or parent in mistakes.catalog()


def test_changes_insert_remove_and_set():
    data = dict(gather=dict(diameter=30), stage=[
        dict(name="a", pipe="level", step=[dict(do="wait", seconds=1, extra=2)]), dict(name="b", step=[])])
    out = mistakes._apply(data, [
        {"gather": {"diameter": 34}},
        {"after": "a", "insert": {"name": "pause", "step": []}},
        {"stage": "a", "step": 0, "set": {"seconds": 5}, "unset": ["extra"]},
        {"stage": "a", "set": {"pipe": "down"}},
        {"remove": "b"}])
    assert out["gather"]["diameter"] == 34 and [s["name"] for s in out["stage"]] == ["a", "pause"]
    assert out["stage"][0] == dict(name="a", pipe="down", step=[dict(do="wait", seconds=5)])
    with pytest.raises(ValueError, match="no stage named"):
        mistakes._apply(data, [{"remove": "missing"}])


def test_an_example_built_on_another_starts_where_that_one_ended():
    children = [n for n, e in mistakes.catalog().items() if e.get("builds_on")]
    assert children
    for name in children:
        e = mistakes.catalog()[name]
        parent = mistakes.catalog()[e["builds_on"]]
        _, stages, start = mistakes.recipe(name)
        assert start == e["builds_on"]
        handed = parent.get("until", parent["station"])
        assert handed not in [s["name"] for s in stages]        # nothing is run twice
    with pytest.raises(ValueError, match="pass that example's state"):
        mistakes.make(children[0])


def test_a_band_of_heat_is_local_and_through_heat_keeps_the_mean(piece):
    hot = edits.heat(piece, 150, at=0.4, width=3e-3)
    d = hot.T - piece.T
    assert 140 < d.max() <= 150 and np.mean(d > 15) < 0.5 and d.min() >= 0
    assert np.allclose(edits.heat(piece, -40).T, piece.T - 40)
    slope = edits.heat(piece, 50, gradient=True).T - piece.T
    assert slope.min() == pytest.approx(-50, abs=1) and slope.max() == pytest.approx(50, abs=1)
    skin = edits.through(piece, 50)
    assert edits.volume_mean(skin, skin.T) == pytest.approx(edits.volume_mean(piece, piece.T), abs=1e-6)
    outer = lambda s: shape.surface(s)[1].mean()
    inner = lambda s: shape.surface(s, CAVITY)[1].mean()
    assert outer(skin) - outer(piece) > 30 and inner(skin) - inner(piece) < -30
    assert edits.air(piece, 0.7).gas_n[0] == pytest.approx(0.7 * piece.gas_n[0])
    assert edits.apply(piece, {"heat": {"amount": 150, "at": 0.4, "width": 3}}).T.max() == pytest.approx(hot.T.max())


def test_norms_vanish_for_the_same_piece_and_disagree_about_different_flaws(piece):
    same = in_units(norms(piece, piece, GLASSES))
    assert np.abs(same).max() < 1e-6
    cold = norms(edits.heat(piece, -40), piece, GLASSES)
    spot = norms(edits.heat(piece, -150, at=0.4, width=3e-3), piece, GLASSES)
    assert cold["T mean"] == pytest.approx(-40) and cold["T pattern"] < 1e-6 and cold["T slope"] < 1e-6
    assert cold["outline max"] < 1e-6 and cold["glass"] == pytest.approx(0, abs=1e-9)
    # A narrow cold band: small in the mean, large at its peak and in its slope. Uniform cold: the reverse.
    assert abs(spot["T mean"]) < abs(cold["T mean"]) and spot["T peak"] > 3 * cold["T peak"]
    assert spot["T slope"] > UNIT["T slope"] and spot["stiffness pattern"] > 10 * cold["stiffness pattern"]
    assert cold["stiffness mean"] > UNIT["stiffness mean"]
    less = norms(edits.air(piece, 0.7), piece, GLASSES)
    assert less["air"] == pytest.approx(np.log(0.7)) and less["pressure"] < 0 and less["T rms"] == 0


def test_stiffness_matching_removes_the_pattern_and_keeps_the_level(piece):
    flawed = edits.heat(edits.heat(piece, -40), 50, gradient=True)       # colder all over, and tilted
    before = norms(flawed, piece, GLASSES)
    after = norms(edits.apply(flawed, {"match_stiffness": True}, piece, GLASSES), piece, GLASSES)
    assert before["stiffness pattern"] > 2 * UNIT["stiffness pattern"]
    assert after["stiffness pattern"] < 0.1 * before["stiffness pattern"]
    assert after["stiffness mean"] == pytest.approx(before["stiffness mean"], abs=0.1) and after["T mean"] < -30
    assert after["outline max"] < 1e-6
    with pytest.raises(ValueError, match="needs the nominal piece"):
        edits.apply(flawed, {"match_stiffness": True})


def test_a_gather_mistake_is_made_without_running_anything(piece):
    more = mistakes.make("too much glass", h=0.004)[0]
    n = norms(more, replace(piece, T=piece.T + 50), GLASSES)
    assert n["glass"] > UNIT["glass"] and n["widest"] > 0 and abs(n["T mean"]) < 1e-6
    assert piece.T.mean() == pytest.approx(run.starting_piece(mistakes.problem(
        *mistakes.recipe("gather too cold")[:1], mistakes._piece()["stage"][:1])).T.mean())


def test_loading_needs_the_built_library_and_gives_the_piece_its_twin_and_the_next_goal(piece, tmp_path):
    with pytest.raises(FileNotFoundError, match="studies/mistakes.py build"):
        mistakes.load("gather too cold", tmp_path)
    os.makedirs(tmp_path / "nominal")
    twin = replace(piece, T=piece.T + 50)
    for station in mistakes.stations():
        save_snapshot(tmp_path / "nominal" / (mistakes.slug(station) + ".npz"), twin)
    save_snapshot(tmp_path / "gather_too_cold.npz", piece)
    ex = mistakes.load("gather too cold", tmp_path)
    assert ex.info["station"] == "gather" and [s.name for s in ex.next.stages] == ["marver"]
    assert ex.state.T.mean() == pytest.approx(ex.nominal.T.mean() - 50)
    assert ex.goal.score(ex.nominal) < 0.05 and np.isnan(ex.goal.wall[0]) and np.isfinite(ex.goal.wall[-1])


def test_choosing_keeps_distinct_examples_and_pruning_rewrites_only_the_catalog(tmp_path, monkeypatch):
    import mistakes as study
    names = list(mistakes.catalog())
    first = [n for n in names if mistakes.catalog()[n]["station"] == "gather"][:3]
    other = next(n for n in names if mistakes.catalog()[n]["station"] == "shape")
    V = np.zeros((4, len(UNIT)))
    V[0, 0], V[1, 0], V[2, 3], V[3, 0] = 2.0, 2.4, 3.0, 2.0
    d = study.apart(first + [other], V)
    assert d[0, 1] == pytest.approx(0.4) and d[0, 2] == pytest.approx(3.0) and np.isinf(d[0, 3]) and np.isinf(d[0, 0])

    copy = tmp_path / "catalog.toml"
    shutil.copy(os.path.join(mistakes.HERE, "catalog.toml"), copy)
    monkeypatch.setattr(mistakes, "HERE", str(tmp_path))
    mistakes.catalog.cache_clear()
    try:
        built_on = {e.get("builds_on") for e in mistakes.catalog().values()}
        gone = next(e["pair"] for e in mistakes.catalog().values() if e.get("pair") and e["pair"] not in built_on)
        with pytest.raises(ValueError, match="builds on it"):
            study.write(str(tmp_path), {n: dict(kept=n not in built_on) for n in names})
            study.prune(str(tmp_path))
        study.write(str(tmp_path), {n: dict(kept=n != gone) for n in names})
        (tmp_path / (mistakes.slug(gone) + ".npz")).write_bytes(b"")
        study.prune(str(tmp_path))
        left = mistakes.catalog()
        assert list(left) == [n for n in names if n != gone]
        assert not (tmp_path / (mistakes.slug(gone) + ".npz")).exists() and gone not in study.read(str(tmp_path))
        assert all(e.get("pair") != gone for e in left.values())
        assert copy.read_text().count("# ----") == open(os.path.join(os.path.dirname(mistakes.__file__),
                                                                    "catalog.toml")).read().count("# ----")
    finally:
        monkeypatch.undo()
        mistakes.catalog.cache_clear()
