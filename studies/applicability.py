"""Which way of stating "this strategy applies to this piece" calls a set of flawed pieces right?

    uv run python studies/applicability.py sample OUT_DIR     # about half an hour; resumes
    uv run python studies/applicability.py analyse OUT_DIR

The strategy is jack then blow (studies/reachable.py) and the goal is the outline it makes from the
nominal bubble at THETA0. Each case is a flawed version of that bubble. Ground truth is the smallest
miss found by searching the three settings with the simulator, with and without a reheat first.

A second experiment tests what the first suggested, on cases chosen beforehand (FRESH). Its goal
also gives the wall, and every score is filed before the simulator's results are read:

    uv run python studies/applicability.py fresh OUT_DIR      # about an hour; reports progress only
    uv run python studies/applicability.py predict OUT_DIR    # scores of the starting pieces
    uv run python studies/applicability.py analyse2 OUT_DIR
"""
import os
import pickle
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reachable as R  # noqa: E402

THETA0 = np.array([0.78, 22.0, 56.0])
BOX = np.array([0.07, 5.0, 6.0])        # half width of the first search box
TOLERANCE = 2e-3
SHOULDER, BELLY = 0.78, 0.35            # fractions of the way from tip to pipe
WORKERS = 7
CASES = {       # name: (how it is made, arguments)
    "nominal": ("heat", dict(amount=0.0)),
    "all 40 cooler": ("heat", dict(amount=-40.0)),
    "all 40 warmer": ("heat", dict(amount=40.0)),
    "tip 50 cooler, pipe end 50 warmer": ("heat", dict(amount=50.0, gradient=True)),
    "first blow too small": ("blow", 40.0),
    "first blow too large": ("blow", 46.0),
    "broad band 40 cooler at shoulder": ("heat", dict(amount=-40.0, at=SHOULDER, width=12e-3)),
    "spot 40 cooler at shoulder": ("heat", dict(amount=-40.0, at=SHOULDER, width=3e-3)),
    "spot 150 colder at shoulder": ("heat", dict(amount=-150.0, at=SHOULDER, width=3e-3)),
    "spot 150 colder on belly": ("heat", dict(amount=-150.0, at=BELLY, width=3e-3)),
    "groove, chilled by the jack": ("jack", True),
    "groove, not chilled": ("jack", False),
}
# The second set, to test what the first suggested. It was chosen, with the goal's wall tolerance,
# before any of it was simulated. "reheat" cases are other cases after a standard reheat.
TIP, MIDDLE, NEAR_PIPE = 0.12, 0.55, 0.92
FRESH = {
    "all 80 cooler": ("heat", dict(amount=-80.0)),
    "all 80 warmer": ("heat", dict(amount=80.0)),
    "tip 25 cooler, pipe end 25 warmer": ("heat", dict(amount=25.0, gradient=True)),
    "tip 50 warmer, pipe end 50 cooler": ("heat", dict(amount=-50.0, gradient=True)),
    "spot 80 colder on belly": ("heat", dict(amount=-80.0, at=BELLY, width=3e-3)),
    "spot 150 hotter on belly": ("heat", dict(amount=150.0, at=BELLY, width=3e-3)),
    "broad band 150 colder on belly": ("heat", dict(amount=-150.0, at=BELLY, width=12e-3)),
    "spot 150 colder near the tip": ("heat", dict(amount=-150.0, at=TIP, width=3e-3)),
    "spot 150 colder between belly and shoulder": ("heat", dict(amount=-150.0, at=MIDDLE, width=3e-3)),
    "spot 150 colder near the pipe": ("heat", dict(amount=-150.0, at=NEAR_PIPE, width=3e-3)),
    "all 40 cooler, spot 80 colder on belly": ("heat", [dict(amount=-40.0),
                                                        dict(amount=-80.0, at=BELLY, width=3e-3)]),
    "first blow much too small": ("blow", 36.0),
    "first blow with the tip 60 hotter": ("uneven", -60.0),
    "first blow with the tip 60 cooler": ("uneven", 60.0),
    "groove on the belly, not chilled": ("jack", (False, BELLY)),
    "reheated: all 80 cooler": ("reheat", "all 80 cooler"),
    "reheated: spot 80 colder on belly": ("reheat", "spot 80 colder on belly"),
    "reheated: spot 150 colder near the tip": ("reheat", "spot 150 colder near the tip"),
}
ALL = CASES | FRESH
WALL_GOAL = 0.2             # log ratio: the goal's tolerance on wall thickness
UNJUDGED = 0.08             # share of the outline next to the pipe where the wall is not judged
slug = lambda name: name.replace(",", "").replace(":", "").replace(" ", "_")


def heat(state, amount, at=None, width=None, gradient=False):
    """Change the temperature everywhere, as a tip-to-pipe gradient, or in a band along the wall."""
    from scipy.spatial import cKDTree

    from glass_fem.control import shape
    from glass_fem.state import replace
    tip, pipe = shape.ends(state)
    if gradient:
        dT = amount * (2 * (state.x[:, 1] - tip) / (pipe - tip) - 1)
    elif at is None:
        dT = np.full(len(state.x), amount)
    else:
        curve = shape.outer_profile(state, 600)
        s = np.linspace(0, np.hypot(*np.diff(curve, axis=0).T).sum(), 600)
        s0 = s[np.argmax(curve[:, 1] >= pipe - shape.height(state, at))]
        _, i = cKDTree(curve).query(np.column_stack([state.x[:, 0], pipe - state.x[:, 1]]))
        dT = amount * np.exp(-0.5 * ((s[i] - s0) / width) ** 2)
    return replace(state, T=state.T + dT)


def vase():
    with open(os.path.join(R.ROOT, "pieces", "vase.toml"), "rb") as f:
        return tomllib.load(f)


def one_stage(*steps):
    from glass_fem.control import schedule
    return schedule.parse(dict(gather=vase()["gather"], stage=[dict(name="one", step=list(steps))]))


def build(out, name):
    """Make the starting piece of one case from the nominal one."""
    from glass_fem import tools as tl
    from glass_fem.control import run, schedule, shape
    from glass_fem.state import load_snapshot, save_snapshot
    kind, arg = ALL[name]
    case = lambda n: os.path.join(out, "cases", slug(n) + ".npz")
    path, data = case(name), vase()
    if kind == "blow":
        data["stage"] = data["stage"][:2]
        data["stage"][1]["step"][0]["to_diameter"] = arg
        state = run.simulate(schedule.parse(data)).stages[-1].state
    elif kind == "uneven":      # a gradient along the gather before its first blow
        first = lambda i: schedule.parse(data | dict(stage=data["stage"][i:i + 1]))
        marvered = run.simulate(first(0)).stages[0].state
        state = run.simulate(first(1), start=heat(marvered, amount=arg, gradient=True)).stages[0].state
    elif kind == "reheat":
        to = float(shape.surface(load_snapshot(case("nominal")))[1].mean())
        p = one_stage(dict(do="reheat", seconds=15, controller="guided", insert=1.0, to_temperature=to))
        state = run.simulate(p, start=load_snapshot(case(arg))).stages[0].state
    else:
        state = load_snapshot(case("nominal"))
        if kind == "heat":
            for change in arg if isinstance(arg, list) else [arg]:
                state = heat(state, **change)
        else:       # a jack that touched the piece and was withdrawn
            chilled, at = arg if isinstance(arg, tuple) else (arg, SHOULDER)
            if not chilled:
                cold = tl.jacks
                tl.jacks = lambda at, **kw: cold(at, **{**kw, "conductance": 0.0})
            here = 2e3 * shape.radius_near(state, shape.height(state, at), 1e-3)[1]
            state = run.simulate(one_stage(dict(do="jack", seconds=3, height=at, to_diameter=here - 6)),
                                 start=state).stages[0].state
    save_snapshot(path, state)
    return name


def reheat(out, name, to):
    """Strategy B: a standard reheat of the whole piece first."""
    from glass_fem.control import run
    from glass_fem.state import load_snapshot, save_snapshot
    base = os.path.join(out, "cases", slug(name))
    p = one_stage(dict(do="reheat", seconds=15, controller="guided", insert=1.0, to_temperature=to))
    save_snapshot(base + "_reheated.npz", run.simulate(p, start=load_snapshot(base + ".npz")).stages[0].state)
    return name


def run_one(out, key, start, theta):
    from glass_fem.control import run, shape
    from glass_fem.state import load_snapshot, save_snapshot
    path, clock = os.path.join(out, "runs", key), time.time()
    r = dict(theta=np.array(theta), profile=None, events=[], breaches=[], error=None)
    try:
        res = run.simulate(R.strategy(theta), start=load_snapshot(start))
        r.update(profile=R.profile(res.stages[0].state),
                 wall=shape.wall_profile(res.stages[0].state, R.POINTS), events=[e.kind for e in res.events],
                 breaches=[f"{b.primitive} {b.limit}" for b in res.breaches],
                 gauge=max(e["gauge"] for e in res.log), load=max(e["load"] for e in res.log))
        save_snapshot(path + ".npz", res.stages[0].state)
    except (RuntimeError, ValueError) as err:
        r["error"] = f"{type(err).__name__}: {err}"
    r["seconds"] = time.time() - clock
    with open(path + ".tmp", "wb") as f:
        pickle.dump(r, f)
    os.replace(path + ".tmp", path + ".pkl")
    return key, r


def load_runs(out, name, strategy, before=10):
    runs = []
    for r in range(1, before):
        for k in range(7):
            path = os.path.join(out, "runs", f"{slug(name)}_{strategy}_{r}_{k}.pkl")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    runs.append(_with_wall(pickle.load(f), path))
    return runs


def _with_wall(run, path):
    """Runs of the first experiment did not record the wall. It is read from their saved state."""
    run["state"] = path[:-4] + ".npz"
    if run["profile"] is not None and "wall" not in run:
        from glass_fem.control import shape
        from glass_fem.state import load_snapshot
        run["wall"] = shape.wall_profile(load_snapshot(run["state"]), R.POINTS)
        with open(path + ".tmp", "wb") as f:
            pickle.dump({k: v for k, v in run.items() if k != "state"}, f)
        os.replace(path + ".tmp", path)
    return run


def misses(goal, profiles, walls):
    """(outline miss in m, wall miss as a log ratio) of results (n, POINTS, 2) and (n, POINTS).

    goal: (outline, wall). The wall is compared where the result is nearest each point of the goal.
    """
    skip = int(UNJUDGED * R.POINTS)
    near = ((goal[0][None, skip:, None] - profiles[:, None]) ** 2).sum(-1).argmin(-1)
    wall = np.abs(np.log(np.take_along_axis(walls, near, 1) / goal[1][skip:])).max(1)
    return R.distance(goal[0], profiles), wall


def combined(goal, profiles, walls):
    """Miss of a goal with a wall, in tolerances: at most 1 if outline and wall are both met."""
    outline, wall = misses(goal, profiles, walls)
    return np.maximum(outline / TOLERANCE, wall / WALL_GOAL)


def score_of(run, score):
    """A run's score under score(profiles, walls); infinite if it failed."""
    if run["profile"] is None or run["events"]:
        return np.inf
    return float(score(run["profile"][None], run["wall"][None])[0])


def goal_of(out):
    """(outline, wall) of the piece the strategy makes from the nominal bubble at THETA0."""
    from glass_fem.control import shape
    from glass_fem.state import load_snapshot
    s = load_snapshot(os.path.join(out, "runs", "target.npz"))
    return R.profile(s), shape.wall_profile(s, R.POINTS)


def miss(run, target):
    """Largest distance from the goal to the result, m; infinite if the run failed."""
    if run["profile"] is None or run["events"]:
        return np.inf
    return float(R.distance(target, run["profile"][None])[0])


def design(out, name, strategy, r, score, seed, width=None):
    """Seven settings for round r: around THETA0 at first, then around the predicted best.

    score(profiles, walls) -> (n,) is what the search minimizes.
    """
    from scipy.interpolate import RBFInterpolator
    from scipy.stats import qmc
    clip = lambda th: np.clip(th, R.LOW, R.HIGH)
    cloud = lambda n, s: 2 * qmc.Sobol(3, seed=seed + s).random(n) - 1
    if r == 1:
        return np.vstack([THETA0, clip(THETA0 + cloud(6, 0) * BOX)])
    prior = load_runs(out, name, strategy, r)
    d = np.array([score_of(p, score) for p in prior])
    best = prior[int(d.argmin())]["theta"] if np.isfinite(d).any() else THETA0
    width = BOX / 2 ** (r - 2) if width is None else width
    if np.isfinite(d).sum() >= 5:
        unit = lambda th: (np.atleast_2d(th) - R.LOW) / (R.HIGH - R.LOW)
        th = np.array([p["theta"] for p in prior])
        ok = np.isfinite(d) & np.isin(np.arange(len(d)), np.unique(th.round(9), axis=0, return_index=True)[1])
        f = RBFInterpolator(unit(th[ok]),
                            np.array([np.concatenate([p["profile"].ravel(), np.log(p["wall"])])
                                      for p, k in zip(prior, ok) if k]), kernel="linear")
        cand = clip(best + cloud(2048, 1) * width)
        y = np.array_split(f(unit(cand)), 16)
        best = cand[np.concatenate([score(c[:, :2 * R.POINTS].reshape(-1, R.POINTS, 2),
                                          np.exp(c[:, 2 * R.POINTS:])) for c in y]).argmin()]
    return np.vstack([best, clip(best + cloud(6, 2) * width / 2)])


def search(out, pool, names, strategy, score, rounds=(1, 2, 3), widths=None, unit="mm", quiet=False):
    """Rounds of seven runs per case. quiet: report progress but not results, so that scores of
    the starting pieces can be fixed before anyone has seen how the pieces turned out."""
    for i, r in enumerate(rounds):
        jobs = []
        for name in names:
            start = os.path.join(out, "cases", slug(name) + ("" if strategy == "A" else "_reheated") + ".npz")
            for k, th in enumerate(design(out, name, strategy, r, score, 100 * list(ALL).index(name) + 10 * r,
                                          None if widths is None else widths[i])):
                key = f"{slug(name)}_{strategy}_{r}_{k}"
                if not os.path.exists(os.path.join(out, "runs", key + ".pkl")):
                    jobs.append(pool.submit(run_one, out, key, start, th))
        for j in as_completed(jobs):
            j.result()
        if quiet:
            print(f"{strategy} round {r}: {len(names)} cases done, {len(jobs)} new runs", flush=True)
            continue
        for name in names:
            d = [score_of(p, score) for p in load_runs(out, name, strategy, r + 1)]
            print(f"{strategy} round {r} {name:36s} best miss {min(d):6.2f} {unit}, "
                  f"{sum(np.isinf(d))} of {len(d)} failed", flush=True)


def best_miss(out, name, strategy, target):
    runs = load_runs(out, name, strategy)
    d = [miss(p, target) for p in runs]
    return (min(d), runs[int(np.argmin(d))]) if runs else (np.nan, None)


# Candidates ------------------------------------------------------------------------------------
# Every tolerance below was fixed before the ground truth was looked at. None was tuned to it.
POSITION, TEMPERATURE, WALL = 2e-3, 40.0, 0.15          # m, K, log ratio: "a visible error"
FOOTPRINT = 10e-3                                       # m: broader than this counts as smooth
BROAD, SHARP = 3.0, 0.5                                 # tolerance multipliers by scale
PUFF, FORCE = 6e3, 10.0                                 # Pa, N: the primitives' default limits
LATER = "stiffness pattern"
DRIVE = "drivable flow"                 # built on the first set, then fixed before the second was seen
CURVE = "transport of curvature"        # the owner's suggestion, also added after the first results
CANDIDATES = ["limits on named quantities", "largest deviation", "plain transport (average deviation)",
              "tolerance by scale", "slowest ring", "viscous transport"]


def candidates(state, nominal, target, glasses, used=None):
    """Scores of one starting piece, from the piece alone. Larger means less applicable.

    used: the nominal run's loads (nominal_use), needed for the drivable-flow score.
    """
    from glass_fem.control import shape
    from glass_fem.control.transport import chain, goal_curve, viscous_work
    from glass_fem.materials import log10_viscosity
    from glass_fem.state import CAVITY
    c, n, t = (chain(s, glasses) for s in (state, nominal, target))
    depth = lambda s, ch: np.column_stack([ch.x[:, 0], shape.ends(s)[1] - ch.x[:, 1]])
    d = np.column_stack([np.hypot(*(depth(state, c) - depth(nominal, n)).T) / POSITION,
                         (c.T - n.T) / TEMPERATURE, np.log(c.thickness / n.thickness) / WALL])
    out = {}
    # 1. Today's regime of validity, read before starting: surface viscosity inside each window.
    p, T = shape.surface(state)
    lv = np.asarray(log10_viscosity(glasses, 0, T))
    band = (p[:, 1] > shape.height(state, R.LOW[0])) & (p[:, 1] < shape.height(state, R.HIGH[0]))
    out[CANDIDATES[0]] = max(lv[band].max() - 6.5, lv.max() - 7.0, 3.0 - lv[band].min(), 2.5 - lv.min())
    # 2 and 3. Distance from the nominal piece at matched glass, worst point and average.
    out[CANDIDATES[1]] = np.abs(d).max()
    out[CANDIDATES[2]] = np.sqrt((d[:, :2] ** 2).sum(1).mean())
    # 4. The same differences split by scale: loose for the smooth part, tight for the rest.
    s = np.cumsum(n.length) - 0.5 * n.length
    G = np.exp(-0.5 * ((s[:, None] - s[None]) / FOOTPRINT) ** 2) * n.length
    smooth = (G / G.sum(1, keepdims=True)) @ d
    out[CANDIDATES[3]] = max(np.abs(smooth).max() / BROAD, np.abs(d - smooth).max() / SHARP)
    # 5 and 6. Work to reach the goal: the worst ring at matched glass, and the least total.
    matched = viscous_work(c, goal_curve(t), length=t.length)
    slow = lambda w, ch: (ch.viscosity * np.sqrt((w.strain**2).sum(1) + w.strain.prod(1))).max()
    out[CANDIDATES[4]] = slow(matched, c) / slow(viscous_work(n, goal_curve(t), length=t.length), n)
    free = viscous_work(c, goal_curve(t))
    out[CANDIDATES[5]] = free.total
    cavity = lambda q: shape.volume(shape.surface(q, CAVITY)[0])
    stroke = shape.radius_near(state, shape.height(state, THETA0[0]), 1e-3)[1] - 0.5e-3 * THETA0[1]
    out["work available, J"] = PUFF * (cavity(target) - cavity(state)) + FORCE * max(stroke, 0)
    out["matched work"] = matched.total
    # Added after seeing the results, so not a fair contestant. Pressure and time make up for a
    # piece that is stiffer all over, so only the pattern of stiffness (viscosity times wall) along
    # the piece is compared with the nominal one.
    q = np.log(c.viscosity * c.thickness / (n.viscosity * n.thickness))
    out[LATER] = np.sqrt(np.mean((q - np.median(q)) ** 2))
    out[CURVE] = np.abs(turning(state) - turning(nominal)).mean()
    if used is not None:
        goal = R.profile(target), shape.wall_profile(target, R.POINTS)
        out[DRIVE], out["share of load"], out["jack height"] = drivable(state, nominal, goal, glasses, used)
    out["rings"] = (np.cumsum(c.length) - 0.5 * c.length, free.rings, c)
    return out


# Drivable flow --------------------------------------------------------------------------------
HEIGHTS = np.array([0.66, 0.70, 0.74, 0.78, 0.82, 0.86, 0.90])     # where the jack may go
ACTS = 4.0                  # s over which the bubble's air answers a push
JACK_TIME, BLOW_TIME = 0.85 * 5.0, 5.0      # s for which each tool may act


def _least(score, top, rounds=5, n=25):
    """Smallest score(a) over the box 0 <= a <= top, for two loads, by repeated grids."""
    lo, hi = np.zeros(2), np.asarray(top, float)
    for _ in range(rounds):
        a = np.stack(np.meshgrid(*(np.linspace(l, h, n) for l, h in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 2)
        v = score(a)
        best, width = a[v.argmin()], (hi - lo) / (n - 1)
        lo, hi = np.maximum(best - 2 * width, 0), np.minimum(best + 2 * width, top)
    return float(v.min()), best


def tool_effects(state, glasses):
    from glass_fem.control import drive, shape
    z = [shape.height(state, h) for h in HEIGHTS]
    return drive.effects(state, drive.responses(state, glasses, z, ACTS), R.POINTS)


def drivable(state, nominal, goal, glasses, used):
    """Miss of the goal, in tolerances, by the nearest piece the tools can drive this one to.

    The tools' effects are linear responses of the starting piece, so this is a first-order
    estimate of the strategy's reachable set from it. The same estimate for the nominal piece is
    wrong by a known amount, because that piece is known to reach the goal, and the error is
    carried over. used: (Pa.s of air, N.s of jack) in the nominal run, which with the primitives'
    limits says how much more load a stiffer piece can be given.
    Returns (miss, share of the available load used, jack height).
    """
    from glass_fem.control import shape
    P, W = R.profile, lambda s: np.log(shape.wall_profile(s, R.POINTS))
    e0, e1 = tool_effects(nominal, glasses), tool_effects(state, glasses)
    k0 = 1 + int(np.argmin(np.abs(HEIGHTS - THETA0[0])))

    def reach(piece, e, k, a, fix=(0.0, 0.0)):
        p = P(piece) + fix[0] + np.einsum("ni,ijk->njk", a, e.outline[[0, k]])
        return p, np.exp(W(piece) + fix[1] + a @ e.wall[[0, k]])
    far = 0.03 / np.abs(e0.outline[[0, k0]]).max(axis=(1, 2))      # loads that would move 30 mm
    _, A = _least(lambda a: combined(goal, *reach(nominal, e0, k0, a)), far)
    p, w = reach(nominal, e0, k0, A[None])
    fix = goal[0] - p[0], np.log(goal[1] / w[0])
    top = A * np.array([PUFF * BLOW_TIME, FORCE * JACK_TIME]) / np.asarray(used)
    tries = [_least(lambda a: combined(goal, *reach(state, e1, k, a, fix)), top) + (HEIGHTS[k - 1],)
             for k in range(1, len(HEIGHTS) + 1)]
    miss, a, h = min(tries, key=lambda t: t[0])
    return miss, float((a / top).max()), h


def nominal_use(out):
    """(Pa.s of air while blowing, N.s of jack) in the nominal run, which is repeated to read them."""
    from glass_fem.control import run
    from glass_fem.state import load_snapshot
    path = os.path.join(out, "runs", "target_log.pkl")
    if not os.path.exists(path):
        res = run.simulate(R.strategy(THETA0), start=load_snapshot(os.path.join(out, "cases", "nominal.npz")))
        with open(path, "wb") as f:
            pickle.dump([{k: e[k] for k in ("t", "gauge", "load", "breath")} for e in res.log], f)
    with open(path, "rb") as f:
        t, gauge, load = np.array([[e["t"], e["gauge"], e["load"]] for e in pickle.load(f)]).T
    dt = np.diff(t, prepend=2 * t[0] - t[1])
    jack = t - t[0] + dt[0] <= 5.0 + 1e-9
    return float((gauge * dt)[~jack].sum()), float((load * dt)[jack].sum())


def pieces(out):
    """name -> (file of the starting piece, case and strategy its runs are filed under, which set)."""
    case = lambda n, tail="": os.path.join(out, "cases", slug(n) + tail + ".npz")
    found = {n: (case(n), n, "A", "first") for n in CASES}
    found |= {"reheated: " + n: (case(n, "_reheated"), n, "B", "first") for n in CASES
              if os.path.exists(case(n, "_reheated"))}
    return found | {n: (case(n), n, "A", "second") for n in FRESH if os.path.exists(case(n))}


def predict(out):
    """Score every starting piece and file the scores, before the second set's results are read."""
    import hashlib
    from glass_fem import materials
    from glass_fem.state import load_snapshot
    glasses, used = materials.system96(), nominal_use(out)
    nominal = load_snapshot(os.path.join(out, "cases", "nominal.npz"))
    target = load_snapshot(os.path.join(out, "runs", "target.npz"))
    scores = {}
    for name, (path, *_) in pieces(out).items():
        c = candidates(load_snapshot(path), nominal, target, glasses, used)
        scores[name] = {k: float(v) for k, v in c.items() if k != "rings"}
        print(f"{name:44s}" + "".join(f"{scores[name][k]:9.3g}" for k in CANDIDATES + [LATER, CURVE, DRIVE]), flush=True)
    path = os.path.join(out, "scores.pkl")
    with open(path, "wb") as f:
        pickle.dump(scores, f)
    with open(path, "rb") as f:
        print("filed", path, "sha256", hashlib.sha256(f.read()).hexdigest(), time.strftime("%Y-%m-%d %H:%M:%S"))


def turning(state, n=300):
    """Direction of the outer face against the share of its length, rad (see shape.direction)."""
    from glass_fem.control import shape
    return shape.direction(shape.outer_profile(state, n))


def judge(scores, missed):
    """(rank correlation with the miss, cases misjudged at the best possible threshold)."""
    from scipy.stats import spearmanr
    scores, missed = np.asarray(scores), np.asarray(missed)
    rho = spearmanr(scores, np.where(np.isfinite(missed), missed, 1.0)).statistic
    bad = missed > TOLERANCE
    cuts = np.concatenate([[-np.inf], np.sort(scores)])
    return rho, min(int(((scores > c) != bad).sum()) for c in cuts)


def analyse(out):
    from glass_fem import materials
    from glass_fem.control.transport import chain
    from glass_fem.state import load_snapshot
    glasses = materials.system96()
    case = lambda name: load_snapshot(os.path.join(out, "cases", slug(name) + ".npz"))
    with open(os.path.join(out, "runs", "target.pkl"), "rb") as f:
        target = pickle.load(f)["profile"]
    goal_state, nominal = load_snapshot(os.path.join(out, "runs", "target.npz")), case("nominal")
    rows = {}
    for name in CASES:
        a, ra = best_miss(out, name, "A", target)
        b, rb = best_miss(out, name, "B", target)
        rows[name] = dict(A=a, B=b, runA=ra, runB=rb, **candidates(case(name), nominal, goal_state, glasses))
        failed = sum(np.isinf(miss(p, target)) for p in load_runs(out, name, "A"))
        t_chain = chain(goal_state, glasses)
        for k in "AB":          # wall against the target piece at matched glass, away from the two ends
            run = rows[name]["run" + k]
            if run:
                h = chain(load_snapshot(run["state"]), glasses).thickness
                rows[name]["wall" + k] = np.abs(np.log(h / t_chain.thickness))[5:-5].max()
                rows[name]["turn" + k] = np.abs(turning(load_snapshot(run["state"])) - turning(goal_state)).mean()
        print(f"{name:36s} miss {1e3 * a:6.2f} mm" + (f", after a reheat {1e3 * b:6.2f} mm" if rb else " " * 25)
              + f" | wall off by up to {rows[name]['wallA']:4.0%}" + (f" ({rows[name]['wallB']:4.0%})" if rb else " " * 7)
              + f" | settings {np.round(ra['theta'], 2)} peak {ra.get('gauge', 0) / 1e3:.1f} kPa "
                f"{ra.get('load', 0):.1f} N, {failed} runs failed, {sorted(set(ra['breaches']))}")
    missed = [rows[n]["A"] for n in CASES]
    print(f"\n{'':36s}" + "".join(f"{c[:17]:>19s}" for c in CANDIDATES))
    for name in CASES:
        print(f"{name:36s}" + "".join(f"{rows[name][c]:19.3g}" for c in CANDIDATES)
              + f"   {'ok' if rows[name]['A'] <= TOLERANCE else 'MISSED'}")
    for label, f in (("rank correlation", lambda j: f"{j[0]:19.2f}"), ("misjudged, best cut", lambda j: f"{j[1]:19d}")):
        print(f"{label:36s}" + "".join(f(judge([rows[n][c] for n in CASES], missed)) for c in CANDIDATES))
    nom = rows["nominal"]
    from scipy.stats import spearmanr
    wall = [rows[n]["wallA"] for n in CASES]
    print(f"{'rank correlation with wall error':36s}"
          + "".join(f"{spearmanr([rows[n][c] for n in CASES], wall).statistic:19.2f}" for c in CANDIDATES))
    for c in (LATER, CURVE):
        s = [rows[n][c] for n in CASES]
        print(f"added afterwards, {c}: rank correlation with miss {judge(s, missed)[0]:.2f}, {judge(s, missed)[1]} "
              f"misjudged, with wall error {spearmanr(s, wall).statistic:.2f}: " + ", ".join(f"{v:.2f}" for v in s))
    print("curvature transport between each best result and the goal, rad: "
          + ", ".join(f"{rows[n]['turnA']:.3f}" for n in CASES))
    turn = [rows[n]["turnA"] for n in CASES]
    print(f"  its rank correlation with the miss in mm {spearmanr(turn, missed).statistic:.2f}, "
          f"with wall error {spearmanr(turn, wall).statistic:.2f}")
    nom = rows["nominal"]
    print("\nviscous transport as a time: least seconds = work / work available (the strategy has 10 s)")
    for name in CASES:
        r_ = rows[name]
        s, w, c = r_["rings"]
        print(f"{name:36s} {r_[CANDIDATES[5]] / r_['work available, J']:6.2f} s; {r_[CANDIDATES[5]] / nom[CANDIDATES[5]]:6.2f} x nominal;"
              f" matched glass {r_['matched work'] / nom['matched work']:8.2f} x; "
              f"most work {1e3 * s[w.argmax()]:.0f} mm along the wall ({w.max() / w.sum():.0%} in one ring)")
    return rows


def sample(out):
    from glass_fem.control import run, schedule, shape
    from glass_fem.state import load_snapshot, save_snapshot
    for d in ("cases", "runs"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    case = lambda name, tail="": os.path.join(out, "cases", slug(name) + tail + ".npz")
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    if not os.path.exists(case("nominal")):
        p = schedule.load(os.path.join(R.ROOT, "pieces", "vase.toml"))
        save_snapshot(case("nominal"), run.simulate(p._replace(stages=p.stages[:2])).stages[-1].state)
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(build, out, n) for n in CASES if not os.path.exists(case(n))]
        if not os.path.exists(os.path.join(out, "runs", "target.pkl")):
            jobs.append(pool.submit(run_one, out, "target", case("nominal"), THETA0))
        for j in as_completed(jobs):
            print("made", j.result() if isinstance(j.result(), str) else "target", flush=True)
        with open(os.path.join(out, "runs", "target.pkl"), "rb") as f:
            target = pickle.load(f)["profile"]
        outline = lambda P, W: 1e3 * R.distance(target, P)
        search(out, pool, list(CASES), "A", outline)
        # A reheat is tried where the plain strategy failed, and on the nominal piece as a control.
        again = ["nominal"] + [n for n in CASES if not best_miss(out, n, "A", target)[0] <= TOLERANCE]
        to = float(shape.surface(load_snapshot(case("nominal")))[1].mean())
        for j in as_completed([pool.submit(reheat, out, n, to) for n in again
                               if not os.path.exists(case(n, "_reheated"))]):
            print("reheated", j.result(), flush=True)
        search(out, pool, again, "B", outline)


# The second experiment --------------------------------------------------------------------------
MEASURES = CANDIDATES + [LATER, DRIVE]


def learn_cut(scores, bad):
    """The cut on a score that misjudges the fewest cases; the middle one if several tie."""
    scores, bad = np.asarray(scores, float), np.asarray(bad)
    u = np.unique(scores)
    cuts = np.concatenate([[-np.inf], 0.5 * (u[1:] + u[:-1]), [np.inf]])
    wrong = np.array([((scores > c) != bad).sum() for c in cuts])
    tied = cuts[wrong == wrong.min()]
    return float(tied[len(tied) // 2])


def analyse2(out):
    """Compare the filed scores with what the simulator found, for the goal with a wall.

    Cuts are learned on the first set and applied to the second. The drivable-flow score also has
    a cut that needs no learning: it is a predicted miss, so 1 is the tolerance.
    """
    from scipy.stats import spearmanr

    from glass_fem.state import load_snapshot
    goal = goal_of(out)
    score = lambda P, W: combined(goal, P, W)
    target = load_snapshot(os.path.join(out, "runs", "target.npz"))
    with open(os.path.join(out, "scores.pkl"), "rb") as f:
        filed = pickle.load(f)
    rows = {}
    for name, (path, case, strategy, which) in pieces(out).items():
        runs = load_runs(out, case, strategy)
        d = np.array([score_of(r, score) for r in runs])
        clean = np.array([v if not r["breaches"] else np.inf for v, r in zip(d, runs)])
        best = runs[int(d.argmin())]
        o, w = misses(goal, best["profile"][None], best["wall"][None])
        rows[name] = dict(filed[name], set=which, truth=float(d.min()), within_limits=float(clean.min()),
                          outline=float(o[0]), wall=float(w[0]), runs=len(runs), failed=int(np.isinf(d).sum()),
                          theta=best["theta"], breaches=sorted(set(best["breaches"])),
                          turn=float(np.abs(turning(load_snapshot(best["state"])) - turning(target)).mean()))
    for which in ("first", "second"):
        print(f"\n{which} set{'':35s}  miss  outline  wall  direction  runs  failed | drivable flow, "
              "share of load | breaches of the best run; best with none")
        for name, r in rows.items():
            if r["set"] == which:
                print(f"{name:44s} {r['truth']:5.2f} {1e3 * r['outline']:6.2f} mm {r['wall']:4.0%} "
                      f"{np.rad2deg(r['turn']):6.1f} deg {r['runs']:5d} {r['failed']:6d} | {r[DRIVE]:5.2f} "
                      f"{r['share of load']:5.2f} | {', '.join(r['breaches']) or '-'}; {r['within_limits']:.2f}")
    sets = {w: [n for n, r in rows.items() if r["set"] == w] for w in ("first", "second")}
    col = lambda names, key: np.array([rows[n][key] for n in names], float)
    summary = {}
    print(f"\n{'':30s}{'rank agreement':>22s}{'cut from':>12s}{'misjudged':>18s}")
    print(f"{'':30s}{'first':>11s}{'second':>11s}{'first set':>12s}{'first':>9s}{'second':>9s}")
    for m in MEASURES + [CURVE]:
        cut = learn_cut(col(sets["first"], m), col(sets["first"], "truth") > 1)
        rho = {w: spearmanr(col(sets[w], m), col(sets[w], "truth")).statistic for w in sets}
        wrong = {w: int(((col(sets[w], m) > cut) != (col(sets[w], "truth") > 1)).sum()) for w in sets}
        rng, a, t = np.random.default_rng(0), col(sets["second"], m), col(sets["second"], "truth")
        again = [spearmanr(a[i], t[i]).statistic for i in rng.integers(0, len(a), (2000, len(a)))]
        summary[m] = dict(rho=rho, cut=cut, wrong=wrong, interval=np.nanpercentile(again, [5, 95]))
        print(f"{m:36s}{rho['first']:5.2f}{rho['second']:11.2f}{cut:12.3g}"
              f"{wrong['first']:6d} of {len(sets['first'])}{wrong['second']:6d} of {len(sets['second'])}"
              "   90% interval on the second set {:.2f} to {:.2f}".format(*summary[m]["interval"]))
    natural = {w: int(((col(sets[w], DRIVE) > 1) != (col(sets[w], "truth") > 1)).sum()) for w in sets}
    summary[DRIVE]["natural"] = natural
    print(f"{DRIVE + ', cut at 1':30s}{'':34s}{natural['first']:6d} of {len(sets['first'])}"
          f"{natural['second']:6d} of {len(sets['second'])}")
    for w in sets:
        err = np.abs(col(sets[w], DRIVE) - col(sets[w], "truth"))
        print(f"{w} set: {int((col(sets[w], 'truth') > 1).sum())} of {len(sets[w])} missed the goal; drivable flow "
              f"is off by {np.median(err):.2f} tolerances at the median, {err.max():.2f} at most")
    return rows, summary, sets


def figure2(rows, summary, sets, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue, orange = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": grid})
    names = sets["second"]
    number = {n: i + 1 for i, n in enumerate(names)}
    cap = 6.0
    clip = lambda v: np.minimum(v, cap)
    hue = lambda n: orange if rows[n]["truth"] > 1 else blue
    mark = lambda **kw: plt.Line2D([], [], marker="o", ls="none", **kw)
    fig = plt.figure(figsize=(17, 6.8))
    grid_ = fig.add_gridspec(1, 5, width_ratios=(1.25, 0.2, 1, 0.62, 0.8), left=0.195, right=0.985, top=0.9,
                             bottom=0.2, wspace=0)
    below = dict(loc="upper center", frameon=False, fontsize=8)

    ax = fig.add_subplot(grid_[0])
    y = np.arange(len(names))[::-1]
    ax.barh(y, [clip(rows[n]["truth"]) for n in names], color=[hue(n) for n in names], height=0.55)
    ax.plot([clip(rows[n][DRIVE]) for n in names], y, "D", color=ink, ms=5, ls="none", clip_on=False)
    ax.plot([1, 1], [-0.6, len(names) - 0.4], color=soft, lw=0.8, ls="--")
    for yy, n in zip(y, names):
        r = rows[n]
        ax.text(cap * 1.04, yy, f"{1e3 * r['outline']:.1f} mm, x{np.exp(r['wall']):.2f}", va="center", fontsize=8)
        if r["truth"] > cap:
            ax.text(cap * 0.86, yy, f"{r['truth']:.1f}", va="center", ha="right", fontsize=7, color="white")
    ax.text(cap * 1.04, len(names) - 0.3, "outline off by,\nwall by a factor of", fontsize=8, color=soft, va="bottom")
    ax.set_yticks(y, [f"{n}  {number[n]}" for n in names])
    ax.set_xticks(np.arange(0, cap + 1))
    ax.set_xlabel("best miss found by the simulator, in tolerances\n(1 is 2 mm of outline or 20% of wall)", x=0.36)
    ax.set(xlim=(0, cap * 1.42), ylim=(-0.6, len(names) + 0.9))
    ax.set_title("The second set, chosen before any of it was simulated", fontsize=10, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(handles=[plt.Line2D([], [], marker="D", ls="none", color=ink, ms=5,
                                  label="predicted from the starting piece alone (drivable flow)"),
                       plt.Line2D([], [], color=soft, lw=0.8, ls="--", label="tolerance")],
              bbox_to_anchor=(0.36, -0.15), ncols=2, **below)

    ax = fig.add_subplot(grid_[2])
    top = cap * 1.04
    ax.plot([0, cap], [0, cap], color=grid, lw=1, zorder=1)
    ax.axhline(1, color=soft, lw=0.8, ls="--")
    ax.axvline(1, color=soft, lw=0.8, ls="--")
    for which, face in (("first", "white"), ("second", None)):
        for n in sets[which]:
            ax.scatter(clip(rows[n][DRIVE]), clip(rows[n]["truth"]), s=34, zorder=3, linewidth=1.2,
                       facecolor=face or hue(n), edgecolor=hue(n) if face else "white", clip_on=False)
            if which == "second":
                ax.annotate(str(number[n]), (clip(rows[n][DRIVE]), clip(rows[n]["truth"])), (4, 3),
                            textcoords="offset points", fontsize=7, color=soft)
    d = summary[DRIVE]
    ticks = np.arange(0, cap + 1)
    ax.set(xlim=(0, top), ylim=(0, top), aspect="equal", xlabel="predicted miss, in tolerances",
           ylabel="best miss found by the simulator, in tolerances")
    ax.set_xticks(ticks, [f"{t:.0f}" for t in ticks[:-1]] + [f"{cap:.0f}+"])
    ax.set_yticks(ticks, [f"{t:.0f}" for t in ticks[:-1]] + [f"{cap:.0f}+"])
    ax.set_title(f"Drivable flow against the simulator\nrank agreement {d['rho']['first']:.2f} (first set), "
                 f"{d['rho']['second']:.2f} (second);\nwrong side of the tolerance: "
                 f"{d['natural']['second']} of {len(sets['second'])} new cases", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[mark(color=blue, label="within tolerance"), mark(color=orange, label="goal missed"),
                       mark(markerfacecolor="white", markeredgecolor=soft, label="first set (used to build it)"),
                       mark(color=soft, label="second set")],
              bbox_to_anchor=(0.5, -0.12), ncols=2, **below)

    ax = fig.add_subplot(grid_[4])
    order = sorted(MEASURES, key=lambda m: summary[m]["rho"]["second"])
    for k, m in enumerate(order):
        r = summary[m]["rho"]
        ax.plot(summary[m]["interval"], [k, k], color=ink, lw=1.2, zorder=2)
        ax.scatter(r["first"], k + 0.22, s=30, facecolor="white", edgecolor=soft, linewidth=1.2, zorder=3)
        ax.scatter(r["second"], k, s=34, color=ink, zorder=3)
    ax.axvline(0, color=grid, lw=1)
    ax.set_yticks(np.arange(len(order)), order)
    ax.set(xlim=(-0.5, 1.02), ylim=(-0.6, len(order) - 0.4), xlabel="rank agreement with the simulator's miss")
    ax.set_title("Every score, on cases it had not seen", fontsize=10, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.legend(handles=[mark(color=ink, label="second set"),
                       plt.Line2D([], [], color=ink, lw=1.2, label="its 90% interval (resampled cases)"),
                       mark(markerfacecolor="white", markeredgecolor=soft, label="first set")],
              bbox_to_anchor=(0.4, -0.12), ncols=2, **below)
    fig.savefig(path + ".png", dpi=110)
    fig.savefig(path + ".pdf")


def fresh(out):
    """Build the second set and search it, and the first set again, for the goal with a wall."""
    goal = goal_of(out)
    score = lambda P, W: combined(goal, P, W)
    case = lambda name, tail="": os.path.join(out, "cases", slug(name) + tail + ".npz")
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    with ProcessPoolExecutor(WORKERS) as pool:
        for later in (False, True):         # reheated cases need the case they start from
            jobs = {pool.submit(build, out, n): n for n in FRESH
                    if (FRESH[n][0] == "reheat") == later and not os.path.exists(case(n))}
            for j in as_completed(jobs):
                try:
                    print("made", j.result(), flush=True)
                except (RuntimeError, ValueError) as err:
                    print(f"COULD NOT MAKE {jobs[j]}: {type(err).__name__}: {err}", flush=True)
        made = [n for n in FRESH if os.path.exists(case(n))]
        search(out, pool, made, "A", score, quiet=True)
        search(out, pool, list(CASES), "A", score, (6, 7), (BOX / 2, BOX / 4), quiet=True)
        search(out, pool, [n for n in CASES if os.path.exists(case(n, "_reheated"))], "B", score,
               (6, 7), (BOX / 2, BOX / 4), quiet=True)
        search(out, pool, made, "A", score, (4, 5), quiet=True)


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue, orange = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": grid})
    names = list(CASES)
    cap = 8.0
    mm = lambda v: min(1e3 * v, cap) if np.isfinite(v) else cap
    missed = np.array([rows[n]["A"] for n in names])
    color = [orange if m > TOLERANCE else blue for m in missed]
    fig = plt.figure(figsize=(15, 6.4), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1, 1.7))
    ax = left.subplots()
    y = np.arange(len(names))[::-1]
    ax.barh(y, [mm(m) for m in missed], color=color, height=0.55)
    again = [(yy, mm(rows[n]["B"])) for yy, n in zip(y, names) if rows[n]["runB"]]
    ax.plot([b for _, b in again], [yy for yy, _ in again], "D", color=ink, ms=5, ls="none",
            label="after a reheat first")
    ax.axvline(1e3 * TOLERANCE, color=soft, lw=0.8, ls="--")
    ax.text(1e3 * TOLERANCE, len(names) - 0.35, " tolerance", color=soft, fontsize=8)
    for yy, n, m in zip(y, names, missed):
        ax.text(cap * 1.02, yy, f"{rows[n]['wallA']:.0%}", va="center", fontsize=8, color=ink)
    ax.text(cap * 1.02, len(names) - 0.35, "wall off\nby up to", fontsize=8, color=soft, va="bottom")
    ax.set_yticks(y, [f"{n}  {i + 1}" for i, n in enumerate(names)])
    ax.set(xlabel="best achievable miss of the goal, mm", xlim=(0, cap), ylim=(-0.6, len(names) - 0.1))
    ax.set_title("Ground truth from the simulator", fontsize=10, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(frameon=False, loc="lower right")
    from scipy.stats import spearmanr
    wall = [rows[n]["wallA"] for n in names]
    panels = right.subplots(2, 4, sharey=True)
    for q, c in zip(panels.ravel(), CANDIDATES + [LATER, CURVE]):
        s = np.array([rows[n][c] for n in names], float)
        if c == CANDIDATES[5]:
            s = s / rows["nominal"][c]
        wide = s.min() > 0 and s.max() / s.min() > 50
        if c == CANDIDATES[0]:
            q.axvline(0, color=grid, lw=1)
        q.scatter(s, [mm(m) for m in missed], c=color, s=26, zorder=3, edgecolor="white", linewidth=0.6)
        for i, (sx, m) in enumerate(zip(s, missed)):
            q.annotate(str(i + 1), (sx, mm(m)), (4, 3), textcoords="offset points", fontsize=7, color=soft)
        q.axhline(1e3 * TOLERANCE, color=soft, lw=0.8, ls="--")
        rho, wrong = judge(s, missed)
        q.set_title(f"{c}{' *' if c in (LATER, CURVE) else ''}\nagrees with miss {rho:.2f},\nwith wall error "
                    f"{spearmanr(s, wall).statistic:.2f}", fontsize=8, loc="left")
        q.set_xscale("log" if wide else "linear")
        q.set_xlabel({0: "log viscosity past the limit", 4: "times the nominal piece",
                      5: "times the nominal piece"}.get((CANDIDATES + [LATER, CURVE]).index(c), "score"), fontsize=8)
        q.spines[["top", "right"]].set_visible(False)
        q.grid(axis="y", color=grid, lw=0.6)
    for q in panels[:, 0]:
        q.set_ylabel("miss, mm")
    right.legend(handles=[plt.Line2D([], [], marker="o", ls="none", color=blue, label="within tolerance"),
                          plt.Line2D([], [], marker="o", ls="none", color=orange, label="goal missed")],
                 loc="outside lower center", ncols=2, frameon=False)
    right.text(0.99, 0.005, "* added after seeing the results", ha="right", fontsize=8, color=soft)
    fig.savefig(path + ".png", dpi=110)
    fig.savefig(path + ".pdf")


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(sys.argv[2])
    elif sys.argv[1] == "refine":       # two more rounds where the search was still close to the tolerance
        out = sys.argv[2]
        with open(os.path.join(out, "runs", "target.pkl"), "rb") as f:
            target = pickle.load(f)["profile"]
        os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
        with ProcessPoolExecutor(WORKERS) as pool:
            for strategy in "AB":
                close = [n for n in CASES if 0.5 * TOLERANCE < best_miss(out, n, strategy, target)[0] < 4 * TOLERANCE]
                search(out, pool, close, strategy, lambda P, W: 1e3 * R.distance(target, P), rounds=(4, 5))
    elif sys.argv[1] == "fresh":
        fresh(sys.argv[2])
    elif sys.argv[1] == "predict":
        predict(sys.argv[2])
    elif sys.argv[1] == "analyse2":
        figure2(*analyse2(sys.argv[2]), os.path.join(sys.argv[2], "applicability2"))
    else:
        rows = analyse(sys.argv[2])
        figure(rows, os.path.join(sys.argv[2], "applicability"))
