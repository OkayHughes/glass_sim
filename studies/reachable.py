"""Forward reachable set of one short strategy, jack then blow, estimated from samples.

    uv run python studies/reachable.py sample OUT_DIR       # several minutes; resumes if interrupted
    uv run python studies/reachable.py analyse OUT_DIR

Every run starts from the same bubble, the vase after its first blow. Three parameters vary. The
samples give a fast estimate of (parameters -> outer profile) and of where the strategy fails, which
answers "can this strategy make that curve, and with what settings?" without a simulation.
"""
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NAMES = ("jack height", "neck diameter, mm", "blow diameter, mm")
LOW, HIGH = np.array([0.65, 16.0, 44.0]), np.array([0.90, 32.0, 66.0])
TRAIN, TEST, WORKERS = 72, 24, 7
POINTS = 80
TOLERANCE = 2e-3
# Drawn by hand: [mm below the pipe, diameter in mm]
GOALS = {
    "round vase": [[0, 30], [9, 26], [17, 44], [32, 60], [46, 53], [55, 34], [59, 0]],
    "low neck": [[0, 30], [6, 34], [16, 25], [27, 40], [40, 49], [52, 40], [61, 0]],
    "soft shoulder": [[0, 30], [9, 32], [20, 44], [32, 50], [44, 44], [52, 28], [55, 0]],
    "straight tumbler": [[0, 30], [6, 44], [25, 45], [44, 45], [50, 40], [52, 0]],
    "long bottle": [[0, 30], [14, 22], [30, 24], [48, 44], [66, 42], [76, 0]],
}


def designs():
    from scipy.stats import qmc
    a = qmc.Sobol(3, seed=1).random(128)[:TRAIN]
    b = np.random.default_rng(2).random((TEST, 3))
    return LOW + np.vstack([a, b]) * (HIGH - LOW)


def profile(state):
    """(POINTS, 2) outer face from pipe to tip at equal arc length: (radius, distance below pipe)."""
    from glass_fem.control.shape import ends
    from glass_fem.state import AXIS, FREE, PIPE
    nxt = {int(e[0]): e for e in state.edges[state.edge_tag == FREE]}
    first = (set(nxt) - {int(e[1]) for e in nxt.values()}).pop()
    path, node = [], first
    while node in nxt:
        e = nxt[node]
        path += [state.x[e[0]], state.x[e[2]]]
        node = int(e[1])
    p = np.array(path + [state.x[node]])
    if p[0, 1] < p[-1, 1]:
        p = p[::-1]
    p = np.column_stack([p[:, 0], ends(state)[1] - p[:, 1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    u = np.linspace(0, s[-1], POINTS)
    return np.column_stack([np.interp(u, s, p[:, i]) for i in range(2)])


def strategy(theta):
    from glass_fem.control import schedule
    with open(os.path.join(ROOT, "pieces", "vase.toml"), "rb") as f:
        import tomllib
        gather = tomllib.load(f)["gather"]
    h, neck, blow = map(float, theta)
    return schedule.parse(dict(gather=gather, stage=[dict(name="jack then blow", step=[
        dict(do="jack", seconds=5, height=h, to_diameter=neck),
        dict(do="blow", seconds=5, to_diameter=blow)])]))


def one(i, theta, out):
    """Simulate one design and save the result."""
    from glass_fem.control import run
    from glass_fem.state import load_snapshot
    path, clock = os.path.join(out, f"run_{i:03d}.pkl"), time.time()
    r = dict(theta=np.array(theta), profile=None, trouble=[])
    try:
        res = run.simulate(strategy(theta), start=load_snapshot(os.path.join(out, "start.npz")))
        r["profile"] = profile(res.stages[0].state)
        r["trouble"] = [f"{b.primitive} {b.limit}" for b in res.breaches] + [e.kind for e in res.events]
    except (RuntimeError, ValueError) as err:       # the run could not go on
        r["trouble"] = [f"{type(err).__name__}: {err}"]
    r["seconds"] = time.time() - clock
    with open(path + ".tmp", "wb") as f:
        pickle.dump(r, f)
    os.replace(path + ".tmp", path)
    return i, r


def sample(out):
    os.makedirs(out, exist_ok=True)
    start = os.path.join(out, "start.npz")
    if not os.path.exists(start):
        from glass_fem.control import run, schedule
        from glass_fem.state import save_snapshot
        p = schedule.load(os.path.join(ROOT, "pieces", "vase.toml"))
        save_snapshot(start, run.simulate(p._replace(stages=p.stages[:2])).stages[-1].state)
    todo = [(i, d) for i, d in enumerate(designs()) if not os.path.exists(os.path.join(out, f"run_{i:03d}.pkl"))]
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    with ProcessPoolExecutor(WORKERS) as pool:
        for f in as_completed([pool.submit(one, i, d, out) for i, d in todo]):
            i, r = f.result()
            print(i, np.round(r["theta"], 2), f"{r['seconds']:.0f} s", r["trouble"], flush=True)


def load(out):
    runs = []
    for i in range(TRAIN + TEST):
        with open(os.path.join(out, f"run_{i:03d}.pkl"), "rb") as f:
            runs.append(pickle.load(f))
    return runs[:TRAIN], runs[TRAIN:]


def distance(goal, profiles):
    """Largest distance from points of the goal (k, 2) to each profile (n, POINTS, 2)."""
    a, e = profiles[:, None, :-1], np.diff(profiles, axis=1)[:, None]
    w = goal[None, :, None] - a
    s = np.clip((w * e).sum(-1) / np.maximum((e**2).sum(-1), 1e-30), 0, 1)
    return np.sqrt(((w - s[..., None] * e) ** 2).sum(-1)).min(-1).max(-1)


class Estimate:
    """Fast stand-in for the simulator, valid between the samples."""

    def __init__(self, runs):
        from scipy.interpolate import RBFInterpolator
        unit = lambda th: (np.atleast_2d(th) - LOW) / (HIGH - LOW)
        th = np.array([r["theta"] for r in runs])
        ok = np.array([not r["trouble"] for r in runs])
        P = np.array([r["profile"].ravel() for r in runs if not r["trouble"]])
        shape = RBFInterpolator(unit(th[ok]), P, kernel="cubic", degree=2)
        safe = RBFInterpolator(unit(th), np.where(ok, 1.0, -1.0), kernel="linear")
        self.profiles = lambda t: shape(unit(t)).reshape(-1, POINTS, 2)
        self.margin = lambda t: safe(unit(t))       # above 0: expected to run without trouble

    def plan(self, goal, n=4096):
        """(best settings, predicted distance from the goal in m)."""
        from scipy.stats import qmc
        lo, hi = LOW, HIGH
        for seed in range(4):           # each round searches a smaller box around the best so far
            th = lo + qmc.Sobol(3, seed=seed).random(n) * (hi - lo)
            d = np.concatenate([distance(goal, self.profiles(c)) for c in np.array_split(th, 16)])
            d = np.where(self.margin(th) > 0, d, np.inf)
            best, value = th[d.argmin()], d.min()
            width = (hi - lo) / 4
            lo, hi, n = np.maximum(best - width / 2, LOW), np.minimum(best + width / 2, HIGH), 1024
        return best, float(value)


def analyse(out):
    train, test = load(out)
    est = Estimate(train)
    for name, runs in (("train", train), ("test", test)):
        print(name, len(runs), "runs, trouble:", [(np.round(r["theta"], 2).tolist(), r["trouble"][0][:60])
                                                   for r in runs if r["trouble"]])
    good = [r for r in test if not r["trouble"]]
    th = np.array([r["theta"] for r in test])
    called = est.margin(th) > 0
    true = np.array([not r["trouble"] for r in test])
    print(f"safe or not, called right: {(called == true).sum()} of {len(test)}; "
          f"called safe but was not: {(called & ~true).sum()}")
    err = np.array([distance(r["profile"], est.profiles(r["theta"]))[0] for r in good]) * 1e3
    P = np.array([r["profile"] for r in train if not r["trouble"]])
    near = np.array([distance(r["profile"], P).min() for r in good]) * 1e3
    print(f"profile error on unseen runs: median {np.median(err):.2f} mm, worst {err.max():.2f} mm "
          f"(closest sample instead: {np.median(near):.2f}, {near.max():.2f})")
    for n in (16, 32):      # the sample points fill space evenly at any length
        few = Estimate(train[:n])
        e = [1e3 * distance(r["profile"], few.profiles(r["theta"]))[0] for r in good]
        print(f"with only {n} samples: median {np.median(e):.2f} mm, worst {max(e):.2f} mm")
    clock = time.time()
    plans = [est.plan(r["profile"]) for r in good]
    print(f"{(time.time() - clock) / len(good):.2f} s per goal; predicted distance worst "
          f"{1e3 * max(d for _, d in plans):.2f} mm")
    return est


def goal_points(curve):
    from glass_fem.control.shape import Goal
    c = np.array(curve, float) * [1e-3, 0.5e-3]
    return Goal(c, np.ones(len(c))).curve(POINTS)[0]


def try_goals(out, est):
    """Plan each drawn goal with the estimate, then simulate the plan."""
    os.makedirs(os.path.join(out, "goals"), exist_ok=True)
    with open(os.path.join(out, "start.npz"), "rb") as f, open(os.path.join(out, "goals", "start.npz"), "wb") as g:
        g.write(f.read())
    plans = {k: est.plan(goal_points(c)) for k, c in GOALS.items()}
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    with ProcessPoolExecutor(5) as pool:
        jobs = [pool.submit(one, i, th, os.path.join(out, "goals")) for i, (th, _) in enumerate(plans.values())]
        runs = [j.result()[1] for j in jobs]
    results = {}
    for (name, (th, d)), r in zip(plans.items(), runs):
        got = np.nan if r["profile"] is None else distance(goal_points(GOALS[name]), r["profile"][None])[0]
        results[name] = (th, d, got, r)
        print(f"{name:17s} predicted {1e3 * d:5.2f} mm off -> {'reachable' if d < TOLERANCE else 'OUT OF REACH':12s}"
              f" simulated {1e3 * got:5.2f} mm off, settings {np.round(th, 2)} {r['trouble']}")
    return results


def figure(train, est, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue, orange = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": grid})
    fig, ax = plt.subplots(1, 1 + len(results), figsize=(13, 4.2), sharex=True, sharey=True,
                           layout="constrained")
    for r in train:
        if not r["trouble"]:
            for side in (1, -1):
                ax[0].plot(side * 1e3 * r["profile"][:, 0], 1e3 * r["profile"][:, 1], color=blue, lw=0.6,
                           alpha=0.3)
    ax[0].set_title("Sampled outlines,\njack then blow", fontsize=9)
    ax[0].set_ylabel("mm below the pipe")
    for q, (name, (th, d, got, r)) in zip(ax[1:], results.items()):
        goal = goal_points(GOALS[name])
        for side in (1, -1):
            a, = q.plot(side * 1e3 * goal[:, 0], 1e3 * goal[:, 1], color=orange, lw=1.8, label="goal")
            if r["profile"] is not None:
                b, = q.plot(side * 1e3 * r["profile"][:, 0], 1e3 * r["profile"][:, 1], color=blue, lw=1.8,
                            label="simulated with the planned settings")
        verdict = "in reach" if d < TOLERANCE else "out of reach"
        q.set_title(f"{name}: {verdict}\noff by {1e3 * d:.1f} mm predicted,\n{1e3 * got:.1f} mm simulated",
                    fontsize=9)
    for q in ax:
        q.set_aspect("equal")
        q.spines[:].set_visible(False)
    ax[0].invert_yaxis()
    fig.supxlabel("mm from the axis", fontsize=9, color=soft)
    fig.legend(handles=[a, b], loc="outside lower right", ncols=2, frameon=False)
    fig.savefig(path + ".png", dpi=110)
    fig.savefig(path + ".pdf")


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(sys.argv[2])
    else:
        est = analyse(sys.argv[2])
        results = try_goals(sys.argv[2], est)
        figure(load(sys.argv[2])[0], est, results, os.path.join(sys.argv[2], "reachable"))
