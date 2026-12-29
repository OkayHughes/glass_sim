"""Which way of stating "this strategy applies to this piece" calls a set of flawed pieces right?

    uv run python studies/applicability.py sample OUT_DIR     # about half an hour; resumes
    uv run python studies/applicability.py analyse OUT_DIR

The strategy is jack then blow (studies/reachable.py) and the goal is the outline it makes from the
nominal bubble at THETA0. Each case is a flawed version of that bubble. Ground truth is the smallest
miss found by searching the three settings with the simulator, with and without a reheat first.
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
slug = lambda name: name.replace(",", "").replace(" ", "_")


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
    kind, arg = CASES[name]
    path = os.path.join(out, "cases", slug(name) + ".npz")
    if kind == "blow":
        data = vase()
        data["stage"] = data["stage"][:2]
        data["stage"][1]["step"][0]["to_diameter"] = arg
        state = run.simulate(schedule.parse(data)).stages[-1].state
    else:
        state = load_snapshot(os.path.join(out, "cases", "nominal.npz"))
        if kind == "heat":
            state = heat(state, **arg)
        else:       # a jack that touched the shoulder and was withdrawn
            if not arg:
                cold = tl.jacks
                tl.jacks = lambda at, **kw: cold(at, **{**kw, "conductance": 0.0})
            here = 2e3 * shape.radius_near(state, shape.height(state, SHOULDER), 1e-3)[1]
            state = run.simulate(one_stage(dict(do="jack", seconds=3, height=SHOULDER, to_diameter=here - 6)),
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
    from glass_fem.control import run
    from glass_fem.state import load_snapshot, save_snapshot
    path, clock = os.path.join(out, "runs", key), time.time()
    r = dict(theta=np.array(theta), profile=None, events=[], breaches=[], error=None)
    try:
        res = run.simulate(R.strategy(theta), start=load_snapshot(start))
        r.update(profile=R.profile(res.stages[0].state), events=[e.kind for e in res.events],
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
                    runs.append(pickle.load(f) | dict(state=path[:-4] + ".npz"))
    return runs


def miss(run, target):
    """Largest distance from the goal to the result, m; infinite if the run failed."""
    if run["profile"] is None or run["events"]:
        return np.inf
    return float(R.distance(target, run["profile"][None])[0])


def design(out, name, strategy, r, target, seed):
    """Seven settings for round r: around THETA0 at first, then around the predicted best."""
    from scipy.interpolate import RBFInterpolator
    from scipy.stats import qmc
    clip = lambda th: np.clip(th, R.LOW, R.HIGH)
    cloud = lambda n, s: 2 * qmc.Sobol(3, seed=seed + s).random(n) - 1
    if r == 1:
        return np.vstack([THETA0, clip(THETA0 + cloud(6, 0) * BOX)])
    prior = load_runs(out, name, strategy, r)
    d = np.array([miss(p, target) for p in prior])
    best, width = (prior[int(d.argmin())]["theta"] if np.isfinite(d).any() else THETA0), BOX / 2 ** (r - 2)
    if np.isfinite(d).sum() >= 5:
        unit = lambda th: (np.atleast_2d(th) - R.LOW) / (R.HIGH - R.LOW)
        ok = np.isfinite(d)
        f = RBFInterpolator(unit(np.array([p["theta"] for p in prior])[ok]),
                            np.array([p["profile"].ravel() for p, k in zip(prior, ok) if k]), kernel="linear")
        cand = clip(best + cloud(2048, 1) * width)
        best = cand[R.distance(target, f(unit(cand)).reshape(-1, R.POINTS, 2)).argmin()]
    return np.vstack([best, clip(best + cloud(6, 2) * width / 2)])


def search(out, pool, names, strategy, target, rounds=(1, 2, 3)):
    for r in rounds:
        jobs = []
        for name in names:
            start = os.path.join(out, "cases", slug(name) + ("" if strategy == "A" else "_reheated") + ".npz")
            for k, th in enumerate(design(out, name, strategy, r, target, 100 * list(CASES).index(name) + 10 * r)):
                key = f"{slug(name)}_{strategy}_{r}_{k}"
                if not os.path.exists(os.path.join(out, "runs", key + ".pkl")):
                    jobs.append(pool.submit(run_one, out, key, start, th))
        for j in as_completed(jobs):
            j.result()
        for name in names:
            d = [miss(p, target) for p in load_runs(out, name, strategy, r + 1)]
            print(f"{strategy} round {r} {name:36s} best miss {1e3 * min(d):6.2f} mm, "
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
CURVE = "transport of curvature"        # the owner's suggestion, also added after the first results
CANDIDATES = ["limits on named quantities", "largest deviation", "plain transport (average deviation)",
              "tolerance by scale", "slowest ring", "viscous transport"]


def candidates(state, nominal, target, glasses):
    """Scores of one starting piece, from the piece alone. Larger means less applicable."""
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
    out["rings"] = (np.cumsum(c.length) - 0.5 * c.length, free.rings, c)
    return out


def turning(state, n=300):
    """Direction of the outer face against the fraction of its length, rad. Its derivative is the
    curvature, so the mean absolute difference of two of these is the transport (W1) distance
    between their curvatures, with distance measured as a fraction of the length."""
    p = shape_profile(state, n)
    return np.unwrap(np.arctan2(*np.diff(p, axis=0).T[::-1]))


def shape_profile(state, n):
    from glass_fem.control.shape import outer_profile
    return outer_profile(state, n)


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
    nom = rows["nominal"]
    from scipy.stats import spearmanr
    wall = [rows[n]["wallA"] for n in CASES]
    print(f"{'rank correlation with wall error':36s}"
          + "".join(f"{spearmanr([rows[n][c] for n in CASES], wall).statistic:19.2f}" for c in CANDIDATES))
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
        search(out, pool, list(CASES), "A", target)
        # A reheat is tried where the plain strategy failed, and on the nominal piece as a control.
        again = ["nominal"] + [n for n in CASES if not best_miss(out, n, "A", target)[0] <= TOLERANCE]
        to = float(shape.surface(load_snapshot(case("nominal")))[1].mean())
        for j in as_completed([pool.submit(reheat, out, n, to) for n in again
                               if not os.path.exists(case(n, "_reheated"))]):
            print("reheated", j.result(), flush=True)
        search(out, pool, again, "B", target)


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
                search(out, pool, close, strategy, target, rounds=(4, 5))
    else:
        rows = analyse(sys.argv[2])
        figure(rows, os.path.join(sys.argv[2], "applicability"))
