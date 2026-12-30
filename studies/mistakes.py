"""The mistake library (glass_fem/mistakes): build it, see what each mistake costs, measure and choose.

    uv run python studies/mistakes.py build  [--out DIR] [--jobs 8]   make every example in the catalog
    uv run python studies/mistakes.py carry  [--out DIR] [--jobs 8]   carry on with the vase regardless
    uv run python studies/mistakes.py norms  [--out DIR] [--jobs 8]   every norm of every example
    uv run python studies/mistakes.py choose [--out DIR] [--keep 100] which examples are distinct
    uv run python studies/mistakes.py prune  [--out DIR]              drop the others from the catalog
    uv run python studies/mistakes.py figure [--out DIR] FIGURE_DIR

Each step can be run again: what is already done is kept. DIR defaults to library/mistakes, and holds
one snapshot per example, the nominal piece at each station in nominal/, the piece each example becomes
if the rest of the vase is made regardless in carried/, and index.json with everything measured.
"""
import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import time

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import numpy as np  # noqa: E402

from glass_fem import mistakes  # noqa: E402
from glass_fem.mistakes import slug  # noqa: E402

NEAR = 1.0      # examples closer than this in every norm, in units, count as the same example
FAINT = 1.0     # an example smaller than this in every norm is not a mistake anyone would notice
SECONDS = 240   # longest one example may take to make; the slowest sound one takes 90 s
LENGTH = 0.4    # m: a piece longer than this has run off the pipe (the finished vase is 0.12 m long)


def _path(out, name, kind=""):
    return os.path.join(out, kind, slug(name) + ".npz")


def _save(path, state):
    from glass_fem.state import save_snapshot
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".part.npz"
    save_snapshot(tmp, state)
    os.replace(tmp, path)


def read(out):
    path = os.path.join(out, "index.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write(out, index):
    path = os.path.join(out, "index.json")
    with open(path + ".part", "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    os.replace(path + ".part", path)


def _short(err):
    return f"{type(err).__name__}: {err}".splitlines()[0][:300]


class RanAway(RuntimeError):
    pass


def _watch():
    """Stop a run whose glass runs away, or that takes too long. Returns a function that ends the watch.

    The simulator has no event for glass running off the pipe: the mesh grows without bound instead.
    """
    from glass_fem.control import run, shape
    if not hasattr(run.advance, "watched"):
        real = run.advance

        def watched(s, *args, **kw):
            out = real(s, *args, **kw)
            tip, pipe = shape.ends(out)
            if pipe - tip > LENGTH:
                raise RanAway(f"the glass ran away: {1e3 * (pipe - tip):.0f} mm long at {float(out.t):.1f} s")
            return out
        watched.watched = True
        run.advance = watched

    def late(*_):
        raise TimeoutError(f"not finished in {SECONDS} s")
    signal.signal(signal.SIGALRM, late)
    signal.alarm(SECONDS)
    return lambda: signal.alarm(0)


def _pool(jobs, work, tasks):
    """Results of work(task) as they finish, from separate processes."""
    if not tasks:
        return
    with mp.get_context("spawn").Pool(min(jobs, len(tasks))) as pool:
        yield from pool.imap_unordered(work, tasks)


# ------------------------------------------------------------------------------------ build
def _build(task):
    from glass_fem.state import load_snapshot
    name, out = task
    e, t, done = mistakes.catalog()[name], time.perf_counter(), _watch()
    try:
        start = load_snapshot(_path(out, e["builds_on"])) if e.get("builds_on") else None
        state, trouble = mistakes.make(name, start, load_snapshot(_path(out, e["station"], "nominal")))
        _save(_path(out, name), state)
        return name, dict(built=True, trouble=trouble, seconds=round(time.perf_counter() - t, 1))
    except Exception as err:        # a mistake that breaks the piece, or the solver, is a result too
        return name, dict(built=False, error=_short(err), seconds=round(time.perf_counter() - t, 1))
    finally:
        done()


def build(out, jobs):
    os.makedirs(out, exist_ok=True)
    index, cat = read(out), mistakes.catalog()
    if not all(os.path.exists(_path(out, s, "nominal")) for s in mistakes.stations()):
        print("the nominal vase", flush=True)
        for station, state in mistakes.nominal_states().items():
            _save(_path(out, station, "nominal"), state)
    done = lambda n: n in index and (not index[n]["built"] or os.path.exists(_path(out, n)))
    while True:
        waiting = [n for n in cat if not done(n)]
        for n in waiting:       # an example cannot be made from one that could not be
            parent = cat[n].get("builds_on")
            if parent and done(parent) and not index[parent]["built"]:
                index[n] = dict(built=False, error=f"builds on {parent!r}, which could not be made", seconds=0.0)
        ready = [n for n in waiting if not done(n)
                 and (cat[n].get("builds_on") is None or done(cat[n]["builds_on"]))]
        if not ready:
            break
        print(f"{len(ready)} to make, {len(waiting) - len(ready)} waiting on them", flush=True)
        for name, row in _pool(jobs, _build, [(n, out) for n in ready]):
            index[name] = {**index.get(name, {}), **row}
            write(out, index)
            print(f"  {name}: " + (f"made in {row['seconds']:.0f} s" + (f", with {', '.join(row['trouble'])}"
                  if row["trouble"] else "") if row["built"] else f"NOT MADE, {row['error']}"), flush=True)
    write(out, index)
    made = [n for n in cat if index[n]["built"]]
    print(f"{len(made)} of {len(cat)} made; not made: {[n for n in cat if not index[n]['built']]}")


# ------------------------------------------------------------------------------------ carry
def _carry(task):
    from glass_fem.control import run, shape
    from glass_fem.state import load_snapshot
    name, out = task
    station, t, done = mistakes.catalog()[name]["station"], time.perf_counter(), _watch()
    order = mistakes.stations()
    try:
        state, rest, stages, trouble = load_snapshot(_path(out, name)), mistakes.remaining(station), {}, []
        if rest is not None:
            res = run.simulate(rest, start=state)
            for r in res.stages:
                goal = shape.Goal.of(load_snapshot(_path(out, r.stage.name, "nominal")))
                stages[r.stage.name] = dict(score=goal.score(r.state), outline_mm=1e3 * goal.error(r.state)[0],
                                            wall=float(np.expm1(goal.wall_error(r.state)[0])))
            state = res.stages[-1].state
            trouble = sorted({ev.kind for ev in res.events} | {f"{b.primitive} {b.limit}" for b in res.breaches})
            _save(_path(out, name, "carried"), state)
        goal = shape.Goal.of(load_snapshot(_path(out, order[-1], "nominal")))
        row = dict(stages=stages, trouble=trouble, finished=goal.score(state),
                   finished_outline_mm=1e3 * goal.error(state)[0],
                   finished_wall=float(np.expm1(goal.wall_error(state)[0])))
    except Exception as err:
        row = dict(error=_short(err))
    finally:
        done()
    return name, {**row, "seconds": round(time.perf_counter() - t, 1)}


def carry(out, jobs):
    index = read(out)
    todo = [n for n in mistakes.catalog() if index.get(n, {}).get("built") and "carried" not in index[n]]
    print(f"{len(todo)} to carry on with", flush=True)
    for name, row in _pool(jobs, _carry, [(n, out) for n in todo]):
        index[name]["carried"] = row
        write(out, index)
        print(f"  {name}: " + (f"could not be finished, {row['error']}" if "error" in row else
              f"finished vase {row['finished']:.2f} of tolerance"
              + (f", with {', '.join(row['trouble'])}" if row["trouble"] else "")), flush=True)


# ------------------------------------------------------------------------------------ norms
def _scale(out):
    """Viscous work of the nominal vase, summed over its stages: the scale of the `work` norm."""
    from glass_fem import materials
    from glass_fem.mistakes.norms import work_between
    from glass_fem.state import load_snapshot
    states = [load_snapshot(_path(out, s, "nominal")) for s in mistakes.stations()]
    return float(sum(work_between(a, b, materials.system96()) for a, b in zip(states, states[1:])))


def control(out, scale, h=0.0032):
    """station -> norms of the same process on a slightly different mesh: what the norms cannot tell apart."""
    from glass_fem import materials
    from glass_fem.mistakes.norms import norms
    from glass_fem.state import load_snapshot
    if not all(os.path.exists(_path(out, s, "control")) for s in mistakes.stations()):
        for station, state in mistakes.nominal_states(h=h).items():
            _save(_path(out, station, "control"), state)
    return {s: norms(load_snapshot(_path(out, s, "control")), load_snapshot(_path(out, s, "nominal")),
                     materials.system96(), scale) for s in mistakes.stations()}


def _norms(task):
    from glass_fem import materials
    from glass_fem.mistakes.norms import norms
    from glass_fem.state import load_snapshot
    name, out, scale = task
    try:
        nominal = load_snapshot(_path(out, mistakes.catalog()[name]["station"], "nominal"))
        return name, norms(load_snapshot(_path(out, name)), nominal, materials.system96(), scale)
    except Exception as err:
        return name, dict(error=_short(err))


def measure(out, jobs):
    from glass_fem.mistakes.norms import UNIT, in_units
    index, scale = read(out), _scale(out)
    todo = [n for n in mistakes.catalog() if index.get(n, {}).get("built")]
    print(f"{len(todo)} to measure; the nominal vase takes {scale:.3f} J.s of viscous work", flush=True)
    for name, row in _pool(jobs, _norms, [(n, out, scale) for n in todo]):
        index[name]["norms"] = row
        if "error" in row:
            print(f"  {name}: could not be measured, {row['error']}", flush=True)
    floor = control(out, scale)
    index["nominal on another mesh"] = dict(norms=floor, scale=scale)
    write(out, index)
    worst = np.abs([in_units(v) for v in floor.values()]).max(0)
    print("the same process on another mesh, largest over the stations, in units:")
    print("  " + ", ".join(f"{k} {w:.2f}" for k, w in zip(UNIT, worst)))


# ------------------------------------------------------------------------------------ choose
def table(index):
    """(names, array of norms in units) for the examples that were made and measured."""
    from glass_fem.mistakes.norms import in_units
    names = [n for n in mistakes.catalog() if "norms" in index.get(n, {}) and "error" not in index[n]["norms"]]
    return names, np.array([in_units(index[n]["norms"]) for n in names])


def apart(names, V):
    """How far apart two examples are: the largest difference in any norm, in units.

    Examples handed over at different stations are different setups whatever their norms.
    """
    station = np.array([mistakes.catalog()[n]["station"] for n in names])
    d = np.abs(V[:, None] - V[None]).max(-1)
    d[station[:, None] != station[None]] = np.inf
    np.fill_diagonal(d, np.inf)
    return d


def choose(out, keep):
    """Keep examples that are spread out: each next one is the one farthest from those already kept."""
    from glass_fem.mistakes.norms import UNIT
    index, cat = read(out), mistakes.catalog()
    names, V = table(index)
    size, d = np.abs(V).max(1), apart(names, V)
    made = np.array([not mistakes.synthetic(n) for n in names])
    kept, why = [], {names[i]: f"too faint to notice: largest norm {size[i]:.2f} of a unit"
                     for i in np.flatnonzero(size < FAINT)}
    gap = np.where(size >= FAINT, np.inf, -np.inf)      # distance of each example from the kept ones
    while len(kept) < keep:
        # The farthest from everything kept; among equals one made with a tool, then the larger.
        i = max(range(len(names)), key=lambda k: (gap[k], made[k], size[k]))
        if gap[i] < NEAR:
            break
        chain = [i]                                     # with the examples it is built on
        while cat[names[chain[-1]]].get("builds_on") in names:
            chain.append(names.index(cat[names[chain[-1]]]["builds_on"]))
        for k in chain:
            if names[k] not in kept:
                kept.append(names[k])
                why.pop(names[k], None)
                gap = np.minimum(gap, d[k])
                gap[k] = -np.inf
    for i, n in enumerate(names):
        others = np.array([d[i, names.index(k)] if k != n else np.inf for k in kept])
        j = int(np.argmin(others)) if len(others) else 0
        near = [kept[j], float(others[j])] if len(others) and np.isfinite(others[j]) else None
        index[n]["size"], index[n]["largest"] = float(size[i]), list(UNIT)[int(np.argmax(np.abs(V[i])))]
        index[n]["nearest"] = near
        if n not in kept and n not in why:
            why[n] = (f"within {near[1]:.2f} of a unit of {near[0]!r} in every norm" if near[1] < NEAR else
                      f"over the {keep} wanted: {near[1]:.2f} units from {near[0]!r}, the least of those left")
    for n in cat:
        if n in index:
            index[n]["kept"] = n in kept
            index[n]["dropped"] = None if n in kept else why.get(n, "could not be made or measured")
    write(out, index)
    print(f"{len(kept)} kept of {len(cat)} in the catalog")
    for station in mistakes.stations():
        mine = [n for n in kept if cat[n]["station"] == station]
        print(f"  {station}: {len(mine)}, of which {sum(mistakes.synthetic(n) for n in mine)} written in by hand")
    for n in cat:
        if n not in kept:
            print(f"  dropped {n!r}: {index.get(n, {}).get('dropped', 'not built')}")
    gaps = [index[n]["nearest"][1] for n in kept if index[n]["nearest"]]
    print(f"nearest kept neighbour at the same station: least {min(gaps):.2f}, median {np.median(gaps):.2f} units")
    lead = {}
    for n in kept:
        lead[index[n]["largest"]] = lead.get(index[n]["largest"], 0) + 1
    print("largest norm of each kept example:", dict(sorted(lead.items(), key=lambda kv: -kv[1])))
    quiet = [k for k, col in zip(UNIT, np.abs(V[[names.index(n) for n in kept]]).max(0)) if col < 1]
    print("norms that no kept example moves by a unit:", quiet)


def prune(out):
    """Rewrite the catalog without the dropped examples, and delete their snapshots."""
    index, path = read(out), os.path.join(mistakes.HERE, "catalog.toml")
    gone = {n for n in mistakes.catalog() if not index.get(n, {}).get("kept")}
    for n, e in mistakes.catalog().items():
        if n not in gone and e.get("builds_on") in gone:
            raise ValueError(f"{e['builds_on']!r} cannot be dropped: {n!r} builds on it")
    blocks, head = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("[[example]]"):
                blocks.append([line])
            else:
                (blocks[-1] if blocks else head).append(line)
    text = "".join(head)
    for block in blocks:
        body = len(block)
        while block[body - 1].startswith("#") or not block[body - 1].strip():
            body -= 1           # comments and blank lines after an entry belong to what follows
        name = next(line.split("=", 1)[1].strip().strip('"') for line in block if line.startswith("name"))
        keep = [line for line in block[:body] if not (line.startswith("pair") and line.split('"')[1] in gone)]
        text += ("" if name in gone else "".join(keep) + "\n") + "".join(l for l in block[body:] if l.strip())
        if name in gone:
            for kind in ("", "carried"):
                if os.path.exists(_path(out, name, kind)):
                    os.remove(_path(out, name, kind))
    with open(path, "w") as f:
        f.write(text)
    dropped = os.path.join(out, "dropped.json")     # a record of what was tried and why it is not here
    record = json.load(open(dropped)) if os.path.exists(dropped) else {}
    for n in gone:
        e, row = mistakes.catalog()[n], index.pop(n, {})
        record[n] = dict(station=e["station"], mistake=e["mistake"],
                         why=row.get("error") or row.get("dropped") or "could not be made or measured")
    with open(dropped, "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    write(out, index)
    mistakes.catalog.cache_clear()
    print(f"{len(gone)} dropped from the catalog, {len(mistakes.catalog())} left")


# ------------------------------------------------------------------------------------ figure
INK, SOFT, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"


def _kept(index):
    cat = mistakes.catalog()
    return [n for n in cat if index.get(n, {}).get("kept", "norms" in index.get(n, {}))
            and "error" not in index[n].get("norms", {"error": 1})]


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                         "ytick.color": INK, "axes.edgecolor": GRID})
    return plt


def figure_norms(out, dest, clip=4.0):
    """Every kept example against every norm, in units, with what the mistake costs if nothing is done."""
    from matplotlib.colors import LinearSegmentedColormap
    from glass_fem.mistakes.norms import UNIT, in_units
    plt = _style()
    index, cat = read(out), mistakes.catalog()
    names = _kept(index)
    V = np.array([in_units(index[n]["norms"]) for n in names])
    cmap = LinearSegmentedColormap.from_list("two", [BLUE, "#f1f1f1", ORANGE])
    groups = [(s, [i for i, n in enumerate(names) if cat[n]["station"] == s]) for s in mistakes.stations()]
    groups = [(s, rows) for s, rows in groups if rows]
    fig = plt.figure(figsize=(8.6, 0.118 * len(names) + 0.3 * len(groups) + 2.25))
    grid = fig.add_gridspec(len(groups), 2, height_ratios=[len(r) for _, r in groups], width_ratios=(len(UNIT), 5),
                            left=0.3, right=0.985, top=1 - 1.5 / fig.get_figheight(),
                            bottom=0.65 / fig.get_figheight(), hspace=0.5 / np.mean([len(r) for _, r in groups]),
                            wspace=0.03)
    for k, (station, rows) in enumerate(groups):
        a, b = fig.add_subplot(grid[k, 0]), fig.add_subplot(grid[k, 1])
        image = a.imshow(V[rows], cmap=cmap, vmin=-clip, vmax=clip, aspect="auto", interpolation="nearest")
        a.set_yticks(range(len(rows)), [names[i] + (" *" if mistakes.synthetic(names[i]) else "") for i in rows])
        a.set_xticks(np.arange(len(UNIT) + 1) - 0.5, minor=True)
        a.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
        a.grid(which="minor", color="white", lw=0.8)
        a.tick_params(which="both", length=0)
        a.set_xticks(range(len(UNIT)), list(UNIT) if k == 0 else [], rotation=60, ha="left")
        a.xaxis.tick_top()
        a.set_ylabel("handed over at\n" + station if station == "gather" else "after " + station, color=SOFT)
        a.spines[:].set_visible(False)
        cost = [index[names[i]].get("carried", {}).get("finished", np.nan) for i in rows]
        y = np.arange(len(rows))
        b.barh(y, np.minimum(np.nan_to_num(cost), 12), height=0.62, color=[ORANGE if c > 1 else BLUE for c in cost])
        for yy, c in zip(y, cost):
            b.text(max(min(c, 12), 1) + 0.4 if np.isfinite(c) else 1.4, yy, f"{c:.1f}" if np.isfinite(c) else "not finished",
                   va="center", fontsize=6, color=INK if np.isfinite(c) else SOFT)
        b.axvline(1, color=INK, lw=0.6)
        b.set(ylim=(len(rows) - 0.5, -0.5), xlim=(0, 16), yticks=[], xticks=[])
        b.spines[:].set_visible(False)
    fig.text(0.985, 1 - 0.32 / fig.get_figheight(), "Right: the finished vase if nothing is done about it,\n"
             "in tolerances of the nominal vase (line: just met)", color=SOFT, fontsize=7, ha="right", va="top")
    bar = fig.colorbar(image, cax=fig.add_axes((0.3, 0.38 / fig.get_figheight(), 0.2, 0.08 / fig.get_figheight())),
                       orientation="horizontal", ticks=[-clip, -1, 0, 1, clip])
    bar.ax.set_xticklabels([f"{-clip:.0f} or less", "-1", "0", "1", f"{clip:.0f} or more"])
    bar.outline.set_visible(False)
    fig.text(0.53, 0.38 / fig.get_figheight(), "difference from the nominal piece at the same station,\nin units of "
             "what a glassblower would notice\n* written into the piece, not made with a tool", color=SOFT,
             fontsize=6.5, va="center")
    fig.text(0.012, 1 - 0.32 / fig.get_figheight(), f"{len(names)} mistakes, each measured {len(UNIT)} ways",
             fontsize=11, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(dest, "mistakes." + ext), dpi=200)
    plt.close(fig)


def figure_gallery(out, dest, columns=10):
    """The section of every kept example over that of the nominal piece at the same station."""
    from glass_fem.control.shape import ends
    from glass_fem.refmap import outline
    from glass_fem.state import load_snapshot
    plt = _style()
    index, cat = read(out), mistakes.catalog()
    names = _kept(index)
    section = lambda s: 1e3 * (np.array([0, ends(s)[1]]) - outline(s)) * [-1, 1]
    nominal = {s: section(load_snapshot(_path(out, s, "nominal"))) for s in mistakes.stations()}
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(1.05 * columns, 1.6 * rows), layout="constrained")
    for q in axes.ravel():
        q.axis("off")
    for q, name in zip(axes.ravel(), names):
        station = cat[name]["station"]
        mine, twin = section(load_snapshot(_path(out, name))), nominal[station]
        for side in (1, -1):
            q.fill(side * mine[:, 0], mine[:, 1], color=BLUE, alpha=0.4, lw=0)
            q.plot(side * twin[:, 0], twin[:, 1], color=INK, lw=0.5)
        reach = 1.08 * max(np.abs(mine[:, 0]).max(), np.abs(twin[:, 0]).max())
        q.set(aspect="equal", xlim=(-reach, reach), ylim=(1.05 * max(mine[:, 1].max(), twin[:, 1].max()), -2))
        words, lines = name.split(), [""]
        for w in words:
            lines[-1] = (lines[-1] + " " + w).strip() if len(lines[-1]) + len(w) < 20 else lines.append(w) or lines[-1]
        q.set_title("\n".join(lines), fontsize=5.5, pad=2)
    fig.suptitle("Each mistake (blue) over the nominal piece at the same station (line). Drawn to fit: "
                 "the scale differs from panel to panel.", fontsize=8, x=0.01, ha="left", color=SOFT)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(dest, "mistakes_gallery." + ext), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "carry", "norms", "choose", "prune", "figure"])
    ap.add_argument("figures", nargs="?")
    ap.add_argument("--out", default=os.path.normpath(mistakes.BUILT))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--keep", type=int, default=100)
    a = ap.parse_args()
    if a.what == "build":
        build(a.out, a.jobs)
    elif a.what == "carry":
        carry(a.out, a.jobs)
    elif a.what == "norms":
        measure(a.out, a.jobs)
    elif a.what == "choose":
        choose(a.out, a.keep)
    elif a.what == "prune":
        prune(a.out)
    elif a.figures is None:
        sys.exit("figure: say where the figures go")
    else:
        figure_norms(a.out, a.figures)
        figure_gallery(a.out, a.figures)
