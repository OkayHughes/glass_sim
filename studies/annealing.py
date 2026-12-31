"""Cooling the finished vase well and badly: what tension is left in the cold glass, and what it did to the shape.

    uv run python studies/annealing.py run [--jobs 8]      # output/annealing/ways.json and a snapshot per way
    uv run python studies/annealing.py table
    uv run python studies/annealing.py figure               # notebook/figures/annealing.png and .pdf

Every way starts from the nominal vase as the hot shop leaves it (the mistake library's stored copy; made
afresh from pieces/vase.toml if that is missing). "annealed" is the schedule of pieces/vase_annealed.toml.
View the snapshots in polarized light with studies/polariscope.py.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
import tomllib

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "output", "annealing")
HOT = os.path.join(ROOT, "library", "mistakes", "nominal", "shape.npz")
NECK = 0.87


def kiln(T, minutes, to=None):
    return dict(do="kiln", seconds=60 * minutes, temperature=T, **({} if to is None else dict(to_temperature=to)))


def rest(seconds=60):
    return dict(name="stiffen", step=[dict(do="rest", seconds=seconds)])


CRACK = dict(do="crack off", seconds=1, height=NECK)
SOAK = dict(name="soak", step=[CRACK, kiln(510, 30)])
COOL = [dict(name="cool", step=[kiln(370, 60, 30), kiln(30, 60)])]
DOWN = [dict(name="anneal", step=[kiln(510, 60, 370)])] + COOL
BENCH = dict(do="wait", seconds=3 * 3600)
# name -> (what was done, stages after the hot shop)
WAYS = {
    "annealed": ("30 min at 510 C, 60 min down to 370 C, 60 min down to room temperature", [rest(), SOAK] + DOWN),
    "left on the bench": ("cracked off and stood on the bench", [rest(), dict(name="bench", step=[CRACK, BENCH])]),
    "annealer at 420 C": ("the annealer 90 C too cold",
                          [rest(), dict(name="soak", step=[CRACK, kiln(420, 30)]),
                           dict(name="anneal", step=[kiln(420, 30, 370)])] + COOL),
    "taken out at 510 C": ("soaked, then stood on the bench", [rest(), SOAK, dict(name="bench", step=[BENCH])]),
    "ramp in 3 min": ("the annealer dropped from 510 to 370 C in 3 min, not 60",
                      [rest(), SOAK, dict(name="anneal", step=[kiln(510, 3, 370)])] + COOL),
    "cold before the annealer, soak 3 min": ("400 s on the bench first, then a 3 min soak",
                                             [rest(400), dict(name="soak", step=[CRACK, kiln(510, 3)])] + DOWN),
    "cold before the annealer": ("400 s on the bench first, then the full soak", [rest(400), SOAK] + DOWN),
    "annealer at 600 C": ("the annealer 90 C too hot",
                          [rest(), dict(name="soak", step=[CRACK, kiln(600, 30)]),
                           dict(name="anneal", step=[kiln(600, 90, 370)])] + COOL),
    "put away soft": ("15 s on the bench, not 60", [rest(15), SOAK] + DOWN),
}


def slug(name):
    return name.replace(" ", "_").replace(",", "")


def hot_vase():
    from glass_fem.control import run, schedule
    from glass_fem.state import load_snapshot
    if os.path.exists(HOT):
        return load_snapshot(HOT)
    return run.simulate(schedule.load(os.path.join(ROOT, "pieces", "vase.toml"))).stages[-1].state


def _run(name):
    from glass_fem import materials
    from glass_fem.control import run, schedule, shape
    from glass_fem.failure import tier_b
    from glass_fem.state import Params, save_snapshot
    with open(os.path.join(ROOT, "pieces", "vase.toml"), "rb") as f:
        data = tomllib.load(f)
    data["stage"] = WAYS[name][1]
    t, start = time.perf_counter(), hot_vase()
    r = run.simulate(schedule.parse(data), start=start)
    end, P = r.stages[-1].state, Params(materials.system96())
    off = next(q for q in r.log if q["standing"])
    save_snapshot(os.path.join(OUT, slug(name) + ".npz"), end)
    return name, dict(
        did=WAYS[name][0], tension=shape.tension(end), surface=tier_b.evaluate(end, P).peak,
        crack_margin=float(r.monitor.history("crack")[1].min()), events=sorted({e.kind for e in r.events}),
        height=float(np.ptp(end.x[:, 1])), widest=2 * float(end.x[:, 0].max()),
        cracked_off_at=off["hottest"], coolest_then=off["coldest"], T=[float(end.T.min()), float(end.T.max())],
        seconds=time.perf_counter() - t,
        history=[[q["t"] - float(start.t), q["tension"], 0.5 * (q["coldest"] + q["hottest"]), q["around"]]
                 for q in r.log[::3]])


def run_all(jobs):
    os.makedirs(OUT, exist_ok=True)
    out = {}
    with mp.get_context("spawn").Pool(min(jobs, len(WAYS))) as pool:
        for name, row in pool.imap_unordered(_run, list(WAYS)):
            out[name] = row
            print(f"  {name}: {row['tension'] / 1e6:.2f} MPa left, {row['seconds']:.0f} s", flush=True)
    with open(os.path.join(OUT, "ways.json"), "w") as f:
        json.dump({k: out[k] for k in WAYS}, f)


def read():
    with open(os.path.join(OUT, "ways.json")) as f:
        return json.load(f)


def table():
    rows = read()
    tall = rows["annealed"]["height"]
    print(f"{'way of cooling':38s} {'tension left':>12s} {'at the surface':>14s} {'crack margin':>12s} {'height':>9s}")
    for name, r in sorted(rows.items(), key=lambda kv: kv[1]["tension"]):
        print(f"{name:38s} {r['tension'] / 1e6:8.2f} MPa {r['surface'] / 1e6:10.2f} MPa {r['crack_margin']:12.2f} "
              f"{1e3 * (r['height'] - tall):+6.2f} mm   {r['did']}")


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue, orange = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "axes.edgecolor": grid, "font.family": "DejaVu Sans"})
    rows = read()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", width_ratios=(1.15, 1))
    shown = {"annealed": (blue, "annealed"), "left on the bench": (orange, "left on the bench"),
             "annealer at 420 C": (ink, "annealer at 420 C")}
    for name, (color, label) in shown.items():
        t, tension, T, _ = np.array(rows[name]["history"]).T
        keep = t > 61
        a.plot(t[keep] / 60, np.maximum(tension[keep], 1e3) / 1e6, color=color, lw=2)
        a.annotate(label, (t[-1] / 60, max(tension[-1], 1e3) / 1e6), xytext=(4, 0), textcoords="offset points",
                   color=ink, va="center", fontsize=8)
    a.set(yscale="log", xlabel="minutes after the piece left the pipe", ylabel="largest tension in the glass, MPa",
          ylim=(1e-3, 60), xlim=(0, 215))
    a.set_title("Tension while it cools", loc="left", fontsize=10, color=ink)
    a.grid(True, color=grid, lw=0.6)
    a.spines[["top", "right"]].set_visible(False)
    order = sorted(rows, key=lambda k: rows[k]["tension"])
    tall = rows["annealed"]["height"]
    y = np.arange(len(order))
    b.barh(y, [rows[k]["tension"] / 1e6 for k in order], height=0.55, color=blue)
    for i, k in enumerate(order):
        sank = 1e3 * (tall - rows[k]["height"])
        b.text(rows[k]["tension"] / 1e6 + 0.4, i, f"{rows[k]['tension'] / 1e6:.1f}"
               + (f"   slumped {sank:.1f} mm" if sank > 0.2 else ""), va="center", fontsize=8, color=ink)
    b.set_yticks(y, order, color=ink)
    b.set(xlabel="tension left in the cold glass, MPa", xlim=(0, 1.25 * max(r["tension"] for r in rows.values()) / 1e6))
    b.set_title("What each way of cooling leaves", loc="left", fontsize=10, color=ink)
    b.grid(True, axis="x", color=grid, lw=0.6)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    b.spines[["top", "right", "left"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "notebook", "figures", "annealing." + ext), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "table", "figure"])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    {"run": lambda: run_all(args.jobs), "table": table, "figure": figure}[args.what]()
