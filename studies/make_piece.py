"""Task 9: make a piece from a problem file, and compare each stage with its goal.

    uv run python studies/make_piece.py pieces/vase.toml OUT_DIR [--h 3] [--interval 0.1]

Writes NAME.png and NAME.pdf, and one snapshot per stage for the other studies.
"""
import argparse
import os
import time

import numpy as np

from glass_fem.control import run, schedule
from glass_fem.control.shape import ends, tension
from glass_fem.refmap import outline
from glass_fem.state import save_snapshot


def figure(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue, orange = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": grid})
    shapes = [("gather", result.start, None, None)] + [
        (r.stage.name, r.state, r.stage.goal, r) for r in result.stages]
    n = len(shapes)
    fig = plt.figure(figsize=(1.9 * n, 5.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.15, 1))
    ax = top.subplots(1, n, sharex=True, sharey=True)
    widest = 1.12e3 * max(s.x[:, 0].max() for _, s, _, _ in shapes)
    for q, (name, s, goal, r) in zip(ax, shapes):
        p = 1e3 * (np.array([0, ends(s)[1]]) - outline(s)) * [-1, 1]
        for side in (1, -1):
            q.fill(side * p[:, 0], p[:, 1], color=blue, alpha=0.35, lw=0)
            if goal is not None and goal.points is not None:
                c, _ = goal.curve()
                q.plot(side * 1e3 * c[:, 0], 1e3 * c[:, 1], color=orange, lw=1.4)
        note = "" if r is None or goal is None else \
            f"\noff by up to {1e3 * r.error:.1f} mm" if goal.points is not None else \
            f"\nholds {tension(s) / 1e6:.1f} MPa"
        q.set_title(name + note, fontsize=9)
        q.set(aspect="equal", xlim=(-widest, widest))
        q.spines[:].set_visible(False)
    ax[0].invert_yaxis()
    ax[0].set_ylabel("mm below the pipe")
    top.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=blue, alpha=0.35, lw=0, label="glass"),
                        plt.Line2D([], [], color=orange, lw=1.4, label="goal")],
               loc="outside lower center", ncols=2, frameon=False)
    t = np.array([e["t"] for e in result.log])
    a, b = bottom.subplots(1, 2, sharex=True)
    a.fill_between(t, [e["coldest"] for e in result.log], [e["hottest"] for e in result.log],
                   color=blue, alpha=0.35, lw=0)
    a.set(ylabel="coldest to hottest glass, °C", xlabel="seconds")
    b.plot(t, [1e3 * e["widest"] for e in result.log], color=blue, lw=2)
    b.set(ylabel="widest diameter, mm", xlabel="seconds", ylim=(0, None))
    start = float(result.start.t)
    for q in (a, b):
        q.grid(axis="y", color=grid, lw=0.6)
        q.spines[["top", "right"]].set_visible(False)
        at = start
        for r in result.stages:
            q.axvline(at, color=grid, lw=0.8, zorder=0)
            q.text(at + 0.3, 1.01, r.stage.name, transform=q.get_xaxis_transform(), color=soft, fontsize=7,
                   rotation=25)
            at += r.stage.seconds
        q.set_xlim(start, at)
        off = [e["t"] for e in result.log if e["standing"]]
        if off:     # hours in the annealer after a minute at the bench: stretch the time before the cut
            q.set_xscale("symlog", linthresh=off[0], linscale=2.5)
            q.set_xlim(start, at)
    fig.savefig(path + ".png", dpi=110)
    fig.savefig(path + ".pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("out")
    ap.add_argument("--h", type=float, default=3.0, help="element size, mm")
    ap.add_argument("--interval", type=float, default=0.1, help="s between control decisions")
    o = ap.parse_args()
    clock = time.time()
    problem = schedule.load(o.problem)
    result = run.simulate(problem, 1e-3 * o.h, o.interval, say=lambda text: print(text, flush=True))
    base = os.path.join(o.out, os.path.splitext(os.path.basename(o.problem))[0])
    for i, r in enumerate(result.stages, 1):
        save_snapshot(f"{base}_{i}_{r.stage.name.replace(' ', '_')}.npz", r.state)
    figure(result, base)
    for e in result.events:
        print(f"{e.t:.1f} s: {e.kind} at {np.round(1e3 * np.asarray(e.where), 1)} mm")
    print(f"{len(result.breaches)} limits broken, {len(result.events)} failure events, "
          f"{time.time() - clock:.0f} s to run")
