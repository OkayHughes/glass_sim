"""Task 8: the blown vessel left on the bench, or annealed. Does it crack, and what stress stays?

    uv run python studies/cooling.py OUT_DIR

Writes cooling.png and .pdf, and snapshots Bench.npz and Annealed.npz for studies/polariscope.py.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

# (kiln or room temperature in C, minutes, air convection in W/m^2/K)
SCHEDULES = {
    "Bench": [(25, 40, 15.0)],
    "Annealed": [(513, 40, 10.0)] + [(T, 10, 10.0) for T in range(500, 340, -12)]
    + [(T, 5, 10.0) for T in range(340, 20, -25)] + [(25, 30, 10.0)],
}


def run(name, h=0.003, dT=15.0):
    import cane_vessel
    from glass_fem import materials, step
    from glass_fem.failure import events, tier_b
    from glass_fem.mesh.remesh import RemeshOptions
    from glass_fem.state import PIPE, Controls, Params, boundary_condition
    from glass_fem.thermal import environment
    step.TARGET_DT = dT
    P = Params(materials.system96())
    s = cane_vessel.simulate(h, log=lambda *a: None)
    t0, w, hist = float(s.t), time.time(), []

    def look(q):
        b = tier_b.evaluate(q, P)
        hist.append((float(q.t) - t0, b.peak, b.risk, q.T.min(), q.T.max()))
    log = events.Monitor(P, then=look)
    for zone, minutes, conv in SCHEDULES[name]:
        env = environment.uniform(np.array([zone, zone, conv]))
        c = Controls(dt=np.array(0.1), bcs=boundary_condition(PIPE, vr=0, vz=0, spin=0)[None], env=env,
                     gauge=np.array([0.0, 0, 0, 0]))       # the pipe is open while it cools
        s = step.advance(s, c, P, float(s.t) + 60 * minutes, callback=log, remesh=RemeshOptions(h_max=h))
    return dict(name=name, h=h, dT=dT, hist=np.array(hist), wall=time.time() - w, state=s, x=s.x, tri=s.tri,
                corner=tier_b.principal(tier_b.corner_stress(s)).max(-1),
                events=[(e.t - t0, e.kind, tuple(e.where), e.value) for e in log.events])


def describe(r):
    H = r["hist"]
    return (f"{r['name']:9s} h {1e3 * r['h']:.1f} mm dT {r['dT']:.0f} K: {len(H)} steps, {r['wall']:.0f} s; "
            f"peak surface tension {H[:, 1].max() / 1e6:.1f} MPa at {H[H[:, 1].argmax(), 0]:.0f} s, "
            f"{H[-1, 1] / 1e6:.2f} MPa left at {H[-1, 3]:.0f}-{H[-1, 4]:.0f} C; largest inside "
            f"{r['corner'].max() / 1e6:.2f} MPa; crack risk {H[:, 2].max():.2g}; events {r['events']}")


def figure(bench, kiln, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, soft, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": grid})
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.4), layout="constrained", width_ratios=(1, 1, 1.5))
    blues = LinearSegmentedColormap.from_list("tension", ["#eef4fd", "#257de0", "#0b2f5c"])
    for q, r in zip(ax, (bench, kiln)):
        x = 1e3 * r["x"][r["tri"][:, :3]].reshape(-1, 2)
        m = q.tripcolor(*x.T, np.arange(len(x)).reshape(-1, 3), np.maximum(r["corner"], 0).ravel() / 1e6,
                        shading="gouraud", cmap=blues, vmin=0, vmax=40)
        q.set(aspect="equal", title=r["name"], xlabel="radius, mm")
        q.spines[:].set_visible(False)
    ax[0].set_ylabel("height, mm")
    fig.colorbar(m, ax=ax[:2], label="tension left when cold, MPa", shrink=0.8)
    for r, color, up in ((bench, "#257de0", 1), (kiln, "#f47230", 1)):
        t, s = r["hist"][:, 0] / 60, r["hist"][:, 1] / 1e6
        ax[2].plot(t, s, color=color, lw=2, label=r["name"])
        ax[2].annotate(r["name"], (t[-1], s[-1]), (4, 4), textcoords="offset points", va="bottom")
    ax[2].set(xlabel="minutes after blowing", ylabel="largest surface tension, MPa", ylim=(0, 48),
              xlim=(0, 1.2 * kiln["hist"][-1, 0] / 60))
    ax[2].grid(axis="y", color=grid, lw=0.6)
    ax[2].spines[["top", "right"]].set_visible(False)
    ax[2].legend(frameon=False, loc="upper right")
    fig.savefig(path + ".png", dpi=110)
    fig.savefig(path + ".pdf")


if __name__ == "__main__":
    jobs = [("Bench", 0.003, 15.0), ("Annealed", 0.003, 15.0), ("Bench", 0.003, 5.0), ("Bench", 0.002, 15.0)]
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(run, *zip(*jobs)))
    for r in out:
        print(describe(r))
    figure(out[0], out[1], f"{sys.argv[1]}/cooling")
    from glass_fem.state import save_snapshot
    for r in out[:2]:
        save_snapshot(f"{sys.argv[1]}/{r['name']}.npz", r["state"])
