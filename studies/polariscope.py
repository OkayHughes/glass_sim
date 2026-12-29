"""View snapshots through the virtual polariscope.

    uv run python studies/polariscope.py OUT.png SNAPSHOT.npz [SNAPSHOT.npz ...] [--tilt 20]

One row per piece: crossed polarizers, circular polarizers, and with the full-wave tint plate.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from glass_fem.render import polariscope
from glass_fem.state import load_snapshot

VIEWS = {"plane": "Crossed polarizers", "circular": "Circular polarizers", "tint": "Tint plate"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("snapshots", nargs="+")
    ap.add_argument("--tilt", type=float, default=20.0)
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--exposure", type=float, default=1.0)
    o = ap.parse_args()
    n = len(o.snapshots)
    fig, ax = plt.subplots(n, 3, figsize=(10.5, 3.6 * n), squeeze=False, layout="constrained")
    for row, path in zip(ax, o.snapshots):
        name = os.path.splitext(os.path.basename(path))[0]
        jones, length, delay, _ = polariscope.trace(load_snapshot(path), o.size, o.tilt)
        print(f"{name}: largest net retardation {1e9 * delay.max():.0f} nm")
        for q, (view, title) in zip(row, VIEWS.items()):
            q.imshow(polariscope.picture(jones, length, view, exposure=o.exposure))
            q.set(xticks=[], yticks=[], title=f"{name}: {title.lower()}")
            q.spines[:].set_visible(False)
    fig.savefig(o.out, dpi=130)
