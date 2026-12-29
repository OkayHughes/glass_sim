"""Task 7: a gather with embedded white canes is twisted against a pad, blown and rendered.

    uv run python studies/cane_vessel.py OUT_DIR canes|cast|both [Blender arguments]

`canes` has opaque canes as shapes, `cast` a color gradient as a dye grid, `both` adds transparent
colored canes to the two. The simulation is reused if OUT_DIR already holds its snapshot.
"""
import os
import subprocess
import sys

import numpy as np

from glass_fem import materials
from glass_fem import tools as tl
from glass_fem.mesh.generate import Segment, line, mesh_region
from glass_fem.mesh.remesh import RemeshOptions
from glass_fem.refmap import cartesian, cylindrical
from glass_fem.render import export
from glass_fem.state import (AXIS, BONDED, CAVITY, FREE, PIPE, R_GAS, Controls, Params,
                             boundary_condition, load_snapshot, make_state, replace,
                             save_snapshot)
from glass_fem.step import advance

INNER, OUTER, TOP = 0.005, 0.014, 0.040     # bubble radius, gather radius, pipe height


def gather(h=0.003, T=930.0):
    def cap(r, rev=False):
        def f(s):
            a = 0.5 * np.pi * (1 - np.asarray(s) if rev else np.asarray(s))
            return np.column_stack([r * np.sin(a), OUTER - r * np.cos(a)])
        return f
    n = lambda length: max(2, round(length / h))
    a, b = INNER, OUTER
    return make_state(mesh_region([
        Segment(cap(b), n(1.57 * b), FREE), Segment(line([b, b], [b, TOP]), n(TOP - b), FREE),
        Segment(line([b, TOP], [a, TOP]), n(b - a), BONDED, PIPE),
        Segment(line([a, TOP], [a, b]), n(TOP - b), CAVITY),
        Segment(cap(a, True), n(1.57 * a) + 2, CAVITY),
        Segment(line([0, b - a], [0, 0]), n(b - a), BONDED, AXIS)], 0.6 * h * h), T=T)


def simulate(h=0.003, log=print):
    s = gather(h)
    P = Params(materials.system96())
    n0 = 101325 * (np.pi * INNER**2 * (TOP - OUTER) + 2 / 3 * np.pi * INNER**3) / (R_GAS * 293.15)
    s = replace(s, gas_n=np.array([n0, 0, 0, 0]))
    base = dict(dt=np.array(0.01), bcs=boundary_condition(PIPE, vr=0, vz=0, spin=0)[None],
                gauge=np.array([np.nan, 0, 0, 0]))
    opt = RemeshOptions(h_max=h)

    def stage(name, s, t, **kw):
        s = advance(s, Controls(**base, **kw), P, float(s.t) + t, remesh=opt)
        log(f"{name}: nodes {len(s.x)}, twist {np.ptp(s.twist) / (2 * np.pi):.2f} turns, widest "
            f"{1e3 * s.x[:, 0].max():.1f} mm, tip {1e3 * s.x[:, 1].min():.1f} mm")
        return s

    # A pad closed around the lower side of the gather holds it while the pipe turns.
    pad = tl.jacks((OUTER + 0.0043, OUTER), radius=0.004, velocity=(-0.001, 0), during=(0, 0.8),
                   slip=1e7, fraction=1.0)
    s = stage("twist", s, 3.0, tools=tl.toolset(pad), omega=np.array(2 * np.pi * 0.25))
    s = stage("round", s, 1.5)
    s = stage("blow", s, 5.0, breath=np.array([22 * n0 / 5, 0, 0, 0]))
    return stage("settle", s, 0.5)


def cane_path(depth, start=0.0025, k=80):
    """A line `depth` under the gather's surface, from near the tip to just short of the pipe."""
    r = OUTER - depth
    a0 = np.arcsin(start / r)
    bend = r * (0.5 * np.pi - a0)
    s = np.linspace(0, bend + TOP - 0.0005 - OUTER, k)
    a = np.minimum(a0 + s / r, 0.5 * np.pi)
    return np.column_stack([r * np.sin(a), 0 * a, OUTER - r * np.cos(a) + np.maximum(s - bend, 0)])


def render(scene, image, *args):
    blender = os.environ.get("BLENDER", "/Applications/Blender4.3.app/Contents/MacOS/Blender")
    script = os.path.join(os.path.dirname(export.__file__), "blender_scene.py")
    out = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                          script, "--", scene, image, *args], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stdout[-2000:] + out.stderr[-2000:])


def cast_color(P):
    """Absorption (1/m) where the glass was born: blue rising from the tip, amber petals above."""
    z = P[:, 2]
    amber = np.clip((z - 0.012) / 0.026, 0, 1) * (0.5 + 0.5 * np.cos(6 * np.arctan2(P[:, 1], P[:, 0])))
    blue = np.clip(1 - z / 0.03, 0, 1)
    return blue[:, None] * [260, 90, 12] + amber[:, None] * [12, 110, 330]


def design(name, state):
    """(canes, dye grid or None)"""
    canes, dye = [], None
    if name == "canes":
        canes = [export.Cane(p, 0.0006) for p in export.spaced(cane_path(0.0015), 12)]
    if name == "both":
        canes = [export.Cane(p, 0.00045) for p in export.spaced(cane_path(0.0012), 6)]
        between = cartesian(cylindrical(cane_path(0.0045, start=0.004)) + [0, np.pi / 6, 0])
        canes += [export.Cane(p, 0.0011, opaque=False, absorption=(20, 900, 700))
                  for p in export.spaced(between, 6)]
    if name in ("cast", "both"):
        dye = export.dye_grid(state, cast_color, 2.5e-4)
    return canes, dye


if __name__ == "__main__":
    folder, name, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(folder, exist_ok=True)
    snapshot = f"{folder}/state.npz"
    if not os.path.exists(snapshot):
        save_snapshot(snapshot, simulate())
    state = load_snapshot(snapshot)
    export.write_scene(f"{folder}/{name}.npz", state, *design(name, state))
    render(f"{folder}/{name}.npz", f"{folder}/{name}.png", *args)
