"""Task 6 exit gate: where does the shell model visibly depart from the solid model?

    uv run python studies/shell_vs_solid.py run OUT.npz [main|steps|mesh|grip]
    uv run python studies/shell_vs_solid.py report DIR     # reads DIR/{main,steps,mesh,grip}.npz

The piece is a closed-bottom tube: a hemisphere and a straight part, mid-surface radius 20 mm. Its
top is a symmetry plane, or a rigid pipe grip in the `grip` runs. Each operation is run on the solid model and on both shell forms.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

R, STRAIGHT = 0.02, 0.03
RATIOS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
CASES = ("blow", "chilled blow", "sag", "jack", "paddle")
VISIBLE_SHAPE, VISIBLE_THICKNESS = 0.01, 0.05
ARC = 0.5 * np.pi * R
BASIC_COLOR = "#f47230"


def mid(u):
    s = np.asarray(u) * (ARC + STRAIGHT)
    a = np.minimum(s, ARC) / R
    return np.column_stack([R * np.sin(a), -R * np.cos(a) + np.maximum(s - ARC, 0)])


def normal(u):
    a = np.minimum(np.asarray(u) * (ARC + STRAIGHT), ARC) / R
    return np.column_stack([np.sin(a), -np.cos(a)])


def setup(case, h):
    """(controls, end time, temperature as a function of depth/h in [-1/2, 1/2])"""
    from glass_fem import tools as tl
    from glass_fem.state import PIPE, R_GAS, Controls, boundary_condition
    from glass_fem.thermal import environment
    kw = dict(dt=np.array(0.01), bcs=boundary_condition(PIPE, vr=0, vz=0)[None])
    T, t_end = lambda d: 0 * d + 930.0, 3.0
    if case in ("blow", "chilled blow"):
        t_end = 4.0
        a = R - 0.5 * h
        air = np.pi * a**2 * STRAIGHT + 2 / 3 * np.pi * a**3
        n0 = 101325 * air / (R_GAS * 293.15)
        kw |= dict(gauge=np.array([np.nan, 0, 0, 0]), breath=np.array([1.5 * n0 / t_end, 0, 0, 0]))
        if case == "chilled blow":
            T = lambda d: 950.0 - 150.0 * (d + 0.5) ** 2
            # Gas is kept at its own temperature by a very small exchange, so both models get
            # the same amount of blowing.
            kw |= dict(env=environment.uniform(environment.BENCH, cavity_h=np.array(1e-6),
                                               breath_T=np.array(20.0)))
        return Controls(**kw), t_end, T, n0
    if case == "sag":
        return Controls(g_axial=np.array(-9.81), **kw), 2.5, T, 0.0
    gap = 2.5e-4
    if case == "jack":
        row = tl.jacks((R + 0.5 * h + 0.003 + gap, 0.012), velocity=(-0.002, 0), during=(0, t_end))
    else:
        row = tl.paddle((0, -R - 0.5 * h - 0.003 - gap), length=0.06, velocity=(0, 0.002),
                        during=(0, t_end))
    return Controls(tools=tl.toolset(row), **kw), t_end, T, 0.0


def solid_outline(s):
    """(outer, inner) boundary samples ordered from the bottom up."""
    from glass_fem.state import CAVITY, FREE
    t = np.linspace(-1, 1, 9)
    N = np.stack([t * (t - 1) / 2, t * (t + 1) / 2, 1 - t**2], 1)
    out = []
    for tag in (FREE, CAVITY):
        p = np.einsum("qa,eai->eqi", N, s.x[s.edges[s.edge_tag == tag]])
        out.append(np.stack([p[:, :-1], p[:, 1:]], 2).reshape(-1, 2, 2))   # segments
    return out


def crossing(p, n, seg):
    """Signed distance along the ray p + d n to the nearest crossing of the segments."""
    a, e = seg[:, 0], seg[:, 1] - seg[:, 0]
    w = a - p
    det = n[1] * e[:, 0] - n[0] * e[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (w[:, 1] * e[:, 0] - w[:, 0] * e[:, 1]) / det
        q = (n[0] * w[:, 1] - n[1] * w[:, 0]) / det
    d = d[(q >= -1e-9) & (q <= 1 + 1e-9) & np.isfinite(d)]
    return d[np.abs(d).argmin()] if len(d) else np.nan


def distance(p, seg):
    a, e = seg[:, 0], seg[:, 1] - seg[:, 0]
    t = np.clip(((p - a) * e).sum(1) / (e**2).sum(1), 0, 1)
    return np.hypot(*(a + t[:, None] * e - p).T).min()


def compare(sh, so, h):
    """(outline error / radius, thickness error) along the shell, below the clamped end."""
    a, b, _, n = (f[:, ::3].reshape(-1, 2) for f in sh.faces())
    outer, inner = solid_outline(so)
    size = outer[..., 0].max()
    keep = b[:, 1] < STRAIGHT - max(h, 0.1 * R)
    shape, thick = [], []
    for i in np.flatnonzero(keep):
        m = 0.5 * (a[i] + b[i])
        true = crossing(m, n[i], outer) - crossing(m, n[i], inner)
        shape.append(distance(b[i], outer) / size)
        thick.append(np.hypot(*(b[i] - a[i])) / true - 1)
    return np.array(shape), np.array(thick), b[keep]


def run(case, ratio, refine=1, strain=0.02, end="free"):
    from glass_fem import materials, shell
    from glass_fem.energies.shell import LEVELS
    from glass_fem.mesh.generate import mesh_mapped
    from glass_fem.mesh.remesh import RemeshOptions
    from glass_fem.state import (AXIS, BONDED, CAVITY, FREE, PIPE, SYMMETRY, Params, boundary_condition,
                                 make_state, replace)
    from glass_fem.step import StepFailure, advance
    h = ratio * R
    c, t_end, T, n0 = setup(case, h)
    top = PIPE
    if end == "free":       # a symmetry plane, which both models represent identically
        top, c = SYMMETRY, replace(c, bcs=boundary_condition(SYMMETRY, vz=0)[None])
    # Without tension under tools: it would shrink thin pieces away before the tool arrives.
    P = Params(materials.system96(**({"gamma": 0.0} if case in ("jack", "paddle") else {})))
    gas = np.array([n0, 0, 0, 0])
    nr = (2 if ratio < 0.15 else 3 if ratio < 0.4 else 5) * refine
    m = mesh_mapped(lambda u, v: tuple((mid(v.ravel()) + h * (u.ravel()[:, None] - 0.5) * normal(v.ravel())).T.reshape(2, *np.shape(u))),
                    nr, 45 * refine, [(BONDED, AXIS), (FREE, 0), (BONDED, top), (CAVITY, 0)])
    so = make_state(m)
    u = np.linspace(0, 1, 4001)
    c0 = mid(u)
    dist = np.array([np.hypot(*(c0 - p).T).argmin() for p in so.x])
    d = np.einsum("ij,ij->i", so.x - c0[dist], normal(u[dist])) / h
    so = replace(so, T=T(d), gas_n=gas)
    remeshed = ratio >= 0.2 and case in ("jack", "paddle")
    out, wall = {}, {}

    def go(name, s, **kw):
        w = time.time()
        try:
            out[name] = advance(s, c, P, t_end, dt_min=1e-5, max_strain=strain, **kw)
        except StepFailure as err:
            out[name] = None
            wall[name + " error"] = f"{type(err).__name__}: {err}"
        wall[name] = time.time() - w

    # Only thick glass under a tool needs new meshes.
    size = max(h / 3, 0.0012) / refine
    go("solid", so, remesh=RemeshOptions(h_max=size) if remeshed else None)
    n = 60 * refine
    for name, mode in (("layered", shell.LAYERED), ("basic", shell.BASIC)):
        sh = shell.make_shell(mid, h, n, (AXIS, top), dissipation=mode)
        lev = np.asarray(LEVELS) * 0.5
        go(name, replace(sh, T=np.broadcast_to(T(lev), sh.T.shape).copy(), gas_n=gas))
    res = dict(case=case, ratio=ratio, refine=refine, strain=strain, end=end, wall=wall)
    if out["solid"] is not None:
        outer, inner = solid_outline(out["solid"])
        res |= dict(outer=outer, inner=inner)
        for name in ("layered", "basic"):
            if out[name] is not None:
                shape, thick, where = compare(out[name], out["solid"], h)
                a, b, _, _ = (f.reshape(-1, 2) for f in out[name].faces())
                res[name] = dict(shape=shape, thick=thick, where=where, a=a, b=b)
    return res


RUNS = dict(main={}, steps=dict(strain=0.04), mesh=dict(refine=2), grip=dict(end="grip"))


def main(path, kind="main", cases=CASES, ratios=RATIOS, workers=6):
    kw = RUNS[kind]
    results = []
    with ProcessPoolExecutor(workers) as pool:
        todo = {pool.submit(run, c, r, **kw): (c, r) for r in ratios for c in cases}
        for f in as_completed(todo):
            j = todo[f]
            try:
                r = f.result()
            except Exception as err:
                print(kind, j, "CRASHED", repr(err)[:200], flush=True)
                continue
            results.append(r)
            line = "  ".join(f"{k}: shape {100 * r[k]['shape'].max():.2f}% thick {100 * np.abs(r[k]['thick']).max():.1f}%"
                             for k in ("layered", "basic") if k in r)
            print(f"{kind} {j[0]:13s}{j[1]:5.2f}  {line}  ", {k: v if isinstance(v, str) else round(v, 1) for k, v in r["wall"].items()}, flush=True)
    np.savez_compressed(path, results=np.array(results, dtype=object))


def load(path):
    if not os.path.exists(path):
        return {}
    rows = np.load(path, allow_pickle=True)["results"]
    return {(r["case"], r["ratio"], k): (100 * r[k]["shape"].max(), 100 * np.abs(r[k]["thick"]).max())
            for r in rows for k in ("layered", "basic") if k in r}


def threshold(table, case, model):
    """Largest ratio below which both errors stay invisible from there down to 0.05, by
    interpolation in log(ratio). None if already visible at 0.05; inf if never visible."""
    load_ = [max(np.array(table[case, r, model]) / (100 * VISIBLE_SHAPE, 100 * VISIBLE_THICKNESS))
             for r in RATIOS]
    for i in range(1, len(RATIOS)):
        if load_[i] > 1:
            if i == 1:
                return None
            f = (1 - load_[i - 1]) / (load_[i] - load_[i - 1])
            return float(np.exp((1 - f) * np.log(RATIOS[i - 1]) + f * np.log(RATIOS[i])))
    return np.inf


def report(folder, out="notebook"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(f"{out}/figures", exist_ok=True)
    runs = {k: load(f"{folder}/{k}.npz") for k in RUNS}
    main_ = runs["main"]
    ink, soft, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": soft,
                         "xtick.color": soft, "ytick.color": soft, "axes.edgecolor": grid})
    fig, ax = plt.subplots(2, len(CASES), figsize=(11, 5), sharex=True, sharey="row",
                           layout="constrained")
    style = {"layered": ("Layer by layer", "#257de0", "o"), "basic": ("Basic moments", BASIC_COLOR, "s")}
    limits = (100 * VISIBLE_SHAPE, 100 * VISIBLE_THICKNESS)
    for i, limit in enumerate(limits):
        for q, case in zip(ax[i], CASES):
            q.axhline(limit, color=soft, lw=1, ls=(0, (4, 3)))
            for model, (label, color, mark) in style.items():
                q.plot(RATIOS, [main_[case, r, model][i] for r in RATIOS], color=color, lw=2,
                       marker=mark, ms=6, mec="white", mew=1, label=label)
            q.set(xscale="log", xticks=RATIOS, xticklabels=[f"{r:g}" for r in RATIOS])
            q.minorticks_off()
            q.grid(axis="y", color=grid, lw=0.6)
            q.spines[["top", "right"]].set_visible(False)
            if i == 0:
                q.set_title(case.capitalize(), color=ink, fontsize=10)
            else:
                q.set_xlabel("wall / radius")
        ax[i, 0].text(0.02, limit, " visible", color=soft, va="bottom", fontsize=8)
    ax[0, 0].set_ylabel("outline error, % of radius")
    ax[1, 0].set_ylabel("thickness error, %")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(f"{out}/figures/shell_vs_solid.pdf")
    fig.savefig(f"{folder}/shell_vs_solid.png", dpi=110)

    rows = []
    for case in CASES:
        for model in style:
            cells = " & ".join("%.2f / %.1f" % main_[case, r, model] for r in RATIOS)
            x = threshold(main_, case, model)
            word = "$<$0.05" if x is None else "$>$0.5" if np.isinf(x) else f"{x:.2f}"
            rows.append(f"{case.capitalize()} & {model} & {cells} & {word} \\\\")
    with open(f"{out}/shell_vs_solid_table.tex", "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))
    for name in ("steps", "mesh", "grip"):
        other = runs[name]
        for k in ("layered", "basic"):
            d = [(max(abs(a - b) for a, b in [(main_[q][i], other[q][i])]), q[:2]) for i in (0, 1)
                 for q in main_ if q in other and q[2] == k]
            half = len(d) // 2
            print(name, k, "largest change: shape %.2f %s, thickness %.2f %s" % (*max(d[:half]), *max(d[half:])),
                  "| missing", [q for q in main_ if q not in other and q[2] == k])
        if other:
            print("   thresholds", {(c, k): threshold(other, c, k) for c in CASES for k in style
                                    if all((c, r, k) in other for r in RATIOS)})


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    if sys.argv[1] == "run":
        main(sys.argv[2], *sys.argv[3:4])
    else:
        report(sys.argv[2])
