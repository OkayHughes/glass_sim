"""Turn a solid state into render geometry: glass surface, cane meshes and dye grids.

Canes are closed surfaces described where the glass was born and carried through the reference
map, so their edges stay sharp at any resolution. Gradients and cast patterns become absorption
grids, sampled by carrying each grid cell back to where its glass was born. Both use one map.
"""
from typing import Callable, NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates

from ..refmap import RefMap, cartesian, cylindrical, outline, signed_distance


class Mesh(NamedTuple):
    verts: np.ndarray    # (n, 3)
    tris: np.ndarray     # (m, 3), normals outward


def mesh_volume(mesh):
    a, b, c = (mesh.verts[mesh.tris[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def _bridge(rows):
    """Triangles between consecutive closed rings of vertex indices (n, sides)."""
    a, b = rows[:-1], rows[1:]
    a1, b1 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    return np.concatenate([np.stack([a, a1, b1], -1).reshape(-1, 3),
                           np.stack([a, b1, b], -1).reshape(-1, 3)])


# Glass surface -------------------------------------------------------------------------------
def glass_surface(state, spacing=2e-4, around=512, corner=0.6):
    """Watertight surface of revolution through the smooth (cubic) boundary."""
    p = outline(state, per_edge=2)      # nodes and midsides, on the simulated boundary
    on_axis = p[:, 0] < 1e-12
    if on_axis.any():                   # start after the axis, so the profile is one open curve
        first = np.flatnonzero(on_axis & ~np.roll(on_axis, -1))[0]
        p = np.roll(p, -first, axis=0)
        p = p[:len(p) - (p[1:, 0] < 1e-12).sum() + 1]
    else:
        p = np.vstack([p, p[:1]])
    d = np.diff(p, axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    cuts = np.concatenate([[0], np.flatnonzero(turn > corner) + 1, [len(p) - 1]])
    curve = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        q = p[a:b + 1]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        bc = ["not-a-knot"] * 2
        if len(q) > 3:                  # horizontal tangent where the profile meets the axis
            flat = lambda sign: (1, np.array([sign, 0.0]))
            bc = [flat(1.0) if q[0, 0] < 1e-12 else "not-a-knot",
                  flat(-1.0) if q[-1, 0] < 1e-12 else "not-a-knot"]
        t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / spacing)) + 1))
        curve.append((CubicSpline(s, q, bc_type=tuple(bc)) if len(q) > 3 else
                      lambda t, s=s, q=q: np.column_stack([np.interp(t, s, q[:, k]) for k in (0, 1)]))(t)[:-1])
    closed = not on_axis.any()
    curve = np.vstack(curve + ([] if closed else [p[-1:]]))
    phi = 2 * np.pi * np.arange(around) / around
    ring = curve if closed else curve[1:-1]
    if ring[:, 0].min() <= 0:
        raise ValueError("the profile crosses the axis")
    v = np.stack([ring[:, :1] * np.cos(phi), ring[:, :1] * np.sin(phi),
                  np.broadcast_to(ring[:, 1:], (len(ring), around))], -1).reshape(-1, 3)
    rows = np.arange(len(v)).reshape(-1, around)
    if closed:
        return Mesh(v, _bridge(np.vstack([rows, rows[:1]])))
    ends = np.array([[0, 0, curve[0, 1]], [0, 0, curve[-1, 1]]])
    n = len(v)
    first, last = rows[0], rows[-1]
    fans = np.concatenate([np.stack([np.full(around, n), np.roll(first, -1), first], 1),
                           np.stack([np.full(around, n + 1), last, np.roll(last, -1)], 1)])
    return Mesh(np.vstack([v, ends]), np.concatenate([_bridge(rows), fans]))


# Canes ---------------------------------------------------------------------------------------
class Cane(NamedTuple):
    path: np.ndarray            # (k, 3) reference Cartesian center line, resampled as a spline
    radius: float
    color: tuple = (1.0, 1.0, 1.0)
    opaque: bool = True         # enamel; otherwise clear glass with `absorption`
    absorption: tuple = (0.0, 0.0, 0.0)   # 1/m per channel, for transparent canes


def cane_mesh(refmap, cane, sides=24, step=4e-4, turn=0.06, max_rings=20000):
    """Carry a cane's surface to the current shape. Rings are added until neighbours are within
    `step` of each other and the center line turns by less than `turn` (rad) between them."""
    path = np.asarray(cane.path, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    center = CubicSpline(s, path) if len(path) > 3 else \
        (lambda t: np.column_stack([np.interp(t, s, path[:, k]) for k in range(3)]))
    t = np.linspace(0, s[-1], max(9, int(s[-1] / (2 * cane.radius)) + 1))
    while True:
        x = refmap.carry(center(t))
        d = np.diff(x, axis=0)
        length = np.linalg.norm(d, axis=1)
        u = d / np.maximum(length, 1e-300)[:, None]
        bend = np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1))
        split = length > step
        split[1:] |= bend > turn
        split[:-1] |= bend > turn
        split &= length > 0.02 * step
        if not split.any():
            break
        if len(t) + split.sum() > max_rings:
            raise ValueError(f"cane needs more than {max_rings} rings; raise step or turn")
        t = np.sort(np.concatenate([t, 0.5 * (t[1:] + t[:-1])[split]]))
    c = center(t)
    tan = np.gradient(c, t, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    # Rotation-minimizing frame: project the previous normal, so the tube does not spin.
    e = np.empty_like(tan)
    seed = np.eye(3)[np.abs(tan[0]).argmin()]
    for i in range(len(t)):
        seed = seed - tan[i] * (seed @ tan[i])
        seed /= np.linalg.norm(seed)
        e[i] = seed
    f = np.cross(tan, e)
    a = 2 * np.pi * np.arange(sides) / sides
    # Circumscribe slightly, so the polygon has the circle's area.
    rho = cane.radius * np.sqrt(2 * np.pi / (sides * np.sin(2 * np.pi / sides)))
    ring = c[:, None] + rho * (np.cos(a)[:, None] * e[:, None] + np.sin(a)[:, None] * f[:, None])
    v = refmap.carry(np.vstack([ring.reshape(-1, 3), c[:1], c[-1:]]))
    rows = np.arange(len(t) * sides).reshape(-1, sides)
    n = rows.size
    caps = np.concatenate([np.stack([np.full(sides, n), np.roll(rows[0], -1), rows[0]], 1),
                           np.stack([np.full(sides, n + 1), rows[-1], np.roll(rows[-1], -1)], 1)])
    return Mesh(v, np.concatenate([_bridge(rows), caps]))


# Dye grids -----------------------------------------------------------------------------------
class DyeGrid(NamedTuple):
    absorption: np.ndarray   # (nx, ny, nz, 3) float32, 1/m
    origin: np.ndarray       # center of cell (0, 0, 0)
    cell: float

    def total(self):
        """Volume integral of absorption: the amount of colorant, which deformation conserves."""
        return self.absorption.sum((0, 1, 2), dtype=float) * self.cell**3


def dye_grid(state, pattern: Callable, cell, samples=2, max_cells=2e8, refmap=None):
    """Absorption of the glass at each cell of a cubic grid.

    pattern(P) takes reference Cartesian points (n, 3) and returns absorption (n, 3) in 1/m. Each
    cell averages samples^3 points, weighted by how much of the point's surroundings is glass.
    """
    refmap = refmap or RefMap(state)
    poly = outline(state)
    r1, z0, z1 = poly[:, 0].max(), poly[:, 1].min(), poly[:, 1].max()
    fine = cell / samples
    half = int(np.ceil(r1 / cell)) + 1
    nz = int(np.ceil((z1 - z0) / cell)) + 2
    n = 2 * half
    if n * n * nz > max_cells:
        raise ValueError(f"{n * n * nz:.2g} cells; raise cell or max_cells")
    origin = np.array([-(half - 0.5) * cell] * 2 + [z0 - 0.5 * cell])

    # The map depends on (r, z) only: tabulate it, continued a little past the surface.
    h = 0.5 * fine
    zs = np.arange(z0 - 4 * fine, z1 + 4 * fine, h)
    rs = np.arange(0, r1 + 4 * fine, h)
    grid = np.stack(np.meshgrid(rs, zs, indexing="ij"), -1).reshape(-1, 2)
    d = signed_distance(poly, grid)
    near = d < 2.5 * h + 0.5 * fine
    table = np.zeros((len(grid), 4))
    table[:, 3] = np.clip(0.5 - d / fine, 0, 1)
    table[near, :3] = refmap.to_reference(grid[near], slack=3 * fine)
    table = table.reshape(len(rs), len(zs), 4)

    sub = (np.arange(samples) + 0.5) / samples - 0.5
    along = origin[0] + cell * (np.arange(n)[:, None] + sub).ravel()      # fine x (and y)
    x, y = np.meshgrid(along, along, indexing="ij")
    r, theta = np.hypot(x, y).ravel(), np.arctan2(y, x).ravel()
    out = np.zeros((n, n, nz, 3), np.float32)
    keep = np.flatnonzero(r < rs[-1] - 2 * h)
    for k in range(nz):
        acc = np.zeros((n * n, 3))
        for dz in sub:
            zc = origin[2] + cell * (k + dz)
            at = np.stack([r[keep] / h, np.full(len(keep), (zc - zs[0]) / h)])
            frac = map_coordinates(table[..., 3], at, order=1)
            on = frac > 0
            if not on.any():
                continue
            R, Z, a = (map_coordinates(table[..., j], at[:, on], order=1) for j in range(3))
            P = cartesian(np.column_stack([np.maximum(R, 0), theta[keep][on] - a, Z]))
            value = np.asarray(pattern(P), float) * frac[on, None]
            i, j = np.divmod(keep[on], n * samples)
            idx = (i // samples) * n + j // samples
            for ch in range(3):
                acc[:, ch] += np.bincount(idx, value[:, ch], n * n)
        out[:, :, k] = (acc / samples**3).reshape(n, n, 3)
    return DyeGrid(out, origin, float(cell))


def write_scene(path, state, canes=(), dye=None, ior=1.52, tint=(0.0, 0.0, 0.0)):
    """One .npz with everything `blender_scene.py` needs. Lengths in meters."""
    refmap = RefMap(state)
    data = dict(ior=ior, tint=np.array(tint), n_canes=len(canes))
    g = glass_surface(state)
    data |= dict(glass_v=g.verts, glass_f=g.tris)
    for i, c in enumerate(canes):
        m = cane_mesh(refmap, c)
        data |= {f"cane{i}_v": m.verts, f"cane{i}_f": m.tris, f"cane{i}_color": np.array(c.color),
                 f"cane{i}_opaque": c.opaque, f"cane{i}_absorption": np.array(c.absorption)}
    if dye is not None:
        data |= dict(dye=dye.absorption, dye_origin=dye.origin, dye_cell=dye.cell)
    np.savez(path, **data)


def spaced(path, count):
    """`count` copies of a path (k, 3), turned evenly about the axis."""
    c = cylindrical(path)
    return [cartesian(c + [0, 2 * np.pi * i / count, 0]) for i in range(count)]
