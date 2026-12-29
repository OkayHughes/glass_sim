"""Reference map and render path: V2 through the map, V8, canes, dye grids and Blender."""
import os
import sys

import numpy as np
import pytest
from shapes import cylinder, hanging_gob

from glass_fem import materials
from glass_fem.mesh.remesh import RemeshOptions, remesh
from glass_fem.refmap import MapError, RefMap, cartesian, cylindrical, outline, signed_distance
from glass_fem.render.export import (Cane, DyeGrid, cane_mesh, dye_grid, glass_surface, mesh_volume,
                                     spaced)
from glass_fem.state import GRIP_A, GRIP_B, Controls, Params, boundary_condition, make_state, replace
from glass_fem.step import step

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "studies"))
A, L = 0.006, 0.03
HOT = Params(materials.system96(gamma=0.0))


def twist_with_remeshing(turns, h, back=False):
    """Twist a rod that is hottest at mid-length, rebuilding its mesh after every turn."""
    s = make_state(cylinder(A, L, round(A / h), round(L / h)))
    opt = RemeshOptions(h_max=h)
    for k in range(turns * (2 if back else 1)):
        z = s.x[:, 1]       # prescribed, so that temperature transfer plays no part
        s = replace(s, T=800 + 60 * np.exp(-((z - 0.5 * L) / 0.01) ** 2))
        bcs = np.stack([boundary_condition(GRIP_A, vr=0, vz=0, spin=0),
                        boundary_condition(GRIP_B, vr=0, vz=0, spin=2 * np.pi * (1 if k < turns else -1))])
        s = step(s, Controls(dt=np.array(1.0), bcs=bcs), HOT)
        assert s.diag.converged
        s = remesh(s, opt)
    return s


def exact_twist(z):
    """1D solution: the rate is proportional to 1 / viscosity along a uniform rod."""
    t = np.linspace(0, L, 20001)
    eta = np.asarray(materials.viscosity(HOT.glasses, 0, 800 + 60 * np.exp(-((t - 0.5 * L) / 0.01) ** 2)))
    f = np.concatenate([[0], np.cumsum(0.5 * (1 / eta[1:] + 1 / eta[:-1]))])
    return np.interp(z, t, f / f[-1])


def test_v8_color_edge_width_is_independent_of_the_mesh():
    """A color edge that ramps over 0.1 rad where the glass was born, seen after 20 turns.

    On the surface, along the axis, it should be 0.1 / (d twist / dz) wide.
    """
    z = np.linspace(0.3 * L, 0.7 * L, 40001)
    rate = np.gradient(20 * 2 * np.pi * exact_twist(z), z)
    widths, offsets = [], []
    for h in (0.003, 0.002, 0.0015):
        s = twist_with_remeshing(20, h)
        R, Z, angle = RefMap(s).to_reference(np.column_stack([np.full(len(z), 0.95 * A), z])).T
        assert np.abs(R - 0.95 * A).max() < 2e-3 * A and np.abs(Z - z).max() < 2e-3 * A
        # Every 2 pi of angle the edge comes round again; measure each crossing's ramp.
        k = np.arange(np.ceil(angle.min() / (2 * np.pi)), np.floor(angle.max() / (2 * np.pi)))
        lo, hi = np.interp(2 * np.pi * k, angle, z), np.interp(2 * np.pi * k + 0.1, angle, z)
        true = 0.1 / np.interp(lo, z, rate)
        widths.append((hi - lo) / true)
        offsets.append(np.abs(angle - 20 * 2 * np.pi * exact_twist(z)).max())
    for w in widths:
        assert len(w) >= 8
        np.testing.assert_allclose(w, 1.0, atol=0.05)
    assert np.ptp([w.mean() for w in widths]) < 0.01
    assert offsets[-1] < 0.1        # rad, out of 126: the edge is also in the right place


def test_v2_map_returns_after_untwisting_with_remeshing():
    s = twist_with_remeshing(5, 0.002, back=True)
    q = s.x[s.tri[:, :3]].mean(axis=1)
    R, Z, angle = RefMap(s).to_reference(q).T
    np.testing.assert_allclose(np.column_stack([R, Z]), q, atol=2e-3 * A)
    assert np.abs(angle).max() < 0.05       # rad, after 10 turns of travel


# An exact volume-preserving deformation with 20 turns, for testing the exporter by itself.
def deformed(n=5, turns=20, a=1.4):
    s = make_state(hanging_gob(A, L, n))
    x = s.x
    return s, replace(s, x=np.column_stack([a * x[:, 0], x[:, 1] / a**2]),
                      twist=2 * np.pi * turns * (x[:, 1] / L) ** 2)


LINE = np.column_stack([np.full(40, 0.6 * A), np.zeros(40), np.linspace(0.2 * L, 0.95 * L, 40)])


def test_map_inverts_and_rejects_points_outside():
    _, s = deformed()
    m = RefMap(s)
    p = np.random.default_rng(1).uniform([0, 0.3 * L], [0.95 * A, 0.95 * L], (500, 2))
    r = m.to_current(p)
    np.testing.assert_allclose(m.to_reference(r[:, :2]), np.column_stack([p, r[:, 2]]), atol=1e-9)
    with pytest.raises(MapError, match="outside"):
        m.to_current([[1.2 * A, 0.5 * L]])


def test_glass_surface_is_watertight_and_keeps_volume():
    from glass_fem.energies import solid
    _, s = deformed()
    m = glass_surface(s)
    e = np.concatenate([m.tris[:, [0, 1]], m.tris[:, [1, 2]], m.tris[:, [2, 0]]])
    key = e[:, 0] * len(m.verts) + e[:, 1]
    assert len(np.unique(key)) == len(key)                                  # consistent sides
    assert set(key) == set(e[:, 1] * len(m.verts) + e[:, 0])                # no open edges
    assert mesh_volume(m) == pytest.approx(float(np.sum(solid.volume(s.x[s.tri]))), rel=5e-4)


def test_twisted_cane_keeps_its_volume_and_stays_inside():
    s0, s = deformed()
    c = Cane(LINE, 4e-4)
    a, b = cane_mesh(RefMap(s0), c), cane_mesh(RefMap(s), c)
    assert mesh_volume(a) == pytest.approx(np.pi * 4e-4**2 * 0.75 * L, rel=2e-3)
    assert mesh_volume(b) == pytest.approx(mesh_volume(a), rel=3e-3)
    assert signed_distance(outline(s), cylindrical(b.verts)[:, [0, 2]]).max() < 0
    with pytest.raises(ValueError, match="rings"):
        cane_mesh(RefMap(s), c, max_rings=50)
    with pytest.raises(MapError, match="outside"):
        cane_mesh(RefMap(s), Cane(LINE * [1.65, 1, 1], 4e-4))


def test_dye_is_conserved_and_agrees_with_cane_meshes():
    """The same canes by both routes: as shapes, and as absorption in a grid."""
    s0, s = deformed(turns=1)
    lines, rad = spaced(LINE, 3), 1.2e-3

    def pattern(P):
        out = np.zeros((len(P), 3))
        for q in lines:
            inside = (np.hypot(P[:, 0] - q[0, 0], P[:, 1] - q[0, 1]) < rad) \
                & (P[:, 2] > q[0, 2]) & (P[:, 2] < q[-1, 2])
            out[inside, 0] = 100.0
        out[:, 1] = 50 * (1 + np.sin(P[:, 0] / 1e-3))
        out[:, 2] = 80.0
        return out

    before, after = (dye_grid(q, pattern, 4e-4, samples=4) for q in (s0, s))
    np.testing.assert_allclose(after.total(), before.total(), rtol=0.01)
    meshes = [cane_mesh(RefMap(s), Cane(q, rad), sides=48) for q in lines]
    assert after.total()[0] / 100 == pytest.approx(sum(map(mesh_volume, meshes)), rel=0.01)
    # And in the same place: every ring center lies in dyed cells.
    for m in meshes:
        c = m.verts[:-2].reshape(-1, 48, 3).mean(axis=1)[5:-5]
        i = np.round((c - after.origin) / after.cell).astype(int)
        assert after.absorption[i[:, 0], i[:, 1], i[:, 2], 0].min() > 90
    # Nothing outside the glass.
    i = np.argwhere(after.absorption[..., 2] > 0)
    d = signed_distance(outline(s), cylindrical(after.origin + i * after.cell)[:, [0, 2]])
    assert d.max() < after.cell


@pytest.mark.skipif(not os.path.exists(os.environ.get(
    "BLENDER", "/Applications/Blender4.3.app/Contents/MacOS/Blender")), reason="needs Blender")
def test_blender_absorbs_by_beer_lambert(tmp_path):
    from cane_vessel import render
    cell, n = 5e-4, 40
    a = np.zeros((n, n, n, 3), np.float32)
    a[8:32, 8:32, 8:20] = [100.0, 30.0, 0.0]        # a block 12 mm deep, lower half
    d = DyeGrid(a, np.array([0.01, -0.02, 0.03]), cell)
    np.savez(tmp_path / "s.npz", dye=d.absorption, dye_origin=d.origin, dye_cell=d.cell)
    render(str(tmp_path / "s.npz"), str(tmp_path / "o.npy"), "--absorption-test", "--size", "80",
           "--samples", "64")
    px = np.load(tmp_path / "o.npy")
    np.testing.assert_allclose(px[20:36, 24:56].mean((0, 1)), np.exp(-np.array([100, 30, 0]) * 0.012), rtol=0.02)
    np.testing.assert_allclose(px[46:, :], 1.0, atol=1e-3)
