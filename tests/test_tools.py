"""Task 5: tool shapes, contact, friction, conductance and jacking."""
import jax
import numpy as np
import pytest
from shapes import SYM, cylinder, half_drop, hanging_gob

from glass_fem import materials
from glass_fem import tools as tl
from glass_fem.energies import contact, solid
from glass_fem.mesh.generate import mesh_mapped
from glass_fem.mesh.remesh import RemeshOptions
from glass_fem.state import (AXIS, BONDED, FREE, GRIP_B, PIPE, SYMMETRY, Controls, Params,
                             boundary_condition, make_state, replace)
from glass_fem.step import TOOL_TRAVEL, advance, step
from glass_fem.thermal import environment as ev
from glass_fem.thermal.solid import heat_content, heat_step

ETA = 1e4
VISCOUS = Params(materials.uniform(ETA, gamma=0.0))


def volume(s):
    return float(np.sum(solid.volume(s.x[s.tri])))


def test_signed_distances():
    d = lambda row, x: float(tl.signed_distance(row, row[1:3], np.array(x, float)))
    assert d(tl.marver((0.02, 0)), (0.015, 0.3)) == pytest.approx(0.005)
    assert d(tl.marver((0.02, 0), length=0.04), (0.015, 0.01)) == pytest.approx(0.005)
    assert d(tl.jacks((0.03, 0.01), radius=0.003), (0.02, 0.01)) == pytest.approx(0.007)
    assert d(tl.paddle((0, 0), 0.04, 0.006), (0.01, 0.01)) == pytest.approx(0.007)
    cup = tl.block((0, 0.02), 0.02)
    assert d(cup, (0, 0.005)) == pytest.approx(0.005, rel=0.01)
    assert d(cup, (0, 0.05)) > 0.02 and d(cup, (0.0, -0.005)) < 0
    for row in (tl.jacks((0.03, 0.01)), tl.paddle((0, 0)), cup):
        g = jax.grad(tl.signed_distance, argnums=2)(row, row[1:3], np.array([0.012, 0.007]))
        assert np.linalg.norm(g) == pytest.approx(1, abs=0.02)


def test_barrier_is_smooth_convex_and_repulsive():
    f = lambda d: tl.barrier(d, 2e-4, 1e8)
    d = np.linspace(2e-6, 3e-4, 4001)
    b, b1, b2 = (np.asarray(jax.vmap(g)(d)) for g in (f, jax.grad(f), jax.grad(jax.grad(f))))
    assert np.all(b1 <= 0) and np.all(b2 >= 0) and np.all(b[d >= 2e-4] == 0)
    np.testing.assert_allclose(np.gradient(b, d)[1:-1], b1[1:-1], atol=1e-2 * np.abs(b1).max())
    np.testing.assert_allclose(tl.pressure(d, 2e-4, 1e8), -b1, rtol=1e-9)
    c = 0.005 * 2e-4
    assert float(jax.grad(jax.grad(f))(c - 1e-14)) == pytest.approx(
        float(jax.grad(jax.grad(f))(c + 1e-14)), rel=1e-4)


# Pressing a disc between plates -------------------------------------------------------------
def press(slip, R=0.02, H=0.004, speed=1e-4):
    """Upper half of a disc of full thickness H squeezed by a plane; returns (load, thickness, closing rate).

    The rate is measured on the glass: the contact gap takes a while to stop closing.
    """
    s = make_state(mesh_mapped(lambda u, v: (R * u, 0.5 * H * v), 40, 4,
                               [(BONDED, SYMMETRY), (FREE, 0), (FREE, 0), (BONDED, AXIS)]))
    row = tl.marver((0, 0.5 * H + 2e-4), facing=(0, -1), velocity=(0, -speed), slip=slip,
                    fraction=1.0, stiffness=1e12)
    top = s.x[:, 1] == s.x[:, 1].max()
    for _ in range(20):
        old = s
        s = step(s, Controls(dt=np.array(0.05), bcs=SYM[None], tools=tl.toolset(row)), VISCOUS)
        assert s.diag.converged
    assert s.diag.tool_gap[0] > 0
    mean = lambda q: 2 * np.average(q.x[top, 1], weights=q.x[top, 0])
    return float(s.diag.tool_load[0]), mean(s), (mean(old) - mean(s)) / 0.05, volume(s)


def test_frictionless_press_matches_uniaxial_compression():
    load, h, rate, V = press(0.0)
    assert load == pytest.approx(3 * ETA * V / (0.5 * h) * rate / h, rel=0.02)


@pytest.mark.parametrize("b", [1e-3, 1e-5])
def test_press_with_friction_matches_squeeze_flow(b):
    """Stefan's squeeze film with slip length b: F = 3 pi eta R^4 V / (2 h^3 (1 + 6 b / h)).

    The film neglects radial stretching, so the error must shrink with thickness.
    """
    err = []
    for H in (0.004, 0.002):   # gentle: a finite squeeze changes R^4
        load, h, rate, V = press(ETA / b, H=H, speed=H / 400)
        R4 = (V / (0.5 * h) / np.pi) ** 2
        err.append(load / (1.5 * np.pi * ETA * R4 * rate / (h**3 * (1 + 6 * b / h))) - 1)
    assert abs(err[1]) < 0.08 and abs(err[1]) < 0.7 * abs(err[0])


# Jacks, block, drag -------------------------------------------------------------------------
def jack_line(fast=False):
    s = make_state(hanging_gob(0.012, 0.05, 4), T=880.0)
    speed = 0.05 if fast else 0.003
    row = tl.jacks((0.0165, 0.032), velocity=(-speed, 0), during=(0.0, 0.0075 / speed))
    bcs = boundary_condition(GRIP_B, vr=0, vz=0)[None]
    c = Controls(dt=np.array(0.05), bcs=bcs, tools=tl.toolset(row), g_axial=np.array(-9.81),
                 env=ev.uniform(ev.BENCH))
    gaps = []
    o = advance(s, c, Params(materials.system96()), 0.0075 / speed, remesh=RemeshOptions(h_max=0.003),
                callback=lambda q: gaps.append(float(q.diag.tool_gap[0])))
    return s, o, np.array(gaps), row


@pytest.mark.parametrize("fast", [False, True])
def test_jack_line_necks_without_penetration(fast):
    """The task 5 gate."""
    s, o, gaps, row = jack_line(fast)
    assert gaps.min() > 0
    blade = tl.pose(row[None], float(o.t))[0]
    rim = o.x[np.unique(o.edges[o.edge_tag == FREE])]
    neck = rim[np.abs(rim[:, 1] - blade[1]) < 0.002, 0].min()
    assert neck == pytest.approx(blade[0] - 0.003, abs=2.5e-4)   # within the contact reach
    assert abs(volume(o) / volume(s) - 1) < 1e-7
    assert o.diag.tool_load[0] > 0


def test_block_rounds_a_gather():
    s = make_state(half_drop(0.015, 0.25, 12), T=900.0)
    # A full spherical cup pressed up from below on a gather held at its midplane.
    s = make_state((np.column_stack([s.x[:, 0], -s.x[:, 1]]), s.tri[:, [0, 2, 1, 5, 4, 3]],
                    s.edges[:, [1, 0, 2]], s.edge_tag, s.node_tag), T=900.0)
    row = tl.block((0, -0.003), 0.0165, velocity=(0, 0.002), during=(0, 2.0))
    o = advance(s, Controls(dt=np.array(0.05), bcs=boundary_condition(SYMMETRY, vz=0)[None],
                            tools=tl.toolset(row)), Params(materials.uniform(1e3)), 2.0,
                remesh=RemeshOptions(h_max=0.003))
    assert o.diag.tool_gap[0] > 0
    assert o.x[:, 1].min() > -0.003 + 0.004 - 0.0165       # nothing below the cup
    assert s.x[:, 1].min() < -0.018                          # which did have to move


def test_only_still_tools_twist_the_glass():
    s = make_state(mesh_mapped(lambda u, v: (0.01 * u, 0.04 * v), 4, 16,
                               [(BONDED, 0), (FREE, 0), (BONDED, PIPE), (BONDED, AXIS)]))
    bcs = boundary_condition(PIPE, vr=0, vz=0, spin=0)[None]
    turn = []
    for roll, fraction in ((1.0, 0.1), (0.0, 0.1), (0.0, 0.2)):
        row = tl.jacks((0.01305, 0.01), roll=roll, fraction=fraction)
        o = step(s, Controls(dt=np.array(0.01), bcs=bcs, omega=np.array(6.0),
                             tools=tl.toolset(row)), VISCOUS)
        assert o.diag.converged
        turn.append(o.twist[np.argmin(o.x[:, 1])])
    assert turn[0] == 0 and turn[1] < 0                      # dragged against the rotation
    assert turn[2] / turn[1] == pytest.approx(2, rel=0.05)


def test_contact_cooling_scales_with_touched_fraction():
    s, P = make_state(cylinder(0.01, 0.03, 4, 12), T=900.0), Params(materials.system96())
    still = np.array([900.0, 900.0, 0.0])                    # surroundings at glass temperature
    dt, lost = 1e-4, []
    for f in (0.1, 0.2):
        rows = tl.toolset(tl.marver((0.01, 0), fraction=f, conductance=2000.0, T=100.0))
        T, _, ok = heat_step(s, ev.uniform(still), P, dt, np.zeros(4), (rows, tl.pose(rows, 0.0)))
        assert ok
        lost.append((heat_content(s, P) - heat_content(replace(s, T=T), P)) / dt)
    area = 2 * np.pi * 0.01 * 0.03
    assert lost[0] == pytest.approx(0.1 * 2000 * area * 800, rel=0.02)
    assert lost[1] / lost[0] == pytest.approx(2, rel=0.02)
