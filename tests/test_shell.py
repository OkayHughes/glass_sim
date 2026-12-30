"""Shell-of-revolution model: V5, thick and layered spheres, heat, twist and tools."""
import numpy as np
import pytest
from shapes import SYM, half_shell

from glass_fem import materials, shell
from glass_fem import tools as tl
from glass_fem.energies import shell as K
from glass_fem.materials import viscosity
from glass_fem.state import (AXIS, GRIP_A, GRIP_B, PIPE, R_GAS, SYMMETRY, Controls, Params,
                             boundary_condition, make_state, replace)
from glass_fem.step import Rupture, advance
from glass_fem.step import step as solid_step
from glass_fem.mesh.remesh import RemeshOptions
from glass_fem.thermal import environment
from glass_fem.thermal import shell as heat
from glass_fem.thermal.solid import heat_content

ETA, R = 1e3, 0.02

trapezoid = getattr(np, "trapezoid", None) or np.trapz      # NumPy 2 renamed it


def hemisphere(R=R):
    return lambda u: R * np.column_stack([np.sin(0.5 * np.pi * u), -np.cos(0.5 * np.pi * u)])


def sphere(h, n=12, **kw):
    return shell.make_shell(hemisphere(), h, n, (AXIS, SYMMETRY), **kw)


def rate(s, p, params, dt):
    o = shell.step(s, Controls(dt=np.array(dt), bcs=SYM[None], gauge=np.array([p, 0, 0, 0])), params)
    assert o.diag.converged
    r = np.hypot(o.x[:, 0], o.x[:, 1])
    assert np.ptp(r) < 2e-3 * abs(r.mean() - R)
    return (r.mean() / R - 1) / dt


def test_make_shell_has_the_right_volume():
    h = 0.01
    exact = 2 / 3 * np.pi * ((R + h / 2) ** 3 - (R - h / 2) ** 3)
    s = sphere(h)
    assert shell.glass_volume(s) == pytest.approx(exact, rel=1e-5)
    assert shell.cavity_volume(s) == pytest.approx(2 / 3 * np.pi * (R - h / 2) ** 3, rel=1e-5)
    np.testing.assert_allclose(s.thickness(), h, rtol=1e-4)


@pytest.mark.parametrize("mode", [shell.LAYERED, shell.BASIC])
def test_v5_thin_shell_inflation(mode):
    h, p = 2e-5, 10.0
    exact = p * R / (12 * ETA * h)
    got = rate(sphere(h, dissipation=mode), p, Params(materials.uniform(ETA, gamma=0.0)), 1e-6 / exact)
    assert got == pytest.approx(exact, rel=2e-3)


@pytest.mark.parametrize("ratio", [0.1, 0.3, 0.5])
def test_layered_shell_is_exact_for_thick_spheres(ratio):
    """V3's closed form, with surface tension."""
    h, p, gamma = ratio * R, 500.0, 0.3
    a, b = R - h / 2, R + h / 2
    drive = p - 2 * gamma * (1 / a + 1 / b)
    exact = drive / (4 * ETA * (1 - a**3 / b**3)) * a**3 / R**3
    got = rate(sphere(h), p, Params(materials.uniform(ETA, gamma=gamma)), 1e-6 / exact)
    assert got == pytest.approx(exact, rel=1e-3)


def test_chilled_skin_couples_correctly_on_a_curved_wall():
    h, p, P = 0.2 * R, 500.0, Params(materials.system96(gamma=0.0))
    s = sphere(h)
    r = np.linspace(R - h / 2, R + h / 2, 4001)
    # Temperature as the model represents it: linear in W between levels.
    W = np.where(r < R, (r**3 - R**3) / (R**3 - r[0] ** 3), (r**3 - R**3) / (r[-1] ** 3 - R**3))
    T = 960 - 25 * (1 + K.LEVELS)
    eta = np.asarray(viscosity(P.glasses, 0, np.interp(W, K.LEVELS, T)))
    exact = p / trapezoid(12 * eta * R**3 / r**4, r)
    s = replace(s, T=np.broadcast_to(T, s.T.shape).copy())
    assert rate(s, p, P, 1e-6 / exact) == pytest.approx(exact, rel=2e-3)
    basic = rate(replace(s, layered=np.zeros_like(s.layered)), p, P, 1e-6 / exact)
    assert abs(basic / exact - 1) > 0.01      # the basic moments get the coupling wrong


def test_energy_derivatives_match_finite_differences():
    s = sphere(0.006, 6)
    rng = np.random.default_rng(0)
    X = np.stack([s.x[2], s.x[3]])
    ds = s.s[3] - s.s[2]
    q = X + rng.normal(size=(2, 4)) * [2e-5, 2e-5, 2e-3, 2e-3]
    eta = ETA * np.exp(rng.normal(size=(K.NQ, len(K.DEPTH))))
    args = (X, ds, s.W[2], eta, 2500.0, 0.3, 1.0, 0.1, -9.81, 5.0)
    g, H, _, _ = K._derivatives(q, *args)
    e = np.zeros((2, 4))
    for i in range(8):
        step = 1e-8 if i % 4 < 2 else 1e-6
        e[:] = 0
        e.flat[i] = step
        d = (K._energy(q + e, *args) - K._energy(q - e, *args)) / (2 * step)
        assert d == pytest.approx(float(g[i]), rel=1e-4, abs=1e-6 * np.abs(g).max())
        dg = (K._derivatives(q + e, *args)[0] - K._derivatives(q - e, *args)[0]) / (2 * step)
        np.testing.assert_allclose(dg, H[i], rtol=1e-3, atol=1e-5 * np.abs(H[i]).max())


# Heat ---------------------------------------------------------------------------------------
def test_uniform_enclosure_is_an_equilibrium():
    s = replace(sphere(0.004), T=np.full((13, K.NL), 800.0), gas_T=np.full(4, 1073.15),
                gas_n=np.array([1e-4, 0, 0, 0]))
    env = environment.uniform(np.array([800.0, 800.0, 20.0]))
    T, gas_T, ok = heat.heat_step(s, env, Params(materials.system96()), 1.0, 0.0,
                                  tl.toolset(), np.zeros((4, 2)))
    assert ok
    np.testing.assert_allclose(T, 800.0, atol=1e-6)
    assert gas_T[0] == pytest.approx(1073.15, abs=1e-6)


@pytest.mark.parametrize("ratio", [0.05, 0.3])
def test_cooling_matches_the_solid_model(ratio):
    h, P = ratio * R, Params(materials.uniform(1e9, gamma=0.0))
    gas = np.array([1e-3, 0, 0, 0])
    s = replace(sphere(h, T=950.0), gas_n=gas)
    o = replace(make_state(half_shell(R - h / 2, R + h / 2, 10, 14), T=950.0), gas_n=gas)
    c = Controls(dt=np.array(0.1), bcs=SYM[None], env=environment.uniform(environment.BENCH),
                 gauge=np.zeros(4))
    q0, Q0 = heat.heat_content(s, P), heat_content(o, P)
    for _ in range(30):
        s, o = shell.step(s, c, P), solid_step(o, c, P)
    lost, Lost = q0 - heat.heat_content(s, P), Q0 - heat_content(o, P)
    assert lost == pytest.approx(Lost, rel=0.01)
    rad = np.hypot(o.x[:, 0], o.x[:, 1])
    assert s.T[:, -1].mean() == pytest.approx(o.T[rad > R + h / 2 - 1e-6].mean(), abs=2.0)
    assert s.T[:, 0].mean() == pytest.approx(o.T[rad < R - h / 2 + 1e-6].mean(), abs=2.0)


# Twist and tools ----------------------------------------------------------------------------
def tube(n=20, L=0.06, h=0.004, r=0.015, tags=(GRIP_A, GRIP_B), **kw):
    return shell.make_shell(lambda u: np.column_stack([np.full_like(u, r), L * u]), h, n, tags, **kw)


def test_tube_torque():
    L, h, r, spin = 0.06, 0.004, 0.015, 2.0
    s = tube()
    bcs = np.stack([boundary_condition(GRIP_A, vr=0, vz=0, spin=0),
                    boundary_condition(GRIP_B, vr=0, vz=0, spin=spin)])
    o = shell.step(s, Controls(dt=np.array(0.1), bcs=bcs), Params(materials.uniform(ETA, gamma=0.0)))
    J = np.pi / 2 * ((r + h / 2) ** 4 - (r - h / 2) ** 4)
    assert o.diag.torque[-1] == pytest.approx(ETA * J * spin / L, rel=1e-4)


def test_jack_line_necks_without_penetration():
    s = tube(40, T=900.0)
    v0 = shell.glass_volume(s)
    bcs = np.stack([boundary_condition(t, vr=0, vz=0) for t in (GRIP_A, GRIP_B)])
    row = tl.jacks((0.0203, 0.03), velocity=(-0.002, 0.0), during=(0.0, 3.0))
    gaps = []
    s = advance(s, Controls(dt=np.array(0.01), bcs=bcs, tools=tl.toolset(row)),
                Params(materials.system96()), 3.0, callback=lambda q: gaps.append(q.diag.tool_gap[0]))
    out = s.faces()[1].reshape(-1, 2)
    assert min(gaps) > 0
    assert out[np.abs(out[:, 1] - 0.03) < 0.003, 0].min() == pytest.approx(0.0113, abs=4e-4)
    assert shell.glass_volume(s) == v0


def test_sealed_breath_blows_the_shell_to_the_ideal_gas_volume():
    s = sphere(0.004, T=960.0)
    V = shell.cavity_volume(s)
    n0 = 101325 * V / (R_GAS * 293.15)
    s = replace(s, gas_n=np.array([n0, 0, 0, 0]))
    c = Controls(dt=np.array(0.01), bcs=SYM[None], gauge=np.array([np.nan, 0, 0, 0]),
                 breath=np.array([n0, 0, 0, 0]))
    s = advance(s, c, Params(materials.system96()), 1.0)
    s = advance(s, replace(c, breath=np.zeros(4)), Params(materials.system96()), 3.0)
    P = 101325 + s.diag.cavity_gauge[0]
    assert P * shell.cavity_volume(s) == pytest.approx(2 * n0 * R_GAS * 293.15, rel=1e-9)
    a, b = (np.linalg.norm(f, axis=-1).mean() for f in s.faces()[:2])
    assert s.diag.cavity_gauge[0] == pytest.approx(0.6 * (1 / a + 1 / b), rel=0.02)


def test_thin_wall_is_a_rupture_event():
    s = tube(tags=(GRIP_A, PIPE), h=5e-4)
    bcs = np.stack([boundary_condition(GRIP_A, vz=0, vr=0), boundary_condition(PIPE, vz=0.05, vr=0)])
    with pytest.raises(Rupture):
        advance(s, Controls(dt=np.array(0.01), bcs=bcs), Params(materials.uniform(1e5)), 20.0,
                remesh=RemeshOptions(h_max=0.004, min_thickness=2e-4))
