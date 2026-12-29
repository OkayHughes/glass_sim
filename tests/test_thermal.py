"""Task 4: conduction, two-band radiation, environments and cavity gas. Includes V6."""
import numpy as np
import pytest
from shapes import SYM, half_shell
from slab_reference import SIGMA, cool_slab, short_fraction

from glass_fem import materials
from glass_fem.mesh.generate import mesh_mapped
from glass_fem.mesh.remesh import RemeshOptions, remesh
from glass_fem.state import (AXIS, BONDED, CAVITY, FREE, R_GAS, Controls, Params,
                             boundary_condition, make_state, replace)
from glass_fem.step import TARGET_DT, advance, step
from glass_fem.thermal import environment as ev
from glass_fem.thermal.radiation import emission
from glass_fem.thermal.solid import CP_GAS, heat_content, heat_step

NO_BREATH = np.zeros(4)


def slab(h, nz, T):
    """A disc losing heat from both faces, insulated at the rim."""
    return make_state(mesh_mapped(lambda u, v: (0.002 * u, h * v), 2, nz,
                                  [(FREE, 0), (BONDED, 0), (FREE, 0), (BONDED, AXIS)]), T=T)


def test_band_emission_matches_planck_integral():
    for T in (25.0, 500.0, 1200.0):
        s, l = emission(T, 2.8e-6)
        total = SIGMA * (T + 273.15) ** 4
        assert float(s + l) == pytest.approx(total)
        assert float(s) / total == pytest.approx(short_fraction(T, 2.8e-6), rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("kappa", [30.0, 300.0, 1500.0])
def test_v6_slab_cooling(kappa):
    h, t_end, n = 0.006, 20.0, 200
    case = dict(h=h, T0=1000.0, t_end=t_end, k=1.2, rho_cp=3e6, kappa=kappa, edge=2.8e-6,
                emissivity=0.9, h_conv=15.0, T_env=25.0)
    s, P = slab(h, 8, 1000.0), Params(materials.system96(kappa=kappa))
    for _ in range(n):
        T, _, ok = heat_step(s, ev.uniform(ev.BENCH), P, t_end / n, NO_BREATH)
        assert ok
        s = replace(s, T=T)
    z = s.x[:, 1]
    fem = np.array([T[np.isclose(z, 0)].mean(), T[np.isclose(z, h / 2)].mean()])
    for model, tol in (("p1", 1.0), ("transport", 8.0)):   # of about 260 C surface cooling
        zc, Tr, surface = cool_slab(model=model, **case)
        np.testing.assert_allclose(fem, [surface, np.interp(h / 2, zc, Tr)], atol=tol)


def test_uniform_enclosure_is_an_equilibrium():
    zone = np.array([800.0, 800.0, 20.0])
    s = make_state(half_shell(0.02, 0.025, 2, 10), T=800.0, gas_T=1073.15)
    T, gas, ok = heat_step(s, ev.uniform(zone), Params(materials.system96()), 5.0, NO_BREATH)
    assert ok
    np.testing.assert_allclose(T, 800.0, atol=1e-6)
    assert gas[0] == pytest.approx(1073.15)


def test_cavity_exchange_conserves_energy():
    """With an insulated outside, glass and gas only trade heat with each other."""
    f = lambda u, v: ((0.02 + 0.005 * u) * np.cos(v * np.pi / 2), (0.02 + 0.005 * u) * np.sin(v * np.pi / 2))
    s = make_state(mesh_mapped(f, 2, 10, [(BONDED, 4), (BONDED, 0), (BONDED, AXIS), (CAVITY, 0)]))
    s = replace(s, T=700 + 1e4 * s.x[:, 1], gas_n=np.array([0.01, 0, 0, 0]))
    P = Params(materials.system96())
    T, gas, ok = heat_step(s, ev.uniform(ev.BENCH), P, 5.0, NO_BREATH)
    assert ok
    glass = heat_content(replace(s, T=T), P) - heat_content(s, P)
    assert glass == pytest.approx(-0.01 * CP_GAS * (gas[0] - s.gas_T[0]), rel=1e-6)
    assert np.ptp(T) < np.ptp(s.T)   # the walls even out by radiation


def test_dark_glass_heats_faster_in_the_glory_hole():
    rise = []
    for kappa in (30.0, 300.0):
        s = slab(0.003, 4, 700.0)
        T, _, _ = heat_step(s, ev.uniform(ev.GLORY_HOLE), Params(materials.system96(kappa=kappa)),
                            2.0, NO_BREATH)
        rise.append(T.mean() - 700)
    assert 0 < rise[0] < 0.8 * rise[1]


def test_partial_insertion_heats_only_the_tip():
    s = make_state(mesh_mapped(lambda u, v: (0.005 * u, 0.06 * v), 3, 16,
                               [(FREE, 0), (FREE, 0), (BONDED, 0), (BONDED, AXIS)]), T=700.0)
    env = ev.Environment(ev.GLORY_HOLE, ev.BENCH, z_edge=np.array(0.03))
    T, _, _ = heat_step(s, env, Params(materials.system96()), 5.0, NO_BREATH)
    z = s.x[:, 1]
    assert T[z < 0.02].min() > 700 and T[z > 0.04].max() < 700


def test_capped_bubble_inflates_as_its_gas_heats():
    Ri = 0.02
    s = make_state(half_shell(Ri, 0.022, 2, 12), T=900.0, gas_T=400.0)
    V0 = 2 / 3 * np.pi * Ri**3
    s = replace(s, gas_n=np.array([101325 * V0 / (R_GAS * 400.0), 0, 0, 0]))
    c = Controls(dt=np.array(0.01), bcs=SYM[None], gauge=np.array([np.nan, 0, 0, 0]),
                 env=ev.uniform(ev.GLORY_HOLE))
    o = advance(s, c, Params(materials.system96()), 5.0)
    assert o.gas_T[0] > 500
    assert o.diag.cavity_volume[0] / V0 == pytest.approx(o.gas_T[0] / 400, rel=0.02)


def test_driver_limits_temperature_change_per_step():
    s, seen = slab(0.002, 4, 1000.0), []
    c = Controls(dt=np.array(5.0), bcs=boundary_condition(AXIS, vz=0)[None], env=ev.uniform(ev.BENCH))
    # No surface tension: the slab's untensioned rim would otherwise be pulled inside out.
    advance(s, c, Params(materials.system96(gamma=0.0)), 5.0,
            callback=lambda q: seen.append(float(q.diag.max_dT)))
    assert max(seen) <= 1.5 * TARGET_DT


def test_remesh_keeps_heat_and_resolves_the_skin():
    P = Params(materials.system96())
    s = make_state(half_shell(0.02, 0.03, 4, 20), T=950.0)
    for _ in range(5):
        T, _, _ = heat_step(s, ev.uniform(ev.BENCH), P, 1.0, NO_BREATH)
        s = replace(s, T=T)
    o = remesh(s, RemeshOptions(h_max=0.004, h_surface=0.0015))
    e = o.x[o.edges[o.edge_tag != BONDED]]
    assert np.linalg.norm(e[:, 1] - e[:, 0], axis=1).max() < 0.0016
    assert heat_content(o, P) == pytest.approx(heat_content(s, P), rel=1e-3)
