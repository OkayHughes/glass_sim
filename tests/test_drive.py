"""Linear responses of a piece to its tools."""
import numpy as np
import pytest
from shapes import SYM, half_shell

from glass_fem import materials
from glass_fem.control import drive, shape
from glass_fem.state import CAVITY, MAX_CAVITIES, PIPE, Controls, Params, boundary_condition, make_state, replace
from glass_fem.step import flow_response, step

HOLD = boundary_condition(PIPE, vr=0, vz=0, spin=0)[None]


def gather(T=900.0):
    """A gather whose bubble holds air at the glass temperature and one atmosphere."""
    s = shape.gather(0.03, 0.046, 0.01, T, 0.003)
    n = 101325 * shape.volume(shape.surface(s, CAVITY)[0]) / (8.314 * (T + 273.15))
    return replace(s, gas_n=np.array([n, 0, 0, 0]), gas_T=np.full(MAX_CAVITIES, T + 273.15))


def test_response_to_pressure_is_the_inflation_rate_of_a_shell():
    Ri, Ro, eta = 0.02, 0.03, 1e3
    s = make_state(half_shell(Ri, Ro, 12, 48))
    v = flow_response(s, Controls(dt=np.array(1e-4), bcs=SYM[None]), Params(materials.uniform(eta, gamma=0.3)),
                      pressure=[0])[0]
    inner = np.isclose(np.hypot(*s.x.T), Ri)
    rate = (v[inner] * s.x[inner]).sum(1) / Ri**2
    np.testing.assert_allclose(rate, 1 / (4 * eta * (1 - (Ri / Ro) ** 3)), rtol=2e-3)


def test_response_is_what_a_small_step_does():
    s, P, dt, p = gather(), Params(materials.system96()), 0.01, 100.0
    moved = [step(s, Controls(dt=np.array(dt), bcs=HOLD, gauge=np.array([g, 0, 0, 0])), P).x for g in (p, 0.0)]
    v = flow_response(s, Controls(dt=np.array(dt), bcs=HOLD), P, pressure=[0])[0]
    np.testing.assert_allclose(v, (moved[0] - moved[1]) / (dt * p), atol=0.01 * np.abs(v).max())


def test_ring_load_is_one_newton_toward_the_axis():
    s = gather()
    f = drive.ring_load(s, 0.02)
    assert f[:, 0].sum() == pytest.approx(-1.0) and not f[:, 1].any()
    assert (f[:, 0] * s.x[:, 1]).sum() / f[:, 0].sum() == pytest.approx(0.02, abs=5e-4)
    assert np.abs(f[np.abs(s.x[:, 1] - 0.02) > 0.012]).sum() < 1e-3      # a footprint of a few mm


def test_pressure_widens_and_thins_and_a_cold_band_moves_less():
    g, n, z = materials.system96(), 60, 0.025
    warm = gather()
    cold = replace(warm, T=warm.T - 150 * np.exp(-0.5 * ((warm.x[:, 1] - z) / 0.003) ** 2))
    at = int(np.argmin(np.abs(shape.outer_profile(warm, n)[:, 1] - (0.046 - z))))
    e = [drive.effects(s, drive.responses(s, g, [z], 4.0), n) for s in (warm, cold)]
    assert e[0].outline[0, at, 0] > 0 and e[0].wall[0, at] < 0          # air: wider, thinner
    assert e[0].outline[1, at, 0] < 0                                   # a push: narrower there
    assert e[1].outline[0, at, 0] < 0.5 * e[0].outline[0, at, 0]
    far = int(np.argmin(np.abs(shape.outer_profile(warm, n)[:, 1] - 0.036)))
    assert e[1].outline[0, far, 0] > 0.5 * e[0].outline[0, far, 0]      # away from the band, much as before


def test_a_sealed_bubble_pushes_back():
    """Squeezing a sealed bubble for a while swells the rest of it; an open one just loses air."""
    s, P = gather(), Params(materials.system96())
    f = [drive.ring_load(s, 0.025)]
    shrink = []
    for gauge in (0.0, np.nan):
        c = Controls(dt=np.array(4.0), bcs=HOLD, gauge=np.append(gauge, np.zeros(MAX_CAVITIES - 1)))
        v = flow_response(s, c, P, f)[0]
        eps = 1e-5 / np.abs(v).max()
        bubble = lambda q: shape.volume(shape.surface(q, CAVITY)[0])
        shrink.append((bubble(s) - bubble(replace(s, x=s.x + eps * v))) / eps)
    assert shrink[0] > 0 and abs(shrink[1]) < 0.2 * shrink[0]
