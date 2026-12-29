"""Verification tests V1 to V4 and V9 for the solid r-z model."""
import numpy as np
import pytest
from shapes import SYM, cylinder, half_drop, half_shell, hanging_gob, tube

from glass_fem import materials
from glass_fem.energies import solid
from glass_fem.state import (GRIP_A, GRIP_B, R_GAS, WALL, Controls, Params, boundary_condition,
                             make_state, replace)
from glass_fem.step import StepFailure, advance, step

ETA = 1e3


def tag(s, t):
    return (s.node_tag & t) > 0


# V1 -----------------------------------------------------------------------------------------
def test_v1_thread_extensional_viscosity():
    R, L, rate, dt = 0.002, 0.02, 0.1, 1e-5
    s = make_state(cylinder(R, L, 3, 12))
    bcs = np.stack([boundary_condition(GRIP_A, vz=0), boundary_condition(GRIP_B, vz=rate * L)])
    o = step(s, Controls(dt=np.array(dt), bcs=bcs), Params(materials.uniform(ETA, gamma=0.0)))
    F = o.diag.reaction[tag(s, GRIP_B), 1].sum()
    assert o.diag.converged
    assert F / (np.pi * R**2 * rate) == pytest.approx(3 * ETA, rel=1e-4)


def test_v1_sheet_extensional_viscosity():
    """Plane-strain stretch: a thin tube held at fixed radius by a frictionless mandrel."""
    R, h, L, rate = 0.1, 0.001, 0.01, 0.1
    s = make_state(tube(R, h, L, 2, 10))
    bcs = np.stack([boundary_condition(GRIP_A, vz=0), boundary_condition(GRIP_B, vz=rate * L),
                    boundary_condition(WALL, vr=0)])
    o = step(s, Controls(dt=np.array(1e-5), bcs=bcs), Params(materials.uniform(ETA, gamma=0.0)))
    F = o.diag.reaction[tag(s, GRIP_B), 1].sum()
    assert o.diag.converged
    assert F / (np.pi * ((R + h) ** 2 - R**2) * rate) == pytest.approx(4 * ETA, rel=0.01)


# V2 -----------------------------------------------------------------------------------------
def test_v2_twist_and_untwist_returns():
    s0 = make_state(cylinder(0.004, 0.03, 3, 12))
    # Hot in the middle, so the twist localizes there.
    z = s0.x[:, 1]
    s0 = replace(s0, T=700 + 200 * np.exp(-((z - 0.015) / 0.006) ** 2))
    P = Params(materials.system96(gamma=0.0))

    def bcs(spin):
        return np.stack([boundary_condition(GRIP_A, vr=0, vz=0, spin=0),
                         boundary_condition(GRIP_B, vr=0, vz=0, spin=spin)])

    N, turn = 3, 2 * np.pi
    s = s0
    for k in range(2 * N):
        s = step(s, Controls(dt=np.array(1.0), bcs=bcs(turn if k < N else -turn)), P)
        assert s.diag.converged
        if k == N - 1:
            assert s.twist[tag(s, GRIP_B)] == pytest.approx(N * turn)
            mid = np.isclose(z, 0.015)
            assert s.twist[mid] == pytest.approx(N * turn / 2, rel=1e-2)
            T = s.diag.torque
            assert abs(T.sum()) < 1e-8 * np.abs(T).sum()
    np.testing.assert_allclose(s.x, s0.x, atol=1e-12)
    np.testing.assert_allclose(s.twist, 0, atol=1e-9)
    np.testing.assert_array_equal(s.refX, s0.refX)


def test_v2_uniform_shaft_torque():
    R, L, spin = 0.004, 0.03, 2.0
    s = make_state(cylinder(R, L, 4, 10))
    bcs = np.stack([boundary_condition(GRIP_A, vz=0, spin=0), boundary_condition(GRIP_B, vz=0, spin=spin)])
    o = step(s, Controls(dt=np.array(0.1), bcs=bcs), Params(materials.uniform(ETA, gamma=0.0)))
    exact = ETA * np.pi * R**4 / 2 * spin / L
    assert o.diag.torque[tag(s, GRIP_B)].sum() == pytest.approx(exact, rel=1e-6)


# V3 -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("Ro", [0.021, 0.03, 0.06])
def test_v3_shell_inflation_rate(Ro):
    Ri, gam, p, dt = 0.02, 0.3, 1000.0, 1e-5
    s = make_state(half_shell(Ri, Ro, 12, 48))
    c = Controls(dt=np.array(dt), bcs=SYM[None], gauge=np.array([p, 0, 0, 0]))
    o = step(s, c, Params(materials.uniform(ETA, gamma=gam)))
    inner = np.isclose(np.hypot(*s.x.T), Ri)
    rate = (np.hypot(*o.x[inner].T) / Ri - 1) / dt
    exact = (p - 2 * gam * (1 / Ri + 1 / Ro)) / (4 * ETA * (1 - (Ri / Ro) ** 3))
    assert o.diag.converged
    np.testing.assert_allclose(rate, exact, rtol=2e-3)


def test_v3_finite_inflation_follows_closed_form():
    """Fixed-pressure blow against the integrated closed form, which itself blows out near 1.6 s."""
    from scipy.integrate import solve_ivp
    Ri, Ro, gam, p, t_end = 0.02, 0.03, 0.3, 1000.0, 1.2
    s = make_state(half_shell(Ri, Ro, 4, 16))
    P = Params(materials.uniform(ETA, gamma=gam))

    def rhs(_, y):
        r, R = y[0], np.cbrt(y[0] ** 3 + Ro**3 - Ri**3)
        return [r * (p - 2 * gam * (1 / r + 1 / R)) / (4 * ETA * (1 - (r / R) ** 3))]

    exact = solve_ivp(rhs, (0, t_end), [Ri], rtol=1e-10, atol=1e-14).y[0, -1]
    err, inner = [], np.isclose(np.hypot(*s.x.T), Ri)
    for n in (40, 80):
        o = s
        for _ in range(n):
            o = step(o, Controls(dt=np.array(t_end / n), bcs=SYM[None],
                                 gauge=np.array([p, 0, 0, 0])), P)
            assert o.diag.converged
        err.append(np.hypot(*o.x[inner].T).mean() / exact - 1)
    assert exact > 1.3 * Ri
    assert abs(err[1]) < 0.02 and abs(err[1]) < 0.65 * abs(err[0])   # first order in time


def test_full_blow_conserves_glass_volume():
    """Breath into a capped bubble triples its radius; the project gate is 0.1% drift."""
    Ri, Ro, patm, t_end = 0.02, 0.03, 101325.0, 10.0
    s = make_state(half_shell(Ri, Ro, 4, 16))
    Vc = 2 / 3 * np.pi * Ri**3
    n0 = patm * Vc / (R_GAS * 293.15)
    s = replace(s, gas_n=np.array([n0, 0, 0, 0]))
    c = Controls(dt=np.array(0.01), bcs=SYM[None], gauge=np.array([np.nan, 0, 0, 0]),
                 breath=np.array([26 * n0 / t_end, 0, 0, 0]))
    before = float(np.sum(solid.volume(s.x[s.tri])))
    o = advance(s, c, Params(materials.uniform(ETA)), t_end)
    inner = np.hypot(*o.x[np.isclose(np.hypot(*s.x.T), Ri)].T)
    assert inner.mean() / Ri == pytest.approx(3.0, rel=0.01)
    assert np.ptp(inner) / inner.mean() < 0.01
    assert abs(float(o.diag.volume) / before - 1) < 1e-8


def test_blowout_fails_cleanly():
    """Past blowout no bounded step exists: the driver must stop with the last good state."""
    s = make_state(half_shell(0.02, 0.03, 3, 12))
    c = Controls(dt=np.array(0.02), bcs=SYM[None], gauge=np.array([1000.0, 0, 0, 0]))
    with pytest.raises(StepFailure) as info:
        advance(s, c, Params(materials.uniform(ETA)), 3.0, dt_min=1e-3)
    last = info.value.state
    assert 1.3 < float(last.t) < 1.8
    assert np.all(np.isfinite(last.x)) and last.diag.converged


def test_sealed_cavity_reaches_ideal_gas_equilibrium():
    """A capped bubble heated from ambient inflates until gas pressure balances capillarity."""
    Ri, Ro, gam = 0.02, 0.025, 0.3
    s = make_state(half_shell(Ri, Ro, 3, 12), gas_T=300.0)
    V0, patm = 2 / 3 * np.pi * Ri**3, 101325.0
    s = replace(s, gas_n=np.array([patm * V0 / (R_GAS * 300.0), 0, 0, 0]),
                gas_T=np.array([390.0, 300, 300, 300]))
    c = Controls(dt=np.array(0.01), bcs=SYM[None], gauge=np.array([np.nan, 0, 0, 0]))
    o = advance(s, c, Params(materials.uniform(ETA, gamma=gam)), 200.0)
    V = o.diag.cavity_volume[0]
    r = np.cbrt(V / (2 / 3 * np.pi))
    R = np.cbrt(r**3 + Ro**3 - Ri**3)
    assert o.diag.cavity_gauge[0] == pytest.approx(2 * gam * (1 / r + 1 / R), rel=1e-2)
    assert V / V0 == pytest.approx(1.3, rel=1e-2)


# V4 -----------------------------------------------------------------------------------------
def test_v4_capillary_relaxation_of_drop():
    """Mode-2 decay rate 20 gamma / (19 eta R).

    This is the infinite viscosity-ratio limit of the small-deformation drop relaxation time,
    tau = eta_c R (19 k + 16)(2 k + 3) / (40 gamma (k + 1)), usually credited to Rallison (1984).
    """
    R, gam, eps = 0.01, 0.3, 0.01
    s = make_state(half_drop(R, eps, 16))
    P = Params(materials.uniform(ETA, gamma=gam))
    rate = 20 * gam / (19 * ETA * R)
    dt = 0.01 / rate
    top = np.argmax(s.x[:, 1])
    side = np.argmax(np.where(s.x[:, 1] == 0, s.x[:, 0], 0))
    amp = [s.x[top, 1] - s.x[side, 0]]
    for _ in range(20):
        s = step(s, Controls(dt=np.array(dt), bcs=SYM[None]), P)
        assert s.diag.converged
        amp.append(s.x[top, 1] - s.x[side, 0])
    measured = -np.polyfit(dt * np.arange(21), np.log(amp), 1)[0]
    # Backward Euler decays at log(1 + rate dt) / dt.
    assert measured == pytest.approx(np.log(1 + rate * dt) / dt, rel=0.01)


# V9 -----------------------------------------------------------------------------------------
def test_v9_extensional_sag():
    """Slender column under its own weight: L / L0 = -ln(1 - s) / s, s = rho g L0 t / (3 eta).

    The crisis time s = 1 agrees with the scaling of Stokes, Tuck and Schwartz (2000). The top
    may contract, which removes the wall layer that slender theory leaves out.
    """
    a, L, g, rho, S = 0.002, 0.04, 9.81, 2500.0, 0.7
    s0 = make_state(cylinder(a, L, 2, 30))
    P = Params(materials.uniform(ETA, gamma=0.0))
    T = S * 3 * ETA / (rho * g * L)
    err = []
    for n in (40, 80):
        s = s0
        c = Controls(dt=np.array(T / n), bcs=boundary_condition(GRIP_B, vz=0)[None],
                     g_axial=np.array(-g))
        for _ in range(n):
            s = step(s, c, P)
            assert s.diag.converged
        err.append((L - s.x[:, 1].min()) / L / (-np.log(1 - S) / S) - 1)
    assert abs(err[1]) < 0.02 and abs(err[1]) < 0.65 * abs(err[0])   # first order in time


def test_gob_with_large_viscosity_contrast():
    """System 96 from 950 C at the tip to 450 C at the grip: five decades of viscosity."""
    P = Params(materials.system96())
    c = Controls(dt=np.array(0.05), bcs=boundary_condition(GRIP_B, vr=0, vz=0)[None],
                 g_axial=np.array(-9.81))
    length = []
    for n in (3, 6):
        s = make_state(hanging_gob(0.012, 0.05, n))
        s = replace(s, T=np.interp(s.x[:, 1], [0, 0.03, 0.05], [950, 850, 450]))
        before = float(np.sum(solid.volume(s.x[s.tri])))
        o = advance(s, c, P, 8.0)
        assert abs(float(o.diag.volume) / before - 1) < 1e-8
        weight = 2500 * 9.81 * float(o.diag.volume)
        assert o.diag.reaction[:, 1].sum() == pytest.approx(weight, rel=1e-3)
        length.append(np.ptp(o.x[:, 1]))
    assert length[0] == pytest.approx(length[1], rel=2e-3)
