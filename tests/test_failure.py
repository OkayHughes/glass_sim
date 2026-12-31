"""Tier B stress, V7, Weibull risk and event detectors."""
import numpy as np
import pytest
from shapes import cylinder, half_shell, hanging_gob, tube

from glass_fem import materials
from glass_fem import tools as tl
from glass_fem.failure import events, tier_a, tier_b
from glass_fem.mesh.remesh import RemeshOptions, remesh
from glass_fem.state import (GRIP_A, GRIP_B, PIPE, SYMMETRY, Controls, Params, boundary_condition,
                             make_state, replace)
from glass_fem.step import advance, step
from glass_fem.thermal import environment

P = Params(materials.system96())
G = P.glasses
MOD = float(G.E[0] * G.alpha[0] / (1 - G.nu[0]))       # Pa/K, biaxial
IDLE = Controls(dt=np.array(1.0), bcs=np.zeros((0, 7)))

trapezoid = getattr(np, "trapezoid", None) or np.trapz      # NumPy 2 renamed it


def at_points(s):
    return np.einsum("qa,eai->eqi", tier_b.Q.N, s.x[s.tri])


def reheat(s, T, dt=1.0, controls=IDLE, params=P):
    new = replace(s, T=np.asarray(T, float))
    stress, fast = tier_b.update_stress(new, s.T, controls, params, dt)
    return replace(new, stress=stress, stress_fast=fast)


# V7 -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile", [lambda y: 40 * y**2, lambda y: -30 * np.exp(-3 * (1 - y)),
                                     lambda y: 25 * y + 15 * y**3, lambda y: 20 + 0 * y])
def test_v7_free_plate(profile):
    """Stress at the middle of a wide free plate against the handoff's plate formula."""
    h, a = 0.006, 0.06
    s = make_state(cylinder(a, h, 24, 16), T=300.0)
    y = 2 * s.x[:, 1] / h - 1
    s = reheat(s, 300 + profile(y))
    x = at_points(s)
    mid = x[..., 0] < 0.3 * a
    z = x[mid][:, 1] - 0.5 * h
    t = np.linspace(-0.5 * h, 0.5 * h, 20001)
    th = profile(2 * t / h)
    exact = MOD * (-profile(2 * z / h) + trapezoid(th, t) / h + 12 * z / h**3 * trapezoid(th * t, t))
    scale = MOD * max(np.ptp(th), 20)
    for k in (0, 2):
        np.testing.assert_allclose(s.stress[mid][:, k], exact, atol=0.01 * scale)
    assert np.abs(s.stress[mid][:, 1]).max() < 0.01 * scale


def plate_reference(T_of, times, h, n=400):
    """1D plate held flat with no net force: an independent integration of the same material."""
    z = (np.arange(n) + 0.5) / n * h
    s, T = np.zeros(n), T_of(z, times[0])
    M = float(G.E[0] / (1 - G.nu[0]))
    for a, b in zip(times[:-1], times[1:]):
        new = T_of(z, b)
        f = 1 / (1 + (b - a) / tier_b.relaxation_time(P, 0, new))
        trial = f * (s - M * G.alpha[0] * (new - T))
        s, T = trial - f * trial.mean() / f.mean(), new
    return z, s


def test_uneven_cooling_leaves_permanent_stress_and_annealing_prevents_it():
    h, a = 0.006, 0.06

    def quench(z, t, rate=5.0, dT=60.0):
        """Core cools at `rate`, surface runs dT colder, evening out below 300 C."""
        core = np.maximum(650 - rate * t, 100.0)
        gap = dT * np.clip((core - 100) / 200, 0, 1) * min(1.0, t / 5)
        return core - gap * (2 * z / h - 1) ** 2

    def run(T_of, times):
        s = make_state(cylinder(a, h, 16, 6), T=650.0)
        for t0, t1 in zip(times[:-1], times[1:]):
            s = reheat(s, T_of(s.x[:, 1], t1), t1 - t0)
        assert np.ptp(s.T) < 1e-9           # evenly cold at the end
        x = at_points(s)
        mid = x[..., 0] < 0.3 * a
        return x[mid][:, 1], s.stress[mid][:, 0], s

    times = np.linspace(0, 120, 121)
    z, got, s = run(quench, times)
    zr, ref = plate_reference(quench, times, h)
    np.testing.assert_allclose(got, np.interp(z, zr, ref), atol=0.03 * np.ptp(ref))
    # Classic temper profile: surface compression about twice the tension at mid-plane.
    assert ref[0] < -20e6 and ref[0] / ref[len(ref) // 2] == pytest.approx(-2, abs=0.3)
    # The freeze-in temperature alone sees nothing: all of this glass froze at the same value.
    slow = lambda z, t: quench(z, t, rate=0.05, dT=0.6)
    _, calm, _ = run(slow, np.linspace(0, 12000, 121))
    assert np.abs(calm).max() < 0.02 * np.abs(got).max()
    # Reheating above the band heals it.
    assert np.abs(reheat(s, np.full(len(s.x), 650.0)).stress).max() < 1e5


def test_stress_relaxes_over_a_spread_of_times():
    w, rho = tier_b.SPECTRUM
    assert w.sum() == pytest.approx(1) and (w * rho).sum() == pytest.approx(1) and np.all(np.diff(rho) > 0)
    assert tier_b.relaxation(0.0) == pytest.approx(1)
    assert tier_b.relaxation(1.0, tier_b.SINGLE) == pytest.approx(np.exp(-1))
    # The tail is what an annealer waits for: 1% is left after 10.3 mean times, not 4.6.
    assert tier_b.relaxation(10.3) == pytest.approx(0.01, abs=5e-4)
    # A cold plate with a hot core is stressed elastically, shared out by the weights.
    s = make_state(cylinder(0.004, 0.03, 4, 10), T=20.0)
    cold = reheat(s, 20.0 + 100 * (1 - (s.x[:, 0] / 0.004) ** 2))
    assert np.abs(cold.stress).max() > 20e6
    assert tier_b.parts(cold) == pytest.approx(cold.stress[..., None] * w, abs=1e-3)
    one = tier_b.update_stress(replace(s, T=cold.T), s.T, IDLE, P, 1.0, tier_b.SINGLE)
    assert one[0] == pytest.approx(cold.stress, abs=1e-3) and not one[1].any()
    # Held evenly at a temperature where it relaxes, each part decays at its own rate, and their sum follows the
    # spectrum. The stress balances itself, so nothing moves.
    T = float(materials.temperature_at(G, 0, np.log10(60.0 * materials.SHEAR_MODULUS)))    # mean time 60 s
    assert tier_b.relaxation_time(P, np.array([0]), T)[0] == pytest.approx(60.0, rel=1e-6)
    warm, t, dt = replace(cold, T=np.full(len(s.x), T)), 0.0, 0.5
    for target in (30.0, 180.0, 600.0):
        while t < target - 1e-9:
            warm, t = reheat(warm, warm.T, dt), t + dt
        left = np.abs(warm.stress).max() / np.abs(cold.stress).max()
        assert left == pytest.approx(tier_b.relaxation(t / 60.0), abs=0.004)
        assert np.abs(tier_b.parts(warm)[..., 0]).max() < 1.0         # the fastest mode went at once
    # One mode would have let go of it far sooner.
    assert left > 5 * np.exp(-600.0 / 60.0)
    # A state saved before there were modes holds all of its stress in the slowest.
    bare = replace(cold, stress_fast=np.zeros_like(cold.stress_fast))
    assert tier_b.parts(bare)[..., -1] == pytest.approx(cold.stress) and not tier_b.parts(bare)[..., :-1].any()


# Loads --------------------------------------------------------------------------------------
def test_cold_sphere_under_pressure_matches_lame():
    a, b, p = 0.02, 0.026, 2e5
    s = make_state(half_shell(a, b, 4, 16), T=25.0)
    s = replace(s, diag=replace(s.diag, cavity_gauge=np.array([p, 0, 0, 0])))
    s = reheat(s, s.T)
    x = at_points(s)
    r = np.hypot(x[..., 0], x[..., 1])
    hoop = p * a**3 / (b**3 - a**3) * (1 + b**3 / (2 * r**3))
    np.testing.assert_allclose(s.stress[..., 2], hoop, rtol=0.01)


def test_hanging_cold_rod_carries_its_weight():
    L = 0.1
    s = make_state(cylinder(0.005, L, 2, 20), T=25.0)
    tag = s.node_tag.copy()
    tag[(tag & GRIP_B) > 0] |= PIPE
    s = reheat(replace(s, node_tag=tag), s.T, controls=replace(IDLE, g_axial=np.array(-9.81)))
    z = at_points(s)[..., 1]
    low = z < 0.8 * L       # the held end face adds a small local disturbance
    np.testing.assert_allclose(s.stress[low][:, 1], 2500 * 9.81 * z[low], atol=2.0)


def test_stress_survives_remeshing():
    s = make_state(cylinder(0.01, 0.02, 4, 8), T=300.0)
    s = reheat(s, 300 - 60 * (s.x[:, 0] / 0.01) ** 2)
    n = remesh(s, RemeshOptions(h_max=0.0025))
    old, new = tier_b.evaluate(s, P), tier_b.evaluate(n, P)
    assert new.peak == pytest.approx(old.peak, rel=0.05)
    again = reheat(n, n.T)          # the next solve restores equilibrium with little change
    assert np.abs(again.stress - n.stress).max() < 0.1 * old.peak


# Risk and events ------------------------------------------------------------------------------
def necked(T_neck):
    s = make_state(cylinder(0.01, 0.05, 4, 20), T=900.0)
    z = s.x[:, 1]
    cold = (900 - T_neck) * np.exp(-((z - 0.025) / 0.007) ** 4)
    k = np.exp(-6 * (1 - s.x[:, 0] / 0.01))      # the skin is chilled most
    for f in np.linspace(0, 1, 31)[1:]:
        s = reheat(s, 900 - f * cold * (0.6 + 0.4 * k), 0.3)
    return replace(s, T_freeze=tier_a.update_freeze_record(s, P))


def test_chilled_neck_flags_and_hot_piece_does_not():
    cold, warm = necked(100.0), necked(850.0)
    r = events.evaluate(cold, P)["crack"]
    assert r.triggered and r.margin < 0.1
    assert abs(r.where[1] - 0.025) < 0.012
    q = events.evaluate(warm, P)["crack"]
    assert not q.triggered and q.value == 0 and q.margin == 1


def test_weibull_risk_follows_its_formula():
    s = make_state(tube(0.02, 0.002, 0.03, 2, 6), T=25.0)
    st = np.zeros_like(s.stress)
    st[..., 2] = 30e6       # uniform hoop tension
    q = tier_b.Strength(50e6, 7.0, 1e-3)
    r = tier_b.evaluate(replace(s, stress=st), P, q)
    area = 2 * np.pi * 0.022 * 0.03         # the outer face; the inner one is not a free surface
    H = 0.6**7 * area / 1e-3
    assert r.risk == pytest.approx(1 - np.exp(-H), rel=1e-6)
    assert r.margin == pytest.approx(1 - H ** (1 / 7), rel=1e-6)
    assert r.peak == pytest.approx(30e6)


def test_geometric_detectors():
    thin = events.evaluate(make_state(half_shell(0.02, 0.02015, 1, 60)), P)
    assert thin["blowout"].triggered and thin["blowout"].value == pytest.approx(1.5e-4, rel=0.02)
    assert not thin["drop-off"].triggered and not thin["collapse"].triggered
    safe = events.evaluate(make_state(half_shell(0.02, 0.024, 2, 12)), P)
    assert not any(r.triggered for r in safe.values())
    s = make_state(hanging_gob(0.004, 0.03, 4))
    pinch = 1 - 0.9 * np.exp(-((s.x[:, 1] - 0.018) / 0.004) ** 2)
    neck = events.evaluate(replace(s, x=s.x * np.column_stack([pinch, np.ones(len(pinch))])), P)
    assert neck["drop-off"].triggered and abs(neck["drop-off"].where[1] - 0.018) < 1e-3
    assert not neck["blowout"].triggered
    shut = events.evaluate(make_state(half_shell(8e-5, 0.004, 5, 6)), P)
    assert shut["collapse"].triggered


def test_runaway_is_judged_against_the_size_of_the_piece_itself():
    from glass_fem import step as stepper
    from glass_fem.control.shape import gather
    from glass_fem.mesh.remesh import reach
    s = gather(0.030, 0.046, 0.010, 980.0, 0.003)
    z0 = s.x[(s.node_tag & PIPE) > 0, 1].mean()

    def drawn(k):       # k times as long and as much narrower as keeps the volume: glass run into a strand
        return replace(s, x=np.column_stack([s.x[:, 0] / np.sqrt(k), z0 + k * (s.x[:, 1] - z0)]))
    sound = events.evaluate(s, P)["runaway"]
    assert not sound.triggered and sound.value == pytest.approx(1.21, abs=0.02)
    assert sound.margin == pytest.approx(1 - sound.value / 3.0)
    assert reach(replace(s, x=3 * s.x))[0] == pytest.approx(sound.value, rel=1e-12)      # no scale of its own
    gone = events.evaluate(drawn(3.0), P)["runaway"]
    assert gone.triggered and gone.value == pytest.approx(3 * sound.value, rel=1e-9)
    assert gone.where == pytest.approx([0, z0 - 3 * 0.046], abs=1e-9) and gone.margin < 0
    assert not events.evaluate(drawn(2.4), P)["runaway"].triggered
    # A piece that is on no pipe is never judged, however slender.
    free = events.evaluate(make_state(hanging_gob(0.004, 0.03, 4)), P)["runaway"]
    assert not free.triggered and free.margin == np.inf
    # The solver stops only where it is asked to.
    hold = Controls(dt=np.array(0.01), bcs=boundary_condition(PIPE, vr=0, vz=0)[None])
    assert RemeshOptions(h_max=0.003).max_reach == np.inf
    with pytest.raises(stepper.RunAway, match="run away from the pipe") as info:
        stepper._maintain(drawn(3.0), RemeshOptions(h_max=0.003, max_reach=3.0), False, hold)
    assert info.value.ratio == pytest.approx(gone.value) and isinstance(info.value, stepper.StepFailure)


def test_monitor_logs_a_quench_and_lets_the_run_finish():
    s = make_state(tube(0.006, 0.006, 0.03, 4, 12), T=450.0)     # already stiff
    bcs = np.stack([boundary_condition(GRIP_A, vz=0), boundary_condition(GRIP_B, vz=0)])
    cold = environment.uniform(np.array([25.0, 25.0, 900.0]))       # as if plunged in water
    log = events.Monitor(P)
    end = advance(s, Controls(dt=np.array(0.05), bcs=bcs, env=cold), P, 6.0, callback=log)
    assert float(end.t) == pytest.approx(6.0)
    kinds = [e.kind for e in log.events]
    assert "crack" in kinds and set(kinds) == {"crack"}
    t, m = log.history("crack")
    assert m[0] > m.min() and len(t) == len(m)
