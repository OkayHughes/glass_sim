"""Task 1: materials, state, snapshots, meshes, derivatives and Tier A."""
import dataclasses

import jax
import numpy as np
import pytest
from shapes import SYM, cylinder, half_drop, half_shell

from glass_fem import materials
from glass_fem.energies import boundary, solid
from glass_fem.failure import tier_a
from glass_fem.state import Controls, Params, bucket, load_snapshot, make_state, replace, save_snapshot
from glass_fem.step import step


@pytest.mark.parametrize("name", ["strain", "anneal", "softening"])
def test_viscosity_reproduces_fixpoints(name):
    fp = materials.SYSTEM96_FIXPOINTS[name]
    T = materials.temperature_at(materials.system96(), 0, fp.log10_eta)
    assert abs(T - fp.T) < 6.0   # the uncertainty stated with the published values


def test_viscosity_is_capped_smooth_and_monotone():
    g = materials.system96()
    T = np.linspace(20, 1200, 600)
    eta = np.asarray(materials.viscosity(g, 0, T))
    assert np.all(np.isfinite(eta)) and np.all(eta <= 1e8 * (1 + 1e-12))
    assert np.all(np.diff(eta) <= 1e-12 * 1e8)   # rounding on the capped plateau


def test_snapshot_round_trip(tmp_path):
    s = make_state(half_shell(0.02, 0.03, 2, 6))
    c = Controls(dt=np.array(1e-3), bcs=SYM[None], gauge=np.array([500.0, 0, 0, 0]))
    s = step(s, c, Params(materials.uniform(1e3)))
    save_snapshot(tmp_path / "s.npz", s)
    a, b = jax.tree.leaves(s), jax.tree.leaves(load_snapshot(tmp_path / "s.npz"))
    assert len(a) == len(b)
    for u, v in zip(a, b):
        assert np.asarray(u).dtype == v.dtype
        np.testing.assert_array_equal(u, v)


def test_bucket_sizes_cover_and_are_few():
    sizes = {bucket(n) for n in range(1, 20000)}
    assert all(bucket(n) >= n for n in range(1, 20000)) and len(sizes) < 20


def test_mesh_volume_converges_to_sphere():
    err = []
    for n in (8, 16):
        s = make_state(half_drop(0.01, 0.0, n))
        err.append(abs(np.sum(solid.volume(s.x[s.tri])) / (2 / 3 * np.pi * 1e-6) - 1))
    assert err[1] < 1e-5 and err[1] < err[0] / 8


def test_element_derivatives_match_finite_differences():
    rng = np.random.default_rng(0)
    X = np.array([[1, 0], [2, 0], [1, 1], [1.5, 0], [1.5, 0.5], [1, 0.5]], float)
    x = X + 0.03 * rng.standard_normal((6, 2))
    p, eta = rng.standard_normal(3), np.exp(rng.standard_normal(7))
    args = (eta, 2.0, 0.3, -9.0, 1.5)

    def L(q):
        q = q.reshape(6, 2)
        return solid.energy(q, X, *args) - p @ solid.constraint(q, X)

    q, h = x.ravel(), 1e-4
    I = h * np.eye(12)
    fd = np.array([[(L(q + a + b) - L(q + a - b) - L(q - a + b) + L(q - a - b)) / (4 * h * h)
                    for b in I] for a in I])
    _, _, _, H = solid._derivatives(x, X, p, *args)
    np.testing.assert_allclose(H, fd, atol=1e-5 * np.abs(H).max())
    e = X[[0, 1, 3]] + 0.05 * rng.standard_normal((3, 2))
    ga, _, gv, _ = boundary._derivatives(e)
    I = 1e-6 * np.eye(6)
    for g, f in ((ga, boundary.area), (gv, boundary.cavity_volume)):
        fd = [(f(e + d.reshape(3, 2)) - f(e - d.reshape(3, 2))) / 2e-6 for d in I]
        np.testing.assert_allclose(g, fd, atol=1e-7)


def test_step_is_deterministic_and_does_not_mutate():
    s = make_state(half_shell(0.02, 0.03, 2, 6))
    before = [np.array(a) for a in jax.tree.leaves(s)]
    c = Controls(dt=np.array(1e-2), bcs=SYM[None], gauge=np.array([500.0, 0, 0, 0]))
    P = Params(materials.uniform(1e3))
    a, b = step(s, c, P), step(s, c, P)
    np.testing.assert_array_equal(a.x, b.x)
    for u, v in zip(before, jax.tree.leaves(s)):
        np.testing.assert_array_equal(u, v)


def test_tier_a_flags_cold_neck_not_uniformly_hot_piece():
    P = Params(materials.system96())
    hot = make_state(cylinder(0.01, 0.05, 2, 8), T=900.0)
    hot = replace(hot, T_freeze=tier_a.update_freeze_record(hot, P))
    r = tier_a.evaluate(hot, P)
    assert not r.frozen.any() and r.stress_index.max() == 0 and r.margin > 0.9
    neck = np.abs(hot.x[:, 1] - 0.025) < 0.006
    cold = replace(hot, T=np.where(neck, 350.0, 900.0))
    cold = replace(cold, T_freeze=tier_a.update_freeze_record(cold, P))
    r = tier_a.evaluate(cold, P)
    np.testing.assert_array_equal(r.frozen, neck)
    assert r.margin < 0
    back = replace(cold, T=np.full(len(cold.x), 900.0))
    assert np.isnan(tier_a.update_freeze_record(back, P)).all()   # healed by reheating
