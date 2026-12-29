"""Viscous transport against closed forms."""
import numpy as np
import pytest

from glass_fem import materials
from glass_fem.control import shape
from glass_fem.control.transport import Chain, Curve, chain, goal_curve, viscous_work

ETA, K = 3e4, 40


def tube(radius, length, eta=None):
    """An open tube as a Chain, 2 mm wall."""
    s = np.full(K, length / K)
    x = np.column_stack([np.full(K, radius), -np.cumsum(s) + 0.5 * s])
    return Chain(x, 2 * np.pi * radius * s * 0.002, s, np.full(K, 900.0), np.full(K, ETA) if eta is None else eta)


def straight(radius, length):
    return Curve(np.array([0.0, length]), np.array([radius, radius]))


@pytest.mark.parametrize("stretch", [1.0, 1.3])
def test_tube_to_a_wider_tube(stretch):
    t = tube(0.02, 0.06)
    w = viscous_work(t, straight(0.03, 0.06 * stretch))
    Et, Es = np.log(1.5), np.log(stretch)
    assert w.total == pytest.approx(4 * ETA * t.volume.sum() * (Es**2 + Es * Et + Et**2), rel=1e-6)
    np.testing.assert_allclose(w.strain, np.tile([Es, Et], (K, 1)), atol=1e-5)


def test_hemisphere_to_a_larger_one():
    """Every ring stretches equally both ways: 12 eta V E^2."""
    R, R1 = 0.02, 0.03
    edge = np.arcsin(np.linspace(0, 1, K + 1))          # latitude; equal heights are equal areas
    lat = 0.5 * (edge[1:] + edge[:-1])
    h = Chain(np.column_stack([R * np.cos(lat), -R * np.sin(lat)]), np.full(K, 2 * np.pi * R**2 / K * 0.001),
              R * np.diff(edge), np.full(K, 900.0), np.full(K, ETA))
    fine = np.linspace(0, np.pi / 2, 400)
    w = viscous_work(h, Curve(R1 * fine, R1 * np.cos(fine)))
    exact = 12 * ETA * h.volume.sum() * np.log(R1 / R) ** 2
    assert w.total == pytest.approx(exact, rel=0.01)
    assert viscous_work(h, Curve(R1 * fine, R1 * np.cos(fine)), length=R1 * np.diff(edge)).total >= w.total


def test_cold_glass_is_left_alone_when_the_goal_allows():
    eta = np.full(K, ETA)
    eta[10:14] *= 1000                                    # a cold band, a tenth of the glass
    t, hot = tube(0.02, 0.06, eta), tube(0.02, 0.06)
    # Widening everywhere must strain the band: the cost is nearly all there.
    forced = viscous_work(t, straight(0.03, 0.06))
    assert forced.rings[10:14].sum() > 0.95 * forced.total > 50 * viscous_work(hot, straight(0.03, 0.06)).total
    # A bulge where the band lies, with the starting radius kept beyond it: hot glass stretches
    # to carry the band past the bulge, and the band itself is left unstrained.
    s = np.linspace(0, 0.06, 400)
    bulge = Curve(s, 0.02 + 0.01 * np.sin(np.pi * s / 0.03) ** 2 * (s < 0.03))
    w, even = viscous_work(t, bulge), viscous_work(t, bulge, length=t.length)
    assert w.total < 0.1 * even.total
    assert np.abs(w.strain[10:14]).max() < 0.05          # against 0.4 at the top of the bulge
    assert (np.cumsum(w.length) - w.length)[10] > 0.025


def test_chain_of_a_real_piece():
    g = materials.system96()
    s = shape.gather(0.03, 0.046, 0.01, 980.0, 0.002)
    c = chain(s, g)
    glass = np.pi * 0.015**2 * 0.031 + 2 / 3 * np.pi * 0.015**3 - np.pi * 0.005**2 * 0.031 - 2 / 3 * np.pi * 0.005**3
    assert c.volume.sum() == pytest.approx(glass, rel=0.01)
    np.testing.assert_allclose(c.volume, c.volume.mean(), rtol=0.2)
    np.testing.assert_allclose(c.viscosity, 10 ** float(materials.log10_viscosity(g, 0, 980.0)), rtol=1e-6)
    assert np.all(np.diff(c.x[:, 1]) < 1e-4) and c.x[0, 1] > 0.04 and c.x[-1, 0] < 0.006   # pipe to tip
    assert np.median(c.thickness[:20]) == pytest.approx(0.010, rel=0.1)
    w = viscous_work(c, goal_curve(c))
    assert w.total < 1e-4 * 4 * (c.viscosity * c.volume).sum()      # a piece is at no distance from itself
