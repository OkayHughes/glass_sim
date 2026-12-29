"""Virtual polariscope against closed forms."""
import numpy as np
import pytest
from scipy.linalg import expm
from shapes import cylinder

from glass_fem.render import polariscope as V
from glass_fem.state import make_state, replace

A, L = 0.01, 0.02


def rod(components):
    """A cylinder with the stress given by components(r) -> (..., 4)."""
    s = make_state(cylinder(A, L, 12, 12), T=25.0)
    r = np.einsum("qa,ea->eq", V.tier_b.Q.N, s.x[s.tri][:, :, 0])
    return replace(s, stress=components(r))


def axial(p):
    return lambda r: np.stack([0 * r, p + 0 * r, 0 * r, 0 * r], -1)


def middle_row(field, half, size):
    x = half * (2 * (np.arange(size) + 0.5) / size - 1)
    keep = np.abs(x) < 0.93 * A
    return x[keep], field[size // 2][keep]


def test_uniform_axial_tension_seen_from_the_side():
    p = 12e6
    J, path, delay, half = V.trace(rod(axial(p)), size=120)
    x, d = middle_row(delay, half, 120)
    chord = 2 * np.sqrt(A**2 - x**2)
    np.testing.assert_allclose(d, V.STRESS_OPTIC * p * chord, rtol=0.01)
    for view in ("plane", "circular"):      # polarizers at 45 degrees to the stress
        _, I = middle_row(V.intensity(J, view), half, 120)
        exact = np.sin(np.pi * V.STRESS_OPTIC * p * chord[:, None] / V.WAVES) ** 2
        np.testing.assert_allclose(I, exact, atol=0.015)
    _, dark = middle_row(V.intensity(J, "plane", angle=0.0), half, 120)
    assert dark.max() < 1e-12               # stress along the polarizer: extinction


def test_stress_along_the_line_of_sight_is_invisible():
    J, *_ = V.trace(rod(axial(30e6)), size=60, tilt=90.0)
    assert V.intensity(J, "circular").max() < 1e-12


def test_axially_symmetric_stress_seen_from_above_gives_the_maltese_cross():
    """s_rr - s_tt = q (r / A)^2, seen along the axis: retardation C q (r/A)^2 L, and a cross."""
    q = 20e6
    J, path, delay, half = V.trace(
        rod(lambda r: np.stack([q * (r / A) ** 2, 0 * r, 0 * r, 0 * r], -1)), size=120, tilt=90.0)
    c = half * (2 * (np.arange(120) + 0.5) / 120 - 1)
    x, y = np.meshgrid(c, -c)
    r, th = np.hypot(x, y), np.arctan2(y, x)
    on = r < 0.93 * A
    d = V.STRESS_OPTIC * q * (r / A) ** 2 * L
    np.testing.assert_allclose(delay[on], d[on], atol=0.02 * d[on].max())
    I = V.intensity(J, "plane", angle=0.0)
    exact = np.sin(2 * th[..., None]) ** 2 * np.sin(np.pi * d[..., None] / V.WAVES) ** 2
    np.testing.assert_allclose(I[on], exact[on], atol=0.02)


def test_turning_stress_directions_match_matrix_exponentials():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 30)) * 1e5
    k = np.pi * V.STRESS_OPTIC / V.WAVES
    E = np.zeros((2, 1, len(k)), complex)
    E[0] = 1
    for ai, bi in zip(a, b):
        E = np.asarray(V._advance(E, np.array([ai]), np.array([bi]), k))
    for w in (0, 10, 19):
        M = np.eye(2)
        for ai, bi in zip(a, b):
            M = expm(-1j * k[w] * np.array([[ai, bi], [bi, -ai]])) @ M
        np.testing.assert_allclose(E[:, 0, w], M[:, 0], atol=1e-10)


def test_colors():
    np.testing.assert_allclose(V.COLOR.sum(axis=0), 1.0)
    J, path, _, _ = V.trace(rod(axial(0.0)), size=40)
    assert V.picture(J, path, "plane", outline=0).max() == 0
    rgb = V.picture(J, path, "tint", outline=0)
    assert np.ptp(rgb, axis=(0, 1)).max() < 1e-9
    r, g, b = rgb[0, 0]
    assert r > 1.3 * g and b > 1.3 * g                  # violet where nothing is stressed
    up, down = (V.picture(V.trace(rod(axial(p)), size=40)[0], path, "tint", outline=0)[20, 20]
                for p in (3e6, -3e6))
    assert up[2] - up[0] > b - r + 0.1 and down[2] - down[0] < b - r - 0.1     # blue against orange
    with pytest.raises(ValueError, match="unknown view"):
        V.intensity(J, "sideways")
