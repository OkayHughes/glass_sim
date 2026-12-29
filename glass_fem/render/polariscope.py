"""A virtual polariscope: what the stress in a finished piece looks like in polarized light.

Straight parallel rays cross the piece, as if it sat in an index-matched tank, so there is no
refraction or reflection. Along each ray the polarization obeys

    dE/ds = -i (pi C / wavelength) [[a, b], [b, -a]] E,    a = s11 - s22,   b = 2 s12,

with s the stress seen in the image plane. Each step is an exact rotation, and the principal
directions may turn along the ray. Wavelengths are traced separately and combined into color.

Views: "plane" is crossed polarizers (dark where stress is absent or lines up with them),
"circular" shows the amount of stress whatever its direction, and "tint" adds a full-wave plate,
the usual strain viewer: violet means no stress, and small stresses shift it to blue or orange.
That tension along the plate's slow axis adds to it is ASSUMED; the opposite sign swaps the colors.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..failure import tier_b
from ..refmap import RefMap, signed_distance

STRESS_OPTIC = 2.62e-12     # 1/Pa. Soda-lime float glass: Pilkington bulletin ATS-129, converted
TINT = 550e-9               # m, retardation of the full-wave plate
WAVES = np.linspace(410e-9, 690e-9, 20)


def _color_matrix():
    """(waves, 3) linear sRGB of unit light at each wavelength; the full spectrum is white.

    CIE 1931 curves by the Gaussian fits of Wyman, Sloan and Shirley (2013).
    """
    w = WAVES * 1e9
    g = lambda mu, lo, hi: np.exp(-0.5 * ((w - mu) / np.where(w < mu, lo, hi)) ** 2)
    xyz = np.stack([1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2),
                    0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1),
                    1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)], 1)
    rgb = xyz @ np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415],
                          [0.0557, -0.2040, 1.0570]]).T
    return rgb / rgb.sum(axis=0)


COLOR = _color_matrix()


def nodal_stress(state):
    """(n, 4) stress averaged to nodes, by element volume."""
    c = tier_b.corner_stress(state)
    X = state.x[state.tri[:, :3]]
    d1, d2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    w = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) * X[:, :, 0].mean(1)
    values = np.concatenate([c, 0.5 * (c + np.roll(c, -1, axis=1))], 1)     # corners, midsides
    out, total = np.zeros((len(state.x), 4)), np.zeros(len(state.x))
    np.add.at(out, state.tri, w[:, None, None] * values)
    np.add.at(total, state.tri, w[:, None])
    return out / total[:, None]


def stress_table(state, spacing):
    """(origin (2,), table (nr, nz, 5)): the stress, continued past the surface, and the glass
    fraction."""
    refmap = RefMap(state)
    poly = refmap.poly
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    rs = np.arange(0, hi[0] + 4 * spacing, spacing)
    zs = np.arange(lo[1] - 3 * spacing, hi[1] + 4 * spacing, spacing)
    q = np.stack(np.meshgrid(rs, zs, indexing="ij"), -1).reshape(-1, 2)
    d = signed_distance(poly, q)
    near = d < 2 * spacing
    out = np.zeros((len(q), 5))
    out[near, :4] = refmap._carry(refmap.x, poly, q[near], nodal_stress(state), 3 * spacing)
    out[:, 4] = np.clip(0.5 - d / spacing, 0, 1)
    return np.array([0.0, zs[0]]), out.reshape(len(rs), len(zs), 5)


def _advance(E, a, b, k):
    """Exact retardation step. E: (2, rays, waves) complex; a, b: (rays,) stress times length."""
    size = jnp.sqrt(a**2 + b**2 + 1e-30)
    phi = size[:, None] * k
    c, s = jnp.cos(phi), jnp.sin(phi)
    na, nb = (a / size)[:, None], (b / size)[:, None]
    return jnp.stack([c * E[0] - 1j * s * (na * E[0] + nb * E[1]),
                      c * E[1] - 1j * s * (nb * E[0] - na * E[1])])


@partial(jax.jit, static_argnames=("steps",))
def _trace(u, v, axes, table, z0, spacing, reach, steps, k, E0):
    e1, e2, d = axes
    ds = 2 * reach / steps
    start = u[:, None] * e1 + v[:, None] * e2

    def one(carry, i):
        E, path, delay = carry
        p = start + (-reach + (i + 0.5) * ds) * d
        r = jnp.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2 + 1e-24)
        at = [r / spacing, (p[:, 2] - z0) / spacing]
        s = [jax.scipy.ndimage.map_coordinates(table[..., j], at, order=1, mode="constant") for j in range(5)]
        er = jnp.stack([p[:, 0] / r, p[:, 1] / r, 0 * r], 1)
        et = jnp.stack([-er[:, 1], er[:, 0], 0 * r], 1)
        ez = jnp.array([0.0, 0.0, 1.0])

        def seen(m, n):
            rm, rn, tm, tn, zm, zn = er @ m, er @ n, et @ m, et @ n, ez @ m, ez @ n
            return s[0] * rm * rn + s[1] * zm * zn + s[2] * tm * tn + s[3] * (rm * zn + zm * rn)
        L = ds * s[4]
        a, b = (seen(e1, e1) - seen(e2, e2)) * L, 2 * seen(e1, e2) * L
        return (_advance(E, a, b, k), path + L, delay + jnp.stack([a, b])), None

    init = (E0, jnp.zeros(len(u)), jnp.zeros((2, len(u))))
    return jax.lax.scan(one, init, jnp.arange(steps))[0]


def trace(state, size=500, tilt=0.0, stress_optic=STRESS_OPTIC, steps=300, margin=1.15):
    """Jones matrices for an orthographic view. tilt: degrees the camera looks down.

    Returns (jones (2, 2, size, size, waves), glass path (size, size) in m, net retardation
    (size, size) in m, half width of the view in m). Row 0 is the top. The net retardation adds
    stresses along the ray as vectors, which is accurate while it is well under a wavelength.
    """
    lo, hi = state.x.min(axis=0), state.x.max(axis=0)
    mid = 0.5 * (lo[1] + hi[1])
    half = margin * max(hi[0], 0.5 * (hi[1] - lo[1]))
    reach = 1.05 * np.hypot(hi[0], 0.5 * (hi[1] - lo[1]))
    spacing = max(hi[0], hi[1] - lo[1]) / 400
    origin, table = stress_table(state, spacing)
    t = np.radians(tilt)
    axes = np.array([[1, 0, 0], [0, np.sin(t), np.cos(t)], [0, np.cos(t), -np.sin(t)]], float)
    c = half * (2 * (np.arange(size) + 0.5) / size - 1)
    u, v = (g.ravel() for g in np.meshgrid(c, -c))
    k = np.pi * stress_optic / WAVES
    J, path, delay = [], [], []
    for i in range(0, len(u), 40000):
        a, b = u[i:i + 40000], v[i:i + 40000]
        cols = []
        for j in range(2):
            E0 = np.zeros((2, len(a), len(WAVES)), complex)
            E0[j] = 1
            E, p, w = _trace(a, b, axes, table, origin[1] - mid, spacing, reach, steps, k, E0)
            cols.append(np.asarray(E))
        J.append(np.stack(cols, 1))
        path.append(np.asarray(p))
        delay.append(stress_optic * np.hypot(*np.asarray(w)))
    shape = (size, size)
    return (np.concatenate(J, 2).reshape(2, 2, *shape, len(WAVES)), np.concatenate(path).reshape(shape),
            np.concatenate(delay).reshape(shape), half)


def intensity(jones, view, angle=45.0):
    """Transmitted fraction at each wavelength. angle: polarizer direction, degrees."""
    t = np.radians(angle)
    P, A = np.array([np.cos(t), np.sin(t)], complex), np.array([-np.sin(t), np.cos(t)], complex)
    M = jones
    if view == "circular":
        P, A = np.array([1, 1j]) / np.sqrt(2), np.array([1, 1j]) / np.sqrt(2)
        A = A.conj()        # passes only the opposite handedness (used conjugated below)
    elif view == "tint":    # slow axis at 45 degrees to the polarizer
        s = t + np.pi / 4
        R = np.array([[np.cos(2 * s), np.sin(2 * s)], [np.sin(2 * s), -np.cos(2 * s)]])
        ph = np.pi * TINT / WAVES
        plate = np.cos(ph) * np.eye(2)[..., None] - 1j * np.sin(ph) * R[..., None]
        M = np.einsum("ijw,jk...w->ik...w", plate, jones)
    elif view != "plane":
        raise ValueError(f"unknown view {view!r}")
    return np.abs(np.einsum("i,ij...,j->...", A.conj(), M, P)) ** 2


def picture(jones, path, view, angle=45.0, exposure=1.0, outline=0.12):
    """(size, size, 3) sRGB image. outline: strength of a faint silhouette, drawn for orientation;
    index-matched glass has none."""
    rgb = np.clip(exposure * intensity(jones, view, angle) @ COLOR, 0, None)
    g = np.hypot(*np.gradient(path))
    edge = np.clip(g / max(np.percentile(g[g > 0], 97), 1e-30), 0, 1) if (g > 0).any() else g
    rgb = np.clip(rgb + outline * (edge * (0.5 if view == "tint" else 1.0))[..., None] ** 2, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
