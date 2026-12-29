"""Axisymmetric tools: rigid (r, z) sections with prescribed motion, one parameter row each.

A tool is a ring around the piece. `fraction` is the part of the circumference really touched: it
scales friction and heat exchange, while the normal force acts on the full ring. Marvers and
paddles therefore shape the profile and draw heat, but their work of restoring roundness needs 3D.

Slip coefficients, conductances, temperatures and fractions are PROVISIONAL.
"""
import jax.numpy as jnp
import numpy as np

MAX_TOOLS = 4
FIELDS = ("kind", "r", "z", "vr", "vz", "t0", "t1", "angle", "half", "radius", "slip",
          "conductance", "T", "fraction", "roll", "reach", "stiffness", "ar", "az")
_I = {name: i for i, name in enumerate(FIELDS)}
NONE, PLANE, CAPSULE, CUP = range(4)
FAR = 1e3
FIRM = 100.0   # Pa, contact pressure at which friction and conductance reach half strength


def tool(kind, at, velocity=(0.0, 0.0), during=(0.0, np.inf), angle=0.0, half=0.0, radius=np.inf,
         slip=1e5, conductance=1000.0, T=100.0, fraction=1.0, roll=0.0, reach=2e-4, stiffness=1e9,
         accel=(0.0, 0.0)):
    """A tool at position `at`, moving from `velocity` with constant `accel` in the window `during`.

    slip: tangential traction per slip velocity, Pa.s/m. roll: 1 if the tool surface follows the
    rotation (no drag), 0 if it is held still. reach: distance at which contact begins, m.
    """
    return np.array([kind, *at, *velocity, *during, angle, half, radius, slip, conductance, T,
                     fraction, roll, reach, stiffness, *accel], dtype=float)


def marver(at, facing=(-1.0, 0.0), length=None, **kw):
    """A flat face centered at `at`; `facing` is its normal, pointing at the glass.

    Without a length it is an infinite plane. Give a length when the piece overhangs the edge:
    an infinite marver also meets the glass gripped by the pipe, which cannot yield.
    """
    kw = {**dict(slip=1e7, conductance=2000.0, T=60.0, fraction=0.1, roll=1.0), **kw}
    n = np.asarray(facing, float) / np.hypot(*facing)
    if length is None:
        return tool(PLANE, at, angle=np.arctan2(n[1], n[0]), **kw)
    edge = 0.005
    return tool(CAPSULE, np.asarray(at) - edge * n, angle=np.arctan2(n[0], -n[1]),
                half=0.5 * length - edge, radius=edge, **kw)


def jacks(at, radius=0.003, **kw):
    """Blades crossing the axis at right angles: a round section."""
    return tool(CAPSULE, at, radius=radius,
                **{**dict(slip=1e5, conductance=1500.0, T=150.0, fraction=0.1), **kw})


def paddle(at, length=0.04, thickness=0.006, along=(1.0, 0.0), **kw):
    """A flat bar with rounded ends, centered at `at`."""
    return tool(CAPSULE, at, angle=np.arctan2(along[1], along[0]), half=0.5 * (length - thickness),
                radius=0.5 * thickness,
                **{**dict(slip=1e6, conductance=400.0, T=100.0, fraction=1.0), **kw})


def block(center, radius, rim=0.0, **kw):
    """A spherical cup below the piece, opening toward the pipe. rim: height of its edge above
    `center`."""
    return tool(CUP, center, angle=-0.5 * np.pi, half=-rim, radius=radius,
                **{**dict(slip=1e3, conductance=500.0, T=100.0, fraction=0.4), **kw})


def toolset(*rows):
    out = np.tile(tool(NONE, (0.0, 0.0)), (MAX_TOOLS, 1))
    for i, row in enumerate(rows):
        out[i] = row
    return out


def get(rows, name):
    return rows[..., _I[name]]


def pose(rows, t):
    """Positions (k, 2) at time t."""
    rows = np.asarray(rows)
    run = np.clip(t, get(rows, "t0"), get(rows, "t1")) - get(rows, "t0")
    return (rows[:, [_I["r"], _I["z"]]] + run[:, None] * rows[:, [_I["vr"], _I["vz"]]]
            + 0.5 * run[:, None] ** 2 * rows[:, [_I["ar"], _I["az"]]])


def signed_distance(row, center, x):
    """Distance from x (2,) to one tool, negative inside it."""
    kind, half, radius = (get(row, f) for f in ("kind", "half", "radius"))
    a = jnp.array([jnp.cos(get(row, "angle")), jnp.sin(get(row, "angle"))])
    q = x - center
    along = q @ a
    finite = jnp.where(jnp.isfinite(radius), radius, 1.0)
    off = q - jnp.clip(along, -jnp.abs(half), jnp.abs(half)) * a
    capsule = jnp.sqrt(off @ off + 1e-24) - finite
    inside, below = finite - jnp.sqrt(q @ q + 1e-24), half - along
    cup = 0.5 * (inside + below + jnp.sqrt((inside - below) ** 2 + 1e-6 * finite**2))
    return jnp.select([kind == PLANE, kind == CAPSULE, kind == CUP], [along, capsule, cup], FAR)


def barrier(d, reach, stiffness):
    """Contact energy per area: -k (d - reach)^2 ln(d / reach), zero beyond reach.

    Below 0.5% of reach it continues as a quadratic, so a tool that moved into the glass still gives
    a finite, convex energy to start Newton from. Steps that end with d <= 0 are rejected.
    """
    f = lambda s: -(s - 1) ** 2 * jnp.log(s)
    s, c = d / reach, 0.005
    lc = np.log(c)
    f1 = -2 * (c - 1) * lc - (c - 1) ** 2 / c
    f2 = -2 * lc - 4 * (c - 1) / c + (c - 1) ** 2 / c**2
    ext = f(c) + f1 * (s - c) + 0.5 * f2 * (s - c) ** 2
    core = f(jnp.clip(s, c, 1.0))
    return stiffness * reach**2 * jnp.where(s >= 1, 0.0, jnp.where(s > c, core, ext))


def pressure(d, reach, stiffness):
    """Contact pressure, -d(barrier)/dd."""
    s, c = d / reach, 0.005
    slope = lambda s: -2 * (s - 1) * jnp.log(s) - (s - 1) ** 2 / s
    f2 = -2 * np.log(c) - 4 * (c - 1) / c + (c - 1) ** 2 / c**2
    core = slope(jnp.clip(s, c, 1.0))
    return -stiffness * reach * jnp.where(s >= 1, 0.0, jnp.where(s > c, core, core + f2 * (s - c)))


def contact_weight(d, reach, stiffness):
    """Share of full contact, from 0 out of reach to 1 at pressures well above FIRM."""
    p = pressure(d, reach, stiffness)
    return p / (p + FIRM)
