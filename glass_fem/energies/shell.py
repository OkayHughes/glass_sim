"""Shell-of-revolution element: a cubic Hermite meridian with a material column through the wall.

The meridian is one material surface inside the wall, traversed with the cavity on its left-hand
(inner) side: from the bottom pole up to the pipe. Its normal n points outward and d is the signed
distance along it. Normals stay straight and normal (Kirchhoff). Every material layer keeps its
volume: the volume between the meridian and depth d, per dxi and per 2 pi,

    W = r |x'| (d + (ks + kt) d^2 / 2 + ks kt d^3 / 3),

is constant in time, which gives d on any later shape. The layer's in-plane strains then follow
from its own radius and arc length, and incompressibility gives the strain through the wall.

"Basic" dissipation is the thin-sheet law of Ribe (2002) and Batty et al. (2012) in moment form,

    Psi = mu0 Q(e, e) + 2 mu1 Q(e, k) + mu2 Q(k, k),   Q(a, b) = a:b + tr(a) tr(b),

with e the meridian's strain rate and k its rate of change of curvature. For uniform viscosity
it gives N = 2 eta h (e + tr e) and |M| = eta h^3 / 6 (k + tr k). It also takes over from the
layered form where the wall bends more tightly than its own half thickness.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .. import tools as tl

TWO_PI = 2 * np.pi
_g, _w = np.polynomial.legendre.leggauss(6)
XI, WX = 0.5 * (1 + _g), 0.5 * _w      # points along the element, xi in [0, 1]
NQ = len(XI)
LIN = np.stack([1 - XI, XI], 1)        # linear shapes at XI

# Column levels: material coordinate in [-1, 1], a fraction of W on each side of the meridian.
SIDE = 4
_s = np.sin(0.5 * np.pi * np.arange(SIDE + 1) / SIDE)
LEVELS = np.concatenate([-_s[::-1], _s[1:]])
NL = len(LEVELS)
_a = np.array([-1, 1]) / np.sqrt(3)
_len = np.diff(LEVELS)
DEPTH = (0.5 * (LEVELS[1:] + LEVELS[:-1])[:, None] + 0.5 * _len[:, None] * _a).ravel()
WD = np.repeat(0.5 * _len, 2)
DEPTH_SHAPES = np.stack([np.interp(DEPTH, LEVELS, row) for row in np.eye(NL)], 1)


def hermite(xi):
    """Shapes for (x0, x0' ds, x1, x1' ds) and their first two xi derivatives."""
    xi = np.asarray(xi)
    o = np.ones_like(xi)
    H = np.stack([1 - 3 * xi**2 + 2 * xi**3, xi - 2 * xi**2 + xi**3, 3 * xi**2 - 2 * xi**3,
                  xi**3 - xi**2], -1)
    D = np.stack([6 * xi**2 - 6 * xi, 1 - 4 * xi + 3 * xi**2, 6 * xi - 6 * xi**2,
                  3 * xi**2 - 2 * xi], -1)
    D2 = np.stack([12 * xi - 6, 6 * xi - 4 * o, 6 - 12 * xi, 6 * xi - 2 * o], -1)
    return H, D, D2


GAUSS = hermite(XI)
SAMPLE = np.linspace(0, 1, 13)


def lagrange(xi):
    """Interpolation from the points XI to xi."""
    out = np.ones((len(xi), NQ))
    for j in range(NQ):
        for k in range(NQ):
            if k != j:
                out[:, j] *= (xi - XI[k]) / (XI[j] - XI[k])
    return out


def meridian(q, ds, shapes=GAUSS):
    """(position, unit tangent, outward normal, |x'|, ks, kt) of an element. q: (2, 4)."""
    H, D, D2 = shapes
    c = jnp.stack([q[0, :2], ds * q[0, 2:], q[1, :2], ds * q[1, 2:]])
    x, d, dd = H @ c, D @ c, D2 @ c
    m = jnp.sqrt(jnp.sum(d**2, axis=1))
    t = d / m[:, None]
    n = jnp.stack([t[:, 1], -t[:, 0]], 1)
    ks = (d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / m**3
    return x, t, n, m, ks, n[:, 0] / x[:, 0]


# A layer of volume v per area folds at |k| v = 1/2 when bent one way and 1/3 when bent both ways.
# Spheres and tubes reach 0.19 and 0.22 at a wall of half the radius, so they stay exact.
FOLD_START, FOLD_MAX = 0.24, 0.30


def _limit(k, hi, ho):
    """Curvature, saturating smoothly before an offset surface would fold on itself."""
    size = jnp.where(k > 0, hi, ho)
    c, room = jnp.abs(k) * size, FOLD_MAX - FOLD_START
    soft = FOLD_START + room * jnp.tanh((c - FOLD_START) / room)
    return jnp.where(c < FOLD_START, k, jnp.sign(k) * soft / size)


def depth(v, ks, kt):
    """Solve d + (ks + kt) d^2 / 2 + ks kt d^3 / 3 = v."""
    f = lambda d: d + 0.5 * (ks + kt) * d**2 + ks * kt * d**3 / 3 - v
    df = lambda d: (1 + ks * d) * (1 + kt * d)
    d = v
    for _ in range(8):
        d = d - f(d) / jnp.maximum(df(d), 0.02)
    d = jax.lax.stop_gradient(d)
    for _ in range(2):      # enough for exact first and second derivatives
        d = d - f(d) / df(d)
    return d


def _wall(X, ds, W, shapes=GAUSS):
    """Flat half thicknesses, lagged to the start of the step: (inner, outer)."""
    x, _, _, m, _, _ = meridian(X, ds, shapes)
    return W / (x[:, 0] * m)[:, None]


def _layers(q, ds, W, half, frac, shapes=GAUSS):
    """Signed distance of the material depths `frac`, and the limited curvatures. (nq, nd)"""
    x, _, _, m, ks, kt = meridian(q, ds, shapes)
    ks, kt = (_limit(k, half[:, 0], half[:, 1])[:, None] for k in (ks, kt))
    v = jnp.where(frac < 0, W[:, :1], W[:, 1:]) * frac / (x[:, 0] * m)[:, None]
    return depth(v, ks, kt), ks, kt


def _strains(q, X, ds, W, layered):
    """Strain increments (meridional, hoop, through the wall) at every depth point.

    They are plain stretches minus one, as in the solid element, so that both models make the same
    error at a finite time step.
    """
    half = _wall(X, ds, W)
    x, _, _, m, ks, kt = meridian(q, ds)
    x0, _, _, m0, ks0, kt0 = meridian(X, ds)
    d, a, b = _layers(q, ds, W, half, DEPTH)
    d0, a0, b0 = _layers(X, ds, W, half, DEPTH)
    ls, lt = (m / m0)[:, None], (x[:, 0] / x0[:, 0])[:, None]
    fs, ft = ls * (1 + a * d) / (1 + a0 * d0), lt * (1 + b * d) / (1 + b0 * d0)
    full = (fs - 1, ft - 1, 1 / (fs * ft) - 1)
    flat = jnp.where(DEPTH < 0, half[:, :1], half[:, 1:]) * DEPTH
    bs, bt = flat * (ks - ks0)[:, None], flat * (kt - kt0)[:, None]
    thin = (ls - 1 + bs, lt - 1 + bt, 1 / (ls * lt) - 1 - bs - bt)
    fold = jnp.maximum(*(jnp.abs(k) * jnp.where(k > 0, half[:, 0], half[:, 1])
                         for k in (ks0, kt0)))
    s = jnp.clip((FOLD_MAX - fold) / (FOLD_MAX - FOLD_START), 0, 1)
    w = (layered * s * s * (3 - 2 * s))[:, None]
    return full, thin, w, d


def _square(e):
    return e[0] ** 2 + e[1] ** 2 + e[2] ** 2


def _energy(q, X, ds, W, eta, rho, gamma, layered, dt, g, omega):
    """dt Psi + gravity + centrifugal potential + tension of both faces."""
    full, thin, w, d = _strains(q, X, ds, W, layered)
    vol = TWO_PI * WX[:, None] * WD * jnp.where(DEPTH < 0, W[:, :1], W[:, 1:])
    x, _, n, m, _, _ = meridian(q, ds)
    r, z = (x[:, i, None] + d * n[:, i, None] for i in (0, 1))
    bulk = vol * (eta * (w * _square(full) + (1 - w) * _square(thin)) / dt
                  - rho * (g * z + 0.5 * omega**2 * r**2))
    face, a, b = _layers(q, ds, W, _wall(X, ds, W), np.array([-1.0, 1.0]))
    area = TWO_PI * WX * x[:, 0] * m * jnp.sum((1 + a * face) * (1 + b * face), axis=1)
    return jnp.sum(bulk) + gamma * jnp.sum(area)


def _enclosed(q, ds):
    """Volume between the meridian and the axis."""
    H, D, _ = GAUSS
    c = jnp.stack([q[0, :2], ds * q[0, 2:], q[1, :2], ds * q[1, 2:]])
    return np.pi * jnp.sum(WX * (H @ c[:, 0]) ** 2 * (D @ c[:, 1]))


def _values(q, X, ds, W, *rest):
    x, _, _, m, _, _ = meridian(q, ds)
    x0, _, _, m0, _, _ = meridian(X, ds)
    face, a, b = _layers(q, ds, W, _wall(X, ds, W), np.array([-1.0, 1.0]))
    ok = jnp.minimum(jnp.minimum((x[:, 0] / x0[:, 0]).min(), (m / m0).min()),
                     jnp.minimum((1 + a * face).min(), (1 + b * face).min()))
    return _energy(q, X, ds, W, *rest), _enclosed(q, ds), ok


def _derivatives(q, X, ds, W, *rest):
    E = lambda y: _energy(y.reshape(2, 4), X, ds, W, *rest)
    V = lambda y: _enclosed(y.reshape(2, 4), ds)
    y = q.reshape(-1)
    return jax.grad(E)(y), jax.hessian(E)(y), jax.grad(V)(y), jax.hessian(V)(y)


def _strain_size(q, X, ds, W, layered):
    full, thin, w, _ = _strains(q, X, ds, W, layered)
    return jnp.sqrt((w * _square(full) + (1 - w) * _square(thin)).max())


def _swirl(q, ds, W, eta, dt):
    """Stiffness of the twist increment, uniform through the wall."""
    x, _, _, m, _, _ = meridian(q, ds)
    d, a, b = _layers(q, ds, W, _wall(q, ds, W), DEPTH)
    vol = TWO_PI * WX[:, None] * WD * jnp.where(DEPTH < 0, W[:, :1], W[:, 1:])
    k = jnp.sum(vol * eta * (x[:, 0, None] * (1 + b * d) / (m[:, None] * (1 + a * d))) ** 2) / dt
    return k * jnp.array([[1.0, -1.0], [-1.0, 1.0]])


# Faces and tools ---------------------------------------------------------------------------
def _faces(q, ds, W, xi_shapes, interp):
    """(inner points, outer points, meridian points, normals) at sample positions.

    W / (r |x'|) is smooth up to the pole, so that ratio is interpolated.
    """
    half = interp @ _wall(q, ds, W)
    H, D, D2 = xi_shapes
    c = jnp.stack([q[0, :2], ds * q[0, 2:], q[1, :2], ds * q[1, 2:]])
    x, d1, d2 = H @ c, D @ c, D2 @ c
    m = jnp.sqrt((d1**2).sum(1))
    n = jnp.stack([d1[:, 1], -d1[:, 0]], 1) / m[:, None]
    ks = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / m**3
    on_axis = x[:, 0] < 1e-12
    kt = jnp.where(on_axis, ks, n[:, 0] / jnp.where(on_axis, 1.0, x[:, 0]))
    ks, kt = (_limit(k, half[:, 0], half[:, 1]) for k in (ks, kt))
    return x + depth(-half[:, 0], ks, kt)[:, None] * n, x + depth(half[:, 1], ks, kt)[:, None] * n, x, n


def _outer(q, X, ds, W):
    """Outer-face points at XI, with lagged area weights and tangents."""
    half = _wall(X, ds, W)
    one = np.array([1.0])
    x, _, n, _, _, _ = meridian(q, ds)
    x0, t0, _, m0, _, _ = meridian(X, ds)
    d, _, _ = _layers(q, ds, W, half, one)
    d0, a, b = _layers(X, ds, W, half, one)
    area = TWO_PI * WX * x0[:, 0] * m0 * ((1 + a * d0) * (1 + b * d0))[:, 0]
    return x + d * n, area, t0


def _gaps(points, row, center):
    return jax.vmap(lambda p: tl.signed_distance(row, center, p))(points)


def _contact(q, X, ds, W, rows, c0, c1, dt):
    y, area, tangent = _outer(q, X, ds, W)
    Y, _, _ = _outer(X, X, ds, W)

    def one(row, a, b):
        g = lambda name: tl.get(row, name)
        press = tl.barrier(_gaps(y, row, b), g("reach"), g("stiffness"))
        w = tl.contact_weight(_gaps(Y, row, a), g("reach"), g("stiffness"))
        slip = jnp.sum((y - Y - (b - a)) * tangent, axis=1) / dt
        return area @ (press + 0.5 * dt * g("fraction") * g("slip") * w * slip**2)

    return jnp.sum(jax.vmap(one)(rows, c0, c1))


def _contact_derivatives(q, X, *rest):
    f = lambda y: _contact(y.reshape(2, 4), X, *rest)
    y = q.reshape(-1)
    return jax.grad(f)(y), jax.hessian(f)(y)


def _report(q, ds, W, rows, c):
    """Per tool: smallest gap at quadrature points, smallest on a dense sample, normal load."""
    y, area, _ = _outer(q, q, ds, W)
    dense = _faces(q, ds, W, hermite(SAMPLE), lagrange(SAMPLE))[1]

    def one(row, a):
        gaps = _gaps(y, row, a)
        push = tl.pressure(gaps, tl.get(row, "reach"), tl.get(row, "stiffness"))
        return gaps.min(), _gaps(dense, row, a).min(), area @ push

    return jax.vmap(one)(rows, c)


def _drag(q, ds, W, rows, c, dt):
    y, area, _ = _outer(q, q, ds, W)

    def one(row, a):
        g = lambda name: tl.get(row, name)
        w = tl.contact_weight(_gaps(y, row, a), g("reach"), g("stiffness"))
        k = area * y[:, 0] ** 2 * w * g("fraction") * g("slip") / dt * (1 - g("roll"))
        return jnp.einsum("q,qa,qb->ab", k, LIN, LIN), k @ LIN

    K, f = jax.vmap(one)(rows, c)
    return K.sum(0), f.sum(0)


def _columns(q, ds, W, rows, c):
    """Geometry for the heat step, integrated against the linear shapes of the two end nodes.

    Returns volumes (2, NL), through-wall area / distance (2, NL-1), lateral width / length (NL,),
    face areas (2, inner/outer), outer-face area weights per point (NQ, 2), heights of the outer
    points and tool contact (covered, h, h T) at them.
    """
    x, _, n, m, _, _ = meridian(q, ds)
    d, a, b = _layers(q, ds, W, _wall(q, ds, W), LEVELS)
    A = TWO_PI * (WX * x[:, 0] * m)[:, None] * (1 + a * d) * (1 + b * d)
    share = WD @ jnp.where(DEPTH[:, None] < 0, DEPTH_SHAPES, 0.0)
    share_out = WD @ jnp.where(DEPTH[:, None] > 0, DEPTH_SHAPES, 0.0)
    vol = LIN.T @ (TWO_PI * WX[:, None] * (W[:, :1] * share + W[:, 1:] * share_out))
    gap = jnp.diff(d, axis=1)
    mid = 0.5 * (d[:, 1:] + d[:, :-1])
    Am = TWO_PI * (WX * x[:, 0] * m)[:, None] * (1 + a * mid) * (1 + b * mid)
    width = jnp.zeros_like(d).at[:, 1:].add(0.5 * gap).at[:, :-1].add(0.5 * gap)
    lateral = jnp.sum(TWO_PI * WX[:, None] * width * x[:, 0, None] * (1 + b * d)
                      / (m[:, None] * (1 + a * d)), axis=0)
    y = x + d[:, -1:] * n

    def one(row, at):
        w = tl.get(row, "fraction") * tl.contact_weight(
            _gaps(y, row, at), tl.get(row, "reach"), tl.get(row, "stiffness"))
        h = w * tl.get(row, "conductance")
        return jnp.stack([w, h, h * tl.get(row, "T")])
    touch = jnp.sum(jax.vmap(one)(rows, c), axis=0)
    touch = touch.at[0].set(jnp.minimum(touch[0], 1.0))
    return (vol, LIN.T @ (Am / gap), lateral, LIN.T @ A[:, jnp.array([0, NL - 1])],
            A[:, -1:] * LIN, y[:, 1], touch)


_N8 = (0,) * 8
values = jax.jit(jax.vmap(_values, _N8 + (None, None, None)))
derivatives = jax.jit(jax.vmap(_derivatives, _N8 + (None, None, None)))
strain_size = jax.jit(jax.vmap(_strain_size))
swirl = jax.jit(jax.vmap(_swirl, (0, 0, 0, 0, None)))
contact = jax.jit(jax.vmap(_contact, (0, 0, 0, 0, None, None, None, None)))
contact_derivatives = jax.jit(jax.vmap(_contact_derivatives, (0, 0, 0, 0, None, None, None, None)))
report = jax.jit(jax.vmap(_report, (0, 0, 0, None, None)))
drag = jax.jit(jax.vmap(_drag, (0, 0, 0, None, None, None)))
columns = jax.jit(jax.vmap(_columns, (0, 0, 0, None, None)))


def faces(q, ds, W, xi=SAMPLE):
    """(inner, outer, meridian, normal) points of every element at local positions xi."""
    s, i = hermite(xi), lagrange(np.asarray(xi))
    return [np.asarray(a) for a in jax.vmap(lambda *e: _faces(*e, s, i))(q, ds, W)]
