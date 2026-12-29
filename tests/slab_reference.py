"""Fine-grid 1D slab: conduction, opaque surface exchange and a semi-transparent band.

Written independently of the finite-element code. The semi-transparent band uses either full
radiative transport (discrete ordinates, exact attenuation per cell) or the P1 approximation.
"""
import numpy as np
from scipy.integrate import quad, solve_ivp

SIGMA, C2 = 5.670374419e-8, 1.438776877e-2


def short_fraction(T, edge):
    x = C2 / (edge * (T + 273.15))
    return 15 / np.pi**4 * quad(lambda y: y**3 / np.expm1(y), x, 60)[0]


class Table:
    """Band emission against temperature, tabulated from the Planck integral."""

    def __init__(self, edge):
        T = np.linspace(0, 1400, 701)
        f = np.array([short_fraction(t, edge) for t in T])
        e = SIGMA * (T + 273.15) ** 4
        from scipy.interpolate import CubicSpline
        self.short, self.long = CubicSpline(T, e * f), CubicSpline(T, e * (1 - f))


def transport_matrix(n, h, kappa):
    """Net absorbed power per volume = A E + b E_env (E: hemispherical emission)."""
    mu, w = np.polynomial.legendre.leggauss(16)
    mu, w = 0.5 * (mu + 1), 0.5 * w
    dx, A, b = h / n, np.zeros((n, n)), np.zeros(n)
    for m, wm in zip(mu, w):
        t = np.exp(-kappa * dx / m)
        for direction in (1, -1):
            I, Ib = np.zeros(n), 1.0                     # response to each cell and to the wall
            for i in range(n)[::direction]:
                J = t * I
                J[i] += 1 - t
                A[i] += 2 * m * wm * (I - J) / dx        # 2 pi mu w I, with I = E / pi
                b[i] += 2 * m * wm * (Ib - t * Ib) / dx
                I, Ib = J, t * Ib
    return A, b


def p1_matrix(n, h, kappa):
    dx, D = h / n, 1 / (3 * kappa)
    L = np.zeros((n, n))
    i = np.arange(n - 1)
    L[i, i] += D / dx**2; L[i + 1, i + 1] += D / dx**2
    L[i, i + 1] -= D / dx**2; L[i + 1, i] -= D / dx**2
    wall = 1 / (dx * (2 + dx / (2 * D)))                 # half cell in series with G/2 exchange
    src = np.zeros(n)
    for e in (0, n - 1):
        L[e, e] += wall
        src[e] = 4 * wall
    L += kappa * np.eye(n)
    Ginv = np.linalg.inv(L)
    return kappa * (Ginv * 4 * kappa - 4 * np.eye(n)), kappa * Ginv @ src


def cool_slab(h, T0, t_end, k, rho_cp, kappa, edge, emissivity, h_conv, T_env, model, n=150):
    """Returns (cell centers, final temperatures, surface temperature)."""
    tab, dx = Table(edge), h / n
    A, b = (transport_matrix if model == "transport" else p1_matrix)(n, h, kappa)
    irradiation = b * tab.short(T_env)

    def surface(Tc):
        """Surface temperature balancing half-cell conduction against the losses."""
        Ts = Tc
        for _ in range(20):
            f = 2 * k / dx * (Tc - Ts) - emissivity * (tab.long(Ts) - tab.long(T_env)) - h_conv * (Ts - T_env)
            Ts = Ts + f / (2 * k / dx + emissivity * tab.long(Ts, 1) + h_conv)
        return Ts

    def rhs(_, T):
        q = np.zeros(n + 1)
        q[1:-1] = -k * np.diff(T) / dx
        q[0] = -2 * k / dx * (T[0] - surface(T[0]))
        q[-1] = 2 * k / dx * (T[-1] - surface(T[-1]))
        return (-np.diff(q) / dx + A @ tab.short(T) + irradiation) / rho_cp

    T = solve_ivp(rhs, (0, t_end), np.full(n, T0), method="BDF", rtol=1e-7, atol=1e-5).y[:, -1]
    return (np.arange(n) + 0.5) * dx, T, surface(T[0])
