"""Viscosity law, flow-solve cap and per-glass properties. SI units, temperatures in deg C."""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

SHEAR_MODULUS = 29e9  # Pa, used only for relaxation-time estimates


class Fixpoint(NamedTuple):
    T: float
    log10_eta: float
    provisional: bool = False


# Spectrum System 96 transparents. Temperatures: glasstips.blogspot.com (a guide only), +-6 C.
# The handoff table lists 10^12.4 Pa.s at the annealing point. No VFT curve passes within
# +-6 C of all three points with that value, so the commonly cited 10^12.0 is used instead.
SYSTEM96_FIXPOINTS = {
    "strain": Fixpoint(476.0, 13.5),
    "anneal": Fixpoint(513.0, 12.0),
    "softening": Fixpoint(680.0, 6.65),
    # PROVISIONAL: estimated from generic soda-lime behavior, not manufacturer data. It sets
    # all forming speeds. Replace it when a measured viscosity near 10^3 Pa.s is available.
    "working": Fixpoint(960.0, 3.0, provisional=True),
}


def fit_vft(fixpoints):
    """Least-squares (A, B, T0) of log10(eta) = A + B / (T - T0)."""
    T = np.array([f.T for f in fixpoints])
    y = np.array([f.log10_eta for f in fixpoints])
    fit = least_squares(lambda q: q[0] + q[1] / (T - q[2]) - y, [-2.0, 4500.0, 200.0],
                        x_scale=[1.0, 1000.0, 100.0], xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return tuple(float(v) for v in fit.x)


class Glasses(NamedTuple):
    """One entry per glass ID in every array."""
    A: np.ndarray
    B: np.ndarray
    T0: np.ndarray
    eta_cap: np.ndarray   # Pa.s
    rho: np.ndarray       # kg/m^3
    gamma: np.ndarray     # N/m
    alpha: np.ndarray     # 1/K
    E: np.ndarray         # Pa
    nu: np.ndarray
    # Thermal properties. All PROVISIONAL soda-lime estimates, colors included.
    k: np.ndarray           # W/m/K, phonon conduction only
    cp: np.ndarray          # J/kg/K near working temperatures
    kappa: np.ndarray       # 1/m, absorption in the semi-transparent band
    band_edge: np.ndarray   # m, longer wavelengths are treated as opaque
    emissivity: np.ndarray  # surface emissivity in the opaque band


def _glass(A, B, T0, eta_cap=1e8, rho=2500.0, gamma=0.3, alpha=96e-7, E=70e9, nu=0.22,
           k=1.2, cp=1200.0, kappa=30.0, band_edge=2.8e-6, emissivity=0.9):
    return Glasses(*(np.array([float(v)]) for v in (
        A, B, T0, eta_cap, rho, gamma, alpha, E, nu, k, cp, kappa, band_edge, emissivity)))


def system96(**overrides):
    return _glass(*fit_vft(SYSTEM96_FIXPOINTS.values()), **overrides)


def uniform(eta, **overrides):
    """Temperature-independent viscosity without a cap, for verification."""
    return _glass(np.log10(eta), 0.0, 0.0, **{"eta_cap": np.inf, **overrides})


def stack(*glasses):
    return Glasses(*(np.concatenate(f) for f in zip(*glasses)))


def log10_viscosity(glasses, gid, T):
    """Uncapped law. Saturates at 10^30 Pa.s so it stays finite near and below T0."""
    A, B, T0 = (jnp.asarray(f)[gid] for f in (glasses.A, glasses.B, glasses.T0))
    return A + B / jnp.maximum(T - T0, B / (30.0 - A) + 1e-9)


CAP_STEP = 0.1      # s: the time step for which eta_cap makes cold glass rigid enough


def viscosity(glasses, gid, T, dt=CAP_STEP):
    """Flow-solve viscosity: a smooth (harmonic) cap, always below the cap.

    The cap is eta_cap for steps up to CAP_STEP and grows in proportion for longer ones, so capped glass
    strains no more in a long step than in a short one. Without that a cold piece creeps under its own
    weight through hours in an annealer: 12% in 20 minutes at 10^8 Pa.s.
    """
    eta = 10.0 ** log10_viscosity(glasses, gid, T)
    return eta / (1.0 + eta / (jnp.asarray(glasses.eta_cap)[gid] * max(1.0, dt / CAP_STEP)))


def temperature_at(glasses, gid, log10_eta):
    return glasses.T0[gid] + glasses.B[gid] / (log10_eta - glasses.A[gid])


def transition_band(glasses, gid, t_fast=1.0, t_slow=3600.0):
    """(bottom, top) temperatures where the Maxwell time eta/G spans t_slow to t_fast seconds."""
    return tuple(temperature_at(glasses, gid, np.log10(SHEAR_MODULUS * t)) for t in (t_slow, t_fast))
