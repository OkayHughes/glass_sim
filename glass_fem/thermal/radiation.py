"""Blackbody emission split at a band edge. Temperatures in deg C, fluxes in W/m^2."""
import jax.numpy as jnp

SIGMA = 5.670374419e-8
C2 = 1.438776877e-2   # m K
ZERO_C = 273.15
_n = jnp.arange(1.0, 25.0)


def emission(T, edge):
    """(short, long) hemispherical emission below and above the wavelength edge (m)."""
    K = jnp.asarray(T) + ZERO_C
    x = (C2 / (edge * K))[..., None]
    short = 15 / jnp.pi**4 * jnp.sum(
        jnp.exp(-_n * x) / _n * (x**3 + 3 * x**2 / _n + 6 * x / _n**2 + 6 / _n**3), axis=-1)
    total = SIGMA * K**4
    return total * short, total * (1 - short)
