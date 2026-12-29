"""Where the piece is: radiating walls, air temperature and convection.

An Environment holds two zones split at the plane z = z_edge, blended over `width`. The low-z
zone is the tip side, so a partly inserted piece has a glory hole below and the bench above.
All preset numbers are PROVISIONAL.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .radiation import emission

#                 radiating wall (C), air (C), convection (W/m^2/K)
BENCH = np.array([25.0, 25.0, 15.0])
GLORY_HOLE = np.array([1150.0, 1150.0, 25.0])
ANNEALER = np.array([510.0, 510.0, 10.0])


class Environment(NamedTuple):
    tip: np.ndarray
    pipe: np.ndarray
    z_edge: np.ndarray = np.array(0.0)
    width: np.ndarray = np.array(0.005)
    cavity_h: np.ndarray = np.array(5.0)    # convection to enclosed gas, W/m^2/K
    breath_T: np.ndarray = np.array(35.0)   # temperature of added breath, C


def uniform(zone, **kw):
    return Environment(zone, zone, **kw)


def sample(env, z, band_edge):
    """(short-band irradiation, long-band irradiation, h, h * T_air) at height z."""
    w = 0.5 * (1 - jnp.tanh((z - env.z_edge) / env.width))
    out = 0.0
    for weight, zone in ((w, env.tip), (1 - w, env.pipe)):
        s, l = emission(zone[0], band_edge)
        out = out + weight[..., None] * jnp.stack([s, l, zone[2], zone[2] * zone[1]])
    return out
