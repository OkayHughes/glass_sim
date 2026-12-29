"""Tier A monitor: temperature-only necessary conditions for thermal cracking."""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..materials import transition_band

PRACTICAL_STRENGTH = 50e6  # Pa, the handoff's rough practical strength


class TierA(NamedTuple):
    frozen: np.ndarray        # below the bottom of the transition band
    stress_index: np.ndarray  # Pa, E alpha / (1 - nu) times the departure from freeze-in
    band_margin: np.ndarray   # deg C above the band bottom; negative where frozen
    margin: np.ndarray        # smooth scalar, 1 - (soft maximum of index) / strength


def node_glass(state):
    if state.T.ndim == 2:       # shell columns: one row of levels per meridian node
        return np.broadcast_to(np.append(state.glass, state.glass[-1])[:, None], state.T.shape)
    gid = np.zeros(len(state.x), dtype=np.int64)
    gid[np.asarray(state.tri).ravel()] = np.repeat(state.glass, 6)
    return gid


def update_freeze_record(state, params):
    """Record the freeze-in temperature on cooling below the band; forget it above the band.

    Freezing is instantaneous, so the recorded value is the band bottom.
    """
    bottom, top = transition_band(params.glasses, node_glass(state))
    rec = np.where(np.isnan(state.T_freeze) & (state.T < bottom), bottom, state.T_freeze)
    return np.where(state.T > top, np.nan, rec)


def evaluate(state, params, strength=PRACTICAL_STRENGTH, sharpness=20.0):
    g, gid = params.glasses, node_glass(state)
    bottom, _ = transition_band(g, gid)
    departure = np.where(np.isnan(state.T_freeze), 0.0, state.T_freeze - state.T)
    index = g.E[gid] * g.alpha[gid] / (1 - g.nu[gid]) * np.maximum(departure, 0.0)
    y = sharpness * index / strength
    softmax = (y.max() + jnp.log(jnp.mean(jnp.exp(y - y.max())))) / sharpness
    return TierA(state.T < bottom, index, state.T - bottom, np.asarray(1.0 - softmax))
