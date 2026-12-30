"""Quasi-static viscous glassblowing simulator. Stage 1: axisymmetric (r, z)."""
import os

import jax

jax.config.update("jax_enable_x64", True)
# The processor by default. GLASS_FEM_PLATFORMS=cuda,cpu tries a graphics card first.
jax.config.update("jax_platforms", os.environ.get("GLASS_FEM_PLATFORMS", "cpu"))
