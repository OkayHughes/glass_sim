"""Quasi-static viscous glassblowing simulator. Stage 1: axisymmetric (r, z)."""
import os
import platform

if platform.machine() == "ppc64le":
    # JAX 0.4.25 built from source for POWER returns wrong, unrepeatable numbers from multi-threaded
    # kernels once a batch passes a few thousand elements. One thread is correct. Set before JAX starts.
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax

jax.config.update("jax_enable_x64", True)
# The processor by default. GLASS_FEM_PLATFORMS=cuda,cpu tries a graphics card first.
jax.config.update("jax_platforms", os.environ.get("GLASS_FEM_PLATFORMS", "cpu"))
