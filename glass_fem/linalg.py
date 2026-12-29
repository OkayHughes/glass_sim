"""Sparse direct solve shared by the flow, twist and heat steps."""
import numpy as np
import scipy.sparse.linalg as spla

RESIDUAL_TOL = 1e-9


def solve(K, rhs):
    """Solve a scaled system whose sparsity pattern is symmetric.

    Symmetric-mode ordering handles the dense rows of sealed cavities with about a tenth of the
    default fill, but pivots less. The refined residual is checked, and a fully pivoted
    factorization takes over if it is poor. Raises RuntimeError if K is singular.
    """
    K = K.tocsc()
    size = np.linalg.norm(rhs)
    try:
        lu = spla.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1,
                       options=dict(SymmetricMode=True))
        y = lu.solve(rhs)
        y += lu.solve(rhs - K @ y)
        if np.linalg.norm(rhs - K @ y) <= RESIDUAL_TOL * size:
            return y
    except RuntimeError:
        pass
    lu = spla.splu(K, permc_spec="COLAMD")
    y = lu.solve(rhs)
    return y + lu.solve(rhs - K @ y)
