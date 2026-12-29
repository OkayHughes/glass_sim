"""Quadrature and shape functions: quadratic triangles, linear pressure, quadratic edges."""
import numpy as np

# Dunavant degree-5 rule. It integrates the volume constraint r det(dx/dxi) q exactly.
_s = np.sqrt(15.0)
_a, _b = (6 - _s) / 21, (6 + _s) / 21
_bary = [(1 / 3, 1 / 3, 1 / 3)]
for _c in (_a, _b):
    _bary += [(1 - 2 * _c, _c, _c), (_c, 1 - 2 * _c, _c), (_c, _c, 1 - 2 * _c)]
L = np.array(_bary)                      # (7, 3) barycentric = pressure shapes
W = np.array([9 / 80] + [(155 - _s) / 2400] * 3 + [(155 + _s) / 2400] * 3)

_dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
_pairs = [(0, 1), (1, 2), (2, 0)]


def p2(l):
    N = np.concatenate([l * (2 * l - 1), np.stack([4 * l[:, i] * l[:, j] for i, j in _pairs], 1)], 1)
    dc = (4 * l - 1)[:, :, None] * _dL
    dm = np.stack([4 * (l[:, i, None] * _dL[j] + l[:, j, None] * _dL[i]) for i, j in _pairs], 1)
    return N, np.concatenate([dc, dm], 1)


N, DN = p2(L)                            # (7, 6), (7, 6, 2)

S, WS = np.polynomial.legendre.leggauss(4)
NE = np.stack([S * (S - 1) / 2, S * (S + 1) / 2, 1 - S**2], 1)   # start, end, mid
DNE = np.stack([S - 0.5, S + 0.5, -2 * S], 1)
