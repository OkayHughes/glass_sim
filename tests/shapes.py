"""Shared test geometries."""
import numpy as np

from glass_fem.mesh.generate import Segment, line, mesh_mapped, mesh_region
from glass_fem.state import (AXIS, BONDED, CAVITY, FREE, GRIP_A, GRIP_B, SYMMETRY, WALL,
                             boundary_condition)


def cylinder(radius, length, nr, nz):
    """z from 0 (GRIP_A) to length (GRIP_B). The end faces carry no surface tension.

    Use hanging_gob when capillarity matters: a free sharp corner sits in one element, which
    degenerates as the corner rounds off.
    """
    return mesh_mapped(lambda u, v: (radius * u, length * v), nr, nz,
                       [(BONDED, GRIP_A), (FREE, 0), (BONDED, GRIP_B), (BONDED, AXIS)])


def tube(inner, thickness, length, nr, nz):
    """Inner wall tagged WALL."""
    return mesh_mapped(lambda u, v: (inner + thickness * u, length * v), nr, nz,
                       [(BONDED, GRIP_A), (FREE, 0), (BONDED, GRIP_B), (BONDED, WALL)])


def half_shell(Ri, Ro, nr, nt):
    """Upper half of a spherical shell around cavity 0, cut at the z = 0 symmetry plane."""
    def f(u, v):
        rho, a = Ri + (Ro - Ri) * u, 0.5 * np.pi * v
        return rho * np.cos(a), rho * np.sin(a)
    return mesh_mapped(f, nr, nt, [(BONDED, SYMMETRY), (FREE, 0), (BONDED, AXIS), (CAVITY, 0)])


def half_drop(R, eps, n):
    """Upper half of a drop with radius R (1 + eps P2(cos theta))."""
    def arc(s):
        a = 0.5 * np.pi * np.asarray(s)
        rho = R * (1 + eps * 0.5 * (3 * np.sin(a) ** 2 - 1))
        return np.column_stack([rho * np.cos(a), rho * np.sin(a)])
    top = float(arc(np.array([1.0]))[0, 1])
    side = float(arc(np.array([0.0]))[0, 0])
    k = max(2, round(n * 2 / np.pi))
    h = 0.5 * np.pi * R / n
    return mesh_region([Segment(line([0, 0], [side, 0]), k, BONDED, SYMMETRY),
                        Segment(arc, n, FREE),
                        Segment(line([0, top], [0, 0]), k, BONDED, AXIS)], 0.6 * h * h)


def hanging_gob(a, L, n):
    """Cylinder with a hemispherical free end at z = 0, gripped at z = L."""
    def arc(s):
        t = 0.5 * np.pi * np.asarray(s)
        return np.column_stack([a * np.sin(t), a - a * np.cos(t)])
    h = a / n
    return mesh_region([Segment(arc, round(0.5 * np.pi * n), FREE),
                        Segment(line([a, a], [a, L]), round((L - a) / h), FREE),
                        Segment(line([a, L], [0, L]), n, BONDED, GRIP_B),
                        Segment(line([0, L], [0, 0]), round(L / h), BONDED, AXIS)], 0.6 * h * h)


SYM = boundary_condition(SYMMETRY, vz=0.0)
