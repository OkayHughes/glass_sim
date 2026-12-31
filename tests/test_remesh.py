"""Task 3: boundary resampling, interior remesh and field transfers."""
import numpy as np
import pytest
from shapes import SYM, cylinder, half_drop, half_shell, hanging_gob

from glass_fem import materials
from glass_fem.energies import solid
from glass_fem.mesh.generate import Segment, line, mesh_region
from glass_fem.mesh.remesh import RemeshOptions, locate, quality, remesh, smooth_transfer
from glass_fem.state import (AXIS, BONDED, CAVITY, FREE, GRIP_B, R_GAS, Controls, Params,
                             boundary_condition, make_state, replace)
from glass_fem.step import Rupture, advance

HOT = Params(materials.uniform(1e3))
HANG = dict(bcs=boundary_condition(GRIP_B, vr=0, vz=0)[None], g_axial=np.array(-9.81))


def volume(s):
    return float(np.sum(solid.volume(s.x[s.tri])))


def cavity(s):
    from glass_fem.energies import boundary
    return float(np.sum(boundary.values(s.x[s.edges[s.edge_tag == CAVITY]])[1]))


def free_cylinder(a, L, n):
    """A cylinder whose free end is a sharp corner."""
    h = a / n
    return mesh_region([Segment(line([0, 0], [a, 0]), n, FREE),
                        Segment(line([a, 0], [a, L]), round(L / h), FREE),
                        Segment(line([a, L], [0, L]), n, BONDED, GRIP_B),
                        Segment(line([0, L], [0, 0]), round(L / h), BONDED, AXIS)], 0.6 * h * h)


@pytest.mark.parametrize("mesh, h", [(half_shell(0.02, 0.025, 2, 12), 0.004),
                                     (half_drop(0.01, 0.1, 10), 0.002),
                                     (hanging_gob(0.012, 0.05, 4), 0.003),
                                     (cylinder(0.01, 0.03, 4, 12), 0.003)])
def test_remesh_preserves_volumes_boundary_and_tags(mesh, h):
    s = make_state(mesh)
    o = remesh(s, RemeshOptions(h_max=h))
    assert quality(o) > 0.25
    assert volume(o) == pytest.approx(volume(s), rel=1e-10)
    if (s.edge_tag == CAVITY).any():
        assert cavity(o) == pytest.approx(cavity(s), rel=1e-10)
    assert set(np.unique(o.edge_tag)) == set(np.unique(s.edge_tag))
    for bit in (AXIS, GRIP_B, 4):
        a, b = s.x[(s.node_tag & bit) > 0], o.x[(o.node_tag & bit) > 0]
        assert len(a) == len(b) == 0 or np.allclose(
            [a.min(0), a.max(0)], [b.min(0), b.max(0)], atol=1e-6)
    np.testing.assert_allclose(o.refX[:, [0, 2]], o.x, atol=1e-6)


def test_locate_recovers_curved_elements():
    s = make_state(half_shell(0.02, 0.03, 2, 6))
    rng = np.random.default_rng(1)
    from glass_fem.energies.quadrature import p2
    l = rng.dirichlet(np.ones(3), len(s.tri))
    q = np.einsum("na,nai->ni", p2(l)[0], s.x[s.tri])
    e, b = locate(s.x, s.tri, q)
    np.testing.assert_allclose(np.einsum("na,nai->ni", p2(b)[0], s.x[s.tri[e]]), q, atol=1e-12)


def test_reference_map_transfer_is_fourth_order():
    f = lambda x: np.sin(150 * x[:, 0]) * np.cos(120 * x[:, 1] + 1)
    err = []
    for n in (8, 16):
        a, b = half_drop(0.01, 0.0, n)[0], half_drop(0.01, 0.0, 2 * n + 3)[0]
        err.append(np.abs(smooth_transfer(a, f(a)[:, None], b)[:, 0] - f(b)).max())
    assert err[1] < err[0] / 2**3.5


def test_temperature_transfer_does_not_overshoot():
    s = make_state(cylinder(0.01, 0.03, 4, 12))
    s = replace(s, T=np.where(s.x[:, 1] > 0.015, 500.0, 900.0))
    o = remesh(s, RemeshOptions(h_max=0.002))
    assert o.T.min() >= 500 and o.T.max() <= 900


def _blow(h):
    Ri, Ro, patm, t_end = 0.02, 0.03, 101325.0, 10.0
    s = make_state(half_shell(Ri, Ro, 3, 14))
    n0 = patm * 2 / 3 * np.pi * Ri**3 / (R_GAS * 293.15)
    s = replace(s, gas_n=np.array([n0, 0, 0, 0]))
    c = Controls(dt=np.array(0.01), bcs=SYM[None], gauge=np.array([np.nan, 0, 0, 0]),
                 breath=np.array([26 * n0 / t_end, 0, 0, 0]))
    sizes = [len(s.x)]
    changes = lambda q: sizes.append(len(q.x)) if len(q.x) != sizes[-1] else None
    return s, advance(s, c, HOT, t_end, callback=changes, remesh=RemeshOptions(h_max=h)), len(sizes) - 1


def test_full_blow_with_remeshing():
    """The task 3 gate: under 0.1% volume drift over a full blow."""
    s, o, count = _blow(0.006)
    rho = np.hypot(*o.x.T)
    inner = rho[np.unique(o.edges[o.edge_tag == CAVITY])]
    assert count >= 2
    assert abs(volume(o) / volume(s) - 1) < 1e-7
    assert inner.mean() / 0.02 == pytest.approx(3.0, rel=0.01)
    assert np.ptp(inner) / inner.mean() < 0.01
    # Reference map: material shells of the incompressible radial flow.
    born = np.cbrt(np.maximum(rho**3 - inner.mean() ** 3 + 0.02**3, 0))
    assert np.abs(np.hypot(o.refX[:, 0], o.refX[:, 2]) - born).max() < 0.02 * 0.02


def test_sharp_corner_survives_with_remeshing():
    s = make_state(free_cylinder(0.012, 0.03, 4))
    o = advance(s, Controls(dt=np.array(0.02), **HANG), HOT, 3.0, dt_min=1e-5,
                remesh=RemeshOptions(h_max=0.003))
    assert abs(volume(o) / volume(s) - 1) < 1e-7
    assert quality(o) > 0.2


def test_drop_off_is_a_rupture_event():
    s = make_state(hanging_gob(0.006, 0.05, 3))
    with pytest.raises(Rupture) as info:
        advance(s, Controls(dt=np.array(0.02), **HANG), HOT, 60.0, dt_min=1e-6,
                remesh=RemeshOptions(h_max=0.003, min_thickness=1e-3))
    last = info.value.state
    assert info.value.thickness < 1e-3
    assert abs(volume(last) / volume(s) - 1) < 1e-6
    assert last.x[:, 1].min() < info.value.where[1] < 0.05


def test_a_good_mesh_survives_a_failed_rebuild(monkeypatch):
    """A rebuild that cannot succeed must not end a run whose present mesh still serves."""
    from glass_fem import step as stepper
    from glass_fem.mesh.remesh import RemeshError

    def fail(*a):
        raise RemeshError("no")
    monkeypatch.setattr(stepper, "rebuild", fail)
    monkeypatch.setattr(stepper, "needs_remesh", lambda *a: True)
    s, o = make_state(cylinder(0.01, 0.02, 4, 8)), RemeshOptions(h_max=0.003)
    c = Controls(dt=np.array(0.1), bcs=np.zeros((0, 4)))
    kept, fresh = stepper._maintain(s, o, False, c)
    assert kept is s and not fresh
    with pytest.raises(stepper.StepFailure, match="remeshing failed"):
        stepper._maintain(s, o, True, c)


def test_a_surface_that_crosses_itself_or_the_pipe_is_a_named_failure():
    from glass_fem import step as stepper
    from glass_fem.control.shape import gather
    from glass_fem.mesh.remesh import crossing
    from glass_fem.state import PIPE
    s = gather(0.030, 0.046, 0.010, 980.0, 0.003)
    assert crossing(s) is None
    outer = s.edges[s.edge_tag == FREE]
    side = outer[np.isclose(s.x[outer[:, 2], 0], 0.015)]            # the straight side of the gather
    hold = Controls(dt=np.array(0.01), bcs=boundary_condition(PIPE, vr=0, vz=0)[None])
    options = RemeshOptions(h_max=0.003)

    def moved(node, to):
        x = s.x.copy()
        x[node] = to
        return replace(s, x=x)
    # Pushed through the wall into the bubble: the glass has folded onto itself.
    mid = side[np.abs(s.x[side[:, 2], 1] - 0.030).argmin(), 2]
    folded = moved(mid, [0.002, s.x[mid, 1]])
    where, tags = crossing(folded)
    assert sorted(tags) == [FREE, CAVITY] and 0.004 < where[0] < 0.006
    with pytest.raises(stepper.SelfContact, match="folded onto itself") as info:
        stepper._maintain(folded, options, False, hold)
    assert info.value.state is folded and np.allclose(info.value.where, where)
    # Pushed over the end of the pipe: the surface crosses the pipe's face.
    top = side[s.x[side[:, 2], 1].argmax(), 2]
    over = moved(top, [0.010, 0.048])
    assert BONDED in crossing(over)[1]
    with pytest.raises(stepper.SelfContact, match="over the end of the pipe"):
        stepper._maintain(over, options, False, hold)
