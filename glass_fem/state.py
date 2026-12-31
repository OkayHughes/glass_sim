"""State pytree, controls, parameters, padding buckets and snapshots."""
import dataclasses
from dataclasses import dataclass, field

import jax
import numpy as np

from . import materials
from .tools import FAR, MAX_TOOLS, toolset

MAX_CAVITIES = 4
R_GAS = 8.314462618

# Node tags form a bitmask. Boundary conditions select nodes by tag.
AXIS, PIPE, SYMMETRY, GRIP_A, GRIP_B, WALL = (1 << k for k in range(6))
STRESS_MODES = 6       # relaxation modes that stress is followed in (failure/tier_b.py)
# Edge tags. Cavity k is CAVITY + k.
BONDED, FREE, CAVITY = 0, 1, 10


def _pytree(cls):
    cls = dataclass(frozen=True)(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    if hasattr(jax.tree_util, "register_dataclass"):
        return jax.tree_util.register_dataclass(cls, data_fields=names, meta_fields=[])
    # JAX before 0.4.26, which is the newest that can be built for CUDA 11.
    jax.tree_util.register_pytree_node(cls, lambda o: ([getattr(o, n) for n in names], None),
                                       lambda _, fields: cls(*fields))
    return cls


@_pytree
class Diagnostics:
    converged: np.ndarray
    newton_iters: np.ndarray
    max_strain: np.ndarray       # largest strain increment of the step
    max_dT: np.ndarray           # largest temperature change of the step
    volume: np.ndarray           # glass volume
    cavity_volume: np.ndarray    # (MAX_CAVITIES,), including the reservoir
    cavity_gauge: np.ndarray     # (MAX_CAVITIES,), pressure above ambient
    reaction: np.ndarray         # (n, 2) nodal force applied to the glass by the constraints
    torque: np.ndarray           # (n,) nodal torque applied to the glass by the constraints
    tool_gap: np.ndarray         # (MAX_TOOLS,) smallest distance from the glass
    tool_load: np.ndarray        # (MAX_TOOLS,) integral of contact pressure over the ring, N


@_pytree
class State:
    t: np.ndarray
    x: np.ndarray          # (n, 2) node positions (r, z)
    tri: np.ndarray        # (m, 6) corners 0 1 2, then midsides 01 12 20
    edges: np.ndarray      # (k, 3) boundary edges (start, end, mid), glass on the left
    edge_tag: np.ndarray   # (k,)
    node_tag: np.ndarray   # (n,) bitmask
    glass: np.ndarray      # (m,) glass ID per element
    T: np.ndarray          # (n,) temperature, deg C
    p: np.ndarray          # (n,) pressure at corner nodes, zero at midsides
    twist: np.ndarray      # (n,) accumulated rotation angle
    chart: np.ndarray      # (n,) reference chart ID
    refX: np.ndarray       # (n, 3) reference coordinates (r, angle, z) in the chart
    T_freeze: np.ndarray   # (n,) freeze-in temperature record, NaN where not frozen
    stress: np.ndarray     # (m, 7, 4) Pa: rr, zz, theta-theta, rz at quadrature points
    stress_fast: np.ndarray  # (m, 7, 4, STRESS_MODES - 1) Pa: the parts of it in the faster relaxation modes
    gas_n: np.ndarray      # (MAX_CAVITIES,) mol
    gas_T: np.ndarray      # (MAX_CAVITIES,) K
    reservoir: np.ndarray  # (MAX_CAVITIES,) m^3 of gas outside the mesh (pipe bore)
    diag: Diagnostics


def boundary_condition(tag, vr=None, vz=None, spin=None):
    """A row of Controls.bcs. None leaves that component free."""
    comps = (vr, vz, spin)
    return np.array([float(tag)] + [float(c is not None) for c in comps]
                    + [0.0 if c is None else float(c) for c in comps])


@_pytree
class Controls:
    dt: np.ndarray
    bcs: np.ndarray             # (k, 7): tag, fixed flags (r, z, twist), velocities (r, z, spin)
    g_axial: np.ndarray = field(default_factory=lambda: np.array(0.0))     # signed, along +z
    omega: np.ndarray = field(default_factory=lambda: np.array(0.0))       # centrifugal rate
    # Gauge pressure of each open cavity. NaN means sealed: ideal gas with gas_n moles.
    gauge: np.ndarray = field(default_factory=lambda: np.zeros(MAX_CAVITIES))
    breath: np.ndarray = field(default_factory=lambda: np.zeros(MAX_CAVITIES))  # mol/s
    tools: np.ndarray = field(default_factory=toolset)          # (MAX_TOOLS, parameters)
    env: object = None          # thermal Environment; None keeps every temperature fixed


@_pytree
class Params:
    glasses: materials.Glasses
    p_atm: np.ndarray = field(default_factory=lambda: np.array(101325.0))


def make_state(mesh, T=960.0, glass=0, gas_T=293.15, reservoir=0.0):
    x, tri, edges, edge_tag, node_tag = mesh
    n, m = len(x), len(tri)
    zeros = np.zeros(MAX_CAVITIES)
    diag = Diagnostics(np.array(True), np.array(0), np.array(0.0), np.array(0.0), np.array(0.0), zeros, zeros,
                       np.zeros((n, 2)), np.zeros(n), np.full(MAX_TOOLS, FAR), np.zeros(MAX_TOOLS))
    return State(
        t=np.array(0.0), x=x, tri=tri, edges=edges, edge_tag=edge_tag, node_tag=node_tag,
        glass=np.broadcast_to(np.asarray(glass, dtype=np.int64), (m,)).copy(),
        T=np.broadcast_to(np.asarray(T, dtype=float), (n,)).copy(),
        p=np.zeros(n), twist=np.zeros(n), chart=np.zeros(n, dtype=np.int64),
        refX=np.column_stack([x[:, 0], np.zeros(n), x[:, 1]]), T_freeze=np.full(n, np.nan),
        stress=np.zeros((m, 7, 4)), stress_fast=np.zeros((m, 7, 4, STRESS_MODES - 1)), gas_n=zeros.copy(), gas_T=np.full(MAX_CAVITIES, float(gas_T)),
        reservoir=np.broadcast_to(np.asarray(reservoir, dtype=float), (MAX_CAVITIES,)).copy(),
        diag=diag)


def replace(obj, **changes):
    return dataclasses.replace(obj, **changes)


def bucket(n, smallest=64):
    """Padded length for n items. Buckets grow by about sqrt(2), so few shapes get compiled."""
    size = smallest
    while size < n:
        size = size * 3 // 2 if size & (size - 1) == 0 else size // 3 * 4
    return size


def pad(a, size):
    """Pad along axis 0 by repeating the first row; callers discard the padded results."""
    a = np.asarray(a)
    return np.concatenate([a, np.broadcast_to(a[:1], (size - len(a),) + a.shape[1:])])


def save_snapshot(path, state):
    flat = {f.name: getattr(state, f.name) for f in dataclasses.fields(State) if f.name != "diag"}
    flat |= {"diag." + f.name: getattr(state.diag, f.name) for f in dataclasses.fields(Diagnostics)}
    np.savez_compressed(path, **flat)


def load_snapshot(path):
    with np.load(path) as f:
        data = dict(f)
    data.setdefault("stress", np.zeros((len(data["tri"]), 7, 4)))   # files from before Tier B
    # Files from before several relaxation modes: all of the stress is in the slowest.
    data.setdefault("stress_fast", np.zeros((len(data["tri"]), 7, 4, STRESS_MODES - 1)))
    diag = {k[5:]: data.pop(k) for k in list(data) if k.startswith("diag.")}
    return State(diag=Diagnostics(**diag), **data)
