"""Stage-1 checks for the embedded nail geometry (rift/interface.py)."""

from __future__ import annotations

import numpy as np
import pytest

from rift.fem import TerrainMesh
from rift.interface import assign_dofs, build_bar, locate


def _surface(x):
    x = np.asarray(x, float)
    return np.where(x <= 0.0, 10.0, np.where(x >= 20.0, 0.0, 10.0 - 0.5 * x))


@pytest.fixture(scope="module")
def mesh() -> TerrainMesh:
    return TerrainMesh(-30.0, 45.0, -5.0, nx=40, ny=14, surface=_surface)


def test_locator_recovers_coordinates(mesh: TerrainMesh) -> None:
    bar = build_bar(mesh, "row", np.array([3.0, 8.5]), np.array([-0.966, -0.259]), 18.0,
                    EA=1.0e5, q_max=30.0)
    coords = mesh.nodes[mesh.elements[bar.host]]
    recovered = np.einsum("mn,mni->mi", bar.N, coords)
    assert np.max(np.abs(recovered - bar.nodes)) < 1e-9


def test_shape_functions_partition_unity(mesh: TerrainMesh) -> None:
    bar = build_bar(mesh, "row", np.array([3.0, 8.5]), np.array([-1.0, -0.1]), 12.0,
                    EA=1.0e5, q_max=30.0)
    assert np.allclose(bar.N.sum(axis=1), 1.0)


def test_tributary_lengths_sum_to_the_bar_length(mesh: TerrainMesh) -> None:
    length = 16.0
    bar = build_bar(mesh, "row", np.array([3.0, 8.5]), np.array([-0.966, -0.259]), length,
                    EA=1.0e5, q_max=30.0)
    assert bar.trib.sum() == pytest.approx(length, rel=1e-12)
    assert bar.seg_len.sum() == pytest.approx(length, rel=1e-12)


def test_dofs_are_numbered_after_the_soil(mesh: TerrainMesh) -> None:
    a = build_bar(mesh, "a", np.array([3.0, 8.5]), np.array([-0.966, -0.259]), 10.0,
                  EA=1.0e5, q_max=30.0)
    b = build_bar(mesh, "b", np.array([8.0, 6.0]), np.array([-0.966, -0.259]), 10.0,
                  EA=1.0e5, q_max=30.0)
    total = assign_dofs([a, b], mesh.n_dof)
    assert a.dof[0] == mesh.n_dof
    assert b.dof[0] == mesh.n_dof + a.n_nodes
    assert total == mesh.n_dof + a.n_nodes + b.n_nodes


@pytest.mark.parametrize(
    "point",
    [np.array([[0.0, 20.0]]), np.array([[0.0, -6.0]]), np.array([[60.0, 0.0]])],
)
def test_points_outside_the_mesh_are_rejected(mesh: TerrainMesh, point: np.ndarray) -> None:
    with pytest.raises(ValueError):
        locate(mesh, point)


# --------------------------------------------------------------------------
# stage 2: assembly
# --------------------------------------------------------------------------
def test_bar_carries_the_elastic_axial_force(mesh: TerrainMesh) -> None:
    from rift.interface import NailSystem

    bar = build_bar(mesh, "row", np.array([3.0, 8.5]), np.array([-1.0, 0.0]), 20.0,
                    EA=1.689e5, q_max=31.4, max_spacing=1.0)
    system = NailSystem([bar], mesh.n_dof, k_s=1.0e5)
    eps = 1e-4
    u = np.zeros(system.n_dof)
    u[bar.dof] = eps * np.arange(bar.n_nodes) * bar.seg_len[0]
    force = system.nail_axial_force(u)[0]
    assert force.mean() == pytest.approx(bar.EA * eps, rel=1e-9)
    assert force.max() - force.min() < 1e-10


def test_stiffness_is_symmetric(mesh: TerrainMesh) -> None:
    from rift.interface import NailSystem

    bar = build_bar(mesh, "row", np.array([3.0, 8.5]), np.array([-0.966, -0.259]), 20.0,
                    EA=1.689e5, q_max=31.4, max_spacing=1.0)
    K = NailSystem([bar], mesh.n_dof, k_s=1.0e5).K.toarray()
    assert np.max(np.abs(K - K.T)) < 1e-8


def test_no_slip_when_the_nail_follows_the_soil(mesh: TerrainMesh) -> None:
    from rift.interface import NailSystem

    bar = build_bar(mesh, "row", np.array([3.0, 8.5]), np.array([-0.966, -0.259]), 20.0,
                    EA=1.689e5, q_max=31.4, max_spacing=1.0)
    system = NailSystem([bar], mesh.n_dof, k_s=1.0e5)
    eps = 1e-4
    tx, ty = bar.tangent[0]
    proj = mesh.nodes[:, 0] * tx + mesh.nodes[:, 1] * ty
    u = np.zeros(system.n_dof)
    u[0:mesh.n_dof][0::2] = eps * proj * tx
    u[0:mesh.n_dof][1::2] = eps * proj * ty
    s = np.concatenate([[0.0], np.cumsum(bar.seg_len)])
    u[bar.dof] = eps * (s + float(np.dot(bar.nodes[0], bar.tangent[0])))
    assert np.max(np.abs(system.slip(u)[0])) < 1e-12


def test_point_loaded_bar_on_a_shear_foundation(mesh: TerrainMesh) -> None:
    """A nail pulled at the head with the soil held fixed: u = P / sqrt(EA * k_s).

    This is the closed-form solution of a bar on a continuous shear foundation, and it is
    the check that catches an inverted spring or a wrong tributary length.
    """
    from scipy.sparse import bmat, csr_matrix
    from scipy.sparse.linalg import splu

    from rift.interface import NailSystem

    EA = 1.689e5
    k_s = 1.0e5
    bar = build_bar(mesh, "nail", np.array([3.0, 8.5]), np.array([-1.0, 0.0]), 8.0,
                    EA=EA, q_max=31.4, max_spacing=0.25)
    system = NailSystem([bar], mesh.n_dof, k_s=k_s)
    zero = csr_matrix((system.n_dof - mesh.n_dof,) * 2)
    K = bmat([[csr_matrix((mesh.n_dof, mesh.n_dof)), None], [None, zero]],
             format="csr") + system.K
    free = np.ones(system.n_dof, bool)
    free[: mesh.n_dof] = False          # soil held fixed
    idx = np.flatnonzero(free)
    lu = splu(K[idx][:, idx].tocsc())
    P = 100.0
    f = np.zeros(system.n_dof)
    f[bar.dof[0]] = P
    u = np.zeros(system.n_dof)
    u[idx] = lu.solve(f[idx])
    assert u[bar.dof[0]] == pytest.approx(P / np.sqrt(EA * k_s), rel=0.03)
    # the load must be transferred over the transfer length, not carried to the tip
    assert abs(system.nail_axial_force(u)[0][-1]) < 0.02 * P


# --------------------------------------------------------------------------
# stage 3: bond plasticity
# --------------------------------------------------------------------------
def test_bond_shear_is_capped_by_the_bond_capacity(mesh: TerrainMesh) -> None:
    from rift.interface import BondState, NailSystem, advance_bond, bond_shear

    q_max = 31.4
    bar = build_bar(mesh, "nail", np.array([3.0, 8.5]), np.array([-1.0, 0.0]), 8.0,
                    EA=1.689e5, q_max=q_max, max_spacing=0.25)
    system = NailSystem([bar], mesh.n_dof, k_s=1.0e5)
    state = BondState([bar])
    u = np.zeros(system.n_dof)
    u[bar.dof] = 5e-3 * (1.0 - np.arange(bar.n_nodes) / bar.n_nodes)  # 5 mm at the head
    for _ in range(4000):
        _, worst = advance_bond(system, u, state, mu=2e-5)
        if worst < 1e-3:
            break
    shear = np.abs(bond_shear(system, u, state)[0])
    assert shear.max() <= q_max * (1.0 + 1e-6)
    # the slip must be plastic at the loaded end and elastic at the free end
    assert abs(state.s_vp[0][0]) > 1e-3
    assert np.allclose(state.s_vp[0][-1], 0.0, atol=1e-6)


def test_bond_stays_elastic_below_capacity(mesh: TerrainMesh) -> None:
    from rift.interface import BondState, NailSystem, advance_bond

    bar = build_bar(mesh, "nail", np.array([3.0, 8.5]), np.array([-1.0, 0.0]), 8.0,
                    EA=1.689e5, q_max=31.4, max_spacing=0.25)
    system = NailSystem([bar], mesh.n_dof, k_s=1.0e5)
    state = BondState([bar])
    u = np.zeros(system.n_dof)
    u[bar.dof] = 1e-7 * (1.0 - np.arange(bar.n_nodes) / bar.n_nodes)  # 0.0001 mm
    for _ in range(50):
        _, worst = advance_bond(system, u, state, mu=2e-5)
    assert worst == 0.0
    assert np.allclose(state.s_vp[0], 0.0)
