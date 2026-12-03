"""B-bar patch test, effective-stress column with ru, tension cutoff at the apex."""
from __future__ import annotations

import numpy as np
import pytest

from rift.fem import QuadField, SoilModel, SSRAnalysis, TerrainMesh


def _mesh():
    # distorted terrain mesh: the surface is not flat, so the elements are not rectangles
    return TerrainMesh(0.0, 10.0, 0.0, 6, 4, lambda x: 5.0 + 0.3 * np.asarray(x, float))


@pytest.mark.parametrize("bbar", [False, True])
def test_patch_linear_field_gives_exact_uniform_strain(bbar):
    mesh = _mesh()
    fld = QuadField(mesh, bbar=bbar)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    a, b, c, d = 1e-3, -2e-3, 0.5e-3, 1.5e-3       # ux = a x + b y, uy = c x + d y
    u = np.empty(mesh.n_dof)
    u[0::2] = a * x + b * y
    u[1::2] = c * x + d * y
    eps = np.einsum("e g i j,e j -> e g i", fld.B, u[mesh.dofs()])
    assert np.allclose(eps[..., 0], a) and np.allclose(eps[..., 1], d) and np.allclose(eps[..., 2], b + c)


def test_bbar_volumetric_strain_is_constant_per_element():
    mesh = _mesh()
    fld = QuadField(mesh, bbar=True)
    u = np.random.default_rng(1).normal(size=mesh.n_dof)
    eps = np.einsum("e g i j,e j -> e g i", fld.B, u[mesh.dofs()])
    vol = eps[..., 0] + eps[..., 1]
    assert np.allclose(vol, vol[:, :1])


@pytest.mark.parametrize("ru", [0.0, 0.5])
def test_level_column_effective_vertical_stress(ru):
    mesh = TerrainMesh(0.0, 4.0, 0.0, 2, 20, lambda x: np.full_like(np.asarray(x, float), 10.0))
    soil = SoilModel(E=1e5, nu=0.3, c=1e4, phi=30.0, gamma=18.0, ru=ru)
    ana = SSRAnalysis(mesh, QuadField(mesh, bbar=True), soil, np.ones(mesh.n_elements, bool),
                      vp_max_iter=3)
    assert ana.solve(1.0).converged
    # element-mean stress against the depth of the element centroid
    sy = ana.sigma_last[..., 1].mean(axis=1)
    depth = 10.0 - mesh.centroids[:, 1]
    expected = -(1.0 - ru) * 18.0 * depth
    assert np.allclose(sy, expected, rtol=0.02, atol=0.5)


def test_tension_cutoff_is_inactive_inside_mohr_coulomb():
    mesh = _mesh()
    ana = SSRAnalysis(mesh, QuadField(mesh), SoilModel(c=10, phi=30), np.ones(mesh.n_elements, bool))
    # states inside the Mohr-Coulomb surface (compression, small shear)
    sig = np.array([[-50.0, -80.0, 5.0], [-5.0, -5.0, 0.0], [0.0, -20.0, 3.0]])
    Ft, _ = ana._tension(sig, np.full(3, 10.0), np.tan(np.radians(30)))
    assert np.all(Ft < 0)
    # beyond the apex (c / tan phi = 17.3 kPa mean tension) the cutoff is active
    Ft, _ = ana._tension(np.array([[30.0, 30.0, 0.0]]), np.full(1, 10.0), np.tan(np.radians(30)))
    assert Ft[0] > 0
