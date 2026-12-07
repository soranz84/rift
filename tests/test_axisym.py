"""Tests for the axisymmetric Q4 triaxial element."""
import numpy as np

from rift.axisym import AxisymField, AxisymMesh, AxisymTriax, axisym_D


def test_axisym_D_symmetric_positive():
    D = axisym_D(30e3, 0.3)
    assert np.allclose(D, D.T)
    assert np.all(np.linalg.eigvalsh(D) > 0)


def test_uniform_strain_reconstruction():
    mesh = AxisymMesh(0.01, 0.02, 0.0, 0.1, 1, 1)
    field = AxisymField(mesh)
    a, b = 0.004, -0.010
    u = np.zeros(mesh.n_dof)
    for n, (r, z) in enumerate(mesh.nodes):
        u[2 * n] = a * r
        u[2 * n + 1] = b * z
    eps = np.einsum("e g i j,e j -> e g i", field.B, u[mesh.dofs()])
    assert np.allclose(eps[:, :, 0], a)
    assert np.allclose(eps[:, :, 1], b)
    assert np.allclose(eps[:, :, 2], a)   # eps_theta = u_r / r
    assert np.allclose(eps[:, :, 3], 0.0)


def test_drained_triax_keeps_radial_and_hoop_equal():
    mesh = AxisymMesh(0.0, 0.025, 0.0, 0.05, 3, 8)
    field = AxisymField(mesh)
    sand = {"Mc": 1.367, "k": 0.273, "Dr_c_100": 0.352, "beta": 0.064,
            "e_max": 0.90, "e_min": 0.50,
            "flow_coef": [0.5, -0.5, 0.0, 0.0, 0.0]}
    ana = AxisymTriax(mesh, field, sand, E=30e3, nu=0.3, Dr0=0.5,
                      sigma3=100.0, vp_mu=2e-5, vp_max_iter=500, vp_tol=0.1)
    ok, _ = ana.solve(0.01)
    assert ok
    sig = ana.sigma.reshape(-1, 4)
    # The constitutive update keeps the radial and hoop plastic strains equal;
    # the finite-element column still has boundary-induced elastic differences.
    assert abs(np.mean(sig[:, 0] - sig[:, 2])) / 100.0 < 0.02
    q, ev = ana.measures()
    assert q > 0.0


def test_per_element_density():
    """Per-element initial density is accepted and expanded to Gauss points."""
    mesh = AxisymMesh(0.0, 0.025, 0.0, 0.100, 2, 4)
    field = AxisymField(mesh)
    sand = dict(Mc=1.38, k=0.26, Dr_c_100=0.35, beta=0.064,
                e_max=0.90, e_min=0.50,
                flow_coef=[0.2, -0.1, 0.1, 0.0, 0.0])
    dr = np.array([0.30, 0.70] * (mesh.n_elements // 2))
    ana = AxisymTriax(mesh, field, sand, E=30e3, nu=0.3, Dr0=dr,
                      sigma3=100.0, vp_mu=2e-5, vp_max_iter=50, vp_tol=0.1)
    assert ana.e0.size == mesh.n_elements * 4
    assert abs(ana.e0[0] - (sand["e_max"] - 0.30 * (sand["e_max"] - sand["e_min"]))) < 1e-12


def test_flow_is_dissipative():
    """The projected transient flow satisfies eta + D >= 0."""
    mesh = AxisymMesh(0.0, 0.025, 0.0, 0.05, 2, 4)
    field = AxisymField(mesh)
    sand = dict(Mc=1.38, k=0.26, Dr_c_100=0.35, beta=0.064,
                e_max=0.90, e_min=0.50,
                flow_coef=[3.0, -2.0, -2.0, 1.0, -1.0])
    ana = AxisymTriax(mesh, field, sand, E=30e3, nu=0.3, Dr0=0.5,
                      sigma3=100.0, vp_mu=2e-5, vp_max_iter=50, vp_tol=0.1)
    sigma = np.tile([-100.0, -400.0, -100.0, 0.0], (ana.n_gp, 1))
    F, flow = ana._point(sigma)
    D = 1.0 - 2.0 * flow[:, 0]
    eta = 150.0 / 150.0
    assert np.all(eta + D >= -1e-9)


def test_perfect_plastic_tangent():
    """The perfect-plastic tangent is finite and has the right shape."""
    mesh = AxisymMesh(0.0, 0.025, 0.0, 0.05, 2, 4)
    field = AxisymField(mesh)
    sand = dict(Mc=1.38, k=0.26, Dr_c_100=0.35, beta=0.064,
                e_max=0.90, e_min=0.50,
                flow_coef=[3.0, -2.0, -2.0, 1.0, -1.0])
    ana = AxisymTriax(mesh, field, sand, E=30e3, nu=0.3, Dr0=0.5,
                      sigma3=100.0, vp_mu=2e-5, vp_max_iter=50, vp_tol=0.1)
    ana.solve(0.01)
    Dep = ana.tangent()
    assert Dep.shape == (ana.n_gp, 4, 4)
    assert np.all(np.isfinite(Dep))


def test_tangent_is_consistent():
    """D_vp solves the linearised Perzyna stress-rate equation."""
    mesh = AxisymMesh(0.0, 0.025, 0.0, 0.05, 2, 4)
    field = AxisymField(mesh)
    sand = dict(Mc=1.38, k=0.26, Dr_c_100=0.35, beta=0.064,
                e_max=0.90, e_min=0.50,
                flow_coef=[3.0, -2.0, -2.0, 1.0, -1.0])
    ana = AxisymTriax(mesh, field, sand, E=30e3, nu=0.3, Dr0=0.5,
                      sigma3=100.0, vp_mu=2e-5, vp_max_iter=50, vp_tol=0.1)
    sigma = np.tile([-100.0, -400.0, -100.0, 0.0], (ana.n_gp, 1))
    Dvp = ana.tangent(sigma)
    de = np.array([1e-6, 0.0, 0.0, 0.0])
    F, n = ana._point(sigma)
    base = de - ana.vp_mu * F[:, None] * n
    ds = np.einsum("gij,gj->gi", Dvp, base)
    h = 1e-4
    dF = np.empty((ana.n_gp, 4)); dn = np.empty((ana.n_gp, 4, 4))
    for j in range(4):
        sp = sigma.copy(); sm = sigma.copy()
        sp[:, j] += h; sm[:, j] -= h
        Fp, np_ = ana._point(sp); Fm, nm = ana._point(sm)
        dF[:, j] = (Fp - Fm) / (2 * h)
        dn[:, :, j] = (np_ - nm) / (2 * h)
    A = np.einsum("gi,gj->gij", n, dF) + F[:, None, None] * dn
    lhs = np.einsum("ij,gj->gi", ana.D,
                    base - ana.vp_mu * np.einsum("gij,gj->gi", A, ds))
    assert np.allclose(lhs, ds, atol=1e-10)


def test_global_algorithmic_tangent():
    """The global tangent is finite and has the right shape."""
    mesh = AxisymMesh(0.0, 0.025, 0.0, 0.05, 2, 4)
    field = AxisymField(mesh)
    sand = dict(Mc=1.38, k=0.26, Dr_c_100=0.35, beta=0.064,
                e_max=0.90, e_min=0.50,
                flow_coef=[0.5, -0.5, 0.0, 0.0, 0.0])
    ana = AxisymTriax(mesh, field, sand, E=30e3, nu=0.3, Dr0=0.5,
                      sigma3=100.0, vp_mu=2e-5, vp_max_iter=200, vp_tol=0.1)
    ok, _ = ana.solve(0.005)
    assert ok
    K = ana.tangent_global(h=1e-6)
    assert K.shape == (mesh.n_dof, mesh.n_dof)
    assert np.all(np.isfinite(K))
    assert np.max(np.abs(K)) > 0.0
