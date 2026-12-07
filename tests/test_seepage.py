"""Steady seepage (rift.seepage): exact solutions and conservation checks."""
import numpy as np
import pytest

from rift.seepage import Conductivity, SeepageMesh, solve_steady, _assemble, _flux_vector


def rect_mesh(L=4.0, H=2.0, nx=8, ny=4, etype="quad4"):
    """Structured rectangle [0, L] x [0, H]."""
    if etype in ("quad4", "tri3"):
        xs = np.linspace(0, L, nx + 1)
        ys = np.linspace(0, H, ny + 1)
        X, Y = np.meshgrid(xs, ys)
        nodes = np.column_stack([X.ravel(), Y.ravel()])
        idx = lambda i, j: j * (nx + 1) + i
        conn, et = [], []
        for j in range(ny):
            for i in range(nx):
                a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
                if etype == "quad4":
                    conn.append([a, b, c, d]); et.append("quad4")
                else:
                    conn += [[a, b, c], [a, c, d]]; et += ["tri3", "tri3"]
        return SeepageMesh(nodes, conn, et, [0] * len(conn))
    # quadratic: build on a grid of double density
    xs = np.linspace(0, L, 2 * nx + 1)
    ys = np.linspace(0, H, 2 * ny + 1)
    X, Y = np.meshgrid(xs, ys)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = lambda i, j: j * (2 * nx + 1) + i
    conn, et = [], []
    for j in range(0, 2 * ny, 2):
        for i in range(0, 2 * nx, 2):
            a, b, c, d = idx(i, j), idx(i + 2, j), idx(i + 2, j + 2), idx(i, j + 2)
            if etype == "quad8":
                conn.append([a, b, c, d, idx(i + 1, j), idx(i + 2, j + 1), idx(i + 1, j + 2),
                             idx(i, j + 1)])
                et.append("quad8")
            else:
                conn.append([a, b, c, idx(i + 1, j), idx(i + 2, j + 1), idx(i + 1, j + 1)])
                conn.append([a, c, d, idx(i + 1, j + 1), idx(i + 1, j + 2), idx(i, j + 1)])
                et += ["tri6", "tri6"]
    used = sorted({n for c in conn for n in c})
    remap = {n: k for k, n in enumerate(used)}
    return SeepageMesh(nodes[used], [[remap[n] for n in c] for c in conn], et, [0] * len(conn))


@pytest.mark.parametrize("etype", ["tri3", "quad4", "tri6", "quad8"])
def test_linear_head_field_is_exact(etype):
    m = rect_mesh(etype=etype)
    x = m.nodes[:, 0]
    bc = {i: (10.0 if x[i] == 0 else 6.0) for i in range(len(x)) if x[i] in (0.0, 4.0)}
    r = solve_steady(m, [Conductivity(ks=1e-5)], bc)
    assert r.converged
    assert np.allclose(r.head, 10.0 - x, atol=1e-10)


@pytest.mark.parametrize("etype", ["tri3", "quad4", "tri6", "quad8"])
def test_inflow_boundary_gives_darcy_gradient(etype):
    # inflow q per unit length on the left edge, fixed head on the right:
    # h = h_R + q / k (L - x)
    L, H, k, q = 4.0, 2.0, 2e-5, 3e-6
    m = rect_mesh(L, H, etype=etype)
    x = m.nodes[:, 0]
    bc = {i: 5.0 for i in range(len(x)) if x[i] == L}
    fl = []
    for e, (c, t) in enumerate(zip(m.connect, m.etype)):
        nc = 3 if t.startswith("tri") else 4
        for s in range(nc):
            a, b = c[s], c[(s + 1) % nc]
            if m.nodes[a, 0] == 0 and m.nodes[b, 0] == 0:
                fl.append((e, s, q, q))
    r = solve_steady(m, [Conductivity(ks=k)], bc, fl)
    assert np.allclose(r.head, 5.0 + q / k * (L - x), rtol=1e-9)
    # total nodal inflow equals q H
    assert _flux_vector(m, fl).sum() == pytest.approx(q * H, rel=1e-12)


@pytest.mark.parametrize("etype", ["tri3", "quad4", "tri6", "quad8"])
def test_vectorised_assembly_matches_the_element_loop(etype):
    from rift.seepage import _assemble_loop
    m = rect_mesh(etype=etype)
    rng = np.random.default_rng(0)
    h = m.nodes[:, 1] + rng.uniform(-1.0, 0.5, m.nodes.shape[0])
    mats = [Conductivity(ks=1e-5, kratio=0.3, angle=20.0, model="van_genuchten",
                         a=1.5, n=2.2)]
    A = _assemble(m, mats, h).toarray()
    B = _assemble_loop(m, mats, h).toarray()
    assert np.allclose(A, B, rtol=1e-12, atol=1e-20)


def test_anisotropy_rotates_the_conductivity():
    c = Conductivity(ks=2.0, kratio=0.5, angle=90.0)
    T = c.tensor_factor() * 2.0
    assert np.allclose(T, [[1.0, 0.0], [0.0, 2.0]], atol=1e-12)


def test_unsaturated_column_conserves_mass_and_converges():
    # vertical column, water table at the base (h = 0 at y = 0), infiltration
    # on the top: steady flow downwards with the Gardner function
    m = rect_mesh(L=0.5, H=5.0, nx=1, ny=40, etype="quad4")
    y = m.nodes[:, 1]
    q = 1e-7
    bc = {i: 0.0 for i in range(len(y)) if y[i] == 0.0}
    fl = []
    for e, c in enumerate(m.connect):
        for s in range(4):
            a, b = c[s], c[(s + 1) % 4]
            if y[a] == 5.0 and y[b] == 5.0:
                fl.append((e, s, q, q))
    mat = Conductivity(ks=1e-6, model="gardner", a=1.0, n=2.0)
    r = solve_steady(m, [mat], bc, fl, tol=1e-10)
    assert r.converged
    K = _assemble(m, [mat], r.head)
    R = K @ r.head - _flux_vector(m, fl)
    fixed = list(bc)
    # the outflow at the water table balances the infiltration
    assert -R[fixed].sum() == pytest.approx(q * 0.5, rel=1e-6)
    # suction above the table: psi < 0 and decreasing upwards
    psi_top = r.pressure_head[y == 5.0]
    assert np.all(psi_top < 0)


def test_seepage_face_conditions():
    # rectangle, high head on the left, the right face is a seepage face
    # above a low tail water: active nodes have psi = 0 and outflow, the
    # others no positive pressure
    m = rect_mesh(L=6.0, H=4.0, nx=12, ny=8, etype="tri3")
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    bc = {i: 4.0 for i in range(len(x)) if x[i] == 0.0}
    bc.update({i: 0.5 for i in range(len(x)) if x[i] == 6.0 and y[i] <= 0.5})
    seep = [i for i in range(len(x)) if x[i] == 6.0 and y[i] > 0.5]
    mat = Conductivity(ks=1e-5, model="gardner", a=5.0, n=3.0)
    r = solve_steady(m, [mat], bc, seepage_nodes=seep, tol=1e-9)
    assert r.converged
    K = _assemble(m, [mat], r.head)
    R = K @ r.head
    psi = r.pressure_head
    active = [i for i in seep if abs(psi[i]) < 1e-12]
    assert active, "a seepage face is expected above the tail water"
    assert all(R[i] <= 1e-15 for i in active)              # outflow
    assert all(psi[i] <= 1e-9 for i in seep if i not in active)


def test_non_converged_is_reported():
    m = rect_mesh(L=0.5, H=5.0, nx=1, ny=10, etype="quad4")
    y = m.nodes[:, 1]
    bc = {i: 0.0 for i in range(len(y)) if y[i] == 0.0}
    mat = Conductivity(ks=1e-6, model="gardner", a=1.0, n=2.0)
    fl = [(len(m.connect) - 1, 2, 1e-7, 1e-7)]
    r = solve_steady(m, [mat], bc, fl, tol=1e-30, max_iter=3)
    assert not r.converged and "did not converge" in r.message
