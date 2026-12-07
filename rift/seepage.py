"""Finite-element groundwater seepage (steady state, saturated-unsaturated).

Purpose
-------
Pore pressures for limit-equilibrium (brink) and strength-reduction (rift)
analyses from a seepage calculation, verified against the Slide2 Groundwater
Verification Manual on the meshes of its model files.

Formulation
-----------
Unknown: total head h at the nodes; pressure head psi = h - y (y up).
Darcy flow v = -K(psi) grad h with the conductivity tensor
    K = k_r(psi) R(theta) diag(ks, kratio * ks) R(theta)^T,
theta the direction of the primary conductivity ks measured from +x and
k_r the relative conductivity of the unsaturated model (k_r = 1 for
psi >= 0).  Steady mass balance  div(K grad h) = 0  in weak form
    sum_e  int_e  grad(N)^T K grad(N) dA  h  =  int_Gamma N q_n ds,
q_n the inflow per unit boundary length.  Elements: 3- and 6-node
triangles, 4- and 8-node quadrilaterals, isoparametric, Gauss integration
with 1, 3, 4 and 9 points respectively; K is evaluated at every Gauss point
from the interpolated pressure head (``k_eval`` offers alternatives).

The non-linearity k_r(psi) is solved by Picard iteration (conductivities
from the previous iterate, adaptive under-relaxation) until the largest
change of total head, relative to the range of the heads, is below ``tol``.
A non-converged solution is returned with ``converged = False`` and must not
be used.

Boundary conditions: fixed total head at nodes; inflow on element edges
(positive into the domain, per unit length); seepage-face candidates
("unknown" nodes: no flow while psi < 0, psi = 0 where water would
otherwise build up pressure, released if the reaction is an inflow); all
other boundary nodes are no-flow.  Transient flow is not implemented.

Verification: ``verification/slide_groundwater`` compares rift node by node
with Slide2's solutions of the Groundwater Verification Manual models on
Slide's own meshes.

Units: lengths in m, conductivity in m/s (any consistent set); the
relative-conductivity functions take the pressure head in m.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


# --------------------------------------------------------------------------
# conductivity models
# --------------------------------------------------------------------------
@dataclass
class Conductivity:
    """Saturated conductivity ``ks`` (primary direction ``angle`` degrees
    from +x), anisotropy ``kratio`` = k2/k1, and the unsaturated model.

    ``model``:
      * "constant": k_r = 1 everywhere (saturated, no unsaturated reduction);
      * "table": k given at pressure heads ``table = [(psi, k), ...]``
        (psi <= 0, k > 0); log-linear interpolation in k, constant beyond the
        first and last points (``table_interp`` = "loglinear" or "linear");
      * "gardner": k = ks / (1 + a * s**n), s = max(0, -psi) the suction
        head (Gardner's function in the form of the Slide2 help, Define
        Hydraulic Properties, Eqn. 3);
      * "van_genuchten": Mualem-van Genuchten with alpha (1/m), n, m
        (default m = 1 - 1/n): k_r = (1 - (a s)^(n m) (1 + (a s)^n)^-m)^2
        / (1 + (a s)^n)^(m/2)  (van Genuchten 1980); algebraically the
        form K = Ks sqrt(Se) [1 - (1 - Se^(1/m))^m]^2, Se = [1 + (a s)^n]^-m
        of the Slide2 help (Eqns. 4a, 4b).
    """

    ks: float
    kratio: float = 1.0
    angle: float = 0.0
    model: str = "constant"
    table: list | None = None
    table_interp: str = "loglinear"
    a: float | None = None
    n: float | None = None
    m: float | None = None

    def __post_init__(self):
        if self.model == "table":
            t = np.asarray(self.table, dtype=float)
            if t.ndim != 2 or t.shape[1] != 2 or t.shape[0] < 1:
                raise ValueError("table must be [(psi, k), ...]")
            order = np.argsort(t[:, 0])
            self._tp = t[order, 0]
            self._tk = t[order, 1]
            if np.any(self._tk <= 0):
                raise ValueError("table conductivities must be positive")

    def k_scalar(self, psi: np.ndarray) -> np.ndarray:
        """Primary conductivity at pressure head psi (unsaturated model
        applied; equals ks where psi >= 0 for the parametric models)."""
        psi = np.asarray(psi, dtype=float)
        if self.model == "constant":
            return np.full(psi.shape, self.ks)
        if self.model == "table":
            x = np.clip(psi, self._tp[0], self._tp[-1])
            if self.table_interp == "linear":
                return np.interp(x, self._tp, self._tk)
            if self.table_interp == "loglog":
                # log k linear in log(suction); suction below the smallest
                # positive table suction keeps that point's k
                s_t = -self._tp[::-1]
                k_t = self._tk[::-1]
                pos = s_t > 0
                s_q = -x
                out = np.interp(s_q, s_t, k_t)          # covers s = 0 .. first point
                if np.count_nonzero(pos) >= 1:
                    sp, kp = s_t[pos], k_t[pos]
                    lo = s_q >= sp[0]
                    out = np.where(lo, np.exp(np.interp(np.log(np.maximum(s_q, sp[0])),
                                                        np.log(sp), np.log(kp))), out)
                return out
            return np.exp(np.interp(x, self._tp, np.log(self._tk)))
        s = np.maximum(0.0, -psi)
        if self.model == "gardner":
            return self.ks / (1.0 + self.a * s ** self.n)
        if self.model == "van_genuchten":
            n = self.n
            m = self.m if self.m is not None else 1.0 - 1.0 / n
            x = (self.a * s) ** n
            kr = (1.0 - (self.a * s) ** (n * m) * (1.0 + x) ** (-m)) ** 2 / (1.0 + x) ** (m / 2.0)
            return self.ks * kr
        raise ValueError(f"unknown conductivity model {self.model!r}")

    def tensor_factor(self) -> np.ndarray:
        """R diag(1, kratio) R^T (to be multiplied by k_scalar)."""
        t = np.radians(self.angle)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        return R @ np.diag([1.0, self.kratio]) @ R.T


# --------------------------------------------------------------------------
# elements
# --------------------------------------------------------------------------
def _rule(etype: str):
    """Gauss points (natural coordinates) and weights."""
    if etype == "tri3":
        return np.array([[1 / 3, 1 / 3]]), np.array([0.5])
    if etype == "tri6":
        p = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
        return p, np.full(3, 1 / 6)
    if etype == "quad4":
        g = 1 / np.sqrt(3)
        p = np.array([[-g, -g], [g, -g], [g, g], [-g, g]])
        return p, np.ones(4)
    if etype == "quad8":
        g = np.sqrt(0.6)
        x = np.array([-g, 0.0, g])
        w = np.array([5, 8, 5]) / 9
        p = np.array([[a, b] for b in x for a in x])
        ww = np.array([wa * wb for wb in w for wa in w])
        return p, ww
    raise ValueError(f"unknown element type {etype!r}")


def _shape(etype: str, xi: float, eta: float):
    """Shape functions and their natural derivatives (n,), (n, 2)."""
    if etype == "tri3":
        N = np.array([1 - xi - eta, xi, eta])
        dN = np.array([[-1, -1], [1, 0], [0, 1]], dtype=float)
        return N, dN
    if etype == "tri6":
        L1, L2, L3 = 1 - xi - eta, xi, eta
        N = np.array([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1),
                      4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1])
        dL = np.array([[-1, -1], [1, 0], [0, 1]], dtype=float)
        dN = np.zeros((6, 2))
        dN[0] = (4 * L1 - 1) * dL[0]
        dN[1] = (4 * L2 - 1) * dL[1]
        dN[2] = (4 * L3 - 1) * dL[2]
        dN[3] = 4 * (L1 * dL[1] + L2 * dL[0])
        dN[4] = 4 * (L2 * dL[2] + L3 * dL[1])
        dN[5] = 4 * (L3 * dL[0] + L1 * dL[2])
        return N, dN
    if etype == "quad4":
        s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
        N = 0.25 * (1 + s[:, 0] * xi) * (1 + s[:, 1] * eta)
        dN = np.column_stack([0.25 * s[:, 0] * (1 + s[:, 1] * eta),
                              0.25 * s[:, 1] * (1 + s[:, 0] * xi)])
        return N, dN
    if etype == "quad8":
        s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
        N = np.zeros(8)
        dN = np.zeros((8, 2))
        for i in range(4):
            a, b = s[i]
            N[i] = 0.25 * (1 + a * xi) * (1 + b * eta) * (a * xi + b * eta - 1)
            dN[i, 0] = 0.25 * a * (1 + b * eta) * (2 * a * xi + b * eta)
            dN[i, 1] = 0.25 * b * (1 + a * xi) * (a * xi + 2 * b * eta)
        # mid-side nodes 4..7 on edges 0-1, 1-2, 2-3, 3-0
        N[4] = 0.5 * (1 - xi ** 2) * (1 - eta)
        dN[4] = [-xi * (1 - eta), -0.5 * (1 - xi ** 2)]
        N[5] = 0.5 * (1 + xi) * (1 - eta ** 2)
        dN[5] = [0.5 * (1 - eta ** 2), -eta * (1 + xi)]
        N[6] = 0.5 * (1 - xi ** 2) * (1 + eta)
        dN[6] = [-xi * (1 + eta), 0.5 * (1 - xi ** 2)]
        N[7] = 0.5 * (1 - xi) * (1 - eta ** 2)
        dN[7] = [-0.5 * (1 - eta ** 2), -eta * (1 - xi)]
        return N, dN
    raise ValueError(f"unknown element type {etype!r}")


NODES_PER = {"tri3": 3, "tri6": 6, "quad4": 4, "quad8": 8}


@dataclass
class SeepageMesh:
    """Nodes (N, 2) and elements: ``connect[i]`` node indices (corner nodes
    counter-clockwise first, then mid-side nodes in edge order), ``etype[i]``
    one of tri3/tri6/quad4/quad8, ``material[i]`` an index into the
    conductivity list."""

    nodes: np.ndarray
    connect: list
    etype: list
    material: list

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        for c, t in zip(self.connect, self.etype):
            if len(c) != NODES_PER[t]:
                raise ValueError(f"element of type {t} needs {NODES_PER[t]} nodes, got {len(c)}")


def _edge_nodes(etype: str, side: int) -> list[int]:
    """Local node indices of element side ``side`` (0-based, side k from
    corner k to corner k+1), corner-mid-corner for quadratic elements."""
    nc = 3 if etype.startswith("tri") else 4
    a, b = side, (side + 1) % nc
    if etype in ("tri3", "quad4"):
        return [a, b]
    return [a, nc + side, b]


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
@dataclass
class SeepageResult:
    head: np.ndarray
    pressure_head: np.ndarray
    converged: bool
    iterations: int
    history: list = field(default_factory=list)
    message: str = ""


K_EVAL = ("gauss_psi", "gauss_nodal_k", "element_mean_k")


def _prepare(mesh: SeepageMesh, mats: list) -> list:
    """Per element type: connectivity, Gauss-point shape values, y and
    B^T T B detJ w (independent of the heads), cached on the mesh."""
    key = tuple(id(m) for m in mats)
    cache = getattr(mesh, "_prep", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    groups = []
    xy = mesh.nodes
    for et in sorted(set(mesh.etype)):
        sel = [e for e, t in enumerate(mesh.etype) if t == et]
        conn = np.array([mesh.connect[e] for e in sel], dtype=int)      # (E, n)
        mat_idx = np.array([mesh.material[e] for e in sel], dtype=int)
        X = xy[conn]                                                     # (E, n, 2)
        pts, wts = _rule(et)
        Ns, BTB = [], []
        for (xi, eta), w in zip(pts, wts):
            N, dN = _shape(et, xi, eta)
            J = np.einsum("na,enb->eab", dN, X)                          # (E, 2, 2)
            detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            if np.any(detJ <= 0):
                bad = np.array(sel)[detJ <= 0][0]
                raise ValueError(f"element {bad}: non-positive Jacobian (node order)")
            Jinv = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], -1),
                             np.stack([-J[:, 1, 0], J[:, 0, 0]], -1)], -2) / detJ[:, None, None]
            B = np.einsum("eab,nb->ean", Jinv, dN)                        # (E, 2, n)
            T = np.array([mats[m].tensor_factor() for m in mat_idx])      # (E, 2, 2)
            BTB.append(np.einsum("ean,eab,ebm->enm", B, T, B) * (detJ * w)[:, None, None])
            Ns.append(N)
        Ns = np.array(Ns)                                                 # (G, n)
        ygp = np.einsum("gn,en->eg", Ns, X[:, :, 1])                      # (E, G)
        groups.append((conn, mat_idx, Ns, ygp, np.stack(BTB, 1)))         # BTB (E, G, n, n)
    mesh._prep = (key, groups)
    return groups


def _assemble(mesh: SeepageMesh, mats: list, h: np.ndarray, k_eval: str = "gauss_psi"):
    """Global conductance matrix (vectorised; ``k_eval`` other than
    ``gauss_psi`` uses the element loop ``_assemble_loop``)."""
    if k_eval != "gauss_psi":
        return _assemble_loop(mesh, mats, h, k_eval)
    rows, cols, vals = [], [], []
    for conn, mat_idx, Ns, ygp, BTB in _prepare(mesh, mats):
        psi = np.einsum("gn,en->eg", Ns, h[conn]) - ygp                  # (E, G)
        k = np.empty_like(psi)
        for m in np.unique(mat_idx):
            s = mat_idx == m
            k[s] = mats[m].k_scalar(psi[s])
        Ke = np.einsum("eg,egnm->enm", k, BTB)
        nn = conn.shape[1]
        rows.append(np.repeat(conn, nn, axis=1).ravel())
        cols.append(np.tile(conn, (1, nn)).ravel())
        vals.append(Ke.ravel())
    n = mesh.nodes.shape[0]
    return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()


def _assemble_loop(mesh: SeepageMesh, mats: list, h: np.ndarray, k_eval: str = "gauss_psi"):
    """Global conductance matrix, element by element.  ``k_eval``: where the unsaturated
    conductivity is evaluated - from the pressure head interpolated to each
    Gauss point (``gauss_psi``), by interpolating the nodal conductivities
    k(psi_node) to the Gauss point (``gauss_nodal_k``), or as the mean of the
    nodal conductivities over the element (``element_mean_k``)."""
    if k_eval not in K_EVAL:
        raise ValueError(f"k_eval must be one of {K_EVAL}")
    rows, cols, vals = [], [], []
    xy = mesh.nodes
    for e, (conn, et, mi) in enumerate(zip(mesh.connect, mesh.etype, mesh.material)):
        conn = np.asarray(conn)
        X = xy[conn]
        pts, wts = _rule(et)
        mat = mats[mi]
        T = mat.tensor_factor()
        Ke = np.zeros((len(conn), len(conn)))
        if k_eval != "gauss_psi":
            k_nodes = mat.k_scalar(h[conn] - X[:, 1])
        for (xi, eta), w in zip(pts, wts):
            N, dN = _shape(et, xi, eta)
            J = dN.T @ X
            detJ = np.linalg.det(J)
            if detJ <= 0:
                raise ValueError(f"element {e}: non-positive Jacobian (node order)")
            B = np.linalg.solve(J, dN.T)          # (2, n): dN/dx, dN/dy
            if k_eval == "gauss_psi":
                y = N @ X[:, 1]
                psi = N @ h[conn] - y
                k = float(mat.k_scalar(np.array([psi]))[0])
            elif k_eval == "gauss_nodal_k":
                k = float(N @ k_nodes)
            else:
                k = float(np.mean(k_nodes))
            Ke += (B.T @ (k * T) @ B) * detJ * w
        r = np.repeat(conn, len(conn))
        c = np.tile(conn, len(conn))
        rows.append(r)
        cols.append(c)
        vals.append(Ke.ravel())
    n = xy.shape[0]
    K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n, n)).tocsr()
    return K


def _flux_vector(mesh: SeepageMesh, fluxes) -> np.ndarray:
    """Consistent nodal inflows from edge fluxes ``[(element, side, q1, q2)]``
    (q linear along the edge from its first to its last corner, per unit
    length, positive into the domain)."""
    f = np.zeros(mesh.nodes.shape[0])
    g, w = np.polynomial.legendre.leggauss(4)
    for e, side, q1, q2 in fluxes:
        et = mesh.etype[e]
        loc = _edge_nodes(et, side)
        conn = np.asarray(mesh.connect[e])[loc]
        X = mesh.nodes[conn]
        for s, ws in zip(g, w):
            t = 0.5 * (s + 1.0)               # 0..1 along the edge
            if len(conn) == 2:
                N = np.array([1 - t, t])
                dN = np.array([-1.0, 1.0])
            else:                              # quadratic edge: corner, mid, corner
                N = np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])
                dN = np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1])
            dxdt = dN @ X
            ds = np.hypot(*dxdt) * 0.5 * ws     # dt = ds_nat / 2
            q = (1 - t) * q1 + t * q2
            f[conn] += N * q * ds
    return f


def solve_steady(mesh: SeepageMesh, mats: list, head_bc: dict, fluxes=(),
                 seepage_nodes=(), tol: float = 1e-7, max_iter: int = 1000,
                 h0: np.ndarray | None = None, k_eval: str = "gauss_psi") -> SeepageResult:
    """Steady saturated-unsaturated seepage.

    ``head_bc``: {node: total head}; ``fluxes``: [(element, side, q_first,
    q_last)] inflow per unit length; ``seepage_nodes``: candidate seepage-face
    nodes ("unknown" boundary: no flow while the pressure head there is
    negative, pressure head 0 where water would otherwise build up a positive
    pressure).  The active set is updated with the Picard iteration: a free
    candidate with psi > 0 becomes fixed at h = y; a fixed one whose reaction
    is an inflow is released.

    Picard iteration with adaptive under-relaxation (the factor is halved,
    down to 1/64, whenever the head change grows, and restored slowly when it
    falls).  Converged when the largest head change relative to the head range
    is below ``tol`` and the seepage set did not change.
    """
    n = mesh.nodes.shape[0]
    if not head_bc and not seepage_nodes:
        raise ValueError("at least one fixed-head or seepage node is needed")
    y = mesh.nodes[:, 1]
    base_fixed = {int(k): float(v) for k, v in head_bc.items()}
    cand = [int(i) for i in seepage_nodes if int(i) not in base_fixed]
    active: set[int] = set()
    f = _flux_vector(mesh, fluxes)
    hv0 = np.array(list(base_fixed.values())) if base_fixed else y[cand]
    h = np.full(n, float(np.mean(hv0))) if h0 is None else np.asarray(h0, float).copy()
    for i, v in base_fixed.items():
        h[i] = v
    nonlinear = any(m.model != "constant" for m in mats)
    hist: list = []
    relax = 1.0
    prev_change = np.inf
    changes_of_set = 0
    for it in range(1, max_iter + 1):
        fixed_map = dict(base_fixed)
        for i in active:
            fixed_map[i] = float(y[i])
        fixed = np.array(sorted(fixed_map), dtype=int)
        hv = np.array([fixed_map[i] for i in fixed])
        free = np.setdiff1d(np.arange(n), fixed)
        K = _assemble(mesh, mats, h, k_eval)
        Kff = K[free][:, free]
        hn = h.copy()
        hn[fixed] = hv
        hn[free] = spsolve(Kff.tocsc(), f[free] - K[free][:, fixed] @ hv)
        scale = max(float(np.ptp(hn)), 1e-12)
        change = float(np.max(np.abs(hn - h))) / scale
        if it > 1 and nonlinear:
            if change > prev_change:
                relax = max(relax * 0.5, 1.0 / 64.0)
            else:
                relax = min(1.0, relax * 1.25)
            h = h + relax * (hn - h)
            h[fixed] = hv
        else:
            h = hn
        prev_change = change
        hist.append(change)
        # seepage set update (on the relaxed iterate)
        set_changed = False
        if cand:
            R = K @ h - f                     # external inflow needed at fixed nodes
            psi = h - y
            for i in cand:
                if i in active and R[i] > 1e-12 * max(1.0, abs(f).max()):
                    active.discard(i)
                    set_changed = True
                elif i not in active and psi[i] > 1e-9:
                    active.add(i)
                    set_changed = True
            changes_of_set += set_changed
        done = (not nonlinear and not set_changed) or (change < tol and not set_changed)
        if done:
            return SeepageResult(h, h - y, True, it, hist,
                                 message=f"seepage-face nodes active: {len(active)}")
    return SeepageResult(h, h - y, False, max_iter, hist,
                         message=f"Picard iteration did not converge in {max_iter} iterations "
                                 f"(last change {hist[-1]:.2e}, seepage set changes "
                                 f"{changes_of_set})")
