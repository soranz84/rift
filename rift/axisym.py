"""Axisymmetric Q4 triaxial element for rift.

The triaxial database is axisymmetric: sigma_r = sigma_theta = sigma_3 and
q = sigma_z - sigma_r.  rift's stock element is plane strain, where the
out-of-plane stress is a reaction and generally differs from sigma_3.  This
module adds the missing element type: a four-node axisymmetric quadrilateral in
(r, z) with radial and axial displacements, full 2x2 integration, and the
state-dependent sand law of the paper (hierarchical CSL, peak envelope,
calibrated transient flow).

It is a *feature branch* module: it does not change rift's plane-strain path.
The flow rule is triaxial: the r-z plastic shear component is zero by
construction, so this element cannot represent a shear band.  Use the
plane-strain path for localization tests.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .fem import _GP, _GW, _shape_functions


# --------------------------------------------------------------------- mesh
@dataclass
class AxisymMesh:
    r0: float
    r1: float
    z0: float
    z1: float
    nr: int
    nz: int

    def __post_init__(self):
        rs = np.linspace(self.r0, self.r1, self.nr + 1)
        zs = np.linspace(self.z0, self.z1, self.nz + 1)
        gr, gz = np.meshgrid(rs, zs, indexing="xy")
        self.nodes = np.column_stack([gr.ravel(), gz.ravel()])
        self.n_nodes = self.nodes.shape[0]
        self.n_dof = 2 * self.n_nodes
        conn = np.empty((self.nr * self.nz, 4), dtype=int)
        k = 0
        nid = lambda i, j: j * (self.nr + 1) + i  # noqa: E731
        for j in range(self.nz):
            for i in range(self.nr):
                conn[k] = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                k += 1
        self.elements = conn
        self.n_elements = conn.shape[0]
        self.centroids = self.nodes[conn].mean(axis=1)

    def dofs(self):
        d = np.empty((self.n_elements, 8), dtype=int)
        d[:, 0::2] = 2 * self.elements
        d[:, 1::2] = 2 * self.elements + 1
        return d


# -------------------------------------------------------------------- field
class AxisymField:
    """B matrices and weights for axisymmetric Q4 elements."""
    def __init__(self, mesh: AxisymMesh):
        _, dN_dxi, dN_deta = _shape_functions()
        coords = mesh.nodes[mesh.elements]  # (nel,4,2) = (r,z)
        dr_dxi = np.einsum("g n, e n -> e g", dN_dxi, coords[:, :, 0])
        dz_dxi = np.einsum("g n, e n -> e g", dN_dxi, coords[:, :, 1])
        dr_deta = np.einsum("g n, e n -> e g", dN_deta, coords[:, :, 0])
        dz_deta = np.einsum("g n, e n -> e g", dN_deta, coords[:, :, 1])
        detJ = dr_dxi * dz_deta - dr_deta * dz_dxi
        if np.any(detJ <= 0):
            raise ValueError("axisymmetric mesh has a non-positive Jacobian")
        inv = 1.0 / detJ
        dN_dr = (dz_deta[:, :, None] * dN_dxi[None] - dz_dxi[:, :, None] * dN_deta[None]) * inv[:, :, None]
        dN_dz = (-dr_deta[:, :, None] * dN_dxi[None] + dr_dxi[:, :, None] * dN_deta[None]) * inv[:, :, None]

        N = np.empty((4, 4))
        for g in range(4):
            xi, eta = _GP[g]
            N[g] = [(1 - xi) * (1 - eta) / 4.0, (1 + xi) * (1 - eta) / 4.0,
                    (1 + xi) * (1 + eta) / 4.0, (1 - xi) * (1 + eta) / 4.0]
        r_gp = np.einsum("g n, e n -> e g", N, coords[:, :, 0])
        self.r_gp = r_gp
        nel, ngp = detJ.shape
        B = np.zeros((nel, ngp, 4, 8))
        B[:, :, 0, 0::2] = dN_dr          # eps_r
        B[:, :, 1, 1::2] = dN_dz          # eps_z
        B[:, :, 2, 0::2] = N[None, :, :] / r_gp[:, :, None]  # eps_theta
        B[:, :, 3, 0::2] = dN_dz          # gamma_rz
        B[:, :, 3, 1::2] = dN_dr
        self.B = B
        self.detJ = detJ
        self.weight = 2.0 * np.pi * r_gp * detJ * _GW[None, :]
        self.volume = self.weight.sum(axis=1)


def axisym_D(E: float, nu: float) -> np.ndarray:
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return c * np.array([
        [1 - nu, nu, nu, 0.0],
        [nu, 1 - nu, nu, 0.0],
        [nu, nu, 1 - nu, 0.0],
        [0.0, 0.0, 0.0, 0.5 * (1 - 2 * nu)],
    ])


# ----------------------------------------------------------------- material
class AxisymTriax:
    """Axisymmetric drained triaxial test with the calibrated sand law."""
    def __init__(self, mesh: AxisymMesh, field: AxisymField, sand: dict,
                 E: float = 30e3, nu: float = 0.3, Dr0: float = 0.5,
                 sigma3: float = 100.0, vp_mu: float = 2e-5,
                 vp_max_iter: int = 2000, vp_tol: float = 0.02,
                 consolidate: bool = True):
        self.mesh = mesh
        self.field = field
        self.sand = sand
        self.sigma3 = float(sigma3)
        self.D = axisym_D(E, nu)
        self.vp_mu = float(vp_mu)
        self.vp_max_iter = int(vp_max_iter)
        self.vp_tol = float(vp_tol)
        self.n_gp = mesh.n_elements * 4
        dr0 = np.asarray(Dr0, float)
        if dr0.ndim == 0:
            self.e0 = np.full(self.n_gp, sand["e_max"] - float(dr0) * (sand["e_max"] - sand["e_min"]))
        else:
            self.e0 = np.repeat(sand["e_max"] - dr0 * (sand["e_max"] - sand["e_min"]), 4)
        self.evp_vol = np.zeros(self.n_gp)
        self.s_gp = np.zeros(self.n_gp)
        self.eps_vp = np.zeros((mesh.n_elements, 4, 4))
        self.u = np.zeros(mesh.n_dof)
        self.n_solves = 0
        self._setup_bc()
        self._assemble()
        self._confining()
        self.u_top0 = self.u[self.top].copy()
        self.ev0 = 0.0
        if consolidate:
            self.consolidate()

    # -- boundary conditions and loads --------------------------------
    def _setup_bc(self):
        mesh = self.mesh
        free = np.ones(mesh.n_dof, dtype=bool)
        r, z = mesh.nodes[:, 0], mesh.nodes[:, 1]
        axis = np.isclose(r, 0.0)
        base = np.isclose(z, 0.0)
        top = np.isclose(z, mesh.z1)
        free[2 * np.flatnonzero(axis)] = False       # u_r = 0 on the axis
        free[2 * np.flatnonzero(base) + 1] = False   # u_z = 0 at the base
        self.free = free
        self.top = 2 * np.flatnonzero(top) + 1
        self.free[self.top] = False
        self.bottom = 2 * np.flatnonzero(base) + 1

    def _assemble(self):
        B = self.field.B
        w = self.field.weight
        D = self.D
        DB = np.einsum("ij,e g jk -> e g ik", D, B)
        Ke = np.einsum("e g i k,e g i j,e g -> e k j", B, DB, w)
        dofs = self.mesh.dofs()
        rows = np.repeat(dofs, 8, axis=1).ravel()
        cols = np.tile(dofs, (1, 8)).ravel()
        K = coo_matrix((Ke.ravel(), (rows, cols)),
                       shape=(self.mesh.n_dof,) * 2).tocsr()
        self.K = K
        idx = np.flatnonzero(self.free)
        self._free_idx = idx
        self._lu = splu(K[idx][:, idx].tocsc())

    def _confining(self):
        self.f_ext = np.zeros(self.mesh.n_dof)
        mesh = self.mesh
        outer = np.flatnonzero(np.isclose(mesh.nodes[:, 0], mesh.r1))
        zs = mesh.nodes[outer, 1]
        dz = (mesh.z1 - mesh.z0) / mesh.nz
        for n, z in zip(outer, zs):
            trib = dz / 2.0 if (np.isclose(z, mesh.z0) or np.isclose(z, mesh.z1)) else dz
            area = 2.0 * np.pi * mesh.r1 * trib
            self.f_ext[2 * n] -= self.sigma3 * area  # inward radial traction

    def _top_weights(self):
        mesh = self.mesh
        top = np.flatnonzero(np.isclose(mesh.nodes[:, 1], mesh.z1))
        r = mesh.nodes[top, 0]
        order = np.argsort(r)
        rs = r[order]
        w = np.zeros_like(rs)
        if len(rs) > 1:
            w[0] = 0.5 * (rs[1] - rs[0])
            w[-1] = 0.5 * (rs[-1] - rs[-2])
            if len(rs) > 2:
                w[1:-1] = 0.5 * (rs[2:] - rs[:-2])
        w = 2.0 * np.pi * rs * w
        out = np.zeros_like(r)
        out[order] = w
        return top, out

    def consolidate(self):
        """Isotropic consolidation: sigma_r = sigma_z = sigma_theta = sigma3."""
        f = self.f_ext.copy()
        top, w = self._top_weights()
        f[2 * top + 1] -= self.sigma3 * w
        free = self.free.copy()
        free[self.top] = True
        idx = np.flatnonzero(free)
        lu = splu(self.K[idx][:, idx].tocsc())
        u = np.zeros_like(self.u)
        u[idx] = lu.solve(f[idx])
        self.u = u
        self.sigma = self._stress(u)
        self.u_top0 = u[self.top].copy()
        eps = np.einsum("e g i j,e j -> e g i", self.field.B, u[self.mesh.dofs()])
        self.ev0 = -float(np.mean(eps[:, :, 0] + eps[:, :, 1] + eps[:, :, 2]))
        self.consolidated = True

    # -- constitutive point update ------------------------------------
    def _point(self, sigma):
        s = self.sand
        sr, sz, st, trz = sigma[:, 0], sigma[:, 1], sigma[:, 2], sigma[:, 3]
        q = sr - sz
        p_c = -(sr + sz + st) / 3.0
        p_c = np.maximum(p_c, 1e-6)
        eta = q / p_c
        e = self.e0 - (1.0 + self.e0) * self.evp_vol
        dr = (s["e_max"] - e) / (s["e_max"] - s["e_min"])
        drc = s["Dr_c_100"] + s["beta"] * np.log(p_c / 100.0)
        psi = dr - drc
        psi_e = -(s["e_max"] - s["e_min"]) * psi
        M = np.minimum(s["Mc"] * (1.0 + s["k"] * np.maximum(psi, 0.0)), 2.95)
        a, b, c1, c2, c3 = s["flow_coef"]
        ss = np.maximum(self.s_gp, 0.0)
        D = (a + b * eta + c1 * np.exp(-ss / 0.01)
             + c2 * np.exp(-ss / 0.05) + c3 * np.exp(-ss / 0.20))
        D = np.maximum(D, -eta + 1e-6)
        D = np.clip(D, -0.8, 0.8)
        F = q - M * p_c
        flow = np.empty_like(sigma)
        # compression-positive potential g = q + D p, converted to tension-positive
        # triaxial direction normalized by the axial plastic strain:
        # d eps_z = 1, d eps_r = d eps_theta = (1-D)/2, so d eps_v/d eps_z = D
        flow[:, 0] = (1.0 - D) / 2.0    # d/d sigma_r
        flow[:, 1] = -1.0               # d/d sigma_z
        flow[:, 2] = (1.0 - D) / 2.0    # d/d sigma_theta
        flow[:, 3] = 0.0
        return F, flow

    def tangent(self, sigma=None, mu=None, h=1e-4):
        """Consistent tangent of the Perzyna stress update at frozen state.

        Linearising  dsig = D (deps - mu F n)  gives

            D_vp = [I + mu D A]^{-1} D,
            A    = n (dF/dsig) + F (dn/dsig),

        with the derivatives evaluated by central differences.  State
        evolution (void ratio, accumulated plastic strain) is frozen, so this
        is not the algorithmic tangent of the coupled state update; it is the
        consistent tangent of the viscoplastic stress update.
        """
        sig = (self.sigma if sigma is None else sigma).reshape(-1, 4)
        mu = self.vp_mu if mu is None else float(mu)
        F, n = self._point(sig)
        g = sig.shape[0]
        dF = np.empty((g, 4))
        dn = np.empty((g, 4, 4))
        for j in range(4):
            sp = sig.copy(); sm = sig.copy()
            sp[:, j] += h; sm[:, j] -= h
            Fp, np_ = self._point(sp)
            Fm, nm = self._point(sm)
            dF[:, j] = (Fp - Fm) / (2.0 * h)
            dn[:, :, j] = (np_ - nm) / (2.0 * h)
        A = np.einsum("gi,gj->gij", n, dF) + F[:, None, None] * dn
        D = self.D
        M = np.eye(4)[None, :, :] + mu * np.einsum("ij,gjk->gik", D, A)
        rhs = np.broadcast_to(D, (g, 4, 4))
        X = np.empty_like(rhs)
        for k in range(g):
            try:
                X[k] = np.linalg.solve(M[k], rhs[k])
            except np.linalg.LinAlgError:
                X[k] = D
        return np.where(F[:, None, None] <= 0.0, D[None, :, :], X)

    # -- solve ---------------------------------------------------------
    def _return(self, u, state):
        """Viscoplastic return from a given displacement and committed state."""
        self.eps_vp, self.evp_vol, self.s_gp = [np.array(x, float).copy() for x in state]
        sig = self._stress(u)
        residual = self.f_ext - self._internal(sig, u)
        u = u + self._solve(residual)
        for it in range(self.vp_max_iter):
            sig = self._stress(u)
            flat = sig.reshape(-1, 4)
            F, flow = self._point(flat)
            F = F.reshape(sig.shape[:2])
            if float(np.max(F)) <= self.vp_tol:
                return True, u, sig, it + 1
            d_eps = self.vp_mu * np.maximum(F, 0.0)[:, :, None] * flow.reshape(
                self.mesh.n_elements, 4, 4)
            self.eps_vp += d_eps
            dvol = -(d_eps[:, :, 0] + d_eps[:, :, 1] + d_eps[:, :, 2])
            self.evp_vol += dvol.reshape(-1)
            self.s_gp += np.abs(d_eps[:, :, 1]).reshape(-1)
            sig = self._stress(u)
            residual = self.f_ext - self._internal(sig, u)
            u = u + self._solve(residual)
        return False, u, sig, self.vp_max_iter

    def solve(self, eps_a: float, state=None):
        u = self.u.copy()
        if state is None:
            state = (np.zeros((self.mesh.n_elements, 4, 4)),
                     np.zeros(self.n_gp), np.zeros(self.n_gp))
        u[self.top] = self.u_top0 - eps_a * (self.mesh.z1 - self.mesh.z0)
        ok, u, sig, it = self._return(u, state)
        self.u = u; self.sigma = sig
        self.state = (self.eps_vp.copy(), self.evp_vol.copy(), self.s_gp.copy())
        return ok, it

    def tangent_global(self, h=1e-6):
        """Numerical algorithmic tangent of the coupled state update.

        Perturbs each free displacement, re-runs the same viscoplastic return
        from the committed state, and differences the residual.  The result is
        the full structural tangent, not an elastic predictor.
        """
        state0 = self.state
        u0 = self.u.copy()
        R0 = self.f_ext - self._internal(self.sigma, u0)
        n = self.mesh.n_dof
        K = np.zeros((n, n))
        for j in self._free_idx:
            up = u0.copy(); up[j] += h
            ok, _, sig, _ = self._return(up, state0)
            if not ok:
                continue
            Rp = self.f_ext - self._internal(sig, up)
            K[:, j] = -(Rp - R0) / h
        self.eps_vp, self.evp_vol, self.s_gp = [np.array(x, float).copy() for x in state0]
        self.u = u0
        self.sigma = self._stress(u0)
        return K

    def newton_solve(self, eps_a, max_iter=6, h=1e-6):
        """Global Newton correction using the numerical algorithmic tangent."""
        state0 = self.state
        u = self.u.copy()
        u[self.top] = self.u_top0 - eps_a * (self.mesh.z1 - self.mesh.z0)
        for it in range(max_iter):
            ok, u, sig, _ = self._return(u, state0)
            self.u = u; self.sigma = sig
            self.eps_vp, self.evp_vol, self.s_gp = [np.array(x, float).copy() for x in state0]
            R = self.f_ext - self._internal(sig, u)
            nrm = float(np.linalg.norm(R[self._free_idx]))
            if nrm < 1e-6:
                self.state = (self.eps_vp.copy(), self.evp_vol.copy(), self.s_gp.copy())
                return True, it, nrm
            K = self.tangent_global(h=h)
            du = np.zeros_like(u)
            sub = K[np.ix_(self._free_idx, self._free_idx)]
            du[self._free_idx] = np.linalg.solve(sub, R[self._free_idx])
            u += du
        return False, max_iter, nrm

    def _stress(self, u):
        eps = np.einsum("e g i j,e j -> e g i", self.field.B, u[self.mesh.dofs()])
        return np.einsum("ij,e g j -> e g i", self.D, eps - self.eps_vp)

    def _internal(self, sigma, u):
        fe = np.einsum("e g i j,e g i,e g -> e j", self.field.B, sigma, self.field.weight)
        f = np.zeros(self.mesh.n_dof)
        np.add.at(f, self.mesh.dofs().ravel(), fe.ravel())
        return f

    def _solve(self, rhs):
        du = np.zeros_like(rhs)
        du[self._free_idx] = self._lu.solve(rhs[self._free_idx])
        self.n_solves += 1
        return du

    def reaction(self):
        fint = self._internal(self.sigma, self.u)
        return -float(np.sum(fint[self.top] - self.f_ext[self.top]))

    def measures(self):
        eps = np.einsum("e g i j,e j -> e g i", self.field.B, self.u[self.mesh.dofs()])
        ev = -float(np.mean(eps[:, :, 0] + eps[:, :, 1] + eps[:, :, 2])) - self.ev0
        area = math.pi * self.mesh.r1 ** 2
        q = self.reaction() / area - self.sigma3
        return q, ev
