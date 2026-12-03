"""Finite-element strength reduction (SSR) tier.

Purpose
-------
The certification tier: an independent check that the mechanism assumed by the
limit-equilibrium tier is not being missed, and the only admissible model for
cases (an excavation with a structural wall) where no circular mechanism exists.

Formulation
-----------
* Plane strain, bilinear quadrilateral elements (Q4), 2x2 Gauss integration.
* Linear elastic stiffness, assembled once and factorised once; the non-linear
  behaviour enters through a viscoplastic (Perzyna) return algorithm in which the
  plastic strain at each Gauss point is integrated in pseudo-time
  (Zienkiewicz--Cormeau style).  Each iteration solves `K du = f_ext - f_int`
  with a fixed K, so the cost per iteration is one triangular solve.
* Mohr-Coulomb with a non-associated flow rule (dilation angle `psi`), written in
  tension-positive components as
      F = q + p sin(phi) - c cos(phi),   q = sqrt(((sx-sy)/2)^2 + txy^2),
      p = (sx+sy)/2,
  which gives F < 0 in hydrostatic compression and F = 0 at the uniaxial
  compressive strength 2 c cos(phi) / (1 - sin(phi)).
* Strength reduction: c/F_sr and tan(phi)/F_sr, bisection on F_sr.  A trial factor
  is *stable* when the viscoplastic iteration reaches a state inside the yield
  surface, and *unstable* when it does not within the iteration budget or the
  displacements run away.

Element convention: x to the right, y up, tension positive, so gravity is a body
force in -y.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


# --------------------------------------------------------------------------
# mesh
# --------------------------------------------------------------------------
@dataclass
class QuadMesh:
    """Structured Q4 mesh over a rectangle with active/inactive elements."""

    x0: float
    x1: float
    y0: float
    y1: float
    nx: int
    ny: int

    def __post_init__(self) -> None:
        xs = np.linspace(self.x0, self.x1, self.nx + 1)
        ys = np.linspace(self.y0, self.y1, self.ny + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        self.nodes = np.column_stack([gx.ravel(), gy.ravel()])
        self.n_nodes = self.nodes.shape[0]
        self.n_dof = 2 * self.n_nodes

        conn = np.empty((self.nx * self.ny, 4), dtype=int)
        k = 0
        nid = lambda i, j: j * (self.nx + 1) + i  # noqa: E731
        for j in range(self.ny):
            for i in range(self.nx):
                conn[k] = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                k += 1
        self.elements = conn
        self.n_elements = conn.shape[0]
        self.centroids = self.nodes[conn].mean(axis=1)

    def surface_y_for(self, x: np.ndarray) -> np.ndarray:
        """Ground-surface elevation at arbitrary x (the mesh follows this line)."""
        return np.asarray(self.surface(np.asarray(x, float)), dtype=float)

    def dofs(self) -> np.ndarray:
        """(n_elements, 8) global DOF indices, interleaved as [ux0, uy0, ux1, ...].

        The order must match the column order of the B matrix; ``column_stack``
        groups the x-DOFs of all four nodes first, which silently transposed the
        element vectors and made a linear patch test fail.
        """
        if getattr(self, "_dofs", None) is None:
            conn = self.elements
            d = np.empty((self.n_elements, 8), dtype=int)
            d[:, 0::2] = 2 * conn
            d[:, 1::2] = 2 * conn + 1
            self._dofs = d
        return self._dofs


@dataclass
class TerrainMesh:
    """Terrain-following Q4 mesh: columns stacked from the base to the surface.

    Building the mesh to conform to the ground surface avoids the alternative of
    a rectangular mesh with "air" elements switched off, which leaves
    nearly-singular degrees of freedom at the surface and produced displacements
    three orders of magnitude too large.  Every element here is soil.
    """

    x0: float
    x1: float
    y_base: float
    nx: int
    ny: int
    surface: object  # callable x -> y

    def __post_init__(self) -> None:
        xs = np.linspace(self.x0, self.x1, self.nx + 1)
        self._xs = xs
        self.surface_y = np.asarray(self.surface(xs), dtype=float)
        nodes = np.empty(((self.ny + 1) * (self.nx + 1), 2))
        for j in range(self.ny + 1):
            frac = j / self.ny
            y = self.y_base + frac * (self.surface_y - self.y_base)
            for i in range(self.nx + 1):
                nodes[j * (self.nx + 1) + i] = (xs[i], y[i])
        self.nodes = nodes
        self.n_nodes = nodes.shape[0]
        self.n_dof = 2 * self.n_nodes

        conn = np.empty((self.nx * self.ny, 4), dtype=int)
        k = 0
        nid = lambda i, j: j * (self.nx + 1) + i  # noqa: E731
        for j in range(self.ny):
            for i in range(self.nx):
                conn[k] = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                k += 1
        self.elements = conn
        self.n_elements = conn.shape[0]
        self.centroids = nodes[conn].mean(axis=1)
        self.y0 = float(nodes[:, 1].min())
        self.y1 = float(nodes[:, 1].max())
        self._dofs = None

    def surface_y_for(self, x: np.ndarray) -> np.ndarray:
        """Ground-surface elevation at arbitrary x (the mesh follows this line)."""
        return np.asarray(self.surface(np.asarray(x, float)), dtype=float)

    def dofs(self) -> np.ndarray:
        if self._dofs is None:
            conn = self.elements
            d = np.empty((self.n_elements, 8), dtype=int)
            d[:, 0::2] = 2 * conn
            d[:, 1::2] = 2 * conn + 1
            self._dofs = d
        return self._dofs


# Gauss points of the 2x2 rule on [-1,1]^2
_GP = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float) / np.sqrt(3.0)
_GW = np.ones(4)


def _shape_functions() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """N, dN/dxi, dN/deta at the four Gauss points."""
    xi, eta = _GP[:, 0], _GP[:, 1]
    N = 0.25 * np.array(
        [
            (1 - xi) * (1 - eta),
            (1 + xi) * (1 - eta),
            (1 + xi) * (1 + eta),
            (1 - xi) * (1 + eta),
        ]
    ).T  # (4 gp, 4 nodes)
    dN_dxi = 0.25 * np.array(
        [-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]
    ).T
    dN_deta = 0.25 * np.array(
        [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]
    ).T
    return N, dN_dxi, dN_deta


class QuadField:
    """Pre-computed B matrices, Jacobians and weights for all elements."""

    def __init__(self, mesh: QuadMesh, bbar: bool = True) -> None:
        """``bbar=True``: mean-dilatation B-bar (Hughes 1980).  The volumetric
        strain is replaced by its element average, which removes the volumetric
        locking of fully integrated Q4 elements under (nearly) isochoric plastic
        flow, e.g. Mohr-Coulomb with dilation angle 0."""
        _, dN_dxi, dN_deta = _shape_functions()
        coords = mesh.nodes[mesh.elements]  # (nel, 4, 2)
        # Jacobian per (element, gp)
        dx_dxi = np.einsum("g n, e n -> e g", dN_dxi, coords[:, :, 0])
        dy_dxi = np.einsum("g n, e n -> e g", dN_dxi, coords[:, :, 1])
        dx_deta = np.einsum("g n, e n -> e g", dN_deta, coords[:, :, 0])
        dy_deta = np.einsum("g n, e n -> e g", dN_deta, coords[:, :, 1])
        detJ = dx_dxi * dy_deta - dx_deta * dy_dxi
        if np.any(detJ <= 0):
            raise ValueError("mesh has non-positive Jacobian; check node ordering")

        inv = 1.0 / detJ
        dN_dx = (
            dy_deta[:, :, None] * dN_dxi[None, :, :]
            - dy_dxi[:, :, None] * dN_deta[None, :, :]
        ) * inv[:, :, None]
        dN_dy = (
            -dx_deta[:, :, None] * dN_dxi[None, :, :]
            + dx_dxi[:, :, None] * dN_deta[None, :, :]
        ) * inv[:, :, None]

        nel, ngp = detJ.shape
        B = np.zeros((nel, ngp, 3, 8))
        B[:, :, 0, 0::2] = dN_dx
        B[:, :, 1, 1::2] = dN_dy
        B[:, :, 2, 0::2] = dN_dy
        B[:, :, 2, 1::2] = dN_dx

        # Gauss-point coordinates, needed for a pore pressure that varies with depth
        N = np.empty((4, 4))
        for g in range(4):
            xi, eta = _GP[g]
            N[g] = [
                (1 - xi) * (1 - eta) / 4.0,
                (1 + xi) * (1 - eta) / 4.0,
                (1 + xi) * (1 + eta) / 4.0,
                (1 - xi) * (1 + eta) / 4.0,
            ]
        self.x_gp = np.einsum("g n, e n -> e g", N, coords[:, :, 0])
        self.y_gp = np.einsum("g n, e n -> e g", N, coords[:, :, 1])

        if bbar:
            # plane strain: eps_vol = eps_x + eps_y; replace its B row (b = B_x + B_y)
            # at each Gauss point by the area-weighted element mean, half in each row
            w = detJ * _GW[None, :]
            b = B[:, :, 0, :] + B[:, :, 1, :]                            # (nel, gp, 8)
            b_mean = np.einsum("e g j,e g -> e j", b, w) / w.sum(axis=1)[:, None]
            corr = 0.5 * (b_mean[:, None, :] - b)
            B[:, :, 0, :] += corr
            B[:, :, 1, :] += corr
        self.bbar = bool(bbar)
        self.B = B
        self.detJ = detJ
        self.weight = detJ * _GW[None, :]
        self.area = detJ @ _GW


def plane_strain_D(E: float, nu: float) -> np.ndarray:
    c = E / ((1 + nu) * (1 - 2 * nu))
    return c * np.array(
        [[1 - nu, nu, 0.0], [nu, 1 - nu, 0.0], [0.0, 0.0, 0.5 * (1 - 2 * nu)]]
    )


# --------------------------------------------------------------------------
# material and state
# --------------------------------------------------------------------------
@dataclass
class SoilModel:
    E: float = 1.0e5  # kPa
    nu: float = 0.3
    c: float = 0.0  # kPa
    phi: float = 0.0  # degrees
    psi: float = 0.0  # dilation, degrees
    gamma: float = 20.0  # kN/m3
    ru: float = 0.0  # pore-pressure ratio: u = ru * gamma * depth below the surface


@dataclass
class FeResult:
    converged: bool
    fsr: float
    iterations: int
    max_yield: float
    max_disp: float
    n_solves: int
    history: list[dict] = field(default_factory=list)


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
class SSRAnalysis:
    """Viscoplastic Mohr-Coulomb FE with a strength-reduction driver."""

    def __init__(
        self,
        mesh: QuadMesh,
        field_: QuadField,
        soil: SoilModel,
        active: np.ndarray,
        vp_mu: float = 2.0e-5,
        vp_max_iter: int = 400,
        vp_tol: float = 1.0e-3,
        disp_limit_frac: float = 0.02,
        height_scale: float = 10.0,
        extra_cohesion: np.ndarray | None = None,
        nails=None,
        bond_stiffness: float = 1.0e5,
        disp_tol: float = 1.0e-4,
        tensile_strength: float | None = None,
    ) -> None:
        self.mesh = mesh
        self.tensile_strength = tensile_strength
        self.nails = nails
        self.bond_stiffness = float(bond_stiffness)
        self.field = field_
        self.soil = soil
        # pore pressure per Gauss point: u = ru * gamma * depth below the ground surface
        if getattr(soil, "ru", 0.0):
            depth = np.maximum(0.0, mesh.surface_y_for(field_.x_gp) - field_.y_gp)
            self.u_gp = (soil.ru * soil.gamma * depth).reshape(-1)
        else:
            self.u_gp = None
        self.active = active
        self.vp_mu = vp_mu
        self.vp_max_iter = vp_max_iter
        self.vp_tol = vp_tol
        self.disp_limit = disp_limit_frac * height_scale
        # Smeared reinforcement: an equivalent cohesion added to each element, the
        # standard way of putting soil nails into a continuum model without
        # introducing bond-slip interface elements.  c_eq = T / (s_h s_v) * cos(theta)
        # per unit area of the reinforced zone; the nail's own axial capacity and
        # pullout limit are applied when that value is computed, not here.
        self.extra_cohesion = (
            np.zeros(self.mesh.n_elements) if extra_cohesion is None
            else np.asarray(extra_cohesion, float)
        )
        self.stress_tol = vp_tol * max(soil.c, 1.0)
        # ``rel_du_last`` records how far the last viscoplastic update moved the solution,
        # i.e. whether the iteration has reached a fixed point.  It is a *diagnostic*, not an
        # acceptance test: viscoplastic relaxation reaches a stationary state at any reduction
        # factor, so a fixed-point test cannot discriminate stable from unstable -- the
        # discriminator has to be whether the plastic state is admissible (all Gauss points on
        # or inside the yield surface), which is what ``stress_tol`` tests.  That max-statistic
        # is mesh-sensitive, so check every factor of safety on at least two meshes.
        self.disp_tol = float(disp_tol)
        self.rel_du_last = float("inf")
        self.bond_excess_last = 0.0
        self.n_solves = 0
        self.sigma_last: np.ndarray | None = None
        self.u_last: np.ndarray | None = None
        self.eps_vp_last: np.ndarray | None = None

        self.D = plane_strain_D(soil.E, soil.nu)
        self.n_soil_dof = self.mesh.n_dof
        self.n_dof = self.n_soil_dof
        self.nail_system = None
        self._setup_bc()
        self._assemble_stiffness()
        if nails:
            self._assemble_nails(bond_stiffness)
        self._gravity_loads()

    # -- assembly --------------------------------------------------------
    def _assemble_stiffness(self) -> None:
        B = self.field.B
        w = self.field.weight
        D = self.D
        nel = B.shape[0]
        # element stiffness: sum_gp B^T D B * w
        DB = np.einsum("ij,e g jk -> e g ik", D, B)
        Ke = np.einsum("e g i k,e g i j,e g -> e k j", B, DB, w)
        dofs = self.mesh.dofs()
        scale = np.where(self.active, 1.0, 1.0e-8)
        Ke = Ke * scale[:, None, None]

        rows = np.repeat(dofs, 8, axis=1).ravel()
        cols = np.tile(dofs, (1, 8)).ravel()
        K = coo_matrix((Ke.ravel(), (rows, cols)), shape=(self.mesh.n_dof,) * 2).tocsr()
        self.K = K
        # factorise the reduced system once: the stiffness never changes, only the
        # right-hand side does, so every viscoplastic iteration is one triangular solve
        idx = np.flatnonzero(self.free)
        self._free_idx = idx
        self._lu = splu(K[idx][:, idx].tocsc())

    def _assemble_nails(self, bond_stiffness: float) -> None:
        """Add the embedded bars and their bond springs to the system.

        The soil block keeps its own stiffness; the bars and the bond springs are assembled
        on the extended degree-of-freedom set, the matrix is rebuilt once and factorised
        once, and the viscoplastic loop then only changes the right-hand side --- the same
        arrangement the soil alone uses.
        """
        from .interface import NailSystem

        self.nail_system = NailSystem(self.nails, self.n_soil_dof, k_s=bond_stiffness)
        from .interface import BondState
        self.bond = BondState(self.nails)
        self.n_dof = self.nail_system.n_dof

        from scipy.sparse import bmat, csr_matrix

        zero = csr_matrix((self.n_dof - self.n_soil_dof,) * 2)
        self.K = bmat([[self.K, None], [None, zero]], format="csr") + self.nail_system.K

        # the bars are free: only the soil has fixed boundaries
        free = np.ones(self.n_dof, dtype=bool)
        free[: self.n_soil_dof] = self.free
        self.free = free
        idx = np.flatnonzero(self.free)
        self._free_idx = idx
        self._lu = splu(self.K[idx][:, idx].tocsc())

    def _gravity_loads(self) -> None:
        """Consistent nodal forces from a constant body force (gravity)."""
        N = _shape_functions()[0]  # (4 gp, 4 nodes)
        # integral of N over the element, using the quadrature
        integral = np.einsum("g,g n,e g -> e n", _GW, N, self.field.detJ)
        fy = -self.soil.gamma * integral * np.where(self.active, 1.0, 0.0)[:, None]
        f = np.zeros(self.n_dof)
        np.add.at(f, self.mesh.dofs()[:, 1::2].ravel(), fy.ravel())
        if self.u_gp is not None:
            # Effective-stress formulation: the stresses the solver computes (D eps) are
            # effective stresses, and the pore pressure acts on the skeleton as a load.
            # Tension positive: sigma_total = sigma' - m u, so equilibrium
            # int B^T sigma_total = f_gravity becomes int B^T sigma' = f_gravity + int B^T m u.
            u = self.u_gp.reshape(self.field.weight.shape) * self.active[:, None]
            Bm = self.field.B[:, :, 0, :] + self.field.B[:, :, 1, :]      # B^T m, (nel, gp, 8)
            fe = np.einsum("e g j,e g,e g -> e j", Bm, u, self.field.weight)
            np.add.at(f, self.mesh.dofs().ravel(), fe.ravel())
        self.f_ext = f

    def _setup_bc(self) -> None:
        """Fixed base, vertical rollers at the two lateral boundaries."""
        xs = self.mesh.nodes[:, 0]
        ys = self.mesh.nodes[:, 1]
        base = np.isclose(ys, self.mesh.y0)
        left = np.isclose(xs, self.mesh.x0)
        right = np.isclose(xs, self.mesh.x1)
        free = np.ones(self.mesh.n_dof, dtype=bool)
        free[2 * np.flatnonzero(base)] = False
        free[2 * np.flatnonzero(base) + 1] = False
        free[2 * np.flatnonzero(left)] = False
        free[2 * np.flatnonzero(right)] = False
        # Nodes that belong to no active element must be fixed, not left with a token
        # stiffness: with an active-element mask (a slope block, an excavation) they
        # otherwise carry almost no stiffness and the solve returns absurd
        # displacements that have nothing to do with the soil.
        if not np.all(self.active):
            used = np.zeros(self.mesh.n_nodes, dtype=bool)
            used[self.mesh.elements[self.active].ravel()] = True
            orphan = ~used
            free[2 * np.flatnonzero(orphan)] = False
            free[2 * np.flatnonzero(orphan) + 1] = False
        self.free = free

    def _fix(self, u: np.ndarray) -> None:
        u[~self.free] = 0.0

    def _solve(self, rhs: np.ndarray, u: np.ndarray) -> np.ndarray:
        du = np.zeros_like(u)
        du[self._free_idx] = self._lu.solve(rhs[self._free_idx])
        self.n_solves += 1
        return du

    # -- constitutive point update --------------------------------------
    @staticmethod
    def _yield_and_gradient(
        sigma: np.ndarray,
        c: float,
        tan_phi: float,
        tan_psi: float,
        u: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        sx, sy, txy = sigma[:, 0], sigma[:, 1], sigma[:, 2]
        p = 0.5 * (sx + sy)
        if u is not None:
            # Effective stress.  Stresses here are tension-positive, so compression is
            # negative and the effective mean stress is p + u: the pore pressure makes
            # the state less compressive, exactly as the ru model does in the limit
            # equilibrium tier, so the two tiers can be compared like for like.
            p = p + u
        d = 0.5 * (sx - sy)
        q = np.sqrt(d * d + txy * txy)
        q_safe = np.maximum(q, 1e-9)
        F = q + p * tan_phi - c
        dq_dsx = d / (2.0 * q_safe)
        dq_dsy = -d / (2.0 * q_safe)
        dq_dtxy = txy / q_safe
        flow = np.empty_like(sigma)
        flow[:, 0] = dq_dsx + 0.5 * tan_psi
        flow[:, 1] = dq_dsy + 0.5 * tan_psi
        flow[:, 2] = dq_dtxy
        return F, flow

    def _tension(self, sigma: np.ndarray, c: np.ndarray, tan_phi: float):
        """Rankine cutoff F_t = sigma_1 - t and its (associated) gradient, or (None, None)."""
        t = np.full(sigma.shape[0], np.inf)
        if tan_phi > 0:
            t = np.asarray(c, float) / tan_phi * np.ones(sigma.shape[0])
        if self.tensile_strength is not None:
            t = np.minimum(t, self.tensile_strength)
        if not np.isfinite(t).any():
            return None, None
        sx, sy, txy = sigma[:, 0], sigma[:, 1], sigma[:, 2]
        d = 0.5 * (sx - sy)
        q = np.sqrt(d * d + txy * txy)
        qs = np.maximum(q, 1e-9)
        Ft = np.where(np.isfinite(t), 0.5 * (sx + sy) + q - np.where(np.isfinite(t), t, 0.0), -np.inf)
        flow = np.empty_like(sigma)
        flow[:, 0] = 0.5 + d / (2 * qs)
        flow[:, 1] = 0.5 - d / (2 * qs)
        flow[:, 2] = txy / qs
        return Ft, flow

    def _strains(self, u: np.ndarray) -> np.ndarray:
        ue = u[self.mesh.dofs()]  # (nel, 8)
        return np.einsum("e g i j,e j -> e g i", self.field.B, ue)

    def _internal_forces(self, sigma: np.ndarray, u: np.ndarray) -> np.ndarray:
        B = self.field.B
        w = self.field.weight
        fe = np.einsum("e g i j,e g i,e g -> e j", B, sigma, w)
        # only elements that exist contribute: inactive elements share nodes with
        # active ones, so their stresses are not zero even though their stiffness is
        fe = fe * self.active[:, None]
        f = np.zeros(self.n_dof)
        np.add.at(f, self.mesh.dofs().ravel(), fe.ravel())
        if self.nail_system is not None:
            # the bars and the bond springs are elastic, so their internal force is the
            # linear product of the same stiffness that was factorised
            from .interface import plastic_correction
            f += self.nail_system.K @ np.asarray(u, float)
            f += plastic_correction(self.nail_system, self.bond)
        return f

    # -- viscoplastic solve for one strength-reduction factor -----------
    def solve(self, fsr: float = 1.0, u0: np.ndarray | None = None) -> FeResult:
        c = (self.soil.c + self.extra_cohesion) / fsr  # per element
        tan_phi = np.tan(np.radians(self.soil.phi)) / fsr
        tan_psi = np.tan(np.radians(self.soil.psi))
        c_gp = np.repeat(c, 4)

        u = np.zeros(self.n_dof) if u0 is None else u0.copy()
        if u0 is None and self.nail_system is not None:
            # a fresh solve starts from zero displacement, so it must also start from
            # zero plastic bond slip; otherwise each trial factor inherits the slip
            # accumulated by the previous one and the result depends on the bisection path
            from .interface import BondState
            self.bond = BondState(self.nails)
        self.u_current = u
        self._fix(u)
        # elastic predictor: apply gravity before the viscoplastic loop, otherwise
        # the first iteration sees a zero stress state, which is trivially inside
        # the yield surface and the solve "converges" without any load
        u = u + self._solve(self.f_ext, u)
        # A trial diverges when the displacement grows by disp_limit beyond the elastic
        # response.  An absolute limit wrongly fails soft soils, whose elastic settlement
        # under gravity alone can exceed it (E = 5000 kPa: about 1 m for a 15 m section).
        div_limit = self.disp_limit + float(np.max(np.abs(u)))
        eps_vp = np.zeros((self.mesh.n_elements, 4, 3))
        bond_excess = 0.0
        B, D = self.field.B, self.D
        active = self.active[:, None, None]
        history: list[dict] = []
        max_yield = np.inf

        for it in range(self.vp_max_iter):
            eps = self._strains(u)
            eps_el = eps - eps_vp
            sigma = np.einsum("ij,e g j -> e g i", D, eps_el)
            flat = sigma.reshape(-1, 3)
            # sigma is already effective (pore pressure enters through f_ext)
            F, flow = self._yield_and_gradient(flat, c_gp, tan_phi, tan_psi)
            # Tension cutoff (Rankine, associated): sigma_1 <= t.  With psi = 0 the
            # Mohr-Coulomb flow is isochoric and cannot relieve a mean tension beyond the
            # apex, so such points never return and every trial factor looks unstable.
            # Default t = apex c/tan(phi) of the reduced strengths: for phi <= 45 deg this
            # removes no state that Mohr-Coulomb admits.
            Ft, flow_t = self._tension(flat, c_gp, tan_phi)
            F_mc = F * np.repeat(self.active, 4)
            if Ft is not None:
                Ft = Ft * np.repeat(self.active, 4)
                F = np.maximum(F, Ft)
            F = F.reshape(sigma.shape[:2]) * self.active[:, None]
            # the convergence measure is the *positive* part of the yield function
            # (a stress overshoot); F is strongly negative inside the yield surface
            max_yield = float(np.max(F))
            if self.nail_system is not None:
                from .interface import advance_bond
                _, bond_excess = advance_bond(
                    self.nail_system, self.u_current, self.bond, self.vp_mu
                )
            self.sigma_last = sigma
            self.u_last = u
            self.eps_vp_last = eps_vp

            if max_yield <= self.stress_tol and bond_excess <= self.stress_tol:
                history.append({"iter": it, "max_yield": max_yield})
                return FeResult(
                    converged=True, fsr=fsr, iterations=it + 1,
                    max_yield=max_yield,
                    max_disp=float(np.max(np.abs(u))),
                    n_solves=self.n_solves, history=history,
                )

            self.u_current = u
            positive = np.maximum(F_mc, 0.0)
            d_eps = self.vp_mu * positive[:, None] * flow
            if Ft is not None:
                d_eps = d_eps + self.vp_mu * np.maximum(Ft, 0.0)[:, None] * flow_t
            eps_vp += d_eps.reshape(eps_vp.shape)
            self.eps_vp_last = eps_vp
            eps_el = eps - eps_vp
            sigma = np.einsum("ij,e g j -> e g i", D, eps_el)

            residual = self.f_ext - self._internal_forces(sigma, u)
            du = self._solve(residual, u)
            u = u + du
            scale = max(float(np.max(np.abs(u))), 1.0e-6 * self.disp_limit)
            self.rel_du_last = float(np.max(np.abs(du))) / scale
            self.bond_excess_last = bond_excess
            if it % 20 == 0:
                self.sigma_last = sigma
                self.u_last = u
                history.append(
                    {"iter": it, "max_yield": max_yield, "bond_excess": bond_excess,
                     "max_disp": float(np.max(np.abs(u)))}
                )
            if float(np.max(np.abs(u))) > div_limit:
                history.append(
                    {"iter": it, "max_yield": max_yield,
                     "max_disp": float(np.max(np.abs(u))), "diverged": True}
                )
                break

        return FeResult(
            converged=False, fsr=fsr, iterations=self.vp_max_iter,
            max_yield=max_yield, max_disp=float(np.max(np.abs(u))),
            n_solves=self.n_solves, history=history,
        )

    # -- strength reduction driver --------------------------------------
    def factor_of_safety(
        self, lo: float = 0.5, hi: float = 3.0, tol: float = 0.02, max_steps: int = 10
    ) -> tuple[float, list[dict]]:
        """Bisection on the strength-reduction factor."""
        trace: list[dict] = []
        u = None
        # ensure the lower bound is stable, the upper unstable
        res_lo = self.solve(lo, u)
        trace.append({"fsr": lo, "stable": res_lo.converged,
                      "max_yield": res_lo.max_yield,
                      "max_disp": res_lo.max_disp})
        if not res_lo.converged:
            return lo, trace
        u = None
        for _ in range(max_steps):
            mid = 0.5 * (lo + hi)
            res = self.solve(mid, u)
            trace.append({"fsr": mid, "stable": res.converged,
                          "max_yield": res.max_yield,
                          "max_disp": res.max_disp})
            if res.converged:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi), trace
