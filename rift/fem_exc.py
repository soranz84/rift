"""Finite-element strength reduction for a braced excavation (Case B).

This is the evaluator for the case in which limit equilibrium is not admissible:
a retained excavation with a structural wall and strut levels.  It is a separate
solver from :mod:`rift.fem` because three things differ, and shoehorning them into
the slope solver would have put the verified slope code at risk:

* **several materials** - the wall is elastic and much stiffer than the soil, so
  ``c``, ``phi``, ``psi``, ``gamma``, ``E`` and ``nu`` become per-element arrays
  and the strain-displacement-to-stress operator differs per element;
* **strut supports** - each strut is a linear spring on the horizontal degree of
  freedom of the wall node at its elevation (a half-model, so the spring closes
  onto the symmetry plane);
* **an excavated block** - elements inside the excavation are removed, and the
  nodes that then belong to no element are fixed rather than left with a token
  stiffness, which is what produced absurd displacements in the first attempt.

Everything else follows the verified slope solver: plane strain Q4 elements, 2x2
Gauss integration, a linear elastic stiffness factorised once, and a viscoplastic
(Perzyna) return algorithm in pseudo-time.  Strength reduction divides the soil's
``c`` and ``tan(phi)`` by the trial factor and leaves the wall and struts elastic;
the factor of safety is the largest trial factor at which the viscoplastic
iteration reaches a state inside the yield surface.

Conventions: x across the excavation (symmetry plane at x = 0), y up, tension
positive, gravity in -y, all lengths in metres, stresses in kPa.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .fem import QuadField, _shape_functions, plane_strain_D


@dataclass
class Props:
    """Elastic and Mohr-Coulomb properties of one material."""

    E: float  # kPa
    nu: float
    c: float  # kPa
    phi: float  # degrees
    psi: float  # degrees
    gamma: float  # kN/m3

    @property
    def tan_phi(self) -> float:
        return float(np.tan(np.radians(self.phi)))

    @property
    def tan_psi(self) -> float:
        return float(np.tan(np.radians(self.psi)))


@dataclass
class ExcavationGeometry:
    """Half-model of a symmetric braced excavation."""

    half_width: float = 10.0  # excavation half-width, m
    depth: float = 12.0  # excavation depth, m
    wall_thickness: float = 1.0  # modelled wall thickness, m
    domain_width: float = 50.0  # model width from the symmetry plane, m
    domain_depth: float = 40.0  # model depth below ground, m
    dx: float = 1.0
    dy: float = 1.0

    def __post_init__(self) -> None:
        # The wall must sit on a node line and the excavation base on an element
        # edge, otherwise the strut supports and the wall column are not found.
        for name, value, step in (
            ("half_width", self.half_width, self.dx),
            ("domain_width", self.domain_width, self.dx),
            ("depth", self.depth, self.dy),
            ("domain_depth", self.domain_depth, self.dy),
        ):
            q = value / step
            if abs(q - round(q)) > 1e-9:
                raise ValueError(
                    f"{name}={value} is not a multiple of the element size {step}; "
                    "the mesh must resolve the wall and the excavation base"
                )

    @property
    def nx(self) -> int:
        return int(round(self.domain_width / self.dx))

    @property
    def ny(self) -> int:
        return int(round(self.domain_depth / self.dy))


@dataclass
class Design:
    """Design vector: wall embedment, berm dimensions, strut elevations."""

    embedment: float  # wall toe depth below the excavation base, m
    z1: float  # upper strut depth below ground, m
    z2: float  # lower strut depth below ground, m
    berm_h: float = 0.0  # earth berm height above the excavation base, m
    berm_w: float = 0.0  # earth berm width, m

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.embedment, self.z1, self.z2, self.berm_h, self.berm_w], dtype=float
        )


class ExcavationSSR:
    """Viscoplastic Mohr-Coulomb model of a braced excavation with SSR."""

    def __init__(
        self,
        geom: ExcavationGeometry,
        soil: Props,
        wall: Props,
        strut_stiffness: float = 1.0e5,  # kN/m per metre of wall, per strut level
        initial_design: "Design | None" = None,
        soil_layers: list[tuple[float, Props]] | None = None,
        vp_mu: float = 2.0e-5,
        vp_max_iter: int = 400,
        vp_tol: float = 2.0e-3,
        disp_limit: float = 0.60,
    ) -> None:
        self.geom = geom
        self.soil = soil
        self.soil_layers = soil_layers
        self.wall = wall
        self.k_strut = strut_stiffness
        self.vp_mu = vp_mu
        self.vp_max_iter = vp_max_iter
        self.vp_tol = vp_tol
        self.disp_limit = disp_limit
        self.n_solves = 0
        if initial_design is None:
            initial_design = Design(6.0, 2.0, 7.0)
        self._design_z1, self._design_z2 = initial_design.z1, initial_design.z2
        self._build_mesh()
        self._material_arrays(initial_design.embedment, initial_design.z1, initial_design.z2)
        self._assemble()

    # -- mesh ------------------------------------------------------------
    def _build_mesh(self) -> None:
        g = self.geom
        xs = np.linspace(0.0, g.domain_width, g.nx + 1)
        ys = np.linspace(-g.domain_depth, 0.0, g.ny + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        self.nodes = np.column_stack([gx.ravel(), gy.ravel()])
        self.n_nodes = self.nodes.shape[0]
        self.n_dof = 2 * self.n_nodes

        conn = np.empty((g.nx * g.ny, 4), dtype=int)
        k = 0
        nid = lambda i, j: j * (g.nx + 1) + i  # noqa: E731
        for j in range(g.ny):
            for i in range(g.nx):
                conn[k] = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                k += 1
        self.elements = conn
        self.n_elements = conn.shape[0]
        self.centroids = self.nodes[conn].mean(axis=1)

        cx, cy = self.centroids[:, 0], self.centroids[:, 1]
        self._cx, self._cy = cx, cy
        # excavation block removed (x < half_width and above the base); a berm may
        # be left against the wall, in which case those elements are soil
        self._berm_h, self._berm_w = 0.0, 0.0
        self.update_active(0.0, 0.0)
        # Wall: the single element column immediately behind the excavation face.
        # The face is a node line, so the wall is the column whose left edge is
        # the face; its thickness is one element (documented as such).
        self.wall_thickness_effective = g.dx
        self.is_wall_column = np.isclose(cx, g.half_width + g.dx / 2.0)

        self.field = QuadField(self)
        # orphan nodes: belong to no active element
        used = np.zeros(self.n_nodes, dtype=bool)
        used[self.elements[self.active].ravel()] = True
        self.orphan = ~used

    def update_active(self, berm_h: float, berm_w: float) -> None:
        """Recompute the excavated set for a given berm, and the orphan nodes."""
        g = self.geom
        self._berm_h, self._berm_w = berm_h, berm_w
        in_exc = (self._cx < g.half_width) & (self._cy > -g.depth)
        in_berm = (
            (self._cx >= g.half_width - berm_w - 1e-9)
            & (self._cy <= -g.depth + berm_h + 1e-9)
        )
        self.active = ~(in_exc & ~in_berm)
        used = np.zeros(self.n_nodes, dtype=bool)
        used[self.elements[self.active].ravel()] = True
        self.orphan = ~used
        self._dofs_cache_ok = False

    def dofs(self) -> np.ndarray:
        if getattr(self, "_dofs", None) is None:
            conn = self.elements
            d = np.empty((self.n_elements, 8), dtype=int)
            d[:, 0::2] = 2 * conn
            d[:, 1::2] = 2 * conn + 1
            self._dofs = d
        return self._dofs

    # -- assembly --------------------------------------------------------
    def _material_arrays(self, embedment: float, z1: float, z2: float) -> None:
        """Per-element material selection for a given design.

        The soil may be layered (``soil_layers`` = list of (top elevation, props),
        ordered from the surface downwards); the wall occupies the element column
        behind the face down to the toe.
        """
        g = self.geom
        toe = -(g.depth + embedment)
        self.wall_mask = self.is_wall_column & (self.centroids[:, 1] >= toe - 1e-9)
        layers = self.soil_layers or [(1e9, self.soil)]
        y = self.centroids[:, 1]
        idx = np.zeros(self.n_elements, dtype=int)
        remaining = np.ones(self.n_elements, dtype=bool)
        for k, (top, _) in enumerate(layers):
            sel = remaining & (y <= top + 1e-9)
            idx[sel] = k
            remaining &= ~sel
        c = np.array([p.c for _, p in layers])[idx]
        phi = np.array([p.phi for _, p in layers])[idx]
        psi = np.array([p.psi for _, p in layers])[idx]
        gam = np.array([p.gamma for _, p in layers])[idx]
        E = np.array([p.E for _, p in layers])[idx]
        nu = np.array([p.nu for _, p in layers])[idx]
        self.c_el = np.where(self.wall_mask, self.wall.c, c)
        self.phi_el = np.where(self.wall_mask, self.wall.phi, phi)
        self.psi_el = np.where(self.wall_mask, self.wall.psi, psi)
        self.gamma_el = np.where(self.wall_mask, self.wall.gamma, gam)
        self.E_el = np.where(self.wall_mask, self.wall.E, E)
        self.nu_el = np.where(self.wall_mask, self.wall.nu, nu)

    def _assemble(self) -> None:
        """Assemble the elastic stiffness (one material set) and gravity loads.

        The stiffness depends on the design through the wall extent, so it is
        rebuilt whenever the design changes; with a few thousand elements this
        costs milliseconds and is cheaper than maintaining a cache.
        """
        B = self.field.B
        w = self.field.weight
        nel = B.shape[0]
        D = np.array(
            [plane_strain_D(self.E_el[i], self.nu_el[i]) for i in range(nel)]
        )  # (nel, 3, 3)
        DB = np.einsum("e i j,e g j k -> e g i k", D, B)
        Ke = np.einsum("e g i k,e g i j,e g -> e k j", B, DB, w)

        scale = np.where(self.active, 1.0, 0.0)
        Ke = Ke * scale[:, None, None]
        dofs = self.dofs()
        rows = np.repeat(dofs, 8, axis=1).ravel()
        cols = np.tile(dofs, (1, 8)).ravel()
        K = coo_matrix((Ke.ravel(), (rows, cols)), shape=(self.n_dof,) * 2).tocsr()

        # Strut springs on the horizontal DOF of the wall nodes, distributed over
        # the two nodes bracketing the strut elevation so that the response varies
        # smoothly with the design variable instead of snapping to a node row.
        wall = self.wall_column_nodes()
        ys = self.nodes[wall, 1]
        order = np.argsort(-ys)
        wall, ys = wall[order], ys[order]
        self.strut_supports: list[list[tuple[int, float]]] = []
        for z in (self._design_z1, self._design_z2):
            target = -z
            if target >= ys[0]:
                pairs = [(int(wall[0]), 1.0)]
            elif target <= ys[-1]:
                pairs = [(int(wall[-1]), 1.0)]
            else:
                j = int(np.searchsorted(-ys, -target))
                y_hi, y_lo = ys[j - 1], ys[j]
                t = 0.0 if y_hi == y_lo else (y_hi - target) / (y_hi - y_lo)
                pairs = [(int(wall[j - 1]), 1.0 - t), (int(wall[j]), t)]
            for node, weight in pairs:
                K[2 * node, 2 * node] += self.k_strut * weight
            self.strut_supports.append(pairs)

        self.K = K.tocsr()
        self._setup_bc()
        idx = np.flatnonzero(self.free)
        self._free_idx = idx
        self._lu = splu(K[idx][:, idx].tocsc())
        self._gravity()

    def _setup_bc(self) -> None:
        xs, ys = self.nodes[:, 0], self.nodes[:, 1]
        free = np.ones(self.n_dof, dtype=bool)
        base = np.isclose(ys, -self.geom.domain_depth)
        free[2 * np.flatnonzero(base)] = False
        free[2 * np.flatnonzero(base) + 1] = False
        sym = np.isclose(xs, 0.0)
        free[2 * np.flatnonzero(sym)] = False
        right = np.isclose(xs, self.geom.domain_width)
        free[2 * np.flatnonzero(right)] = False
        # orphan nodes (inside the removed block) carry no element
        free[2 * np.flatnonzero(self.orphan)] = False
        free[2 * np.flatnonzero(self.orphan) + 1] = False
        self.free = free

    def _gravity(self) -> None:
        N = _shape_functions()[0]
        gw = np.ones(4)
        integral = np.einsum("g,g n,e g -> e n", gw, N, self.field.detJ)
        fy = -self.gamma_el[:, None] * integral * self.active[:, None]
        f = np.zeros(self.n_dof)
        np.add.at(f, self.dofs()[:, 1::2].ravel(), fy.ravel())
        self.f_ext = f

    # -- constitutive ----------------------------------------------------
    @staticmethod
    def _yield_gradient(sigma, c, tan_phi, tan_psi):
        sx, sy, txy = sigma[:, 0], sigma[:, 1], sigma[:, 2]
        p = 0.5 * (sx + sy)
        d = 0.5 * (sx - sy)
        q = np.sqrt(d * d + txy * txy)
        q_safe = np.maximum(q, 1e-9)
        F = q + p * tan_phi - c
        flow = np.empty_like(sigma)
        flow[:, 0] = d / (2.0 * q_safe) + 0.5 * tan_psi
        flow[:, 1] = -d / (2.0 * q_safe) + 0.5 * tan_psi
        flow[:, 2] = txy / q_safe
        return F, flow

    def _strains(self, u):
        return np.einsum("e g i j,e j -> e g i", self.field.B, u[self.dofs()])

    def _internal(self, sigma):
        """Internal force vector, restricted to the elements that exist.

        The removed excavation elements still share nodes with the retained soil,
        where the displacement is non-zero, so their stresses are non-zero too.
        Omitting the mask here made the internal force disagree with ``K @ u`` by
        five orders of magnitude and the viscoplastic iteration diverged on its
        first correction.
        """
        fe = np.einsum("e g i j,e g i,e g -> e j", self.field.B, sigma, self.field.weight)
        fe = fe * self.active[:, None]
        f = np.zeros(self.n_dof)
        np.add.at(f, self.dofs().ravel(), fe.ravel())
        return f

    def _solve_system(self, rhs):
        du = np.zeros(self.n_dof)
        du[self._free_idx] = self._lu.solve(rhs[self._free_idx])
        self.n_solves += 1
        return du

    # -- solve for one design and one reduction factor -------------------
    def solve(self, design: Design, fsr: float = 1.0) -> dict:
        self._design_z1, self._design_z2 = design.z1, design.z2
        self.update_active(design.berm_h, design.berm_w)
        self._material_arrays(design.embedment, design.z1, design.z2)
        self._assemble()

        c_el = np.where(self.wall_mask, self.wall.c, self.c_el / fsr)
        tan_phi = np.where(
            self.wall_mask,
            self.wall.tan_phi,
            np.tan(np.radians(self.phi_el)) / fsr,
        )
        tan_psi = np.tan(np.radians(self.psi_el))

        u = np.zeros(self.n_dof)
        u = u + self._solve_system(self.f_ext)  # elastic predictor
        eps_vp = np.zeros((self.n_elements, 4, 3))
        D = np.array(
            [plane_strain_D(self.E_el[i], self.nu_el[i]) for i in range(self.n_elements)]
        )
        max_yield = np.inf
        stress_tol = self.vp_tol * max(self.soil.c, 1.0)
        active = self.active[:, None]

        for it in range(self.vp_max_iter):
            eps = self._strains(u)
            eps_el = eps - eps_vp
            sigma = np.einsum("e i j,e g j -> e g i", D, eps_el)
            F, flow = self._yield_gradient(
                sigma.reshape(-1, 3), c_el.repeat(4), tan_phi.repeat(4), tan_psi.repeat(4)
            )
            F = F.reshape(sigma.shape[:2]) * active
            max_yield = float(np.max(F))
            self.sigma_last = sigma
            self.u_last = u
            self.eps_vp_last = eps_vp
            if max_yield <= stress_tol:
                return self._result(True, fsr, it + 1, max_yield, u)
            positive = np.maximum(F, 0.0).reshape(-1)
            eps_vp += (self.vp_mu * positive[:, None] * flow).reshape(eps_vp.shape)
            eps_el = eps - eps_vp
            sigma = np.einsum("e i j,e g j -> e g i", D, eps_el)
            residual = self.f_ext - self._internal(sigma)
            u = u + self._solve_system(residual)
            if float(np.max(np.abs(u))) > self.disp_limit:
                break
        return self._result(False, fsr, self.vp_max_iter, max_yield, u)

    def _result(self, converged, fsr, iters, max_yield, u) -> dict:
        # wall deflection profile: horizontal displacement of the wall nodes
        wall_nodes = self.strut_wall_nodes()
        ux = u[2 * wall_nodes]
        y = self.nodes[wall_nodes, 1]
        return {
            "converged": bool(converged),
            "fsr": float(fsr),
            "iterations": int(iters),
            "max_yield": float(max_yield),
            "max_disp": float(np.max(np.abs(u))),
            "wall_x": self.nodes[wall_nodes, 0].copy(),
            "wall_y": y.copy(),
            "wall_ux": ux.copy(),
            "wall_deflection": float(np.max(np.abs(ux))) if ux.size else 0.0,
            "strut_forces": self.strut_forces(u),
            "n_solves": self.n_solves,
        }

    def wall_column_nodes(self) -> np.ndarray:
        """All nodes on the wall centre line, top to bottom."""
        xs = self.nodes[:, 0]
        sel = np.isclose(xs, self.geom.half_width)
        idx = np.flatnonzero(sel)
        return idx[np.argsort(-self.nodes[idx, 1])]

    def strut_wall_nodes(self) -> np.ndarray:
        """Nodes on the excavation face of the wall, top to bottom."""
        xs, ys = self.nodes[:, 0], self.nodes[:, 1]
        sel = np.isclose(xs, self.geom.half_width) & (ys >= -self.geom.depth)
        idx = np.flatnonzero(sel)
        return idx[np.argsort(-ys[idx])]

    def strut_forces(self, u: np.ndarray) -> list[float]:
        out = []
        for pairs in self.strut_supports:
            out.append(float(-self.k_strut * sum(w * u[2 * n] for n, w in pairs)))
        return out

    # -- strength reduction ---------------------------------------------
    def factor_of_safety(
        self, design: Design, lo: float = 0.7, hi: float = 3.0, tol: float = 0.03,
        max_steps: int = 5,
    ) -> dict:
        trace = []
        res_lo = self.solve(design, lo)
        trace.append({"fsr": lo, "stable": res_lo["converged"]})
        if not res_lo["converged"]:
            return {"fs": lo, "trace": trace, "deflection": res_lo["wall_deflection"]}
        best = res_lo
        for _ in range(max_steps):
            mid = 0.5 * (lo + hi)
            res = self.solve(design, mid)
            trace.append({"fsr": mid, "stable": res["converged"],
                          "wall_deflection": res["wall_deflection"]})
            if res["converged"]:
                lo, best = mid, res
            else:
                hi = mid
            if hi - lo < tol:
                break
        return {
            "fs": 0.5 * (lo + hi),
            "trace": trace,
            "deflection": best["wall_deflection"],
            "wall_y": best["wall_y"],
            "wall_ux": best["wall_ux"],
            "strut_forces": best["strut_forces"],
            "n_solves": self.n_solves,
        }
