"""Geometry of bonded nail elements embedded in the continuum mesh (stage 1).

The nails are represented as one-dimensional elastic bars that are *not* tied to the soil
mesh: each bar carries its own axial degrees of freedom, and it exchanges shear with the
surrounding soil through a bond-slip interface sampled at the bar's nodes.  This module
builds only the geometry and the bookkeeping — the nodes of each bar, the element that
hosts each node, the shape functions there, the unit tangent, the axial stiffness and the
bond capacity per unit length.  Assembly and the bond plasticity come next.

Why not conform the mesh to the nails: the mesh is a structured terrain-following grid, and
rows sit at 5-15 degrees, so conforming would mean remeshing for every design in the loop.
Embedding the bar (the standard "bolt" element) keeps one mesh for every design and is what
lets the bar carry an axial force instead of an isotropic cohesion smeared over a band.

The mesh is a :class:`~rift.fem.TerrainMesh`: columns at fixed x, each column stacked
linearly between the base and the ground surface.  That structure gives the local
coordinates in closed form, so no Newton iteration is needed to find the host element.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fem import TerrainMesh


@dataclass
class NailBar:
    """One nail row, discretised into segments with one axial dof per node."""

    name: str
    nodes: np.ndarray        # (n+1, 2) coordinates along the bar
    tangent: np.ndarray      # (n+1, 2) unit vector pointing from head to tip
    host: np.ndarray         # (n+1,) element index containing each node
    N: np.ndarray            # (n+1, 4) shape functions at each node in its host
    soil_dofs: np.ndarray    # (n+1, 8) soil dofs of the host element
    trib: np.ndarray         # (n+1,) tributary length for the bond springs, m
    seg_len: np.ndarray      # (n,) segment lengths
    EA: float                # axial stiffness, kN
    q_max: float             # bond capacity per unit length, kN/m
    dof: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]


def _shape(eta_xi: np.ndarray) -> np.ndarray:
    """Bilinear shape functions at local coordinates ``(xi, eta)`` -> (m, 4)."""
    xi = eta_xi[:, 0]
    eta = eta_xi[:, 1]
    return 0.25 * np.column_stack(
        [(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
         (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]
    )


def locate(mesh: TerrainMesh, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Host element and local coordinates for points in a structured terrain mesh.

    Returns ``(elem, xi_eta)``.  Points outside the domain raise, because a nail that leaves
    the mesh is a modelling error and not something to paper over.
    """
    points = np.atleast_2d(np.asarray(points, float))
    xs = mesh._xs
    nx, ny = mesh.nx, mesh.ny
    y_base = mesh.y_base

    if np.any(points[:, 0] < xs[0] - 1e-9) or np.any(points[:, 0] > xs[-1] + 1e-9):
        raise ValueError("nail node outside the mesh in x")
    i0 = np.clip(np.searchsorted(xs, points[:, 0], side="right") - 1, 0, nx - 1)
    fx = (points[:, 0] - xs[i0]) / (xs[i0 + 1] - xs[i0])
    surf = (1.0 - fx) * mesh.surface_y[i0] + fx * mesh.surface_y[i0 + 1]
    frac = (points[:, 1] - y_base) / (surf - y_base)
    if np.any(frac < -1e-9) or np.any(frac > 1.0 + 1e-9):
        raise ValueError("nail node outside the mesh in y")
    gy = np.clip(frac, 0.0, 1.0) * ny
    j0 = np.clip(np.floor(gy - 1e-12).astype(int), 0, ny - 1)
    fy = gy - j0

    elem = j0 * nx + i0
    xi_eta = np.column_stack([2.0 * fx - 1.0, 2.0 * fy - 1.0])
    return elem, xi_eta


def build_bar(
    mesh: TerrainMesh,
    name: str,
    head: np.ndarray,
    direction: np.ndarray,
    length: float,
    EA: float,
    q_max: float,
    max_spacing: float = 0.5,
) -> NailBar:
    """Discretise one nail into segments of at most ``max_spacing``."""
    direction = np.asarray(direction, float)
    direction = direction / np.linalg.norm(direction)
    n_seg = max(1, int(np.ceil(float(length) / max_spacing)))
    s = np.linspace(0.0, float(length), n_seg + 1)
    nodes = np.asarray(head, float)[None, :] + s[:, None] * direction[None, :]

    elem, xi_eta = locate(mesh, nodes)
    N = _shape(xi_eta)
    soil_dofs = mesh.dofs()[elem]

    seg_len = np.diff(s)
    trib = np.empty(nodes.shape[0])
    trib[0] = 0.5 * seg_len[0]
    trib[-1] = 0.5 * seg_len[-1]
    if n_seg > 1:
        trib[1:-1] = 0.5 * (seg_len[:-1] + seg_len[1:])

    tangent = np.tile(direction, (nodes.shape[0], 1))
    return NailBar(
        name=name, nodes=nodes, tangent=tangent, host=elem, N=N,
        soil_dofs=soil_dofs, trib=trib, seg_len=seg_len, EA=float(EA), q_max=float(q_max),
    )


def bar_spacing_for(mesh: TerrainMesh, cap: float = 0.5) -> float:
    """Bar node spacing for a mesh: never coarser than half an element.

    The bond springs sample the soil displacement through the shape functions of the *host
    element*, so two bar nodes that land in the same element see the same soil displacement and
    the interface cannot resolve the slip between them.  With the bar nodes coarser than the
    element the interface under-resolves and the strength-reduction solve can fail to admit a
    plastic state at a factor that is in fact stable: at 240x107 elements (h = 0.46 m) the default
    0.5 m bar spacing gave no convergence at FSR 1.70 in 8000 iterations, while 0.3 m bar spacing
    converged at 1.68 in 494.  The cap keeps the historical 0.5 m on meshes where that is already
    finer than half an element, so reported numbers are unaffected unless the mesh is refined
    past it.
    """
    h = float(np.min(np.diff(mesh._xs))) if mesh._xs.size > 1 else cap
    return float(min(cap, 0.5 * h))


def build_bars(
    mesh: TerrainMesh,
    rows,
    lengths: np.ndarray,
    EA: float,
    q_max_per_row: np.ndarray | None = None,
    max_spacing: float = 0.5,
) -> list[NailBar]:
    """Discretise every row of a case.

    ``rows`` are objects with ``name``, ``head`` and ``direction`` attributes; ``q_max_per_row`` lets each row keep
    its own bond capacity, which is what the per-row bonded length implies.
    """
    lengths = np.asarray(lengths, float)
    bars = []
    for i, row in enumerate(rows):
        q = float(q_max_per_row[i]) if q_max_per_row is not None else float("nan")
        bars.append(
            build_bar(mesh, row.name, np.asarray(row.head, float),
                      np.asarray(row.direction, float), float(lengths[i]),
                      EA=EA, q_max=q, max_spacing=max_spacing)
        )
    return bars


def assign_dofs(bars: list[NailBar], n_soil_dof: int) -> int:
    """Number the axial degrees of freedom after the soil ones; returns the new total."""
    offset = int(n_soil_dof)
    for bar in bars:
        bar.dof = np.arange(offset, offset + bar.n_nodes, dtype=int)
        offset += bar.n_nodes
    return offset


# --------------------------------------------------------------------------
# stage 2: assembly of the bar and its bond springs into the soil system
# --------------------------------------------------------------------------
def bond_vectors(bar: NailBar) -> np.ndarray:
    """Length-8 vector per nail node: ``N_a * t_hat`` for the two soil components."""
    tx, ty = bar.tangent[:, 0], bar.tangent[:, 1]
    b = np.zeros((bar.n_nodes, 8))
    b[:, 0::2] = bar.N * tx[:, None]
    b[:, 1::2] = bar.N * ty[:, None]
    return b


class NailSystem:
    """Elastic bar plus bond springs, assembled on the extended degree-of-freedom set.

    The interface is elastic in this stage: the shear at a nail node is ``k_s * trib * slip``
    with ``slip = (N u_e).t_hat - u_nail``.  Plasticity against the bond capacity ``q_max``
    is added in the next stage, as a local return mapping that leaves this stiffness
    untouched --- which is why the matrix is assembled and factorised once.

    ``k_s`` is a stiffness per unit length of bar, capped at a multiple of the local soil
    stiffness.  A numerically rigid interface would make the slip vanish and the solve
    ill-conditioned, without adding anything physical: the bond capacity is what limits the
    nail, not the elastic stiffness.
    """

    def __init__(self, bars: list[NailBar], n_soil_dof: int, k_s: float) -> None:
        self.bars = bars
        self.n_soil_dof = int(n_soil_dof)
        self.k_s = float(k_s)
        self.n_dof = assign_dofs(bars, self.n_soil_dof)
        self.vecs = [bond_vectors(b) for b in bars]
        self.K = self._assemble()

    def _assemble(self):
        from scipy.sparse import coo_matrix

        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []

        def add(i, j, v):
            rows.append(np.ravel(np.asarray(i, dtype=int)))
            cols.append(np.ravel(np.asarray(j, dtype=int)))
            vals.append(np.ravel(np.asarray(v, dtype=float)))

        for bar, b in zip(self.bars, self.vecs):
            s = bar.dof
            k = bar.EA / bar.seg_len
            add(s[:-1], s[:-1], k)
            add(s[1:], s[1:], k)
            add(s[:-1], s[1:], -k)
            add(s[1:], s[:-1], -k)
            for m in range(bar.n_nodes):
                sd = bar.soil_dofs[m]
                bn = b[m]
                kn = self.k_s * bar.trib[m]
                add(np.full(1, s[m]), np.full(1, s[m]), kn)
                add(np.full(8, s[m]), sd, -kn * bn)
                add(sd, np.full(8, s[m]), -kn * bn)
                add(np.repeat(sd, 8), np.tile(sd, 8), kn * np.outer(bn, bn))

        rows_a = np.concatenate(rows)
        cols_a = np.concatenate(cols)
        vals_a = np.concatenate(vals)
        return coo_matrix(
            (vals_a, (rows_a, cols_a)), shape=(self.n_dof, self.n_dof)
        ).tocsr()

    # -- forces ---------------------------------------------------------
    def internal_forces(self, u: np.ndarray) -> np.ndarray:
        """Elastic nail and bond internal forces on the extended dof set."""
        return self.K @ np.asarray(u, float)

    def nail_axial_force(self, u: np.ndarray) -> list[np.ndarray]:
        """Axial force in each segment of each bar, tension positive (kN)."""
        out = []
        for bar in self.bars:
            du = np.diff(u[bar.dof])
            out.append(bar.EA * du / bar.seg_len)
        return out

    def slip(self, u: np.ndarray) -> list[np.ndarray]:
        """Relative axial displacement (soil minus nail) at each nail node, m."""
        out = []
        for bar, b in zip(self.bars, self.vecs):
            soil = np.einsum("mn,mn->m", b, u[bar.soil_dofs])
            out.append(soil - u[bar.dof])
        return out


# --------------------------------------------------------------------------
# stage 3: bond plasticity
# --------------------------------------------------------------------------
class BondState:
    """Plastic slip at every nail node, one array per bar."""

    def __init__(self, bars: list[NailBar]) -> None:
        self.s_vp = [np.zeros(b.n_nodes) for b in bars]

    def copy(self) -> "BondState":
        out = BondState([])
        out.s_vp = [s.copy() for s in self.s_vp]
        return out


def bond_shear(system: "NailSystem", u: np.ndarray, state: BondState) -> list[np.ndarray]:
    """Shear per unit length at each nail node: ``k_s * (slip - plastic slip)``, kN/m."""
    out = []
    for bar, b, s_vp in zip(system.bars, system.vecs, state.s_vp):
        soil = np.einsum("mn,mn->m", b, u[bar.soil_dofs])
        slip = soil - u[bar.dof]
        out.append(system.k_s * (slip - s_vp))
    return out


def plastic_correction(
    system: "NailSystem", state: BondState
) -> np.ndarray:
    """Internal-force correction from the plastic slip, on the extended dof set.

    The assembled stiffness is elastic, so the plastic slip enters as an extra force: the
    bond force is ``k_s (slip - s_vp)`` instead of ``k_s slip``, which is the elastic force
    plus ``k_s s_vp`` acting along the same coupling vectors.
    """
    f = np.zeros(system.n_dof)
    for bar, b, s_vp in zip(system.bars, system.vecs, state.s_vp):
        p = system.k_s * s_vp * bar.trib          # nodal force, kN
        # on the nail: the plastic slip reduces the resistance, so it acts backwards
        np.add.at(f, bar.dof, -p)
        # on the soil: the same force, distributed by the shape functions
        np.add.at(f, bar.soil_dofs.ravel(), (p[:, None] * b).ravel())
    return f


def advance_bond(
    system: "NailSystem",
    u: np.ndarray,
    state: BondState,
    mu: float,
) -> tuple[list[np.ndarray], float]:
    """One viscoplastic increment of the bond; returns the shear and the worst excess."""
    shear = bond_shear(system, u, state)
    worst = 0.0
    for bar, p, s_vp in zip(system.bars, shear, state.s_vp):
        excess = np.maximum(0.0, np.abs(p) - bar.q_max)
        if excess.any():
            s_vp += mu * excess * np.sign(p)
            worst = max(worst, float(np.max(excess)))
    return shear, worst
