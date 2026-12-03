"""Run a validated :class:`rift.model.Model` and return a JSON-ready result:
status, factor of safety per mesh with its bisection bracket and trace,
nail forces, settings, warnings and the limitations that apply."""
from __future__ import annotations

import math
import time

import numpy as np

from . import __version__
from .fem import QuadField, SoilModel, SSRAnalysis, TerrainMesh

LIMITATIONS = [
    "one homogeneous Mohr-Coulomb soil; no layers",
    "pore pressure only by the ratio ru; no water table or seepage",
    "no external or seismic loads; gravity only, single stage (no excavation sequence)",
    "fixed base and vertical rollers on both sides",
    "nail tensile capacity is checked after the analysis, not enforced in the FE model",
]


def auto_viscoplastic_step(E: float, nu: float, phi_deg: float) -> float:
    """Half the stability limit of explicit viscoplasticity for Mohr-Coulomb
    (Smith & Griffiths, Programming the Finite Element Method):
    dt_crit = 4 (1 + nu)(1 - 2 nu) / (E (1 - 2 nu + sin^2 phi))."""
    s = math.sin(math.radians(phi_deg))
    return 0.5 * 4.0 * (1.0 + nu) * (1.0 - 2.0 * nu) / (E * (1.0 - 2.0 * nu + s * s))


def _soil(model) -> SoilModel:
    m = model.material
    return SoilModel(E=float(m["youngs_modulus"]), nu=float(m["poisson_ratio"]),
                     c=float(m["cohesion"]), phi=float(m["friction_angle"]),
                     psi=float(m["dilation_angle"]), gamma=float(m["unit_weight"]), ru=model.ru)


def build(model, nx: int, ny: int):
    """Mesh and analysis object for one mesh size."""
    S = model.surface
    mesh = TerrainMesh(x0=float(S[0, 0]), x1=float(S[-1, 0]), y_base=model.base_y,
                       nx=int(nx), ny=int(ny), surface=model.surface_fn())
    soil = _soil(model)
    sol = model.data["analysis"]["solver"]
    mu = sol["viscoplastic_step"]
    if mu == "auto":
        mu = auto_viscoplastic_step(soil.E, soil.nu, soil.phi)
    bars = None
    if model.nails:
        from .interface import bar_spacing_for, build_bar
        h = bar_spacing_for(mesh)
        # plane strain: per metre of slope width = per nail / out-of-plane spacing
        bars = [build_bar(mesh, n.name, np.array(n.head), np.array(n.direction), n.length,
                          EA=n.EA / n.spacing, q_max=n.bond_strength / n.spacing, max_spacing=h)
                for n in model.nails]
    bbar = sol.get("element", "q4_bbar") == "q4_bbar"
    ts = model.material.get("tensile_strength")
    ana = SSRAnalysis(mesh, QuadField(mesh, bbar=bbar), soil, np.ones(mesh.n_elements, bool),
                      tensile_strength=None if ts is None else float(ts),
                      vp_mu=float(mu), vp_max_iter=int(sol["max_iterations"]),
                      vp_tol=float(sol["tolerance"]),
                      disp_limit_frac=float(sol["displacement_limit"]),
                      height_scale=max(model.height, 1.0), nails=bars,
                      bond_stiffness=float(sol["bond_stiffness"]))
    return mesh, ana, float(mu)


def _step(ana, f: float) -> dict:
    r = ana.solve(f)
    return {"srf": round(f, 6), "stable": bool(r.converged), "iterations": int(r.iterations),
            "max_yield": float(r.max_yield), "max_displacement": float(r.max_disp)}


def bisect(ana, lower: float, upper: float, tol: float, max_steps: int) -> dict:
    """Bisection with an explicit bracket.  Status ``ok`` only if ``lower`` is
    stable and ``upper`` unstable; otherwise no factor of safety is given."""
    trace = [_step(ana, lower)]
    if not trace[-1]["stable"]:
        return {"status": "unstable_at_lower_bound", "factor_of_safety": None,
                "bracket": [None, lower], "trace": trace}
    trace.append(_step(ana, upper))
    if trace[-1]["stable"]:
        return {"status": "stable_at_upper_bound", "factor_of_safety": None,
                "bracket": [upper, None], "trace": trace}
    lo, hi = lower, upper
    for _ in range(max_steps):
        if hi - lo < tol:
            break
        mid = 0.5 * (lo + hi)
        trace.append(_step(ana, mid))
        if trace[-1]["stable"]:
            lo = mid
        else:
            hi = mid
    status = "ok" if hi - lo < tol else "tolerance_not_reached"
    return {"status": status, "factor_of_safety": 0.5 * (lo + hi), "bracket": [lo, hi], "trace": trace}


def _nail_forces(model, ana) -> list[dict]:
    """Largest axial force per nail at the current (last solved) state, kN per nail."""
    out = []
    if not model.nails or ana.u_last is None:
        return out
    forces = ana.nail_system.nail_axial_force(ana.u_last)
    for n, f in zip(model.nails, forces):
        t = float(np.max(f)) * n.spacing if f.size else 0.0
        rec = {"name": n.name, "max_axial_force": round(t, 3), "tensile_capacity": n.tensile_capacity}
        if n.tensile_capacity:
            rec["utilisation"] = round(t / n.tensile_capacity, 4)
        out.append(rec)
    return out


def run(model, keep_state: bool = False) -> dict:
    a = model.data["analysis"]
    srf = a["srf"]
    warnings = list(model.warnings)
    meshes, state = [], None
    for nx, ny in a["meshes"]:
        t0 = time.time()
        mesh, ana, mu = build(model, nx, ny)
        b = bisect(ana, float(srf["lower"]), float(srf["upper"]), float(srf["tolerance"]),
                   int(srf["max_steps"]))
        rec = {"mesh": [int(nx), int(ny)], "elements": int(mesh.n_elements), **b}
        nails = []
        u_fail = None
        if b["status"] in ("ok", "tolerance_not_reached"):
            lo, hi = b["bracket"]
            ana.solve(hi)                      # first unstable factor
            u_hi = ana.u_last[: ana.n_soil_dof].copy()
            ana.solve(lo)                      # last stable factor: nail forces
            nails = _nail_forces(model, ana)
            # the mechanism is the displacement increment between the two; the total
            # displacement is dominated by the elastic settlement under gravity
            u_fail = u_hi - ana.u_last[: ana.n_soil_dof]
        rec["nails"] = nails
        rec["n_solves"] = int(ana.n_solves)
        rec["wall_time_s"] = round(time.time() - t0, 1)
        meshes.append(rec)
        state = (mesh, u_fail)
        if b["status"] == "unstable_at_lower_bound":
            warnings.append(f"mesh {nx}x{ny}: unstable already at srf.lower = {srf['lower']}; "
                            "lower it and run again")
        elif b["status"] == "stable_at_upper_bound":
            warnings.append(f"mesh {nx}x{ny}: still stable at srf.upper = {srf['upper']}; "
                            "raise it and run again")
        elif b["status"] == "tolerance_not_reached":
            warnings.append(f"mesh {nx}x{ny}: bracket {b['bracket']} wider than the tolerance "
                            "after max_steps; raise srf.max_steps")
    final = meshes[-1]
    ok = all(m["status"] == "ok" for m in meshes)
    fs_vals = [m["factor_of_safety"] for m in meshes if m["factor_of_safety"] is not None]
    spread = (max(fs_vals) - min(fs_vals)) if len(fs_vals) > 1 else None
    if spread is not None and spread > 2 * float(srf["tolerance"]) + 1e-12:
        warnings.append(f"the factor of safety changes by {spread:.3f} between meshes (more than twice "
                        "the bisection tolerance): refine the mesh further before relying on it")
    if len(a["meshes"]) < 2:
        warnings.append("only one mesh analysed: mesh convergence is not checked")
    for m in final["nails"]:
        if m.get("utilisation", 0) > 1:
            warnings.append(f"nail '{m['name']}': axial force {m['max_axial_force']} kN exceeds the "
                            f"tensile capacity {m['tensile_capacity']} kN at the last stable factor; the "
                            "FE model does not limit it, so the factor of safety is unconservative")
    fs = final["factor_of_safety"]
    res = {
        "rift_version": __version__,
        "status": "ok" if ok else "not_bracketed",
        "title": model.data.get("title"),
        "input": {"file": model.source, "sha256": model.sha256},
        "method": "finite-element strength reduction: plane strain, Q4 2x2 Gauss "
                  + ("with mean-dilatation B-bar" if a["solver"]["element"] == "q4_bbar" else "fully integrated")
                  + ", viscoplastic Mohr-Coulomb with tension cutoff at the apex, effective stress, "
                  "bisection on c/F and tan(phi)/F",
        "factor_of_safety": None if fs is None else round(fs, 4),
        "accuracy": None if fs is None else round(0.5 * (final["bracket"][1] - final["bracket"][0]), 4),
        "bracket": final["bracket"],
        "mesh_spread": None if spread is None else round(spread, 4),
        "meshes": meshes,
        "nails": final["nails"],
        "settings": {"viscoplastic_step": mu, **a["solver"], **a["srf"]},
        "warnings": warnings,
        "limitations": LIMITATIONS,
    }
    res["settings"]["viscoplastic_step"] = mu
    if keep_state:
        res["_state"] = state
    return res
