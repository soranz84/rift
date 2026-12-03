"""Figures: the model (input) and the failure mechanism (result)."""
from __future__ import annotations

import numpy as np


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _tri(mesh):
    import matplotlib.tri as mtri
    e = mesh.elements
    tris = np.vstack([e[:, [0, 1, 2]], e[:, [0, 2, 3]]])
    return mtri.Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], tris)


def _frame(ax, model, title):
    S = model.surface
    ax.plot(S[:, 0], S[:, 1], color="0.15", lw=1.4)
    ax.plot([S[0, 0], S[-1, 0]], [model.base_y] * 2, color="0.15", lw=1.4)
    ax.plot([S[0, 0]] * 2, [model.base_y, S[0, 1]], color="0.15", lw=1.4)
    ax.plot([S[-1, 0]] * 2, [model.base_y, S[-1, 1]], color="0.15", lw=1.4)
    for n in model.nails:
        ax.plot([n.head[0], n.tip[0]], [n.head[1], n.tip[1]], color="#b5472f", lw=2)
        ax.annotate(n.name, n.head, textcoords="offset points", xytext=(4, 4), fontsize=7,
                    color="#b5472f")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=9, loc="left")


def model_figure(model, path: str) -> str:
    plt = _mpl()
    nx, ny = model.data["analysis"]["meshes"][0]
    mesh = _mesh_only(model, nx, ny)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.triplot(_tri(mesh), color="0.85", lw=0.3)
    m = model.material
    txt = (f"{m['name']}: γ = {m['unit_weight']:g} kN/m³, c' = {m['cohesion']:g} kPa, "
           f"φ' = {m['friction_angle']:g}°, ψ = {m['dilation_angle']:g}°, E = {m['youngs_modulus']:g} kPa, "
           f"ν = {m['poisson_ratio']:g}" + (f", ru = {model.ru:g}" if model.ru else ""))
    _frame(ax, model, (model.data.get("title") or "rift model") + f"  (first mesh {nx}×{ny})")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.01, txt, fontsize=7)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _mesh_only(model, nx, ny):
    from .fem import TerrainMesh
    S = model.surface
    return TerrainMesh(float(S[0, 0]), float(S[-1, 0]), model.base_y, int(nx), int(ny),
                       model.surface_fn())


def result_figure(model, result: dict, state, path: str) -> str:
    plt = _mpl()
    mesh, u = state if state else (None, None)
    fig, ax = plt.subplots(figsize=(8, 4))
    if mesh is not None and u is not None:
        mag = np.hypot(u[0::2], u[1::2])
        cs = ax.tricontourf(_tri(mesh), mag, levels=20, cmap="viridis")
        fig.colorbar(cs, ax=ax, shrink=0.8,
                     label="|u(first unstable) - u(last stable)| (m)\nfailure mechanism")
    fs = result.get("factor_of_safety")
    head = f"FS = {fs:.3f} ± {result['accuracy']:.3f}" if fs is not None else f"status: {result['status']}"
    _frame(ax, model, f"{model.data.get('title') or 'rift'}\n{head}, mesh "
                      f"{result['meshes'][-1]['mesh'][0]}×{result['meshes'][-1]['mesh'][1]}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)
