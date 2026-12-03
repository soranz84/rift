# rift

Plane-strain finite-element **strength reduction method** (SRM, also called SSR) for
slope stability, in pure NumPy/SciPy. It was extracted from a research prototype, where
it served as the certification tier after a limit-equilibrium (Morgenstern–Price) design search.

## What it does

- Bilinear quadrilateral (Q4) elements, plane strain, 2×2 Gauss integration
  (`QuadMesh` for a rectangular grid, `TerrainMesh` for columns that follow the ground surface).
- Mohr–Coulomb with non-associated flow (dilation angle ψ), integrated with a
  viscoplastic (Perzyna) return algorithm. The elastic stiffness is assembled and
  factorised once, so each iteration costs a single triangular solve.
- Strength reduction: `c/F` and `tan φ/F`, with bisection on `F`. A trial factor is
  stable when the viscoplastic iteration converges inside the yield surface.
- `rift.interface`: embedded soil-nail bars whose axial DOFs are coupled to the soil
  through an elastic–plastic bond-slip interface that is capped at the bond capacity `q_max`.
- `rift.fem_exc`: a variant of the solver for a braced excavation with a structural wall.

## Install

```bash
pip install -e .[test]
python -m pytest tests -q
```

## Example: Griffiths & Lane (1999), Example 1

The case is a 10 m high 2:1 slope with c = 10 kPa, φ = 20°, γ = 20 kN/m³ and D = 1.

```bash
python examples/griffiths_lane_ex1.py --out griffiths_lane_ex1.json
```

Recorded results:

| mesh | FS | wall time |
|---|---|---|
| 40×20 | 1.444 | 7.5 s |
| 80×40 | 1.406 | 40 s |
| 160×80 | 1.394 | 81 s |

On the finest mesh the result is +1.0 % against the Bishop–Morgenstern chart value
(1.380) and −0.4 % against the published finite-element value (≈1.4).

## Minimal use

```python
import numpy as np
from rift import QuadMesh, QuadField, SoilModel, SSRAnalysis

h, run = 10.0, 20.0
mesh = QuadMesh(0.0, run, 0.0, h, nx=80, ny=40)
face = lambda x: np.clip(h - 0.5 * np.asarray(x), 0.0, h)
active = mesh.centroids[:, 1] < face(mesh.centroids[:, 0]) - 1e-9
soil = SoilModel(E=1e5, nu=0.3, c=10.0, phi=20.0, psi=0.0, gamma=20.0)
ana = SSRAnalysis(mesh, QuadField(mesh), soil, active,
                  vp_mu=2e-5, vp_max_iter=800, vp_tol=3e-3, height_scale=h)
fs, trace = ana.factor_of_safety(lo=0.6, hi=2.2, tol=0.02, max_steps=7)
```

## Agent skill

`skills/rift/SKILL.md` tells an AI agent when and how to use rift: what it can
and cannot model, the workflow, and the checks to run before a factor of safety
is reported. To make it available to Claude Code, copy the folder to
`~/.claude/skills/rift/` (all projects) or `.claude/skills/rift/` (one project).

## Limitations

rift models one homogeneous Mohr–Coulomb soil. Pore pressure enters only
through a pore-pressure ratio `ru`. There are no layers, water tables, external
loads or staged construction yet.

## Reference

Griffiths, D. V., & Lane, P. A. (1999). Slope stability analysis by finite elements.
*Géotechnique*, 49(3), 387–403.

## Status

This is research code. It is not a certified design tool.
