---
name: rift
description: Compute the factor of safety of a 2D slope with the finite-element strength reduction method (SRM / SSR) using rift (plane strain, Mohr-Coulomb, viscoplastic, Python/NumPy/SciPy), optionally with embedded soil nails. Use when the user asks for a finite-element slope stability check, a strength reduction factor (SRF), an FE check of a limit-equilibrium result, or wants to set up, run or explain a rift analysis. Covers building the mesh, running the bisection, reading the trace, mesh convergence and reporting limitations honestly.
---

# rift: finite-element strength reduction for agents

rift computes the factor of safety of a plane-strain slope by reducing `c` and
`tan φ` by a factor `F` until the viscoplastic Mohr–Coulomb solution can no longer
reach equilibrium inside the yield surface. It is a Python library (no CLI):
you write a short script, run it, and report the result.

rift is research code under verification. It does not replace qualified
engineering judgement or independent review. Say this whenever you give a factor
of safety that may be used for a decision.

## Install

```bash
pip install git+https://github.com/soranz84/rift
python -m pytest tests -q        # in a clone: verification tests
```

## What rift can and cannot model (check before you start)

Supported:
- One homogeneous Mohr–Coulomb soil: `SoilModel(E, nu, c, phi, psi, gamma, ru)`
  (kPa, degrees, kN/m³). Non-associated flow with dilation angle `psi`.
- Pore pressure only as a pore-pressure ratio `ru` (u = ru·γ·depth below the surface).
- Any single-valued ground surface `y = f(x)` (`TerrainMesh`), or a rectangular
  grid with elements switched off above the surface (`QuadMesh` + `active` mask).
- Fixed base, vertical rollers on both sides.
- Soil nails as embedded bars with an elastic–plastic bond (`rift.interface`).

Not supported: several soil layers, a phreatic surface or piezometric line,
seepage, external loads, seismic loads, staged construction, structural
elements other than nails. If the problem needs any of these, **say so and do
not approximate it** (for example, do not replace a water table by an `ru`
value unless the user asks for exactly that and you state it).

Never invent soil data or geometry. If a value is missing, ask. Young's
modulus and Poisson's ratio barely affect the SRF but must still be stated.

## Workflow

```python
import numpy as np
from rift import TerrainMesh, QuadField, SoilModel, SSRAnalysis

H = 10.0                                   # slope height, m
def surface(x):                            # 2:1 slope, crest at x = 10, toe at x = 30
    x = np.asarray(x, float)
    return np.clip(H + 10.0 - 0.5 * (x - 10.0), 10.0, H + 10.0)

mesh = TerrainMesh(x0=0.0, x1=50.0, y_base=0.0, nx=100, ny=40, surface=surface)
soil = SoilModel(E=1e5, nu=0.3, c=10.0, phi=20.0, psi=0.0, gamma=20.0)
active = np.ones(mesh.n_elements, bool)    # TerrainMesh: every element is soil
ana = SSRAnalysis(mesh, QuadField(mesh), soil, active,
                  vp_mu=2e-5, vp_max_iter=800, vp_tol=3e-3, height_scale=H)
fs, trace = ana.factor_of_safety(lo=0.5, hi=3.0, tol=0.01, max_steps=10)
```

1. **Geometry.** Put the lateral boundaries at least ~1.5 H beyond crest and toe
   and the base at least ~1 H below the toe, unless the problem fixes them
   (a base at the toe elevation, as in Griffiths & Lane Example 1, is a
   different problem and gives a different factor of safety).
2. **Bracket.** `lo` must be stable and `hi` unstable (next section).
3. **Mesh convergence.** Run at least two meshes (for example `nx, ny` and
   `2nx, 2ny`). Report the finest value and the spread. Coarse Q4 meshes
   over-predict the factor of safety (Griffiths & Lane: 1.444 at 40×20, 1.394 at 160×80).
4. **Bisection tolerance.** The answer is the midpoint of the last bracket and
   is accurate to ±tol/2. Report it with that precision (two decimals for tol = 0.01).

## Checks before you report a number

- `trace[0]["stable"]` must be `True`. If it is `False`, the slope is already
  unstable at `lo` and the returned value is **`lo`, not a factor of safety**.
  Lower `lo` and run again.
- At least one entry in `trace` must be unstable (`"stable": False`). If every
  step was stable, the factor of safety is at or above `hi`. Raise `hi` and run again.
- `max_disp` grows with `F` and rises sharply on unstable steps well above the
  answer. Near the answer the difference is small, so stability there depends on
  the iteration budget: rerun with a larger `vp_max_iter` (for example 2×) and
  check that the factor of safety does not change by more than `tol`.
- State: method (FE-SRM, Q4 plane strain, viscoplastic Mohr–Coulomb), mesh,
  `psi`, tolerance, mesh-convergence spread, and every limitation from the
  section above that applies.
- If a limit-equilibrium result is available (for example from brink), compare.
  For a homogeneous slope with `psi = 0`, FE-SRM and Bishop/Spencer usually agree
  within a few per cent. A larger gap needs an explanation before you report.

## Soil nails

```python
from rift.interface import build_bars
bars = build_bars(mesh, rows, lengths, EA=..., q_max_per_row=...)   # rows: objects with name, head, direction
ana = SSRAnalysis(mesh, QuadField(mesh), soil, active, nails=bars, bond_stiffness=1e5, ...)
```

`q_max` is the bond capacity per metre (kN/m), already divided by the horizontal
spacing for a plane-strain model. State the spacing and how you converted it.
The bar's own tensile capacity is not limited inside the FE model: check it separately.

## Reference

Griffiths, D. V., & Lane, P. A. (1999). Slope stability analysis by finite
elements. *Géotechnique*, 49(3), 387–403.
