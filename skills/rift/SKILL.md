---
name: rift
description: Compute the factor of safety of a 2D slope by finite-element strength reduction (SRM / SSR, strength reduction factor SRF) with rift, a command-line tool that reads a YAML model and answers in JSON (plane strain, Mohr-Coulomb, optional soil nails). Use when the user asks for a finite-element slope stability check, an SRF, an FE check of a limit-equilibrium result (for example from brink), or wants to set up, validate, run or explain a rift model. Covers writing the input, mesh convergence, reading the result and reporting limitations honestly.
---

# rift: finite-element strength reduction for agents

rift reduces `c'` and `tan φ'` by a factor `F` until the viscoplastic
Mohr–Coulomb finite-element solution can no longer reach equilibrium, and
reports the largest stable `F` as the factor of safety. You write a YAML model,
`rift validate` checks it, `rift run` analyses it, and both answer in JSON.

rift is research code under verification (see `verification/` in the repository).
It does not replace qualified engineering judgement or independent review. Say
this whenever you give a factor of safety that may be used for a decision.

## Install

```bash
pip install git+https://github.com/soranz84/rift
rift --version
```

## What rift can and cannot model: check this first

Supported: one homogeneous Mohr–Coulomb soil (c', φ', γ, dilation ψ, E, ν);
pore pressure as a ratio `ru` (u = ru·γ·depth below the ground); any
single-valued ground surface y(x) over a horizontal fixed base, with vertical
rollers at both ends; soil nails (embedded bars with an elastic–plastic bond).

With a high `ru` (around 0.5) on a steep face, rift's result is not yet verified
(RS2 Problem #18: rift 1.13, RS2 0.98). Say so if you report one.

Not supported: several layers or materials, a water table or piezometric line,
seepage, external or seismic loads, tension cracks, staged construction.
`rift validate` rejects a second material and a water table. **Do not
approximate an unsupported feature** (for example, a layered slope by one
averaged soil, or a water table by an `ru`) unless the user asks for exactly
that, and then say so in the answer.

Never invent soil data or geometry. If a value is missing, ask. E and ν barely
change the factor of safety, but state what you used.

## Workflow

1. **Write the model**, starting from `examples/slope.yaml` (bare slope) or
   `examples/nailed_slope.yaml`. Keys match brink's format where they mean the
   same thing, so the same slope can be checked by limit equilibrium in brink.
2. **Validate:** `rift validate model.yaml`. On `"status": "invalid_input"` fix
   every issue (`path` says where, `hint` how) and validate again.
3. **Show the input:** `rift plot model.yaml -o model.png`, and show it to the
   user. Check that the nails point into the slope and the base is where intended.
4. **Run:** `rift run model.yaml -o result.json --figure result.png`, then read
   `result.json`. Runs take from seconds to minutes; the finest mesh dominates.
5. **Check before reporting** (next section), then report with the figure, which
   shows the failure mechanism (the displacement increment between the last
   stable and the first unstable factor).

`rift schema` prints the JSON Schema with a description of every key.
`MODEL` may be `-` to read YAML or JSON from stdin. Exit codes: 0 ok,
1 invalid input, 2 not bracketed on some mesh, 3 internal error.

From Python: `import rift.api as r; r.validate(m); r.run(m, figure="f.png")`,
where `m` is a dict, YAML text or a path. The answers are the same dicts.

## Model essentials

```yaml
rift: "0.1"
title: 2:1 slope
geometry:
  ground_surface: [[-30, 10], [0, 10], [20, 0], [45, 0]]  # left to right; ends = model sides
  base_y: -5                                              # fixed base
materials:
  soil: {unit_weight: 20, cohesion: 10, friction_angle: 22}   # psi 0, E 1e5, nu 0.3 by default
water: {ru: 0.25}                                         # optional
analysis:
  meshes: [[50, 15], [100, 30]]        # [nx, ny]; the LAST mesh is the answer
  srf: {lower: 0.5, upper: 3.0, tolerance: 0.01}
```

Domain: put the sides at least about 1.5 H beyond crest and toe and the base at
least about 1 H below the toe, unless the problem fixes them. A boundary that
is too close raises the factor of safety.

## Checks before you report a number

- `status` must be `"ok"`. Otherwise read `meshes[i].status`:
  `unstable_at_lower_bound` (lower `srf.lower`), `stable_at_upper_bound`
  (raise `srf.upper`), `tolerance_not_reached` (raise `srf.max_steps`). Never
  report a value from a mesh whose status is not `ok`.
- Report `factor_of_safety` with `accuracy` (half the final bracket), the mesh
  and the method (the result's `method` string).
- **Mesh convergence.** The factor of safety usually falls as the mesh is
  refined (coarse meshes over-predict). If `warnings` says the meshes differ
  by more than twice the tolerance, add a finer mesh and run again. Report the
  finest value and the spread (`mesh_spread`).
- Pass on every entry of `warnings`, and the `limitations` that matter to the user's question.
- Nails: `nails[i].max_axial_force` is per nail at the last stable factor. The
  FE model does not limit the bar force, so a utilisation above 1 makes the
  factor of safety unconservative; say so (rift warns).
- If a limit-equilibrium factor for the same slope is available (for example
  from brink's Spencer or Bishop), compare. For a homogeneous slope they usually
  agree within a few per cent. Explain a larger gap before you report.

## Plane-strain nails

Give per-nail values with the out-of-plane `spacing`: `bond_strength` (pull-out
resistance per metre of nail, kN/m), `tensile_capacity` (kN) and
`axial_stiffness` (EA, kN) or `bar_diameter` (mm, steel 200 GPa by default).
rift divides bond and stiffness by the spacing for the plane-strain model.
