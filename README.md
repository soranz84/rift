# rift

Plane-strain finite-element **strength reduction method** (SRM, also called SSR) for
slope stability, in pure NumPy/SciPy, driven from the command line by people or
AI agents. It was extracted from a research prototype, where it served as the
certification tier after a limit-equilibrium design search. Its input format follows
[brink](https://github.com/soranz84/brink) (limit equilibrium), so the same slope can be
checked by both methods.

## What it does

- 4-node quadrilaterals, plane strain, with mean-dilatation B-bar (default) so
  that the element does not lock under isochoric plastic flow. A terrain-following
  mesh runs from a fixed base to the ground surface, with vertical rollers on both sides.
- Mohr–Coulomb with non-associated flow (dilation angle ψ) and a tension cutoff
  at the apex, integrated with a viscoplastic (Perzyna) algorithm. The elastic
  stiffness is factorised once.
- Effective stress with the pore pressure set by `ru`, applied as a load on the soil skeleton.
- Strength reduction (`c/F`, `tan φ/F`) with an explicit bisection bracket. The
  answer is reported only if the lower bound is stable and the upper bound unstable.
- Soil nails as embedded bars with an elastic–plastic bond.
- Axisymmetric Q4 triaxial element (`rift.axisym`): a research feature for
  drained triaxial tests with `sigma_r = sigma_theta = sigma_3`, used to
  validate constitutive models against axisymmetric laboratory data. It is a
  triaxial element: the flow rule has no r-z plastic shear, so it does not
  model shear bands. It is separate from the plane-strain slope driver.

## Groundwater seepage (`rift.seepage`, in development)

Steady saturated–unsaturated seepage by finite elements (3-/6-node triangles,
4-/8-node quadrilaterals): fixed heads, edge inflows, seepage faces, anisotropic
conductivity, unsaturated conductivity from a table, Gardner or van Genuchten
(Picard iteration; a non-converged solution is flagged and must not be used).
It is a library module (`rift.seepage.solve_steady`), not yet in the input
format or the command line. Its purpose is to give brink (limit equilibrium) and
rift (SRM) pore pressures from one seepage calculation.

Verification: `verification/slide_groundwater/` solves the models of the Slide2
Groundwater Verification Manual on Slide's own meshes and compares the total
heads node by node (`comparison.md`). Transient flow is not implemented.

## Install

```bash
pip install git+https://github.com/soranz84/rift
# or, in a clone:  pip install -e .[test] && python -m pytest tests -q
```

## Command line

```bash
rift validate examples/slope.yaml          # JSON: valid, or every issue with path + hint
rift plot examples/slope.yaml -o model.png # figure of the input
rift run examples/slope.yaml -o result.json --figure mechanism.png
rift schema                                # JSON Schema of the input
```

Every command answers in JSON. Exit codes: 0 ok, 1 invalid input, 2 factor of
safety not bracketed on some mesh, 3 internal error. `MODEL` may be `-` (stdin).
Python: `import rift.api as r; r.run(model_dict_or_yaml_or_path)`.

The result gives the factor of safety and its accuracy (half the final bracket)
for every mesh in `analysis.meshes`, with the last mesh as the answer. It also
reports the spread between meshes, the full bisection trace, the nail forces,
the settings used, warnings and the limitations that apply.

## Agent skill

`skills/rift/SKILL.md` tells an AI agent when and how to use rift: what it can
and cannot model, the workflow, and the checks to run before a factor of safety
is reported. To make it available to Claude Code, copy the folder to
`~/.claude/skills/rift/` (all projects) or `.claude/skills/rift/` (one project).

## Verification

- `examples/griffiths_lane_ex1.py`: Griffiths & Lane (1999) Example 1.
- `verification/rs2/`: comparison with the published SSR results of the RS2
  Slope Stability Verification Manual (Rocscience), Parts I–IV. See
  `verification/rs2/comparison.md` for the current table and
  `verification/rs2/ledger.json` for every problem and what rift still lacks for it.
  No Rocscience file or manual text is stored in this repository.

## Limitations

rift models one homogeneous Mohr–Coulomb soil. Pore pressure enters only
through `ru`. There are no layers, water tables, external loads, tension cracks
or staged construction yet. This is research code, not a certified design tool.

## Reference

Griffiths, D. V., & Lane, P. A. (1999). Slope stability analysis by finite elements.
*Géotechnique*, 49(3), 387–403.

Hughes, T. J. R. (1980). Generalization of selective integration procedures to
anisotropic and nonlinear media. *International Journal for Numerical Methods in
Engineering*, 15(9), 1413–1418.
