# Verification against the RS2 slope-stability verification manual

rift is compared with the shear-strength-reduction (SSR) factors published in
Rocscience's *RS2 Slope Stability Verification Manual*, Parts I–IV. The
method follows brink's verification against the Slide2 manual: every problem is
in a ledger, the problems rift can model are re-encoded from the published data,
and each is run and compared. A gap is explained before it is called a pass.

**No Rocscience file or manual text is stored here.** `cases.py` holds the
published numbers (geometry coordinates, strength parameters and factors of
safety), each checked by hand against the manual.

## Files

| file | content |
|---|---|
| `ledger.json` | all 118 problems found in Parts I–IV; `checked: true` only where the values were compared with the manual by hand |
| `cases.py` | the problems rift analyses, with their published RS2, Slide2 and other finite-element values |
| `run.py` | runs the cases (three meshes each, element size H/10, H/20, H/40) and writes `models/`, `results/`, `figures/` and `comparison.md` |
| `comparison.md` | the current table |

```bash
python verification/rs2/run.py --jobs 6          # all cases
python verification/rs2/run.py --only vp001       # one case
```

Pass criterion: the finest-mesh rift factor is within 2 % of the published RS2
SSR factor. RS2 reports two decimals, and two RS2 versions differ by 0.01 on
the same problem (Part I vs Part IV, #1 and #17).

## Status (4 Dec 2026)

- **Scope today:** one homogeneous Mohr–Coulomb soil, dry or with `ru`. That
  covers 5 Slide2-based problems (#1, #14, #17, #18, #36; 8 manual entries) and
  the 5 cases of Part II #56 (Pruska 2003).
- **Fully specified:** Part II #56, where E, ν and ψ are given and RS2, Plaxis
  and Z-Soil results are published.
- **Provisional:** the others. The manual does not give E, ν, ψ, the mesh or the
  RS2 model boundary, so rift uses E = 1e5 kPa, ν = 0.3, ψ = 0 and the Slide2
  external boundary until the RS2 model files are read.

## Solver defects found by this verification (fixed)

1. **Absolute divergence limit.** A trial counted as unstable when |u| exceeded
   0.02 H, which soft soils reach under gravity alone (E = 5000 kPa: about
   1 m). Pruska case 1 was −49 %. The limit now counts from the elastic
   displacement, and its default is 1.0 H, because stable states near collapse
   carry about 0.1 m of plastic displacement (0.02 H still gave −6 %).
2. **Pore pressure in total stress.** `ru` was subtracted only inside the yield
   function, which makes the horizontal effective stress tensile when ru > K0.
   It is now an effective-stress load on the skeleton (∫Bᵀm u dV), checked on a
   level column.
3. **No return beyond the Mohr–Coulomb apex.** With ψ = 0 the plastic flow is
   isochoric and cannot relieve mean tension, so every trial looked unstable
   (#18, ru = 0.5). A Rankine tension cutoff at the apex was added. It removes no
   Mohr–Coulomb-admissible state for φ ≤ 45°.
4. **Volumetric locking of Q4.** Fully integrated 4-node quadrilaterals lock under
   isochoric plastic flow. The factor of safety then grew with the iteration budget
   (Griffiths & Lane Example 1, 40×20: 1.447 at 800 iterations, 1.522 at 3000).
   Mean-dilatation B-bar is now the default: 1.409 at 800 iterations, 1.422 at 3000;
   on the 80×40 mesh 1.391 (chart 1.380).
5. **Bond state not reset between trials** (nails): each trial factor inherited
   the plastic bond slip of the previous one.

## First results (4 Dec 2026, see `comparison.md`)

The batch of 4 Dec was stopped by the host for low memory after 4 of 10 cases.
vp017 and the Pruska cases (ii56-1..5) are still to run on the current code.

- vp014: 1.403 vs RS2 1.40 / 1.39, within 1 %.
- vp001: 0.963 vs RS2 0.99 / 0.98 (−2.7 / −1.7 %). The value still falls by
  about 0.016 per mesh halving, so it is not mesh-converged.
- vp036: 1.351 vs RS2 1.31 (+3.1 %), but within 1 % of Slide2 Bishop (1.339).
  The RS2 model boundary may differ from the 20 m wide Slide2 section.
- vp018 (ru = 0.5): 1.156 vs RS2 0.98 and Slide2 Spencer 1.01, and not
  mesh-converged (1.264, 1.216, 1.156).

## Open

- #18 (ru = 0.5): about 15 % above both RS2 and limit equilibrium. To check:
  how RS2 applies `ru`, mesh convergence, and the effect of the tension cutoff near the face.
- Mesh convergence of vp001 and vp018: run a finer mesh (H/80) when memory allows.
- Failure criterion: near the answer, "unstable" means that the stress tolerance
  was not met within the iteration budget. The displacement increment there is
  small (about 1e-4 m on vp001), so the mechanism figure is faint. A displacement-based
  criterion (as in RS2's convergence graph) is to be compared.
- Figures in `figures/` were made before the title layout fix (4 Dec).
- E, ν, ψ, mesh and boundary of the provisional cases: from the RS2 files.
- Everything rift does not model yet: see `needs_draft` in `ledger.json`.
  Most problems need several materials, a water table or seepage.
