"""SRM on the published Griffiths & Lane (1999) Example 1 geometry, D = 1.

A mesh with a 1.5 m foundation layer below the toe stiffens the toe and raises the
factor of safety to 1.85; the published finite-element value of about 1.4 is for a
domain that ends at the toe.  This script analyses the published geometry --- a 10 m high 2:1 slope whose
base coincides with the toe elevation, i.e. a soil block with everything above the
face removed --- at three mesh sizes, so the difference can be attributed to the
geometry rather than to the solver.

    python examples/griffiths_lane_ex1.py --out griffiths_lane_ex1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rift.fem import QuadField, SoilModel, SSRAnalysis, QuadMesh  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="griffiths_lane_ex1.json")
    ap.add_argument("--sizes", default="40x20,80x40,160x80")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=7)
    args = ap.parse_args()

    h, run = 10.0, 20.0

    def face(x):
        return np.clip(h - 0.5 * np.asarray(x, float), 0.0, h)

    results = {
        "case": "Griffiths & Lane (1999) Example 1, D = 1",
        "published": {"chart_bishop_morgenstern": 1.380, "finite_element": 1.4},
        "limit_equilibrium_morgenstern_price": 1.397,
        "meshes": [],
    }
    for size in args.sizes.split(","):
        nx, ny = (int(v) for v in size.lower().split("x"))
        mesh = QuadMesh(0.0, run, 0.0, h, nx=nx, ny=ny)
        active = mesh.centroids[:, 1] < face(mesh.centroids[:, 0]) - 1e-9
        fld = QuadField(mesh)
        soil = SoilModel(E=1.0e5, nu=0.3, c=10.0, phi=20.0, psi=0.0, gamma=20.0)
        ana = SSRAnalysis(
            mesh, fld, soil, active, vp_mu=2e-5, vp_max_iter=800, vp_tol=3e-3,
            height_scale=h,
        )
        t0 = time.time()
        fs, trace = ana.factor_of_safety(lo=0.6, hi=2.2, tol=args.tol, max_steps=args.steps)
        dt = time.time() - t0
        entry = {
            "mesh": f"{nx}x{ny}",
            "elements": int(mesh.n_elements),
            "active_elements": int(active.sum()),
            "fs": float(fs),
            "n_solves": int(ana.n_solves),
            "wall_time_s": round(dt, 1),
            "trace": trace,
        }
        results["meshes"].append(entry)
        print(
            "D=1 %-8s %5d active: FS = %.3f  (%d solves, %.0fs)  dev vs 1.380: %+.1f%%"
            % (entry["mesh"], entry["active_elements"], fs, entry["n_solves"], dt,
               100 * (fs / 1.380 - 1))
        )

    fs_all = [m["fs"] for m in results["meshes"]]
    results["band"] = {
        "min": float(min(fs_all)),
        "max": float(max(fs_all)),
        "finest": float(fs_all[-1]),
        "dev_finest_vs_chart_pct": float(100 * (fs_all[-1] / 1.380 - 1)),
        "dev_finest_vs_published_fe_pct": float(100 * (fs_all[-1] / 1.4 - 1)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["band"], indent=2))


if __name__ == "__main__":
    main()
