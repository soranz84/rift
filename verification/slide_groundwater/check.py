"""Steady seepage: rift against Slide2's groundwater verification models.

    python verification/slide_groundwater/check.py --dir <folder with the .slim files>

rift solves each model on Slide's own mesh with Slide's boundary conditions
and is compared node by node with Slide's total heads (.w01).  Metric:
largest |h_rift - h_slide| divided by the range of Slide's heads.

Conductivity models: Custom (table, log-linear interpolation), Gardner and
van Genuchten as documented in the Slide2 help.  Slide's "Simple" model is
not documented beyond its qualitative shape; a model that uses it is run as
saturated (constant conductivity) and the comparison counts only if Slide's
own solution has no negative pressure head (then the unsaturated branch is
never used).  Transient models are skipped.  Results:
verification/slide_groundwater/results.json (no Slide data are stored).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from rift.seepage import Conductivity, solve_steady  # noqa: E402
from slw import read_deck, read_heads, to_mesh  # noqa: E402


DEDUP = True    # an edge listed twice in the deck's tractions is applied once


def conductivity(d: dict, interp: str) -> tuple[Conductivity, str]:
    m = d["model"]
    ks = d.get("SK")
    if m == "Custom":
        t = d["table"]
        ks_t = max(k for p, k in t if p >= -1e-12) if any(p >= -1e-12 for p, _ in t) else t[-1][1]
        return Conductivity(ks=ks_t, kratio=d["kratio"], angle=d["kangle"], model="table",
                            table=t, table_interp=interp), "table"
    if m == "Gardner":
        return Conductivity(ks=ks, kratio=d["kratio"], angle=d["kangle"], model="gardner",
                            a=d["Gardner_a"], n=d["Gardner_n"]), "gardner"
    if m == "Van_Genuchten":
        mm = None if d.get("Van_m_calculated", 0) else d.get("Van_m")
        return Conductivity(ks=ks, kratio=d["kratio"], angle=d["kangle"], model="van_genuchten",
                            a=d["Van_alpha"], n=d["Van_n"], m=mm), "van_genuchten"
    if m == "Simple":
        return Conductivity(ks=ks, kratio=d["kratio"], angle=d["kangle"],
                            model="constant"), "simple-as-saturated"
    raise ValueError(f"conductivity model {m} not supported")


def check(path: Path, interp: str = "loglinear", k_eval: str = "gauss_psi") -> dict:
    deck = read_deck(path)
    rec = {"file": path.name}
    if path.stem.split("#")[1][:3] in {"015", "016", "017", "018", "019", "020", "021"}:
        rec["status"] = "skipped: transient (not implemented)"
        return rec
    mesh, index, names, fluxes = to_mesh(deck)
    if DEDUP:
        seen, uniq = set(), []
        for fl in fluxes:
            if (fl[0], fl[1]) not in seen:
                seen.add((fl[0], fl[1]))
                uniq.append(fl)
        rec["duplicate_fluxes_dropped"] = len(fluxes) - len(uniq)
        fluxes = uniq
    mats, kinds = zip(*[conductivity(deck.materials[n], interp) for n in names])
    rec["models"] = sorted(set(kinds))
    ref = read_heads(path)
    head_bc = {index[n]: h for n, h in deck.heads.items()}
    t0 = time.perf_counter()
    seep = [index[n] for n in deck.noflow]
    rec["seepage_candidates"] = len(seep)
    r = solve_steady(mesh, list(mats), head_bc, fluxes, seepage_nodes=seep, tol=1e-7,
                     max_iter=1000, k_eval=k_eval)
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    rec.update(converged=r.converged, iterations=r.iterations)
    ids = sorted(index)
    hs = np.array([ref[i][0] if i in ref else np.nan for i in ids])
    ps = np.array([ref[i][1] if i in ref else np.nan for i in ids])
    used = np.zeros(len(ids), dtype=bool)
    for c in mesh.connect:
        used[c] = True
    ok = np.isfinite(hs) & used
    # normaliser: range of Slide's heads on the mesh (the fixed heads can all
    # be equal, e.g. #007)
    rng = max(float(np.ptp(hs[ok])), 1e-12)
    d = np.abs(r.head[ok] - hs[ok])
    rec["max_abs_dh"] = float(d.max())
    rec["max_rel_dh"] = float(d.max() / rng)
    rec["mean_rel_dh"] = float(d.mean() / rng)
    ps = np.where(ok, ps, np.nan)
    rec["slide_min_pressure_head"] = float(np.nanmin(ps))
    rec["n_nodes"] = int(ok.sum())
    rec["n_fluxes"] = len(fluxes)
    if "simple-as-saturated" in kinds:
        rec["comparable"] = bool(np.nanmin(ps) >= -1e-9)
        if not rec["comparable"]:
            rec["note"] = ("Slide's solution has negative pressure heads where its "
                           "undocumented Simple function applies")
    else:
        rec["comparable"] = True
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--interp", default="loglinear")
    ap.add_argument("--k-eval", default="gauss_psi")
    a = ap.parse_args()
    out = []
    for p in sorted(Path(a.dir).glob("*.slim")):
        if a.only and a.only not in p.name:
            continue
        try:
            rec = check(p, a.interp, a.k_eval)
        except Exception as e:      # reported, never hidden
            rec = {"file": p.name, "status": f"error: {type(e).__name__}: {e}"}
        out.append(rec)
        print(json.dumps(rec), flush=True)
    if not a.only:
        (HERE / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
