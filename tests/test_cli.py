"""Input validation, the CLI contract and the bisection bracket."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rift.analysis import auto_viscoplastic_step, bisect
from rift.cli import main
from rift.model import ModelError, load

EX = Path(__file__).resolve().parents[1] / "examples"

SMALL = {
    "rift": "0.1",
    "geometry": {"ground_surface": [[0, 10], [10, 10], [20, 5], [30, 5]], "base_y": 0},
    "materials": {"soil": {"unit_weight": 20, "cohesion": 10, "friction_angle": 20}},
    "analysis": {"meshes": [[12, 5]], "srf": {"lower": 0.5, "upper": 4.0, "tolerance": 0.1}},
}


def _paths(e: ModelError) -> list[str]:
    return [i.path for i in e.issues]


def test_examples_are_valid():
    for f in EX.glob("*.yaml"):
        load(f)


def test_defaults_filled():
    m = load(SMALL)
    s = m.data["materials"]["soil"]
    assert (s["dilation_angle"], s["youngs_modulus"], s["poisson_ratio"]) == (0, 1.0e5, 0.3)
    assert m.data["analysis"]["solver"]["viscoplastic_step"] == "auto"


@pytest.mark.parametrize("patch, path", [
    ({"materials": {"a": {"unit_weight": 20, "cohesion": 5, "friction_angle": 30},
                    "b": {"unit_weight": 20, "cohesion": 5, "friction_angle": 30}}}, "materials"),
    ({"water": {"water_table": [[0, 8], [30, 3]]}}, "water/water_table"),
    ({"geometry": {"ground_surface": [[0, 10], [0, 5], [30, 5]], "base_y": 0}}, "geometry/ground_surface/1"),
    ({"geometry": {"ground_surface": [[0, 10], [30, 5]], "base_y": 6}}, "geometry/base_y"),
    ({"bogus": 1}, ""),
])
def test_invalid_inputs_name_the_path(patch, path):
    with pytest.raises(ModelError) as e:
        load({**SMALL, **patch})
    assert path in _paths(e.value)


def test_nail_points_into_slope_and_needs_stiffness():
    nail = {"type": "soil_nail", "head": [15, 7.5], "inclination": 15, "length": 4,
            "spacing": 1.5, "bond_strength": 30}
    with pytest.raises(ModelError) as e:
        load({**SMALL, "supports": [nail]})
    assert "supports/0" in _paths(e.value)
    m = load({**SMALL, "supports": [{**nail, "bar_diameter": 25}]})
    n = m.nails[0]
    assert n.tip[0] < n.head[0] and n.tip[1] < n.head[1]   # slope descends to the right


def test_auto_step_matches_the_verified_setting():
    # the Griffiths & Lane runs used 2e-5 with E = 1e5, nu = 0.3, phi = 20
    assert auto_viscoplastic_step(1e5, 0.3, 20.0) == pytest.approx(2.0e-5, rel=0.03)


class _Fake:
    """Stable below a known factor."""
    def __init__(self, fs):
        self.fs = fs

    def solve(self, f):
        class R:
            pass
        r = R()
        r.converged, r.iterations, r.max_yield, r.max_disp = f < self.fs, 1, 0.0, 0.0
        return r


def test_bisect_brackets_and_refuses_unbracketed():
    b = bisect(_Fake(1.234), 0.5, 3.0, 0.01, 20)
    assert b["status"] == "ok" and b["bracket"][0] <= 1.234 <= b["bracket"][1]
    assert b["bracket"][1] - b["bracket"][0] < 0.01
    assert bisect(_Fake(0.4), 0.5, 3.0, 0.01, 20)["status"] == "unstable_at_lower_bound"
    assert bisect(_Fake(5.0), 0.5, 3.0, 0.01, 20)["status"] == "stable_at_upper_bound"
    assert bisect(_Fake(5.0), 0.5, 3.0, 0.01, 20)["factor_of_safety"] is None


def test_cli_validate_and_exit_codes(tmp_path, capsys):
    p = tmp_path / "m.json"
    p.write_text(json.dumps(SMALL))
    assert main(["validate", str(p)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "valid"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**SMALL, "water": {"water_table": [[0, 1], [1, 1]]}}))
    assert main(["validate", str(bad)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "invalid_input"
    assert main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "rift model"


def test_cli_run_small_model(tmp_path, capsys):
    p = tmp_path / "m.json"
    p.write_text(json.dumps(SMALL))
    out = tmp_path / "r.json"
    assert main(["run", str(p), "-o", str(out), "--figure", str(tmp_path / "f.png")]) == 0
    r = json.loads(out.read_text())
    assert r["status"] == "ok" and 0.5 < r["factor_of_safety"] < 4.0
    assert (tmp_path / "f.png").exists()
    assert "warnings" in r and "limitations" in r
