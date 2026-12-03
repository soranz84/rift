"""rift input model: YAML (or JSON) with a JSON Schema, validated with
issues that say where (``path``), what (``message``) and how to fix (``hint``).

The keys follow brink's input format wherever they mean the same thing
(``geometry.ground_surface``, ``geometry.base_y``, ``materials``, ``regions``,
``water.ru``, ``supports`` of type ``soil_nail``), so one slope can be analysed
by limit equilibrium (brink) and by finite-element strength reduction (rift).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT = "0.1"

_NUM = {"type": "number"}
_POS = {"type": "number", "exclusiveMinimum": 0}
_POINT = {"type": "array", "items": _NUM, "minItems": 2, "maxItems": 2}

SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "rift model",
    "description": "Plane-strain slope for finite-element strength reduction (rift). "
                   "Units: m, kPa, kN/m3, degrees, kN.",
    "type": "object",
    "required": ["rift", "geometry", "materials"],
    "additionalProperties": False,
    "properties": {
        "rift": {"const": FORMAT, "description": "input format version"},
        "title": {"type": "string"},
        "units": {"const": "SI"},
        "geometry": {
            "type": "object", "required": ["ground_surface", "base_y"], "additionalProperties": False,
            "properties": {
                "ground_surface": {
                    "type": "array", "items": _POINT, "minItems": 2,
                    "description": "ground surface [[x, y], ...] from left to right, x strictly "
                                   "increasing; its first and last x are the lateral mesh boundaries "
                                   "(vertical rollers)"},
                "base_y": {**_NUM, "description": "elevation of the fixed mesh base, below the whole surface"},
            },
        },
        "materials": {
            "type": "object", "minProperties": 1,
            "description": "soil materials by name; rift supports ONE material",
            "additionalProperties": {
                "type": "object", "required": ["unit_weight", "cohesion", "friction_angle"],
                "additionalProperties": False,
                "properties": {
                    "unit_weight": {**_POS, "description": "kN/m3"},
                    "cohesion": {"type": "number", "minimum": 0, "description": "effective cohesion c', kPa"},
                    "friction_angle": {"type": "number", "minimum": 0, "exclusiveMaximum": 90,
                                       "description": "effective friction angle phi', degrees"},
                    "dilation_angle": {"type": "number", "minimum": 0, "exclusiveMaximum": 90,
                                       "default": 0, "description": "psi, degrees; 0 = non-associated, "
                                       "the usual choice for strength reduction"},
                    "youngs_modulus": {**_POS, "default": 1.0e5, "description": "E, kPa (barely affects the SRF)"},
                    "poisson_ratio": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5,
                                      "default": 0.3},
                    "tensile_strength": {"type": "number", "minimum": 0,
                                         "description": "kPa; tension cutoff sigma_1 <= this. Default: "
                                         "the Mohr-Coulomb apex c/tan(phi) (no cutoff below the apex)"},
                },
            },
        },
        "regions": {
            "type": "array",
            "description": "accepted for compatibility with brink models; every region must use "
                           "the same (single) material",
            "items": {"type": "object", "required": ["material", "polygon"], "additionalProperties": False,
                      "properties": {"material": {"type": "string"},
                                     "polygon": {"type": "array", "items": _POINT, "minItems": 3}}},
        },
        "water": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "ru": {"type": "number", "minimum": 0, "exclusiveMaximum": 1,
                       "description": "pore-pressure ratio: u = ru * unit_weight * depth below the ground"},
                "water_table": {"description": "NOT supported by rift (rejected with an issue)"},
                "unit_weight_water": _POS,
            },
        },
        "supports": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["type", "head", "inclination", "length", "spacing", "bond_strength"],
                "properties": {
                    "type": {"const": "soil_nail"},
                    "name": {"type": "string"},
                    "head": {**_POINT, "description": "nail head on the ground surface [x, y]"},
                    "inclination": {"type": "number", "minimum": -45, "maximum": 80,
                                    "description": "degrees below horizontal; the nail points into the slope"},
                    "length": _POS,
                    "spacing": {**_POS, "description": "out-of-plane spacing, m; forces are divided by it"},
                    "bond_strength": {**_POS, "description": "pull-out resistance per metre of nail, kN/m"},
                    "tensile_capacity": {**_POS, "description": "per nail, kN; checked after the analysis, "
                                         "not enforced inside the FE model"},
                    "plate_capacity": {"description": "ignored by rift (brink compatibility)"},
                    "axial_stiffness": {**_POS, "description": "EA per nail, kN; or give bar_diameter"},
                    "bar_diameter": {**_POS, "description": "mm; EA = bar_modulus * pi d^2 / 4"},
                    "bar_modulus": {**_POS, "default": 2.0e8, "description": "kPa (steel 200 GPa)"},
                },
            },
        },
        "analysis": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "meshes": {
                    "type": "array", "minItems": 1,
                    "items": {"type": "array", "items": {"type": "integer", "minimum": 2},
                              "minItems": 2, "maxItems": 2},
                    "default": [[60, 20], [120, 40]],
                    "description": "[nx, ny] Q4 elements across and through the depth; each mesh is "
                                   "analysed, the LAST is the reported answer, the spread is the "
                                   "mesh-convergence check"},
                "srf": {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "lower": {**_POS, "default": 0.5, "description": "must be stable"},
                        "upper": {**_POS, "default": 3.0, "description": "must be unstable"},
                        "tolerance": {**_POS, "default": 0.01, "description": "bisection stops at "
                                      "upper - lower < tolerance"},
                        "max_steps": {"type": "integer", "minimum": 1, "default": 12},
                    },
                },
                "solver": {
                    "type": "object", "additionalProperties": False,
                    "properties": {
                        "max_iterations": {"type": "integer", "minimum": 10, "default": 1000,
                                           "description": "viscoplastic iterations per trial factor; "
                                           "a trial that does not converge within them is unstable"},
                        "tolerance": {**_POS, "default": 3.0e-3, "description": "yield overshoot "
                                      "allowed, as a fraction of max(c, 1 kPa)"},
                        "viscoplastic_step": {"anyOf": [_POS, {"const": "auto"}], "default": "auto",
                                              "description": "pseudo-time step; auto = half the "
                                              "Mohr-Coulomb stability limit"},
                        "bond_stiffness": {**_POS, "default": 1.0e5, "description": "kN/m per m of nail"},
                        "element": {"enum": ["q4_bbar", "q4"], "default": "q4_bbar",
                                    "description": "q4_bbar: 4-node quadrilateral with mean-dilatation "
                                    "B-bar (no volumetric locking); q4: fully integrated (locks under "
                                    "isochoric plastic flow, over-predicts the factor of safety)"},
                        "displacement_limit": {**_POS, "default": 1.0, "description": "speed "
                                               "shortcut: a trial is stopped as unstable when |u| exceeds the "
                                               "elastic displacement by this fraction of the slope height. Too "
                                               "small a value fails stable states of soft soils (0.02 gave -6 % "
                                               "on Pruska case 1)"},
                    },
                },
            },
        },
    },
}


@dataclass
class Issue:
    path: str
    message: str
    hint: str = ""

    def as_dict(self) -> dict:
        return {"path": self.path, "message": self.message, "hint": self.hint}


class ModelError(Exception):
    """The input is invalid; ``issues`` lists every problem found."""

    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("; ".join(f"{i.path or '(top)'}: {i.message}" for i in issues))


@dataclass
class Nail:
    name: str
    head: tuple[float, float]
    tip: tuple[float, float]
    direction: tuple[float, float]
    length: float
    spacing: float
    bond_strength: float      # kN/m per nail
    EA: float                 # kN per nail
    tensile_capacity: float | None


@dataclass
class Model:
    data: dict
    sha256: str
    source: str
    surface: np.ndarray
    base_y: float
    material: dict
    ru: float
    nails: list[Nail] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def height(self) -> float:
        return float(self.surface[:, 1].max() - self.surface[:, 1].min())

    @property
    def slide_sign(self) -> int:
        """+1 if the ground descends to the right (nails point left), -1 otherwise."""
        return 1 if self.surface[0, 1] >= self.surface[-1, 1] else -1

    def surface_fn(self):
        S = self.surface
        return lambda x: np.interp(np.asarray(x, float), S[:, 0], S[:, 1])


def schema() -> dict:
    return SCHEMA


def _schema_issues(data) -> list[Issue]:
    import jsonschema
    v = jsonschema.Draft202012Validator(SCHEMA)
    out = []
    for e in sorted(v.iter_errors(data), key=lambda e: list(e.absolute_path)):
        path = "/".join(str(p) for p in e.absolute_path)
        hint = ""
        if e.validator == "additionalProperties":
            hint = "remove or rename the key; `rift schema` lists the allowed keys"
        elif e.validator == "required":
            hint = "add the missing key"
        elif e.validator == "const" and path == "rift":
            hint = f'set rift: "{FORMAT}"'
        out.append(Issue(path, e.message, hint))
    return out


def _defaults(node: dict, sch: dict) -> None:
    for k, s in sch.get("properties", {}).items():
        if "default" in s and k not in node:
            node[k] = json.loads(json.dumps(s["default"]))
        if s.get("type") == "object" and k in ("analysis", "srf", "solver"):
            node.setdefault(k, {})
            _defaults(node[k], s)


def _fill_defaults(d: dict) -> None:
    _defaults(d, SCHEMA)
    mat_schema = SCHEMA["properties"]["materials"]["additionalProperties"]
    for m in d["materials"].values():
        _defaults(m, mat_schema)
    nail_schema = SCHEMA["properties"]["supports"]["items"]
    for n in d.get("supports") or []:
        _defaults(n, nail_schema)


def _semantic_issues(d: dict) -> tuple[list[Issue], list[str]]:
    issues: list[Issue] = []
    warnings: list[str] = []
    S = np.asarray(d["geometry"]["ground_surface"], float)
    base = float(d["geometry"]["base_y"])
    if np.any(np.diff(S[:, 0]) <= 0):
        i = int(np.flatnonzero(np.diff(S[:, 0]) <= 0)[0]) + 1
        issues.append(Issue(f"geometry/ground_surface/{i}",
                            "x must increase strictly from left to right",
                            "rift needs a single-valued ground surface y(x); no overhangs or vertical steps"))
    if base >= S[:, 1].min():
        issues.append(Issue("geometry/base_y", f"base_y = {base:g} is not below the lowest ground "
                            f"point (y = {S[:, 1].min():g})", "lower base_y"))
    mats = d["materials"]
    if len(mats) > 1:
        issues.append(Issue("materials", f"{len(mats)} materials given; rift models one homogeneous soil",
                            "analyse a single material, or use a program that supports layers; "
                            "do not average the layers without saying so"))
    for i, r in enumerate(d.get("regions") or []):
        if r["material"] not in mats:
            issues.append(Issue(f"regions/{i}/material", f"unknown material '{r['material']}'",
                                f"use one of {sorted(mats)}"))
    if d.get("regions"):
        warnings.append("regions are not used by rift: the soil body is everything between the "
                        "ground surface and base_y")
    w = d.get("water") or {}
    if "water_table" in w:
        issues.append(Issue("water/water_table", "a water table is not supported by rift",
                            "remove it; rift models pore pressure only by water.ru. Do not replace a "
                            "water table by an ru value unless the user asks for exactly that"))
    for k, m in mats.items():
        if m["cohesion"] == 0 and m["friction_angle"] == 0:
            issues.append(Issue(f"materials/{k}", "the material has no shear strength",
                                "give cohesion and/or friction_angle"))
        if m["dilation_angle"] > m["friction_angle"]:
            issues.append(Issue(f"materials/{k}/dilation_angle", "dilation angle exceeds friction angle",
                                "use 0 <= dilation_angle <= friction_angle"))
    a = d["analysis"]
    srf = a["srf"]
    if srf["lower"] >= srf["upper"]:
        issues.append(Issue("analysis/srf", "lower must be smaller than upper", "e.g. lower 0.5, upper 3"))
    if d.get("supports") and S.shape[0] >= 2:
        sign = 1 if S[0, 1] >= S[-1, 1] else -1
        for i, n in enumerate(d["supports"]):
            hx, hy = (float(v) for v in n["head"])
            if not (S[0, 0] <= hx <= S[-1, 0]):
                issues.append(Issue(f"supports/{i}/head", f"nail head x = {hx:g} is outside the model",
                                    "put the head on the slope face"))
                continue
            gy = float(np.interp(hx, S[:, 0], S[:, 1]))
            if abs(hy - gy) > 0.05:
                issues.append(Issue(f"supports/{i}/head", f"nail head ({hx:g}, {hy:g}) is not on the "
                                    f"ground surface (y = {gy:g} there)", f"set the head's y to {gy:g}"))
                continue
            ang = math.radians(float(n["inclination"]))
            L = float(n["length"])
            tx, ty = hx - sign * L * math.cos(ang), hy - L * math.sin(ang)
            top = float(np.interp(tx, S[:, 0], S[:, 1])) if S[0, 0] <= tx <= S[-1, 0] else None
            if top is None or ty <= base or ty > top:
                issues.append(Issue(f"supports/{i}/length", f"the nail's tip ({tx:.3g}, {ty:.3g}) is "
                                    "not inside the soil body", "shorten the nail or change its inclination"))
            if "axial_stiffness" not in n and "bar_diameter" not in n:
                issues.append(Issue(f"supports/{i}", "the nail needs axial_stiffness (EA per nail, kN) "
                                    "or bar_diameter (mm)", "e.g. bar_diameter: 32"))
            if "tensile_capacity" not in n:
                warnings.append(f"supports/{i}: no tensile_capacity, so the bar force is reported "
                                "but not checked")
    return issues, warnings


def _build(d: dict, raw: bytes, name: str, warnings: list[str]) -> Model:
    S = np.asarray(d["geometry"]["ground_surface"], float)
    mat_name, mat = next(iter(d["materials"].items()))
    sign = 1 if S[0, 1] >= S[-1, 1] else -1
    nails = []
    for i, n in enumerate(d.get("supports") or []):
        ang = math.radians(float(n["inclination"]))
        L = float(n["length"])
        hx, hy = (float(v) for v in n["head"])
        dirn = (-sign * math.cos(ang), -math.sin(ang))
        EA = float(n["axial_stiffness"]) if "axial_stiffness" in n else (
            float(n["bar_modulus"]) * math.pi * (float(n["bar_diameter"]) / 1000.0) ** 2 / 4.0)
        nails.append(Nail(name=n.get("name", f"nail {i + 1}"), head=(hx, hy),
                          tip=(hx + L * dirn[0], hy + L * dirn[1]), direction=dirn, length=L,
                          spacing=float(n["spacing"]), bond_strength=float(n["bond_strength"]),
                          EA=EA, tensile_capacity=(float(n["tensile_capacity"])
                                                   if "tensile_capacity" in n else None)))
    return Model(data=d, sha256=hashlib.sha256(raw).hexdigest(), source=name, surface=S,
                 base_y=float(d["geometry"]["base_y"]), material={"name": mat_name, **mat},
                 ru=float((d.get("water") or {}).get("ru", 0.0)), nails=nails, warnings=warnings)


def load(source) -> Model:
    """Read, validate and build a model from a file path, YAML/JSON text or a dict.
    Raises :class:`ModelError` listing every problem found."""
    import yaml
    if isinstance(source, dict):
        raw = json.dumps(source, sort_keys=True).encode()
        name = "<dict>"
    else:
        s = str(source)
        if "\n" in s:
            raw, name = s.encode("utf-8"), "<stdin>"
        else:
            p = Path(s)
            if not p.exists():
                raise ModelError([Issue("", f"file not found: {p}", "check the path")])
            raw, name = p.read_bytes(), str(p)
    try:
        data = json.loads(raw) if isinstance(source, dict) else yaml.safe_load(raw.decode("utf-8"))
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
        raise ModelError([Issue("", f"not valid YAML{where}: {getattr(e, 'problem', e)}",
                                "fix the YAML syntax (indentation, colons, brackets)")])
    if not isinstance(data, dict):
        raise ModelError([Issue("", "the input does not contain a mapping of keys",
                                "start from examples/*.yaml or `rift schema`")])
    issues = _schema_issues(data)
    if issues:
        raise ModelError(issues)
    _fill_defaults(data)
    issues, warnings = _semantic_issues(data)
    if issues:
        raise ModelError(issues)
    return _build(data, raw, name, warnings)
