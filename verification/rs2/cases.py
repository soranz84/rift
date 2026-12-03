"""RS2 slope-stability verification problems that rift can analyse today.

Each case is re-encoded from the published problem data (geometry
coordinates, c', phi', unit weight, ru).  The published RS2 SSR factor and the
Slide2 / referee values are copied from the RS2 Slope Stability Verification
Manual, Parts I and IV (Rocscience), checked by hand against the manual text on
3 Dec 2026.  No Rocscience file or manual text is stored in this repository.

PROVISIONAL: the manuals do not state E, nu, dilation angle, mesh or the RS2
model boundary for these problems.  Until the RS2 model files are read, rift
uses E = 1e5 kPa, nu = 0.3, psi = 0 and the Slide2 external boundary.
"""

CASES = {
    "vp001": {
        "title": "ACADS 1(a), homogeneous slope (Giam & Donald 1989)",
        "manual": [("I", 1, 0.99), ("IV", 1, 0.98)],          # (part, section, RS2 SSR)
        "slide2": {"bishop": 0.987, "spencer": 0.986, "gle": 0.986, "janbu_corrected": 0.990},
        "referee": 1.00,
        "surface": [[20, 25], [30, 25], [50, 35], [70, 35]], "base_y": 20,
        "soil": {"unit_weight": 20.0, "cohesion": 3.0, "friction_angle": 19.6},
    },
    "vp014": {
        "title": "Arai & Tagyo (1985) example 1, homogeneous slope",
        "manual": [("I", 10, 1.40), ("IV", 14, 1.39)],
        "slide2": {"bishop": 1.409, "spencer": 1.406, "gle": 1.404},
        "referee": None,
        "surface": [[0, 15], [18, 15], [48, 35], [66, 35]], "base_y": 0,
        "soil": {"unit_weight": 18.82, "cohesion": 41.65, "friction_angle": 15.0},
    },
    "vp017": {
        "title": "Yamagami & Ueta (1988), homogeneous slope",
        "manual": [("I", 13, 1.33), ("IV", 17, 1.32)],
        "slide2": {"bishop": 1.344, "spencer": 1.342, "gle": 1.342},
        "referee": None,
        "surface": [[0, 5], [5, 5], [15, 10], [25, 10]], "base_y": 0,
        "soil": {"unit_weight": 17.64, "cohesion": 9.8, "friction_angle": 10.0},
    },
    "vp018": {
        "title": "Spencer (1969) / Baker (1980), homogeneous slope, ru = 0.5",
        "manual": [("I", 14, 0.98)],
        "slide2": {"spencer_noncircular": 1.01},
        "referee": None,
        "surface": [[0, 40], [10, 40], [70, 10], [80, 10]], "base_y": 0,
        "soil": {"unit_weight": 18.0, "cohesion": 10.8, "friction_angle": 40.0},
        "ru": 0.5,
    },
    "vp036": {
        "title": "Li & Lumb (1987), homogeneous slope, ru = 0.2",
        "manual": [("I", 27, 1.31)],
        "slide2": {"bishop": 1.339},
        "referee": None,
        "surface": [[0, 5], [5, 5], [15, 15], [20, 15]], "base_y": 0,
        "soil": {"unit_weight": 18.0, "cohesion": 18.0, "friction_angle": 30.0},
        "ru": 0.2,
    },
}

# Part II section 56 (Pruska 2003): fully specified, E, nu and psi given, so NOT
# provisional.  Results columns in the manual: Slide2 | RS2 M-C, D-P | Z-Soil
# M-C, D-P | Plaxis M-C | GEO FEM M-C, D-P (checked on the rendered table).
_P56 = [  # (nu, gamma, c, phi, RS2 M-C, Slide2, Plaxis M-C, Z-Soil M-C)
    (0.30, 24.0, 20.0, 10.0, 1.22, 1.22, 1.22, 1.21),
    (0.35, 18.0, 5.0, 10.0, 0.67, 0.66, 0.68, 0.71),
    (0.30, 24.0, 20.0, 20.0, 1.68, 1.64, 1.65, 1.64),
    (0.35, 18.0, 5.0, 20.0, 1.05, 1.02, 0.99, 0.95),
    (0.30, 24.0, 20.0, 30.0, 2.14, 2.08, 2.09, 1.98),
]
for _k, (_nu, _g, _c, _phi, _rs2, _sl, _px, _zs) in enumerate(_P56, 1):
    CASES[f"ii56-{_k}"] = {
        "title": f"Pruska (2003) homogeneous slope H = 7 m, case {_k}",
        "manual": [("II", f"56 case {_k}", _rs2)],
        "slide2": {"slide2": _sl},
        "fe_refs": {"plaxis_mc": _px, "zsoil_mc": _zs},
        "referee": None,
        "surface": [[0, 8], [15, 8], [25, 15], [40, 15]], "base_y": 0,
        "soil": {"unit_weight": _g, "cohesion": _c, "friction_angle": _phi},
        "elastic": {"youngs_modulus": 5000.0, "poisson_ratio": _nu, "dilation_angle": 0.0},
    }

# element size as a fraction of the slope height, coarse to fine
MESH_FRACTIONS = (1 / 10, 1 / 20, 1 / 40)


def model(case_id: str) -> dict:
    """rift input (as a dict) for one case."""
    c = CASES[case_id]
    S = c["surface"]
    ys = [p[1] for p in S]
    H = max(ys) - min(ys)
    width = S[-1][0] - S[0][0]
    depth = max(ys) - c["base_y"]
    meshes = []
    for f in MESH_FRACTIONS:
        h = f * H
        meshes.append([max(4, round(width / h)), max(4, round(depth / h))])
    d = {
        "rift": "0.1",
        "title": f"{case_id}: {c['title']}",
        "units": "SI",
        "geometry": {"ground_surface": S, "base_y": c["base_y"]},
        "materials": {"soil": {**c["soil"], **c.get("elastic", {
            "dilation_angle": 0.0, "youngs_modulus": 1.0e5, "poisson_ratio": 0.3})}},
        "analysis": {"meshes": meshes,
                     "srf": {"lower": 0.3, "upper": 3.0, "tolerance": 0.005, "max_steps": 14}},
    }
    if c.get("ru"):
        d["water"] = {"ru": c["ru"]}
    return d
