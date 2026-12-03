"""Python API with the same answers as the CLI, as dicts.

    import rift.api as r
    r.validate(model); result = r.run(model); r.plot(model, "model.png")

``model`` may be a dict, YAML text or a file path.  Invalid input gives
``{"status": "invalid_input", "issues": [...]}`` instead of an exception.
"""
from __future__ import annotations

from . import __version__
from .model import ModelError, load


def _invalid(e: ModelError) -> dict:
    return {"rift_version": __version__, "status": "invalid_input",
            "issues": [i.as_dict() for i in e.issues]}


def validate(model) -> dict:
    try:
        m = load(model)
    except ModelError as e:
        return _invalid(e)
    return {"rift_version": __version__, "status": "valid",
            "input": {"file": m.source, "sha256": m.sha256}, "warnings": m.warnings}


def run(model, figure: str | None = None) -> dict:
    try:
        m = load(model)
    except ModelError as e:
        return _invalid(e)
    from .analysis import run as _run
    res = _run(m, keep_state=bool(figure))
    state = res.pop("_state", None)
    if figure:
        from .plot import result_figure
        res["figure"] = result_figure(m, res, state, figure)
    return res


def plot(model, path: str) -> dict:
    try:
        m = load(model)
    except ModelError as e:
        return _invalid(e)
    from .plot import model_figure
    return {"status": "ok", "figure": model_figure(m, path)}
