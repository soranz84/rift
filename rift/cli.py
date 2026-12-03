"""rift command line, designed to be driven by an agent.

    rift validate MODEL.yaml                  check a model; JSON report on stdout
    rift run MODEL.yaml [-o OUT.json] [--figure OUT.png]
                                              analyse; JSON result on stdout or to OUT
    rift plot MODEL.yaml -o OUT.png           figure of the model (input)
    rift schema                               print the input JSON Schema

MODEL may be ``-``: the model (YAML or JSON) is read from stdin.

Every command writes JSON.  Exit codes: 0 success, 1 invalid input,
2 analysis done but no factor of safety bracketed on some mesh
(``status`` "not_bracketed"), 3 internal error.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from . import __version__


def _dump(obj, out=None) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rift", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=f"rift {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check a model file")
    v.add_argument("model", help="model file, or - for stdin")
    r = sub.add_parser("run", help="analyse a model file")
    r.add_argument("model", help="model file, or - for stdin")
    r.add_argument("-o", "--output", help="write the result JSON here instead of stdout")
    r.add_argument("--figure", help="also write a figure of the mechanism (png, pdf, svg)")
    p = sub.add_parser("plot", help="figure of the model")
    p.add_argument("model", help="model file, or - for stdin")
    p.add_argument("-o", "--output", required=True, help="figure file (png, pdf, svg)")
    sub.add_parser("schema", help="print the input JSON Schema")
    args = ap.parse_args(argv)

    from .model import ModelError, load, schema
    try:
        if args.cmd == "schema":
            _dump(schema())
            return 0
        try:
            m = load(sys.stdin.read() + "\n" if args.model == "-" else args.model)
        except ModelError as e:
            _dump({"rift_version": __version__, "status": "invalid_input",
                   "issues": [i.as_dict() for i in e.issues]})
            return 1
        if args.cmd == "validate":
            _dump({"rift_version": __version__, "status": "valid",
                   "input": {"file": m.source, "sha256": m.sha256}, "warnings": m.warnings})
            return 0
        if args.cmd == "plot":
            from .plot import model_figure
            _dump({"status": "ok", "figure": model_figure(m, args.output)})
            return 0
        from .analysis import run
        res = run(m, keep_state=bool(args.figure))
        state = res.pop("_state", None)
        if args.figure:
            from .plot import result_figure
            res["figure"] = result_figure(m, res, state, args.figure)
        _dump(res, args.output)
        if args.output:
            _dump({"status": res["status"], "factor_of_safety": res["factor_of_safety"],
                   "output": str(args.output), **({"figure": res["figure"]} if args.figure else {})})
        return 0 if res["status"] == "ok" else 2
    except Exception as e:  # noqa: BLE001 - reported, never hidden
        _dump({"rift_version": __version__, "status": "internal_error",
               "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return 3


if __name__ == "__main__":
    sys.exit(main())
