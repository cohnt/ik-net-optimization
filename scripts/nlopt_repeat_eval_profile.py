"""How much NLopt solve time goes to re-evaluating a constraint at the point it was last evaluated at.

Bounds what drake#25426 ("Avoid redundant evaluations in NloptSolver") can save us, measured on the
pinned Drake with no change to Drake. Drake's NLopt wrapper hands each two-sided constraint to NLopt
as two (three with equality rows) constraints and evaluates the whole binding for each; #25426 keeps
the last point's result instead. Here every call of `IKFlowProgram.EvalAllConstraints` is timed, and
a call whose (binding, values, gradient block) equals that binding's previous call is a REPEAT: the
time #25426 would remove. Costs are not instrumented (the wrapper evaluates each cost once per point).

    python scripts/nlopt_repeat_eval_profile.py scripts/panda/panda_benchmark.py <benchmark args>

Writes results/nlopt_repeat_profile/<--tag>.json (per program class: solve seconds, eval calls and
seconds, repeat calls and seconds) and prints it. A measurement tool only; nothing imports it.
"""
import atexit
import json
import os
import runpy
import sys
import time
from collections import defaultdict

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from pydrake.autodiffutils import AutoDiffXd, ExtractGradient, ExtractValue  # noqa: E402
from src import generic_program as gp  # noqa: E402

STATS = defaultdict(lambda: defaultdict(float))
LAST = {}  # (program id, binding key) -> key of that binding's previous point


def _point_key(vars):
    a = np.asarray(vars)
    if a.dtype == object and a.size and isinstance(a.flat[0], AutoDiffXd):
        return ExtractValue(a).tobytes() + b"|" + ExtractGradient(a).tobytes()
    return np.asarray(a, dtype=float).tobytes()


_orig_eval = gp.IKFlowProgram.EvalAllConstraints
_orig_solve = gp.IKFlowProgram.Solve


def _eval(self, vars, constraints=None):
    s = STATS[type(self).__name__]
    binding = (id(self), None if constraints is None else tuple(id(c) for c in constraints))
    key = _point_key(vars)
    repeat = LAST.get(binding) == key
    LAST[binding] = key
    t0 = time.perf_counter()
    out = _orig_eval(self, vars, constraints)
    dt = time.perf_counter() - t0
    s["eval_calls"] += 1
    s["eval_s"] += dt
    if repeat:
        s["repeat_calls"] += 1
        s["repeat_s"] += dt
    return out


def _solve(self):
    s = STATS[type(self).__name__]
    t0 = time.perf_counter()
    try:
        return _orig_solve(self)
    finally:
        s["solves"] += 1
        s["solve_s"] += time.perf_counter() - t0


gp.IKFlowProgram.EvalAllConstraints = _eval
gp.IKFlowProgram.Solve = _solve


def _report():
    out = {}
    for cls, s in STATS.items():
        d = dict(s)
        if d.get("solve_s"):
            d["eval_share_of_solve"] = d.get("eval_s", 0.0) / d["solve_s"]
            d["repeat_share_of_solve"] = d.get("repeat_s", 0.0) / d["solve_s"]
        out[cls] = d
    tag = "untagged"
    if "--tag" in sys.argv:
        tag = sys.argv[sys.argv.index("--tag") + 1]
    path = os.path.join(REPO, "results", "nlopt_repeat_profile", f"{tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print("NLOPT_REPEAT_PROFILE", json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    atexit.register(_report)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
