"""scripts/report_mobile.py on synthetic records: levels, the C arm, and the verdict rule it shares
with scripts/report_obstacles.py (no verdict at a budget; the aggregate verdict for a clock-bound
loser).

    python tests/test_report_mobile.py
Tiers (tests/_tiers.py): the default `fast` runs in ~1 s on one CPU core; no `slow` group.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import _tiers                                                             # noqa: E402
import report_mobile as rm                                                # noqa: E402

FAILURES = []
CHECKS = [0]


def check(name, condition, detail=""):
    CHECKS[0] += 1
    if condition:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}\n          {detail}")
        FAILURES.append(name)


def recs(n_ok, n, wall, clock_stops=0, itcap=0, error=0):
    """n cells, the first n_ok feasible; the LAST clock_stops / itcap / error cells stopped so."""
    out = []
    for i in range(n):
        r = dict(target=i // 8, guess=i % 8, feasible=i < n_ok, wall_time=wall, cost=1.0,
                 fail_reason="" if i < n_ok else "constraint")
        j = n - 1 - i
        if j < clock_stops:
            r["timed_out"] = True
        elif j < clock_stops + itcap:
            r["hit_iteration_cap"] = True
        elif j < clock_stops + itcap + error:
            r["fail_reason"] = "error"
        out.append(r)
    return out


def checks():
    check("level: plain mobile is none", rm.level_of({"scene_mode": "mobile"}) == "none")
    check("level: per-target spheres", rm.level_of(
        {"scene_mode": "mobile", "obstacles": {"family": "per_target", "n": 64}}) == "obst64")
    check("level: pillar rung", rm.level_of({"scene_mode": "mobile_pillars_r120",
                                             "obstacles": {"family": "none"}}) == "r120")
    check("level: pilot metadata (no obstacles field)", rm.level_of({"scene_mode": "mobile"}) == "none")
    check("variant: step_fused is C", rm.variant_of({"overrides": {"svgd_runaway_check": "step_fused"}}) == "C")
    check("variant: step is C", rm.variant_of({"overrides": {"svgd_runaway_check": "step"}}) == "C")
    check("variant: default is base", rm.variant_of({"overrides": {"svgd_kernel": "bcz"}}) == "")

    def v(P, X):
        a, b, p = rm.mcnemar(P, X)
        return rm.verdict_text(P, X, "B", a, b, p)

    fast_ok = recs(60, 64, 5.0)
    check("unflagged significant win", v(fast_ok, recs(20, 64, 5.0)) == "P", v(fast_ok, recs(20, 64, 5.0)))
    check("unflagged tie", v(fast_ok, recs(59, 64, 5.0)) == "tie")
    clock_loser = recs(20, 64, 170.0, clock_stops=40)
    got = v(clock_loser, fast_ok)
    check("clock-bound P loses to a fast unflagged arm: aggregate verdict for it",
          got.startswith("B in aggregate (P clock-bound, wall"), got)
    check("... not when the winner is under 2x faster",
          v(recs(20, 64, 170.0, clock_stops=40), recs(60, 64, 100.0)) == "no verdict")
    check("... not when the winner is itself flagged",
          v(clock_loser, recs(60, 64, 10.0, clock_stops=0, itcap=0, error=1)) == "no verdict")
    check("a clock-bound WINNER gets no verdict",
          v(recs(60, 64, 170.0, clock_stops=30), recs(10, 64, 5.0)) == "no verdict")
    check("an iteration-budget-bound loser gets no verdict",
          v(recs(20, 64, 50.0, itcap=40), fast_ok) == "no verdict")


def _write(root, tag, robot_dir, meta, records):
    import json
    d = os.path.join(root, "results", robot_dir, "benchmark", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "summary.json"), "w") as fh:
        json.dump({"metadata": meta, "records": records}, fh)


def checks_paired():
    """--paired-prefix: learned from the paired twins, joint space from the native runs."""
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        base = dict(mobile_base=True, robot="iiwa14", task="mug", scene_mode="mobile",
                    base_start="uniform", grid_hash="g1", scene_fingerprint="s1")
        for solver in ("svgd", "ipopt"):
            _write(root, f"mb_FULLB_iiwa_mug_none_uniform_{solver}", "iiwa",
                   dict(base, solver=solver, start="native"),
                   {"learned": recs(10, 16, 1.0), "numerical": recs(5, 16, 1.0)})
            _write(root, f"mb_FULLBP_iiwa_mug_none_uniform_{solver}", "iiwa",
                   dict(base, solver=solver, start="paired"), {"learned": recs(14, 16, 1.0)})
        native = rm.load(root, "mb_FULLB_")
        key = ("iiwa14", "mug", "none", "uniform")
        check("native: prefix mb_FULLB_ does not pick up the mb_FULLBP_ twins",
              sum(r["feasible"] for r in native[key][("learned", "svgd", "")][0]) == 10)
        rows = rm.load(root, "mb_FULLBP_", arms=("learned",), start="paired")
        rows = rm.load(root, "mb_FULLB_", arms=("numerical",), rows=rows)
        check("paired: learned columns read from the twins",
              sum(r["feasible"] for r in rows[key][("learned", "svgd", "")][0]) == 14)
        check("paired: joint space read from the native runs",
              sum(r["feasible"] for r in rows[key][("numerical", "ipopt", "")][0]) == 5)
        check("paired: no duplicate learned combination", len(rows[key]) == 4, sorted(rows[key]))
        try:
            rm.load(root, "mb_FULLB_", arms=("learned",), start="paired")
            refused = False
        except SystemExit:
            refused = True
        check("paired: a run whose start is not paired is refused", refused)
        _write(root, "mb_FULLG_iiwa_mug_none_uniform_svgd", "iiwa",
               dict(base, solver="svgd", start="native"), {"learned": recs(16, 16, 1.0)})
        import subprocess
        out = subprocess.run([sys.executable, os.path.join(os.path.dirname(rm.__file__), "report_mobile.py"),
                              "--root", root, "--prefix", "mb_FULLB_", "--override", "mb_FULLG_",
                              "--n-perm", "2"], capture_output=True, text=True).stdout
        check("override: the guarded run replaces the base learned run",
              "# override: 1 learned runs from mb_FULLG_" in out and "P  L+SVGD     16/16" in out, out)


GROUPS = {"fast": [checks, checks_paired]}


def main():
    _tiers.run(GROUPS)
    print(f"\n{CHECKS[0] - len(FAILURES)}/{CHECKS[0]} checks passed")
    if FAILURES:
        sys.exit(1)


if __name__ == "__main__":
    main()
