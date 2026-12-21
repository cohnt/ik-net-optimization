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


GROUPS = {"fast": [checks]}


def main():
    _tiers.run(GROUPS)
    print(f"\n{CHECKS[0] - len(FAILURES)}/{CHECKS[0]} checks passed")
    if FAILURES:
        sys.exit(1)


if __name__ == "__main__":
    main()
