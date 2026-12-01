"""Mobile-base step 1, part B: pilot outcome against the start's conditioning reach.

Every arm of a cell starts its base at the same place, so the learned arm's
`start_conditioning_reach` (|X_WA(b0)^-1 X(c0)| position, metres) labels the cell for all four
combinations; joint-space cells are matched to it by (rule, target, guess), base start checked.
Reach is binned against the chart's training-workspace maximum (`mobile_reach_probe.py`).

Usage:  python scripts/mobile_reach_cells.py [--probe results/mobile_reach_probe.json]
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
NAME = re.compile(r"mb_PILOT_(?P<robot>.+)_n\d_(?P<task>mug|pose)_(?P<rule>uniform|facing|home)_"
                  r"(?P<solver>ipopt|svgdL|svgdJ)$")
CHART_OF = {"panda": "panda", "iiwa": "iiwa14", "screw7_p050": "screw7_p050", "soft12": "soft12"}
BINS = [(0.0, 0.9, "<0.9"), (0.9, 1.1, "0.9-1.1"), (1.1, 1.5, "1.1-1.5"), (1.5, 9.9, ">1.5")]
COMBOS = [("learned", "svgd"), ("learned", "ipopt"), ("numerical", "svgd"), ("numerical", "ipopt")]


def Load(prefix):
    cells = defaultdict(dict)        # (robot, task, rule, target, guess) -> {(arm, solver): rec}
    for d in sorted(glob.glob(os.path.join(REPO_ROOT, f"results/*/benchmark/{prefix}*"))):
        m = NAME.match(os.path.basename(d))
        if not m:
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        solver = "svgd" if m["solver"].startswith("svgd") else "ipopt"
        for arm, recs in s["records"].items():
            for r in recs:
                key = (m["robot"], m["task"], m["rule"], r["target"], r["guess"])
                cells[key][(arm, solver)] = r
    return cells


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="mb_PILOT_")
    p.add_argument("--probe", default=os.path.join(REPO_ROOT, "results/mobile_reach_probe.json"))
    a = p.parse_args()
    rmax = {r["robot"]: r["workspace_reach"]["max"] for r in json.load(open(a.probe))}
    cells = Load(a.prefix)

    rows = []
    for key, by in cells.items():
        lr = by.get(("learned", "svgd")) or by.get(("learned", "ipopt"))
        reach = lr["start_conditioning_reach"]
        b0 = np.asarray(lr["base_start"])
        for rec in by.values():
            assert np.allclose(np.asarray(rec["base_start"]), b0), key
        sv = by.get(("learned", "svgd"), {}).get("svgd") or {}
        it = by.get(("learned", "svgd"), {}).get("iterations") or 0
        rows.append({"robot": key[0], "task": key[1], "rule": key[2], "reach": reach,
                     "rel": reach / rmax[CHART_OF[key[0]]],
                     "ok": {c: bool(by[c]["feasible"]) for c in COMBOS if c in by},
                     "resample": (sv.get("n_resampled", 0) / max(it, 1) / sv["n_particles"])
                     if sv else None})

    print("workspace max reach (m): " + ", ".join(f"{k} {v:.2f}" for k, v in rmax.items()))
    print("\nStart reach / workspace max, per cell, by rule (median [min, max]):")
    for rule in ("facing", "home", "uniform"):
        rel = np.array([r["rel"] for r in rows if r["rule"] == rule])
        print(f"  {rule:8s} {np.median(rel):.2f} [{rel.min():.2f}, {rel.max():.2f}]  "
              f"outside (>1): {np.mean(rel > 1):.0%}")

    hdr = "  ".join(f"{a[:1].upper()}+{s:5s}" for a, s in COMBOS)
    for scope, sel in (("all rules pooled", lambda r: True),
                       ("home only (every particle at one base)", lambda r: r["rule"] == "home"),
                       ("uniform only", lambda r: r["rule"] == "uniform")):
        print(f"\nSuccess by start reach / workspace max -- {scope}.  L = learned, N = joint space")
        print(f"{'robot':12s} {'task':4s} {'bin':8s} {'n':>4s}  {hdr}  resample/iter (L+svgd)")
        for robot in ("panda", "iiwa", "screw7_p050", "soft12"):
            for task in ("mug", "pose"):
                for lo, hi, lab in BINS:
                    rs = [r for r in rows if r["robot"] == robot and r["task"] == task
                          and lo <= r["rel"] < hi and sel(r)]
                    if not rs:
                        continue
                    succ = "  ".join(f"{np.mean([r['ok'][c] for r in rs]):7.0%}" for c in COMBOS)
                    res = [r["resample"] for r in rs if r["resample"] is not None]
                    print(f"{robot:12s} {task:4s} {lab:8s} {len(rs):4d}  {succ}  "
                          f"{np.median(res):.3f}")


if __name__ == "__main__":
    main()
