"""Readout of the AL-SVGD runaway-coupling smoke (cluster/gen_svgd_variants_manifest.py, stage mb_SVGDV_).

Arms: `base` (the pin) and the 2^3 factorial of R (svgd_resample=drop), B
(svgd_bandwidth_particles=in_range), C (svgd_runaway_check=step); singles first. Every arm is read
against the SAME-RUN `base` on the same cells:

  MOBILE  per row (robot, task, rule): success /16, clock stops, mean wall; pooled over the far
          rows and over the facing controls: success, exact McNemar against base (wins/losses/p).
          Particle lives (svgd_particle_log), pooled over far rows: the hazard (resamples or drops
          per 1000 inner steps) of particles BORN inside the chart's training workspace (reach at
          the draw below the robot's workspace max, results/mobile_reach_probe.json) and of those
          born outside, and how often particle 0's first life (the cell's own start) survived.
  FIXED   per record row (R29 pin4 learned / R30 pin4kq joint space): success /480, McNemar
          against base, median cost on cells both solved (ratio to base; the seed band is
          0.94-1.10), mean wall ratio.

Usage: python scripts/report_svgd_variants.py [--probe results/mobile_reach_probe.json]
"""

import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from report_mobile import mcnemar, shared_cost_ratio, stops  # noqa: E402

ARMS = ["base", "R", "B", "C", "RB", "RC", "BC", "RBC"]
MOB = re.compile(r"^mb_SVGDV_(?P<robot>.+?)_n\d_(?P<task>mug|pose)_(?P<rule>uniform|home|facing)_svgdL_(?P<arm>[A-Za-z]+)$")
FIX = re.compile(r"^mb_SVGDV_(?P<row>.+_native)_(?P<tok>pin4|pin4kq)_(?P<arm>[A-Za-z]+)$")
CHART = {"panda": "panda", "iiwa": "iiwa14", "screw7_p050": "screw7_p050", "soft12": "soft12"}


def load():
    mob, fix = {}, {}
    for d in sorted(glob.glob(os.path.join(REPO, "results/*/benchmark/mb_SVGDV_*"))):
        name = os.path.basename(d)
        f = os.path.join(d, "summary.json")
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        recs = [r for v in s["records"].values() for r in v]
        hw = (s["metadata"].get("gpu_name"), s["metadata"].get("cpu_model"))
        m = MOB.match(name)
        if m:
            mob.setdefault((m["robot"], m["task"], m["rule"]), {})[m["arm"]] = (recs, hw)
            continue
        m = FIX.match(name)
        if m:
            fix.setdefault((m["row"], m["tok"]), {})[m["arm"]] = (recs, hw)
    return mob, fix


def ok(recs):
    return sum(bool(r["feasible"]) for r in recs)


def pooled(rows, arm):
    a, b, n_ok, n_base, n = 0, 0, 0, 0, 0
    for by in rows:
        if arm not in by or "base" not in by:
            continue
        w, l, _ = mcnemar(by[arm][0], by["base"][0])
        a, b = a + w, b + l
        n_ok += ok(by[arm][0]); n_base += ok(by["base"][0]); n += len(by[arm][0])
    k = min(a, b)
    p = min(1.0, 2 * sum(math.comb(a + b, i) for i in range(k + 1)) / 2 ** (a + b)) if a + b else 1.0
    return n_ok, n_base, n, a, b, p


def hazard(rows, arm, rmax_of):
    agg = {"in": [0, 0], "out": [0, 0]}
    p0 = {"in": [0, 0], "out": [0, 0]}
    for (robot, _, _), by in rows:
        if arm not in by:
            continue
        rmax = rmax_of[CHART[robot]]
        for r in by[arm][0]:
            L = (r.get("svgd") or {}).get("particle_log")
            if not L or not L.get("bin_lo_m"):
                continue
            for lo, d, s in zip(L["bin_lo_m"], L["deaths"], L["steps"]):
                side = "in" if lo + 0.1 <= rmax else "out" if lo >= rmax else None
                if side:
                    agg[side][0] += d
                    agg[side][1] += s
            q = L.get("particle0") or {}
            if "reach" in q and "died" in q:
                side = "in" if q["reach"] < rmax else "out"
                p0[side][0] += int(not q["died"])
                p0[side][1] += 1
    fmt = lambda d, s: f"{1000 * d / s:7.1f}" if s else "    n/a"
    return (fmt(*agg["in"]), fmt(*agg["out"]),
            f"{p0['in'][0]}/{p0['in'][1]}", f"{p0['out'][0]}/{p0['out'][1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=os.path.join(REPO, "results/mobile_reach_probe.json"))
    a = ap.parse_args()
    rmax_of = {r["robot"]: r["workspace_reach"]["max"] for r in json.load(open(a.probe))}
    mob, fix = load()
    hws = {hw for d in (mob, fix) for by in d.values() for _, hw in by.values()}
    print(f"hardware: {sorted(map(str, hws))}")

    if mob:
        print("\n== MOBILE: learned + AL-SVGD, 16 cells per row, 180 s (success / clock stops / mean wall s)")
        print(f"{'row':28s} " + " ".join(f"{x:>14s}" for x in ARMS))
        for key in sorted(mob, key=lambda k: (k[2] == "facing", k)):
            by = mob[key]
            cells = []
            for arm in ARMS:
                if arm not in by:
                    cells.append(f"{'-':>14s}")
                    continue
                recs = by[arm][0]
                wall = st.mean(min(r["wall_time"], 180.0) for r in recs)
                cells.append(f"{ok(recs):2d}/{len(recs)} {stops(recs):2d} {wall:5.0f}")
            print(f"{' '.join(key):28s} " + " ".join(cells))
        far = [by for k, by in mob.items() if k[2] != "facing"]
        ctl = [by for k, by in mob.items() if k[2] == "facing"]
        farp = [(k, by) for k, by in mob.items() if k[2] != "facing"]
        print("\n   pooled against the same-run base (arm solved / base solved / cells; McNemar arm-only / base-only, p)")
        print(f"   {'arm':5s} {'far rows':>40s} {'facing controls':>40s}   hazard/1000 steps born in / out; p0 survived in / out")
        for arm in ARMS:
            f = pooled(far, arm)
            c = pooled(ctl, arm)
            hz = hazard(farp, arm, rmax_of)
            print(f"   {arm:5s} {f[0]:4d}/{f[1]:4d}/{f[2]:4d} +{f[3]:3d} -{f[4]:3d} p={f[5]:.1e}"
                  f"   {c[0]:4d}/{c[1]:4d}/{c[2]:4d} +{c[3]:3d} -{c[4]:3d} p={c[5]:.1e}"
                  f"   {hz[0]} {hz[1]};  {hz[2]:>7s} {hz[3]:>7s}")

    if fix:
        print("\n== FIXED-BASE inertness: R29 pin4 (learned) / R30 pin4kq (joint space), 480 cells, against the same-run base")
        print("   per arm: success (McNemar +arm-only -base-only p), cost ratio on shared cells, mean wall ratio")
        for key in sorted(fix):
            by = fix[key]
            if "base" not in by:
                print(f"{key}: no base yet")
                continue
            B = by["base"][0]
            wb = st.mean(r["wall_time"] for r in B)
            out = [f"base {ok(B)}/{len(B)} wall {wb:.2f}s"]
            for arm in ARMS[1:]:
                if arm not in by:
                    continue
                X = by[arm][0]
                w, l, p = mcnemar(X, B)
                cr, _ = shared_cost_ratio(B, X)
                wr = st.mean(r["wall_time"] for r in X) / wb
                out.append(f"{arm} {ok(X)} +{w}-{l} p={p:.2g} c{cr:.2f} w{wr:.2f}" if cr else
                           f"{arm} {ok(X)} +{w}-{l} p={p:.2g} c-- w{wr:.2f}")
            print(f"{key[0][:40]:40s} {key[1]:6s} " + " | ".join(out))


if __name__ == "__main__":
    main()
