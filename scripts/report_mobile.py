"""The mobile-base pilot / scale-up tables: success, cost on shared cells, wall clock and
time-matched success, together, per robot x task x base-start rule (docs/notes-mobile-base.md).

The four combinations are {learned, joint space} x {AL-SVGD, IPOPT}, read from the runs whose tag
starts with `--prefix`. Pairing is only ever WITHIN the mobile grid: the four runs of one
(robot, task, rule) must carry one `grid_hash` and one `scene_fingerprint`, or the row is
refused. The fixed-base record is never paired with these rows (a different scene); compare it
marginally, by hand, from docs/svgd-2x2-tables.md.

    python scripts/report_mobile.py --prefix mb_PILOT_
    python scripts/report_mobile.py --prefix mb_FULLB_      # option B: levels none / obst64 / r120, the C arm
    python scripts/report_mobile.py --prefix mb_FULLB_ --paired-prefix mb_FULLBP_   # paired start

`--paired-prefix` reads the learned combinations (P, C, A) from the paired-start twins under that
prefix (every run must record `start = paired`) and the joint-space combinations (B, J) from the
`--prefix` runs, whose learned records are then ignored: joint space's two start protocols coincide,
so its native runs ARE its paired runs. The grid_hash / scene_fingerprint check still spans all
five, so a twin built on another grid refuses its row.

`--override PFX` (repeatable, native only) replaces learned combinations with the runs under PFX,
whole runs at a time: FULLB's 96 learned AL-SVGD rows re-run on the guarded FCL path (FULLG,
FULLGC, FULLGD; cluster/MOBILE_BASE_RUNBOOK.md) are read this way, the rest stay FULLB's:

    python scripts/report_mobile.py --prefix mb_FULLB_ --override mb_FULLG_ --override mb_FULLGC_ --override mb_FULLGD_

Rows are (robot, task, level, base rule); the level is `none`, `obst<n>` (per-target spheres) or the
pillar rung (`r120`), read from the run's metadata. The C arm (learned + AL-SVGD with
`svgd_runaway_check` step / step_fused) is its own combination, `C`.

Verdicts follow scripts/report_obstacles.py, so the mobile and fixed-base tables read alike: a run
with >= 24 cells at a budget, or any error cell, carries NO VERDICT; a CLOCK-BOUND run (>= 24 clock
stops, < 24 iteration-budget stops, no error cell) that LOSES at p < 0.05 to an unflagged arm with at
most half its mean wall gives the winner a verdict "in aggregate" (Thomas, 2026-12-09: a guiding
principle -- the reader still checks the premise of no bugs and fair engineering).

Columns per row:
  success     feasible cells / cells for each combination, `P` the proposed (learned + AL-SVGD);
  McNemar     P against each other combination on the same cells (P-only, other-only, exact p);
  cost        median reported cost of each combination on the cells it and P both solved,
              as a ratio to P's median there (N/A below 10 shared cells);
  wall        mean wall seconds per cell, clamped at the clock (`--cap`);
  matched     time-matched success of joint space under the same solver: restarts from the
              target's recorded starts inside the learned cell's wall, the running solve
              finishing (scripts/report_time_matched.py's rule);
  stops       cells at a budget (clock or step cap) -- read before calling any loss;
  reach       median start conditioning reach of the learned arm (metres from the arm base).
"""

import argparse
import glob
import json
import math
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_time_matched import portfolio_stats                            # noqa: E402
from report_obstacles import (NO_VERDICT_CELLS, aggregate_verdict, budget_split,  # noqa: E402
                              cells_at_budget)
from report_svgd_2x2 import wall as clamped_wall                               # noqa: E402

COMBOS = (("learned", "svgd", ""), ("learned", "svgd", "C"), ("learned", "ipopt", ""),
          ("numerical", "svgd", ""), ("numerical", "ipopt", ""))
NAMES = {("learned", "svgd", ""): "P  L+SVGD", ("learned", "svgd", "C"): "C  L+SVGD+C",
         ("learned", "ipopt", ""): "A  L+IPOPT", ("numerical", "svgd", ""): "B  J+SVGD",
         ("numerical", "ipopt", ""): "J  J+IPOPT"}
OPTIONAL = {("learned", "svgd", "C")}       # the pilot has no C arm


def level_of(m):
    """`none`, `obst<n>` or the pillar rung (`r120`) from a run's metadata."""
    mode = m.get("scene_mode") or "mobile"
    if "pillars_" in mode:
        return mode.split("pillars_", 1)[1]
    ob = m.get("obstacles") or {}
    return f"obst{ob['n']}" if ob.get("family") == "per_target" else "none"


def variant_of(m):
    return "C" if (m.get("overrides") or {}).get("svgd_runaway_check") in ("step", "step_fused") else ""


def load(root, prefix, arms=None, start=None, rows=None):
    """{(robot, task, level, rule): {combo: (records, grid_hash, scene_fingerprint)}} from the runs
    under `prefix`; only `arms` if given; `start` if given must be every run's recorded start."""
    rows = {} if rows is None else rows
    for f in sorted(glob.glob(os.path.join(root, "results", "*", "benchmark", f"{prefix}*",
                                           "summary.json"))):
        if "_shard" in f:
            continue
        with open(f) as fh:
            s = json.load(fh)
        m = s["metadata"]
        if not m.get("mobile_base"):
            continue
        if start is not None and m.get("start") != start:
            raise SystemExit(f"refused: {f} has start {m.get('start')!r}, expected {start!r}")
        key = (m.get("robot"), m["task"], level_of(m), m["base_start"])
        for arm, recs in s["records"].items():
            if arms is not None and arm not in arms:
                continue
            for r in recs:
                r.setdefault("target", r.get("target_index"))
                r.setdefault("guess", r.get("guess_index"))
            combo = (arm, m["solver"], variant_of(m))
            if combo in rows.setdefault(key, {}):
                raise SystemExit(f"refused: two runs for {key} {combo}")
            rows[key][combo] = (recs, m.get("grid_hash"), m.get("scene_fingerprint"))
    return rows


def _k(r):
    return (r["target"], r["guess"])


def mcnemar(a, b):
    bk = {_k(r): bool(r["feasible"]) for r in b}
    ap = sum(bool(r["feasible"]) and not bk[_k(r)] for r in a)
    bp = sum(bk[_k(r)] and not bool(r["feasible"]) for r in a)
    n, k = ap + bp, min(ap, bp)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return ap, bp, p


def shared_cost_ratio(P, X):
    xk = {_k(r): r for r in X}
    pairs = [(r["cost"], xk[_k(r)]["cost"]) for r in P
             if r["feasible"] and xk[_k(r)]["feasible"]
             and r.get("cost") is not None and xk[_k(r)].get("cost") is not None]
    if len(pairs) < 10:
        return None, len(pairs)
    return st.median(c for _, c in pairs) / st.median(c for c, _ in pairs), len(pairs)


def stops(recs):
    return cells_at_budget(recs)


def flags(recs):
    """(flagged, clock_bound) as scripts/report_obstacles.py decides them."""
    err = sum(r.get("fail_reason") == "error" for r in recs)
    clock, itb = budget_split(recs)
    return (cells_at_budget(recs) >= NO_VERDICT_CELLS or err > 0,
            clock >= NO_VERDICT_CELLS and itb < NO_VERDICT_CELLS and err == 0)


def verdict_text(P, X, name, a, b, p):
    """The comparison's word: P / the other / tie, `no verdict`, or the aggregate verdict."""
    fp, cp = flags(P)
    fx, cx = flags(X)
    if not (fp or fx):
        return "P" if (p < 0.05 and a > b) else (name if (p < 0.05 and b > a) else "tie")
    an = dict(flag={"P": fp, name: fx}, clock_bound={"P": cp, name: cx},
              wall={"P": clamped_wall(P), name: clamped_wall(X)})
    g = aggregate_verdict(an, "P", name, a, b, p, "P", name)
    if g is None:
        return "no verdict"
    return f"{g['word']} in aggregate ({g['loser']} clock-bound, wall {g['wall_ratio']:.1f}x)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--override", action="append", default=[],
                    help="native only: learned runs under this prefix replace the --prefix ones")
    ap.add_argument("--paired-prefix", default=None,
                    help="learned combinations from these paired-start twins, joint space from --prefix")
    ap.add_argument("--root", default=".")
    ap.add_argument("--cap", type=float, default=180.0)
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()
    if args.paired_prefix and args.override:
        raise SystemExit("--override is for native tables; the paired twins are already guarded")
    if args.paired_prefix:
        rows = load(args.root, args.paired_prefix, arms=("learned",), start="paired")
        rows = load(args.root, args.prefix, arms=("numerical",), rows=rows)
        print(f"# paired start: learned from {args.paired_prefix}*, joint space from {args.prefix}*")
    else:
        rows = load(args.root, args.prefix)
        for pfx in args.override:
            n = 0
            for key, combos in load(args.root, pfx, arms=("learned",)).items():
                if key not in rows:
                    raise SystemExit(f"refused: override {pfx} has a row {key} the base lacks")
                for combo, v in combos.items():
                    if combo not in rows[key]:
                        raise SystemExit(f"refused: override {pfx} {key} {combo} replaces nothing")
                    rows[key][combo] = v
                    n += 1
            print(f"# override: {n} learned runs from {pfx}*")
    rng = np.random.default_rng(0)
    for key in sorted(rows, key=lambda k: tuple(str(x) for x in k)):
        runs = rows[key]
        missing = [c for c in COMBOS if c not in runs and c not in OPTIONAL]
        hashes = {v[1] for v in runs.values()}
        fps = {v[2] for v in runs.values()}
        print(f"\n== {key[0]} {key[1]} {key[2]} base={key[3]}"
              + (f"  (missing {missing})" if missing else ""))
        if len(hashes) != 1 or len(fps) != 1:
            print(f"   REFUSED: grid hashes {hashes}, scene fingerprints {fps}")
            continue
        P = runs.get(("learned", "svgd", ""), (None,))[0]
        for combo in COMBOS:
            if combo not in runs:
                continue
            recs = runs[combo][0]
            n_ok = sum(bool(r["feasible"]) for r in recs)
            wall = np.mean([min(r["wall_time"], args.cap) for r in recs])
            line = f"   {NAMES[combo]:<11} {n_ok:>4}/{len(recs):<4} wall {wall:7.2f}s  stops {stops(recs):>3}"
            if P is not None and combo != ("learned", "svgd", ""):
                a, b, p = mcnemar(P, recs)
                ratio, n_sh = shared_cost_ratio(P, recs)
                line += (f"  McNemar P-only {a:>3} other-only {b:>3} p={p:.3g}"
                         f" [{verdict_text(P, recs, NAMES[combo].split()[0], a, b, p)}]"
                         f"  cost/P {('%.2f' % ratio) if ratio else 'N/A'} (n={n_sh})")
            if combo[0] == "learned" and ("numerical", combo[1], "") in runs:
                tm = portfolio_stats(recs, runs[("numerical", combo[1], "")][0], args.n_perm, rng,
                                     cap=args.cap)
                line += f"  matched J {tm['J_match']:.3f} (starved {tm['starved']:.2f})"
            if combo[0] == "learned":
                reach = [r.get("start_conditioning_reach") for r in recs
                         if r.get("start_conditioning_reach") is not None]
                if reach:
                    line += f"  reach {st.median(reach):.2f} m"
            print(line)


if __name__ == "__main__":
    main()
