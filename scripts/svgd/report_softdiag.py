"""Readout of stage SOFTDIAG (docs/notes-mobile-base.md): why learned + AL-SVGD collapses on the soft
PCS arm with the mobile base.  Reads collected files only; runs nothing.

  persisted   the campaign's own cells (FULLB / FULLBP / the guard re-runs, and the fixed base):
              steps, milliseconds per inner step, redraws, feasible particles, stop reasons.
  census      `census_*.jsonl` of cluster/softdiag_cpu_job.sh: what the guard and the kernel see of a
              runaway particle, at the draw and one step later, on three robots.
  dose        how many of a swarm's in-range particles ONE step loses, by how many huge runaways
              (past the guard's 1e3) the draw holds.
  facing      each facing target's share of runaway draws against its recorded solves out of 8, and
              the number of runaway-free swarms a failing cell's ~1,300 redraws are expected to hold.
  rollout     `roll_*.jsonl`: the same draw under four dynamics, and what runaway neighbours do to an
              in-range particle's step.
  arms        the causal arms (cluster/manifest_mb_softdiag.txt) against FULLB's record on the same cells.

Usage:  python scripts/svgd/report_softdiag.py --data results/softdiag/<stamp> \
            [--results results] [--sections persisted,census,dose,facing,rollout,arms]
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
RUNAWAY, GUARD = 10.0, 1e3
REACH_BINS = [(0, .6), (.6, .8), (.8, .94), (.94, 1.2), (1.2, 1.6), (1.6, 9)]
CHECKS = 1300               # outer checks a failing soft12 cell runs in 180 s (persisted section)
SECTIONS = ("persisted", "census", "dose", "facing", "rollout", "arms")


def summary(results, tag):
    for d in glob.glob(os.path.join(results, "*", "benchmark", tag)):
        path = os.path.join(d, "summary.json")
        if os.path.exists(path):
            with open(path) as fh:
                return json.load(fh)
    return None


def fielded(results, row):
    """The campaign's record of a native P row: the guarded re-run where there is one."""
    for prefix in ("mb_FULLG_", "mb_FULLGC_", "mb_FULLGD_", "mb_FULLB_"):
        s = summary(results, prefix + row)
        if s is not None:
            return prefix + row, s
    raise SystemExit(f"no collected run for {row}")


def lines(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            out += [json.loads(line) for line in fh]
    return out


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else float("nan")


def persisted(a):
    print("\n== persisted cells: learned + AL-SVGD (P)\n"
          f"{'run':52s} {'solved':>8s} {'clock':>6s} {'outer':>6s} {'ms/inner':>9s} "
          f"{'redraws/check/particle':>23s} {'feasible particles':>19s}")
    tags = ["mb_SVGDV_soft12_n6_svgd_posetip_480_180_native_pin4_base",
            "mb_SVGDV_soft12_n6_svgd_mugshelf_480_180_native_pin4_base"]
    tags += [f"{p}soft12_n6_{t}_none_{r}_svgdL" for t in ("pose", "mug") for r in ("uniform", "facing")
             for p in ("mb_FULLB_", "mb_FULLGC_", "mb_FULLBP_")]
    tags += [f"{p}{r}_pose_none_uniform_svgdL" for r in ("panda_n6", "iiwa_n4", "screw7_p050_n6", "cusp7_n6")
             for p in ("mb_FULLB_", "mb_FULLG_", "mb_FULLGC_")]
    for tag in tags:
        s = summary(a.results, tag)
        if s is None:
            continue
        rs = [r for r in s["records"]["learned"] if (r.get("svgd") or {}).get("inner_steps")]
        for name, sel in (("solved", True), ("failed", False)):
            c = [r["svgd"] for r in rs if bool(r["feasible"]) is sel]
            if not c:
                continue
            print(f"{tag:52s} {name[:6]:>6s} {len(c):3d} {sum(v['stop_reason'] == 'wall_clock' for v in c):4d} "
                  f"{med([v['iterations'] for v in c]):6.0f} "
                  f"{med([1e3 * v['phase_times']['swarm'] / v['inner_steps'] for v in c]):9.1f} "
                  f"{med([v['n_resampled'] / v['iterations'] / v['n_particles'] for v in c]):23.2f} "
                  f"{med([v['n_feasible'] for v in c]):19.0f}")


    s = summary(a.results, "mb_FULLBP_soft12_n6_pose_none_uniform_svgdL")
    rs = s["records"]["learned"]
    print(f"\npaired start, pose uniform: the cells' own start reach is at most "
          f"{max(r['start_conditioning_reach'] for r in rs):.2f} m; solved {sum(bool(r['feasible']) for r in rs)}/{len(rs)}")
    print("variant C, uniform rows: solved cells, how many of them converged, median feasible particles at the stop")
    for t in ("pose", "mug"):
        for lev in ("none", "obst64", "r120"):
            s = summary(a.results, f"mb_FULLB_soft12_n6_{t}_{lev}_uniform_svgdLC")
            ok = [r["svgd"] for r in s["records"]["learned"] if r["feasible"]]
            print(f"  {t} {lev:7s} {len(ok):3d}  {sum(v['stop_reason'] == 'converged' for v in ok)}  "
                  f"{med([v['n_feasible'] for v in ok]):.0f}")


def stack(rows, when):
    keys = ("reach", "cfg_inf", "plant_inf", "guard_passes", "kernel_counts")
    return {k: np.concatenate([np.asarray(r[when][k]) for r in rows]) for k in keys}


def census(a):
    names = sorted({os.path.basename(p).split(".")[0] for p in glob.glob(f"{a.data}/census_*.jsonl")})
    print("\n== census of the native swarm (all particles pooled; runaway = |arm configuration|_inf > 10)\n"
          f"{'row':38s} {'when':6s} {'cells':>5s} {'reach med':>9s} {'runaway':>8s} {'>1e3':>6s} "
          f"{'of runaways: guard stops':>25s} {'kernel still counts':>20s}")
    for name in names:
        rows = lines(f"{a.data}/{name}.*.jsonl")
        for when in ("draw", "step1"):
            c = stack(rows, when)
            run = c["cfg_inf"] > RUNAWAY
            fin = run & np.isfinite(c["cfg_inf"])
            print(f"{name[7:]:38s} {when:6s} {len(rows):5d} {np.median(c['reach']):9.2f} {run.mean():8.1%} "
                  f"{(c['cfg_inf'] > GUARD).mean():6.1%} "
                  f"{(~c['guard_passes'][run]).mean() if run.any() else float('nan'):25.1%} "
                  f"{c['kernel_counts'][run].mean() if run.any() else float('nan'):20.1%}"
                  f"   (non-finite {np.mean(run & ~fin):.1%}, runaways per swarm "
                  f"{np.median([np.sum(np.asarray(r[when]['cfg_inf']) > RUNAWAY) for r in rows]):.0f}/{rows[0]['n']})")
    print("\n   size of the runaways at the draw, p10 / p50 / p90: |arm configuration|_inf, and |plant vector|_inf (the guard's)")
    for name in names:
        c = stack(lines(f"{a.data}/{name}.*.jsonl"), "draw")
        run = c["cfg_inf"] > RUNAWAY
        if run.any():
            print(f"{name[7:]:38s} " + "    ".join(" / ".join(f"{v:.3g}" for v in np.percentile(c[k][run], [10, 50, 90]))
                                                   for k in ("cfg_inf", "plant_inf")))
    print("\n   the wrapper's checks, two outer checks per cell: particles redrawn of 128, isolated, feasible")
    for r in lines(f"{a.data}/solves_chk_*.jsonl"):
        print(f"   {r['softdiag']:7s} {r['n_resampled']:4d} {r['counts']['isolated']:4d} {r['n_feasible']:3d}")
    print("\n   runaway share at the draw, by arm-frame conditioning reach (m)")
    print(f"{'row':38s} " + " ".join(f"{lo:.2f}-{hi:.2f}".rjust(14) for lo, hi in REACH_BINS))
    for name in names:
        c = stack(lines(f"{a.data}/{name}.*.jsonl"), "draw")
        cells = []
        for lo, hi in REACH_BINS:
            k = (c["reach"] >= lo) & (c["reach"] < hi)
            cells.append(f"{(c['cfg_inf'][k] > RUNAWAY).mean():.0%} of {k.sum()}" if k.any() else "-")
        print(f"{name[7:]:38s} " + " ".join(v.rjust(14) for v in cells))


def dose(a):
    print("\n== one step of the pin: in-range particles lost, by the number past 1e3 in the same draw")
    for label, pat in (("soft12, every row", "census_soft12_*"), ("screw", "census_screw_*"),
                       ("panda", "census_panda_*")):
        by = defaultdict(list)
        for r in lines(f"{a.data}/{pat}.jsonl"):
            d, one = np.asarray(r["draw"]["cfg_inf"]), np.asarray(r["step1"]["cfg_inf"])
            inside = d <= RUNAWAY
            if inside.any():
                by[int((d > GUARD).sum())].append((inside & (one > RUNAWAY)).sum() / inside.sum())
        print(f"  {label}")
        for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 40), (41, 64)):
            v = np.array([x for k, l in by.items() if lo <= k <= hi for x in l])
            if v.size:
                print(f"    {lo:2d}-{hi:2d}: {v.size:3d} swarms, lost: median {np.median(v):6.1%}  mean {v.mean():6.1%}"
                      f"   swarms losing over 90%: {(v > .9).mean():.0%}")


def ranks(v):
    v = np.asarray(v, float)
    order = np.sort(v)
    return np.array([(np.searchsorted(order, x, "left") + np.searchsorted(order, x, "right") - 1) / 2 for x in v])


def facing(a):
    print("\n== facing rows: a target's share of runaway particles against its recorded solves (of 8)")
    for task in ("pose", "mug"):
        tag, s = fielded(a.results, f"soft12_n6_{task}_none_facing_svgdL")
        solved, target_of = defaultdict(int), {}
        for r in s["records"]["learned"]:
            solved[r["target"]] += bool(r["feasible"])
            target_of[tuple(np.round(r["base_start"], 9))] = r["target"]
        share = {w: defaultdict(list) for w in ("draw", "step1")}
        missed = 0
        for row in lines(f"{a.data}/census_soft12_{task}_facing.*.jsonl"):
            ## The solver holds the start in float64, so a cell is found by its own base start.
            t = target_of.get(tuple(np.round(row["base_start"], 9)))
            if t is None:
                missed += 1
                continue
            for w in share:
                share[w][t].append(np.mean(np.asarray(row[w]["cfg_inf"]) > RUNAWAY))
        ts = sorted(share["draw"])
        clean = np.array([CHECKS * (1 - np.mean(share["draw"][t])) ** 64 for t in ts])
        got = np.array([solved[t] for t in ts])
        print(f"  {task}: {tag}, {len(share['draw'])} targets matched, {missed} cells unmatched")
        for w in share:
            ts = sorted(share[w])
            x, y = np.array([np.mean(share[w][t]) for t in ts]), np.array([solved[t] for t in ts])
            rho = np.corrcoef(ranks(x), ranks(y))[0, 1] if len(ts) > 2 else float("nan")
            bins = [(0, 1e-9), (1e-9, .05), (.05, .15), (.15, .3), (.3, .6), (.6, 1.01)]
            print(f"    {w:6s} Spearman {rho:+.2f}   " + "   ".join(
                f"{lo:.0%}-{min(hi, 1):.0%}: {y[(x >= lo) & (x < hi)].sum()}/{8 * ((x >= lo) & (x < hi)).sum()}"
                for lo, hi in bins if ((x >= lo) & (x < hi)).any()))
        print(f"    expected runaway-free swarms in {CHECKS} draws, (1 - share)^64 each:   " + "   ".join(
            f"{name}: {got[k].sum()}/{8 * k.sum()}" for name, k in (
                ("below 0.1", clean < .1), ("0.1-1", (clean >= .1) & (clean < 1)),
                ("1-10", (clean >= 1) & (clean < 10)), ("above 10", clean >= 10)) if k.any()))


def rollout(a):
    print("\n== rollouts from one draw, nothing redrawn: of the particles in range at the draw, how many "
          "stay in range\n   (median over cells, after 1 / 2 / 3 / 5 / 10 steps), and feasible particles after 10")
    for path in sorted(glob.glob(f"{a.data}/roll_*.jsonl")):
        rows = lines(path)
        print(f"  {os.path.basename(path)[5:-6]}: {len(rows)} cells, in range at the draw "
              f"{[r['rollout']['in_range_at_draw'] for r in rows]} of {rows[0]['n']}")
        for arm in ("pin", "iso1e3", "iso10", "none"):
            tr = [r["rollout"]["arms"][arm] for r in rows]
            kept = [med([t[k]["kept"] for t in tr]) for k in (0, 1, 2, 4, 9) if k < len(tr[0])]
            print(f"    {arm:7s} kept " + " / ".join(f"{k:.0f}" for k in kept)
                  + f"   feasible {[t[-1]['feasible'] for t in tr]}")
        first = [n for r in rows for n in r["rollout"]["neighbours"] if n["step"] == 0]
        if first:
            q = lambda key: med([n[key][1] for n in first if n[key]])
            print(f"    first step, in-range particles: |step| {q('step_pin'):.3g}, with the runaways left out "
                  f"{q('step_isolated'):.3g}, difference {q('from_runaways'):.3g}; leave the range "
                  f"{sum(n['left_range_pin'] for n in first)} v {sum(n['left_range_isolated'] for n in first)} "
                  f"of {sum(n['in_range'] for n in first)}")


def arms(a):
    _, ref = fielded(a.results, "soft12_n6_pose_none_uniform_svgdL")
    ref_cells = {(r["target"], r["guess"]): r for r in ref["records"]["learned"]}
    print("\n== causal arms, soft12 pose none uniform, 60 s clock (or a step cap, --arms); FULLB = the same cells at 180 s")
    for arm in ("iso1e3", "none") if not a.arms else ("pin", "iso1e3", "none"):
        rs = []
        paths = (glob.glob(f"{a.arms}/arms_{arm}_*.summary.json") if a.arms else
                 glob.glob(f"{a.gpu}/*/benchmark/mb_SOFTDIAG_soft12_n6_pose_none_uniform_{arm}/summary.json"))
        for path in sorted(paths):
            with open(path) as fh:
                s = json.load(fh)
            for key in ("grid_hash", "scene_fingerprint"):
                if s["metadata"][key] != ref["metadata"][key]:
                    raise SystemExit(f"{path}: {key} differs from FULLB's; not the same cells")
            rs += s["records"]["learned"]
        if not rs:
            print(f"  {arm}: not collected")
            continue
        sv = [r["svgd"] for r in rs]
        ok = [r["svgd"] for r in rs if r["feasible"]]
        print(f"  {arm:7s} {len(ok):2d}/{len(rs)} solved (FULLB "
              f"{sum(bool(ref_cells[r['target'], r['guess']]['feasible']) for r in rs)}/{len(rs)})  stops "
              f"{dict(sorted((k, sum(v['stop_reason'] == k for v in sv)) for k in {v['stop_reason'] for v in sv}))}  "
              f"outer checks when solved {med([v['iterations'] for v in ok]):.0f}  redraws/check/particle "
              f"{med([v['n_resampled'] / v['iterations'] / v['n_particles'] for v in sv]):.2f}  feasible particles "
              f"{med([v['n_feasible'] for v in sv]):.0f}")
        conv = [v["iterations"] for v in sv if v["stop_reason"] == "converged"]
        print(f"          converged: {min(conv, default=0)}-{max(conv, default=0)} outer checks, median {med(conv):.0f};  largest "
              f"violation Drake finds in a solution {max((r['max_violation'] for r in rs if r['feasible']), default=0):.1e}")
        logs = [os.path.join(os.path.dirname(p), "softdiag.jsonl") for p in paths]
        first = [next((i + 1 for i, n in enumerate(json.loads(line)["trace"]["n_feasible"]) if n > 0), None)
                 for log in logs if os.path.exists(log) for line in open(log)]
        if first:
            seen = [f for f in first if f]
            print(f"          first feasible particle at outer check {min(seen, default=0)}-{max(seen, default=0)}, median "
                  f"{med(seen):.0f} ({len(seen)}/{len(first)} cells)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="the collected softdiag/<stamp> directory")
    p.add_argument("--arms", default=None, help="the softdiag/<stamp> of SOFTDIAG_SET=arms, if the CPU arms were run; default the GPU runs")
    p.add_argument("--results", default=os.path.join(REPO_ROOT, "results"))
    p.add_argument("--gpu", default=os.path.join(REPO_ROOT, "results"), help="the results/ holding the GPU arms (mb_SOFTDIAG_*)")
    p.add_argument("--sections", default=",".join(SECTIONS))
    a = p.parse_args()
    for name in a.sections.split(","):
        if name in ("census", "dose", "facing", "rollout") and not a.data:
            continue
        globals()[name](a)


if __name__ == "__main__":
    main()
