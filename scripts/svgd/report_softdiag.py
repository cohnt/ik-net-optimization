"""Readout of stage SOFTDIAG (docs/notes-mobile-base.md): why learned + AL-SVGD collapses on the soft
PCS arm with the mobile base.  Reads collected files only; runs nothing.

  persisted   the campaign's own cells (FULLB / FULLBP / the guard re-runs, and the fixed base):
              steps, milliseconds per inner step, redraws, feasible particles, stop reasons.
  census      `census_*.jsonl` of cluster/softdiag_cpu_job.sh: what the guard and the kernel see of a
              runaway particle, at the draw and one step later, on three robots.
  facing      each facing target's share of runaway draws against its recorded solves out of 8.
  rollout     `roll_*.jsonl`: the same draw under four dynamics, and what runaway neighbours do to an
              in-range particle's step.
  gpu         the `mb_SOFTDIAG_*` runs against FULLB's record on the same cells.

Usage:  python scripts/svgd/report_softdiag.py --data results/softdiag/<stamp> \
            [--results results] [--sections persisted,census,facing,rollout,gpu]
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
SECTIONS = ("persisted", "census", "facing", "rollout", "gpu")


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
    print("\n   runaway share at the draw, by arm-frame conditioning reach (m)")
    print(f"{'row':38s} " + " ".join(f"{lo:.2f}-{hi:.2f}".rjust(14) for lo, hi in REACH_BINS))
    for name in names:
        c = stack(lines(f"{a.data}/{name}.*.jsonl"), "draw")
        cells = []
        for lo, hi in REACH_BINS:
            k = (c["reach"] >= lo) & (c["reach"] < hi)
            cells.append(f"{(c['cfg_inf'][k] > RUNAWAY).mean():.0%} of {k.sum()}" if k.any() else "-")
        print(f"{name[7:]:38s} " + " ".join(v.rjust(14) for v in cells))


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
        print(f"  {task}: {tag}, {len(share['draw'])} targets matched, {missed} cells unmatched")
        for w in share:
            ts = sorted(share[w])
            x, y = np.array([np.mean(share[w][t]) for t in ts]), np.array([solved[t] for t in ts])
            rho = np.corrcoef(ranks(x), ranks(y))[0, 1] if len(ts) > 2 else float("nan")
            bins = [(0, 1e-9), (1e-9, .05), (.05, .15), (.15, .3), (.3, .6), (.6, 1.01)]
            print(f"    {w:6s} Spearman {rho:+.2f}   " + "   ".join(
                f"{lo:.0%}-{min(hi, 1):.0%}: {y[(x >= lo) & (x < hi)].sum()}/{8 * ((x >= lo) & (x < hi)).sum()}"
                for lo, hi in bins if ((x >= lo) & (x < hi)).any()))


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


def gpu(a):
    _, ref = fielded(a.results, "soft12_n6_pose_none_uniform_svgdL")
    print("\n== GPU arms, soft12 pose none uniform (30 s clock) against FULLB on the same cells (180 s)")
    for arm in ("none", "iso1e3", "iso10", "inside"):
        s = summary(a.results, f"mb_SOFTDIAG_soft12_n6_pose_none_uniform_{arm}")
        if s is None:
            print(f"  {arm}: not collected")
            continue
        for key in ("grid_hash", "scene_fingerprint"):
            if s["metadata"][key] != ref["metadata"][key]:
                raise SystemExit(f"{arm}: {key} differs from FULLB's; not the same cells")
        rs = s["records"]["learned"]
        cells = {(r["target"], r["guess"]) for r in rs}
        base = [r for r in ref["records"]["learned"] if (r["target"], r["guess"]) in cells]
        sv = [r["svgd"] for r in rs if r.get("svgd")]
        print(f"  {arm:7s} {sum(bool(r['feasible']) for r in rs):2d}/{len(rs)} (FULLB "
              f"{sum(bool(r['feasible']) for r in base)}/{len(base)})  clock stops "
              f"{sum(v['stop_reason'] == 'wall_clock' for v in sv)}  outer {med([v['iterations'] for v in sv]):.0f}  "
              f"wall {med([r['wall_time'] for r in rs]):.2f} s  redraws/check/particle "
              f"{med([v['n_resampled'] / v['iterations'] / v['n_particles'] for v in sv]):.2f}  feasible particles "
              f"{med([v['n_feasible'] for v in sv]):.0f}  patch {s['metadata'].get('softdiag')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="the collected softdiag/<stamp> directory")
    p.add_argument("--results", default=os.path.join(REPO_ROOT, "results"))
    p.add_argument("--sections", default=",".join(SECTIONS))
    a = p.parse_args()
    for name in a.sections.split(","):
        if name in ("census", "facing", "rollout") and not a.data:
            continue
        globals()[name](a)


if __name__ == "__main__":
    main()
