"""Readout of the target-sampler identity + timing job (cluster/gen_sampler_identity_manifest.py).

    python scripts/report_sampler_identity.py --root DIR [--sources cluster/manifest_mb_sid_sources.txt]
        [--recorded FILE] [--json OUT]

Reads DIR/*/benchmark/mb_SID_<grid>_{plain,fast}/prepare.json and DIR/reach_bound/benchmark/
mb_REACH_*/reach.json. Per grid: grid_hash and rng_state_after of plain and fast (PASS when
both are equal), draws, per-draw time of each (sampling_seconds / drawn) and the speed-up,
and on the fixed base the grid_hash the collected run recorded (`--recorded`: lines
`<source tag> <grid_hash>`; `-` when that run is not available). An item without prepare.json
(timed out, or failed) prints MISSING. Exit status 0 only if every present pair is identical
and every recorded hash matches.
"""
import argparse
import glob
import json
import os
import re
import sys

NAME = re.compile(r"^mb_SID_(?P<grid>.+)_(?P<sampler>plain|fast)$")


def load(root):
    out = {}
    for f in glob.glob(os.path.join(root, "*", "benchmark", "mb_SID_*", "prepare.json")):
        m = NAME.match(os.path.basename(os.path.dirname(f)))
        if m:
            out[(m["grid"], m["sampler"])] = json.load(open(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sources", default=None)
    ap.add_argument("--recorded", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    data = load(a.root)
    sources = {}
    if a.sources:
        for line in open(a.sources):
            if line.strip() and not line.startswith("#"):
                g, s = line.split()
                sources[g] = s
    recorded = {}
    if a.recorded:
        for line in open(a.recorded):
            if line.strip():
                t, h = line.split()
                recorded[t] = h
    grids = sorted({g for g, _ in data} | set(sources))
    rows, bad, missing = [], 0, 0
    print(f"{'grid':36s} {'n':>3s} {'drawn':>10s} {'plain ms':>9s} {'fast ms':>8s} {'x':>5s}  "
          f"{'grid_hash':16s} {'same':>4s} {'rng':>4s} recorded")
    for g in grids:
        p, f = data.get((g, "plain")), data.get((g, "fast"))
        if p is None or f is None:
            missing += 1
            print(f"{g:36s} MISSING {'plain' if p is None else ''} {'fast' if f is None else ''}")
            rows.append(dict(grid=g, missing=True))
            continue
        tp, tf = p.get("target_stats") or {}, f.get("target_stats") or {}
        same = p.get("grid_hash") == f.get("grid_hash")
        rng = (tp.get("rng_state_after") is not None
               and tp.get("rng_state_after") == tf.get("rng_state_after"))
        mp = 1e3 * tp.get("sampling_seconds", float("nan")) / max(tp.get("drawn", 1), 1)
        mf = 1e3 * tf.get("sampling_seconds", float("nan")) / max(tf.get("drawn", 1), 1)
        src = sources.get(g, "-")
        rec = recorded.get(src)
        h = str(p.get("grid_hash"))
        ## Older runs recorded the hash without the task suffix (`-mug` / `-pose`).
        rec_ok = None if rec is None else (rec == h or ("-" not in rec
                                                       and h.split("-")[0] == rec))
        ok = same and rng and rec_ok is not False
        bad += not ok
        print(f"{g:36s} {tp.get('accepted', 0):3d} {tp.get('drawn', 0):10d} {mp:9.3f} {mf:8.3f} "
              f"{mp / mf:5.1f}  {str(p.get('grid_hash')):16s} {'yes' if same else 'NO':>4s} "
              f"{'yes' if rng else 'NO':>4s} "
              + ("-" if rec_ok is None else ("matches" if rec_ok else f"DIFFERS ({rec})")))
        rows.append(dict(grid=g, n=tp.get("accepted"), drawn=tp.get("drawn"),
                         ms_per_draw_plain=mp, ms_per_draw_fast=mf, grid_hash=p.get("grid_hash"),
                         same_grid=same, same_rng=rng, recorded=rec, recorded_ok=rec_ok,
                         batch_fk_max_err=tf.get("batch_fk_max_err"),
                         reach_bound=tf.get("reach_bound"),
                         fast_rejections={k: tf.get(k) for k in ("reach_rejected",
                                          "containment_rejected", "collision_rejected",
                                          "penetration_rejected")}))
    reach = []
    for fn in sorted(glob.glob(os.path.join(a.root, "reach_bound", "benchmark", "mb_REACH_*",
                                            "reach.json"))):
        r = json.load(open(fn))
        reach.append(r)
        for n, v in r["frames"].items():
            print(f"reach {r['robot']:12s} {n:18s} bound {v['bound']:.4f} max seen "
                  f"{v['max_seen']:.4f} slack {v['slack']:+.4f} ({r['samples']} samples)")
        bad += not r["ok"]
    errs = [r["batch_fk_max_err"] for r in rows if r.get("batch_fk_max_err") is not None]
    print(f"\n{len(rows) - missing} pairs compared, {missing} missing, {bad} FAILED; "
          f"largest batched-FK error {max(errs) if errs else float('nan'):.2e} m")
    if a.json:
        json.dump(dict(rows=rows, reach=reach, failed=bad, missing=missing), open(a.json, "w"),
                  indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
