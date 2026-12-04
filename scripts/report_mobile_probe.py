"""Readout of the mobile-base obstacle geometry probe (cluster/gen_mobile_probe_manifest.py, D4).

Reads results/*/benchmark/mb_PROBE_<robot>_<task>_<rule>_<config>/prepare.json (no solves) and
prints, per robot x task x scene configuration:

  * target acceptance (accepted / drawn) and the chance that the mobile cap of 2e6 consecutive
    rejections trips at least once over the 60 targets, 1 - (1 - (1 - p)^C)^60 (the probe ran at
    2e7, which only stops the sampler -- accepted draws are the same);
  * starts in collision on their target's solve scene, of 480, per base-start rule
    (guess_collision_values > 1);
  * spheres: targets short of the rung, targets whose candidate cap was hit, and the smallest
    witness certificate clearance (metres).

A configuration whose item is missing prints `-` (not run, or failed: a failed item has no
prepare.json; its log is in state/manifest_mb_probe/logs on the cluster).

    python scripts/report_mobile_probe.py [--cap 2000000] [--root DIR] [--json OUT.json]

`--root` is the directory holding `<robot>/benchmark/` (default: this repo's results/); on the
cluster, cluster/mobile_probe_report_job.sh points it at the tree's results/.
"""

import argparse
import glob
import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
NAME = re.compile(r"^mb_PROBE_(?P<robot>.+)_(?P<task>mug|pose)_(?P<rule>uniform|facing|home)_"
                  r"(?P<config>none|obst\d+|pillars_r\d+)$")
CONFIGS = ["none", "obst8", "obst16", "obst32", "obst64", "pillars_r040", "pillars_r080",
           "pillars_r120"]
RULES = ["uniform", "facing", "home"]


def load(root):
    out = {}
    for f in glob.glob(os.path.join(root, "*/benchmark/mb_PROBE_*/prepare.json")):
        m = NAME.match(os.path.basename(os.path.dirname(f)))
        if m:
            out[(m["robot"], m["task"], m["config"], m["rule"])] = json.load(open(f))
    return out


def trip_probability(p, cap, n_targets=60):
    if p <= 0:
        return 1.0
    per = (1.0 - p) ** cap
    return 1.0 - (1.0 - per) ** n_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=2_000_000)
    ap.add_argument("--root", default=os.path.join(REPO, "results"))
    ap.add_argument("--json", default=None, help="also write the table's numbers here")
    a = ap.parse_args()
    data = load(a.root)
    table = []
    rows = sorted({(k[0], k[1]) for k in data})
    print(f"{len(data)} prepare.json files; trip odds at a cap of {a.cap:.0e} consecutive "
          "rejections over 60 targets")
    print(f"\n{'row':22s} {'scene':13s} {'tgts':>4s} {'accept':>9s} {'P(trip)':>8s}   "
          f"{'starts in collision (of 8 x tgts)':>26s}   spheres: short / cap-hit / min certificate")
    print(f"{'':22s} {'':13s} {'':>4s} {'':>9s} {'':>8s}   {'uniform':>8s} {'facing':>8s} {'home':>8s}")
    for robot, task in rows:
        for config in CONFIGS:
            recs = {rule: data.get((robot, task, config, rule)) for rule in RULES}
            any_rec = next((r for r in recs.values() if r), None)
            if any_rec is None:
                print(f"{robot + ' ' + task:22s} {config:13s} {'-':>9s}")
                table.append(dict(robot=robot, task=task, config=config, missing=True))
                continue
            ts = any_rec.get("target_stats") or {}
            p = ts.get("accept_rate") or 0.0
            cells, starts = [], {}
            for rule in RULES:
                r = recs[rule]
                if not r:
                    cells.append(f"{'-':>8s}")
                    continue
                v = [x for row in r["guess_collision_values"] if row for x in row]
                starts[rule] = [sum(x > 1.0 for x in v), len(v)]
                cells.append(f"{sum(x > 1.0 for x in v):4d}/{len(v):<3d}")
            ob = any_rec.get("obstacles") or {}
            sph = ""
            if ob.get("family") == "per_target":
                certs = [c for c in ob.get("certificates") or [] if c]
                clear = [c.get("witness_obstacle_clearance") for c in certs]
                clear = [c for c in clear if c is not None]
                sph = (f"{len(ob.get('short_targets', []))} / {len(ob.get('cap_hits', []))} / "
                       + (f"{min(clear):.4f}" if clear else "n/a"))
            print(f"{robot + ' ' + task:22s} {config:13s} {ts.get('accepted', 0):4d} {p:9.2e} "
                  f"{trip_probability(p, a.cap):8.1e}   {' '.join(cells)}   {sph}")
            table.append(dict(robot=robot, task=task, config=config, accept_rate=p,
                              drawn=ts.get("drawn"), accepted=ts.get("accepted"),
                              p_trip=trip_probability(p, a.cap), starts_in_collision=starts,
                              spheres=sph or None))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(cap=a.cap, n_files=len(data), rows=table), fh, indent=1)


if __name__ == "__main__":
    main()
