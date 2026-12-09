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
prepare.json; its log is in state/manifest_mb_probe*/logs on the cluster).

`--logs DIR ...` (run_items.sh worker logs, state/<manifest>/logs) adds two things:

  * an item killed while still SAMPLING TARGETS (no prepare.json) is read from its last running
    tally (LIK_TARGET_TALLY_SECONDS, probe3 on): accepted / drawn so far, marked `*`, with
    `<1/drawn` when it had accepted none;
  * each row's DRAW RATE: drawn / sampling_seconds when recorded (probe3), else the tally's,
    else drawn / the item's whole wall (probe2; marked `>=`: the wall includes the prepare).

and then the D4 cost table: the GPU idled while a FULL item samples its targets. Every FULL
shard redraws the row's 60 targets on its V100 before it solves, so per robot and scene the idle
GPU-h are sum over tasks of 60 / (acceptance x draw rate) x the FULL items per task
(cluster/csail/gen_mobile_manifest.py SHARDS; the C arm counted as a fourth arm with svgdL's
shards), for the base rules uniform + facing (home dropped on the pillars, D3) and for all
three. The rates are the probe's (xeon-p8, 2 pinned threads), not a volta worker's.

    python scripts/report_mobile_probe.py [--cap 2000000] [--root DIR] [--logs DIR ...] [--json OUT.json]

`--root` is the directory holding `<robot>/benchmark/` (default: this repo's results/); on the
cluster, cluster/mobile_probe_report_job.sh points it at the tree's results/.
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys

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


START = re.compile(r"^--- \[\d+\] (?P<tag>\S+) START ")
END = re.compile(r"^--- \[\d+\] (?P<tag>\S+) END status (?P<status>\d+) after (?P<s>\d+) s")
TALLY = re.compile(r"^target tally .*?: (?P<el>[\d.]+) s, (?P<drawn>\d+) drawn, "
                   r"(?P<acc>\d+) accepted .*?, (?P<rate>[\d.]+) draws/s")


def load_logs(dirs):
    """tag -> dict(status, seconds, tally) from run_items.sh worker logs (items run in sequence
    in one worker log, so a tally line belongs to the last START above it)."""
    out = {}
    for d in dirs or []:
        for f in sorted(glob.glob(os.path.join(d, "*.log"))):
            tag = None
            for line in open(f, errors="replace"):
                m = START.match(line)
                if m:
                    tag = m["tag"]
                    out.setdefault(tag, {})
                    continue
                m = END.match(line)
                if m:
                    out.setdefault(m["tag"], {}).update(status=int(m["status"]),
                                                        seconds=int(m["s"]))
                    tag = None
                    continue
                m = TALLY.match(line)
                if m and tag:
                    out[tag]["tally"] = dict(el=float(m["el"]), drawn=int(m["drawn"]),
                                             accepted=int(m["acc"]), rate=float(m["rate"]))
    return out


def items_per_task(rules):
    """FULL items (shards) per robot x task for these base rules, plus the C arm."""
    sys.path.insert(0, os.path.join(REPO, "cluster", "csail"))
    import gen_mobile_manifest as gm
    n = sum(v for (combo, rule), v in gm.SHARDS.items() if rule in rules)
    return n + sum(gm.SHARDS[("svgdL", rule)] for rule in rules)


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
    ap.add_argument("--logs", nargs="*", default=[], help="run_items.sh worker-log directories")
    a = ap.parse_args()
    data = load(a.root)
    logs = load_logs(a.logs)
    table = []
    tagged = {}
    for tag in logs:
        m = NAME.match(tag)
        if m:
            tagged[(m["robot"], m["task"], m["config"], m["rule"])] = logs[tag]
    rows = sorted({(k[0], k[1]) for k in list(data) + list(tagged)})
    print(f"{len(data)} prepare.json files; trip odds at a cap of {a.cap:.0e} consecutive "
          "rejections over 60 targets")
    print(f"\n{'row':22s} {'scene':13s} {'tgts':>4s} {'accept':>9s} {'P(trip)':>8s}   "
          f"{'starts in collision (of 8 x tgts)':>26s}   {'draws':>9s}   spheres: short / cap-hit / min certificate")
    print(f"{'':22s} {'':13s} {'':>4s} {'':>9s} {'':>8s}   {'uniform':>8s} {'facing':>8s} {'home':>8s}")
    rates = {}    # (robot, task, config) -> (acceptance, draws/s) for the cost table
    for robot, task in rows:
        for config in CONFIGS:
            recs = {rule: data.get((robot, task, config, rule)) for rule in RULES}
            lrec = {rule: tagged.get((robot, task, config, rule)) or {} for rule in RULES}
            any_rec = next((r for r in recs.values() if r), None)
            tallies = [l["tally"] for l in lrec.values() if "tally" in l]
            if any_rec is None and not tallies:
                timed = sum(l.get("status") == 124 for l in lrec.values())
                note = f"  (no output; {timed} timed out)" if timed else ""
                print(f"{robot + ' ' + task:22s} {config:13s} {'-':>4s} {'-':>9s}{note}")
                table.append(dict(robot=robot, task=task, config=config, missing=True,
                                  timed_out=timed))
                continue
            censored = any_rec is None
            if censored:   # killed while sampling: the furthest tally (the rules share a stream)
                t = max(tallies, key=lambda t: t["drawn"])
                ts = dict(accepted=t["accepted"], drawn=t["drawn"],
                          accept_rate=t["accepted"] / max(t["drawn"], 1))
                rate, rate_kind = t["rate"], "tally"
            else:
                ts = any_rec.get("target_stats") or {}
                rs, kind = [], ""
                for rule in RULES:
                    st = (recs[rule] or {}).get("target_stats") or {}
                    if st.get("sampling_seconds"):
                        rs.append(st["drawn"] / st["sampling_seconds"]); kind = "rec"
                if not rs:
                    rs = [t["rate"] for t in tallies]; kind = "tally"
                if not rs:
                    rs = [ts.get("drawn", 0) / l["seconds"] for l in lrec.values()
                          if l.get("status") == 0 and l.get("seconds")]
                    kind = ">="
                rate = statistics.median(rs) if rs else None
                rate_kind = kind if rs else ""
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
            ob = (any_rec or {}).get("obstacles") or {}
            sph = ""
            if ob.get("family") == "per_target":
                certs = [c for c in ob.get("certificates") or [] if c]
                clear = [c.get("witness_obstacle_clearance") for c in certs]
                clear = [c for c in clear if c is not None]
                sph = (f"{len(ob.get('short_targets', []))} / {len(ob.get('cap_hits', []))} / "
                       + (f"{min(clear):.4f}" if clear else "n/a"))
            if censored and ts["accepted"] == 0:
                acc = f"<{1.0 / max(ts['drawn'], 1):.1e}"
                ptrip = f"{'-':>8s}"
            else:
                acc = f"{p:.2e}" + ("*" if censored else "")
                ptrip = f"{trip_probability(p, a.cap):8.1e}"
            rtxt = f"{rate_kind[:2] if rate_kind == '>=' else ''}{rate:.0f}/s" if rate else "-"
            print(f"{robot + ' ' + task:22s} {config:13s} {ts.get('accepted', 0):4d} {acc:>9s} "
                  f"{ptrip}   {' '.join(cells)}   {rtxt:>9s}   {sph}")
            if rate and p > 0:
                rates[(robot, task, config)] = (p, rate)
            table.append(dict(robot=robot, task=task, config=config, accept_rate=p,
                              drawn=ts.get("drawn"), accepted=ts.get("accepted"),
                              censored=censored, draws_per_s=rate, rate_kind=rate_kind,
                              p_trip=None if censored and not ts["accepted"]
                              else trip_probability(p, a.cap),
                              starts_in_collision=starts, spheres=sph or None))
    cost = idle_table(rates, sorted({r for r, _ in rows}))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(cap=a.cap, n_files=len(data), rows=table, idle_gpu_h=cost), fh,
                      indent=1)


def idle_table(rates, robots):
    """Per robot x scene: hours a FULL GPU idles while its items sample 60 targets."""
    n_uf, n_all = items_per_task(("uniform", "facing")), items_per_task(RULES)
    print(f"\nD4 cost: GPU idle while FULL items sample 60 targets (both tasks; items per task: "
          f"uniform+facing {n_uf}, all rules {n_all}, C arm included; rates from this probe)")
    print(f"{'robot':12s} {'scene':13s} {'s/item mug':>10s} {'s/item pose':>11s} "
          f"{'GPU-h u+f':>10s} {'GPU-h all':>10s}")
    out = []
    for robot in robots:
        for config in ["none", "pillars_r040", "pillars_r080", "pillars_r120"]:
            secs = {task: 60.0 / (rates[(robot, task, config)][0] * rates[(robot, task, config)][1])
                    for task in ("mug", "pose") if (robot, task, config) in rates}
            if not secs:
                continue
            both = len(secs) == 2
            tot = sum(secs.values())
            h_uf, h_all = tot * n_uf / 3600, tot * n_all / 3600
            print(f"{robot:12s} {config:13s} {secs.get('mug', float('nan')):10.0f} "
                  f"{secs.get('pose', float('nan')):11.0f} {h_uf:10.1f} {h_all:10.1f}"
                  + ("" if both else "   (one task only)"))
            out.append(dict(robot=robot, config=config, seconds_per_item=secs,
                            gpu_h_uniform_facing=h_uf, gpu_h_all_rules=h_all, both_tasks=both))
    print("(spheres sample on the plain mobile scene: their idle cost is the `none` row's. "
          "Caching each grid once per robot x task x scene would remove all but one draw.)")
    return out


if __name__ == "__main__":
    main()
