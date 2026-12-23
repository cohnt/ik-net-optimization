"""Guards for `scripts/report_obstacles.py` and for stages OBST / PILLAR's manifests.

    .venv/bin/python tests/test_report_obstacles.py        (fast tier, no solver, no Drake)

Synthetic summary.json fixtures on a 6 x 4 = 24-cell grid (plain JSON, written to a temp root):

  - the reporter's tag patterns resolve the runs of every rung and are exactly the tags the
    manifests carry;
  - a grid_hash / scene_fingerprint mismatch inside a rung is REFUSED (exit 2); within OBST a grid
    that differs across rungs, or a fingerprint repeated across rungs, is refused; PILLAR grids
    may differ across rungs and are never paired;
  - McNemar and cost / tie arithmetic on a hand-checked example, and the time-matched column;
  - a missing run prints `missing` and is not fatal;
  - >= 24 cells at a budget gives `no verdict` (and 23 does not); the one exception (Thomas,
    2026-12-09) is a clock-bound loser (clock stops only, no error) beaten significantly by an
    unflagged arm at >= 2x its wall, which gives the winner a verdict `in aggregate`;
  - cusp7 (stages OBSTC / PILLARC): the reporter lists a "cusp" row only when a cusp run exists, reads it
    from the sc_OBSTC<n>_ / sc_PILLARC<label>_ prefixes, and leaves the four robots' rows untouched;
    both manifests are cusp7's native record items (CUSP IPOPT, SVGD_CUSP pin4 / pin4kq) verbatim;
  - cluster/manifest_stageOBST.txt and ..._stagePILLAR.txt: every item is its record item (PAPER /
    SVGD_R2 IPOPT, R29 `pin4`, R30 `pin4kq`, native) with ONLY the obstacle arguments (OBST) or the
    `--scene` value (PILLAR) and the tag / id prefix changed.
"""
import contextlib
import io
import json
import math
import os
import re
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
for _p in (REPO, os.path.join(REPO, "scripts")):
    if _p not in sys.path:
        sys.path.append(_p)

import report_obstacles as RO                                       # noqa: E402
import _tiers                                                       # noqa: E402

T, G = 6, 4
N = T * G
CHECKS, FAILURES = [0], []


def check(name, ok, detail=""):
    CHECKS[0] += 1
    if not ok:
        FAILURES.append(name)
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  [{detail}]"))


def _recs(solved, cost=1.0, timed_out=0, wall=2.0, startcol=None, errors=()):
    out = []
    for i in range(N):
        ok = i in solved and i not in errors
        r = dict(target=i // G, guess=i % G, feasible=ok, wall_time=wall,
                 timed_out=i < timed_out, hit_iteration_cap=False,
                 start_collision_value=(startcol if startcol is not None else 1.0))
        if ok:
            r["cost"] = cost
        if i in errors:
            r["fail_reason"], r["error"] = "error", "RuntimeError: planted"
        out.append(r)
    return out


def _write(root, tag, arms, grid="g1", fp="f1", obstacles=None):
    d = os.path.join(root, "results", "x", "benchmark", tag)
    os.makedirs(d, exist_ok=True)
    meta = dict(grid_hash=grid, scene_fingerprint=fp)
    if obstacles is not None:
        meta["obstacles"] = obstacles
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(dict(metadata=meta, records=arms), f)


def _row(root, prefix, robot="iiwa", rung="n4", task="mugshelf", grid="g1", fp="f1",
         p=range(0, 18), b=range(0, 10), a=range(6, 22), base=range(0, 4), p_kw=None, ob=None):
    k = dict(grid=grid, fp=fp)
    _write(root, RO.tag_of(prefix, robot, rung, task, "svgd"),
           {"learned": _recs(set(p), **(p_kw or {}))}, obstacles=ob, **k)
    _write(root, RO.tag_of(prefix, robot, rung, task, "svgdkq"), {"numerical": _recs(set(b), cost=3.0)}, **k)
    _write(root, RO.tag_of(prefix, robot, rung, task, "ipopt"),
           {"learned": _recs(set(a), cost=2.0), "numerical": _recs(set(base), cost=4.0)}, **k)


def _main(root, *extra):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = RO.main(["--root", root, "--n-perm", "50", *extra])
    return rc, out.getvalue(), err.getvalue()


def checks_reporter():
    with tempfile.TemporaryDirectory() as root:
        _row(root, "sc_OBST8_", fp="f8",
             ob=dict(family="per_target", n=8, achieved=[8] * 5 + [7], short_targets=[5], cap_hits=[],
                     certificates=[dict(witness_obstacle_clearance=0.05),
                                   dict(witness_obstacle_clearance=0.031), None]))
        _row(root, "sc_OBST0_", fp="f0", ob=dict(family="none"))
        data = RO.build(root, ["OBST"], 50, 0)
        an = data["OBST"][("iiwa", "mugshelf")]["8"]["an"]
        check("tags resolve: the four combinations of a rung are found",
              [an["succ"][n] for n in RO.ORDER] == [18, 10, 16, 4], an["succ"])
        check("a row with no run prints as missing data, not a crash",
              data["OBST"][("iiwa", "posetip")]["8"]["an"]["succ"] == {})
        # P-only {0..5} = 6, A-only {18..21} = 4 -> n=10, k=4, p = 2*(1+10+45+120+210)/1024
        pa = an["pairs"]["proposed v A"]
        want = 2 * (1 + 10 + 45 + 120 + 210) / 1024
        check("McNemar: +6 / -4, exact two-sided p", (pa["ap"], pa["bp"]) == (6, 4)
              and abs(pa["p"] - want) < 1e-12 and pa["verdict"] == "tie", pa)
        # B solves 0..9 inside P's 0..17: P-only 8, B-only 0 -> p = 2/256
        pb = an["pairs"]["proposed v B"]
        check("McNemar: 8 / 0 is a proposed win at p = 2/256",
              (pb["ap"], pb["bp"]) == (8, 0) and abs(pb["p"] - 2 / 256) < 1e-12
              and pb["verdict"] == "proposed", pb)
        pl = an["pairs"]["L+IPOPT v JS+IPOPT"]
        check("learned + IPOPT v JS + IPOPT names its own winner",
              pl["verdict"] == "learned" and (pl["ap"], pl["bp"]) == (16, 4), pl)
        cp, ratio, n = an["cost"]["L+IPOPT"]
        check("cost: median on the 12 shared cells, ratio corner / proposed = 2, outside the tie band",
              (cp, ratio, n) == (1.0, 2.0, 12) and RO.band(ratio) == "proposed cheaper", (cp, ratio, n))
        check("cost: JS+SVGD shares 10 cells with the proposed method (enough), ratio 3",
              an["cost"]["JS+SVGD"] == (1.0, 3.0, 10), an["cost"]["JS+SVGD"])
        check("cost: JS+IPOPT shares 4 cells (< 10) and is N/A", math.isnan(an["cost"]["JS+IPOPT"][1])
              and an["cost"]["JS+IPOPT"][2] == 4, an["cost"]["JS+IPOPT"])
        check("tie band is [0.94, 1.10]", RO.band(0.94) == "tie" and RO.band(1.10) == "tie"
              and RO.band(0.93) == "corner cheaper" and RO.band(1.11) == "proposed cheaper")
        check("wall is the mean per cell clamped at the 180 s cap",
              an["wall"]["L+SVGD"] == 2.0 and RO.wall([dict(wall_time=999.0)]) == 180.0)
        check("time-matched is computed for the IPOPT corners and lies in [0, 1]",
              set(an["tm"]) == {"L+IPOPT", "JS+IPOPT"} and all(0 <= v["J_match"] <= 1 for v in an["tm"].values()))
        check("start-collision share counts start_collision_value > 1 (here 0 of 24)",
              an["startcol"]["L+SVGD"] == (0, 24), an["startcol"])
        d = data["OBST"][("iiwa", "mugshelf")]["8"]["diag"]
        check("obstacle diagnostics: achieved median / min, short targets, certificate minimum",
              d["median"] == 8 and d["min"] == 7 and d["short"] == 1 and d["cert_min"] == 0.031
              and d["n_cert"] == 2, d)
        rc, out, err = _main(root, "--family", "OBST")
        check("the report prints and exits 0 with missing runs", rc == 0 and "missing" in out, (rc, err))
        check("layout: learned and joint space adjacent per solver",
              "| L+SVGD | JS+SVGD | L+IPOPT | JS+IPOPT |" in out)

    with tempfile.TemporaryDirectory() as root:
        rc, out, _ = _main(root)
        check("an empty root prints every row as missing and exits 0", rc == 0 and out.count("missing") > 50)

    with tempfile.TemporaryDirectory() as root:
        _row(root, "sc_OBST8_", fp="f8", p_kw=dict(timed_out=23))
        _row(root, "sc_OBST16_", fp="f16", p_kw=dict(timed_out=24))
        data = RO.build(root, ["OBST"], 50, 0)
        a8 = data["OBST"][("iiwa", "mugshelf")]["8"]["an"]
        a16 = data["OBST"][("iiwa", "mugshelf")]["16"]["an"]
        check("23 cells at a budget keeps the verdict", not a8["flag"]["L+SVGD"]
              and not a8["pairs"]["proposed v A"]["no_verdict"])
        check("24 cells at a budget: no verdict for every comparison the run enters",
              a16["flag"]["L+SVGD"]
              and all(c["no_verdict"] for k, c in a16["pairs"].items() if k.startswith("proposed"))
              and not a16["pairs"]["L+IPOPT v JS+IPOPT"]["no_verdict"])
        check("a clock-bound WINNER gets no aggregate verdict (proposed v B: +8 / -0, proposed flagged)",
              a16["pairs"]["proposed v B"]["no_verdict"] and a16["pairs"]["proposed v B"]["aggregate"] is None
              and a16["clock_bound"]["L+SVGD"])
        _, out, _ = _main(root, "--family", "OBST")
        check("the flag prints (clock-only: CLOCK-BOUND)", "**CLOCK-BOUND**" in out and "no verdict" in out)

    ## Thomas, 2026-12-09: a clock-bound run that loses significantly to an unflagged arm, at
    ## >= AGGREGATE_WALL_RATIO x its wall, is judged worse in aggregate; nothing else is.
    def agg_case(b_kw, mutate=None, p_kw=None):
        with tempfile.TemporaryDirectory() as root:
            k = dict(grid="g1", fp="f8")
            pre = "sc_OBST8_"
            _write(root, RO.tag_of(pre, "iiwa", "n4", "mugshelf", "svgd"),
                   {"learned": _recs(set(range(N)), **(p_kw or {}))}, **k)
            b = _recs(set(range(10)), cost=3.0, **b_kw)
            if mutate:
                mutate(b)
            _write(root, RO.tag_of(pre, "iiwa", "n4", "mugshelf", "svgdkq"), {"numerical": b}, **k)
            _write(root, RO.tag_of(pre, "iiwa", "n4", "mugshelf", "ipopt"),
                   {"learned": _recs(set(range(N)), cost=2.0), "numerical": _recs(set(range(N)), cost=4.0)}, **k)
            an = RO.build(root, ["OBST"], 50, 0)["OBST"][("iiwa", "mugshelf")]["8"]["an"]
            _, out, _ = _main(root, "--family", "OBST")
            return an["pairs"]["proposed v B"], an, out

    c, an, out = agg_case(dict(timed_out=24, wall=10.0))
    check("clock-bound loser at 5x the wall, +14 / -0: proposed in aggregate",
          c["no_verdict"] and c["aggregate"] == dict(word="proposed", loser="JS+SVGD", wall_ratio=5.0)
          and an["clock_bound"]["JS+SVGD"], c)
    check("the aggregate verdict prints with the loser and the wall ratio",
          "proposed in aggregate (JS+SVGD clock-bound, wall 5.0x)" in out)
    c, _, _ = agg_case(dict(timed_out=24, wall=3.0))
    check("clock-bound loser at 1.5x the wall (< AGGREGATE_WALL_RATIO): no verdict", c["aggregate"] is None, c)

    def itcap(recs):
        for r in recs[:24]:
            r["timed_out"], r["hit_iteration_cap"] = False, True
    c, an, out = agg_case(dict(wall=10.0), mutate=itcap)
    check("an iteration-budget-bound loser stays no verdict (the re-run rule is unchanged)",
          c["no_verdict"] and c["aggregate"] is None and not an["clock_bound"]["JS+SVGD"]
          and "**NO VERDICT**" in out, c)
    c, an, _ = agg_case(dict(timed_out=24, wall=10.0, errors={23}))
    check("a clock-bound loser with an error cell stays no verdict", c["aggregate"] is None
          and not an["clock_bound"]["JS+SVGD"], c)
    c, _, _ = agg_case(dict(timed_out=24, wall=10.0), p_kw=dict(timed_out=24, wall=2.0))
    check("a flagged winner blocks the aggregate verdict", c["aggregate"] is None, c)

    recs = _recs(set(range(N)))
    for i, r in enumerate(recs):
        r["timed_out"] = False
        r["svgd"] = {"stop_reason": "wall_clock" if i < 10 else "step_cap" if i < 15 else "stall"}
    recs[20]["hit_iteration_cap"] = True
    recs[0]["timed_out"] = True
    check("budget_split: timed_out / wall_clock are clock, hit_iteration_cap / step_cap iteration budget",
          RO.budget_split(recs) == (10, 6), RO.budget_split(recs))

    ## A cell that raised was never solved: ONE such cell voids the run's verdicts (OBSTV rung 64,
    ## 2026-12-01: no graphed svgd step for a short target's structure).
    with tempfile.TemporaryDirectory() as root:
        _row(root, "sc_OBST8_", fp="f8")
        _row(root, "sc_OBST16_", fp="f16", p_kw=dict(errors={20}))
        data = RO.build(root, ["OBST"], 50, 0)
        a8 = data["OBST"][("iiwa", "mugshelf")]["8"]["an"]
        a16 = data["OBST"][("iiwa", "mugshelf")]["16"]["an"]
        check("a run with no error cell keeps its verdicts", not a8["flag"]["L+SVGD"])
        check("one error cell: no verdict for every comparison the run enters",
              a16["flag"]["L+SVGD"] and a16["cap"]["L+SVGD"][3] == 1
              and all(c["no_verdict"] for k, c in a16["pairs"].items() if k.startswith("proposed"))
              and not a16["pairs"]["L+IPOPT v JS+IPOPT"]["no_verdict"])
        _, out, _ = _main(root, "--family", "OBST")
        check("the error count prints", "1 error **NO VERDICT**" in out)

    ## AL-SVGD's own budget stops count too (svgd.stop_reason wall_clock / step_cap), as in
    ## report_svgd_2x2.clock_stops; a converged stop does not.
    recs = _recs(set(range(N)))
    for i, r in enumerate(recs):
        r["svgd"] = {"stop_reason": ("wall_clock" if i < 12 else "step_cap" if i < 24
                                     else "stall")}
    check("svgd clock / step-cap stops count as cells at a budget",
          RO.cells_at_budget(recs) == 24, RO.cells_at_budget(recs))

    def refused(label, build, fam="OBST"):
        with tempfile.TemporaryDirectory() as root:
            build(root)
            rc, out, err = _main(root, "--family", fam)
            check(label, rc == 2 and err.startswith("refused") and "|" not in out, (rc, err[:120]))

    def mismatch_grid(root):
        _row(root, "sc_OBST8_", fp="f8")
        _write(root, RO.tag_of("sc_OBST8_", "iiwa", "n4", "mugshelf", "svgdkq"),
               {"numerical": _recs(set(range(10)))}, grid="OTHER", fp="f8")
    refused("a grid_hash mismatch inside a rung is refused", mismatch_grid)

    def mismatch_fp(root):
        _row(root, "sc_OBST8_", fp="f8")
        _write(root, RO.tag_of("sc_OBST8_", "iiwa", "n4", "mugshelf", "ipopt"),
               {"learned": _recs(set()), "numerical": _recs(set())}, fp="OTHER")
    refused("a scene_fingerprint mismatch inside a rung is refused", mismatch_fp)

    def cells(root):
        _row(root, "sc_OBST8_", fp="f8")
        _write(root, RO.tag_of("sc_OBST8_", "iiwa", "n4", "mugshelf", "svgdkq"),
               {"numerical": _recs(set())[:20]}, fp="f8")
    refused("runs covering different cells are refused", cells)

    def obst_grid(root):
        _row(root, "sc_OBST8_", fp="f8")
        _row(root, "sc_OBST16_", fp="f16", grid="g2")
    refused("OBST: a grid that differs across rungs is refused", obst_grid)

    def obst_fp(root):
        _row(root, "sc_OBST8_", fp="same")
        _row(root, "sc_OBST16_", fp="same")
    refused("OBST: equal fingerprints across rungs are refused", obst_fp)

    def nofp(root):
        _row(root, "sc_OBST8_", fp=None)
    refused("a run that records no scene_fingerprint is refused", nofp)

    with tempfile.TemporaryDirectory() as root:
        _row(root, "sc_PILLAR040_", grid="gA", fp="fA", p=range(0, 24))
        _row(root, "sc_PILLAR080_", grid="gB", fp="fB", p=range(0, 5))
        rc, out, err = _main(root, "--family", "PILLAR")
        r = RO.build(root, ["PILLAR"], 50, 0)["PILLAR"][("iiwa", "mugshelf")]
        check("PILLAR: grids may differ across rungs; each rung is read on its own run",
              rc == 0 and r["040"]["an"]["succ"]["L+SVGD"] == 24 and r["080"]["an"]["succ"]["L+SVGD"] == 5)
        p40, p80 = (r[k]["an"]["pairs"]["proposed v A"] for k in ("040", "080"))
        # A solves 6..21 on both rungs: 040 P-only = 0..5 + 22,23, 080 P-only = 0..4, A-only = 16
        check("cross-rung pairing never happens: each rung's McNemar uses only its own runs",
              (p40["ap"], p40["bp"]) == (8, 0) and (p80["ap"], p80["bp"]) == (5, 16), (p40, p80))
        check("PILLAR rung 0 is its own tag family (sc_PILLAR000_)",
              RO.tag_of("sc_PILLAR000_", "panda", "n6", "mugshelf", "ipopt")
              == "sc_PILLAR000_panda_n6_ipopt_mugshelf_480_180_native")



def checks_paired_start():
    """--start paired: learned corners from the `_paired` twins, JS corners from the native runs."""
    with tempfile.TemporaryDirectory() as root:
        _row(root, "sc_OBSTV8_", grid="g8", fp="f8", p=range(0, 18), a=range(6, 22), base=range(0, 4))
        k = dict(grid="g8", fp="f8")
        _write(root, RO.tag_of("sc_OBSTV8_", "iiwa", "n4", "mugshelf", "svgd", start="paired"),
               {"learned": _recs(set(range(0, 20)))}, **k)
        _write(root, RO.tag_of("sc_OBSTV8_", "iiwa", "n4", "mugshelf", "ipopt", start="paired"),
               {"learned": _recs(set(range(10, 22)), cost=2.0)}, **k)
        check("paired tags: learned kinds take _paired, JS kinds stay _native",
              RO.tag_of("x_", "iiwa", "n4", "mugshelf", "ipopt", start="paired").endswith("_480_180_paired")
              and RO.tag_of("x_", "iiwa", "n4", "mugshelf", "svgd", start="paired").endswith("_paired_pin4")
              and RO.tag_of("x_", "iiwa", "n4", "mugshelf", "ipoptjs", start="paired").endswith("_native")
              and RO.tag_of("x_", "iiwa", "n4", "mugshelf", "svgdkq", start="paired").endswith("_native_pin4kq"))
        rc, out, err = _main(root, "--family", "OBSTV", "--start", "paired")
        try:
            RO.START = "paired"
            s = RO.build(root, ["OBSTV"], 50, 0)["OBSTV"][("iiwa", "mugshelf")]["8"]["an"]["succ"]
        finally:
            RO.START = "native"
        check("paired: L+SVGD and L+IPOPT read from the twins, JS+SVGD and JS+IPOPT from the native runs",
              rc == 0 and s == {"L+SVGD": 20, "JS+SVGD": 10, "L+IPOPT": 12, "JS+IPOPT": 4}
              and "iiwa grasp paired" in out and "Paired start" in out, (rc, s, err))
        rc, out, err = _main(root, "--family", "OBSTV")
        check("native (the default) is untouched by the twins on disk",
              rc == 0 and "iiwa grasp native" in out
              and RO.build(root, ["OBSTV"], 50, 0)["OBSTV"][("iiwa", "mugshelf")]["8"]["an"]["succ"]
              == {"L+SVGD": 18, "JS+SVGD": 10, "L+IPOPT": 16, "JS+IPOPT": 4})
        _write(root, RO.tag_of("sc_OBSTV8_", "iiwa", "n4", "mugshelf", "ipopt", start="paired"),
               {"learned": _recs(set(range(10, 22)))}, grid="gX", fp="f8")
        rc, out, err = _main(root, "--family", "OBSTV", "--start", "paired")
        check("paired: a twin on another grid than the native runs is refused", rc == 2 and "grid_hash" in err,
              (rc, err))

def _parse(path):
    items = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            i, env, script, args = line.rstrip("\n").split("|", 3)
            items[i] = (env, script, args.split(" "))
    return items


def checks_manifests():
    cl = os.path.join(REPO, "cluster")
    rec = {}
    for stage in ("PAPER", "SVGD_R2", "SVGD_R29", "SVGD_R30"):
        for i, v in _parse(os.path.join(cl, f"manifest_stage{stage}.txt")).items():
            rec[i] = (stage, v)
    for family in ("OBST", "OBSTV", "PILLAR"):
        items = _parse(os.path.join(cl, f"manifest_stage{family}.txt"))
        bad, tags = [], {}
        for i, (env, script, args) in items.items():
            tag = args[args.index("--tag") + 1]
            m = re.match(r"sc_(OBSTV?(\d+)|PILLAR(\d+))_(.*)$", tag)
            if not m or not i.startswith(f"sc_{m.group(1)}_"):
                bad.append(("tag", i))
                continue
            tail = i[len(f"sc_{m.group(1)}_"):]
            cands = [rec[f"sc_{s}_{tail}"] for s in ("PAPER", "SVGD_R2", "SVGD_R29", "SVGD_R30")
                     if f"sc_{s}_{tail}" in rec]
            if len(cands) != 1:
                bad.append(("no unique record item", i, len(cands)))
                continue
            stage, (renv, rscript, rargs) = cands[0]
            a = list(args)
            if family in ("OBST", "OBSTV"):
                if re.sub(r"\d+$", "", m.group(1)) != family:
                    bad.append(("family token", i))
                    continue
                n = int(m.group(2))
                if n:
                    if a[-4:] != ["--obstacles", "per_target", "--obstacle-count", str(n)]:
                        bad.append(("obstacle args", i))
                        continue
                    a = a[:-4]
            else:
                # r120 alone raises the sampler's abort threshold (Tommy, 2026-11-26): it only stops sampling,
                # accepted draws are unchanged (gen_manifest.PILLAR_R120_MAX_REJECTIONS)
                cap = ["--max-target-rejections", "500000"]
                if (a[-2:] == cap) != (m.group(3) == "120"):
                    bad.append(("max-target-rejections only and exactly on r120", i))
                    continue
                if m.group(3) == "120":
                    a = a[:-2]
                scene = {"000": "hardened", "040": "pillars_r040", "080": "pillars_r080",
                         "120": "pillars_r120"}[m.group(3)]
                j = a.index("--scene")
                if a[j + 1] != scene:
                    bad.append(("scene", i))
                    continue
                a[j + 1] = "hardened"
            a[a.index("--tag") + 1] = rargs[rargs.index("--tag") + 1]
            if (env, script, a) != (renv, rscript, rargs):
                bad.append(("differs from the record item", i))
            rtag = rargs[rargs.index("--tag") + 1]
            if stage == "SVGD_R29" and not rtag.endswith("_native_pin4"):
                bad.append(("R29 not pin4", i))
            if stage == "SVGD_R30" and not rtag.endswith("_native_pin4kq"):
                bad.append(("R30 not pin4kq", i))
            tags[tag] = m.group(1)
        check(f"{family}: every item is its record item with only the obstacle args / scene and tag changed",
              not bad and bool(items), bad[:3])
        want = 96 if family == "PILLAR" else 120
        check(f"{family}: {want} logical runs", len(tags) == want, len(tags))
        prefixes = [p for _, p in RO.FAMILIES[family]]
        expect = {RO.tag_of(p, r, g, t, k) for p in prefixes for r, g in RO.ROBOTS
                  for t, _ in RO.TASKS for k in ("svgd", "svgdkq", "ipopt")}
        check(f"{family}: the reporter's tag patterns are exactly the manifest's tags",
              expect == set(tags), sorted(expect ^ set(tags))[:3])
        check(f"{family}: only IPOPT and AL-SVGD, native start, no pin4s2",
              all(a[a.index("--solver") + 1] in ("ipopt", "svgd") and a[a.index("--start") + 1] == "native"
                  and "pin4s2" not in a[a.index("--tag") + 1] for _, _, a in items.values()))


def checks_cusp_reporter():
    with tempfile.TemporaryDirectory() as root:
        _row(root, "sc_OBSTV8_", fp="f8")
        _row(root, "sc_OBSTV0_", fp="f0")
        rc0, out0, _ = _main(root, "--family", "OBSTV")
        check("no cusp run on disk: no cusp row, the four robots' output as before",
              rc0 == 0 and "cusp" not in out0 and ("cusp7", "mugshelf") not in
              RO.build(root, ["OBSTV"], 50, 0)["OBSTV"])
        # a cusp run under the OBSTV prefix is NOT read: cusp7 has its own token
        _row(root, "sc_OBSTV8_", robot="cusp7", rung="n6", fp="fx")
        check("sc_OBSTV<n>_cusp7 is not a cusp run (cusp reads sc_OBSTC<n>_ only)",
              "cusp" not in _main(root, "--family", "OBSTV")[1])
        _row(root, "sc_OBSTC8_", robot="cusp7", rung="n6", fp="c8")
        rc, out, err = _main(root, "--family", "OBSTV")
        d = RO.build(root, ["OBSTV"], 50, 0)["OBSTV"]
        check("sc_OBSTC<n>_ cusp7 runs give a cusp row; absent rungs print missing, not a crash",
              rc == 0 and "| cusp grasp native | 8 |" in out and "| cusp grasp native | 16 |" in out
              and d[("cusp7", "mugshelf")]["8"]["an"]["succ"]["L+SVGD"] == 18
              and d[("cusp7", "mugshelf")]["16"]["an"]["succ"].get("L+SVGD") is None
              and d[("cusp7", "posetip")]["8"]["an"]["succ"].get("L+SVGD") is None, err[-200:])
        check("the four robots' rows are unchanged by a cusp row",
              d[("iiwa", "mugshelf")]["8"]["an"]["succ"]["L+SVGD"] == 18)
    with tempfile.TemporaryDirectory() as root:
        _row(root, "sc_PILLARC040_", robot="cusp7", rung="n6", fp="p40")
        rc, out, err = _main(root, "--family", "PILLAR")
        check("PILLAR: sc_PILLARC<label>_ cusp7 runs give a cusp row", rc == 0 and "| cusp grasp native | 040 |" in out,
              err[-200:])
    check("cusp7 display name and tags",
          RO.ROBOT_NAME["cusp7"] == "cusp"
          and RO.tag_of(RO.CUSP_PREFIX["PILLAR"]("120"), "cusp7", "n6", "posetip", "svgdkq")
          == "sc_PILLARC120_cusp7_n6_svgd_posetip_480_180_native_pin4kq")


def checks_cusp_manifests():
    cl = os.path.join(REPO, "cluster")
    rec = {}
    for stage in ("CUSP", "SVGD_CUSP"):
        for i, v in _parse(os.path.join(cl, f"manifest_stage{stage}.txt")).items():
            rec[i] = (stage, v)
    for family, token in (("OBSTC", "OBSTC"), ("PILLARC", "PILLARC")):
        items = _parse(os.path.join(cl, f"manifest_stage{family}.txt"))
        bad, tags = [], set()
        rungs = ["0", "8", "16", "32", "64"] if family == "OBSTC" else ["000", "040", "080", "120"]
        for i, (env, script, args) in items.items():
            tag = args[args.index("--tag") + 1]
            m = re.match(rf"sc_{token}(\d+)_(cusp7_.*)$", tag)
            if not m or not i.startswith(f"sc_{token}{m.group(1)}_") or m.group(1) not in rungs:
                bad.append(("tag", i))
                continue
            tail = i[len(f"sc_{token}{m.group(1)}_"):]
            cands = [rec[f"sc_{s}_{tail}"] for s in ("CUSP", "SVGD_CUSP") if f"sc_{s}_{tail}" in rec]
            if len(cands) != 1:
                bad.append(("no unique record item", i, len(cands)))
                continue
            stage, (renv, rscript, rargs) = cands[0]
            a = list(args)
            if family == "OBSTC":
                n = int(m.group(1))
                if n:
                    if a[-4:] != ["--obstacles", "per_target", "--obstacle-count", str(n)]:
                        bad.append(("obstacle args", i))
                        continue
                    a = a[:-4]
            else:
                cap = ["--max-target-rejections", "500000"]
                if (a[-2:] == cap) != (m.group(1) == "120"):
                    bad.append(("max-target-rejections only and exactly on r120", i))
                    continue
                if m.group(1) == "120":
                    a = a[:-2]
                scene = {"000": "hardened", "040": "pillars_r040", "080": "pillars_r080",
                         "120": "pillars_r120"}[m.group(1)]
                j = a.index("--scene")
                if a[j + 1] != scene:
                    bad.append(("scene", i))
                    continue
                a[j + 1] = "hardened"
            a[a.index("--tag") + 1] = rargs[rargs.index("--tag") + 1]
            if (env, script, a) != (renv, rscript, rargs):
                bad.append(("differs from the record item", i))
            rtag = rargs[rargs.index("--tag") + 1]
            if "_native" not in rtag or "_paired" in rtag:
                bad.append(("not native", i))
            if stage == "CUSP" and "_ipopt_" not in rtag:
                bad.append(("CUSP not ipopt", i))
            if stage == "SVGD_CUSP" and not rtag.endswith(("_native_pin4", "_native_pin4kq")):
                bad.append(("SVGD_CUSP not pin4 / pin4kq", i))
            tags.add(tag)
        per_rung = 112
        check(f"{family}: every item is cusp7's record item with only the obstacle args / scene and tag changed",
              not bad and bool(items), bad[:3])
        check(f"{family}: {per_rung} items per rung, 6 logical runs per rung",
              len(items) == per_rung * len(rungs) and len(tags) == 6 * len(rungs), (len(items), len(tags)))
        prefixes = [RO.CUSP_PREFIX["OBSTV" if family == "OBSTC" else "PILLAR"](r) for r in rungs]
        expect = {RO.tag_of(p, "cusp7", "n6", t, k) for p in prefixes
                  for t, _ in RO.TASKS for k in ("svgd", "svgdkq", "ipopt")}
        check(f"{family}: the reporter's cusp tag patterns are exactly the manifest's tags",
              expect == tags, sorted(expect ^ tags)[:3])
        check(f"{family}: only IPOPT and AL-SVGD, native, the cusp checkpoint, no snopt",
              all(a[a.index("--solver") + 1] in ("ipopt", "svgd") and a[a.index("--start") + 1] == "native"
                  and a[a.index("--robot") + 1] == "cusp7" for _, _, a in items.values()))
    ## CUSPOBST: the one submission = OBSTC + PILLARC minus r120, lines VERBATIM (ids and tags too).
    comb = _lines(os.path.join(cl, "manifest_stageCUSPOBST.txt"))
    want = (_lines(os.path.join(cl, "manifest_stageOBSTC.txt"))
            + [l for l in _lines(os.path.join(cl, "manifest_stagePILLARC.txt"))
               if not l.startswith("sc_PILLARC120_")])
    check("CUSPOBST is exactly OBSTC's and PILLARC 000/040/080's lines, verbatim, none repeated",
          sorted(comb) == sorted(want) and len(comb) == len(set(comb)) == 896, (len(comb), len(want)))
    ## CUSPR120: PILLARC's r120 lines (ids and tags verbatim, 8/24 shard layout) with only the
    ## abort threshold raised to 1e7 and the fast sampler appended; nothing else changes.
    r120 = _lines(os.path.join(cl, "manifest_stageCUSPR120.txt"))
    old_cap = " --max-target-rejections 500000"
    src = [l for l in _lines(os.path.join(cl, "manifest_stagePILLARC.txt"))
           if l.startswith("sc_PILLARC120_")]
    want = [l[:-len(old_cap)] + " --max-target-rejections 10000000 --target-sampler fast"
            for l in src if l.endswith(old_cap)]
    check("CUSPR120 is PILLARC's r120 lines verbatim but for the 1e7 threshold and --target-sampler fast",
          len(want) == len(src) == 112 and sorted(r120) == sorted(want)
          and len(r120) == len(set(r120)), (len(r120), len(want), len(src)))


def _lines(path):
    with open(path) as fh:
        return [l.rstrip("\n") for l in fh if l.strip() and not l.startswith("#")]


def checks_rerun_manifests():
    ## The rung-64 AL-SVGD re-run (warm-up fix 90d674b): OBSTV's own lines, verbatim, same ids and
    ## tags, so the re-run shards merge with the untouched ones; partial = the listed error shards.
    cl = os.path.join(REPO, "cluster")
    obstv = _lines(os.path.join(cl, "manifest_stageOBSTV.txt"))
    part = _lines(os.path.join(cl, "manifest_stageOBSTV64R.txt"))
    full = _lines(os.path.join(cl, "manifest_stageOBSTV64RF.txt"))
    listed = _lines(os.path.join(cl, "obstv64_rerun_items.txt"))
    want_full = [l for l in obstv if l.startswith("sc_OBSTV64_") and " --solver svgd " in l]
    check("OBSTV64RF is every rung-64 AL-SVGD line of OBSTV, verbatim and in OBSTV's order",
          full == want_full and len(full) == 384, (len(full), len(want_full)))
    check("OBSTV64R is OBSTV64RF's lines for exactly the listed shards, verbatim and in order",
          part == [l for l in full if l.split("|", 1)[0] in set(listed)], len(part))
    check("OBSTV64R: 46 listed shards, each a rung-64 AL-SVGD id, none repeated",
          len(listed) == 46 == len(set(listed)) == len(part)
          and all(i.startswith("sc_OBSTV64_") and "_svgd_" in i for i in listed), len(listed))


GROUPS = {"fast": [checks_reporter, checks_paired_start, checks_manifests, checks_rerun_manifests,
                   checks_cusp_reporter, checks_cusp_manifests]}


def main():
    _tiers.run(GROUPS)
    print(f"\n{CHECKS[0] - len(FAILURES)}/{CHECKS[0]} checks passed")
    if FAILURES:
        sys.exit(1)


if __name__ == "__main__":
    main()
