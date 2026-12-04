#!/usr/bin/env python3
"""Emit the AL-SVGD runaway-coupling smoke manifests (Thomas, 2026-12-01; docs/notes-mobile-base.md).

THE QUESTION. On far mobile-base starts the learned AL-SVGD swarm runs away and stays there; the
hypothesis is coupling (a majority of runaways sets the median bandwidth, so k ~ 1 everywhere and
every valid particle steps along the runaway-dominated average). Three opt-in settings, and their
full 2^3 factorial (Thomas: "also test the combinations ... but obviously we prefer just including
a single setting"):

    R  svgd_resample=drop               a flagged particle leaves the swarm instead of being redrawn
    B  svgd_bandwidth_particles=in_range the median bandwidth over in-range particles only
    C  svgd_runaway_check=step          the runaway test after every inner step, not every K = 10

Arm tokens: `base` (the pin) and every non-empty subset of R, B, C (`R`, `B`, `C`, `RB`, `RC`, `BC`,
`RBC`), 8 arms on identical cells.

MOBILE (`mobile`): learned + AL-SVGD (the pin, kernel bcz), `svgd_particle_log=True` on every arm,
4 x 4 cells per row at 180 s, the record's flags otherwise (as cluster/csail/gen_mobile_manifest.py):
  far rows   Panda, iiwa n4, screw7_p050 x grasp/pose x {uniform, home} + soft PCS pose x {uniform, home}
  controls   the same rigid rows and soft PCS pose on facing starts (regressions)
Ordered far-first, so the clock-bound items start early.

FIXED (`fixed`): inertness on the fixed-base record rows, the record's own items re-emitted --
R29 `pin4` (learned, kernel cz) and R30 `pin4kq` (joint space, kernel q), native, hardened, 60 x 8,
180 s, seed 1 -- each under the 8 arms, unsharded but for FIXED_SHARDS (a row is 6-26 min of
cells), tags re-prefixed.
The `base` arm is the fresh baseline every variant is compared against (svgd is not bit reproducible,
and Drake moved to 1.58 since R29 / R30).

    python cluster/gen_svgd_variants_manifest.py mobile -o cluster/manifest_mb_svgdv_mobile.txt
    python cluster/gen_svgd_variants_manifest.py fixed  -o cluster/manifest_mb_svgdv_fixed.txt
"""
import argparse
import itertools
import os
import re
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "csail"))
import gen_mobile_manifest as gm  # noqa: E402

FACTORS = {"R": "--set svgd_resample=drop",
           "B": "--set svgd_bandwidth_particles=in_range",
           "C": "--set svgd_runaway_check=step"}
ARMS = ["base"] + ["".join(c) for k in (1, 2, 3) for c in itertools.combinations("RBC", k)]
MOBILE_GRID = (4, 4, 180.0)
FAR = [(r, t, rule) for r in ("panda", "iiwa", "screw7_p050") for t in ("mug", "pose")
       for rule in ("uniform", "home")] + [("soft12", "pose", "uniform"), ("soft12", "pose", "home")]
CONTROL = [(r, t, "facing") for r in ("panda", "iiwa", "screw7_p050") for t in ("mug", "pose")] \
    + [("soft12", "pose", "facing")]


def arm_flags(token):
    return [] if token == "base" else [FACTORS[f] for f in token]


def mobile_items():
    targets, guesses, wall = MOBILE_GRID
    for robot, task, rule in FAR + CONTROL:
        driver, robot_args, ckpt = gm.ROBOTS[robot]
        placement = ("--target-placement shelf --placement-point fingertips"
                     if task == "pose" else "--target-placement shelf")
        for token in ARMS:
            tag = f"mb_SVGDV_{robot}_{gm.CHART[robot]}_{task}_{rule}_svgdL_{token}"
            args = " ".join(filter(None, [
                f"--targets {targets} --guesses {guesses} --wall-time {wall}",
                f"--arms learned --seed 1 --compile --tag {tag}",
                f"--task {task} --start native --solver svgd {placement}",
                "--config latent --set correction_cost_weight=10.0",
                f"--scene mobile --base-start {rule} --shelf-inset 0.1",
                robot_args, f"--checkpoint {ckpt}",
                "--set flow_cuda_graph=True", gm.SVGD_PIN.format(kernel="bcz"),
                "--set svgd_particle_log=True", *arm_flags(token)]))
            assert "|" not in args
            yield f"{tag}|-|{driver}|{args}"


RECORD = [("manifest_stageSVGD_R29.txt", "pin4"), ("manifest_stageSVGD_R30.txt", "pin4kq")]
#: Rows whose record cells summed past ~30 min (screw grasp joint space: 57 min), split in two so
#: no item passes ~1 h on any cluster (learned-ik-orchestrator, 2026-12-01). The rest are <= 26 min.
FIXED_SHARDS = {("screw7_p050_n6_svgd_mugshelf_480_180_native", "pin4kq"): 2}
ROW = re.compile(r"^sc_SVGD_R(29|30)_(?P<row>.+_native)_(?P<tok>pin4|pin4kq)_shard0of\d+$")


def fixed_items():
    for fname, token in RECORD:
        for line in open(os.path.join(HERE, fname)):
            if line.startswith("#") or not line.strip():
                continue
            ident, env, script, args = line.rstrip("\n").split("|")
            m = ROW.match(ident)
            if not m or m["tok"] != token:
                continue                            # one line per row: its shard 0, re-emitted whole
            old_tag = ident.split("_shard")[0]
            base = re.sub(r" --shard \d+/\d+", "", args)
            assert f"--tag {old_tag} " in base, ident
            n = FIXED_SHARDS.get((m["row"], token), 1)
            for arm in ARMS:
                tag = f"mb_SVGDV_{m['row']}_{token}_{arm}"
                a = " ".join([base.replace(f"--tag {old_tag} ", f"--tag {tag} "), *arm_flags(arm)])
                for k in range(n):
                    ident = tag + (f"_shard{k}of{n}" if n > 1 else "")
                    yield f"{ident}|{env}|{script}|{a}" + (f" --shard {k}/{n}" if n > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["mobile", "fixed"])
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    lines = list(mobile_items() if a.which == "mobile" else fixed_items())
    head = [f"# learned-ik AL-SVGD runaway-coupling smoke, {a.which}: generated by "
            "cluster/gen_svgd_variants_manifest.py (do not edit by hand).",
            "# format: <id>|<env assignments or ->|<script>|<args>   (the id is the run's tag)"]
    with open(a.output, "w") as f:
        f.write("\n".join(head + lines) + "\n")
    print(f"{len(lines)} items -> {os.path.relpath(a.output)}")


if __name__ == "__main__":
    main()
