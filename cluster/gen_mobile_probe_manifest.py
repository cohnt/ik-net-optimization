#!/usr/bin/env python3
"""Emit the mobile-base obstacle GEOMETRY PROBE manifest (D4; docs/notes-mobile-base.md).

Prepare-only items: each draws a row's record grid (60 targets x 8 guesses, seed 1) on the mobile
base under one base-start rule and one scene configuration, prepares and certifies its obstacles,
measures every guess's collision value on its target's solve scene, writes prepare.json, and exits
-- no compile, no solve, no GPU. What it measures is a property of the SCENE and the start rule:

  * target acceptance on each scene (and how close 2e6 consecutive rejections, the mobile cap,
    comes to tripping: the items run at 2e7 so a would-be trip still returns its acceptance);
  * starts in collision per rule on each target's solve scene (home vs the pillars);
  * sphere caps, achieved counts and witness certificates (spheres 8 / 16 / 32 / 64).

Configurations: `none`; spheres `obst8..obst64` (`--obstacles per_target`, plain `--scene
mobile`); pillars `mobile_pillars_r040/r080/r120` (the PROPOSED moving-base rules, opt-in).
Rows: Panda, iiwa n4, screw7_p050, soft PCS, cusp7 x grasp / pose. probe2 holds the first four;
cusp7's 48 items, added once its driver carried the mobile hooks (after the pillar branch landed on
main), are their own manifest:

    python cluster/gen_mobile_probe_manifest.py --robots cusp7 -o cluster/manifest_mb_probe_cusp.txt

probe2's pillar r120 items (and Panda's r080) ran past the 45 min item timeout while still SAMPLING
TARGETS (mobile-room acceptance on those scenes is ~1e-5 or below, ~2-3k draws/s), so probe3 reruns
them at 15 targets (acceptance and starts; the grid itself is not needed) together with cusp7's 48
items, whose slow configurations get 15 targets too:

    python cluster/gen_mobile_probe_manifest.py --only cluster/mb_probe3_tags.txt \
        --slow-configs pillars_r080,pillars_r120 --slow-robots soft12 -o cluster/manifest_mb_probe3.txt

probe2 also timed out on EVERY soft PCS item (`none` included: its mobile acceptance is ~4e-5
and its draws are slow on 2 threads), so soft12 runs at 15 targets in every configuration.
cluster/mb_probe3_tags.txt = probe2's 70 unfinished tags + cusp7's 48 (118 items).

probe3's items set LIK_TARGET_TALLY_SECONDS (`--tally`, default 300): the sampler then prints a
running tally (drawn, accepted, draws/s) and records `sampling_seconds`, so an item killed while
still sampling still reports its acceptance and draw rate (scripts/report_mobile_probe.py --logs).
`--tally 0` emits `-` (probe2's manifest predates it).

`--arms numerical`: a prepare-only item solves nothing, so the arms list never runs; the grid
does not depend on it. That keeps every item inside submit_bench.sh's xeon-p8 guard as well.

    python cluster/gen_mobile_probe_manifest.py -o cluster/manifest_mb_probe2.txt

(`probe2`: a fresh state directory; the first submission, job 6386720, left 192 dead claims.
Run it with PIN_ITEMS=1: every driver imports JAX, and 32 unpinned workers exhaust the node's
threads.)
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "csail"))
import gen_mobile_manifest as gm  # noqa: E402

RULES = ("uniform", "facing", "home")
CONFIGS = [("pillars_r120", "--scene mobile_pillars_r120"),
           ("pillars_r080", "--scene mobile_pillars_r080"),
           ("pillars_r040", "--scene mobile_pillars_r040"),
           ("obst64", "--scene mobile --obstacles per_target --obstacle-count 64"),
           ("obst32", "--scene mobile --obstacles per_target --obstacle-count 32"),
           ("obst16", "--scene mobile --obstacles per_target --obstacle-count 16"),
           ("obst8", "--scene mobile --obstacles per_target --obstacle-count 8"),
           ("none", "--scene mobile")]
ROBOTS = ("panda", "iiwa", "screw7_p050", "soft12", "cusp7")
MAX_REJECTIONS = 20_000_000


def items(robots=ROBOTS, n_targets=60, slow=(), slow_targets=15, only=None, tally=300,
          slow_robots=()):
    """`slow`: configurations drawn with `slow_targets` targets instead (enough for the
    acceptance and the starts, not the grid), and so is every configuration of a robot in
    `slow_robots`; `only`: a set of tags to keep; `tally`: the
    sampler's running-tally period in seconds (0: no env assignment)."""
    env = f"LIK_TARGET_TALLY_SECONDS={tally}" if tally > 0 else "-"
    for config, scene_args in CONFIGS:                 # heaviest (pillar r120) first
        for robot in robots:
            driver, robot_args, ckpt = gm.ROBOTS[robot]
            for task in ("mug", "pose"):
                placement = ("--target-placement shelf --placement-point fingertips"
                             if task == "pose" else "--target-placement shelf")
                for rule in RULES:
                    tag = f"mb_PROBE_{robot}_{task}_{rule}_{config}"
                    if only is not None and tag not in only:
                        continue
                    nt = slow_targets if config in slow or robot in slow_robots else n_targets
                    args = " ".join(filter(None, [
                        f"--targets {nt} --guesses 8 --wall-time 180.0",
                        f"--arms numerical --seed 1 --tag {tag}",
                        f"--task {task} --start native --solver ipopt {placement}",
                        "--config latent --set correction_cost_weight=10.0",
                        f"{scene_args} --base-start {rule} --shelf-inset 0.1",
                        f"--max-target-rejections {MAX_REJECTIONS}",
                        robot_args, f"--checkpoint {ckpt}", "--prepare-only"]))
                    assert "|" not in args
                    yield f"{tag}|{env}|{driver}|{args}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--robots", default=",".join(ROBOTS))
    ap.add_argument("--slow-configs", default="", help="comma list drawn with --slow-targets")
    ap.add_argument("--slow-targets", type=int, default=15)
    ap.add_argument("--slow-robots", default="", help="comma list: every configuration slow")
    ap.add_argument("--only", default=None, help="a file of tags (one per line) to keep")
    ap.add_argument("--tally", type=int, default=300, help="LIK_TARGET_TALLY_SECONDS (0: none)")
    a = ap.parse_args()
    only = None if a.only is None else {l.strip() for l in open(a.only) if l.strip()}
    slow = tuple(c for c in a.slow_configs.split(",") if c)
    lines = list(items(a.robots.split(","), slow=slow, slow_targets=a.slow_targets, only=only,
                       tally=a.tally, slow_robots=tuple(r for r in a.slow_robots.split(",") if r)))
    head = ["# learned-ik mobile-base obstacle geometry probe (prepare-only): generated by "
            "cluster/gen_mobile_probe_manifest.py (do not edit by hand).",
            "# format: <id>|<env assignments or ->|<script>|<args>   (the id is the run's tag)"]
    with open(a.output, "w") as f:
        f.write("\n".join(head + lines) + "\n")
    print(f"{len(lines)} items -> {os.path.relpath(a.output)}")


if __name__ == "__main__":
    main()
