"""Emit the target-grid cache manifests (src/target_grid_cache.py; Tommy 2026-12-08: build it).

The matrix is Tommy's leaning FULL (not approved): five robots x grasp/pose x {none, spheres
8/16/32/64, pillars r120} x base rules {uniform, facing}, 60 targets x 8 guesses. Spheres are
placed after the grid and the base rules only change the guesses, so the matrix holds 20
distinct target grids: robot x task x {mobile, mobile_pillars_r120}.

    build    20 write items (base rule uniform): sample each grid once, resumably, and record
             its grid_hash. Longest first.
    verify   read items for every configuration of the matrix (the uniform ones under the
             ipopt combo, the facing ones under svgdL: the key ignores solver arguments), plus
             independent regenerations of the facing grids (write items: a second sampling of
             the same key must give the same digests; they record the facing grid_hash) for
             none and the rigid arms' r120, plus a continuation of every --pending build.
    pending  read items for the --pending grids only (after their builds are collected).

Prepare-only, CPU (xeon-p8). Arguments mirror cluster/csail/gen_mobile_manifest.py's FULL items
(gm.ROBOTS, gm.COMBOS), so a FULL drawn from that generator has the same keys.

    python cluster/gen_target_cache_manifest.py build -o cluster/manifest_mb_tgcb2.txt
    python cluster/gen_target_cache_manifest.py verify --pending soft12:pillars_r120 \\
        -o cluster/manifest_mb_tgcv.txt
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "csail"))
import gen_mobile_manifest as gm            # noqa: E402

CACHE = "results/target_grid_cache"
ROBOTS = ("soft12", "panda", "cusp7", "screw7_p050", "iiwa")
SCENES = {"none": "mobile", "pillars_r120": "mobile_pillars_r120"}
SPHERES = (8, 16, 32, 64)
## Minutes per grid with the fast sampler (docs/notes-mobile-base.md), for ordering only.
EXPECT_MIN = {("soft12", "pillars_r120"): 300, ("panda", "pillars_r120"): 70,
              ("cusp7", "pillars_r120"): 70, ("screw7_p050", "pillars_r120"): 23,
              ("iiwa", "pillars_r120"): 20}
BUILD_ENV = "LIK_TARGET_TALLY_SECONDS=600"


def args_for(robot, task, scene, rule, combo, extra=""):
    _, robot_args, ckpt = gm.ROBOTS[robot]
    arms, solver, solver_args = gm.COMBOS[combo]
    placement = ("--target-placement shelf --placement-point fingertips"
                 if task == "pose" else "--target-placement shelf")
    return " ".join(filter(None, [
        "--targets 60 --guesses 8 --wall-time 180.0",
        f"--arms {arms} --seed 1",
        f"--task {task} --start native --solver {solver} {placement}",
        "--config latent --set correction_cost_weight=10.0",
        f"--scene {scene} --base-start {rule} --shelf-inset 0.1",
        robot_args, f"--checkpoint {ckpt}", solver_args,   # no flow_cuda_graph: it needs --compile, and the key ignores both
        f"--prepare-only --target-cache {CACHE}", extra]))


def line(tag, env, robot, args):
    assert "|" not in args
    return f"{tag}|{env}|{gm.ROBOTS[robot][0]}|{args} --tag {tag}"


def build_items(only=None, suffix=""):
    keys = [(r, c) for r in ROBOTS for c in SCENES]
    keys.sort(key=lambda k: -EXPECT_MIN.get(k, 5))
    for robot, config in keys:
        if only is not None and (robot, config) not in only:
            continue
        for task in ("mug", "pose"):
            tag = f"mb_TGCB_{robot}_{config}_{task}{suffix}"
            yield line(tag, BUILD_ENV, robot, args_for(
                robot, task, SCENES[config], "uniform", "ipopt", "--target-cache-mode write"))


def read_items(keys):
    for robot, config in keys:
        for task in ("mug", "pose"):
            for rule, combo in (("uniform", "ipopt"), ("facing", "svgdL")):
                variants = [("", "")]
                if config == "none":
                    variants += [(f"_obst{n}", f"--obstacles per_target --obstacle-count {n}")
                                 for n in SPHERES]
                for name, extra in variants:
                    tag = f"mb_TGCV_{robot}_{config}{name}_{task}_{rule}"
                    yield line(tag, "-", robot, args_for(robot, task, SCENES[config], rule,
                                                         combo, extra))


def regen_items(keys):
    for robot, config in keys:
        if robot == "soft12" and config != "none":
            continue                    # ~5 h a grid: its facing hash is not regenerated
        for task in ("mug", "pose"):
            tag = f"mb_TGCR_{robot}_{config}_{task}_facing"
            yield line(tag, BUILD_ENV, robot, args_for(
                robot, task, SCENES[config], "facing", "svgdL", "--target-cache-mode write"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "verify", "pending"))
    ap.add_argument("--pending", action="append", default=[], metavar="ROBOT:CONFIG",
                    help="a grid whose build is still running (resumes from its checkpoint)")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    pending = {tuple(p.split(":")) for p in a.pending}
    every = [(r, c) for r in ROBOTS for c in SCENES]
    done = [k for k in every if k not in pending]
    if a.stage == "build":
        lines = list(build_items())
    elif a.stage == "verify":
        lines = (list(build_items(only=pending, suffix="_cont")) + list(regen_items(done))
                 + list(read_items(done)))
    else:
        lines = list(read_items(sorted(pending)))
    head = [f"# learned-ik target-grid cache, stage {a.stage} (prepare-only, CPU): generated by "
            "cluster/gen_target_cache_manifest.py (do not edit by hand).",
            "# format: <id>|<env assignments or ->|<script>|<args>   (the id is the run's tag)"]
    with open(a.output, "w") as f:
        f.write("\n".join(head + lines) + "\n")
    print(f"{len(lines)} items -> {os.path.relpath(a.output)}")


if __name__ == "__main__":
    main()
