#!/usr/bin/env python3
"""Emit the target-sampler IDENTITY + TIMING manifest (the sampler fix, Tommy 2026-12-08).

Every grid is drawn twice, prepare-only (no solve, no GPU): `--target-sampler plain` and
`--target-sampler fast`, with LIK_TARGET_TALLY_SECONDS set so each records its sampling time
and the generator state after (`rng_state_after`). Pass = identical grid_hash and
rng_state_after on every pair (scripts/report_sampler_identity.py), and on the fixed base the
grid_hash recorded by the collected run of the same grid.

Grids:
  * fixed base -- every distinct grid of stages OBSTV (record scene + sphere rungs, four record
    robots), PILLAR (r040/r080/r120), OBSTC and PILLARC (cusp7, through r080), read from the
    main checkout's manifests and normalised (prepare-only, `--arms numerical`, no compile,
    no shard), 60 targets x 8 guesses as recorded;
  * cusp7 PILLARC r120 (fixed base): timing only, 5 targets (the 500k-cap trip grid);
  * mobile base -- all five robots x grasp/pose x {none, pillars r040/r080/r120}, base rule
    uniform; rigid arms 60 targets on `none`, 15 on pillars; the soft PCS arm 5 / 3 / 1 / 1
    (the plain sampler needs ~75 min per target at r080/r120);
  * the empirical reach-bound check (scripts/check_reach_bound.py), one item per robot.

    python cluster/gen_sampler_identity_manifest.py --stages ../learned-ik/cluster \\
        -o cluster/manifest_mb_sid.txt
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "csail"))
import gen_mobile_manifest as gm            # noqa: E402

STAGES = ("stageOBSTV", "stagePILLAR", "stageOBSTC", "stagePILLARC")
ENV = "LIK_TARGET_TALLY_SECONDS=300"
DROP = [r"--compile\b", r"--shard \S+", r"--set flow_cuda_graph=\S+", r"--set max_iter=\S+",
        r"--set svgd_\S+", r"--arms \S+", r"--solver \S+", r"--start \S+", r"--tag \S+"]


def normalise(args):
    for pat in DROP:
        args = re.sub(pat, "", args)
    return " ".join(args.split())


def fixed_items(stage_dir):
    seen = {}
    for stage in STAGES:
        for line in open(os.path.join(stage_dir, f"manifest_{stage}.txt")):
            if line.startswith("#") or not line.strip():
                continue
            ident, _, script, args = line.rstrip("\n").split("|")
            source = ident.split("_shard")[0]
            m = re.match(r"sc_([A-Z]+\d*)_(\S+?)_n\d_", source)
            rung, robot = m.group(1), m.group(2)
            if stage == "stagePILLARC" and rung == "PILLARC120":
                continue                                     # timing only, below
            key = (script, normalise(args))
            if key in seen:
                continue
            task = "mug" if "--task mug" in args else "pose"
            seen[key] = (f"{rung}_{robot}_{task}", source)
    for (script, args), (name, source) in seen.items():
        yield name, script, args, source


def cusp_r120_items(stage_dir):
    for line in open(os.path.join(stage_dir, "manifest_stagePILLARC.txt")):
        if "PILLARC080" in line and "_shard0of" in line and "--solver ipopt" in line:
            ident, _, script, args = line.rstrip("\n").split("|")
            task = "mug" if "--task mug" in args else "pose"
            args = re.sub(r"--targets \d+", "--targets 5",
                          normalise(args).replace("pillars_r080", "pillars_r120"))
            yield f"PILLARC120_cusp7_{task}", script, args + " --max-target-rejections 20000000", "-"


MOBILE_TARGETS = {"none": 60, "pillars_r040": 15, "pillars_r080": 15, "pillars_r120": 15}
SOFT_TARGETS = {"none": 5, "pillars_r040": 3, "pillars_r080": 1, "pillars_r120": 1}


def mobile_items():
    for config, scene in (("pillars_r120", "mobile_pillars_r120"),
                          ("pillars_r080", "mobile_pillars_r080"),
                          ("pillars_r040", "mobile_pillars_r040"), ("none", "mobile")):
        for robot in ("soft12", "panda", "cusp7", "screw7_p050", "iiwa"):
            script, robot_args, ckpt = gm.ROBOTS[robot]
            for task in ("mug", "pose"):
                nt = (SOFT_TARGETS if robot == "soft12" else MOBILE_TARGETS)[config]
                placement = ("--target-placement shelf --placement-point fingertips"
                             if task == "pose" else "--target-placement shelf")
                args = " ".join(filter(None, [
                    f"--targets {nt} --guesses 8 --wall-time 180.0 --seed 1",
                    f"--task {task} {placement} --config latent",
                    "--set correction_cost_weight=10.0",
                    f"--scene {scene} --base-start uniform --shelf-inset 0.1",
                    "--max-target-rejections 200000000", robot_args, f"--checkpoint {ckpt}"]))
                yield f"MB_{config}_{robot}_{task}", script, args, "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="the main checkout's cluster/ directory")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    lines = []
    groups = [mobile_items(), cusp_r120_items(a.stages), fixed_items(a.stages)]
    sources = []
    for group in groups:
        for name, script, args, source in group:
            for sampler in ("plain", "fast"):
                tag = f"mb_SID_{name}_{sampler}"
                full = (f"{args} --arms numerical --solver ipopt --start native --tag {tag} "
                        f"--prepare-only --target-sampler {sampler}")
                assert "|" not in full
                lines.append(f"{tag}|{ENV}|{script}|{full}")
            sources.append(f"{name} {source}")
    for robot in ("soft12", "panda", "cusp7", "screw7_p050", "iiwa"):
        tag = f"mb_REACH_{robot}"
        lines.append(f"{tag}|-|scripts/check_reach_bound.py|--robot {robot} --tag {tag}")
    head = ["# learned-ik target-sampler identity + timing (prepare-only, CPU): generated by "
            "cluster/gen_sampler_identity_manifest.py (do not edit by hand).",
            "# format: <id>|<env assignments or ->|<script>|<args>   (the id is the run's tag)"]
    with open(a.output, "w") as f:
        f.write("\n".join(head + lines) + "\n")
    with open(a.output.replace(".txt", "_sources.txt"), "w") as f:
        f.write("# grid name -> the collected run whose recorded grid_hash it must equal\n")
        f.write("\n".join(sources) + "\n")
    print(f"{len(lines)} items ({len(sources)} grids) -> {os.path.relpath(a.output)}")


if __name__ == "__main__":
    main()
