#!/usr/bin/env python3
"""Emit the mobile-base manifests (docs/notes-mobile-base.md; ops cluster/MOBILE_BASE_RUNBOOK.md).

Every item is a record item with the scene swapped: the flags are stage REMEASURE's (IPOPT, both
arms in one run) and the AL-SVGD pin's (R29 `pin4` learned / R30 `pin4kq` joint space), with
`--scene hardened` replaced by `--scene mobile --base-start <rule>` and the kernel by its mobile
counterpart (`cz` -> `bcz`, `q` -> `bq`; base-blind kernels are refused on a mobile program).
Nothing else differs: 180 s, lifted budgets, `--compile --set flow_cuda_graph=True`, native
starts, seed 1, shelf-contained targets (fingertips for pose).

    python cluster/csail/gen_mobile_manifest.py smoke -o cluster/csail/manifest_mb_smoke.txt
    python cluster/csail/gen_mobile_manifest.py pilot -o cluster/csail/manifest_mb_pilot.txt
    python cluster/csail/gen_mobile_manifest.py full -o cluster/manifest_mb_full.txt        # SC volta
    python cluster/csail/gen_mobile_manifest.py scsmoke -o cluster/manifest_mb_scsmoke2.txt  # SC debug-gpu (2: a fresh state dir; the first left a dead claim)
    python cluster/csail/gen_mobile_manifest.py fullb -o cluster/manifest_mb_fullb.txt      # SC volta, option B
    python cluster/csail/gen_mobile_manifest.py smokeb -o cluster/manifest_mb_smokeb.txt    # its smoke

FULLB is the FULL Tommy approved on 2026-12-09 ("Let's do B"): five robots x grasp/pose x
{none, spheres obst64, pillars r120} x base rules {uniform, facing}, arms IPOPT (both formulations),
learned AL-SVGD, learned AL-SVGD + C (`svgd_runaway_check=step_fused`, the same test and trajectory
as the smoke's `step`, one decode per step fewer) and joint-space AL-SVGD; 60 x 8. Targets are READ
from the verified target-grid cache (`--target-cache`, data/target_grid_digests.json). SMOKEB is
FULLB's own lines at one target (`--shard 0/60`; shard and clock are not in the cache key) and a
60 s clock: plumbing only, never a measurement.

FULL runs on SuperCloud volta (Thomas, 2026-12-01, this stage only), so its manifest sits where
cluster/submit_bench.sh reads one (`cluster/<basename>`); the run_items.sh format is shared.

Tags (= item ids) start with `mb_<STAGE>_`; `scripts/report_mobile.py --prefix mb_PILOT_` reads them.
"""
import argparse
import os

RULES = ("uniform", "facing", "home")
TASKS = ("mug", "pose")
ROBOTS = {   # name -> (driver, robot-selection args, checkpoint): the record's charts
    "panda": ("scripts/panda/panda_benchmark.py", "",
              "models/panda/panda__n6__step620000.pkl"),
    "iiwa": ("scripts/iiwa/iiwa_benchmark.py", "",
             "models/iiwa14/iiwa14__n4__step620000.pkl"),
    "screw7_p050": ("scripts/screw_arm/screw_arm_benchmark.py", "--robot screw7_p050",
                    "models/screw7_p050/screw7_p050__n6__step620000.pkl"),
    "soft12": ("scripts/soft_arm/soft_arm_benchmark.py", "--rung soft12",
               "models/soft12/soft12__n6__step620000.pkl"),
    ## The cuspidal arm (Thomas, 2026-12-03: in the matrix). Its record chart is the .npz.
    "cusp7": ("scripts/cusp_arm/cusp_arm_benchmark.py", "--robot cusp7",
              "models/cusp7/cusp7__n6__step620000.npz"),
}
CHART = {"panda": "n6", "iiwa": "n4", "screw7_p050": "n6", "soft12": "n6", "cusp7": "n6"}
SVGD_PIN = ("--set svgd_compile=True --set svgd_cuda_graph=True --set svgd_collision_backend=clearances "
            "--set svgd_outer_iters=1000000 --set svgd_kernel={kernel} --set svgd_rho=100000 "
            "--set svgd_paired_init=native --set svgd_gn_lm=10 --set svgd_lr=0.3 "
            "--set svgd_stop_patience=3")
COMBOS = {   # combo token -> (arms, solver, solver flags)
    "ipopt": ("learned,numerical", "ipopt", "--set max_iter=1000000"),
    "svgdL": ("learned", "svgd", SVGD_PIN.format(kernel="bcz")),
    "svgdJ": ("numerical", "svgd", SVGD_PIN.format(kernel="bq")),
}
## FULLB adds the C arm (Thomas, 2026-12-03: C vs default as a compared arm; not a default).
COMBOS_B = dict(COMBOS, svgdLC=("learned", "svgd", SVGD_PIN.format(kernel="bcz")
                                + " --set svgd_runaway_check=step_fused"))
LEVELS_B = {"none": "--scene mobile",
            "obst64": "--scene mobile --obstacles per_target --obstacle-count 64",
            "r120": "--scene mobile_pillars_r120"}
CACHE = "--target-cache results/target_grid_cache"
## FULLB shards per (combo, rule, level): the fewest divisors of 60 that keep the class's
## heaviest row at <= 4 GPU-h a shard, inside run_items.sh's 8 h ITEM_TIMEOUT. From the sizing
## of 2026-12-09 (mobile per-cell seconds from SVGDV on V100 and the pilot x 0.77, obstacle levels
## by the fixed-base V100 rung / rung-0 factor per arm, capped at the clock).
SHARDS_B = {("svgdL", "uniform"): {"none": 10, "obst64": 10, "r120": 10},
            ("svgdLC", "uniform"): {"none": 6, "obst64": 10, "r120": 10},
            ("svgdJ", "uniform"): {"none": 4, "obst64": 10, "r120": 10},
            ("ipopt", "uniform"): {"none": 4, "obst64": 4, "r120": 5},
            ("svgdL", "facing"): {"none": 3, "obst64": 4, "r120": 3},
            ("svgdLC", "facing"): {"none": 1, "obst64": 1, "r120": 1},
            ("svgdJ", "facing"): {"none": 3, "obst64": 6, "r120": 6},
            ("ipopt", "facing"): {"none": 2, "obst64": 2, "r120": 2}}
## Heaviest first (estimated GPU-h per class, same sizing).
RANK_B = ["svgdL_uniform", "svgdJ_uniform", "svgdLC_uniform", "ipopt_uniform", "svgdJ_facing",
          "svgdL_facing", "ipopt_facing", "svgdLC_facing"]
ROBOTS_B = ("soft12", "cusp7", "screw7_p050", "panda", "iiwa")
## SMOKEB: one line per robot, covering every combo, level and rule at least once.
SMOKE_B = [("soft12", "pose", "r120", "facing", "svgdLC"), ("cusp7", "mug", "obst64", "uniform", "svgdJ"),
           ("panda", "mug", "none", "uniform", "ipopt"), ("iiwa", "pose", "r120", "uniform", "svgdL"),
           ("screw7_p050", "mug", "obst64", "facing", "svgdL")]
STAGES = {   # stage -> (targets, guesses, wall, robots, tasks, rules)
    "PILOT": (16, 4, 180.0, ("panda", "iiwa", "screw7_p050", "soft12"), TASKS, RULES),
    # the pilot at the record's grid, 60 x 8 (Thomas, 2026-12-01: "the full grid as it stands")
    "FULL": (60, 8, 180.0, ("panda", "iiwa", "screw7_p050", "soft12"), TASKS, RULES),
    # SuperCloud plumbing check of FULL's tree (debug-gpu, one item per robot): the soft PCS arm's composed
    # map, learned arm, AL-SVGD with the clearances backend; never a measurement.
    "SCSMOKE": (1, 1, 60.0, ("panda", "soft12"), ("pose",), ("facing",)),
    # plumbing only: the GPU / CUDA-graph mobile path (uncovered locally) on a rigid arm, the
    # screw arm's grasp and the soft PCS arm's composed map; never a measurement.
    "SMOKE": (2, 2, 60.0, ("panda", "screw7_p050", "soft12"), None, ("facing",)),
}
## FULL shards per (combo, rule): the slowest pilot item of the class x 7.5 (480 / 64 cells), split
## target-major into the fewest divisors of 60 that keep a shard <= 4 h, well inside run_items.sh's
## 8 h ITEM_TIMEOUT (e.g. svgdL uniform: 21.8 h -> 6 x 3.6 h). Measured 2026-12-01 from mb_PILOT_.
SHARDS = {("svgdL", "uniform"): 6, ("svgdJ", "uniform"): 5, ("svgdL", "home"): 5,
          ("svgdJ", "home"): 5, ("ipopt", "home"): 4, ("svgdJ", "facing"): 4,
          ("ipopt", "uniform"): 4, ("svgdL", "facing"): 3, ("ipopt", "facing"): 2}
SMOKE_TASK = {"panda": "pose", "screw7_p050": "mug", "soft12": "pose"}


def items(stage):
    targets, guesses, wall, robots, tasks, rules = STAGES[stage]
    for robot in robots:
        driver, robot_args, ckpt = ROBOTS[robot]
        for task in (tasks or (SMOKE_TASK[robot],)):
            for rule in rules:
                for combo, (arms, solver, solver_args) in COMBOS.items():
                    if stage == "SCSMOKE" and combo != "svgdL":
                        continue
                    tag = f"mb_{stage}_{robot}_{CHART[robot]}_{task}_{rule}_{combo}"
                    placement = ("--target-placement shelf --placement-point fingertips"
                                 if task == "pose" else "--target-placement shelf")
                    args = " ".join(filter(None, [
                        f"--targets {targets} --guesses {guesses} --wall-time {wall}",
                        f"--arms {arms} --seed 1 --compile --tag {tag}",
                        f"--task {task} --start native --solver {solver} {placement}",
                        "--config latent --set correction_cost_weight=10.0",
                        f"--scene mobile --base-start {rule} --shelf-inset 0.1",
                        robot_args, f"--checkpoint {ckpt}",
                        "--set flow_cuda_graph=True", solver_args]))
                    assert "|" not in args and tag.isascii()
                    n = SHARDS.get((combo, rule), 1) if stage == "FULL" else 1
                    for k in range(n):
                        ## The driver appends `_shard{k}of{n}` to the tag itself, and
                        ## cluster/merge_shard_summaries.py keys on it.
                        shard = f" --shard {k}/{n}" if n > 1 else ""
                        ident = tag + (f"_shard{k}of{n}" if n > 1 else "")
                        yield f"{ident}|-|{driver}|{args}{shard}"


def line_b(stage, robot, task, level, rule, combo, shard=None, wall=180.0, cache=True, env="-"):
    driver, robot_args, ckpt = ROBOTS[robot]
    arms, solver, solver_args = COMBOS_B[combo]
    tag = f"mb_{stage}_{robot}_{CHART[robot]}_{task}_{level}_{rule}_{combo}"
    placement = ("--target-placement shelf --placement-point fingertips"
                 if task == "pose" else "--target-placement shelf")
    args = " ".join(filter(None, [
        f"--targets 60 --guesses 8 --wall-time {wall}",
        f"--arms {arms} --seed 1 --compile --tag {tag}",
        f"--task {task} --start native --solver {solver} {placement}",
        "--config latent --set correction_cost_weight=10.0",
        f"{LEVELS_B[level]} --base-start {rule} --shelf-inset 0.1",
        robot_args, f"--checkpoint {ckpt}",
        "--set flow_cuda_graph=True", solver_args, CACHE if cache else ""]))
    assert "|" not in args and tag.isascii() and "|" not in env
    ## `{id}` in env is the item's own id (a per-item path, e.g. stage SEGV2's trace directory).
    if shard is None:
        return [f"{tag}|{env.replace('{id}', tag)}|{driver}|{args}"]
    k, n = shard
    ident = f"{tag}_shard{k}of{n}"
    return [f"{ident}|{env.replace('{id}', ident)}|{driver}|{args} --shard {k}/{n}"]


def items_b(stage):
    if stage == "SEGV2":
        ## Phase 2 of the hunt (orchestrator OK 2026-12-12): SEGV's 12 items again, now also under
        ## LIK_CLEARANCE_TRACE. SEGV put all 7 crashes inside the batched CalcRobotClearances call
        ## (5 of 7 on a Drake worker thread); the trace leaves, per process, the batch each call is
        ## about to hand Drake, so a crash leaves the crashing batch for a local serial replay
        ## (scripts/svgd/replay_clearance_trace.py). The job's cwd is the root's repo/, so
        ## ../logs/clearance_trace/<id> lands in the root's logs/, which cluster/csail/collect.sh
        ## brings back (results/_csail/<c12>/.../logs/clearance_trace/).
        for level in ("none", "obst64"):
            for k in range(6):
                yield from line_b(stage, "screw7_p050", "mug", level, "uniform", "svgdL", shard=(k, 10),
                                  cache=False, env="PYTHONFAULTHANDLER=1 "
                                  "LIK_CLEARANCE_TRACE=../logs/clearance_trace/{id}")
        return
    if stage == "SEGV":
        ## The screw AL-SVGD segfault hunt (Tommy, 2026-12-11: "Yes, find the segfault"): FULLB's own
        ## screw grasp uniform L+SVGD shards (the rows that died 19 times in its first 45 h), run on
        ## CSAIL at PROCS=1 under PYTHONFAULTHANDLER=1 (the fatal-signal handler only, never the
        ## dump thread that crashed SCREWCAP) for the Python stack at the crash. No target cache on
        ## CSAIL: the grid regenerates, bit-identical to FULLB's by the cache's verification; none
        ## and obst64 share one quick screw grid. Tags mb_SEGV_ never meet FULLB's results.
        for level in ("none", "obst64"):
            for k in range(6):
                yield from line_b(stage, "screw7_p050", "mug", level, "uniform", "svgdL", shard=(k, 10),
                                  cache=False, env="PYTHONFAULTHANDLER=1")
        return
    if stage == "SMOKEB":
        for robot, task, level, rule, combo in SMOKE_B:
            yield from line_b(stage, robot, task, level, rule, combo, shard=(0, 60), wall=60.0)
        return
    out = []
    for robot in ROBOTS_B:
        for task in TASKS:
            for level in LEVELS_B:
                for rule in ("uniform", "facing"):
                    for combo in COMBOS_B:
                        n = SHARDS_B[(combo, rule)][level]
                        for k in range(n):
                            for ln in line_b(stage, robot, task, level, rule, combo,
                                             shard=(k, n) if n > 1 else None):
                                out.append((RANK_B.index(f"{combo}_{rule}"), ln))
    out.sort(key=lambda x: x[0])          # stable: robot/task/level order kept within a rank
    yield from (ln for _, ln in out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[s.lower() for s in STAGES] + ["fullb", "smokeb", "segv", "segv2"])
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    stage = a.stage.upper()
    lines = list(items_b(stage) if stage in ("FULLB", "SMOKEB", "SEGV", "SEGV2") else items(stage))
    if stage == "FULL":
        ## Longest items first, so the slowest (~22 h at 480 cells) never start last. The rank is
        ## the pilot's measured GPU hours per (combo, rule) (docs/notes-mobile-base.md, step 2).
        heavy = ["svgdL_uniform", "svgdL_home", "svgdJ_home", "svgdJ_uniform", "ipopt_home",
                 "ipopt_uniform", "svgdJ_facing", "svgdL_facing", "ipopt_facing"]
        def rank(line):
            *_, rule, combo = line.split("|")[0].split("_shard")[0].split("_")
            return heavy.index(f"{combo}_{rule}")
        lines.sort(key=rank)          # stable: robot/task order kept within a rank
    head = [f"# learned-ik mobile-base {stage}: generated by cluster/csail/gen_mobile_manifest.py "
            "(do not edit by hand).",
            "# format: <id>|<env assignments or ->|<script>|<args>   (the id is the run's tag)"]
    with open(a.output, "w") as f:
        f.write("\n".join(head + lines) + "\n")
    print(f"{len(lines)} items -> {os.path.relpath(a.output)}")


if __name__ == "__main__":
    main()
