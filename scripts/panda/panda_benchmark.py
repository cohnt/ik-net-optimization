"""Paired-grid benchmark of the three IK formulations.

    learned     c (conditioning pose), z (latent), q_c (joint-space correction);
                q = IKFlow(c, z) + q_c
    numerical   the joint angles q
    analytic    the end-effector pose and redundancy parameter, through closed-form IK

Every formulation goes through the same `IKFlowProgram` machinery, is given the same
targets, the same wall-clock cap, the same tolerances and -- under the default
`--start paired` -- the same starting configuration. Success is verified from the
returned point rather than taken from the solver's status; see `src/benchmark.py`.

Usage:
    python panda_benchmark.py --task mug   --targets 20 --guesses 3 --wall-time 20
    python panda_benchmark.py --task pose  --targets 20 --guesses 3 --config seeded
"""
import argparse
import hashlib
import os
import sys
from ast import literal_eval
from dataclasses import fields, replace

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.utils import (RepoDir, BuildEnv, GenerateDiagramWithMug, HiddenPrints,
                       CalculateError)
from src import benchmark as bm
from src.obstacles import benchmark_hooks as bh
from src.target_screening import PILLAR_SCENES
from src.shelf_regions import DEFAULT_SHELF_DEPTH_INSET, ShelfCompartmentRegions
from src.target_screening import (MAX_CONSECUTIVE_REJECTIONS, SCENES,
                                  ContainmentPose, FloatingMugScreen,
                                  FormatTargetStats,
                                  SampleShelfTargets, SceneFile)
from src.generic_program import ProgramOptions, orientation_error_rpy
from src.analytic_program import CheckClipCannotEscapeGate
from src.panda_program import (PandaIKProgram, PandaIKProgramNumerical,
                               PandaIKProgramAnalytic, PandaMugProgram,
                               PandaMugProgramNumerical, PandaMugProgramAnalytic)
from src.mobile_base.pillars import MOBILE_PILLAR_SCENES
from src.fast_target_sampling import SampleTargets
from src.target_grid_cache import CheckCachedGrid
from src.mobile_base.harness import (AddMobileArgs, CheckMobileArgs, CheckMobileObstacles,
                                     MobileClass,
                                     MobileSetup, MobileTagTokens)
from src.target_screening import RobotInstances
from pydrake.all import Quaternion, RigidTransform, RollPitchYaw, RotationMatrix
from pydrake.geometry import Meshcat
from tqdm import tqdm


# Ladder configurations. Each is an override of the base options; "baseline" is the
# code exactly as it stood before this overhaul, so every later row is a delta from a
# measured starting point rather than from an assumption.
CONFIGS = {
    # The ladder is cumulative: each row adds one change to the row above it, so a
    # success-rate move can be attributed. "baseline" is the code as it stood before the
    # overhaul, including the wrong conditioning frame, so every later row is a delta from
    # something measured rather than from something assumed.
    "baseline":     dict(calibrate_flow_frame=False, share_flow_evaluations=False),
    "frame":        dict(share_flow_evaluations=False),
    "eval":         dict(share_flow_evaluations=True),
    "latent":       dict(share_flow_evaluations=True,
                         latent_trust_region=4.0),
    # The A/B of the trust-region RULE (PI, 2026-10-08): `round(sqrt(dim_latent) + 1.5, 2)`
    # computed from the loaded chart, which every other robot already carries. On the Panda
    # that is 4.15 against `latent`'s 4.0; it is a flag, so the A/B needs no code edit.
    "latent_rule":  dict(share_flow_evaluations=True, latent_trust_region_rule=True),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["mug", "pose"], default="mug")
    p.add_argument("--targets", type=int, default=20)
    p.add_argument("--guesses", type=int, default=3)
    p.add_argument("--wall-time", type=float, default=20.0)
    p.add_argument("--solver", choices=["ipopt", "snopt", "nlopt", "svgd"], default="ipopt",
                   help="the solver axis is three METHOD CLASSES, not three vendors: "
                        "ipopt is interior point, snopt is SQP, nlopt is an augmented "
                        "Lagrangian (LD_AUGLAG). Each converges at its own defaults -- "
                        "transplanting one solver's tolerances onto another makes the "
                        "axis a handicap rather than a comparison. Note nlopt reports no "
                        "iteration count at all, so its runs are read by the map-evaluation "
                        "counters instead; see src/generic_program.py ResetEvalCounts.")
    p.add_argument("--start", choices=["paired", "native"], default="paired",
                   help="paired: every arm starts at the same q_init, in its own variables "
                        "(SetStartFromQ). native: every arm uses its own initialisation -- "
                        "the flow's latent drawn from its prior, the analytic map's "
                        "redundancy parameter and branch drawn from theirs, the joint-space "
                        "arm from a random configuration. Sampled, never searched: no "
                        "candidate is scored against the problem in either mode.")
    p.add_argument("--checkpoint", default=None,
                   help="Path to a locally trained Panda .pkl chart. Default: the upstream "
                        "pretrained panda__full__lp191_5.25m, downloaded by ikflow. The "
                        "architecture is read from the checkpoint's .arch.json sidecar and "
                        "cross-checked against the weights, so no architecture flags are "
                        "needed. Recorded in the run metadata AND the tag.")
    p.add_argument("--arms", default="learned,numerical,analytic")
    p.add_argument("--config", default="baseline")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task-tol", type=float, default=1e-3,
                   help="task-space gate: metres off the mug axis / per-axis position "
                        "error. DELIBERATELY an order of magnitude looser than the "
                        "solver's constraint tolerance (ik_constraint_tol = 1e-4), and "
                        "that gap must not be closed -- Thomas, 2026-09-03: \"go back to "
                        "1e-4 actual tol and 1e-3 task tol, to avoid this issue (that's "
                        "why I did it in the first place)\". An interior-point method "
                        "parks ON an active bound, so at convergence the gated quantity "
                        "sits at the bound plus or minus rounding: measured over 480 iiwa "
                        "pose cells, 64%% of joint-space solutions are a rounding error "
                        "above the 1e-4 they are pinned to, and none are above 1.01e-4. A "
                        "gate at the bound would score which way the last ulp fell, and "
                        "appeared to reverse a real result. The gate measures whether the "
                        "arm reached the target, not whose rounding is smaller. The raw "
                        "errors are stored per record, so any other gate can be "
                        "recomputed from the summary without re-running.")
    p.add_argument("--tag", default=None, help="subdirectory under results/")
    p.add_argument("--guess-filter", choices=["none", "charted"], default="none",
                   help="'charted' rejection-samples the shared guess list into the four "
                        "wide analytic branches (elbow branch A=+1). Applied once, to the "
                        "guesses every arm receives, before any solve -- pairing is "
                        "preserved and nothing is scored against the problem. The grid is "
                        "conditioned on the analytic chart, so its table answers 'given a "
                        "start in a wide bundle, how do the arms compare?' and is reported "
                        "separately with that caveat.")
    p.add_argument("--cells", default=None, metavar="TI:GI[,TI:GI...]",
                   help="run only these (target, guess) cells of the seeded grid -- "
                        "a debugging aid for reproducing a single archived cell")
    p.add_argument("--shard", default=None, metavar="K/N",
                   help="run shard K of N of the seeded grid, split target-major (whole "
                        "targets per shard). The grid is drawn and hashed before any "
                        "filtering, so a shard is bit-identical to those cells of the "
                        "unsharded run; '_shardKofN' is appended to the tag so shards "
                        "cannot overwrite each other, and cluster/merge_shard_summaries.py "
                        "pools them and recomputes the summary over the whole grid.")
    p.add_argument("--cell-timeout", type=float, default=None,
                   help="seconds before a stalled cell dumps every thread's stack to "
                        "stalls.txt (default 5*wall_time + 300). Worth raising when "
                        "--wall-time is deliberately non-binding, e.g. under --set max_iter.")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the flow Jacobian (1.33x on it, ~1.5x on an "
                        "AutoDiffXd VarsToQ). Compiled once per process and warmed up "
                        "before the grid, so no cell pays the ~10 s penalty -- but it "
                        "moves the learned arm's success rate inside a fixed wall-clock "
                        "cap, so every run being compared must set it the same way.")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE",
                   help="override any ProgramOptions field, e.g. --set correction_bound=0.4. "
                        "Applied after --config, recorded in the metadata and the tag.")
    p.add_argument("--scene", choices=("hardened", "nobin", "legacy", "mobile") + PILLAR_SCENES + MOBILE_PILLAR_SCENES, default="hardened",
                   help="`hardened` is the campaign scene: four shelves, two tables, no bin "
                        "and no decorative mugs. `nobin` drops ONLY the bin, keeping the "
                        "clutter -- it exists to separate 'targets must be in a shelf' from "
                        "'the scene lost obstacles', which the 2026-09-15 campaign confounded "
                        "on the iiwa (iiwa only; the Panda grasp scene never had decorative "
                        "mugs). `legacy` is the pre-2026-09-15 scene, kept so archived runs "
                        "reproduce. The obstacle set changes which uniform draws survive, so "
                        "these produce different grids by construction.")
    p.add_argument("--target-placement", choices=("shelf", "free", "auto"), default="auto",
                   help="`shelf` accepts a sampled target only if its point lands inside a "
                        "shelf compartment (and, on the grasp task, only if the mug placed "
                        "there does not penetrate the scene). `free` is the old sampler, "
                        "which accepted any collision-free draw. This is what makes the "
                        "obstacles part of the problem rather than scenery. `auto` (the "
                        "default) resolves to `shelf` for BOTH tasks -- Thomas's 2026-09-19 "
                        "call, which supersedes the 2026-09-15 one that left grasp free. "
                        "Grasp containment is what creates headroom: on free targets the "
                        "joint-space arm sits at 94-95%% and only ~25 cells of 480 are "
                        "winnable at all, while contained it drops to 300-323 and needs "
                        "965-970 median iterations against 125-176. It is adopted TOGETHER "
                        "with the 180 s cap, because at 45 s the iiwa's contained-grasp rows "
                        "are cap-bound (64-74 learned timeouts) and score as joint-space "
                        "wins, whereas at 180 s they are ties with zero timeouts and the "
                        "360 s column reproduces 180 s exactly. Use `free` to reproduce any "
                        "grasp column measured before this.")
    p.add_argument("--placement-point", choices=("wrist", "fingertips"), default="fingertips",
                   help="which point on the GRIPPER must lie inside a compartment. `wrist` "
                        "is the gripper base link, `fingertips` is between_fingers; they are "
                        "0.100 m apart on BOTH robots, which is the point -- rejection "
                        "sampling has to key on the same physical point on the hand or the "
                        "two robots are not solving comparable problems. (The task's own "
                        "target frame fails that: the iiwa's is the arm flange, the Panda's "
                        "the gripper mount, 84 mm apart.) They coincide on the grasp task, "
                        "where the mug is welded at between_fingers. Default `fingertips`, "
                        "adopted 2026-09-16: it is the faithful statement of the task -- the "
                        "GRIPPER reaches into the shelf, not the wrist -- and it scores higher "
                        "for both arms on every row, because requiring the wrist inside a "
                        "0.10 m compartment silently demands 0.1 m more penetration.")
    p.add_argument("--shelf-inset", type=float, default=DEFAULT_SHELF_DEPTH_INSET,
                   help="metres each shelf compartment is inset along its depth axis. "
                        "Symmetric, because shelves.sdf has no back wall. Deeper is harder "
                        "AND rarer -- see scripts/probe_shelf_acceptance.py before moving it; "
                        "0.125 is not fielded.")
    p.add_argument("--max-target-rejections", type=int, default=MAX_CONSECUTIVE_REJECTIONS,
                   help="consecutive rejected candidates before target sampling gives up. "
                        "A tail bound, not a budget; the default is sized from the measured "
                        "acceptance rates.")
    AddMobileArgs(p)
    bh.add_arguments(p)
    args = p.parse_args()
    bh.check_arguments(args)
    CheckMobileObstacles(args)
    return args


def apply_overrides(options, overrides):
    """`--set name=value` -> a replace() on the options, validated against the dataclass."""
    parsed = {}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--set expects NAME=VALUE, got {item!r}")
        name, _, value = item.partition("=")
        name = name.strip()
        if not any(f.name == name for f in fields(ProgramOptions)):
            raise SystemExit(f"--set: no such ProgramOptions field {name!r}")
        try:
            parsed[name] = literal_eval(value)
        except (ValueError, SyntaxError):
            parsed[name] = value
    return replace(options, **parsed), parsed


def main():
    args = parse_args()
    if args.shard and args.cells:
        raise SystemExit("--shard and --cells are mutually exclusive")
    shard = bm.parse_shard(args.shard)
    mobile = CheckMobileArgs(args)
    # A non-default checkpoint goes in the tag as well as the metadata: two runs of the
    # same grid against DIFFERENT networks are not comparable, and without this they would
    # resolve to the same summary.json and overwrite each other (the same trap --shard hit).
    ckpt_tok = ([os.path.splitext(os.path.basename(args.checkpoint))[0]]
                if args.checkpoint else [])
    # The scene's fingerprint goes in the tag AND the metadata, for the same reason the
    # checkpoint does: `grid_hash` hashes only q's, so a run on a defective gripper SDF and
    # one on the fixed SDF share a grid hash and would otherwise pair. The grasp task's mug
    # is appended in memory per target and no YAML names it, so it is folded in here.
    yaml_file = SceneFile("panda", args.task, args.scene)

    base_options = ProgramOptions(
        visualize=False,
        joint_centering_cost=1e-4,
        max_wall_time=args.wall_time,
        which_solver=args.solver,
        acceptable_tol=1e-3,
        acceptable_constr_viol_tol=1e-4,
        ik_constraint_tol=(1e-4, 0.01),
        mug_height=0.04,
    )
    base_options = replace(base_options, **CONFIGS[args.config],
                           compile_flow_jacobian=args.compile)
    base_options, overrides = apply_overrides(base_options, args.overrides)

    # `ik_constraint_tol` no longer forms any constraint bound -- the pose rows are a
    # hard equality (see IKFlowProgram.CreateIKConstraint) -- so what survives of it here
    # is purely a MEASUREMENT threshold: `ori_tol` is the pose gate's orientation bound.
    # It is read from the option rather than scaled off the position tolerance, which is
    # what the gate used to do (`10 * task_tol`, equal to ik_constraint_tol[1] only by
    # coincidence at the default task_tol of 1e-3, so moving one would silently have
    # dragged the other). The position entry is deliberately unused: the gate's position
    # threshold is `task_tol`, kept an order of magnitude looser than any bound the
    # solver optimises against.
    _, ori_tol = base_options.ik_constraint_tol
    slack = base_options.acceptable_constr_viol_tol

    # A local generator for the grid, so that the targets and guesses cannot be shifted by
    # anything else drawing from the global stream -- which is exactly what used to happen:
    # CalibrateFlowFrame drew four configurations in __init__ and returned early when it was
    # disabled, so the ladder's baseline rung ran on a different grid from every other rung
    # and no cross-rung comparison was paired. The global seed stays for incidental draws.
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    # No visualization means no Meshcat server. This process used to stand up two of them
    # unconditionally, so forty ranks on a cluster node meant eighty websocket servers.
    meshcat = Meshcat() if base_options.visualize else None
    # The hardened scene drops the bin and (on the pose scene) the seven decorative mugs;
    # `--scene legacy` restores the pre-2026-09-15 obstacle set. See src/target_screening.py.
    spec = SCENES[("panda", args.task)]

    with HiddenPrints():
        diagram = BuildEnv(meshcat=meshcat, directives_file=yaml_file)
        # One program, used only to sample targets and to hold the loaded network so
        # every later program shares it (the flow is ~1.8 s to load).
        sampler_cls = PandaMugProgram if args.task == "mug" else PandaIKProgram
        if mobile:
            sampler_cls = MobileClass("panda", args.task, "learned")
        sampler = sampler_cls(diagram, options=base_options, checkpoint=args.checkpoint)
        sampler.create_prog()
    ik_solver = sampler.ik_solver
    lower = sampler.plant.GetPositionLowerLimits()
    upper = sampler.plant.GetPositionUpperLimits()
    mobile_setup = MobileSetup("panda", sampler, args) if mobile else None

    def sample_collision_free():
        while True:
            q = rng.uniform(lower, upper)
            sampler.plant.SetPositions(sampler.plant_context, q)
            if sampler.collision_free_constraint_eval.Eval(q) < 1:
                return q

    ## ------------------------------- targets ------------------------------- ##
    # Sampling a configuration and taking its gripper pose guarantees every target is
    # reachable and, for the mug, that at least one valid grasp exists. Under
    # `--target-placement shelf` the draw is additionally rejected unless the target lands
    # inside a shelf compartment -- which is what makes the scene's obstacles part of the
    # problem instead of scenery. Acceptance is ~0.2-0.7% of collision-free draws, so this
    # costs ~12 s per grid; see scripts/probe_shelf_acceptance.py.
    placement = args.target_placement
    if placement == "auto":
        ## Both tasks, since 2026-09-19. See --target-placement's help.
        placement = "shelf"
    regions = (ShelfCompartmentRegions(args.shelf_inset) if placement == "shelf" else None)
    if mobile and regions is not None:
        regions = mobile_setup.Regions(args.shelf_inset)
    target_pose_of, placement_point = ContainmentPose(
        sampler.plant, sampler.plant_context, spec, args.placement_point)
    # The mug is welded at the target point, so a target inside a compartment can still put
    # the mug through a shelf board. Drake never generates collision candidates between two
    # ANCHORED geometries, so that overlap is invisible on the solve scene and needs its own
    # diagram with the mug unwelded. The pose task places no object and needs no screen.
    mug_screen = None
    if regions is not None and args.task == "mug":
        with HiddenPrints():
            mug_screen = FloatingMugScreen(yaml_file,
                                           RobotInstances("panda", args.task, args.scene))

    target_qs, target_stats = SampleTargets(
        sampler, mobile_setup, rng, placement_point, args, args.targets,
        draw=((lambda: mobile_setup.Draw(rng)) if mobile
              else (lambda: rng.uniform(lower, upper))),
        collision_free=lambda q: sampler.collision_free_constraint_eval.Eval(q) < 1,
        target_pose=target_pose_of, regions=regions,
        screen=(lambda X: mug_screen.Penetrates([X])) if mug_screen else None,
        max_consecutive_rejections=args.max_target_rejections,
        label=f"panda/{args.task}/{placement}/{args.placement_point}",
        progress=tqdm(total=args.targets, desc="targets"))
    print(FormatTargetStats(f"panda/{args.task}", target_stats))

    def sample_guess():
        # A property of the *grid*, identical for every arm: with --guess-filter charted,
        # keep drawing until the guess lies in the half of the analytic chart the
        # historical 4-branch map covers (elbow branch A = +1; ~90% of configurations).
        while True:
            q = sample_collision_free()
            if args.guess_filter == "none":
                return q
            from src.panda_analytic_ik import Analytic_IK_Panda
            if Analytic_IK_Panda().gc(np.asarray(q, dtype=float)[:7], branches=3)[2] > 0:
                return q

    # Per-target guesses (Thomas, 2026-09-01): statistically better -- start-dependent
    # effects average over n_targets independent draws instead of riding on a handful of
    # shared ones -- and cross-target comparability of guesses was never used, arguably
    # harmful. Pairing is untouched: every arm still receives the identical q_init per cell.
    if mobile:
        guesses = mobile_setup.Guesses(target_qs, args.guesses)
    else:
        guesses = [[sample_guess() for _ in range(args.guesses)]
                   for _ in range(args.targets)]
    # Identical cells across runs are what makes the ladder and the sweeps paired; record a
    # hash of them so a mismatch is visible in the summary rather than silently compared.
    grid_hash = hashlib.sha1(np.asarray(
        target_qs + [g for row in guesses for g in row]).tobytes()).hexdigest()[:12]
    ## Obstacles (src/obstacles/benchmark_hooks.py): prepared AFTER the grid is drawn, from their
    ## own per-target generators, so the grid and grid_hash are exactly the record's; the tag
    ## (it carries the scene fingerprint) is therefore resolved here, not at the top.
    CheckCachedGrid(args, target_stats, grid_hash)   # the target-grid cache: record or check
    plan = bh.ObstaclePlan(args, "panda", yaml_file, RobotInstances("panda", args.task, args.scene))
    plan.set_grid(sampler, target_qs, guesses, target_pose_of, target_stats)
    scene_fp = bm.scene_fingerprint(
        yaml_file, extra_models=([os.path.join(RepoDir(), bm.MUG_MODEL_FILE)]
                                 if args.task == "mug" else ()),
        extra_payload=plan.payload())
    tag = args.tag or "_".join(
        [args.task, args.config, args.solver, args.start] + ckpt_tok
        + [f"{k}{v}" for k, v in (i.split("=", 1) for i in args.overrides)]
        + (["compiled"] if args.compile else []) + MobileTagTokens(args) + [scene_fp[:8]]
        + plan.tag_tokens())
    # The suffix is what makes a shard shard-safe: without it every shard of a run
    # resolves to the same log_dir and the same summary.json and they overwrite one
    # another. Matches the `_shard(\d+)of(\d+)$` convention the merger keys on.
    if shard is not None:
        tag = f"{tag}_shard{shard[0]}of{shard[1]}"
    log_dir = os.path.join(RepoDir(), "results/panda/benchmark", tag)
    out_path = os.path.join(log_dir, "summary.json")

    # Resolved here, before the scenes are built, because the mug loop below only builds
    # the targets this shard will actually solve.
    if shard is not None:
        cells = bm.shard_cells(*shard, args.targets, args.guesses)
    elif args.cells:
        cells = [tuple(map(int, c.split(":"))) for c in args.cells.split(",")]
    else:
        cells = None

    compile_seconds = None
    if args.compile and not args.prepare_only:
        compile_seconds = sampler.WarmUpJacobian()
        print(f"compiled the flow Jacobian in {compile_seconds:.1f} s")
    if base_options.which_solver == "svgd" and not args.prepare_only:
        ## The svgd solver's compile cost, paid here for the reason the Jacobian's is: so
        ## the first timed cell does not carry it. Folded into compile_seconds.
        svgd_seconds = sampler.WarmUpSvgdStep()
        compile_seconds = (compile_seconds or 0.0) + svgd_seconds
        print(f"warmed up the svgd step in {svgd_seconds:.1f} s")

    if args.task == "mug":
        mug_meshcat = Meshcat() if base_options.visualize else None
        # Only this shard's targets need a scene built. The draws above are unconditional,
        # so the grid and its hash are untouched; without this gate an N-shard split would
        # pay N times the (expensive) mug-scene construction for scenes it never solves.
        wanted = plan.wanted(cells, args.targets)
        targets = [None] * len(target_qs)
        for ti, q in enumerate(tqdm(target_qs, desc="mugs")):
            if ti not in wanted and not plan.active:
                continue
            with HiddenPrints():
                built = GenerateDiagramWithMug(q, sampler, yaml_file, mug_meshcat,
                                               obstacle_centres=plan.centres(ti))
                plan.on_diagram(ti, built[0], base_options)
            if ti in wanted:
                targets[ti] = built
    else:
        wanted = plan.wanted(cells, args.targets)
        plan.pose_diagrams(diagram, wanted, base_options)
        targets = []
        for q in target_qs:
            sampler.plant.SetPositions(sampler.plant_context, q)
            pose = sampler.frame.CalcPoseInWorld(sampler.plant_context)
            targets.append(np.array([*pose.translation(),
                                     *pose.rotation().ToQuaternion().wxyz()]))

    ## ------------------------------ task gates ----------------------------- ##
    if args.task == "mug":
        def task_gate(program, q):
            # Ask for `between_fingers` by name rather than using `program.frame`: the
            # gate should measure the same physical point whatever each formulation calls
            # its own frame. (PandaMugProgramAnalytic used to leave `self.frame` on
            # `panda_hand`, 0.1 m away from the grasp; it no longer does, but the gate has
            # no business depending on that.)
            program.plant.SetPositions(program.plant_context, q)
            grasp = program.plant.GetFrameByName("between_fingers")
            p_W = grasp.CalcPoseInWorld(program.plant_context).translation()
            p_M = program.target_mug.middle.inverse() @ p_W
            axis_error = float(np.linalg.norm(p_M[:2]))
            height = float(abs(p_M[2]))
            ok = (axis_error <= args.task_tol
                  and height <= program.options.mug_height + args.task_tol)
            return ok, dict(axis_error=axis_error, height=height)
    else:
        def task_gate(program, q):
            translation, wxyz = program.fk(q)
            target = program.target_pose
            axis_max = float(np.max(np.abs(np.asarray(translation) - target[:3])))
            target_rpy = RollPitchYaw(RotationMatrix(Quaternion(target[3:]))).vector()
            rpy_max = float(np.max(np.abs(
                np.asarray(orientation_error_rpy(wxyz, target_rpy), dtype=float))))
            angle, distance = CalculateError(
                RigidTransform(Quaternion(wxyz), translation),
                RigidTransform(Quaternion(target[3:]), target[:3]))
            ok = axis_max <= args.task_tol and rpy_max <= ori_tol
            return ok, dict(pos_error=axis_max, rpy_error=rpy_max,
                            pos_dist=float(distance), ori_error=float(angle))

    ## -------------------------------- the arms ----------------------------- ##
    if args.prepare_only:
        plan.write_prepare(log_dir, grid_hash, scene_fp)
        return
    numerical_options = replace(base_options, joint_centering_cost=1e0)
    ## The analytic arm centres at joint space's weight, not the learned arm's 1e-4 (Thomas,
    ## 2026-10-12; ../codebase weights both of its formulations 1e0). `reported_cost`
    ## divides by each arm's weight, so the cost columns compare either way.
    analytic_options = replace(base_options, joint_centering_cost=1e0)
    if any(a.startswith("analytic") for a in args.arms.split(",")):
        CheckClipCannotEscapeGate(analytic_options, slack)

    def build(cls, options, target, q_init, cell, **extra):
        if args.task == "mug":
            diagram_with_mug, mug = target
            with HiddenPrints():
                program = cls(diagram_with_mug, options=options, model=ik_solver)
                program.create_prog(target_mug=mug, **extra)
        else:
            with HiddenPrints():
                program = cls(plan.pose_diagram(cell[0], diagram), options=options, model=ik_solver)
                program.create_prog(target, **extra)
        if mobile:
            mobile_setup.Attach(program)
        with HiddenPrints():
            if args.start == "paired":
                program.clip_distance = program.SetStartFromQ(q_init)
            else:
                # A generator per cell, so a native start varies from guess to guess and
                # from target to target while staying reproducible from --seed.
                program.clip_distance = program.SetNativeStart(
                    q_init, np.random.default_rng([args.seed, *cell]))
        return program

    mug = args.task == "mug"
    learned_cls = PandaIKProgram
    if mug:
        learned_cls = PandaMugProgram
    numerical_cls = PandaMugProgramNumerical if mug else PandaIKProgramNumerical
    if mobile:
        learned_cls = MobileClass("panda", args.task, "learned")
        numerical_cls = MobileClass("panda", args.task, "numerical")
    all_arms = {
        "learned": bm.Arm(
            "learned",
            lambda t, g, c: build(learned_cls, base_options, t, g, c),
            base_options.joint_centering_cost),
        "numerical": bm.Arm(
            "numerical",
            lambda t, g, c: build(numerical_cls, numerical_options, t, g, c),
            numerical_options.joint_centering_cost),
        ## The map's frame offset is MEASURED by the program against the plant
        ## (src/analytic_program.py:MeasureAnalyticFrame), not passed in.
        "analytic": bm.Arm(
            "analytic",
            lambda t, g, c: build(PandaMugProgramAnalytic if mug else PandaIKProgramAnalytic,
                               analytic_options, t, g, c),
            analytic_options.joint_centering_cost),
        # The same formulation on the full 8-branch chart. A separate arm rather than a
        # config so the 4- and 8-branch columns land in one run on identical cells; the
        # only difference is the discrete branch set (and so which q_init the paired start
        # can represent -- the 4-branch chart cannot express ~10% of configurations).
        "analytic8": bm.Arm(
            "analytic8",
            lambda t, g, c: build(PandaMugProgramAnalytic if mug else PandaIKProgramAnalytic,
                               replace(analytic_options, analytic_branches=8), t, g, c),
            analytic_options.joint_centering_cost),
    }
    arms = [all_arms[name] for name in args.arms.split(",")]

    n_cells = len(cells) if cells is not None else args.targets * args.guesses
    bar = tqdm(total=len(arms) * n_cells, desc=tag)
    records = bm.run_grid(
        arms, targets, guesses, task_gate, log_dir, out_path,
        tol=slack, relaxed_tol=args.task_tol,
        cell_timeout=args.cell_timeout or (5 * args.wall_time + 300),
        cells=cells,
        # Paired means starting AT q_init: a cell whose q_init the arm's variables cannot
        # represent is an immediate failure (fail_reason "unrepresentable_start"), not a
        # solve from a projection. Native starts are the formulation's own draw, so the
        # rule does not apply there.
        unrepresentable_tol=(1e-3 if args.start == "paired" else None),
        progress=lambda *a: bar.update(1),
        metadata=dict(task=args.task, solver=args.solver, config=args.config,
                      wall_time=args.wall_time, seed=args.seed, grid_hash=grid_hash,
                      robot="panda",
                      scene=os.path.basename(yaml_file), scene_mode=args.scene,
                      scene_fingerprint=scene_fp,
                      obstacles=plan.metadata(),
                      latent_trust_region_effective=sampler.LatentTrustRadius(),
                      target_placement=placement,
                      shelf_inset=(args.shelf_inset
                                   if placement == "shelf" else None),
                      target_screen=(mug_screen is not None),
                      placement_point=placement_point,
                      placement_point_mode=args.placement_point,
                      target_candidates_drawn=target_stats["drawn"],
                      target_accept_rate=target_stats["accept_rate"],
                      compiled=args.compile, compile_seconds=compile_seconds,
                      overrides=overrides, start=args.start, guess_filter=args.guess_filter,
                      n_targets=args.targets, n_guesses=args.guesses,
                      shard=args.shard, checkpoint=args.checkpoint,
                      # The chart actually loaded (its resolved sidecar, with `family`), so a
                      # run records which network it solved through, not only a path.
                      chart_arch=ik_solver.arch,
                      **(mobile_setup.Metadata() if mobile else {}),
                      **bm.provenance()))
    bar.close()

    summary = bm.summarise(records, arms, args.targets, args.guesses)
    print()
    bm.print_table(summary, [a.name for a in arms])
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
