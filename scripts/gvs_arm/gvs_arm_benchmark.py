"""Paired-grid benchmark on the GVS push-rod arm, learned against joint space.

The soft PCS arm's driver (`scripts/soft_arm/soft_arm_benchmark.py`) with the robot swapped:
the same harness, the same two arms, the same sampler-in-configuration-space discipline.
What "configuration" means here is the nine normalized ROD FORCES, and `to_plant` is
SoRoMoX solved to static equilibrium (`src/gvs_arm/model.py`); every plant vector the
harness needs is mapped through it, and the grid is drawn on the EXACT model whatever
forward model the programs carry.

The rungs vary only the backbone's Legendre order (0/1/2); inputs, taper, material and force
scales are identical, so targets ARE comparable across rungs in principle -- but each rung
still draws its own grid unless a stage deliberately shares one, since a target reachable
under one forward model is not guaranteed reachable under another.

`--fk marker --bundle DIR` solves through a marker-based forward model (`src/marker_fk_program.py`)
in the bundle's scene. The grid is still drawn by the exact arm in its own scene from the same
stream, so `grid_hash` matches the exact run's; `scripts/marker_fk/check_on_arm.py` checks the
solutions on the exact arm afterwards.

Usage:
    python gvs_arm_benchmark.py --task mug --rung gvs_pushrod9_o1 --checkpoint <path.pkl> \
        --targets 15 --guesses 2 --wall-time 20
"""
import argparse
import hashlib
import math
import os
import sys
import time
from ast import literal_eval
from dataclasses import fields, replace

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.utils import (RepoDir, BuildEnv, BuildTargetDiagram, GenerateDiagramWithMug,
                       HiddenPrints, Mug, MugTargetPose)
from src import benchmark as bm
from src.shelf_regions import DEFAULT_SHELF_DEPTH_INSET, ShelfCompartmentRegions
from src.target_screening import (MAX_CONSECUTIVE_REJECTIONS, SCENES, ContainmentPose,
                                  FloatingMugScreen, FormatTargetStats,
                                  SampleShelfTargets, SceneFile)
from src.generic_program import ProgramOptions, SolverArg, orientation_error_rpy
from src.gvs_arm.params import GetSpec, PRIMARY, RUNGS
from src.gvs_arm_program import (GvsArmIKProgram, GvsArmIKProgramNumerical,
                                 GvsArmMugProgram, GvsArmMugProgramNumerical)
from src.marker_fk.network import Bundle
from src.marker_fk_program import (MarkerFkIKProgram, MarkerFkIKProgramNumerical,
                                   MarkerFkMugProgram, MarkerFkMugProgramNumerical, NoChart)
from pydrake.all import Quaternion, RollPitchYaw, RotationMatrix
from pydrake.geometry import Meshcat
from jrl.robots import get_robot
from tqdm import tqdm


def Configs(spec):
    """The ladder, with the trust region sized to this robot's latent.

    Same convention as every robot here -- `sqrt(dim_latent) + ~1.5` -- which is 4.5 at the
    nine rod forces, on every rung, since the order ladder does not change the input width.
    """
    radius = spec.latent_radius
    return {
        "baseline": dict(calibrate_flow_frame=False, share_flow_evaluations=False),
        "frame":    dict(share_flow_evaluations=False),
        "eval":     dict(share_flow_evaluations=True),
        "latent":   dict(share_flow_evaluations=True, latent_trust_region=radius),
        ## The cross-robot A/B of the rule (PI, 2026-10-08): the same radius, but computed
        ## from the loaded chart inside the program, so one flag sizes every robot alike.
        ## Identical to `latent` on this robot; it exists so the A/B is one flag everywhere.
        "latent_rule": dict(share_flow_evaluations=True, latent_trust_region_rule=True),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["mug", "pose"], default="mug")
    p.add_argument("--rung", choices=sorted(RUNGS), default=PRIMARY,
                   help="which backbone order. The rungs share inputs, taper, material and "
                        "force scales and differ ONLY in the Legendre order of the strain "
                        "field -- the fidelity of the forward model at a fixed problem.")
    p.add_argument("--targets", type=int, default=15)
    p.add_argument("--guesses", type=int, default=2)
    p.add_argument("--wall-time", type=float, default=20.0)
    p.add_argument("--solver", type=SolverArg, choices=["ipopt", "snopt", "svgd"], default="ipopt",
                   help="three METHOD CLASSES: interior point, SQP, augmented Lagrangian. "
                        "Each at its own defaults; see the iiwa script.")
    p.add_argument("--start", choices=["paired", "native"], default="paired")
    p.add_argument("--arms", default="learned,numerical")
    p.add_argument("--config", default="latent")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task-tol", type=float, default=1e-3,
                   help="task-space gate, deliberately an order of magnitude looser than "
                        "any bound the solver optimises against. See the iiwa script.")
    p.add_argument("--checkpoint", default=None,
                   help="path to this rung's IKFlow .pkl. REQUIRED: unlike the Panda there "
                        "is no published chart for this robot to fall back on, and unlike "
                        "the iiwa there is no shipped one. The architecture comes from the "
                        "checkpoint's own .arch.json sidecar, so there is no --nb-nodes: a "
                        "sidecar is written at export and a contradicting one raises.")
    p.add_argument("--fk", choices=("analytic", "learned", "marker"), default="analytic",
                   help="the FORWARD MODEL. `analytic` is SoRoMoX's GVS rod solved to "
                        "static equilibrium -- exact to its quadrature, differentiated "
                        "implicitly. `learned` swaps in a surrogate over the same body "
                        "layout (a CONTROL: the joint-space arm uses it too); no surrogate "
                        "has been fitted for this robot yet. Success is always verified "
                        "against the exact model, so an arm is never graded by its own "
                        "model of the robot. `marker` is the `--bundle`'s forward model, "
                        "solved in the bundle's scene and verified on that model.")
    p.add_argument("--bundle", default=None, metavar="DIR",
                   help="with --fk marker: the forward-model bundle. --checkpoint is then the "
                        "flow trained on it, needed for the learned arm only.")
    p.add_argument("--scene-margins", default="plain", metavar="NAME",
                   help="with --fk marker: which of the bundle's scenes (info['scenes']) to solve in.")
    p.add_argument("--tag", default=None)
    p.add_argument("--cells", default=None, metavar="TI:GI[,TI:GI...]")
    p.add_argument("--shard", default=None, metavar="K/N")
    p.add_argument("--cell-timeout", type=float, default=None)
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the flow's Jacobian. The forward model is JAX and "
                        "always jitted, so this governs the flow alone; it still changes "
                        "how many iterations fit in a fixed cap, so compared runs must set "
                        "it the same way.")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="NAME=VALUE")
    p.add_argument("--scene", choices=("hardened", "nobin", "legacy"), default="hardened")
    p.add_argument("--target-placement", choices=("shelf", "free", "auto"), default="auto")
    p.add_argument("--placement-point", choices=("wrist", "fingertips"), default="fingertips")
    p.add_argument("--shelf-inset", type=float, default=DEFAULT_SHELF_DEPTH_INSET)
    p.add_argument("--max-target-rejections", type=int, default=MAX_CONSECUTIVE_REJECTIONS)
    return p.parse_args()


def _soromox_version():
    import soromox
    return getattr(soromox, "__version__", "?")


def apply_overrides(options, overrides):
    names = {f.name for f in fields(ProgramOptions)}
    parsed = {}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--set expects NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        if name not in names:
            raise SystemExit(f"--set: no ProgramOptions field {name!r}")
        try:
            parsed[name] = literal_eval(value)
        except (ValueError, SyntaxError):
            parsed[name] = value
    return replace(options, **parsed), parsed


def numerical_arm_options(options, overrides):
    """Joint space weights the shared centring cost by 1, the record's convention, unless `--set` names a weight."""
    return replace(options, joint_centering_cost=float(overrides.get("joint_centering_cost", 1.0)))


def main():
    args = parse_args()
    spec = GetSpec(args.rung)
    marker = args.fk == "marker"
    if marker != (args.bundle is not None):
        raise SystemExit("--fk marker and --bundle go together")
    if marker and args.scene != "hardened":
        raise SystemExit("--fk marker: the bundle's scenes are hardened; so is the grid's")
    if args.checkpoint is None and not (marker and "learned" not in args.arms.split(",")):
        raise SystemExit(
            f"--checkpoint is required for {args.rung}: no chart ships with this robot. "
            f"Train one with cluster/submit_train.sh and point at the exported .pkl.")

    shard = bm.parse_shard(args.shard) if args.shard else None
    if shard is not None and args.cells:
        raise SystemExit("--shard and --cells are mutually exclusive")

    ckpt_tok = ([] if args.checkpoint is None
                else [os.path.basename(args.checkpoint).replace(".pkl", "")])
    ## The scene's fingerprint goes in the tag AND the metadata: `grid_hash` hashes only
    ## q's, so a run on a defective gripper SDF and one on the fixed SDF share a grid hash
    ## and would otherwise pair. The grasp task's in-memory mug is folded in.
    yaml_file = SceneFile(args.rung, args.task, args.scene)
    scene_fp = bm.scene_fingerprint(
        yaml_file, extra_models=([os.path.join(RepoDir(), bm.MUG_MODEL_FILE)]
                                 if args.task == "mug" else ()))
    ## Under `--fk marker` the grid's scene stays `yaml_file`; the solves' is the bundle's.
    solve_yaml, bundle, bundle_tok = yaml_file, None, []
    if marker:
        bundle = Bundle(args.bundle)
        if args.scene_margins not in bundle.info["scenes"]:
            raise SystemExit(f"--scene-margins {args.scene_margins!r}: the bundle has "
                             f"{', '.join(sorted(bundle.info['scenes']))}")
        bundle_scene = bundle.info["scenes"][args.scene_margins]
        solve_yaml = os.path.join(bundle.directory, bundle_scene["scene"])
        exact_scene_fp, scene_fp = scene_fp, bm.scene_fingerprint(
            solve_yaml, extra_models=([os.path.join(RepoDir(), bm.MUG_MODEL_FILE)]
                                      if args.task == "mug" else ()))
        bundle_tok = [f"{bundle.name}-{bundle.sha[:8]}", args.scene_margins]
    tag = args.tag or "_".join(
        [args.rung, args.task, args.config, args.solver, args.start]
        + ([] if args.fk == "analytic" else [f"fk{args.fk}"]) + bundle_tok + ckpt_tok
        + [f"{k}{v}" for k, v in (i.split("=", 1) for i in args.overrides)]
        + (["compiled"] if args.compile else []) + [scene_fp[:8]])
    if shard is not None:
        tag = f"{tag}_shard{shard[0]}of{shard[1]}"
    log_dir = os.path.join(RepoDir(), f"results/{args.rung}/benchmark", tag)
    out_path = os.path.join(log_dir, "summary.json")

    base_options = ProgramOptions(
        visualize=False, joint_centering_cost=1e-4, max_wall_time=args.wall_time,
        which_solver=args.solver, acceptable_tol=1e-3,
        acceptable_constr_viol_tol=1e-4, ik_constraint_tol=(1e-4, 0.01),
        mug_height=0.04)
    base_options = replace(base_options, **Configs(spec)[args.config],
                           compile_flow_jacobian=args.compile)
    base_options, overrides = apply_overrides(base_options, args.overrides)
    ## `arm_options` is what the arms solve with; `base_options` also draws the grid.
    arm_options = base_options
    if marker:
        if "collision_bound" in overrides:
            raise SystemExit("--fk marker takes collision_bound from the bundle's scene")
        arm_options = replace(base_options, collision_bound=bundle_scene["collision_bound"])
    _, ori_tol = base_options.ik_constraint_tol
    slack = base_options.acceptable_constr_viol_tol

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    meshcat = Meshcat() if base_options.visualize else None

    scene_spec = SCENES[(args.rung, args.task)]
    with HiddenPrints():
        diagram = BuildEnv(meshcat=meshcat, directives_file=yaml_file)
        sampler_cls = GvsArmMugProgram if args.task == "mug" else GvsArmIKProgram
        if marker:
            ## The exact arm only draws and places targets: its FK for the frame check, no flow to compile.
            sampler = sampler_cls(diagram, options=replace(base_options, flow_logdet_weight=0.0,
                                                           compile_flow_jacobian=False, flow_cuda_graph=False),
                                  rung=args.rung, model=NoChart(get_robot(args.rung)))
        else:
            sampler = sampler_cls(diagram, options=base_options, rung=args.rung,
                                  checkpoint=args.checkpoint, fk=args.fk)
        sampler.create_prog()
    ## `solving` is a program of the kind the arms solve: it owns the chart and the warm-ups.
    if marker:
        learned = "learned" in args.arms.split(",")
        probe_cls = {("mug", True): MarkerFkMugProgram, ("pose", True): MarkerFkIKProgram,
                     ("mug", False): MarkerFkMugProgramNumerical,
                     ("pose", False): MarkerFkIKProgramNumerical}[(args.task, learned)]
        with HiddenPrints():
            solve_diagram = BuildEnv(meshcat=meshcat, directives_file=solve_yaml)
            solving = probe_cls(solve_diagram, arm_options, bundle,
                                checkpoint=args.checkpoint if learned else None)
            solving.create_prog()
    else:
        solving, solve_diagram = sampler, diagram
    ik_solver = solving.ik_solver

    ## THE SAMPLER, in configuration space. `draw` returns a CONFIGURATION; everything that
    ## wants a plant vector maps it. On the rigid arms these two are the same object and
    ## the wrapping is invisible; here it is the difference between a draw and `nan`.
    def to_plant(cfg):
        ## EXACT, always. The grid is a property of the robot, not of whichever forward
        ## model the program carries -- drawing targets through a surrogate would make the
        ## analytic and learned columns un-pairable, which is the one thing this axis needs.
        return sampler.ExactConfigToPlantQ(cfg)

    def sample_collision_free():
        while True:
            cfg = sampler.SampleConfiguration(rng)
            q = to_plant(cfg)
            sampler.plant.SetPositions(sampler.plant_context, q)
            if sampler.collision_free_constraint_eval.Eval(q) < 1:
                return cfg

    placement = args.target_placement
    if placement == "auto":
        placement = "shelf"
    regions = (ShelfCompartmentRegions(args.shelf_inset) if placement == "shelf" else None)
    pose_of_plant_q, placement_point = ContainmentPose(
        sampler.plant, sampler.plant_context, scene_spec, args.placement_point)
    mug_screen = None
    if regions is not None and args.task == "mug":
        with HiddenPrints():
            mug_screen = FloatingMugScreen(yaml_file, scene_spec.robot_instances)

    target_cfgs, target_stats = SampleShelfTargets(
        args.targets,
        draw=lambda: sampler.SampleConfiguration(rng),
        collision_free=lambda cfg: sampler.collision_free_constraint_eval.Eval(
            to_plant(cfg)) < 1,
        target_pose=lambda cfg: pose_of_plant_q(to_plant(cfg)),
        regions=regions,
        screen=(lambda X: mug_screen.Penetrates([X])) if mug_screen else None,
        max_consecutive_rejections=args.max_target_rejections,
        label=f"{args.rung}/{args.task}/{placement}/{args.placement_point}",
        progress=tqdm(total=args.targets, desc="targets"))
    print(FormatTargetStats(f"{args.rung}/{args.task}", target_stats))

    guesses = [[sample_collision_free() for _ in range(args.guesses)]
               for _ in range(args.targets)]
    ## The task is a SUFFIX, following the iiwa: the two tasks draw from the same seed over
    ## the same box and would otherwise hash identically, so `collate.py --pair` would
    ## happily compare a grasp run against a pose one.
    grid_hash = hashlib.sha1(np.asarray(
        target_cfgs + [g for row in guesses for g in row]).tobytes()).hexdigest()[:12]
    grid_hash = f"{grid_hash}-{args.task}"

    if shard is not None:
        cells = bm.shard_cells(*shard, args.targets, args.guesses)
    elif args.cells:
        cells = [tuple(map(int, c.split(":"))) for c in args.cells.split(",")]
    else:
        cells = None

    compile_seconds = None
    if args.compile and not isinstance(ik_solver, NoChart):
        compile_seconds = solving.WarmUpJacobian()
        print(f"compiled the flow Jacobian in {compile_seconds:.1f} s")
    if base_options.which_solver == "svgd":
        ## The svgd solver's compile cost, paid here for the reason the Jacobian's is: so
        ## the first timed cell does not carry it. Folded into compile_seconds.
        svgd_seconds = solving.WarmUpSvgdStep()
        compile_seconds = (compile_seconds or 0.0) + svgd_seconds
        print(f"warmed up the svgd step in {svgd_seconds:.1f} s")
    ## The equilibrium map's jits compile on first use, and drawing the grid exercises only
    ## the forward solve -- so the implicit Jacobian used to compile INSIDE the first timed
    ## solve of every process, ~7 s on whichever arm ran first. Measured on stage GVSJS
    ## (2026-10-02): cell (t, 0) of each shard's first target took 7.5-9.7 s against 1.1 s
    ## for the same solve, same iterations, in a process that had already compiled. That
    ## lands on one joint-space solve in 8 of every 60 targets, which tilts the time-matched
    ## column toward the learned arm. Paid here instead, for every arm alike, as the flow's
    ## torch.compile is above.
    start = time.time()
    if marker:
        zero = np.zeros(spec.ninputs)
        solving.ConfigToPlantQ(zero)
        solving.config_jacobian(torch.tensor(zero, dtype=torch.float64, device="cpu"))
    else:
        sampler.model.WarmUp()
    map_warmup_seconds = time.time() - start
    print(f"compiled the {'forward network' if marker else 'equilibrium map'} "
          f"in {map_warmup_seconds:.1f} s")

    if args.task == "mug":
        mug_meshcat = Meshcat() if base_options.visualize else None
        wanted = {ti for ti, _ in cells} if cells is not None else set(range(args.targets))
        targets = [None] * len(target_cfgs)
        for ti, cfg in enumerate(tqdm(target_cfgs, desc="mugs")):
            if ti not in wanted:
                continue
            with HiddenPrints():
                if marker:
                    ## The exact arm's mug pose, in the bundle's scene.
                    X_mug = MugTargetPose(to_plant(cfg), sampler)
                    targets[ti] = (BuildTargetDiagram(solve_yaml, mug_pose=X_mug,
                                                      meshcat=mug_meshcat), Mug(X_mug))
                else:
                    targets[ti] = GenerateDiagramWithMug(to_plant(cfg), sampler, yaml_file,
                                                         mug_meshcat)

        def task_gate(program, q):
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
        targets = []
        for cfg in target_cfgs:
            sampler.plant.SetPositions(sampler.plant_context, to_plant(cfg))
            pose = sampler.frame.CalcPoseInWorld(sampler.plant_context)
            targets.append(np.array([*pose.translation(),
                                     *pose.rotation().ToQuaternion().wxyz()]))

        def task_gate(program, q):
            translation, wxyz = program.fk(q)
            target = program.target_pose
            axis_max = float(np.max(np.abs(np.asarray(translation) - target[:3])))
            target_rpy = RollPitchYaw(RotationMatrix(Quaternion(target[3:]))).vector()
            rpy_max = float(np.max(np.abs(
                np.asarray(orientation_error_rpy(wxyz, target_rpy), dtype=float))))
            ok = axis_max <= args.task_tol and rpy_max <= ori_tol
            return ok, dict(pos_error=axis_max, rpy_error=rpy_max)

    numerical_options = numerical_arm_options(arm_options, overrides)
    mug = args.task == "mug"

    def make(cls, scene_diagram, options):
        if marker:
            return cls(scene_diagram, options, bundle, model=ik_solver)
        return cls(scene_diagram, options=options, rung=args.rung, model=ik_solver, fk=args.fk,
                   surrogate=sampler.fk_surrogate)

    def build(cls, options, target, q_init, cell):
        if mug:
            diagram_with_mug, target_mug = target
            with HiddenPrints():
                program = make(cls, diagram_with_mug, options)
                program.create_prog(target_mug=target_mug)
        else:
            with HiddenPrints():
                program = make(cls, solve_diagram, options)
                program.create_prog(target)
        with HiddenPrints():
            if args.start == "paired":
                program.clip_distance = program.SetStartFromQ(q_init)
            else:
                program.clip_distance = program.SetNativeStart(
                    q_init, np.random.default_rng([args.seed, *cell]))
        return program

    learned_cls = GvsArmMugProgram if mug else GvsArmIKProgram
    numerical_cls = GvsArmMugProgramNumerical if mug else GvsArmIKProgramNumerical
    if marker:
        learned_cls = MarkerFkMugProgram if mug else MarkerFkIKProgram
        numerical_cls = MarkerFkMugProgramNumerical if mug else MarkerFkIKProgramNumerical
    all_arms = {
        "learned": bm.Arm("learned",
                          lambda t, g, c: build(learned_cls, arm_options, t, g, c),
                          arm_options.joint_centering_cost),
        "numerical": bm.Arm("numerical",
                            lambda t, g, c: build(numerical_cls, numerical_options, t, g, c),
                            numerical_options.joint_centering_cost),
    }
    arms = [all_arms[name] for name in args.arms.split(",")]

    n_cells = len(cells) if cells is not None else args.targets * args.guesses
    bar = tqdm(total=len(arms) * n_cells, desc=tag)
    marker_metadata = {}
    if marker:
        marker_metadata = dict(
            bundle=bundle.name, bundle_sha=bundle.sha, bundle_scene=args.scene_margins,
            bundle_dir=os.path.relpath(bundle.directory, RepoDir()),
            collision_bound=arm_options.collision_bound,
            bundle_errors=bundle.info.get("errors"), bundle_margins=bundle.info.get("margins"),
            bundle_scene_margins={k: bundle_scene.get(k) for k in ("tip_margin", "body_margins", "asked", "cut")},
            target_configs=[[float(v) for v in cfg] for cfg in target_cfgs],
            exact_scene=os.path.relpath(yaml_file, RepoDir()),
            exact_scene_fingerprint=exact_scene_fp)
    records = bm.run_grid(
        arms, targets, guesses, task_gate, log_dir, out_path, tol=slack,
        relaxed_tol=args.task_tol,
        cell_timeout=args.cell_timeout or (5 * args.wall_time + 300),
        cells=cells,
        unrepresentable_tol=(1e-3 if args.start == "paired" else None),
        progress=lambda *a: bar.update(1),
        metadata=dict(robot=args.rung, rung=args.rung, ndof=spec.ninputs,
                      backbone_order=spec.basis_order, backbone_dof=spec.backbone_dof,
                      num_gauss_points=spec.num_gauss_points,
                      soromox_version=_soromox_version(), task=args.task,
                      fk=args.fk,
                      fk_surrogate_metrics=getattr(sampler, "fk_surrogate_metrics", None),
                      flow_frame_spread=getattr(solving, "flow_frame_spread", None),
                      flow_frame_tol=getattr(solving, "flow_frame_tol", 1e-6),
                      solver=args.solver, config=args.config,
                      wall_time=args.wall_time, seed=args.seed,
                      grid_hash=grid_hash, compiled=args.compile,
                      scene=os.path.basename(solve_yaml), scene_mode=args.scene,
                      scene_fingerprint=scene_fp,
                      latent_trust_region_effective=sampler.LatentTrustRadius(),
                      target_placement=placement,
                      shelf_inset=(args.shelf_inset if placement == "shelf" else None),
                      target_screen=(mug_screen is not None),
                      placement_point=placement_point,
                      placement_point_mode=args.placement_point,
                      target_candidates_drawn=target_stats["drawn"],
                      target_accept_rate=target_stats["accept_rate"],
                      compile_seconds=compile_seconds,
                      map_warmup_seconds=map_warmup_seconds,
                      overrides=overrides, start=args.start,
                      n_targets=args.targets, n_guesses=args.guesses,
                      shard=args.shard, checkpoint=args.checkpoint,
                      # The chart actually loaded (its resolved sidecar, with `family`), so a
                      # run records which network it solved through, not only a path.
                      chart_arch=ik_solver.arch,
                      **marker_metadata,
                      **bm.provenance()))
    bar.close()
    print()
    bm.print_table(bm.summarise(records, arms, args.targets, args.guesses),
                   [a.name for a in arms])
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
