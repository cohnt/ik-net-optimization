"""Pole-fraction diagnostic for IKFlow checkpoints.

The acceptance metric for the iiwa14 retraining campaign: the fraction of the
conditioning domain the flow maps to runaway configurations (|q|_inf > 1000 rad).
Recorded baselines (N=20000, seed 0, float64, canonical quaternions):

    iiwa14  lemon-haze-7          frac_gt_1000 = 0.0334
    panda   lp191_5.25m           frac_gt_1000 = 0.00065

The sampler lives in the vendored fork (ikflow.training.pole_callback) so the
training-time callback and this script share one source of truth. The default
evaluation is batched; --crosscheck verifies the batched path against the batch-1
MakeFlowInference reference (the code path the optimization programs use).

Usage:
    python scripts/training/pole_metric.py --robot iiwa14 --n 20000
    python scripts/training/pole_metric.py --robot panda --n 20000
    python scripts/training/pole_metric.py --robot iiwa14 --checkpoint path/to.pkl --nb_nodes 6
    python scripts/training/pole_metric.py --robot iiwa14 --crosscheck
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(REPO_ROOT)

from ikflow.training.pole_callback import pole_metrics, sample_conditioning_and_latents  # noqa: E402

from src.register_robots import ProjectRobotNames  # noqa: E402


# The adopted chart, matching the defaults in chart_accuracy.py and pole_at_task_poses.py.
# (This used to point at lemon-haze-7 while its two siblings pointed here, so the three
# scripts silently measured different networks when run without --checkpoint.)
DEFAULT_IIWA_CKPT = os.path.join(REPO_ROOT, "models/iiwa14/iiwa14__ddp-r1__step620000.pkl")


## THE SCREENS' DOMAIN AND THRESHOLD ARE ROBOT-SHAPED, and were iiwa-shaped for their whole
## life: a conditioning box around [0.4, 0, 0.5], a radius-4.3 latent ball, and "runaway"
## defined as |q|_inf > 1000 RADIANS.  None of those three transfers to a robot whose
## coordinates are normalized strain in [-1, 1] and whose latent is 12 wide, so they are
## resolved per robot here.  The rigid arms keep their exact previous values, so archived
## screens stay comparable; the soft rungs get the same quantities in their own units --
## the threshold as the same MULTIPLE of the coordinate limit (1000 rad against an iiwa
## limit of ~2.9 rad is ~345x, so 345 against a normalized limit of 1), and the latent ball
## as sqrt(width) + 1.5, the convention the trust region already uses.
##
## CLAUDE.md is explicit that these screens are a SMOKE TEST and not a selection criterion.
## That is the reason to put them in the right units rather than to make them decisive: a
## screen reported in the wrong units is not a weak signal, it is a number that reads 0.000
## forever.
def ScreenDomain(robot):
    """`(position_base, position_slack, latent_radius, runaway_threshold)` for a robot.

    Three cases. The soft PCS arm's rungs get the quantities in their own units, above. The
    screw-joint arm's rungs deliberately get the rigid tuple UNCHANGED except for the latent
    radius, which is the point worth recording: its coordinates are radians, its limits are
    the rigid arms' band, the [0.4, 0, 0.5] +- 0.25 conditioning box is inside its
    workspace, and 1000 rad is the same threshold it has always been -- so its screens are
    directly quotable beside the record's, with none of the labelling hazard a robot in other
    units carries. Its latent radius is `sqrt(width) + 1.5`, 4.15 at seven coordinates
    against the iiwa's 4.3 at eight. Everything else is a rigid arm, at its previous values.

    Each branch keys on ITS OWN robot's spec table, never on `ProjectRobotNames()`, which
    covers every robot this project defines and would route one robot into another's spec.
    """
    import math

    from src.gvs_arm.params import RUNGS as GVS_RUNGS
    from src.marker_fk.register import BundleRobots
    from src.marker_fk.robot import LatentRadius
    from src.cusp_arm.params import SPECS as CUSP_SPECS
    from src.screw_arm.params import SPECS as SCREW_SPECS
    from src.soft_arm.params import RUNGS

    if robot in RUNGS:
        spec = RUNGS[robot]
        return ((0.0, 0.0, 0.45), 0.25, round(math.sqrt(spec.ndof) + 1.5, 2), 345.0)
    if robot in GVS_RUNGS:
        ## Same units and the same conventions: normalized rod forces in [-1, 1], a
        ## 9-wide latent, and the arm mounted at the origin along +z.
        return ((0.0, 0.0, 0.45), 0.25, GVS_RUNGS[robot].latent_radius, 345.0)
    if robot in BundleRobots():
        return ((0.0, 0.0, 0.45), 0.25, LatentRadius(BundleRobots()[robot].num_inputs), 345.0)
    if robot in SCREW_SPECS:
        return ((0.4, 0.0, 0.5), 0.25, SCREW_SPECS[robot].latent_trust_region, 1000.0)
    if robot in CUSP_SPECS:
        ## The cuspidal arm: radians, the rigid band, the same reach -- the screw arm's case.
        return ((0.4, 0.0, 0.5), 0.25, CUSP_SPECS[robot].latent_trust_region, 1000.0)
    return ((0.4, 0.0, 0.5), 0.25, 4.3, 1000.0)


def NormalizedRobotNames():
    """Every project robot whose coordinates are normalized to [-1, 1]: the soft PCS arm's
    rungs, the GVS push-rod arm's and the forward-model bundles'. Imported lazily so this module stays
    cheap to import."""
    from src.gvs_arm.params import RUNGS as GVS_RUNGS
    from src.marker_fk.register import BundleRobots
    from src.soft_arm.params import RUNGS

    return sorted(RUNGS) + sorted(GVS_RUNGS) + sorted(BundleRobots())


#: The historical name; every caller meant "the robots this screen must retarget for".
SoftRungNames = NormalizedRobotNames


def load_solver(robot: str, checkpoint: str, nb_nodes: int = None, dim_latent_space: int = None):
    """Build the chart (`src/charts`) for `checkpoint`, taking its architecture from the
    `.arch.json` sidecar and cross-checking it against the weights (src/flow_loading.py,
    or the family's own loader). Returns `(chart, width, ndof)`; evaluate it through
    `chart.decode`, which is what the programs do.

    `nb_nodes` / `dim_latent_space` remain only as the fallback for a checkpoint with no
    sidecar; where a sidecar exists it wins. Passing `checkpoint=None` for the Panda uses
    ikflow's downloaded pretrained chart, whose architecture comes from
    model_descriptions.yaml.
    """
    from src.charts.loading import LoadChart, WrapChart
    from src.flow_loading import LEGACY_ARCH_BY_ROBOT, LEGACY_IIWA_ARCH

    if robot == "panda" and checkpoint is None:
        from ikflow.model_loading import get_ik_solver

        solver, _ = get_ik_solver("panda__full__lp191_5.25m")
        solver.arch = dict(LEGACY_ARCH_BY_ROBOT["panda"], robot_name="panda")
        solver.arch_source = "ikflow model_descriptions.yaml"
        chart = WrapChart(solver)
        return chart, chart.network_width, chart.robot.ndof

    fallback = dict(LEGACY_ARCH_BY_ROBOT.get(robot, LEGACY_IIWA_ARCH))
    if nb_nodes is not None:
        fallback["nb_nodes"] = nb_nodes
    if dim_latent_space is not None:
        fallback["dim_latent_space"] = dim_latent_space

    chart = LoadChart(robot, checkpoint, fallback_arch=fallback)
    return chart, chart.network_width, chart.robot.ndof


def crosscheck(nn_model, width: int, ndof: int, n: int = 100, seed: int = 0,
               decode=None) -> float:
    """Max |rel diff| between the batched evaluation and the batch-1 MakeFlowInference
    reference (src/generic_program.py), on identical samples, both through the chart's
    `decode` (the flow's by default)."""
    from src.charts.flow import FlowDecode
    from src.generic_program import MakeFlowInference

    if decode is None:
        decode = __import__("functools").partial(FlowDecode, num_dof=ndof)
    model = __import__("copy").deepcopy(nn_model).double().eval()
    dev = next(model.parameters()).device
    c_np, z_np = sample_conditioning_and_latents(n, width, seed=seed)

    with torch.no_grad():
        out_batched, _ = decode(
            model,
            torch.tensor(z_np, dtype=torch.float64, device=dev),
            torch.tensor(c_np[:, :7], dtype=torch.float64, device=dev),
        )
    q_batched = out_batched[:, :ndof].cpu().numpy()

    flow = MakeFlowInference(model, width, ndof, dev, decode=decode)
    worst = 0.0
    for i in range(n):
        v = torch.tensor(
            np.concatenate([c_np[i, :7], z_np[i], np.zeros(ndof)]), dtype=torch.float64, device=dev
        )
        with torch.no_grad():
            q1, _ = flow(v)
        q1 = q1.cpu().numpy()
        rel = np.abs(q_batched[i] - q1) / np.maximum(np.abs(q1), 1e-12)
        worst = max(worst, float(rel.max()))
    return worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=str, default="iiwa14",
                        choices=["iiwa14", "panda", "iiwa7"] + ProjectRobotNames())
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a .pkl state dict (iiwa default: the shipped lemon-haze-7)")
    parser.add_argument("--nb_nodes", type=int, default=12)
    parser.add_argument("--dim_latent_space", type=int, default=8)
    parser.add_argument("--n", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crosscheck", action="store_true", help="Verify batched vs batch-1 MakeFlowInference agreement")
    parser.add_argument("--json_out", type=str, default=None)
    args = parser.parse_args()

    checkpoint = args.checkpoint
    if checkpoint is None and args.robot == "iiwa14":
        checkpoint = DEFAULT_IIWA_CKPT

    ## THIS SCREEN'S DOMAIN LIVES IN THE VENDORED FORK and is deliberately frozen by
    ## tests/test_pole_metric_and_export.py::test_sampler_stream_frozen: a conditioning box
    ## around [0.4, 0, 0.5] and a radius-4.3 latent ball, both iiwa-shaped. Run against a
    ## robot whose coordinates are normalized strain, it would report a runaway fraction of
    ## 0.000 forever -- not a weak signal but a meaningless one, and the project has paid
    ## for a screen that could not distinguish "nothing wrong" from "measuring nothing".
    ##
    ## So it declines, rather than editing the fork to take a domain it has never needed.
    ## The other two screens sample over the ROBOT'S OWN task poses and its own FK, so they
    ## are robot-agnostic and do run: pole_at_task_poses.py is the pole screen for this
    ## robot, and chart_accuracy.py the accuracy one. Exits 0 and writes the reason, so an
    ## export job that screens every robot does not fail on this one.
    if args.robot in SoftRungNames():
        payload = {"robot": args.robot, "skipped": True,
                   "reason": ("box-domain screen is iiwa-shaped (frozen sampler in the "
                              "vendored ikflow fork); use pole_at_task_poses.py, whose "
                              "domain is this robot's own task poses")}
        print(json.dumps(payload, indent=2))
        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w") as handle:
                json.dump(payload, handle, indent=2)
        ## The script body runs directly under `__main__`, so this is an exit, not a
        ## return. Exit 0: an export job screens every robot and must not fail on the one
        ## whose domain this screen cannot express.
        raise SystemExit(0)

    solver, width, ndof = load_solver(args.robot, checkpoint, args.nb_nodes, args.dim_latent_space)

    ## The box-domain metric is the vendored fork's `pole_metrics`, which calls a FrEIA flow
    ## (`model(z, c=..., rev=True)`) directly. Another chart family has no such call, so the
    ## screen declines the way it does for the normalized robots above: exit 0 with the
    ## reason. pole_at_task_poses.py evaluates through `chart.decode` and does run.
    if solver.family != "ikflow":
        payload = {"robot": args.robot, "skipped": True, "family": solver.family,
                   "reason": (f"box-domain pole screen is not available for chart family "
                              f"{solver.family!r} (the fork's pole_metrics calls a flow); "
                              "use pole_at_task_poses.py")}
        print(json.dumps(payload, indent=2))
        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w") as handle:
                json.dump(payload, handle, indent=2)
        raise SystemExit(0)

    if args.crosscheck:
        worst = crosscheck(solver.nn_model, width, ndof, n=100, seed=args.seed,
                           decode=solver.decode)
        print(f"crosscheck: max rel diff batched vs batch-1 reference = {worst:.3e}")
        assert worst < 1e-9, "batched path disagrees with the batch-1 reference"
        print("PASS")

    metrics = pole_metrics(solver.nn_model, width=width, ndof=ndof, n=args.n, seed=args.seed)
    metrics["robot"] = args.robot
    metrics["checkpoint"] = checkpoint or "downloaded"
    for k, v in metrics.items():
        print(f"{k}: {v}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(metrics, f, indent=1)
