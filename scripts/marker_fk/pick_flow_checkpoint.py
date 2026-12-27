"""Pick the checkpoint of a flow trained on the recorded pairs, which overfits: the held-out negative
log likelihood of every saved checkpoint of a run, on the dataset's test set.

The loss is ikflow's `IkfLitModel.ml_loss_fn` without its SoftFlow input noise (the noise and its
conditioning column are zero). Exports nothing; it prints the command that does.

    python scripts/marker_fk/pick_flow_checkpoint.py RUN_DIR --bundle models/marker_fk/n10000
"""

import argparse
import glob
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(REPO)

from ikflow.config import DATASET_TAG_NON_SELF_COLLIDING as TAG, DEVICE  # noqa: E402
from ikflow.ikflow_solver import IKFlowSolver  # noqa: E402
from ikflow.utils import get_dataset_directory, get_dataset_filepaths  # noqa: E402
from jrl.robots import get_robot  # noqa: E402

from src.marker_fk.register import RegisterBundle  # noqa: E402

CHUNK = 2000


@torch.no_grad()
def held_out_nll(solver, hparams, samples, poses):
    model = solver.nn_model.eval()
    device = next(model.parameters()).device
    width, ndof = hparams.dim_latent_space, solver.robot.ndof
    ## The library's padding of a latent wider than the robot, drawn alike for every checkpoint.
    pad = 0.001 * torch.randn((len(samples), width - ndof), generator=torch.Generator("cpu").manual_seed(0),
                              device="cpu")
    x = torch.cat([samples, pad], dim=1)
    y = poses
    if hparams.softflow_enabled:
        y = torch.cat([y, torch.zeros((len(y), 1), device="cpu")], dim=1)
    total = 0.0
    for i in range(0, len(x), CHUNK):
        output, jac = model.forward(x[i:i + CHUNK].to(device), c=y[i:i + CHUNK].to(device), jac=True)
        total += float((0.5 * torch.sum(output ** 2, dim=1) - jac).sum())
    return total / len(x)


def pick(run_dir, robot_name):
    """`[(step, nll, checkpoint path)]` by step, one per distinct step."""
    _, _, samples_path, poses_path, _ = get_dataset_filepaths(get_dataset_directory(robot_name), [TAG])
    samples, poses = (torch.load(p, map_location="cpu") for p in (samples_path, poses_path))
    paths = sorted(glob.glob(os.path.join(glob.escape(run_dir), "checkpoints", "*.ckpt")),
                   key=lambda p: (os.path.basename(p).startswith("last"), p))
    if not paths:
        raise SystemExit(f"no checkpoints under {run_dir}/checkpoints")
    robot = get_robot(robot_name)
    rows = {}
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        step = int(ckpt["global_step"])
        if step in rows:                       # last.ckpt repeats a saved step
            continue
        hparams = ckpt["hyper_parameters"]["base_hparams"]
        solver = IKFlowSolver(hparams, robot)
        solver.nn_model.load_state_dict({k[len("nn_model."):]: v for k, v in ckpt["state_dict"].items()
                                         if k.startswith("nn_model.")})
        solver.nn_model.to(DEVICE)
        rows[step] = (step, held_out_nll(solver, hparams, samples, poses), path)
    return [rows[step] for step in sorted(rows)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", help="the training run's directory (holds checkpoints/)")
    ap.add_argument("--bundle", required=True)
    args = ap.parse_args(argv)
    run_dir = os.path.abspath(args.run_dir)
    robot_name = RegisterBundle(args.bundle)[1]
    rows = pick(run_dir, robot_name)
    print(f"{'step':>9}  {'held-out NLL':>14}")
    for step, nll, _ in rows:
        print(f"{step:9d}  {nll:14.4f}")
    finite = [r for r in rows if r[1] == r[1]]
    if not finite:
        raise SystemExit("every checkpoint's held-out NLL is nan")
    step, nll, path = min(finite, key=lambda r: r[1])
    print(f"best: step {step}, held-out NLL {nll:.4f}")
    out = os.path.join("models", robot_name, f"{robot_name}__{os.path.basename(run_dir)}__step{step}.pkl")
    print(f"export with:\n  python scripts/training/export_ckpt_to_pkl.py '{path}' {out} "
          f"--robot_name {robot_name}")
    return step


if __name__ == "__main__":
    main()
