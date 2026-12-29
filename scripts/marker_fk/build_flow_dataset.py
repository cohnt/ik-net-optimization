"""Write ikflow's dataset files for a forward-model bundle's robot (`src/marker_fk/robot.py`).

`--source network` draws from the bundle's network, for the robot `<name>`. `--source recording` writes
the recorded pairs the network itself was fitted to, for `<name>_rec`: actuation and end-effector pose
from `fit.py`'s own loader and arguments, its training rows the training set, its held-out rows the test
set. The files are those `scripts/gvs_arm/build_dataset_parallel.py` writes.

    python scripts/marker_fk/build_flow_dataset.py --bundle models/marker_fk/n10000 --source network
    python scripts/marker_fk/build_flow_dataset.py --bundle models/marker_fk/n10000 --source recording \
        --data results/marker_fk/data
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(REPO)

from ikflow.config import DATASET_TAG_NON_SELF_COLLIDING as TAG  # noqa: E402
from ikflow.utils import (assert_joint_angle_tensor_in_joint_limits, get_dataset_directory,  # noqa: E402
                          get_dataset_filepaths, print_tensor_stats, safe_mkdir)
from jrl.robots import get_robot  # noqa: E402

from scripts.marker_fk.fit import RECORDED, load_recording, split_rows  # noqa: E402
from src.marker_fk.gvs_standin import Describe  # noqa: E402
from src.marker_fk.network import Bundle  # noqa: E402
from src.marker_fk.register import RegisterBundle  # noqa: E402
from src.marker_fk.shape import quaternion_from_rotation  # noqa: E402

TRAINING_SET_SIZE, TEST_SET_SIZE = 25_000_000, 15_000


def network_rows(robot_name, training, test, seed):
    """`((samples, poses), (samples, poses))`, training and test, drawn from the bundle's network."""
    robot = get_robot(robot_name)
    sets = []
    for split, count in enumerate((training, test)):
        np.random.seed(int(np.random.SeedSequence([seed, split]).generate_state(1)[0]))
        sets.append(robot.sample_joint_angles_and_poses(count, only_non_self_colliding=True))
    return tuple(sets)


def recording_rows(bundle, data):
    """The same two sets from the recording the bundle's network was fitted to."""
    fit = bundle.info.get("fit")
    if not fit:
        raise SystemExit(f"{bundle.directory}: bundle.json does not say how it was fitted")
    ## `data` may also hold several recordings, each under the name it had when the network was fitted (the walks, one kind each).
    inside = os.path.join(data, os.path.basename(fit["args"]["data"].rstrip("/")))
    if not os.path.exists(os.path.join(data, "meta.json")) and os.path.exists(os.path.join(inside, "meta.json")):
        data = inside
    with open(os.path.join(data, "meta.json"), "rb") as f:
        meta_sha = hashlib.sha256(f.read()).hexdigest()
    if meta_sha != fit["meta_sha256"]:
        raise SystemExit(f"{data} is not the recording this bundle was fitted to (meta.json "
                         f"{meta_sha[:8]}, the fit's {fit['meta_sha256'][:8]})")
    args = argparse.Namespace(**dict(fit["args"], data=data))
    actuation, position, rotation, _ = load_recording(args, bundle.arm, Describe(RECORDED))
    with torch.no_grad():
        wxyz = quaternion_from_rotation(torch.tensor(rotation, dtype=torch.float64, device="cpu")).numpy()
    pose = np.concatenate([position, wxyz], axis=1)
    held, kept = split_rows(args)
    return (actuation[kept], pose[kept]), (actuation[held], pose[held])


def write_dataset(robot_name, training, test, notes):
    directory = get_dataset_directory(robot_name)
    safe_mkdir(directory)
    tr_path, poses_tr_path, te_path, poses_te_path, info_path = get_dataset_filepaths(directory, [TAG])
    samples_tr, poses_tr, samples_te, poses_te = (
        torch.tensor(a, dtype=torch.float32, device="cpu") for a in (*training, *test))
    for arr in (samples_tr, samples_te, poses_tr, poses_te):
        for i in range(arr.shape[1]):
            assert torch.std(arr[:, i]) > 0.001, f"column {i} has zero stdev"
    limits = [(-1.0, 1.0)] * samples_tr.shape[1]
    assert_joint_angle_tensor_in_joint_limits(limits, samples_tr, "samples_tr", 0.0)
    assert_joint_angle_tensor_in_joint_limits(limits, samples_te, "samples_te", 0.0)

    with open(info_path, "w") as f:
        f.write("Dataset info (scripts/marker_fk/build_flow_dataset.py)\n")
        f.write(f"  robot:             {robot_name}\n")
        f.write(f"  dataset_directory: {directory}\n")
        f.write(f"  training_set_size: {len(samples_tr)}\n")
        f.write(f"  test_set_size:     {len(samples_te)}\n")
        for key, value in notes.items():
            f.write(f"  {key + ':':18s} {value}\n")
        print_tensor_stats(samples_tr, writable=f, name="samples_tr")
        print_tensor_stats(poses_tr, writable=f, name="poses_tr")
        print_tensor_stats(samples_te, writable=f, name="samples_te")
        print_tensor_stats(poses_te, writable=f, name="poses_te")

    torch.save(samples_tr, tr_path)
    torch.save(poses_tr, poses_tr_path)
    torch.save(samples_te, te_path)
    torch.save(poses_te, poses_te_path)
    print(f"wrote {directory}: {len(samples_tr):,} training rows, {len(samples_te):,} test rows")
    return directory


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--source", choices=("network", "recording"), required=True)
    ap.add_argument("--data", help="with --source recording: where the fit's recording is now, or the directory of several")
    ap.add_argument("--training-set-size", type=int, help=f"network only; default {TRAINING_SET_SIZE:,}")
    ap.add_argument("--test-set-size", type=int, help=f"network only; default {TEST_SET_SIZE:,}")
    ap.add_argument("--seed", type=int, default=0, help="network only")
    args = ap.parse_args(argv)
    recording = args.source == "recording"
    if recording != (args.data is not None):
        raise SystemExit("--source recording and --data go together")
    if recording and (args.training_set_size, args.test_set_size) != (None, None):
        raise SystemExit("--source recording: the sizes are the fit's")

    bundle = Bundle(args.bundle)
    robot_name = RegisterBundle(bundle.directory)[recording]
    notes = dict(source=args.source, bundle=bundle.directory, bundle_sha=bundle.sha)
    if recording:
        training, test = recording_rows(bundle, os.path.abspath(args.data))
        notes.update(recording=os.path.abspath(args.data))
    else:
        training, test = network_rows(robot_name, args.training_set_size or TRAINING_SET_SIZE,
                                      args.test_set_size or TEST_SET_SIZE, args.seed)
        notes.update(seed=args.seed)
    return write_dataset(robot_name, training, test, notes)


if __name__ == "__main__":
    main()
