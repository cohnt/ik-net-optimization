"""How far off forward networks are where good solutions lie: every network at one and the same set of actuations.

    python scripts/marker_fk/error_at_solutions.py --solutions 'results/_solver_logs/gvs_pushrod9_o1/sc_LFK[WX]10_*/on_arm.json' models/marker_fk/walk300 models/marker_fk/faces300

The set is every solution in those checks on the simulated arm (`check_on_arm.py`, which stores where the arm really put the gripper), so take runs whose own networks are accurate. An error over the
whole box of actuations weighs places no solution goes to; a network's error at its own run's solutions depends on where that run went. This does neither. Grouped by task: grasps, poses, and grasps that
know only the mug's position. Prints one line per network, typical / worst 1%, mm at the fingertip.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, REPO)
import torch  # noqa: E402

from src.marker_fk.gvs_standin import FINGERTIP  # noqa: E402
from src.marker_fk.network import Bundle  # noqa: E402

NEAR = 0.95                                                     # a rod within 5% of its limit


def approach_axis(wxyz):
    """The third column of the rotation matrices of the quaternions `wxyz [N, 4]`."""
    w, x, y, z = (np.asarray(wxyz, dtype=float) / np.linalg.norm(wxyz, axis=1, keepdims=True)).T
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)


def solutions(pattern):
    """`{task: (actuations [N, n], true fingertips [N, 3])}` of every solved cell of these checks, executed exactly."""
    found = {}
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            check = json.load(f)
        task = "poses" if check["task"] == "pose" else "grasps, mug's position only" if "mug_position" in os.path.basename(os.path.dirname(path)) else "grasps"
        for cell in check["cells"]:
            if cell.get("config") and cell["feasible"]:
                there = cell["levels"]["0"][0]
                found.setdefault(task, []).append((cell["config"], there["ee_position"], there["ee_wxyz"]))
    if not found:
        raise SystemExit(f"no solved cell in {pattern}")
    return {task: (np.array([c[0] for c in cells]), np.array([c[1] for c in cells]) + FINGERTIP * approach_axis(np.array([c[2] for c in cells]))) for task, cells in sorted(found.items())}


def errors_mm(bundle, actuations, fingertips):
    with torch.no_grad():
        position, rotation, _ = bundle.model(torch.float64, "cpu").network(torch.tensor(actuations))
    return 1e3 * np.linalg.norm(position.numpy() + FINGERTIP * rotation.numpy()[:, :, 2] - fingertips, axis=1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solutions", required=True, metavar="GLOB", help="on_arm.json files")
    p.add_argument("networks", nargs="+", help="directories with a fitted network (fk.npz, bundle.json)")
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    places = solutions(args.solutions)
    for task, (u, _) in places.items():
        print(f"{task}: {len(u):,} solutions, {100 * (np.abs(u).max(axis=1) > NEAR).mean():.0f}% with a rod within {100 * (1 - NEAR):.0f}% of a limit")
    print("\n| network | " + " | ".join(places) + " |\n| --- |" + " --- |" * len(places))
    for directory in args.networks:
        bundle = Bundle(directory)
        cells = [np.quantile(errors_mm(bundle, *place), (0.5, 0.99)) for place in places.values()]
        print(f"| {os.path.basename(os.path.normpath(directory))} | " + " | ".join(f"{a:.2f} / {b:.1f}" for a, b in cells) + " |")


if __name__ == "__main__":
    main()
