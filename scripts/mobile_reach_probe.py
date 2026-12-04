"""Mobile-base step 1 (Thomas, 2026-12-01): is the learned arm's far-start collapse the chart
being conditioned outside its training workspace?  No solves: chart forward passes only.

Part A, per robot (CPU, the pilot's own checkpoints):
  * The training workspace: arm-frame reach |p| of the flow frame over q ~ U(chart's joint
    limits), the distribution the chart's dataset was drawn from (chart_accuracy.py's rule).
  * The chart against reach: in-distribution conditioning poses (FK of a uniform q), pushed
    HORIZONTALLY away from the arm base to a 3-D reach r with height and orientation kept --
    what a planar base displacement does to `X_WA(b)^-1 X(c)` -- and decoded at z ~ N(0, I).
    Per r: the fraction of outputs AL-SVGD would resample (|q|_inf > 10, its runaway rule),
    the fraction inside the joint limits, the median FK position error of the usable ones,
    and the median finite-difference gain |dq/dp| (rad per metre of conditioning position).

Usage:  python scripts/mobile_reach_probe.py --json_out results/mobile_reach_probe.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "scripts/training"))

from pole_metric import load_solver  # noqa: E402

RUNAWAY_RAD = 10.0          # AL-SVGD's resample rule (SVGD_PINNED_V4)
CHARTS = {                   # the pilot's checkpoints (metadata["checkpoint"])
    "panda": "models/panda/panda__n6__step620000.pkl",
    "iiwa14": "models/iiwa14/iiwa14__n4__step620000.pkl",
    "screw7_p050": "models/screw7_p050/screw7_p050__n6__step620000.pkl",
    "soft12": "models/soft12/soft12__n6__step620000.pkl",
}
REACHES = np.round(np.arange(0.2, 2.61, 0.1), 2)


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def Decode(chart, model, z, pose, chunk=2000):
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(z), chunk):
            q = chart.decode(model, torch.tensor(z[i:i + chunk], dtype=torch.float64, device=dev),
                             torch.tensor(pose[i:i + chunk], dtype=torch.float64, device=dev))[0]
            out.append(q[:, :chart.robot.ndof].cpu().numpy())
    return np.concatenate(out)


def Probe(robot, ckpt, n_work, n_pose, seed):
    chart, width, ndof = load_solver(robot, os.path.join(REPO_ROOT, ckpt))
    fk = chart.robot.forward_kinematics
    model = chart.nn_model.double().eval()
    rng = np.random.default_rng(seed)
    lo, hi = np.array(chart.robot.actuated_joints_limits).T

    work = _np(fk(torch.tensor(rng.uniform(lo, hi, size=(n_work, ndof)), dtype=torch.float64)))
    reach = np.linalg.norm(work[:, :3], axis=1)
    pct = {f"p{p}": float(np.percentile(reach, p)) for p in (1, 50, 90, 99, 99.9)}
    pct["max"] = float(reach.max())

    base = _np(fk(torch.tensor(rng.uniform(lo, hi, size=(n_pose, ndof)), dtype=torch.float64)))
    z = rng.normal(size=(n_pose, width))
    h = 1e-4
    sweep = []
    for r in REACHES:
        pz = base[:, 2]
        ok = np.abs(pz) < r
        if ok.sum() < n_pose // 4:
            continue
        pose = base[ok].copy()
        rho = np.linalg.norm(pose[:, :2], axis=1)
        pose[:, :2] *= (np.sqrt(r ** 2 - pose[:, 2] ** 2) / np.maximum(rho, 1e-9))[:, None]
        q = Decode(chart, model, z[ok], pose)
        qinf = np.abs(q).max(axis=1)
        usable = qinf < RUNAWAY_RAD
        inlim = np.all((q >= lo - 1e-6) & (q <= hi + 1e-6), axis=1)
        err = np.full(len(q), np.nan)
        if usable.any():
            f = _np(fk(torch.tensor(q[usable], dtype=torch.float64)))
            err[usable] = np.linalg.norm(f[:, :3] - pose[usable, :3], axis=1)
        gains = []
        for k in range(3):
            dp = pose.copy()
            dp[:, k] += h
            gains.append((Decode(chart, model, z[ok], dp) - q) / h)
        gain = np.linalg.norm(np.stack(gains, axis=-1), axis=(1, 2))      # Frobenius, rad/m
        sweep.append({"reach": float(r), "n": int(ok.sum()),
                      "runaway_frac": float(1 - usable.mean()),
                      "in_limits_frac": float(inlim.mean()),
                      "pos_err_mm_median": float(np.nanmedian(err) * 1e3) if usable.any() else None,
                      "qinf_median": float(np.median(qinf)),
                      "gain_median": float(np.median(gain)),
                      "gain_p90": float(np.percentile(gain, 90))})
    return {"robot": robot, "checkpoint": ckpt, "joint_limits": [lo.tolist(), hi.tolist()],
            "workspace_reach": pct, "sweep": sweep}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robots", default=",".join(CHARTS))
    p.add_argument("--n_work", type=int, default=100000)
    p.add_argument("--n_pose", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json_out", default=None)
    a = p.parse_args()
    torch.set_num_threads(1)
    out = []
    for robot in a.robots.split(","):
        res = Probe(robot, CHARTS[robot], a.n_work, a.n_pose, a.seed)
        out.append(res)
        w = res["workspace_reach"]
        print(f"\n== {robot}  workspace reach (m): " + "  ".join(f"{k} {v:.3f}" for k, v in w.items()))
        print(f"{'reach':>6} {'n':>4} {'runaway':>8} {'in_lim':>7} {'err_mm':>8} {'|q|inf':>9} "
              f"{'gain':>10} {'gain_p90':>10}")
        for s in res["sweep"]:
            e = s["pos_err_mm_median"]
            print(f"{s['reach']:6.2f} {s['n']:4d} {s['runaway_frac']:8.3f} {s['in_limits_frac']:7.3f} "
                  f"{(e if e is not None else float('nan')):8.1f} {s['qinf_median']:9.3g} "
                  f"{s['gain_median']:10.3g} {s['gain_p90']:10.3g}")
        sys.stdout.flush()
    if a.json_out:
        os.makedirs(os.path.dirname(a.json_out) or ".", exist_ok=True)
        with open(a.json_out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
