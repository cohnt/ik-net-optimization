"""Empirical check of the mobile reach bound (src/mobile_base/reach.py) on one robot.

    python scripts/check_reach_bound.py --robot soft12 [--samples 3000000] [--tag TAG]

Builds the robot's mobile pose program (the target sampler's program), and for every
containment frame either task uses (`wrist` of grasp and pose, `between_fingers`) compares the
bound with the largest |p_A(frame)| over `--samples` uniform random arm configurations plus the
corners of the box (every joint at a limit, which is where a reach maximum sits on a serial chain
and the fully stretched straight rod on the soft PCS arm). The bound must exceed every
measurement; the margin (bound - max) is printed. Writes results/reach_bound/benchmark/TAG/
reach.json (published by run_items.sh). CPU only, no solve.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generic_program import ProgramOptions                     # noqa: E402
from src.mobile_base import generate_scenes as G                    # noqa: E402
from src.mobile_base.harness import MobileClass                     # noqa: E402
from src.mobile_base.reach import REACH_MARGIN, ReachBound          # noqa: E402
from src.target_screening import SCENES                             # noqa: E402
from src.utils import BuildEnv, HiddenPrints, RepoDir               # noqa: E402

CKPT = {"panda": ("models/panda/panda__n6__step620000.pkl", {}),
        "iiwa": ("models/iiwa14/iiwa14__n4__step620000.pkl", {"nb_nodes": 4}),
        "screw7_p050": ("models/screw7_p050/screw7_p050__n6__step620000.pkl",
                        {"robot": "screw7_p050"}),
        "cusp7": ("models/cusp7/cusp7__n6__step620000.npz", {"robot": "cusp7"}),
        "soft12": ("models/soft12/soft12__n6__step620000.pkl", {"rung": "soft12"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=sorted(CKPT))
    ap.add_argument("--samples", type=int, default=3_000_000)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or f"mb_REACH_{a.robot}"
    ckpt, kw = CKPT[a.robot]
    opts = ProgramOptions(visualize=False, use_float64=True, correction_cost_weight=10.0)
    with HiddenPrints():
        d = BuildEnv(None, os.path.join(RepoDir(), G.ROBOTS[a.robot][1]))
        P = MobileClass(a.robot, "pose", "learned")(d, options=opts, checkpoint=ckpt, **kw)
    plant = P.plant
    ctx = plant.CreateDefaultContext()
    A = P.ArmBaseFrame()
    names = sorted({SCENES[(a.robot, t)].wrist_frame for t in ("mug", "pose")}
                   | {SCENES[(a.robot, t)].fingertip_frame for t in ("mug", "pose")})
    frames = {n: plant.GetFrameByName(n) for n in names}
    lo, hi = P.ConfigLimits()
    rng = np.random.default_rng(0)
    soft = hasattr(P, "_mobile_map")
    b0 = np.zeros(3)
    worst = {n: 0.0 for n in names}
    t0 = time.monotonic()

    def measure(Q):
        """Q: (m, ndof) arm configurations; updates `worst` with |p_A(frame)|."""
        if soft:
            import torch
            V = np.concatenate([np.zeros((len(Q), 3)), Q], axis=1)
            with torch.no_grad():
                F = P._mobile_map(torch.as_tensor(V, dtype=torch.float64)).numpy()
            qs = (P._Plant(b0, F[i]) for i in range(len(Q)))
        else:
            qs = (P.GridVector(b0, q) for q in Q)
        for q in qs:
            plant.SetPositions(ctx, q)
            for n, f in frames.items():
                r = float(np.linalg.norm(f.CalcPose(ctx, A).translation()))
                if r > worst[n]:
                    worst[n] = r

    corners = np.array([[hi[i] if (k >> i) & 1 else lo[i] for i in range(len(lo))]
                        for k in range(min(2 ** len(lo), 4096))])
    if soft:   # the fully stretched straight rod: zero bend, sigma_z at its upper limit
        from src.soft_arm.params import SIGMA_Z
        straight = np.zeros(len(lo))
        per = len(P.spec.strain_basis)
        straight[[s * per + P.spec.strain_basis.index(SIGMA_Z)
                  for s in range(P.spec.num_segments)]] = 1.0
        corners = np.vstack([corners, straight])
    measure(corners)
    done = 0
    while done < a.samples:
        m = min(100_000, a.samples - done)
        measure(rng.uniform(lo, hi, size=(m, len(lo))))
        done += m
    out = dict(robot=a.robot, samples=done, corners=len(corners), margin_used=REACH_MARGIN,
               seconds=time.monotonic() - t0, frames={})
    ok = True
    for n, f in frames.items():
        bound = ReachBound(P, f)
        out["frames"][n] = dict(bound=bound, max_seen=worst[n], slack=bound - worst[n])
        ok &= worst[n] <= bound
        print(f"{a.robot} {n:18s} bound {bound:.4f} m  max seen {worst[n]:.4f} m  "
              f"slack {bound - worst[n]:+.4f} m  (+{REACH_MARGIN} margin in use)")
    out["ok"] = bool(ok)
    d = os.path.join(RepoDir(), "results", "reach_bound", "benchmark", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "reach.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("REACH BOUND", "OK" if ok else "VIOLATED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
