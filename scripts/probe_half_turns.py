"""Do learned solves fail more, or take longer, on pose targets near an end-effector half-turn?

The flow is conditioned on a quaternion with w >= 0, so its input flips sign where the target's orientation passes
180 degrees from the base frame (docs/learned-fk-feasibility.md, the side finding). This reads the fielded pose rows'
saved summaries only: a target's orientation is the forward kinematics of any cell that solved it.

Unit: a distinct target orientation. A row's failures (or log iterations over solved cells) are taken relative to the
row's own mean and averaged over the rows a target appears in; near is compared with far by shuffling the labels
within each robot. Joint space on the same cells is the control: nothing in it jumps there.

    python scripts/probe_half_turns.py --results ../learned-ik/results [--draws 2000]
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import src.register_robots  # noqa: E402,F401
from jrl.robots import get_robot  # noqa: E402
from src.utils import BuildEnv, HiddenPrints, RepoDir  # noqa: E402

torch.set_default_device("cpu")                                        # jrl.config moves it at import
JOINTED = {"panda": "panda", "iiwa": "iiwa14", "screw_arm": "screw7_p050", "cusp_arm": "cusp7"}
SOFT = {"soft12": "soft_tip", "gvs_pushrod9_o1": "gvs_tip", "gvs_pushrod9_o2": "gvs_tip"}
STAGES = ("REMEASURE", "GVSO2", "CUSP", "OBSTV", "PILLAR", "OBSTC")      # fielded settings; first one wins a repeat


def orientation_of(robot):
    """`q [N, n] -> wxyz [N, 4]` of the frame the robot's flow is conditioned on, in its base frame."""
    if robot in JOINTED:
        kinematics = get_robot(JOINTED[robot])
        return lambda q: kinematics.forward_kinematics(torch.tensor(q, dtype=torch.float32))[:, 3:7].cpu().numpy()
    with HiddenPrints():
        diagram = BuildEnv(meshcat=None, directives_file=os.path.join(
            RepoDir(), "models", robot, f"{robot}_collision_hardened.yaml"))
    plant = diagram.GetSubsystemByName("plant")
    root = diagram.CreateDefaultContext()
    context, frame = plant.GetMyContextFromRoot(root), plant.GetFrameByName(SOFT[robot])

    def of(q):
        out = []
        for row in q:
            plant.SetPositions(context, row)
            out.append(frame.CalcPoseInWorld(context).rotation().ToQuaternion().wxyz())
        return np.array(out)
    of.keep = (diagram, root)
    return of


def load(results, robot):
    """The robot's distinct Drake-solver rows, and one target orientation per (grid, target)."""
    orientation, rows, targets = orientation_of(robot), {}, {}
    paths = [p for p in glob.glob(os.path.join(results, robot, "benchmark", "sc_*posetip_480_180_*", "summary.json"))
             if not any(w in p for w in ("_shard", "LEGACY", "RULE"))]
    rank = lambda p: next((i for i, s in enumerate(STAGES) if f"sc_{s}" in p), None)
    for path in sorted((p for p in paths if rank(p) is not None), key=lambda p: (rank(p) > 2, p)):
        with open(path) as f:
            data = json.load(f)
        meta = data["metadata"]
        grid = (meta["grid_hash"], meta.get("scene_fingerprint"))
        for arm, records in data["records"].items():
            solved = {r["target"]: r["q"] for r in records if r.get("feasible") and r.get("q")}
            new = [t for t in solved if (grid, t) not in targets]
            if new:
                for t, w in zip(new, orientation(np.array([solved[t] for t in new], dtype=float))):
                    targets[grid, t] = w / np.linalg.norm(w)
            if meta["solver"] != "svgd":                                # it solved every learned cell
                rows.setdefault((grid, meta["solver"], meta["start"], arm), records)
    return rows, targets


def units(targets):
    """`{(grid, target): unit}` over distinct orientations, and each unit's degrees to a half-turn."""
    unit, kept = {}, np.zeros((0, 4))
    for key, w in targets.items():
        near = np.flatnonzero(np.degrees(2 * np.arccos(np.clip(np.abs(kept @ w), 0, 1))) < 0.05)
        if not len(near):
            kept, near = np.vstack([kept, w]), [len(kept)]
        unit[key] = int(near[0])
    return unit, 180 - np.degrees(2 * np.arccos(np.clip(np.abs(kept[:, 0]), 0, 1)))


def failures(cells):
    return float(np.mean([not c.get("feasible") for c in cells]))


def log_iterations(cells):
    values = [np.log(c["iterations"]) for c in cells if c.get("feasible") and c.get("iterations")]
    return float(np.mean(values)) if values else None


def per_unit(rows, unit, count, value):
    total, seen = np.zeros(count), np.zeros(count)
    for grid, records in rows:
        cells = collections.defaultdict(list)
        for r in records:
            if (grid, r["target"]) in unit:
                cells[unit[grid, r["target"]]].append(r)
        values = {u: value(c) for u, c in cells.items()}
        values = {u: v for u, v in values.items() if v is not None}
        for u, v in values.items():
            total[u] += v - np.mean(list(values.values()))
            seen[u] += 1
    return np.where(seen > 0, total / np.maximum(seen, 1), np.nan)


def shuffle_test(robots, limit, draws, rng):
    """`(near minus far, p, 95% range of the shuffled labels, near targets)`, weighted by near targets."""
    parts = [(y[np.isfinite(y)], distance[np.isfinite(y)] < limit) for y, distance in robots]
    parts = [(y, near) for y, near in parts if 0 < near.sum() < len(near)]
    counts = [int(near.sum()) for _, near in parts]

    def difference(picks):
        return sum(k * (y[p].mean() - (y.sum() - y[p].sum()) / (len(y) - k))
                   for (y, _), p, k in zip(parts, picks, counts)) / sum(counts)
    observed = difference([np.flatnonzero(near) for _, near in parts])
    null = np.array([difference([rng.choice(len(y), k, replace=False) for (y, _), k in zip(parts, counts)])
                     for _ in range(draws)])
    return observed, float((np.abs(null) >= abs(observed) - 1e-12).mean()), np.quantile(null, (0.025, 0.975)), sum(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(RepoDir(), "results"))
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    rng, table = np.random.default_rng(0), {}
    for robot in (*JOINTED, *SOFT):
        rows, targets = load(args.results, robot)
        unit, distance = units(targets)
        print(f"{robot}: {len(rows)} rows, {len(distance)} distinct targets, "
              + ", ".join(f"{int((distance < d).sum())} within {d} deg" for d in (5, 10, 20)), flush=True)
        for start in ("native", "paired"):
            mine = {k: r for k, r in rows.items() if k[3] == "learned" and k[2] == start}
            ## Joint space starts from the same point under both protocols: either row serves.
            joint = {k[:2]: r for k, r in rows.items() if k[3] == "numerical"}
            groups = dict(learned=[(k[0], r) for k, r in mine.items()],
                          joint=[(k[0], joint[k[:2]]) for k in mine if k[:2] in joint])
            for name, group in groups.items():
                for value in (failures, log_iterations):
                    table.setdefault((start, name, value.__name__), []).append(
                        (per_unit(group, unit, len(distance), value), distance))
    for start in ("native", "paired"):
        for limit in (5, 10, 20):
            print(f"{start} start, targets within {limit} deg of a half-turn against the rest:")
            for name in ("learned", "joint"):
                d, p, (low, high), count = shuffle_test(table[start, name, "failures"], limit, args.draws, rng)
                i, pi, _, _ = shuffle_test(table[start, name, "log_iterations"], limit, args.draws, rng)
                print(f"    {name:8s} {count} targets: failures {100 * d:+.1f} points (p = {p:.3f}; shuffled "
                      f"{100 * low:+.1f} to {100 * high:+.1f}), iterations x{np.exp(i):.2f} (p = {pi:.3f})", flush=True)


if __name__ == "__main__":
    main()
