"""Apply the actuations a `--fk marker` run returned to the arm and measure what happens.

The arm here is the exact GVS model, standing in for the real one. For every cell with a recorded
`config` and each force error p (percent), the arm receives `config + (p/100) N(0, 1)` per input
(`levels`) or `config * (1 + (p/100) xi)` with one common xi ~ N(0, 1) (`gain_levels`) and is measured
in its own scene: against the target's pose (pose task) or mug (grasp task), and for the smallest signed
distance of each kind of geometry pair (negative: how deep they overlap; the simulated arm does not give
way as a real one would). It also stores how wrong the bundle's network was at each returned
configuration. Writes `on_arm.json` beside each summary.

    python scripts/marker_fk/check_on_arm.py results/gvs_pushrod9_o1/benchmark/*fkmarker*/summary.json
"""
import argparse
import json
import multiprocessing
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
import torch  # noqa: E402
from pydrake.all import Quaternion, RigidTransform, RotationMatrix  # noqa: E402

from src import benchmark as bm  # noqa: E402
from src.marker_fk.gvs_standin import FINGERTIP, GRIPPER_CORNERS  # noqa: E402
from src.marker_fk.network import Bundle  # noqa: E402
from src.utils import BuildEnv, BuildTargetDiagram, HiddenPrints, Mug, RepoDir  # noqa: E402

LEVELS = (0.0, 0.1, 0.25, 0.5, 1.0)        # force error, percent of the force limit
GAIN_LEVELS = (0.25, 0.5, 1.0, 2.0)        # common gain error, percent
DRAWS = 8                                  # per nonzero level
GAIN_STREAM = 1                            # keeps the gain draws apart from the jitter's
CHUNK = 64                                 # fixed batch shape, so the exact model compiles once
FORMAT = 2                                 # of on_arm.json; the report refuses another
#: Kinds of geometry pair: `finger_mug` is the grasp itself; `gripper_other` any other pair of the gripper.
PAIR_KINDS = ("finger_mug", "gripper_other", "arm_other", "arm_arm", "other")


def part_of(frame_name, rung):
    """What a scene graph frame (`model::body`) belongs to."""
    model, _, body = frame_name.rpartition("::")
    if model == "finray":
        return "finger" if body.endswith("finger") else "hand"
    if model == "target_mug":
        return "mug"
    return "arm" if model == rung else "scene"


def pair_kind(a, b):
    kinds = {a, b}
    if kinds == {"finger", "mug"}:
        return "finger_mug"
    if kinds & {"finger", "hand"}:
        return "gripper_other"
    if kinds == {"arm"}:
        return "arm_arm"
    return "arm_other" if "arm" in kinds else "other"


class Arm:
    """The exact model, batched, and what Drake says about its configurations in its scene."""

    def __init__(self, rung):
        from src.gvs_arm.model import GetModel
        from src.gvs_arm.params import GetSpec
        self.spec = GetSpec(rung)
        self.model = GetModel(self.spec)

    def solve(self, cfgs):
        """`(tip poses [B, 7], sphere centres [B, bodies, 3], converged [B])`."""
        cfgs = np.asarray(cfgs, dtype=float)
        outputs = []
        for start in range(0, len(cfgs), CHUNK):
            chunk = cfgs[start:start + CHUNK]
            padded = np.concatenate([chunk, np.zeros((CHUNK - len(chunk), cfgs.shape[1]))])
            outputs.append([v[:len(chunk)] for v in self.model.TipAndCentresBatch(padded)])
        return [np.concatenate(v) for v in zip(*outputs)]


class Scene:
    def __init__(self, diagram, spec):
        self.spec = spec
        self.diagram = diagram
        self.plant = diagram.GetSubsystemByName("plant")
        self.context = diagram.CreateDefaultContext()
        self.plant_context = self.plant.GetMyContextFromRoot(self.context)
        self.scene_graph = diagram.GetSubsystemByName("scene_graph")
        self.sg_context = self.scene_graph.GetMyContextFromRoot(self.context)
        self.starts = [self.plant.GetBodyByName(n).floating_positions_start() for n in spec.body_names()]
        self.tip_frame = self.plant.GetFrameByName(spec.tip_frame_name)
        self.grasp = self.plant.GetFrameByName("between_fingers")
        self.tip_in_body = self.tip_frame.GetFixedPoseInBodyFrame().rotation()
        self._kinds = {}                                   # of geometry pairs, filled as they appear

    def set(self, tip_pose, centres):
        """Put the plant where the exact model says the arm is. Only the tip body's orientation
        matters: every other body is a sphere."""
        q = np.zeros(self.plant.num_positions())
        wxyz = tip_pose[3:] / np.linalg.norm(tip_pose[3:])
        body = RotationMatrix(Quaternion(wxyz)) @ self.tip_in_body.inverse()
        for k, start in enumerate(self.starts):
            last = k == len(self.starts) - 1
            q[start:start + 4] = body.ToQuaternion().wxyz() if last else (1.0, 0.0, 0.0, 0.0)
            q[start + 4:start + 7] = centres[k]
        self.plant.SetPositions(self.plant_context, q)

    def pose(self, frame):
        return frame.CalcPoseInWorld(self.plant_context)

    def distances(self):
        """`({pair kind: smallest signed distance, mm}, [frame names of the closest pair of all])`."""
        query = self.scene_graph.get_query_output_port().Eval(self.sg_context)
        inspector = query.inspector()
        name = lambda i: inspector.GetName(inspector.GetFrameId(i))
        closest, worst = {}, None
        for pair in query.ComputeSignedDistancePairwiseClosestPoints():
            key, distance = (pair.id_A.get_value(), pair.id_B.get_value()), pair.distance
            if key not in self._kinds:
                self._kinds[key] = pair_kind(*(part_of(name(i), self.spec.name) for i in (pair.id_A, pair.id_B)))
            kind = self._kinds[key]
            if distance < closest.get(kind, float("inf")):
                closest[kind] = distance
            if worst is None or distance < worst.distance:
                worst = pair
        return {k: 1e3 * float(v) for k, v in closest.items()}, [name(worst.id_A), name(worst.id_B)]


def load_bundle(meta):
    """The bundle the run was solved through, refused if it is not that one any more."""
    if "bundle_dir" not in meta:
        raise SystemExit("the run records no bundle_dir: it predates this check")
    bundle = Bundle(os.path.join(RepoDir(), meta["bundle_dir"]))
    if bundle.sha != meta["bundle_sha"]:
        raise SystemExit(f"{bundle.directory}: bundle {bundle.sha[:8]}, but the run used "
                         f"{meta['bundle_sha'][:8]}")
    return bundle


def network_errors(bundle, configs, tips, centres):
    """What the network got wrong at `configs [B, n]` against the exact `tips [B, 7]` and
    `centres [B, bodies, 3]`: a dict of `[B]` arrays and `spheres_mm [B, bodies]`."""
    model = bundle.model(torch.float64, "cpu")
    with torch.no_grad():
        u = torch.tensor(np.asarray(configs), dtype=torch.float64, device="cpu")
        position, rotation, markers = model.network(u)
        predicted = model.shape(position, rotation, markers).numpy()
    p, R = position.numpy(), rotation.numpy()
    wxyz = tips[:, 3:] / np.linalg.norm(tips[:, 3:], axis=1, keepdims=True)
    true_R = np.array([RotationMatrix(Quaternion(q)).matrix() for q in wxyz])
    dp, dR = p - tips[:, :3], R - true_R
    chord = np.linalg.norm(dR, axis=(1, 2))              # well conditioned at small angles
    corners = dp[:, None] + np.einsum("nab,kb->nka", dR, np.asarray(GRIPPER_CORNERS))
    ## The canonical plant vector: per body, quaternion then position.
    body = predicted.reshape(len(p), -1, 7)[:, :, 4:]
    return dict(
        ee_mm=1e3 * np.linalg.norm(dp, axis=1),
        ee_deg=np.degrees(2 * np.arcsin(np.clip(chord / (2 * np.sqrt(2)), 0, 1))),
        fingertip_mm=1e3 * np.linalg.norm(dp + FINGERTIP * dR[:, :, 2], axis=1),
        gripper_mm=1e3 * np.linalg.norm(corners, axis=2).max(axis=1),
        spheres_mm=1e3 * np.linalg.norm(body - centres, axis=2))


def check_cells(job):
    """`job = (metadata, cells, seed)`, each cell `(arm, record)`; returns one entry per cell."""
    meta, cells, seed = job
    bundle = load_bundle(meta)
    margins = bundle.info.get("margins")
    arm = Arm(meta["rung"])
    yaml_file = os.path.join(RepoDir(), meta["exact_scene"])
    targets = sorted({record["target"] for _, record in cells})
    tips, centres, ok = arm.solve([meta["target_configs"][t] for t in targets])
    if not ok.all():
        raise RuntimeError("the exact model did not converge at a target configuration")

    with HiddenPrints():
        bare = Scene(BuildEnv(meshcat=None, directives_file=yaml_file), arm.spec)
    scenes, references = {}, {}
    for i, ti in enumerate(targets):
        bare.set(tips[i], centres[i])
        if meta["task"] == "mug":
            X = bare.pose(bare.grasp)
            mug = Mug(RigidTransform(X.rotation(), X.translation()))
            with HiddenPrints():
                scenes[ti] = Scene(BuildTargetDiagram(yaml_file, mug_pose=mug.middle), arm.spec)
            references[ti] = mug.middle
        else:
            scenes[ti] = bare
            references[ti] = bare.pose(bare.tip_frame)

    ## One batch over every cell, level and draw. The noise depends on the cell and the level, not
    ## on the arm, so formulations are compared under the same force errors.
    cfgs, zero_rows = [], []
    for _, record in cells:
        config = np.asarray(record["config"], dtype=float)
        zero_rows.append(len(cfgs))
        for level, percent in enumerate(LEVELS):
            rng = np.random.default_rng([seed, record["target"], record["guess"], level])
            for _ in range(DRAWS if percent else 1):
                cfgs.append(config + percent / 100.0 * rng.standard_normal(config.shape))
        for level, percent in enumerate(GAIN_LEVELS):
            rng = np.random.default_rng([seed, record["target"], record["guess"], level, GAIN_STREAM])
            for _ in range(DRAWS):
                cfgs.append(config * (1.0 + percent / 100.0 * rng.standard_normal()))
    tips, centres, ok = arm.solve(cfgs)
    errors = network_errors(bundle, [r["config"] for _, r in cells], tips[zero_rows], centres[zero_rows])

    out, k = [], 0
    for index, (name, record) in enumerate(cells):
        scene, reference = scenes[record["target"]], references[record["target"]]
        entry = dict(arm=name, target=record["target"], guess=record["guess"],
                     feasible=bool(record.get("feasible")), fail_reason=record.get("fail_reason"),
                     config=record["config"], levels={}, gain_levels={},
                     at_limit=int(np.sum(np.abs(record["config"]) > 0.95)),
                     network_error=None, within_margin=None)
        if ok[zero_rows[index]]:
            spheres = errors["spheres_mm"][index]
            entry["network_error"] = dict(
                {key: float(errors[key][index]) for key in ("ee_mm", "ee_deg", "fingertip_mm", "gripper_mm")},
                spheres_mm=[round(float(v), 3) for v in spheres])
            if margins:
                entry["within_margin"] = dict(
                    gripper=bool(errors["gripper_mm"][index] <= 1e3 * margins["tip"]),
                    spheres=bool(np.all(spheres <= 1e3 * np.asarray(margins["body"]))))
        ## Shifts are measured from the error-free landing, so without one there are none.
        landing = None

        def measure(percent, nominal=False):
            nonlocal k, landing
            if not ok[k]:
                k += 1
                return dict(converged=False)
            scene.set(tips[k], centres[k])
            k += 1
            ee, tip = scene.pose(scene.tip_frame), scene.pose(scene.grasp).translation()
            if nominal:
                landing = tip
            draw = dict(converged=True,
                        ee_position=[float(v) for v in ee.translation()],
                        ee_wxyz=[float(v) for v in ee.rotation().ToQuaternion().wxyz()],
                        fingertip_shift_mm=(None if landing is None
                                            else 1e3 * float(np.linalg.norm(tip - landing))))
            if meta["task"] == "mug":
                in_mug = reference.inverse() @ tip
                draw.update(axis_mm=1e3 * float(np.linalg.norm(in_mug[:2])),
                            height_mm=1e3 * float(in_mug[2]))
            else:
                turn = reference.rotation().inverse() @ ee.rotation()
                draw.update(
                    position_mm=1e3 * float(np.linalg.norm(ee.translation() - reference.translation())),
                    rotation_deg=float(np.degrees(abs(turn.ToAngleAxis().angle()))))
            draw["distances_mm"], draw["closest_pair"] = scene.distances()
            return draw

        for percent in LEVELS:
            entry["levels"][f"{percent:g}"] = [measure(percent, nominal=not percent)
                                               for _ in range(DRAWS if percent else 1)]
        for percent in GAIN_LEVELS:
            entry["gain_levels"][f"{percent:g}"] = [measure(percent) for _ in range(DRAWS)]
        out.append(entry)
    return out


def summary_lines(task, entries):
    keys = ("axis_mm", "height_mm") if task == "mug" else ("position_mm", "rotation_deg")
    for name in sorted({e["arm"] for e in entries}):
        mine = [e for e in entries if e["arm"] == name]
        solved = [e for e in mine if e["feasible"]]
        head = f"  {name}: solved on the network {len(solved)}/{len(mine)} (of cells with a config)"
        tip = [e["network_error"]["fingertip_mm"] for e in solved if e.get("network_error")]
        if tip:
            head += f"; network fingertip mm {np.median(tip):.2f}/{np.percentile(tip, 99):.2f} (99th)"
        yield head
        for percent in LEVELS:
            every = [d for e in solved for d in e["levels"][f"{percent:g}"]]
            draws = [d for d in every if d["converged"]]
            if not draws:
                continue
            parts = [f"    force error {percent:g}%:"]
            for key in keys + (("fingertip_shift_mm",) if percent else ()):
                values = np.abs([d[key] for d in draws if d[key] is not None])
                if not values.size:
                    continue
                parts.append(f"{key} {np.median(values):.2f}/{np.percentile(values, 95):.2f}")
            parts.append(f"contact {np.mean([min(d['distances_mm'].values()) < 0 for d in draws]):.3f}")
            if len(draws) < len(every):
                parts.append(f"unconverged {len(every) - len(draws)}/{len(every)}")
            yield " ".join(parts)


def load_run(summary_path):
    """A run's metadata and its cells that have a configuration; refused if it cannot be checked."""
    with open(summary_path) as f:
        data = json.load(f)
    meta = data["metadata"]
    if meta.get("fk") != "marker":
        raise SystemExit(f"{summary_path}: not a --fk marker run")
    fingerprint = bm.scene_fingerprint(
        os.path.join(RepoDir(), meta["exact_scene"]),
        extra_models=([os.path.join(RepoDir(), bm.MUG_MODEL_FILE)] if meta["task"] == "mug" else ()))
    if fingerprint != meta["exact_scene_fingerprint"]:
        raise SystemExit(f"{summary_path}: the exact arm's scene has changed since the run")
    return dict(path=summary_path, meta=meta, spheres=list(load_bundle(meta).arm.body_names),
                total=sum(len(records) for records in data["records"].values()),
                cells=[(name, r) for name, records in data["records"].items()
                       for r in records if r.get("config")])


def write_result(run, entries, seed):
    meta = run["meta"]
    entries = sorted(entries, key=lambda e: (e["arm"], e["target"], e["guess"]))
    out_path = os.path.join(os.path.dirname(os.path.abspath(run["path"])), "on_arm.json")
    with open(out_path + ".tmp", "w") as f:
        json.dump(dict(format=FORMAT, summary=os.path.basename(run["path"]), task=meta["task"], rung=meta["rung"],
                       bundle=meta["bundle"], bundle_sha=meta["bundle_sha"],
                       bundle_scene=meta["bundle_scene"], levels=list(LEVELS),
                       gain_levels=list(GAIN_LEVELS), draws=DRAWS, seed=seed,
                       spheres=run["spheres"], cells=entries), f)
    os.replace(out_path + ".tmp", out_path)
    print(f"{run['path']}: {len(run['cells'])}/{run['total']} cells have a config; wrote {out_path}")
    print("  median/95th percentile over cells solved on the network")
    for line in summary_lines(meta["task"], entries):
        print(line, flush=True)
    return out_path


def check(summary_path, seed=0):
    run = load_run(summary_path)
    return write_result(run, check_cells((run["meta"], run["cells"], seed)) if run["cells"] else [], seed)


def _pin(slices):
    """A worker's own CPUs, before XLA starts and sizes its thread pools from what it may use."""
    os.sched_setaffinity(0, set(slices.get()))


def _part(job):
    index, *rest = job
    try:
        return index, check_cells(rest), None
    except Exception as error:                             # one bad run must not cost the others
        return index, [], f"{type(error).__name__}: {error}"


def check_many(paths, jobs, seed=0):
    """Every run over one pool of `jobs` processes, each compiling the exact model once. Returns the
    paths that failed."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("--jobs above 1 starts a process pool, which is for cluster jobs only")
    runs = [load_run(path) for path in paths]
    context = multiprocessing.get_context("spawn")         # a forked JAX runtime deadlocks
    cpus, slices = sorted(os.sched_getaffinity(0)), context.Queue()
    for i in range(jobs):
        slices.put(cpus[i::jobs])
    parts = [(i, run["meta"], [c for c in run["cells"] if c[1]["target"] % jobs == j], seed)
             for i, run in enumerate(runs) for j in range(jobs)]
    parts = [p for p in parts if p[2]]
    waiting = [sum(p[0] == i for p in parts) for i in range(len(runs))]
    entries, errors = [[] for _ in runs], [set() for _ in runs]
    for i, run in enumerate(runs):
        if not waiting[i]:
            write_result(run, [], seed)
    with context.Pool(jobs, initializer=_pin, initargs=(slices,)) as pool:
        for i, found, error in pool.imap_unordered(_part, parts, chunksize=1):
            waiting[i] -= 1
            entries[i] += found
            if error:
                errors[i].add(error)
            if not waiting[i]:
                if errors[i]:
                    print(f"FAILED {runs[i]['path']}: {'; '.join(sorted(errors[i]))}", flush=True)
                else:
                    write_result(runs[i], entries[i], seed)
    return [run["path"] for run, bad in zip(runs, errors) if bad]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summaries", nargs="+")
    p.add_argument("--jobs", type=int, default=1, help="processes, split by target; in a cluster job only")
    p.add_argument("--seed", type=int, default=0, help="of the force-error draws")
    args = p.parse_args()
    if args.jobs > 1:
        failed = check_many(args.summaries, args.jobs, args.seed)
        if failed:
            sys.exit(f"{len(failed)} of {len(args.summaries)} runs failed")
        return
    for path in args.summaries:
        check(path, args.seed)


if __name__ == "__main__":
    main()
