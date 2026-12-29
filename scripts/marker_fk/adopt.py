"""Make a finished fit solvable: copy it to `models/marker_fk/<name>/` and write its Drake scenes.

    python scripts/marker_fk/adopt.py results/marker_fk/fits/plates_n10000_m0.3_f0.5_k0 --name n10000
    python scripts/marker_fk/adopt.py --add-scenes chain10k chain3k        # write what an adopted model lacks

`plain` has no margins, the exact arm's own geometry. `margin50` and `margin100` add that share of the margins measured with
the fit, `body50` and `body100` the same on the arm's body only: a pose target prescribes where the gripper goes, so a gripper
margin can only refuse such a target, never make a solution safer (at 6 mm, 10-18% of the pose targets become impossible). A
margin that leaves the solver no room is cut, never passed on: the gripper's to `TIP_CAP`, because the same clearance applies
between finger and mug, and a sphere's to the largest the mount rule allows. What was asked for and what was cut is stored
with the scene, copied into every run's metadata, and printed by the report.

The measured margins come from the simulator's true body shape, which markers on end plates do not show on a real arm.
`margin6mm` and `body6mm` measure nothing: every sphere keeps 6 mm, and on grasps so does the gripper.
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(REPO)

from src.marker_fk.gvs_standin import GRASP_CLEARANCE, MAX_BODY_MARGIN, WriteScene  # noqa: E402
from src.marker_fk.network import MANIFEST, WEIGHTS, Bundle  # noqa: E402

#: Scene -> (share of the measured margins, whether the gripper gets one).
SCENES = {"plain": (0.0, False), "margin50": (0.5, True), "margin100": (1.0, True), "body50": (0.5, False), "body100": (1.0, False)}
TIP_CAP = 0.006                                          # metres; leaves 3.5 of the 9.5 mm to the solver
assert TIP_CAP < GRASP_CLEARANCE
#: Scene -> (one margin for every sphere, whether the gripper gets it too).
FIXED = {"margin6mm": (TIP_CAP, True), "body6mm": (TIP_CAP, False)}


def scene_record(directory, name, margins):
    if name in FIXED:
        margin, gripper = FIXED[name]
        return dict(WriteScene(directory, name, np.full(len(margins["body"]), margin), margin if gripper else 0.0), fixed=margin)
    share, gripper = SCENES[name]
    if not share:
        return WriteScene(directory, name)
    body = share * np.asarray(margins["body"], dtype=float)
    tip = share * float(margins["tip"]) if gripper else 0.0
    return dict(WriteScene(directory, name, np.minimum(body, MAX_BODY_MARGIN), min(tip, TIP_CAP)),
                asked=dict(tip=tip, largest_body=float(body.max())),
                cut=dict(tip=max(0.0, tip - TIP_CAP), spheres=int((body > MAX_BODY_MARGIN).sum())))


def save(directory, info):
    temporary = os.path.join(directory, MANIFEST + ".tmp")
    with open(temporary, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    os.replace(temporary, os.path.join(directory, MANIFEST))
    return Bundle(directory)


def adopt(fit, name, root=os.path.join(REPO, "models", "marker_fk")):
    source, directory = Bundle(fit), os.path.join(root, name)
    if os.path.exists(os.path.join(directory, MANIFEST)):
        raise SystemExit(f"REFUSING: {directory} is already adopted, and runs may have used its scenes; "
                         f"pick another name")
    os.makedirs(directory, exist_ok=True)
    shutil.copyfile(os.path.join(source.directory, WEIGHTS), os.path.join(directory, WEIGHTS))
    return save(directory, dict(source.info, adopted_from=os.path.basename(source.directory),
                                scenes={scene: scene_record(directory, scene, source.info["margins"]) for scene in (*SCENES, *FIXED)}))


def add_scenes(name, root=os.path.join(REPO, "models", "marker_fk")):
    """Write the scenes an adopted model does not have yet. Those it has stay as they are: runs may have used them."""
    bundle = Bundle(os.path.join(root, name))
    new = {scene: scene_record(bundle.directory, scene, bundle.info["margins"])
           for scene in (*SCENES, *FIXED) if scene not in bundle.info["scenes"]}
    return save(bundle.directory, dict(bundle.info, scenes={**bundle.info["scenes"], **new}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fit", nargs="?", help="a fit's directory (fk.npz and bundle.json)")
    ap.add_argument("--name")
    ap.add_argument("--add-scenes", nargs="+", metavar="NAME", help="adopted models to complete, instead of adopting one")
    args = ap.parse_args()
    if bool(args.add_scenes) == bool(args.fit) or bool(args.fit) != bool(args.name):
        raise SystemExit("give a fit and --name, or --add-scenes and adopted models")
    for bundle in [adopt(args.fit, args.name)] if args.fit else [add_scenes(name) for name in args.add_scenes]:
        describe(bundle)


def describe(bundle):
    print(f"{bundle.directory}: {bundle.info['adopted_from']}, sha {bundle.sha[:8]}")
    for name, s in bundle.info["scenes"].items():
        line = (f"  {name}: clearance {1e3 * s['collision_bound']:.1f} mm, largest sphere margin "
                f"{1e3 * max(s['body_margins']):.1f} mm, {s['mount_spheres']} mount spheres, "
                f"no margin on spheres {s['spheres_without_margin']}")
        if s.get("cut") and (s["cut"]["tip"] > 0 or s["cut"]["spheres"]):
            line += (f"; CUT: gripper asked {1e3 * s['asked']['tip']:.1f} mm, "
                     f"{s['cut']['spheres']} spheres over {1e3 * MAX_BODY_MARGIN:.0f} mm "
                     f"(asked up to {1e3 * s['asked']['largest_body']:.1f})")
        print(line)


if __name__ == "__main__":
    main()
