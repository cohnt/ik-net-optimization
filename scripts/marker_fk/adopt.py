"""Make a finished fit solvable: copy it to `models/marker_fk/<name>/` and write its Drake scenes.

    python scripts/marker_fk/adopt.py results/marker_fk/fits/plates_n10000_m0.3_f0.5_k0 --name n10000

Three scenes: `plain` (no margins, the exact arm's own geometry), `margin50` and `margin100` (that share of
the margins measured with the fit). A margin that leaves the solver no room is cut, never passed on: the
gripper's to `TIP_CAP`, because the same clearance applies between finger and mug, and a sphere's to the
largest the mount rule allows. What was asked for and what was cut is stored with the scene, copied into
every run's metadata, and printed by the report.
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

LEVELS = (50, 100)                                       # percent of the measured margins
TIP_CAP = 0.006                                          # metres; leaves 3.5 of the 9.5 mm to the solver
assert TIP_CAP < GRASP_CLEARANCE


def scene_records(directory, margins):
    scenes = {"plain": WriteScene(directory, "plain")}
    for level in LEVELS:
        body = level / 100.0 * np.asarray(margins["body"], dtype=float)
        tip = level / 100.0 * float(margins["tip"])
        scenes[f"margin{level}"] = dict(
            WriteScene(directory, f"margin{level}", np.minimum(body, MAX_BODY_MARGIN), min(tip, TIP_CAP)),
            asked=dict(tip=tip, largest_body=float(body.max())),
            cut=dict(tip=max(0.0, tip - TIP_CAP), spheres=int((body > MAX_BODY_MARGIN).sum())))
    return scenes


def adopt(fit, name, root=os.path.join(REPO, "models", "marker_fk")):
    source, directory = Bundle(fit), os.path.join(root, name)
    if os.path.exists(os.path.join(directory, MANIFEST)):
        raise SystemExit(f"REFUSING: {directory} is already adopted, and runs may have used its scenes; "
                         f"pick another name")
    os.makedirs(directory, exist_ok=True)
    shutil.copyfile(os.path.join(source.directory, WEIGHTS), os.path.join(directory, WEIGHTS))
    info = dict(source.info, scenes=scene_records(directory, source.info["margins"]),
                adopted_from=os.path.basename(source.directory))
    temporary = os.path.join(directory, MANIFEST + ".tmp")
    with open(temporary, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    os.replace(temporary, os.path.join(directory, MANIFEST))
    return Bundle(directory)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fit", help="a fit's directory (fk.npz and bundle.json)")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    bundle = adopt(args.fit, args.name)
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
