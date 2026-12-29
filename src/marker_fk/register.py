"""Make every forward-model bundle's arm visible to `jrl.robots.get_robot`, and therefore to ikflow.

`Register()` covers `models/marker_fk/*/`; `RegisterBundle(directory)` one bundle from anywhere. Only
`bundle.json` is read here: weights are loaded, and checked against it, when a robot is constructed.
"""

import glob
import json
import os
import warnings

import jrl.robots

from src.marker_fk.network import MANIFEST, WEIGHTS
from src.marker_fk.robot import RECORDING_SUFFIX, BundleRobot, RobotName

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))),
                      "models", "marker_fk")


def RegisterBundle(directory):
    """Register `(<name>, <name>_rec)` for the bundle in `directory` and return them. A directory
    registered later under the same name replaces the earlier one."""
    directory = os.path.abspath(directory)
    with open(os.path.join(directory, MANIFEST)) as f:
        info = json.load(f)
    arm, sha, num_inputs = info["arm"]["name"], info["sha256"], int(info["arm"]["num_inputs"])
    if not (isinstance(arm, str) and isinstance(sha, str) and len(sha) >= 8):
        raise ValueError(f"{directory}: {MANIFEST} has no arm name and sha256")
    if not os.path.isfile(os.path.join(directory, WEIGHTS)):
        raise ValueError(f"{directory} has no {WEIGHTS}")
    name = RobotName(arm, sha)
    names = (name, name + RECORDING_SUFFIX)
    classes = [type(f"BundleRobot_{n}", (BundleRobot,),
                    {"name": n, "directory": directory, "bundle_sha": sha, "num_inputs": num_inputs,
                     "formal_robot_name": f"marker-based forward model {sha[:8]} of {arm}"})
               for n in names]
    jrl.robots.ALL_CLCS[:] = [c for c in jrl.robots.ALL_CLCS if c.name not in names] + classes
    jrl.robots.ALL_ROBOT_NAMES = [c.name for c in jrl.robots.ALL_CLCS]
    return names


def Register():
    """Register every bundle under `models/marker_fk/` whose weights are here. They are not in git, so a checkout
    lacks most of them: those are left out without a word (`RegisterBundle` on one says what is missing). A broken
    bundle is skipped with a warning."""
    names = []
    for manifest in sorted(glob.glob(os.path.join(MODELS, "*", MANIFEST))):
        if not os.path.isfile(os.path.join(os.path.dirname(manifest), WEIGHTS)):
            continue
        try:
            names += RegisterBundle(os.path.dirname(manifest))
        except (OSError, ValueError, KeyError, TypeError) as error:
            warnings.warn(f"skipping the bundle {os.path.dirname(manifest)}: {error!r}", RuntimeWarning)
    return tuple(dict.fromkeys(names))


def BundleRobots():
    """`{name: class}` of every bundle robot registered in this process."""
    return {c.name: c for c in jrl.robots.ALL_CLCS if issubclass(c, BundleRobot)}


REGISTERED = Register()
