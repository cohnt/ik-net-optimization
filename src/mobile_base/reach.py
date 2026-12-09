"""A rigorous reach bound for the mobile target sampler's pre-reject (Tommy, 2026-12-08).

`ReachBound(program, frame)` is an upper bound on |p_A(point)|, the distance from the arm
base frame `A`'s origin to `frame`'s origin, over EVERY configuration the arm can take. A
target draw whose `A` lies farther than that from every shelf compartment cannot put its
containment point in one, so it is rejected without computing FK: the accepted set, and so
the grid, is exactly what the plain sampler draws (src/fast_target_sampling.py).

How it is bounded -- the triangle inequality along the kinematic chain from the frame up to `A`:

  * inside each body, the fixed distance between the point carried down from the body below
    (or the frame itself) and the body's inboard joint's child-frame origin;
  * across each joint, the largest distance its motion can put between its parent- and
    child-frame origins: 0 for a revolute joint (rotation about an axis through the origin),
    |X_FM| for a weld, the larger limit magnitude for a prismatic joint, and
    |pitch| * max|theta| / (2 pi) for a screw joint (Drake's pitch is metres per revolution);
  * the soft PCS arm's sub-links are FLOATING bodies the strain map places: reaching one ends
    the walk with the arc-length bound `total_length * max |nu|` (a chord is no longer than
    its arc; the backbone advances |nu| per unit of arc, nu = (sigma_x, sigma_y, 1 + sigma_z)
    at the limits), which covers every sub-link origin and the tip.

Any other joint type raises rather than guessing. `scripts/check_reach_bound.py` checks the
bound empirically (the largest distance seen over millions of random configurations must
stay under it) and prints the margin.
"""

import math

import numpy as np

#: Added to the bound before it is used: covers floating-point rounding in the comparison
#: only (the bound itself is exact arithmetic on fixed offsets).
REACH_MARGIN = 0.01


def _JointSpan(joint):
    kind = joint.type_name()
    if kind == "revolute":
        return 0.0
    if kind == "weld":
        return float(np.linalg.norm(joint.X_FM().translation()))
    if kind == "prismatic":
        lo, hi = joint.position_lower_limits()[0], joint.position_upper_limits()[0]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"prismatic joint {joint.name()} has an infinite limit")
        return max(abs(lo), abs(hi))
    if kind == "screw":
        lo, hi = joint.position_lower_limits()[0], joint.position_upper_limits()[0]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"screw joint {joint.name()} has an infinite limit (the parser "
                             "drops screw limits: src/screw_arm/limits.py must have run)")
        return abs(joint.screw_pitch()) * max(abs(lo), abs(hi)) / (2.0 * math.pi)
    raise ValueError(f"ReachBound: joint {joint.name()} of type {kind!r} is not bounded here")


def SoftArcBound(spec):
    """Largest |tip - base| (and |sub-link origin - base|) of a soft PCS arm, in metres."""
    from src.soft_arm.params import SIGMA_X, SIGMA_Y, SIGMA_Z
    limits = dict(zip(spec.strain_basis, spec.strain_limits))
    nu = (limits.get(SIGMA_X, 0.0), limits.get(SIGMA_Y, 0.0), 1.0 + limits.get(SIGMA_Z, 0.0))
    return spec.total_length * float(np.linalg.norm(nu))


def ReachBound(program, frame):
    """Upper bound on |p_A(frame origin)| over every configuration (see the module doc)."""
    plant = program.plant
    A = program.ArmBaseFrame()
    inboard = {}
    for ji in plant.GetJointIndices():
        j = plant.get_joint(ji)
        inboard[j.child_body().index()] = j
    bound = 0.0
    body = frame.body()
    point = frame.GetFixedPoseInBodyFrame().translation()
    while body.index() != A.body().index():
        joint = inboard.get(body.index())
        if joint is None:
            raise ValueError(f"ReachBound: {frame.name()} is not below the arm base {A.name()}")
        if joint.type_name() in ("quaternion_floating", "rpy_floating"):
            spec = getattr(program, "spec", None)
            if spec is None or not hasattr(spec, "total_length"):
                raise ValueError(f"ReachBound: floating body {body.name()} on a non-soft arm")
            ## The map writes the body's ORIGIN on the backbone, in `A`.
            return bound + float(np.linalg.norm(point)) + SoftArcBound(spec)
        bound += float(np.linalg.norm(point - joint.frame_on_child()
                                      .GetFixedPoseInBodyFrame().translation()))
        bound += _JointSpan(joint)
        point = joint.frame_on_parent().GetFixedPoseInBodyFrame().translation()
        body = joint.parent_body()
    return bound + float(np.linalg.norm(point - A.GetFixedPoseInBodyFrame().translation()))
