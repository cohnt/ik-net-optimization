"""An arm as motion capture sees it: actuation inputs, marker groups, and collision spheres.

This is the whole description the forward network, the shape layer and the program get. It says
nothing about how the arm is actuated or what it is made of, on purpose: the real arm is not built
and its type is unknown (Tommy, 2026-12-27), so anything specific to the simulated stand-in lives in
`src/marker_fk/gvs_standin.py` and nowhere else in this package.

A layout is an ordered list of marker GROUPS from base to tip. The markers of one group are rigid with
one cross-section of the arm -- a plate, or a ring stuck on the body -- so together they give that
cross-section's centre and axis. The LAST group is rigid with the end-effector: its markers give the
end-effector pose. The base is fixed at the origin with its axis along +z, so it needs no group.

Frames: every group's frame has z along the backbone, towards the tip, and the last group's frame IS
the end-effector (tip) frame the task constraints and the flow use.
"""

from dataclasses import asdict, dataclass
from typing import Tuple

import numpy as np


#: How far (root sum of squares, metres) a group's markers must spread off their best common line.
MIN_SPREAD = 0.005


@dataclass(frozen=True)
class MarkerGroup:
    name: str
    arclength: float                               # metres along the unstretched backbone
    offsets: Tuple[Tuple[float, float, float], ...]    # each marker in the group's frame, metres

    def __post_init__(self):
        points = np.asarray(self.offsets, dtype=float)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 3:
            raise ValueError(f"{self.name}: a group needs at least 3 markers, got {points.shape}")
        if np.ptp(points[:, 2]) > 1e-9:
            raise ValueError(f"{self.name}: a group's markers must lie in one cross-section "
                             f"(equal z in the group's frame)")
        ## Nearly collinear markers define an axis on paper and a random one under millimetre noise.
        spread = np.linalg.svd(points[:, :2] - points[:, :2].mean(axis=0), compute_uv=False)[1]
        if spread < MIN_SPREAD:
            raise ValueError(f"{self.name}: markers too close to one line to give an axis "
                             f"({1e3 * spread:.2f} mm off it, need {1e3 * MIN_SPREAD:g})")


@dataclass(frozen=True)
class ArmDescription:
    name: str
    num_inputs: int                                # actuation inputs, normalized to [-1, 1]
    length: float                                  # metres of backbone, base to tip
    groups: Tuple[MarkerGroup, ...]                # base to tip; the last is the end-effector's
    body_names: Tuple[str, ...]                    # Drake bodies: one per collision sphere, tip last
    body_arclengths: Tuple[float, ...]             # where each sphere's centre sits on the backbone
    tip_frame_name: str                            # the end-effector frame, on the tip body
    tip_frame_pitch: float                         # that frame's rotation about the tip body's y axis

    def __post_init__(self):
        knots = [0.0] + [g.arclength for g in self.groups]
        if any(b <= a for a, b in zip(knots, knots[1:])):
            raise ValueError(f"{self.name}: marker groups must be ordered from base to tip")
        if abs(knots[-1] - self.length) > 1e-9:
            raise ValueError(f"{self.name}: the last group must sit at the tip")
        if len(self.body_names) != len(self.body_arclengths):
            raise ValueError(f"{self.name}: one arc length per body")
        if not all(0.0 <= s <= self.length + 1e-9 for s in self.body_arclengths):
            raise ValueError(f"{self.name}: every body must sit on the backbone, 0 to {self.length} m")
        if abs(self.body_arclengths[-1] - self.length) > 1e-9:
            raise ValueError(f"{self.name}: the last body is the tip and must sit at the tip")

    @property
    def body_groups(self) -> Tuple[MarkerGroup, ...]:
        """The groups whose markers the network predicts: every one but the end-effector's."""
        return self.groups[:-1]

    @property
    def tip_group(self) -> MarkerGroup:
        return self.groups[-1]

    @property
    def num_body_markers(self) -> int:
        return sum(len(g.offsets) for g in self.body_groups)

    @property
    def num_markers(self) -> int:
        return self.num_body_markers + len(self.tip_group.offsets)

    @property
    def num_plant_positions(self) -> int:
        """Every Drake body is a quaternion floating body, 7 positions apiece."""
        return 7 * len(self.body_names)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(data):
        groups = tuple(MarkerGroup(g["name"], float(g["arclength"]),
                                   tuple(tuple(float(v) for v in p) for p in g["offsets"]))
                       for g in data["groups"])
        return ArmDescription(
            name=data["name"], num_inputs=int(data["num_inputs"]), length=float(data["length"]),
            groups=groups, body_names=tuple(data["body_names"]),
            body_arclengths=tuple(float(s) for s in data["body_arclengths"]),
            tip_frame_name=data["tip_frame_name"], tip_frame_pitch=float(data["tip_frame_pitch"]))


def fit_rigid(template, points):
    """The rigid transforms taking `template [K, 3]` onto `points [N, K, 3]`: `(p [N, 3], R [N, 3, 3])`.

    Least squares over the markers (Kabsch). This is how an end-effector pose is measured from its
    marker group, on recorded data only -- never inside a solve.
    """
    template = np.asarray(template, dtype=float)
    points = np.asarray(points, dtype=float)
    centre_t = template.mean(axis=0)
    centre_p = points.mean(axis=1)
    H = np.einsum("ka,nkb->nab", template - centre_t, points - centre_p[:, None])
    U, _, Vt = np.linalg.svd(H)
    V = np.swapaxes(Vt, 1, 2)
    sign = np.sign(np.linalg.det(V @ np.swapaxes(U, 1, 2)))
    V[:, :, 2] *= sign[:, None]
    R = V @ np.swapaxes(U, 1, 2)
    return centre_p - np.einsum("nab,b->na", R, centre_t), R
