"""The simulated stand-in for the real soft arm: the GVS push-rod arm, seen through motion capture.

THE ONLY MODULE IN THIS PACKAGE THAT KNOWS WHAT THE ARM IS. The real arm is not built and may be a
different kind entirely; this one was picked because the repo already simulates it from actuation to
shape. It plays the real arm in three places and nowhere else: making the recordings, drawing the
benchmark's targets, and checking what a solution would do on the arm afterwards. The forward network,
the shape layer and the optimizer never touch the exact model, and JAX is imported only when a
`Simulator` is built, so a solve does not need it.

    Describe(layout)   the stand-in as an `ArmDescription`: "plates" (three markers on a plate at each
                       segment end) or "plates_rings" (plus a ring of three on the body mid-segment)
    Simulator(arm)     normalized actuation -> marker positions, end-effector pose, true sphere centres
    WriteScene(...)    the Drake model and scene a bundle is solved in, with per-sphere margins

Placeholders, not measurements of anything: markers 40 mm from the backbone on a plate and 5 mm proud of
the body on a ring; plates and markers have no collision geometry.
"""

import math
import os

import numpy as np
import torch

from src.gvs_arm.generate_scenes import _ARM_URI, RenderScene
from src.gvs_arm.generate_sdf import RenderSdf
from src.gvs_arm.params import GetSpec
from src.marker_fk.layout import ArmDescription, MarkerGroup

SOURCE = "gvs_pushrod9_o1"                 # the exact arm, its scene and its benchmark grid
ROBOT = "gvs_pushrod9_o1_mfk"              # the same arm as its marker-based forward model sees it
LAYOUTS = ("plates", "plates_rings")
PLATE_RADIUS = 0.040
RING_STANDOFF = 0.005
AZIMUTHS = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
#: The gripper's fingertip frame sits this far along the end-effector's z axis.
FINGERTIP = 0.100
#: Corners of one box around the hand and one around both fingers, in the end-effector frame. A rigid
#: motion moves some corner of a convex set the furthest, so a gripper margin is taken over these; 3-8%
#: more than the exact geometry gives, never less.
GRIPPER_CORNERS = tuple((x, y, z) for bx, by, zs in ((0.0730, 0.0250, (-0.0363, 0.0363)),
                                                     (0.0901, 0.0189, (0.0230, 0.1866)))
                        for x in (-bx, bx) for y in (-by, by) for z in zs)
#: Clearance between either finger and a mug centred in the gripper: the most any grasp can keep
#: (9.50 mm over 8000 random orientations).
GRASP_CLEARANCE = 0.0095
#: The clearance every solve keeps even without margins (`ProgramOptions.collision_bound`'s default).
MINIMUM_BOUND = 1e-3
#: Beyond this a margin next to the base would forbid postures the arm really reaches.
MAX_BODY_MARGIN = 0.016


def _group(name, arclength, radius):
    return MarkerGroup(name, float(arclength),
                       tuple((radius * math.cos(a), radius * math.sin(a), 0.0) for a in AZIMUTHS))


def Describe(layout="plates") -> ArmDescription:
    if layout not in LAYOUTS:
        raise ValueError(f"unknown marker layout {layout!r}; expected one of {LAYOUTS}")
    spec = GetSpec(SOURCE)
    groups = []
    for i in range(spec.num_segments):
        middle, end = (i + 0.5) * spec.segment_length, (i + 1) * spec.segment_length
        if layout == "plates_rings":
            groups.append(_group(f"ring{i + 1}", middle, spec.radius_at(middle) + RING_STANDOFF))
        last = i == spec.num_segments - 1
        groups.append(_group("tip" if last else f"plate{i + 1}", spec.total_length if last else end,
                             PLATE_RADIUS))
    return ArmDescription(
        name=ROBOT, num_inputs=spec.ninputs, length=spec.total_length, groups=tuple(groups),
        body_names=spec.body_names(), body_arclengths=spec.body_arclengths(),
        tip_frame_name=spec.tip_frame_name, tip_frame_pitch=math.pi / 2)


def SelectMarkers(markers, recorded: ArmDescription, wanted: ArmDescription):
    """The columns of `markers [N, M, 3]`, recorded with one layout, that another layout would see."""
    start, columns = {}, 0
    for g in recorded.groups:
        start[g.name] = columns
        columns += len(g.offsets)
    by_name = {g.name: g for g in recorded.groups}
    picks = []
    for g in wanted.groups:
        if by_name.get(g.name) != g:
            raise ValueError(f"the recording has no marker group identical to {g.name!r}")
        picks += range(start[g.name], start[g.name] + len(g.offsets))
    return markers[:, picks]


def SelfCollides(arm, centres):
    """`GvsArmModel.CollidesFromCentres` in torch: `centres [B, num_bodies, 3] -> [B]` bool. Spheres at
    least two segments apart overlap when their centres are closer than the sum of their radii."""
    if arm.name != ROBOT:
        raise NotImplementedError(f"no self-collision model for the arm {arm.name!r}")
    spec = GetSpec(SOURCE)
    segment = torch.tensor([i for i, size in enumerate(spec.filter_group_sizes()) for _ in range(size)],
                           device=centres.device)
    first, second = torch.nonzero(segment[None, :] - segment[:, None] >= 2, as_tuple=True)
    radii = torch.tensor(spec.body_radii(), dtype=centres.dtype, device=centres.device)
    separation = torch.linalg.norm(centres[:, first] - centres[:, second], dim=-1)
    return (separation < radii[first] + radii[second]).any(dim=-1)


class Simulator:
    """The exact model, batched: what motion capture would record, and the truth it would not.

    `__call__(cfgs [B, n])` returns numpy arrays: `markers [B, M, 3]` (every group, base to tip),
    `tip_position [B, 3]`, `tip_rotation [B, 3, 3]`, `centres [B, num_bodies, 3]` (the true collision
    sphere centres) and `ok [B]` (equilibrium found and the arm not through itself).
    """

    def __init__(self, arm):
        import jax
        import jax.numpy as jnp
        from src.gvs_arm.model import _R_TIP, GetModel

        self.arm, self.model = arm, GetModel(GetSpec(SOURCE))
        group_of, offsets = [], []
        for g, group in enumerate(arm.groups):
            group_of += [g] * len(group.offsets)
            offsets += list(group.offsets)
        group_of, offsets = jnp.asarray(group_of), jnp.asarray(offsets, dtype=jnp.float64)
        count = len(arm.groups)
        stations = jnp.asarray([g.arclength for g in arm.groups] + list(arm.body_arclengths))
        model = self.model

        def one(cfg):
            backbone, converged, _ = model._solve(cfg)
            frames = model.robot.forward_kinematics_abscissa_batched(backbone, stations)
            positions = frames[:, :3, 3]
            rotations = frames[:count, :3, :3] @ _R_TIP          # z along the backbone
            markers = positions[group_of] + jnp.einsum("kab,kb->ka", rotations[group_of], offsets)
            return markers, positions[count - 1], rotations[count - 1], positions[count:], converged

        self._batch = jax.jit(jax.vmap(one))

    def __call__(self, cfgs):
        import jax.numpy as jnp
        cfgs = np.asarray(cfgs, dtype=float)
        markers, position, rotation, centres, converged = (
            np.asarray(v) for v in self._batch(jnp.asarray(cfgs)))
        ok = converged & ~self.model.CollidesFromCentres(centres)
        return dict(markers=markers, tip_position=position, tip_rotation=rotation, centres=centres, ok=ok)


class _Padded:
    """The stand-in's spec with other sphere radii, for the existing SDF and scene generators."""

    def __init__(self, spec, name, radii, mount_spheres):
        self._spec, self.name, self._radii, self._mount = spec, name, tuple(radii), int(mount_spheres)

    def __getattr__(self, attribute):
        return getattr(self._spec, attribute)

    def body_radii(self):
        return self._radii

    def sublinks_below_table(self):
        return self._mount


def _spheres_without_room(spec, reach):
    """How many spheres next to the base cannot keep `reach` clear of the mounting table in every bend.

    A sphere at arc length s is lowest when the base bends hardest, by about `(k s)^2 / 6` of s; a margin
    larger than what is left there would forbid bending the base at all, which says nothing about contact.
    """
    k = 4.0 / 3.0 * spec.design_curvature                 # two rods against one, the hardest bend
    count = 0
    for s, r in zip(spec.body_arclengths()[:spec.sublinks_per_segment], reach):
        if s * (1.0 - (k * s) ** 2 / 6.0) >= r:           # the first sphere that clears ends them;
            break                                         # one further up can bend down to the table,
        count += 1                                        # and that is a collision
    return count


def WriteScene(directory, tag, body_margins=None, tip_margin=0.0):
    """Write `arm_<tag>.sdf` and `scene_<tag>.yaml` into a bundle directory under the repo's `models/`.

    `body_margins [num_bodies]` and `tip_margin` are distances (metres) to keep clear of everything:
    each sphere its own, the gripper `tip_margin`. Drake has ONE clearance bound for all pairs, so the
    bound carries the gripper's margin and a sphere that needs more grows by the difference; one that
    needs less keeps the gripper's margin. Two spheres of the arm keep the sum of what each keeps from the
    scene, less one bound. Without margins this is the exact arm's own geometry.

    The arm stands on the table, so the exact arm's own first spheres are its mount and are filtered against
    it, in every scene the same ones. The next few have no room for a margin above the table. They get none:
    they shrink until the bound means what it means without margins, contact and `MINIMUM_BOUND`, so a scene
    with margins never admits what the plain one refuses.

    That one bound also applies between the fingers and the mug they hold, so a gripper margin of
    `GRASP_CLEARANCE` or more is refused: no grasp could satisfy it, and a benchmark would score that as
    the solver failing. The caller decides what to ask for instead. Returns the scene's record: its file,
    the `collision_bound` to solve it with, how many base spheres count as the mount and which got no margin.
    """
    from src.utils import RepoDir

    spec = GetSpec(SOURCE)
    physical = np.asarray(spec.body_radii())
    margins = np.zeros_like(physical) if body_margins is None else np.asarray(body_margins, dtype=float)
    if margins.shape != physical.shape or (margins < 0).any() or tip_margin < 0:
        raise ValueError(f"need {physical.shape[0]} non-negative body margins and a non-negative tip margin")
    if tip_margin >= GRASP_CLEARANCE:
        raise ValueError(f"a gripper margin of {1e3 * tip_margin:.1f} mm forbids every grasp: a centred mug "
                         f"has {1e3 * GRASP_CLEARANCE:g} mm on each side")
    if margins.max(initial=0.0) > MAX_BODY_MARGIN:
        raise ValueError(f"a body margin of {1e3 * margins.max():.1f} mm is too large for the mount rule "
                         f"(at most {1e3 * MAX_BODY_MARGIN:g})")
    bound = max(MINIMUM_BOUND, float(tip_margin))
    keep = np.maximum(margins, bound)
    mount = spec.sublinks_below_table()
    bare = slice(mount, max(mount, _spheres_without_room(spec, physical + keep)))
    keep[bare] = MINIMUM_BOUND
    view = _Padded(spec, ROBOT, physical + (keep - bound), mount)

    directory = os.path.abspath(directory)
    relative = os.path.relpath(directory, RepoDir())
    if not relative.startswith("models" + os.sep):
        raise ValueError(f"{directory} is not under the repo's models/, where scenes look for the arm")
    os.makedirs(directory, exist_ok=True)
    sdf, scene = f"arm_{tag}.sdf", f"scene_{tag}.yaml"
    source = "src/marker_fk/gvs_standin.py"
    text = RenderSdf(view)
    head = "GENERATED by src/gvs_arm/generate_sdf.py from src/gvs_arm/params.py."
    assert text.count(head) == 1
    with open(os.path.join(directory, sdf), "w") as f:
        f.write(text.replace(head, f"GENERATED by {source} (WriteScene)."))
    text = RenderScene(view)
    uri, head = _ARM_URI.format(name=ROBOT), "GENERATED by src/gvs_arm/generate_scenes.py from src/gvs_arm/params.py."
    assert text.count(uri) == 1 and text.count(head) == 1
    with open(os.path.join(directory, scene), "w") as f:
        f.write(text.replace(uri, f"package://combining_kinematics/{relative.replace(os.sep, '/')}/{sdf}")
                .replace(head, f"GENERATED by {source} (WriteScene)."))
    return dict(scene=scene, collision_bound=bound, mount_spheres=mount,
                spheres_without_margin=list(range(bare.start, bare.stop)),
                body_margins=[float(v) for v in margins], tip_margin=float(tip_margin))
