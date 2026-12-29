"""Marker positions -> the arm's collision spheres -> Drake's position vector. Fixed, not learned.

Each marker group gives its cross-section's centre and axis: the centre is a fixed weighted sum of the
group's markers and the axis is the normal of the plane they span. Between consecutive cross-sections
the backbone is taken to be a circular arc. An arc is fixed by its start tangent and its chord, so each
end proposes one, and the two are blended smoothly along the way; where the true shape is an arc they
agree and the result is exact. Measured on the simulated stand-in with plates at the segment ends
only: 4.8 mm error at the 99th percentile, against 11.8 mm for cubic interpolation of the same data.

Everything here is batched torch with static shapes and no data-dependent Python branch, because the
AL-SVGD solver pushes it through forward-mode autodiff, `torch.compile` and CUDA graphs. The straight
arm is an interior point of the actuation box and is a removable singularity of every formula below
(0/0 in the arc's radius), so both branches of each `where` are finite: the untaken one would otherwise
poison the derivative.
"""

import math

import torch


def arc_point(p0, t0, chord, s):
    """The point a fraction `s` along the circular arc that leaves `p0` with unit tangent `t0` and ends
    at `p0 + chord`. Batched over leading dimensions; `s` broadcasts against `chord[..., :1]`.

    With phi the angle between tangent and chord (half the arc's bend) and S = sin(s phi) / sin(phi),
    the point is `p0 + |chord| (S cos(s phi) t0 + S^2 (e - cos(phi) t0))`, e the chord's direction. S and
    cos(s phi) are even in phi, hence smooth in `x = 1 - cos(phi) = |e - t0|^2 / 2`, which is what they
    are evaluated from. Valid for any bend short of a full turn.
    """
    length = torch.linalg.norm(chord, dim=-1, keepdim=True)
    e = chord / length
    x = 0.5 * ((e - t0) ** 2).sum(dim=-1, keepdim=True)
    small = x < 1e-2
    ## phi^2 as a series in x, then sin(s phi)/sin(phi) and cos(s phi) as series in phi^2.
    xs = torch.where(small, x, torch.zeros_like(x))
    w = xs * (2.0 + xs * (1.0 / 3.0 + xs * (4.0 / 45.0 + xs * (1.0 / 35.0 + xs * (
        16.0 / 1575.0 + xs * (8.0 / 2079.0 + xs * 32.0 / 21021.0))))))

    def sinc(v):
        return 1.0 - v / 6.0 * (1.0 - v / 20.0 * (1.0 - v / 42.0 * (1.0 - v / 72.0 * (1.0 - v / 110.0))))

    ws = w * s * s
    ratio_small = s * sinc(ws) / sinc(w)
    cos_small = 1.0 - ws / 2.0 * (1.0 - ws / 12.0 * (1.0 - ws / 30.0 * (1.0 - ws / 56.0 * (1.0 - ws / 90.0))))
    xl = torch.where(small, torch.full_like(x, 0.5), torch.clamp(x, max=2.0 - 1e-6))
    sin_phi = torch.sqrt(xl * (2.0 - xl))
    phi = torch.atan2(sin_phi, 1.0 - xl)
    ratio = torch.where(small, ratio_small, torch.sin(s * phi) / sin_phi)
    cosine = torch.where(small, cos_small, torch.cos(s * phi))
    return p0 + length * (ratio * cosine * t0 + ratio * ratio * (e - (1.0 - x) * t0))


def rotation_from_six(six):
    """Six numbers -> a rotation matrix `(..., 3, 3)`: Gram-Schmidt on two 3-vectors, its first two
    columns. Continuous over all of SO(3), which quaternions and Euler angles are not."""
    a, b = six[..., :3], six[..., 3:]
    e1 = a / torch.linalg.norm(a, dim=-1, keepdim=True)
    b = b - (e1 * b).sum(dim=-1, keepdim=True) * e1
    e2 = b / torch.linalg.norm(b, dim=-1, keepdim=True)
    return torch.stack([e1, e2, torch.linalg.cross(e1, e2, dim=-1)], dim=-1)


def quaternion_from_rotation(R):
    """`(..., 3, 3) -> (..., 4)` wxyz with `w >= 0`, finite and differentiable at every rotation.

    Shepperd's method: four formulas, one per largest component, the best-conditioned one selected.
    The one-formula version divides by w and breaks near half-turns, which this kind of arm reaches.
    """
    r = [[R[..., i, j] for j in range(3)] for i in range(3)]
    t = r[0][0] + r[1][1] + r[2][2]
    squares = torch.stack([1.0 + t, 1.0 + 2.0 * r[0][0] - t, 1.0 + 2.0 * r[1][1] - t,
                           1.0 + 2.0 * r[2][2] - t], dim=-1)
    pick = torch.argmax(squares, dim=-1)
    root = torch.sqrt(torch.clamp(squares, min=1e-12))
    inv = 0.5 / root
    wx, wy, wz = r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]
    xy, xz, yz = r[0][1] + r[1][0], r[0][2] + r[2][0], r[1][2] + r[2][1]
    half = 0.5 * root
    table = torch.stack([
        torch.stack([half[..., 0], wx * inv[..., 0], wy * inv[..., 0], wz * inv[..., 0]], dim=-1),
        torch.stack([wx * inv[..., 1], half[..., 1], xy * inv[..., 1], xz * inv[..., 1]], dim=-1),
        torch.stack([wy * inv[..., 2], xy * inv[..., 2], half[..., 2], yz * inv[..., 2]], dim=-1),
        torch.stack([wz * inv[..., 3], xz * inv[..., 3], yz * inv[..., 3], half[..., 3]], dim=-1),
    ], dim=-2)
    index = pick[..., None, None].expand(*pick.shape, 1, 4)
    q = torch.gather(table, -2, index).squeeze(-2)
    return torch.where(q[..., :1] < 0, -q, q)


class ShapeLayer(torch.nn.Module):
    """`(tip position, tip rotation, body markers) -> ` sphere centres and Drake positions."""

    def __init__(self, arm):
        super().__init__()
        knots = [0.0] + [g.arclength for g in arm.groups]
        total = arm.num_body_markers
        count = len(arm.body_groups)
        fits = torch.zeros(3, count, total, dtype=torch.float64)     # centre, x axis, y axis
        heights = torch.zeros(count, 1, dtype=torch.float64)
        start = 0
        for g, group in enumerate(arm.body_groups):
            offsets = torch.tensor(group.offsets, dtype=torch.float64)
            stop = start + len(offsets)
            design = torch.cat([torch.ones(len(offsets), 1, dtype=torch.float64), offsets[:, :2]], dim=1)
            fits[:, g, start:stop] = torch.linalg.pinv(design)
            heights[g] = offsets[0, 2]
            start = stop

        section, fraction = [], []
        for s in arm.body_arclengths:
            i = max(k for k in range(len(knots) - 1) if knots[k] <= s + 1e-12)
            section.append(i)
            fraction.append((s - knots[i]) / (knots[i + 1] - knots[i]))
        pitch = arm.tip_frame_pitch
        ## The tip BODY's rotation is the tip frame's times the inverse of the frame's pitch about y.
        unpitch = torch.tensor([[math.cos(pitch), 0.0, -math.sin(pitch)], [0.0, 1.0, 0.0],
                                [math.sin(pitch), 0.0, math.cos(pitch)]], dtype=torch.float64)

        self.register_buffer("fits", fits)
        self.register_buffer("heights", heights)
        self.register_buffer("section", torch.tensor(section, dtype=torch.long))
        self.register_buffer("fraction", torch.tensor(fraction, dtype=torch.float64).unsqueeze(-1))
        self.register_buffer("base_axis", torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64))
        self.register_buffer("unpitch", unpitch)
        self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
        self.num_bodies = len(arm.body_names)

    def cross_sections(self, tip_position, tip_rotation, markers):
        """`(centres [B, G + 1, 3], axes [B, G + 1, 3])`, the fixed base first, the end-effector last."""
        B = tip_position.shape[0]
        centre, x_axis, y_axis = torch.einsum("agk,bkc->abgc", self.fits, markers).unbind(0)
        axis = torch.linalg.cross(x_axis, y_axis, dim=-1)
        axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True)
        centre = centre - self.heights * axis
        base = self.base_axis.expand(B, 1, 3)
        return (torch.cat([0.0 * base, centre, tip_position.unsqueeze(1)], dim=1),
                torch.cat([base, axis, tip_rotation[:, :, 2].unsqueeze(1)], dim=1))

    def centres(self, tip_position, tip_rotation, markers):
        """The collision-sphere centres `[B, num_bodies, 3]`, the tip's last."""
        points, axes = self.cross_sections(tip_position, tip_rotation, markers)
        i, s = self.section, self.fraction
        p0, p1 = points[:, i], points[:, i + 1]
        chord = p1 - p0
        ahead = arc_point(p0, axes[:, i], chord, s)
        behind = arc_point(p1, -axes[:, i + 1], -chord, 1.0 - s)
        blend = s * s * (3.0 - 2.0 * s)
        return (1.0 - blend) * ahead + blend * behind

    def forward(self, tip_position, tip_rotation, markers):
        """Drake positions `[B, 7 * num_bodies]`, `[qw qx qy qz x y z]` per body in the arm's body order.

        A sphere has no orientation, so every body but the tip carries the identity quaternion.
        """
        B = tip_position.shape[0]
        centres = self.centres(tip_position, tip_rotation, markers)
        tip = quaternion_from_rotation(tip_rotation @ self.unpitch).unsqueeze(1)
        quats = torch.cat([self.identity.expand(B, self.num_bodies - 1, 4), tip], dim=1)
        return torch.cat([quats, centres], dim=-1).reshape(B, 7 * self.num_bodies)
