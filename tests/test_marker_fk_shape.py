"""The marker-based forward model's fixed parts: the shape layer, the rotation maps, the bundle.

No simulator and no Drake here. The arms are synthetic and bend in exact circular arcs, so the shape
layer has to reproduce them to round-off; how well arcs describe the simulated stand-in is measured in
`tests/test_marker_fk_standin.py`.

Tiers (tests/_tiers.py): `fast` only, a few seconds on one CPU core.
"""
import dataclasses
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import _tiers  # noqa: E402
from src.marker_fk.layout import ArmDescription, MarkerGroup, fit_rigid  # noqa: E402
from src.marker_fk.network import ForwardModel, ForwardNetwork, Bundle, save_bundle  # noqa: E402
from src.marker_fk.shape import (ShapeLayer, arc_point, quaternion_from_rotation,  # noqa: E402
                                 rotation_from_six)

torch.set_default_device("cpu")                     # jrl.config moves the default at import
F64 = torch.float64
PLATE = tuple((0.04 * math.cos(a), 0.04 * math.sin(a), 0.0) for a in (0.0, 2.0, 4.1))
RING = tuple((0.03 * math.cos(a), 0.03 * math.sin(a), 0.01) for a in (0.3, 1.9, 3.5, 5.0))


def _arm(num_inputs=5):
    stations = tuple(np.linspace(0.0, 0.6, 13))
    return ArmDescription(
        name="synthetic", num_inputs=num_inputs, length=0.6,
        groups=(MarkerGroup("a", 0.2, PLATE), MarkerGroup("b", 0.35, RING), MarkerGroup("tip", 0.6, PLATE)),
        body_names=tuple(f"s{i}" for i in range(12)) + ("tip_body",), body_arclengths=stations,
        tip_frame_name="tip_frame", tip_frame_pitch=math.pi / 2)


def _axis_angle(axis, angle):
    axis = axis / axis.norm(dim=-1, keepdim=True)
    K = torch.zeros(*axis.shape[:-1], 3, 3, dtype=F64)
    x, y, z = axis.unbind(-1)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -z, y, z
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -x, -y, x
    a = angle[..., None, None]
    return torch.eye(3, dtype=F64) + torch.sin(a) * K + (1 - torch.cos(a)) * K @ K


def _bend(R, p, heading, bend, length, s):
    """Exact constant-curvature motion from frame (R, p): the frame after a fraction `s` of the arc."""
    normal = torch.stack([torch.cos(heading), torch.sin(heading), torch.zeros_like(heading)], dim=-1)
    axis = torch.stack([-torch.sin(heading), torch.cos(heading), torch.zeros_like(heading)], dim=-1)
    a = bend * s
    ## sin(a)/bend and (1 - cos(a))/bend, safe at zero bend
    safe = torch.where(bend.abs() < 1e-12, torch.ones_like(bend), bend)
    along = torch.where(bend.abs() < 1e-12, s * torch.ones_like(bend), torch.sin(a) / safe)
    across = torch.where(bend.abs() < 1e-12, 0.5 * a * s, (1 - torch.cos(a)) / safe)
    local = (length * across)[..., None] * normal
    local = local + (length * along)[..., None] * torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    return R @ _axis_angle(axis, a), p + (R @ local[..., None])[..., 0]


def test_arc_point_is_exact_up_to_most_of_a_turn():
    torch.manual_seed(0)
    n = 4000
    R = rotation_from_six(torch.randn(n, 6, dtype=F64))
    p = torch.randn(n, 3, dtype=F64)
    bend = torch.cat([torch.rand(n - 6, dtype=F64) * math.radians(330),
                      torch.tensor([0.0, 1e-12, 1e-8, 1e-5, 1e-3, 0.28], dtype=F64)])   # 0.28: the switch
    heading, length = torch.rand(n, dtype=F64) * 6.28, 0.1 + torch.rand(n, dtype=F64)
    s = torch.rand(n, dtype=F64)
    _, end = _bend(R, p, heading, bend, length, torch.ones(n, dtype=F64))
    _, want = _bend(R, p, heading, bend, length, s)
    got = arc_point(p, R[:, :, 2], end - p, s[:, None])
    assert (got - want).abs().max() < 1e-11, float((got - want).abs().max())
    print(f"PASS arcs from 0 to 330 deg reproduced to {float((got - want).abs().max()):.0e} m")


def test_arc_derivatives_at_and_near_straight():
    """Straight is an interior point of the actuation box: derivatives there must be finite and right."""
    t0 = torch.tensor([0.0, 0.0, 1.0], dtype=F64)
    direction = torch.tensor([0.3, -0.7, 0.2], dtype=F64)
    for tilt in (0.0, 1e-9, 1e-6, 1e-3, 0.05, 0.1409, 0.142, 0.5, 2.0):
        chord = 0.25 * torch.tensor([math.sin(tilt), 0.0, math.cos(tilt)], dtype=F64)

        def f(c):
            return arc_point(torch.zeros(3, dtype=F64), t0, c, torch.tensor([0.4], dtype=F64))

        value, slope = torch.func.jvp(f, (chord,), (direction,))
        h = 1e-5
        numeric = (f(chord + h * direction) - f(chord - h * direction)) / (2 * h)
        reverse = torch.func.jacrev(f)(chord) @ direction
        assert torch.isfinite(value).all() and (slope - numeric).abs().max() < 1e-8, (tilt, slope, numeric)
        assert (slope - reverse).abs().max() < 1e-12, (tilt, slope, reverse)
    print("PASS arc derivatives match central differences at zero bend and across the series switch")


def test_shape_layer_reproduces_an_arm_made_of_arcs():
    arm, layer = _arm(), ShapeLayer(_arm())
    torch.manual_seed(1)
    n = 500
    heading, bend = torch.rand(n, 3, dtype=F64) * 6.28, torch.rand(n, 3, dtype=F64) * math.radians(170)
    bend[0] = 0.0                                              # one exactly straight arm
    knots = [0.0, 0.2, 0.35, 0.6]
    R, p = torch.eye(3, dtype=F64).expand(n, 3, 3), torch.zeros(n, 3, dtype=F64)
    want, frames = torch.zeros(n, 13, 3, dtype=F64), []
    for i in range(3):
        length = torch.full((n,), knots[i + 1] - knots[i], dtype=F64)
        for j, s in enumerate(arm.body_arclengths):
            if knots[i] - 1e-12 <= s <= knots[i + 1] + 1e-12:
                f = torch.full((n,), (s - knots[i]) / (knots[i + 1] - knots[i]), dtype=F64)
                want[:, j] = _bend(R, p, heading[:, i], bend[:, i], length, f)[1]
        R, p = _bend(R, p, heading[:, i], bend[:, i], length, torch.ones(n, dtype=F64))
        frames.append((R, p))
    markers = torch.cat([p_g[:, None] + torch.einsum("nab,kb->nka", R_g, torch.tensor(g.offsets, dtype=F64))
                         for (R_g, p_g), g in zip(frames, arm.body_groups)], dim=1)
    tip_R, tip_p = frames[-1]
    got = layer.centres(tip_p, tip_R, markers)
    assert (got - want).abs().max() < 1e-10, float((got - want).abs().max())
    q = layer(tip_p, tip_R, markers).reshape(n, 13, 7)
    assert (q[:, :, 4:] - want).abs().max() < 1e-10 and (q[:, :-1, :4] - layer.identity).abs().max() == 0
    ## The tip FRAME is the tip body's rotation times the frame's own pitch: undo it and compare.
    w, x, y, z = q[:, -1, :4].unbind(-1)
    body = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(n, 3, 3)
    c, s = math.cos(arm.tip_frame_pitch), math.sin(arm.tip_frame_pitch)
    pitch = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=F64)
    assert (body @ pitch - tip_R).abs().max() < 1e-12
    print("PASS plates and rings of 3-4 markers recover an arc-shaped arm to round-off, straight included")


def test_quaternion_is_sound_at_half_turns():
    torch.manual_seed(2)
    axis = torch.randn(3000, 3, dtype=F64)
    angle = torch.cat([torch.rand(1500, dtype=F64) * math.pi,
                       math.pi - 10.0 ** (-torch.rand(1500, dtype=F64) * 12)])     # within 1e-12 of a half-turn
    R = _axis_angle(axis, angle)
    q = quaternion_from_rotation(R)
    w, x, y, z = q.unbind(-1)
    back = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    assert (back - R).abs().max() < 1e-12 and (q.norm(dim=-1) - 1).abs().max() < 1e-12 and (w >= 0).all()
    jac = torch.func.vmap(torch.func.jacrev(quaternion_from_rotation))(R)
    assert torch.isfinite(jac).all() and jac.abs().max() < 5.0, float(jac.abs().max())
    print(f"PASS quaternions exact and |d quat / d R| <= {float(jac.abs().max()):.1f} within 1e-12 rad of a half-turn")


def test_fit_rigid_recovers_the_end_effector():
    rng = np.random.default_rng(3)
    R = rotation_from_six(torch.tensor(rng.normal(size=(200, 6)))).numpy()
    p = rng.normal(size=(200, 3))
    points = p[:, None] + np.einsum("nab,kb->nka", R, np.asarray(PLATE))
    p_fit, R_fit = fit_rigid(PLATE, points)
    assert np.abs(p_fit - p).max() < 1e-12 and np.abs(R_fit - R).max() < 1e-12
    _, noisy = fit_rigid(PLATE, points + 3e-4 * rng.normal(size=points.shape))
    angle = np.degrees(np.arccos(np.clip((np.einsum("nab,nab->n", noisy, R) - 1) / 2, -1, 1)))
    assert 0.1 < np.median(angle) < 1.0, np.median(angle)
    print(f"PASS rigid fit exact; 0.3 mm marker noise on a 40 mm plate costs {np.median(angle):.2f} deg (median)")


def test_forward_model_derivatives_and_batching():
    arm = _arm()
    torch.manual_seed(4)
    network = ForwardNetwork(arm.num_inputs, arm.num_body_markers, width=32, depth=2)
    tip = torch.tensor([0.1, 0.0, 0.5])
    base = torch.cat([torch.tensor(g.offsets, dtype=torch.float32) + torch.tensor([0.0, 0.0, g.arclength])
                      for g in arm.body_groups])
    network.point_mean.copy_(torch.cat([tip[None], base]))
    network.point_scale.fill_(0.02)
    model = ForwardModel(network, arm).double()
    u = torch.rand(arm.num_inputs, dtype=F64) * 2 - 1
    J = torch.func.jacfwd(model)(u)
    h = 1e-6
    numeric = torch.stack([(model(u + h * e) - model(u - h * e)) / (2 * h) for e in torch.eye(len(u), dtype=F64)], 1)
    assert (J - numeric).abs().max() < 1e-7, float((J - numeric).abs().max())
    U = torch.rand(7, arm.num_inputs, dtype=F64) * 2 - 1
    assert (model(U) - torch.stack([model(v) for v in U])).abs().max() < 1e-14
    assert model(u).shape == (arm.num_plant_positions,)
    single = ForwardModel(network, arm).float()(U.float()).double()
    assert (single - model.double()(U)).abs().max() < 1e-4
    print("PASS forward mode matches central differences; one-at-a-time and batched calls agree")


def test_bundle_round_trip_and_tamper_check():
    arm = _arm()
    torch.manual_seed(5)
    network = ForwardNetwork(arm.num_inputs, arm.num_body_markers, width=16, depth=2)
    network.point_mean.normal_()
    U = torch.rand(4, arm.num_inputs)
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "bundle")
        saved = save_bundle(path, network, arm, errors={"tip_mm": 1.0})
        loaded = Bundle(path)
        assert loaded.arm == arm and loaded.sha == saved.sha and loaded.info["errors"] == {"tip_mm": 1.0}
        want = ForwardModel(network, arm).double()(U.double())
        assert torch.equal(loaded.model()(U.double()), want)
        with open(os.path.join(path, "bundle.json")) as f:
            info = json.load(f)
        ## Everything that decides the output is covered: the hash itself, the arm, the architecture.
        def moved(d):
            d["arm"]["groups"][0]["offsets"][0][0] += 1e-6

        for change in (lambda d: d.update(sha256="0" * 64), moved, lambda d: d["architecture"].update(depth=3)):
            edited = json.loads(json.dumps(info))
            change(edited)
            with open(os.path.join(path, "bundle.json"), "w") as f:
                json.dump(edited, f)
            _refused(lambda: Bundle(path))
    print("PASS bundle round trip is exact; changed weights hash, arm or architecture is refused")


def _refused(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("should have been refused with a ValueError")


def test_impossible_arms_are_refused():
    arm = _arm()
    line = ((-0.03, 0.0, 0.0), (0.0, 3e-6, 0.0), (0.03, 0.0, 0.0))
    _refused(lambda: MarkerGroup("line", 0.2, line))
    _refused(lambda: MarkerGroup("two", 0.2, PLATE[:2]))
    _refused(lambda: MarkerGroup("tilted", 0.2, (*PLATE[:2], (0.0, -0.04, 0.01))))
    for stations in ((-0.1,) + arm.body_arclengths[1:], arm.body_arclengths[:-2] + (0.9, 0.6)):
        _refused(lambda s=stations: dataclasses.replace(arm, body_arclengths=s))
    _refused(lambda: dataclasses.replace(arm, groups=arm.groups[::-1]))
    print("PASS nearly collinear markers, bodies off the arm and misordered groups are refused")


if __name__ == "__main__":
    _tiers.run({"fast": [
        test_arc_point_is_exact_up_to_most_of_a_turn, test_arc_derivatives_at_and_near_straight,
        test_shape_layer_reproduces_an_arm_made_of_arcs, test_quaternion_is_sound_at_half_turns,
        test_fit_rigid_recovers_the_end_effector, test_forward_model_derivatives_and_batching,
        test_bundle_round_trip_and_tamper_check, test_impossible_arms_are_refused]})
