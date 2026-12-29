"""The simulated stand-in behind the marker-based forward model: simulator, shape layer, scene, data.

The real arm's data is (actuation, markers); here the GVS push-rod arm's exact model produces it. These
checks tie the recorded markers to that model, measure how well circular arcs describe it, and hold the
scene Drake solves in to the shape layer's output.

Tiers (tests/_tiers.py): `fast` only; most of it is JAX compiles.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(REPO)

import _tiers  # noqa: E402

_tiers.jax_compilation_cache()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.gvs_arm.params import GetSpec  # noqa: E402
from src.marker_fk.gvs_standin import (GRIPPER_CORNERS, SOURCE, Describe, SelectMarkers,  # noqa: E402
                                       Simulator, WriteScene)
from src.marker_fk.layout import fit_rigid  # noqa: E402
from src.marker_fk.shape import ShapeLayer, quaternion_from_rotation  # noqa: E402

torch.set_default_device("cpu")
SCENES = os.path.join(REPO, "models", "marker_fk")


@lru_cache(maxsize=None)
def _recording():
    """200 accepted random actuations recorded with the fullest layout, and the truth behind them."""
    arm = Describe("plates_rings")
    cfgs = np.random.default_rng(0).uniform(-1.0, 1.0, size=(256, arm.num_inputs))
    out = Simulator(arm)(cfgs)
    keep = np.flatnonzero(out.pop("ok"))[:200]
    assert len(keep) == 200, len(keep)
    return arm, cfgs[keep], {k: v[keep] for k, v in out.items()}


def _shape_inputs(layout):
    arm, _, out = _recording()
    wanted = Describe(layout)
    markers = SelectMarkers(out["markers"], arm, wanted)[:, :wanted.num_body_markers]
    return wanted, tuple(torch.from_numpy(np.array(v)) for v in
                         (out["tip_position"], out["tip_rotation"], markers))


def test_recording_agrees_with_the_exact_model():
    from src.gvs_arm.model import GetModel
    arm, cfgs, out = _recording()
    position, rotation = fit_rigid(arm.tip_group.offsets, out["markers"][:, arm.num_body_markers:])
    fit = max(np.abs(position - out["tip_position"]).max(), np.abs(rotation - out["tip_rotation"]).max())
    assert fit < 1e-10, fit
    model = GetModel(GetSpec(SOURCE))
    quats = quaternion_from_rotation(torch.from_numpy(np.array(out["tip_rotation"]))).numpy()
    worst = max(np.abs(model.TipPose(cfgs[i]) - np.concatenate([out["tip_position"][i], quats[i]])).max()
                for i in range(20))
    assert worst < 1e-9, worst
    print(f"PASS tip markers give the simulator's tip pose to {fit:.0e}; TipPose agrees to {worst:.0e}")


def test_arcs_describe_the_stand_in():
    _, _, out = _recording()
    errors = {}
    for layout in ("plates", "plates_rings"):
        arm, inputs = _shape_inputs(layout)
        got = ShapeLayer(arm).centres(*inputs).numpy()
        error = 1e3 * np.linalg.norm(got - out["centres"], axis=-1)
        errors[layout] = np.percentile(error, 99), error.max()
        print(f"     {layout}: body-centre error p99 {errors[layout][0]:.3f} mm, "
              f"max {errors[layout][1]:.3f} mm (median {np.median(error):.3f})")
    assert 3.0 < errors["plates"][0] < 6.5 and errors["plates"][1] < 13.0, errors
    assert errors["plates_rings"][0] < 0.8, errors
    print("PASS circular arcs between the marker groups describe the stand-in within the stated errors")


def _in_scene_directory(check):
    created = not os.path.isdir(SCENES)
    os.makedirs(SCENES, exist_ok=True)
    directory = tempfile.mkdtemp(prefix="test_", dir=SCENES)
    try:
        check(directory)
    finally:
        shutil.rmtree(directory)
        if created and not os.listdir(SCENES):
            os.rmdir(SCENES)


def test_drake_agrees_with_the_shape_layer():
    from src.gvs_arm.model import PlantSlotMap
    from src.utils import BuildEnv
    arm, inputs = _shape_inputs("plates")
    layer = ShapeLayer(arm)
    positions, centres = layer(*inputs).numpy(), layer.centres(*inputs).numpy()

    def check(directory):
        record = WriteScene(directory, "plain")
        diagram = BuildEnv(meshcat=None, directives_file=os.path.join(directory, record["scene"]))
        plant = diagram.GetSubsystemByName("plant")
        context = plant.GetMyContextFromRoot(diagram.CreateDefaultContext())
        picks = PlantSlotMap(plant, GetSpec(SOURCE))
        frame = plant.GetFrameByName(arm.tip_frame_name)
        bodies = [plant.GetBodyByName(n) for n in arm.body_names]
        worst = 0.0
        for i in range(20):
            plant.SetPositions(context, positions[i][picks])
            tip = frame.CalcPoseInWorld(context)
            got = np.array([plant.EvalBodyPoseInWorld(context, b).translation() for b in bodies])
            worst = max(worst, np.abs(tip.translation() - inputs[0][i].numpy()).max(),
                        np.abs(tip.rotation().matrix() - inputs[1][i].numpy()).max(),
                        np.abs(got - centres[i]).max())
        assert worst < 1e-10, worst
        print(f"PASS Drake's tip frame and {len(bodies)} sphere bodies match the shape layer to {worst:.0e}")

    _in_scene_directory(check)


def _scene(directory, tag, **margins):
    record = WriteScene(directory, tag, **margins)
    with open(os.path.join(directory, f"arm_{tag}.sdf")) as f:
        pattern = r'<collision name="(\w+)_collision">.*?<radius>([^<]+)</radius>'
        radii = dict(re.findall(pattern, f.read(), re.S))
    with open(os.path.join(directory, record["scene"])) as f:
        group = f.read().split("name: arm_base_and_tables")[1].split("table::table_body")[0]
    names = Describe().body_names
    return record, np.array([float(radii[n]) for n in names]), re.findall(r"::(seg\w+)", group)


def test_scene_margin_rules():
    spec = GetSpec(SOURCE)
    physical = np.array(spec.body_radii())
    margins = np.random.default_rng(1).uniform(0.0, 0.012, size=physical.shape)

    def check(directory):
        record, radii, mount = _scene(directory, "plain")
        assert np.abs(radii - physical).max() < 1e-9
        assert record["mount_spheres"] == spec.sublinks_below_table()
        assert len(mount) == record["mount_spheres"]
        for tip_margin in (0.002, 0.006):
            for body in (None, margins):
                record, radii, mount = _scene(directory, "padded", body_margins=body, tip_margin=tip_margin)
                asked = np.zeros_like(physical) if body is None else body
                growth, bound = radii - physical, record["collision_bound"]
                ## The third sphere has under 2 mm left over the table in the hardest bend: no room for a margin. It keeps
                ## the plain scene's 1 mm and stays checked; only the exact arm's own mount is filtered.
                assert record["spheres_without_margin"] == [2], record
                rest = np.setdiff1d(np.arange(len(growth)), record["spheres_without_margin"])
                assert growth[rest].min() > -1e-9 and (growth + bound - asked)[rest].min() > -1e-9
                assert np.abs((growth + bound)[record["spheres_without_margin"]] - 0.001).max(initial=0.0) < 1e-9
                assert record["mount_spheres"] == spec.sublinks_below_table() and mount == ["seg0_sub0", "seg0_sub1"], (
                    record["mount_spheres"], mount)
        for bad in (dict(tip_margin=0.0095), dict(body_margins=np.full(physical.shape, 0.02))):
            try:
                WriteScene(directory, "bad", **bad)
            except ValueError:
                continue
            raise AssertionError(f"{bad} must be refused: no grasp, or no base bend, could satisfy it")
        print("PASS scenes: exact radii without margins; with them every margin is met but the third sphere's, which "
              "keeps the plain scene's clearance; the mount never grows; margins no solution could keep are refused")

    _in_scene_directory(check)


def test_margins_only_ever_forbid():
    """What a scene with margins accepts, the plain scene accepts: 600 poses of the arm, all pairs each scene looks at.
    It once filtered the third sphere against the table, which 5% of random actuations press into it."""
    from src.gvs_arm.model import PlantSlotMap
    from src.utils import BuildEnv
    recorder, arm = Describe("plates_rings"), Describe("plates")
    out = Simulator(recorder)(np.random.default_rng(3).uniform(-1.0, 1.0, size=(600, arm.num_inputs)))
    markers = SelectMarkers(out["markers"], recorder, arm)[:, :arm.num_body_markers]
    truth = (out["tip_position"], out["tip_rotation"], markers)
    poses = ShapeLayer(arm)(*(torch.from_numpy(np.array(v)) for v in truth)).numpy()
    margins = np.random.default_rng(1).uniform(0.0, 0.012, size=len(arm.body_names))

    def closest(directory, record):
        """The smallest signed distance of every pose, over the pairs this scene looks at."""
        diagram = BuildEnv(meshcat=None, directives_file=os.path.join(directory, record["scene"]))
        plant, graph = diagram.GetSubsystemByName("plant"), diagram.GetSubsystemByName("scene_graph")
        context = diagram.CreateDefaultContext()
        plant_context, graph_context = plant.GetMyContextFromRoot(context), graph.GetMyContextFromRoot(context)
        picks, smallest = PlantSlotMap(plant, GetSpec(SOURCE)), []
        for pose in poses:
            plant.SetPositions(plant_context, pose[picks])
            pairs = graph.get_query_output_port().Eval(graph_context).ComputeSignedDistancePairwiseClosestPoints(0.05)
            smallest.append(min((p.distance for p in pairs), default=np.inf))
        return np.array(smallest)

    def check(directory):
        plain = WriteScene(directory, "plain")
        refused = closest(directory, plain) < plain["collision_bound"]
        assert refused.sum() >= 30, f"only {refused.sum()} poses to tell the scenes apart"
        for tag, kw in (("gripper", dict(tip_margin=0.006)), ("both", dict(tip_margin=0.005, body_margins=margins)),
                        ("body", dict(body_margins=margins))):
            record = WriteScene(directory, tag, **kw)
            accepted = closest(directory, record) >= record["collision_bound"]
            assert accepted.sum() >= 50, f"{tag}: only {accepted.sum()} poses accepted"
            assert not (accepted & refused).any(), (tag, np.flatnonzero(accepted & refused)[:5])
        print(f"PASS margins only ever forbid: of 600 poses the plain scene refuses {refused.sum()}, and no scene with "
              f"margins accepts any of them")

    _in_scene_directory(check)


def test_gripper_corners_enclose_the_gripper():
    """The margin's corner points against the collision geometry actually in the scene."""
    from pydrake.geometry import Box, Role
    from src.gvs_arm.generate_scenes import _GRIPPER_ROTATION_DEG
    from src.utils import BuildEnv
    corners = np.array(GRIPPER_CORNERS)
    assert _GRIPPER_ROTATION_DEG == (90.0, 0.0, 0.0)

    def check(directory):
        record = WriteScene(directory, "plain")
        diagram = BuildEnv(meshcat=None, directives_file=os.path.join(directory, record["scene"]))
        plant, graph = diagram.GetSubsystemByName("plant"), diagram.GetSubsystemByName("scene_graph")
        context = plant.GetMyContextFromRoot(diagram.CreateDefaultContext())
        tip, inspector = plant.GetFrameByName(Describe().tip_frame_name), graph.model_inspector()
        instance = plant.GetModelInstanceByName("finray")
        parts = {}
        for g in inspector.GetAllGeometryIds(Role.kProximity):
            body = plant.GetBodyFromFrameId(inspector.GetFrameId(g))
            if body.model_instance() != instance:
                continue
            shape = inspector.GetShape(g)
            if isinstance(shape, Box):
                points = np.array(np.meshgrid(*[(-0.5, 0.5)] * 3)).reshape(3, -1).T * np.array(shape.size())
            else:
                with open(shape.source().path()) as f:
                    points = np.array([[float(v) for v in l.split()[1:4]] for l in f if l.startswith("v ")])
                points = points * np.array(shape.scale3())
            X = body.body_frame().CalcPose(context, tip) @ inspector.GetPoseInFrame(g)
            parts.setdefault("hand" if body.name() == "hand" else "fingers", []).append(
                (X.rotation().matrix() @ points.T).T + X.translation())
        for name, box in (("hand", corners[:8]), ("fingers", corners[8:])):
            points = np.concatenate(parts[name])
            low, high = points.min(axis=0) - box.min(axis=0), box.max(axis=0) - points.max(axis=0)
            assert min(low.min(), high.min()) >= -1e-6, (name, low, high)
            ## Not much larger either: a loose box would inflate every margin.
            assert max(np.delete(low, 2).max(), high.max()) < 1e-3, (name, low, high)

    _in_scene_directory(check)
    print("PASS the gripper margin's corners enclose the hand and both fingers, within 1 mm")


def test_workers_draw_different_data():
    from scripts.marker_fk.make_data import _draw
    sim = Simulator(Describe("plates_rings"))
    draws = [_draw(sim, 24, 0, split, index, error, 32, lambda *_: None)[0]
             for split, index, error in ((0, 0, 0.0), (0, 1, 0.0), (1, 0, 0.0), (0, 0, 0.5))]
    rows = np.concatenate([d["actuation"] for d in draws[:3]])
    assert len(np.unique(rows, axis=0)) == len(rows), "two workers or splits share actuations"
    assert np.array_equal(draws[0]["actuation"], draws[3]["actuation"])
    moved = np.linalg.norm(draws[0]["markers"] - draws[3]["markers"], axis=-1)
    assert np.median(moved[:, -3:]) > 1e-3
    print("PASS workers and splits draw different actuations; a force error moves the arm, not the record")


def test_adopting_a_fit_writes_solvable_scenes():
    from scripts.marker_fk.adopt import FIXED, SCENES, TIP_CAP, add_scenes, adopt, save
    from src.marker_fk.network import ForwardNetwork, save_bundle
    from src.utils import BuildEnv
    arm = Describe("plates")
    bodies = len(arm.body_names)

    def check(root):
        network = ForwardNetwork(arm.num_inputs, arm.num_body_markers, 8, 2)
        fine = dict(body=[1e-4 * j for j in range(bodies)], tip=0.004)
        poor = dict(body=[1e-3 * j for j in range(bodies)], tip=0.117)
        for name, margins in (("fine", fine), ("poor", poor)):
            fit = save_bundle(os.path.join(root, "fit_" + name), network, arm, margins=margins)
            bundle = adopt(fit.directory, name, root=root)
            scenes = bundle.info["scenes"]
            assert bundle.sha == fit.sha and set(SCENES) == {"plain", "margin50", "margin100", "body50", "body100"}
            assert set(scenes) == {*SCENES, *FIXED} and set(FIXED) == {"margin6mm", "body6mm"}
            for record in scenes.values():
                BuildEnv(meshcat=None, directives_file=os.path.join(bundle.directory, record["scene"]))
            assert scenes["plain"]["collision_bound"] == 1e-3
            ## The scenes for poses: the same margins on the arm's body, none on the gripper, whose place the target prescribes.
            for level in ("50", "100"):
                both, body = scenes["margin" + level], scenes["body" + level]
                assert body["body_margins"] == both["body_margins"] and max(body["body_margins"]) > 0
                assert body["tip_margin"] == body["asked"]["tip"] == body["cut"]["tip"] == 0 < both["tip_margin"]
                assert body["cut"]["spheres"] == both["cut"]["spheres"]
            ## The scenes that measure nothing are the same whatever the fit's errors were.
            assert all(scenes[s]["body_margins"] == [0.006] * bodies and "asked" not in scenes[s] for s in FIXED)
            assert (scenes["margin6mm"]["tip_margin"], scenes["body6mm"]["tip_margin"]) == (0.006, 0.0)
            assert (scenes["margin6mm"]["collision_bound"], scenes["body6mm"]["collision_bound"]) == (0.006, 1e-3)
            if name == "fine":
                assert scenes["margin50"]["tip_margin"] == 0.002 and scenes["margin100"]["tip_margin"] == 0.004
                assert not any(scenes[f"margin{l}"]["cut"][k] for l in (50, 100) for k in ("tip", "spheres"))
            else:
                full = scenes["margin100"]
                assert full["tip_margin"] == TIP_CAP and abs(full["cut"]["tip"] - 0.111) < 1e-12
                assert full["cut"]["spheres"] == sum(m > 0.016 for m in poor["body"]) == 20
                assert max(full["body_margins"]) == 0.016 and full["asked"]["tip"] == 0.117
        ## A model adopted before the scenes for poses existed gets them, and keeps the scenes its runs used.
        older = {name: record for name, record in scenes.items() if not name.startswith("body")}
        save(bundle.directory, dict(bundle.info, scenes=older))
        assert add_scenes("poor", root=root).info["scenes"] == scenes
        ## Runs name an adopted model's scenes, so nothing may rewrite them: not even the same weights
        ## with other margins.
        fit = save_bundle(os.path.join(root, "fit_again"), network, arm, margins=poor)
        try:
            adopt(fit.directory, "fine", root=root)
        except SystemExit as error:
            assert "already adopted" in str(error)
        else:
            raise AssertionError("an adopted model was overwritten")

    _in_scene_directory(check)
    print("PASS an adopted fit has scenes without margins, with 50% and 100%, with those on the arm's body only, and with 6 mm everywhere; all build; "
          "impossible margins are cut and the cut is recorded; an older model gets the scenes it lacks")


def test_make_data_end_to_end():
    script = os.path.join(REPO, "scripts", "marker_fk", "make_data.py")
    with tempfile.TemporaryDirectory() as root:
        out = os.path.join(root, "data")
        command = [sys.executable, "-u", script, "--out", out, "--train", "64", "--test", "16",
                   "--workers", "1", "--batch", "32", "--worker-timeout", "1800"]
        subprocess.run(command, check=True)
        assert sorted(os.listdir(out)) == ["meta.json", "test.npz", "train_fe0.5.npz", "train_fe0.npz"]
        arm = Describe("plates_rings")
        exact, noisy, test = (dict(np.load(os.path.join(out, f"{n}.npz")))
                              for n in ("train_fe0", "train_fe0.5", "test"))
        for data in (exact, noisy):
            assert set(data) == {"actuation", "markers"}
            assert data["actuation"].shape == (64, arm.num_inputs)
            assert data["markers"].shape == (64, arm.num_markers, 3)
            assert all(v.dtype == np.float32 for v in data.values())
            assert np.abs(data["actuation"]).max() <= 1.0
        shapes = dict(actuation=(16, arm.num_inputs), markers=(16, arm.num_markers, 3), tip_position=(16, 3),
                      tip_rotation=(16, 3, 3), centres=(16, len(arm.body_names), 3))
        assert {k: v.shape for k, v in test.items()} == shapes
        assert all(v.dtype == np.float64 for v in test.values())
        with open(os.path.join(out, "meta.json")) as f:
            meta = json.load(f)
        assert meta["workers"] == 1 and meta["arm"]["num_inputs"] == arm.num_inputs
        rejected = {k: v["rejected"] for k, v in meta["files"].items()}
        ## Same command stream: identical rows unless the two levels rejected different draws.
        if rejected["train_fe0"] == rejected["train_fe0.5"] == 0:
            assert np.array_equal(exact["actuation"], noisy["actuation"])
        assert not np.array_equal(test["actuation"][:16], exact["actuation"][:16])
        ## Without force error the markers are those of the recorded command; with it they are not.
        sim = Simulator(arm)
        off = [1e3 * np.abs(sim(d["actuation"])["markers"] - d["markers"]).max() for d in (exact, noisy)]
        assert off[0] < 0.01 < 0.1 < off[1], off
        before = os.path.getmtime(os.path.join(out, "train_fe0.npz"))
        again = subprocess.run(command, capture_output=True, text=True)
        assert again.returncode != 0 and "refusing to overwrite" in again.stderr, again.stderr
        assert os.path.getmtime(os.path.join(out, "train_fe0.npz")) == before
    print(f"PASS make_data: shapes and dtypes; rejected {rejected}; markers off the recorded command by "
          f"{off[0]:.1e} mm without force error, {off[1]:.2f} mm with 0.5%; a rerun refuses")


if __name__ == "__main__":
    _tiers.run({"fast": [
        test_recording_agrees_with_the_exact_model, test_arcs_describe_the_stand_in,
        test_drake_agrees_with_the_shape_layer, test_scene_margin_rules, test_margins_only_ever_forbid,
        test_gripper_corners_enclose_the_gripper, test_adopting_a_fit_writes_solvable_scenes,
        test_workers_draw_different_data,
        test_make_data_end_to_end]})
