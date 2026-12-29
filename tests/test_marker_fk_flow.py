"""Training and loading a flow for a forward-model bundle: its robot, datasets, export and programs.

The bundles are `test_marker_fk_program`'s throwaway untrained ones; they, the results and the
datasets (in a temporary ikflow dataset directory) are removed again. The flows are tiny and untrained.

Tiers (tests/_tiers.py): `fast` on one CPU core; `slow` adds the grasp task through the driver.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import _tiers  # noqa: E402
import test_marker_fk_program as base  # noqa: E402  (its bundle and driver helpers; CPU default device)
import ikflow.config  # noqa: E402
import jrl.robots  # noqa: E402
from ikflow.ikflow_solver import IKFlowSolver  # noqa: E402
from ikflow.model import IkflowModelParameters  # noqa: E402
from ikflow.utils import get_dataset_filepaths  # noqa: E402
from jrl.robots import get_robot  # noqa: E402

import src.marker_fk_program as mfk  # noqa: E402
from scripts.marker_fk import build_flow_dataset, fit, pick_flow_checkpoint  # noqa: E402
from scripts.training import pole_metric  # noqa: E402
from src.gvs_arm.model import GvsArmModel  # noqa: E402
from src.marker_fk import gvs_standin, register  # noqa: E402
from src.marker_fk.network import MANIFEST, WEIGHTS, Bundle, save_bundle  # noqa: E402
from src.marker_fk.shape import quaternion_from_rotation  # noqa: E402
from src.utils import HiddenPrints, RepoDir  # noqa: E402

SPEC = base.SPEC
EXPORT = os.path.join(RepoDir(), "scripts", "training", "export_ckpt_to_pkl.py")
TINY = dict(base.LEGACY_GVS_ARCH["gvs_pushrod9_o1"], nb_nodes=2, coeff_fn_internal_size=32)
_TEMPORARY = []


def _temporary():
    _TEMPORARY.append(tempfile.mkdtemp(prefix="mfk_flow_"))
    return _TEMPORARY[-1]


def _names(bundle):
    return register.RegisterBundle(bundle.directory)


def _raises(kind, call, text=""):
    try:
        call()
    except kind as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"no {kind.__name__}")


def test_names_and_registration():
    bundle = base._bundle()
    broken = {}
    with open(os.path.join(bundle.directory, MANIFEST)) as f:
        good = f.read()
    for label, manifest, weights in (("truncated", good[:100], True), ("list", "[]", True),
                                     ("no_arm", '{"sha256": "0123456789"}', True),
                                     ("no_weights", good, False), ("empty", None, False)):
        broken[label] = tempfile.mkdtemp(prefix=f"test_{label}_", dir=register.MODELS)
        base._CLEANUP.append(broken[label])
        if manifest is not None:
            with open(os.path.join(broken[label], MANIFEST), "w") as f:
                f.write(manifest)
        if weights:
            shutil.copyfile(os.path.join(bundle.directory, WEIGHTS), os.path.join(broken[label], WEIGHTS))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        registered = register.Register()
    name = base._program(mfk.MarkerFkIKProgramNumerical).spec.name
    assert name == f"{bundle.arm.name}_{bundle.sha[:8]}"
    assert {name, name + "_rec"} <= set(registered)
    skipped = " ".join(str(w.message) for w in caught)
    for label in ("truncated", "list", "no_arm"):
        assert os.path.basename(broken[label]) in skipped, label
    ## Weights are not in git: a checkout without them is no fault, and saying so for each bundle would drown every log.
    assert os.path.basename(broken["no_weights"]) not in skipped, skipped
    _raises(ValueError, lambda: register.RegisterBundle(broken["no_weights"]), f"has no {WEIGHTS}")
    for directory in broken.values():
        _raises((OSError, ValueError, KeyError, TypeError), lambda: register.RegisterBundle(directory))
        shutil.rmtree(directory)

    for n in _names(bundle):
        robot = get_robot(n)
        assert robot.name == n and robot.ndof == SPEC.ninputs and robot.bundle.sha == bundle.sha
        assert jrl.robots.ALL_ROBOT_NAMES.count(n) == 1
        assert n in pole_metric.NormalizedRobotNames()
        assert pole_metric.ScreenDomain(n) == pole_metric.ScreenDomain("gvs_pushrod9_o1")

    ## A fresh process registers it through the project's one list, without Drake.
    code = ("import sys, src.register_robots as r; assert sys.argv[1] in r.REGISTERED; "
            "assert not any(m.startswith('pydrake') for m in sys.modules)")
    subprocess.run([sys.executable, "-c", code, name + "_rec"], cwd=RepoDir(), check=True,
                   stdout=subprocess.DEVNULL)

    ## Registering reads the manifest only; a model changed since is refused at construction.
    copied = tempfile.mkdtemp(prefix="test_changed_", dir=register.MODELS)
    base._CLEANUP.append(copied)
    for file in (WEIGHTS, MANIFEST):
        shutil.copyfile(os.path.join(bundle.directory, file), os.path.join(copied, file))
    register.RegisterBundle(copied)
    with open(os.path.join(copied, WEIGHTS), "ab") as f:
        f.write(b"x")
    _raises(ValueError, lambda: get_robot(name), "changed")
    shutil.rmtree(copied)
    register.RegisterBundle(bundle.directory)

    ladder = os.path.join(RepoDir(), "cluster", "submit_ladder.sh")
    out = subprocess.run(["bash", "-c", f"eval \"$(sed -n '/^smoke_latent_arg()/,/^}}/p' {ladder})\"; "
                          f"smoke_latent_arg {name}_rec"], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "--dim_latent_space=9", out.stdout
    print(f"PASS {name} and {name}_rec register; broken directories are skipped with a warning, those without weights silently")


def _check_kinematics(bundle, U, label):
    robot = get_robot(_names(bundle)[0])
    pose = robot.forward_kinematics(torch.tensor(U, dtype=torch.float64))
    with torch.no_grad():
        position, rotation, _ = bundle.model(torch.float64, "cpu").network(torch.tensor(U))
    expected = torch.cat([position, quaternion_from_rotation(rotation)], dim=1)
    assert (pose - expected).abs().max() < 1e-12 and (pose[:, 3] >= 0).all()
    assert (robot.forward_kinematics(U[0]) - pose[0]).abs().max() < 1e-12     # one row, numpy
    assert robot.forward_kinematics(torch.tensor(U, dtype=torch.float32)).dtype == torch.float64
    program = base._program(mfk.MarkerFkIKProgramNumerical, bundle)
    for cfg, row in zip(U[:4], pose[:4].numpy()):
        drake = base._tip_pose(program, cfg)
        assert np.abs(drake[:3] - row[:3]).max() < 1e-9
        assert min(np.abs(drake[3:] - row[3:]).max(), np.abs(drake[3:] + row[3:]).max()) < 1e-9
    print(f"PASS {label}: the robot's poses are the bundle's")


def test_forward_kinematics():
    U = np.random.default_rng(1).uniform(-1.0, 1.0, size=(64, SPEC.ninputs))
    bundle = base._bundle()
    _check_kinematics(bundle, U, "random actuations")
    found = base._half_turn_search(bundle)
    if found is None:
        bundle = base._make_bundle(six_mean=base.HALF_TURN)
        found = base._half_turn_search(bundle)
    if found is None:
        print("note: no actuation within 1 degree of a half-turn found; SKIPPED")
        return
    _check_kinematics(bundle, np.concatenate([found[0][None], U[:3]]), f"a half-turn ({found[1]:.2f} deg)")


def test_self_collision_matches_the_exact_model():
    arm = gvs_standin.Describe()
    sim = gvs_standin.Simulator(arm)
    rng = np.random.default_rng(2)
    real = sim(rng.uniform(-1.0, 1.0, size=(512, arm.num_inputs)))["centres"]
    ## Real shapes pulled towards their middle, so that many of them overlap somewhere.
    middle = real.mean(axis=1, keepdims=True)
    shrink = rng.uniform(0.0, 0.6, size=(len(real), 1, 1))
    centres = np.concatenate([real, middle + shrink * (real - middle)])
    exact = sim.model.CollidesFromCentres(centres)
    assert isinstance(sim.model, GvsArmModel) and 0 < exact.sum() < len(exact)
    ours = gvs_standin.SelfCollides(arm, torch.tensor(centres, device="cpu")).numpy()
    assert np.array_equal(ours, exact), int((ours != exact).sum())

    robot = get_robot(_names(base._bundle())[0])
    U = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, arm.num_inputs)))
    batch = robot.config_self_collides(U)
    assert [robot.config_self_collides(u) for u in U] == batch.tolist()
    with torch.no_grad():
        model = base._bundle().model(torch.float64, "cpu")
        predicted = model.shape.centres(*model.network(U)).numpy()
    assert np.array_equal(batch.numpy(), sim.model.CollidesFromCentres(predicted))
    print(f"PASS self-collision agrees with the exact model on {len(exact)} shapes ({int(exact.sum())} collide)")


def _read_dataset(directory):
    paths = get_dataset_filepaths(directory, [ikflow.config.DATASET_TAG_NON_SELF_COLLIDING])
    assert os.path.isfile(paths[4])
    tensors = [torch.load(p) for p in paths[:4]]
    assert all(t.dtype == torch.float32 and t.device.type == "cpu" for t in tensors)
    return tensors


def _build(arguments):
    saved, ikflow.config.DATASET_DIR = ikflow.config.DATASET_DIR, _temporary()
    try:
        with HiddenPrints():
            return build_flow_dataset.main(arguments), ikflow.config.DATASET_DIR
    finally:
        ikflow.config.DATASET_DIR = saved


def _lively_bundle():
    """The test bundle with its random part at full size: as it is, its poses barely move with the
    actuation, and the dataset's own check refuses a column that does not."""
    bundle = base._bundle()
    network = bundle.model(torch.float32, "cpu").network
    with torch.no_grad():
        network.net[-1].weight *= 10.0
    directory = tempfile.mkdtemp(prefix="test_lively_", dir=register.MODELS)
    base._CLEANUP.append(directory)
    return save_bundle(directory, network, bundle.arm)


def test_dataset_from_the_network():
    bundle = _lively_bundle()
    arguments = ["--bundle", bundle.directory, "--source", "network",
                 "--training-set-size", "1000", "--test-set-size", "200"]
    directory, root = _build(arguments)
    assert directory == os.path.join(root, _names(bundle)[0])
    samples, poses, samples_te, poses_te = _read_dataset(directory)
    assert samples.shape == (1000, 9) and poses.shape == (1000, 7) and samples_te.shape == (200, 9)
    assert not torch.equal(samples[:200], samples_te)
    robot = get_robot(_names(bundle)[0])
    ## The poses belong to the float64 draws; the stored actuation is their float32 rounding.
    assert (robot.forward_kinematics(samples.double()) - poses.double()).abs().max() < 1e-5
    assert not robot.config_self_collides(samples.double()).any()
    again = _read_dataset(_build(arguments)[0])
    assert all(torch.equal(a, b) for a, b in zip(again, (samples, poses, samples_te, poses_te)))
    other = _read_dataset(_build(arguments + ["--seed", "1"])[0])
    assert not torch.equal(other[0], samples)
    print("PASS the network's dataset: the draws' own poses, collision free, seeded")


def _recorded_bundle():
    """A copy of the test bundle that says how it was fitted, and its little recording."""
    data = _temporary()
    recorded = gvs_standin.Describe(fit.RECORDED)
    u = np.random.default_rng(3).uniform(-1.0, 1.0, size=(400, recorded.num_inputs))
    out = gvs_standin.Simulator(recorded)(u)
    np.savez(os.path.join(data, "train_fe0.5.npz"), actuation=u[out["ok"]].astype(np.float32),
             markers=out["markers"][out["ok"]].astype(np.float32))
    with open(os.path.join(data, "meta.json"), "w") as f:
        json.dump({"test": True}, f)
    with open(os.path.join(data, "meta.json"), "rb") as f:
        meta_sha = hashlib.sha256(f.read()).hexdigest()
    bundle = base._bundle()
    directory = tempfile.mkdtemp(prefix="test_recorded_", dir=register.MODELS)
    base._CLEANUP.append(directory)
    shutil.copyfile(os.path.join(bundle.directory, WEIGHTS), os.path.join(directory, WEIGHTS))
    arguments = dict(vars(fit.parse(["--data", "/somewhere/else", "--out", "x", "--n", "300",
                                     "--layout", "plates", "--marker-noise-mm", "0.3",
                                     "--force-error", "0.5"])))
    info = dict(copy.deepcopy(bundle.info), fit=dict(args=arguments, meta_sha256=meta_sha))
    with open(os.path.join(directory, MANIFEST), "w") as f:
        json.dump(info, f)
    return Bundle(directory), data


def test_dataset_from_the_recording():
    bundle, data = _recorded_bundle()
    arguments = ["--bundle", bundle.directory, "--source", "recording", "--data", data]
    directory, root = _build(arguments)
    assert directory == os.path.join(root, _names(bundle)[1])
    samples, poses, samples_te, poses_te = _read_dataset(directory)
    assert samples.shape == (270, 9) and samples_te.shape == (30, 9) and poses.shape == (270, 7)
    ## Named by the directory that holds it among others, the same recording is found by its own name.
    several = _temporary()
    os.symlink(data, os.path.join(several, os.path.basename(bundle.info["fit"]["args"]["data"])))
    among = _read_dataset(_build([*arguments[:-1], several])[0])
    assert all(torch.equal(a, b) for a, b in zip(among, (samples, poses, samples_te, poses_te)))
    args = fit.parse(["--data", data, "--out", "x", "--n", "300", "--layout", "plates",
                      "--marker-noise-mm", "0.3", "--force-error", "0.5"])
    u, position, rotation, _ = fit.load_recording(args, bundle.arm, gvs_standin.Describe(fit.RECORDED))
    held, kept = fit.split_rows(args)
    for rows, stored, pose in ((kept, samples, poses), (held, samples_te, poses_te)):
        assert np.array_equal(stored.numpy(), u[rows].astype(np.float32))
        assert np.abs(pose[:, :3].numpy() - position[rows]).max() < 1e-6 and (pose[:, 3] >= 0).all()
        with torch.no_grad():
            wxyz = quaternion_from_rotation(torch.tensor(rotation[rows], device="cpu"))
        assert (pose[:, 3:] - wxyz).abs().max() < 1e-6

    ## ikflow's training data module on a set this small.
    from ikflow.training.lt_data import IkfLitDataset
    saved, ikflow.config.DATASET_DIR = ikflow.config.DATASET_DIR, root
    try:
        module = IkfLitDataset(_names(bundle)[1], 128, 500, [ikflow.config.DATASET_TAG_NON_SELF_COLLIDING])
        assert len(module.train_dataloader()) == 2 and len(module.val_dataloader()) == 30
    finally:
        ikflow.config.DATASET_DIR = saved

    with open(os.path.join(data, "meta.json"), "a") as f:
        f.write(" ")
    _raises(SystemExit, lambda: _build(arguments), "not the recording")
    print("PASS the recording's dataset: fit.py's training and held-out rows")


def _checkpoint(path, robot_name, step=1, perturb=0.0):
    """A Lightning-shaped checkpoint around an untrained tiny flow, as a real run writes it (no
    `robot_name` among the hyper-parameters)."""
    parameters = IkflowModelParameters()
    parameters.__dict__.update(TINY)
    torch.manual_seed(0)
    solver = IKFlowSolver(parameters, get_robot(robot_name))
    state = {}
    for key, value in solver.nn_model.state_dict().items():
        if perturb and "subnet" in key:
            value = value + perturb * torch.randn_like(value)
        state["nn_model." + key] = value
    torch.save({"state_dict": state, "global_step": step,
                "hyper_parameters": {"base_hparams": parameters}}, path)
    return path


def _export(bundle, robot_name):
    """The export script, run as it is run, in its own process."""
    directory = _temporary()
    ckpt = _checkpoint(os.path.join(directory, "flow.ckpt"), robot_name)
    out = os.path.join(directory, "flow.pkl")
    subprocess.run([sys.executable, EXPORT, ckpt, out, "--robot_name", robot_name], check=True,
                   stdout=subprocess.DEVNULL)
    with open(os.path.join(directory, "flow.arch.json")) as f:
        return out, json.load(f)


def test_sidecar_and_the_program():
    bundle = base._bundle()
    name, recorded = _names(bundle)
    checkpoint, sidecar = _export(bundle, recorded)
    assert sidecar["bundle_sha"] == bundle.sha and sidecar["robot_name"] == recorded
    path = os.path.splitext(checkpoint)[0] + ".arch.json"

    program = base._program(mfk.MarkerFkIKProgram, model=None, checkpoint=checkpoint,
                            learned=False)
    assert program.ik_solver.arch["robot_name"] == name and program.ik_solver.network_width == 9

    for sha, text in (("0" * 64, "names 00000000"), (None, "names no bundle")):
        changed = dict(sidecar)
        del changed["bundle_sha"]
        if sha is not None:
            changed["bundle_sha"] = sha
        with open(path, "w") as f:
            json.dump(changed, f)
        _raises(ValueError, lambda: base._program(mfk.MarkerFkIKProgram, checkpoint=checkpoint,
                                                  learned=False), text)
    os.remove(path)
    _raises(ValueError, lambda: base._program(mfk.MarkerFkIKProgram, checkpoint=checkpoint,
                                              learned=False), "names no bundle")

    _, other = _export(bundle, "gvs_pushrod9_o1")
    assert "bundle_sha" not in other
    print("PASS the sidecar carries the bundle's sha; the program refuses any other or none")


def test_picker_finds_the_planted_best():
    bundle = _lively_bundle()
    robot_name = _names(bundle)[1]
    run = _temporary()
    os.makedirs(os.path.join(run, "checkpoints"))
    path = lambda step: os.path.join(run, "checkpoints", f"ikflow-checkpoint-step={step}.ckpt")
    for step, perturb in ((10, 0.05), (20, 0.0), (30, 0.1)):
        _checkpoint(path(step), robot_name, step, perturb)
    shutil.copyfile(path(30), os.path.join(run, "checkpoints", "last.ckpt"))
    saved, ikflow.config.DATASET_DIR = ikflow.config.DATASET_DIR, _temporary()
    try:
        with HiddenPrints():
            samples, poses = get_robot(robot_name).sample_joint_angles_and_poses(200)
            build_flow_dataset.write_dataset(robot_name, (samples, poses), (samples, poses), {})
        rows = pick_flow_checkpoint.pick(run, robot_name)
        assert pick_flow_checkpoint.main([run, "--bundle", bundle.directory]) == 20
    finally:
        ikflow.config.DATASET_DIR = saved
    assert [r[0] for r in rows] == [10, 20, 30] and min(rows, key=lambda r: r[1])[0] == 20, rows

    ## The same number as the library's loss with its noise switched off.
    import ikflow.training.lt_model as lt_model
    ckpt = torch.load(path(20), weights_only=False)
    parameters = ckpt["hyper_parameters"]["base_hparams"]
    solver = IKFlowSolver(parameters, get_robot(robot_name))
    solver.nn_model.load_state_dict({k[len("nn_model."):]: v for k, v in ckpt["state_dict"].items()})
    module = lt_model.IkfLitModel(solver, parameters, learning_rate=1e-4, checkpoint_every=1)
    noise = lt_model.get_softflow_noise
    lt_model.get_softflow_noise = lambda x, scale: (torch.zeros(len(x), 1), torch.zeros_like(x))
    try:
        with torch.no_grad():
            batch = (torch.tensor(samples, dtype=torch.float32), torch.tensor(poses, dtype=torch.float32))
            library = float(module.ml_loss_fn(batch)[0])
    finally:
        lt_model.get_softflow_noise = noise
    assert abs(library - rows[1][1]) < 1e-3 * max(1.0, abs(library)), (library, rows[1][1])
    print("PASS the picker: " + ", ".join(f"step {s} {n:.2f}" for s, n, _ in rows))


def _driver_with_an_exported_flow(task):
    bundle = base._bundle()
    checkpoint, sidecar = _export(bundle, _names(bundle)[0])
    _, run = base._drive(["--task", task, "--targets", "1", "--guesses", "1", "--wall-time", "3",
                          "--seed", "0", "--target-placement", "free", "--arms", "learned",
                          "--checkpoint", checkpoint, "--fk", "marker", "--bundle", bundle.directory],
                         f"test_mfk_flow_{os.getpid()}_{task}")
    meta, records = run["metadata"], run["records"]["learned"]
    assert meta["bundle_sha"] == bundle.sha and meta["chart_arch"]["nb_nodes"] == TINY["nb_nodes"]
    assert len(records) == 1 and "error" not in records[0], records
    program = base._program(mfk.MarkerFkIKProgramNumerical)
    assert np.abs(program.ConfigToPlantQ(records[0]["config"]) - np.asarray(records[0]["q"])).max() < 1e-5
    print(f"PASS {task}: the driver solved through an exported flow")


def test_driver_with_an_exported_flow_pose():
    _driver_with_an_exported_flow("pose")


def test_driver_with_an_exported_flow_mug():
    _driver_with_an_exported_flow("mug")


GROUPS = {
    "fast": [test_names_and_registration, test_forward_kinematics,
             test_self_collision_matches_the_exact_model, test_dataset_from_the_network,
             test_dataset_from_the_recording, test_sidecar_and_the_program,
             test_picker_finds_the_planted_best, test_driver_with_an_exported_flow_pose],
    "slow": [test_driver_with_an_exported_flow_mug],
}


def main():
    try:
        _tiers.run(GROUPS)
    finally:
        for directory in base._CLEANUP + _TEMPORARY:
            shutil.rmtree(directory, ignore_errors=True)
        if os.path.isdir(register.MODELS) and not os.listdir(register.MODELS):
            os.rmdir(register.MODELS)
    print("ALL PASS")


if __name__ == "__main__":
    sys.exit(main())
