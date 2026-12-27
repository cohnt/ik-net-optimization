"""The marker-based forward model's programs, driver and on-arm check.

The bundle is a throwaway: a small UNTRAINED network whose output offsets are read off a few
simulated samples, so its shapes are arm-like, in scenes written by the stand-in. It and every
result the driver runs write are removed again. The exact model appears only where an arm is
simulated (building the bundle, the exact driver's grid, `check_on_arm.py`).

Tiers (tests/_tiers.py): `fast` on one CPU core; `slow` adds the grasp task through the driver
with both arms, and the compiled Jacobian.
"""
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import _tiers  # noqa: E402
_tiers.jax_compilation_cache()                 # before src.gvs_arm imports jax
from ikflow.ikflow_solver import IKFlowSolver  # noqa: E402
from ikflow.model import IkflowModelParameters  # noqa: E402
from jrl.robot import Robot  # noqa: E402
from jrl.robots import get_robot  # noqa: E402
from pydrake.all import InitializeAutoDiff, RigidTransform, RollPitchYaw  # noqa: E402

import src.gvs_arm.model as exact_model  # noqa: E402
import src.marker_fk_program as mfk  # noqa: E402
import src.register_robots  # noqa: E402,F401
from scripts.gvs_arm import gvs_arm_benchmark as driver  # noqa: E402
from scripts.marker_fk import check_on_arm  # noqa: E402
from src.charts.loading import WrapChart  # noqa: E402
from src.flow_loading import LEGACY_GVS_ARCH  # noqa: E402
from src.generic_program import ProgramOptions  # noqa: E402
from src.gvs_arm.params import GetSpec, PRIMARY  # noqa: E402
from src.marker_fk import gvs_standin  # noqa: E402
from src.marker_fk.network import Bundle, MakeNetwork, save_bundle  # noqa: E402
from src.mobile_base.program import MobileBaseMixin  # noqa: E402
from src.utils import BuildEnv, HiddenPrints, Mug, RepoDir  # noqa: E402

torch.set_default_device("cpu")                # jrl.config moves the default at import
SPEC = GetSpec(PRIMARY)
HALF_TURN = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0)  # six-number form of a half-turn about the tip axis
_CACHE, _CLEANUP = {}, []


class _BundleRobot(Robot):
    """The least of jrl's Robot that ikflow needs to build and invert a flow on a bundle."""

    name = "marker_test_bundle"

    def __init__(self, bundle):
        self._kinematics = mfk.BundleKinematics(bundle)

    @property
    def ndof(self):
        return self._kinematics.ndof

    @property
    def actuated_joints_limits(self):
        return [(-1.0, 1.0)] * self.ndof

    def forward_kinematics(self, x, **kwargs):
        return self._kinematics.forward_kinematics(x)


def _make_bundle(six_mean=None, structure="plain"):
    arm = gvs_standin.Describe("plates")
    if "samples" not in _CACHE:
        ## Small actuations, so the mean shape is a nearly straight arm rather than a folded one.
        cfgs = np.random.default_rng(0).uniform(-0.3, 0.3, size=(64, arm.num_inputs))
        _CACHE["samples"] = gvs_standin.Simulator(arm)(cfgs)
    samples = _CACHE["samples"]
    tensor = lambda key: torch.tensor(samples[key][samples["ok"]], dtype=torch.float32)
    torch.manual_seed(0)
    network = MakeNetwork(arm, width=32, depth=2, structure=structure)
    network.set_output_units(tensor("tip_position"), tensor("tip_rotation"),
                             tensor("markers")[:, :arm.num_body_markers])
    with torch.no_grad():                      # keep the random part small beside those offsets
        network.net[-1].weight *= 0.1
        if six_mean is not None:               # exactly this rotation at zero actuation
            zero = torch.zeros(arm.num_inputs)
            network.six_mean.copy_(torch.tensor(six_mean) - network.net(zero)[-6:])
    os.makedirs(os.path.join(RepoDir(), "models", "marker_fk"), exist_ok=True)
    directory = tempfile.mkdtemp(prefix="test_", dir=os.path.join(RepoDir(), "models", "marker_fk"))
    _CLEANUP.append(directory)
    margins = np.full(len(arm.body_names), 0.004)
    scenes = dict(plain=gvs_standin.WriteScene(directory, "plain"),
                  margin=gvs_standin.WriteScene(directory, "margin", margins, 0.003))
    return save_bundle(directory, network, arm, scenes=scenes, errors={"tip_mm": None}, margins=None)


def _bundle():
    if "bundle" not in _CACHE:
        _CACHE["bundle"] = _make_bundle()
    return _CACHE["bundle"]


def _chain_bundle():
    if "chain" not in _CACHE:
        _CACHE["chain"] = _make_bundle(structure="chain")
    return _CACHE["chain"]


def _solver(bundle):
    key = ("solver", bundle.sha)
    if key not in _CACHE:
        parameters = IkflowModelParameters()
        parameters.__dict__.update(dict(LEGACY_GVS_ARCH[PRIMARY], nb_nodes=4))
        torch.manual_seed(0)
        _CACHE[key] = IKFlowSolver(parameters, _BundleRobot(bundle))
    return _CACHE[key]


def _diagram(bundle, scene="plain"):
    key = ("diagram", bundle.sha, scene)
    if key not in _CACHE:
        with HiddenPrints():
            _CACHE[key] = BuildEnv(meshcat=None, directives_file=os.path.join(
                bundle.directory, bundle.info["scenes"][scene]["scene"]))
    return _CACHE[key]


def _options(bundle, **kwargs):
    return ProgramOptions(joint_centering_cost=1e-4, correction_cost_weight=10.0,
                          latent_trust_region=SPEC.latent_radius,
                          collision_bound=bundle.info["scenes"]["plain"]["collision_bound"], **kwargs)


def _program(cls, bundle=None, options=None, learned=None, **kwargs):
    bundle = bundle or _bundle()
    learned = ("Numerical" not in cls.__name__) if learned is None else learned
    if learned:
        kwargs.setdefault("model", _solver(bundle))
    with HiddenPrints():
        return cls(_diagram(bundle), options or _options(bundle), bundle, **kwargs)


def _tip_pose(program, cfg):
    program.plant.SetPositions(program.plant_context, program.ConfigToPlantQ(cfg))
    X = program.frame_for_flow.CalcPoseInWorld(program.plant_context)
    return np.array([*X.translation(), *X.rotation().ToQuaternion().wxyz()])


def test_all_four_build():
    for cls in (mfk.MarkerFkIKProgram, mfk.MarkerFkMugProgram,
                mfk.MarkerFkIKProgramNumerical, mfk.MarkerFkMugProgramNumerical):
        program = _program(cls)
        with HiddenPrints():
            program.create_prog()
        assert isinstance(program.ik_solver, mfk.NoChart) == ("Numerical" in cls.__name__)
        assert program.frame.name() == ("between_fingers" if "Mug" in cls.__name__
                                        else gvs_standin.Describe().tip_frame_name)
        rows = [len(c) for c in program.constraints]
        assert rows == [3 if "Mug" in cls.__name__ else 6, 1, SPEC.ninputs], rows
        if "Mug" in cls.__name__:              # the grasp frame's offset, at a bent arm
            cfg = np.random.default_rng(7).uniform(-0.5, 0.5, size=SPEC.ninputs)
            program.plant.SetPositions(program.plant_context, program.ConfigToPlantQ(cfg))
            X_W_grasp = program.frame.CalcPoseInWorld(program.plant_context)
            gap = (X_W_grasp @ program.X_grasp_ee).GetAsMatrix4() - program.FlowPoseInWorld().GetAsMatrix4()
            assert np.abs(gap).max() < 1e-9, gap
            assert np.linalg.norm(program.X_grasp_ee.translation()) > 0.05
    for cls in (mfk.MarkerFkIKProgram, mfk.MarkerFkMugProgram):
        try:
            _program(cls, learned=False)
        except ValueError as error:
            assert "flow" in str(error)
        else:
            raise AssertionError(f"{cls.__name__} built without a flow")
    print("PASS all four programs build; joint space needs no flow and the learned ones refuse that")


def _check_gradients(cls, bundle, cfg, label):
    program = _program(cls, bundle)
    with HiddenPrints():
        program.create_prog(target_pose=_tip_pose(program, np.clip(cfg + 0.05, -1, 1)))
        program.SetStartFromQ(cfg)
    x0 = program.prog.GetInitialGuess(program.lumped_vars)
    assert np.abs(np.asarray(program.Config(x0), dtype=float) - cfg).max() < 1e-9
    analytic = np.array([row.derivatives() for row in
                         program.EvalAllConstraints(InitializeAutoDiff(x0).flatten())])
    step = 1e-6
    numeric = np.zeros_like(analytic)
    for i in range(len(x0)):
        bump = np.zeros(len(x0))
        bump[i] = step
        numeric[:, i] = (np.asarray(program.EvalAllConstraints(x0 + bump), dtype=float)
                         - np.asarray(program.EvalAllConstraints(x0 - bump), dtype=float)) / (2 * step)
    index, worsts = 0, []
    for name, count in {"IK": 6, "collision": 1, "limits": SPEC.ninputs}.items():
        rows = slice(index, index + count)
        worst = float(np.abs(analytic[rows] - numeric[rows]).max())
        scale = max(1.0, float(np.abs(analytic[rows]).max()))
        assert worst < 1e-6 * scale, f"{label}/{name}: gradient off by {worst:.3e} (scale {scale:.1e})"
        worsts.append(f"{name} {worst:.1e} (|J| {np.abs(analytic[rows]).max():.1e})")
        index += count
    print(f"PASS {label}: {index} rows x {len(x0)} variables; " + ", ".join(worsts))


def test_gradients_at_random_actuations():
    for cls, label in ((mfk.MarkerFkIKProgram, "learned"), (mfk.MarkerFkIKProgramNumerical, "joint space")):
        for seed in (1, 2):
            cfg = np.random.default_rng(seed).uniform(-0.9, 0.9, size=SPEC.ninputs)
            _check_gradients(cls, _bundle(), cfg, f"{label}, seed {seed}")
    _check_gradients(mfk.MarkerFkIKProgramNumerical, _chain_bundle(), cfg, "joint space, chained network")


def _half_turn_search(bundle, draws=200_000):
    """A random actuation whose end-effector is within 1 degree of a half-turn, or None.

    About half a degree off, not at it: the learned program conditions the flow on the quaternion
    with `w >= 0`, which changes sign AT a half-turn, and a difference step must not straddle that."""
    U = torch.tensor(np.random.default_rng(3).uniform(-1.0, 1.0, size=(draws, SPEC.ninputs)))
    with torch.no_grad():
        rotation = bundle.model(torch.float64, "cpu").network(U)[1]
    trace = rotation[:, 0, 0] + rotation[:, 1, 1] + rotation[:, 2, 2]
    angle = torch.rad2deg(torch.acos(torch.clamp((trace - 1) / 2, -1.0, 1.0)))
    best = int(torch.argmin(torch.abs(angle - 179.5)))
    return (U[best].numpy(), float(angle[best])) if 179.0 < angle[best] else None


def test_gradients_near_a_half_turn():
    bundle, found = _bundle(), _half_turn_search(_bundle())
    if found is None:
        print("note: the arm-like bundle reaches no half-turn; using one whose mean rotation is one")
        bundle = _make_bundle(six_mean=HALF_TURN)
        found = _half_turn_search(bundle)
    if found is None:
        print("note: no actuation within 1 degree of a half-turn found; SKIPPED")
        return
    cfg, angle = found
    program = _program(mfk.MarkerFkIKProgramNumerical, bundle)
    q = program.ConfigToPlantQ(cfg)
    tip = program.plant.GetBodyByName(bundle.arm.body_names[-1]).floating_positions_start()
    print(f"end-effector rotation {angle:.3f} deg, tip body quaternion w = {q[tip]:.4f}")
    for cls, label in ((mfk.MarkerFkIKProgram, "learned"), (mfk.MarkerFkIKProgramNumerical, "joint space")):
        _check_gradients(cls, bundle, cfg, f"{label}, near a half-turn")


def test_flow_frame_offset_is_identity():
    for cls in (mfk.MarkerFkIKProgramNumerical, mfk.MarkerFkIKProgram):
        program = _program(cls)
        offset = program.X_ee_flow.GetAsMatrix4()
        assert np.abs(offset - np.eye(4)).max() < 1e-9, offset
    print(f"PASS the flow-frame offset is the identity (spread {program.flow_frame_spread:.1e})")


def test_batched_program_matches_drake():
    from src.svgd.batched_program import BatchedProgram
    for cls, bundle in ((mfk.MarkerFkIKProgramNumerical, _bundle()), (mfk.MarkerFkMugProgramNumerical, _bundle()),
                        (mfk.MarkerFkIKProgramNumerical, _chain_bundle())):
        program = _program(cls, bundle)
        with HiddenPrints():
            program.create_prog()
            batched = BatchedProgram.from_program(program, device="cpu")
        X = np.random.default_rng(4).uniform(-0.9, 0.9, size=(4, SPEC.ninputs))
        with HiddenPrints():
            rows = batched.evaluate(torch.tensor(X)).drake_rows.detach().numpy()
        drake = np.stack([program.prog.EvalBinding(program.all_constraints, x) for x in X])
        worst = float(np.abs(rows - drake).max())
        assert worst < 1e-9, worst
        assert batched._config_map_key[0] == program.spec.name and bundle.sha[:8] in program.spec.name
        structure = bundle.info["architecture"].get("structure", "plain")
        print(f"PASS {cls.__name__}, {structure} network: BatchedProgram's rows match Drake's to {worst:.1e}")


def test_no_exact_model_in_a_solve():
    """Every road to the exact model raises; building, gradients and a solve must not notice."""
    def refuse(*args, **kwargs):
        raise AssertionError("the exact model was called")

    bundle = _bundle()
    _solver(bundle)
    saved = (exact_model.GetModel, exact_model.GvsArmModel.__init__, dict(exact_model._MODELS),
             gvs_standin.Simulator.__init__)
    exact_model.GetModel = exact_model.GvsArmModel.__init__ = gvs_standin.Simulator.__init__ = refuse
    exact_model._MODELS.clear()
    try:
        for cls in (mfk.MarkerFkIKProgram, mfk.MarkerFkIKProgramNumerical):
            with tempfile.TemporaryDirectory() as scratch:
                options = _options(bundle, max_wall_time=10.0, visualize=False,
                                   file_print_name=os.path.join(scratch, "ipopt.txt"))
                program = _program(cls, options=options)
                cfg = np.random.default_rng(5).uniform(-0.5, 0.5, size=SPEC.ninputs)
                with HiddenPrints():
                    program.create_prog(target_pose=_tip_pose(program, cfg))
                    program.SetStartFromQ(np.zeros(SPEC.ninputs))
                x0 = program.prog.GetInitialGuess(program.lumped_vars)
                program.EvalAllConstraints(x0)
                program.EvalAllConstraints(InitializeAutoDiff(x0).flatten())
                result = program.Solve()
                assert np.all(np.isfinite(result.GetSolution(program.lumped_vars)))
                assert program.eval_counts["map_jacobian"] > 0
                print(f"PASS {cls.__name__}: built, differentiated and solved "
                      f"({result.get_solution_result().name}) with the exact model unavailable")
    finally:
        (exact_model.GetModel, exact_model.GvsArmModel.__init__, models,
         gvs_standin.Simulator.__init__) = saved
        exact_model._MODELS.update(models)


def _drive(arguments, tag):
    """Run the benchmark driver in this process and return its summary's path and contents."""
    directory = os.path.join(RepoDir(), "results", PRIMARY, "benchmark", tag)
    _CLEANUP.append(directory)
    argv, sys.argv = sys.argv, ["gvs_arm_benchmark.py", *arguments, "--tag", tag]
    try:
        driver.main()
    finally:
        sys.argv = argv
    path = os.path.join(directory, "summary.json")
    with open(path) as f:
        return path, json.load(f)


def _grid_arguments(task):
    return ["--task", task, "--targets", "2", "--guesses", "1", "--wall-time", "5", "--seed", "0",
            "--target-placement", "free"]


def _round_trip(task, arms):
    """One marker run and the exact driver's run of the same grid; then the on-arm check."""
    bundle = _bundle()
    tag = f"test_mfk_{os.getpid()}_{task}"
    saved = mfk.LoadChart, sys.modules["src.gvs_arm_program"].LoadChart
    ## The clearance every program was built with, as opposed to what the metadata says.
    bounds, build = {}, mfk.MarkerFkIKProgram.__init__

    def recording_build(self, diagram, options, *args, **kwargs):
        build(self, diagram, options, *args, **kwargs)
        bounds.setdefault(type(self).__name__, set()).add(options.collision_bound)

    mfk.MarkerFkIKProgram.__init__ = recording_build
    ## No robot is registered for a bundle or a checkpoint trained for it: both loads are faked.
    mfk.LoadChart = lambda name, checkpoint: WrapChart(_solver(bundle))

    def untrained_exact_chart(name, checkpoint):
        parameters = IkflowModelParameters()
        parameters.__dict__.update(dict(LEGACY_GVS_ARCH[PRIMARY], nb_nodes=4))
        return WrapChart(IKFlowSolver(parameters, get_robot(PRIMARY)))

    sys.modules["src.gvs_arm_program"].LoadChart = untrained_exact_chart
    try:
        checkpoint = ["--checkpoint", "untrained.pkl"] if "learned" in arms else []
        path, run = _drive(_grid_arguments(task) + checkpoint
                           + ["--arms", arms, "--fk", "marker", "--bundle", bundle.directory,
                              "--scene-margins", "margin"], tag + "_marker")
        _, exact = _drive(_grid_arguments(task)
                          + ["--arms", "numerical", "--checkpoint", "untrained.pkl"], tag + "_exact")
    finally:
        mfk.LoadChart, sys.modules["src.gvs_arm_program"].LoadChart = saved
        mfk.MarkerFkIKProgram.__init__ = build
    meta = run["metadata"]
    assert set(map(tuple, bounds.values())) == {(meta["collision_bound"],)}, bounds
    assert sum("Numerical" in name for name in bounds) == 1, bounds
    assert meta["grid_hash"] == exact["metadata"]["grid_hash"], (meta["grid_hash"],
                                                                 exact["metadata"]["grid_hash"])
    assert meta["scene_fingerprint"] != exact["metadata"]["scene_fingerprint"]
    assert meta["exact_scene_fingerprint"] == exact["metadata"]["scene_fingerprint"]
    assert meta["bundle_sha"] == bundle.sha and meta["bundle_scene"] == "margin"
    assert meta["collision_bound"] == bundle.info["scenes"]["margin"]["collision_bound"]
    assert len(meta["target_configs"]) == 2
    assert all("config" not in r for r in exact["records"]["numerical"])
    program = _program(mfk.MarkerFkIKProgramNumerical)
    for name in arms.split(","):
        for record in run["records"][name]:
            assert "error" not in record, record["error"]
            worst = np.abs(program.ConfigToPlantQ(record["config"]) - np.asarray(record["q"])).max()
            assert worst < (1e-9 if name == "numerical" else 1e-5), (name, worst)
    print(f"PASS {task}: grid_hash {meta['grid_hash']} matches the exact driver's; every recorded "
          f"config reproduces its q")

    check_on_arm.check(path)
    with open(os.path.join(os.path.dirname(path), "on_arm.json")) as f:
        on_arm = json.load(f)
    assert len(on_arm["cells"]) == 2 * len(arms.split(","))
    ## Untrained solves fail, so the per-level statistics are printed as if every cell had solved.
    ## The target's own configuration must read as on target, clear of everything.
    at_target = [("x", dict(target=t, guess=0, feasible=True, config=meta["target_configs"][t]))
                 for t in range(2)]
    for entry in check_on_arm.check_cells((meta, at_target, 0)):
        draw = entry["levels"]["0"][0]
        keys = ("axis_mm", "height_mm") if task == "mug" else ("position_mm", "rotation_deg")
        assert max(abs(draw[k]) for k in keys) < 1e-3, draw
        closest = min(draw["distances_mm"], key=draw["distances_mm"].get)
        print(f"at target {entry['target']}: closest {draw['distances_mm'][closest]:.2f} mm, {draw['closest_pair']}")
        assert draw["distances_mm"][closest] > 0, draw
        assert closest == check_on_arm.pair_kind(*(check_on_arm.part_of(n, PRIMARY) for n in draw["closest_pair"]))
        ## The mug sits between the fingers: some finger is near it, within the 9.5 mm a centred one leaves.
        assert ("finger_mug" in draw["distances_mm"]) == (task == "mug")
        assert task != "mug" or 0 < draw["distances_mm"]["finger_mug"] < 9.6, draw
    lines = list(check_on_arm.summary_lines(task, [dict(c, feasible=True) for c in on_arm["cells"]]))
    assert len(lines) == 6 * len(arms.split(",")), lines
    print("\n".join(lines))
    model = exact_model.GetModel(SPEC)
    for cell in on_arm["cells"]:
        assert [len(cell["levels"][k]) for k in ("0", "0.1", "0.25", "0.5", "1")] == [1, 8, 8, 8, 8]
        draw = cell["levels"]["0"][0]
        pose = model.TipPose(cell["config"])
        sign = np.sign(np.dot(pose[3:], draw["ee_wxyz"]))
        assert np.abs(pose[:3] - draw["ee_position"]).max() < 1e-9
        assert np.abs(pose[3:] - sign * np.asarray(draw["ee_wxyz"])).max() < 1e-9
        assert draw["fingertip_shift_mm"] == 0.0 and len(draw["closest_pair"]) == 2
        assert ("axis_mm" if task == "mug" else "position_mm") in draw
    print(f"PASS {task}: check_on_arm's zero-error end-effector is the exact model's at each config")


def test_driver_round_trip_pose():
    _round_trip("pose", "numerical")


def test_driver_round_trip_mug_both_arms():
    _round_trip("mug", "learned,numerical")


def test_driver_compiles_without_a_flow():
    """`--compile` as the cluster's work lists pass it; in actuation space there is no flow to compile."""
    path, run = _drive(_grid_arguments("pose") + ["--arms", "numerical", "--fk", "marker", "--compile", "--bundle",
                                                 _bundle().directory], f"test_mfk_{os.getpid()}_compiled")
    records = run["records"]["numerical"]
    assert run["metadata"]["compiled"] and len(records) == 2 and not any("error" in r for r in records), records
    print("PASS the driver compiles the forward network and solves with no flow present")


def test_compiled_jacobian_matches_eager():
    cfg = torch.tensor(np.random.default_rng(6).uniform(-1, 1, size=SPEC.ninputs))
    for bundle in (_bundle(), _chain_bundle()):
        eager, compiled = mfk.ForwardJacobianGen(bundle), mfk.ForwardJacobianGen(bundle, compile_it=True)
        for a, b in zip(eager(cfg), compiled(cfg)):
            assert (a - b).abs().max() < 1e-12
        assert mfk.ForwardJacobianGen(bundle, compile_it=True) is compiled
    print("PASS the compiled forward Jacobian matches the eager one and is built once per bundle")


def test_centring_weight_reaches_joint_space():
    """`--set joint_centering_cost=X` used to be overwritten by joint space's own weight of 1, without a word."""
    from scripts.gvs_arm import gvs_arm_benchmark as driver
    from src.generic_program import ProgramOptions

    options = ProgramOptions(joint_centering_cost=1e-4)
    assert driver.numerical_arm_options(*driver.apply_overrides(options, [])).joint_centering_cost == 1.0
    changed, parsed = driver.apply_overrides(options, ["joint_centering_cost=1e-2", "svgd_lr=0.1"])
    assert driver.numerical_arm_options(changed, parsed).joint_centering_cost == 1e-2
    assert driver.numerical_arm_options(changed, parsed).svgd_lr == 0.1
    print("PASS the centring weight named on the command line reaches joint space")


def _grasp_starts(mug, anchor, seed=0):
    """What a grasp program knows of `mug` before its first step: the box of `c`, the native start of one cell, and
    AL-SVGD's native draws."""
    from src.svgd.solver import SvgdSolver
    options = _options(_bundle(), which_solver="svgd", svgd_dtype="float64", svgd_n=6, grasp_anchor=anchor)
    program = _program(mfk.MarkerFkMugProgram, options=options)
    with HiddenPrints():
        program.create_prog(target_mug=mug)
    program.SetNativeStart(None, np.random.default_rng([seed, 0, 0]))
    guess = program.prog.GetInitialGuess(program.lumped_vars)
    solver = SvgdSolver(program)
    with HiddenPrints():
        solver._build()
    swarm = solver._draw_native(6, solver._generator(seed))[0].cpu().numpy()
    return program, np.concatenate(program.c_box), guess, swarm


def test_mug_position_anchor():
    """The control `grasp_anchor = mug_position`: turning the mug about its centre, which turns the reachable grasp it was
    made from, must change nothing a solve starts from. Under the record's anchor it changes all of it."""
    centre = np.array([0.35, -0.2, 0.55])
    as_made = Mug(RigidTransform(RollPitchYaw(0.4, -0.7, 1.1), centre))
    turned = Mug(RigidTransform(RollPitchYaw(-1.0, 0.3, 2.5), centre))
    program, *mine = _grasp_starts(as_made, "mug_position")
    for a, b in zip(mine, _grasp_starts(turned, "mug_position")[1:]):
        assert np.abs(a - b).max() < 1e-12, "the control's start knows how the mug is turned"
    record, *record_mine = _grasp_starts(as_made, "generating_pose")
    for a, b in zip(record_mine, _grasp_starts(turned, "generating_pose")[1:]):
        assert np.abs(a - b).max() > 1e-2, "this test could not see a leak"

    box, guess, swarm = mine
    assert np.abs(box[:3] + box[6:9] - 2 * centre).max() < 1e-12 and np.allclose(box[6:9] - box[:3], 0.5)
    draws = np.vstack([guess[:6], swarm[:, :6]])
    turns = []
    for c in draws:                            # the grasp point sits on the mug's centre in every draw
        X_W_flow = RigidTransform(RollPitchYaw(c[3:]), c[:3])
        X_W_grasp = X_W_flow @ program.X_grasp_ee.inverse()
        assert np.abs(X_W_grasp.translation() - centre).max() < 1e-9
        turns.append(X_W_grasp.rotation().matrix())
    assert min(np.abs(a - b).max() for i, a in enumerate(turns) for b in turns[:i]) > 1e-2, "two draws alike"

    other_cell = _grasp_starts(as_made, "mug_position", seed=1)[2]
    assert np.abs(guess[3:6] - other_cell[3:6]).max() > 1e-2, "two cells start at one orientation"
    assert program.RobotSettings()["grasp_c_start"] is None and record.RobotSettings()["grasp_c_start"] is not None

    ## The rest of the start is the record's: the same latents, no correction, the record's own rule by default.
    w = program.ik_solver.network_width
    assert np.array_equal(guess[6:], record_mine[1][6:]) and np.array_equal(swarm[:, 6:], record_mine[2][:, 6:])
    assert np.count_nonzero(guess[6 + w:]) == 0
    assert ProgramOptions().grasp_anchor == "generating_pose"
    assert np.array_equal(record_mine[1][:6], record.GraspCStart())
    assert np.abs(record_mine[2][:, :6] - record.GraspCStart()).max() < 1e-12

    many = program.GraspCDraws(4000, np.random.default_rng(1))
    mean = np.mean([RollPitchYaw(c[3:]).ToRotationMatrix().matrix() for c in many], axis=0)
    assert np.abs(mean).max() < 0.05, mean     # uniform over all rotations: every entry averages to 0 (sd 0.009)
    ## A wrong name is refused, and so is a mobile base, whose own start reads how the mug is turned.
    mobile = SimpleNamespace(options=ProgramOptions(grasp_anchor="mug_position"))
    for error, call in ((ValueError, lambda: ProgramOptions(grasp_anchor="mug")),
                        (NotImplementedError, lambda: MobileBaseMixin.MugPositionOnly(mobile))):
        try:
            call()
        except error:
            continue
        raise AssertionError("accepted")
    print("PASS the mug-position control starts from the mug's position alone; the record's start is untouched")


GROUPS = {
    "fast": [test_centring_weight_reaches_joint_space, test_mug_position_anchor, test_all_four_build, test_flow_frame_offset_is_identity, test_gradients_at_random_actuations,
             test_gradients_near_a_half_turn, test_batched_program_matches_drake,
             test_no_exact_model_in_a_solve, test_driver_round_trip_pose],
    "slow": [test_driver_round_trip_mug_both_arms, test_driver_compiles_without_a_flow,
             test_compiled_jacobian_matches_eager],
}


def main():
    try:
        _tiers.run(GROUPS)
    finally:
        for directory in _CLEANUP:
            shutil.rmtree(directory, ignore_errors=True)
        parent = os.path.join(RepoDir(), "models", "marker_fk")
        if os.path.isdir(parent) and not os.listdir(parent):
            os.rmdir(parent)
    print("ALL PASS")


if __name__ == "__main__":
    sys.exit(main())
