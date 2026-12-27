"""The four programs of an arm known only through its marker-based forward model (a `Bundle`).

The soft PCS arm's programs with one thing swapped, as `src/gvs_arm_program.py` does: the map from
configuration (normalized actuation) to plant positions is the bundle's `ForwardModel` (network,
then the fixed shape layer). Variables, rows and costs are inherited. Nothing here knows or calls
any exact model of the arm.

The joint-space programs need no flow (`NoChart`). A solution is graded on the network that was
solved against; `scripts/marker_fk/check_on_arm.py` applies it to the (simulated) arm afterwards.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from src.charts.base import Chart
from src.charts.loading import LoadChart, WrapChart
from src.flow_loading import SidecarPath
from src.generic_program import ProgramOptions
from src.marker_fk.register import RegisterBundle
from src.marker_fk.robot import BundleKinematics, RobotName
from src.soft_arm_program import (SoftArmIKProgram, SoftArmIKProgramNumerical, SoftArmMugProgram,
                                  SoftArmMugProgramNumerical, _NumericalMixin)

_CPU = "cpu"
_COMPILED_JACOBIANS = {}


class NoChart(Chart):
    """Stands where a flow would on a program that never decodes: only `robot`'s FK is read,
    by `CalibrateFlowFrame`."""

    family = "none"

    def __init__(self, robot):
        self.robot = robot
        self.network_width = int(robot.ndof)
        self.nn_model = torch.nn.Identity()
        self.arch = {"family": "none"}
        self.arch_source = "NoChart"


def CheckFlowBundle(checkpoint, bundle):
    """A flow belongs to the forward model whose samples it was trained on: refuse any other."""
    sidecar, sha = SidecarPath(checkpoint), None
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            sha = json.load(f).get("bundle_sha")
    if sha != bundle.sha:
        found = "names no bundle" if sha is None else "names " + sha[:8]
        raise ValueError(f"{checkpoint}: its sidecar {found}, but the forward model is {bundle.sha[:8]}; "
                         f"export a flow trained on this bundle with scripts/training/export_ckpt_to_pkl.py")


def PlantSlotMap(plant, body_names):
    """`picks` with `plant_q = canonical_q[picks]`, the canonical order being `body_names`."""
    picks = np.full(plant.num_positions(), -1, dtype=np.int64)
    for index, name in enumerate(body_names):
        body = plant.GetBodyByName(name)
        if not body.is_floating_base_body():
            raise RuntimeError(f"{name} is not a floating body in this plant -- welded?")
        start = body.floating_positions_start()
        picks[start:start + 7] = np.arange(7 * index, 7 * index + 7)
    if (picks < 0).any():
        raise RuntimeError(f"{int((picks < 0).sum())} plant positions belong to no body of this arm")
    return picks


def ForwardJacobianGen(bundle, compile_it=False):
    """`cfg -> (d q / d cfg, q)` in the canonical body order: forward mode, float64, CPU."""
    model = bundle.model(torch.float64, _CPU)

    def forward(cfg):
        return model(cfg)

    generator = torch.func.jacfwd(forward)

    def with_value(cfg):
        return generator(cfg), forward(cfg)

    if not compile_it:
        return with_value
    key = bundle.sha
    if key not in _COMPILED_JACOBIANS:
        jacobian, value = torch.compile(generator), torch.compile(forward)

        def compiled_with_value(cfg):
            return jacobian(cfg), value(cfg)

        _COMPILED_JACOBIANS[key] = compiled_with_value
    return _COMPILED_JACOBIANS[key]


class MarkerFkIKProgram(SoftArmIKProgram):
    """Learned formulation, pose task: reach a 6-D pose with the end-effector frame."""

    #: `benchmark.run_grid` stores the returned configuration of these programs.
    RECORDS_CONFIG = True

    def __init__(self, diagram, options, bundle, model=None, checkpoint=None):
        ## Not `super().__init__`: the PCS constructor resolves a PCS spec by rung name.
        self.diagram = diagram
        self.plant = diagram.GetSubsystemByName("plant")
        self.autodiff_plant = self.plant.ToAutoDiffXd()
        self.diagram_context = diagram.CreateDefaultContext()
        self.plant_context = self.plant.GetMyContextFromRoot(self.diagram_context)
        self.autodiff_context = self.autodiff_plant.CreateDefaultContext()
        self.diagram.ForcedPublish(self.diagram_context)

        self.bundle = bundle
        arm = bundle.arm
        ## The name carries the bundle's identity: `BatchedProgram` keys compiled steps on it.
        self.spec = SimpleNamespace(
            name=RobotName(arm.name, bundle.sha), ninputs=arm.num_inputs, ndof=arm.num_inputs,
            num_plant_positions=arm.num_plant_positions, tip_frame_name=arm.tip_frame_name)
        self.frame = self.plant.GetFrameByName(arm.tip_frame_name)
        self.autodiff_frame = self.autodiff_plant.GetFrameByName(arm.tip_frame_name)
        self.num_pos = self.plant.num_positions()
        self.num_arm_dof = arm.num_inputs
        self.num_task_vars = 6
        if self.num_pos != arm.num_plant_positions:
            raise RuntimeError(f"the scene's plant has {self.num_pos} positions but the bundle's arm "
                               f"declares {arm.num_plant_positions}")

        learned = not isinstance(self, _NumericalMixin)
        if model is not None:
            self.ik_solver = WrapChart(model)
        elif checkpoint is not None:
            if os.path.exists(checkpoint):     # a missing file fails in the loader
                CheckFlowBundle(checkpoint, bundle)
            RegisterBundle(bundle.directory)
            self.ik_solver = LoadChart(self.spec.name, checkpoint)
        else:
            self.ik_solver = NoChart(BundleKinematics(bundle))
        if learned and isinstance(self.ik_solver, NoChart):
            raise ValueError(f"{type(self).__name__} is the learned formulation: pass a flow trained "
                             f"on this bundle's samples as `model` or `checkpoint`")

        self._plant_slots = self._BuildPlantSlotMap()
        self._model = bundle.model(torch.float64, _CPU)
        self._torch_models = {}
        self.fk_mode = "marker"
        self.fk_surrogate = None
        self.options = options
        self.ConfigureNetworkDtype()
        self.constraints = []
        self.config_jacobian = ForwardJacobianGen(
            bundle, compile_it=bool(getattr(options, "compile_flow_jacobian", False)))
        self.CalibrateFlowFrame()

    def _BuildPlantSlotMap(self):
        return PlantSlotMap(self.plant, self.bundle.arm.body_names)

    def ConfigToPlantQ(self, cfg):
        with torch.no_grad():
            canonical = self._model(torch.tensor(np.asarray(cfg, dtype=float), dtype=torch.float64,
                                                 device=_CPU))
        return canonical.numpy()[self._plant_slots]

    def ExactConfigToPlantQ(self, cfg):
        raise NotImplementedError(
            f"{type(self).__name__}: there is no exact forward model. The arm is known through "
            f"recordings only; scripts/marker_fk/check_on_arm.py checks solutions afterwards")

    def VerificationQ(self, q):
        """Graded on the network here, on the arm by `check_on_arm.py`."""
        return q

    def TorchConfigToPlantQ(self, dtype=torch.float64, device=_CPU):
        """`cfg [N, ninputs] -> q_plant [N, num_pos]` on `(dtype, device)`, for `BatchedProgram`."""
        key = (str(dtype), str(device))
        if key not in self._torch_models:
            self._torch_models[key] = self.bundle.model(dtype, device)
        model = self._torch_models[key]
        picks = torch.as_tensor(self._plant_slots, dtype=torch.long, device=device)

        def config_to_plant(cfg):
            return model(cfg)[:, picks]
        return config_to_plant


class MarkerFkMugProgram(MarkerFkIKProgram, SoftArmMugProgram):
    """Learned formulation, grasp task: the gripper on the mug's axis, orientation free."""

    def __init__(self, diagram, options, bundle, model=None, checkpoint=None):
        MarkerFkIKProgram.__init__(self, diagram, options, bundle, model, checkpoint)
        ## The flow conditions on the arm's tip; the grasp acts between the fingers.
        self.ee_frame = self.frame
        self.frame = self.plant.GetFrameByName("between_fingers")
        self.autodiff_frame = self.autodiff_plant.GetFrameByName("between_fingers")
        self.CalibrateFlowFrame()
        self.plant.SetPositions(self.plant_context,
                                self.ConfigToPlantQ(np.zeros(self.num_arm_dof)))
        X_W_flow = self.FlowPoseInWorld()
        X_W_grasp = self.frame.CalcPoseInWorld(self.plant_context)
        self.X_grasp_ee = X_W_grasp.inverse() @ X_W_flow


class MarkerFkIKProgramNumerical(_NumericalMixin, MarkerFkIKProgram):
    create_prog = SoftArmIKProgramNumerical.create_prog


class MarkerFkMugProgramNumerical(_NumericalMixin, MarkerFkMugProgram):
    create_prog = SoftArmMugProgramNumerical.create_prog
