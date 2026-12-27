"""A `jrl.robot.Robot` per forward-model bundle, so ikflow can train on and load a bundle's arm.

`src/gvs_arm/robot.py`'s shim with the bundle's network as the kinematics: the "joint angles" are the
normalized actuation inputs, and the base constructor is not called (there is no URDF). Each bundle
gets one subclass per name (`src/marker_fk/register.py`), carrying its directory and identity; the
weights are loaded, and the identity checked, when a robot is constructed.

A bundle has two names with the same kinematics, `<name>` and `<name>_rec`: ikflow keys its dataset
directory on the name, and the flow trained on the recorded pairs needs its own.
"""

import math

import numpy as np
import torch

from jrl.robot import Robot

from src.marker_fk.network import Bundle
from src.marker_fk.shape import quaternion_from_rotation

_CPU = "cpu"
SAMPLE_BATCH = 65536
RECORDING_SUFFIX = "_rec"


def RobotName(arm_name, sha):
    """The name of a bundle's robot: the arm's, with the forward model's identity."""
    return f"{arm_name}_{sha[:8]}"


class BundleKinematics:
    """The end-effector frame's `[x y z qw qx qy qz]` of a bundle's forward model."""

    def __init__(self, bundle):
        self.ndof = bundle.arm.num_inputs
        self._model = bundle.model(torch.float64, _CPU)

    def forward_kinematics(self, x, **_):
        with torch.no_grad():
            position, rotation, _ = self._model.network(x.detach().to(_CPU, torch.float64))
            pose = torch.cat([position, quaternion_from_rotation(rotation)], dim=-1)
        return pose.to(x.device, x.dtype)


class BundleRobot(Robot):
    """One bundle's arm, wearing jrl's interface."""

    #: Set on the per-bundle subclasses.
    name = directory = bundle_sha = num_inputs = None

    def __init__(self, verbose: bool = False):
        # Deliberately no `super().__init__`: it parses a URDF, which this robot does not have.
        self.bundle = Bundle(self.directory)
        if self.bundle.sha != self.bundle_sha:
            raise ValueError(f"{self.directory} now holds the model {self.bundle.sha[:8]}, not the "
                             f"{self.bundle_sha[:8]} that {type(self).name} was registered for")
        self._name = type(self).name
        self._ndof = self.bundle.arm.num_inputs
        self._actuated_joint_limits = [(-1.0, 1.0)] * self._ndof
        self._actuated_joint_names = [f"u{i}" for i in range(self._ndof)]
        self._actuated_joint_velocity_limits = [1.0] * self._ndof
        self._verbose = verbose
        self._kinematics = BundleKinematics(self.bundle)
        self._cpu_model = self.bundle.model(torch.float64, _CPU)
        self._sample_models = {}

    # -- identity ---------------------------------------------------------------

    @property
    def ndof(self):
        return self._ndof

    @property
    def actuated_joints_limits(self):
        return self._actuated_joint_limits

    @property
    def actuated_joint_names(self):
        return self._actuated_joint_names

    @property
    def actuated_joints_velocity_limits(self):
        return self._actuated_joint_velocity_limits

    @property
    def urdf_filepath(self):
        raise NotImplementedError(f"{self._name} has no URDF: its kinematics are the bundle's network")

    def __str__(self):
        return f"<BundleRobot {self._name}, {self._ndof} inputs>"

    __repr__ = __str__

    # -- sampling ---------------------------------------------------------------

    def sample_joint_angles(self, n: int, joint_limit_eps: float = 1e-6) -> np.ndarray:
        """Uniform over the actuation box, inset by `joint_limit_eps` as jrl does."""
        low, high = -1.0 + joint_limit_eps, 1.0 - joint_limit_eps
        return np.random.uniform(low, high, size=(n, self._ndof))

    def sample_joint_angles_and_poses(self, n: int, joint_limit_eps: float = 1e-6,
                                      only_non_self_colliding: bool = True,
                                      tqdm_enabled: bool = False,
                                      return_torch: bool = False):
        """Actuation draws (numpy's global stream) and the network's end-effector poses, batched on
        cuda when there is one; self-colliding draws are rejected."""
        from src.marker_fk.gvs_standin import SelfCollides

        device = "cuda" if torch.cuda.is_available() else _CPU
        if device not in self._sample_models:
            self._sample_models[device] = self.bundle.model(torch.float64, device)
        model = self._sample_models[device]
        progress = None
        if tqdm_enabled:
            from tqdm import tqdm
            progress = tqdm(total=n, desc=f"{self._name} samples")
        batch = max(1, min(n, SAMPLE_BATCH))
        configurations, poses = [], []
        remaining, rejected_in_a_row = n, 0
        while remaining > 0:
            draw = self.sample_joint_angles(batch, joint_limit_eps)
            with torch.no_grad():
                u = torch.as_tensor(draw, dtype=torch.float64, device=device)
                position, rotation, markers = model.network(u)
                pose = torch.cat([position, quaternion_from_rotation(rotation)], dim=-1)
                if only_non_self_colliding:
                    centres = model.shape.centres(position, rotation, markers)
                    keep = ~SelfCollides(self.bundle.arm, centres)
                    u, pose = u[keep], pose[keep]
            if u.shape[0] == 0:
                rejected_in_a_row += 1
                if rejected_in_a_row > 20:
                    raise RuntimeError(f"{self._name}: {20 * batch} consecutive draws all self-collide")
                continue
            rejected_in_a_row = 0
            configurations.append(u[:remaining].cpu().numpy())
            poses.append(pose[:remaining].cpu().numpy())
            remaining -= len(configurations[-1])
            if progress is not None:
                progress.update(len(configurations[-1]))
        if progress is not None:
            progress.close()
        samples = np.concatenate(configurations, axis=0)
        endpoints = np.concatenate(poses, axis=0)
        if return_torch:
            return (torch.as_tensor(samples, dtype=torch.float64, device=_CPU),
                    torch.as_tensor(endpoints, dtype=torch.float64, device=_CPU))
        return samples, endpoints

    # -- kinematics -------------------------------------------------------------

    def forward_kinematics(self, x, out_device=None, dtype=torch.float64,
                           return_quaternion: bool = True, return_full_joint_fk: bool = False,
                           return_full_link_fk: bool = False):
        """End-effector pose `[x, y, z, qw, qx, qy, qz]`, `w >= 0`, on the caller's device."""
        if return_full_joint_fk or return_full_link_fk or not return_quaternion:
            self._unsupported("that forward kinematics output", "the network gives one pose")
        device = x.device if isinstance(x, torch.Tensor) else _CPU
        array = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x, dtype=float),
                                                                       device=_CPU)
        single = array.ndim == 1
        pose = self._kinematics.forward_kinematics(array.to(_CPU, torch.float64).reshape(-1, self._ndof))
        pose = pose[0] if single else pose
        return pose.to(out_device if out_device is not None else device, dtype)

    def clamp_to_joint_limits(self, x):
        if isinstance(x, torch.Tensor):
            return torch.clamp(x, -1.0, 1.0)
        return np.clip(x, -1.0, 1.0)

    def config_self_collides(self, x, verbose: bool = False):
        """Do any two unfiltered collision spheres overlap? Batched; bool for one configuration."""
        from src.marker_fk.gvs_standin import SelfCollides

        device = x.device if isinstance(x, torch.Tensor) else _CPU
        u = torch.as_tensor(x.detach().cpu() if isinstance(x, torch.Tensor) else np.asarray(x),
                            dtype=torch.float64, device=_CPU)
        single = u.ndim == 1
        with torch.no_grad():
            centres = self._cpu_model.shape.centres(*self._cpu_model.network(u.reshape(-1, self._ndof)))
            collides = SelfCollides(self.bundle.arm, centres)
        return bool(collides[0]) if single else collides.to(device)

    # -- the paths this project never takes, failing loudly ----------------------

    def _unsupported(self, what, why):
        raise NotImplementedError(f"{self._name}: {what} is not implemented -- {why}")

    def inverse_kinematics_step_levenburg_marquardt(self, *args, **kwargs):
        self._unsupported("Levenberg-Marquardt IK refinement", "solving IK is what the Drake program does")

    def forward_kinematics_klampt(self, *args, **kwargs):
        self._unsupported("klampt forward kinematics", "there is no URDF for klampt to load")

    def _x_to_qs(self, *args, **kwargs):
        self._unsupported("the klampt configuration conversion", "there is no klampt model")

    def set_klampt_robot_config(self, *args, **kwargs):
        self._unsupported("setting a klampt configuration", "there is no klampt model")

    @property
    def klampt_world_model(self):
        self._unsupported("the klampt world model", "there is no URDF to load into one")

    def jacobian(self, *args, **kwargs):
        self._unsupported("jrl's task Jacobian", "the programs differentiate the network themselves")

    def self_collision_distances(self, *args, **kwargs):
        self._unsupported("jrl's capsule self-collision distances",
                          "this robot's collision geometry is spheres; use config_self_collides")


def LatentRadius(num_inputs):
    """The trust-region convention every robot here follows: `sqrt(width) + 1.5`."""
    return round(math.sqrt(num_inputs) + 1.5, 2)
