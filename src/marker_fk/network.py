"""The forward network -- actuation to end-effector pose and marker positions -- and its bundle.

The network learns exactly what motion capture can measure: where the body markers go, and the pose of
the end-effector (fitted to its own marker group in the recording). `ForwardModel` puts the fixed shape
layer behind it, so one call takes actuation to the Drake position vector every constraint reads.

A BUNDLE is one trained forward model as a directory: `fk.npz` (weights, never a pickle) and
`bundle.json` (the arm description, the architecture, how it was fitted, its measured errors and the
margins derived from them). `Bundle.sha` identifies the whole model -- weights, arm description and
architecture, since all three decide its output: a flow trained on a bundle's samples only makes sense
with that same bundle, and compiled solver steps are keyed on it.
"""

import hashlib
import json
import os

import numpy as np
import torch

from src.marker_fk.layout import ArmDescription, fit_rigid
from src.marker_fk.shape import ShapeLayer, rotation_from_six
from src.weights_io import LoadStateDictNpz, StateDictToNumpy

WEIGHTS, MANIFEST = "fk.npz", "bundle.json"
STRUCTURES = ("plain", "chain")


def _mlp(num_inputs, width, depth, num_outputs):
    """SiLU, because the solvers differentiate the network and want it smooth."""
    layers, size = [], num_inputs
    for _ in range(depth):
        layers += [torch.nn.Linear(size, width), torch.nn.SiLU()]
        size = width
    return torch.nn.Sequential(*layers, torch.nn.Linear(size, num_outputs))


def _point_scale(tip_position, markers):
    """One length for all predicted points of a training set: their spread about their means."""
    points = torch.cat([tip_position.unsqueeze(1), markers], dim=1)
    return points.mean(dim=0), (points - points.mean(dim=0)).pow(2).mean().sqrt()


class ForwardNetwork(torch.nn.Module):
    """A smooth MLP: `u [B, num_inputs] -> (tip position [B, 3], tip rotation [B, 3, 3],
    body markers [B, K, 3])`, everything in the base frame."""

    structure = "plain"

    def __init__(self, num_inputs, num_markers, width=512, depth=4):
        super().__init__()
        self.num_inputs, self.num_markers = num_inputs, num_markers
        self.width, self.depth = width, depth
        self.net = _mlp(num_inputs, width, depth, 3 * (1 + num_markers) + 6)
        ## Output units: points are offsets from their training mean over one common length scale, so a
        ## millimetre costs the same everywhere; the rotation starts from the training mean's.
        self.register_buffer("point_mean", torch.zeros(1 + num_markers, 3))
        self.register_buffer("point_scale", torch.ones(()))
        self.register_buffer("six_mean", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def set_output_units(self, tip_position, tip_rotation, markers):
        """Read the output offsets and scale off a training set."""
        mean, scale = _point_scale(tip_position, markers)
        self.point_mean.copy_(mean)
        self.point_scale.copy_(scale)
        self.six_mean.copy_(torch.cat([tip_rotation[:, :, 0], tip_rotation[:, :, 1]], dim=1).mean(dim=0))

    def forward(self, u):
        raw = self.net(u)
        count = 3 * (1 + self.num_markers)
        points = self.point_mean + self.point_scale * raw[:, :count].reshape(-1, 1 + self.num_markers, 3)
        return points[:, 0], rotation_from_six(self.six_mean + raw[:, count:]), points[:, 1:]


class ChainNetwork(torch.nn.Module):
    """The same outputs through the arm's own chain: from ALL inputs, each marker plate's pose in the frame of
    the plate below it, multiplied up from the fixed base. A plate's markers move rigidly with it.

    It assumes the arm is a chain with a plate at the end of each segment, and nothing about what drives it.
    """

    structure = "chain"

    def __init__(self, arm, width=512, depth=4):
        super().__init__()
        self.num_inputs, self.num_markers = arm.num_inputs, arm.num_body_markers
        self.width, self.depth = width, depth
        self.plates = len(arm.groups)
        self._layouts = [np.asarray(g.offsets, dtype=float) for g in arm.body_groups]
        self.net = _mlp(arm.num_inputs, width, depth, 9 * self.plates)
        self.register_buffer("plate_of", torch.tensor(
            [g for g, layout in enumerate(self._layouts) for _ in layout], dtype=torch.long), persistent=False)
        self.register_buffer("offsets", torch.tensor(np.concatenate(self._layouts), dtype=torch.float32),
                             persistent=False)
        ## Output units, as in ForwardNetwork but of the steps from plate to plate. They start at a straight arm.
        knots = [0.0] + [g.arclength for g in arm.groups]
        rest = torch.zeros(self.plates, 3)
        rest[:, 2] = torch.tensor(np.diff(knots), dtype=torch.float32)
        self.register_buffer("step_mean", rest)
        self.register_buffer("step_scale", torch.ones(()))
        self.register_buffer("six_mean", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(self.plates, 1))
        self.register_buffer("point_scale", torch.ones(()))              # the loss's unit

    def steps_of(self, tip_position, tip_rotation, markers):
        """Each plate's pose in the frame of the one below it, `(steps [N, G, 3], turns [N, G, 3, 3])`, from a
        recording. Fitting plates to their markers is for setting units and for tests; never inside a solve."""
        tip_position, tip_rotation, markers = (np.asarray(t.detach().cpu(), dtype=float)
                                               for t in (tip_position, tip_rotation, markers))
        stops = np.cumsum([len(layout) for layout in self._layouts])
        poses = [fit_rigid(layout, markers[:, stop - len(layout):stop]) for layout, stop in zip(self._layouts, stops)]
        poses.append((tip_position, tip_rotation))
        below, steps, turns = (np.zeros(3), np.eye(3)), [], []
        for p, R in poses:
            steps.append(np.einsum("...ba,...b->...a", below[1], p - below[0]))
            turns.append(np.swapaxes(below[1], -1, -2) @ R)
            below = (p, R)
        return np.stack(steps, axis=1), np.stack(turns, axis=1)

    def set_output_units(self, tip_position, tip_rotation, markers):
        """Read the output offsets and scale off a training set."""
        steps, turns = self.steps_of(tip_position, tip_rotation, markers)
        self.step_mean.copy_(torch.as_tensor(steps.mean(axis=0)))
        self.step_scale.copy_(torch.as_tensor(np.sqrt(((steps - steps.mean(axis=0)) ** 2).mean())))
        self.six_mean.copy_(torch.as_tensor(np.concatenate([turns[..., 0], turns[..., 1]], axis=-1).mean(axis=0)))
        self.point_scale.copy_(_point_scale(tip_position, markers)[1])

    def forward(self, u):
        raw = self.net(u).reshape(-1, self.plates, 9)
        steps = self.step_mean + self.step_scale * raw[..., :3]
        turns = rotation_from_six(self.six_mean + raw[..., 3:])
        position, rotation = steps[:, 0], turns[:, 0]                    # the base is the base frame
        positions, rotations = [position], [rotation]
        for g in range(1, self.plates):
            position = position + (rotation @ steps[:, g].unsqueeze(-1)).squeeze(-1)
            rotation = rotation @ turns[:, g]
            positions.append(position)
            rotations.append(rotation)
        p, R = torch.stack(positions, dim=1)[:, self.plate_of], torch.stack(rotations, dim=1)[:, self.plate_of]
        return position, rotation, p + (R @ self.offsets.unsqueeze(-1)).squeeze(-1)


def MakeNetwork(arm, width=512, depth=4, structure="plain"):
    if structure == "plain":
        return ForwardNetwork(arm.num_inputs, arm.num_body_markers, width, depth)
    if structure == "chain":
        return ChainNetwork(arm, width, depth)
    raise ValueError(f"unknown network structure {structure!r}, not one of {', '.join(STRUCTURES)}")


class ForwardModel(torch.nn.Module):
    """Actuation -> Drake positions: the network, then the shape layer. Accepts `[n]` or `[B, n]`."""

    def __init__(self, network, arm):
        super().__init__()
        if (network.num_inputs, network.num_markers) != (arm.num_inputs, arm.num_body_markers):
            raise ValueError(f"the network is {network.num_inputs} inputs / {network.num_markers} markers; "
                             f"{arm.name} has {arm.num_inputs} / {arm.num_body_markers}")
        self.network, self.shape = network, ShapeLayer(arm)

    def forward(self, u):
        if u.dim() == 1:
            return self.shape(*self.network(u.unsqueeze(0)))[0]
        return self.shape(*self.network(u))


def _identity(weights, arm, architecture):
    text = json.dumps({"arm": arm, "architecture": architecture}, sort_keys=True)
    return hashlib.sha256(weights + text.encode()).hexdigest()


class Bundle:
    """A forward model on disk, loaded. `model(dtype, device)` gives a private frozen copy."""

    def __init__(self, directory):
        self.directory = os.path.abspath(directory)
        with open(os.path.join(self.directory, MANIFEST)) as f:
            self.info = json.load(f)
        weights = os.path.join(self.directory, WEIGHTS)
        with open(weights, "rb") as f:
            self.sha = _identity(f.read(), self.info["arm"], self.info["architecture"])
        if self.info["sha256"] != self.sha:
            raise ValueError(f"{self.directory}: the weights, arm description or architecture changed "
                             f"after this bundle was written")
        self.arm = ArmDescription.from_dict(self.info["arm"])
        self._state = LoadStateDictNpz(weights)

    @property
    def name(self):
        return os.path.basename(self.directory)

    def model(self, dtype=torch.float64, device="cpu"):
        arch = self.info["architecture"]
        network = MakeNetwork(self.arm, arch["width"], arch["depth"], arch.get("structure", "plain"))
        network.load_state_dict(self._state)
        model = ForwardModel(network, self.arm).to(dtype=dtype, device=device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model


def save_bundle(directory, network, arm, **info):
    """Write `fk.npz` and `bundle.json`; `info` is anything JSON (errors, margins, provenance)."""
    os.makedirs(directory, exist_ok=True)
    weights = os.path.join(directory, WEIGHTS)
    with open(weights, "wb") as f:
        np.savez(f, **StateDictToNumpy(network.state_dict()))
    description, architecture = arm.to_dict(), {"width": network.width, "depth": network.depth}
    if network.structure != "plain":                       # absent means plain, as in every earlier bundle
        architecture["structure"] = network.structure
    with open(weights, "rb") as f:
        sha = _identity(f.read(), description, architecture)
    manifest = dict(info, arm=description, architecture=architecture, sha256=sha)
    with open(os.path.join(directory, MANIFEST), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return Bundle(directory)
