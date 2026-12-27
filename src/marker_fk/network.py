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

from src.marker_fk.layout import ArmDescription
from src.marker_fk.shape import ShapeLayer, rotation_from_six
from src.weights_io import LoadStateDictNpz, StateDictToNumpy

WEIGHTS, MANIFEST = "fk.npz", "bundle.json"


class ForwardNetwork(torch.nn.Module):
    """A smooth MLP: `u [B, num_inputs] -> (tip position [B, 3], tip rotation [B, 3, 3],
    body markers [B, K, 3])`. SiLU, because the solvers differentiate it and want it smooth."""

    def __init__(self, num_inputs, num_markers, width=512, depth=4):
        super().__init__()
        self.num_inputs, self.num_markers = num_inputs, num_markers
        self.width, self.depth = width, depth
        layers, size = [], num_inputs
        for _ in range(depth):
            layers += [torch.nn.Linear(size, width), torch.nn.SiLU()]
            size = width
        layers.append(torch.nn.Linear(size, 3 * (1 + num_markers) + 6))
        self.net = torch.nn.Sequential(*layers)
        ## Output units: points are offsets from their training mean over one common length scale, so a
        ## millimetre costs the same everywhere; the rotation starts from the training mean's.
        self.register_buffer("point_mean", torch.zeros(1 + num_markers, 3))
        self.register_buffer("point_scale", torch.ones(()))
        self.register_buffer("six_mean", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def set_output_units(self, tip_position, tip_rotation, markers):
        """Read the output offsets and scale off a training set."""
        points = torch.cat([tip_position.unsqueeze(1), markers], dim=1)
        self.point_mean.copy_(points.mean(dim=0))
        self.point_scale.copy_((points - points.mean(dim=0)).pow(2).mean().sqrt())
        self.six_mean.copy_(torch.cat([tip_rotation[:, :, 0], tip_rotation[:, :, 1]], dim=1).mean(dim=0))

    def forward(self, u):
        raw = self.net(u)
        count = 3 * (1 + self.num_markers)
        points = self.point_mean + self.point_scale * raw[:, :count].reshape(-1, 1 + self.num_markers, 3)
        return points[:, 0], rotation_from_six(self.six_mean + raw[:, count:]), points[:, 1:]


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
        network = ForwardNetwork(self.arm.num_inputs, self.arm.num_body_markers,
                                 width=arch["width"], depth=arch["depth"])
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
    with open(weights, "rb") as f:
        sha = _identity(f.read(), description, architecture)
    manifest = dict(info, arm=description, architecture=architecture, sha256=sha)
    with open(os.path.join(directory, MANIFEST), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return Bundle(directory)
