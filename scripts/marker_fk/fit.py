"""Fit one marker-based forward network to N recorded samples and measure it against clean truth.

Training sees only what a real recording would hold: commanded actuation and noisy markers, with the
end-effector pose fitted to its own marker group. `test.npz` is the simulator's clean truth and is read
only to measure. `held_out` in the bundle is what hardware could measure about the same network.

    python scripts/marker_fk/fit.py --data DIR --out DIR --n 10000 --layout plates
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.append(REPO)

from src.marker_fk.gvs_standin import (FINGERTIP, GRIPPER_CORNERS, LAYOUTS, Describe,  # noqa: E402
                                       SelectMarkers)
from src.marker_fk.layout import fit_rigid  # noqa: E402
from src.marker_fk.network import MANIFEST, STRUCTURES, WEIGHTS, MakeNetwork, save_bundle  # noqa: E402
from src.marker_fk.shape import ShapeLayer  # noqa: E402

RECORDED = "plates_rings"                  # the layout every recording holds
ROTATION_LEVER = 0.1                       # metres: the fingertip, so rotation counts by what it moves there
VALIDATE_EVERY = 500
CHUNK = 5000
QUANTILES = (("q50", 0.5), ("q90", 0.9), ("q95", 0.95), ("q99", 0.99))
#: The curve's training settings, the baseline every other recipe is compared with.
RECIPE = dict(width=512, depth=4, steps=60000, batch=4096, lr=1e-3, weight_decay=1e-6, seed=0)
#: Arguments added after the first fits, with what those fits did.
ADDED = dict(structure="plain", hold_out_block=1, input="actuation")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--layout", choices=LAYOUTS, required=True)
    ap.add_argument("--marker-noise-mm", type=float, default=0.0)
    ap.add_argument("--force-error", type=float, default=0.0, help="percent; selects train_fe<p>.npz")
    ap.add_argument("--subset", type=int, default=0, help="train on rows [K N, (K+1) N): repeat K")
    ap.add_argument("--structure", choices=STRUCTURES, default=ADDED["structure"],
                    help="plain: every output in the base frame; chain: each plate relative to the one below it")
    ap.add_argument("--input", default=ADDED["input"], help="the recording's array to learn from: a lagging arm's has corrected ones (make_walk.py --lag)")
    ap.add_argument("--hold-out-block", type=int, default=ADDED["hold_out_block"],
                    help="hold out runs of so many consecutive rows: on a path neighbours are nearly the same pose, and single rows "
                         "held out between them would not test anything")
    for name, value in RECIPE.items():
        ap.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def commit():
    try:
        with open(os.path.join(REPO, ".staged-commit")) as f:
            return f.read().strip()
    except OSError:
        pass
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def repeat_seed(args, stream):
    """Everything random in a fit follows `(--seed, --subset)`, so subsets repeat the whole experiment."""
    return int(np.random.SeedSequence([args.seed, args.subset, stream]).generate_state(1)[0])


def noisy_markers(args, arm, recorded):
    """Rows `[K N, (K+1) N)` of the recording as capture would give them: actuation and every marker."""
    path = os.path.join(args.data, f"train_fe{args.force_error:g}.npz")
    with np.load(path) as data:
        actuation, markers = data[getattr(args, "input", ADDED["input"])], data["markers"]
    first, stop = args.subset * args.n, (args.subset + 1) * args.n
    if args.subset < 0 or actuation.shape[0] < stop:
        raise SystemExit(f"{path} has {actuation.shape[0]} rows; --n {args.n} --subset {args.subset} "
                         f"needs rows {first} to {stop}")
    if actuation.shape[1] != arm.num_inputs or markers.shape[1] != recorded.num_markers:
        raise SystemExit(f"{path}: {actuation.shape[1]} inputs / {markers.shape[1]} markers, expected "
                         f"{arm.num_inputs} / {recorded.num_markers}")
    actuation, markers = actuation[first:stop], np.asarray(markers[first:stop], dtype=float)
    ## Noise is drawn over the recorded layout, so both layouts see the same noise on shared markers.
    rng = np.random.default_rng(repeat_seed(args, 0))
    markers = markers + 1e-3 * args.marker_noise_mm * rng.standard_normal(markers.shape)
    return actuation, SelectMarkers(markers, recorded, arm)


def load_recording(args, arm, recorded):
    """Actuation, end-effector pose fitted to its noisy markers, and the noisy body markers."""
    actuation, markers = noisy_markers(args, arm, recorded)
    body = arm.num_body_markers
    position, rotation = fit_rigid(arm.tip_group.offsets, markers[:, body:])
    return actuation, position, rotation, markers[:, :body]


def split_rows(args):
    """`(validation, training)` row indices: a random tenth and the rest, in blocks of `--hold-out-block` consecutive rows."""
    block = getattr(args, "hold_out_block", ADDED["hold_out_block"])         # a bundle fitted before this existed has none
    order = np.random.default_rng(repeat_seed(args, 1)).permutation(-(-args.n // block))
    n_val = max(1, len(order) // 10)
    rows = lambda blocks: (blocks[:, None] * block + np.arange(block)).ravel()  # noqa: E731
    return tuple(r[r < args.n] for r in (rows(order[:n_val]), rows(order[n_val:])))


def loss_function(network, u, position, rotation, markers):
    p, R, m = network(u)
    body = (m - markers).pow(2).sum(dim=-1).mean()
    tip = (p - position).pow(2).sum(dim=-1).mean()
    turn = ROTATION_LEVER ** 2 * (R - rotation).pow(2).sum(dim=(-1, -2)).mean() / 2
    return (body + tip + turn) / network.point_scale ** 2


@torch.no_grad()
def full_loss(network, data):
    total = sum(loss_function(network, *(t[i:i + CHUNK] for t in data)) * len(data[0][i:i + CHUNK])
                for i in range(0, len(data[0]), CHUNK))
    return float(total) / len(data[0])


def train(args, arm, recording, device):
    held, kept = split_rows(args)
    n_val = len(held)
    tensors = [torch.tensor(a, dtype=torch.float32, device=device) for a in recording]
    val = [t[torch.tensor(held, device=device)] for t in tensors]
    fit = [t[torch.tensor(kept, device=device)] for t in tensors]
    n_train = len(fit[0])
    batch = min(args.batch, n_train)

    torch.manual_seed(repeat_seed(args, 2))
    network = MakeNetwork(arm, args.width, args.depth, args.structure)
    network.to(device=device, dtype=torch.float32)
    network.set_output_units(*fit[1:])
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=0.0)
    generator = torch.Generator(device=device).manual_seed(repeat_seed(args, 3))
    probe = [t[:n_val] for t in fit]                 # the training loss reported beside validation

    history, best, best_state = [], None, None

    def validate(step):
        nonlocal best, best_state
        record = (step, full_loss(network, probe), full_loss(network, val))
        history.append(record)
        if best is None or record[2] < best[2]:
            best, best_state = record, {k: v.clone() for k, v in network.state_dict().items()}

    validate(0)
    for step in range(1, args.steps + 1):
        if batch == n_train:
            minibatch = fit
        else:
            index = torch.randint(n_train, (batch,), generator=generator, device=device)
            minibatch = [t[index] for t in fit]
        optimizer.zero_grad(set_to_none=True)
        loss_function(network, *minibatch).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % VALIDATE_EVERY == 0 or step == args.steps:
            validate(step)
    network.load_state_dict(best_state)
    return network.cpu(), dict(best_step=best[0], train_loss=best[1], val_loss=best[2],
                               history=[list(r) for r in history], n_train=n_train, n_val=n_val)


def quantiles(values):
    return dict({k: float(np.quantile(values, q)) for k, q in QUANTILES}, max=float(values.max()))


def norm(a):
    return np.linalg.norm(a, axis=-1)


def angle_deg(R, true_R):
    chord = np.linalg.norm(R - true_R, axis=(1, 2))              # well conditioned at small angles
    return np.degrees(2 * np.arcsin(np.clip(chord / (2 * math.sqrt(2)), 0, 1)))


def worst_sphere(error_mm, names):
    """The quantiles of the sphere whose 0.99 quantile is largest; pooling would hide it."""
    i = int(np.argmax(np.quantile(error_mm, 0.99, axis=0)))
    return dict(quantiles(error_mm[:, i]), sphere=names[i])


def measure(args, arm, recorded, recording, network, device):
    """`(errors, margins, held_out)` in float64: the first two against the clean test truth, the last
    against the noisy validation rows."""
    with np.load(os.path.join(args.data, "test.npz")) as data:
        test = {k: np.asarray(data[k], dtype=float)
                for k in ("actuation", "markers", "tip_position", "tip_rotation", "centres")}
    markers = SelectMarkers(test["markers"], recorded, arm)[:, :arm.num_body_markers]
    exact = MakeNetwork(arm, args.width, args.depth, args.structure)
    exact.load_state_dict(network.state_dict())
    exact.to(device=device, dtype=torch.float64).eval()
    shape = ShapeLayer(arm).to(device=device, dtype=torch.float64)

    def tensor(a):
        return torch.tensor(a, dtype=torch.float64, device=device)

    def predict(u):
        with torch.no_grad():
            outputs = [exact(tensor(u[i:i + CHUNK])) for i in range(0, len(u), CHUNK)]
        return [torch.cat(v) for v in zip(*outputs)]

    def centres_of(*pose_and_markers):
        with torch.no_grad():
            return np.concatenate([shape.centres(*(t[i:i + CHUNK] for t in pose_and_markers)).cpu().numpy()
                                   for i in range(0, len(pose_and_markers[0]), CHUNK)])

    outputs = predict(test["actuation"])
    centres = centres_of(*outputs)
    layout_centres = centres_of(*(tensor(a) for a in (test["tip_position"], test["tip_rotation"], markers)))
    p, R, m = (v.cpu().numpy() for v in outputs)
    true_p, true_R = test["tip_position"], test["tip_rotation"]
    shape_error = norm(centres - test["centres"])
    errors = dict(
        ee_mm=quantiles(1e3 * norm(p - true_p)),
        ee_deg=quantiles(angle_deg(R, true_R)),
        fingertip_mm=quantiles(1e3 * norm(p - true_p + FINGERTIP * (R - true_R)[:, :, 2])),
        marker_mm=quantiles(1e3 * norm(m - markers)),
        body_worst_mm=worst_sphere(1e3 * shape_error, arm.body_names),
        body_worst_layout_mm=worst_sphere(1e3 * norm(layout_centres - test["centres"]), arm.body_names))

    points = np.asarray(GRIPPER_CORNERS)
    gripper = norm((p - true_p)[:, None] + np.einsum("nab,kb->nka", R - true_R, points)).max(axis=1)
    half = len(gripper) // 2
    body = np.quantile(shape_error[:half], 0.99, axis=0)
    tip = float(np.quantile(gripper[:half], 0.99))
    inside, tip_inside = shape_error[half:] <= body, gripper[half:] <= tip
    coverage = dict(gripper=float(tip_inside.mean()), spheres=float(inside.mean(axis=0).mean()),
                    all=float((tip_inside & inside.all(axis=1)).mean()))
    margins = dict(body=[float(v) for v in body], tip=tip, coverage=coverage, source="simulator truth")

    held, _ = split_rows(args)
    u, position, rotation, seen = (np.asarray(a[held], dtype=float) for a in recording)
    p, R, m = (v.cpu().numpy() for v in predict(u))
    held_out = {key: {k: float(np.quantile(v, q)) for k, q in (("q50", 0.5), ("q99", 0.99))}
                for key, v in (("ee_mm", 1e3 * norm(p - position)), ("ee_deg", angle_deg(R, rotation)),
                               ("marker_mm", 1e3 * norm(m - seen)))}
    return errors, margins, held_out


def main(argv=None):
    args = parse(argv)
    args.data, args.out = os.path.abspath(args.data), os.path.abspath(args.out)
    meta = os.path.join(args.data, "meta.json")
    if not os.path.isfile(meta):
        raise SystemExit(f"{meta} is missing: the data job writes it last, so the recording is unfinished")
    with open(meta, "rb") as f:
        meta_sha = hashlib.sha256(f.read()).hexdigest()
    identity = dict({k: v for k, v in vars(args).items() if k != "out"}, meta_sha256=meta_sha)
    manifest = os.path.join(args.out, MANIFEST)
    if os.path.exists(manifest):
        with open(manifest) as f:
            done = json.load(f)["fit"]
        done = dict(ADDED, **{k: v for k, v in done["args"].items() if k != "out"},
                    meta_sha256=done.get("meta_sha256"))
        differ = sorted(k for k in set(done) | set(identity) if done.get(k) != identity.get(k))
        if differ:
            raise SystemExit(f"REFUSING: {args.out} holds a fit with different arguments: "
                             + ", ".join(f"{k} = {done.get(k)!r}, not {identity.get(k)!r}" for k in differ))
        print(f"{args.out}: already fitted with these arguments, nothing to do")
        return

    start = time.time()
    device = torch.device(args.device)
    arm, recorded = Describe(args.layout), Describe(RECORDED)
    recording = load_recording(args, arm, recorded)
    network, record = train(args, arm, recording, device)
    errors, margins, held_out = measure(args, arm, recorded, recording, network, device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    fit = dict(record, args=vars(args), seconds=time.time() - start, torch=torch.__version__,
               device=name, commit=commit(), meta_sha256=meta_sha)

    ## The manifest moves into place last: its presence is what marks a fit as finished.
    os.makedirs(args.out, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as staging:
        save_bundle(staging, network, arm, errors=errors, margins=margins, held_out=held_out, fit=fit)
        for file in (WEIGHTS, MANIFEST):
            os.replace(os.path.join(staging, file), os.path.join(args.out, file))

    print(f"{args.out}: {args.structure}, {args.layout}, N={args.n} ({record['n_train']}/{record['n_val']}), subset "
          f"{args.subset}, marker noise {args.marker_noise_mm:g} mm, force error {args.force_error:g}%")
    print(f"  best step {record['best_step']}, loss train {record['train_loss']:.3g} / val "
          f"{record['val_loss']:.3g}, {fit['seconds']:.0f} s on {name}")
    for key, value in errors.items():
        print(f"  {key:20s} median {value['q50']:8.3f}  99% {value['q99']:8.3f}  max {value['max']:8.3f}"
              f"  {value.get('sphere', '')}")
    print("  held out (noisy labels): " + ", ".join(
        f"{k} {v['q50']:.3f} / {v['q99']:.3f}" for k, v in held_out.items()))
    print(f"  margins: gripper {1e3 * margins['tip']:.2f} mm, largest sphere "
          f"{1e3 * max(margins['body']):.2f} mm; coverage "
          + ", ".join(f"{k} {v:.4f}" for k, v in margins["coverage"].items()))


if __name__ == "__main__":
    main()
