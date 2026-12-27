"""Fitting the marker-based forward model: fit.py, run_fits.py, report_fits.py, end to end on the CPU.

The recording is made up -- constant-curvature segments driven linearly by the inputs, seen by the
`plates_rings` markers -- so no simulator and no Drake are needed. It checks the plumbing and the
arithmetic of errors and margins, not how accurate a real fit is.

Tiers (tests/_tiers.py): `fast` only, on one CPU core.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(REPO)
sys.path.append(os.path.join(REPO, "scripts", "marker_fk"))

import _tiers  # noqa: E402
import fit as fitting  # noqa: E402
from src.marker_fk.gvs_standin import GRIPPER_CORNERS, Describe  # noqa: E402
from src.marker_fk.layout import fit_rigid  # noqa: E402
from src.marker_fk.network import Bundle, MakeNetwork  # noqa: E402

torch.set_default_device("cpu")
SCRIPTS = os.path.join(REPO, "scripts", "marker_fk")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
TINY = ["--n", "3000", "--layout", "plates", "--marker-noise-mm", "0.3", "--width", "32", "--depth", "2",
        "--steps", "600", "--batch", "256", "--lr", "3e-3", "--device", "cpu"]
_ROOT = tempfile.TemporaryDirectory()
DATA, FITS = os.path.join(_ROOT.name, "data"), os.path.join(_ROOT.name, "fits")


def _frames(u, stations, segment, arm):
    """Position and rotation at each arc length, one constant-curvature arc per three inputs."""
    n = len(u)
    azimuths = np.arange(3) * 2 * math.pi / 3
    R, p = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
    out, start = {}, 0.0
    for i in range(arm.num_inputs // 3):
        w = u[:, 3 * i:3 * i + 3]
        kx, ky = 2.0 * w @ np.cos(azimuths), 2.0 * w @ np.sin(azimuths)
        kappa = np.sqrt(kx ** 2 + ky ** 2) + 1e-9
        dx, dy = kx / kappa, ky / kappa
        K = np.zeros((n, 3, 3))
        K[:, 0, 2], K[:, 2, 0], K[:, 1, 2], K[:, 2, 1] = dx, -dx, dy, -dy

        def local(s):
            a = kappa * s
            turn = np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * K @ K
            move = np.stack([dx * (1 - np.cos(a)), dy * (1 - np.cos(a)), np.sin(a)], 1) / kappa[:, None]
            return R @ turn, p + np.einsum("nab,nb->na", R, move)

        for s in stations:
            if s not in out and s <= start + segment + 1e-9:
                out[s] = local(s - start)
        R, p = local(segment)
        start += segment
    return out


def _recording(rows, seed):
    arm = Describe("plates_rings")
    u = np.random.default_rng(seed).uniform(-1, 1, (rows, arm.num_inputs))
    stations = sorted([g.arclength for g in arm.groups] + list(arm.body_arclengths))
    at = _frames(u, stations, arm.length / (arm.num_inputs // 3), arm)
    markers = np.concatenate([at[g.arclength][1][:, None]
                              + np.einsum("nab,kb->nka", at[g.arclength][0], np.asarray(g.offsets))
                              for g in arm.groups], axis=1)
    return dict(actuation=u, markers=markers, tip_rotation=at[arm.groups[-1].arclength][0],
                tip_position=at[arm.groups[-1].arclength][1],
                centres=np.stack([at[s][1] for s in arm.body_arclengths], axis=1))


def _write_data():
    os.makedirs(DATA, exist_ok=True)
    for name, seed in (("train_fe0.npz", 0), ("train_fe0.5.npz", 2)):
        train = _recording(3000, seed)
        np.savez(os.path.join(DATA, name), actuation=train["actuation"].astype(np.float32),
                 markers=train["markers"].astype(np.float32))
    np.savez(os.path.join(DATA, "test.npz"), **_recording(2000, 1))
    with open(os.path.join(DATA, "meta.json"), "w") as f:
        json.dump(dict(seed=0), f)


def _args(*extra):
    return fitting.parse(["--data", DATA, "--out", "unused", "--n", "1000", "--layout", "plates", *extra])


def _file(name):
    with np.load(os.path.join(DATA, name)) as data:
        return data["actuation"], data["markers"].astype(float)


def _run(script, *args):
    return subprocess.run([sys.executable, "-u", os.path.join(SCRIPTS, script), *args], env=ENV,
                          capture_output=True, text=True, timeout=1800)


def test_the_recording_read_is_the_one_asked_for():
    _write_data()
    arm, recorded = Describe("plates"), Describe("plates_rings")
    for percent, name in (("0", "train_fe0.npz"), ("0.5", "train_fe0.5.npz")):
        u, markers = fitting.noisy_markers(_args("--force-error", percent), arm, recorded)
        want_u, all_markers = _file(name)
        want = fitting.SelectMarkers(all_markers, recorded, arm)
        assert np.array_equal(u, want_u[:1000]) and np.array_equal(markers, want[:1000])
    assert not np.array_equal(_file("train_fe0.npz")[0], _file("train_fe0.5.npz")[0])

    clean = fitting.noisy_markers(_args(), arm, recorded)[1]
    noisy = fitting.noisy_markers(_args("--marker-noise-mm", "0.3"), arm, recorded)[1]
    noise_mm = 1e3 * (noisy - clean)
    assert noise_mm.shape[1] == arm.num_markers
    spread = noise_mm.std(axis=0)                                 # every marker, tip group included
    assert np.abs(spread - 0.3).max() < 0.04 and np.abs(noise_mm.mean(axis=0)).max() < 0.05, spread
    _, position, rotation, body = fitting.load_recording(_args("--marker-noise-mm", "0.3"), arm, recorded)
    p, R = fit_rigid(arm.tip_group.offsets, noisy[:, arm.num_body_markers:])
    assert np.array_equal(position, p) and np.array_equal(rotation, R)
    assert np.array_equal(body, noisy[:, :arm.num_body_markers])

    subsets = [fitting.noisy_markers(_args("--subset", str(k), "--marker-noise-mm", "0.3"), arm, recorded)
               for k in range(3)]
    all_u = _file("train_fe0.npz")[0]
    for k, (u, _) in enumerate(subsets):
        assert np.array_equal(u, all_u[1000 * k:1000 * (k + 1)])
    assert len(np.unique(np.concatenate([u for u, _ in subsets]), axis=0)) == 3000
    noise = [m - fitting.SelectMarkers(_file("train_fe0.npz")[1], recorded, arm)[1000 * k:1000 * (k + 1)]
             for k, (_, m) in enumerate(subsets)]
    assert np.abs(noise[0] - noise[1]).max() > 1e-4
    assert not np.array_equal(fitting.split_rows(_args())[0], fitting.split_rows(_args("--subset", "1"))[0])
    try:
        fitting.noisy_markers(_args("--subset", "3"), arm, recorded)
    except SystemExit:
        pass
    else:
        raise AssertionError("a subset past the end of the recording must be refused")
    print("PASS force error picks its file, noise is on every marker, subsets are disjoint and reseeded")


def test_fit_bundle_and_margins():
    _write_data()
    out = os.path.join(FITS, "first")
    done = _run("fit.py", "--data", DATA, "--out", out, *TINY)
    assert done.returncode == 0, done.stderr
    print(done.stdout, end="")
    bundle = Bundle(out)
    info = bundle.info
    assert bundle.arm == Describe("plates")
    for key in ("ee_mm", "ee_deg", "fingertip_mm", "marker_mm", "body_worst_mm", "body_worst_layout_mm"):
        values = [info["errors"][key][q] for q in ("q50", "q90", "q95", "q99", "max")]
        assert np.isfinite(values).all() and values == sorted(values), (key, values)
    margins = info["margins"]
    assert len(margins["body"]) == len(bundle.arm.body_names) and np.isfinite(margins["body"]).all()
    assert np.isfinite([margins["tip"], *margins["coverage"].values()]).all()
    fit = info["fit"]
    assert (fit["n_train"], fit["n_val"]) == (2700, 300) and fit["args"]["steps"] == 600
    history = fit["history"]
    assert [r[0] for r in history] == [0, 500, 600] and fit["val_loss"] == min(r[2] for r in history)
    assert fit["val_loss"] < 0.2 * history[0][2], history

    with np.load(os.path.join(DATA, "test.npz")) as data:
        test = {k: data[k] for k in data.files}
    model = bundle.model()
    with torch.no_grad():
        p, R, m = model.network(torch.tensor(test["actuation"]))
        centres = model.shape.centres(p, R, m).numpy()
    p, R = p.numpy(), R.numpy()
    shape_error = np.linalg.norm(centres - test["centres"], axis=-1)
    moved = (p - test["tip_position"])[:, None] + np.einsum("nab,kb->nka", R - test["tip_rotation"],
        np.array(GRIPPER_CORNERS))
    gripper = np.linalg.norm(moved, axis=-1).max(axis=1)
    half = len(gripper) // 2
    body = np.quantile(shape_error[:half], 0.99, axis=0)
    tip = np.quantile(gripper[:half], 0.99)
    assert np.allclose(margins["body"], body, rtol=1e-9) and math.isclose(margins["tip"], tip, rel_tol=1e-9)
    inside, tip_inside = shape_error[half:] <= body, gripper[half:] <= tip
    want = dict(gripper=tip_inside.mean(), spheres=inside.mean(),
        all=(tip_inside & inside.all(axis=1)).mean())
    assert all(abs(margins["coverage"][k] - v) < 1e-9 for k, v in want.items()), (margins, want)
    assert margins["source"] == "simulator truth"
    per_sphere = 1e3 * np.quantile(shape_error, 0.99, axis=0)
    worst = info["errors"]["body_worst_mm"]
    assert worst["sphere"] == bundle.arm.body_names[int(np.argmax(per_sphere))]
    assert math.isclose(worst["q99"], per_sphere.max(), rel_tol=1e-9)

    args = fitting.parse(["--data", DATA, "--out", out, *TINY])
    recording = fitting.load_recording(args, bundle.arm, Describe("plates_rings"))
    held = fitting.split_rows(args)[0]
    u, position, rotation, seen = (np.asarray(a[held], dtype=float) for a in recording)
    with torch.no_grad():
        p, R, m = (v.numpy() for v in model.network(torch.tensor(u)))
    for key, values in (("ee_mm", 1e3 * np.linalg.norm(p - position, axis=-1)),
                        ("marker_mm", 1e3 * np.linalg.norm(m - seen, axis=-1))):
        got = info["held_out"][key]
        assert np.allclose([got["q50"], got["q99"]], np.quantile(values, [0.5, 0.99]), rtol=1e-9), key
    assert info["held_out"]["ee_deg"]["q50"] > 0
    print(f"PASS bundle loads, fields finite, val loss {history[0][2]:.3g} -> {fit['val_loss']:.3g}, "
          f"margins and coverage recompute from the bundle")


def test_rerun_is_a_no_op_and_changed_arguments_are_refused():
    out = os.path.join(FITS, "first")
    manifest = os.path.join(out, "bundle.json")
    before = (os.path.getmtime(manifest), Bundle(out).sha)
    again = _run("fit.py", "--data", DATA, "--out", out, *TINY)
    assert again.returncode == 0 and "nothing to do" in again.stdout, again.stderr
    other = _run("fit.py", "--data", DATA, "--out", out, *TINY, "--seed", "1")
    assert other.returncode != 0 and "REFUSING" in other.stderr and "seed" in other.stderr, other.stderr
    assert (os.path.getmtime(manifest), Bundle(out).sha) == before
    for extra in (["--subset", "1"], ["--force-error", "0.5"]):
        changed = _run("fit.py", "--data", DATA, "--out", out, *TINY, *extra)
        assert changed.returncode != 0 and "REFUSING" in changed.stderr, changed.stderr

    meta = os.path.join(DATA, "meta.json")
    with open(meta) as f:
        original = f.read()
    with open(meta, "w") as f:
        json.dump(dict(seed=1), f)
    stale = _run("fit.py", "--data", DATA, "--out", out, *TINY)
    assert stale.returncode != 0 and "meta_sha256" in stale.stderr, stale.stderr
    os.remove(meta)
    fresh = os.path.join(_ROOT.name, "unfinished")
    for target in (out, fresh):
        killed = _run("fit.py", "--data", DATA, "--out", target, *TINY)
        assert killed.returncode != 0 and "meta.json is missing" in killed.stderr, killed.stderr
    assert not os.path.exists(os.path.join(fresh, "bundle.json"))
    with open(meta, "w") as f:
        f.write(original)
    assert (os.path.getmtime(manifest), Bundle(out).sha) == before
    print("PASS a rerun does nothing; changed arguments or recording are refused, a missing meta.json stops")


def test_chained_network():
    """Fed the true steps from plate to plate it is the arm, and a fit of it goes through the same pipeline."""
    arm, recorded = Describe("plates"), Describe("plates_rings")
    data = _recording(50, 3)
    truth = [torch.tensor(v) for v in (
        data["tip_position"], data["tip_rotation"],
        fitting.SelectMarkers(data["markers"], recorded, arm)[:, :arm.num_body_markers])]
    network = MakeNetwork(arm, 8, 2, "chain").double()
    network.set_output_units(*truth)
    steps, turns = network.steps_of(*truth)
    raw = np.concatenate([(steps - network.step_mean.numpy()) / float(network.step_scale),
                          np.concatenate([turns[..., 0], turns[..., 1]], axis=-1) - network.six_mean.numpy()], axis=-1)

    class TrueSteps(torch.nn.Module):
        def forward(self, u):
            return torch.tensor(raw.reshape(len(u), -1))
    network.net = TrueSteps()
    outputs = network(torch.zeros(50, arm.num_inputs, dtype=torch.float64))
    worst = max(float((a - b).abs().max()) for a, b in zip(outputs, truth))
    assert worst < 1e-8, worst
    assert abs(float(((steps - steps.mean(axis=0)) / float(network.step_scale)).std()) - 1) < 1e-3

    out = os.path.join(_ROOT.name, "chain")
    done = _run("fit.py", "--data", DATA, "--out", out, *TINY, "--structure", "chain")
    assert done.returncode == 0, done.stderr
    print(done.stdout, end="")
    chain, plain = Bundle(out), Bundle(os.path.join(FITS, "first"))
    assert chain.info["architecture"] == dict(width=32, depth=2, structure="chain")
    assert plain.info["architecture"] == dict(width=32, depth=2)
    ## Same rows, same units: on this arm, whose segments are independent, chaining must help.
    assert chain.info["fit"]["val_loss"] < plain.info["fit"]["val_loss"]
    args = fitting.parse(["--data", DATA, "--out", out, *TINY])
    u, position, _, _ = (np.asarray(a[fitting.split_rows(args)[0]], dtype=float)
                         for a in fitting.load_recording(args, arm, recorded))
    with torch.no_grad():
        p = chain.model().network(torch.tensor(u))[0].numpy()
    assert math.isclose(np.median(1e3 * np.linalg.norm(p - position, axis=-1)),
                        chain.info["held_out"]["ee_mm"]["q50"], rel_tol=1e-9)

    ## A fit made before the option existed names no structure: it is a plain one.
    manifest = os.path.join(plain.directory, "bundle.json")
    with open(manifest) as f:
        original = f.read()
    info = json.loads(original)
    del info["fit"]["args"]["structure"]
    with open(manifest, "w") as f:
        json.dump(info, f)
    again = _run("fit.py", "--data", DATA, "--out", plain.directory, *TINY)
    other = _run("fit.py", "--data", DATA, "--out", plain.directory, *TINY, "--structure", "chain")
    with open(manifest, "w") as f:
        f.write(original)
    assert again.returncode == 0 and "nothing to do" in again.stdout, again.stderr
    assert other.returncode != 0 and "structure" in other.stderr, other.stderr
    print(f"PASS the chain composes to the arm within {worst:.0e} m; its fit saves, loads and beats the plain one's "
          f"validation loss, {chain.info['fit']['val_loss']:.3g} against {plain.info['fit']['val_loss']:.3g}")


def test_run_fits_and_report():
    listing = os.path.join(_ROOT.name, "list.txt")
    with open(listing, "w") as f:
        f.write("# comment\n\nbad --n 100 --layout nothing\n"
                "second --n 500 --layout plates_rings --force-error 0.5 --width 16 --depth 2 "
                "--steps 20 --batch 4096\n")
    run = _run("run_fits.py", listing, "--data", DATA, "--out-root", FITS, "--gpus", "cpu",
               "--per-gpu", "1")
    assert run.returncode != 0 and "1 of 2 fits failed: bad" in run.stderr, run.stdout + run.stderr
    assert os.path.exists(os.path.join(FITS, "bad.log")) and os.path.exists(os.path.join(FITS, "second.log"))
    second = Bundle(os.path.join(FITS, "second"))
    assert second.arm == Describe("plates_rings") and second.info["fit"]["args"]["device"] == "cpu"
    starts = [line.split()[1] for line in run.stdout.splitlines() if line.startswith("start ")]
    assert starts == ["second", "bad"], run.stdout                 # the larger N first
    assert any(line.startswith("done second (rc 0) after ") for line in run.stdout.splitlines())
    report = _run("report_fits.py", FITS, "--all")         # tiny networks, so none is the baseline recipe
    assert report.returncode == 0, report.stderr
    print(report.stdout, end="")
    rows = json.loads(_run("report_fits.py", FITS, "--all", "--json").stdout)
    assert sorted((r["n"], r["repeats"]) for r in rows) == [(500, 1), (3000, 1)]
    assert all(any(line.split()[:1] == [str(n)] for line in report.stdout.splitlines()) for n in (3000, 500))
    print("PASS run_fits times each fit, starts the largest first and finishes past a failing one")


def _fake_bundle(root, name, value, val_loss, subset, **changed):
    """A manifest alone, which is all the report reads. Every test-set number is `value` or near it."""
    os.makedirs(os.path.join(root, name))
    args = dict(fitting.RECIPE, layout="plates", marker_noise_mm=0.3, force_error=0.5, n=1000,
                subset=subset)
    args.update(changed)
    quantiles = dict(q50=value, q99=value + 1)
    info = dict(fit=dict(args=args, val_loss=val_loss, train_loss=val_loss / 2, best_step=1000 + subset),
                errors={k: quantiles for k in ("ee_deg", "fingertip_mm", "body_worst_mm",
                                               "body_worst_layout_mm")},
                margins=dict(tip=1e-3 * value, body=[1e-3 * value], coverage=dict(all=0.5)),
                held_out=dict(ee_mm=dict(q50=value)))
    with open(os.path.join(root, name, "bundle.json"), "w") as f:
        json.dump(info, f)


def test_report_merges_repeats_and_recipes_show_no_test_error():
    root = os.path.join(_ROOT.name, "fake")
    for k, value in enumerate((777.0, 999.0, 888.0)):
        _fake_bundle(root, f"base_k{k}", value, 0.02 + 0.01 * k, k)
        _fake_bundle(root, f"narrow_k{k}", value + 0.25, 0.01 + 0.01 * k, k, width=64)
    rows = json.loads(_run("report_fits.py", root, "--all", "--json").stdout)
    assert [(r["width"], r["repeats"]) for r in rows] == [(64, 3), (512, 3)]
    base = rows[1]
    assert base["fingertip_mm_median"] == 888.0 and base["fingertip_mm_median_range"] == [777.0, 999.0]
    assert base["fingertip_mm_99"] == 889.0 and base["fingertip_mm_99_range"] == [778.0, 1000.0]
    assert base["body_worst_mm_99_range"] == [778.0, 1000.0] and base["best_step"] == 1001
    text = _run("report_fits.py", root, "--all").stdout
    assert sum(line.split()[:2] == ["1000", "3"] for line in text.splitlines()) == 2, text
    assert "simulator truth" in text and "888.000 [777.00, 999.00]" in text, text

    ## By default the unchosen recipe's test errors stay out of sight, and the table says so.
    default = _run("report_fits.py", root).stdout
    assert sum(line.split()[:2] == ["1000", "3"] for line in default.splitlines()) == 1, default
    assert "888.000" in default and "888.250" not in default and "3 fits with other training" in default
    assert [r["width"] for r in json.loads(_run("report_fits.py", root, "--json").stdout)] == [512]

    printed = _run("report_fits.py", root, "--recipes")
    dumped = _run("report_fits.py", root, "--recipes", "--json")
    assert printed.returncode == 0 and dumped.returncode == 0, printed.stderr + dumped.stderr
    print(printed.stdout, end="")
    for out in (printed.stdout, dumped.stdout):
        assert not any(s in out for s in ("777", "778", "888", "889", "999", "1000.", "0.888")), out
    (group,) = json.loads(dumped.stdout)
    assert [(r["width"], r["baseline"]) for r in group] == [(64, False), (512, True)]
    assert math.isclose(group[1]["val_loss"], 0.03) and group[1]["val_loss_range"] == [0.02, 0.04]
    ## The two structures are separate curves, never one row or one comparison of recipes.
    both = os.path.join(_ROOT.name, "structures")
    _fake_bundle(both, "plain_k0", 10.0, 0.02, 0)
    _fake_bundle(both, "chain_k0", 5.0, 0.01, 0, structure="chain")
    rows = json.loads(_run("report_fits.py", both, "--json").stdout)
    assert [(r["structure"], r["fingertip_mm_median"]) for r in rows] == [("chain", 5.0), ("plain", 10.0)]
    assert "chain network, plates" in _run("report_fits.py", both).stdout
    assert "nothing to compare" in _run("report_fits.py", both, "--recipes").stdout

    assert set(group[0]) == {"structure", "layout", "marker_noise_mm", "force_error", "n", *fitting.RECIPE, "baseline",
                             "repeats", "subsets", "val_loss", "val_loss_range", "train_loss",
                             "best_step"}
    print("PASS repeats merge into one row with their median and range; test errors of an unchosen recipe "
          "appear neither by default nor under --recipes")


if __name__ == "__main__":
    _tiers.run({"fast": [
        test_the_recording_read_is_the_one_asked_for, test_fit_bundle_and_margins,
        test_rerun_is_a_no_op_and_changed_arguments_are_refused, test_chained_network, test_run_fits_and_report,
        test_report_merges_repeats_and_recipes_show_no_test_error]})
