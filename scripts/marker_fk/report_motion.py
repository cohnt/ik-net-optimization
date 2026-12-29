"""Recordings made in motion against settled ones: how accurate a network each gives, and how long each takes in settling times.

    python scripts/marker_fk/report_motion.py --fits results/marker_fk/fits --walks results/marker_fk/walks --settled results/marker_fk/data/test.npz

**Accuracy.** Fits are named `recipe_<kind>_{L|n}<size>_wd<weight decay>_k<recording>` (or without `recipe_`). For each kind and size the weight decay is the
one with the lowest validation loss on recording 0, which a real recording has too; the errors are against the simulator's 20,000 test poses.

**Time.** The arm is taken to follow its command with one lag: x' = (command - x) / tau. Its settling time T is when a step has come within 2%, T = tau ln 50.
Every sample is to be right within e millimetres at the fingertip:
- settled poses: after a step of D the error is D exp(-t / tau), so a pose takes tau ln(D / e); the command itself is taken to jump;
- in motion: the shape trails the command by speed times tau, so the speed may be e / tau and a path of S millimetres takes S tau / e.
Nothing is corrected for the lag, and that its error changes sign with the direction of travel is not counted either: this is what it takes for every SAMPLE to be right.

**Speed.** What the network needs is less, and is measured: recordings by an arm that trails its command by a path length of `lag` (`lag<l>_<kind>_L<length>_<input>_k<k>`), and settled
poses recorded `wait` settling times after each jump (`wait<w>_settled_n<N>_<input>_k<k>`), learned from the command (`actuation`) or from the command passed through a lag that is judged
right or a fifth too short (`corrected_1`, `corrected_0.8`). At constant speed a path of L takes L / (lag ln 50) settling times.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

SETTLED_WITHIN = 0.02
TAUS = np.log(1.0 / SETTLED_WITHIN)                             # lags in one settling time
KINDS = ("settled", "walk", "faces", "even")                    # `even`: faces of every dimension get the same share of the boundary's time
NAME = re.compile(r"(?:recipe_)?(settled|walk|faces|even)_[Ln](\d+)_wd([\d.e-]+)_k(\d+)$")
LAGGING = re.compile(r"(lag|wait)([\d.]+)_(settled|walk|faces)_[Ln](\d+)_(actuation|corrected_[\d.]+)_k(\d+)$")
SCAN = re.compile(r"scan_([\w.]+_[Ln]\d+)_([\d.]+?)(?:_noise([\d.]+))?$")            # one short fit per judged lag
NOISY = re.compile(r"lag([\d.]+)_(walk|faces)_(fresh|slow)_L(\d+)_corrected_([\d.]+)_wd([\d.]+)_k(\d+)$")        # recorded with noise and scatter
SCATTER = {"fresh": "a new error at every sample", "slow": "an error that changes along the path"}
ERRORS_MM = (0.3, 1.0, 3.0, 6.0)


def settling_times_settled(steps_mm, error_mm):
    """Settling times to visit poses whose fingertips are `steps_mm` apart and wait at each until it is right within `error_mm`."""
    return float(np.maximum(np.log(np.asarray(steps_mm) / error_mm), 0.0).sum() / TAUS)


def settling_times_moving(travel_mm, error_mm):
    """Settling times to move the fingertip along `travel_mm` while it trails its command by `error_mm`."""
    return travel_mm / error_mm / TAUS


def read_fits(directory):
    """`{(kind, size): {weight decay: {recording: (validation loss, errors)}}}`."""
    found = {}
    for path in glob.glob(os.path.join(directory, "*", "bundle.json")):
        match = NAME.match(os.path.basename(os.path.dirname(path)))
        if match:
            with open(path) as f:
                info = json.load(f)
            kind, size, decay, recording = match.groups()
            found.setdefault((kind, int(size)), {}).setdefault(decay, {})[int(recording)] = (info["fit"]["val_loss"], info["errors"])
    return found


def chosen(by_decay):
    """The weight decay with the lowest validation loss on recording 0."""
    return min((runs[0][0], decay) for decay, runs in by_decay.items() if 0 in runs)[1]


def equal_size(curve, error):
    """The size at which a curve `[(size, error)]` comes down to `error`, by straight lines in the logarithms; None outside it."""
    for (a, high), (b, low) in zip(curve, curve[1:]):
        if high >= error >= low:
            share = 0.0 if high == low else np.log(high / error) / np.log(high / low)
            return float(np.exp(np.log(a) + share * np.log(b / a)))
    return None


def recording_time(how, value, size):
    """Settling times to record a path of length `size` with a lag of `value`, or `size` poses waiting `value` settling times at each."""
    return size * value if how == "wait" else size / (value * TAUS)


def learned_from(name):
    """In words: `actuation`, the command as it is, or `corrected_<f>`, passed through a lag judged f times the true one."""
    if name == "actuation":
        return "the command"
    judged = float(name.split("_")[1])
    if judged != round(judged, 2):                              # what a scan (`lag_scan`) gave; values set by hand are whole per cents
        return f"the command, lag read off the recording ({judged:g} of the true one)"
    off = round(100 * (judged - 1.0))
    return "the command, lag known" if off == 0 else f"the command, lag judged {abs(off)}% too {'long' if off > 0 else 'short'}"


def speed_table(directory):
    """Accuracy and recording time of the recordings by a lagging arm, fastest last."""
    rows = []
    for path in glob.glob(os.path.join(directory, "*", "bundle.json")):
        match = LAGGING.match(os.path.basename(os.path.dirname(path)))
        if match:
            how, value, kind, size, learned, recording = match.groups()
            with open(path) as f:
                tip = json.load(f)["errors"]["fingertip_mm"]
            time = recording_time(how, float(value), int(size))
            rows.append(((KINDS.index(kind), -time, learned == "actuation" and -1.0 or float(learned.split("_")[1])),
                         [kind, f"{int(size):,}", f"waits {value} settling times" if how == "wait" else f"trails by {value}", learned_from(learned),
                          f"{tip['q50']:.2f}", f"{tip['q99']:.1f}", f"{tip['max']:.0f}", f"{time:,.0f}"]))
    return [line for _, line in sorted(rows)]


def noisy_fits(directory):
    """`{(kind, scatter, size, recording): [(held-out loss, weight decay, judged lag, fit, errors, settling times)]}` of the quick recordings with noise and scatter, best first:
    a recording chooses its weight decay by its own held-out loss."""
    found = {}
    for path in glob.glob(os.path.join(directory, "*", "bundle.json")):
        name = os.path.basename(os.path.dirname(path))
        match = NOISY.match(name)
        if match:
            lag, kind, scatter, size, judged, decay, recording = match.groups()
            with open(path) as f:
                info = json.load(f)
            args = info["fit"]["args"]
            if not (args["force_error"] and args["marker_noise_mm"]):
                raise SystemExit(f"{path}: fitted without noise or scatter, whatever its name says")
            found.setdefault((kind, scatter, int(size), int(recording)), []).append(
                (info["fit"]["val_loss"], decay, judged, name, info["errors"], recording_time("lag", float(lag), int(size))))
    return {key: sorted(runs, key=lambda r: r[0]) for key, runs in sorted(found.items())}


def noisy_table(directory):
    """One line per recording: the network its owner would take, and what it is worth."""
    lines = []
    for (kind, scatter, size, recording), runs in noisy_fits(directory).items():
        _, decay, judged, _, errors, time = runs[0]
        tip = errors["fingertip_mm"]
        lines.append([f"{kind}, {SCATTER[scatter]}", f"{size:,}", recording + 1, judged, decay, "; ".join(f"{d}: {loss:.2e}" for loss, d, *_ in sorted(runs, key=lambda r: float(r[1]))),
                      f"{tip['q50']:.2f}", f"{tip['q99']:.1f}", f"{tip['max']:.0f}", f"{time:,.0f}"])
    return lines


def lowest(points):
    """Where a curve `[(x, y)]` is lowest: the vertex of the parabola through its lowest point and that point's two neighbours; the point itself at an end."""
    points = sorted(points)
    i = min(range(len(points)), key=lambda k: points[k][1])
    if i in (0, len(points) - 1):
        return float(points[i][0])
    x, y = np.array(points[i - 1:i + 2], dtype=float).T
    a, b, _ = np.polyfit(x - x[1], y, 2)
    return float(x[1] - b / (2.0 * a))


def lag_scan(directory):
    """The lag as a recording shows it: networks learned from the command corrected with the lag judged at several values, compared by their loss on the blocks held out of that same
    recording, which a real one has too. One line per recording: the value the losses point to, over the true lag, and the losses around it."""
    found = {}
    for path in glob.glob(os.path.join(directory, "scan_*", "bundle.json")):
        match = SCAN.match(os.path.basename(os.path.dirname(path)))
        if match:
            with open(path) as f:
                found.setdefault((match[1], match[3] or "0"), []).append((float(match[2]), json.load(f)["fit"]["val_loss"]))
    return [[name, noise, len(points), f"{lowest(points):.4f}", "; ".join(f"{x:g}: {y:.1e}" for x, y in sorted(points))] for (name, noise), points in sorted(found.items())]


def markdown(header, lines):
    return "\n".join("| " + " | ".join(str(v) for v in line) + " |" for line in [header, ["---"] * len(header)] + lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fits", required=True)
    p.add_argument("--walks", help="directory with one recording per kind (path.npz); without it only the accuracy")
    p.add_argument("--settled", help="test.npz: random settled poses, for the steps between them")
    args = p.parse_args(argv)
    fits, curves, lines = read_fits(args.fits), {}, []
    for kind, size in sorted(fits, key=lambda k: (KINDS.index(k[0]), k[1])):
        if not any(0 in runs for runs in fits[kind, size].values()):
            continue
        decay = chosen(fits[kind, size])
        runs = fits[kind, size][decay]
        tip = lambda q: [runs[k][1]["fingertip_mm"][q] for k in sorted(runs)]  # noqa: E731
        curves.setdefault(kind, []).append((size, float(np.median(tip("q50"))), float(np.median(tip("q99")))))
        lines.append([kind, f"{size:,}", decay, len(runs)] + [" ".join(f"{v:.{d}f}" for v in tip(q)) for q, d in (("q50", 2), ("q99", 1), ("max", 0))]
                     + [" ".join(f"{runs[k][1]['ee_deg']['q99']:.1f}" for k in sorted(runs)), " ".join(f"{runs[k][1]['body_worst_mm']['q99']:.1f}" for k in sorted(runs))])
    print("**Forward network by what was recorded: settled poses, or path length in the box of actuations (one rod's range is 2). Exact data; one number per recording**\n")
    print(markdown(["recorded", "poses / path length", "weight decay", "recordings", "fingertip, mm: typical", "worst 1%", "single worst", "rotation, deg: worst 1%",
                    "body, mm: worst 1%"], lines))
    slow = speed_table(args.fits)
    if slow:
        print("\n**An arm that lags: accuracy of the network, and settling times to record it**\n")
        print(markdown(["recorded", "poses / path length", "the arm", "learned from", "fingertip, mm: typical", "worst 1%", "single worst", "settling times"], slow))
    noisy = noisy_table(args.fits)
    if noisy:
        print("\n**The same with marker noise and an arm that scatters, lag and weight decay by each recording's own held-out loss**\n")
        print(markdown(["recorded", "path length", "recording", "lag read off it", "weight decay", "held-out loss by weight decay", "fingertip, mm: typical", "worst 1%", "single worst", "settling times"], noisy))
    scans = lag_scan(args.fits)
    if scans:
        print("\n**The lag, read off the recording: where the loss on its held-out blocks is lowest, over the true lag**\n")
        print(markdown(["recorded", "marker noise, mm", "values tried", "the lag, over the true one", "judged lag: loss"], scans))
    if not (args.walks and args.settled):
        return
    with np.load(args.settled) as d:
        tips = d["tip_position"] + 0.1 * d["tip_rotation"][:, :, 2]
    steps = 1e3 * np.linalg.norm(np.diff(tips, axis=0), axis=1)
    travel = {}                                                 # fingertip millimetres per unit of path
    for kind in KINDS[1:]:
        path = os.path.join(args.walks, kind, "path.npz")
        if os.path.exists(path):
            with np.load(path) as d:
                moved = 1e3 * np.linalg.norm(np.diff(np.asarray(d["fingertip"], dtype=float), axis=0), axis=1)
                travel[kind] = float(moved.sum() / d["walked"][-1])
    print(f"\nRandom settled poses are {np.mean(steps):.0f} mm apart at the fingertip; one unit of path moves it "
          + ", ".join(f"{v:.0f} mm ({k})" for k, v in travel.items()) + ".\n")
    per_pose = {e: settling_times_settled(steps, e) / len(steps) for e in ERRORS_MM}
    out = []
    for size, typical, worst in curves.get("settled", []):
        for label, column, value in (("typical", 1, typical), ("worst 1%", 2, worst)):
            for kind in travel:
                length = equal_size([(c[0], c[column]) for c in curves.get(kind, [])], value)
                cells = [f"{size * per_pose[e]:,.0f} / " + ("-" if length is None else f"{settling_times_moving(length * travel[kind], e):,.0f}") for e in ERRORS_MM]
                out.append([f"{size:,}", f"{label}, {value:.2f} mm", kind, "outside the lengths tried" if length is None else f"{length:,.0f}"] + cells)
    print("**Settling times to record it: settled poses / in motion, for the same accuracy of the network, by how accurate each sample must be**\n")
    print(markdown(["settled poses", "error to match", "path", "path length that matches it"] + [f"samples right within {e:g} mm" for e in ERRORS_MM], out))


if __name__ == "__main__":
    main()
