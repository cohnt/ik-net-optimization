"""Simulate a recording made in motion: one long random walk through the box of actuations, never stopping at a pose.

    python scripts/marker_fk/make_walk.py --out results/marker_fk/walks/walk --length 90000 --test results/marker_fk/data/test.npz
    python scripts/marker_fk/make_walk.py --out results/marker_fk/walks/faces --length 90000 --boundary 0.5 --test ...

The path is `src/marker_fk/paths.py`'s: hit-and-run, with `--boundary` as the share of its length spent along the box's faces. It is sampled
every `--step` of its length, and every sample is exact: the shape the arm would settle to at that actuation, no lag, no noise (Tommy,
2026-12-28: "Assume the data are accurate"). What it takes to record it that accurately is `report_motion.py`'s question.

`--lag L` answers a part of it: the arm is driven along the same path at such a speed that it trails its command by a path length of L
(x' = (command - x) / tau, L = tau times speed). The recorded pair is then the command and the shape of where the arm is: `actuation` holds
the command, `corrected_1` the command passed through the same lag, which is where the arm is, and `corrected_0.8` and `corrected_1.2` the
command passed through a lag misjudged by a fifth (`--judged` for others). `--poses N --wait W` is the same arm sent to N random poses and recorded W settling times
after each jump of the command (a step is within 2% after one).

`--force-error P` gives the arm of a path the scatter of make_data.py's settled recordings: P percent of random error on each rod, on top of where the arm is, so it shapes what the
cameras see and is in no recorded command. New at every sample, or with `--error-length S` changing along the path (correlation 1/e after S). The path is the one walked without it.

Writes what `fit.py` reads (`train_fe<P>.npz`, a copy of the test set, `meta.json` last) and `path.npz`: the length walked and the true
fingertip at every sample. Samples stay in the order of the path, so rows [K N, (K+1) N) are one stretch: `fit.py --subset K` trains on a
separate recording of that length. Actuations where the arm would pass through itself are left out, as from every other recording.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, REPO)

from scripts.marker_fk.make_data import (_ERROR, LAYOUT, _cap_workers, _commit, _cpu_slices, _physical_cores, _save)  # noqa: E402
import numpy as np  # noqa: E402
from src.marker_fk.gvs_standin import FINGERTIP, Describe, Simulator  # noqa: E402
from src.marker_fk.paths import Hurry, Samples, Scatter, Trail, Walk  # noqa: E402

CHUNK = 20_000                                  # rows a worker takes at a time


def simulate(sim, u, batch):
    """`(markers, fingertip, ok)` of the exact arm at the actuations `u [N, n]`, always a full batch: one compiled shape."""
    parts = []
    for i in range(0, len(u), batch):
        rows = u[i:i + batch]
        out = sim(np.concatenate([rows, np.repeat(rows[-1:], batch - len(rows), axis=0)]))
        tip = out["tip_position"] + FINGERTIP * out["tip_rotation"][:, :, 2]
        parts.append([np.asarray(a)[:len(rows)] for a in (out["markers"], tip, out["ok"])])
    return [np.concatenate(p) for p in zip(*parts)]


def course(args, num_inputs):
    """`(corners, command, lagged, shown)`: the path and its samples, the command; `lagged(f)`, where an arm is that lags f times as much as this one; and the
    actuation whose shape the cameras see, where this arm is plus the random error of its rods."""
    root = [args.seed, round(1000 * args.boundary)]
    rng = np.random.default_rng(np.random.SeedSequence(root + [1] * args.evenly))
    if args.poses:
        u = corners = rng.uniform(-1.0, 1.0, (args.poses, num_inputs))
        lagged = lambda factor: Hurry(u, args.wait * np.log(50.0) / factor)  # noqa: E731
    else:
        corners = Walk(num_inputs, args.length, rng, args.boundary, args.evenly)
        u = Samples(corners, args.step)[:round(args.length / args.step)]
        lagged = lambda factor: Trail(u, factor * args.lag, args.step) if args.lag else u  # noqa: E731
    shown = lagged(1.0)
    if args.force_error:                                        # its own stream, so the path stays the one walked without it
        errors = np.random.default_rng(np.random.SeedSequence(root + [0, _ERROR]))
        shown = shown + args.force_error / 100.0 * Scatter(len(u), num_inputs, args.step, args.error_length, errors)
    return corners, u, lagged, shown


_SIM = None


def _start(cpus, batch):
    """One process: its own CPU slice and its own single-threaded JAX (as make_data.py's workers)."""
    global _SIM
    if not cpus.empty():
        mine = cpus.get()
        os.sched_setaffinity(0, set(mine))
        os.environ["GVS_ARM_XLA_THREADS"] = str(len(mine))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    _SIM = Simulator(Describe(LAYOUT))


def _chunk(job):
    index, u, batch = job
    return index, simulate(_SIM, u, batch)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--length", type=float, default=0.0, help="of the path, in normalized actuation (one input's whole range is 2)")
    p.add_argument("--poses", type=int, default=0, help="random poses instead of a path")
    p.add_argument("--wait", type=float, default=0.0, help="with --poses: settling times at each")
    p.add_argument("--boundary", type=float, default=0.0, help="share of the path that runs along the box's faces")
    p.add_argument("--evenly", action="store_true", help="with --boundary: faces of every dimension get the same share, not mostly the large ones")
    p.add_argument("--step", type=float, default=0.05, help="path length between samples")
    p.add_argument("--lag", type=float, default=0.0, help="path length by which the arm trails its command")
    p.add_argument("--judged", type=float, nargs="+", default=[0.8, 1.0, 1.2], help="the lag as it is judged, over the true one: one corrected command each")
    p.add_argument("--force-error", type=float, default=0.0, help="percent, on each rod: how the arm of a path scatters")
    p.add_argument("--error-length", type=float, default=0.0, help="with --force-error: path length over which the error changes; 0: new at every sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test", required=True, help="the test.npz to measure against, shared with the settled recordings")
    p.add_argument("--workers", type=int, default=None, help="default: one per physical core")
    p.add_argument("--batch", type=int, default=512)
    args = p.parse_args()
    meta_path = os.path.join(args.out, "meta.json")
    if os.path.exists(meta_path):
        p.error(f"{meta_path} exists; refusing to overwrite a finished recording")
    if bool(args.length) == bool(args.poses) or bool(args.poses) != bool(args.wait):
        p.error("give --length, or --poses with --wait")
    if args.evenly and not args.boundary:
        p.error("--evenly is about the share of --boundary")
    if min(args.force_error, args.error_length) < 0 or args.error_length and not args.force_error or args.force_error and args.poses:
        p.error("--force-error is for a path, --error-length for a --force-error")
    commit, arm = _commit(), Describe(LAYOUT)
    corners, u, lagged, shown = course(args, arm.num_inputs)
    walked = args.step * np.arange(len(u))
    extra = {f"corrected_{f:g}": lagged(f) for f in args.judged} if args.lag or args.poses else {}
    os.makedirs(args.out, exist_ok=True)

    start, slices = time.time(), _cpu_slices(_cap_workers(args.workers or _physical_cores(), args.batch))
    jobs = [(i, shown[i:i + CHUNK], args.batch) for i in range(0, len(u), CHUNK)]
    parts, context = {}, mp.get_context("spawn")                # a forked JAX is undefined behaviour
    cpus = context.Queue()
    for mine in slices:
        cpus.put(mine)
    print(f"{len(corners):,} moves, {len(u):,} samples, {len(slices)} workers -> {args.out}", flush=True)
    with context.Pool(len(slices), initializer=_start, initargs=(cpus, args.batch)) as pool:
        for k, (index, part) in enumerate(pool.imap_unordered(_chunk, jobs)):
            parts[index] = part
            if k % 10 == 0 or k + 1 == len(jobs):
                print(f"    {k + 1}/{len(jobs)} at {time.time() - start:.0f} s", flush=True)
    markers, tip, ok = (np.concatenate(a) for a in zip(*(parts[j[0]] for j in jobs)))

    single = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    _save(os.path.join(args.out, f"train_fe{args.force_error:g}.npz"), actuation=single(u[ok]), markers=single(markers[ok]),
          **{k: single(v[ok]) for k, v in extra.items()})
    _save(os.path.join(args.out, "path.npz"), walked=walked, fingertip=single(tip), ok=ok, corners=corners)
    shutil.copyfile(args.test, os.path.join(args.out, "test.npz"))
    meta = dict(vars(args), commit=commit, layout=LAYOUT, rows=int(ok.sum()), left_out=int((~ok).sum()), moves=len(corners) - 1,
                at_a_limit=float((np.abs(u) > 0.999).any(axis=1).mean()), seconds=time.time() - start)
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    os.replace(meta_path + ".tmp", meta_path)
    print(json.dumps(meta, sort_keys=True))


if __name__ == "__main__":
    main()
