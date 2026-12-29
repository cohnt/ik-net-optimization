"""Simulate the motion-capture recordings the marker-based forward model is trained on.

    python scripts/marker_fk/make_data.py --out results/marker_fk/data

Writes `train_fe{p}.npz` per force-error level, `test.npz` (no force error, with the truth motion
capture would not see) and, last, `meta.json`. Every recording uses the fullest marker layout;
`SelectMarkers` picks a smaller one afterwards.

The recorded actuation is the COMMANDED u, uniform on [-1, 1]; with a force error of p percent the arm
receives `u + (p/100) N(0, 1)`. Draws the simulator rejects are redrawn.

One single-threaded JAX per process, as in `scripts/gvs_arm/build_dataset_parallel.py`. The data is a
function of `(sizes, seed, workers)`: the worker count is part of the seed.
"""

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from importlib.metadata import version

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, REPO)

## Importing the builder sets one thread per library pool, here and in every spawned child.
from scripts.gvs_arm.build_dataset_parallel import (_PEAK_BASE_GB, _PEAK_PER_LANE_GB,  # noqa: E402
                                                    _cpu_slices, _node_memory_gb)
import numpy as np  # noqa: E402
from src.marker_fk.gvs_standin import Describe, Simulator  # noqa: E402

LAYOUT = "plates_rings"
TRAIN_SPLIT, TEST_SPLIT = 0, 1
_COMMANDED, _ERROR = 1, 2                      # seed streams; nonzero, so no two sequences coincide
_TEST_KEYS = ("actuation", "markers", "tip_position", "tip_rotation", "centres")


def _draw(sim, count, seed, split, index, error, batch, report):
    """`count` accepted rows of one worker's stream, and how many draws were rejected on the way."""
    commanded = np.random.default_rng(np.random.SeedSequence([seed, split, index, _COMMANDED]))
    noise = np.random.default_rng(np.random.SeedSequence([seed, split, index, _ERROR]))
    n = sim.arm.num_inputs
    widths = dict(actuation=(n,), markers=(sim.arm.num_markers, 3))
    dtype = np.float32
    if split == TEST_SPLIT:
        widths.update(tip_position=(3,), tip_rotation=(3, 3), centres=(len(sim.arm.body_names), 3))
        dtype = np.float64
    rows = {k: np.empty((count, *w), dtype=dtype) for k, w in widths.items()}
    have = rejected = 0
    while have < count:
        u = commanded.uniform(-1.0, 1.0, size=(batch, n))          # a full batch: one jit shape
        out = sim(u + error / 100.0 * noise.standard_normal((batch, n)))
        out["actuation"] = u
        good = np.flatnonzero(out["ok"])[:count - have]
        end = have + len(good)
        ## Count rejections only up to the last row used, so the number does not depend on `batch`.
        rejected += int(good[-1] + 1 if end == count else batch) - len(good)
        for key, array in rows.items():
            array[have:end] = out[key][good]
        have = end
        if rejected > 10 * count + 100 * batch:
            raise RuntimeError(f"force error {error}%: {rejected} draws rejected for {have} accepted")
        report(have, count)
    return rows, rejected


def _worker(job):
    """One process: its own CPU slice, its own single-threaded JAX, its share of every file."""
    files, seed, index, cpus, batch = job
    ## Affinity BEFORE jax is imported: XLA sizes its pools from the CPUs it may run on.
    if cpus and "jax" not in sys.modules:
        os.sched_setaffinity(0, set(cpus))
        os.environ["GVS_ARM_XLA_THREADS"] = str(len(cpus))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sim = Simulator(Describe(LAYOUT))
    results = {}
    for name, split, error, count in files:
        start = last = time.time()

        def report(done, total):
            nonlocal last
            if time.time() - last >= 600:
                last = time.time()
                print(f"      worker {index} {name}: {done:,}/{total:,} at {last - start:.0f} s", flush=True)

        rows, rejected = _draw(sim, count, seed, split, index, error, batch, report)
        results[name] = (rows, rejected, time.time() - start)
    return index, results


def _physical_cores():
    cores = set()
    for cpu in os.sched_getaffinity(0):
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                cores.add(f.read().strip())
        except OSError:
            cores.add(cpu)
    return len(cores)


def _cap_workers(workers, batch):
    """The process-limit and memory caps of the dataset builder; both were hit on the cluster."""
    import resource
    soft, _ = resource.getrlimit(resource.RLIMIT_NPROC)
    if soft != resource.RLIM_INFINITY:
        workers = min(workers, max(1, (soft - 256) // 160))
    total_gb = _node_memory_gb()
    if total_gb:
        workers = min(workers, max(1, int(0.8 * total_gb / (_PEAK_BASE_GB + _PEAK_PER_LANE_GB * batch))))
    return workers


def _commit():
    try:
        with open(os.path.join(REPO, ".staged-commit")) as f:
            return f.read().strip()
    except OSError:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()


def _save(path, **arrays):
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--train", type=int, default=1_000_000)
    p.add_argument("--test", type=int, default=20_000)
    p.add_argument("--force-errors", type=float, nargs="+", default=[0.0, 0.5], help="percent")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None, help="default: one per physical core")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--worker-timeout", type=float, default=39600,
                   help="seconds to wait for a worker's WHOLE share; keep it under the Slurm wall")
    args = p.parse_args()
    if min(args.train, args.test, args.batch) < 1 or min(args.force_errors) < 0:
        p.error("sizes must be positive and force errors non-negative")
    meta_path = os.path.join(args.out, "meta.json")
    if os.path.exists(meta_path):
        p.error(f"{meta_path} exists; refusing to overwrite a finished recording")

    commit, soromox = _commit(), version("soromox")           # fail now, not after the simulation
    files = [("test", TEST_SPLIT, 0.0, args.test)]
    files += [(f"train_fe{e:g}", TRAIN_SPLIT, e, args.train) for e in dict.fromkeys(args.force_errors)]
    workers = _cap_workers(args.workers or _physical_cores(), args.batch)
    slices = _cpu_slices(workers)
    jobs = []
    for i in range(workers):
        share = [(name, split, e, n // workers + (i < n % workers)) for name, split, e, n in files]
        share = [f for f in share if f[3] > 0]
        if share:
            jobs.append((share, args.seed, i, slices[i], args.batch))
    os.makedirs(args.out, exist_ok=True)
    print(f"{', '.join(f[0] for f in files)}: {args.train:,} train / {args.test:,} test with "
          f"{workers} workers (batch {args.batch}) -> {args.out}", flush=True)

    start, results = time.time(), {}
    ## `spawn`: a forked JAX is undefined behaviour. The per-result timeout names a hung build.
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        iterator = pool.imap_unordered(_worker, jobs)
        for k in range(len(jobs)):
            index, result = iterator.next(timeout=args.worker_timeout)
            results[index] = result
            print(f"    worker {index} done; {k + 1}/{len(jobs)} at {time.time() - start:.0f} s", flush=True)

    ## Workers' blocks are independent streams of one distribution, so any prefix is an i.i.d. sample.
    record = {}
    for name, split, _, count in files:
        parts = [results[i][name] for i in sorted(results) if name in results[i]]
        keys = _TEST_KEYS if split == TEST_SPLIT else _TEST_KEYS[:2]
        _save(os.path.join(args.out, f"{name}.npz"),
              **{k: np.concatenate([rows[k] for rows, _, _ in parts]) for k in keys})
        seconds = max(part[2] for part in parts)             # the slowest worker; the first file compiles
        record[name] = dict(rows=count, rejected=sum(part[1] for part in parts), seconds=seconds,
                            us_per_sample=seconds / count * 1e6)
        print(f"  {name}: {count:,} rows, {record[name]['rejected']} rejected, {seconds:.0f} s "
              f"({record[name]['us_per_sample']:.0f} us/sample)", flush=True)

    meta = dict(arm=Describe(LAYOUT).to_dict(), args=vars(args), workers=workers, files=record,
                seconds=time.time() - start, git_commit=commit, soromox=soromox)
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"wrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()
