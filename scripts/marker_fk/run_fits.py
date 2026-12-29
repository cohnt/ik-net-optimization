"""Run a list of fits on this machine's GPUs: `name fit.py-arguments` per line.

    python scripts/marker_fk/run_fits.py cluster/marker_fk_fits_curve.txt --data DIR --out-root DIR

Each fit is its own process with its own GPU and log; one that fails does not stop the others. A
rerun is a resume, since fit.py skips what is already fitted.
"""

import argparse
import os
import shlex
import subprocess
import sys
import time

FIT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "fit.py")


def read_list(path):
    fits = []
    with open(path) as f:
        for line in f:
            words = shlex.split(line, comments=True)
            if words:
                fits.append((words[0], words[1:]))
    names = [name for name, _ in fits]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: fit names repeat, and two fits would share one directory")
    return fits


def recording_size(fit):
    words = [w for word in fit[1] for w in word.split("=", 1)]
    return int(words[words.index("--n") + 1]) if "--n" in words[:-1] else 0


def visible_gpus():
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if listed is None:
        listed = ",".join(subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                         capture_output=True, text=True, check=True).stdout.split())
    return [g for g in listed.split(",") if g]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("list")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--gpus", default=None, help="comma-separated ids, or `cpu`; default all visible")
    ap.add_argument("--per-gpu", type=int, default=4)
    args = ap.parse_args()

    gpus = visible_gpus() if args.gpus is None else args.gpus.split(",")
    if not gpus or args.per_gpu < 1:
        raise SystemExit("no GPU to run on (pass --gpus cpu to run on the CPU)")
    ## Largest first, so the tail does not wait on one long fit.
    waiting = sorted(read_list(args.list), key=recording_size, reverse=True)
    total = len(waiting)
    os.makedirs(args.out_root, exist_ok=True)
    free = [g for _ in range(args.per_gpu) for g in gpus]
    running, failed = [], []
    try:
        while waiting or running:
            while waiting and free:
                name, extra = waiting.pop(0)
                gpu = free.pop(0)
                command = [sys.executable, "-u", FIT, "--data", args.data,
                           "--out", os.path.join(args.out_root, name), *extra]
                if gpu == "cpu" and "--device" not in extra:
                    command += ["--device", "cpu"]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu == "cpu" else gpu)
                log = open(os.path.join(args.out_root, f"{name}.log"), "a")
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                running.append((name, gpu, process, log, time.time()))
                print(f"start {name} on {gpu}", flush=True)
            time.sleep(1)
            for entry in list(running):
                name, gpu, process, log, began = entry
                code = process.poll()
                if code is None:
                    continue
                running.remove(entry)
                free.append(gpu)
                log.close()
                if code:
                    failed.append(name)
                print(f"{'FAILED' if code else 'done'} {name} (rc {code}) after {time.time() - began:.1f} s",
                      flush=True)
    finally:
        for _, _, process, _, _ in running:
            process.terminate()
    if failed:
        sys.exit(f"{len(failed)} of {total} fits failed: {', '.join(failed)}")
    print(f"all {total} fits finished")


if __name__ == "__main__":
    main()
