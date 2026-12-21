"""Replay a batch the opt-in clearance crash trace recorded (stage SEGV2) through Drake's
`CalcRobotClearances`, exactly as `ClearanceEvaluator.eval` hands it over.

    python scripts/svgd/replay_clearance_trace.py TRACE.npz [...] [--threads 1] [--row I] [--repeats R]

Each `TRACE.npz` is one `last_batch.<host>.<pid>.npz` written under `LIK_CLEARANCE_TRACE`
(`src/svgd/collision_backend.py`): the configurations, the influence distance, the cluster's
thread count and the `SceneSpec` as JSON. It is DATA from the cluster: loaded with
`allow_pickle=False`, and the spec's YAML path is re-rooted at this checkout, so only this
checkout's code and models run.

The scene is rebuilt from the spec (`ClearanceEvaluator.from_spec`), the batch is described (rows,
largest |q| per row and the joint it sits on), then handed to the checker's batched call with
`Parallelism(--threads)`, `--repeats` times. A segfault kills this process (exit 139 from the
shell): that is the result, and the last "repeat N start" line names the call it hit. With
`--keep-going` an exception from a call is caught and reported (as `ClearanceEvaluator.eval` catches it)
and the repeats go on. `--row I` hands Drake row I alone, so a shell loop over rows (one
process per row) isolates the configuration that faults. Default one thread: the local rules
run this on ONE core; more threads only with the orchestrator's OK.
"""

import argparse
import faulthandler
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--row", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--keep-going", action="store_true",
                    help="catch an exception from a call (as ClearanceEvaluator.eval does) and go on "
                         "with the next repeat; a segfault still kills the process")
    a = ap.parse_args()
    faulthandler.enable()
    from pydrake.common import Parallelism
    from src.svgd.collision_backend import ClearanceEvaluator, scene_spec_from_trace

    for path in a.traces:
        with np.load(path, allow_pickle=False) as z:
            Q = np.array(z["Q"], dtype=np.float64)
            influence = float(z["influence"])
            rec_threads, call = int(z["num_threads"]), int(z["call"])
            spec = scene_spec_from_trace(z["spec_json"], z["repo_root"])
        ev = ClearanceEvaluator.from_spec(spec, parallelism=Parallelism(a.threads))
        plant = ev.model.plant()
        names = [""] * plant.num_positions()
        for ji in plant.GetJointIndices():
            jt = plant.get_joint(ji)
            for k in range(jt.num_positions()):
                names[jt.position_start() + k] = jt.name()
        absq = np.abs(Q)
        worst = absq.max(axis=1)
        print(f"{os.path.basename(path)}: call {call}, {Q.shape[0]} rows x {Q.shape[1]} positions, "
              f"recorded on {rec_threads} threads, influence {influence:g}, "
              f"{len(spec.obstacles)} obstacles, mug {'yes' if spec.mug_xyz else 'no'}")
        print(f"  max |q| per row: median {np.median(worst):.3g}, max {worst.max():.3g}; rows with "
              f"|q|_inf > 10: {int((worst > 10).sum())}; non-finite entries: "
              f"{int((~np.isfinite(Q)).sum())}")
        order = np.argsort(-worst)[:5]
        for i in order:
            j = int(np.argmax(absq[i]))
            print(f"    row {i}: |q|_inf {worst[i]:.3g} at position {j} ({names[j]})")
        rows = list(Q) if a.row is None else [Q[a.row]]
        configs = [np.ascontiguousarray(q) for q in rows]
        raised = 0
        for r in range(1, a.repeats + 1):
            ## "start" then "end" per repeat, flushed: after a segfault the last "start" names the repeat.
            print(f"  repeat {r} start", flush=True)
            try:
                ev.checker.CalcRobotClearances(configs, influence, Parallelism(a.threads))
                print(f"  repeat {r} end: ok", flush=True)
            except Exception as e:  # noqa: BLE001
                if not a.keep_going:
                    raise
                raised += 1
                first = str(e).splitlines()
                orig = next((ln for ln in first if "Original error message" in ln), first[0] if first else "")
                orig = orig.split("):", 1)[-1]          # drop the bazel source path, keep FCL's message
                print(f"  repeat {r} end: {type(e).__name__}: {orig.strip()[:200]}", flush=True)
        print(f"  survived: {len(configs)} row(s) x {a.repeats} call(s) on {a.threads} thread(s)"
              f"{f', {raised} raised (caught)' if a.keep_going else ''}", flush=True)


if __name__ == "__main__":
    main()
