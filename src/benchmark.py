"""Shared benchmark driver for the three IK formulations.

Everything in here is formulation-agnostic: an experiment supplies a scene, a way to
build a program for a target, and a task-space gate, and this module runs the paired
grid, scores it, and writes the summary.

Three things distinguish it from the older per-script harnesses:

  * **Paired grid.** `num_targets x num_guesses` cells, one solve per cell, no
    retry-on-failure. Every formulation sees the identical `(target_i, guess_j)`, so
    success can be compared with a paired test rather than two independent proportions.

  * **A shared starting configuration.** A guess is a collision-free arm configuration
    `q_init`. Each formulation starts from its own exact representation of that same
    configuration -- the joint-space arm from `q_init` itself, the analytic arm from
    `FK(q_init)` with `psi`/`GC` recovered by inversion, and the learned arm from
    `c = FK(q_init)` with `z` recovered by running the normalizing flow *forwards*
    (`rev=False`), which is exact. Where a formulation's variable bounds do not contain
    that point the start is clipped and the clip distance is recorded, because a start
    outside the box is not the same start.

  * **Success verified independently of the solver.** Every binding of the program is
    re-evaluated at the returned point and the task is re-measured from `q`. The solver's
    own status is recorded alongside but is not the criterion: the learned formulation's
    failures were all wall-clock timeouts, and a timeout that landed on a valid grasp is
    a success by any definition that matters.
"""
import glob
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tarfile
import threading
import time
import traceback
import zlib
from dataclasses import dataclass, field

import numpy as np


## ----------------------------- solver log parsing ----------------------------- ##

_IPOPT_PATTERNS = {
    "iterations": r"Number of Iterations\.*:\s*(\d+)",
    "objective_evals": r"Number of objective function evaluations\s*=\s*(\d+)",
    "objective_grad_evals": r"Number of objective gradient evaluations\s*=\s*(\d+)",
    "constraint_evals": r"Number of inequality constraint evaluations\s*=\s*(\d+)",
    "jacobian_evals": r"Number of inequality constraint Jacobian evaluations\s*=\s*(\d+)",
    "solver_seconds": r"Total seconds in IPOPT\s*=\s*([\d.]+)",
}

## SNOPT's end-of-run summary block, taken from an actual print file rather than from the
## Fortran format strings -- they disagree, and the difference matters. snOptA (the
## interface Drake uses) has ONE user function, so there are no `funobj`/`funcon` lines to
## split objective from constraint evaluations; there is a single
## `User function calls (total)`. Nothing here maps onto IPOPT's four separate counts, so
## those stay None under SNOPT rather than being filled with a number that means something
## else.
##
## `iterations` is deliberately `No. of major iterations`, NOT `No. of iterations` (which
## is minors). IPOPT's "Number of Iterations" counts majors, and the whole point of this
## column is that it is the one hardware-independent quantity comparable across solvers --
## so it has to mean the same thing in both. Minors are kept separately.
_SNOPT_PATTERNS = {
    "iterations": r"No\. of major iterations\s+(\d+)",
    "minor_iterations": r"No\. of iterations\s+(\d+)",
    "user_function_calls": r"User function calls \(total\)\s+(\d+)",
    "solver_seconds": r"Time for solving problem\s+([\d.]+)",
}

## NLopt writes no log of any kind. It has no print file, no console output, and ignores
## CommonSolverOption.kPrintFileName silently. Its details struct is a single `status`
## field -- no iteration count, no evaluation count, not even a solve time. That is not an
## oversight to work around in Drake; it is the reason `IKFlowProgram.ResetEvalCounts`
## exists, and the reason this column reports evaluation counts we took ourselves and an
## honestly empty iteration column.
## The svgd solver writes its own log (`src/svgd/result.write_log`, which owns the line
## formats these patterns must match) -- NOT IPOPT-formatted, so none of IPOPT's quantities
## can be misread out of it. `iterations` is the number of OUTER steps, the population
## method's counterpart of a major iteration; IPOPT's four evaluation counts have no svgd
## analogue and stay None, because the batched work is counted per PASS in `eval_counts`
## (see `IKFlowProgram.ResetEvalCounts`) and the particle count lives in `record["svgd"]`.
## Only the patterns that exist are listed: `parse_log` seeds every key of _ALL_LOG_KEYS
## with None itself, and a None pattern here would be handed to re.search.
_SVGD_PATTERNS = {
    "iterations": r"SVGD steps\.*:\s*(\d+)",
    "solver_seconds": r"SVGD seconds\s*=\s*([\d.]+)",
}

_LOG_PATTERNS = {"ipopt": _IPOPT_PATTERNS, "snopt": _SNOPT_PATTERNS, "nlopt": {},
                 "svgd": _SVGD_PATTERNS}

## Every record carries the same keys whatever solver produced it, so a summary can be read
## without knowing which solver ran and a merge cannot trip over a missing field.
_ALL_LOG_KEYS = sorted({k for pats in _LOG_PATTERNS.values() for k in pats})

## The solve's own exit line. SNOPT needs the `SNOPTA` anchor and the LAST match: the print
## file opens with `SNMEMA EXIT 100 -- finished successfully` from the memory-estimation
## pass, so a bare `EXIT` regex reports that instead of the solve's, and reports success on
## a solve that failed.
_EXIT_PATTERNS = {
    "ipopt": (r"EXIT: (.*)", False),
    "snopt": (r"SNOPTA (?:EXIT|INFO)\s+\d+ -- (.*)", True),
    "nlopt": (None, False),
    "svgd": (r"EXIT: (.*)", False),
}


## Cost bindings that regularise the *learned* arm's own decision variables rather than
## expressing the task. They are part of the solve -- they change where the solver goes,
## deliberately -- but they must not be part of the number a cost *table* reports, because
## the baselines have no such variables and so can never carry the corresponding term. A
## column that included them would compare the learned arm's objective-plus-penalties
## against the baselines' bare objective and call the difference a result.
##
## `LatentCost`'s docstring has always claimed this exclusion; nothing implemented it, and
## `result.get_optimal_cost()` returned the total. That was immaterial while both weights
## were zero and material as soon as they were swept: at `latent_cost_weight = 0.1` with
## `||z|| ~ 1.6` the term is ~0.26 against a reported cost of ~3, i.e. 8% of the column.
## At the approved `correction_cost_weight = 10` the correction term is negligible by
## comparison (median 2e-08, because the penalty drives `|q_c|` to ~2e-05), so this
## changes no published learned-arm cost materially -- but it makes the column exactly
## what it says it is instead of nearly so.
_REGULARIZER_COSTS = ("LatentRegularizerCost", "CorrectionCost", "JointLimitPenaltyCost",
                      "FlowLogDetCost")


def reported_cost(program, result, weight):
    """The objective every formulation shares, at the returned point.

    Sums the program's cost bindings except the learned-only regularizers, so the number
    is comparable across arms. Falls back to `get_optimal_cost()` if the bindings cannot
    be walked, which keeps a cell scoring rather than erroring.
    """
    try:
        total = 0.0
        for binding in program.prog.GetAllCosts():
            if binding.evaluator().get_description() in _REGULARIZER_COSTS:
                continue
            total += float(np.asarray(result.EvalBinding(binding)).sum())
        return total / weight
    except Exception:
        return float(result.get_optimal_cost()) / weight


def parse_log(path, solver="ipopt"):
    """Iteration and evaluation counts from a solver log.

    These are the hardware-independent cost measure. For the learned formulation the
    constraint-Jacobian count is what the flow actually pays for -- one `jacrev` through
    the network each -- so it is the number to quote when comparing formulations rather
    than this laptop's GPU.

    The returned dict has the same keys whatever `solver` produced the log, `None` where
    that solver does not report a quantity. NLopt reports none of them and writes no log
    at all, so its records carry `None` throughout and its per-cell cost is read from the
    program's own evaluation counters instead -- see `IKFlowProgram.ResetEvalCounts`.
    """
    out = {k: None for k in _ALL_LOG_KEYS}
    out["exit"] = None
    patterns = _LOG_PATTERNS.get(solver, _IPOPT_PATTERNS)
    exit_pattern, exit_last = _EXIT_PATTERNS.get(solver, _EXIT_PATTERNS["ipopt"])
    try:
        with open(path) as f:
            text = f.read()
    except OSError:
        return out
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            out[key] = float(m.group(1)) if key == "solver_seconds" else int(m.group(1))
    if exit_pattern is not None:
        matches = re.findall(exit_pattern, text)
        if matches:
            out["exit"] = matches[-1].strip() if exit_last else matches[0].strip()
    return out


## What each solver's numeric status means, decoded from the solver's own details object
## rather than from the text of its log. Far more robust than matching exit strings, and
## the only route at all for NLopt, which writes no log.
##
## SNOPT INFO: 31 iterations limit, 32 major iterations limit, 34 time limit. Drake maps
## 30-32 to kIterationLimit (snopt_solver.cc) and leaves 34 as a solver-specific error, so
## the time limit has to be read here or a capped SNOPT run reports no timeouts at all --
## the same trap `is_iteration_cap` was written for on the IPOPT side.
##
## NLopt status: 5 is MAXEVAL_REACHED and 6 is MAXTIME_REACHED. 5 is an EVALUATION cap, not
## an iteration cap, and is recorded under its own name -- NLopt has no notion of an
## iteration to cap.
_SNOPT_TIME_LIMIT = (34,)
_SNOPT_ITERATION_LIMIT = (31, 32)
_NLOPT_MAXTIME = 6
_NLOPT_MAXEVAL = 5


def solver_diagnostics(result, solver):
    """Per-solver status, taken from Drake's details object.

    Recorded alongside the parsed log because it is authoritative where the log is
    ambiguous, available where the log is absent, and numeric rather than free text.
    `solution_result` is Drake's own solver-neutral verdict and is recorded for every
    solver so a record can be read without knowing which one ran.
    """
    out = {"solver": solver, "solution_result": None, "solver_status": None,
           "solver_detail_seconds": None, "timed_out_status": None,
           "hit_iteration_cap_status": None, "hit_eval_cap_status": None}
    if result is None:
        return out
    try:
        out["solution_result"] = str(result.get_solution_result())
    except Exception:
        pass
    try:
        details = result.get_solver_details()
    except Exception:
        return out
    if solver == "snopt":
        info = getattr(details, "info", None)
        out["solver_status"] = int(info) if info is not None else None
        ## SnoptSolverDetails carries solve_time but NOT an iteration count, which is why
        ## the print file is still parsed for the iteration columns.
        out["solver_detail_seconds"] = _finite(getattr(details, "solve_time", None))
        if info is not None:
            out["timed_out_status"] = int(info) in _SNOPT_TIME_LIMIT
            out["hit_iteration_cap_status"] = int(info) in _SNOPT_ITERATION_LIMIT
    elif solver == "nlopt":
        status = getattr(details, "status", None)
        out["solver_status"] = int(status) if status is not None else None
        if status is not None:
            out["timed_out_status"] = int(status) == _NLOPT_MAXTIME
            out["hit_eval_cap_status"] = int(status) == _NLOPT_MAXEVAL
    elif solver == "svgd":
        ## `SvgdSolverDetails` (src/svgd/result.py) carries the two budget flags as
        ## booleans decoded by the solver itself, plus the particle-level quantities no
        ## Drake solver has. Those go under `out["svgd"]`, which run_grid promotes to a
        ## top-level record key the way `eval_counts` is.
        status = getattr(details, "status", None)
        out["solver_status"] = int(status) if status is not None else None
        out["solver_detail_seconds"] = _finite(getattr(details, "solve_seconds", None))
        if status is not None:
            out["timed_out_status"] = bool(getattr(details, "timed_out", False))
            out["hit_iteration_cap_status"] = bool(getattr(details, "hit_iteration_cap", False))
        out["svgd"] = {k: getattr(details, k, None) for k in _SVGD_DETAIL_KEYS}
        out["svgd"]["phase_times"] = dict(out["svgd"].get("phase_times") or {})
        ## `svgd_polish`: the polish's stats, flattened in only when one ran, so a pin run's
        ## record is unchanged.
        if getattr(details, "polish", None):
            out["svgd"].update(details.polish)
        ## How the step ran (eager / compiled / graphed split step, or the autograd path of a
        ## robot without closed-form row Jacobians) -- recorded since 2026-10-11, when the screw
        ## and soft PCS arms made the two paths coexist in one campaign.
        extras = getattr(details, "extras", None) or {}
        out["svgd"]["step_mode"] = extras.get("step_mode")
        out["svgd"]["derivative_mode"] = extras.get("derivative_mode")
    else:
        out["solver_status"] = getattr(details, "status", None)
    return out


## What of the svgd details object is persisted per cell. `iterations` is repeated here
## (it is also parsed from the log) so `summarise` can read the svgd step count off the
## same dict as the other svgd columns and report nan, not IPOPT majors, on a Drake arm.
_SVGD_DETAIL_KEYS = ("method", "dtype", "n_particles", "iterations", "inner_steps",
                     "map_evals", "n_feasible", "n_resampled", "resample_mode", "n_dropped",
                     "n_live", "selected_index",
                     "solver_feasible", "drake_feasible", "n_recheck_failures", "feas_level",
                     "phase_times", "collision_seconds",
                     "collision_backend", "collision_threads",
                     "stop_reason", "n_dual_updates", "lam_inf_median", "lam_inf_max",
                     "mu_inf_median", "mu_inf_max", "bound_clip", "n_multiplier_clipped",
                     "multiplier_clips_by_group", "multiplier_inf_median_by_group",
                     "feasible_q_spread", "lambda_max_median", "lambda_max_max",
                     "frobenius_over_lambda_median", "repulsion_ratio_median",
                     "kernel", "bandwidths", "feasible_spread_kernel",
                     "n_resampled_step", "n_dropped_step", "bandwidth_particles",
                     "runaway_check", "particle_log")


def is_timeout(exit_string):
    if not exit_string:
        return False
    lowered = exit_string.lower()
    return "wallclock" in lowered or "time" in lowered and "exceeded" in lowered


def is_iteration_cap(exit_string):
    """Did the solve stop because it ran out of iterations rather than seconds?

    `is_timeout` deliberately does not match IPOPT's "Maximum Number of Iterations
    Exceeded" (no "time" in it), so without this a run under `--set max_iter=N` reports
    `timeouts: 0` and looks as if nothing hit a cap at all.
    """
    if not exit_string:
        return False
    lowered = exit_string.lower()
    return ("iteration" in lowered and "exceeded" in lowered) or "iteration limit" in lowered


## --------------------------------- sharding ---------------------------------- ##

def parse_shard(spec):
    """`"K/N"` -> `(K, N)`, validated."""
    if spec is None:
        return None
    try:
        index, _, count = spec.partition("/")
        index, count = int(index), int(count)
    except ValueError:
        raise SystemExit(f"--shard expects K/N, got {spec!r}")
    if count < 1 or not 0 <= index < count:
        raise SystemExit(f"--shard: need 0 <= K < N and N >= 1, got {spec!r}")
    return index, count


def shard_cells(index, count, n_targets, n_guesses):
    """The `(target, guess)` cells of shard `index` of `count`, split **target-major**.

    Whole targets go to a shard; a target's guesses are never split across shards. Two
    things depend on that. The bootstrap CI resamples whole targets (guesses within a
    target are correlated) and `solved_within_k` counts restarts within a target, so a
    shard holding half of a target's guesses would make both meaningless on the merged
    run. And a shard that dies drops a legible set of whole targets rather than silently
    truncating every one of them.

    The grid itself is drawn identically in every shard -- the seeded draws and
    `grid_hash` happen before any filtering -- so a shard is bit-identical to those cells
    of the unsharded run.
    """
    return [(ti, gi) for ti in range(n_targets) if ti % count == index
            for gi in range(n_guesses)]


def scene_model_files(yaml_file):
    """Every model file a directives YAML pulls in, as absolute paths, in directive order.

    `add_model` entries are resolved through the same package map `BuildEnv` uses
    (`package.xml` for `combining_kinematics`, Drake's own for `drake_models`), and
    `add_directives` entries recurse. Duplicates are kept: the fingerprint below hashes
    the scene as DECLARED, so a shelf added four times contributes four times.
    """
    from pydrake.all import LoadModelDirectives, PackageMap
    from src.utils import RepoDir
    package_map = PackageMap()
    package_map.AddPackageXml(os.path.join(RepoDir(), "package.xml"))

    def resolve(uri):
        if uri.startswith("package://"):
            return package_map.ResolveUrl(uri)
        return os.path.abspath(os.path.join(os.path.dirname(yaml_file), uri))

    files = []
    for directive in LoadModelDirectives(yaml_file).directives:
        if directive.add_model is not None:
            files.append(resolve(directive.add_model.file))
        if directive.add_directives is not None:
            files.extend(scene_model_files(resolve(directive.add_directives.file)))
    return files


def scene_fingerprint(yaml_file, extra_models=(), extra_payload=None):
    """sha1 over the directives YAML text and the text of every model file it references.

    WHY, in one sentence: `grid_hash` hashes only the sampled q's, so a run on a scene with
    a defective gripper SDF and a run on the fixed one share a grid hash and `collate
    --pair` would pair them. The wsg finray's `between_fingers` yaw (2026-10-08) was exactly
    that: a one-token change in an SDF, with every q unchanged. The first 8 hex characters
    go into the auto tag; the whole value into `metadata["scene_fingerprint"]`.

    `extra_models` are model files the experiment appends in memory -- the grasp task's
    target mug, which `GenerateDiagramWithMug` adds per target and no YAML names.

    `extra_payload` (bytes) is for scene content no file holds -- the per-target obstacle
    centres (`src/obstacles/per_target.ObstacleFingerprintPayload`).  None leaves the digest
    byte-identical to what it was before obstacles existed (every record fingerprint).  Pillar
    scenes need no payload: their YAML and SDFs are hashed like any scene file.
    """
    h = hashlib.sha1()
    with open(yaml_file, "rb") as f:
        h.update(f.read())
    for path in list(scene_model_files(yaml_file)) + [os.path.abspath(p) for p in extra_models]:
        h.update(b"\0" + os.path.basename(path).encode() + b"\0")
        with open(path, "rb") as f:
            h.update(f.read())
    if extra_payload is not None:
        h.update(b"\0payload\0" + bytes(extra_payload))
    return h.hexdigest()


#: The model `GenerateDiagramWithMug` appends to every grasp scene, as a repo-relative path,
#: so the five benchmark scripts can fold it into the fingerprint without naming it twice.
MUG_MODEL_FILE = "models/mug/mug_simple_red.urdf"


def provenance():
    """Where and with what this run was measured.

    Recorded in every summary because performance numbers are not comparable across
    machines: without `host` nothing stops a cluster run being paired cell-for-cell
    against a laptop one, and without `device` there is no record of whether a table was
    measured on a GPU or on CPU (which also differ at the ulp level, so a single table
    must be one device).
    """
    import platform
    out = {"host": platform.node(), "platform": platform.platform()}
    try:
        import torch
        out["torch_version"] = torch.__version__
    except Exception:
        pass
    try:
        from ikflow.config import DEVICE
        out["device"] = str(DEVICE)
    except Exception:
        pass
    ## The hardware itself, since evals now also run on preemptible GPUs of several types
    ## (Engaging, CSAIL; Tommy 2026-11-25): a campaign's A/B must sit on ONE GPU type and CPU
    ## model, and only these two fields can show afterwards that it did.
    try:
        import torch
        if torch.cuda.is_available():
            out["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    out["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        # A source build reports "unknown"/0.0.0 here while a release tarball reports its
        # tag, which is exactly the distinction worth recording: the laptop runs a local
        # build and the cluster runs the official noble tarball.
        from pydrake.common import GetDrakePath
        import pydrake
        out["drake_version"] = getattr(pydrake, "__version__", None) or "unknown"
        out["drake_path"] = GetDrakePath()
        ## `pydrake.__version__` is "unknown" on a source build AND reports only a stamp on a
        ## tarball, neither of which identifies WHICH nightly. VERSION.TXT carries the stamp
        ## and the git commit, and distinguishing two nightlies is not academic: the sibling
        ## `ik-tune` project found Drake PR 25002 silently changing an inner NLopt tolerance
        ## between the 09-16 and 09-18 nightlies, which quarantined a whole verdict's numbers
        ## because nothing in the record said which build produced them.
        stamp = os.path.join(GetDrakePath(), "..", "doc", "drake", "VERSION.TXT")
        if not os.path.exists(stamp):
            ## A pip WHEEL (the retired cluster venv-crc, historical records) keeps it at pydrake/doc/drake, beside
            ## a share/drake GetDrakePath, and has no pydrake.__version__; the tarball keeps the
            ## path above, so its record is unchanged.
            stamp = os.path.join(os.path.dirname(pydrake.__file__), "doc", "drake", "VERSION.TXT")
        if os.path.exists(stamp):
            with open(stamp) as fh:
                out["drake_version_txt"] = fh.read().strip()
    except Exception:
        pass
    return out


## ------------------------------- verification -------------------------------- ##

def binding_worst(prog, x, skip=()):
    """Worst *signed* violation of every binding of `prog` at `x`, keyed by description.

    Signed and unconditional: a negative value is slack (the binding is satisfied with
    room to spare), a positive value is the amount by which it is missed. Nothing is
    filtered by a tolerance here, which is the point -- the tolerance at which a solve
    counts as feasible is a contested choice (`ik_constraint_tol = 1e-4` for the
    program's own rows against `task_tol = 1e-3` for the task gate, and the two are not
    obviously commensurate once a solver applies its own scaling), so the *continuous*
    quantity is what gets recorded and any threshold is applied to it afterwards.
    Recording only "violations above 1e-4" would make that a re-run rather than a
    re-analysis. `skip` names binding descriptions to leave out (the FCL guard in `verify`).
    """
    worst = {}
    for binding in prog.GetAllConstraints():
        evaluator = binding.evaluator()
        if (evaluator.get_description() or "") in skip:
            continue
        value = np.asarray(prog.EvalBinding(binding, x), dtype=float).flatten()
        lb = np.asarray(evaluator.lower_bound(), dtype=float).flatten()
        ub = np.asarray(evaluator.upper_bound(), dtype=float).flatten()
        below = np.where(np.isfinite(lb), lb - value, -np.inf)
        above = np.where(np.isfinite(ub), value - ub, -np.inf)
        w = float(np.max(np.maximum(below, above)))
        name = evaluator.get_description() or type(evaluator).__name__
        worst[name] = max(w, worst.get(name, -np.inf))
    return worst


## TODO(remove once the pinned Drake's FCL survives scripts/drake_bugs/fcl_sphere_mesh_segv.py;
## Thomas 2026-12-13): the FCL segfault guard on the verification path. Drake's bundled FCL
## segfaults (no exception) on geometry ~1e12 m from the origin, which screw-arm and mobile-base
## runaways reach (src/svgd/collision_backend.py, FCL_GUARD_ABS_Q). `verify` therefore never
## hands Drake's collision queries a point at which any body sits more than this far (metres)
## from the world origin. It keys on BODY POSITIONS, not joint values: a rigid arm's runaway
## (revolute angles of 1e7-1e16 rad) leaves its geometry in place and is verified in full,
## exactly as before. Every legitimate scene is within a few metres of the origin.
FCL_GUARD_DISTANCE = 1e3
FCL_GUARD_REASON = "fcl_guard"
_COLLISION_BINDING = "AllIKFlowConstraints"     # the generic constraint: its rows include collision


def max_body_distance(program, q):
    """The largest |p_WB| over every body of `program.plant` at plant vector `q` (FK only, no
    collision query; safe at any finite `q`)."""
    from pydrake.multibody.tree import BodyIndex
    plant, ctx = program.plant, program.plant_context
    plant.SetPositions(ctx, np.asarray(q, dtype=float))
    return max(float(np.linalg.norm(
        plant.EvalBodyPoseInWorld(ctx, plant.get_body(BodyIndex(i))).translation()))
        for i in range(plant.num_bodies()))


@dataclass
class Verdict:
    feasible: bool
    fail_reason: str = ""          # "" | nan | constraint | task_error | collision | fcl_guard
    ## `detail` stays third: existing call sites construct a Verdict positionally as
    ## Verdict(False, "nan", detail), so any new field has to go AFTER it.
    detail: dict = field(default_factory=dict)
    # The same point scored again with the program's constraint tolerance relaxed to the
    # task gate's. Both are recorded because which one the paper's success criterion
    # should be is an open question: a cell can satisfy the task (axis error < 1 mm,
    # collision-free) while missing the program's own rows by 2e-4 to 6e-4, and it is not
    # obvious that those two tolerances are commensurate once a solver scales the problem.
    feasible_relaxed: bool = False
    fail_reason_relaxed: str = ""


def verify(program, result, task_gate, tol, x_lumped=None, relaxed_tol=None):
    """Score a solve from the returned point, independently of the solver's own status.

    `task_gate(q)` returns `(ok, detail_dict)` and is where the experiment states what
    "the arm is actually where it was asked to be" means -- distance off the mug axis for
    a grasp, per-axis position and rpy residual for a pose target.

    `x_lumped`, when given instead of `result`, is a raw value of
    `program.lumped_vars` -- the last iterate of a solve that ended abnormally. The point
    the solver actually had is scored the same way a returned solution is, so an aborted
    solve that was sitting on a feasible point is still visible as one.
    """
    if result is not None:
        x = result.get_x_val()
        x_lumped = result.GetSolution(program.lumped_vars)
    else:
        x_lumped = np.asarray(x_lumped, dtype=float)
        x = np.empty(program.prog.num_vars())
        x[program.prog.FindDecisionVariableIndices(program.lumped_vars)] = x_lumped
    try:
        q = program.VarsToQ(x_lumped)
        q = np.asarray([float(v) for v in q])
    except Exception as exc:                      # a diverged solve can produce garbage
        return Verdict(False, "nan", {"exception": f"{type(exc).__name__}: {exc}"})
    if not np.all(np.isfinite(q)):
        return Verdict(False, "nan", {})

    ## The point that is GRADED, which is not always the point the arm optimised against.
    ## `VerificationQ` is the identity on every robot whose forward model is exact, so this
    ## is `q` itself there. On a robot running a LEARNED forward model it re-derives the
    ## plant positions from the EXACT kinematics: an arm that solves against its own
    ## surrogate must not be scored by that surrogate. The collision check, the true
    ## minimum distance and the task gate all read this vector; `detail["q"]` keeps the
    ## returned one, so the difference between them stays recoverable per cell.
    verify_q = np.asarray(getattr(program, "VerificationQ", lambda v: v)(q), dtype=float)

    detail = {"q": [float(v) for v in q]}
    if not np.array_equal(verify_q, q):
        detail["verify_q"] = [float(v) for v in verify_q]
        detail["forward_model_error"] = float(np.max(np.abs(verify_q - q)))

    ## The FCL guard (FCL_GUARD_DISTANCE; TODO remove with it). A point whose geometry sits
    ## ~1e3 m or more from the origin is no solution of any task here, and Drake's collision
    ## queries at it can kill the process. Score it `fcl_guard` without them: every binding but
    ## the collision-carrying generic one is still recorded, and so is the task gate (FK only).
    try:
        far = max(max_body_distance(program, verify_q),
                  max_body_distance(program, q) if q.shape == verify_q.shape else 0.0)
    except Exception:                             # FK failed: verify as before, unguarded
        far = 0.0
    if far > FCL_GUARD_DISTANCE:
        worst = binding_worst(program.prog, x, skip=(_COLLISION_BINDING,))
        detail["violations_all"] = {k: float(v) for k, v in worst.items()}
        detail["max_violation"] = _finite(max(worst.values())) if worst else None
        detail["fcl_guard"] = {"max_body_distance": far, "skipped": [_COLLISION_BINDING,
                                                                      "collision_value",
                                                                      "min_distance"]}
        detail["collision_value"] = None
        _, task_detail = task_gate(program, verify_q)
        detail.update(task_detail)
        return Verdict(False, FCL_GUARD_REASON, detail, False, FCL_GUARD_REASON)

    # Every binding's worst signed violation, unconditionally: this is the continuous
    # quantity from which any feasibility threshold can be recomputed later, so a change
    # of mind about the success criterion is a re-analysis and not a re-run of the grid.
    worst = binding_worst(program.prog, x)
    detail["violations_all"] = {k: float(v) for k, v in worst.items()}
    detail["max_violation"] = _finite(max(worst.values())) if worst else None

    violations = {k: v for k, v in worst.items() if v > tol}
    if violations:
        detail["violations"] = {k: float(v) for k, v in violations.items()}
    relaxed_tol = tol if relaxed_tol is None else float(relaxed_tol)
    relaxed_violations = {k: v for k, v in worst.items() if v > relaxed_tol}

    collision = float(np.asarray(
        program.collision_free_constraint_eval.Eval(verify_q)).flatten()[0])
    detail["collision_value"] = collision

    # `collision_value` is the RAW value of Drake's MinimumDistanceLowerBoundConstraint: a
    # smooth penalty aggregated over every geometry pair inside the influence distance, and
    # a pure number, not a length. It is the right thing to gate on (it is what the binding
    # sees) but it cannot be quoted as clearance, and "1.26 against a limit of 1.0" says
    # nothing about how deep the penetration is. So also record the actual minimum signed
    # distance in metres, negative when geometry overlaps, with the pair that attains it.
    try:
        scene_graph = program.diagram.GetSubsystemByName("scene_graph")
        sg_context = scene_graph.GetMyContextFromRoot(program.diagram_context)
        program.plant.SetPositions(program.plant_context, verify_q)
        pairs = scene_graph.get_query_output_port().Eval(
            sg_context).ComputeSignedDistancePairwiseClosestPoints()
        if pairs:
            worst = min(pairs, key=lambda p: p.distance)
            inspector = scene_graph.model_inspector()
            detail["min_distance"] = float(worst.distance)
            detail["min_distance_pair"] = [
                inspector.GetName(inspector.GetFrameId(worst.id_A)),
                inspector.GetName(inspector.GetFrameId(worst.id_B))]
    except Exception as exc:                      # never let instrumentation kill a cell
        detail["min_distance_error"] = f"{type(exc).__name__}: {exc}"

    # How much of its own budget the learned formulation used: |q_c| against
    # correction_bound says whether the correction box is binding, and ||z|| says whether
    # the latent left the flow's typical set (sqrt(latent_dim), so ~2.65 and ~2.83).
    if hasattr(program, "correction"):
        detail["correction_inf"] = float(np.max(np.abs(
            x[program.prog.FindDecisionVariableIndices(program.correction)])))
    if hasattr(program, "z"):
        detail["z_norm"] = float(np.linalg.norm(
            x[program.prog.FindDecisionVariableIndices(program.z)]))
        ## The chart's own `-log p(x | c)` (up to a constant) at the returned point, on every
        ## learned cell whatever `flow_logdet_weight` is: what the density term (R27) acts on.
        ## Only a chart with a density has one (`has_density`, a flow); otherwise None,
        ## decided here rather than left to the `except` below to swallow.
        if not program.ik_solver.has_density:
            detail["flow_neg_log_density"] = None
        else:
            try:
                detail["flow_neg_log_density"] = float(program.FlowNegLogDensity(
                    x[program.prog.FindDecisionVariableIndices(program.lumped_vars)]))
            except Exception as exc:              # never let instrumentation kill a cell
                detail["flow_neg_log_density_error"] = f"{type(exc).__name__}: {exc}"

    ok, task_detail = task_gate(program, verify_q)
    detail.update(task_detail)

    # An interior-point method parks *on* an active constraint, so a converged solve
    # routinely reports a collision value of 1 + 1e-7. The gate has to carry the same
    # slack the program's own binding does: the collision row is scaled by
    # `collision_row_scale`, so `tol` in constraint units is `tol / scale` in Drake's
    # smoothed-distance units (10 * tol at the default scale of 0.1).
    scale = getattr(program.options, "collision_row_scale", 0.1)

    def _score(viol, t):
        """The same three gates at a given constraint tolerance, in the same order."""
        if viol:
            return False, "constraint"
        if collision > 1.0 + t / scale:
            return False, "collision"
        if not ok:
            return False, "task_error"
        return True, ""

    feasible, reason = _score(violations, tol)
    feasible_relaxed, reason_relaxed = _score(relaxed_violations, relaxed_tol)
    return Verdict(feasible, reason, detail, feasible_relaxed, reason_relaxed)


def _finite(value):
    """None rather than inf/nan, so a diverged cell does not poison an aggregate."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def start_diagnostics(program, q_init):
    """How far this arm's *actual* starting configuration is from the shared q_init.

    The protocol rests on every formulation beginning at the same configuration, and only
    the joint-space arm can hold that exactly: each of the others starts at its own
    projection of `q_init` onto its variables and their bounds. The analytic arm cannot
    represent a configuration its chart's branches miss, and the task-parameterised learned
    arm cannot represent one that is not a grasp of this mug at all -- its `c` is projected
    onto the mug axis, which moves the configuration by radians. That is a property of the
    formulations, not a defect, but it has to be *reported* rather than assumed away, so
    every cell carries the number.

    One caveat on `clip_distance` itself, because it is summed over start variables whose
    regions are of two different kinds. Where the region is a genuine variable bound (the
    joint-space arms' `q`, the analytic arm's `psi`, and its `xyz_rpy` on the grasp task)
    the distance is what IPOPT's `bound_push` moves at iterate 0 -- a displacement that
    really happens. Where it is a general constraint (the learned arm's `c` and `z`, the
    analytic arm's `xyz_rpy` on the pose task) nothing projects and iterate 0 is the guess
    as written, so the distance only says the start began outside the region -- which for
    the latent is the intended behaviour, not a loss. `median_clip_distance` therefore
    answers "how far outside their regions did the starts sit", NOT "how much of the
    paired start the solver discarded"; the second reading is only valid on the arms whose
    regions are bounds. Read it beside `start_q_error`, which is measured on the guess.
    """
    out = {"clip_distance": _finite(getattr(program, "clip_distance", None))}
    n = getattr(program, "num_arm_dof", 7)
    try:
        x0 = program.prog.GetInitialGuess(program.lumped_vars)
        ## The CONFIGURATION at the start, not the first `n` entries of a plant position
        ## vector. The two are the same object on a robot whose configuration IS its plant
        ## vector -- which is both rigid arms, where `Config` returns exactly what
        ## `VarsToQ` produced -- and they are different things on one whose plant carries
        ## floating-body quaternions. Comparing the slice there measures strains against
        ## quaternion components, reads ~1.2 rad on an EXACT start, and scores every cell
        ## `unrepresentable_start` before a single solve is attempted.
        q0 = np.asarray([float(v) for v in program.Config(x0)], dtype=float)
        q_ref = np.asarray(q_init, dtype=float)
        if hasattr(program, "SplitPlantQ"):
            ## A mobile base: `q_init` is a full plant vector, base entries first in no
            ## guaranteed order, so compare the ARM configuration against the arm's slots
            ## and record the base start beside it.
            b_ref, q_ref = program.SplitPlantQ(q_init)
            out.update(program.MobileStartDiagnostics(x0, b_ref))
        out["start_q_error"] = _finite(np.max(np.abs(q0[:n] - q_ref[:n])))
    except Exception:
        out["start_q_error"] = None
    ## The program's own collision criterion at the start, on the program's own scene: the
    ## guesses are drawn on the base scene, so with welded obstacles a start can already
    ## violate it.  `q0_plant` is the PLANT vector (the soft arm's configuration is strains).
    try:
        q0_plant = np.asarray(program.VarsToConfigAndQ(x0)[1], dtype=float)
        out["start_collision_value"] = _finite(
            np.asarray(program.collision_free_constraint_eval.Eval(q0_plant)).flatten()[0])
    except Exception:
        out["start_collision_value"] = None
    if hasattr(program, "z"):
        try:
            out["start_z_norm"] = _finite(
                np.linalg.norm(program.prog.GetInitialGuess(program.z)))
        except Exception:
            pass
    return out


## -------------------------------- statistics --------------------------------- ##

def mcnemar_exact(a_success, b_success):
    """Two-sided exact McNemar on paired boolean outcomes.

    Paired, because both formulations were run on the identical (target, guess) cells;
    comparing two independent proportions would throw that pairing away and be far less
    sensitive.
    """
    a_only = sum(1 for a, b in zip(a_success, b_success) if a and not b)
    b_only = sum(1 for a, b in zip(a_success, b_success) if b and not a)
    n = a_only + b_only
    if n == 0:
        return dict(a_only=0, b_only=0, p=1.0)
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return dict(a_only=a_only, b_only=b_only, p=float(min(1.0, 2.0 * tail)))


def bootstrap_success_ci(per_target_success, n_boot=2000, seed=0, alpha=0.05):
    """Percentile CI on the success rate, resampling whole *targets*.

    Guesses within one target are correlated -- a target that admits few grasps is hard
    from every start -- so resampling cells would understate the interval.
    """
    rng = np.random.default_rng(seed)
    targets = [np.asarray(s, dtype=float) for s in per_target_success if len(s)]
    if not targets:
        return (float("nan"), float("nan"))
    n = len(targets)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        means[b] = np.mean(np.concatenate([targets[i] for i in idx]))
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def solved_within_k(per_target_success):
    """Fraction of targets solved by at least one of the first k guesses.

    A secondary lens only. It never picks a winner -- the primary comparison is
    single-start, because "succeeds eventually given enough restarts" is a statement
    about the restart budget, not about the formulation.
    """
    if not per_target_success:
        return {}
    k_max = max(len(s) for s in per_target_success)
    out = {}
    for k in range(1, k_max + 1):
        out[k] = float(np.mean([any(s[:k]) for s in per_target_success if len(s) >= k]))
    return out


## ------------------------------- the grid runner ------------------------------- ##

class StallWatchdog:
    """Dump every thread's Python stack to `file` while a cell overruns `timeout`.

    This replaces `faulthandler.dump_traceback_later`, which SEGFAULTS THE PROCESS IT IS
    WATCHING. faulthandler's watchdog is a C thread that walks every thread's frame stack
    WITHOUT the GIL, at whatever instant its timer fires, so it reads frames the main thread
    is in the middle of pushing or popping. Under torch.compile (dynamo's PEP 523 frame hook,
    its `<shim>` frames) that is fatal: stage SEGVREP (2026-10-07) lost 6 of 32 copies of one
    SNOPT item, each at the instant a dump fired, each dump cut off mid-frame, some reading
    garbage (`File ???, line 32522 in ???`) -- about 7% of dumps -- and a laptop loop calling a
    compiled `jacrev` under a 1 ms repeating dump segfaults every time.

    This thread instead takes the GIL to read `sys._current_frames()`, so the main thread is
    parked at a point where its frames are consistent. The price is one blind spot: a
    wedge in native code that holds the GIL and never calls back into Python gets no dump.
    Such an item is still bounded from outside by run_items.sh's OS-level timeout. The
    thread sleeps on a condition between cells and costs nothing while nothing overruns.
    """

    def __init__(self, file):
        self._file = file
        self._cond = threading.Condition()
        self._deadline = None
        self._timeout = None
        threading.Thread(target=self._run, name="stall-watchdog", daemon=True).start()

    def arm(self, timeout):
        with self._cond:
            self._timeout = timeout
            self._deadline = time.monotonic() + timeout
            self._cond.notify()

    def cancel(self):
        with self._cond:
            self._deadline = None
            self._cond.notify()

    def _run(self):
        while True:
            with self._cond:
                while self._deadline is None or time.monotonic() < self._deadline:
                    self._cond.wait(None if self._deadline is None
                                    else self._deadline - time.monotonic())
                timeout = self._timeout
                self._deadline += timeout              # repeat while the cell still runs
            self._dump(timeout)

    def _dump(self, timeout):
        names = {t.ident: t.name for t in threading.enumerate()}
        lines = [f"Timeout ({time.strftime('%H:%M:%S', time.gmtime(timeout))})! "
                 f"at {time.strftime('%Y-%m-%dT%H:%M:%S')}"]
        for ident, frame in sys._current_frames().items():
            if ident == threading.get_ident():
                continue
            lines.append(f"\nThread {ident:#x} [{names.get(ident, '?')}] (most recent call first):")
            for fs in reversed(traceback.extract_stack(frame)):
                lines.append(f'  File "{fs.filename}", line {fs.lineno} in {fs.name}')
        try:
            self._file.write("\n".join(lines) + "\n\n")
            self._file.flush()
        except (OSError, ValueError):
            pass


@dataclass
class Arm:
    """One formulation, as the benchmark sees it."""
    name: str
    make_program: object      # (target, q_init, (ti, gi)) -> program, already `create_prog`ed
    weight: float = 1.0       # joint-centering weight, to normalise the reported cost


def _warm_up_svgd_arms(arms, targets, guesses, cells, metadata):
    """Before the first timed cell: for every arm whose program runs the svgd solver, build
    the program of the first cell of EVERY TARGET in `cells` and run `WarmUpSvgdStep` on
    it -- the first evaluations and, under `svgd_compile` / `svgd_cuda_graph`, the compile
    of every stage and the capture of every CUDA graph that arm's (N, dtype, method,
    program structure) uses -- then FREEZE the step cache (`fused.FreezeSvgdSteps`), so a
    compile or a capture inside a timed cell raises instead of eating its clock.

    Every target, not only the first cell's: a target's program can have its own
    structure. Stage OBSTV (2026-12-01) found it at 64 obstacles per target, where the
    obstacle draw falls short of its count on a few targets (`short_targets`) and their
    collision structure differs; warming on the first cell alone left those targets with
    no graphed step, and all their cells ended `fail_reason="error"` in ~2 s. A target
    whose structure is already cached costs one program build and a reuse, not a compile.
    The script-level `sampler.WarmUpSvgdStep()` warms the sampler's structure only, which
    on the grasp task is not an arm's. The seconds land in
    `metadata["svgd_warmup_seconds"]` per arm, summed over its targets."""
    if not arms or not targets:
        return
    ## Every benchmark script records its `--solver` in the metadata; nothing is built for
    ## a Drake-solver run (a first-cell program per arm would be seconds of wasted setup).
    if metadata is None or metadata.get("solver") != "svgd":
        return
    ## `cells` is None on an UNSHARDED run (`run_grid` with no `--shard`): every cell of
    ## every target is solved, so every target is warmed at its guess 0. Before 2026-12-17
    ## this fell back to cell (0, 0) alone, which warmed target 0 only: FULLB's two
    ## unsharded Panda obst64 facing svgdLC items then ended all 8 cells of their short
    ## target (50, 52: 60 of 64 spheres) `fail_reason="error"` ("no graphed step ... steps
    ## are frozen").
    firsts = {}
    every = [(ti, 0) for ti in range(len(targets))]
    for ti, gi in sorted(cells) if cells is not None else every:
        firsts.setdefault(ti, gi)
    seconds, compiled = {}, False
    for arm in arms:
        for ti, gi in sorted(firsts.items()):
            program = arm.make_program(targets[ti], guesses[ti][gi], (ti, gi))
            opts = getattr(program, "options", None)
            if getattr(opts, "which_solver", None) != "svgd":
                break
            seconds[arm.name] = seconds.get(arm.name, 0.0) + float(program.WarmUpSvgdStep())
            compiled |= bool(opts.svgd_compile)
    if compiled:
        from src.svgd.fused import FreezeSvgdSteps
        FreezeSvgdSteps()
    if seconds and metadata is not None:
        metadata["svgd_warmup_seconds"] = seconds


## ---------------- per-cell persistence, resume, and the overrun watcher ---------------- ##
##
## SNOPT does not check its time limit on a major iteration with zero minor iterations, so a
## cell cycling there (elastic mode, step ~1e-12, merit constant) runs on to the major limit:
## 0.4-2.2 h at 1e5 majors against a 180 s clock, ~3 callbacks per major (ITCAP (32,7): 301,618
## callbacks over 1e5 majors). Nothing inside the solve may stop it -- `SolveTimeout`,
## `CheckDeadline` and `hard_time_factor` were deleted because a solve must keep its iterate --
## so it is bounded from OUTSIDE: `cluster/run_items.sh` watches a heartbeat this module writes,
## SIGKILLs the process once a solve passes `LEARNED_IK_OVERRUN_FACTOR` x its clock, and
## relaunches the item, which resumes from the per-cell JSONL and records the killed cell from
## the last iterate streamed to disk, with fail_reason "killed_overrun".
##
## Three environment variables, all set by run_items.sh, so no driver, manifest or tag changes:
##   LEARNED_IK_RESUME=1           resume from `<out_path>.cells.jsonl` instead of truncating it
##   LEARNED_IK_WATCH_DIR=<dir>    node-local, one per item: heartbeat, start marker, iterate
##                                 stream, kill marker and the solver logs
##   LEARNED_IK_OVERRUN_FACTOR     the kill threshold as a multiple of `max_wall_time` (1.5)
## Without them a run behaves as before, except that the JSONL is always written.

RESUME_ENV = "LEARNED_IK_RESUME"
## TODO(revert after the FULLB mop-up is collected and summarised, ~Dec 20; Thomas 2026-12-13): this opt-in, the CellLog branch and test_cell_resume's check.
## Opt-in, per item (a manifest env field): a resume may continue a JSONL written at ANOTHER
## commit. Every other header key must still match. The FULLB mop-up's guarded restage
## (Thomas 2026-12-13: "Restage with the guard. The mixing is acceptable to me.") is the use;
## the resume event records `commit` and `commit_from`, so which cells came from which code
## stays readable from `metadata["resume"]` (records_loaded = the cells written before it).
RESUME_ACROSS_COMMIT_ENV = "LEARNED_IK_RESUME_ACROSS_COMMIT"
WATCH_ENV = "LEARNED_IK_WATCH_DIR"
OVERRUN_ENV = "LEARNED_IK_OVERRUN_FACTOR"
OVERRUN_FACTOR_DEFAULT = 1.5
KILLED_REASON = "killed_overrun"

## The metadata keys that identify a run. A resume against a JSONL whose header differs in any
## of them refuses, rather than splicing two experiments into one summary.
_HEADER_METADATA_KEYS = ("grid_hash", "robot", "task", "solver", "start", "config", "wall_time",
                         "seed", "overrides", "shard", "checkpoint", "cells", "n_targets",
                         "n_guesses")
## What run_grid itself adds to the metadata from the programs it builds. Persisted, so a resumed
## summary carries the values the run's FIRST programs recorded, as an uninterrupted one does.
## `resume` is the list of relaunches, one event each (host, time, records loaded, killed cell).
_RUN_GRID_METADATA_KEYS = ("solver_options_emitted", "robot_settings", "svgd_warmup_seconds",
                           "resume")
## Must equal `IKFlowProgram.EVAL_COUNT_KEYS` (tests/test_cell_resume.py checks).
_ITERATE_COUNT_KEYS = ("map_forward", "map_jacobian", "memo_hits", "callback")


def _normalised(obj):
    """`obj` as it reads back from JSON. Every record goes through this as it is persisted,
    in a fresh run as in a resumed one, so a summary built from records loaded off disk and
    one built from records just computed are built from identical objects."""
    return json.loads(json.dumps(obj, default=_json_default))


def _code_commit():
    """The commit the code runs at: the staged clone's `.staged-commit` on the cluster, else
    `git rev-parse HEAD`; None when neither is available."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        with open(os.path.join(repo, ".staged-commit")) as fh:
            return fh.read().strip() or None
    except OSError:
        pass
    try:
        import subprocess
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _cell_log_header(arms, metadata, n_targets, n_guesses):
    meta = metadata or {}
    header = {k: meta.get(k) for k in _HEADER_METADATA_KEYS}
    header.update(arms=[a.name for a in arms], grid_targets=n_targets, grid_guesses=n_guesses,
                  commit=_code_commit())
    return _normalised(header)


class CellLog:
    """The run's records, one JSON line per finished (cell, arm), appended as each finishes.

    `<out_path>.cells.jsonl`, beside the summary: line one a header (`_cell_log_header`), then
    `{"arm", "record"}` lines and `{"metadata"}` lines (run_grid's own additions, whenever they
    change). A crash or a kill then loses the cell in flight, not the shard. With `resume`, an
    existing file is loaded -- a header that differs from this run's raises, and a torn final
    line (a kill mid-write) is cut off -- and `records[(arm, ti, gi)]` holds what it recorded.
    Without `resume` the file is started afresh, as the summary always was. Once the final
    summary is written the file is removed (`discard`): `summary.json` holds the same records,
    and a result directory keeps the file count it had (cluster/README.md, the file-count policy).
    """

    def __init__(self, path, header, resume, across_commit=False):
        self.path = path
        self.across_commit = across_commit
        self.commit_from = None     # the JSONL's commit, when a resume crossed a commit change
        self.records = {}
        self.metadata = {}
        self._written_metadata = None
        loaded = resume and os.path.exists(path) and os.path.getsize(path) > 0
        ## True when this process continues a run an earlier one started: only then can a kill
        ## marker in the watch directory belong to this run.
        self.loaded = bool(loaded)
        if loaded:
            self._load(header)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = open(path, "a" if loaded else "w")
        if not loaded:
            self._write({"header": header})

    def _load(self, header):
        path = self.path
        with open(path, "rb") as fh:
            data = fh.read()
        good = data.rfind(b"\n") + 1
        if good < len(data):                     # a torn final line: drop it before appending
            with open(path, "r+b") as fh:
                fh.truncate(good)
        lines = data[:good].decode().splitlines()
        first = json.loads(lines[0]).get("header") if lines else None
        diff = sorted(k for k in set(first or {}) | set(header)
                      if (first or {}).get(k) != header.get(k))
        if self.across_commit and diff == ["commit"]:     # TODO(revert after the FULLB mop-up is collected and summarised, ~Dec 20)
            self.commit_from, diff = first.get("commit"), []
        if diff:
            raise SystemExit(f"benchmark: {path} records a different run (differs in {diff}); "
                             f"refusing to resume. Move it aside to start afresh.")
        for line in lines[1:]:
            entry = json.loads(line)
            if "record" in entry:
                r = entry["record"]
                self.records[(entry["arm"], r["target"], r["guess"])] = r
            elif "metadata" in entry:
                self.metadata = entry["metadata"]
        self._written_metadata = self.metadata

    def _write(self, entry):
        self._f.write(json.dumps(entry, default=_json_default) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())

    def append(self, arm, record):
        """Persist `record` and return it normalised (see `_normalised`)."""
        record = _normalised(record)
        self._write({"arm": arm, "record": record})
        self.records[(arm, record["target"], record["guess"])] = record
        return record

    def note_metadata(self, metadata):
        if metadata is None:
            return
        current = _normalised({k: metadata[k] for k in _RUN_GRID_METADATA_KEYS if k in metadata})
        if current != self._written_metadata:
            self._write({"metadata": current})
            self._written_metadata = current

    def close(self):
        self._f.close()

    def discard(self):
        self.close()
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


class IterateFile:
    """The newest iterate of the solve in flight, on node-local disk, for a cell killed from
    outside. One preopened fd and ONE `os.pwrite` at offset 0 per iterate: a SIGKILL cannot tear
    a single small write, and a crc over the packed buffer rejects anything that is not whole.
    The buffer names its cell, so an iterate is never attributed to another one. A few
    microseconds per evaluation against milliseconds; nothing numeric is touched.

    Layout: magic, crc32(arm), ti, gi, n (5 x u32/i32), the four eval counts (4 x i64), n
    float64 values, crc32 of everything before it.
    """
    _MAGIC = 0x4C494B49
    _HEAD = struct.Struct("<IIiii4q")

    def __init__(self, path):
        self.path = path
        self._fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)

    def _pack(self, arm, ti, gi, vars, counts):
        vals = np.ascontiguousarray(vars, dtype=np.float64)
        body = self._HEAD.pack(self._MAGIC, zlib.crc32(arm.encode()), ti, gi, vals.size,
                               *[int(counts.get(k, 0)) for k in _ITERATE_COUNT_KEYS])
        body += vals.tobytes()
        return body + struct.pack("<I", zlib.crc32(body))

    def reset(self, arm, ti, gi):
        """Mark the start of a cell's solve: an empty iterate, so a stale one cannot survive."""
        os.pwrite(self._fd, self._pack(arm, ti, gi, (), {}), 0)

    def sink(self, arm, ti, gi):
        """A `program.iterate_sink` for this cell."""
        def write(vars, counts):
            os.pwrite(self._fd, self._pack(arm, ti, gi, vars, counts), 0)
        return write

    @classmethod
    def read(cls, path, arm, ti, gi):
        """`(vars or None, counts)` for that cell, or None when the file holds nothing valid for
        it."""
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            magic, arm_crc, t, g, n, *counts = cls._HEAD.unpack_from(data, 0)
            end = cls._HEAD.size + 8 * n
            (crc,) = struct.unpack_from("<I", data, end)
        except (OSError, struct.error):
            return None
        if (magic != cls._MAGIC or crc != zlib.crc32(data[:end])
                or (arm_crc, t, g) != (zlib.crc32(arm.encode()), ti, gi)):
            return None
        vals = np.frombuffer(data[cls._HEAD.size:end], dtype=np.float64).copy()
        return (vals if n else None), dict(zip(_ITERATE_COUNT_KEYS, counts))

    def close(self):
        os.close(self._fd)


class CellWatch:
    """The process's side of the external overrun watcher (`cluster/run_items.sh`).

    In `LEARNED_IK_WATCH_DIR`:
      heartbeat   one line `pid ti gi arm phase deadline`, replaced atomically. phase is `setup`
                  from a cell's start, `solve` from just before `Solve()` -- deadline = solve
                  start + factor x `max_wall_time`, epoch seconds -- and `post` from the moment
                  it returns. The watcher kills only in `solve` past the deadline.
      start.json  the cell's partial record and its solve start, before `Solve()`: the start
                  marker a killed cell is recorded from.
      iterate.bin `IterateFile`.
      killed      written by the watcher before it kills: the heartbeat line and the kill time.
      solver_logs the per-cell solver logs, so a killed cell's print file outlives its pid.
    """

    def __init__(self, directory, factor):
        self.dir = directory
        self.factor = float(factor)
        os.makedirs(os.path.join(directory, "solver_logs"), exist_ok=True)
        self.iterate = IterateFile(os.path.join(directory, "iterate.bin"))

    @classmethod
    def from_env(cls):
        directory = os.environ.get(WATCH_ENV)
        if not directory:
            return None
        return cls(directory, os.environ.get(OVERRUN_ENV) or OVERRUN_FACTOR_DEFAULT)

    def _path(self, name):
        return os.path.join(self.dir, name)

    def _replace(self, name, text):
        tmp = self._path(name + ".tmp")
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, self._path(name))

    def beat(self, arm, ti, gi, phase, deadline=0):
        self._replace("heartbeat", f"{os.getpid()} {ti} {gi} {arm} {phase} {int(math.ceil(deadline))}\n")

    def solve_starting(self, arm, ti, gi, partial_record, wall_cap):
        """Write the start marker, reset the iterate stream, and arm the deadline. Returns the
        solve start time, which the caller's own clock should use."""
        t_solve = time.time()
        self._replace("start.json", json.dumps(
            {"arm": arm, "target": ti, "guess": gi, "t_solve": t_solve, "wall_cap": wall_cap,
             "record": partial_record}, default=_json_default))
        self.iterate.reset(arm, ti, gi)
        self.beat(arm, ti, gi, "solve", t_solve + self.factor * float(wall_cap))
        return t_solve

    def killed(self):
        """The watcher's kill marker as `{arm, target, guess, kill_epoch}`, or None."""
        try:
            with open(self._path("killed")) as fh:
                _pid, ti, gi, arm, _phase, _deadline, kill_epoch = fh.read().split()[:7]
            return dict(arm=arm, target=int(ti), guess=int(gi), kill_epoch=float(kill_epoch))
        except (OSError, ValueError):
            return None

    def start_marker(self):
        try:
            with open(self._path("start.json")) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def clear_killed(self):
        try:
            os.remove(self._path("killed"))
        except FileNotFoundError:
            pass

    def close(self):
        self.iterate.close()


def _record_killed_cell(arm, ti, gi, killed, start, iterate, targets, guesses, task_gate,
                        tol, relaxed_tol, log_path):
    """The record of a cell the watcher killed for overrunning: the start marker's partial
    record, the wall clock up to the kill, and the last streamed iterate verified exactly as
    `Solve()`'s abnormal-exit path verifies one (`_recover_from_last_iterate`). The cell FAILED
    and is scored so; `recovered_*` says what point it had reached. `timed_out` is True -- the
    clock stopped it, enforced from outside (Thomas, 2026-10-21) -- and `hit_iteration_cap`
    False. The program is rebuilt from the cell's seeds, which reproduces it exactly."""
    record = dict(start["record"])
    program = arm.make_program(targets[ti], guesses[ti][gi], (ti, gi))
    which = getattr(program.options, "which_solver", "ipopt")
    record["wall_time"] = killed["kill_epoch"] - start["t_solve"]
    record["solver_success"] = False
    try:
        record.update(parse_log(log_path, which))
    except Exception:
        record.update({k: None for k in _ALL_LOG_KEYS}, exit=None)
    record.update(timed_out=True, hit_iteration_cap=False, hit_eval_cap=False, solver=which,
                  solution_result=None, solver_status=None, solver_detail_seconds=None)
    vars, counts = iterate if iterate is not None else (None, {})
    record["eval_counts"] = dict(counts)
    record["svgd"] = None
    record.update(feasible=False, fail_reason=KILLED_REASON, feasible_relaxed=False,
                  fail_reason_relaxed=KILLED_REASON, q=None, max_violation=None,
                  correction_inf=None, z_norm=None, flow_neg_log_density=None, detail={})
    if vars is not None:
        program.last_iterate = vars
        _recover_from_last_iterate(program, record, task_gate, tol, relaxed_tol)
    return record


def run_grid(arms, targets, guesses, task_gate, log_dir, out_path, tol,
             progress=None, metadata=None, cell_timeout=None, cells=None,
             unrepresentable_tol=None, relaxed_tol=None):
    """Run every (arm, target, guess) cell once and write a checkpointed summary.

    Checkpointing after each target matters: these runs are hours long and the learned
    arm's cells can each take the full wall-clock cap.

    `cells`, when given, is a collection of (target, guess) index pairs and restricts the
    run to exactly those cells. It exists to make a single cell of a past run addressable
    (the grid is seeded and hashed, so cell (ti, gi) of an archived summary is
    reproducible bit for bit) -- a debugging aid, not a sampling mechanism: the summary of
    a filtered run is partial and says so in its metadata.

    Every finished (cell, arm) is appended to `<out_path>.cells.jsonl` as it finishes
    (`CellLog`), and under the environment run_items.sh sets the run resumes from it and is
    watched for overrunning solves (`CellWatch`; the section above says how). The summary is
    always `summarise` over the full record set, however many processes produced it.
    """
    os.makedirs(log_dir, exist_ok=True)
    # `guesses` is per-target -- guesses[ti][gi] -- by decision: shared guesses made the
    # grid's effective sample size for start-dependent effects equal to the number of
    # guesses (branch membership of ONE shared guess decided entire columns), and guesses
    # being comparable across targets is not a property any analysis here uses.
    records = {arm.name: [] for arm in arms}
    # A dedicated file rather than stderr: program construction runs under HiddenPrints,
    # which redirects fd 2 to /dev/null, and a dump that lands in that window is simply
    # lost -- which is what happened to the one stall this was meant to catch.
    # Per-cell solver logs go to node-local scratch and are rolled into one archive
    # per run at the end; see `_log_scratch_dir`.
    watch = CellWatch.from_env()
    scratch_dir = (os.path.join(watch.dir, "solver_logs") if watch is not None
                   else _log_scratch_dir(log_dir))
    stalls = open(os.path.join(scratch_dir, "stalls.txt"), "a") if cell_timeout else None
    watchdog = StallWatchdog(stalls) if cell_timeout else None
    n_targets, n_guesses = len(targets), len(guesses[0])
    assert len(guesses) == n_targets and all(len(row) == n_guesses for row in guesses)

    if cells is not None:
        cells = {(int(t), int(g)) for t, g in cells}
        if metadata is not None:
            metadata = dict(metadata, cells=sorted(cells))

    resume = os.environ.get(RESUME_ENV) == "1"
    cell_log = CellLog(out_path + ".cells.jsonl",
                       _cell_log_header(arms, metadata, n_targets, n_guesses), resume,
                       across_commit=os.environ.get(RESUME_ACROSS_COMMIT_ENV) == "1")
    killed = watch.killed() if watch is not None else None
    if killed is not None and (not cell_log.loaded or (
            killed["arm"], killed["target"], killed["guess"]) in cell_log.records):
        ## Not this run's (no JSONL was resumed), or the solve returned in the instant before
        ## the kill landed and its record stands.
        killed = None
        watch.clear_killed()

    _warm_up_svgd_arms(arms, targets, guesses, cells, metadata)

    if cell_log.loaded and metadata is not None:
        event = dict(host=provenance()["host"], time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                     records_loaded=len(cell_log.records),
                     killed_cell=([killed["arm"], killed["target"], killed["guess"]]
                                  if killed is not None else None))
        if "svgd_warmup_seconds" in metadata:
            event["svgd_warmup_seconds"] = metadata["svgd_warmup_seconds"]
        if cell_log.commit_from is not None:        # TODO(revert after the FULLB mop-up is collected and summarised, ~Dec 20)
            event.update(commit=_code_commit(), commit_from=cell_log.commit_from)
        metadata.update(cell_log.metadata)          # the first programs' values, as recorded
        metadata["resume"] = list(metadata.get("resume", [])) + [event]
        cell_log.note_metadata(metadata)

    for ti in range(n_targets):
        for gi in range(n_guesses):
            if cells is not None and (ti, gi) not in cells:
                continue
            for arm in arms:
                done = cell_log.records.get((arm.name, ti, gi))
                if done is not None:                # recorded by an earlier process
                    records[arm.name].append(done)
                    _abort_on_dead_arm(arm.name, records[arm.name])
                    if progress is not None:
                        progress(arm.name, ti, gi, done)
                    continue
                log_path = os.path.join(scratch_dir, f"{arm.name}_{ti}_{gi}.txt")
                if killed is not None and (killed["arm"], killed["target"], killed["guess"]) \
                        == (arm.name, ti, gi):
                    start_marker = watch.start_marker()
                    if start_marker is not None and (
                            start_marker["arm"], start_marker["target"],
                            start_marker["guess"]) == (arm.name, ti, gi):
                        try:
                            record = _record_killed_cell(
                                arm, ti, gi, killed, start_marker,
                                IterateFile.read(watch.iterate.path, arm.name, ti, gi),
                                targets, guesses, task_gate, tol, relaxed_tol, log_path)
                        except Exception as exc:    # never let one cell kill a sweep
                            record = dict(start_marker["record"], feasible=False,
                                          fail_reason=KILLED_REASON, solver_success=False,
                                          timed_out=True, hit_iteration_cap=False,
                                          wall_time=killed["kill_epoch"] - start_marker["t_solve"],
                                          error=f"{type(exc).__name__}: {exc}")
                        record = cell_log.append(arm.name, record)
                        killed = None
                        watch.clear_killed()
                        records[arm.name].append(record)
                        if progress is not None:
                            progress(arm.name, ti, gi, record)
                        continue
                    ## No start marker for it (cannot happen with the watcher as written, which
                    ## kills only in `solve`): the cell is simply run again.
                    killed = None
                    watch.clear_killed()
                if os.path.exists(log_path):
                    os.remove(log_path)
                record = dict(target=ti, guess=gi)
                if watch is not None:
                    watch.beat(arm.name, ti, gi, "setup")
                t0 = time.time()
                # If a cell wedges somewhere the solver's own caps cannot reach -- program
                # construction, verification, a solve that overruns even the hard cap --
                # dump every thread's stack to the log rather than leaving a silent stall.
                if cell_timeout:
                    watchdog.arm(cell_timeout)
                program = None
                try:
                    program = arm.make_program(targets[ti], guesses[ti][gi], (ti, gi))
                    record["setup_time"] = time.time() - t0
                    record.update(start_diagnostics(program, guesses[ti][gi]))
                    record["correction_bound"] = getattr(program.options, "correction_bound", None)
                    # The paired protocol means starting AT q_init. A formulation whose
                    # variables cannot represent q_init (an analytic chart that does not
                    # cover it) has no paired start to be given, and quietly starting it
                    # from a projection instead is a different experiment -- so the cell
                    # is an immediate failure, by decision, with no solve attempted.
                    # start_q_error is the round-trip residual of expressing q_init in the
                    # arm's own variables; representable arms sit at <=1e-6, the analytic
                    # chart's uncharted region at >=0.4 rad, so the threshold is not
                    # delicate.
                    ##
                    ## One exception, the analytic arm's CLIP BAND: there the variables ARE
                    ## q_init's pose, psi and branch exactly, and only the clipped map returns
                    ## a configuration ~sqrt(2 * clip) rad away. That is a matched start that
                    ## violates the reachability rows -- a general constraint the solver walks
                    ## off -- and ../codebase solves it as one. `UnclippedStartError` re-runs
                    ## the closed form with the clip relaxed to the arccos domain: ~1e-12 in
                    ## the band, radians where the branch genuinely cannot reproduce q_init.
                    unclipped = getattr(program, "UnclippedStartError", None)
                    if (unrepresentable_tol is not None and unclipped is not None
                            and record.get("start_q_error") is not None
                            and record["start_q_error"] > unrepresentable_tol):
                        record["unclipped_start_error"] = unclipped(guesses[ti][gi])
                        record["start_in_clip_band"] = (
                            record["unclipped_start_error"] <= unrepresentable_tol)
                    if (unrepresentable_tol is not None
                            and record.get("start_q_error") is not None
                            and record["start_q_error"] > unrepresentable_tol
                            and not record.get("start_in_clip_band", False)):
                        record["feasible"] = False
                        record["fail_reason"] = "unrepresentable_start"
                        record["solver_success"] = False
                        record["wall_time"] = 0.0
                        record["solver"] = getattr(program.options, "which_solver", None)
                        record = cell_log.append(arm.name, record)
                        records[arm.name].append(record)
                        if progress is not None:
                            progress(arm.name, ti, gi, record)
                        if cell_timeout:
                            watchdog.cancel()
                        continue
                    program.options.file_print_name = log_path
                    if getattr(program.options, "which_solver", None) == "svgd":
                        ## The batched program and a first collision-row evaluation, in
                        ## SETUP: a grasp grid has a new scene per target, and that setup
                        ## must not land in whichever arm's clock happens to run first.
                        record["svgd_prepare_time"] = program.PrepareSvgdSolve()
                    wall_cap = getattr(program.options, "max_wall_time", None)
                    if watch is not None and wall_cap:
                        watch.solve_starting(arm.name, ti, gi, record, wall_cap)
                        program.iterate_sink = watch.iterate.sink(arm.name, ti, gi)
                    start = time.time()
                    result = program.Solve()
                    record["wall_time"] = time.time() - start
                    if watch is not None:
                        watch.beat(arm.name, ti, gi, "post")
                    record["solver_success"] = bool(result.is_success())
                    which = getattr(program.options, "which_solver", "ipopt")
                    record.update(parse_log(log_path, which))
                    diag = solver_diagnostics(result, which)
                    ## Where the solver reports a numeric status, believe it over the log
                    ## text: SNOPT's time limit (INFO 34) has no distinctive exit string and
                    ## NLopt has no log to match at all, so the text rules alone would report
                    ## `timeouts: 0` for a capped run of either.
                    record["timed_out"] = bool(diag["timed_out_status"]
                                               if diag["timed_out_status"] is not None
                                               else is_timeout(record.get("exit")))
                    record["hit_iteration_cap"] = bool(
                        diag["hit_iteration_cap_status"]
                        if diag["hit_iteration_cap_status"] is not None
                        else is_iteration_cap(record.get("exit")))
                    record["hit_eval_cap"] = bool(diag["hit_eval_cap_status"])
                    for key in ("solver", "solution_result", "solver_status",
                                "solver_detail_seconds"):
                        record[key] = diag[key]
                    ## The cross-solver cost measure. No solver reports an iteration count
                    ## through Drake, so this is the only quantity every column carries.
                    record["eval_counts"] = dict(getattr(program, "eval_counts", {}) or {})
                    ## The svgd solver's particle-level quantities; None on every other
                    ## solver, so the key is present on every record.
                    record["svgd"] = diag.get("svgd")
                    verdict = verify(program, result, task_gate, tol,
                                     relaxed_tol=relaxed_tol)
                    record["feasible"] = verdict.feasible
                    record["fail_reason"] = verdict.fail_reason
                    record["feasible_relaxed"] = verdict.feasible_relaxed
                    record["fail_reason_relaxed"] = verdict.fail_reason_relaxed
                    detail = dict(verdict.detail)
                    record["q"] = detail.pop("q", None)
                    ## Stage F: under `lift_q` the returned configuration and the flow's
                    ## own output are different quantities, and their difference is the
                    ## equality residual -- the thing the intervention is measured by. It
                    ## cannot be recomputed later without re-solving, so persist it.
                    if getattr(program, "_LiftingQ", None) is not None and program._LiftingQ():
                        try:
                            x = result.GetSolution(program.lumped_vars)
                            record["q_lift"] = [float(v) for v in x[-program.num_arm_dof:]]
                            record["q_flow"] = [float(v) for v in
                                                np.asarray(program.VarsToQ(x), dtype=float)]
                        except Exception:
                            record["q_lift"] = record["q_flow"] = None
                    ## Promoted out of `detail` because it is the quantity the success
                    ## criterion is argued over, and it should be one key away in every
                    ## record rather than nested.
                    record["max_violation"] = detail.pop("max_violation", None)
                    for key in ("correction_inf", "z_norm", "flow_neg_log_density"):
                        record[key] = _finite(detail.pop(key, None))
                    record["detail"] = detail
                    if verdict.feasible:
                        record["cost"] = reported_cost(program, result, arm.weight)
                    ## The solver returned, but with nothing usable: `verify` scores an absent
                    ## or non-finite solution as fail_reason="nan" and q is None. That is not
                    ## an error path -- Drake reports kSolverSpecificError and returns normally
                    ## -- so the `except` below never sees it, and until 2026-09-18 the iterate
                    ## the solve had reached was silently dropped. Score it the same way.
                    elif record["fail_reason"] == "nan" and record.get("q") is None:
                        _recover_from_last_iterate(program, record, task_gate, tol,
                                                   relaxed_tol)
                except Exception as exc:            # never let one cell kill a sweep
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    record["feasible"] = False
                    record["fail_reason"] = "error"
                    record["wall_time"] = time.time() - t0
                    # The solve is lost, but the point it had need not be: score the last
                    # iterate the solver reached exactly as a returned solution would be.
                    # A cell that died on a feasible point is then still visible as one.
                    _recover_from_last_iterate(program, record, task_gate, tol, relaxed_tol)
                finally:
                    if cell_timeout:
                        watchdog.cancel()
                ## The options Drake was ACTUALLY handed, captured from the first program of
                ## each arm that got as far as configuring a solver. A run's metadata records
                ## `--set` overrides, which does not cover an ADOPTED DEFAULT -- those reach
                ## the solver while leaving no trace in the record, so a later reader cannot
                ## tell a run at today's defaults from one at Drake's. Keyed per arm because
                ## the numerical arm carries its own ProgramOptions.
                emitted = getattr(program, "emitted_solver_options", None)
                if emitted and metadata is not None:
                    metadata.setdefault("solver_options_emitted", {}).setdefault(
                        arm.name, emitted)
                ## Likewise the cross-robot settings each arm ACTUALLY built with (home
                ## pose, q bounds, grasp start and box centre, trust radius): `overrides`
                ## records only that `legacy_robot_settings` was asked for. Per arm, since
                ## the joint-space arm carries bounds the learned arm does not.
                settings = getattr(program, "RobotSettings", None)
                if settings is not None and metadata is not None:
                    try:
                        metadata.setdefault("robot_settings", {}).setdefault(
                            arm.name, settings())
                    except Exception as exc:        # a record, never a reason to die
                        metadata.setdefault("robot_settings", {}).setdefault(
                            arm.name, {"error": f"{type(exc).__name__}: {exc}"})
                if program is not None:
                    program.iterate_sink = None
                if watch is not None:
                    watch.beat(arm.name, ti, gi, "post")
                record = cell_log.append(arm.name, record)
                cell_log.note_metadata(metadata)
                records[arm.name].append(record)
                _abort_on_dead_arm(arm.name, records[arm.name])
                if progress is not None:
                    progress(arm.name, ti, gi, record)

        _write_summary(records, arms, n_targets, n_guesses, out_path, metadata,
                       partial=(ti < n_targets - 1))

    if stalls is not None:
        watchdog.cancel()
        stalls.close()
    cell_log.discard()                          # the summary now holds every record
    if watch is not None:
        watch.beat("-", -1, -1, "done")
        watch.close()
    _roll_up_logs(scratch_dir, log_dir)
    return records


## How many identical, instantaneous errors at the head of an arm's records are taken as
## proof that the arm is misconfigured rather than merely failing.
_DEAD_ARM_STREAK = 3


def _recover_from_last_iterate(program, record, task_gate, tol, relaxed_tol):
    """Score `program.last_iterate` into `record` under the `recovered_*` keys.

    Two callers, and they are different failures with the same remedy. One is a cell that
    raised: the solve is lost but the point it had reached need not be. The other is a cell
    where the SOLVER RETURNED NORMALLY AND GAVE NOTHING -- Drake hands back
    `kSolverSpecificError` with an empty solution, `verify` scores that as `fail_reason="nan"`,
    and `q` is None. NLopt does this whenever its augmented Lagrangian's inner solve ends in a
    state AUGLAG treats as a failure, which on this problem means LD_SLSQP as the inner
    optimizer or any truncated inner solve (`local_optimizer_max_eval`). Measured 2026-09-18:
    such a cell had already run 1,390-3,184 network Jacobians, so there is a real iterate
    there, and without this it was discarded -- leaving the cell uninformative about whether
    the setting moved the solve TOWARDS feasibility, which is the only signal a column sitting
    at the floor has.

    Thomas's standing rule is that an abnormal exit keeps its iterate ("I don't like the idea
    of messing with QAndPose to force kill it, since then we don't get an intermediate
    solution?"), and a solve that returns nothing is an abnormal exit by any reading.

    The `recovered_*` keys are deliberately separate from the verdict keys: the cell still
    FAILED, and success is only ever scored from the point the solver actually returned.
    """
    last = getattr(program, "last_iterate", None) if program is not None else None
    if last is None:
        return
    try:
        verdict = verify(program, None, task_gate, tol, x_lumped=last,
                         relaxed_tol=relaxed_tol)
        record["recovered_feasible"] = verdict.feasible
        record["recovered_fail_reason"] = verdict.fail_reason
        record["recovered_feasible_relaxed"] = verdict.feasible_relaxed
        detail = dict(verdict.detail)
        record["recovered_q"] = detail.pop("q", None)
        ## Promoted out of the nested detail for the same reason max_violation is on the
        ## returned point: it is the quantity a floor-level column is read by.
        record["recovered_max_violation"] = detail.get("max_violation")
        record["recovered_detail"] = detail
    except Exception as exc:
        record["recovered_error"] = f"{type(exc).__name__}: {exc}"


def _abort_on_dead_arm(name, recs):
    """Fail loudly when an arm cannot be constructed at all, instead of scoring it zero.

    This has now cost two whole columns of a cluster campaign. `--set
    correction_cost_weight=10` raised `AttributeError: no attribute 'correction'` inside
    every baseline program's construction, and `--set
    ipopt_nlp_scaling_method=equilibration-based` raised `RuntimeError: Error setting
    IPOPT string option` (Drake's IPOPT is built without the HSL MC19 routine it needs).
    Both scored 0 of every cell at about 10 ms each and were only caught during analysis,
    after the compute had been spent.

    The signature is unmistakable and worth trapping: a *configuration* error is
    deterministic, so it is byte-identical on every cell and returns instantly, whereas a
    genuine numerical failure varies between cells and costs real time. Requiring the
    streak to start at the arm's very first record keeps a sporadic mid-run exception from
    tripping it.
    """
    if len(recs) != _DEAD_ARM_STREAK:
        return
    errs = [r.get("error") for r in recs]
    if not all(errs) or len(set(errs)) != 1:
        return
    if any((r.get("wall_time") or 0.0) > 1.0 for r in recs):
        return
    raise SystemExit(
        f"benchmark: arm {name!r} failed identically on its first {_DEAD_ARM_STREAK} "
        f"cells in under a second each -- this is a misconfiguration, not a hard problem, "
        f"and the run would score the whole column zero. Fix it and re-run.\n"
        f"    {errs[0]}")


def summarise(records, arms, n_targets, n_guesses):
    summary = {}
    for arm in arms:
        recs = records[arm.name]
        ok = [r for r in recs if r.get("feasible")]
        per_target = [[bool(r.get("feasible")) for r in recs if r["target"] == t]
                      for t in range(n_targets)]
        modes = {}
        for r in recs:
            if not r.get("feasible"):
                modes[r.get("fail_reason", "?")] = modes.get(r.get("fail_reason", "?"), 0) + 1
        summary[arm.name] = dict(
            n=len(recs),
            successes=len(ok),
            success_rate=len(ok) / len(recs) if recs else float("nan"),
            success_ci=bootstrap_success_ci(per_target),
            solver_successes=sum(1 for r in recs if r.get("solver_success")),
            timeouts=sum(1 for r in recs if r.get("timed_out")),
            iteration_capped=sum(1 for r in recs if r.get("hit_iteration_cap")),
            fail_reasons=modes,
            mean_wall_time=_mean(recs, "wall_time", ok_only=False),
            mean_wall_time_success=_mean(ok, "wall_time", ok_only=False),
            mean_setup_time=_mean(recs, "setup_time", ok_only=False),
            mean_iterations=_mean(ok, "iterations", ok_only=False),
            mean_jacobian_evals=_mean(ok, "jacobian_evals", ok_only=False),
            ## The cross-solver cost columns. `mean_iterations` is nan under NLopt, which
            ## reports no iteration count at all -- these are what that column is read
            ## against there, and they cross-validate it under IPOPT and SNOPT.
            mean_map_jacobians=_mean([_flat_counts(r) for r in ok], "map_jacobian",
                                     ok_only=False),
            mean_map_forwards=_mean([_flat_counts(r) for r in ok], "map_forward",
                                    ok_only=False),
            ## The svgd solver's own columns, over ALL cells of the arm (a failure's
            ## feasible-particle count and collision time are as informative as a
            ## success's). nan on an arm that did not run svgd, so every summary carries
            ## the keys.
            median_n_feasible_particles=_median([_flat_svgd(r) for r in recs], "n_feasible"),
            mean_svgd_steps=_mean([_flat_svgd(r) for r in recs], "iterations", ok_only=False),
            mean_collision_seconds=_mean([_flat_svgd(r) for r in recs], "collision_seconds",
                                         ok_only=False),
            eval_capped=sum(1 for r in recs if r.get("hit_eval_cap")),
            mean_cost=_mean(ok, "cost", ok_only=False),
            median_cost=_median(ok, "cost"),
            solved_within_k=solved_within_k(per_target),
            ## The same grid scored with the program's constraint tolerance relaxed to
            ## the task gate's, reported alongside rather than instead of the strict
            ## count. Which of the two the paper's success criterion should be is open;
            ## `max_violation` per record lets any other threshold be applied later.
            successes_relaxed=sum(1 for r in recs if r.get("feasible_relaxed")),
            success_rate_relaxed=(sum(1 for r in recs if r.get("feasible_relaxed"))
                                  / len(recs) if recs else float("nan")),
            success_ci_relaxed=bootstrap_success_ci(
                [[bool(r.get("feasible_relaxed")) for r in recs if r["target"] == t]
                 for t in range(n_targets)]),
            solved_within_k_relaxed=solved_within_k(
                [[bool(r.get("feasible_relaxed")) for r in recs if r["target"] == t]
                 for t in range(n_targets)]),
            ## Cells the relaxation turns from failure into success -- the size of the
            ## definitional question, per run.
            relaxation_gain=sum(1 for r in recs
                                if r.get("feasible_relaxed") and not r.get("feasible")),
            median_max_violation=_median(recs, "max_violation"),
            median_clip_distance=_median(recs, "clip_distance"),
            median_start_q_error=_median(recs, "start_q_error"),
            max_start_q_error=_max(recs, "start_q_error"),
            median_start_z_norm=_median(recs, "start_z_norm"),
            median_correction_inf=_median(ok, "correction_inf"),
            correction_binding=_binding_fraction(ok),
            median_z_norm=_median(ok, "z_norm"),
        )

    # Cost is only comparable on cells every formulation solved: each arm's success set
    # is a different, self-selected subset of the problems.
    common = [i for i in range(len(records[arms[0].name]))
              if all(records[a.name][i].get("feasible") for a in arms)]
    summary["_common_cells"] = common
    summary["_common"] = {}
    for arm in arms:
        recs = [records[arm.name][i] for i in common]
        summary["_common"][arm.name] = dict(
            n=len(recs),
            mean_cost=_mean(recs, "cost", ok_only=False),
            median_cost=_median(recs, "cost"),
            mean_wall_time=_mean(recs, "wall_time", ok_only=False),
            mean_iterations=_mean(recs, "iterations", ok_only=False),
            mean_jacobian_evals=_mean(recs, "jacobian_evals", ok_only=False),
        )

    summary["_mcnemar"] = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            sa = [bool(r.get("feasible")) for r in records[a.name]]
            sb = [bool(r.get("feasible")) for r in records[b.name]]
            summary["_mcnemar"][f"{a.name} vs {b.name}"] = mcnemar_exact(sa, sb)
    return summary


def _flat_counts(record):
    """A record's `eval_counts` as a flat dict, so `_mean` can read it like any other key."""
    return dict(record.get("eval_counts") or {})


def _flat_svgd(record):
    """A record's `svgd` block as a flat dict; empty on a Drake-solver record, so `_mean`
    and `_median` see no values and return nan."""
    return dict(record.get("svgd") or {})


def _mean(recs, key, ok_only=True):
    vals = [r[key] for r in recs if r.get(key) is not None]
    return float(np.mean(vals)) if vals else float("nan")


def _median(recs, key):
    vals = [r[key] for r in recs if r.get(key) is not None]
    return float(np.median(vals)) if vals else float("nan")


def _max(recs, key):
    vals = [r[key] for r in recs if r.get(key) is not None]
    return float(np.max(vals)) if vals else float("nan")


def _binding_fraction(recs, tol=1e-6):
    """Fraction of solutions sitting on the correction box.

    The number that decides whether widening `correction_bound` is worth measuring: a
    correction pinned at its bound is the chart error the box refused to absorb."""
    vals = [(r["correction_inf"], r["correction_bound"]) for r in recs
            if r.get("correction_inf") is not None and r.get("correction_bound")]
    if not vals:
        return float("nan")
    return float(np.mean([c >= b - tol for c, b in vals]))


def _log_scratch_dir(log_dir):
    """Where the per-cell solver logs are written while a run is in flight.

    One 20 KB file per (cell x arm) is the shared-filesystem anti-pattern SuperCloud's
    own guidance names: a campaign accumulated 35,596 of them, 87% of every archive's
    file count, and made a routine collection metadata-bound at thirty minutes instead
    of three. They are written to node-local $TMPDIR instead and rolled into a single
    archive per run by `_roll_up_logs`.

    The subdirectory is keyed on the run's tag AND the pid because $TMPDIR is per-node,
    not per-process, and a node runs several workers at once (PROCS=8 in this campaign).
    Without a scratch directory -- a laptop run, say -- the logs stay in `log_dir` and
    are rolled up in place, so behaviour is identical either way apart from where the
    intermediate files live.
    """
    tmp = os.environ.get("TMPDIR")
    if not tmp or not os.path.isdir(tmp):
        return log_dir
    scratch = os.path.join(tmp, "solver_logs",
                           f"{os.path.basename(log_dir)}_{os.getpid()}")
    os.makedirs(scratch, exist_ok=True)
    return scratch


def _roll_up_logs(scratch, log_dir):
    """Collapse a run's per-cell solver logs into one `solver_logs.tar.gz`.

    Called once at the end of a run. Measured at 3.7x compression on real IPOPT logs,
    so the archive is both a single file and a quarter of the bytes; the per-cell logs
    remain individually recoverable with `tar xf`, which is what keeps this a storage
    change rather than a loss of diagnostic detail.

    Failure here must never lose a run: the summary is already written by the time this
    is called, and the logs are a diagnostic. So any error leaves the loose files where
    they are and reports, rather than raising into the caller.
    """
    files = sorted(glob.glob(os.path.join(scratch, "*.txt")))
    if not files:
        if scratch != log_dir:
            shutil.rmtree(scratch, ignore_errors=True)
        return None
    archive = os.path.join(log_dir, "solver_logs.tar.gz")
    try:
        os.makedirs(log_dir, exist_ok=True)
        with tarfile.open(archive, "w:gz") as tar:
            for f in files:
                tar.add(f, arcname=os.path.basename(f))
    except OSError as exc:                     # out of space, unwritable dir, ...
        print(f"warning: could not roll up solver logs into {archive}: {exc}")
        return None
    for f in files:
        os.remove(f)
    if scratch != log_dir:
        shutil.rmtree(scratch, ignore_errors=True)
    return archive


def _write_summary(records, arms, n_targets, n_guesses, out_path, metadata, partial):
    payload = dict(metadata=metadata or {}, n_targets=n_targets, n_guesses=n_guesses,
                   summary=summarise(records, arms, n_targets, n_guesses),
                   records=records)
    path = out_path + ".partial" if partial else out_path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    if not partial and os.path.exists(out_path + ".partial"):
        os.remove(out_path + ".partial")
    return path


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def print_table(summary, arm_names):
    header = (f"{'formulation':<14} {'success':>10} {'95% CI':>16} {'solver ok':>10} "
              f"{'t/out':>6} {'i/cap':>6} {'iters':>8} {'jac':>8} {'wall(s)':>9} {'cost':>8}")
    print(header)
    print("-" * len(header))
    for name in arm_names:
        s = summary[name]
        lo, hi = s["success_ci"]
        print(f"{name:<14} {s['successes']:>4}/{s['n']:<5} [{lo:.2f}, {hi:.2f}]".ljust(42)
              + f"{s['solver_successes']:>10} {s['timeouts']:>6} "
              f"{s.get('iteration_capped', 0):>6} "
              f"{s['mean_iterations']:>8.0f} {s['mean_jacobian_evals']:>8.0f} "
              f"{s['mean_wall_time']:>9.2f} {s['median_cost']:>8.2f}")
    print(f"\ncost on the {len(summary['_common_cells'])} cells every formulation solved:")
    for name in arm_names:
        c = summary["_common"][name]
        print(f"  {name:<14} mean {c['mean_cost']:>8.3f}  median {c['median_cost']:>8.3f}  "
              f"wall {c['mean_wall_time']:>7.2f}  jac {c['mean_jacobian_evals']:>7.0f}")
    print("\npaired McNemar (exact, two-sided):")
    for pair, m in summary["_mcnemar"].items():
        print(f"  {pair:<34} {m['a_only']:>4} / {m['b_only']:<4}  p = {m['p']:.3g}")
    print("\nstart fidelity (|q(start) - q_init|, and how far the start was clipped):")
    for name in arm_names:
        s = summary[name]
        print(f"  {name:<14} median {s['median_start_q_error']:>8.4f}  "
              f"max {s['max_start_q_error']:>8.4f}  clip {s['median_clip_distance']:>8.4f}  "
              f"|z| at start {s['median_start_z_norm']:>7.3f}")
    print("\nat the solution:  |q_c| against its box, and ||z||:")
    for name in arm_names:
        s = summary[name]
        print(f"  {name:<14} median |q_c| {s['median_correction_inf']:>8.4f}  "
              f"on the box {s['correction_binding']:>6.2f}  ||z|| {s['median_z_norm']:>7.3f}")
    print("\nfailure modes:")
    for name in arm_names:
        print(f"  {name:<14} {summary[name]['fail_reasons']}")
