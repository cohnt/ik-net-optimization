"""Assert the solver axis reports what it claims to, under all three solver classes.

There is no test suite in this repo; run this by hand:

    python tests/test_solver_plumbing.py

**The axis is three method classes, not three vendors.** IPOPT is an interior-point
method, SNOPT is SQP, and AL-SVGD (`svgd`) is the augmented Lagrangian. NLopt was removed on
2026-12-29 (tag `archive/nlopt`), and a guard here keeps it rejected.

What this file protects, each learned by the thing being possible:

  * `parse_log` used to match only IPOPT's format, so a SNOPT run reported `None` for
    iterations, the evaluation counts, `solver_seconds` and `exit`. Iterations is the
    hardware-independent number every result is told in, so the axis meant nothing. The
    SNOPT parse is checked against a print file this test actually produces.
  * `Solve()` used to be two bare `if`s, so any `which_solver` outside {ipopt, snopt}
    left `solver` unbound and died with `UnboundLocalError` several lines later --
    reachable from `--set which_solver=`, which bypasses argparse's `choices`.
  * No solver reports an iteration count through Drake -- `SnoptSolverDetails` has `info`
    and `solve_time` but no count -- so the program counts map evaluations itself.

Tiers (tests/_tiers.py): the default `fast` runs in ~40 s on one CPU core; `slow` (~75 s,
CPU ok) holds the three solve-and-report cells uncapped, each running to its 20 s clock.
"""
import argparse
import contextlib
import io
import os
import sys
import tempfile
from dataclasses import replace
from functools import partial

import numpy as np
from pydrake.solvers import SnoptSolver

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.benchmark as bm                                              # noqa: E402
from src.generic_program import NLOPT_REMOVED, ProgramOptions, SolverArg  # noqa: E402
from src.utils import BuildEnv, HiddenPrints                            # noqa: E402
from src.panda_program import PandaIKProgram                            # noqa: E402
import _tiers                                                           # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(REPO, "models/panda/panda_finray_collision_hardened.yaml")
FAILURES = []
CHECKS = [0]
_TARGET = []

def check(name, condition, detail=""):
    CHECKS[0] += 1
    if condition:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}\n          {detail}")
        FAILURES.append(name)


def build(options, target):
    with HiddenPrints():
        diagram = BuildEnv(meshcat=None, directives_file=SCENE)
        p = PandaIKProgram(diagram, options=options, model=_tiers.upstream_panda_chart())
        p.create_prog(target)
    return p


def a_reachable_target(options):
    """A target the way the benchmark makes them: the gripper pose of a real configuration.

    A fabricated pose could be unreachable, and a solver failing for that reason would
    tell us nothing about the plumbing.

    Memoised on nothing: the pose is the FK of `panda_hand` (a fixed frame) at a seed-0 draw
    over the PLANT's position limits, so no `options` field can change it (and every caller
    passes the defaults). The sampler program is ~2 s to build and was built once per check.
    """
    if not _TARGET:
        _TARGET.append(_sample_reachable_target(options))
    return _TARGET[0].copy()


def _sample_reachable_target(options):
    with HiddenPrints():
        diagram = BuildEnv(meshcat=None, directives_file=SCENE)
        sampler = PandaIKProgram(diagram, options=options, model=_tiers.upstream_panda_chart())
        sampler.create_prog()
    rng = np.random.default_rng(0)
    q = rng.uniform(sampler.plant.GetPositionLowerLimits(),
                    sampler.plant.GetPositionUpperLimits())
    translation, wxyz = sampler.fk(q)
    return np.concatenate([translation, wxyz])


def test_nlopt_is_rejected():
    """NLopt was removed (tag `archive/nlopt`); every way of asking for it must say so."""
    print("\n--- NLopt is rejected, naming the archive tag ---")
    check("the message names the archive tag", "archive/nlopt" in NLOPT_REMOVED, NLOPT_REMOVED)
    try:
        ProgramOptions(which_solver="nlopt")
        check("ProgramOptions(which_solver='nlopt') raises", False, "constructed")
    except ValueError as exc:
        check("ProgramOptions(which_solver='nlopt') raises", "archive/nlopt" in str(exc), str(exc))
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", type=SolverArg, choices=["ipopt", "snopt", "svgd"])
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            parser.parse_args(["--solver", "nlopt"])
        check("--solver nlopt is refused", False, "parsed")
    except SystemExit:
        check("--solver nlopt is refused", "archive/nlopt" in stderr.getvalue(), stderr.getvalue())
    ## The mutation path, which __post_init__ never sees.
    p = build(ProgramOptions(), a_reachable_target(ProgramOptions()))
    p.options.which_solver = "nlopt"
    try:
        p.Solve()
        check("Solve() refuses a mutated which_solver='nlopt'", False, "returned")
    except ValueError as exc:
        check("Solve() refuses a mutated which_solver='nlopt'", "archive/nlopt" in str(exc), str(exc))


def test_svgd_options_emit_nothing_through_drake_branches():
    """`which_solver="svgd"` with every svgd_* enum moved off its default must leave both
    Drake option builders BYTE-IDENTICAL to a default ProgramOptions.

    The svgd fields are inert on the Drake path by construction (none is read by
    `_IpoptOptions` or `_SnoptOptions`); this pins it, so a later field
    that leaks into a Drake branch changes an archived column's configuration visibly
    rather than silently. The enum refusals are checked here too: a bad `--set` must die
    at `ProgramOptions(...)`, before the first cell, not land as a column of instant
    failures from inside run_grid's per-cell `except`.
    """
    print("\n--- svgd: inert on every Drake branch, refused at the door ---")
    target = a_reachable_target(ProgramOptions())
    p = build(ProgramOptions(), target)
    builders = ("Ipopt", "Snopt")
    baseline = {name: dict(getattr(p, f"_{name}Options")()[1].options) for name in builders}
    p.options = ProgramOptions(which_solver="svgd", svgd_constraint_inside_kernel=True, svgd_n=7,
                               svgd_dtype="float64", svgd_paired_init="native",
                               svgd_kernel="none", svgd_warmup="cem", svgd_lr=1.0,
                               svgd_outer_iters=3, svgd_compile=True, svgd_seed=11)
    for name in builders:
        emitted = dict(getattr(p, f"_{name}Options")()[1].options)
        check(f"svgd fields emit nothing through _{name}Options",
              emitted == baseline[name],
              f"default emitted {baseline[name]}\n          svgd emitted {emitted}")
    for bad in ({"svgd_method": "foo"}, {"svgd_dtype": "bf16"}, {"svgd_paired_init": "clip"},
                {"svgd_kernel": "rbf"}, {"svgd_warmup": "yes"}, {"svgd_n": 0}):
        try:
            ProgramOptions(**bad)
            check(f"ProgramOptions refuses {bad}", False, "constructed without raising")
        except ValueError as exc:
            check(f"ProgramOptions refuses {bad}", next(iter(bad)) in str(exc), str(exc))


def test_unknown_solver_raises_clearly():
    print("\n--- an unknown solver fails loudly ---")
    target = a_reachable_target(ProgramOptions())
    p = build(ProgramOptions(which_solver="cplex"), target)
    try:
        p.Solve()
        check("unknown which_solver raises", False, "Solve() returned instead of raising")
    except ValueError as exc:
        check("unknown which_solver raises ValueError naming the valid set",
              "cplex" in str(exc) and "ipopt" in str(exc), str(exc))
    except Exception as exc:
        check("unknown which_solver raises ValueError, not something else", False,
              f"{type(exc).__name__}: {exc}  <- UnboundLocalError is the old bug")


def test_each_solver_solves_and_reports(solver, capped=False):
    """`capped` (the fast tier) stops the solve at an iteration budget, the 20 s clock kept
    as the backstop: `max_iter = 5` on the Drake solvers (IPOPT max_iter, SNOPT majors)
    and 2 outer steps of an N=8 swarm on svgd (whose `max_iter` would REPLACE
    `svgd_outer_iters`; an N=64 outer step is ~5.5 s on one CPU core). Nothing below asserts
    convergence: every check is the reporting contract, which a solve stopped at a budget
    meets as one stopped by the clock does."""
    print(f"\n--- {solver}: solve, report, and keep the iterate"
          f"{' (capped)' if capped else ''} ---")
    log = os.path.join(REPO, f"results/_test_solver_{solver}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cap = {}
    if capped:
        cap = dict(svgd_outer_iters=2, svgd_n=8) if solver == "svgd" else dict(max_iter=5)
    opts = ProgramOptions(which_solver=solver, max_wall_time=20.0,
                          file_print_name=log, collision_avoidance=True, **cap)
    target = a_reachable_target(ProgramOptions())
    p = build(opts, target)
    with HiddenPrints():
        result = p.Solve()

    check(f"{solver}: Solve() returned a result", result is not None)
    ## Every solver calls EvalVisualizationCallbacks inside its objective evaluation, so
    ## the last-iterate recovery that every abnormal exit depends on works unchanged under
    ## all three. If a solver ever stops doing that, this is where it shows up.
    check(f"{solver}: last_iterate was recorded",
          getattr(p, "last_iterate", None) is not None,
          "an abnormal exit could not be verified from the point the solver had")

    counts = getattr(p, "eval_counts", {})
    if solver == "svgd":
        ## The svgd solver counts one `map_forward` per BATCHED pass (see
        ## IKFlowProgram.ResetEvalCounts). `map_jacobian` is NOT required here: this cell is
        ## the joint-space arm, whose configuration map is the identity, and the batched
        ## solver differentiates its rows in closed form -- there is no map Jacobian to count.
        check("svgd: the swarm was evaluated through the counted funnel (map_forward)",
              counts.get("map_forward", 0) > 0, f"eval_counts={counts}")
    else:
        check(f"{solver}: map_jacobian was counted",
              counts.get("map_jacobian", 0) > 0,
              f"eval_counts={counts}")
    check(f"{solver}: the visualization callback fired",
          counts.get("callback", 0) > 0, f"eval_counts={counts}")

    parsed = bm.parse_log(log, solver)
    diag = bm.solver_diagnostics(result, solver)
    if solver == "svgd":
        ## Not a Drake solver: `is_success()` is deliberately NOT required (this is a
        ## plumbing test, not a quality one). What IS required is the harness contract -- a
        ## log in the svgd format with an outer-iteration count and an exit line, a
        ## diagnostics block, and a result the rest of the harness can read.
        check("svgd: the svgd details block is present in the diagnostics",
              diag.get("svgd") is not None, str(diag))
        check("svgd: the particle count is recorded",
              (diag.get("svgd") or {}).get("n_particles", 0) >= 1, str(diag.get("svgd")))
        check("svgd: get_x_val() is the full decision vector in Drake order",
              len(result.get_x_val()) == p.prog.num_vars(),
              f"{len(result.get_x_val())} vs {p.prog.num_vars()}")
        check("svgd: the budget flags are decoded numerically, not from log text",
              diag["timed_out_status"] is not None
              and diag["hit_iteration_cap_status"] is not None, str(diag))
    check(f"{solver}: parse_log recovered an iteration count",
          parsed["iterations"] is not None and parsed["iterations"] > 0,
          f"{parsed} -- this is the defect the solver axis was blocked on")
    check(f"{solver}: parse_log recovered the exit line",
          parsed["exit"] is not None, str(parsed))
    if solver == "snopt":
        check("snopt: the exit line is the SOLVE's, not the SNMEMA memory pass's",
              parsed["exit"] != "finished successfully",
              f"got {parsed['exit']!r}; the print file opens with "
              f"'SNMEMA EXIT 100 -- finished successfully', so matching a bare EXIT "
              f"reports the memory estimation and calls a failed solve a success")
        check("snopt: minor iterations are recorded separately from majors",
              parsed["minor_iterations"] is not None
              and parsed["minor_iterations"] >= parsed["iterations"],
              f"{parsed} -- `iterations` must be MAJORS, to match what IPOPT counts")
        check("snopt: a numeric INFO is recovered from the details object",
              diag["solver_status"] is not None, str(diag))
        check("snopt: solve_time comes from the details object",
              diag["solver_detail_seconds"] is not None, str(diag))
    check(f"{solver}: the record carries which solver produced it",
          diag["solver"] == solver, str(diag))
    check(f"{solver}: Drake's solver-neutral solution_result is recorded",
          diag["solution_result"] is not None, str(diag))


## Every knob the settings sweep moves, with the string the SOLVER ITSELF prints when the
## value has landed. The `expect` column is not decoration: `Timing Level` was set for the
## life of this repo and silently did nothing, and while adding these, `Hessian updates`
## turned out to be inert in the full-memory mode this problem size selects and
## `linear_solver=mumps` turned out not to exist in Drake's IPOPT at all. An option that
## SetOption accepts is NOT an option that took effect, and only the echo tells them apart.
IPOPT_ECHO_KNOBS = {
    "ipopt_limited_memory_max_history": (25, "limited_memory_max_history"),
    "ipopt_limited_memory_update_type": ("sr1", "limited_memory_update_type"),
    "ipopt_alpha_for_y": ("bound-mult", "alpha_for_y"),
    "ipopt_recalc_y": ("yes", "recalc_y"),
    "ipopt_bound_relax_factor": (0.0, "bound_relax_factor"),
    ## IPOPT's REAL convergence test, as opposed to the `acceptable_*` early stop. Never
    ## set before, so IPOPT converged at 1e-4 constraint violation while the SQP column it
    ## is compared against was held to 1e-6.
    "ipopt_tol": (1e-6, "tol"),
    "ipopt_constr_viol_tol": (1e-6, "constr_viol_tol"),
    "ipopt_dual_inf_tol": (1e-6, "dual_inf_tol"),
    "ipopt_compl_inf_tol": (1e-6, "compl_inf_tol"),
    ## Read only under mu_strategy=monotone, so the sweep entry has to pass both. Set alone
    ## it is echoed `used = no`, which is exactly the silent-no-op this test exists to catch.
    "ipopt_mu_init": (1.0, "mu_init"),
    ## The step-rejection family, which stage STEP sweeps. These were plumbed and left
    ## unverified for the life of the branch: `test_no_step_rejection_knob_is_set_by_default`
    ## below proves only that they are UNSET by default, which says nothing about whether
    ## setting one reaches IPOPT. All three are read unconditionally by the filter
    ## line-search acceptor (IpFilterLSAcceptor.cpp:212-223) and the backtracking line search
    ## (IpBacktrackingLineSearch.cpp:218), so unlike `mu_init` none needs a companion option
    ## -- but that is an argument from the source, and this is the measurement.
    ##
    ## Usedness is set on RETRIEVAL, not per value, so proving the knob lands at one value
    ## proves it for all of them. The values here are the ones stage STEP actually fields.
    "ipopt_theta_max_fact": (1.0, "theta_max_fact"),
    "ipopt_watchdog_trigger": (0, "watchdog_shortened_iter_trigger"),
    "ipopt_max_soc": (8, "max_soc"),
}
SNOPT_ECHO_KNOBS = {
    "snopt_hessian_frequency": (50, "Hessian frequency......        50"),
    ## The TOTAL minor budget (INFO 31), echoed as "Iteration limit" -- singular, and a
    ## different option from "Minor iterations limit", which is per QP subproblem.
    "snopt_iterations_limit": (123456, "Iteration limit........    123456"),
    "snopt_elastic_weight": (100.0, "Elastic weight.........  1.00E+02"),
    "snopt_crash_option": (0, "Crash option...........         0"),
    ## SNOPT capitalises the second word here and nowhere else nearby.
    "snopt_proximal_point_method": (2, "Proximal Point method..         2"),
    ## Step rejection, SNOPT's side. The dot counts differ between the two -- seven after
    ## `limit` for the step limit and eight for the violation limit -- because SNOPT pads the
    ## label to a fixed width, so these strings cannot be written by analogy from each other.
    "snopt_major_step_limit": (0.5, "Major step limit.......  5.00E-01"),
    "snopt_violation_limit": (1.0, "Violation limit........  1.00E+00"),
    ## Fielded by stage SNOPTTUNE, which chooses SNOPT's own configuration, so these have to
    ## be proven to land for the same reason the step-rejection five did.
    "snopt_linesearch_tolerance": (0.99, "Linesearch tolerance...   0.99000"),
    "snopt_major_optimality_tol": (1e-8, "Major optimality tol...  1.00E-08"),
    ## A VALUELESS keyword: passing 0 turns it on exactly as 1 does, so it is emitted only
    ## when True and the echo prints the label with an EMPTY value field. Verification is
    ## therefore the presence of the line at all -- it is absent from a default run, which is
    ## what makes presence sufficient. Note the two spaces after the abbreviating period.
    "snopt_nonderivative_linesearch": (True, "Nonderiv.  linesearch.."),
}


def _solve_once_capturing_log(opts, target, path):
    """One real solve, kept to a couple of iterations -- the echo is written at startup."""
    if os.path.exists(path):
        os.remove(path)
    opts = replace(opts, file_print_name=path, max_iter=3, max_wall_time=20.0)
    p = build(opts, target)
    with HiddenPrints():
        p.Solve()
    return open(path).read() if os.path.exists(path) else ""


def test_new_knobs_reach_the_solver():
    """Assert from the solver's own parameter echo, never from SetOption not raising."""
    print("\n--- every swept knob actually lands (read back from the solver's echo) ---")
    target = a_reachable_target(ProgramOptions())
    log_dir = tempfile.mkdtemp(prefix="solver_echo_")

    ipopt_sets = {name: value for name, (value, _) in IPOPT_ECHO_KNOBS.items()}
    ipopt_sets["ipopt_mu_strategy"] = "monotone"
    text = _solve_once_capturing_log(
        ProgramOptions(which_solver="ipopt", **ipopt_sets), target,
        os.path.join(log_dir, "ipopt.txt"))
    for field_name, (value, option) in IPOPT_ECHO_KNOBS.items():
        ## IPOPT's user-options block has a `used` column, and `no` means it was accepted
        ## and then ignored -- which is a failure for our purposes, not a pass.
        line = next((ln.strip() for ln in text.splitlines()
                     if ln.strip().startswith(option + " =")), None)
        check(f"ipopt: {field_name} reaches the solver and is used",
              line is not None and line.endswith("yes"),
              f"echo line was {line!r}")

    snopt_sets = {name: value for name, (value, _) in SNOPT_ECHO_KNOBS.items()}
    text = _solve_once_capturing_log(
        ProgramOptions(which_solver="snopt", **snopt_sets), target,
        os.path.join(log_dir, "snopt.txt"))
    for field_name, (value, expect) in SNOPT_ECHO_KNOBS.items():
        check(f"snopt: {field_name} reaches the solver",
              expect in text, f"expected {expect!r} in the parameter echo")

    ## The valueless keyword gets its own solve, because its whole point is that it cannot
    ## be turned off by passing a value -- so it must not ride along with the others.
    off = _solve_once_capturing_log(ProgramOptions(which_solver="snopt"), target,
                                    os.path.join(log_dir, "ls_off.txt"))
    on = _solve_once_capturing_log(
        ProgramOptions(which_solver="snopt", snopt_nonderivative_linesearch=True), target,
        os.path.join(log_dir, "ls_on.txt"))
    check("snopt: the line search is derivative-based by default",
          "Derivative linesearch" in off, "default echo did not name the line search")
    check("snopt: snopt_nonderivative_linesearch switches the line search",
          "Nonderiv." in on and "Derivative linesearch" not in on,
          "the echo still shows a derivative line search")


def test_no_step_rejection_knob_is_set_by_default():
    """The step-rejection family is a separate question and must stay at solver defaults.

    `snopt_major_step_limit` is deliberately NOT in this list any more. It is still a member
    of the family by name, but it was adopted at 0.5 on 2026-09-19 on the separate
    per-solver-tuning question (stages SNOPTTUNE and SNOPTCOMBO, 480 cells x 12 rows), not on
    stage STEP's -- which refuted the family. `test_the_adopted_snopt_step_limit_is_the_default`
    pins it instead, so neither fact can drift into the other.
    """
    print("\n--- step rejection stays out of this branch ---")
    opts = ProgramOptions()
    for field_name in ("ipopt_theta_max_fact", "ipopt_watchdog_trigger", "ipopt_max_soc",
                       "snopt_violation_limit"):
        check(f"{field_name} is unset by default",
              getattr(opts, field_name) is None, f"was {getattr(opts, field_name)!r}")


def test_the_adopted_snopt_step_limit_is_the_default():
    """The one solver setting this project fields, and the escape hatch that un-fields it.

    Two directions, because both are load-bearing. A default run must SET the option -- if it
    silently reverted, every new SNOPT column would be measured at Drake's 2.0 while the
    tables claimed the adopted configuration. And `=None` must EMIT NOTHING, because that is
    how the four historical stages express "Drake's SNOPT defaults" now that setting nothing
    no longer does; an archived `default` column is unreproducible without it.
    """
    print("\n--- the adopted SNOPT major step limit ---")
    check("snopt_major_step_limit defaults to the adopted 0.5",
          ProgramOptions().snopt_major_step_limit == 0.5,
          f"was {ProgramOptions().snopt_major_step_limit!r}; adopted 2026-09-19")
    target = a_reachable_target(ProgramOptions())
    emitted = {}
    for label, value in (("adopted", 0.5), ("restored", None)):
        p = build(ProgramOptions(which_solver="snopt", snopt_major_step_limit=value), target)
        _, solver_options = p._SnoptOptions()
        emitted[label] = dict(solver_options.options.get(SnoptSolver.id().name(), {}))
    check("a default SNOPT configuration emits Major step limit = 0.5",
          emitted["adopted"].get("Major step limit") == 0.5,
          f"emitted {emitted['adopted'].get('Major step limit')!r}")
    check("and snopt_major_step_limit=None emits no Major step limit at all",
          "Major step limit" not in emitted["restored"],
          f"emitted {emitted['restored'].get('Major step limit')!r}; "
          f"an archived defaults column cannot be reproduced")


SOLVERS = ("ipopt", "snopt", "svgd")
GROUPS = {
    "fast": [test_nlopt_is_rejected,
             test_unknown_solver_raises_clearly,
             test_svgd_options_emit_nothing_through_drake_branches,
             test_no_step_rejection_knob_is_set_by_default,
             test_the_adopted_snopt_step_limit_is_the_default,
             test_new_knobs_reach_the_solver,
             *(partial(test_each_solver_solves_and_reports, solver, capped=True) for solver in SOLVERS)],
    ## The three cells uncapped, as they ran before the tiers: each to its 20 s clock.
    "slow": [partial(test_each_solver_solves_and_reports, solver) for solver in SOLVERS],
}


def main():
    print("solver plumbing: three method classes -- interior point, SQP, augmented Lagrangian")
    _tiers.run(GROUPS)

    print(f"\n{CHECKS[0]} checks, {len(FAILURES)} failed")
    for name in FAILURES:
        print(f"  FAILED: {name}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
