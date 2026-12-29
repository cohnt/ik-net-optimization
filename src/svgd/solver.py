"""The `svgd` solver: `SvgdSolver(program).solve() -> SvgdResult`.

PLAIN AUGMENTED-LAGRANGIAN SVGD (`svgd_method = "al_svgd"`, the only method), on the program
as written: replayed for N particles by `BatchedProgram` (`src/svgd/batched_program.py`) and
turned into a per-particle PHR augmented Lagrangian by `src/svgd/al.py`. Nothing here knows
what a decision variable means beyond two formulation-agnostic facts: every arm has a
configuration `q` (the kernel's space), and every block of variables has a region whose
half-width normalises it (the coordinates below).

    init -> (optional CEM warm-up) -> swarm -> select -> Drake re-check

THE METHOD, every part named (`docs/svgd-solver.md` carries the option table):

 1. Merit, per particle: `L_rho(x; lam, mu) = f + lam.h + (rho/2)|h|^2
    + (1/(2 rho)) sum [max(0, mu + rho g)^2 - mu^2]`; target density `exp(-L_rho)`,
    `rho = svgd_rho` FIXED and shared by every particle (no temperature: `svgd_temperature`
    and `svgd_metric_temperature` were removed 2026-10-14, stage SVGD_R22 having measured
    T inert; the step is the T = 1 one, bit for bit). The
    augmented Lagrangian is the FORMULATION and SVGD the optimizer: one dynamics.
 2. Rows in NATURAL units (`svgd_row_units`): the program's rows as its bindings evaluate them,
    the orientation-type rows times `svgd_row_length_scale` (`_Target`); `tolerance` divides
    every row by `tol` (the control). Feasibility is per row against `tol =
    acceptable_constr_viol_tol` either way: `v = ||[h / tol ; max(g / tol, 0)]||_inf <= 1` (the
    c box and the latent ball are inequality ROWS; the true variable bounds B -- the
    correction box on the learned arm, the joint limits on joint space -- are a clamp).
 3. Coordinates: `y = x / s`, `s` the per-block region half-widths (`region_scale`).
 4. Direction (Tabor-Hermans "Q method", `kernels.stein_direction`):
    `phi_i = (1/N) sum_j [K(q_j, q_i)(-grad_y f_j) + grad_{y_j} K(q_j, q_i)]
             - grad_y (L - f)_i`;
    `svgd_kernel` the RBF's space (median bandwidth per factor, `fused.kernel_terms`): `q`
    the configuration, repulsion pulled back to y through the flow's VJP; `x` all of
    y; `z` / `c` the latent / conditioning block of y (learned arm only), repulsion on that block
    directly; `cz` / `qz` products of two factors, each its own bandwidth (`cz` fielded
    2026-10-12, with rho = 1e5); `pose` the task
    frame's [position; canonical quaternion], pulled back through d pose / d q and the VJP;
    `none` drops both kernel terms. `svgd_constraint_inside_kernel` puts the
    whole `-grad L` under the average. Step (`fused.step_from`), `H_i` the GN Hessian of
    the AL in y (`fused.gn_hessian`): `svgd_metric = gn` (Stein variational Newton, Detommaso
    et al. 2018) `dy_i = svgd_lr (H_i + svgd_gn_lm I)^-1 phi_i`; `identity`
    `dy_i = (svgd_lr / ||H_i||_F) phi_i`; then
    `y_i <- clamp_B(y_i + dy_i)`.
 5. Every K = `svgd_inner_iters` steps a CHECK: the dual-ascent step on every particle,
    unconditionally (`al.dual_update`: `lam_i += alpha h_i`, `mu_i = max(0, mu_i + alpha g_i)`,
    `alpha = svgd_dual_lr`, default `svgd_rho`, clipped to `+-svgd_multiplier_max`), and the
    exact `lambda_max(H_i)` recorded (an eager diagnostic).
 6. At every check, a RUNAWAY particle (`|q|_inf > svgd_resample_q_max`) or a NON-FINITE one
    (a non-finite configuration or row) is handled by `svgd_resample`: `native` (fielded)
    redraws both from the arm's NATIVE start distribution with zero multipliers
    (`n_resampled`); `drop` removes both from the swarm for the rest of the solve (`n_dropped`);
    `keep` lets a runaway keep stepping and drops a non-finite one (it cannot step: it would
    poison the kernel average). A dropped particle is FROZEN, enters no other particle's kernel
    average, repulsion or median bandwidth (the average is over the `n_live` live ones), and is
    never feasible or selected -- a static-shape live weight in the AL state (`ALState.live`).
 7. Stop: the clock (`max_wall_time` less `svgd_time_reserve`), the outer-step cap
    (`svgd_outer_iters`, or `max_iter`), or -- once a particle is feasible at the gate --
    `svgd_stop_patience` consecutive checks at which the best feasible particle's objective
    improved by less than `svgd_stop_rel` (relative) -- the objective `svgd_stop_select_objective`
    names, the full one (the pin) or the shared one (`F_reported`), as in step 8; the drive
    always steps on the full one: `stop_reason` converged / wall_clock /
    step_cap; or every particle dropped: `all_dead`, scored infeasible (the returned point is
    NaN, so the harness scores the last recorded iterate under `recovered_*`).
    THE GATE-EDGE RULE (2026-10-12): a stall stop stands only if step 8's float64 re-check
    passes; if none passes, the swarm continues with the stall counter reset and the
    feasibility level `v <= feas_level` (1.0 = the gate) tightened x0.9, and re-tests at the
    next stall (`n_recheck_failures`, `feas_level`). Nothing float64 runs except at a stop.
 8. Select: the particles feasible on the batched rows (at the solve's feasibility level), by
    objective (`svgd_stop_select_objective`); the top `svgd_recheck_topk` re-checked exactly in Drake (`prog.EvalBinding`,
    float64, same x); the first passer is returned, else the smallest Drake violation, scored
    infeasible. A stall stop's selection is the one the gate-edge rule already made.

DERIVATIVES: THE ONLY BACKWARD IS THROUGH THE FLOW. On the fielded robots
(`BatchedProgram.has_analytic_row_jacobians`) every derivative downstream of the
configuration is closed form -- the task rows from the frame's geometric Jacobian, the
collision row from the evaluator's own stored gradient, the joint-limit rows the identity, the
region rows and the costs in `x` directly -- and the flow's `J_q` is one vmapped `jacrev`.
The soft PCS arm, whose plant vector is not its configuration, takes the same path with its
task-row and plant Jacobians taken w.r.t. the configuration by forward mode through its exact
strain map, the collision gradient pulled back through `d q_plant / d cfg`
(`BatchedProgram._kinematics_cfg_jacobians`, 2026-10-12). A robot behind its own
`BodyPoseProvider` falls back to autograd through its kinematics (`_Target.analytic = False`,
`_step_eager`).

THE INIT PROTOCOL cannot be read off the program (the harness called `SetStartFromQ` or
`SetNativeStart` before `Solve()`), so particle 0 is ALWAYS the program's initial guess,
exactly, never clipped (the +-5 latent-clip trap). The other N-1 are drawn around it
(`svgd_paired_init = "jitter"`: `y0 + svgd_jitter * xi` in the normalised coordinates) or from
the arm's native distribution (`"native"`, fielded 2026-10-12: learned `c = native_c, z ~ N(0, I), q_c = 0`; joint
space uniform in `ConfigLimits`, kept collision-free by `ParallelCollisionChecker` with
bounded redraws and a documented fallback), then clamped onto the true bounds with the clip
distance recorded. The seed is `svgd_seed` mixed with a CRC of the initial guess.

THE COLLISION ROW runs IN THIS PROCESS (no process pool, Thomas 2026-10-09): by default the
program's own `MinimumDistanceLowerBoundConstraint` on AutoDiffXd, one particle at a time
(`collision_backend.CollisionEvaluator`), serial and GIL-bound; under
`svgd_collision_backend="clearances"` the same functional from one batched, Drake-threaded
`CalcRobotClearances` call (`collision_backend.ClearanceEvaluator`). Its seconds are accumulated
per solve (`collision_seconds`, the collision share of the step); `collision_backend` and
`collision_threads` record which ran.

THE STEP IS SPLIT AROUND THE COLLISION ROW (`src/svgd/fused.py`, `_step_split`) on the fielded
robots: stage 1 (the configuration) -> stage 2 (the flow Jacobian, the kinematics) launched on
the GPU -> the collision row on the CPU -> stage 3 (the rest). `svgd_compile` compiles the three
stages and `svgd_cuda_graph` replays them as CUDA graphs, captured by `warm_up`
(`WarmUpSvgdStep`) before any timed cell and frozen by `run_grid`. `extras["step_mode"]` records
which mode ran.
"""

import math
import time
import warnings
import zlib
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch

from src.svgd import al, fused
from src.svgd.al import ALState
from src.svgd.batched_program import (EXTRA_ROW_KEYS, GENERIC_BINDING, BatchedProgram,
                                      formulation_hint)
from src.svgd.collision_backend import ParallelCollisionChecker, SceneSpec
from src.svgd.result import (STATUS_CONVERGED, STATUS_INFEASIBLE, STATUS_NAN, STATUS_STEP_CAP,
                             STATUS_WALL_CLOCK, SvgdResult, SvgdSolverDetails, status_name,
                             write_log)

CHECKER_CACHE_SIZE = 1        # boolean checkers (one Drake scene each) kept per process
NATIVE_DRAW_ROUNDS = 20       # bounded rejection sampling for the joint-space native start
LATENT_BOX = 5.0              # the latent's +-5 box (`LatentBoxConstraint`), where no trust radius


## ------------------------------------------------------------------------------------ ##
##                  the boolean checker (native draws) and the timed row                 ##
## ------------------------------------------------------------------------------------ ##

_CHECKERS = OrderedDict()     # SceneSpec -> ParallelCollisionChecker


def shared_checker(spec):
    checker = _CHECKERS.get(spec)
    if checker is None:
        checker = ParallelCollisionChecker(spec)
        _CHECKERS[spec] = checker
        while len(_CHECKERS) > CHECKER_CACHE_SIZE:
            _CHECKERS.popitem(last=False)
    return checker


class _TimedCollision:
    """The program's in-process collision row, with the host seconds spent in it, the calls and
    the configurations accumulated per solve."""

    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.reset()

    def reset(self):
        self.seconds = 0.0
        self.calls = 0
        self.configs = 0
        self.dead = None          # [N] bool on the host: dropped particles, never sent to Drake

    def eval(self, Q, need_grad=True):
        t = time.perf_counter()
        if self.dead is not None and np.shape(Q)[0] == self.dead.shape[0]:
            ## A dropped particle's row is NaN by the evaluators' own contract for a
            ## non-finite configuration; the step and the checks mask it out anyway.
            Q = np.array(Q, dtype=np.float64)
            Q[self.dead] = np.nan
        out = self.evaluator.eval(Q, need_grad=need_grad)
        self.seconds += time.perf_counter() - t
        self.calls += 1
        self.configs += int(np.shape(Q)[0])
        return out


def _scene_spec(program):
    """`SceneSpec.from_program`, falling back to the bare scene (no welded mug) for a
    program whose plant carries no target mug -- the benchmark's SAMPLER program on the grasp
    task, which `warm_up` is called on."""
    try:
        return SceneSpec.from_program(program)
    except Exception:
        yaml = getattr(program, "scene_yaml", None) or getattr(program.diagram, "scene_yaml", None)
        if yaml is None:
            raise
        opts = program.options
        ## The fallback must carry the obstacles too: a bare yaml spec would silently drop
        ## them and the particle method would optimise in a different scene.
        obstacles = tuple(tuple(float(v) for v in c)
                          for c in getattr(program.diagram, "extra_obstacles", ()))
        from src.obstacles.directives import ObstacleInstanceNames
        n_plant = len(ObstacleInstanceNames(program.plant))
        if n_plant != len(obstacles):
            raise ValueError("svgd scene spec: the plant has %d obstacle instances, the "
                             "diagram records %d centres" % (n_plant, len(obstacles)))
        return SceneSpec(yaml_path=yaml, obstacles=obstacles, collision_bound=float(opts.collision_bound),
                         influence_distance_offset=float(opts.collision_influence_offset),
                         row_scale=float(opts.collision_row_scale))


## ------------------------------------------------------------------------------------ ##
##                      the scaled target: rows, costs, Jacobians                        ##
## ------------------------------------------------------------------------------------ ##

def region_scale(bp):
    """`s [nvars]`, the normalising half-width of each decision variable's region: on the
    learned arm the conditioning position's box (`c_position_slack`), pi on its orientation,
    the latent trust radius (the +-5 box where the program sets none) and the correction box
    (`correction_bound`); on joint space half the range of each coordinate's true bound (the
    joint limits). Read from the program's own options and bounds, never assumed."""
    p, opts = bp.program, bp.options
    if bp.is_analytic:
        ## The analytic arm's `[xyz | rpy | psi]` (chosen 2026-10-13; A/B smoke in the commit).
        ## Position: `c_position_slack`, the half-width the learned arm's conditioning
        ## POSITION is normalised by -- the formulation-agnostic analogue (a task-frame
        ## position either way); the grasp task's +-5 m variable bound is a safeguard far too
        ## loose to be a scale, and the pose task has no position region at all (an equality).
        ## Orientation: pi, as the learned arm's rpy. psi: pi too -- it is an angle on both
        ## robots (q7 on the Panda, the periodic arm angle on the iiwa), and its variable bound
        ## (+-5 / +-10) is a safeguard against IPOPT's unbounded variables, not a scale (on
        ## the iiwa it spans ~3 periods). Thomas, 2026-10-13: no preference, my call.
        s = np.asarray([float(opts.c_position_slack)] * 3 + [math.pi] * 4, dtype=float)
    elif bp.is_learned:
        radius = p.LatentTrustRadius() if hasattr(p, "LatentTrustRadius") else None
        radius = LATENT_BOX if radius is None else float(radius)
        s = ([float(opts.c_position_slack)] * 3 + [math.pi] * 3 + [radius] * bp.width
             + [float(opts.correction_bound)] * bp.ndof)
        if bp.is_mobile:
            ## `[b | c6 | z | q_c]`: the base box's half-widths (x, y in metres, yaw in rad;
            ## a true bounding box, as joint space's) in front of the learned scales.
            blo, bhi = (b.detach().cpu().double().numpy()[:3] for b in bp.bounds)
            s = list(0.5 * (bhi - blo)) + s
        s = np.asarray(s, dtype=float)
    else:
        lo, hi = (b.detach().cpu().double().numpy() for b in bp.bounds)
        s = 0.5 * (hi - lo)
    if s.shape != (bp.nvars,) or not np.all(np.isfinite(s)) or not np.all(s > 0):
        raise ValueError(f"svgd: no finite positive region half-width for every variable of "
                         f"{type(p).__name__}: {s}")
    return s


def radian_rows(bp, specs):
    """Which of `specs` are orientation-type rows -- in radians, EXCEPT the joint limits: the
    pose task's rpy residual rows (group "rotation"), the c box's orientation rows (rows of
    `CBoxConstraint` on the conditioning pose's rpy coordinates, lumped positions 3..5) and,
    on the analytic arm, the pose-target equality's rows on its rpy variables (also lumped
    3..5)."""
    rpy_rows = {}
    for blk in bp._blocks:
        if blk.binding not in ("CBoxConstraint", "PoseTargetConstraint") or blk.kind != "linear":
            continue
        A = blk.A.detach().cpu().numpy()
        idx = blk.var_idx.detach().cpu().numpy()
        for r in range(A.shape[0]):
            if int(idx[int(np.argmax(np.abs(A[r])))]) in (3, 4, 5):
                rpy_rows.setdefault(blk.binding, set()).add(r)
    return [r.group == "rotation" or r.drake_row in rpy_rows.get(r.drake_binding, ())
            for r in specs]


class _Target:
    """A `BatchedProgram` plus the row scaling, the region scale `s` and the bookkeeping that
    assembles per-row Jacobians from the `RowSpec`s.

    TWO ROW SCALINGS. The augmented Lagrangian (`sh`, `sg`) is formed on the rows in NATURAL
    units -- exactly as the program's bindings evaluate them (metres, radians, Drake's
    collision penalty, joint limits in rad, the trust and c-box rows) -- with the
    orientation-type rows (`radian_rows`) multiplied by `length_scale` metres
    (`svgd_row_length_scale`). `units = "tolerance"` is the control: every row divided by
    `tol`, the pre-2026-10-09 path, bit for bit. The FEASIBILITY test is always per row against
    `tol` (`th`, `tg`): particle i is feasible iff `|h_ij| <= tol` and `g_ij <= tol`.

    `isolate_q_max` (`svgd_isolate_q_max`; None: off): a particle whose configuration passes it is
    flagged non-finite, which is what keeps it out of the kernel (`fused.kernel_terms`)."""

    def __init__(self, bp, tol, units="natural", length_scale=1.0, isolate_q_max=None):
        self.bp = bp
        self.isolate_q_max = None if isolate_q_max is None else float(isolate_q_max)
        self.dtype, self.device = bp.dtype, bp.device
        self.n = bp.nvars
        self.ndof = bp.ndof
        self.ncfg = bp.ncfg          # the configuration's width (ndof, +3 off a mobile base)
        kw = dict(dtype=self.dtype, device=self.device)
        self.th = torch.full((len(bp.h_spec),), 1.0 / float(tol), **kw)
        self.tg = torch.full((len(bp.g_spec),), 1.0 / float(tol), **kw)
        if units == "tolerance":
            self.sh, self.sg = self.th.clone(), self.tg.clone()
        elif units == "natural":
            L = float(length_scale)
            self.sh = torch.tensor([L if rad else 1.0 for rad in radian_rows(bp, bp.h_spec)], **kw)
            self.sg = torch.tensor([L if rad else 1.0 for rad in radian_rows(bp, bp.g_spec)], **kw)
        else:
            raise ValueError(f"row units must be 'natural' or 'tolerance', got {units!r}")
        self.m_e, self.m_i = len(bp.h_spec), len(bp.g_spec)
        self.s = torch.tensor(region_scale(bp), **kw)
        ## The trace's `min_F_feasible` reads the objective the stall rule reads
        ## (`svgd_stop_select_objective`; the solver sets this after construction).
        self.shared_objective = False
        ## The objective's GN Hessian: `w_cfg I` in the configuration (the joint-centering
        ## term, through dq/dx) plus the constant Hessian of the costs quadratic in x.
        _, _, self.H_fx = bp.cost_x_parts(torch.zeros(1, self.n, **kw))
        self.w_cfg = float(bp._w_centering) if any(
            t.kind == "joint_centering" for t in bp._costs) else 0.0

        ## Row index bookkeeping: each h/g entry maps to a row of the stacked
        ## `[drake_rows | extra rows...]` Jacobian, with a sign (eq/hi: +1, lo: -1).
        self._extra_offsets = {}
        off = 0
        for key, size in bp.extra_blocks:
            self._extra_offsets[key] = off
            off += int(size)
        self._n_extra = off

        def locate(spec):
            if spec.drake_binding == GENERIC_BINDING:
                return int(spec.drake_row)
            key = EXTRA_ROW_KEYS.get(spec.drake_binding, spec.drake_binding)
            return bp.n_rows + self._extra_offsets[key] + int(spec.drake_row)
        sign = {"eq": 1.0, "hi": 1.0, "lo": -1.0}
        li = lambda v: torch.tensor(v, dtype=torch.long, device=self.device)
        self.h_idx = li([locate(r) for r in bp.h_spec])
        self.g_idx = li([locate(r) for r in bp.g_spec])
        self.h_coef = (torch.tensor([sign[r.kind] for r in bp.h_spec], **kw) * self.sh)
        self.g_coef = (torch.tensor([sign[r.kind] for r in bp.g_spec], **kw) * self.sg)
        ## Row groups of `h`, for the trace: which equality rows are position / rotation.
        self.h_is_rot = torch.tensor([r.group == "rotation" for r in bp.h_spec],
                                     dtype=torch.bool, device=self.device)
        self._n_rot = sum(1 for r in bp.h_spec if r.group == "rotation")

        ## Routing of the GENERIC rows' derivative w.r.t. the configuration (`generic_blocks`),
        ## for the autograd path: task rows by a vmapped backward through the frame chain,
        ## the collision row from the evaluator's stored gradient, the joint-limit rows the identity.
        task, jl, col = [], [], []
        for kind, start, size in bp.generic_blocks:
            rows = list(range(start, start + size))
            if kind in ("pose_pos", "pose_rpy", "mug"):
                task += rows
            elif kind == "joint_limit":
                jl += rows
            elif kind == "collision":
                col += rows
            else:                                   # pragma: no cover
                raise RuntimeError(f"unknown generic row kind {kind!r}")
        self._task_rows = li(task)
        self._jl_rows = li(jl)
        self._col_rows = li(col)
        self._E_task = torch.eye(len(task), **kw).unsqueeze(1)           # [nt, 1, nt]
        ## Derivative mode (see `evaluate`): closed-form rows where the batched program
        ## offers them, autograd through the kinematics otherwise.
        self.analytic = bool(bp.has_analytic_row_jacobians)

    ## -- batched autograd, with the vmap-fallback chatter silenced ----------------------
    @staticmethod
    def _batched_grad(outputs, inputs, E, N):
        """`autograd.grad` with `is_grads_batched` over the rows of `E [m, 1, m]`, returning
        `[N, m, ...]`; torch's per-call "no batching rule" warning is filtered here only."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*batching rule.*")
            warnings.filterwarnings("ignore", category=UserWarning, module="torch._functorch")
            (J,) = torch.autograd.grad(outputs, inputs, grad_outputs=E.expand(-1, N, -1),
                                       is_grads_batched=True, retain_graph=True)
        return J.transpose(0, 1)

    def _extra_jacobian(self, X, N, aux_jac=None):
        if self._n_extra == 0:
            return torch.zeros(N, 0, self.n, dtype=self.dtype, device=self.device)
        if aux_jac is None:
            return self.bp.extra_row_jacobian(X)                 # closed form, no autograd
        return self.bp.extra_row_jacobian(X, aux_jac=aux_jac)    # the analytic map's J_u

    ## -- evaluation -------------------------------------------------------------------
    def evaluate(self, X, need_grad=True):
        """Rows and costs at `X [N, n]`; the scaled `h`, `g`, the violation and a per-particle
        finiteness flag. With `need_grad`, ANALYTIC mode keeps a graph through the flow only
        (none at all on joint space); AUTOGRAD mode keeps the full graph."""
        need_grad = bool(need_grad)
        graph = need_grad and (self.bp.has_map or not self.analytic)
        Xg = X.detach().requires_grad_(graph)
        with torch.set_grad_enabled(graph):
            out = self.bp.evaluate(Xg, detach_kinematics=self.analytic and graph,
                                   row_jacobians=self.analytic and need_grad)
        h, g, finite, infeas = self.scale(out)
        return SimpleNamespace(Xg=Xg, out=out, h=h, g=g, F=out.F, cfg=out.q, finite=finite,
                               infeas=infeas)

    def scale(self, out):
        """`(h, g, finite [N], v [N])` from a batched `Evaluation`: the rows in the AL's units
        (class docstring), the per-particle finiteness flag and the FEASIBILITY violation
        `||[h / tol; max(g / tol, 0)]||_inf` (+inf where not finite; <= 1 is feasible)."""
        h = out.h * self.sh
        g = out.g * self.sg
        finite = (torch.isfinite(h).all(dim=1) & torch.isfinite(g).all(dim=1)
                  & torch.isfinite(out.F) & torch.isfinite(out.q).all(dim=1))
        if self.isolate_q_max is not None:
            finite = finite & (out.q.detach().abs().amax(dim=1) <= self.isolate_q_max)
        v = al.violation(out.h * self.th, out.g * self.tg)
        v = torch.where(finite, v, torch.full_like(v, float("inf"))).detach()
        return h, g, finite, v

    def unscale(self, h, g):
        """The inverse of `scale`'s row scaling: the `Evaluation`'s own `h` / `g` (Drake's
        signed violations)."""
        return h / self.sh, g / self.sg

    ## -- derivatives ------------------------------------------------------------------
    def pullback(self, ev, cots):
        """`[J_q^T v for v in cots]`, each `v [N, ncfg]` -> `[N, n]`: ONE vmapped backward
        through the flow with all of them stacked; the identity on joint space (a fixed
        permutation on a mobile base)."""
        if not self.bp.has_map:
            if self.bp.is_mobile:
                return [v.detach() @ self.bp._joint_J.to(v.dtype) for v in cots]
            return [v.detach().clone() for v in cots]
        E = torch.stack([v.detach() for v in cots])                   # [k, N, ncfg]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*batching rule.*")
            warnings.filterwarnings("ignore", category=UserWarning, module="torch._functorch")
            (G,) = torch.autograd.grad(ev.cfg, ev.Xg, grad_outputs=E, is_grads_batched=True,
                                       retain_graph=True)
        self._count("map_jacobian")
        return [G[i] for i in range(len(cots))]

    def cost_parts(self, ev):
        """`(dF/dcfg [N, ncfg], dF/dx|direct [N, n])`: closed form in analytic mode; in
        autograd mode the whole gradient lands in the direct part."""
        if self.analytic:
            dFc, dFx = self.bp.cost_gradient_parts(ev.Xg, ev.cfg)
            ld = ev.out.extras.get("flow_logdet")
            if ld is not None:          # the flow log-det term: its row from the live graph
                (gl,) = torch.autograd.grad(ld.sum(), ev.Xg, retain_graph=True)
                dFx = dFx + self.bp._w_logdet * gl
            return dFc, dFx
        (g,) = torch.autograd.grad(ev.F.sum(), ev.Xg, retain_graph=True)
        return torch.zeros_like(ev.cfg), g

    def jacobian_q(self, ev):
        """`dq/dx [N, ncfg, n]` from the live graph (identity on joint space)."""
        bp = self.bp
        N = ev.Xg.shape[0]
        if not bp.has_map:
            return bp.jacobian_q(ev.Xg.detach())
        E = torch.eye(self.ncfg, dtype=self.dtype, device=self.device).unsqueeze(1)
        J = self._batched_grad(ev.cfg, ev.Xg, E, N)
        self._count("map_jacobian")
        return J

    def generic_jacobian_cfg(self, ev):
        """`d drake_rows / d cfg`, `[N, nr, ncfg]`. Analytic mode: the batched program's
        closed form. Autograd mode: routed by row kind -- the task rows by one vmapped
        backward through the kinematics, the collision row from the evaluator's stored
        `d row / d q_plant` through `config_to_plant_q`, the joint-limit rows the identity."""
        out = ev.out
        if self.analytic:
            return torch.nan_to_num(self.bp.generic_rows_jacobian_cfg(out), nan=0.0,
                                    posinf=0.0, neginf=0.0)
        D = out.drake_rows
        N, nr = D.shape
        Dq = torch.zeros(N, nr, self.ncfg, dtype=D.dtype, device=D.device)
        if self._task_rows.numel():
            Dq[:, self._task_rows] = self._batched_grad(D[:, self._task_rows], ev.cfg, self._E_task, N)
        if self._jl_rows.numel():
            Dq[:, self._jl_rows] = torch.eye(self.ncfg, dtype=D.dtype, device=D.device)[
                :self._jl_rows.numel()].unsqueeze(0).expand(N, -1, -1)
        if self._col_rows.numel():
            cg = out.extras.get("collision_grad")
            if cg is None:                          # evaluated without a graph: no row grad
                cg = torch.zeros(N, out.q_plant.shape[1], dtype=D.dtype, device=D.device)
            if self.bp.plant_q_is_padded_cfg:
                gcol = cg[:, :self.ncfg]
            else:
                (gcol,) = torch.autograd.grad((out.q_plant * cg).sum(), ev.cfg, retain_graph=True)
            Dq[:, self._col_rows[0]] = gcol
        return torch.nan_to_num(Dq, nan=0.0, posinf=0.0, neginf=0.0)

    def _row_jacobians(self, Dq, X, J_q, aux_jac=None):
        """`(J_h [N, m_e, n], J_g [N, m_i, n])` of the rows IN THE AL'S UNITS w.r.t. X, from
        the generic rows' configuration Jacobian `Dq`, the flow's `J_q` and the closed-form
        extra rows (`aux_jac`: the analytic map's `J_u` for its reachability rows)."""
        J_stack = torch.cat([Dq @ J_q, self._extra_jacobian(X, X.shape[0], aux_jac)], dim=1)
        J_h = J_stack[:, self.h_idx] * self.h_coef.view(1, -1, 1)
        J_g = J_stack[:, self.g_idx] * self.g_coef.view(1, -1, 1)
        return J_h, J_g

    def row_jacobians_out(self, out, X, J_q):
        """`_row_jacobians` from a bare `Evaluation` (analytic mode only): what the split
        step's stage 3 calls, having no `ev` namespace and no graph."""
        Dq = torch.nan_to_num(self.bp.generic_rows_jacobian_cfg(out), nan=0.0, posinf=0.0,
                              neginf=0.0)
        if self.bp.is_analytic:
            return self._row_jacobians(Dq, X, J_q, out.extras.get("aux_jac"))
        return self._row_jacobians(Dq, X, J_q)

    def row_jacobians_ev(self, ev, J_q):
        """`_row_jacobians` on the autograd path (a robot behind its own pose provider)."""
        return self._row_jacobians(self.generic_jacobian_cfg(ev), ev.Xg.detach(), J_q)

    def pose_and_jacobian_ev(self, ev):
        """`(pose [N, 7], d pose / d cfg [N, 7, ndof])` of the task frame (`program.frame`) on
        the AUTOGRAD path (`svgd_kernel = pose`): the canonical [position; quaternion] 7-vector
        and its derivative by one vmapped backward through the kinematics. The closed-form
        twin (`fused.pose_and_jacobian`, from the frame's geometric Jacobian) is the split
        step's."""
        quat, pos = ev.out.pose_frame
        pose = torch.cat([pos, fused.canonical_quat(quat)], dim=1)
        N = pose.shape[0]
        E = torch.eye(7, dtype=self.dtype, device=self.device).unsqueeze(1)
        J = self._batched_grad(pose, ev.cfg, E, N)
        return pose.detach(), torch.nan_to_num(J.detach(), nan=0.0, posinf=0.0, neginf=0.0)

    ## -- the per-outer-check trace -------------------------------------------------------
    TRACE_COLUMNS = ("min_infeas", "med_infeas", "n_feasible", "med_lam_inf", "max_lam_inf",
                     "med_mu_inf", "max_mu_inf", "min_F_feasible", "med_h_pos", "med_h_rot",
                     "med_g_plus", "n_multiplier_clipped", "n_resampled", "bound_clip", "n_live")

    def trace_row(self, ev, S, n_clipped, n_resampled, bound_clip, live=None, feas_level=1.0):
        """One `[len(TRACE_COLUMNS)]` tensor of swarm statistics at a check, on the device
        (stacked and moved to the host ONCE at the end): the best and median scaled
        violation, the feasible count, the median and largest `|lam_i|_inf` and `|mu_i|_inf`
        after the dual step, the best objective among feasible particles, the median over
        particles of the worst position / rotation equality and of the worst violated
        inequality, how many multiplier entries the dual step clipped, the particles
        redrawn, the clamp distance onto the bounds since the last check, and the live
        particles. `live [N]` bool (some particle dropped): every column is over the live
        particles only (NaN where none is live). `feas_level`: the solve's feasibility level
        (1.0 = the gate; tightened by the gate-edge rule), which the feasible count and the best
        feasible objective use."""
        if live is not None:
            return self._trace_row_live(ev, S, n_clipped, n_resampled, bound_clip, live, feas_level)
        kw = dict(dtype=self.dtype, device=self.device)
        nan = torch.full((), float("nan"), **kw)
        v = torch.nan_to_num(ev.infeas, nan=float("inf"))
        feas = v <= feas_level
        ## The row columns in TOLERANCE units (1 = the gate), whatever the AL's units.
        habs = torch.nan_to_num((ev.out.h * self.th).detach().abs(), nan=float("inf"))
        gpos = torch.nan_to_num(torch.clamp((ev.out.g * self.tg).detach(), min=0.0), nan=float("inf"))

        def med_group(mask, count):
            return nan if count == 0 else habs[:, mask].amax(dim=1).median()
        F = torch.nan_to_num((ev.out.F_reported if self.shared_objective else ev.F).detach(),
                             nan=float("inf"))
        minF = torch.where(feas, F, torch.full_like(F, float("inf"))).min()
        minF = torch.where(torch.isfinite(minF), minF, nan)
        ## A particle with a non-finite row has NaN multipliers until it is redrawn at this
        ## same check: the multiplier columns ignore it.
        lam = S.lam.abs().amax(dim=1) if S.lam.shape[1] else torch.zeros_like(v)
        mu = S.mu.abs().amax(dim=1) if S.mu.shape[1] else torch.zeros_like(v)
        nanmax = lambda t: torch.nan_to_num(t, nan=float("-inf")).max()
        return torch.stack([
            v.min(), v.median(), feas.sum().to(self.dtype), torch.nanmedian(lam), nanmax(lam),
            torch.nanmedian(mu), nanmax(mu), minF, med_group(~self.h_is_rot, self.m_e - self._n_rot),
            med_group(self.h_is_rot, self._n_rot),
            gpos.amax(dim=1).median() if gpos.shape[1] else nan,
            n_clipped.to(self.dtype), torch.full((), float(n_resampled), **kw),
            bound_clip.to(self.dtype), torch.full((), float(v.shape[0]), **kw)])

    def _trace_row_live(self, ev, S, n_clipped, n_resampled, bound_clip, live, feas_level=1.0):
        """`trace_row` over the live particles: a dropped particle's entries are NaN and every
        statistic is NaN-aware (`nanmedian`, a NaN-skipping min / max)."""
        kw = dict(dtype=self.dtype, device=self.device)
        nan = torch.full((), float("nan"), **kw)
        v = torch.nan_to_num(ev.infeas, nan=float("inf"))
        feas = (v <= feas_level) & live
        v = torch.where(live, v, torch.full_like(v, float("nan")))
        habs = torch.nan_to_num((ev.out.h * self.th).detach().abs(), nan=float("inf"))
        gpos = torch.nan_to_num(torch.clamp((ev.out.g * self.tg).detach(), min=0.0), nan=float("inf"))
        nanmin = lambda t: torch.nan_to_num(t, nan=float("inf")).min()
        nanmax = lambda t: torch.nan_to_num(t, nan=float("-inf")).max()
        dead_nan = lambda t: torch.where(live, t, torch.full_like(t, float("nan")))

        def med_group(mask, count):
            return nan if count == 0 else torch.nanmedian(dead_nan(habs[:, mask].amax(dim=1)))
        F = torch.nan_to_num((ev.out.F_reported if self.shared_objective else ev.F).detach(),
                             nan=float("inf"))
        minF = torch.where(feas, F, torch.full_like(F, float("inf"))).min()
        minF = torch.where(torch.isfinite(minF), minF, nan)
        lam = dead_nan(S.lam.abs().amax(dim=1) if S.lam.shape[1] else torch.zeros_like(v))
        mu = dead_nan(S.mu.abs().amax(dim=1) if S.mu.shape[1] else torch.zeros_like(v))
        finite_or_nan = lambda t: torch.where(torch.isfinite(t), t, nan)
        return torch.stack([
            finite_or_nan(nanmin(v)), torch.nanmedian(v), feas.sum().to(self.dtype),
            torch.nanmedian(lam), finite_or_nan(nanmax(lam)), torch.nanmedian(mu),
            finite_or_nan(nanmax(mu)), minF, med_group(~self.h_is_rot, self.m_e - self._n_rot),
            med_group(self.h_is_rot, self._n_rot),
            torch.nanmedian(dead_nan(gpos.amax(dim=1))) if gpos.shape[1] else nan,
            n_clipped.to(self.dtype), torch.full((), float(n_resampled), **kw),
            bound_clip.to(self.dtype), live.sum().to(self.dtype)])

    def _count(self, bucket):
        counts = getattr(self.bp.program, "eval_counts", None)
        if counts is not None:
            counts[bucket] = counts.get(bucket, 0) + 1

    def project(self, X):
        return self.bp.project(X)


## ------------------------------------------------------------------------------------ ##
##                                      the solver                                       ##
## ------------------------------------------------------------------------------------ ##

class ParticleLog:
    """`svgd_particle_log`: every particle LIFE -- from a draw (the start, or a redraw) to its
    resample or drop, or the end of the solve -- aggregated by the arm-frame conditioning reach
    at the draw, in 0.1 m bins up to 3 m (the last bin open). Per bin: lives, how many ended in
    a resample / drop, and their summed length in inner steps (deaths / steps is the hazard).
    Particle 0's FIRST life (the cell's own start) is kept whole. A diagnostic of the coupling
    hypothesis (docs/notes-mobile-base.md, step 1): if particles born inside the chart's
    workspace die as fast as those born outside, the swarm couples them. Without a reach (not a
    mobile learned program) everything lands in one bin, `reach` None."""

    EDGES = np.round(np.arange(0.0, 3.01, 0.1), 2)

    def __init__(self, reach):
        n = len(self.EDGES)
        self.has_reach = reach is not None
        self.lives = np.zeros(n, dtype=np.int64)
        self.deaths = np.zeros(n, dtype=np.int64)
        self.steps = np.zeros(n, dtype=np.int64)
        self.reach = None if reach is None else np.asarray(reach, dtype=float).copy()
        self.born = None
        self.p0 = None if reach is None else {"reach": float(reach[0])}

    def _bin(self, r):
        if r is None or not np.isfinite(r):
            return len(self.EDGES) - 1
        return int(min(np.searchsorted(self.EDGES, r, side="right") - 1, len(self.EDGES) - 1))

    def _end(self, idx, step, died):
        if self.born is None:
            self.born = {}
        for i in idx:
            r = None if self.reach is None else self.reach[i]
            b = self._bin(r)
            n = step - self.born.get(i, 0)
            self.lives[b] += 1
            self.deaths[b] += int(died)
            self.steps[b] += n
            if i == 0 and self.p0 is not None and "steps" not in self.p0:
                self.p0.update(steps=int(n), died=bool(died))

    def die(self, mask, step, new_reach, reborn):
        idx = np.flatnonzero(mask.detach().cpu().numpy())
        self._end(idx, step, True)
        if reborn:
            for i in idx:
                self.born[i] = step
                if self.reach is not None and new_reach is not None:
                    self.reach[i] = new_reach[i]
        else:
            self.gone = getattr(self, "gone", set()) | set(int(i) for i in idx)

    def finish(self, live_b, step):
        gone = getattr(self, "gone", set())
        alive = [i for i in range(len(live_b)) if i not in gone]
        self._end(alive, step, False)
        keep = self.lives > 0
        return {"bin_lo_m": [float(e) for e in self.EDGES[keep]] if self.has_reach else None,
                "lives": self.lives[keep].tolist(), "deaths": self.deaths[keep].tolist(),
                "steps": self.steps[keep].tolist(), "particle0": self.p0}


def _median_pairwise_distance(Q):
    """The median over pairs of `||q_a - q_b||` for `Q [k, ndof]` (numpy), None for k < 2."""
    k = Q.shape[0]
    if k < 2:
        return None
    d = np.sqrt(np.maximum(((Q[:, None, :] - Q[None, :, :]) ** 2).sum(axis=2), 0.0))
    return float(np.median(d[np.triu_indices(k, 1)]))


class SvgdSolver:
    """See the module docstring.

    `particles_override` (tests only): a `[N, n]` array used as the initial swarm instead of
    the drawn one -- the way to hand the solver a non-finite particle and watch it resample.
    """

    def __init__(self, program, particles_override=None):
        self.program = program
        self.options = program.options
        opts = self.options
        self.method = opts.svgd_method
        ## A kernel space naming a block the arm does not have is refused HERE, at
        ## construction (WarmUpSvgdStep builds a solver before the first cell), never in the step.
        fused.check_kernel_for_arm(str(opts.svgd_kernel), hasattr(program, "z"),
                                   arm=type(program).__name__,
                                   formulation=formulation_hint(program),
                                   mobile=bool(getattr(program, "MOBILE", False)))
        self._sc = fused.StepConfig.from_options(opts)
        self._runner = None
        self.N = int(opts.svgd_n)
        self.dtype = torch.float64 if opts.svgd_dtype == "float64" else torch.float32
        self.tol = float(opts.acceptable_constr_viol_tol)
        self._override = None if particles_override is None else np.asarray(particles_override, dtype=float)
        self._tg = None
        self._col = None
        self._spec = None
        self._rho = float(opts.svgd_rho)
        self._alpha = self._rho if opts.svgd_dual_lr is None else float(opts.svgd_dual_lr)
        self._resample = str(getattr(opts, "svgd_resample", "native"))
        ## `svgd_stop_select_objective`: which objective the stall rule and the selection read
        ## ('full', the pin, the drive's own; or 'shared', `Evaluation.F_reported`). The drive
        ## never reads it.
        self._shared_objective = str(getattr(opts, "svgd_stop_select_objective", "full")) == "shared"

    ## ----------------------------------- setup ----------------------------------------
    def _build(self):
        if self._tg is not None:
            return
        bp = BatchedProgram.from_program(self.program, dtype=self.dtype)
        fused.check_kernel_for_arm(self._sc.kernel, bp.is_learned, arm=type(self.program).__name__,
                                   formulation=bp.formulation, mobile=bp.is_mobile)
        if bp.device.type == "cuda":
            ## cuSOLVER for the GN metric's batched `solve_ex`. PROCESS-WIDE, and deliberate:
            ## torch's default heuristic routes the [N, 20, 20] batches to MAGMA, whose
            ## batched getrf allocates inside the call and cannot be captured into a CUDA
            ## graph; cuSOLVER captured at every size probed (2026-10-09).
            torch.backends.cuda.preferred_linalg_library("cusolver")
        self._col = _TimedCollision(bp.collision)
        if bp.collision is not None:
            bp.collision = self._col
        opts = self.options
        self._tg = _Target(bp, self.tol, units=opts.svgd_row_units,
                           length_scale=float(opts.svgd_row_length_scale),
                           isolate_q_max=opts.svgd_isolate_q_max)
        self._tg.shared_objective = self._shared_objective
        self.device = bp.device
        self.n = bp.nvars

    def _seed(self, x0):
        crc = zlib.crc32(np.ascontiguousarray(x0, dtype=np.float64).tobytes())
        return int((int(self.options.svgd_seed) * 1000003 + crc) % (2 ** 31 - 1))

    def _generator(self, seed):
        g = torch.Generator(device=self.device)
        g.manual_seed(int(seed))
        return g

    def _numpy_generator(self, gen):
        """A numpy generator seeded off the torch generator `gen`, for draws the program makes."""
        return np.random.default_rng(int(torch.randint(2 ** 31 - 1, (1,), generator=gen, device=self.device).item()))

    def _draw_native(self, N, gen):
        """N particles from the arm's NATIVE start distribution (unprojected); `(X, stats)`."""
        bp = self._tg.bp
        stats = {}
        if bp.is_analytic:
            ## `SetNativeStart`'s draw minus the branch: the pose at its native value, psi
            ## uniform over PSI_NATIVE_RANGE per particle; the branch is the cell's, fixed
            ## for the whole swarm (a per-particle branch would be a multistart, out of scope).
            lo, hi = bp.psi_native_range
            u = torch.rand(N, 1, generator=gen, dtype=self.dtype, device=self.device)
            return torch.cat([bp.native_analytic(N), lo + u * (hi - lo)], dim=1), stats
        if bp.is_learned:
            z = torch.randn(N, bp.width, generator=gen, dtype=self.dtype, device=self.device)
            if bp.program.MugPositionOnly():
                ## The control `grasp_anchor = mug_position`: one gripper orientation per particle.
                c = torch.as_tensor(bp.program.GraspCDraws(N, self._numpy_generator(gen)),
                                    dtype=self.dtype, device=self.device)
            else:
                c = bp.native_c().unsqueeze(0).expand(N, 6)
            qc = torch.zeros(N, bp.ndof, dtype=self.dtype, device=self.device)
            if bp.is_mobile:
                ## The base from the cell's base-start rule (`MobileSetup.Attach`), through a
                ## numpy generator seeded from the torch one, so the swarm is reproducible.
                b = self._native_base(N, gen)
                return torch.cat([b, c, z, qc], dim=1), stats
            return torch.cat([c, z, qc], dim=1), stats
        lower, upper = bp.program.ConfigLimits()
        lo = torch.tensor(np.asarray(lower, dtype=float)[:bp.ndof], dtype=self.dtype, device=self.device)
        hi = torch.tensor(np.asarray(upper, dtype=float)[:bp.ndof], dtype=self.dtype, device=self.device)
        if self._spec is None:
            self._spec = _scene_spec(self.program)
        checker = shared_checker(self._spec)
        out = torch.empty(0, self.n, dtype=self.dtype, device=self.device)
        rounds = 0
        mobile = bp.is_mobile
        n_arm = bp.ndof
        while out.shape[0] < N and rounds < NATIVE_DRAW_ROUNDS:
            if mobile:
                ## `[b | q]`: the arm uniform in its limits, the base from the base-start
                ## rule; collision-filtered together on the full plant vector.
                u = torch.rand(N, n_arm, generator=gen, dtype=self.dtype, device=self.device)
                q = lo + u * (hi - lo)
                b = self._native_base(N, gen)
                cand = torch.cat([b, q], dim=1)
                plant_in = torch.cat([q, b], dim=1)
            else:
                u = torch.rand(N, self.n, generator=gen, dtype=self.dtype, device=self.device)
                q = lo + u * (hi - lo)
                cand, plant_in = q, q
            with torch.no_grad():
                qp = bp.config_to_plant_q(plant_in).to(device="cpu", dtype=torch.float64).numpy()
            ok = torch.as_tensor(checker.collision_free(qp), device=self.device)
            out = torch.cat([out, cand[ok]], dim=0)
            rounds += 1
        if out.shape[0] < N:
            ## Documented fallback: fill with uniform draws regardless of collision.
            k = N - out.shape[0]
            if mobile:
                u = torch.rand(k, n_arm, generator=gen, dtype=self.dtype, device=self.device)
                fill = torch.cat([self._native_base(k, gen), lo + u * (hi - lo)], dim=1)
            else:
                u = torch.rand(k, self.n, generator=gen, dtype=self.dtype, device=self.device)
                fill = lo + u * (hi - lo)
            stats["native_fallback"] = int(k)
            out = torch.cat([out, fill], dim=0)
        stats["native_rounds"] = rounds
        return out[:N], stats

    def _native_base(self, N, gen):
        """`[N, 3]` native base draws of a mobile program (`SvgdNativeBase`, the cell's
        base-start rule), from a numpy generator seeded off the torch generator `gen`."""
        b = self._tg.bp.program.SvgdNativeBase(N, self._numpy_generator(gen))
        return torch.as_tensor(np.asarray(b, dtype=float), dtype=self.dtype, device=self.device)

    def _draw(self, N, x0, gen):
        """N fresh particles from the init distribution (unprojected); `(X, stats)`."""
        if self.options.svgd_paired_init == "jitter":
            xi = torch.randn(N, self.n, generator=gen, dtype=self.dtype, device=self.device)
            return x0.unsqueeze(0) + float(self.options.svgd_jitter) * xi * self._tg.s.unsqueeze(0), {}
        return self._draw_native(N, gen)

    def _init_particles(self, x0_np):
        x0 = torch.tensor(x0_np, dtype=self.dtype, device=self.device)
        gen = self._generator(self._seed(x0_np))
        self._gen = gen
        stats = {}
        if self._override is not None:
            X = torch.tensor(self._override, dtype=self.dtype, device=self.device)
            if X.shape != (self.N, self.n):
                raise ValueError(f"particles_override must be [{self.N}, {self.n}]")
            return X, torch.zeros(self.N, dtype=self.dtype, device=self.device), stats
        X, stats = self._draw(self.N, x0, gen)
        Xp, clip = self._tg.project(X)
        keep0 = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        keep0[0] = True
        X = torch.where(keep0.unsqueeze(1), x0.unsqueeze(0).expand_as(Xp), Xp)
        clip = torch.where(keep0, torch.zeros_like(clip), clip)
        return X, clip, stats

    def _init_state(self, X):
        """The AL state at the start: zero multipliers on every particle."""
        tg = self._tg
        return ALState.init(X.shape[0], tg.m_e, tg.m_i, self.dtype, self.device)

    ## ------------------------------- the step -----------------------------------------
    def _step_mode(self):
        """`eager` | `compiled` | `graphed` from `svgd_compile` / `svgd_cuda_graph` (graphs
        need CUDA; on a CPU device the request degrades to `compiled`)."""
        opts = self.options
        if not opts.svgd_compile:
            return "eager"
        if opts.svgd_cuda_graph and self.device.type == "cuda":
            return "graphed"
        return "compiled"

    def _make_runner(self):
        """The split step's `fused.StepRunner` on a target with closed-form row Jacobians;
        None for a robot behind its own pose provider (`_step_eager`, autograd)."""
        self._runner = None
        if self._tg.analytic:
            self._runner = fused.StepRunner(self._tg, self._sc, self.N, self._step_mode())
        return self._runner

    def _diagnose(self, H, want_lam):
        """The exact `lambda_max(H)` (eager `eigvalsh`) and `||H||_F / lambda_max`, at the
        dual-update checks only (`want_lam`): a recorded diagnostic, never part of the step."""
        if not want_lam:
            return None, None
        lam = fused.lambda_max(H)
        fro = H.flatten(1).norm(dim=1)
        return lam, fro / torch.clamp(lam, min=torch.finfo(lam.dtype).tiny)

    def _stage1(self, X):
        """`(pre, cfg)`: what a step computes first from `X` -- the split runner's stage 1
        `(cfg, q_plant)`, or the eager step's evaluation -- handed to the step as `pre` so it is
        not computed twice, and the configuration the runaway test reads
        (`svgd_runaway_check = step_fused`)."""
        if self._runner is not None:
            out = self._runner.s1(X)
            self._tg._count("map_forward")
            return out, out[0]
        ev = self._tg.evaluate(X)
        return ev, ev.cfg.detach()

    def _runaway_step(self, X, S, m_k, mode, live_b, n_live, stats, plog, step_no):
        """A runaway found between inner steps (`svgd_runaway_check` step / step_fused),
        handled exactly as at a check: redrawn under `native`, dropped otherwise. Returns
        `(X, S, live_b, n_live)`."""
        N = X.shape[0]
        n_k = int(m_k.sum().item())
        if mode == "native":
            fresh, _ = self._draw_native(N, self._gen)
            fresh, _ = self._tg.project(fresh)
            X = torch.where(m_k.unsqueeze(1), fresh, X)
            S = al.reset(S, m_k)
            stats["n_resampled"] += n_k
            stats["n_resampled_step"] += n_k
            if plog is not None:
                plog.die(m_k, step_no, self._particle_reach(X), reborn=True)
        else:
            live_b = live_b & ~m_k
            S = al.drop(S, m_k)
            n_live -= n_k
            stats["n_dropped"] += n_k
            stats["n_dropped_step"] += n_k
            self._col.dead = (~live_b).cpu().numpy()
            if plog is not None:
                plog.die(m_k, step_no, None, reborn=False)
        return X, S, live_b, n_live

    def _step_split(self, X, S, want_lam=False, pre=None):
        """One step as `fused`'s three stages with the collision row between them: stage 1,
        the plant vector copied to the host, stage 2 launched on the GPU, the collision row on
        the CPU (in this process), stage 3. Returns `(X_new, clip [N], n_clip [N], lambda_max
        [N] or None, ||H||_F / lambda_max [N] or None, repulsion/drive ratio [], the kernel's
        bandwidth(s) [n_factors])`. `pre`: stage 1's output for this `X` (`_stage1`), if
        already computed."""
        r = self._runner
        bp = self._tg.bp
        if pre is None:
            cfg, q_plant = r.s1(X)
            self._tg._count("map_forward")
        else:
            cfg, q_plant = pre
        col = (None, None)
        qp = q_plant.to("cpu", torch.float64).numpy() if bp._has_collision else None
        out2 = r.s2(X, cfg)          # (J_q, kin), plus (ld, J_ld) with the flow log-det term
        J_q, kin = out2[0], out2[1]
        if qp is not None:
            col = self._col.eval(qp, need_grad=True)
        if bp.has_map:
            self._tg._count("map_jacobian")
        kw = dict(device=self.device, dtype=self.dtype)
        col_row = None if col[0] is None else torch.as_tensor(col[0]).to(**kw)
        col_grad = None if col[1] is None else torch.as_tensor(col[1]).to(**kw)
        o = r.s3(X, cfg, J_q, kin, col_row, col_grad, fused.state_dict(S), *out2[2:])
        lam, fro_ratio = self._diagnose(o["H"], want_lam)
        return o["X"], o["clip"], o["n_clip"], lam, fro_ratio, o["ratio"], o["bw"]

    def _step_eager(self, X, S, want_lam=False, pre=None):
        """The same step through autograd (a robot behind its own pose provider). `pre`: this
        `X`'s evaluation (`_stage1`), if already computed."""
        tg = self._tg
        sc = self._sc
        ev = tg.evaluate(X) if pre is None else pre
        J_q = tg.jacobian_q(ev).detach()
        J_h, J_g = tg.row_jacobians_ev(ev, J_q)
        dFc, dFx = tg.cost_parts(ev)
        gF = (J_q.transpose(1, 2) @ dFc.unsqueeze(2)).squeeze(2) + dFx
        live = fused.live_mask(sc, S)
        pose = pose_jac = None
        if sc.kernel == "pose":
            pose, pose_jac = tg.pose_and_jacobian_ev(ev)
        K, R, kernel_on, bw = fused.kernel_terms(sc, ev.cfg, ev.finite, X, live, tg=tg,
                                                 pose=pose, pose_jac=pose_jac)
        with torch.no_grad():
            phi, H, ratio = fused.direction_and_hessian(
                tg, sc, X, gF.detach(), J_q, J_h.detach(), J_g.detach(), ev.h.detach(),
                ev.g.detach(), ev.finite, K, R, kernel_on, S, live)
            Xn, clip, n_clip = fused.step_from(tg, sc, X, phi, H, live)
        lam, fro_ratio = self._diagnose(H, want_lam)
        return Xn, clip, n_clip, lam, fro_ratio, ratio, bw

    def _row_group_index(self):
        """`(h_row_group [m_e], g_row_group [m_i], n_groups)`: each `h` / `g` column's index
        into `bp.row_groups`, as device tensors built here (never attributes of the target,
        so the compiled stages' structure signature does not see them)."""
        bp = self._tg.bp
        li = lambda v: torch.tensor(v, dtype=torch.long, device=self.device)
        return li(bp.h_row_group), li(bp.g_row_group), len(bp.row_groups)

    ## ---------------------------------- swarm -----------------------------------------
    def _particle_reach(self, X):
        """`[N]` numpy: each particle's arm-frame conditioning reach |X_WA(b)^-1 X(c)| (m) on a
        mobile learned program -- the distance the flow is asked to reach -- else None."""
        bp = self._tg.bp
        if not (bp.is_learned and getattr(bp, "is_mobile", False)):
            return None
        with torch.no_grad():
            c6, _, _ = bp._split(X)
            p = bp._local_pose7(bp.base(X), c6)[:, :3]
        return p.norm(dim=1).detach().to("cpu", torch.float64).numpy()

    def _swarm(self, X, S, deadline, outer_iters, inner_iters, record):
        """The outer/inner loop; returns `(X, S, stop_status, stats)`.

        THE GATE-EDGE RULE (Thomas, 2026-10-12). A stall stop is accepted only once the float64
        Drake re-check (`_select`, the same one the end selection runs) passes: the selection is
        made HERE, at the stall, and handed back as `stats["selection"]` for `solve` to reuse, so
        a cell whose first re-check passes runs exactly one re-check, as before. If none passes,
        the swarm does not stop: the stall counter resets, the solve's feasibility level
        `feas_level` (the per-row test `v <= feas_level`, 1.0 = the gate, used by the stop rule,
        the trace and the selection's mask alike) is multiplied by 0.9, the failure is recorded,
        and the swarm continues to the next stall. Nothing float64 runs anywhere else: the
        wall-clock, step-cap and all_dead stops select at the end as before, at the current
        level."""
        opts = self.options
        tg = self._tg
        N = X.shape[0]
        step_fn = self._step_split if self._runner is not None else self._step_eager
        stats = dict(outer=0, inner=0, n_resampled=0, n_dropped=0, n_dual_updates=0,
                     n_multiplier_clipped=0, bound_clip=0.0, bound_clip_count=0,
                     best_history=[], trace=[], stop_reason="step_cap", lam_med=[], lam_max=[],
                     ratio=[], fro_ratio=[])
        clip_tot = torch.zeros((), dtype=self.dtype, device=self.device)
        nclip_tot = torch.zeros((), dtype=torch.long, device=self.device)
        ## Multiplier clips by row group (`BatchedProgram.row_groups`), accumulated on the
        ## device at the dual checks -- which run eagerly, outside any compiled / captured
        ## stage -- and moved to the host once, after the loop.
        h_grp, g_grp, n_grp = self._row_group_index()
        mclip_grp = torch.zeros(n_grp, dtype=torch.long, device=self.device)
        best_seen = float("inf")
        stale = 0
        feas_level = 1.0
        stats["recheck_failures"] = []
        status = STATUS_STEP_CAP
        ## `svgd_resample`: the runaway threshold (`keep` never treats a finite particle as
        ## runaway) and the live set's host mirror (`n_live`; the device copy is `S.live`).
        mode = self._resample
        ## The objective the stall rule reads (`svgd_stop_select_objective`): the full one under
        ## 'full' (the pin), the shared one under 'shared'. `best_history`, the trace's
        ## `min_F_feasible` and the recorded best particle all follow it.
        shared_obj = self._shared_objective
        q_max = math.inf if mode == "keep" else float(opts.svgd_resample_q_max)
        n_live = N
        live_b = torch.ones(N, dtype=torch.bool, device=self.device)
        ## `svgd_runaway_check = step` (a smoke diagnostic): the configuration-only runaway test
        ## after every inner step too, handled as at a check. `svgd_particle_log`: every particle
        ## life, by its conditioning reach at the draw (`ParticleLog`).
        check_mode = str(getattr(opts, "svgd_runaway_check", "check"))
        every_step = check_mode == "step"
        ## `step_fused`: the same test at the same points (before inner step k > 0 = after
        ## step k - 1, never after the last, which the check follows), on stage 1's own output.
        fused_check = check_mode == "step_fused"
        all_b = torch.ones(N, dtype=torch.bool, device=self.device)
        plog = ParticleLog(self._particle_reach(X)) if getattr(opts, "svgd_particle_log", False) else None
        stats["n_resampled_step"] = 0
        stats["n_dropped_step"] = 0
        for t_outer in range(outer_iters):
            clip_check = torch.zeros((), dtype=self.dtype, device=self.device)
            for k in range(inner_iters):
                pre = None
                if fused_check and k > 0:
                    pre, cfg_k = self._stage1(X)
                    m_k = al.resample_mask(cfg_k, all_b, q_max) & live_b
                    if bool(m_k.any()):
                        ## stats["inner"] already counts step k - 1: the same step number
                        ## `step` records after it.
                        X, S, live_b, n_live = self._runaway_step(
                            X, S, m_k, mode, live_b, n_live, stats, plog, stats["inner"])
                        if mode == "native":
                            pre, _ = self._stage1(X)
                X, clip, n_clip, lam, fro_ratio, ratio, bw = step_fn(
                    X, S, want_lam=(k == inner_iters - 1), pre=pre)
                stats["bw"] = bw
                if every_step and k < inner_iters - 1:
                    ## The last inner step is followed by the check itself.
                    with torch.no_grad():
                        cfg_k = tg.bp._config(X)
                    tg._count("map_forward")
                    m_k = al.resample_mask(cfg_k, all_b, q_max) & live_b
                    if bool(m_k.any()):
                        X, S, live_b, n_live = self._runaway_step(
                            X, S, m_k, mode, live_b, n_live, stats, plog, stats["inner"] + 1)
                if lam is not None:
                    lam_f = torch.where(torch.isfinite(lam), lam, torch.full_like(lam, float("nan")))
                    stats["lam_med"].append(torch.nanmedian(lam_f))
                    stats["lam_max"].append(torch.nan_to_num(lam_f, nan=float("-inf")).max())
                    stats["fro_ratio"].append(torch.nanmedian(torch.where(
                        torch.isfinite(fro_ratio), fro_ratio, torch.full_like(fro_ratio, float("nan")))))
                stats["ratio"].append(ratio)
                clip_check = clip_check + torch.nan_to_num(clip, nan=0.0).sum()
                nclip_tot = nclip_tot + n_clip.sum()
                stats["inner"] += 1
            clip_tot = clip_tot + clip_check
            ## -- the check, at the current swarm: the dual step, unconditionally --
            with torch.no_grad():
                ev = tg.evaluate(X, need_grad=False)
            h_d, g_d = ev.h, ev.g
            if n_live < N:
                ## A dropped particle takes no dual step either: zero rows leave its (zeroed)
                ## multipliers at zero and count no clip.
                h_d = torch.where(live_b.unsqueeze(1), h_d, torch.zeros_like(h_d))
                g_d = torch.where(live_b.unsqueeze(1), g_d, torch.zeros_like(g_d))
            S, n_clipped, (lam_rows, mu_rows) = al.dual_update(
                h_d, g_d, S, self._alpha, float(opts.svgd_multiplier_max), by_row=True)
            mclip_grp = (mclip_grp + al.by_group(lam_rows, h_grp, n_grp)
                         + al.by_group(mu_rows, g_grp, n_grp))
            stats["n_dual_updates"] += 1
            mask = al.resample_mask(ev.cfg, ev.finite, q_max)
            v = torch.nan_to_num(ev.infeas, nan=float("inf"))
            if mode == "native":
                n_re, n_die = int(mask.sum().item()), 0
                feas = (v <= feas_level) & ~mask
            else:
                ## `drop` / `keep`: the masked LIVE particles die at this check; nothing is
                ## redrawn. The live set below is the one after the deaths.
                die = mask & live_b
                n_re, n_die = 0, int(die.sum().item())
                live_b = live_b & ~die
                feas = (v <= feas_level) & ~mask & live_b
                v = torch.where(live_b, v, torch.full_like(v, float("inf")))
            F_obj = ev.out.F_reported if shared_obj else ev.F
            F = torch.where(feas, torch.nan_to_num(F_obj, nan=float("inf")),
                            torch.full_like(F_obj, float("inf")))
            if n_live - n_die > 0:
                i_best = int(torch.argmin(F).item()) if bool(feas.any()) else int(torch.argmin(v).item())
                record(X[i_best])
            stats["trace"].append(tg.trace_row(ev, S, n_clipped, n_re, clip_check,
                                               live=None if n_live - n_die == N else live_b,
                                               feas_level=feas_level))
            stats["n_multiplier_clipped"] += int(n_clipped.item())
            if n_re:
                fresh, _ = self._draw_native(N, self._gen)
                fresh, _ = tg.project(fresh)
                X = torch.where(mask.unsqueeze(1), fresh, X)
                S = al.reset(S, mask)
                stats["n_resampled"] += n_re
                if plog is not None:
                    plog.die(mask, stats["inner"], self._particle_reach(X), reborn=True)
            if n_die:
                if plog is not None:
                    plog.die(die, stats["inner"], None, reborn=False)
                S = al.drop(S, die)
                n_live -= n_die
                stats["n_dropped"] += n_die
                self._col.dead = (~live_b).cpu().numpy()
            stats["outer"] = t_outer + 1
            ## -- the stop rule: the best feasible particle's objective --
            f_best = float(F.min().item())
            stats["best_history"].append(f_best)
            if n_live == 0:
                status = STATUS_INFEASIBLE
                stats["stop_reason"] = "all_dead"
                break
            if math.isfinite(f_best):
                if not math.isfinite(best_seen) or f_best < best_seen - float(opts.svgd_stop_rel) * abs(best_seen):
                    best_seen = f_best
                    stale = 0
                else:
                    stale += 1
                if stale >= int(opts.svgd_stop_patience):
                    ## The gate-edge rule: the stop stands only if the float64 re-check passes.
                    sel = self._select(X, S, STATUS_CONVERGED, feas_level)
                    if sel.drake_ok:
                        status = STATUS_CONVERGED
                        stats["stop_reason"] = "converged"
                        stats["selection"] = sel
                        break
                    feas_level *= 0.9
                    stale = 0
                    stats["recheck_failures"].append(dict(
                        outer=t_outer + 1, n_feasible=sel.n_feasible, selected=int(sel.selected),
                        drake_max_violation=(None if sel.drake_viol is None else float(sel.drake_viol)),
                        feas_level=feas_level, seconds=sel.seconds))
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if time.perf_counter() >= deadline:
                status = STATUS_WALL_CLOCK
                stats["stop_reason"] = "wall_clock"
                break
        stats["n_live"] = n_live
        stats["feas_level"] = feas_level
        if plog is not None:
            stats["particle_log"] = plog.finish(live_b, stats["inner"])
        stats["bound_clip"] = float(clip_tot.item())
        stats["bound_clip_count"] = int(nclip_tot.item())
        stats["multiplier_clips_by_group"] = dict(zip(
            self._tg.bp.row_groups, (int(n) for n in mclip_grp.cpu().tolist())))
        ## Per-step diagnostics, moved to the host once.
        to_np = lambda xs: (torch.stack(xs).detach().to("cpu", torch.float64).numpy()
                            if xs else np.zeros(0))
        lm, lx, ra = to_np(stats.pop("lam_med")), to_np(stats.pop("lam_max")), to_np(stats.pop("ratio"))
        fr = to_np(stats.pop("fro_ratio"))
        stats["frobenius_over_lambda_median"] = float(np.nanmedian(fr)) if np.isfinite(fr).any() else None
        stats["lambda_max_median"] = float(np.nanmedian(lm)) if np.isfinite(lm).any() else None
        stats["lambda_max_max"] = float(np.nanmax(lx[np.isfinite(lx)])) if np.isfinite(lx).any() else None
        stats["repulsion_ratio_median"] = float(np.nanmedian(ra)) if np.isfinite(ra).any() else None
        bw = stats.pop("bw", None)
        stats["bandwidths"] = (None if bw is None or self._sc.kernel == "none" else
                               [float(b) for b in bw.detach().to("cpu", torch.float64).numpy()])
        return X, S, status, stats

    ## -------------------------------- Drake re-check ----------------------------------
    def _drake_max_violation(self, x_full):
        """`max` over every binding of the worst signed violation (mirrors
        `benchmark.binding_worst`, kept local so the solver does not import the harness)."""
        prog = self.program.prog
        worst = -np.inf
        for binding in prog.GetAllConstraints():
            ev = binding.evaluator()
            value = np.asarray(prog.EvalBinding(binding, x_full), dtype=float).flatten()
            lb = np.asarray(ev.lower_bound(), dtype=float).flatten()
            ub = np.asarray(ev.upper_bound(), dtype=float).flatten()
            below = np.where(np.isfinite(lb), lb - value, -np.inf)
            above = np.where(np.isfinite(ub), value - ub, -np.inf)
            w = float(np.max(np.maximum(below, above))) if value.size else -np.inf
            if not np.isfinite(w) and np.isnan(w):
                w = np.inf
            worst = max(worst, w)
        return worst

    def _drake_recheck(self, X_np, order, n_feasible):
        """The exact float64 re-check of the candidates `order` (particle indices, in order) in
        Drake: the first whose worst signed violation is within `tol` -- if the batched rows
        called any particle feasible -- is selected and passes, else the smallest violation is
        selected and fails. Returns `(selected, drake_max_violation, drake_ok)`."""
        bp = self._tg.bp
        selected, drake_viol, drake_ok = None, np.inf, False
        for j in order:
            vj = self._drake_max_violation(bp.to_drake_x(X_np[j]))
            if n_feasible and vj <= self.tol:
                selected, drake_viol, drake_ok = j, vj, True
                break
            if vj < drake_viol:
                selected, drake_viol = j, vj
        if not drake_ok:
            drake_ok = bool(drake_viol <= self.tol)
        return selected, drake_viol, drake_ok

    def _select(self, X, S, stop, feas_level):
        """The selection at a stop: the particles feasible on the batched rows at `feas_level`
        (`v <= feas_level`), by objective; the top `svgd_recheck_topk` re-checked exactly in
        Drake (`_drake_recheck`, float64, same x). Run once at the end of the solve -- or at a
        stall, by the gate-edge rule, whose passing selection `solve` then reuses. Returns a
        namespace: the evaluation `evf`, `v`, `Fv`, `feas`, `n_feasible`, `live_np`, `n_live`,
        `bound_rounding`, `x_ret`, `status`, `drake_ok`, `solver_ok`, `selected`, `drake_viol`,
        `cands` and the `seconds` it took."""
        t = time.perf_counter()
        tg = self._tg
        bp = tg.bp
        N = X.shape[0]
        x0_np = self._x0_np
        opts = self.options
        with torch.no_grad():
            evf = tg.evaluate(X, need_grad=False)
        v = torch.nan_to_num(evf.infeas, nan=float("inf")).cpu().double().numpy()
        ## Ordered by the objective `svgd_stop_select_objective` names: `evf.F` (the full one,
        ## the pin) or `evf.out.F_reported` (the shared one); `Fv` is that one.
        F_sel = evf.out.F_reported if self._shared_objective else evf.F
        Fv = torch.nan_to_num(F_sel, nan=float("inf")).cpu().double().numpy()
        ## A dropped particle is never feasible and never selected (`svgd_resample`).
        live_np = (S.live > 0).cpu().numpy() if S.live is not None else np.ones(N, dtype=bool)
        n_live = int(live_np.sum())
        if n_live < N:
            v = np.where(live_np, v, np.inf)
        feas = v <= feas_level
        n_feasible = int(feas.sum())
        ## The swarm's clamp onto B ran in the swarm's dtype, whose rounding of a bound can sit
        ## an ulp outside the float64 bound Drake holds; the same clamp in float64 removes that
        ## (it moves no coordinate by more than the swarm dtype's rounding, recorded).
        X32 = X.detach().cpu().double().numpy()
        lo64, hi64 = bp._variable_bounds()
        X_np = np.minimum(np.maximum(X32, lo64), hi64)
        bound_rounding = float(np.nan_to_num(np.abs(X_np - X32), nan=0.0).max(initial=0.0))
        k = max(1, int(opts.svgd_recheck_topk))
        polish = None      # `svgd_polish`: the stats of the float64 polish, when one ran
        if n_live == 0:
            ## Every particle dropped: nothing to select. A NaN point, so `verify` scores it
            ## `nan` and run_grid scores the last recorded iterate under `recovered_*`.
            x_ret, status, drake_ok, solver_ok, selected, drake_viol, cands = (
                np.full_like(x0_np, np.nan), STATUS_INFEASIBLE, False, False, -1, None, [])
        elif not np.isfinite(v).any():
            x_ret, status, drake_ok, solver_ok, selected, drake_viol, cands = (
                x0_np.copy(), STATUS_NAN, False, False, -1, None, [])
        else:
            if n_feasible:
                order = [int(i) for i in np.argsort(np.where(feas, Fv, np.inf), kind="stable")[:min(k, n_feasible)]]
            else:
                if n_live < N:
                    ## Never re-check a dropped particle: it is never selected, and its x may
                    ## be non-finite, which Drake's SetPositions aborts the interpreter on.
                    order = [int(i) for i in np.argsort(v, kind="stable") if live_np[i]][:k]
                else:
                    order = [int(i) for i in np.argsort(v, kind="stable")[:k]]
            cands = order
            selected, drake_viol, drake_ok = self._drake_recheck(X_np, order, n_feasible)
            x_ret = X_np[selected].copy()
            if opts.svgd_polish == "newton" and drake_ok:
                x_ret, drake_viol, polish = self._polish_newton(x_ret, drake_viol)
            solver_ok = bool(feas[selected])
            status = STATUS_CONVERGED if drake_ok else (
                stop if stop in (STATUS_WALL_CLOCK, STATUS_STEP_CAP) else STATUS_INFEASIBLE)
        return SimpleNamespace(
            evf=evf, v=v, Fv=Fv, feas=feas, n_feasible=n_feasible, live_np=live_np, n_live=n_live,
            bound_rounding=bound_rounding, x_ret=x_ret, status=status, drake_ok=bool(drake_ok),
            solver_ok=bool(solver_ok), selected=selected, drake_viol=drake_viol, cands=cands,
            polish=polish, seconds=time.perf_counter() - t)

    ## ------------------------------- float64 polish -----------------------------------
    def _drake_rows(self, x_full, with_gradient=False):
        """Every row of every binding in `prog.GetAllConstraints()` at `x_full`, float64:
        `(value, lb, ub, J)` stacked over the bindings, `J` the rows' Jacobian w.r.t. the FULL
        decision vector (None unless `with_gradient`). The gradient is one AutoDiffXd pass
        seeded with the identity on `x_full`; a row returned with an empty derivative block
        (a constant row) gets a zero gradient."""
        from pydrake.autodiffutils import InitializeAutoDiff
        prog = self.program.prog
        n = x_full.size
        x_ad = InitializeAutoDiff(np.asarray(x_full, dtype=float)).reshape(-1) if with_gradient else None
        vals, lbs, ubs, grads, labels = [], [], [], [], []
        for binding in prog.GetAllConstraints():
            ev = binding.evaluator()
            lb = np.asarray(ev.lower_bound(), dtype=float).reshape(-1)
            desc = ev.get_description() or type(ev).__name__
            subs = [(c.description or "row", k) for c in getattr(self.program, "constraints", [])
                    for k in range(len(c))] if desc == "AllIKFlowConstraints" else []
            labels += ([f"{desc}/{name}[{k}]" for name, k in subs] if len(subs) == lb.size else
                       [f"{desc}[{r}]" for r in range(lb.size)])
            ub = np.asarray(ev.upper_bound(), dtype=float).reshape(-1)
            if with_gradient:
                out = np.asarray(prog.EvalBinding(binding, x_ad)).reshape(-1)
                val = np.array([a.value() for a in out], dtype=float)
                G = np.zeros((out.size, n))
                for r, a in enumerate(out):
                    d = np.asarray(a.derivatives(), dtype=float).reshape(-1)
                    if d.size == n:
                        G[r] = d
                    elif d.size:
                        raise RuntimeError(f"svgd polish: {ev.get_description()!r} row {r} has a "
                                           f"{d.size}-long derivative block, expected {n} or 0")
                grads.append(G)
            else:
                val = np.asarray(prog.EvalBinding(binding, x_full), dtype=float).reshape(-1)
            vals.append(val)
            lbs.append(lb)
            ubs.append(ub)
        cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)
        J = (np.vstack(grads) if grads else np.zeros((0, n))) if with_gradient else None
        self._drake_row_labels = labels
        return cat(vals), cat(lbs), cat(ubs), J

    def _polish_newton(self, x_lumped, viol0):
        """`svgd_polish = newton` (a smoke, 2026-10-18): float64 minimum-norm Gauss-Newton
        steps on the ACTIVE rows of the returned particle, in Drake's full decision vector
        (only the lumped coordinates move). Active = every equality row (`lb == ub`), targeted
        at `lb`, plus every inequality row within `tol` of a finite bound: a VIOLATED one is
        targeted at the bound it violates (driven), a SATISFIED one at its current value (held,
        residual 0), so the linearised step neither spends its slack nor pushes it through the
        bound; read from the bounds alone, never the row names. The step is clamped onto the
        variable bounds and ACCEPTED only if the worst signed violation over ALL rows
        (`_drake_max_violation`) does not rise and stays within `tol`; the first rejection ends
        the polish, so the returned point is never worse than the unpolished one. Stops after
        `svgd_polish_steps` accepted steps, or once a step improves the worst violation by less
        than 10x. Returns
        `(x_lumped, worst_violation, stats)`."""
        t = time.perf_counter()
        bp = self._tg.bp
        prog = self.program.prog
        tol = self.tol
        x = bp.to_drake_x(x_lumped)
        n = x.size
        lumped = np.zeros(n, dtype=bool)
        lumped[bp._lumped_idx] = True
        lo = np.full(n, -np.inf)
        hi = np.full(n, np.inf)
        for binding in prog.bounding_box_constraints():
            ev = binding.evaluator()
            idx = prog.FindDecisionVariableIndices(binding.variables())
            lo[idx] = np.maximum(lo[idx], np.asarray(ev.lower_bound(), dtype=float).reshape(-1))
            hi[idx] = np.minimum(hi[idx], np.asarray(ev.upper_bound(), dtype=float).reshape(-1))
        x0 = x.copy()
        v_cur = float(viol0)
        val0, lb_all, ub_all, _ = self._drake_rows(x)
        eq = lb_all == ub_all
        fin_lb, fin_ub = np.isfinite(lb_all), np.isfinite(ub_all)
        steps, rejected, active_ineq, n_active, step_viols = 0, 0, None, None, []
        held_ineq, driven_ineq = None, None
        reject_kind, reject_row = None, None
        for _ in range(max(0, int(self.options.svgd_polish_steps))):
            val, lb, ub, J = self._drake_rows(x, with_gradient=True)
            near_lb = ~eq & fin_lb & (np.abs(val - lb) <= tol)
            near_ub = ~eq & fin_ub & (np.abs(val - ub) <= tol) & ~near_lb
            active = eq | near_lb | near_ub
            ## An active inequality already inside its bounds is HELD at its current value (the
            ## step keeps it where it is, spending none of its slack); one outside is DRIVEN to
            ## the bound it violates: the target is the value clipped onto [lb, ub].
            driven = (near_lb | near_ub) & ((val < lb) | (val > ub))
            held = (near_lb | near_ub) & ~driven
            target = np.where(eq, lb, np.clip(val, lb, ub))
            if active_ineq is None:
                active_ineq, n_active = int((near_lb | near_ub).sum()), int(active.sum())
                held_ineq, driven_ineq = int(held.sum()), int(driven.sum())
            r = (val - target)[active]
            Ja = J[active][:, lumped]
            if r.size == 0 or not np.all(np.isfinite(r)) or not np.all(np.isfinite(Ja)):
                break
            dx = np.zeros(n)
            dx[lumped] = np.linalg.lstsq(Ja, -r, rcond=1e-12)[0]
            x_new = np.minimum(np.maximum(x + dx, lo), hi)
            v_new = float(self._drake_max_violation(x_new))
            step_viols.append(v_new)
            if not (np.isfinite(v_new) and v_new <= v_cur and v_new <= tol):
                rejected += 1
                ## 'outside_gate': the step left the gate (or went non-finite); 'worse': it
                ## stayed within the gate but raised the worst violation (round-off once the
                ## equalities are at machine precision).
                reject_kind = "outside_gate" if not (np.isfinite(v_new) and v_new <= tol) else "worse"
                ## Which row the rejected candidate's worst violation sits on, and whether that
                ## row was in the active set (a diagnostic for the smoke).
                vn, _, _, _ = self._drake_rows(x_new)
                w = np.maximum(np.where(fin_lb, lb_all - vn, -np.inf), np.where(fin_ub, vn - ub_all, -np.inf))
                jw = int(np.nanargmax(np.where(np.isnan(w), np.inf, w)))
                reject_row = dict(row=self._drake_row_labels[jw], active=bool(active[jw]),
                                  value=float(vn[jw]), value_before=float(val[jw]),
                                  lb=float(lb_all[jw]), ub=float(ub_all[jw]),
                                  dx=float(np.linalg.norm(x_new - x)))
                break
            improved_10x = v_new <= 0.1 * v_cur
            x, v_cur, steps = x_new, v_new, steps + 1
            if not improved_10x:
                break
        ## What the move did to the rows that were NOT active at the start: the largest drop in
        ## slack toward a finite bound, and the smallest slack before and after (a diagnostic of
        ## the minimum-norm step crossing toward a nonbinding inequality).
        val1 = self._drake_rows(x)[0] if steps else val0
        inactive = ~eq & ~((fin_lb & (np.abs(val0 - lb_all) <= tol)) | (fin_ub & (np.abs(val0 - ub_all) <= tol)))
        slack = lambda v: np.minimum(np.where(fin_lb, v - lb_all, np.inf), np.where(fin_ub, ub_all - v, np.inf))
        s0, s1 = slack(val0)[inactive], slack(val1)[inactive]
        fin = np.isfinite(s0) & np.isfinite(s1)
        drop = np.where(fin, s0 - s1, -np.inf)
        labels_inactive = [lab for lab, keep in zip(self._drake_row_labels, inactive) if keep]
        jd = int(np.argmax(drop)) if drop.size and np.isfinite(drop).any() else None
        stats = dict(
            polish_steps=int(steps), polish_rejected=int(rejected), polish_reject_kind=reject_kind,
            polish_viol_before=float(viol0), polish_viol_after=float(v_cur),
            polish_step_viols=[float(u) for u in step_viols],
            polish_active_ineq=None if active_ineq is None else int(active_ineq),
            polish_active_ineq_held=held_ineq, polish_active_ineq_driven=driven_ineq,
            polish_active_rows=n_active,
            polish_dx=float(np.linalg.norm(x - x0)),
            polish_inactive_slack_drop=float(np.max(s0[fin] - s1[fin], initial=0.0)),
            polish_inactive_slack_drop_row=(None if jd is None or not drop[jd] > 0 else
                                            dict(row=labels_inactive[jd], slack_before=float(s0[jd]),
                                                 slack_after=float(s1[jd]))),
            polish_reject_row=reject_row,
            polish_inactive_min_slack_before=float(np.min(s0[fin], initial=np.inf)),
            polish_inactive_min_slack_after=float(np.min(s1[fin], initial=np.inf)),
            polish_seconds=time.perf_counter() - t)
        return bp.from_drake_x(x), v_cur, stats

    ## ----------------------------------- solve ----------------------------------------
    def _kernel_spread(self, X, evf, feas):
        """`feasible_spread_kernel`: the median pairwise distance among the feasible (live)
        particles at stop IN THE KERNEL'S OWN SPACE and units (`fused.kernel_features`): the
        configuration for `q`, the normalised y (or its block) for `x` / `z` / `c`, the
        [position; canonical quaternion] 7-vector for `pose`; for a product kernel (`cz`, `qz`)
        one spread per factor, a 2-list. None under `none`."""
        space = self._sc.kernel
        if space == "none":
            return None
        pose = None
        if space == "pose":
            quat, pos = evf.out.pose_frame
            pose = torch.cat([pos, fused.canonical_quat(quat)], dim=1)
        feats = fused.kernel_features(space, self._tg, X, evf.cfg, pose)
        idx = np.flatnonzero(feas)
        out = [_median_pairwise_distance(u.detach().cpu().double().numpy()[idx]) for u, _, _ in feats]
        return out[0] if len(out) == 1 else out

    def solve(self):
        program = self.program
        opts = self.options
        t0 = time.perf_counter()
        phase = {}
        wall = float(opts.max_wall_time)
        swarm_deadline = t0 + wall * (1.0 - float(opts.svgd_time_reserve))

        self._build()
        tg = self._tg
        bp = tg.bp
        self._col.reset()
        self._make_runner()
        counts0 = dict(getattr(program, "eval_counts", {}) or {})

        x0_np = np.asarray(program.prog.GetInitialGuess(program.lumped_vars), dtype=float)
        self._x0_np = x0_np
        X, clip, init_stats = self._init_particles(x0_np)
        N = X.shape[0]
        extras = dict(init_protocol=opts.svgd_paired_init,
                      clip_distance=clip.detach().cpu().numpy().tolist(),
                      init_stats=init_stats,
                      region_scale=tg.s.detach().cpu().double().numpy().tolist(),
                      step_mode=(self._runner.mode if self._runner is not None else "eager (autograd path)"),
                      step_reused_template=bool(self._runner is not None and self._runner.reused),
)

        ## -- optional CEM warm-up --
        warmup_steps = 0
        if opts.svgd_warmup == "cem" and N > 1:
            from src.svgd.warmup import cem_warmup
            t = time.perf_counter()
            X, wstats = cem_warmup(tg, X, self._rho, int(opts.svgd_warmup_iters),
                                   float(opts.svgd_warmup_elite), self._gen,
                                   deadline=swarm_deadline)
            warmup_steps = wstats.get("iters", 0)
            extras["warmup"] = wstats
            phase["warmup"] = time.perf_counter() - t
        S = self._init_state(X)
        phase["init"] = time.perf_counter() - t0 - phase.get("warmup", 0.0)

        def record(x_best):
            program.RecordIterate(x_best.detach().to(device="cpu", dtype=torch.float64).numpy())

        ## -- swarm --
        t = time.perf_counter()
        outer_iters = int(opts.max_iter) if opts.max_iter is not None else int(opts.svgd_outer_iters)
        inner_iters = max(1, int(opts.svgd_inner_iters))
        X, S, stop, sstats = self._swarm(X, S, swarm_deadline, outer_iters, inner_iters, record)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        phase["swarm"] = time.perf_counter() - t

        ## -- select: feasible on the batched rows, by objective; exact Drake re-check. A stall stop
        ## already made it (the gate-edge rule, `_swarm`): reuse it, never re-check twice. --
        t = time.perf_counter()
        sel = sstats.pop("selection", None)
        if sel is None:
            sel = self._select(X, S, stop, float(sstats.get("feas_level", 1.0)))
        else:
            phase["swarm"] -= sel.seconds          # the stall's selection is the select phase
        evf, v, feas, n_feasible, n_live, live_np = sel.evf, sel.v, sel.feas, sel.n_feasible, sel.n_live, sel.live_np
        x_ret, status, drake_ok, solver_ok = sel.x_ret, sel.status, sel.drake_ok, sel.solver_ok
        selected, drake_viol, cands = sel.selected, sel.drake_viol, sel.cands
        extras["bound_rounding"] = sel.bound_rounding
        cfg_np = evf.cfg.detach().cpu().double().numpy()
        spread = (_median_pairwise_distance(cfg_np[:, :bp.ndof][feas])
                  if n_feasible >= 2 else None)
        spread_kernel = self._kernel_spread(X, evf, feas) if n_feasible >= 2 else None
        phase["select"] = sel.seconds + (time.perf_counter() - t)

        counts = dict(getattr(program, "eval_counts", {}) or {})
        map_evals = int(counts.get("map_forward", 0) - counts0.get("map_forward", 0))
        total = time.perf_counter() - t0
        rows = sstats.get("trace", [])
        if rows:
            T_np = torch.stack(rows).detach().to(device="cpu", dtype=torch.float64).numpy()
            trace = {name: [float(x) for x in T_np[:, j]] for j, name in enumerate(_Target.TRACE_COLUMNS)}
        else:
            trace = {name: [] for name in _Target.TRACE_COLUMNS}
        def inf_norms(M):
            if M.shape[1] == 0:
                return np.zeros(M.shape[0])
            return M.detach().abs().amax(dim=1).cpu().double().numpy()
        lam_inf, mu_inf = inf_norms(S.lam), inf_norms(S.mu)
        ## Per row group, |lam_i|_inf (an h group) or |mu_i|_inf (a g group) over the
        ## group's rows, median over the particles at stop.
        h_grp, g_grp, n_grp = self._row_group_index()
        grp_inf = (al.inf_norm_by_group(S.lam.detach(), h_grp, n_grp)
                   + al.inf_norm_by_group(S.mu.detach(), g_grp, n_grp))   # groups are disjoint
        grp_inf = grp_inf.cpu().double().numpy()
        if 0 < n_live < N:
            ## The multiplier statistics are over the live particles (a dropped one's are zero).
            lam_inf, mu_inf, grp_inf = lam_inf[live_np], mu_inf[live_np], grp_inf[live_np]
        grp_med = np.median(grp_inf, axis=0)   # as lam_inf_median
        mult_inf_by_group = {name: float(grp_med[j]) for j, name in enumerate(bp.row_groups)}
        extras.update(dict(
            trace=trace, derivative_mode="analytic" if tg.analytic else "autograd",
            violation_at_stop=[float(x) for x in v],
            drake_max_violation=None if drake_viol is None else float(drake_viol),
            best_history=sstats.get("best_history", []), stop_status=status_name(stop),
            total_steps=int(sstats.get("inner", 0)), eval_counts_delta={
                key: int(counts.get(key, 0) - counts0.get(key, 0)) for key in counts},
            collision_calls=int(self._col.calls), collision_configs=int(self._col.configs),
            candidates=cands, live_at_stop=[bool(x) for x in live_np],
            recheck_failures=list(sstats.get("recheck_failures", [])),
            bound_clip_count=int(sstats.get("bound_clip_count", 0)),
            warmup_steps=int(warmup_steps)))
        details = SvgdSolverDetails(
            status=int(status), status_name=status_name(status), method=self.method,
            n_particles=N, dtype=opts.svgd_dtype,
            iterations=int(sstats.get("outer", 0)), inner_steps=int(sstats.get("inner", 0)),
            map_evals=map_evals, n_feasible=n_feasible, n_resampled=int(sstats.get("n_resampled", 0)),
            resample_mode=self._resample, n_dropped=int(sstats.get("n_dropped", 0)), n_live=n_live,
            n_resampled_step=int(sstats.get("n_resampled_step", 0)),
            n_dropped_step=int(sstats.get("n_dropped_step", 0)),
            bandwidth_particles=str(getattr(opts, "svgd_bandwidth_particles", "all")),
            runaway_check=str(getattr(opts, "svgd_runaway_check", "check")),
            particle_log=sstats.get("particle_log"),
            selected_index=int(selected), phase_times=phase,
            timed_out=(stop == STATUS_WALL_CLOCK), hit_iteration_cap=(stop == STATUS_STEP_CAP),
            solver_feasible=bool(solver_ok), drake_feasible=bool(drake_ok),
            n_recheck_failures=len(sstats.get("recheck_failures", [])),
            feas_level=float(sstats.get("feas_level", 1.0)),
            polish=getattr(sel, "polish", None),
            solve_seconds=total, collision_seconds=float(self._col.seconds),
            collision_backend=str(getattr(self._col.evaluator, "backend", "autodiff")),
            collision_threads=int(getattr(self._col.evaluator, "num_threads", 1)),
            stop_reason=str(sstats.get("stop_reason", "")),
            n_dual_updates=int(sstats.get("n_dual_updates", 0)),
            lambda_max_median=sstats.get("lambda_max_median"),
            lambda_max_max=sstats.get("lambda_max_max"),
            frobenius_over_lambda_median=sstats.get("frobenius_over_lambda_median"),
            repulsion_ratio_median=sstats.get("repulsion_ratio_median"),
            lam_inf_median=float(np.median(lam_inf)), lam_inf_max=float(np.max(lam_inf)),
            mu_inf_median=float(np.median(mu_inf)), mu_inf_max=float(np.max(mu_inf)),
            bound_clip=float(sstats.get("bound_clip", 0.0)),
            n_multiplier_clipped=int(sstats.get("n_multiplier_clipped", 0)),
            multiplier_clips_by_group=dict(sstats.get("multiplier_clips_by_group") or {}),
            multiplier_inf_median_by_group=mult_inf_by_group,
            feasible_q_spread=spread, kernel=self._sc.kernel,
            bandwidths=sstats.get("bandwidths"), feasible_spread_kernel=spread_kernel,
            extras=extras)
        write_log(opts.file_print_name, details)
        return SvgdResult(program, bp.to_drake_x(x_ret), details, success=bool(drake_ok))

    ## ---------------------------------- prepare ---------------------------------------
    def prepare(self):
        """Infrastructure only, for a harness to call BEFORE it starts a cell's clock: build
        the batched program and evaluate the collision row once (Drake's first query on a
        scene builds its geometry caches). Returns the seconds spent."""
        t0 = time.perf_counter()
        self._build()
        bp = self._tg.bp
        if bp._has_collision:
            x0 = np.nan_to_num(np.asarray(self.program.prog.GetInitialGuess(self.program.lumped_vars),
                                          dtype=float))
            with torch.no_grad():
                X = torch.tensor(x0, dtype=self.dtype, device=self.device).unsqueeze(0)
                qp = bp.config_to_plant_q(bp._config(X)).to("cpu", torch.float64).numpy()
            self._col.eval(np.nan_to_num(qp), need_grad=True)
        return time.perf_counter() - t0

    ## ---------------------------------- warm-up ---------------------------------------
    def warm_up(self):
        """Pay the first flow / FK / collision calls and -- under `svgd_compile` /
        `svgd_cuda_graph` -- the compile of every stage and the capture of every graph this
        solver's (N, dtype, structure, step options) uses, outside any timed cell: a few
        steps on particles drawn around the program's current guess. Returns the seconds
        spent; `self.warmup_info` says what was compiled / captured."""
        t0 = time.perf_counter()
        self._build()
        x0 = np.nan_to_num(np.asarray(self.program.prog.GetInitialGuess(self.program.lumped_vars),
                                      dtype=float))
        X, _, _ = self._init_particles(x0)
        S = self._init_state(X)
        self._col.dead = None
        self._make_runner()
        step_fn = self._step_split if self._runner is not None else self._step_eager
        for k in range(3):
            X = step_fn(X, S, want_lam=(k == 2))[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        ## The polish's float64 AutoDiffXd pass, once, so its first call is not a timed cell's:
        ## on the soft PCS arm that first call was ~7 s per process (stage SVGD_R31).
        polish_seconds = None
        if self.options.svgd_polish == "newton":
            tp = time.perf_counter()
            self._drake_rows(self._tg.bp.to_drake_x(x0), with_gradient=True)
            polish_seconds = time.perf_counter() - tp
        if hasattr(self.program, "ResetEvalCounts"):
            self.program.ResetEvalCounts()
        r = self._runner
        self.warmup_info = dict(step_mode=r.mode if r is not None else "eager",
                                reused_template=bool(r is not None and r.reused),
                                graphs_captured=r.graphs_captured() if r is not None else 0,
                                polish_seconds=polish_seconds,
                                seconds=time.perf_counter() - t0)
        return self.warmup_info["seconds"]
