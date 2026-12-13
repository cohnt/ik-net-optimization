"""`src/svgd/batched_program.py` against the Drake programs it replays.

THE PROGRAM IS THE ORACLE. On four robots x both tasks x both arms -- Panda, iiwa, the screw
arm `screw7_p050` and the soft PCS arm `soft12`, pose and grasp, learned (`n6` charts) and
joint space -- sixteen programs built the way the benchmark builds them (hardened scenes, a
grasp scene with the target mug welded by `GenerateDiagramWithMug`), this file pins:

  1. every entry of `drake_rows` against `prog.EvalBinding(all_constraints, x)` at B = 1 and
     B = 32 (the collision row BITWISE against the same Drake functional), the extra
     bindings (z box, c box, trust region) against their own `EvalBinding`, `F` against the
     sum of every cost binding and `F_reported` against the sum without the learned-only
     regularizers, and `h` / `g` against a recomputation from the rows and the bounds;
  2. the autograd Jacobian of the rows against the program's own AutoDiffXd chain
     (`EvalAllConstraints(InitializeAutoDiff(x))`), the collision row's gradient bitwise
     against the in-process row's stored Drake gradient on the joint-space arm (and one ulp from the
     program's chain, which scales through pydrake's `float * AutoDiffXd`), and
     `jacobian_q` / `vjp_q` against autograd of `evaluate().q`. On the soft PCS arm the plant
     vector is NOT the configuration (231 floating-body positions from 12 strains): there the
     collision row's configuration gradient is the stored plant gradient through the
     program's own `config_jacobian` (forward mode), to 1e-12 relative, and the rows go
     through the robot's `TorchConfigToPlantQ`, checked against `ConfigToPlantQ`;
  3. `init_from_q` against `SetStartFromQ` (c and z UNCLIPPED, q_c the clipped residual)
     and the round trip `evaluate(init_from_q(q)).q == q` to the flow's inverse floor; and
     the swarm's native `c` (`native_c`, the solver's `_draw_native`) against the program's
     own native start (`SetNativeStart`) on every learned program;
  4. `to_drake_x` / `from_drake_x`, including through `benchmark.verify`;
  5. `project` returns the exact clip distance, and `regions=True` clips the c and z boxes;
  6. a timing table (printed only): evaluate with and without the collision row, N in
     {64, 256, 1024}, float32 and float64, with the flow / FK / collision split;
  7. THE ANALYTIC ARM (2026-10-12) on the two robots with a closed form -- Panda pose and
     grasp at 4 and 8 branches, iiwa pose and grasp (8) -- the same program-as-oracle claims:
     every binding (the generic rows, the pose-target / mug linear rows, the
     `ReachabilityConstraint` rows the map's aux output feeds) against `EvalBinding`, the
     Jacobians against the program's AutoDiffXd chain, `init_from_q` against
     `SetStartFromQ`, the swarm's native draw against `SetNativeStart`'s distribution, and the
     explicit formulation detection (an analytic program is never replayed as joint space;
     a learned-only kernel is refused on it).

The flow's runaway population (CLAUDE.md, the gain ceiling) amplifies last-ulp differences
in the rpy -> quaternion conversion into 1e-9..1e-7 in q, so the tolerance assertions skip
particles with |q|_inf >= 100 (the sibling `tests/test_batched_flow.py` documents this) and
the figure over ALL particles is recorded; nothing may be NaN unless Drake's is.

Which derivative path each program takes is asserted too: the Panda, the iiwa and the screw
arm (`screw7`'s ScrewJoint replayed by the plant walker) have closed-form row Jacobians
(`has_analytic_row_jacobians`) from `FrameChain`; the soft PCS arm has them too since
2026-10-12, taken w.r.t. its configuration by forward mode through its exact map
(`_cfg_jacobians`; pinned against autograd in `tests/test_svgd_soft_fastpath.py`); and the
GVS arm's `TorchConfigToPlantQ` refuses by name.

No pytest config in this repo, so these are plain `test_*` functions with a `__main__`
driver. Needs the four `n6` charts under `models/`, so run it as a script, alone, under the
memory scope: `.venv/bin/python tests/test_batched_program.py`.
Tiers (tests/_tiers.py): the default `fast` runs in ~50 s on one CPU core; no `slow` group.
"""

import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import _tiers                                                             # noqa: E402
_tiers.jax_compilation_cache()                 # the GVS arm's model is XLA programs

from pydrake.autodiffutils import InitializeAutoDiff                       # noqa: E402
from pydrake.all import AutoDiffXd                                          # noqa: E402
from pydrake.solvers import BoundingBoxConstraint                           # noqa: E402

from src import benchmark                                                  # noqa: E402
from src.svgd.collision_backend import drake_safe_rows                    # noqa: E402
from src.flow_loading import LoadFlowSolver                                 # noqa: E402
from src.generic_program import ProgramOptions                              # noqa: E402
from src.iiwa_program import (Iiwa14IKProgram, Iiwa14IKProgramAnalytic,     # noqa: E402
                              Iiwa14IKProgramNumerical, IiwaMugProgram,
                              IiwaMugProgramAnalytic, IiwaMugProgramNumerical)
from src.panda_program import (PandaIKProgram, PandaIKProgramAnalytic,      # noqa: E402
                               PandaIKProgramNumerical, PandaMugProgram,
                               PandaMugProgramAnalytic, PandaMugProgramNumerical)
from src.screw_arm_program import (ScrewArmIKProgram, ScrewArmIKProgramNumerical,  # noqa: E402
                                   ScrewArmMugProgram, ScrewArmMugProgramNumerical)
from src.soft_arm_program import (SoftArmIKProgram, SoftArmIKProgramNumerical,  # noqa: E402
                                  SoftArmMugProgram, SoftArmMugProgramNumerical)
from src.svgd.batched_program import (EXTRA_ROW_KEYS, GENERIC_BINDING,     # noqa: E402
                                      REGULARIZER_COSTS, BatchedProgram, RowScaling,
                                      formulation_of)
from src.target_screening import SceneFile                                  # noqa: E402
from src.utils import BuildEnv, GenerateDiagramWithMug, HiddenPrints, RepoDir  # noqa: E402

CHECKPOINTS = {
    "panda": "models/panda/panda__n6__step620000.pkl",
    "iiwa": "models/iiwa14/iiwa14__n6__step620000.pkl",
    "screw": "models/screw7_p050/screw7_p050__n6__step620000.pkl",
    "soft": "models/soft12/soft12__n6__step620000.pkl",
}
## The names `LoadFlowSolver` and `SceneFile` know each robot by.
ROBOT_NAMES = {"panda": "panda", "iiwa": "iiwa14", "screw": "screw7_p050", "soft": "soft12"}
SCENE_NAMES = {"panda": "panda", "iiwa": "iiwa", "screw": "screw7_p050", "soft": "soft12"}
LEARNED = {
    ("panda", "pose"): PandaIKProgram, ("panda", "mug"): PandaMugProgram,
    ("iiwa", "pose"): Iiwa14IKProgram, ("iiwa", "mug"): IiwaMugProgram,
    ("screw", "pose"): ScrewArmIKProgram, ("screw", "mug"): ScrewArmMugProgram,
    ("soft", "pose"): SoftArmIKProgram, ("soft", "mug"): SoftArmMugProgram,
}
NUMERICAL = {
    ("panda", "pose"): PandaIKProgramNumerical, ("panda", "mug"): PandaMugProgramNumerical,
    ("iiwa", "pose"): Iiwa14IKProgramNumerical, ("iiwa", "mug"): IiwaMugProgramNumerical,
    ("screw", "pose"): ScrewArmIKProgramNumerical, ("screw", "mug"): ScrewArmMugProgramNumerical,
    ("soft", "pose"): SoftArmIKProgramNumerical, ("soft", "mug"): SoftArmMugProgramNumerical,
}
ROBOTS = ("panda", "iiwa", "screw", "soft")
KEYS = [(r, t, a) for r in ROBOTS for t in ("pose", "mug") for a in ("learned", "numerical")]
MUG_SEEDS = {"panda": 101, "iiwa": 202, "screw": 303, "soft": 404}
POSE_SEEDS = {"panda": 11, "iiwa": 22, "screw": 33, "soft": 44}
## Which derivative path each robot's batched program takes (closed-form row Jacobians, or
## autograd through the kinematics), asserted so a regression is caught by name.
ANALYTIC = {"panda": True, "iiwa": True, "screw": True, "soft": True}
CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"

_SOLVERS, _SCENES, _PROGRAMS, _BATCHED = {}, {}, {}, {}


## ------------------------------------------------------------------------------------ ##
##                                 program construction                                  ##
## ------------------------------------------------------------------------------------ ##

def _solver(robot):
    if robot not in _SOLVERS:
        with HiddenPrints():
            _SOLVERS[robot] = LoadFlowSolver(ROBOT_NAMES[robot],
                                             os.path.join(RepoDir(), CHECKPOINTS[robot]))
    return _SOLVERS[robot]


def _options(robot, task, arm):
    """The benchmark's shape of options: learned 1e-4 centering, joint space 1.0; the
    `latent` config's trust region; the approved correction penalty. The iiwa programs
    additionally exercise the latent regularizer and, on the pose task, the `rpy_boxed`
    form, so every cost and bound kind the replay knows is covered by some program."""
    opts = ProgramOptions(visualize=False, joint_centering_cost=1e-4 if arm == "learned" else 1.0,
                          latent_trust_region=4.0, correction_cost_weight=10.0, mug_height=0.04,
                          ik_constraint_tol=(1e-4, 0.01))
    if robot == "iiwa":
        opts = replace(opts, latent_cost_weight=0.1)
        if task == "pose":
            opts = replace(opts, orientation_error_form="rpy_boxed")
    return opts


def _scene(robot, task):
    """`(diagram, target)` shared by both arms: a pose target (7-vector) at the scene frame
    of a random configuration, or a `Mug` welded at the grasp frame of a collision-free
    one, exactly as the benchmark places them."""
    key = (robot, task)
    if key in _SCENES:
        return _SCENES[key]
    yaml = SceneFile(SCENE_NAMES[robot], task, "hardened")
    with HiddenPrints():
        diagram = BuildEnv(meshcat=None, directives_file=yaml)
        helper = NUMERICAL[key](diagram, options=_options(robot, task, "numerical"),
                                model=_solver(robot))
        if task == "pose":
            rng = np.random.default_rng(POSE_SEEDS[robot])
            q = rng.uniform(*helper.ConfigLimits())
            translation, wxyz = helper.fk(helper.ConfigToPlantQ(q))
            _SCENES[key] = (diagram, np.concatenate([translation, wxyz]))
        else:
            helper.create_prog()
            rng = np.random.default_rng(MUG_SEEDS[robot])
            ## Uniform in the plant's own box where it is finite (the rigid arms: the draw the
            ## Panda / iiwa fixtures have always used); in the CONFIGURATION box, mapped to the
            ## plant, where it is not (the soft PCS arm's floating bodies are +-inf).
            lower, upper = helper.plant.GetPositionLowerLimits(), helper.plant.GetPositionUpperLimits()
            finite = np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))
            while True:
                q = (rng.uniform(lower, upper) if finite
                     else helper.ConfigToPlantQ(rng.uniform(*helper.ConfigLimits())))
                if np.ravel(helper.collision_free_constraint_eval.Eval(q))[0] < 1.0:
                    break
            diagram_mug, mug = GenerateDiagramWithMug(q, helper, yaml, None)
            _SCENES[key] = (diagram_mug, mug)
    return _SCENES[key]


def program(robot, task, arm):
    key = (robot, task, arm)
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    diagram, target = _scene(robot, task)
    cls = (LEARNED if arm == "learned" else NUMERICAL)[(robot, task)]
    with HiddenPrints():
        p = cls(diagram, options=_options(robot, task, arm), model=_solver(robot))
        if task == "pose":
            p.create_prog(target)
        else:
            p.create_prog(target_mug=target)
    _PROGRAMS[key] = p
    return p


def batched(robot, task, arm, device=DEVICE, dtype=torch.float64):
    """The program's batched replay (its collision row runs in process, on the program's own
    constraint). One is cached at a time: every use in these tests is sequential."""
    key = (robot, task, arm, str(device), dtype)
    if key not in _BATCHED:
        close_all()
        _BATCHED[key] = BatchedProgram.from_program(program(robot, task, arm), dtype=dtype,
                                                    device=device)
    return _BATCHED[key]


def close_all():
    """Close every cached BatchedProgram and forget it (a later `batched` rebuilds)."""
    for bp in _BATCHED.values():
        bp.close()
    _BATCHED.clear()


def lumped_batch(bp, rng, B):
    """Random decision vectors: learned `c = native_c +- U(0.3)`, `z ~ N(0, I)`,
    `q_c ~ U(+-0.1)`; joint space `q ~ U(limits)`."""
    p = bp.program
    if bp.is_learned:
        c = bp.native_c().cpu().numpy()[None, :] + rng.uniform(-0.3, 0.3, size=(B, 6))
        z = rng.standard_normal((B, bp.width))
        qc = rng.uniform(-0.1, 0.1, size=(B, bp.ndof))
        return np.concatenate([c, z, qc], axis=1)
    lower, upper = p.ConfigLimits()
    return rng.uniform(np.asarray(lower)[:bp.ndof], np.asarray(upper)[:bp.ndof], size=(B, bp.ndof))


def drake_q(p, x):
    return np.asarray([float(v) for v in p.VarsToQ(np.asarray(x, dtype=float))])


def bindings_by_description(p):
    out = {}
    for b in p.prog.GetAllConstraints():
        out.setdefault(b.evaluator().get_description(), []).append(b)
    return out


def collision_free_q(p, rng, n):
    lower, upper = p.ConfigLimits()
    out = []
    while len(out) < n:
        q = rng.uniform(np.asarray(lower)[:p.num_arm_dof], np.asarray(upper)[:p.num_arm_dof])
        if np.ravel(p.collision_free_constraint_eval.Eval(p.ConfigToPlantQ(q)))[0] < 1.0:
            out.append(q)
    return np.stack(out)


## ------------------------------------------------------------------------------------ ##
##                                       the tests                                       ##
## ------------------------------------------------------------------------------------ ##

def _check_rows(bp, X_np, label):
    """Parity of one BatchedProgram against its program on a batch; returns a dict of the
    measured figures."""
    p = bp.program
    prog = p.prog
    B = X_np.shape[0]
    X = torch.tensor(X_np, dtype=bp.dtype, device=bp.device)
    scale = p.options.collision_row_scale
    nrows = bp.n_rows
    coll = [i for i, blk in enumerate(bp._blocks) if blk.kind == "collision"]
    assert len(coll) == 1
    coll_row = bp._blocks[coll[0]].start
    noncoll = [r for r in range(nrows) if r != coll_row]

    ref_rows = np.stack([np.asarray(prog.EvalBinding(p.all_constraints, bp.to_drake_x(X_np[i])),
                                    dtype=float).reshape(-1) for i in range(B)])
    assert ref_rows.shape == (B, nrows), (ref_rows.shape, nrows)
    q_ref = np.stack([drake_q(p, X_np[i]) for i in range(B)])
    ordinary = np.abs(q_ref).max(axis=1) < 100.0

    ev = bp.evaluate(X)
    rows = ev.drake_rows.detach().cpu().numpy()
    evs1 = [bp.evaluate(X[i:i + 1]) for i in range(B)]
    rows1 = np.concatenate([e.drake_rows.detach().cpu().numpy() for e in evs1])
    q_plant1 = np.concatenate([e.q_plant.detach().cpu().numpy() for e in evs1])
    assert rows.shape == ref_rows.shape
    assert not np.isnan(ref_rows).any()
    ## The FCL guard (collision_backend.drake_safe_rows; TODO remove with it): a runaway plant
    ## vector never reaches Drake, so its collision row is NaN by contract; nothing else is.
    q_plant = ev.q_plant.detach().cpu().numpy()
    guarded = ~drake_safe_rows(q_plant)
    guarded1 = ~drake_safe_rows(q_plant1)
    expect_nan = np.zeros_like(rows, dtype=bool)
    expect_nan[:, coll_row] = guarded
    assert np.array_equal(np.isnan(rows), expect_nan), label
    expect_nan[:, coll_row] = guarded1
    assert np.array_equal(np.isnan(rows1), expect_nan), label

    d1 = np.abs(rows1 - ref_rows)[:, noncoll]
    dB = np.abs(rows - ref_rows)[:, noncoll]
    fig = dict(n_ordinary=int(ordinary.sum()), B=B,
               noncoll_B1=float(d1[ordinary].max()), noncoll_BN=float(dB[ordinary].max()),
               noncoll_B1_all=float(d1.max()), noncoll_BN_all=float(dB.max()),
               max_q_inf=float(np.abs(q_ref).max()))
    assert fig["noncoll_B1"] <= 1e-10, (label, fig)
    assert fig["noncoll_BN"] <= 1e-8, (label, fig)

    ## The collision row: the same Drake functional at the SAME plant vector is bitwise.
    ## On the joint-space arm that vector is Drake's own, so the row equals the binding's
    ## bitwise; on the learned arm q differs from Drake's by the rpy conversion's last
    ## ulp, so bitwise is asserted against the binding evaluated at the batched q_plant
    ## and the difference against the Drake row is recorded.
    ## (B = 1 and B = 32 are NOT compared with each other on the learned arm: the network's
    ## batched matmuls differ at the reduction-order level, so their q differ by ~1e-16 and
    ## the collision value with them -- each batch is checked against Drake at ITS q.)
    for Qp, got, gd in ((q_plant, rows[:, coll_row], guarded),
                        (q_plant1, rows1[:, coll_row], guarded1)):
        same_functional = np.array([scale * np.ravel(p.collision_free_constraint_eval.Eval(q))[0]
                                    if not g else np.nan for q, g in zip(Qp, gd)])
        assert np.array_equal(got, same_functional, equal_nan=True), label
    ## Joint space on a plant vector that IS the (padded) configuration: Drake's own
    ## vector, so the row is the binding's bitwise. On the soft PCS arm the plant vector is
    ## the torch map's, which differs from `ConfigToPlantQ`'s numpy by roundoff, exactly
    ## as the learned arm's q does: bitwise at the batched vector (above), recorded vs Drake.
    exact_plant = not bp.is_learned and bp.plant_q_is_padded_cfg
    if exact_plant:
        assert np.array_equal(rows1[:, coll_row], rows[:, coll_row], equal_nan=True), label
    both = ~guarded & ~guarded1
    fig["n_fcl_guarded"] = int((guarded | guarded1).sum())
    fig["collision_B1_vs_BN"] = float(np.abs(rows1[both, coll_row] - rows[both, coll_row]).max()) \
        if both.any() else 0.0
    assert torch.allclose(ev.collision_y * scale, ev.drake_rows[:, coll_row], rtol=0, atol=1e-15,
                          equal_nan=True)
    fig["collision_vs_drake_row"] = float(np.abs(rows[~guarded, coll_row]
                                                 - ref_rows[~guarded, coll_row]).max()) \
        if (~guarded).any() else 0.0
    if exact_plant:
        assert np.array_equal(rows[~guarded, coll_row], ref_rows[~guarded, coll_row]), label
    elif not bp.is_learned:
        assert fig["collision_vs_drake_row"] <= 1e-10, (label, fig["collision_vs_drake_row"])

    ## Extra bindings, each against its own EvalBinding.
    by_desc = bindings_by_description(p)
    extra_err = 0.0
    for key_desc, key in (("ZBoundingBoxConstraint", "z_box"), ("CBoxConstraint", "c_box"),
                          ("LatentTrustRegion", "trust")):
        if key_desc in by_desc:
            assert key in ev.extra_rows, (label, key)
            (binding,) = by_desc[key_desc]
            ref = np.stack([np.asarray(prog.EvalBinding(binding, bp.to_drake_x(X_np[i])),
                                       dtype=float).reshape(-1) for i in range(B)])
            got = ev.extra_rows[key].detach().cpu().numpy()
            assert got.shape == ref.shape, (label, key, got.shape, ref.shape)
            extra_err = max(extra_err, float(np.abs(got - ref).max()))
        else:
            assert key not in ev.extra_rows, (label, key)
    fig["extra_rows"] = extra_err
    assert extra_err <= 1e-12, (label, extra_err)

    ## Costs.
    assert REGULARIZER_COSTS == benchmark._REGULARIZER_COSTS
    F_ref = np.zeros(B)
    Frep_ref = np.zeros(B)
    for i in range(B):
        x_full = bp.to_drake_x(X_np[i])
        for binding in prog.GetAllCosts():
            v = float(np.asarray(prog.EvalBinding(binding, x_full)).sum())
            F_ref[i] += v
            if binding.evaluator().get_description() not in REGULARIZER_COSTS:
                Frep_ref[i] += v
    F = ev.F.detach().cpu().numpy()
    Frep = ev.F_reported.detach().cpu().numpy()
    relF = np.abs(F - F_ref) / np.maximum(1.0, np.abs(F_ref))
    relR = np.abs(Frep - Frep_ref) / np.maximum(1.0, np.abs(Frep_ref))
    fig["F_rel"] = float(relF[ordinary].max())
    fig["F_reported_rel"] = float(relR[ordinary].max())
    assert fig["F_rel"] <= 1e-10 and fig["F_reported_rel"] <= 1e-10, (label, fig)
    if bp.is_learned:
        assert (Frep_ref <= F_ref + 1e-12).all() and (F_ref - Frep_ref).max() > 0, (
            "the learned arm's regularizers must contribute to F and not to F_reported")
    else:
        assert np.allclose(F_ref, Frep_ref), "joint space carries no regularizer"

    ## h / g recomputed from the rows and the bounds (RowScaling is the default here).
    def value_of(spec):
        if spec.drake_binding == GENERIC_BINDING:
            return rows[:, spec.drake_row]
        key = {"ZBoundingBoxConstraint": "z_box", "CBoxConstraint": "c_box",
               "LatentTrustRegion": "trust"}[spec.drake_binding]
        return ev.extra_rows[key].detach().cpu().numpy()[:, spec.drake_row]
    h = ev.h.detach().cpu().numpy()
    g = ev.g.detach().cpu().numpy()
    assert h.shape == (B, len(bp.h_spec)) and g.shape == (B, len(bp.g_spec))
    for j, spec in enumerate(bp.h_spec):
        assert spec.kind == "eq" and spec.lb == spec.ub
        assert np.allclose(h[:, j], value_of(spec) - spec.lb, rtol=0, atol=1e-13, equal_nan=True), (label, spec)
    for j, spec in enumerate(bp.g_spec):
        v = value_of(spec)
        expect = spec.lb - v if spec.kind == "lo" else v - spec.ub
        assert spec.kind in ("lo", "hi")
        assert np.isfinite(spec.lb if spec.kind == "lo" else spec.ub)
        assert np.allclose(g[:, j], expect, rtol=0, atol=1e-13, equal_nan=True), (label, spec)
    los = [s.kind for s in bp.g_spec]
    assert los == sorted(los, key=lambda k: 0 if k == "lo" else 1), "all lo rows precede hi rows"
    ## The inventory, by binding.
    counts = {}
    for s in bp.h_spec + bp.g_spec:
        counts[(s.drake_binding, s.kind)] = counts.get((s.drake_binding, s.kind), 0) + 1
    fig["inventory"] = counts
    nd = bp.ndof
    if bp.is_mug:
        assert counts[(GENERIC_BINDING, "eq")] == 2                      # mug x, y
        assert counts[(GENERIC_BINDING, "lo")] == 1 + nd                 # mug z + joint limits
        assert counts[(GENERIC_BINDING, "hi")] == 1 + 1 + nd             # mug z + collision + jl
    elif p.options.orientation_error_form == "rpy":
        assert counts[(GENERIC_BINDING, "eq")] == 6
        assert counts[(GENERIC_BINDING, "lo")] == nd
        assert counts[(GENERIC_BINDING, "hi")] == 1 + nd
    else:
        assert counts[(GENERIC_BINDING, "eq")] == 3
        assert counts[(GENERIC_BINDING, "lo")] == 3 + nd
        assert counts[(GENERIC_BINDING, "hi")] == 3 + 1 + nd
    if bp.is_learned:
        w = bp.width
        assert counts[("ZBoundingBoxConstraint", "lo")] == w and counts[("ZBoundingBoxConstraint", "hi")] == w
        assert counts[("CBoxConstraint", "lo")] == 6 and counts[("CBoxConstraint", "hi")] == 6
        assert counts[("LatentTrustRegion", "hi")] == 1 and ("LatentTrustRegion", "lo") not in counts
    else:
        assert all(k[0] == GENERIC_BINDING for k in counts)
    ## The diagnostic row groups (multiplier clips by group): every row labelled, the index
    ## lists agree with the labels, and h and g never share a group.
    h_lab, g_lab = [s.row_group for s in bp.h_spec], [s.row_group for s in bp.g_spec]
    assert [bp.row_groups[i] for i in bp.h_row_group] == h_lab
    assert [bp.row_groups[i] for i in bp.g_row_group] == g_lab
    assert not set(h_lab) & set(g_lab) and set(h_lab) | set(g_lab) == set(bp.row_groups)
    expect = {"joint_limit_lo", "joint_limit_hi", "collision"}
    if bp.is_mug:
        expect |= {"mug_xy", "mug_z_lo", "mug_z_hi"}
    elif p.options.orientation_error_form == "rpy":
        expect |= {"pose_pos", "pose_rpy"}
    else:
        expect |= {"pose_pos", "pose_rpy_lo", "pose_rpy_hi"}
    if bp.is_learned:
        expect |= {"z_box_lo", "z_box_hi", "c_box_lo", "c_box_hi", "trust"}
    assert set(bp.row_groups) == expect, (label, bp.row_groups)
    fig["row_groups"] = list(bp.row_groups)
    return fig


def test_row_parity_all_programs():
    rng = np.random.default_rng(0)
    print("  row parity (max |batched - Drake| over ordinary particles, |q|_inf < 100):")
    for robot, task, arm in KEYS:
        bp = batched(robot, task, arm)
        X_np = lumped_batch(bp, rng, 32)
        label = f"{robot}/{task}/{arm}"
        fig = _check_rows(bp, X_np, label)
        print(f"    {label:22s} cuda: non-collision rows B=1 {fig['noncoll_B1']:.2e}, B=32 "
              f"{fig['noncoll_BN']:.2e} ({fig['n_ordinary']}/32 ordinary; over all: "
              f"{fig['noncoll_B1_all']:.2e} / {fig['noncoll_BN_all']:.2e}, max |q|_inf "
              f"{fig['max_q_inf']:.3g}); collision bitwise at its q_plant (vs Drake row "
              f"{fig['collision_vs_drake_row']:.1e}); extra rows {fig['extra_rows']:.1e}; "
              f"F rel {fig['F_rel']:.1e}, F_reported rel {fig['F_reported_rel']:.1e}")
    ## One program on the CPU (the joint-space arm needs no network, so the shared network
    ## never has to move).
    bp_cpu = batched("panda", "pose", "numerical", device="cpu")
    fig = _check_rows(bp_cpu, lumped_batch(bp_cpu, rng, 32), "panda/pose/numerical cpu")
    print(f"    {'panda/pose/numerical':22s} cpu : non-collision rows B=1 {fig['noncoll_B1']:.2e}, "
          f"B=32 {fig['noncoll_BN']:.2e}; collision bitwise")
    ## A NaN particle never raises and comes back NaN; its neighbours are untouched.
    bp = batched("panda", "pose", "learned")
    X_np = lumped_batch(bp, rng, 3)
    X_nan = X_np.copy(); X_nan[1] = np.nan
    ev = bp.evaluate(torch.tensor(X_nan, dtype=torch.float64, device=bp.device))
    ev_ok = bp.evaluate(torch.tensor(X_np, dtype=torch.float64, device=bp.device))
    assert torch.isnan(ev.drake_rows[1]).all() and torch.isnan(ev.F[1]) and torch.isnan(ev.g[1]).all()
    assert torch.equal(ev.drake_rows[[0, 2]], ev_ok.drake_rows[[0, 2]])
    ## need_collision=False leaves the collision entries NaN and collision_y None.
    ev2 = bp.evaluate(torch.tensor(X_np, dtype=torch.float64, device=bp.device), need_collision=False)
    coll = next(b.start for b in bp._blocks if b.kind == "collision")
    assert ev2.collision_y is None and torch.isnan(ev2.drake_rows[:, coll]).all()
    keep = [r for r in range(bp.n_rows) if r != coll]
    assert torch.equal(ev2.drake_rows[:, keep], ev_ok.drake_rows[:, keep])
    ## RowScaling multiplies h / g only.
    bp_s = BatchedProgram.from_program(bp.program, dtype=torch.float64, device=bp.device,
                                       collision=bp.collision, row_scaling=RowScaling(position=10.0, collision=3.0))
    ev_s = bp_s.evaluate(torch.tensor(X_np, dtype=torch.float64, device=bp.device))
    assert torch.equal(ev_s.drake_rows, ev_ok.drake_rows)
    for j, spec in enumerate(bp_s.h_spec):
        f = 10.0 if spec.group == "position" else 1.0
        assert torch.allclose(ev_s.h[:, j], f * ev_ok.h[:, j], rtol=0, atol=1e-13)
    for j, spec in enumerate(bp_s.g_spec):
        f = 3.0 if spec.group == "collision" else 1.0
        assert torch.allclose(ev_s.g[:, j], f * ev_ok.g[:, j], rtol=0, atol=1e-13)
    print("PASS row parity on 16 programs (+ CPU), NaN propagation, need_collision=False, RowScaling")


def test_gradients_match_autodiff():
    rng = np.random.default_rng(1)
    print("  gradients (relative to max(1, |J_Drake|_max)):")
    for robot, task, arm in KEYS:
        bp = batched(robot, task, arm)
        p = bp.program
        coll_row = next(b.start for b in bp._blocks if b.kind == "collision")
        noncoll = [r for r in range(bp.n_rows) if r != coll_row]
        worst, worst_coll, worst_jq, n_used, n_jump = 0.0, 0.0, 0.0, 0, 0
        for x_np in lumped_batch(bp, rng, 16):
            if n_used >= 4 or np.abs(drake_q(p, x_np)).max() >= 100.0:
                continue
            n_used += 1
            x = torch.tensor(x_np, dtype=torch.float64, device=bp.device)
            J = torch.autograd.functional.jacobian(
                lambda v: bp.evaluate(v[None]).drake_rows[0], x).cpu().numpy()
            rows_ad = p.EvalAllConstraints(InitializeAutoDiff(x_np).reshape(-1))
            J_ref = np.stack([
                r.derivatives() if isinstance(r, AutoDiffXd) and r.derivatives().size == bp.nvars
                else np.zeros(bp.nvars) for r in rows_ad])
            assert J.shape == J_ref.shape == (bp.n_rows, bp.nvars)
            denom = max(1.0, np.abs(J_ref[noncoll]).max())
            worst = max(worst, float(np.abs(J[noncoll] - J_ref[noncoll]).max() / denom))
            dc = np.abs(J[coll_row] - J_ref[coll_row]).max() / max(1.0, np.abs(J_ref[coll_row]).max())
            if bp.is_learned and dc > 1e-8:
                ## Drake's collision gradient is itself discontinuous here: the batched q_plant
                ## and the program's differ by the rpy conversion's last ulp (~1e-15), and at a
                ## witness-feature tie Drake's own `d row / d q` jumps across that gap (measured
                ## on an iiwa grasp particle, 2026-10-11: 1.5e-7 on a 3e-3 gradient for a 1e-15
                ## shift). Then the claim is the one that holds at the SAME plant vector: the
                ## batched row is Drake's gradient at the batched q_plant pulled back through
                ## the batched d q_plant / d x -- and the jump is confirmed to be Drake's.
                qp_b = bp.evaluate(x[None], need_collision=False).q_plant[0].detach().cpu().numpy()
                qp_d = np.asarray(p.ConfigToPlantQ(drake_q(p, x_np)[:bp.ndof]), dtype=float)
                _, g_b = bp.collision.eval(qp_b[None])
                _, g_d = bp.collision.eval(qp_d[None])
                assert np.abs(g_b - g_d).max() > 1e-10 * max(1.0, np.abs(g_d).max()), (
                    robot, task, arm, dc, "the collision gradient differs without a Drake jump")
                Jp = torch.autograd.functional.jacobian(
                    lambda v: bp.evaluate(v[None], need_collision=False).q_plant[0], x).cpu().numpy()
                ref = g_b[0] @ Jp
                dc = np.abs(J[coll_row] - ref).max() / max(1.0, np.abs(ref).max())
                n_jump += 1
            worst_coll = max(worst_coll, float(dc))
            if not bp.is_learned and bp.plant_q_is_padded_cfg:
                ## Bitwise against the in-process row's stored gradient, which is Drake's own
                ## `ExtractGradient` scaled in numpy. The program's chain scales through
                ## pydrake's `float * AutoDiffXd` operator instead, and THAT product is one
                ## ulp off `scale * g` (measured 8.7e-19 on a 7.5e-3 entry), so against the
                ## AutoDiffXd chain the claim is 1e-15 relative, not bitwise.
                _, g_pool = bp.collision.eval(p.ConfigToPlantQ(x_np)[None])
                assert np.array_equal(J[coll_row], g_pool[0]), (robot, task, arm)
                assert dc <= 1e-15, (robot, task, arm, dc)
            elif not bp.is_learned:
                ## The plant vector is the robot's map of the configuration: the row's
                ## configuration gradient is the stored plant gradient through the map's
                ## Jacobian (the program's own forward-mode `config_jacobian`, permuted into
                ## the plant's slots), a different association of the same product.
                _, g_pool = bp.collision.eval(p.ConfigToPlantQ(x_np)[None])
                M, _ = p.config_jacobian(torch.tensor(x_np, dtype=torch.float64, device="cpu"))
                ref = g_pool[0] @ M.detach().cpu().numpy()[p._plant_slots]
                dm = np.abs(J[coll_row] - ref).max() / max(1.0, np.abs(ref).max())
                assert dm <= 1e-12, (robot, task, arm, dm)
            ## jacobian_q / vjp_q against autograd of evaluate().q (the same graph).
            Jq = bp.jacobian_q(x[None])[0]
            Jq_ref = torch.autograd.functional.jacobian(
                lambda v: bp.evaluate(v[None], need_collision=False).q[0], x)
            worst_jq = max(worst_jq, float((Jq - Jq_ref).abs().max()))
            R = torch.tensor(rng.standard_normal((1, bp.ndof)), dtype=torch.float64, device=bp.device)
            vjp = bp.vjp_q(x[None], R)
            ## One backward of `(q R).sum()` against `ndof` backwards then a matmul: two
            ## summation orders of one product, so the bound scales with |R| |J_q|. Measured
            ## 2026-10-27 over every particle here: <= 1.15e-14 of that scale on one CPU core,
            ## <= 1.1e-15 on the GPU (the old absolute 1e-12 missed by 1.4x on the CPU's iiwa grasp).
            scale = max(1.0, float((R[0].abs() @ Jq.abs()).max()))
            assert torch.allclose(vjp, (R[0] @ Jq)[None], rtol=0, atol=1e-13 * scale)
        assert n_used == 4, (robot, task, arm, n_used)
        assert bp.has_analytic_row_jacobians == ANALYTIC[robot], (robot, task, arm)
        tol = 1e-8 if bp.is_learned else 1e-12
        print(f"    {robot}/{task}/{arm:9s}: non-collision rows {worst:.2e}, collision row "
              f"{worst_coll:.2e}{' (bitwise vs the in-process row)' if not bp.is_learned and bp.plant_q_is_padded_cfg else ''}, "
              f"jacobian_q vs autograd {worst_jq:.1e}"
              f"{f'; {n_jump} particle(s) at a Drake gradient jump, checked at the batched q_plant' if n_jump else ''}")
        assert worst <= tol, (robot, task, arm, worst)
        assert worst_coll <= max(tol, 1e-15), (robot, task, arm, worst_coll)
        assert worst_jq <= 1e-12
    print("PASS gradients match the AutoDiffXd chain; collision gradient bitwise on joint space")


def test_init_from_q_matches_SetStartFromQ():
    rng = np.random.default_rng(2)
    for robot, task in LEARNED:
        bp = batched(robot, task, "learned")
        p = bp.program
        Q = collision_free_q(p, rng, 16)
        X_batched = bp.init_from_q(torch.tensor(Q, dtype=torch.float64, device=bp.device))
        refs, singles = [], []
        for q in Q:
            p.SetStartFromQ(q)
            refs.append(np.asarray(p.prog.GetInitialGuess(p.lumped_vars), dtype=float))
            singles.append(bp.init_from_q(torch.tensor(q[None], dtype=torch.float64,
                                                       device=bp.device))[0].cpu().numpy())
        refs, singles = np.stack(refs), np.stack(singles)
        got = X_batched.cpu().numpy()
        w = bp.width
        dc = np.abs(got[:, :6] - refs[:, :6]).max()
        dz = np.abs(got[:, 6:6 + w] - refs[:, 6:6 + w]).max()
        dqc = np.abs(got[:, 6 + w:] - refs[:, 6 + w:]).max()
        d_single = np.abs(singles - got).max()
        zn = np.linalg.norm(refs[:, 6:6 + w], axis=1)
        q_back = bp.evaluate(X_batched).q.detach().cpu().numpy()
        rt = np.abs(q_back - Q).max()
        print(f"    {robot}/{task}: |dc| {dc:.1e}, |dz| {dz:.1e}, |dq_c| {dqc:.1e}, "
              f"batched vs single {d_single:.1e}; |q(start) - q_init| {rt:.1e}; |z| range "
              f"{zn.min():.2f}..{zn.max():.2f} (components past +-5 on "
              f"{int((np.abs(refs[:, 6:6 + w]) > 5).any(axis=1).sum())}/16 starts, unclipped)")
        assert dc <= 1e-9 and dz <= 1e-9 and dqc <= 1e-9, (robot, task, dc, dz, dqc)
        assert d_single <= 1e-8
        assert rt <= 1e-6, (robot, task, rt)
    ## Joint space: q itself, unprojected; `project` reproduces the program's clip distance.
    bp = batched("panda", "pose", "numerical")
    q = np.array([[0.0, 0.0, 0.0, -1.0, 0.0, 1.5, 0.0]])
    X = bp.init_from_q(torch.tensor(q, dtype=torch.float64, device=bp.device))
    assert np.array_equal(X.cpu().numpy(), q)
    far = q + 20.0
    _, dist = bp.project(torch.tensor(far, dtype=torch.float64, device=bp.device))
    ref = bp.program.SetStartFromQ(far[0])
    assert abs(float(dist[0]) - ref) <= 1e-12, (float(dist[0]), ref)
    print("PASS init_from_q matches SetStartFromQ (c, z unclipped; q_c clipped residual)")


def test_native_c_matches_the_programs_native_start():
    """`--start native`: every benchmark script builds a FRESH program per cell
    (`create_prog`) and calls `program.SetNativeStart(q_init, rng)`, which redraws the latent
    and zeroes the correction and leaves `c` where `create_prog` put it -- on the grasp task
    the program's `GraspCStart()`, one code path on every robot since the 2026-10-09 settings
    unification. The swarm's native draw (`svgd_paired_init = native`, and every resample
    under either protocol) must start from the SAME `c`: `native_c()` and the `c` block of
    the solver's own `_draw_native` (a float64 swarm), to 1e-12, on every learned program of
    every robot -- read AFTER `SetStartFromQ` has moved the program's guess elsewhere (the
    paired protocol's state when a resample fires), since the rule recomputes it from the
    program's data. Until 2026-10-11 the iiwa grasp arm was replayed at the legacy
    `[mug centre, 0, 0, 0]` instead."""
    from src.svgd.solver import SvgdSolver
    rng = np.random.default_rng(8)
    for (robot, task), cls in LEARNED.items():
        diagram, target = _scene(robot, task)
        with HiddenPrints():
            p = cls(diagram, options=replace(_options(robot, task, "learned"), svgd_dtype="float64"),
                    model=_solver(robot))
            if task == "pose":
                p.create_prog(target)
            else:
                p.create_prog(target_mug=target)
        q = collision_free_q(p, rng, 1)[0]
        p.SetNativeStart(q, np.random.default_rng(0))
        c_prog = np.asarray(p.prog.GetInitialGuess(p.c), dtype=float)
        if task == "mug":
            assert np.array_equal(c_prog, np.asarray(p.GraspCStart(), dtype=float)), (robot, task)
        p.SetStartFromQ(q)                          # the guess's c moves off its native value
        moved = float(np.abs(np.asarray(p.prog.GetInitialGuess(p.c)) - c_prog).max())
        solver = SvgdSolver(p)
        solver._build()
        c_bp = solver._tg.bp.native_c().cpu().numpy()
        X, _ = solver._draw_native(4, solver._generator(0))
        c_draw = X[:, :6].detach().cpu().numpy()
        d_bp = float(np.abs(c_bp - c_prog).max())
        d_draw = float(np.abs(c_draw - c_prog[None]).max())
        print(f"    {robot}/{task}: |native_c - SetNativeStart's c| {d_bp:.1e}, solver native "
              f"draw's c block {d_draw:.1e} (the paired guess had moved c by {moved:.2f})")
        assert d_bp <= 1e-12 and d_draw <= 1e-12, (robot, task, d_bp, d_draw)
        del solver
    print("PASS the swarm's native c is the program's native start c on every learned program")


def test_to_drake_x_round_trips():
    rng = np.random.default_rng(3)
    for robot, task, arm in KEYS:
        bp = batched(robot, task, arm)
        p = bp.program
        x = lumped_batch(bp, rng, 1)[0]
        x_full = bp.to_drake_x(x)
        assert x_full.shape == (p.prog.num_vars(),)
        assert np.array_equal(bp.from_drake_x(x_full), x)
        mine = np.asarray(p.prog.EvalBinding(p.all_constraints, x_full), dtype=float).reshape(-1)
        theirs = np.asarray(p.EvalAllConstraints(x), dtype=float).reshape(-1)
        assert np.array_equal(mine, theirs)
        ## Through the harness's own scatter.
        verdict = benchmark.verify(p, None, lambda program, q: (True, {}), 1e-4, x_lumped=x)
        ev = bp.evaluate(torch.tensor(x[None], dtype=torch.float64, device=bp.device))
        q_mine = ev.q_plant[0].detach().cpu().numpy()
        err = np.abs(np.asarray(verdict.detail["q"]) - q_mine).max()
        if np.abs(q_mine).max() < 100.0:
            assert err <= 1e-10, (robot, task, arm, err)
        assert GENERIC_BINDING in verdict.detail["violations_all"]
    print("PASS to_drake_x / from_drake_x round-trip, including through benchmark.verify")


def test_project():
    rng = np.random.default_rng(4)
    for robot, task, arm in (("panda", "mug", "learned"), ("iiwa", "pose", "learned"),
                             ("iiwa", "mug", "numerical"), ("screw", "mug", "learned"),
                             ("screw", "pose", "numerical"), ("soft", "pose", "learned"),
                             ("soft", "mug", "numerical")):
        bp = batched(robot, task, arm)
        lo, hi = (t.cpu().numpy() for t in bp.bounds)
        rlo, rhi = (t.cpu().numpy() for t in bp.regions)
        if bp.is_learned:
            w = bp.width
            assert np.all(np.isinf(lo[:6 + w])) and np.all(np.isinf(hi[:6 + w]))
            assert np.allclose(lo[6 + w:], -bp.correction_bound) and np.allclose(hi[6 + w:], bp.correction_bound)
            assert np.allclose(rlo[6:6 + w], -5.0) and np.allclose(rhi[6:6 + w], 5.0)
            assert np.allclose(rlo[:6], bp.program.c_box[0]) and np.allclose(rhi[:6], bp.program.c_box[1])
            assert np.all(np.isinf(rlo[6 + w:])) and np.all(np.isinf(rhi[6 + w:]))
        else:
            lower, upper = bp.program.ConfigLimits()
            assert np.allclose(lo, lower[:bp.ndof]) and np.allclose(hi, upper[:bp.ndof])
            assert np.all(np.isinf(rlo)) and np.all(np.isinf(rhi))
        X_np = lumped_batch(bp, rng, 8)
        inside = np.clip(X_np, np.where(np.isfinite(lo), lo, -1e9), np.where(np.isfinite(hi), hi, 1e9))
        X = torch.tensor(inside, dtype=torch.float64, device=bp.device)
        Xp, d = bp.project(X)
        assert torch.equal(Xp, X) and torch.equal(d, torch.zeros_like(d))
        out = inside.copy()
        out[:, -1] = hi[-1] + 0.7            # beyond the last variable's bound
        out[:, 0] = X_np[:, 0] + 100.0       # c (learned) or q_0 (joint space)
        Xo = torch.tensor(out, dtype=torch.float64, device=bp.device)
        Xp, d = bp.project(Xo)
        expect_p = np.clip(out, lo, hi)
        assert np.array_equal(Xp.cpu().numpy(), expect_p)
        assert np.allclose(d.cpu().numpy(), np.linalg.norm(expect_p - out, axis=1), rtol=0, atol=1e-12)
        if bp.is_learned:
            assert np.allclose(d.cpu().numpy(), 0.7), "c is not a variable bound; only q_c clips"
            Xr, dr = bp.project(Xo, regions=True)
            expect_r = np.clip(out, np.maximum(lo, rlo), np.minimum(hi, rhi))
            assert np.array_equal(Xr.cpu().numpy(), expect_r)
            assert np.allclose(dr.cpu().numpy(), np.linalg.norm(expect_r - out, axis=1))
            assert (dr > d).all(), "regions=True must report the c clip too"
    print("PASS project: zero inside, exact distance outside, regions=True clips c and z")


def test_robot_hooks():
    """The hooks a robot whose configuration is not the plant's q plugs in behind. A
    program whose `ConfigToPlantQ` the default pad does not reproduce is refused BY NAME;
    hooks that are passed are used (here: the default pad written differently and the
    default provider, so the result must be bitwise the default's)."""
    bp = batched("panda", "pose", "numerical")
    p = bp.program
    saved = p.ConfigToPlantQ
    p.ConfigToPlantQ = lambda cfg: saved(cfg) + 1.0     # not the pad any more
    try:
        BatchedProgram.from_program(p, dtype=torch.float64, device=bp.device, collision=bp.collision)
    except NotImplementedError as e:
        assert type(p).__name__ in str(e) and "config_to_plant_q" in str(e)
    else:
        raise AssertionError("a robot the default map does not serve must be refused")
    finally:
        p.ConfigToPlantQ = saved

    def my_map(cfg):
        extra = p.num_pos - p.num_arm_dof
        return torch.cat([cfg, torch.full((cfg.shape[0], extra), 0.04, dtype=cfg.dtype,
                                          device=cfg.device)], dim=1) if extra else cfg
    hooked = BatchedProgram.from_program(p, dtype=torch.float64, device=bp.device, collision=bp.collision,
                                         body_pose_provider=bp.fk, config_to_plant_q=my_map)
    X = torch.tensor(lumped_batch(bp, np.random.default_rng(6), 8), dtype=torch.float64,
                     device=bp.device)
    a, b = bp.evaluate(X), hooked.evaluate(X)
    assert torch.equal(a.drake_rows, b.drake_rows) and torch.equal(a.F, b.F)

    ## The soft PCS arm supplies its map through `TorchConfigToPlantQ`; a map that disagrees
    ## with `ConfigToPlantQ` is refused at construction, naming the hook.
    sbp = batched("soft", "pose", "numerical")
    sp = sbp.program
    ## Not the padded configuration, so its closed-form row Jacobians are the configuration-
    ## space ones (forward mode through the map), not FrameChain's plant-space closed form.
    assert not sbp.plant_q_is_padded_cfg and sbp._cfg_jacobians and sbp.has_analytic_row_jacobians
    assert not sbp._frame_chain.has_jacobians
    ## A float32 swarm (the fielded dtype) builds: the map is checked at float64 and used
    ## at float32, and its rows agree with the float64 replay to float32's precision.
    sbp32 = BatchedProgram.from_program(sp, dtype=torch.float32, device=DEVICE, collision=sbp.collision)
    Xs = lumped_batch(sbp, np.random.default_rng(7), 8)
    r64 = sbp.evaluate(torch.tensor(Xs, dtype=torch.float64, device=DEVICE)).drake_rows
    r32 = sbp32.evaluate(torch.tensor(Xs, dtype=torch.float32, device=DEVICE)).drake_rows
    d32 = float((r32.double() - r64).abs().max())
    assert d32 <= 1e-4, d32
    saved_hook = sp.TorchConfigToPlantQ

    def off_by_a_nanometre(dtype, device):
        exact = saved_hook(dtype=dtype, device=device)
        return lambda cfg: exact(cfg) + 1e-9
    sp.TorchConfigToPlantQ = off_by_a_nanometre
    try:
        BatchedProgram.from_program(sp, dtype=torch.float64, device=DEVICE, collision=sbp.collision)
    except RuntimeError as e:
        assert "TorchConfigToPlantQ" in str(e) and type(sp).__name__ in str(e), str(e)
    else:
        raise AssertionError("a robot map that disagrees with ConfigToPlantQ must be refused")
    finally:
        del sp.TorchConfigToPlantQ
    ## The GVS arm's forward map is a JAX root-find: no torch map, refused by name.
    from src.gvs_arm_program import GvsArmIKProgram
    try:
        GvsArmIKProgram.TorchConfigToPlantQ(None)
    except NotImplementedError as e:
        assert "JAX" in str(e)
    else:
        raise AssertionError("the GVS arm has no torch forward map")
    print("PASS robot hooks: default map checked against ConfigToPlantQ; passed hooks are used; "
          "the soft PCS map is checked and a wrong one refused; GVS refused")


def test_timing():
    """Printed only. Panda learned pose, CUDA, median of 10 after 3 warm-ups."""
    if not CUDA:
        print("  (no CUDA; timing skipped)")
        return
    rng = np.random.default_rng(5)
    p = program("panda", "pose", "learned")
    print(f"  evaluate timing, Panda learned pose, ms (median of 10; collision row in process, "
          f"{os.cpu_count()} CPUs): total [flow / fk / collision / rows+costs]")
    print(f"    {'N':>6} {'dtype':>8} {'with collision':>36} {'without':>30}")
    col = batched("panda", "pose", "learned").collision
    for dtype in (torch.float64, torch.float32):
        bp = BatchedProgram.from_program(p, dtype=dtype, device="cuda", collision=col, profile=True)
        for N in (64, 256, 1024):
            X = torch.tensor(lumped_batch(bp, rng, N), dtype=dtype, device="cuda")
            cells = []
            for need in (True, False):
                for _ in range(3):
                    bp.evaluate(X, need_collision=need)
                samples, splits = [], []
                for _ in range(10):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    ev = bp.evaluate(X, need_collision=need)
                    torch.cuda.synchronize()
                    samples.append(1e3 * (time.perf_counter() - t0))
                    splits.append([1e3 * ev.timing.get(k, 0.0) for k in ("flow", "fk", "collision", "rows_costs")])
                med = np.median(np.array(splits), axis=0)
                cells.append((float(np.median(samples)), med))
            (tw, sw), (to, so) = cells
            print(f"    {N:>6} {str(dtype).replace('torch.', ''):>8} "
                  f"{tw:8.2f} [{sw[0]:.2f} / {sw[1]:.2f} / {sw[2]:.2f} / {sw[3]:.2f}]"
                  f"   {to:8.2f} [{so[0]:.2f} / {so[1]:.2f} / - / {so[3]:.2f}]")


## ------------------------------------------------------------------------------------ ##
##                                    the analytic arm                                   ##
## ------------------------------------------------------------------------------------ ##

ANALYTIC_CLASSES = {
    ("panda", "pose"): PandaIKProgramAnalytic, ("panda", "mug"): PandaMugProgramAnalytic,
    ("iiwa", "pose"): Iiwa14IKProgramAnalytic, ("iiwa", "mug"): IiwaMugProgramAnalytic,
}
## (robot, task, branches): the Panda on both of its charts, the iiwa on its one (8).
ANALYTIC_KEYS = [("panda", "pose", 4), ("panda", "pose", 8), ("panda", "mug", 4),
                 ("panda", "mug", 8), ("iiwa", "pose", 8), ("iiwa", "mug", 8)]
_ANALYTIC = {}


def _analytic_options(branches):
    """The benchmark's analytic arm: joint space's centering weight (1.0)."""
    return ProgramOptions(visualize=False, joint_centering_cost=1.0, mug_height=0.04,
                          ik_constraint_tol=(1e-4, 0.01), analytic_branches=branches)


def analytic_program(robot, task, branches, seed=31):
    """An analytic program on `_scene(robot, task)`, its start set PAIRED at a collision-free
    configuration (so its branch is that configuration's, as the benchmark leaves it)."""
    key = (robot, task, branches)
    if key in _ANALYTIC:
        return _ANALYTIC[key]
    diagram, target = _scene(robot, task)
    with HiddenPrints():
        p = ANALYTIC_CLASSES[(robot, task)](diagram, options=_analytic_options(branches),
                                            model=_solver(robot))
        if task == "pose":
            p.create_prog(target)
        else:
            p.create_prog(target_mug=target)
    q = collision_free_q(p, np.random.default_rng(seed), 1)[0]
    p.SetStartFromQ(q)
    _ANALYTIC[key] = p
    return p


def analytic_batch(p, rng, B):
    """Decision vectors around the program's start: position +-5 cm, rpy +-0.3 rad, psi
    +-1 rad -- mostly in reach, some in the clip band (both regimes of the map)."""
    x0 = np.asarray(p.prog.GetInitialGuess(p.lumped_vars), dtype=float)
    width = np.array([0.05] * 3 + [0.3] * 3 + [1.0])
    return x0[None] + rng.uniform(-1, 1, size=(B, 7)) * width[None]


def _wrapped(a, b):
    return np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b)))))


def test_analytic_row_parity():
    """Every binding of the analytic program against `EvalBinding` at B = 32 and B = 1."""
    rng = np.random.default_rng(21)
    print("  analytic arm: row parity (every binding vs EvalBinding):")
    for robot, task, nb in ANALYTIC_KEYS:
        p = analytic_program(robot, task, nb)
        prog = p.prog
        bp = BatchedProgram.from_program(p, dtype=torch.float64, device=DEVICE)
        label = f"{robot}/{task}/analytic{nb}"
        assert bp.formulation == "analytic" and bp.is_analytic and bp.has_map and not bp.is_learned
        assert bp.has_analytic_row_jacobians, label
        X_np = analytic_batch(p, rng, 32)
        X = torch.tensor(X_np, dtype=torch.float64, device=bp.device)
        ev = bp.evaluate(X)
        rows = ev.drake_rows.detach().cpu().numpy()
        ref = np.stack([np.asarray(prog.EvalBinding(p.all_constraints, bp.to_drake_x(x)),
                                   dtype=float).reshape(-1) for x in X_np])
        coll = next(b.start for b in bp._blocks if b.kind == "collision")
        nonc = [r for r in range(bp.n_rows) if r != coll]
        d_rows = float(np.abs(rows - ref)[:, nonc].max())
        ## The collision row: bitwise at the batched plant vector (the map's q differs from
        ## Drake's by its own last ulps, like the learned arm's), recorded against Drake's row.
        same = np.array([p.options.collision_row_scale
                         * np.ravel(p.collision_free_constraint_eval.Eval(qp))[0]
                         for qp in ev.q_plant.detach().cpu().numpy()])
        assert np.array_equal(rows[:, coll], same), label
        d_coll = float(np.abs(rows[:, coll] - ref[:, coll]).max())
        ev1 = [bp.evaluate(X[i:i + 1]) for i in range(4)]
        d_b1 = max(float(np.abs(e.drake_rows.detach().cpu().numpy()[0] - ref[i])[nonc].max())
                   for i, e in enumerate(ev1))
        q_ref = np.stack([np.asarray(p.VarsToQ(x), dtype=float)[:7] for x in X_np])
        d_q = float(_wrapped(ev.q.detach().cpu().numpy(), q_ref).max())
        ## Every other binding, each against its own EvalBinding.
        d_extra, seen = 0.0, set()
        for binding in prog.GetAllConstraints():
            desc = binding.evaluator().get_description()
            if desc == GENERIC_BINDING or isinstance(binding.evaluator(), BoundingBoxConstraint):
                continue
            key = EXTRA_ROW_KEYS.get(desc, desc)
            got = ev.extra_rows[key].detach().cpu().numpy()
            exp = np.stack([np.asarray(prog.EvalBinding(binding, bp.to_drake_x(x)), dtype=float).reshape(-1)
                            for x in X_np])
            d_extra = max(d_extra, float(np.abs(got - exp).max()))
            seen.add(desc)
        expect = {"ReachabilityConstraint", "PoseTargetConstraint" if task == "pose" else "IKMugConstraint"}
        assert seen == expect, (label, seen)
        ## Costs: the joint-centering cost on q, all of it reported.
        F_ref = np.array([sum(float(np.asarray(prog.EvalBinding(b, bp.to_drake_x(x))).sum())
                              for b in prog.GetAllCosts()) for x in X_np])
        d_F = float((np.abs(ev.F.detach().cpu().numpy() - F_ref) / np.maximum(1.0, np.abs(F_ref))).max())
        assert torch.equal(ev.F, ev.F_reported), label
        ## h / g: the row inventory by binding.
        counts = {}
        for sp in bp.h_spec + bp.g_spec:
            counts[(sp.drake_binding, sp.kind)] = counts.get((sp.drake_binding, sp.kind), 0) + 1
        assert counts[("ReachabilityConstraint", "lo")] == 4 and counts[("ReachabilityConstraint", "hi")] == 4
        if task == "pose":
            assert counts[("PoseTargetConstraint", "eq")] == 6, counts
        else:
            assert counts[("IKMugConstraint", "eq")] == 2 and counts[("IKMugConstraint", "lo")] == 1
        assert counts[(GENERIC_BINDING, "lo")] == 7 and counts[(GENERIC_BINDING, "hi")] == 8
        ## Variable bounds: psi's box, and the grasp task's pose box.
        lo, hi = (t.cpu().numpy() for t in bp.bounds)
        assert lo[6] == -p.PSI_BOUNDS and hi[6] == p.PSI_BOUNDS, label
        assert (np.all(lo[:6] == -p.GRASP_POSE_BOUNDS) if task == "mug" else np.all(np.isinf(lo[:6]))), label
        n_clip = int((np.abs(ev.extra_rows["reach"].detach().cpu().numpy())
                      > 1 - p.options.analytic_clip_stepback).any(axis=1).sum())
        print(f"    {label:24s} rows B=32 {d_rows:.1e}, B=1 {d_b1:.1e}; q vs VarsToQ {d_q:.1e}; "
              f"collision bitwise at its q_plant ({d_coll:.1e} vs Drake); extra bindings "
              f"{d_extra:.1e}; F rel {d_F:.1e}; {n_clip}/32 particles in the clip band")
        assert d_rows <= 1e-10 and d_b1 <= 1e-10 and d_q <= 1e-10, (label, d_rows, d_b1, d_q)
        ## (`d_coll` is recorded, not asserted, exactly as on the learned arm: the plant vectors
        ## differ by the map's last ulps, and Drake's penalty can jump across that gap where a
        ## witness feature switches -- the claim is the bitwise one above.)
        assert d_extra <= 1e-12 and d_F <= 1e-10, (label, d_extra, d_F)
    print("PASS analytic arm: every binding matches EvalBinding on 6 programs")


def test_analytic_gradients():
    """The rows' and the reachability rows' Jacobians against the AutoDiffXd chain; the
    closed-form extra-row Jacobian (`map_jacobians`) against autograd; `jacobian_q`."""
    rng = np.random.default_rng(22)
    print("  analytic arm: gradients (relative to max(1, |J_Drake|_max)):")
    for robot, task, nb in ANALYTIC_KEYS:
        p = analytic_program(robot, task, nb)
        bp = BatchedProgram.from_program(p, dtype=torch.float64, device=DEVICE)
        reach = next(b for b in p.prog.GetAllConstraints()
                     if b.evaluator().get_description() == "ReachabilityConstraint")
        coll = next(b.start for b in bp._blocks if b.kind == "collision")
        nonc = [r for r in range(bp.n_rows) if r != coll]
        worst, worst_c, worst_u, worst_cf, worst_jq = 0.0, 0.0, 0.0, 0.0, 0.0
        for x_np in analytic_batch(p, rng, 4):
            x = torch.tensor(x_np, dtype=torch.float64, device=bp.device)
            J = torch.autograd.functional.jacobian(lambda v: bp.evaluate(v[None]).drake_rows[0], x).cpu().numpy()
            rows_ad = p.EvalAllConstraints(InitializeAutoDiff(x_np).reshape(-1))
            J_ref = np.stack([r.derivatives() if isinstance(r, AutoDiffXd) and r.derivatives().size == 7
                              else np.zeros(7) for r in rows_ad])
            worst = max(worst, float(np.abs(J[nonc] - J_ref[nonc]).max() / max(1.0, np.abs(J_ref[nonc]).max())))
            ## The collision row at the SAME plant vector: Drake's stored gradient through the
            ## map's autograd d q_plant / dx (the learned arm's claim); against the program's
            ## own chain it is recorded (the plant vectors differ by the map's last ulps).
            qp = bp.evaluate(x[None], need_collision=False).q_plant[0].detach().cpu().numpy()
            _, g_b = bp.collision.eval(qp[None])
            Jp = torch.autograd.functional.jacobian(
                lambda v: bp.evaluate(v[None], need_collision=False).q_plant[0], x).cpu().numpy()
            ref_c = g_b[0] @ Jp
            worst_c = max(worst_c, float(np.abs(J[coll] - ref_c).max() / max(1.0, np.abs(ref_c).max())))
            ## The reachability rows (the map's aux output) against Drake's AutoDiffXd.
            Ju = torch.autograd.functional.jacobian(
                lambda v: bp.evaluate(v[None], need_collision=False).extra_rows["reach"][0], x).cpu().numpy()
            u_ad = p.ReachabilityValues(InitializeAutoDiff(x_np).reshape(-1))
            Ju_ref = np.stack([r.derivatives() if r.derivatives().size == 7 else np.zeros(7) for r in u_ad])
            worst_u = max(worst_u, float(np.abs(Ju - Ju_ref).max() / max(1.0, np.abs(Ju_ref).max())))
            ## The closed-form extra-row Jacobian the solver uses (map_aux block by jacrev).
            ex_keys = [k for k, _ in bp.extra_blocks]
            Jx = torch.autograd.functional.jacobian(
                lambda v: torch.cat([bp.evaluate(v[None], need_collision=False).extra_rows[k][0]
                                     for k in ex_keys]), x)
            worst_cf = max(worst_cf, float((bp.extra_row_jacobian(x[None])[0] - Jx).abs().max()))
            Jq = bp.jacobian_q(x[None])[0]
            Jq_ref = torch.autograd.functional.jacobian(
                lambda v: bp.evaluate(v[None], need_collision=False).q[0], x)
            worst_jq = max(worst_jq, float((Jq - Jq_ref).abs().max()))
            R = torch.tensor(rng.standard_normal((1, 7)), dtype=torch.float64, device=bp.device)
            assert torch.allclose(bp.vjp_q(x[None], R), (R[0] @ Jq)[None], rtol=0, atol=1e-12)
        label = f"{robot}/{task}/analytic{nb}"
        print(f"    {label:24s} rows {worst:.1e}, collision at its q_plant {worst_c:.1e}, "
              f"reachability {worst_u:.1e}, closed-form extra rows vs autograd {worst_cf:.1e}, "
              f"jacobian_q {worst_jq:.1e}")
        assert worst <= 1e-9 and worst_c <= 1e-12 and worst_u <= 1e-9, (label, worst, worst_c, worst_u)
        assert worst_cf <= 1e-12 and worst_jq <= 1e-12, (label, worst_cf, worst_jq)
    print("PASS analytic arm: Jacobians match the AutoDiffXd chain")


def test_analytic_init_from_q():
    """`init_from_q` against `SetStartFromQ` (pose of program.frame and psi, unclipped), and
    the round trip `q(init_from_q(q)) == q` on q's own branch away from the clip band."""
    rng = np.random.default_rng(23)
    for robot, task, nb in ANALYTIC_KEYS:
        p = analytic_program(robot, task, nb)
        bp = BatchedProgram.from_program(p, dtype=torch.float64, device=DEVICE)
        Q = collision_free_q(p, rng, 16)
        X_b = bp.init_from_q(torch.tensor(Q, dtype=torch.float64, device=bp.device)).cpu().numpy()
        refs = []
        for q in Q:
            p.SetStartFromQ(q)
            refs.append(np.asarray(p.prog.GetInitialGuess(p.lumped_vars), dtype=float))
        refs = np.stack(refs)
        d_pos = float(np.abs(X_b[:, :3] - refs[:, :3]).max())
        d_ang = float(_wrapped(X_b[:, 3:], refs[:, 3:]).max())
        rt, n_rt = 0.0, 0
        kw = dict(dtype=torch.float64, device=bp.device)
        saved = bp.amap.signs
        for i, q in enumerate(Q):
            bp.amap.signs = bp.amap.branch_signs(p.RecoverBranch(q), kw)
            q_back, u = bp.amap(torch.tensor(X_b[i:i + 1], **kw))
            if np.abs(u.cpu().numpy()).max() >= 1 - p.options.analytic_clip_stepback:
                continue
            err = float(_wrapped(q_back[0].cpu().numpy(), q).max())
            if nb == 4 and err > 1e-3:          # the 4-branch chart's uncharted elbow half
                continue
            rt, n_rt = max(rt, err), n_rt + 1
        bp.amap.signs = saved
        print(f"    {robot}/{task}/analytic{nb}: |d xyz| {d_pos:.1e}, |d rpy, psi| {d_ang:.1e}; "
              f"round trip {rt:.1e} on {n_rt}/16 (off the clip band, charted)")
        assert d_pos <= 1e-12 and d_ang <= 1e-10, (robot, task, nb, d_pos, d_ang)
        assert n_rt >= 8 and rt <= 1e-8, (robot, task, nb, n_rt, rt)
        p.SetStartFromQ(Q[0])
    print("PASS analytic arm: init_from_q matches SetStartFromQ")


def test_analytic_native_draw():
    """The swarm's native draw against `SetNativeStart`: the pose block is
    `AnalyticNativePose()` exactly, psi is uniform over `PSI_NATIVE_RANGE` (moments of 4096
    draws against the program's own draw), and the branch is the cell's -- `SetNativeStart`
    draws it once, the swarm never redraws it."""
    from src.svgd.solver import SvgdSolver
    for robot, task, nb in (("panda", "mug", 8), ("iiwa", "pose", 8)):
        p = analytic_program(robot, task, nb)
        p.options = replace(p.options, svgd_kernel="x", svgd_dtype="float64")
        rng = np.random.default_rng(24)
        q = collision_free_q(p, rng, 1)[0]
        prog_psi, gcs = [], set()
        for k in range(256):
            p.SetNativeStart(q, np.random.default_rng(k))
            x = np.asarray(p.prog.GetInitialGuess(p.lumped_vars), dtype=float)
            assert np.array_equal(x[:6], p.AnalyticNativePose()), (robot, task)
            prog_psi.append(x[6])
            gcs.add(tuple(np.ravel(p.gc)))
        p.SetNativeStart(q, np.random.default_rng(0))
        gc_cell = tuple(np.ravel(p.gc))
        solver = SvgdSolver(p)
        solver._build()
        bp = solver._tg.bp
        X, _ = solver._draw_native(4096, solver._generator(0))
        X = X.cpu().numpy()
        d_pose = float(np.abs(X[:, :6] - p.AnalyticNativePose()[None]).max())
        lo, hi = p.PSI_NATIVE_RANGE
        psi = X[:, 6]
        sig = bp.amap.branch_signs(gc_cell, dict(dtype=torch.float64, device=bp.device))
        same_branch = all(float(a) == float(b) for a, b in zip(sig, bp.amap.signs))
        print(f"    {robot}/{task}/analytic{nb}: pose block {d_pose:.1e}; psi in [{psi.min():.3f}, "
              f"{psi.max():.3f}], mean {psi.mean():.3f} (program's {np.mean(prog_psi):.3f}), std "
              f"{psi.std():.3f} (uniform {(hi - lo) / np.sqrt(12):.3f}); SetNativeStart drew "
              f"{len(gcs)} branches over 256 cells, the swarm keeps the cell's: {same_branch}")
        assert d_pose == 0.0 and psi.min() >= lo and psi.max() <= hi
        assert abs(psi.mean() - 0.5 * (lo + hi)) < 0.1 and abs(psi.std() - (hi - lo) / np.sqrt(12)) < 0.05
        assert same_branch and len(gcs) > 1
        del solver
    print("PASS analytic arm: the swarm's native draw is SetNativeStart's, branch fixed per cell")


def test_analytic_detection_and_refusals():
    """The formulation is detected explicitly: an analytic program (7 variables == ndof) is
    never replayed as joint space, and a program that is none of the three is refused by
    name; the learned-only kernels are refused on the analytic arm at solver construction."""
    from src.svgd.solver import SvgdSolver
    p = analytic_program("panda", "pose", 8)
    assert formulation_of(p) == "analytic"
    assert formulation_of(program("panda", "pose", "numerical")) == "joint"
    assert formulation_of(program("panda", "pose", "learned")) == "learned"
    p.TorchAnalyticMap = None                  # strip the hook: no longer recognisable
    try:
        BatchedProgram.from_program(p, dtype=torch.float64, device=DEVICE)
    except NotImplementedError as exc:
        assert type(p).__name__ in str(exc), str(exc)
    else:
        raise AssertionError("an analytic program without its hook must be refused, not "
                             "replayed as joint space")
    finally:
        del p.TorchAnalyticMap
    saved = p.options
    try:
        for space in ("z", "c", "cz", "qz"):
            p.options = replace(saved, which_solver="svgd", svgd_kernel=space)
            try:
                SvgdSolver(p)
            except ValueError as exc:
                assert "analytic" in str(exc) and space in str(exc), str(exc)
            else:
                raise AssertionError(f"svgd_kernel={space} accepted on the analytic arm")
        for space in ("x", "q", "pose", "none"):
            p.options = replace(saved, which_solver="svgd", svgd_kernel=space)
            SvgdSolver(p)._build()
    finally:
        p.options = saved
    print("PASS analytic arm: detected explicitly; refused without its hook; z / c / cz / qz "
          "refused, x / q / pose / none accepted")


ANALYTIC_TESTS = [test_analytic_row_parity, test_analytic_gradients, test_analytic_init_from_q,
            test_analytic_native_draw, test_analytic_detection_and_refusals]

GROUPS = {"fast": [test_row_parity_all_programs, test_gradients_match_autodiff,
                   test_init_from_q_matches_SetStartFromQ,
                   test_native_c_matches_the_programs_native_start,
                   test_to_drake_x_round_trips, test_project, test_robot_hooks,
                   *ANALYTIC_TESTS, test_timing],
          "analytic": ANALYTIC_TESTS}   # the analytic arm's block alone


def main():
    try:
        _tiers.run(GROUPS)
    finally:
        close_all()
    print("ALL PASS (analytic)" if sys.argv[1:] == ["analytic"] else "ALL PASS")


if __name__ == "__main__":
    sys.exit(main())
