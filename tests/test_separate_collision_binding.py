"""`separate_collision_binding` (NLopt only) moves the collision row to its own binding and changes nothing else.

Drake's NLopt wrapper passes an upper-bound-only row twice, with opposite gradients, when its binding also holds
a two-sided row (nlopt_solver.cc, WrapConstraint). Checked on Panda grasp, learned and joint space: the option
leaves the rows, bounds, values and gradients of the program identical, and no binding mixes the two row kinds;
the default keeps the single stacked binding (which does mix them).
Tiers (tests/_tiers.py): `fast` only, ~1 min on one CPU core.
"""
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _tiers                                                             # noqa: E402
from pydrake.autodiffutils import ExtractGradient, ExtractValue, InitializeAutoDiff   # noqa: E402

from src.generic_program import ProgramOptions                          # noqa: E402
from src.panda_program import PandaMugProgram, PandaMugProgramNumerical  # noqa: E402
from src.utils import BuildEnv, GenerateDiagramWithMug, HiddenPrints    # noqa: E402

SCENE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "models/panda/panda_finray_collision_hardened.yaml")
GENERIC = ("AllIKFlowConstraints", "CollisionFreeConstraint")


def mixes(binding):
    """True when the wrapper would duplicate an upper-only row of this binding with a negated gradient."""
    lb, ub = binding.evaluator().lower_bound(), binding.evaluator().upper_bound()
    two_sided = np.isfinite(lb) & np.isfinite(ub) & (lb != ub)
    return bool(two_sided.any() and (~np.isfinite(lb) & np.isfinite(ub)).any())


def rows(program, x):
    """{(lb, ub, value, gradient)} of the generic rows at `x`, order-free."""
    out = []
    for b in program.prog.GetAllConstraints():
        if b.evaluator().get_description() in GENERIC:
            y = b.evaluator().Eval(InitializeAutoDiff(x))
            v, g = ExtractValue(y).reshape(-1), ExtractGradient(y)
            out += [np.r_[l, u, vi, gi] for l, u, vi, gi in
                    zip(b.evaluator().lower_bound(), b.evaluator().upper_bound(), v, g)]
    return np.array(sorted(out, key=lambda r: tuple(r)))


def test_split_is_the_same_program():
    chart = _tiers.upstream_panda_chart()
    base = dict(which_solver="nlopt")
    rng = np.random.default_rng(0)
    with HiddenPrints():
        diagram = BuildEnv(meshcat=None, directives_file=SCENE)
        sampler = PandaMugProgram(diagram, options=ProgramOptions(**base), model=chart)
        sampler.create_prog()
        lo, hi = sampler.plant.GetPositionLowerLimits(), sampler.plant.GetPositionUpperLimits()
        diagram, mug = GenerateDiagramWithMug(rng.uniform(lo, hi), sampler, SCENE, None)
    for cls in (PandaMugProgram, PandaMugProgramNumerical):
        progs = []
        for split in (False, True):
            with HiddenPrints():
                p = cls(diagram, options=ProgramOptions(separate_collision_binding=split, **base), model=chart)
                p.create_prog(target_mug=mug)
            progs.append(p)
        stacked, split = progs
        assert any(mixes(b) for b in stacked.prog.GetAllConstraints()), "the default no longer mixes rows"
        assert not any(mixes(b) for b in split.prog.GetAllConstraints())
        for _ in range(3):
            x = (rng.uniform(lo, hi)[:7] if cls is PandaMugProgramNumerical else
                 np.asarray(stacked.prog.GetInitialGuess(stacked.lumped_vars)) + rng.normal(0, 0.05, len(stacked.lumped_vars)))
            a, b = rows(stacked, x), rows(split, x)
            assert a.shape == b.shape and np.array_equal(a, b), f"{cls.__name__}: rows differ"
        print(f"  ok    {cls.__name__}: {len(a)} rows identical, values and gradients")


def test_nlopt_only():
    for solver in ("ipopt", "snopt", "svgd"):
        with HiddenPrints():
            diagram = BuildEnv(meshcat=None, directives_file=SCENE)
            p = PandaMugProgram(diagram, options=ProgramOptions(which_solver=solver, separate_collision_binding=True),
                                model=_tiers.upstream_panda_chart())
        try:
            with HiddenPrints():
                p.create_prog()
        except ValueError as exc:
            assert "NLopt only" in str(exc)
        else:
            raise AssertionError(f"{solver}: accepted")


if __name__ == "__main__":
    _tiers.run({"fast": [test_split_is_the_same_program, test_nlopt_only]})
