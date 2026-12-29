"""Soft PCS arm on the mobile base, the CPU half of stage SOFTDIAG (2026-12-28): is the mechanism
there?  No full solves: every cell stops after one outer check (`--set svgd_outer_iters=1`).

Three modes:
  probe    run a benchmark driver (as `softdiag_bench.py` does) with a diagnostic in front of each
           cell's swarm, on the cell's own native draw:
             * CENSUS, at the draw and after one inner step, per particle: arm-frame conditioning
               reach, |arm configuration|_inf, |plant vector|_inf, whether the FCL guard lets the
               row reach Drake (`drake_safe_rows`), whether the kernel still counts the particle
               (its rows are finite);
             * with `--steps K`, ROLLOUTS of K inner steps from that one draw, nothing redrawn
               (K = 10 is exactly the pin's interval between two checks),
               under four dynamics: `pin`, `iso1e3`, `iso10` (softdiag_bench's patches) and `none`
               (no kernel); how many of the particles that started in range stay in range;
             * along the pin's own path, the COUNTERFACTUAL: the step the same swarm would take
               with its runaways left out. The difference, on in-range particles only, is what
               runaway neighbours do to them (through the kernel average and the bandwidth).
  parity   the batched rows and gradients against Drake (tests/test_mobile_svgd.py's own checks)
           on the soft PCS programs, at base draws OFF the chart's workspace.
  compare  two summary.json files of the same cells: is the wrapper with no patch the plain driver?

"In range" is the solver's runaway rule, |arm configuration|_inf <= 10.

Usage (cluster/softdiag_cpu_job.sh runs all of it):
    python scripts/svgd/probe_runaway_coupling.py probe --out OUT.jsonl [--steps 10] \
        --driver scripts/soft_arm/soft_arm_benchmark.py <the driver's own arguments>
    python scripts/svgd/probe_runaway_coupling.py parity
    python scripts/svgd/probe_runaway_coupling.py compare A/summary.json B/summary.json
"""

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
for path in (os.path.join(REPO_ROOT, "tests"), os.path.dirname(os.path.realpath(__file__)), REPO_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import softdiag_bench as sd  # noqa: E402
from src.svgd import fused  # noqa: E402
from src.svgd.collision_backend import drake_safe_rows  # noqa: E402
from src.svgd.solver import SvgdSolver  # noqa: E402

RUNAWAY = 10.0             # svgd_resample_q_max, the pin
SOFT_WORKSPACE_MAX = 0.94  # m, results/mobile_reach_probe.json
CFG = {"out": None, "steps": 0}
_swarm = SvgdSolver._swarm


## ------------------------------------ probe ---------------------------------------- ##

def _inf(t):
    return torch.nan_to_num(t, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))


def _arm_inf(self, X):
    """`|arm configuration|_inf [N]`, +inf where non-finite."""
    with torch.no_grad():
        cfg = self._tg.bp._config(X)
    return _inf(cfg[:, :self._tg.bp.ndof].abs()).amax(dim=1)


def _round(a):
    return [float(f"{float(v):.3g}") for v in a]


def census(self, X):
    with torch.no_grad():
        cfg, q_plant = self._runner.s1(X)
        ev = self._tg.evaluate(X, need_grad=False)
    qp = q_plant.to("cpu", torch.float64).numpy()
    return dict(reach=_round(self._particle_reach(X)),
                cfg_inf=_round(_inf(cfg[:, :self._tg.bp.ndof].abs()).amax(dim=1).tolist()),
                plant_inf=_round(np.nan_to_num(np.abs(qp), nan=np.inf).max(axis=1)),
                guard_passes=[bool(v) for v in drake_safe_rows(qp)],
                kernel_counts=[bool(v) for v in ev.finite.tolist()])


def _step(self, X, S, threshold=math.inf, runner=None):
    held, own = sd.STATE["threshold"], self._runner
    sd.STATE["threshold"] = threshold
    self._runner = runner or own
    try:
        return self._step_split(X, S)[0]
    finally:
        sd.STATE["threshold"], self._runner = held, own


def _quantiles(t):
    t = t[torch.isfinite(t)]
    if t.numel() == 0:
        return None
    return [float(torch.quantile(t.double(), q)) for q in (0.1, 0.5, 0.9)]


def rollouts(self, X0, S, K):
    tg = self._tg
    start = _arm_inf(self, X0) <= RUNAWAY
    no_kernel = fused.StepRunner(tg, dataclasses.replace(self._sc, kernel="none"), self.N, "eager")
    dyn = {"pin": {}, "iso1e3": dict(threshold=1e3), "iso10": dict(threshold=10.0),
           "none": dict(runner=no_kernel)}
    out = dict(in_range_at_draw=int(start.sum()), arms={}, neighbours=[])
    for name, kw in dyn.items():
        X, rows = X0, []
        for k in range(K):
            if name == "pin":
                inr = _arm_inf(self, X) <= RUNAWAY
                if bool(inr.any()):
                    ## Same swarm, same multipliers: the pin's step, the step with the runaways
                    ## isolated, and the one with no kernel at all, in the normalised step units.
                    s = tg.s.unsqueeze(0)
                    d_pin = (_step(self, X, S) - X) / s
                    d_iso = (_step(self, X, S, threshold=RUNAWAY) - X) / s
                    X_iso = X + d_iso * s
                    after_pin, after_iso = _arm_inf(self, X + d_pin * s), _arm_inf(self, X_iso)
                    out["neighbours"].append(dict(
                        step=k, in_range=int(inr.sum()), runaway=int((~inr).sum()),
                        step_pin=_quantiles(d_pin[inr].norm(dim=1)),
                        step_isolated=_quantiles(d_iso[inr].norm(dim=1)),
                        from_runaways=_quantiles((d_pin - d_iso)[inr].norm(dim=1)),
                        left_range_pin=int((after_pin[inr] > RUNAWAY).sum()),
                        left_range_isolated=int((after_iso[inr] > RUNAWAY).sum())))
            X = _step(self, X, S, **kw)
            a = _arm_inf(self, X)
            with torch.no_grad():
                ev = tg.evaluate(X, need_grad=False)
            rows.append(dict(in_range=int((a <= RUNAWAY).sum()),
                             kept=int(((a <= RUNAWAY) & start).sum()),
                             nonfinite=int(torch.isinf(a).sum()),
                             min_violation=float(ev.infeas.min()),
                             feasible=int((ev.infeas <= 1.0).sum())))
        out["arms"][name] = rows
    return out


def _probed_swarm(self, X, S, deadline, outer_iters, inner_iters, record):
    if self._runner is None or self._runner.mode != "eager":
        raise RuntimeError("the probe needs the eager split step (no --compile, no svgd_compile)")
    row = dict(robot=type(self.program).__name__, patch=sd.STATE["name"], rule=self.program.base_start_rule,
               base_start=[float(v) for v in self._x0_np[:3]], n=self.N,
               draw=census(self, X), step1=census(self, _step(self, X, S)))
    if CFG["steps"]:
        row["rollout"] = rollouts(self, X, S, CFG["steps"])
    with open(CFG["out"], "a") as fh:
        fh.write(json.dumps(row) + "\n")
    return _swarm(self, X, S, deadline, outer_iters, inner_iters, record)


def run_probe(argv):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--patch", choices=sd.PATCHES, default="off",
                   help="census the swarm under one of softdiag_bench's patches")
    p.add_argument("--driver", required=True)
    a, rest = p.parse_known_args(argv)
    torch.set_num_threads(1)
    CFG.update(out=os.path.abspath(a.out), steps=a.steps)
    os.makedirs(os.path.dirname(CFG["out"]), exist_ok=True)
    sd.install(a.patch)
    SvgdSolver._swarm = _probed_swarm
    sd.run_driver(a.driver, rest)


## ------------------------------------ parity --------------------------------------- ##

def run_parity(_argv):
    import test_mobile_svgd as T
    reaches = []

    def off_workspace(bp, rng, B, tame=5.0):
        """`T.lumped_batch` restricted to bases past the workspace: reach > 0.94 m, and
        |arm configuration|_inf < `tame` (past that a last-ulp difference is amplified by the
        chart's own gain, `T.lumped_batch`'s docstring)."""
        out = []
        for _ in range(400):
            X = T._draw_batch(bp, rng, 64)
            Xt = torch.tensor(X, dtype=torch.float64)
            with torch.no_grad():
                arm = bp._config(Xt)[:, :bp.ndof].abs().amax(dim=1)
                c6, _, _ = bp._split(Xt)
                r = bp._local_pose7(bp.base(Xt), c6)[:, :3].norm(dim=1)
            keep = ((arm < tame) & (r > SOFT_WORKSPACE_MAX)).numpy()
            out.extend(X[keep])
            reaches.extend(r.numpy()[keep])
            if len(out) >= B:
                return np.stack(out[:B])
        raise RuntimeError("no tame off-workspace particles drawn")

    T.KEYS = [("soft", "pose", "learned"), ("soft", "mug", "learned")]
    T.lumped_batch = off_workspace
    T.test_row_parity()
    T.test_gradients_match_autodiff()
    print(f"PASS off-workspace parity: conditioning reach {min(reaches):.2f} to {max(reaches):.2f} m")


## ------------------------------------ compare -------------------------------------- ##

def run_compare(argv):
    a, b = (json.load(open(p)) for p in argv)
    keys = ("q", "feasible", "iterations", "max_violation", "z_norm")
    ra, rb = a["records"]["learned"], b["records"]["learned"]
    assert len(ra) == len(rb) > 0
    same = all(x[k] == y[k] for x, y in zip(ra, rb) for k in keys)
    print(f"grid_hash equal: {a['metadata']['grid_hash'] == b['metadata']['grid_hash']}; "
          f"{len(ra)} cells, {keys} bitwise equal: {same}")
    print("PASS" if same else "FAIL", "wrapper with no patch == the plain driver")
    return 0 if same else 1


def main():
    modes = {"probe": run_probe, "parity": run_parity, "compare": run_compare}
    if len(sys.argv) < 2 or sys.argv[1] not in modes:
        raise SystemExit(__doc__)
    return modes[sys.argv[1]](sys.argv[2:]) or 0


if __name__ == "__main__":
    sys.exit(main())
