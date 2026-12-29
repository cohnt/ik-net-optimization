"""Soft PCS arm on the mobile base: why learned + AL-SVGD collapses (stage SOFTDIAG, 2026-12-28).

A DIAGNOSTIC, NEVER A FIELDED SETTING. Runs an UNCHANGED benchmark driver after patching the
AL-SVGD solver in this process, so the grid, the cells, the options and the record are exactly the
campaign's and nothing under `src/` changes. The patch is written into the run's metadata
(`metadata["softdiag"]`), and one JSON line per solve goes to `$SOFTDIAG_LOG` when that is set.

Patches (`--softdiag`):
  off      none: the driver as it is (the wrapper's own control).
  iso1e3   a particle with a configuration entry |cfg_i| > 1e3 is marked NON-FINITE, so the kernel
           average, the bandwidth and the step leave it out until the next check redraws it. That is
           what the FCL guard (`collision_backend.drake_safe_rows`, |q_plant_i| > 1e3 -> NaN row)
           does to a rigid arm's runaway; on the soft PCS arm the plant vector is sub-link poses,
           not strain, so the guard may not see one.
  iso10    the same at the solver's own runaway threshold, `svgd_resample_q_max` = 10.
  inside   native particles (the first draw and every redraw) are redrawn until their arm-frame
           conditioning reach is <= INSIDE_REACH. Particle 0 keeps the cell's own start.
The fourth GPU arm, no interaction at all, needs no patch: `--softdiag off --set svgd_kernel=none`.

Usage:
    python scripts/svgd/softdiag_bench.py --softdiag iso1e3 \
        --driver scripts/soft_arm/soft_arm_benchmark.py <the driver's own arguments>
"""

import argparse
import json
import math
import os
import runpy
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src import benchmark as bm  # noqa: E402
from src.svgd import al  # noqa: E402
from src.svgd.solver import SvgdSolver, _Target  # noqa: E402

PATCHES = ("off", "iso1e3", "iso10", "inside")
THRESHOLD = {"off": math.inf, "iso1e3": 1e3, "iso10": 10.0, "inside": math.inf}
INSIDE_REACH = 0.8         # m; the soft12 chart probe has no runaway up to here
INSIDE_ROUNDS = 400        # draws of N before giving up (uniform bases land inside ~1 time in 10)
TRACE_KEEP = 40            # checks of the per-check trace kept per solve

## The live isolation threshold, read on every call: the CPU probe switches it between steps
## (eager steps only -- a compiled or captured step bakes in the value it was built with).
STATE = {"threshold": math.inf}
COUNTS = {}


def _reset_counts():
    COUNTS.update(checks=0, isolated=0, runaway=0, draw_rounds=0, draw_unfilled=0)


_reset_counts()
_scale = _Target.scale
_resample_mask = al.resample_mask
_draw_native = SvgdSolver._draw_native
_solve = SvgdSolver.solve


def _isolating_scale(self, out):
    h, g, finite, v = _scale(self, out)
    if math.isinf(STATE["threshold"]):
        return h, g, finite, v
    finite = finite & (out.q.detach().abs().amax(dim=1) <= STATE["threshold"])   # NaN: False
    return h, g, finite, torch.where(finite, v, torch.full_like(v, float("inf")))


def _counting_mask(q, rows_finite, q_max):
    """`al.resample_mask`, called eagerly at every check: also counts the particles the
    isolation is holding out there (finite, past the threshold)."""
    mask = _resample_mask(q, rows_finite, q_max)
    if q.shape[0] > 1:
        big = q.detach().abs().amax(dim=1)
        COUNTS["checks"] += 1
        COUNTS["runaway"] += int(mask.sum().item())
        COUNTS["isolated"] += int(((big > STATE["threshold"]) & torch.isfinite(big)).sum().item())
    return mask


def _inside_draw(self, N, gen):
    kept, have = [], 0
    for r in range(1, INSIDE_ROUNDS + 1):
        X, stats = _draw_native(self, N, gen)
        ok = torch.as_tensor(self._particle_reach(X) <= INSIDE_REACH, device=X.device)
        kept.append(X[ok])
        have += int(ok.sum().item())
        if have >= N:
            break
    COUNTS["draw_rounds"] += r
    COUNTS["draw_unfilled"] += max(0, N - have)
    if have < N:
        kept.append(X[:N - have])          # recorded above; never silently short
    return torch.cat(kept, dim=0)[:N], stats


def _logging_solve(self):
    _reset_counts()
    result = _solve(self)
    path = os.environ.get("SOFTDIAG_LOG")
    if path:
        d = result.get_solver_details()
        tr = (d.extras or {}).get("trace", {})
        row = dict(softdiag=STATE["name"], base_start=[float(v) for v in self._x0_np[:3]],
                   kernel=d.kernel, stop=d.stop_reason, outer=d.iterations, inner=d.inner_steps,
                   n_feasible=d.n_feasible, n_resampled=d.n_resampled,
                   solver_feasible=d.solver_feasible, drake_feasible=d.drake_feasible,
                   seconds=d.solve_seconds, counts=dict(COUNTS),
                   trace={k: v[:TRACE_KEEP] for k, v in tr.items()
                          if k in ("n_resampled", "n_feasible", "min_infeas")})
        with open(path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    return result


def install(name):
    """Patch the solver for `name`; call before any program is built or step compiled."""
    if name not in PATCHES:
        raise SystemExit(f"--softdiag must be one of {PATCHES}, got {name!r}")
    STATE.update(name=name, threshold=THRESHOLD[name])
    _Target.scale = _isolating_scale
    al.resample_mask = _counting_mask
    SvgdSolver.solve = _logging_solve
    if name == "inside":
        SvgdSolver._draw_native = _inside_draw
    provenance = bm.provenance
    bm.provenance = lambda: dict(provenance(), softdiag=dict(
        patch=name, threshold=None if math.isinf(THRESHOLD[name]) else THRESHOLD[name],
        inside_reach=INSIDE_REACH if name == "inside" else None))


def run_driver(driver, argv):
    path = os.path.join(REPO_ROOT, driver)
    sys.argv = [path] + list(argv)
    runpy.run_path(path, run_name="__main__")


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--softdiag", required=True, choices=PATCHES)
    p.add_argument("--driver", required=True)
    a, rest = p.parse_known_args()
    install(a.softdiag)
    run_driver(a.driver, rest)


if __name__ == "__main__":
    main()
