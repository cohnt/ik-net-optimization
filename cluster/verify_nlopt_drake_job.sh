#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/verify_nlopt_drake_job.sh -s 8 -q xeon-p8   (a bare LLsub refuses)
# Acceptance check of the NLopt-rows Drake (Thomas 2026-12-18, CLAUDE.md "ONE DRAKE ... except NLopt rows"):
# v1.58.0 + drake#25079, #25424, #25426 (commit 86d0e2887a), built by drake-dev as a noble install tarball.
# The tarball is copied by hand to $ROOT/tarballs/ (sha256 below); this job verifies it, extracts it BESIDE the
# pin into $ROOT/drake-nlopt-86d0e288 (the pinned $ROOT/drake is never touched), then checks it. No network,
# no GPU. A smoke test: the timings it prints are not reported anywhere.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
# Steps (sentinel ~/learned-ik/verify_nlopt_drake.DONE, OK or FAIL):
#   1. sha256 of the tarball; extract (once) and check VERSION.TXT names the commit.
#   2. ldd: no "not found" for any .so in the tree.
#   3. pydrake from the new tree: SNOPT, IPOPT and NLopt available; a tiny solve each.
#   4. drake#25424's example (one binding: a two-sided row and an upper-only row), NLopt from (2, 0):
#      must solve to (1, 1) on the new tree; the same on the pin is printed for comparison (expected to fail).
#   5. scripts/nlopt_repeat_eval_profile.py on one joint-space Panda grasp cell (NLopt, 20 s, split binding),
#      once per tree: on the new tree the repeat share should be ~0 (drake#25426). Printed only.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity (README)
DONE="$ROOT/verify_nlopt_drake.DONE"; LOG="$ROOT/verify_nlopt_drake.log"
rm -f "$DONE"
exec > >(tee "$LOG") 2>&1
echo "===== NLopt-rows Drake check on $(hostname) at $(date -Is) ====="
fail() { echo "FAIL: $*"; echo "FAIL $*" > "$DONE"; exit 1; }

TARBALL="$ROOT/tarballs/drake-1.58.0-nlopt-86d0e2887a-noble.tar.gz"
SHA="9de19befda94267b35d635f675f49d5664ef6ce20f79f387a93a29ff2ab6df6a"
COMMIT="86d0e2887a17e9229460617d30165ad4e121d2f0"
DEST="$ROOT/drake-nlopt-86d0e288"

## 1 ---------------------------------------------------------------------------
echo "$SHA  $TARBALL" | sha256sum --quiet --strict -c - || fail "tarball sha256"
if [ ! -d "$DEST" ]; then
    rm -rf "$DEST.tmp"; mkdir -p "$DEST.tmp" && tar -xzf "$TARBALL" -C "$DEST.tmp" || fail "extract"
    mv "$DEST.tmp" "$DEST" || fail "move into place"
fi
VT=$(cat "$DEST/share/doc/drake/VERSION.TXT")
case "$VT" in *" $COMMIT") echo "VERSION.TXT: $VT" ;; *) fail "VERSION.TXT reads '$VT'" ;; esac

## 2 ---------------------------------------------------------------------------
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
MISSING=$(find "$DEST" -name '*.so*' -type f -print0 | xargs -0 ldd 2>/dev/null | grep "not found" | sort -u)
[ -z "$MISSING" ] || { echo "$MISSING"; fail "ldd: unresolved libraries"; }
echo "ldd: every library resolves"

export HOME="${TMPDIR:-/tmp}/home.vnd.$$"; mkdir -p "$HOME/.cache"
## The caches warmed during setup, as cluster/run_items.sh links them (compute nodes have no internet;
## the patched tree is 1.58.0's drake_models pin, so the same cache serves it).
ln -sfn "$ROOT/home/.cache/ikflow" "$HOME/.cache/ikflow"; ln -sfn "$ROOT/home/.cache/drake" "$HOME/.cache/drake"
export OMP_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="$ROOT/venv/bin/python"
NEWPP="$DEST/lib/python3.12/site-packages"; PINPP="$ROOT/drake/lib/python3.12/site-packages"

## 3 + 4 -----------------------------------------------------------------------
cat > "$HOME/check.py" <<'PYCHECK'
import sys
import numpy as np
import pydrake
from pydrake.solvers import MathematicalProgram, SnoptSolver, IpoptSolver, NloptSolver
which = sys.argv[1]
print(which, "pydrake from", pydrake.__file__)
if which == "new":
    for S in (SnoptSolver, IpoptSolver, NloptSolver):
        prog = MathematicalProgram(); x = prog.NewContinuousVariables(2, "x")
        prog.AddCost((x[0] - 1) ** 2 + (x[1] - 2) ** 2); prog.AddConstraint(x[0] + x[1] <= 2.5)
        s = S(); assert s.available() and s.enabled(), S.__name__
        r = s.Solve(prog, np.zeros(2)); xs = r.GetSolution(x)
        assert r.is_success() and np.allclose(xs, [0.75, 1.75], atol=1e-4), (S.__name__, xs)
        print(f"  {S.__name__}: solved, x = {np.round(xs, 6)}")
# drake#25424: min (x0-2)^2 + x1^2  s.t.  -10 <= x0 + x1 <= 10,  -inf <= x0 - x1 <= 0, ONE binding.
prog = MathematicalProgram(); x = prog.NewContinuousVariables(2, "x")
prog.AddCost((x[0] - 2) ** 2 + x[1] ** 2)
prog.AddLinearConstraint(np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([-10.0, -np.inf]),
                         np.array([10.0, 0.0]), x)
r = NloptSolver().Solve(prog, np.array([2.0, 0.0])); xs = r.GetSolution(x)
ok = r.is_success() and np.allclose(xs, [1.0, 1.0], atol=1e-4)
print(f"  #25424 example on {which}: success={r.is_success()} x={np.round(xs, 6)} -> {'PASS' if ok else 'fails'}")
sys.exit(0 if (ok or which == "pin") else 3)
PYCHECK
PYTHONPATH="$NEWPP" "$PY" "$HOME/check.py" new || fail "solver checks on the new tree"
PYTHONPATH="$PINPP" "$PY" "$HOME/check.py" pin || echo "(pin check errored; printed for comparison only)"

## 5 ---------------------------------------------------------------------------
cd "$REPO" || fail "no repo"
ARGS="--targets 1 --guesses 1 --wall-time 20.0 --arms numerical --seed 1 --task mug --start native --solver nlopt
      --target-placement shelf --config latent --set correction_cost_weight=10.0 --scene hardened --shelf-inset 0.1
      --checkpoint models/panda/panda__n6__step620000.pkl --set separate_collision_binding=True"
for which in pin new; do
    PP=$PINPP; [ "$which" = new ] && PP=$NEWPP
    PYTHONPATH="$PP" "$PY" scripts/nlopt_repeat_eval_profile.py scripts/panda/panda_benchmark.py $ARGS \
        --tag vnd_repeat_$which 2>&1 | grep -E "NLOPT_REPEAT_PROFILE|^numerical|Error|error" | head -5
done
echo "OK" > "$DONE"; echo "sentinel: OK"
