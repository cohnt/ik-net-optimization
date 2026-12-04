#!/bin/bash
# SUBMIT WITH: JOB_ENV="LEARNED_IK_ROOT=\$HOME/learned-ik-mb" SC_ROOT=learned-ik-mb \
#     bash cluster/submit_job.sh cluster/tests_fast_cpu_job.sh -s 16 -q xeon-p8 -T 0:45:00
# The tests' FAST tier, CPU only, as a JOB -- for when the laptop must not run anything (e.g.
# while it renders): every tests/test_*.py at its default (fast) tier, one at a time. NOT
# tests/run_fast.py, which wraps each file in `systemd-run --user` -- there is no user bus on a
# compute node, so it fails at once (job 6386769 "passed" in under a second, 2026-12-03). Pass/fail
# only: its seconds are this node's. Optional TEST_FILES="tests/a.py tests/b.py" runs just those.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
# Read: $ROOT/tests_fast_cpu/<stamp>/job.log (one rc line per file, then the count).
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity (README)
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/tests_fast_cpu/$STAMP"
mkdir -p "$OUT"
exec > >(tee "$OUT/job.log") 2>&1

export HOME="${TMPDIR:-/tmp}/home.tests_fast_cpu"
mkdir -p "$HOME/.cache"
ln -sfn "$ROOT/home/.cache/ikflow" "$HOME/.cache/ikflow" 2>/dev/null || true
ln -sfn "$ROOT/home/.cache/drake" "$HOME/.cache/drake" 2>/dev/null || true
export PYTHONPATH="$ROOT/drake/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1 GVS_ARM_XLA_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl.tests_fast_cpu"
mkdir -p "$MPLCONFIGDIR"
PY="$ROOT/venv/bin/python"
cd "$REPO" || { echo "no repo at $REPO"; exit 1; }

hostname; date -Is
echo "staged commit: $(cat .staged-commit 2>/dev/null || echo UNKNOWN)"
FAILED=0; N=0
for f in ${TEST_FILES:-tests/test_*.py}; do
    "$PY" -u "$f" > "$OUT/$(basename "$f" .py).log" 2>&1
    rc=$?
    N=$((N + 1))
    echo "$f rc=$rc"
    [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
done
echo "===== tests_fast_cpu complete at $(date -Is): $FAILED of $N file(s) failed ====="
[ "$FAILED" -eq 0 ]
