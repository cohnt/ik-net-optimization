#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_check_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: apply the solutions of one stage's `--fk marker` runs to the simulated arm
# (scripts/marker_fk/check_on_arm.py writes on_arm.json beside each summary.json). No GPU.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfk STAGE=LFKJS' \
#     bash cluster/submit_job.sh cluster/marker_fk_check_job.sh -s 48 -q xeon-p8 -T 04:00:00 -J lfk_check
#
# A resubmission resumes: runs that already have on_arm.json are skipped. Always at least 2 JOBS.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
STAGE="${STAGE:?set STAGE, the token of cluster/manifest_stage<STAGE>.txt}"

export HOME="$ROOT/home"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$ROOT/drake/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
## One thread per worker process, and raised limits: see build_dataset_job.sh's gvs_* case.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GVS_ARM_XLA_THREADS=1
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

cd "$REPO" || exit 2
RUNS=()
for RUN in "$ROOT"/results/gvs_pushrod9_o1/benchmark/sc_"$STAGE"_*/summary.json; do
    [ -f "$RUN" ] || { echo "no finished runs of stage $STAGE" >&2; exit 3; }
    if [ -f "$(dirname "$RUN")/on_arm.json" ]; then echo "have $(basename "$(dirname "$RUN")")"; else RUNS+=("$RUN"); fi
done
[ ${#RUNS[@]} -gt 0 ] || { echo "every run of stage $STAGE is checked"; exit 0; }
"$ROOT/venv/bin/python" -u scripts/marker_fk/check_on_arm.py "${RUNS[@]}" --jobs "${JOBS:-24}"
RC=$?
echo "checked ${#RUNS[@]} run(s) in $SECONDS s, exit $RC"
exit $RC
