#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_walk_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: simulate one recording made in motion (scripts/marker_fk/make_walk.py). CPU only, one node, about 15 min for 1.8 million samples.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfkg NAME=faces BOUNDARY=0.5 TEST=$HOME/learned-ik-lfk/results/marker_fk/data/test.npz' \
#       SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 48 -t 02:00:00 -J lfkg_walk -o lfkg_walk.log-%j" bash cluster/submit_job.sh cluster/marker_fk_walk_job.sh
#
# Output: $ROOT/results/marker_fk/walks/$NAME; meta.json is written last and marks a finished recording.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
: "${NAME:?set NAME, the recording}" "${TEST:?set TEST, the test.npz to measure against}"

export HOME="$ROOT/home"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
## One thread per worker process, and raised limits: see build_dataset_job.sh's gvs_* case.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GVS_ARM_XLA_THREADS=1
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

cd "$REPO" || exit 2
"$ROOT/venv/bin/python" -u scripts/marker_fk/make_walk.py --out "$ROOT/results/marker_fk/walks/$NAME" --length "${LENGTH:-90000}" --poses "${POSES:-0}" --wait "${WAIT:-0}" \
    --boundary "${BOUNDARY:-0}" ${EVENLY:+--evenly} --lag "${LAG:-0}" ${JUDGED:+--judged ${JUDGED//,/ }} --force-error "${FORCE_ERROR:-0}" --error-length "${ERROR_LENGTH:-0}" --step "${STEP:-0.05}" --seed "${SEED:-0}" --test "$TEST"
RC=$?
[ $RC -eq 0 ] && ls -la "$ROOT/results/marker_fk/walks/$NAME"
exit $RC
