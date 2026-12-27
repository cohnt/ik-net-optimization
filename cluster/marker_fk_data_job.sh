#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_data_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: simulate the marker-based forward model's recordings (scripts/marker_fk/make_data.py).
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
# Submit (from ~/learned-ik/repo on the login node) -- CPU partition, one node:
#   LLsub ./cluster/marker_fk_data_job.sh -s 48 -q xeon-p8 -T 12:00:00 -J lik_mfkdata
#
# Output: $ROOT/results/marker_fk/data; meta.json is written last and marks a finished run.
# The script refuses a directory that already has one (MARKER_FK_OUT picks another).
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)

export HOME="$ROOT/home"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
## One thread per worker process, and raised limits: see build_dataset_job.sh's gvs_* case.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GVS_ARM_XLA_THREADS=1
ulimit -u "$(ulimit -Hu)" 2>/dev/null || true
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

PY="$ROOT/venv/bin/python"
OUT="${MARKER_FK_OUT:-$ROOT/results/marker_fk/data}"
read -r -a FORCE_ERRORS <<< "${MARKER_FK_FORCE_ERRORS:-0 0.5}"
WORKERS=()
[ -n "${MARKER_FK_WORKERS:-}" ] && WORKERS=(--workers "$MARKER_FK_WORKERS")

echo "process limit $(ulimit -u), open files $(ulimit -n), CPUs in cpuset $(taskset -cp $$ | cut -d: -f2)"
grep MemTotal /proc/meminfo
"$PY" -u "$REPO/scripts/marker_fk/make_data.py" --out "$OUT" \
    --train "${MARKER_FK_TRAIN:-1000000}" --test "${MARKER_FK_TEST:-20000}" \
    --force-errors "${FORCE_ERRORS[@]}" --seed "${MARKER_FK_SEED:-0}" \
    --batch "${MARKER_FK_BATCH:-512}" --worker-timeout "${MARKER_FK_WORKER_TIMEOUT:-39600}" \
    "${WORKERS[@]+"${WORKERS[@]}"}"
RC=$?
[ $RC -eq 0 ] && du -sh "$OUT" && ls -la "$OUT"
exit $RC
