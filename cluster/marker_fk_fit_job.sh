#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_fit_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: fit the marker-based forward networks of one fit list on one GPU node.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   bash cluster/submit_job.sh cluster/marker_fk_fit_job.sh -g volta:2 -s 40 -q xeon-g6-volta -T 06:00:00 -J lik_mfkfit
#
# Env: FITS (list file), DATA (recordings), OUT (bundles), PER_GPU, MPS. A resubmission resumes: finished
# fits are skipped. The recordings must already be in DATA. MPS=1 (the default) lets the fits of one GPU
# run side by side instead of taking turns; nothing here is timed against anything else.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
FITS="${FITS:-$REPO/cluster/marker_fk_fits_curve.txt}"
DATA="${DATA:-$ROOT/results/marker_fk/data}"
OUT="${OUT:-$ROOT/results/marker_fk/fits}"
PER_GPU="${PER_GPU:-8}"

export HOME="$ROOT/home"
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export TMPDIR="${TMPDIR:-/tmp}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

PY="$ROOT/venv/bin/python"

echo "fits=$FITS data=$DATA out=$OUT per_gpu=$PER_GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "(no GPU visible)"

if [ "${MPS:-1}" = 1 ]; then                 # as cluster/run_items.sh starts it
    export CUDA_MPS_PIPE_DIRECTORY="$TMPDIR/mps_pipe" CUDA_MPS_LOG_DIRECTORY="$TMPDIR/mps_log"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d || { echo "the MPS daemon failed to start" >&2; exit 3; }
    trap 'echo quit | nvidia-cuda-mps-control >/dev/null 2>&1; declare -F lik_cleanup >/dev/null && lik_cleanup' EXIT
    echo "MPS daemon started over [${CUDA_VISIBLE_DEVICES:-all}]"
fi

cd "$REPO" || exit 2
"$PY" -u scripts/marker_fk/run_fits.py "$FITS" --data "$DATA" --out-root "$OUT" --per-gpu "$PER_GPU"
RC=$?

## A recipe list is read by validation loss only, so its log never shows test errors.
MODE=()
case "$(basename "$FITS")" in *recipe*) MODE=(--recipes) ;; esac
if [ $RC -eq 0 ]; then
    "$PY" scripts/marker_fk/report_fits.py "$OUT" "${MODE[@]+"${MODE[@]}"}"
else
    echo "FAILED rc=$RC -- see the logs in $OUT" >&2
fi
exit $RC
