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
# Env: FITS (list file), DATA (recordings), OUT (bundles), PER_GPU. A resubmission resumes: finished
# fits are skipped. The recordings must already be in DATA.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
FITS="${FITS:-$REPO/cluster/marker_fk_fits_curve.txt}"
DATA="${DATA:-$ROOT/results/marker_fk/data}"
OUT="${OUT:-$ROOT/results/marker_fk/fits}"
PER_GPU="${PER_GPU:-4}"

export HOME="$ROOT/home"
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

PY="$ROOT/venv/bin/python"

echo "fits=$FITS data=$DATA out=$OUT per_gpu=$PER_GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "(no GPU visible)"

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
