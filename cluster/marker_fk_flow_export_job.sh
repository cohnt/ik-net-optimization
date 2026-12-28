#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_flow_export_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: export one checkpoint of a forward-model bundle's flow as pickle-free weights, where a benchmark finds them:
# $ROOT/repo/models/<robot>/<robot>__n6__step<N>.npz with its .arch.json (which names the bundle).
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfkc BUNDLE=chain10000 SOURCE=recording RUN_DIR=$HOME/learned-ik-lfk/results/train/<run> STEP=best' \
#       bash cluster/submit_job.sh cluster/marker_fk_flow_export_job.sh -s 8 -q xeon-p8 -T 01:00:00 -J lfkc_export
#
# Env: BUNDLE, SOURCE (network | recording), RUN_DIR (the training run, in any tree), STEP: a step, `last` for the newest numbered
# checkpoint, or `best` for the lowest held-out loss (pick_flow_checkpoint.py; the rule for the recorded pairs, which overfit).
# DATASETS: the tree whose dataset cache holds the held-out pairs (`best` only). AS: another last part of the file's name than step<N>;
# it must start with `step`, or the next staging deletes the file (verify_staged_tree.sh, LIK_STAGE_PROTECT).
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
: "${BUNDLE:?set BUNDLE}" "${SOURCE:?set SOURCE, network or recording}" "${RUN_DIR:?set RUN_DIR}" "${STEP:?set STEP}"
[ -d "$RUN_DIR/checkpoints" ] || { echo "FATAL: no checkpoints under $RUN_DIR" >&2; exit 2; }

export HOME="${DATASETS:-$ROOT}/home"                # ikflow's dataset cache; only read here
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl" CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY="$ROOT/venv/bin/python"
cd "$REPO" || exit 2
## The libraries print on import, so the robot's name is the last line.
ROBOT=$("$PY" -c 'import sys; from src.marker_fk.register import RegisterBundle; print(RegisterBundle(sys.argv[1])[sys.argv[2] == "recording"])' \
    "models/marker_fk/$BUNDLE" "$SOURCE" | tail -n 1)
[ -n "$ROBOT" ] || { echo "FATAL: $BUNDLE does not register" >&2; exit 2; }

case "$STEP" in
    best) "$PY" -u scripts/marker_fk/pick_flow_checkpoint.py "$RUN_DIR" --bundle "models/marker_fk/$BUNDLE" | tee "$TMPDIR/pick.txt"
          STEP=$(sed -n 's/^best: step \([0-9]*\),.*/\1/p' "$TMPDIR/pick.txt") ;;
    last) STEP=$(ls "$RUN_DIR"/checkpoints/ikflow-checkpoint-step=*.ckpt | sed 's/.*step=\([0-9]*\)\.ckpt/\1/' | sort -n | tail -1) ;;
esac
[[ "$STEP" =~ ^[0-9]+$ ]] || { echo "FATAL: no step to export (got '$STEP')" >&2; exit 3; }
AS="${AS:-step$STEP}"; case "$AS" in step*) ;; *) echo "FATAL: AS must start with step, not '$AS'" >&2; exit 3 ;; esac
OUT="models/$ROBOT/${ROBOT}__n6__$AS"
if [ -f "$OUT.npz" ]; then
    ## A name without a step could hide an older flow: its sidecar must name this checkpoint.
    [ "$AS" = "step$STEP" ] || grep -qF "$RUN_DIR/checkpoints/ikflow-checkpoint-step=$STEP.ckpt" "$OUT.arch.json" \
        || { echo "FATAL: $OUT.npz was exported from another checkpoint than $RUN_DIR step $STEP" >&2; exit 4; }
    echo "have $OUT.npz"
else
    mkdir -p "models/$ROBOT"
    "$PY" -u scripts/training/export_ckpt_to_pkl.py "$RUN_DIR/checkpoints/ikflow-checkpoint-step=$STEP.ckpt" "$TMPDIR/$(basename "$OUT").pkl" --robot_name="$ROBOT" \
        && "$PY" -u scripts/training/convert_pkl_to_npz.py "$TMPDIR/$(basename "$OUT").pkl" \
        && cp "$TMPDIR/$(basename "$OUT").arch.json" "$OUT.arch.json" && cp "$TMPDIR/$(basename "$OUT").npz" "$OUT.npz.tmp" && mv "$OUT.npz.tmp" "$OUT.npz" \
        || { echo "FATAL: the export failed" >&2; exit 4; }
fi
sha256sum "$OUT.npz" "$OUT.arch.json"
echo "EXPORTED $OUT.npz"
