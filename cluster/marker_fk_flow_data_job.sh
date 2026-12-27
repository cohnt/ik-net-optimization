#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_flow_data_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: build one IKFlow dataset of a forward-model bundle's robot into the persistent fake HOME.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV="BUNDLE=n10000 SOURCE=network" \
#       bash cluster/submit_job.sh cluster/marker_fk_flow_data_job.sh -g volta:1 -s 20 -q xeon-g6-volta -T 02:00:00 -J lik_mfkdata
#
# Env: BUNDLE (a directory, or a name under models/marker_fk), SOURCE (network | recording), DATA (the
# recordings, SOURCE=recording only), DATASET_SIZE and DATASET_SEED (SOURCE=network only).
# Writes a .DONE sentinel next to the dataset, which train_flow.sh requires.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
BUNDLE="${BUNDLE:?set BUNDLE, e.g. n10000}"
SOURCE="${SOURCE:?set SOURCE, network or recording}"
DATA="${DATA:-$ROOT/results/marker_fk/data}"
SIZE="${DATASET_SIZE:-25000000}"
SEED="${DATASET_SEED:-0}"
[ -d "$BUNDLE" ] || BUNDLE="$REPO/models/marker_fk/$BUNDLE"

export HOME="$ROOT/home"
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

PY="$ROOT/venv/bin/python"
cd "$REPO" || exit 2

case "$SOURCE" in
    network)   ARGS=(--training-set-size "$SIZE" --seed "$SEED"); NOTE="size=$SIZE seed=$SEED" ;;
    recording) ARGS=(--data "$DATA"); NOTE="recording=$DATA" ;;
    *) echo "FATAL: SOURCE must be network or recording, not '$SOURCE'" >&2; exit 2 ;;
esac
## The robot's name carries the bundle's sha; the libraries print on import, so take the last line.
ROBOT=$("$PY" -c 'import sys; from src.marker_fk.register import RegisterBundle; print(RegisterBundle(sys.argv[1])[sys.argv[2] == "recording"])' "$BUNDLE" "$SOURCE" | tail -n 1) || exit 2
OUT="$ROOT/home/.cache/ikflow/datasets/$ROBOT"
echo "building $ROBOT dataset: bundle=$BUNDLE $NOTE -> $OUT"
rm -f "$OUT/.DONE"              # a rebuild that dies must not leave the old sentinel on half-written files

"$PY" -u scripts/marker_fk/build_flow_dataset.py --bundle "$BUNDLE" --source "$SOURCE" "${ARGS[@]}"
RC=$?

if [ $RC -eq 0 ] && [ -d "$OUT" ]; then
    du -sh "$OUT"
    ls -la "$OUT"
    echo "$NOTE $(date -Is)" > "$OUT/.DONE"
fi
exit $RC
