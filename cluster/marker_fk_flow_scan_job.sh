#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_flow_scan_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: train the short flows of one list on the recorded pairs, PER_GPU side by side on each GPU, and rank them by
# held-out loss (pick_flow_checkpoint.py). For small data only: every run must fit in minutes.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfkc BUNDLE=chain3k LIST=cluster/marker_fk_flows_recorded.txt EXPORT=1
#       DATA=$HOME/learned-ik-lfk/results/marker_fk/data REPEATS=chain3k_r1,chain3k_r2' \
#       bash cluster/submit_job.sh cluster/marker_fk_flow_scan_job.sh -g volta:2 -s 40 -q xeon-g6-volta -T 02:00:00 -J lfkc_flowscan
#
# LIST: `name train_ddp-arguments` per line. Runs go to $ROOT/results/train/<robot>_<name>; a resubmission skips finished ones.
# STEPS: a whole number that multiplies every step count of the list (more recorded pairs overfit later). A run trained here
# keeps its best checkpoint only: a wide network's twenty take 6 GB.
# REPEATS: bundles fitted to other recordings of the same size, comma-separated. Each gets the winning recipe alone, and its
# checkpoint is chosen on its own held-out pairs. With a single recipe there is nothing to win: all bundles train at once.
# DATA: the recording, or a directory of several, to build a bundle's pairs from where the dataset cache (DATASETS, default this tree) lacks them.
# EXPORT=1: each bundle's best checkpoint becomes models/<robot>/<robot>__n6__stepbest.npz here (its sidecar has the step), so
# that run lists can name it beforehand. The job fails unless every bundle got one.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
: "${BUNDLE:?set BUNDLE}" "${LIST:?set LIST}"
PER_GPU="${PER_GPU:-3}" DATA="${DATA:-}" EXPORT="${EXPORT:-0}" STEPS="${STEPS:-1}"
[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: STEPS must be a whole number, not '$STEPS'" >&2; exit 2; }
IFS=, read -r -a REPEATED <<< "${REPEATS:-}"
export HOME="${DATASETS:-$ROOT}/home"                # the recorded pairs, in ikflow's dataset cache
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 IS_SLURM=1 MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl" OMP_NUM_THREADS=3
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY="$ROOT/venv/bin/python"
cd "$REPO" || exit 2
mkdir -p "$HOME/.cache/ikflow/datasets"

declare -A ROBOT
for B in "$BUNDLE" ${REPEATED[@]+"${REPEATED[@]}"}; do
    ROBOT[$B]=$("$PY" -c 'import sys; from src.marker_fk.register import RegisterBundle; print(RegisterBundle(sys.argv[1])[1])' "models/marker_fk/$B" | tail -n 1)
    [ -n "${ROBOT[$B]}" ] || { echo "FATAL: $B does not register" >&2; exit 2; }
    PAIRS="$HOME/.cache/ikflow/datasets/${ROBOT[$B]}"
    [ -f "$PAIRS/.DONE" ] && continue
    [ -n "$DATA" ] || { echo "FATAL: no complete dataset of ${ROBOT[$B]} under $HOME, and no DATA to build it from" >&2; exit 4; }
    CUDA_VISIBLE_DEVICES="" "$PY" -u scripts/marker_fk/build_flow_dataset.py --bundle "models/marker_fk/$B" --source recording --data "$DATA" \
        | grep -E "^wrote" && echo "recording=$DATA $(date -Is)" > "$PAIRS/.DONE" || { echo "FATAL: the pairs of $B were not built" >&2; exit 4; }
done

export CUDA_MPS_PIPE_DIRECTORY="$TMPDIR/mps_pipe" CUDA_MPS_LOG_DIRECTORY="$TMPDIR/mps_log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d || { echo "the MPS daemon failed to start" >&2; exit 3; }
trap 'echo quit | nvidia-cuda-mps-control >/dev/null 2>&1; declare -F lik_cleanup >/dev/null && lik_cleanup' EXIT

one() {     # <gpu> <bundle> <name> <args...>
    local gpu="$1" robot="${ROBOT[$2]}" name="$3" dir; shift 3
    dir="$ROOT/results/train/${robot}_$name"; mkdir -p "$dir/checkpoints"
    if [ -f "$dir/DONE" ]; then echo "have $robot $name"; return 0; fi
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
        scripts/training/ikflow_entry.py train_ddp --robot_name="$robot" --run_dir="$dir" --ckpt_path=auto \
        --num_nodes=1 --gpus_per_node=1 --disable_wandb "$@" > "$dir/train.log" 2>&1 \
        && echo OK > "$dir/DONE" && : > "$TMPDIR/trained.${robot}_$name" && echo "done $robot $name $(date +%H:%M:%S)" \
        || echo "FAILED $robot $name, see $dir/train.log"
}
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
SLOTS=$(( ${#GPUS[@]} * PER_GPU ))
train() {   # stdin: `<bundle> <name> <args>` per line; SLOTS of them at once
    local -a LINES W PIDS=(); local s i
    mapfile -t LINES
    echo "${#LINES[@]} flows, $SLOTS at once on GPUs ${GPUS[*]}"
    for ((s = 0; s < SLOTS; s++)); do
        ( for ((i = s; i < ${#LINES[@]}; i += SLOTS)); do read -r -a W <<< "${LINES[$i]}"; one "${GPUS[$((s % ${#GPUS[@]}))]}" "${W[@]}"; done ) & PIDS+=($!)
    done
    wait "${PIDS[@]}"
}
pick() {    # <bundle> <name>: `<held-out loss> <step>` of the run's best checkpoint; what else this job saved for it goes
    local run="${ROBOT[$1]}_$2" best; local dir="$ROOT/results/train/$run"
    [ -f "$dir/DONE" ] || { echo "$1 $2 did not finish" >&2; return 1; }
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -u scripts/marker_fk/pick_flow_checkpoint.py "$dir" --bundle "models/marker_fk/$1" > "$dir/pick.txt" 2>&1
    best=$(sed -n 's/^best: step \([0-9]*\), held-out NLL \(.*\)/\2 \1/p' "$dir/pick.txt")
    [ -n "$best" ] || { echo "$1 $2: no best checkpoint, see $dir/pick.txt" >&2; return 1; }
    if [ -f "$TMPDIR/trained.$run" ]; then
        ## At either end the real optimum may lie outside what was saved: the list's steps do not suit this recording, and neither does its ranking.
        sed -n 's/^ *\([0-9][0-9]*\)  .*/\1/p' "$dir/pick.txt" > "$TMPDIR/steps.txt"
        [ "$(head -n 1 "$TMPDIR/steps.txt")" != "${best##* }" ] || echo "NOTE: $1 $2 is best at its first checkpoint" >&2
        [ "$(tail -n 1 "$TMPDIR/steps.txt")" != "${best##* }" ] || echo "NOTE: $1 $2 is best at its last step" >&2
        cp "$dir/pick.txt" "$dir/pick_all_steps.txt"
        find "$dir/checkpoints" -name '*.ckpt' ! -name "ikflow-checkpoint-step=${best##* }.ckpt" -delete
    fi
    echo "$best"
}
export_best() {     # <bundle> <name> <step>
    LEARNED_IK_ROOT="$ROOT" BUNDLE="$1" SOURCE=recording STEP="$3" AS=stepbest RUN_DIR="$ROOT/results/train/${ROBOT[$1]}_$2" \
        DATASETS="${DATASETS:-$ROOT}" bash cluster/marker_fk_flow_export_job.sh > "$TMPDIR/export.txt" 2>&1 \
        && grep -E "EXPORTED|npz$" "$TMPDIR/export.txt" || { tail -n 20 "$TMPDIR/export.txt" >&2; echo "FATAL: the export of $1 failed" >&2; return 1; }
}

awk -v by="$STEPS" '!/^[[:space:]]*(#|$)/ { for (i = 2; i <= NF; i++) if ($i ~ /^--(max_steps|checkpoint_every|eval_every)=/) { split($i, a, "="); $i = a[1] "=" a[2] * by } print }' \
    "$LIST" > "$TMPDIR/recipes.txt"
sed "s/^/$BUNDLE /" "$TMPDIR/recipes.txt" > "$TMPDIR/scan.txt"
if [ "$(wc -l < "$TMPDIR/recipes.txt")" -eq 1 ]; then
    for B in ${REPEATED[@]+"${REPEATED[@]}"}; do sed "s/^/$B /" "$TMPDIR/recipes.txt"; done >> "$TMPDIR/scan.txt"
fi
train < "$TMPDIR/scan.txt"

echo "held-out loss, best checkpoint of each:"
while read -r -a W <&3; do
    BEST=$(pick "$BUNDLE" "${W[0]}") && echo "RANK $BEST ${W[*]}"
done 3< "$TMPDIR/recipes.txt" > "$TMPDIR/rank.txt"
sort -k2 -n "$TMPDIR/rank.txt" | cut -c1-200
## A recipe that crashed is no reason to stop, but whoever reads the winner must know what it was chosen from.
echo "RANKED $(wc -l < "$TMPDIR/rank.txt") of $(wc -l < "$TMPDIR/recipes.txt") recipes"
read -r _ _ STEP NAME ARGS <<< "$(sort -k2 -n "$TMPDIR/rank.txt" | head -n 1)"
[ -n "$NAME" ] || { echo "FATAL: no flow of $BUNDLE finished" >&2; exit 5; }
echo "WINNER on $BUNDLE: $NAME, step $STEP"

RC=0
[ "$EXPORT" = 0 ] || export_best "$BUNDLE" "$NAME" "$STEP" || RC=6
if [ ${#REPEATED[@]} -gt 0 ]; then
    for B in "${REPEATED[@]}"; do echo "$B $NAME $ARGS"; done > "$TMPDIR/repeats.txt"
    train < "$TMPDIR/repeats.txt"
    for B in "${REPEATED[@]}"; do
        BEST=$(pick "$B" "$NAME") || { RC=6; continue; }
        echo "REPEAT $B $NAME: held-out loss ${BEST% *}, step ${BEST##* }"
        [ "$EXPORT" = 0 ] || export_best "$B" "$NAME" "${BEST##* }" || RC=6
    done
fi
exit $RC
