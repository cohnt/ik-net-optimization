#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_flow_scan_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: train the short flows of one list on the recorded pairs, PER_GPU side by side on each GPU, and rank them by
# held-out loss (pick_flow_checkpoint.py). For small data only: every run must fit in minutes.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfkc DATASETS=$HOME/learned-ik-lfk BUNDLE=chain10000 LIST=cluster/marker_fk_flows_recorded.txt' \
#       bash cluster/submit_job.sh cluster/marker_fk_flow_scan_job.sh -g volta:2 -s 40 -q xeon-g6-volta -T 02:00:00 -J lfkc_flowscan
#
# LIST: `name train_ddp-arguments` per line. Runs go to $ROOT/results/train/<robot>_<name>; a resubmission skips finished ones.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
: "${BUNDLE:?set BUNDLE}" "${LIST:?set LIST}"
PER_GPU="${PER_GPU:-3}"
export HOME="${DATASETS:-$ROOT}/home"                # the recorded pairs, in ikflow's dataset cache; only read here
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 IS_SLURM=1 MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl" OMP_NUM_THREADS=3
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY="$ROOT/venv/bin/python"
cd "$REPO" || exit 2
ROBOT=$("$PY" -c 'import sys; from src.marker_fk.register import RegisterBundle; print(RegisterBundle(sys.argv[1])[1])' "models/marker_fk/$BUNDLE" | tail -n 1)
[ -f "$HOME/.cache/ikflow/datasets/$ROBOT/.DONE" ] || { echo "FATAL: no complete dataset of $ROBOT under $HOME" >&2; exit 4; }

export CUDA_MPS_PIPE_DIRECTORY="$TMPDIR/mps_pipe" CUDA_MPS_LOG_DIRECTORY="$TMPDIR/mps_log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d || { echo "the MPS daemon failed to start" >&2; exit 3; }
trap 'echo quit | nvidia-cuda-mps-control >/dev/null 2>&1; declare -F lik_cleanup >/dev/null && lik_cleanup' EXIT

one() {     # <gpu> <name> <args...>
    local gpu="$1" name="$2" dir; shift 2
    dir="$ROOT/results/train/${ROBOT}_$name"; mkdir -p "$dir/checkpoints"
    if [ -f "$dir/DONE" ]; then echo "have $name"; return 0; fi
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
        scripts/training/ikflow_entry.py train_ddp --robot_name="$ROBOT" --run_dir="$dir" --ckpt_path=auto \
        --num_nodes=1 --gpus_per_node=1 --disable_wandb "$@" > "$dir/train.log" 2>&1 \
        && echo OK > "$dir/DONE" && echo "done $name $(date +%H:%M:%S)" || echo "FAILED $name, see $dir/train.log"
}
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
mapfile -t LINES < <(grep -vE '^[[:space:]]*(#|$)' "$LIST")
SLOTS=$(( ${#GPUS[@]} * PER_GPU )); PIDS=()
echo "${#LINES[@]} flows, $SLOTS at once on GPUs ${GPUS[*]}"
for ((s = 0; s < SLOTS; s++)); do
    ( for ((i = s; i < ${#LINES[@]}; i += SLOTS)); do read -r -a W <<< "${LINES[$i]}"; one "${GPUS[$((s % ${#GPUS[@]}))]}" "${W[@]}"; done ) & PIDS+=($!)
done
wait "${PIDS[@]}"

echo "held-out loss, best checkpoint of each:"
for L in "${LINES[@]}"; do
    read -r -a W <<< "$L"; DIR="$ROOT/results/train/${ROBOT}_${W[0]}"
    [ -f "$DIR/DONE" ] || { echo "${W[0]} did not finish"; continue; }
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -u scripts/marker_fk/pick_flow_checkpoint.py "$DIR" --bundle "models/marker_fk/$BUNDLE" > "$DIR/pick.txt" 2>&1
    echo "RANK $(sed -n 's/^best: step \([0-9]*\), held-out NLL \(.*\)/\2 \1/p' "$DIR/pick.txt") ${W[*]}"
done | tee "$TMPDIR/rank.txt" | grep -v RANK
grep RANK "$TMPDIR/rank.txt" | sort -k2 -n | cut -c1-200
