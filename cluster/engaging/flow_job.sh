#!/bin/bash
# sbatch payload: train ONE flow of a marker-based forward model on ONE GPU (cluster/engaging/submit.sh flow).
#
# The SuperCloud recipe takes 2048 samples per optimizer step from 8 V100s; here one GPU takes them all, so the steps,
# the learning-rate schedule and the samples seen are the same. Nothing here is timed against another cluster.
#
# The dataset is drawn afresh at every start into the job's own /tmp: it is seeded, takes a minute or two on a GPU, and
# stays off the shared disks. Checkpoints (300 MB each) are kept on scratch, ~/orcd/scratch/lik-engaging/train/$FLOW_RUN,
# so a preempted, requeued or resubmitted job goes on from last.ckpt (--ckpt_path=auto). Two jobs on one FLOW_RUN would
# race its checkpoints: submit.sh refuses the second.
#
# Env (set by submit.sh): LIK_CROOT EXPECT_MANIFEST_SHA EXPECT_SIF_SHA LIK_EXPECT_GPU, and
#   FLOW_BUNDLE  a name under models/marker_fk        FLOW_SOURCE  network | recording
#   FLOW_RUN     names the run                        FLOW_BATCH   samples per step
#   FLOW_ROWS    training rows (network)              FLOW_DATA    the recordings, relative to ~ (recording)
#   FLOW_ARGS    more train_ddp arguments             FLOW_STEP    the step to export at the end; empty: no export
case "${LIK_CROOT:?LIK_CROOT unset}" in /*) ;; *) LIK_CROOT="$HOME/$LIK_CROOT" ;; esac; export LIK_CROOT
source "$LIK_CROOT/repo/cluster/engaging/job_lib.sh" || exit 2
eg_job_init
: "${FLOW_BUNDLE:?}" "${FLOW_SOURCE:?}" "${FLOW_RUN:?}" "${FLOW_BATCH:?}"
PY="$REPO/cluster/engaging/py_in_image.sh"
BUNDLE="$REPO/models/marker_fk/$FLOW_BUNDLE"
## Scratch is a symlink out of home, so the image needs its real path bound beside the tree's.
SCRATCH="$(readlink -f "$HOME/orcd/scratch")"
[ -d "$SCRATCH" ] || { echo "no scratch at ~/orcd/scratch" >&2; exit 2; }
RUN_DIR="$SCRATCH/lik-engaging/train/$FLOW_RUN"; export LIK_BIND="$LIK_BIND,$SCRATCH"
case "$FLOW_SOURCE" in
    network)   DRAW=(--training-set-size "${FLOW_ROWS:-25000000}") ;;
    recording) DRAW=(--data "$HOME/${FLOW_DATA:?FLOW_DATA unset}") ;;
    *) echo "FLOW_SOURCE='$FLOW_SOURCE' is not network or recording" >&2; exit 2 ;;
esac
if [ -f "$RUN_DIR/DONE" ]; then echo "$FLOW_RUN is already trained: $(cat "$RUN_DIR/DONE")"; exit 0; fi
mkdir -p "$RUN_DIR/checkpoints"
echo "$LIK_HARDWARE_LINE" >> "$RUN_DIR/hardware.log"

export HOME="$TMPDIR/home"; mkdir -p "$HOME/.cache"         # ikflow's datasets live under ~/.cache/ikflow
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 IS_SLURM=1 MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl" OMP_NUM_THREADS=4
cd "$REPO" || exit 2
"$PY" -c 'import sys, torch; print("torch", torch.__version__, torch.cuda.get_device_name(0)); torch.ones(9, device="cuda").sum().item()' \
    || { echo "GPU FAULT on $(hostname)" >&2; exit 3; }
## The libraries print on import, so the robot's name is the last line.
ROBOT=$("$PY" -c 'import sys; from src.marker_fk.register import RegisterBundle; print(RegisterBundle(sys.argv[1])[sys.argv[2] == "recording"])' \
    "$BUNDLE" "$FLOW_SOURCE" | tail -n 1)
[ -n "$ROBOT" ] || { echo "$BUNDLE does not register" >&2; exit 2; }
echo "flow: robot=$ROBOT run=$FLOW_RUN batch=$FLOW_BATCH source=$FLOW_SOURCE args='${FLOW_ARGS:-}' $(date -Is)"
"$PY" -u scripts/marker_fk/build_flow_dataset.py --bundle "$BUNDLE" --source "$FLOW_SOURCE" "${DRAW[@]}" || exit 4
echo "flow: dataset ready $(date -Is)"

# shellcheck disable=SC2086  # FLOW_ARGS is a list of words
"$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
    scripts/training/ikflow_entry.py train_ddp --robot_name="$ROBOT" --run_dir="$RUN_DIR" --ckpt_path=auto \
    --num_nodes=1 --gpus_per_node=1 --batch_size="$FLOW_BATCH" --disable_wandb ${FLOW_ARGS:-}
RC=$?
echo "flow: training rc=$RC $(date -Is)"
[ $RC -eq 0 ] || exit $RC

## The weights leave the cluster as .npz with their sidecar, never as a pickle.
if [ -n "${FLOW_STEP:-}" ]; then
    OUT="$RUN_DIR/export/${ROBOT}__${FLOW_RUN##*_}__step${FLOW_STEP}"
    mkdir -p "$RUN_DIR/export"
    "$PY" -u scripts/training/export_ckpt_to_pkl.py "$RUN_DIR/checkpoints/ikflow-checkpoint-step=${FLOW_STEP}.ckpt" \
        "$OUT.pkl" --robot_name="$ROBOT" && "$PY" -u scripts/training/convert_pkl_to_npz.py "$OUT.pkl" || exit 5
    ls -la "$RUN_DIR/export"
fi
echo "OK $(date -Is)" > "$RUN_DIR/DONE"
