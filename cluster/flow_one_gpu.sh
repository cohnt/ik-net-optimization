#!/bin/bash
# Train ONE flow of a marker-based forward model on this job's ONE GPU: dataset, training, export. Sourced by the
# cluster-specific payloads (cluster/engaging/flow_job.sh, cluster/csail/flow_job.sh) after their own checks.
#
# The SuperCloud recipe takes 2048 samples per optimizer step from several V100s; here one GPU takes them all, so the
# steps, the learning-rate schedule and the samples seen are the same.
#
# The dataset is drawn afresh at every start into the job's own directory: it is seeded, takes minutes, and stays off the
# shared disks. Checkpoints (300 MB each) are kept in RUN_DIR, so a preempted, requeued or resubmitted job goes on from
# last.ckpt (--ckpt_path=auto).
#
# Needs from the payload: REPO, RUN_DIR (persistent), TMPDIR (private, node-local), PY (array: the python command), DATA_DIR
# (the recordings; FLOW_SOURCE=recording only), LIK_HARDWARE_LINE. From the submitter:
#   FLOW_BUNDLE  a name under models/marker_fk        FLOW_SOURCE  network | recording
#   FLOW_RUN     names the run                        FLOW_BATCH   samples per step
#   FLOW_ROWS    training rows (network)              FLOW_STEP    the step to export at the end; empty: no export; `best`: a
#                small recording overfits, so the checkpoint with the best held-out loss, as stepbest, and the others are deleted
#   FLOW_ARGS    more train_ddp arguments, separated by commas
flow_one_gpu() {
    local bundle="$REPO/models/marker_fk/$FLOW_BUNDLE" draw robot rc out args step
    if [ -f "$RUN_DIR/DONE" ]; then echo "$FLOW_RUN is already trained: $(cat "$RUN_DIR/DONE")"; return 0; fi
    case "$FLOW_SOURCE" in
        network)   draw=(--training-set-size "${FLOW_ROWS:-25000000}") ;;
        recording) draw=(--data "${DATA_DIR:?DATA_DIR unset}") ;;
        *) echo "FLOW_SOURCE='$FLOW_SOURCE' is not network or recording" >&2; return 2 ;;
    esac
    mkdir -p "$RUN_DIR/checkpoints"
    echo "${LIK_HARDWARE_LINE:-}" >> "$RUN_DIR/hardware.log"
    export HOME="$TMPDIR/home"; mkdir -p "$HOME/.cache"         # ikflow's datasets live under ~/.cache/ikflow
    export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 IS_SLURM=1 MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl" OMP_NUM_THREADS=4
    cd "$REPO" || return 2
    "${PY[@]}" -c 'import torch; print("torch", torch.__version__, torch.cuda.get_device_name(0)); torch.ones(9, device="cuda").sum().item()' \
        || { echo "GPU FAULT on $(hostname)" >&2; return 3; }
    ## The libraries print on import, so the robot's name is the last line.
    robot=$("${PY[@]}" -c 'import sys; from src.marker_fk.register import RegisterBundle; print(RegisterBundle(sys.argv[1])[sys.argv[2] == "recording"])' \
        "$bundle" "$FLOW_SOURCE" | tail -n 1)
    [ -n "$robot" ] || { echo "$bundle does not register" >&2; return 2; }
    args="${FLOW_ARGS:-}"; args="${args//,/ }"
    echo "flow: robot=$robot run=$FLOW_RUN batch=$FLOW_BATCH source=$FLOW_SOURCE args='$args' $(date -Is)"
    "${PY[@]}" -u scripts/marker_fk/build_flow_dataset.py --bundle "$bundle" --source "$FLOW_SOURCE" "${draw[@]}" || return 4
    echo "flow: dataset ready $(date -Is)"

    # shellcheck disable=SC2086  # args is a list of words
    "${PY[@]}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
        scripts/training/ikflow_entry.py train_ddp --robot_name="$robot" --run_dir="$RUN_DIR" --ckpt_path=auto \
        --num_nodes=1 --gpus_per_node=1 --batch_size="$FLOW_BATCH" --disable_wandb $args
    rc=$?
    echo "flow: training rc=$rc $(date -Is)"
    [ $rc -eq 0 ] || return $rc

    ## The weights leave the cluster as .npz with their sidecar, never as a pickle.
    if [ -n "${FLOW_STEP:-}" ]; then
        out="$RUN_DIR/export/${robot}__${FLOW_RUN##*_}__step${FLOW_STEP}"
        mkdir -p "$RUN_DIR/export"
        step="$FLOW_STEP"
        if [ "$FLOW_STEP" = best ]; then
            "${PY[@]}" -u scripts/marker_fk/pick_flow_checkpoint.py "$RUN_DIR" --bundle "$bundle" > "$RUN_DIR/pick.txt" 2>&1
            step=$(sed -n 's/^best: step \([0-9]*\),.*/\1/p' "$RUN_DIR/pick.txt")
            [ -n "$step" ] || { echo "no best checkpoint: $(tail -n 3 "$RUN_DIR/pick.txt")" >&2; return 5; }
            grep '^best:' "$RUN_DIR/pick.txt"
        fi
        "${PY[@]}" -u scripts/training/export_ckpt_to_pkl.py "$RUN_DIR/checkpoints/ikflow-checkpoint-step=${step}.ckpt" \
            "$out.pkl" --robot_name="$robot" && "${PY[@]}" -u scripts/training/convert_pkl_to_npz.py "$out.pkl" || return 5
        [ "$FLOW_STEP" != best ] || find "$RUN_DIR/checkpoints" -name '*.ckpt' ! -name "ikflow-checkpoint-step=$step.ckpt" -delete
        ls -la "$RUN_DIR/export"
    fi
    echo "OK $(date -Is)" > "$RUN_DIR/DONE"
}
