#!/bin/bash
# JOB PAYLOAD (CSAIL): train ONE flow of a marker-based forward model on ONE preemptible GPU (submit_flow.sh). The training
# itself, and every FLOW_* variable, is cluster/flow_one_gpu.sh; here are CSAIL's checks and disks. No image: training
# needs no Drake, so the job builds its own pinned environment on the node's disk (cluster/light_env.sh).
#
# Checkpoints go to $LIK_CS_ROOT/train/$FLOW_RUN; a preempted job is requeued under the same id and goes on from the last one.
set -uo pipefail
# Slurm runs a COPY of this script from its spool directory, so BASH_SOURCE says nothing about the tree: use the root.
HERE="${LIK_ROOT:?LIK_ROOT unset}/repo/cluster/csail"
. "$HERE/job_lib.sh" || exit 2
lik_need LIK_ROOT LIK_CS_ROOT EXPECT_MANIFEST_SHA EXPECT_GPU FLOW_BUNDLE FLOW_SOURCE FLOW_RUN FLOW_BATCH
REPO="$LIK_ROOT/repo"; ATTEMPT="${SLURM_RESTART_COUNT:-0}"; JOBTAG="${SLURM_JOB_ID:-nojob}"
IMAGE="none (light environment)"; IMAGE_SHA256=none
LOGD="$LIK_ROOT/logs/$JOBTAG"; mkdir -p "$LOGD"
export TMPDIR="${LIK_TMP_BASE:-/tmp}/lik_${JOBTAG}_a${ATTEMPT}"; mkdir -p -m 700 "$TMPDIR"
trap 'declare -F lik_cleanup >/dev/null && lik_cleanup; rm -rf "$TMPDIR"' EXIT
. "$REPO/cluster/verify_staged_tree.sh" || exit 1
lik_job_check "$REPO"
lik_machine_record
FREE=$(df --output=avail -BG "$TMPDIR" | tail -1 | tr -dc 0-9)      # the environment is about 8 GB, the dataset 2
[ "$FREE" -ge "${LIK_TMP_NEED_GB:-15}" ] || { echo "only $FREE GB free on $(hostname):$TMPDIR; resubmit with EXCLUDE_NODES=$(hostname -s)"; exit 6; }
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1) || lik_gpu_fault "nvidia-smi failed"
[[ "$NAME" =~ $EXPECT_GPU ]] || { echo "STOP: this job's GPU is '$NAME', not $EXPECT_GPU"; exit 1; }
LIK_HARDWARE_LINE="$(date -Is) job $JOBTAG attempt $ATTEMPT on $(hostname): $NAME, $(lscpu | sed -n 's/^Model name: *//p' | head -1)"

. "$REPO/cluster/light_env.sh" || exit 2
light_env "$TMPDIR/env" || exit 7
echo "environment ready after $SECONDS s"
PY=("$LIGHT_PY")
RUN_DIR="$LIK_CS_ROOT/train/$FLOW_RUN"; DATA_DIR="$LIK_CS_ROOT/marker_fk_data"
. "$REPO/cluster/flow_one_gpu.sh" || exit 2
flow_one_gpu; RC=$?
[ $RC -ne 3 ] || lik_gpu_fault "torch cannot use the GPU"
exit $RC
