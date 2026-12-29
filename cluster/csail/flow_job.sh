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
lik_need FLOW_BUNDLE FLOW_SOURCE FLOW_RUN FLOW_BATCH
lik_light_start
PY=("$LIGHT_PY")
RUN_DIR="$LIK_CS_ROOT/train/$FLOW_RUN"
DATA_DIR="${FLOW_DATA:+$LIK_ROOT/$FLOW_DATA}"; DATA_DIR="${DATA_DIR:-$LIK_CS_ROOT/marker_fk_data}"     # FLOW_DATA: in this staged root
. "$REPO/cluster/flow_one_gpu.sh" || exit 2
flow_one_gpu; RC=$?
[ $RC -ne 3 ] || lik_gpu_fault "torch cannot use the GPU"
exit $RC
