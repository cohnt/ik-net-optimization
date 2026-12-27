#!/bin/bash
# sbatch payload: train ONE flow of a marker-based forward model on ONE GPU (cluster/engaging/submit.sh flow). The training
# itself, and every FLOW_* variable, is cluster/flow_one_gpu.sh; here are Engaging's checks and disks. No image: training
# needs no Drake, so the job builds its own pinned environment on the node's disk (cluster/light_env.sh), as on CSAIL. Two
# jobs on one FLOW_RUN would race its checkpoints: submit.sh refuses the second.
#
# Env (set by submit.sh): LIK_CROOT EXPECT_MANIFEST_SHA LIK_EXPECT_GPU, the FLOW_* variables, and
#   FLOW_DATA    the recordings, relative to ~ (FLOW_SOURCE=recording only)
LIK_NEED_IMAGE=0
case "${LIK_CROOT:?LIK_CROOT unset}" in /*) ;; *) LIK_CROOT="$HOME/$LIK_CROOT" ;; esac; export LIK_CROOT
source "$LIK_CROOT/repo/cluster/engaging/job_lib.sh" || exit 2
eg_job_init
: "${FLOW_BUNDLE:?}" "${FLOW_SOURCE:?}" "${FLOW_RUN:?}" "${FLOW_BATCH:?}"
SCRATCH="$(readlink -f "$HOME/orcd/scratch")"                       # checkpoints go to scratch, a symlink out of home
[ -d "$SCRATCH" ] || { echo "no scratch at ~/orcd/scratch" >&2; exit 2; }
RUN_DIR="$SCRATCH/lik-engaging/train/$FLOW_RUN"
[ -z "${FLOW_DATA:-}" ] || DATA_DIR="$HOME/$FLOW_DATA"
[ ! -f "$RUN_DIR/DONE" ] || { echo "$FLOW_RUN is already trained: $(cat "$RUN_DIR/DONE")"; exit 0; }
FREE=$(df --output=avail -BG "$TMPDIR" | tail -1 | tr -dc 0-9)      # the environment is about 8 GB, the dataset 2
[ "$FREE" -ge "${LIK_TMP_NEED_GB:-15}" ] || { echo "only $FREE GB free on $(hostname):$TMPDIR" >&2; exit 6; }
source "$REPO/cluster/light_env.sh" || exit 2
light_env "$TMPDIR/env" || exit 7
echo "environment ready after $SECONDS s"
PY=("$LIGHT_PY")
source "$REPO/cluster/flow_one_gpu.sh" || exit 2
flow_one_gpu
exit $?
