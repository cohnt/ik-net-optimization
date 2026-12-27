#!/bin/bash
# sbatch payload: train ONE flow of a marker-based forward model on ONE GPU (cluster/engaging/submit.sh flow). The training
# itself, and every FLOW_* variable, is cluster/flow_one_gpu.sh; here are Engaging's checks, image and disks. Two jobs on
# one FLOW_RUN would race its checkpoints: submit.sh refuses the second.
#
# Env (set by submit.sh): LIK_CROOT EXPECT_MANIFEST_SHA EXPECT_SIF_SHA LIK_EXPECT_GPU, the FLOW_* variables, and
#   FLOW_DATA    the recordings, relative to ~ (FLOW_SOURCE=recording only)
case "${LIK_CROOT:?LIK_CROOT unset}" in /*) ;; *) LIK_CROOT="$HOME/$LIK_CROOT" ;; esac; export LIK_CROOT
source "$LIK_CROOT/repo/cluster/engaging/job_lib.sh" || exit 2
eg_job_init
: "${FLOW_BUNDLE:?}" "${FLOW_SOURCE:?}" "${FLOW_RUN:?}" "${FLOW_BATCH:?}"
## Checkpoints go to scratch, a symlink out of home: the image needs its real path bound beside the tree's.
SCRATCH="$(readlink -f "$HOME/orcd/scratch")"
[ -d "$SCRATCH" ] || { echo "no scratch at ~/orcd/scratch" >&2; exit 2; }
export LIK_BIND="$LIK_BIND,$SCRATCH"
RUN_DIR="$SCRATCH/lik-engaging/train/$FLOW_RUN"
[ -z "${FLOW_DATA:-}" ] || DATA_DIR="$HOME/$FLOW_DATA"
PY=("$REPO/cluster/engaging/py_in_image.sh")
source "$REPO/cluster/flow_one_gpu.sh" || exit 2
flow_one_gpu
exit $?
