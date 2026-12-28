#!/bin/bash
# JOB PAYLOAD (CSAIL): fit the marker-based forward networks of one list on preemptible GPUs (submit_fits.sh); the CSAIL twin
# of cluster/marker_fk_fit_job.sh. No image, as in flow_job.sh. A requeued job goes on: fit.py skips what is fitted.
set -uo pipefail
# Slurm runs a COPY of this script from its spool directory, so BASH_SOURCE says nothing about the tree: use the root.
HERE="${LIK_ROOT:?LIK_ROOT unset}/repo/cluster/csail"
. "$HERE/job_lib.sh" || exit 2
lik_need FITS OUT PER_GPU
lik_light_start
cd "$REPO" || exit 2
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=2
"$LIGHT_PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)' || lik_gpu_fault "torch cannot use the GPU"
"$LIGHT_PY" -u scripts/marker_fk/run_fits.py "cluster/$FITS" --data "$LIK_ROOT/results/marker_fk/data" --out-root "$LIK_ROOT/$OUT" --per-gpu "$PER_GPU"
RC=$?
echo "fits of $FITS: exit $RC after $SECONDS s"
exit $RC
