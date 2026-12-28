#!/bin/bash
# Submit ONE list of forward-network fits (cluster/marker_fk_fits_*.txt) to preemptible CSAIL GPUs of one node (fit_job.sh; laptop side).
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a CSAIL action, STOP and ask Thomas. Never the lab node.
# ===========================================================================
#
#   GPU=a100 FITS=marker_fk_fits_motion_lag2.txt GPUS=2 bash cluster/csail/submit_fits.sh
#
# The HEAD commit must be staged (stage.sh), and every recording a line names with --data must lie in the tree
# (../results/... is $ROOT/results/...; copy them there first). Fits land in $ROOT/$OUT, default results/marker_fk/fits_motion.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/csail_common.sh" || exit 1
REPO_ROOT="$(csail_repo_root)"
. "$REPO_ROOT/cluster/verify_staged_tree.sh"
. "$HERE/csail_verify.sh"; . "$HERE/csail_submit.sh"; . "$HERE/submit_lib.sh"
csail_connected || exit $?

GPU="${GPU:?set GPU=<rtx3090|rtx4090|rtx6000ada|l40s|a100|h200|csail-h200>}"; GPUS="${GPUS:-1}"; PER_GPU="${PER_GPU:-4}"
FITS="${FITS:?set FITS, a list under cluster/}"; OUT="${OUT:-results/marker_fk/fits_motion}"
[[ "$FITS" =~ ^marker_fk_fits_[A-Za-z0-9_]+\.txt$ && "$OUT" =~ ^results/marker_fk/[A-Za-z0-9_]+$ && "$GPUS$PER_GPU" =~ ^[1-8]{2}$ ]] \
    || { echo "bad FITS, OUT, GPUS or PER_GPU" >&2; exit 2; }
git -C "$REPO_ROOT" ls-files --error-unmatch "cluster/$FITS" >/dev/null 2>&1 || { echo "REFUSING: cluster/$FITS is not tracked" >&2; exit 2; }
COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD); C12=${COMMIT:0:12}; ROOT="$(csail_tree_root "$C12")"
[ "$(git -C "$REPO_ROOT" status --porcelain | wc -l)" -eq 0 ] || { echo "REFUSING: the working tree is not clean" >&2; exit 6; }
csail_laptop_check "$C12" || exit $?
csail_resolve_gpu "$GPU" || exit 2
DATA=$(grep -v '^#' "$REPO_ROOT/cluster/$FITS" | grep -oE -- '--data [^ ]+' | cut -d' ' -f2 | sort -u | tr '\n' ' ')
[ -n "$DATA" ] || { echo "REFUSING: no line of $FITS names its recording (--data)" >&2; exit 2; }
cs_run "cd $ROOT/repo && for d in $DATA; do [ -f \$d/test.npz ] && [ -f \$d/meta.json ] || { echo \"no recording \$d\"; exit 4; }; done" \
    || { echo "REFUSING: a recording of $FITS is not in the tree" >&2; exit 4; }
NAME="lik_fits_$(basename "$FITS" .txt | cut -c16-)_$(date +%H%M%S)"
OPTS="$GPU_OPTS --nodes=1 --gpus=$GPUS --cpus-per-task=$((8 * GPUS)) --mem=$((48 * GPUS))G --time=${WALL:-03:00:00}"
echo "PLAN: $NAME | $OPTS | $FITS, $PER_GPU at a time on each GPU"
JOB=$(csail_sbatch "$ROOT" "$NAME" '%x-%j' "LIK_ROOT=$ROOT LIK_CS_ROOT=$CS_ROOT EXPECT_MANIFEST_SHA=$EXPECT_MANIFEST_SHA EXPECT_GPU=$EXPECT_GPU FITS=$FITS OUT=$OUT PER_GPU=$PER_GPU" \
    "$OPTS" "$ROOT/repo/cluster/csail/fit_job.sh") || exit 1
echo "submitted $NAME as job $JOB (log $ROOT/logs/$NAME-$JOB.out; fits $ROOT/$OUT)"
echo "JOB=$JOB"
