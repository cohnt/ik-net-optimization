#!/bin/bash
# Submit the SEGV2 concurrent-repro (segv_repro_job.sh): ONE CPU job on tig-cpu.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a CSAIL action, STOP and ask Thomas. Submissions need his clearance.
# ===========================================================================
#
#   bash cluster/csail/submit_segv_repro.sh <image name> <trace root c12>
#
# Plan it prints: account csail, partition tig-cpu, QoS tig-main (not preemptible), 1 task, 8 CPUs, 8G, 30 min,
# no GPU. The HEAD commit must be staged (stage.sh); the image anchored (build_image.sh record). Both are
# re-verified from the laptop before the submit. The traces are read on the cluster from roots/<trace c12>/logs/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/csail_common.sh" || exit 1
REPO_ROOT="$(csail_repo_root)"
. "$REPO_ROOT/cluster/verify_staged_tree.sh"
. "$HERE/csail_verify.sh"; . "$HERE/csail_submit.sh"; . "$HERE/submit_lib.sh"
csail_connected || exit $?

IMGNAME="${1:?usage: submit_segv_repro.sh <image name> <trace root c12>}"
TRACE_C12="${2:?trace root c12 (the SEGV2 root, e.g. 91249208c166)}"
[[ "$TRACE_C12" =~ ^[0-9a-f]{12}$ ]] || { echo "trace root must be 12 hex characters" >&2; exit 2; }
COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD); C12=${COMMIT:0:12}; ROOT="$(csail_tree_root "$C12")"
[ "$(git -C "$REPO_ROOT" status --porcelain | wc -l)" -eq 0 ] || { echo "REFUSING: the working tree is not clean" >&2; exit 6; }
IMGSHA=$(csail_image_sha "$IMGNAME") || exit 1
csail_laptop_check "$C12" || exit $?
OPTS="--account=csail --partition=tig-cpu --qos=tig-main --ntasks=1 --cpus-per-task=8 --mem=8G --time=00:30:00"
echo "plan: $OPTS (no GPU, not preemptible); code $C12; traces from roots/$TRACE_C12/logs/clearance_trace"
NAME="lik_segvrepro_${C12:0:8}_$(date +%H%M%S)"
JOB=$(csail_sbatch "$ROOT" "$NAME" '%x-%j' \
    "LIK_ROOT=$ROOT LIK_CS_ROOT=$CS_ROOT EXPECT_MANIFEST_SHA=$EXPECT_MANIFEST_SHA IMAGE=$CS_ROOT/images/$IMGNAME.sif IMAGE_SHA256=$IMGSHA TRACE_C12=$TRACE_C12 CUDA_VISIBLE_DEVICES=" \
    "$OPTS" \
    "$ROOT/repo/cluster/csail/segv_repro_job.sh") || exit 1
echo "submitted $NAME as job $JOB (log $ROOT/logs/$NAME-$JOB.out; per-replay logs $ROOT/logs/$JOB/; sentinel $ROOT/segv_repro.$JOB.DONE)"
echo "JOB=$JOB"
