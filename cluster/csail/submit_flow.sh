#!/bin/bash
# Submit ONE flow training of a marker-based forward model to ONE preemptible CSAIL GPU (flow_job.sh; laptop side).
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a CSAIL action, STOP and ask Thomas. Never the lab node.
# ===========================================================================
#
#   GPU=rtx6000ada FLOW_BUNDLE=chain10000 FLOW_RUN=chain10000_n6 FLOW_STEP=620000 \
#       FLOW_ARGS=--max_steps=620000,--nb_nodes=6 bash cluster/csail/submit_flow.sh
#
# cluster/flow_one_gpu.sh lists the FLOW_* variables; FLOW_DATA is a directory of recordings within the staged root (results/marker_fk/walks). The HEAD commit must be staged (stage.sh), with the bundle's weights.
# The plan it submits: account csail, partition csail-shared-<gpu>, QoS shared-if-available, 1 GPU, 8 CPUs, 48G, 1 day,
# --requeue (preemptible: it resumes from its last checkpoint). Refuses a second job on one FLOW_RUN.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/csail_common.sh" || exit 1
REPO_ROOT="$(csail_repo_root)"
. "$REPO_ROOT/cluster/verify_staged_tree.sh"
. "$HERE/csail_verify.sh"; . "$HERE/csail_submit.sh"; . "$HERE/submit_lib.sh"
csail_connected || exit $?

GPU="${GPU:?set GPU=<rtx3090|rtx4090|rtx6000ada|v100|l40s|a100|h100|h200>}"
: "${FLOW_BUNDLE:?set FLOW_BUNDLE, a name under models/marker_fk}" "${FLOW_RUN:?set FLOW_RUN}"
COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD); C12=${COMMIT:0:12}; ROOT="$(csail_tree_root "$C12")"
[ "$(git -C "$REPO_ROOT" status --porcelain | wc -l)" -eq 0 ] || { echo "REFUSING: the working tree is not clean" >&2; exit 6; }
csail_laptop_check "$C12" || exit $?
csail_resolve_gpu "$GPU" || exit 2
cs_run "test -f $ROOT/repo/models/marker_fk/$FLOW_BUNDLE/fk.npz" || { echo "REFUSING: $FLOW_BUNDLE's weights are not in the staged tree of $C12" >&2; exit 4; }
QUEUE=$(cs_run "squeue --me -h -o '%i %j'") || { echo "REFUSING: cannot read the queue" >&2; exit 4; }
LIVE=$(grep -E " lik_flow_${FLOW_RUN}_[0-9]{6}\$" <<< "$QUEUE" | cut -d' ' -f1 | tr '\n' ' ')
[ -z "$LIVE" ] || { echo "REFUSING: job ${LIVE}already trains $FLOW_RUN; two would race its checkpoints" >&2; exit 4; }
ENVS="LIK_ROOT=$ROOT LIK_CS_ROOT=$CS_ROOT EXPECT_MANIFEST_SHA=$EXPECT_MANIFEST_SHA EXPECT_GPU=$EXPECT_GPU"
FLOW_SOURCE="${FLOW_SOURCE:-network}"; FLOW_BATCH="${FLOW_BATCH:-2048}"
for V in FLOW_BUNDLE FLOW_SOURCE FLOW_RUN FLOW_BATCH FLOW_ROWS FLOW_STEP FLOW_DATA FLOW_ARGS; do [ -z "${!V:-}" ] || ENVS="$ENVS $V=${!V}"; done
NAME="lik_flow_${FLOW_RUN}_$(date +%H%M%S)"
OPTS="$GPU_OPTS --gpus=1 --cpus-per-task=${CPUS:-8} --mem=${MEM:-48G} --time=${WALL:-1-00:00:00}"
echo "PLAN: $NAME | $OPTS | $FLOW_BUNDLE from $FLOW_SOURCE, batch $FLOW_BATCH, ${FLOW_ARGS:-no extra arguments}"
JOB=$(csail_sbatch "$ROOT" "$NAME" '%x-%j' "$ENVS" "$OPTS" "$ROOT/repo/cluster/csail/flow_job.sh") || exit 1
echo "submitted $NAME as job $JOB (log $ROOT/logs/$NAME-$JOB.out; checkpoints $CS_ROOT/train/$FLOW_RUN)"
echo "JOB=$JOB"
