#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/nloptd_smoke_job.sh -g volta:2 -s 40 -q debug-gpu -T 0:30:00
# A plumbing smoke test of stage NLOPTD's environment: run_items.sh with NLOPT_DRAKE=1 (the NLopt-rows Drake,
# v1.58.0 + drake#25079/#25424/#25426) on manifest_stageNLOPTDSMOKE.txt -- one shrunken Panda grasp item, both
# arms, --compile + CUDA graphs, on a GPU. Answers one yes/no question (does a compiled, graphed NLopt item run
# to completion on the patched Drake); it produces no number that is reported.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
source /etc/profile
set -uo pipefail
ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity (README)
cd "$REPO" || exit 2
LEARNED_IK_ROOT="$ROOT" NLOPT_DRAKE=1 MANIFEST=cluster/manifest_stageNLOPTDSMOKE.txt PROCS=1 MPS=0 \
    ITEM_TIMEOUT=1200 "$REPO/cluster/run_items.sh"
