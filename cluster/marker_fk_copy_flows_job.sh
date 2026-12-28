#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/marker_fk_copy_flows_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# LLsub payload: bring flows that marker_fk_flow_scan_job.sh exported in another tree (`..._rec__n6__stepbest.npz` and its sidecar) into
# this one, where the runs that name them are staged. A link of the chain flows -> copy -> runs, a minute on one CPU core.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfkh FROM=$HOME/learned-ik-lfkc BUNDLES=chain3k,chain3k_r1,chain3k_r2' \
#       SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 4 -t 00:20:00 -J lfkh_copy3k --dependency=afterok:<flow job> -o lfkc_copy.log-%j" \
#       bash cluster/submit_job.sh cluster/marker_fk_copy_flows_job.sh
#
# A flow already here under that name must be the same file, else the job fails and nothing that waits for it starts.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
: "${FROM:?set FROM, the other tree}" "${BUNDLES:?set BUNDLES, comma-separated}"
export TQDM_DISABLE=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$REPO" || exit 2
IFS=, read -r -a NAMES <<< "$BUNDLES"
for B in "${NAMES[@]}"; do
    ## The robot's name comes from this tree's copy of the network: a flow of another network has another name and is not found.
    ROBOT=$("$ROOT/venv/bin/python" -c 'import sys; from src.marker_fk.register import RegisterBundle; print(RegisterBundle(sys.argv[1])[1])' "models/marker_fk/$B" | tail -n 1)
    [ -n "$ROBOT" ] || { echo "FATAL: $B does not register" >&2; exit 2; }
    mkdir -p "models/$ROBOT"
    for END in arch.json npz; do
        FILE="models/$ROBOT/${ROBOT}__n6__stepbest.$END"
        [ -f "$FROM/repo/$FILE" ] || { echo "FATAL: $FROM has no $FILE" >&2; exit 3; }
        if [ ! -f "$FILE" ]; then cp "$FROM/repo/$FILE" "$FILE.tmp" && mv "$FILE.tmp" "$FILE" || { echo "FATAL: could not copy $FILE" >&2; exit 4; }; fi
        cmp "$FROM/repo/$FILE" "$FILE" || { echo "FATAL: $FILE is another file than $FROM's" >&2; exit 4; }
    done
    echo "HAVE $B: $(sha256sum "models/$ROBOT/${ROBOT}__n6__stepbest.npz")"
done
