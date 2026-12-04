#!/bin/bash
# Move a re-run's OLD per-item result directories aside on SuperCloud, so the re-run starts afresh.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# This MOVES cluster files (never deletes). Run it only once the move has been agreed.
# ===========================================================================
#
#   cluster/setaside_items.sh <manifest> <name>           DRY RUN: list what would move
#   cluster/setaside_items.sh <manifest> <name> --apply   move it
#
# For every item id in cluster/<manifest>.txt (a re-run manifest whose lines are another stage's,
# verbatim: same ids and tags, e.g. manifest_stageOBSTV64R), the item's directories
#     ~/$SC_ROOT/repo/results/<robot>/benchmark/<id>   (where the benchmark writes, with its
#                                                       summary.json.cells.jsonl)
#     ~/$SC_ROOT/results/<robot>/benchmark/<id>        (the published copy collect_results.sh tars)
# move to ~/$SC_ROOT/setaside/<name>/{repo-results,results}/<robot>/benchmark/<id>.
#
# WHY. A re-run under a new commit cannot resume from the old cell log (benchmark.py refuses a
# JSONL whose header names another commit), so the item would fail; and run_items.sh publishes
# with `cp -r` INTO the old published directory, which would leave the old shard's stray files
# beside the new ones. setaside/ is outside repo/ (stage_code.sh's rsync --delete never sees it)
# and outside results/ (collect_results.sh never tars it). Nothing is deleted.
#
# Refuses: an id with no directory to move in either place, a destination that already exists,
# and any job named lik_bench_<manifest> (submit_bench.sh's name) RUNNING or PENDING.
set -uo pipefail
source "$(dirname "$0")/ssh_common.sh"
MANIFEST="${1:?usage: setaside_items.sh <manifest> <name> [--apply]}"
NAME="${2:?usage: setaside_items.sh <manifest> <name> [--apply]}"
APPLY=0
[ "${3:-}" = "--apply" ] && APPLY=1
MANIFEST="${MANIFEST%.txt}"
LOCAL="$(_sc_repo_root)/cluster/$MANIFEST.txt"
[ -f "$LOCAL" ] || { echo "no such local manifest: $LOCAL" >&2; exit 1; }
case "$NAME" in *[!A-Za-z0-9._-]*|"") echo "REFUSING: name must be [A-Za-z0-9._-]+" >&2; exit 2 ;; esac
IDS=$(grep -vE '^[[:space:]]*(#|$)' "$LOCAL" | cut -d'|' -f1 | tr '\n' ' ')   # ONE line: spliced into the remote for
for id in $IDS; do
    case "$id" in *[!A-Za-z0-9._-]*) echo "REFUSING: odd item id $id" >&2; exit 2 ;; esac
done
N=$(wc -w <<< "$IDS")
JOB="${SC_JOB_PREFIX}_bench_${MANIFEST}"   # as submit_bench.sh names it
echo "$MANIFEST: $N item(s) -> ~/$SC_ROOT/setaside/$NAME/ ($([ $APPLY = 1 ] && echo APPLY || echo 'dry run'))"

sc_run "set -u
cd ~/$SC_ROOT || exit 1
live=\$(squeue -h -u \$USER -t RUNNING,PENDING -n '$JOB' -o %i | wc -l)
[ \"\$live\" -eq 0 ] || { echo \"REFUSING: \$live job(s) named $JOB running or pending\"; exit 3; }
plan=\$(mktemp); bad=0
for id in $IDS; do
    found=0
    for src in repo/results/*/benchmark/\$id results/*/benchmark/\$id; do
        [ -d \"\$src\" ] || continue
        found=1
        case \"\$src\" in repo/*) dst=setaside/$NAME/repo-results/\${src#repo/results/} ;;
                         *)      dst=setaside/$NAME/results/\${src#results/} ;; esac
        [ -e \"\$dst\" ] && { echo \"REFUSING: \$dst exists\"; bad=1; }
        echo \"\$src \$dst\" >> \"\$plan\"
    done
    [ \$found = 1 ] || { echo \"REFUSING: nothing to move for \$id\"; bad=1; }
done
[ \$bad = 0 ] || { rm -f \"\$plan\"; exit 4; }
echo \"\$(wc -l < \"\$plan\") director(ies) to move; first three:\"; head -3 \"\$plan\"
if [ $APPLY = 1 ]; then
    while read -r src dst; do
        mkdir -p \"\$(dirname \"\$dst\")\" && mv -n \"\$src\" \"\$dst\" && [ ! -e \"\$src\" ] \
            || { echo \"FAILED at \$src\"; rm -f \"\$plan\"; exit 5; }
    done < \"\$plan\"
    echo \"moved \$(wc -l < \"\$plan\"); under setaside/$NAME: \$(find setaside/$NAME -mindepth 4 -maxdepth 4 -type d | wc -l) item dir(s)\"
fi
rm -f \"\$plan\""
