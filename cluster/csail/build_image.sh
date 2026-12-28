#!/bin/bash
# Build the learned-ik Apptainer image ON CSAIL, as a CPU job (cluster/csail/build_image_job.sh).
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a CSAIL action, STOP and ask Thomas. Submissions need his clearance.
# ===========================================================================
#
#   bash cluster/csail/build_image.sh submit            # needs the HEAD commit staged (stage.sh); submits ONE job
#   LOCAL_NODE=<idle node> LOCAL_PART=csail-shared-a100 bash cluster/csail/build_image.sh submit
#                                                       # the same build on a shared GPU node's CPUs and OWN disk (/tmp)
#   bash cluster/csail/build_image.sh status <jobid>    # read-only
#   bash cluster/csail/build_image.sh record <name>     # after the job: anchor the image's sha256 ON THE LAPTOP
#
# The job: -A csail -p tig-cpu -q tig-main (not preemptible; nothing preempts tig-main), 8 CPUs, 26G (a build peaked at
# 18.5 GB; half a node is free more often than 32G are), 3 h: tig-cpu's /tmp is tiny, so all its work files are on NFS and it
# takes 2 h. With LOCAL_NODE it runs preemptibly (--requeue, no GPU asked) on that node's /tmp: look first with a one-minute
# job that `df -h /tmp` has 40 GB free there and that `unshare -Ur id` works.
# `record` reads the build's .DONE ("OK <sha256>") and sidecar, recomputes nothing on the laptop, and keeps
# logs/staged/csail-image-<name>.sha256: every GPU job is submitted with that hash and refuses an image that
# hashes otherwise (group scratch may be modified by others).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/csail_common.sh" || exit 1
REPO_ROOT="$(csail_repo_root)"
. "$REPO_ROOT/cluster/verify_staged_tree.sh"
. "$HERE/csail_verify.sh"
. "$HERE/csail_submit.sh"
csail_connected || exit $?

CMD="${1:-}"
case "$CMD" in
submit)
    COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD); C12=${COMMIT:0:12}; ROOT="$(csail_tree_root "$C12")"
    [ "$(git -C "$REPO_ROOT" status --porcelain | wc -l)" -eq 0 ] || { echo "REFUSING: the working tree is not clean" >&2; exit 6; }
    csail_laptop_check "$C12" || exit $?                       # tree on the cluster == this commit's manifest
    STAMP="$(date +%H%M%S)"; NAME="lik_build_${C12:0:8}_$STAMP"
    WHERE="-A csail -p tig-cpu -q tig-main --cpus-per-task=8 --mem=26G --time=03:00:00"; DISK=""
    if [ -n "${LOCAL_NODE:-}" ]; then
        [[ "$LOCAL_NODE" =~ ^[a-z0-9-]+$ && "${LOCAL_PART:-}" =~ ^csail-shared-[a-z0-9-]+$ ]] \
            || { echo "LOCAL_NODE needs a plain node name and LOCAL_PART=csail-shared-<gpu>" >&2; exit 2; }
        [ "$LOCAL_NODE" != tedrake-h200-1 ] || { echo "REFUSING: the lab node" >&2; exit 2; }
        WHERE="-A csail -p $LOCAL_PART -q shared-if-available --requeue --open-mode=append --nodelist=$LOCAL_NODE --cpus-per-task=32 --mem=64G --time=02:00:00"
        DISK=" APPTAINER_TMPDIR=/tmp/lik_build_$STAMP APPTAINER_CACHEDIR=/tmp/lik_build_$STAMP/cache"   # the job removes it at its end
    fi
    JOB=$(csail_sbatch "$ROOT" "$NAME" '%x-%j' \
        "LIK_ROOT=$ROOT LIK_CS_ROOT=$CS_ROOT EXPECT_MANIFEST_SHA=$EXPECT_MANIFEST_SHA FAKEROOT=${FAKEROOT:-auto}$DISK" \
        "$WHERE" "$ROOT/repo/cluster/csail/build_image_job.sh") || exit 1
    echo "submitted $NAME as job $JOB (${LOCAL_NODE:-tig-cpu}; log $ROOT/logs/$NAME-$JOB.out)"
    echo "JOB=$JOB"
    ;;
status)
    JOB="${2:?usage: build_image.sh status <jobid>}"
    cs_run "squeue -h -j $JOB -o '%i %T %M %R' ; sacct -j $JOB -X -o JobID,JobName,State,Elapsed,NodeList,ExitCode; ls -l $CS_ROOT/images 2>/dev/null"
    ;;
record)
    NAME="${2:?usage: build_image.sh record <image name, e.g. lik-noble-<c12>-<jobid>>}"
    [[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad image name" >&2; exit 2; }
    OUT=$(cs_run "cat $CS_ROOT/images/$NAME.DONE $CS_ROOT/images/$NAME.sif.sha256") || exit 1
    echo "$OUT"
    case "$(printf '%s\n' "$OUT" | head -1)" in OK\ *) ;; *) echo "the build did not finish OK" >&2; exit 1 ;; esac
    SHA=$(printf '%s\n' "$OUT" | head -1 | cut -d' ' -f2)
    [ "$SHA" = "$(printf '%s\n' "$OUT" | sed -n 2p | cut -d' ' -f1)" ] || { echo "STOP: .DONE and the sidecar disagree" >&2; exit 1; }
    [[ "$SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "bad sha" >&2; exit 1; }
    mkdir -p "$REPO_ROOT/logs/staged"
    echo "$SHA  $NAME.sif" > "$REPO_ROOT/logs/staged/csail-image-$NAME.sha256"
    echo "anchored image $NAME sha256 $SHA on the laptop"
    ;;
*) echo "usage: build_image.sh submit | status <jobid> | record <name>" >&2; exit 2 ;;
esac
