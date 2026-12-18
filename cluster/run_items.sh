#!/bin/bash
# The LLsub payload that drains a manifest of benchmark runs on one GPU node.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
# Submit (from ~/learned-ik/repo on the login node), one job per node:
#   MANIFEST=cluster/manifest_stageA.txt PROCS=1 \
#     LLsub ./cluster/run_items.sh -g volta:2 -s 40 -q xeon-g6-volta -T 48:00:00
#
# ONE environment: ~/learned-ik/venv + the Drake 1.58.0 release tarball on PYTHONPATH (+ the vendored
# sysdeps). The old DRAKE_ENV=crc second environment is RETIRED (1.58.0 has CalcRobotClearances); a
# manifest carrying `svgd_collision_backend=clearances` runs here, and gets DRAKE_NUM_THREADS (below).
#
# Keep the job wall ABOVE ITEM_TIMEOUT (below), or Slurm kills a long item and every other
# worker on the node with it.  `xeon-g6-volta` allows 4-04:00:00 (100 h), so there is room.
#
# Submit as many of these as there are items worth running: the account's
# `xeon-g6-volta` cap is a Slurm GrpTRES *group* limit (node=4), not a per-job
# limit, so surplus jobs are ACCEPTED AND QUEUED (`PENDING`, reason
# `AssocGrpNodeLimit`) and start as earlier ones finish.  There is no need to
# hand-throttle submissions or poll in order to submit the next one.
#
# WORK CLAIMING -- why this is a lock and not a rank stride.  The sibling
# project's runner deals item k to rank (k*STRIDE)%SIZE, which is right when a
# fixed set of ranks all start at once.  Here they do not: jobs start whenever
# the group limit frees a node, so there is no stable rank space to deal into.
# Instead every process claims work atomically:
#
#     mkdir "$STATE/<id>.claim"      # atomic on POSIX/Lustre; fails if taken
#
# A failed mkdir means someone else owns the item.  Any number of processes, in
# any number of jobs, started at any time, therefore cooperate to drain one
# manifest with no coordination and no duplicated work -- and re-submitting the
# same manifest is still exactly the mop-up mechanism.
#
# A finished item also touches "<id>.done".  A claim WITHOUT a done marker is a
# dead item (its process was killed); `cluster/collect_results.sh --reclaim`
# clears those so a resubmission picks them up.  Nothing here ever clears a
# claim automatically -- an item that is genuinely still running elsewhere must
# not be stolen.
#
# PROCS is how many worker processes this job forks on its node.  It comes from
# the calibration (cluster/calibrate.sh), NOT from a guess: the benchmark is
# wall-clock capped, so concurrent processes that contend for CPU change what is
# measured.  PROCS=1 is always safe.
#
# NOTE: source /etc/profile BEFORE enabling -u -- the cluster's
# /etc/profile.d/Z97-byobu.sh reads an unset LC_BYOBU and would kill the job.
source /etc/profile
set -uo pipefail

## --- GPU selection --------------------------------------------------------
## Slurm exports CUDA_VISIBLE_DEVICES as a comma-separated list, and on this cluster
## the entries are GPU **UUIDs**, not indices -- so exporting "0" or "1" is not a
## valid selector for the allocated cards. Capture the list once, before any worker
## narrows it, and hand each worker one entry from it.
SLURM_GPUS="${CUDA_VISIBLE_DEVICES:-}"
PinGpu() {   ## $1 = worker index; empty $SLURM_GPUS means "no GPU was allocated"
    if [ -z "$SLURM_GPUS" ]; then export CUDA_VISIBLE_DEVICES=""; return; fi
    local n; n=$(echo "$SLURM_GPUS" | tr ',' '\n' | grep -c .)
    export CUDA_VISIBLE_DEVICES="$(echo "$SLURM_GPUS" | cut -d, -f$(( $1 % n + 1 )))"
}

## Seconds of wall clock this Slurm job has left, or "" outside Slurm (no SLURM_JOB_ID, or no
## squeue) or for a job without a limit -- the caller then treats the budget as unlimited, so a
## laptop or login-node run behaves exactly as it did before.
## squeue's %L is D-HH:MM:SS / HH:MM:SS / MM:SS, and "UNLIMITED" for a job without a limit.
## Inside an array, ask for THIS task (`<array>_<task>`): the highest task carries the array
## master id as SLURM_JOB_ID, and `squeue -j <master>` lists every task, one line each (CSAIL
## smoke 3211402, 2026-11-26). Under Slurm, anything but exactly one well-formed answer fails
## CLOSED (0 s left: claim nothing) rather than reading as "no limit".
JobSecondsLeft() {
    [ -n "${SLURM_JOB_ID:-}" ] || return 0
    command -v squeue >/dev/null 2>&1 || return 0
    ## LIK_SQUEUE_JOB: a wrapper that cannot pass SLURM_ARRAY_* through (Engaging's --cleanenv
    ## container) names the task itself.
    local Q="$SLURM_JOB_ID"
    [ -n "${SLURM_ARRAY_JOB_ID:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ] \
        && Q="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    Q="${LIK_SQUEUE_JOB:-$Q}"
    local OUT; OUT="$(squeue -h -j "$Q" -o %L 2>/dev/null)"
    [ "$(printf '%s\n' "$OUT" | grep -c .)" -eq 1 ] || { echo 0; return 0; }
    local L; L="$(printf '%s' "$OUT" | tr -d '[:space:]')"
    case "$L" in
        UNLIMITED|NOT_SET) return 0 ;;
    esac
    [[ "$L" =~ ^([0-9]+-)?[0-9]+(:[0-9]+){0,2}$ ]] || { echo 0; return 0; }
    local D=0
    case "$L" in *-*) D="${L%%-*}"; L="${L#*-}" ;; esac
    local A B C
    IFS=: read -r A B C <<< "$L"
    case "$L" in
        *:*:*) : ;;
        *:*)   C="$B"; B="$A"; A=0 ;;
        *)     C="$A"; B=0; A=0 ;;
    esac
    ## Strip leading zeros so 08 is not read as octal, then emit seconds.
    printf '%d' $(( 10#${D:-0} * 86400 + 10#${A:-0} * 3600 + 10#${B:-0} * 60 + 10#${C:-0} )) \
        2>/dev/null || return 0
}

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="${TEST_REPO:-$ROOT/repo}"
## TEST_REPO (a fake tree with no manifest, tests/test_run_items_watcher.py) is honoured only outside Slurm.
{ [ -n "${TEST_REPO:-}" ] && [ -z "${SLURM_JOB_ID:-}" ]; } || { source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"; }   # code integrity (README)
STATE_ROOT="${TEST_STATE_DIR:-$ROOT/state}"
RESULTS_ROOT="${LEARNED_IK_RESULTS:-$ROOT/results}"
PROCS="${PROCS:-1}"
## A BACKSTOP FOR A WEDGED SOLVE, NOT A BUDGET.  It was 4 h, exactly equal to what
## submit_bench.sh requested as the Slurm wall, which meant one long item could consume the
## whole job and Slurm's kill would land on all PROCS workers at once, leaving PROCS stale
## claims.  The `xeon-g6-volta` ceiling is 4-04:00:00 (100 h), so there is no reason to sit
## anywhere near the job wall; submit_bench.sh now asks for 48 h and the invariant to keep is
## JOB WALL > ITEM_TIMEOUT, with the ClaimBudget guard below refusing an item the remaining
## job time cannot cover.  A real wedge does exist: generic_program.py records a 102-minute
## stall inside a single IPOPT iteration during which no Python ran, so a hard cap is needed.
ITEM_TIMEOUT="${ITEM_TIMEOUT:-28800}"
export TMPDIR="${TMPDIR:-/tmp}"

## --- the overrun watcher -----------------------------------------------------
## SNOPT does not check its time limit on a major iteration with zero minor iterations, so a
## cycling cell runs on to the major limit: 0.4-2.2 h at 1e5 majors against a 180 s clock. Nothing
## inside the solve may stop it (the iterate must survive; SolveTimeout and friends are deleted),
## so it is stopped from here. Every item runs with LEARNED_IK_WATCH_DIR (a node-local directory of
## its own), LEARNED_IK_RESUME=1 and LEARNED_IK_OVERRUN_FACTOR; a benchmark's run_grid then writes
## a heartbeat `pid ti gi arm phase deadline` and appends every finished cell to its JSONL
## (src/benchmark.py, the persistence section). `Watch` SIGKILLs the process once a solve is past
## its deadline (OVERRUN_FACTOR x the cell's clock: 270 s at 180 s; legitimate SNOPT overruns of
## the clock reach ~90 s, and every record-stage cell past 1.5x was infeasible), and the item is
## relaunched: it resumes after the last recorded cell and records the killed one from its last
## iterate as fail_reason "killed_overrun". At most MAX_OVERRUNS relaunches per item; every kill is
## logged to the worker log and $STATE_DIR/kills.log. Scripts that are not benchmarks ignore the
## variables and are never killed (they write no heartbeat). The watcher is bash only, so it is the
## the same for every item.
OVERRUN_FACTOR="${OVERRUN_FACTOR:-1.5}"
MAX_OVERRUNS="${MAX_OVERRUNS:-16}"
WATCH_POLL="${WATCH_POLL:-5}"

## --- the Drake environment (see the header) --------------------------------
## DRAKE_ENV is retired: refuse it, so a stale launch line fails in a second instead of silently
## running somewhere else.
DRAKE_ENV="${DRAKE_ENV:-}"
[ -z "$DRAKE_ENV" ] || { echo "run_items.sh: DRAKE_ENV='$DRAKE_ENV' is retired (one Drake, 1.58.0); unset it" >&2; exit 2; }

if [ -z "${MANIFEST:-}" ]; then
    echo "run_items.sh: set MANIFEST to a manifest path (cluster/gen_manifest.py)" >&2
    exit 2
fi
cd "$REPO" || { echo "run_items.sh: no repo at $REPO" >&2; exit 2; }
## A manifest on the batched clearance row needs Drake threads (it used to be set only under
## DRAKE_ENV=crc); every other manifest is unchanged (no DRAKE_NUM_THREADS).
if [ -n "${MANIFEST:-}" ] && [ -f "${MANIFEST:-}" ] && grep -q -- 'svgd_collision_backend=clearances' "$MANIFEST"; then
        ## The clearance row is Drake-threaded (Parallelism::Max), and Drake reads OMP_NUM_THREADS,
        ## which every worker pins to 1 -- so without this the batched row runs on ONE thread and
        ## keeps ~1.2x of its 7-10x (docs/svgd-solver.md). Default: the node's CPUs split evenly
        ## over the PROCS workers (at least 40 / 2 = 20 on xeon-g6-volta at the svgd PROCS=2;
        ## more if the job's CPU set counts hyperthreads). Logged in each worker's header. Results are
        ## bitwise independent of the thread count (tests/test_collision_clearances.py).
        ## `env -u`: GNU nproc reports OMP_NUM_THREADS when it is set, not the CPUs the job holds.
        DRAKE_NUM_THREADS="${DRAKE_NUM_THREADS:-$(( $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) / ${PROCS:-1} ))}"
        [ "$DRAKE_NUM_THREADS" -ge 1 ] 2>/dev/null || DRAKE_NUM_THREADS=1
        export DRAKE_NUM_THREADS
fi
[ -f "$MANIFEST" ] || { echo "run_items.sh: no manifest at $MANIFEST (cwd $PWD)" >&2; exit 2; }

## --- THE ONE EXCEPTION to the one-Drake rule (Thomas 2026-12-18; CLAUDE.md "ONE DRAKE") --------
## NLopt rows run on v1.58.0 + drake#25079, #25424, #25426 (commit 86d0e2887a; installed beside the
## pin by cluster/verify_nlopt_drake_job.sh). Chosen per JOB with NLOPT_DRAKE=1, never per item, and
## refused unless every item of the manifest is an NLopt solve and the tree's stamp names that commit.
DRAKE_DIR="$ROOT/drake"
if [ "${NLOPT_DRAKE:-0}" = 1 ]; then
    NLOPT_DRAKE_COMMIT="86d0e2887a17e9229460617d30165ad4e121d2f0"
    DRAKE_DIR="$ROOT/drake-nlopt-86d0e288"
    NON_NLOPT=$(grep -v '^#' "$MANIFEST" | grep -v -c -- '--solver nlopt' || true)
    [ "$NON_NLOPT" = 0 ] || { echo "run_items.sh: NLOPT_DRAKE=1 but $NON_NLOPT item(s) of $MANIFEST are not --solver nlopt" >&2; exit 2; }
    case "$(cat "$DRAKE_DIR/share/doc/drake/VERSION.TXT" 2>/dev/null)" in
        *" $NLOPT_DRAKE_COMMIT") ;;
        *) echo "run_items.sh: NLOPT_DRAKE=1 but $DRAKE_DIR is not commit $NLOPT_DRAKE_COMMIT" >&2; exit 2 ;;
    esac
elif [ "${NLOPT_DRAKE:-0}" != 0 ]; then
    echo "run_items.sh: NLOPT_DRAKE must be 0 or 1, got '${NLOPT_DRAKE}'" >&2; exit 2
fi

MANIFEST_NAME="$(basename "$MANIFEST" .txt)"
STATE_DIR="$STATE_ROOT/$MANIFEST_NAME"
mkdir -p "$STATE_DIR/logs"

## --- the watcher of one item's process (see the header of this section) ----------
## $1 = the item's watch directory, $2 = the worker log, $3 = the item id. Runs until killed.
## The kill marker is written BEFORE the kill, so a relaunch can never miss it; if the process
## had already gone, the marker is withdrawn (and kills.log says WITHDRAWN).
Watch() {
    local DIR=$1 WLOG=$2 WID=$3 PID TI GI ARM PHASE DEADLINE NOW MSG
    while sleep "$WATCH_POLL"; do
        [ -f "$DIR/heartbeat" ] || continue
        read -r PID TI GI ARM PHASE DEADLINE < "$DIR/heartbeat" || continue
        [ "$PHASE" = solve ] || continue
        [ "${DEADLINE:-0}" -gt 0 ] 2>/dev/null || continue
        NOW="$(date +%s.%N)"
        [ "${NOW%.*}" -gt "$DEADLINE" ] || continue
        echo "$PID $TI $GI $ARM $PHASE $DEADLINE $NOW" > "$DIR/killed.tmp" \
            && mv "$DIR/killed.tmp" "$DIR/killed"
        ## Logged BEFORE the kill: the worker stops this watcher the moment the process is gone.
        MSG="$(date -Is) $WID KILLED pid $PID cell ($TI,$GI) arm $ARM:"
        MSG="$MSG solve past ${OVERRUN_FACTOR}x its clock (deadline $DEADLINE)"
        echo "    $MSG" >> "$WLOG"
        echo "$(hostname) $MSG" >> "$STATE_DIR/kills.log"
        if ! kill -KILL "$PID" 2>/dev/null; then
            rm -f "$DIR/killed"
            echo "    $WID: pid $PID had already exited; kill marker withdrawn" >> "$WLOG"
            echo "$(hostname) $(date -Is) $WID WITHDRAWN pid $PID" >> "$STATE_DIR/kills.log"
        fi
        while kill -0 "$PID" 2>/dev/null; do sleep 1; done
        rm -f "$DIR/heartbeat"
    done
}

## --- one worker ------------------------------------------------------------
Worker() {
    local LOCAL=$1
    ## LIK_TAG_SUFFIX (unset on SuperCloud/CSAIL): cluster/engaging gives each array task its own log/sentinel names.
    local TAGID; TAGID="$(hostname)_p$LOCAL${LIK_TAG_SUFFIX:-}"
    local LOG="$TMPDIR/worker_$LOCAL.log"

    ## Per-worker HOME.  jrl/urdf_utils.py unconditionally truncates and rewrites
    ## ~/.cache/jrl/urdfs/<robot>_link_filepaths_absolute.urdf at every Robot()
    ## construction and klampt then reads it back -- with several workers starting
    ## at once on a shared $HOME that is a truncate-while-reading race.  This also
    ## moves the torch/inductor/triton/matplotlib caches off Lustre.
    local REAL_HOME="$HOME"
    export HOME="$TMPDIR/home.$LOCAL"
    mkdir -p "$HOME/.cache"
    ## The ikflow weight cache is warmed on the download partition (compute nodes have
    ## no internet) and used read-only from here. jrl's cache is deliberately NOT shared:
    ## it is regenerated from package data with no network, and sharing it is exactly the
    ## race described above.
    ln -sfn "$ROOT/home/.cache/ikflow" "$HOME/.cache/ikflow" 2>/dev/null || true
    ## Drake's drake_models package, fetched during setup: compute nodes cannot download
    ## it, and ProcessModelDirectives would fail with "Network is unreachable".
    local PY
    ln -sfn "$ROOT/home/.cache/drake" "$HOME/.cache/drake" 2>/dev/null || true

    export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PYTHONPATH="$DRAKE_DIR/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
    PY="${TEST_PYTHON:-$ROOT/venv/bin/python}"
    ## One thread per process: the node is filled with processes, not threads.
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    ## The GVS push-rod arm's forward model is JAX on the CPU; pin XLA's pool per worker too.
    export GVS_ARM_XLA_THREADS=1
    export TQDM_DISABLE=1 PYTHONUNBUFFERED=1
    export MPLBACKEND=Agg MPLCONFIGDIR="$TMPDIR/mpl.$LOCAL"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor.$LOCAL"
    export TRITON_CACHE_DIR="$TMPDIR/triton.$LOCAL"
    mkdir -p "$MPLCONFIGDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
    ## Pin to one of the node's two V100s.  Besides balancing them, a single
    ## visible device takes jrl.config._get_device() down its fast path instead
    ## of an nvml "least used GPU" poll that would stampede every worker onto the
    ## same card.  DEVICE=cpu (set per item in the manifest) clears it instead.
    if [ "${DEVICE:-gpu}" = "cpu" ]; then
        export CUDA_VISIBLE_DEVICES=""
    else
        PinGpu "$LOCAL"
    fi

    ## Stagger, so PROCS workers do not import torch and Drake in lockstep.
    sleep $(( LOCAL * 3 ))

    {
      echo "=== worker $LOCAL on $(hostname) at $(date -Is) ==="
      echo "manifest $MANIFEST, state $STATE_DIR, TMPDIR=$TMPDIR"
      echo "CUDA_VISIBLE_DEVICES=[${CUDA_VISIBLE_DEVICES:-unset}] HOME=$HOME"
      echo "staged commit: $(cat "$REPO/.staged-commit" 2>/dev/null || echo UNKNOWN)"
      echo "overrun watcher: kill a solve past ${OVERRUN_FACTOR}x its clock, at most $MAX_OVERRUNS relaunches per item"
      [ -z "${DRAKE_NUM_THREADS:-}" ] || echo "clearance manifest: python $PY, PYTHONPATH=[${PYTHONPATH:-unset}]," \
          "DRAKE_NUM_THREADS=$DRAKE_NUM_THREADS"
    } >> "$LOG" 2>&1

    local OK=0 FAIL=0 SKIP=0
    ## Comments and blanks dropped first, so every worker numbers items alike.
    mapfile -t LINES < <(grep -vE '^[[:space:]]*(#|$)' "$MANIFEST")
    local k LINE ID ENVS ITEM_ENVS SCRIPT ARGS REST MARKER CLAIM T0 STATUS LEFT PIN
    local WDIR OVERRUNS BUDGET WPID
    for ((k = 0; k < ${#LINES[@]}; k++)); do
        LINE="${LINES[$k]}"
        ID="${LINE%%|*}";      REST="${LINE#*|}"
        ENVS="${REST%%|*}";    REST="${REST#*|}"
        SCRIPT="${REST%%|*}";  ARGS="${REST#*|}"
        [ "$ENVS" = "-" ] && ENVS=""
        MARKER="$STATE_DIR/$ID.done"
        CLAIM="$STATE_DIR/$ID.claim"

        ## Cheap check first (one `test -f`, never a glob), then the atomic claim.
        [ -f "$MARKER" ] && { SKIP=$((SKIP + 1)); continue; }

        ## NEVER CLAIM AN ITEM THIS JOB CANNOT FINISH.  Without this a worker will happily
        ## claim an item 20 minutes before its job ends; Slurm then kills it mid-solve and the
        ## claim survives with no `.done`, so the work is lost AND the item is invisible to a
        ## resubmission until `collect_results.sh --reclaim` runs.  Stopping instead leaves the
        ## item UNCLAIMED for the next job, which is the idempotent behaviour the claim design
        ## already wants.  Raising ITEM_TIMEOUT alone does not fix this -- it widens the window.
        ## Budget is the item cap plus a margin for startup (torch/Drake/ikflow imports and, on
        ## a compiled run, ~35 s of dynamo) and for publishing results afterwards.
        LEFT="$(JobSecondsLeft)"
        if [ -n "$LEFT" ] && [ "$LEFT" -lt $(( ITEM_TIMEOUT + 300 )) ]; then
            echo "--- [$k] stopping: $LEFT s of job wall left, need $(( ITEM_TIMEOUT + 300 ));" \
                 "$((${#LINES[@]} - k)) item(s) left unclaimed for the next job" >> "$LOG" 2>&1
            break
        fi

        mkdir "$CLAIM" 2>/dev/null || { SKIP=$((SKIP + 1)); continue; }
        echo "$TAGID $(date -Is) ${SLURM_JOB_ID:-}" > "$CLAIM/owner"   # 3rd field: the Slurm job (cluster/csail/job.sh frees claims of dead/requeued jobs by it)

        ## ONE Drake per JOB, never per item. The record's Drake is this project's pin, exported
        ## as PYTHONPATH above. A per-item `DRAKE=nightly` sentinel used to select a second
        ## install so a stage could pair two Drake versions; that is gone by decision
        ## (2026-09-19, Thomas: every arm runs on the current pin, and a version-induced
        ## regression is reported and fixed upstream rather than pinned around), and it stays
        ## gone, and so is the job-level DRAKE_ENV=crc exception (1.58.0 carries the clearance binding).
        ITEM_ENVS="$ENVS"

        { echo "--- [$k] $ID START $(date -Is)"; echo "    env $ITEM_ENVS -- $SCRIPT $ARGS"; } \
            >> "$LOG" 2>&1
        T0=$SECONDS
        ## $ENVS and $ARGS are intentionally word-split; gen_manifest.py asserts
        ## that no token in either contains whitespace.
        # shellcheck disable=SC2086
        ## -k: SIGTERM first so Python can unwind, then SIGKILL 60 s later.  Without it a
        ## solve wedged inside a C++ solver ignores the TERM and holds the worker until
        ## Slurm arrives, which is the failure the item cap exists to prevent.
        ## GVS items run PINNED to this worker's own physical cores: XLA sizes its thread
        ## pools from the CPUs a process may use (jax 0.11 ignores the threads flag), and
        ## unpinned workers approach the node's soft process limit -- cluster/cpu_slice.py
        ## says why and how. Scoped to the GVS driver on purpose: every other robot's rows
        ## were measured unpinned, and pinning them would change the record's conditions.
        ## PIN_ITEMS=1 (job-level, opt-in, default 0) pins EVERY item the same way: for
        ## many-worker CPU jobs whose items import JAX (every driver does, through the robot
        ## registries), e.g. the mobile-base geometry probe -- 32 unpinned workers on an xeon-p8
        ## node died of `pthread_create failed` (job 6386720, 2026-12-03). Never set it for a
        ## measured stage that was not measured pinned.
        PIN=()
        case "$SCRIPT" in
            scripts/gvs_arm/*) PIN=(taskset -c "$("$PY" "$REPO/cluster/cpu_slice.py" "$PROCS" "$LOCAL")") ;;
            *) [ "${PIN_ITEMS:-0}" = 1 ] && PIN=(taskset -c "$("$PY" "$REPO/cluster/cpu_slice.py" "$PROCS" "$LOCAL")") ;;
        esac
        [ ${#PIN[@]} -gt 0 ] && echo "    pinned: ${PIN[*]}" >> "$LOG" 2>&1
        ## The overrun watcher's relaunch loop (header): a launch that ends after a watcher kill
        ## (the marker is there) is relaunched and resumes; anything else ends the item as before.
        ## Every launch gets what is left of ITEM_TIMEOUT, so the item as a whole stays inside the
        ## budget the claim guard above assumed.
        WDIR="$TMPDIR/watch.$LOCAL.$ID"
        rm -rf "$WDIR"; mkdir -p "$WDIR"
        OVERRUNS=0
        while :; do
            rm -f "$WDIR/heartbeat"
            BUDGET=$(( ITEM_TIMEOUT - (SECONDS - T0) ))
            if [ "$BUDGET" -lt 60 ]; then
                echo "    item out of time after $OVERRUNS relaunch(es)" >> "$LOG" 2>&1
                STATUS=124; break
            fi
            Watch "$WDIR" "$LOG" "$ID" & WPID=$!
            env LEARNED_IK_WATCH_DIR="$WDIR" LEARNED_IK_RESUME=1 \
                LEARNED_IK_OVERRUN_FACTOR="$OVERRUN_FACTOR" $ITEM_ENVS \
                "${PIN[@]}" timeout -k 60 "$BUDGET" "$PY" -u $SCRIPT $ARGS >> "$LOG" 2>&1
            STATUS=$?
            kill "$WPID" 2>/dev/null; wait "$WPID" 2>/dev/null
            [ -f "$WDIR/killed" ] || break
            OVERRUNS=$((OVERRUNS + 1))
            if [ "$OVERRUNS" -gt "$MAX_OVERRUNS" ]; then
                echo "    giving up: more than MAX_OVERRUNS=$MAX_OVERRUNS overrun kills" >> "$LOG" 2>&1
                break
            fi
            echo "    relaunch $OVERRUNS after an overrun kill, $(date -Is)" >> "$LOG" 2>&1
        done
        [ "$STATUS" -eq 0 ] && rm -rf "$WDIR"
        if [ $STATUS -eq 0 ]; then
            touch "$MARKER"; OK=$((OK + 1))
            ## Publish the item's output to $RESULTS_ROOT, which is what
            ## collect_results.sh tars. The benchmark writes under RepoDir(),
            ## i.e. $REPO/results, because that is how the scripts locate
            ## themselves; without this copy the collection point stays empty and
            ## a stage looks like it produced nothing. The item id IS the run's
            ## tag (gen_manifest.py passes the base tag and the shard suffix the
            ## script appends reproduces it), so one glob finds the directory
            ## whichever robot it belongs to. An item whose id does NOT reproduce
            ## its tag (a --cells copy: stage SEGVFIX's ids ended `_cell16_7`,
            ## its tags did not) is published by the tag it was given, which
            ## otherwise strands its output in $REPO/results unpublished.
            TAG=$(sed -n 's/.*--tag \([^ ]*\).*/\1/p' <<< "$ARGS")
            for RD in "$REPO"/results/*/benchmark/"$ID" \
                      ${TAG:+"$REPO"/results/*/benchmark/"$TAG"}; do
                [ -d "$RD" ] || continue
                REL="${RD#"$REPO"/results/}"
                mkdir -p "$RESULTS_ROOT/$(dirname "$REL")"
                cp -r "$RD" "$RESULTS_ROOT/$(dirname "$REL")/" 2>>"$LOG"
            done
        else
            FAIL=$((FAIL + 1))
        fi
        echo "--- [$k] $ID END status $STATUS after $((SECONDS - T0)) s" >> "$LOG" 2>&1
    done

    echo "=== worker $LOCAL finished $(date -Is): OK=$OK FAIL=$FAIL SKIP=$SKIP ===" >> "$LOG" 2>&1
    cp "$LOG" "$STATE_DIR/logs/${TAGID}.log"
    printf 'OK=%d FAIL=%d SKIP=%d worker=%d procs=%d host=%s gpu=%s finished=%s\n' \
        "$OK" "$FAIL" "$SKIP" "$LOCAL" "$PROCS" "$(hostname)" \
        "${CUDA_VISIBLE_DEVICES:-none}" "$(date -Is)" \
        > "$STATE_DIR/${TAGID}.SENTINEL"
    HOME="$REAL_HOME"
    [ $FAIL -eq 0 ]
}

echo "run_items: $PROCS worker(s) on $(hostname), manifest $MANIFEST_NAME, TMPDIR=$TMPDIR"
RC=0

## --- MPS (optional) ----------------------------------------------------------
## MPS=1 starts a job-local NVIDIA MPS daemon over the node's GPUs (held exclusively).
## Without it, workers sharing a V100 are TIME-SLICED -- their batch-1 kernels never run
## side by side -- and that costs only the arm that evaluates the network: a graphed
## jacrev went 2.11 -> 8.90 ms per call at four workers per GPU, and 2.93 ms under MPS
## (cluster/cuda_graphs_contention_job.sh). A run's MPS setting therefore changes what is
## measured, like PROCS, and lands in the job log so a run can be told apart afterwards.
if [ "${MPS:-0}" = 1 ] && [ -n "$SLURM_GPUS" ]; then
    command -v nvidia-cuda-mps-control >/dev/null \
        || { echo "run_items: MPS=1 but no nvidia-cuda-mps-control on $(hostname)" >&2; exit 3; }
    export CUDA_MPS_PIPE_DIRECTORY="$TMPDIR/mps_pipe" CUDA_MPS_LOG_DIRECTORY="$TMPDIR/mps_log"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    CUDA_VISIBLE_DEVICES="$SLURM_GPUS" nvidia-cuda-mps-control -d \
        || { echo "run_items: MPS daemon failed to start" >&2; exit 3; }
    trap 'echo quit | nvidia-cuda-mps-control >/dev/null 2>&1; declare -F lik_cleanup >/dev/null && lik_cleanup' EXIT   # lik_cleanup: the verifier's per-job pycache dir
    echo "run_items: MPS daemon started over [$SLURM_GPUS]"
fi
## Wait on PIDs we collected ourselves, never on a bare `wait` and never on
## `jobs -p`. Both of those also pick up the `tee` of an `exec > >(tee ...)`
## redirection, which can never exit while the script holds its stdout -- see
## the WaitPids comment in calibrate.sh, where exactly that hung three GPU nodes.
## This script has no such redirection today; collecting PIDs keeps it correct
## if one is ever added.
WORKER_PIDS=()
for ((i = 0; i < PROCS; i++)); do Worker "$i" & WORKER_PIDS+=($!); done
for job in "${WORKER_PIDS[@]}"; do wait "$job" || RC=1; done
echo "run_items: done on $(hostname) at $(date -Is), rc=$RC"
exit $RC
