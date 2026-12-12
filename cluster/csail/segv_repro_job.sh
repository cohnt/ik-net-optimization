#!/bin/bash
# JOB PAYLOAD (CPU, tig-cpu): the SEGV2 concurrent-repro. Replays the clearance crash traces that stage SEGV2 left
# on the cluster (results of root $TRACE_C12, logs/clearance_trace/) through Drake's CalcRobotClearances, on
# --threads 8 (as recorded) and on --threads 1 (the control), --repeats 20 each, ONE PROCESS PER (trace, threads),
# so a crash on one cannot hide the others. Submitted by submit_segv_repro.sh.
#
# Question: the local replays (one core, taskset -c 0) never segfault, even on 8 threads; on the cluster the
# same batches segfaulted with 8 threads on 8 real cores. A crash here on 8 threads and none on 1 thread
# confirms a race inside Drake's concurrent CalcRobotClearances.
#
# The traces are DATA: read from the cluster copy under the trace root's logs/ (never re-shipped), loaded with
# allow_pickle=False by the staged replay script. Each one's sha256 is logged, to compare with the laptop's copy.
# Per process the log records the rc (139 = SIGSEGV) and the last "repeat N start" line (the call it hit).
# Sentinel: $LIK_ROOT/segv_repro.<jobid>.DONE, "DONE" when every replay ran (whatever their rc), "FAIL ..." else.
set -uo pipefail
HERE="${LIK_ROOT:?LIK_ROOT unset}/repo/cluster/csail"
. "$HERE/job_lib.sh"          # ulimit -c 0 at source time: no core files
lik_need TRACE_C12
lik_start
lik_machine_record
SENT="$LIK_ROOT/segv_repro.$JOBTAG.DONE"; rm -f "$SENT"
fail() { echo "REPRO FAILED: $1"; echo "FAIL $1" > "$SENT"; exit "${2:-1}"; }

TDIR="$LIK_CS_ROOT/roots/$TRACE_C12/logs/clearance_trace"
## The three distinct crash batches (the obst64 shard2 pair is bitwise identical: one of them).
TRACES=(
  "mb_SEGV2_screw7_p050_n6_mug_obst64_uniform_svgdL_shard2of10/last_batch.improbablex001.598695.npz"
  "mb_SEGV2_screw7_p050_n6_mug_none_uniform_svgdL_shard2of10/last_batch.torralba-3090-2.1296990.npz"
  "mb_SEGV2_screw7_p050_n6_mug_none_uniform_svgdL_shard3of10/last_batch.improbablex004.1257149.npz"
)
for t in "${TRACES[@]}"; do
    [ -f "$TDIR/$t" ] && [ ! -L "$TDIR/$t" ] || fail "trace missing or a symlink: $TDIR/$t" 2
    echo "trace sha256 $(sha256sum "$TDIR/$t" | cut -d' ' -f1) $t"
done
echo "cpu: $(lscpu | sed -n 's/^Model name: *//p' | head -1); nproc $(nproc); allowed $(grep Cpus_allowed_list /proc/self/status | cut -f2)"

RH="$TMPDIR/home.repro"; mkdir -p "$RH/.cache"
ln -sfn /opt/lik/home/.cache/drake "$RH/.cache/drake"
SUMMARY="$LOGD/segv_repro_summary.txt"; : > "$SUMMARY"
REPEATS="${REPEATS:-20}"
for th in 8 1; do
    for t in "${TRACES[@]}"; do
        tag="$(basename "$(dirname "$t")" | sed 's/^mb_SEGV2_screw7_p050_n6_//')_t$th"
        log="$LOGD/replay_$tag.log"
        echo "===== $tag: --threads $th --repeats $REPEATS at $(date -Is)"
        lik_container env "HOME=$RH" "PYTHONFAULTHANDLER=1" "PYTHONPYCACHEPREFIX=$PYTHONPYCACHEPREFIX" \
            /opt/lik/venv/bin/python -u "$REPO/scripts/svgd/replay_clearance_trace.py" "$TDIR/$t" \
            --threads "$th" --repeats "$REPEATS" --keep-going > "$log" 2>&1
        rc=$?
        last=$(grep -o 'repeat [0-9]* start' "$log" | tail -1)
        ends=$(grep -c 'repeat [0-9]* end' "$log")
        raised=$(grep -c 'repeat [0-9]* end: RuntimeError' "$log")
        line="$tag rc=$rc last_started='${last:-none}' repeats_ended=$ends raised_caught=$raised host=$(hostname -s)"
        echo "$line" | tee -a "$SUMMARY"
        grep -E "Fatal Python error|survived" "$log" | head -3
    done
done
echo "DONE" > "$SENT"
echo "===== segv repro done on $(hostname) at $(date -Is) ====="
cat "$SUMMARY"
