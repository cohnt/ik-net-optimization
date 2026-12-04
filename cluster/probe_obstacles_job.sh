#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/probe_obstacles_job.sh [LLsub args] (env vars via JOB_ENV="A=b"); a bare LLsub refuses at job start (README "Code integrity").
# The obstacle campaign's GEOMETRY-ONLY probe (scripts/probe_obstacles.py --prepare-only runs: no
# solve, no compile) for a set of rows x scene configurations, in PARALLEL on one CPU node, one
# process per (row, config), each with its own --out (the probe's summary.json is not safe to
# share). Then the named test files (default: the obstacle files' fast tier), one at a time.
# A measurement of the SCENE, not of any method, so it runs on a real partition (xeon-p8), not debug.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
#   JOB_ENV="LEARNED_IK_ROOT=\$HOME/learned-ik-pilc PROBE_ROWS=cusp7:mug,cusp7:pose" \
#   SC_ROOT=learned-ik-pilc bash cluster/submit_job.sh cluster/probe_obstacles_job.sh \
#       -s 48 -q xeon-p8 -T 2:00:00 -J pilc_probe
#
# Read: $ROOT/probe_obstacles/<stamp>/summary.jsonl (one probe entry per line), per-run
# <row>_<config>/ (the probe's summary.json + prepare.json copy, and log.txt), tests.tsv.
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity: tree == laptop manifest (README)
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/probe_obstacles/$STAMP"
mkdir -p "$OUT"
exec > >(tee "$OUT/job.log") 2>&1

PROBE_ROWS="${PROBE_ROWS:-cusp7:mug,cusp7:pose}"
PROBE_CONFIGS="${PROBE_CONFIGS:-rung0,obst8,obst16,obst32,obst64,pillars_r040,pillars_r080,pillars_r120}"
TEST_FILES="${TEST_FILES:-tests/test_obstacles.py tests/test_obstacle_benchmark.py tests/test_report_obstacles.py}"

export HOME="${TMPDIR:-/tmp}/home.probe_obstacles"
mkdir -p "$HOME/.cache"
ln -sfn "$ROOT/home/.cache/ikflow" "$HOME/.cache/ikflow" 2>/dev/null || true
ln -sfn "$ROOT/home/.cache/drake" "$HOME/.cache/drake" 2>/dev/null || true
export PYTHONPATH="$ROOT/drake/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1 GVS_ARM_XLA_THREADS=1
export CUDA_VISIBLE_DEVICES=""          # geometry only: no GPU on xeon-p8, and none wanted
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl.probe_obstacles"
mkdir -p "$MPLCONFIGDIR"
PY="$ROOT/venv/bin/python"
cd "$REPO" || { echo "no repo at $REPO"; exit 1; }

hostname; date -Is; nproc
echo "staged commit: $(cat .staged-commit 2>/dev/null || echo UNKNOWN)"
echo "rows: $PROBE_ROWS"; echo "configs: $PROBE_CONFIGS"; echo "tests: $TEST_FILES"

PIDS=()
for row in ${PROBE_ROWS//,/ }; do
    for cfg in ${PROBE_CONFIGS//,/ }; do
        d="$OUT/${row/:/_}_$cfg"; mkdir -p "$d"
        "$PY" -u scripts/probe_obstacles.py --rows "$row" --configs "$cfg" --out "$d" > "$d/log.txt" 2>&1 &
        PIDS+=($!)
    done
done
echo "launched ${#PIDS[@]} probe process(es) at $(date -Is)"

printf "file\trc\tseconds\n" > "$OUT/tests.tsv"
TFAIL=0
for f in $TEST_FILES; do
    name="$(basename "$f" .py)"; t0=$(date +%s)
    "$PY" -u "$f" > "$OUT/test_$name.log" 2>&1; rc=$?
    printf "%s\t%s\t%s\n" "$name" "$rc" "$(( $(date +%s) - t0 ))" | tee -a "$OUT/tests.tsv"
    [ "$rc" -eq 0 ] || TFAIL=$((TFAIL + 1))
done

PFAIL=0
for p in "${PIDS[@]}"; do wait "$p" || PFAIL=$((PFAIL + 1)); done   # named pids: a bare wait hangs under the tee
: > "$OUT/summary.jsonl"
for s in "$OUT"/*/summary.json; do
    [ -f "$s" ] && "$PY" -c 'import json,sys; [print(json.dumps(e)) for e in json.load(open(sys.argv[1]))]' "$s" >> "$OUT/summary.jsonl"
done
echo "===== probe_obstacles complete at $(date -Is): $PFAIL probe process(es) failed, $TFAIL test file(s) failed; $(wc -l < "$OUT/summary.jsonl") entries in $OUT/summary.jsonl ====="
