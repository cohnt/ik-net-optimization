#!/bin/bash
# SUBMIT WITH: JOB_ENV="LEARNED_IK_ROOT=\$HOME/learned-ik-mb" SC_ROOT=learned-ik-mb \
#     bash cluster/submit_job.sh cluster/mobile_probe_report_job.sh -s 4 -q xeon-p8 -T 0:30:00
# The mobile-base obstacle geometry probe's readout (scripts/report_mobile_probe.py) over the
# tree's published results, as a JOB (the login node takes no Python over results). Writes
# $ROOT/results/mobile_probe_report/{report.txt,report.json,DONE}; copy back with rsync.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
source "$ROOT/repo/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$ROOT/repo"   # code integrity (README)
OUT="$ROOT/results/mobile_probe_report"
mkdir -p "$OUT"; rm -f "$OUT/DONE"
"$ROOT/venv/bin/python" "$ROOT/repo/scripts/report_mobile_probe.py" --root "$ROOT/results" \
    --logs "$ROOT"/state/manifest_mb_probe2/logs "$ROOT"/state/manifest_mb_probe3/logs \
    --json "$OUT/report.json" > "$OUT/report.txt" 2>&1
rc=$?
echo "rc=$rc $(date -Is) $(hostname)" > "$OUT/DONE"
exit $rc
