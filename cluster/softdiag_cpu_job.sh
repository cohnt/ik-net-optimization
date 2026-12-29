#!/bin/bash
# SUBMIT WITH: bash cluster/submit_job.sh cluster/softdiag_cpu_job.sh -s 48 -q xeon-p8 -T 2:00:00 -J lik_softdiag
# Stage SOFTDIAG, CPU half (docs/notes-mobile-base.md; scripts/svgd/probe_runaway_coupling.py): why
# learned + AL-SVGD collapses on the soft PCS arm with the mobile base. One item per worker, one
# physical core each, no GPU, no full solve (every cell stops after one or two outer checks).
#
# SOFTDIAG_SET=arms (JOB_ENV) runs the CAUSAL half instead: full solves of 24 FULLB cells (soft12 pose
# none uniform, targets 0 / 20 / 40) under the pin, `iso1e3` and no kernel, stopped by a STEP cap
# (40 outer checks; a guarded rigid arm needs ~10) and not by a clock, so the eager CPU step's speed
# cannot decide a cell. A STATED DEVIATION from "benchmarks have to use GPU": only on Tommy's OK.
#
# ============================ STANDING REMINDER ============================
# If even REMOTELY unsure about a SuperCloud action, STOP and ask Thomas.
# ===========================================================================
#
# Read: $ROOT/softdiag/<stamp>/job.log (one rc line per item), <item>.log, *.jsonl (the data).
source /etc/profile
set -uo pipefail

ROOT="${LEARNED_IK_ROOT:-$HOME/learned-ik}"
REPO="$ROOT/repo"
source "$REPO/cluster/verify_staged_tree.sh" || exit 1; lik_job_check "$REPO"   # code integrity (README)
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/softdiag/$STAMP"
mkdir -p "$OUT"
exec > >(tee "$OUT/job.log") 2>&1

export HOME="${TMPDIR:-/tmp}/home.softdiag"
mkdir -p "$HOME/.cache"
ln -sfn "$ROOT/home/.cache/ikflow" "$HOME/.cache/ikflow" 2>/dev/null || true
ln -sfn "$ROOT/home/.cache/drake" "$HOME/.cache/drake" 2>/dev/null || true
export PYTHONPATH="$ROOT/drake/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$ROOT/sysdeps/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DRAKE_NUM_THREADS=1
export TQDM_DISABLE=1 PYTHONUNBUFFERED=1 GVS_ARM_XLA_THREADS=1 CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl.softdiag"
mkdir -p "$MPLCONFIGDIR"
PY="$ROOT/venv/bin/python"
cd "$REPO" || { echo "no repo at $REPO"; exit 1; }
hostname; date -Is
echo "staged commit: $(cat .staged-commit 2>/dev/null || echo UNKNOWN)"

PROBE="scripts/svgd/probe_runaway_coupling.py"
WRAP="scripts/svgd/softdiag_bench.py"
SOFT="scripts/soft_arm/soft_arm_benchmark.py"
# FULLB's own options for the row, minus the GPU ones (no --compile, no captured graphs): same grid.
COMMON="--targets 60 --guesses 8 --wall-time 600 --arms learned --seed 1 --start native --solver svgd \
--target-placement shelf --placement-point fingertips --config latent --set correction_cost_weight=10.0 \
--scene mobile --shelf-inset 0.1 --set svgd_collision_backend=clearances --set svgd_kernel=bcz \
--set svgd_rho=100000 --set svgd_paired_init=native --set svgd_gn_lm=10 --set svgd_lr=0.3 \
--set svgd_stop_patience=3 --target-cache results/target_grid_cache"
SOFTARGS="$COMMON --rung soft12 --checkpoint models/soft12/soft12__n6__step620000.pkl"
PANDAARGS="$COMMON --checkpoint models/panda/panda__n6__step620000.pkl"
SCREWARGS="$COMMON --robot screw7_p050 --checkpoint models/screw7_p050/screw7_p050__n6__step620000.pkl"
ONE="--set svgd_outer_iters=1 --set svgd_inner_iters=1"     # the probe runs in front of the swarm
TWO="--set svgd_outer_iters=2"

cells() {   # cells <shard> <of> <guesses...>: the targets t = shard (mod of), at those guesses
    local k=$1 n=$2 out="" t g; shift 2
    for ((t = k; t < 60; t += n)); do for g in "$@"; do out="$out,$t:$g"; done; done
    echo "${out#,}"
}

ITEMS=()    # "name|command"
add() { ITEMS+=("$1|$2"); }
census() {  # census <name> <driver> <args> <task> <rule> <shards> <patch> <guesses...>
    local name=$1 drv=$2 args=$3 task=$4 rule=$5 n=$6 patch=$7 k; shift 7
    for ((k = 0; k < n; k++)); do
        add "census_${name}_$k" "$PROBE probe --out $OUT/census_$name.$k.jsonl --patch $patch --driver $drv $args --task $task --base-start $rule --tag mb_SOFTDIAGCPU_${name}_$k --cells $(cells "$k" "$n" "$@") $ONE"
    done
}
case "${SOFTDIAG_SET:-census}" in
census)
census soft12_pose_uniform "$SOFT" "$SOFTARGS" pose uniform 6 off 0 1
census soft12_pose_facing  "$SOFT" "$SOFTARGS" pose facing  6 off 0 1
census soft12_mug_uniform  "$SOFT" "$SOFTARGS" mug  uniform 6 off 0 1
census soft12_mug_facing   "$SOFT" "$SOFTARGS" mug  facing  6 off 0 1
census soft12_pose_uniform_inside "$SOFT" "$SOFTARGS" pose uniform 3 inside 0
census panda_pose_uniform  scripts/panda/panda_benchmark.py "$PANDAARGS" pose uniform 3 off 0
census screw_pose_uniform  scripts/screw_arm/screw_arm_benchmark.py "$SCREWARGS" pose uniform 3 off 0
# Rollouts: uniform cells of the GPU half's targets; facing targets FULLB solved 0/8 (4, 17) and 8/8 (1, 9).
roll() { add "roll_$1" "$PROBE probe --out $OUT/roll_$1.jsonl --steps 10 --driver $SOFT $SOFTARGS --task $2 --base-start $3 --tag mb_SOFTDIAGCPU_roll_$1 --cells $4 $ONE"; }
roll pose_uniform_a pose uniform 0:0,0:1
roll pose_uniform_b pose uniform 20:0,20:1
roll pose_uniform_c pose uniform 40:0,40:1
roll pose_facing_fail pose facing 4:0,17:0
roll pose_facing_ok   pose facing 1:0,9:0
roll mug_uniform      mug  uniform 0:0,20:0
# The wrapper against the plain driver, and each patch firing.
chk() { add "chk_$1" "$2 $SOFTARGS --task pose --base-start uniform --tag mb_SOFTDIAGCPU_chk_$1 --cells 0:0,20:0 $TWO"; }
chk plain "$SOFT"
for m in off iso1e3 iso10 inside; do chk "$m" "$WRAP --softdiag $m --driver $SOFT"; done
# The literal-bug check.
add test_mobile_svgd "tests/test_mobile_svgd.py"
add parity "$PROBE parity"
;;
arms)
    for m in pin iso1e3 none; do for t in 0 20 40; do for g in 0 2 4 6; do
        P=off; X=""; [ "$m" = iso1e3 ] && P=iso1e3; [ "$m" = none ] && X="--set svgd_kernel=none"
        add "arms_${m}_t${t}_g$g" "$WRAP --softdiag $P --driver $SOFT $SOFTARGS --task pose --base-start uniform --tag mb_SOFTDIAGCPU_arms_${m}_t${t}_g$g --cells $t:$g,$t:$((g + 1)) --set svgd_outer_iters=40 $X"
    done; done; done
;;
*) echo "SOFTDIAG_SET must be census or arms"; exit 2 ;;
esac

N=${#ITEMS[@]}
echo "$N items, one physical core each"
PIDS=(); NAMES=()
for ((i = 0; i < N; i++)); do
    NAME="${ITEMS[$i]%%|*}"; CMD="${ITEMS[$i]#*|}"
    # shellcheck disable=SC2086  # CMD is a flat argument list with no spaces inside any argument
    SOFTDIAG_LOG="$OUT/solves_$NAME.jsonl" taskset -c "$("$PY" cluster/cpu_slice.py "$N" "$i")" \
        timeout 6000 "$PY" -u $CMD > "$OUT/$NAME.log" 2>&1 &
    PIDS+=($!); NAMES+=("$NAME")
done
FAILED=0
for ((i = 0; i < N; i++)); do          # never a bare `wait`: the tee above would hold it forever
    wait "${PIDS[$i]}"; rc=$?
    echo "${NAMES[$i]} rc=$rc $(date +%H:%M:%S)"
    [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
done
B="results/soft12/benchmark"
if [ "${SOFTDIAG_SET:-census}" = census ]; then
    "$PY" "$PROBE" compare "$B/mb_SOFTDIAGCPU_chk_plain/summary.json" "$B/mb_SOFTDIAGCPU_chk_off/summary.json" \
        || FAILED=$((FAILED + 1))
else
    for NAME in "${NAMES[@]}"; do cp "$B/mb_SOFTDIAGCPU_$NAME/summary.json" "$OUT/$NAME.summary.json" || FAILED=$((FAILED + 1)); done
fi
echo "===== softdiag_cpu complete at $(date -Is): $FAILED of $N item(s) failed; $OUT ====="
[ "$FAILED" -eq 0 ]
