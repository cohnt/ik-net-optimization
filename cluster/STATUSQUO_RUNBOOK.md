# Stage STATUSQUO -- CLOSED

**The status quo is ESTABLISHED (Thomas, 2026-09-21).** This file is now history, not a runbook:
the campaign ran, the tables are in `CLAUDE.md` under "The status quo measured", and
`scripts/report_statusquo.py` regenerates them. Nothing here needs doing.

Read it for: what was measured and with what invariants, the acceptance checks and their results,
the five harness defects the campaign found, and the manifest-regeneration command (whose CLI
defaults are narrower than this stage and fail silently).

## What this campaign is

The measurement that replaces every results table in `CLAUDE.md`, all of which predate the
2026-09-19 decisions: shelf-contained grasp targets (were free), shelf-contained pose at the
fingertips (the last open placement question, now decided), a **180 s** cap (was 45 s), and
an adopted SNOPT configuration (was Drake's defaults). (The campaign also ran NLopt, removed since:
`docs/closed-axes.md`. Its committed manifest keeps those lines as a record, so do not regenerate over it.)

- **16 logical runs** reported = 2 robots (Panda `n6`, iiwa `n4`) x 2 experiments x 2 protocols x 2
  solvers, 7,680 solves. The run ALSO produced 12 runs on `--target-placement free`, which
  are not part of the record -- see below.
- 480 cells each (60 targets x 8 guesses), seed 1, `--compile`, hardened scene, inset 0.10,
  `correction_cost_weight=10`, arms `learned,numerical`.
- IPOPT and SNOPT 8 shards per run.
- Rows: `mugshelf` and `posetip` are the two experiments, and there are no others. `mugfree`
  was fielded as a third row and that was the campaign's one substantive error: it is a
  vestigial SETTING of the grasp experiment, not an experiment (Thomas, 2026-09-21:
  *"preserving old settings and old experimental setups is contrary to that mission"*).
  Dropped from the stage in `0f293d6`; `stage_STATUSQUO`'s selftest now refuses a
  non-contained placement and `report_statusquo.py` refuses one at load time.
- No settings axis: each solver runs its adopted configuration, which is now its default. The
  selftest refuses any `--set` other than the correction penalty.

## Commands, in order

```bash
python cluster/gen_manifest.py --selftest

cluster/stage_code.sh                    # refuses while a run_items/train job is live
cluster/submit_bench.sh manifest_stageSTATUSQUO.txt 4      # 4 jobs, 48 h wall, PROCS=8

# monitoring (safe to run any time, from anywhere)
cluster/collect_results.sh --status      # done vs claimed per manifest
source cluster/ssh_common.sh && sc_run 'LLstat'

# mop-up, ONLY once the queue is idle: clears claims with no .done, then resubmit
cluster/collect_results.sh --reclaim manifest_stageSTATUSQUO
cluster/submit_bench.sh manifest_stageSTATUSQUO.txt 4

# collect, merge shards, report
cluster/collect_results.sh
python cluster/merge_shard_summaries.py <staging>/results
python scripts/report_statusquo.py '<staging>/results/*/benchmark/sc_STATUSQUO_*/summary.json'
```

**Resuming is free and is the designed mechanism**: items are claimed with an atomic
`mkdir <id>.claim` and completed with `<id>.done`, so re-submitting the same manifest drains
whatever is left, from any number of jobs started at any time. A pause needs no action at all —
running jobs keep going, and nothing here depends on this session staying alive.

## Progress

**CAMPAIGN COMPLETE, 2026-09-20 16:26 ET.** 480/480 items, 36/36 logical runs merged with zero
failures, 17,280 solves -- of which **the RECORD is 24 runs / 11,520 solves: two robots x TWO
experiments (grasp and pose, both shelf-contained at the fingertips) x two protocols x three
solvers.** The other 12 runs were `--target-placement free`, a vestigial SETTING of the grasp
experiment rather than a third experiment; the data is on disk and is not reported, the stage no
longer fields it, and the selftest refuses a non-contained placement. Thomas, 2026-09-21: gathering
it was fine on an idle cluster, but *"the intent of status quo was in part to select the experiments
we care about"*. Ran 2026-09-19 21:47 -> 2026-09-20 16:26, ~18.7 h wall on jobs
5681825-5681828 (4 nodes x `PROCS=8`). No stale claims, no errors, no reclaims needed, and the
"don't claim what the job cannot finish" guard never had to fire on a 48 h job.

- [x] Local plumbing, stage, reporter committed. Cluster: one Drake (the pin), code staged, smoke
      passed on debug-gpu.
- [x] All items complete. IPOPT and SNOPT items ran ~16 min.
- [x] Collected, merged, promoted: 36/36.
- [x] **ALL ACCEPTANCE CHECKS PASS.** The decisive one: iiwa `n4` contained grasp under IPOPT
      reproduces `sc_CAP_iiwa_n4_mug_180_{native,paired}` **exactly** -- learned 447/453, joint space
      442/442, `grid_hash fa692df81e7d-mug` both sides, delta +0 on all four numbers -- validating the
      new stage, the raised caps and the Drake pin at once. Also: every row 480 cells on both arms;
      `median_start_q_error` 0.0 on every paired row; joint space identical between protocols on every
      solver x row pair; provenance uniform (one Drake `0.0.20260918`, `Major step limit = 0.5`
      emitted everywhere it should be).
- [x] Reported in full, all three flag criteria answered.
- [x] `CLAUDE.md` results tables replaced; the 45 s / free-grasp tables and stage SOLVER2's success
      table deleted rather than accumulated.

## Results, in one place

**IPOPT, the status quo's 8 rows: six decisive learned wins, two ties, no losses.** Every pose row on
both robots (p 2.9e-37 to 4.6e-68); Panda contained grasp +148/+153 cells; iiwa contained grasp a tie
at 447/453 v 442. **SNOPT: four wins, two ties, two losses** (both iiwa contained grasp) -- one
solver-dependent verdict.

**Three findings worth carrying forward.** The rescue rate is 82-99% on every IPOPT row, with
157-263 joint-space failures available to rescue under containment against 23-27 free. The cap effect
is entirely on grasp rows (+5 to +55 for IPOPT, exactly +0 on every pose row), which is both the
IPOPT-SNOPT widening mechanism and the campaign's tightest reproducibility check.

## Harness defects this campaign found and fixed

1. **`--reclaim`'s guard had never refused anything.** It filtered `squeue -n run_items.sh`, a name no
   job carries (`submit_bench.sh` sets `lik_bench_<manifest>`), so `BUSY` was unconditionally 0 and a
   mop-up during a live campaign would have cleared claims from under 32 working workers. Now scoped
   to `lik_bench_$MANIFEST_NAME`, verified live in both directions.
2. **The merger could only see two staging directories.** Items ran 27-144 min against hourly
   collections, so one row's shards landed across three collections and it reported 22 of 24 missing
   from directories that existed. `--also` is `action=append`; it now gets every prior directory.

(Defects 3-5 concerned the NLopt column only and left with it.)

## Acceptance checks, all free

- **iiwa `n4` contained grasp under IPOPT must reproduce `sc_CAP_iiwa_n4_mug_180_{native,paired}`**:
  learned 447 / 453, joint space 442, **0 timeouts**, same `grid_hash`. The one row already
  measured at the new status quo, so it checks the new stage, the raised caps and the Drake pin
  at once. **If this row disagrees, stop and diagnose before reading anything else.**
- Other rows pair cell-for-cell against their 45 s counterparts at the same adopted setting:
  IPOPT vs `sc_SOLVER2_*_ipopt_*_480_45_*`, SNOPT vs `sc_SNOPTCOMBO_*_mstep0p5`.
- `median_start_q_error` 0.0 exactly under `paired`; joint space bit-identical between protocols.
- Reproducibility band: +/-2 cells per row at 480 with a cap-bound population, 0 where a row has
  no timeouts.

## The three flag criteria, pre-registered

`scripts/report_statusquo.py` evaluates these; they are not judgement calls.

1. **Any learned-vs-joint-space verdict moving** between 45 s and 180 s. Expected: iiwa
   contained grasp joint-space-win -> tie; Panda contained grasp stays a decisive learned win
   with a growing margin (12/43 learned timeouts at 45 s).
2. **The IPOPT-vs-SNOPT gap widening.** IPOPT's learned-arm failures are mostly wall-clock
   while only 3.6% of SNOPT's are the time limit, so a 4x cap should help IPOPT much more. The
   ordering is predicted; its SIZE is the reported quantity.

## Known follow-ups, deliberately not in this campaign

- **Re-measuring the chart ladder at 180 s**: available, **low priority**. Declined because
  nothing touching the charts changed and the rungs are chosen by the gain ceiling, not by
  cells. Worth reconsidering only if these tables show heavy timeouts, since that is the regime
  where the cap-dependent half of the depth mechanism does the work.
- **Analytic baselines**: the Panda has `analytic`/`analytic8` arms; the iiwa has no analytic
  program at all. Fielding them is future work or possibly not done at all.
- **Pose placement** is decided (shelf / fingertips, both tasks), so there is no open
  placement question.
