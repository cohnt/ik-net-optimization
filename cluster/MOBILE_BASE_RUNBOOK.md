# Mobile-base runbook (branch `mobile-base`)

Design and rulings: `docs/notes-mobile-base.md`. Cluster ops: `cluster/CSAIL_RUNBOOK.md` (load the
`csail-cluster` skill first, every session). Each submission is cleared through learned-ik-orchestrator
(cluster, partition, GPU type, count, prefix `mb_`, duration), and Thomas OKs the pilot.

## Items

`python cluster/csail/gen_mobile_manifest.py {smoke,pilot} -o cluster/csail/manifest_mb_<stage>.txt`
(FULL and SCSMOKE go to `cluster/manifest_mb_<stage>.txt`, where SuperCloud's submitters read them)
(committed outputs; regenerate, never hand-edit).
- Each item is a record item with the scene swapped. IPOPT is stage REMEASURE's run (both arms in one
  process). AL-SVGD is the pin, R29 `pin4` / R30 `pin4kq`, with the kernel `bcz` (learned) / `bq` (joint
  space) in separate runs on the same grid.
- `--scene mobile --base-start {uniform,facing,home}`.
- 180 s, lifted budgets, `--compile --set flow_cuda_graph=True`, native starts, seed 1.

| stage | items | cells | what |
| --- | --- | --- | --- |
| `mb_SMOKE_` | 9 | 36 | plumbing: Panda pose, screw grasp, soft PCS pose; facing; 2x2, 60 s |
| `mb_PILOT_` | 72 | 6,144 | 4 robots x grasp/pose x 3 rules x {ipopt, svgdL, svgdJ}; 16 x 4 |
| `mb_FULL_` | 304 (72 runs) | 46,080 | the pilot at the record's 60 x 8; sharded, heaviest first |

**FULL sizing (from the pilot, 2026-12-01).**
- Cell time is the pilot's x 7.5: about 554 GPU-h, and about 630 with the pilot's 14% overhead.
- Half of it (277 h) is learned AL-SVGD on home/uniform, almost all clock stops.
- Shards per (combo, rule) are in `SHARDS`: the fewest divisors of 60 that keep the slowest
  shard at or under about 4 h, inside the 8 h ITEM_TIMEOUT.
- The mobile shard/merge path is a verified no-op. `cluster/verify_sharding.sh` was run with the
  mobile flags (Panda pose, uniform, IPOPT, 2 x 2, 2 shards): every record is identical.

## FULL on SuperCloud volta (Thomas, 2026-12-01: "Proceed"; this stage only)

- **Why volta:** the pilot's CSAIL concurrency (about 1.2 GPUs) would take weeks and run into CSAIL's
  Dec 7 maintenance. This overrides the 2026-11-25 "not volta" ruling for FULL only.
- **Hardware:** all 304 items run on V100, and no pilot (3090) row is mixed in. The 180 s clock binds
  many far-start rows, so success there depends on the hardware.
- **Tree:** `~/learned-ik-mb`, made with `bash cluster/make_tree.sh learned-ik-mb`. Its venv, drake
  and sysdeps link read-only into `~/learned-ik` (obstacles' tree; never stage into it). Job prefix
  `mb`. Remove the tree only with Tommy's OK.
- **Stage:** `SC_ROOT=learned-ik-mb bash cluster/stage_code.sh`. Its iiwa lemon-haze line is
  irrelevant here, since FULL uses `n4`.
- **Smoke** (debug-gpu, one item, about 20 min):
  `JOB_ENV="LEARNED_IK_ROOT=\$HOME/learned-ik-mb MANIFEST=cluster/manifest_mb_scsmoke2.txt PROCS=2 MPS=0 ITEM_TIMEOUT=1800 PYTHONFAULTHANDLER=1"
  SC_ROOT=learned-ik-mb bash cluster/submit_job.sh cluster/run_items.sh -g volta:2 -s 40 -q debug-gpu -T 0:40:00` (ITEM_TIMEOUT: run_items will not claim with less than ITEM_TIMEOUT + 300 s of job wall left)
- **Submit** (4 nodes, chained behind OBSTV64RF, as the orchestrator set it):
  `SC_ROOT=learned-ik-mb PROCS=2 MPS=0 WALL=90:00:00 DEPENDENCY=afterany:6371425:6371426:6371427:6371428
  bash cluster/submit_bench.sh manifest_mb_full.txt 4`
- **Reports to the orchestrator:** the job IDs; a first-hour V100 rate with a revised projection;
  an alert if the projection passes 800 GPU-h or ends after Dec 7 12:00.

## FULLB: the mobile FULL at option B (Tommy, 2026-12-09: "Let's do B")

- **Design:** 5 robots x grasp/pose x {none, obst64, pillars r120} x {uniform, facing} x
  {ipopt (L+JS), svgdL, svgdLC (`svgd_runaway_check=step_fused`), svgdJ}, 60 x 8. That is 240 runs
  and 1270 items (`python cluster/csail/gen_mobile_manifest.py fullb -o cluster/manifest_mb_fullb.txt`).
  Targets are READ from the verified grid cache (`--target-cache results/target_grid_cache`). The
  cache must sit in the staged tree's `results/`, which staging never touches.
- **Sizing (2026-12-09): ~1700 GPU-h (range ~1400-2100).**
  - Mobile per-cell seconds: svgdL and svgdLC from SVGDV on V100. ipopt and svgdJ from the pilot on
    3090, with non-capped cells x 0.77 and capped cells kept. cusp7 is screw scaled by the
    fixed-base ratio.
  - Obstacle levels: each cell x the fixed-base V100 rung / rung-0 factor per arm, capped at the
    clock.
  - Cells come to 1651 GPU-h, or 1363 with an additive variant, plus ~65 GPU-h of item overhead.
    Orchestrator threshold: <= ~3000 GPU-h.
- **Grant:** SC xeon-g6-volta, <= 4 nodes, PROCS=2, MPS=0, walls <= 4-04:00:00, every job ending
  before the Jan 11 2027 evening maintenance.
- **Smoke:** `cluster/manifest_mb_smokeb.txt`, 5 FULLB lines at one target and a 60 s clock (debug-gpu,
  PROCS=2, ITEM_TIMEOUT=1500, 1:15).
- **Submit:** `SC_ROOT=learned-ik-mb PROCS=2 MPS=0 WALL=4-04:00:00 bash cluster/submit_bench.sh
  manifest_mb_fullb.txt 4`, then two waves of 4 more with `DEPENDENCY=afterany:<job>`, one per
  first-wave job. run_items.sh's default 8 h ITEM_TIMEOUT applies: an item is <= ~4 GPU-h by sizing.

## FULLB mop-up, guarded (Thomas 2026-12-13: "Restage with the guard. The mixing is acceptable to me.")

- **Scope:** only the items FULLB's workers left dead: 23 at 2026-12-17 14:42 (re-list after wave 3).
  21 screw svgdL uniform segfaults (wave 1, 518 cells left); screw pose r120 facing svgdL shard1of3
  (wave 2, status 139 after 1689 s, ~109 cells left); panda grasp none uniform svgdLC shard4of6
  (wave 2, status 124 after 28800 s, hung before its first cell, cause unknown, 80 cells). No clean-row re-run. Their written cells stay as recorded
  (code dca68e6, no FCL guard); the rest run with both guards (svgd rows 16421f5, verification
  d27f410, merged at e559da8).
- **The opt-in is REVERTED (2026-12-21, step 7):** `LEARNED_IK_RESUME_ACROSS_COMMIT` no longer exists; a
  resume at another commit refuses again. This section is history.
- **Why a mop-up manifest:** each cells JSONL's header records the commit, and a resume at another
  commit refuses. The mop-up items carry `LEARNED_IK_RESUME_ACROSS_COMMIT=1` (src/benchmark.py),
  which admits a commit change and nothing else and logs `commit` / `commit_from` in
  `metadata["resume"]` (`records_loaded` = cells from the old code). New manifest = fresh state
  dir: FULLB's own 21 claims stay open as the record of the crash, no `--reclaim`.
- **Steps, once no `mb_bench_manifest_mb_fullb` job is pending or running:**
  1. List open FULLB claims (all dead then) into an ids file; record any new deaths' END status.
  2. `python cluster/make_mopup_manifest.py cluster/manifest_mb_fullb.txt <ids> -o
     cluster/manifest_mb_fullbm.txt --env LEARNED_IK_RESUME_ACROSS_COMMIT=1
     --first mb_FULLB_panda_n6_mug_none_uniform_svgdLC_shard4of6`; commit, push; run_fast.
  3. `SC_ROOT=learned-ik-mb bash cluster/collect_results.sh --stage FULLB` (before the restage).
  4. `SC_ROOT=learned-ik-mb bash cluster/stage_code.sh`.
  5. Send the orchestrator the submission, then
     `SC_ROOT=learned-ik-mb PROCS=2 MPS=0 WALL=14:00:00 ITEM_TIMEOUT=14400 bash cluster/submit_bench.sh manifest_mb_fullbm.txt 2`.
  6. Collect (`--stage FULLB`), condense, merge and summarise; check the 23 summaries carry
     `metadata["resume"]` events with `commit`, `commit_from`, `records_loaded`.
  7. **Revert the opt-in** (DONE 2026-12-21, before the merge into main): revert 47e4cc4's
     `src/benchmark.py` and `tests/test_cell_resume.py` changes on mobile-base, run_fast, push,
     tell the orchestrator. BEFORE mobile-base next merges into main, so the opt-in never reaches
     main. `make_mopup_manifest.py` and this section stay as history.
- **Size (23 items, ~707 cells):** ~26 GPU-h (166 s/cell measured on uniform, ~67 s restart), ~6.5 h on
  2 nodes. ITEM_TIMEOUT 4 h, not the default 8 h: the longest item is ~2.2 h, and run_items claims only
  with ITEM_TIMEOUT + 300 s of wall left, so at 8 h the last items of a 14 h job would go unclaimed if
  the panda item hung again. A drained job exits.

## FULLB guard re-run (FULLG + probe FULLGP; Tommy 2026-12-17, via learned-ik-orchestrator)

- **Why:** the mop-up showed the FCL guard is NOT inert on screw uniform learned AL-SVGD: old cells
  (dca68e6, unguarded) 0/2362 feasible, all clock-stopped, the swarm redrawn every iteration; new
  cells (01c46f7, guarded) 518/518 feasible at ~1.3 s. The 6 merged rows mix both and are void.
- **`cluster/manifest_mb_fullg.txt`**, 137 items, no cross-commit resume, at 27bfa86 or later:
  - the 2 unsharded Panda obst64 facing svgdLC items, whole (their short target errored at FULLB:
    the warm-up gap fixed in 27bfa86), tag `mb_FULLG_`;
  - A: the 6 screw uniform svgdL rows, every shard, tag `mb_FULLG_` (replace FULLB's rows);
  - B: one shard (`--shard 0/10`: targets 0, 10, ..., 50, 48 cells) of each other AL-SVGD row with
    >= 24 clock stops at FULLB (75 rows), tag `mb_FULLGP_`, to compare with FULLB's cells on the
    same targets. Whether to re-run more (option C) is Tommy's call after this readout.
  - Built with `make_mopup_manifest.py --retag mb_FULLB_ mb_FULLG_|mb_FULLGP_ [--reshard 0/10]`
    from ids in results/fullb_monitor/guard_{A_P,B}.txt (two runs, concatenated).
- **Submit:** `SC_ROOT=learned-ik-mb PROCS=2 MPS=0 WALL=24:00:00 ITEM_TIMEOUT=14400 bash
  cluster/submit_bench.sh manifest_mb_fullg.txt 4`. Upper bound at FULLB's walls ~120 GPU-h
  (B 114); report to the orchestrator if B passes 150 GPU-h.
- **Ran** 6533717-20, 2026-12-17 23:48 to 12-18 10:22, 137/137 status 0, 82.9 GPU-h. Collected
  `--stage FULLG` (8 rows merged) and `--stage FULLGP` (probes stay in staging, unmerged by design).
- **Readout** (`results/fullb_monitor/readout_fullg.py`; identical cells, grid_hash and scene checked;
  changed = exact McNemar p < 0.05): A 6/6 changed (screw uniform svgdL 50-161 -> 479-480 of 480,
  clock stops 319-430 -> 0-1); the 2 Panda rows 472 -> 472. B: 23 of 75 changed, all upward (19
  svgdL: every cusp7/iiwa uniform row, Panda pose uniform, screw pose facing none/obst64, soft12 mug
  facing none/obst64; 4 screw uniform svgdLC). No svgdJ row moved; soft12 uniform svgdL stays 0/48.
  On the rigid arms the uniform-start collapse of learned AL-SVGD does not survive the guard.
  6178 guarded feasible cells: max violation 1.0e-4, max |q| 6.28. Option C is Tommy's call.
- **C default** (orchestrator's 15-min default, 2026-12-18): re-run the 23 changed rows whole,
  `cluster/manifest_mb_fullgc.txt`, 200 items, tag `mb_FULLGC_` (built with `--retag mb_FULLB_
  mb_FULLGC_` from results/fullb_monitor/guard_C_default.txt), ~12 GPU-h at guarded speed. Submit only
  on the grant: `SC_ROOT=learned-ik-mb PROCS=2 MPS=0 WALL=12:00:00 ITEM_TIMEOUT=14400 bash
  cluster/submit_bench.sh manifest_mb_fullgc.txt 4`; collect `--stage FULLGC`.
- **FULLGC** 2026-12-18 10:43-15:24, 6538707-10, 200/200 status 0, 34.9 GPU-h (sized ~12 from probe
  MEDIANS; the soft12 mug facing svgdL shards ran 37-90 s/cell -- size from mean wall incl. clock
  stops). Readout (`readout_fullg.py FULLGC`, whole rows): all 23 changed; rigid rows 0-445 -> 472-480
  of 480, clock stops -> 0-8; soft12 mug facing svgdL none 319 -> 382, obst64 316 -> 336, still
  clock-bound (101 / 145 stops).
- **FULLGD** 2026-12-18 15:26 (ran 16:24-23:17), 6545536-39, staged 52faf1b, 277/277 status 0,
  52.2 GPU-h -- mostly a fixed ~8 min/item of compile, graph capture and warm-up; cells ~1-2 s.
  Readout (`readout_fullg.py FULLGD`): 3 of 65 rows changed, all upward (cusp7 mug r120 uniform
  svgdLC 466 -> 478, Panda pose obst64 facing svgdL 464 -> 472, screw pose none uniform svgdLC
  470 -> 480); the borderline soft12 mug r120 facing svgdL 439 -> 443 n.s.
- **State after the guard re-runs** (170 GPU-h): 96 learned AL-SVGD rows at guarded code (FULLG 8,
  FULLGC 23, FULLGD 65); the 27 svgdJ rows and 25 probe-unchanged learned rows (mostly soft12, Panda
  svgdLC) stay FULLB's (unguarded; mixing accepted by Tommy). Trash entries
  _condensed-20261218-{102357,152814,231948} await a check. 47e4cc4's revert DONE 2026-12-21.
- **Closed 2026-12-21** (Tommy): merged into main; worktree removed (branch kept). SuperCloud
  `~/learned-ik-mb` DELETED (cleanup job 6574283) after inventory job 6574180
  (`cluster/inventory_tree_job.sh`) showed nothing would be lost: 5,429 files held identically,
  every record of its 1,851 shard summaries held in merged runs, and the 4,394 files held nowhere
  else (worker logs, sentinels, claims, job logs, prepare.json, the uncollected SMOKEB/SCSMOKE
  runs; 90 MB) copied to `results/_supercloud_mb/tree/` with the listing (`listing.tsv`),
  hash-verified. Not copied: 8 generated `_bench_launch_*.sh` (code) and 4 symlinks.
- **FULLGD** (Tommy 2026-12-18 ~11:50 via the orchestrator, "Launch/queue the optional ones"): the
  borderline soft12 mug r120 facing svgdL row + the 64 learned AL-SVGD rows FULLB ran with < 24 clock
  stops (24 svgdL, 40 svgdLC; the 33 svgdJ rows skipped: the guard moved no joint-space row), whole,
  `cluster/manifest_mb_fullgd.txt`, 277 items, tag `mb_FULLGD_` (ids results/fullb_monitor/guard_D.txt).
  <= ~40 GPU-h at FULLB's walls + warm-up; budget ~50, report past 60. Staged only after FULLGC drains
  (never restage under live mb_ jobs): `SC_ROOT=learned-ik-mb PROCS=2 MPS=0 WALL=16:00:00
  ITEM_TIMEOUT=14400 bash cluster/submit_bench.sh manifest_mb_fullgd.txt 4`; collect `--stage FULLGD`.

## Hardware (one kind for the whole campaign)

- `GPU=rtx3090`: on CSAIL, the `torralba-3090-{1,2,3}` nodes. `EXCLUDE_NODES` the `improbablex001-004`
  nodes, so the CPU model is one, EPYC 7773X (learned-ik-orchestrator, 2026-11-26).
- Read `logs/<jobid>/machine.a<N>.txt` before comparing any wall clock.
- These seconds never sit beside the V100 record.

## Blockers (2026-11-26)

- Resolved: the iiwa `n4` chart is in the worktree (sha256 a55e9c39..., copied from SuperCloud; Tommy
  OK'd this one pickle as-is, 2026-11-26). A 1x1 mobile iiwa item ran on it. Never substitute `n6`.
- Resolved: placement is CSAIL RTX 3090 under the lab account, Tommy's choice for obstacles' OBST.
- **Open: Thomas's go on the pilot.** Then send learned-ik-orchestrator the ask: smoke 9 items, then
  pilot 72 items, `MAX_RUNNING` 8.

## Local checks done before the smoke

- The fast tier passes on the merge with main 65cc48f.
- `tests/test_mobile_svgd.py` pins the `clearances` backend against the autodiff constraint on the
  mobile scenes, with the platform included.
- Two smoke items ran on CPU at 1x1 with the GPU flags dropped, so the driver flags are verified: screw
  grasp svgdL and soft PCS pose svgdJ, both feasible.

## Reading the pilot

`python scripts/report_mobile.py --prefix mb_PILOT_` gives success, McNemar against the proposed,
cost on shared cells, wall, time-matched, stops and start reach per robot x task x rule. Read the cap
check before calling any loss. The verdict "harder" is defined in `docs/notes-mobile-base.md`.

## SuperCloud log (FULL)

| when | job | what | state |
| --- | --- | --- | --- |
| 2026-12-01 16:08 | 6371788 | SCSMOKE (soft PCS only), debug-gpu, 30 min | COMPLETED, ran nothing: the claim guard needs ITEM_TIMEOUT + 300 s of wall |
| 2026-12-01 16:10 | 6371847 | the same, ITEM_TIMEOUT=1200, d-7-5-1 | FAILED: the item sat silent after target sampling for 20 min (status 124); cause unknown, did not recur |
| 2026-12-01 16:38 | 6371952 | scsmoke2 (Panda + soft PCS), ITEM_TIMEOUT=1800, d-7-1-1 | COMPLETED 5m32s: Panda 1/1; soft PCS 0/1 at its 60 s clock with the pilot's soft-facing failure signature; compile 24-28 s, warm-up 89-95 s; Drake 1.58.0 09bc913, torch 2.14.0+cu126 and scene 11fa63d0 as on CSAIL |
| 2026-12-01 16:50 | 6371969-72 | mb_FULL_, 304 items, 4 x 1 volta node, PROCS=2, MPS=0, 90 h wall, afterany OBSTV64RF 6371425-28, staged f80842a | held by Thomas, then CANCELLED (never ran); FULL resubmits at a new commit after the smoke |
| 2026-12-01 ~23:00 | 6372046-49 | mb_SVGDV_ mobile smoke, 168 items, 4 x 1 volta node, PROCS=2, MPS=0, 24 h wall, staged ef58ce8 | COMPLETED ~4.9 h; 167/168. mug_home_svgdL_base on the screw arm: status 139 after 15/16 cells (the known screw segfault) |
| 2026-12-01 ~23:00 | 6372051-54 | mb_SVGDV_ fixed-base inertness, 136 items, the same | COMPLETED ~6 h, 136/136, 0 kills. Two items on d-7-13-1 silent for 25+ min at start, then fine: that node's first flow-Jacobian compile took 188 s (10-30 s elsewhere). NOT a hang; 6371847 was probably the same thing under a 20 min ITEM_TIMEOUT. Keep ITEM_TIMEOUT long |

| 2026-12-03 ~23:00 | 6386720 | D4 geometry probe (manifest_mb_probe, 192 prepare-only items), 1 xeon-p8 node, PROCS=32 | FAILED at once: XLA `pthread_create failed` from 32 unpinned workers that each import JAX; scancel'd. Fix: opt-in PIN_ITEMS=1 (243377e) |
| 2026-12-03 23:20 | 6386768 | probe2 (manifest_mb_probe2, 192 items), the same + PIN_ITEMS=1, ITEM_TIMEOUT 45 min, 3 h | 122/192; 70 timed out while SAMPLING TARGETS (22 rigid pillar r080/r120, all 48 soft PCS) |
| 2026-12-04 ~02:30 | 6387124-25 | probe3 (manifest_mb_probe3, 118 items: those 70 + cusp7's 48; slow ones at 15 targets), 2 xeon-p8 nodes, PROCS=32, PIN_ITEMS=1, ITEM_TIMEOUT 90 min, 3 h, staged 88606e9 | 100/118 in 1.5 h; the 18 soft PCS pillar items timed out and left LIK_TARGET_TALLY_SECONDS tallies |
| 2026-12-04 ~04:10 | 6387395 | mobile_probe_report_job.sh (probe2 + probe3 logs) | COMPLETED; results/mobile_probe_report/report.{txt,json}, copied back |
| 2026-12-08 | 6414025 | sampler profile (manifest_mb_sprof, 3 items: cProfile around target sampling), 1 xeon-p8 node | COMPLETED. Soft PCS mobile: ~3.7 ms per draw in single-sample torch `mobile_config_to_plant` plus torch dispatch overhead; rigid arms: Python per-draw overhead; collision minor |
| 2026-12-08 ~19:05 | 6414069 | sampler identity + timing (manifest_mb_sid, 245 items: 120 plain/fast pairs + 5 reach checks), 1 xeon-p8 node, PROCS=32, PIN_ITEMS=1, ITEM_TIMEOUT 2 h, 3.5 h wall, staged 33785fb | COMPLETED 1h18m, 245/245. 120/120 pairs identical (grid_hash + rng state), 78/78 recorded hashes match, reach bounds hold; prepare.json + reach.json copied back; table results/sampler_identity/report.txt |
| 2026-12-09 00:17 | 6415600 | target-grid cache BUILD (manifest_mb_tgcb, 20 items), 1 xeon-p8 node, PROCS=20, PIN_ITEMS=1, ITEM_TIMEOUT 3h50, 4 h, staged 070cfc3 | FAILED in 4 min, 20/20: the manifest passed `--set flow_cuda_graph=True` without `--compile` (ProgramOptions refuses). Generator fixed; every driver's build/regen/read lines then run locally at 2 targets; resubmitted as manifest_mb_tgcb2 |
| 2026-12-09 00:32 | 6415752 | target-grid cache BUILD (manifest_mb_tgcb2, 20 items), 1 xeon-p8 node, PROCS=20, PIN_ITEMS=1, ITEM_TIMEOUT 3h50, 4 h, staged 6db45d4 | COMPLETED 1:24 wall, 20/20 status 0; longest soft12 r120 grasp 4890 s; digests collected as ec524f0 |
| 2026-12-09 02:04 | 6416369 | target-grid cache VERIFY (manifest_mb_tgcv, 138 items: 18 regenerations facing/svgd, 120 prepare-only reads), 1 xeon-p8 node, PROCS=24, PIN_ITEMS=1, 4 h, staged 8a7215a | COMPLETED 1:25: 18/18 regenerations status 0 (digests reproduced), but only 12 reads -- ITEM_TIMEOUT 13800 on a 4 h wall stopped claims after 5 min |
| 2026-12-09 03:35 | 6416867 | the 108 remaining VERIFY reads (same manifest), 1 xeon-p8 node, PROCS=32, ITEM_TIMEOUT 1800, 1:30, staged 8a7215a | COMPLETED 9:54, 138/138 status 0; uniform grid_hash checked in-run 60/60, facing equal to regeneration 58/58 (readout in docs/notes-mobile-base.md) |
| 2026-12-09 11:05 | 6418950 | SMOKEB (5 FULLB lines, 1 target, 60 s), debug-gpu, PROCS=2, 1:15, staged dca68e6 | COMPLETED 26 min, 5/5 status 0; every grid_hash = tracked cache; Panda grasp uniform JS+IPOPT 0/8 = genuine local infeasibility (pilot 1/64) |
| 2026-12-09 11:37 | 6419116-19 (+ afterany 6419120-23, 6419124-27) | FULLB, 1270 items, 4 volta nodes, PROCS=2, MPS=0, WALL 4-04:00:00, staged dca68e6 | submitted; 3 RUNNING at once; projected end ~Dec 18-19, bound ~Dec 22. First hour (12:43): 4 RUNNING, 8 claims (soft12 grasp none uniform svgdL), 160 cells all clock stops (pilot row 0/64 likewise), 162.8 s/cell + ~8 min item startup, no errors. Sizing fix: SVGD clock stops land at ~162 s, under the script's 170 s capped threshold, so clock-bound 3090 SVGD cells had been scaled x0.77; at 150 s the row projects 162.4 s/cell. Dec 10 08:48: 72/1270 done, 169 GPU-h used v 163-181 projected; the sizing had also skipped soft PCS grasp ipopt + svgdJ (12 runs), so the corrected matrix is 1754 cell GPU-h, ~1880 with overhead, end ~Dec 19 07:00 (chains give ~276 usable h per node, ~15% margin). Dec 11 00:49: 126 done; 5 screw grasp uniform svgdL items died mid-run (none shards 0/1/2/4, obst64 shard2; no overrun kills; likely the R22/R23 segfault), claims left open -> mop-up (--reclaim + resubmit, resume) after wave 3 |
| 2026-12-11 13:10 | CSAIL 3408064 (lik_manifest_mb_segv_131029) | SEGV phase 1a: 12 FULLB screw grasp uniform L+SVGD shards (none/obst64 0-5 of 10, 576 cells) retagged mb_SEGV_, PYTHONFAULTHANDLER=1, csail-shared-rtx3090, PROCS=1, staged d26ffd7 | drained 12-12 05:36, 12/12 done. 7 SIGSEGV (1.2%/cell, = FULLB's ~1.1% on V100 at PROCS=2: not hardware, not inter-process), 1 exit 1 (NFS `Stale file handle` on the cells.jsonl flush), 4 preemptions. EVERY dump: main thread at `collision_backend.py:560`, the batched `CalcRobotClearances(..., Parallelism.Max())` (8 threads, GIL released), from `collision_eval` (2) or `_step_split` (5); 5 of 7 dumps name no current thread = the fault is on a Drake worker thread; background Python threads idle and identical. 0/576 success, every particle resampled every iteration, collision 93% of wall: Drake is fed runaway configurations throughout. Phase 2 = SEGV2 (opt-in `LIK_CLEARANCE_TRACE` last-batch capture, `scripts/svgd/replay_clearance_trace.py`) |
| 2026-12-12 06:00 | CSAIL 3424087 (SEGV2, staged 9124920) + local replays + CSAIL 3430674 (tig-cpu repro, staged e14b597) | SEGV2: SEGV's 12 items with `LIK_CLEARANCE_TRACE` | drained 16:45: 4 SIGSEGV, all at the batched `CalcRobotClearances`; 4 traces = the 4 crashed pids. obst64 shard2 crashed twice (2 hosts) on a BITWISE-IDENTICAL batch. Batches: 64 rows, arm joints to 1e22-1e37 rad (`upper_arm_screw`), base bounded. LOCAL replays (laptop Drake, one core) never segfault: 1 thread raises FCL `FailedAtThisConfiguration` (`ClassifyInternalEdge`, gjk_libccd-inl.h:1296) on one row (screw 1.85e14 rad, arm ~1.5e12 m out; no magnitude threshold, 10^0..10^27 sweep all fine) or completes (none shard3); 8 threads on one core: the same caught RuntimeError. REPRO 3430674 (image lik-noble-4a75fb482944, Drake 1.58.0, Xeon E5-2699 v4): ALL 6 processes (3 traces x threads 8 and 1) SIGSEGV on repeat 1, main thread at the call. Crash CPUs: Threadripper 3990X, EPYC 7773X, Broadwell, (SuperCloud Cascade Lake) = not the CPU, not concurrency. The laptop Drake is a source build after v1.58.0 (2026-10-27, version "unknown") carrying FCL ae86ecd (Drake #25112, 2026-10-21; FCL #670 "Make EPA Polytope Expansion Deterministic"), the code that raises locally; 1.58.0 ships FCL 708d2e1; v1.59.0 has ae86ecd. Suspect (not proven): 1.58.0's FCL EPA on runaway poses. Options for Thomas after FULLB: pin >= 1.59.0 (verify with this repro), an our-side |q| guard, or count crash-hit cells |
| 2026-12-13 08:55 | SuperCloud 6419116-19 (FULLB wave 1) ended; wave 2 6419120-23 running | Wave-1 logs: END status and crash cell of every dead item | Wave 1 ended 07:59-08:02 (3-20:21 to 3-20:23; `FAILED 1:0` = FAIL>0 in run_items, expected): OK 402, FAIL 21. All 21 FAIL are `END status 139` (SIGSEGV), all screw7_p050 svgdL uniform; no other status, no other cell type. Cells written in shard order; crash cell (target, guess) = the next one: mug none s0 (40,7), s1 (11,6), s2 (42,3), s4 (4,0); mug obst64 s2 (12,5), s6 (56,5), s7 (27,3); mug r120 s1 (31,6), s2 (42,1), s3 (3,1), s5 (35,4), s6 (16,4), s8 (28,7); pose none s5 (35,2), s8 (28,4); pose obst64 s2 (42,0), s4 (54,7), s5 (15,1), s8 (28,7); pose r120 s0 (30,7), s7 (17,2). 490 of their 1008 cells written, 518 left for the mop-up (a crash cell that crashes again there = crash-hit, never re-solved). No faulthandler dump in FULLB logs (it was not set for FULLB). GPU-h 746 at 452 claims v 843 projected |

## FULLBP + OBSTP: paired-start twins (Tommy 2026-12-21: "launch")

- **Items:** `python cluster/gen_paired_manifest.py` writes `manifest_mb_fullbp.txt` (FULLB's 880
  learned lines, facing first, tags `mb_FULLBP_`) and `manifest_stageOBSTP.txt` (the learned lines of
  OBSTV, PILLAR, CUSPOBST and CUSPR120, 2880 items, `_native` -> `_paired` in the tag). Only
  `--start paired` and `--arms learned` change; the joint-space columns come from the native runs
  (its two protocols coincide). Smokes: `manifest_stagePSMOKE.txt` (obstacles) and
  `manifest_mb_psmokem.txt` (mobile), target 0 via `--shard 0/60`, a 60 s clock, debug-gpu.
- **The target-grid cache was lost and gets rebuilt first.** It lived in `~/learned-ik-mb/repo/results/
  target_grid_cache`, and the 2026-12-21 pre-deletion inventory skipped `repo/`, so the tree's deletion
  took it. It is rebuilt with `manifest_mb_tgcb2.txt` into `~/learned-ik/repo/results/target_grid_cache`.
  Write mode raises unless every file matches `data/target_grid_digests.json`, so a successful
  rebuild is the verified cache. Copy it back to the laptop afterwards.
- **Where:** SC xeon-g6-volta, <= 4 nodes, PROCS=2, MPS=0 (the native rows' layout), OBSTP first,
  then FULLBP.
- **FULLBP ran** 2026-12-24 02:31 to 12-27 03:51 (6577540-43, ~3 d each; chained 6577544-47 found
  nothing and exited in seconds), 880/880, no overrun kills; collected `--stage FULLBP` 2026-12-27
  (180 rows). Tables: `docs/mobile-base-full-tables-paired.md`; notes: docs/notes-mobile-base.md.

## SOFTDIAG: why learned + AL-SVGD collapses on the soft PCS arm (2026-12-28/29, branch soft-mobile-diagnosis)

Diagnosis only; the result is in `docs/notes-mobile-base.md`. Nothing under `src/` changes: the scripts
patch the solver at run time and record the patch in `metadata["softdiag"]`.

- **CPU half:** `bash cluster/submit_job.sh cluster/softdiag_cpu_job.sh -s 48 -q xeon-p8 -T 2:00:00 -J
  lik_softdiag`. SuperCloud 6667593, staged 95c6798, 46/46 items, 6 min. Data copied to
  `results/softdiag/20261228-235825`; the cluster copy is `~/learned-ik/softdiag/20261228-235825`.
- **Causal arms:** `cluster/manifest_mb_softdiag.txt`, 2 items x 24 cells, 60 s clock. Engaging 35079862
  (`mit_normal_gpu`, 1 L40S + 16 CPUs each, tree `c-f447358b72d9`), because learned-fk held the volta nodes.
  Done 2026-12-29 06:37: task 0 ran both items in 18 min, task 1 found none left. 24/24 solved in both.
  Collected with `COMMIT=f447358b72d900bcf01346e7da9cf23366f29bd6 bash cluster/engaging/collect.sh`.
  The chart is hard-linked into the worktree before `stage.sh`; the one target-grid entry it reads
  (`3c59d5845211a84ecb26`) is copied into the staged tree's `results/target_grid_cache` afterwards.
- **The Engaging image needs no rebuild:** `~/lik-engaging/image/lik.sif`, sha256
  `51ff38efd7de19f0921e5748c6f121d5f7f93c6b9ff1f50995a0de4b2f2a6f0a`, job 30608665 (2026-11-26), from the
  current `lik.def`. `build.DONE` is gone from the cluster, so `record-sif` cannot anchor it: write that hash
  to `logs/staged/engaging-sif.sha256`. Every job re-hashes the image against it.
- **`SOFTDIAG_SET=arms`** runs the causal arms on a CPU node with a step cap instead. Never run; it departs
  from "benchmarks have to use GPU", so it needs Tommy's OK.
- **Fast tier on xeon-p8:** 50 of 51 files pass (6667687-89). `test_svgd_solver.py` fails twice (also alone,
  6667992): one solve reaches the test's own 30 s clock at outer step 15 there. `src/` and `tests/` equal main's.
