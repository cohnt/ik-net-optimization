# Marker-based forward model (branch `learned-fk`): the run's own record

What a resuming session needs. The question, definitions and measurements are in
`docs/learned-fk-feasibility.md`; read it first. Tommy's rulings are in the memory `learned-fk-feasibility`.

## Where things are

| | |
| --- | --- |
| Worktree / branch | `../learned-ik-learned-fk`, `learned-fk` off main a2b64cc; pushed as it goes. Merging: Tommy's OK, through learned-ik-orchestrator |
| SuperCloud tree | `~/learned-ik-lfk` (`SC_ROOT=learned-ik-lfk`); venv, Drake and sysdeps are read-only links into `~/learned-ik`: never install through them |
| Staging | from a clean clone, never the worktree: `results/_stage/lfk`, refreshed by `cluster/make_staging_clone.sh` |
| On the cluster | recordings `results/marker_fk/data` (trial: `data_trial`), fits `results/marker_fk/fits` |
| Compute | learned-ik-orchestrator places everything; we have priority on the 4 volta nodes. Send it job IDs and durations, and warn it before using more nodes |

## Commands

```bash
CK="models/gvs_pushrod9_o1/gvs_pushrod9_o1__n6__step620000.npz models/gvs_pushrod9_o1/gvs_pushrod9_o1__n6__step620000.arch.json"
BRANCH=learned-fk CKPTS="$CK" bash cluster/make_staging_clone.sh $PWD/results/_stage/lfk    # commit first
cd results/_stage/lfk && export SC_ROOT=learned-ik-lfk
bash cluster/stage_code.sh          # refuses while a job of this tree runs; its "iiwa checkpoint" error is harmless here
JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfk FITS=$HOME/learned-ik-lfk/repo/cluster/<list>.txt' \
  bash cluster/submit_job.sh cluster/marker_fk_fit_job.sh -g volta:2 -s 40 -q xeon-g6-volta -T 04:00:00 -J lfk_fit
```
`LEARNED_IK_ROOT` is required: without it a job looks for its code in the main tree.

## State, 2026-12-29 12:40

**Tommy's go for the evaluation** (16:26): *"When training finishes, I want to immediately begin eval. You have my permission to
launch eval sweeps (including searching across settings). Run smokes first, then settings searches, finally the full runs.
Fixed base only for these experiments."* Critic reviews at every stage. The 4 SuperCloud GPU nodes *"remain yours to use"*.
**The plan is `docs/learned-fk-eval-plan.md`** (rules fixed before any result); results go into `docs/learned-fk-feasibility.md`.

**Networks and flows**
- `chain10k` (sha b26607bc; chained, width 512, weight decay 0.3, 10,000 poses; fingertip 2.2 / 7.8 / 20 mm): what the evaluation runs on.
  `chain1k` (7fc3cfc6), `chain3k` (9070d9dd), `chain30k` (31a083ed, weight decay 0.1): the same recipe at other sample counts,
  recording 0, for the side-by-side table.
- Flow A, 25M samples of `chain10k`: **finished at 01:49** (job 6652600, tree `lfk`); its last step, 620,000, is exported in `lfkg` and `lfkh`.
- Flow B, the 9,000 recorded pairs, stopped at **step 1,400** (best held-out loss of 14 recipes): `..._rec__n6__step1400` (npz sha d4149a97),
  exported in `lfkf`, `lfkt` and `lfkg`.

**Results are in `docs/learned-fk-feasibility.md`** ("Both spaces on the learned network", "How far off the arm may land"); the rules and what changed when, in the plan. In one line: at
10,000 poses end-effector space under AL-SVGD holds every cell of both tasks, with each of three recordings; actuation space reaches 95% on both tasks under neither solver. Tables:
`summary_tables.py` on `sc_LFKE_* sc_LFKEQ_* sc_LFKEA_*`, by count with `--by-recording`. An independent recount: `results/_watch/critic/recheck.py <run dirs>`; run it on new rows.

**Done**: both smokes; the search. **The headline row is named** (plan, 23:30): AL-SVGD, full margins, flow B. In
actuation space AL-SVGD's damping 100 looked far better on seed 2 (315 against 293 of 320) and not at all on seed 3 (308 against 307): **both spaces keep their
defaults** (LFKTGD, LFKTFC; the plan has the table). Three settings
were stopped early because they could not win (plan, E2); their partial cells are in `results/_watch/partial/`.

**E6, Tommy's two sets of experiments (11:40), go first**: recordings made in motion, `walk` (hit-and-run) and `faces` (half of the path along the box's faces), exact data, against exact settled
poses (`exact`); *"train everything all the way through and do eval for both options, for varying amounts of data"* (12:37). Plan: E6. Table: `scripts/marker_fk/report_motion.py --fits
results/marker_fk/fits_motion --walks results/marker_fk/walks --settled results/marker_fk/data/test.npz`; the solves with `summary_tables.py --by-recording` on `sc_LFKW* sc_LFKX*`.

**CSAIL, approved by Tommy at 16:47** (*"Yes, delete the old folder and build the image and run on the idle A100s"*): the old folder is deleted; the image `lik-noble-d86df407f9e2-3785949.sif` was built in 6
minutes on `sitzmann-a100-1`'s own disk (`CSAIL_RUNBOOK.md`). **Those A100s do not start CUDA**; the runs are on RTX 3090s and the fits wherever a card is free, under his standing approval of preemptible jobs on the
shared partitions (told him at 17:16). Staging clone `results/_stage/lfkcs3` (root `6d659b9334d4`, all 27 flows shipped), fits `lfkcsfit`, `lfkcsfit2`. Watch: `results/_watch/csail_stages.sh <root> [stages
reported]`; rows to the arm check: `results/_watch/csail_to_check.sh <root> <STAGE>...` (collects here, copies the summaries to SuperCloud's `lfkw`, submits the check). Never one stage on two clusters.

The quiet-laptop request of the night is lifted (relayed by the orchestrator at 11:35 on Dec 29): normal local rules.

| job | tree | what |
| --- | --- | --- |
| done | all | on the arm: all of E6 (LFKW03, LFKW1, LFKW3, LFKW10, LFKX1, LFKX3, LFKX10) and the quick recordings (LFKRT, LFKRV, LFKRD). All tables are in the feasibility document |
| done, collected 11:07 | lfkf | LFKMA, the large flows at 3,000 and 30,000 poses: 18 rows, checked on the arm, table written. Two rows were redone from scratch: their first halves, from an older commit the benchmark refuses to continue, lie in `~/learned-ik-lfkf/partial_4f94e288c/` |
| done, collected 08:22 | lfkh | LFKMI, end-effector IPOPT at the other counts: 12 rows, checked on the arm, table written |
| 6673501, 6673502, 6673503 | lfkt | the full fast suite on cb69b48 (main 8642671 merged in), in three parts, until about 14:55 |
| done, 11:52 | lfkt | the full fast suite on c78ac5d (6671150, 36 min): 59 of 60 files. `test_svgd_solver.py` fails on its stall check, which the slow node stops at 30 s; that check passes on the laptop at the same commit (11:57) |
| done, collected 14:27 | lfkc | LFKMQ, actuation AL-SVGD at 1,000, 3,000 and 30,000 poses: 12 rows, checked on the arm, table written, recounted |

**Checks of the morning of Dec 29, all done**: the critic on the one-page answer and the timing section (11:12, plan, E6); `summary_tables.py` counts recordings with their own lag as one kind (c78ac5d); the
independent recount of 162 rows, no difference (`critic/recount_all.py <globs>`, then `critic/doc_check.py` looks the document's table lines up). The 12 LFKMQ rows too (14:28), no difference.
**E7, approved by Tommy at about 12:10 ("Yes"): the quick walk recorded with noise and scatter** (plan, E7). Tree `lfkf`, ids in `results/_watch/jobs_e7.txt`, wait with `wait_ids.sh lfkf <ids>`. Steps, each a script in
`results/_watch/`: `chain_rn.sh walk|fits` (recordings, fits), `noisy.py lags|lists|pick`, `adopt_rn.sh fetch|adopt|list|flows|solve`, `noisy_vs_exact.py`. Done: recordings `lag1_walk_fresh`, `lag1_walk_slow` (9,300 long,
so three recordings of 3,000 are there too); the lags read (12:38); the six networks picked and committed (6084f21); their flows (13:22). **Running at 14:30**: the 18 solves on two volta nodes (6672550; 6673455 since 14:31), about 27 minutes
a row, then their arm check (6672551); about 16:15. Then: `collect.sh lfkf LFKRN`, `noisy_vs_exact.py`, `recount_all.py`, `doc_check.py`, tables, and **fetch the six flows** (they are only on SuperCloud).

**Ready to merge, once E7 is in and Tommy says so** (asked 14:25): main 8642671 (NLopt removed) is merged into this branch (b0870a2), which merges back without conflict. Read for changed defaults: none. In the shared code everything new is behind
`grasp_anchor` (default `generating_pose`) or `RECORDS_CONFIG` (only this study's programs), and no existing random draw moves. Changed for everyone: CSAIL's shared GPU jobs go under `-A csail`, and robots
register this study's networks if their weights are present. Fast suite on c78ac5d; since then only `marker_fk/register.py` (its test file passes) and docs. The branch adds 3.4 MB, 821 generated scene files among it.

Helpers added tonight (`results/_watch/`): `check.sh <tree> <STAGE> [deps]` (arm check), `csail_to_check.sh`, `csail_stages.sh`, `fits_anywhere.sh <list> <recordings>` (fits on the first free CSAIL card), `chain_rt.sh`.
**Tests**: the full fast suite ran on 7dc127d (job 6665367): 58 of 60 files; `test_csail_scripts.py` picked up the node's own Slurm variables (fixed, a2fe2b1), `test_svgd_solver.py` as on main. Run it again before a merge.
**At CSAIL to tidy when all is done (ask Tommy)**: roots, `train/`, `cache/apptainer-tmp-3785903`, the image; about 15 GB.
**What exists only on SuperCloud** (compared file by file at 14:40 on Dec 29; lists in `results/_watch/listing/`). An earlier note here and in the session, that all adopted flows were on the laptop, was wrong: 21 of the 67 used in
reported rows were not, the headline's (`b26607bc_rec`, step 1,400) and the large one (`b26607bc`, step 620,000) among them. All 21, the early network `chain10000`, the six rows of LFKB and the training logs were copied
at 14:40 and match their hashes. Every listed run that finished has its summary and its arm check here. Left there: 78 GB of intermediate training checkpoints and 3 GB of their exports, the weights of fits that were not adopted
(245 MB; their error tables are here), the simulated recordings (2.2 GB, made again from their seeds), cells of runs stopped early. `33fbad61`, `34963736` and `73374490` have an older version in another tree: the rows ran on the one copied.

When the volta queue is full, short jobs fit into its gaps (`ITEM_TIMEOUT=5400 WALL=01:40:00`, or 12600 and 03:45:00); on the morning of Dec 29 nodes were idle and 18 h jobs were fine. `results/_watch/chain.sh` submits flows, solves
and the check of one stage; `flow_job.sh` flows alone; `adopt_motion.sh <fit>=<name> ...` adopts fits. Exclude volta nodes d-8-2-2 and d-7-12-2: both lost the shared file system.
**The boundary walk with equal time on faces of every dimension** (Tommy: *"Approved to run equal time boundary walk"*, 19:40): networks only, done; no use for these tasks (feasibility document).

The full fast suite ran on 7e705e3 (job 6659616): 58 of 59 files pass; `test_svgd_solver.py` fails on its stall check, which runs out of clock on CPU nodes, on main too.

Trees on SuperCloud, each with a clone in `results/_stage/`: `lfk` (recordings, fits, flow A), `lfkc`, `lfkf`, `lfkt`, `lfkg`, `lfkh` (evaluation). Exclude
volta node d-8-2-2: it dropped the shared filesystem at 16:59 and killed the first flow scan.

**CSAIL.** At 21:24 two jobs failed on `improbablex001`: one at the staged-code check over a single unreadable manifest line, the other on a corrupt
download after passing that check on the same tree. Tommy, 23:27: *"This doesn't seem like a problem. Freshly copy the code from git and re
queue"*. Resubmitted from a new clone (`results/_stage/lfkcs2`, commit 11db7bb) with `EXCLUDE_NODES=improbablex001,improbablex002,improbablex003,improbablex004`.
**The connection dropped on Dec 28 between 06:06 and 06:16; the jobs run on without it. Fetching their flows needs Tommy to log in; ask, never do it.**
Watch with `results/_watch/csail_flow.sh <job> <run> <log stem>`; that also keeps the login alive. Copy back only `export/*.npz` and `.arch.json`.

**Traps met today.** `submit_bench.sh` read `--checkpoint` out of a list's comment header too, so the first LFKM10 died at 06:41 waiting for a file named
"recorded" (fixed, with a test; everything that had it was cancelled and resubmitted from `lfkh`). `sbatch` reads options only before the script (`SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 48 -t 02:00:00 -J <name>
-o <name>.log-%j"`). A worker claims nothing once its 8 h allowance no longer fits in the job: `WALL=12:00:00` claims for 4 h only, so full runs get
`ITEM_TIMEOUT=57600 WALL=36:00:00` (a failing cell costs 180 s; an AL-SVGD row in actuation space may pass 8 h). Staging is refused while a job of the
tree runs (`stage.sh` says NOT STAGED); nodes given up are gone for 20-40 min, so queue the next work before the last ends; a rerun into a
used stage needs its `state/manifest_stage<STAGE>` cleared or a new stage name. Collect from the worktree, not from a clone
(`SC_ROOT=learned-ik-<tree> bash cluster/collect_results.sh --stage <STAGE>`); it files `on_arm.json` under `results/_solver_logs/`, where
`report_on_arm.py` finds it.

Helpers in `results/_watch/` (gitignored): `stage.sh` (`TREE=lfkc EXTRA="models/marker_fk/n10000/fk.npz models/marker_fk/chain10k/fk.npz ..."`),
`all_jobs.sh` (waits for the next job of `jobs.txt` to end; restart it after each), `collect.sh <tree> <STAGE>...`, `lines.py "sc_<STAGE>_*"`,
`flow_end.sh` (flow A's end, `main_end.log`). If the session's watchers are gone, ask `sacct`.

## Next, in order

1. As rows finish: on-arm check (the same check job with `STAGE=<stage>`; it skips what is checked), `collect.sh`, the critic's recheck, tables, results into the document:
   options side by side, nothing picked. The queue runs by importance (`scontrol update JobId=.. Nice=..`).
2. (done) The logs of all flow jobs are read: 14 RANK lines each, nothing failed, every winner best inside its range.
3. E4 (plan): `summary_tables.py --by-recording` on `sc_LFKM*`, the rows of recording 0 at 10,000 poses (`sc_LFKE_*`), and LFKNC, LFKNP.
4. CSAIL's flows (about 10:00): copy back `export/*.npz` and `.arch.json` only, stage, run flow A's rows at 3,000 and 30,000 poses.
5. If a flow job of E4 failed, its runs never start (`DependencyNeverSatisfied`): cancel them, fix, submit both again; finished recipes are skipped.
6. The full fast suite again before any merge (tree `lfkt`, weights in `results/_watch/lfkt_extra.txt`: 2.5 GB). Merging is Tommy's.

## Waiting on Tommy

- **The sample count is not picked** (17:00: *"10000 has not been picked. Nothing is being picked yet"*): 10,000 is a working value.
  Show him the options. Tuned: 1,000 poses 8.4 / 36 mm (typical / worst 1%), 3,000
  4.5 / 18, 10,000 2.2 / 7.8, 30,000 1.4 / 4.9.
- How deep a contact is acceptable: he decides from the results; pick no threshold.
- Deleting cluster files at the end: the four SuperCloud trees, CSAIL `learned-ik/` (staged trees, no checkpoints), Engaging's
  old image and trees.
