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

## State, 2026-12-29 00:06

**Tommy's go for the evaluation** (16:26): *"When training finishes, I want to immediately begin eval. You have my permission to
launch eval sweeps (including searching across settings). Run smokes first, then settings searches, finally the full runs.
Fixed base only for these experiments."* Critic reviews at every stage. The 4 SuperCloud GPU nodes *"remain yours to use"*.
**Tonight, until he says otherwise in the morning: next to nothing on the laptop** (23:13, through the orchestrator).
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

**Quiet laptop overnight** (Tommy, relayed 23:50 on Dec 28): at most one light process here, no local analysis, until he lifts it in the morning. Cluster work is unaffected.

| job | tree | what |
| --- | --- | --- |
| done | all | on the arm: LFKW3, LFKW10, LFKX1, LFKX3, LFKX10, LFKRT complete; LFKW1 11 of 18 rows, LFKW03 17 of 18. All tables are in the feasibility document |
| 6664909, then check 6664921 | lfkw | the last row of LFKW03 (`walk300` pose, 441 of 480 cells done) |
| 6664911, 14, 15, 17, then check 6664920 | lfkw | the last seven rows of LFKW1 (`faces1k_r2` pose and the six that know only the mug's position); SuperCloud expected 02:40. In the morning: `collect.sh lfkw LFKW1 LFKW03`, `summary_tables.py --by-recording`, both documents |
| CSAIL, list `marker_fk_fits_motion_lag7.txt` (background `fits_anywhere.sh`, log in the session's tasks) | clone `lfkcsfit` | 37 fits: the lag read off recordings 1 and 2 of the fast boundary walk and 0 to 2 of the fast plain walk, and the plain walk's networks at the exact lag |
| 6659222, 6659223 held; check 6659224 | lfkh | LFKMI: end-effector IPOPT at the other counts. Release when E6 is through (`scontrol release`) |
| stopped, to be resubmitted after E6 | lfkc, lfkf | LFKMQ (actuation AL-SVGD at other counts: the 30,000-pose grasp row is done, the 3,000-pose one has 448 of 480 cells) and LFKMA (the large flows: 2 of 18 rows done). Their unfinished claims are renamed `*.claim.cancelled-*`, finished cells are kept and resumed |

**Next for the quick recordings** (a verdict takes three; the fast boundary walk of 256 settling times passed with one, `read1k`): (1) `report_motion.py --fits results/marker_fk/fits_motion` prints the lag each recording points to; (2) on
SuperCloud's CPU nodes, tree `lfkg`, `marker_fk_walk_job.sh` with `NAME=lag1_faces_readb LENGTH=3300 BOUNDARY=0.5 LAG=1 JUDGED=<the two>` and `NAME=lag1_walk_read BOUNDARY=0 JUDGED=<the three>`; (3) full fits, `--subset 1`, `2` (and `0`
for the plain walk), each at its own value, as in list `lag6`, with `fits_anywhere.sh`; (4) `chain_rt.sh` with those names in place of `NAMES` (adopt, flows l40s, fetch, commit the sidecars, stage, solve l40s) and a new stage name;
(5) `csail_to_check.sh`, tables, documents. The plain walk only if its networks at the exact lag are any good.

Helpers added tonight (`results/_watch/`): `check.sh <tree> <STAGE> [deps]` (arm check), `csail_to_check.sh`, `csail_stages.sh`, `fits_anywhere.sh <list> <recordings>` (fits on the first free CSAIL card), `chain_rt.sh`.
**Tests**: the full fast suite ran on 7dc127d (job 6665367): 58 of 60 files; `test_csail_scripts.py` picked up the node's own Slurm variables (fixed, a2fe2b1), `test_svgd_solver.py` as on main. Run it again before a merge.
**At CSAIL to tidy when all is done (ask Tommy)**: roots, `train/`, `cache/apptainer-tmp-3785903`, the image; about 15 GB.

All waiting jobs are 4-hour ones (`ITEM_TIMEOUT=5400 WALL=04:00:00`) since the volta nodes are all taken; the scheduler expected one at 16:26 and more at 20:30. `results/_watch/chain.sh` submits flows, solves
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
