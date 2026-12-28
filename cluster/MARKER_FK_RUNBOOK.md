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

## State, 2026-12-28 16:50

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

**Next, approved by Tommy at 16:47** (*"Yes, delete the old folder and build the image and run on the idle A100s"*), in this order: (1) delete `/data/locomotion/scratch/tcohn/learned-ik` on CSAIL (19 GB; the
two flows, logs and metrics are copied back and verified: `models/gvs_pushrod9_o1_mfk_{9070d9dd,31a083ed}`, `results/marker_fk/csail_train`); a bulk delete is a `tig-cpu` job, not the login node. (2) From
a fresh staging clone: `cluster/csail/stage.sh`, `build_image.sh submit | status | record` (`-A csail -p tig-cpu`, up to 25 GB for a while on a disk that is 99% full: keep it small, check `df`). (3)
`submit_check.sh`, then `GPU=a100 submit.sh <list> <image>`: `sitzmann-a100-1` had seven idle A100s at 16:00. Give CSAIL whole stages (LFKX1, LFKX3, LFKX10, LFKW10), never one stage on two clusters; first
cancel those stages' waiting jobs on SuperCloud. Their flows are only on SuperCloud (`lfk`, `lfkw`: `repo/models/<robot>_rec/*__n6__stepbest.{npz,arch.json}`, 100 MB each) and must be fetched and
shipped. Load the skills `csail-cluster` and `compute-allotment` first. Engaging has no GPU before Dec 30.

| job | tree | what |
| --- | --- | --- |
| done | lfkg | recordings `results/marker_fk/walks/{walk,faces}`, all networks (recordings 0 to 2) and the first list for a lagging arm |
| done | lfk | **LFKW3, path 3,000: all 18 rows hold 480 of 480 on the arm**, both walks, three recordings |
| 6662466, 6662467, 6662468 | lfkw | LFKW1, path 1,000 (18 rows). No check submitted yet: `marker_fk_check_job.sh` with `STAGE=LFKW1` when they end |
| 6662473, 6662474, 6662475 | lfkw | LFKW03, path 300 (18 rows), no check yet |
| 6662482; 6662481; 6662483 | lfkw | LFKX1, LFKX3, LFKX10: exact settled poses (9 rows each), no checks yet |
| 6662469, 6662471, 6662472 | lfk | LFKW10, path 10,000 (18 rows), last in line, no check yet |
| 6661190 (nice 30) | lfkg | second list for a lagging arm: shorter recordings, longer waits |
| 6659222, 6659223 held; check 6659224 | lfkh | LFKMI: end-effector IPOPT at the other counts. Release when E6 is through (`scontrol release`) |
| stopped, to be resubmitted after E6 | lfkc, lfkf | LFKMQ (actuation AL-SVGD at other counts: the 30,000-pose grasp row is done, the 3,000-pose one has 448 of 480 cells) and LFKMA (the large flows: 2 of 18 rows done). Their unfinished claims are renamed `*.claim.cancelled-*`, finished cells are kept and resumed |

All waiting jobs are 4-hour ones (`ITEM_TIMEOUT=5400 WALL=04:00:00`) since the volta nodes are all taken; the scheduler expected one at 16:26 and more at 20:30. `results/_watch/chain.sh` submits flows, solves
and the check of one stage; `flow_job.sh` flows alone; `adopt_motion.sh <fit>=<name> ...` adopts fits. Exclude volta nodes d-8-2-2 and d-7-12-2: both lost the shared file system.
**Open question to Tommy (12:50, unanswered):** a version of the boundary walk that gives faces of every dimension an equal share of the time (networks only, 40 minutes)? Now it is half of the
boundary time with one rod held, a quarter with two, and so on.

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
