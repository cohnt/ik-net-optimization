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

## State, 2026-12-28 06:50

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

**Reported results so far (480 cells a row, checked on the arm).** The headline row, end-effector space under AL-SVGD with flow B at full margins: **480 of
480 grasps and 480 of 480 poses hold with no contact**, from the shared start and from the native one; so do all 480 grasps of the control that knows
only the mug's position. IPOPT with flow B does nearly as well from the native start (480 and 474) and not from the shared one (455 and 410). Actuation space at
full margins: IPOPT 463 and 318, AL-SVGD 469 poses, its grasps still running. All tables: `summary_tables.py` on `sc_LFKE_* sc_LFKEQ_* sc_LFKEA_*`. A critic
reproduced them at 03:52 with its own script (`results/_watch/critic/recheck.py`; run it on new rows) and objected to labels and comparisons (plan, E5).

**Done**: both smokes; the search. **The headline row is named** (plan, 23:30): AL-SVGD, full margins, flow B. In
actuation space AL-SVGD's damping 100 looked far better on seed 2 (315 against 293 of 320) and not at all on seed 3 (308 against 307): **both spaces keep their
defaults** (LFKTGD, LFKTFC; the plan has the table). Three settings
were stopped early because they could not win (plan, E2); their partial cells are in `results/_watch/partial/`.

| job | tree | what |
| --- | --- | --- |
| 6655541, 6655542 (to about 05:00); check 6655545 | lfkg | **LFKE: the full runs that need no flow A** (24 rows, 22 done) |
| 6656629 (to about 05:00); check 6656631 | lfkh | LFKEQ: actuation space under AL-SVGD, four full rows at the default |
| 6656959, 6656968 done | lfkg, lfkh | the two end-effector confirmations on seed 3, LFKTF and LFKTFS: neither setting adopted, the search is closed |
| 6658104, 6658105 done | lfkf | E5: LFKU, the headline with a fixed 6 mm margin that measures nothing: 480 of 480 on all three rows |
| 6656970 (since 04:03), 6656971, 6656972 (to about 08:10); check 6656973 | lfkg | **LFKEA: flow A's 20 rows**, 14 done; the IPOPT rows from the shared start and of the control run |
| 6657966 done; 6657967 (since 06:41), 6657968, 6657969 | lfkc | E4: flows on the recorded pairs at 10,000, 3,000, 1,000 and 30,000 poses, three recordings each, exported as `..._rec__n6__stepbest` |
| 6659204 done; 6659205, 6659206, 6659207 | lfkh | copies of those flows from `lfkc` into `lfkh`, each after its flow job (`marker_fk_copy_flows_job.sh`) |
| 6659209, 6659212, 6659214, 6659216; checks 6659210, 6659213, 6659215, 6659217 | lfkh | E4: LFKM10, LFKM3, LFKM1, LFKM30, the headline on every recording, each after its copy |
| 6659219, check 6659221 | lfkh | E5: LFKUN, the fixed 6 mm margin at the other counts |
| 6659222, 6659223, check 6659224; 6657977, 6657978, check 6657985 | lfkh; lfkc | E4: LFKMI, end-effector IPOPT, and LFKMQ, actuation AL-SVGD, at the other counts; first to give up if someone needs the nodes |
| CSAIL 3772563, 3772564 | roots/11db7bb89cf9 | flow A's recipe for `chain3k` and `chain30k`, one RTX 3090 each, about 17 steps/s, done about 10:00; checkpoints in `learned-ik/train/chain{3,30}k_n6` |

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

1. As rows finish: on-arm check (the same check job with `STAGE=<stage>`; it skips what is checked), `collect.sh`, tables. The queue runs by importance (`scontrol update
   JobId=.. Nice=..`): LFKEA, LFKU, 10,000 poses, 3,000, 1,000, 30,000, then LFKMQ and LFKMI.
2. When LFKE, LFKEQ and LFKEA are in: `scripts/marker_fk/summary_tables.py` on them together, the critic's recheck on the new rows, results into the document,
   options side by side, nothing picked. Merging is Tommy's.
3. E4 (plan): `summary_tables.py --by-recording` on `sc_LFKM*`, the rows of recording 0 at 10,000 poses (`sc_LFKE_*`), and LFKNC, LFKNP.
4. CSAIL's flows (about 10:00): copy back `export/*.npz` and `.arch.json` only, stage, run flow A's rows at 3,000 and 30,000 poses.
5. If a flow job of E4 failed, its runs never start (`DependencyNeverSatisfied`): cancel them, fix, submit both again; finished recipes are skipped.
6. The full fast suite on the last commit, as a cluster job (tree `lfkt`, weights in `results/_watch/lfkt_extra.txt`: 2.5 GB, a quarter of an hour to copy, so
   never into a tree the evaluation waits for).

## Waiting on Tommy

- **The sample count is not picked** (17:00: *"10000 has not been picked. Nothing is being picked yet"*): 10,000 is a working value.
  Show him the options. Tuned: 1,000 poses 8.4 / 36 mm (typical / worst 1%), 3,000
  4.5 / 18, 10,000 2.2 / 7.8, 30,000 1.4 / 4.9.
- How deep a contact is acceptable: he decides from the results; pick no threshold.
- Deleting cluster files at the end: the four SuperCloud trees, CSAIL `learned-ik/` (staged trees, no checkpoints), Engaging's
  old image and trees.
