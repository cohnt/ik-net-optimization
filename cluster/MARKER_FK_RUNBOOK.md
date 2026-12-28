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

## State, 2026-12-28 00:15

**Tommy's go for the evaluation** (16:26): *"When training finishes, I want to immediately begin eval. You have my permission to
launch eval sweeps (including searching across settings). Run smokes first, then settings searches, finally the full runs.
Fixed base only for these experiments."* Critic reviews at every stage. The 4 SuperCloud GPU nodes *"remain yours to use"*.
**Tonight, until he says otherwise in the morning: next to nothing on the laptop** (23:13, through the orchestrator).
**The plan is `docs/learned-fk-eval-plan.md`** (rules fixed before any result); results go into `docs/learned-fk-feasibility.md`.

**Networks and flows**
- `chain10k` (sha b26607bc; chained, width 512, weight decay 0.3, 10,000 poses; fingertip 2.2 / 7.8 / 20 mm): what the evaluation runs on.
  `chain1k` (7fc3cfc6), `chain3k` (9070d9dd), `chain30k` (31a083ed, weight decay 0.1): the same recipe at other sample counts,
  recording 0, for the side-by-side table.
- Flow A, 25M samples of `chain10k`: job 6652600 (tree `lfk`, 1 volta node), 15.7 steps/s, **done about 02:30 on Dec 28**. Step 60,000 is
  exported in `lfkc`, `lfkf`, `lfkt` (npz sha 101158b6). **Never restage `lfk` before the last step is exported**: the export re-checks the tree.
- Flow B, the 9,000 recorded pairs, stopped at **step 1,400** (best held-out loss of 14 recipes): `..._rec__n6__step1400` (npz sha d4149a97),
  exported in `lfkf`, `lfkt` and `lfkg`.

**Done**: both smokes; the end-effector half of the search. **The headline row is named** (plan, 23:30): AL-SVGD, full margins, flow B. In
actuation space AL-SVGD's default is not its best setting: damping 100 holds 159 and step size 1.0 holds 157 of 160 grasps, the default 137. Three settings
were stopped early because they could not win (plan, E2); their partial cells are in `results/_watch/partial/`.

| job | tree | what |
| --- | --- | --- |
| 6652600 | lfk | flow A's training |
| 6655541, 6655542 (since 00:07); check 6655545 | lfkg | **LFKE: the full runs that need no flow A** (24 rows: flow B, its control, actuation space under IPOPT) |
| 6655880; check 6655881 | lfkh | **LFKTGD: damping 100 against the default for actuation AL-SVGD on seed 3** (on seed 2: 315 against 293 of 320, 23 cells gained, 1 lost) |
| 6655882; check 6655883 | lfkh | LFKTFC: the same for actuation IPOPT's centring weight 0.01 (CPU node) |
| 6654635; check 6654636 | lfkc | LFKT: actuation AL-SVGD's default, grasps at half margins (poses without margins are done) |
| lfkt_tests | lfkt | the full fast test suite on ea92bf4 |
| CSAIL 3772563, 3772564 | roots/11db7bb89cf9 | flow A's recipe for `chain3k` and `chain30k`, one RTX 3090 each, about 20 steps/s, done about 08:15; checkpoints in `learned-ik/train/chain{3,30}k_n6` |

Trees on SuperCloud, each with a clone in `results/_stage/`: `lfk` (recordings, fits, flow A), `lfkc`, `lfkf`, `lfkt`, `lfkg`, `lfkh` (evaluation). Exclude
volta node d-8-2-2: it dropped the shared filesystem at 16:59 and killed the first flow scan.

**CSAIL.** At 21:24 two jobs failed on `improbablex001`: one at the staged-code check over a single unreadable manifest line, the other on a corrupt
download after passing that check on the same tree. Tommy, 23:27: *"This doesn't seem like a problem. Freshly copy the code from git and re
queue"*. Resubmitted from a new clone (`results/_stage/lfkcs2`, commit 11db7bb) with `EXCLUDE_NODES=improbablex001,improbablex002,improbablex003,improbablex004`.
Watch with `results/_watch/csail_flow.sh <job> <run> <log stem>`; that also keeps the login alive. Copy back only `export/*.npz` and `.arch.json`.

**Traps met today.** `sbatch` reads options only before the script (`SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 48 -t 02:00:00 -J <name>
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

1. **Seed-3 confirmations** (plan, E2). When LFKTGD is checked: if damping 100 passes the rule there, submit LFKEQD (actuation space's four AL-SVGD
   rows with it), else LFKEQ (the default); both lists are staged in `lfkh`. LFKEQS and LFKTGS (step size 1.0) are for nothing unless damping
   100 fails; delete what is not used. The two end-effector confirmations (LFKTF: IPOPT, correction penalty 100; LFKTFS: AL-SVGD, damping 100) need flow A's last step.
2. **When flow A ends** (about 02:30): export step 620,000 into `lfkg`, submit LFKEA (20 rows, about 18 GPU-hours) there, and LFKTF; LFKTFS is staged in `lfkh` only.
3. Early on-arm checks while rows finish: the same check job with `STAGE=LFKE`; it skips what is checked.
4. Tables: `scripts/marker_fk/summary_tables.py` on the checked LFKE*, LFKEA* and LFKEQ* runs together. Critic on the results before they are reported. Verdict in the document, options side by side, nothing picked. Merging is Tommy's.
5. End-effector space at 3,000 and 30,000 poses, once their flows exist.
6. The full fast suite on the last commit, as a cluster job (tree `lfkt`, weights in `results/_watch/lfkt_extra.txt`: 2.5 GB, a quarter of an hour to copy, so
   never into a tree the evaluation waits for).

## Waiting on Tommy

- **The sample count is not picked** (17:00: *"10000 has not been picked. Nothing is being picked yet"*): 10,000 is a working value.
  Show him the options. Tuned: 1,000 poses 8.4 / 36 mm (typical / worst 1%), 3,000
  4.5 / 18, 10,000 2.2 / 7.8, 30,000 1.4 / 4.9.
- How deep a contact is acceptable: he decides from the results; pick no threshold.
- Deleting cluster files at the end: the four SuperCloud trees, CSAIL `learned-ik/` (staged trees, no checkpoints), Engaging's
  old image and trees.
