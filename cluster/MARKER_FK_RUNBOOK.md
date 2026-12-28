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

## State, 2026-12-27 21:50

**Tommy's go for the evaluation** (16:26): *"When training finishes, I want to immediately begin eval. You have my permission to
launch eval sweeps (including searching across settings). Run smokes first, then settings searches, finally the full runs.
Fixed base only for these experiments."* Critic reviews at every stage. The 4 SuperCloud GPU nodes *"remain yours to use"*.
**The plan is `docs/learned-fk-eval-plan.md`** (rules fixed before any result); results go into `docs/learned-fk-feasibility.md`.

**Networks and flows**
- `chain10k` (sha b26607bc; chained, width 512, weight decay 0.3, 10,000 poses; fingertip 2.2 / 7.8 / 20 mm): what the evaluation runs on.
  `chain1k` (7fc3cfc6), `chain3k` (9070d9dd), `chain30k` (31a083ed, weight decay 0.1): the same recipe at other sample counts,
  recording 0, for the side-by-side table.
- Flow A, 25M samples of `chain10k`: job 6652600 (tree `lfk`, 1 volta node), 15.7 steps/s, **done about 02:30 on Dec 28**. A checkpoint
  every 20,000 steps; step 60,000 is exported in `lfkc`, `lfkf`, `lfkt` (npz sha 101158b6).
- Flow B, the 9,000 recorded pairs, the standard recipe stopped at **step 1,400** (best held-out loss of 14 recipes; wider is better even
  with so little data): `..._rec__n6__step1400` (npz sha d4149a97), exported in `lfkf` and `lfkt`.

**Done**: E1 smoke; the control's smoke (LFKSC: 16 of 16 cells solve and hold; against LFKSM on the same cells only the start's gripper pose
differs, the latents and the shared start are identical); LFKTC, LFKTPC. **Margins changed at 19:00** (plan): on poses they apply to the
arm's body only (`body50`, `body100`), since a gripper margin makes 7 of 40 tuning and 6 of 60 reported pose targets impossible; ten
LFKT items and one LFKTB item were withdrawn (their `.claim` folders say so) and replaced by LFKTP / LFKTPC.

| job | tree | what |
| --- | --- | --- |
| 6652600 | lfk | flow A's training. **Never restage `lfk` before it has exported**: the export re-checks the tree |
| 6653087, 6653089, then 6654635; checks 6653093, 6654636 | lfkc | LFKT: settings search, seed 2, flow A at step 60,000 (6654635: two items the first jobs left) |
| 6653752, 6653753; check 6653757 | lfkt | LFKTP: the pose half of the search in the body-only scenes, 15 runs, end-effector space first |
| 6653148; check 6653153 | lfkf | LFKTB: flow B at default settings, and the control with flow A, both on seed 2 |
| done, checked | lfkf, lfkt | LFKNC, LFKNP: actuation space, IPOPT, at four sample counts, seed 1. **Do not open before the headline row is named** (E3) |

Trees on SuperCloud, each with a clone in `results/_stage/`: `lfk` (recordings, fits, flow A), `lfkc`, `lfkf` and `lfkt` (evaluation). Exclude
volta node d-8-2-2: it dropped the shared filesystem at 16:59 and killed the first flow scan.

**Flows for `chain3k` and `chain30k`** (flow A's recipe on one GPU). Engaging: over 2,300 jobs queued ahead; all mine cancelled. CSAIL: 3771734 and
3771735 both failed on `improbablex001` at 21:24. The first stopped at the staged-code check over one unreadable manifest line; the second,
same node, minute and tree, passed that check on all 1,097 files, then found a corrupt pack in a fresh git download. One flipped
character in that line reproduces the first log exactly, so the node damages data; but it is a STOP, so **nothing goes back to CSAIL
before Tommy says so**, and then with `EXCLUDE_NODES=improbablex001,improbablex002`. Otherwise they train on SuperCloud after the full runs.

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

1. **Name the headline row** in the plan (its rule is there) from the end-effector rows of LFKT, LFKTP and LFKTB; commit; only then submit any
   seed-1 row of end-effector space and open LFKNC / LFKNP. Rank all settings with `scripts/marker_fk/rank_settings.py` on LFKT, LFKTC, LFKTP, LFKTPC, LFKTB.
2. **Full runs**, seed 1, 480 cells, volta, PROCS=2: LFKE (28 runs, all that needs no flow A; about 33 GPU-hours) in `lfkf`, then LFKEA (20 runs, about
   18 GPU-hours) from flow A's final step 620,000, exported first; LFKTF (4 runs, seed 3) confirms the one setting that beat its default. A winner
   there means its rows are run again with it.
3. Critic on the results before they are reported. Verdict in the document, options side by side, nothing picked. Merging is Tommy's.
4. End-effector space at 3,000 and 30,000 poses, once their flows exist.
5. The full fast suite on the last commit (tree `lfkt`, weights in `results/_watch/lfkt_extra.txt`).

## Waiting on Tommy

- **Whether to send the two trainings back to CSAIL** without the faulty nodes (above). Nothing else waits on it.
- **The sample count is not picked** (17:00: *"10000 has not been picked. Nothing is being picked yet"*): 10,000 is a working value.
  Show him the options. Tuned: 1,000 poses 8.4 / 36 mm (typical / worst 1%), 3,000
  4.5 / 18, 10,000 2.2 / 7.8, 30,000 1.4 / 4.9.
- How deep a contact is acceptable: he decides from the results; pick no threshold.
- Deleting cluster files at the end: the four SuperCloud trees, CSAIL `learned-ik/` (staged trees, no checkpoints), Engaging's
  old image and trees.
