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

## State, 2026-12-27 17:30

**Tommy's go for the evaluation** (16:26): *"When training finishes, I want to immediately begin eval. You have my permission to
launch eval sweeps (including searching across settings). Run smokes first, then settings searches, finally the full runs.
Fixed base only for these experiments."* Critic reviews at every stage. The 4 SuperCloud GPU nodes *"remain yours to use"*.
**The plan is `docs/learned-fk-eval-plan.md`** (rules fixed before any result); results go into `docs/learned-fk-feasibility.md`.

**Networks and flows**
- `chain10k` (sha b26607bc; chained, width 512, weight decay 0.3, 10,000 poses; fingertip 2.2 / 7.8 / 20 mm): what the evaluation runs on.
  `chain1k` (7fc3cfc6), `chain3k` (9070d9dd), `chain30k` (31a083ed, weight decay 0.1): the same recipe at other sample counts,
  recording 0, adopted 17:13 for the side-by-side table.
- Flow A, 25M samples of `chain10k`: job 6652600 (tree `lfk`, 1 volta node), 15.7 steps/s, **done about 02:40 on Dec 28**, then its own
  export. A usable checkpoint every 20,000 steps; step 60,000 is exported in `lfkc` and `lfkf` (npz sha 101158b6).
- Flow B, the 9,000 recorded pairs: the scan of 14 recipes (17:17) ranked by held-out loss. Wider is better even with so little data
  (-10.6 at width 64, -11.2 at 256, -13.0 at 512, -15.0 at 1024); best is the standard recipe stopped at **step 1,400** (-15.02),
  exported in `lfkf` as `..._rec__n6__step1400` (npz sha d4149a97). It is flow B from here on; step 1,000 of the first run was the smoke's.

**Done**: E1 smoke (LFKSM): passes the plan's list; a critic recomputed all 80 cells (77 claimed, 77 hold, on-arm agreement 7e-13).
**The control start** is written (`grasp_anchor=mug_position`, commit 0265210), tested, read by a critic (its two findings fixed: a mobile
base refuses it; the test now catches a lost draw).

| job | tree | what |
| --- | --- | --- |
| 6652600 | lfk | flow A's training. **Never restage `lfk` before it has exported**: the export re-checks the tree |
| 6653087, 6653089, 6653090; check 6653093 | lfkc | LFKT: settings search, 46 runs of 160 cells, seed 2, flow A at step 60,000 |
| 6653092; check 6653095 | lfkc | LFKTC: its CPU part, 10 runs |
| 6653147; check 6653152 | lfkf | LFKSC: smoke of the control start, 4 runs of 4 cells |
| 6653148; check 6653153 | lfkf | LFKTB: flow B step 1,400 at default settings, and the control with flow A, both on seed 2 |
| 6653149, 6653150; check 6653154 | lfkf | LFKNC: actuation space, IPOPT, at 1,000 / 3,000 / 10,000 / 30,000 poses, seed 1, margins full and none, CPU nodes. **Do not open its results before the headline row is named** (E3) |
| see `lfkt_tests` | lfkt | the full fast test suite, in a tree that carries the other robots' weights |

Trees on SuperCloud, each with a clone in `results/_stage/`: `lfk` (recordings, fits, flow A), `lfkc` and `lfkf` (evaluation), `lfkt`
(tests only). Exclude volta node d-8-2-2: it dropped the shared filesystem at 16:59 and killed the first flow scan.

**Other clusters (17:15).** CSAIL: no working free GPU (idle nodes isola-ada6000-1 and sitzmann-a100-1 cannot start CUDA). Engaging: L40S and H200
free; its image build timed out at 1 h, and training no longer needs it (`flow_job.sh` builds `light_env.sh` on the node). Planned there:
flows for `chain3k` and `chain30k` with flow A's recipe, from clone `lfke`:
`GPU=l40s CPUS=8 FLOW_BUNDLE=chain3k FLOW_RUN=chain3k_n6 FLOW_STEP=620000 FLOW_ARGS=--max_steps=620000,--nb_nodes=6,... bash cluster/engaging/submit.sh flow`,
a second leg with `AFTER=<job>` (6 h per job).

**Traps met today.** `sbatch` reads options only before the script (`SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 48 -t 02:00:00 -J <name>
-o <name>.log-%j"`); the runner starts no item unless its 8 h allowance fits, so `WALL=12:00:00` even for a smoke; staging is
refused while a job of the tree runs (`stage.sh` now says NOT STAGED); nodes given up are gone for 20-40 min, so queue the
next work before the last ends; a rerun into a used stage needs its `state/manifest_stage<STAGE>` cleared or a new stage name.
Collect from the worktree, not from a clone (`SC_ROOT=learned-ik-<tree> bash cluster/collect_results.sh --stage <STAGE>`); it files `on_arm.json` under
`results/_solver_logs/`, where `report_on_arm.py` finds it.

Helpers in `results/_watch/` (gitignored): `stage.sh` (`TREE=lfkc EXTRA="models/marker_fk/n10000/fk.npz models/marker_fk/chain10k/fk.npz ..."`),
`all_jobs.sh` (waits for the next job of `jobs.txt` to end; restart it after each), `flow_end.sh` (flow A's end, `main_end.log`). If the
session's watchers are gone, ask `sacct`.

## Next, in order

1. **Rank the search**: collect LFKT, LFKTC, LFKTB, then `python scripts/marker_fk/rank_settings.py results/gvs_pushrod9_o1/benchmark/sc_LFKT_* .../sc_LFKTC_*`.
   A non-default winner is run beside the default on seed 3 with flow A's final checkpoint, by the plan's rule.
2. **Name the headline row** in the plan (one solver, one margin level, one flow; from LFKT and LFKTB), commit, and only then submit any seed-1 row
   of end-effector space.
3. **Full runs** (E3), seed 1, 480 cells, all on volta with PROCS=2: first what does not need flow A (actuation space, flow B, the control with
   flow B), then flow A's rows from its final checkpoint. About 35 min a run, 8 GPUs.
4. Critic on the results before they are reported. Verdict in the document, options side by side, nothing picked. Merging is Tommy's.
5. Flows at other sample counts (Engaging), then end-effector space at those counts.

## Waiting on Tommy (nothing blocks)

- **The sample count is not picked** (17:00: *"10000 has not been picked. Nothing is being picked yet"*): 10,000 is a working value.
  Show him the options. Tuned: 1,000 poses 8.4 / 36 mm (typical / worst 1%), 3,000
  4.5 / 18, 10,000 2.2 / 8.1, 30,000 1.4 / 5.0.
- How deep a contact is acceptable: he decides from the results; pick no threshold.
- Deleting cluster files at the end: the four SuperCloud trees, CSAIL `learned-ik/` (two staged trees, no checkpoints), Engaging's
  old image and trees.
