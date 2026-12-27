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

## State, 2026-12-27 17:00

**Tommy's go for the evaluation** (16:26): *"When training finishes, I want to immediately begin eval. You have my permission to
launch eval sweeps (including searching across settings). Run smokes first, then settings searches, finally the full runs.
Fixed base only for these experiments."* Critic reviews at every stage. The 4 SuperCloud GPU nodes *"remain yours to use"*.
**The plan is `docs/learned-fk-eval-plan.md`** (rules fixed before any result; revised after a critic); results go into
`docs/learned-fk-feasibility.md`.

**Networks and flows**
- `chain10k`: the forward network everything runs on (sha b26607bc; chained, width 512, weight decay 0.3, 10,000 poses;
  fingertip 2.2 / 7.8 / 20 mm). It replaced `chain10000`, the same weights, whose margin scenes left one base sphere unchecked
  against the table (found by a critic, fixed in a38552b). Robots `gvs_pushrod9_o1_mfk_b26607bc` and `..._rec`.
- Flow A, 25M samples of it: job 6652600 (tree `lfk`, 1 volta node), 15.7 steps/s, **done about 02:40 on Dec 28**, then its own
  export. A usable checkpoint every 20,000 steps; step 60,000 is exported in `lfkc`.
- Flow B, the 9,000 recorded pairs: done. Best held-out loss at step 1,000, its first checkpoint, then steadily worse: it
  overfits at once. Exported in `lfkc`; the scan below looks for a recipe that suits so little data.

| job | tree | what | state |
| --- | --- | --- | --- |
| 6652600 | lfk | flow A's training. **Never restage `lfk` before it has exported**: the export re-checks the tree | running |
| 6653017, 6653018 | lfkc | LFKSM, the smoke of end-effector space: 20 items, 2x2 cells, seed 2, flows A (step 60,000) and B, both solvers, both starts, full margins, beside actuation space | queued 16:55 |
| 6653021 | lfkc | the smoke's on-arm check | after them |
| 6653019 | lfkc | 14 small flows on the recorded pairs, ranked by held-out loss (`marker_fk_flows_recorded.txt`) | queued 16:55 |
| 6652615, 6652616 | lfkf | LFKB: actuation space, IPOPT, on the superseded `chain10000`, and its check; background only | 4 of 6 done |

Trees on SuperCloud, each with a clone in `results/_stage/`: `lfk` (recordings, fits, trainings), `lfkc` (**the evaluation**),
`lfkf` (free after LFKB). CSAIL and Engaging had no working free GPU that evening (CSAIL's only idle GPU nodes, isola-ada6000-1
and sitzmann-a100-1, cannot start CUDA; Engaging quoted two days); training jobs for both exist (`cluster/csail/submit_flow.sh`,
`cluster/engaging/submit.sh flow`). Engaging's image was being rebuilt (34865535): when done, `submit.sh record-sif` from clone `lfke`.

**Traps met today.** `sbatch` reads options only before the script (`SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 48 -t 02:00:00 -J <name>
-o <name>.log-%j"`); the runner starts no item unless its 8 h allowance fits, so `WALL=12:00:00` even for a smoke; staging is
refused while a job of the tree runs (`stage.sh` now says NOT STAGED); nodes given up are gone for 20-40 min, so queue the
next work before the last ends; a rerun into a used stage needs its `state/manifest_stage<STAGE>` cleared or a new stage name.

Helpers in `results/_watch/` (gitignored): `stage.sh` (`TREE=lfkc EXTRA="models/marker_fk/n10000/fk.npz models/marker_fk/chain10k/fk.npz"`),
`wait_job.sh <job> '<remote command>'`, `flow_run.sh` / `flow_end.sh` (a training's speed / end), `fits_f.sh`. This session's watchers write
`smoke.log`, `flowscan.log`, `main_end.log`, `lfkb.log` there; if they are gone, ask `sacct`.

## Next, in order

1. **Smoke** (`smoke.log`): 20 items done, no error, 20 `on_arm.json`. Collect (`cd results/_stage/lfkc && SC_ROOT=learned-ik-lfkc bash
   cluster/collect_results.sh --stage LFKSM`), check the plan's E1 list (`start_q_error`, one scene fingerprint, the flow in the sidecar), run
   `report_on_arm.py` on EE and actuation runs together. Then a critic on the smoke's raw output.
2. **Settings search** (E2): lists are ready, `manifest_stageLFKT.txt` (46 items, volta, PROCS=2) and `manifest_stageLFKTC.txt` (10 items,
   `PARTITION=xeon-p8 PROCS=10`), about 2-3 h on 3 nodes. They name flow A's step 60,000: export a newer one first
   (`marker_fk_flow_export_job.sh`, `STEP=last`) and regenerate (the commands are the lists' own header lines). Then their on-arm checks.
   Rank by the plan's rule; confirm the winners on seed 3 with flow A's final checkpoint.
3. **The control start** (approved 17:00): an option, off by default, that draws the gripper's orientation at random for a grasp's
   native start and for every native draw of AL-SVGD's swarm, keeping only the mug's position (`GraspCStart` in
   `src/generic_program.py` is the rule it replaces). Write it with a test, have a critic read it, smoke it, add its rows to E3.
4. **Flow B**: take the scan's best by held-out loss, export it, smoke it.
5. **Full runs** (E3): seed 1, 480 cells, {A, B, actuation} x {IPOPT, AL-SVGD} x {grasp, pose}, EE from both starts, chosen margins and
   none, all on volta with PROCS=2. Name the headline row in the plan before submitting. Estimate 60 runs x 35 min / 8 GPUs = 4-5 h.
6. Critic on the results before they are reported. Verdict in the document. Full test suite as a cluster job. Merging is Tommy's.

## Waiting on Tommy (nothing blocks)

- **The sample count is not picked** (17:00: *"10000 has not been picked. Nothing is being picked yet"*): 10,000 is a working value.
  Show him the options. Tuned: 1,000 poses 8.4 / 36 mm (typical / worst 1%), 3,000
  4.5 / 18, 10,000 2.2 / 8.1, 30,000 1.4 / 5.0.
- How deep a contact is acceptable: he decides from the results; pick no threshold.
- Deleting cluster files at the end: the three SuperCloud trees, CSAIL `learned-ik/` (two staged trees, no checkpoints), Engaging's
  old image and trees.
