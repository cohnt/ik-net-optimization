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

## State, 2026-12-27 13:07

| job | what | state |
| --- | --- | --- |
| 6651322 | 48-worker trial of the recordings (20k rows) | done, 2 min 50 s; checked: distinct, uniform, workers independent |
| 6651341 `lfk_data` | the recordings: 1M clean, 1M with 0.5% force error, 20k test | running since 12:51, about 20 min |
| (automatic) `lfk_fit_trial` | nine fits of `marker_fk_fits_trial.txt`, to time a GPU node | submitted by `results/_watch/after_data.sh` when the data job ends; log beside it |

If the chain died: read `results/_watch/after_data.log`, check the data job with sacct, then run the commands above by
hand with `FITS=.../marker_fk_fits_trial.txt`.

**In the worktree, not committed, waiting for a critic's report:** `src/marker_fk_program.py`, the `--fk marker` changes in
`scripts/gvs_arm/gvs_arm_benchmark.py` and `src/benchmark.py`, `scripts/marker_fk/check_on_arm.py`, `report_on_arm.py`,
`tests/test_marker_fk_program.py`, `tests/test_marker_fk_on_arm.py`. All their tests pass.

## Next, in order

1. Timing run back: seconds per fit, then submit `marker_fk_fits_curve.txt` (82 fits) and `marker_fk_fits_recipe.txt`
   (129), skipping what is done. Tell the orchestrator the duration.
2. Critic's findings on the optimization and scoring code: fix, then commit. In the same pass, `report_on_arm.py`:
   remove `--exact` and every exact-model column (Tommy: no exact baseline), reference all cells for every solver, and add
   the paired comparison of the two methods on the same cells (solved-and-holds with exact McNemar, iterations, cost on
   shared cells, wall clock). Call them actuation space (`numerical`) and end-effector space (`learned`).
3. Choose the training recipe with `report_fits.py --recipes` (validation loss only), then read the curve with
   `report_fits.py`. **Tommy picks the sample count.** First hint, not a result: a 19 s CPU fit of a small network on
   10,000 poses was off by 10.6 mm (median) and 71 mm (99%) at the fingertip, against a budget of about 7 mm.
4. `adopt.py` the chosen fit, then actuation-space runs on it (IPOPT, AL-SVGD with `svgd_kernel=q`; grasp and pose; scenes
   plain, margin50, margin100; `--seed 1 --targets 60 --guesses 8`), `check_on_arm.py`, report. The question is whether
   SOLVED cells hold. **Tommy decides whether flows are trained.**
5. Flows: a jrl `Robot` wrapper and registration for a bundle do not exist yet (`LoadChart` needs them); network samples
   (25M) and recorded pairs, compared. The end-effector-space runs need them. SuperCloud goes down the evening of Jan 11.

## Waiting on Tommy

- Add a version of the arm with gravity on (stiffer rubber so it can stand), as a side check on how much the accuracy curve
  depends on this arm's segments not influencing each other? About 15 min on one CPU node and a few fits.
- Check the other robots' saved results for extra failures near end-effector half-turns (the jump described at the end of
  the study's document)? Reads saved files only.
- When flows are trained: use a continuous rotation input, which removes that jump but changes the shared formulation?
