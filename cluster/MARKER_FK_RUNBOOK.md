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

## State, 2026-12-27 13:25

| job | what | state |
| --- | --- | --- |
| 6651322 | 48-worker trial of the recordings (20k rows) | done, 2 min 50 s; checked: distinct, uniform, workers independent |
| 6651341 `lfk_data` | the recordings: 1M clean, 1M with 0.5% force error, 20k test | done, 15 min 39 s, 0.2% of draws rejected; 497 MB in `results/marker_fk/data` |
| 6651420 `lfk_fit_trial` | nine fits of `marker_fk_fits_trial.txt`, to time a GPU node | running since 13:08, four fits taking turns on each GPU |

`results/_watch/fit_trial.sh <job>` waits for a fit job and prints its log (`fit_trial.log`).

All code up to the actuation-space runs is committed, reviewed by a critic and tested: `src/marker_fk_program.py`, the
driver's `--fk marker`, `adopt.py`, `check_on_arm.py`, `report_on_arm.py`, `cluster/gen_marker_fk_manifest.py`,
`cluster/marker_fk_check_job.sh`. Not run anywhere yet: MPS in the fit job, `check_on_arm.py --jobs` (cluster only),
AL-SVGD on this arm on a GPU.

## Next, in order

1. Timing run back: seconds per fit, then submit `marker_fk_fits_curve.txt` (82 fits) and `marker_fk_fits_recipe.txt`
   (129) on one node, skipping what is done. Restage first (`stage_code.sh` refuses while a job of this tree runs). Tell
   the orchestrator the duration.
2. Choose the training recipe with `report_fits.py --recipes` (validation loss only), then read the curve with
   `report_fits.py`. **Tommy picks the sample count.** First hint, not a result: a 19 s CPU fit of a small network on
   10,000 poses was off by 10.6 mm (median) and 71 mm (99%) at the fingertip, against a budget of about 7 mm.
3. Actuation space on the network, for several sample counts, so the choice can rest on how many solutions hold and not
   only on millimetres. For each chosen fit:
   - copy `fk.npz` and `bundle.json` back, then `adopt.py <fit> --name <name>` in the worktree; commit
     `models/marker_fk/<name>/` (scenes and `bundle.json`; the weights are gitignored);
   - `python cluster/gen_marker_fk_manifest.py LFKJS --bundles ... --scenes plain,margin100` and commit the list;
   - stage with `CKPTS="$CK models/marker_fk/<name>/fk.npz ..."`; smoke on `debug-gpu` first (2 targets, both solvers);
   - `PROCS=2 bash cluster/submit_bench.sh manifest_stageLFKJS.txt 1` (one solve per GPU), then
     `marker_fk_check_job.sh` with `STAGE=LFKJS` on xeon-p8;
   - `collect_results.sh --stage LFKJS`, `report_on_arm.py results/gvs_pushrod9_o1/benchmark/sc_LFKJS_*`.
   The question is whether SOLVED cells hold. AL-SVGD (`--solvers svgd`) at the chosen count only.
   **Tommy decides whether flows are trained.**
4. Flows: a jrl `Robot` wrapper and registration for a bundle do not exist yet, so the driver cannot load a flow for one
   (`LoadChart` needs a registered name). The flow's sidecar should carry the bundle's sha and refuse another bundle.
   Network samples (25M) and recorded pairs, compared. SuperCloud goes down the evening of Jan 11.

## Waiting on Tommy

- Add a version of the arm with gravity on (stiffer rubber so it can stand), as a side check on how much the accuracy curve
  depends on this arm's segments not influencing each other? About 15 min on one CPU node and a few fits.
- Check the other robots' saved results for extra failures near end-effector half-turns (the jump described at the end of
  the study's document)? Reads saved files only.
- When flows are trained: use a continuous rotation input, which removes that jump but changes the shared formulation?
