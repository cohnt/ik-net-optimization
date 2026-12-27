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

## State, 2026-12-27 13:40

| job | what | state |
| --- | --- | --- |
| 6651322 | 48-worker trial of the recordings (20k rows) | done, 2 min 50 s; checked: distinct, uniform, workers independent |
| 6651341 `lfk_data` | the recordings: 1M clean, 1M with 0.5% force error, 20k test | done, 15 min 39 s, 0.2% of draws rejected; 497 MB in `results/marker_fk/data` |
| 6651420 `lfk_fit_trial` | nine fits of `marker_fk_fits_trial.txt`, to time a GPU node | done, 22 min: eight fits take 16.5 min, four taking turns on each GPU |
| 6651534 `lfk_fit_curve` | the curve, `marker_fk_fits_curve.txt` (82) | running since 13:32; eight per GPU side by side (MPS) is about twice as fast, so done around 14:45 |
| 6651536 `lfk_fit_rec10k` | recipes at 10,000 poses, `marker_fk_fits_recipe.txt` (45) | the same |
| 6651537 `lfk_fit_rec30k` | recipes at 30,000 poses, `marker_fk_fits_recipe30k.txt` (42) | the same |

`results/_watch/fits.sh "<job>:<job name> ..."` reports starts, first results, failures and ends;
`results/_watch/stage.sh` refreshes the clone and stages the branch tip. Fit summaries come back with rsync of
`*/bundle.json` into `results/marker_fk/fits`; weights only for fits that get adopted.

First numbers (0.3 mm marker noise, 0.5% force error; fingertip error, median / 99%): 300 poses 67 / 303 mm, 10,000 poses
5.1-5.6 / 25-26 mm, 1,000,000 poses 0.6 / 2.8 mm. The plain network needs more poses than an arm could easily record.

All code up to the actuation-space runs is committed, reviewed by a critic and tested: `src/marker_fk_program.py`, the
driver's `--fk marker`, `adopt.py`, `check_on_arm.py`, `report_on_arm.py`, `cluster/gen_marker_fk_manifest.py`,
`cluster/marker_fk_check_job.sh`. Not run anywhere yet: `check_on_arm.py --jobs` (cluster only), AL-SVGD on this arm on
a GPU.

## Next, in order

1. When the three fit jobs end: fetch the summaries, tell the orchestrator the nodes are free.
2. Choose the training recipe with `report_fits.py --recipes` (validation loss only), then read the curve with
   `report_fits.py`. **Tommy picks the sample count.**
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

Decided 2026-12-27: no version of the arm with gravity ("Do not worry about gravity"); the check of the other robots'
saved results for extra failures near half-turns is approved, and its result goes into the study's document.

- When flows are trained: use a continuous rotation input, which removes that jump but changes the shared formulation?
