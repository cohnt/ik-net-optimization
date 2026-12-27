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

## State, 2026-12-27 14:20

Two cluster trees, so that nothing is restaged under running jobs: `~/learned-ik-lfk` (recordings, all fits' output) and
`~/learned-ik-lfkc` (made for the chained network; its fits write into the first tree's `results/marker_fk/fits`). Each has a
clone, `results/_stage/lfk` and `results/_stage/lfkc`.

| job | tree | what | state |
| --- | --- | --- | --- |
| 6651341 | lfk | the recordings: 1M clean, 1M with 0.5% force error, 20k test | done, 15 min 39 s; 497 MB in `results/marker_fk/data` |
| 6651420 | lfk | nine fits to time a GPU node | done: eight fits in 16.5 min without MPS; with it sixteen take about as long |
| 6651537 | lfk | training settings at 30,000 poses (42 fits) | done |
| 6651534, 6651536 | lfk | the curve (82 fits); settings at 10,000 poses (45) | running since 13:32, until about 14:45 |
| 6651644 | lfk | smoke test on debug-gpu, IPOPT and AL-SVGD on `n10000` | passed |
| 6651770 | lfk | LFKJSV: actuation space, AL-SVGD, `n10000`, 6 runs, one solve per GPU | running since 14:12 |
| 6651848 | lfk | the on-arm check of LFKJSV | starts when 6651770 ends |
| 6651818 | lfkc | LFKA: actuation space, IPOPT, `n10000 n30000 n100000 n1000000`, 3 scenes, 24 runs, one xeon-p8 node | running since 14:13 |
| 6651820 | lfkc | the on-arm check of LFKA | starts when 6651818 ends |
| 6651821-23 | lfkc | the chained network's fits (46, three lists) | wait for GPU nodes |

Background watchers of this session report the ends of 6651534/36, 6651770, 6651820 and 6651821-23 (logs `fits.log`,
`lfkjsv.log`, `lfka.log`, `fits_c.log` beside the scripts); if they are gone, ask `sacct`.

Watchers and helpers, all in `results/_watch/` (gitignored): `fits.sh` / `fits_c.sh "<job>:<name> ..."`, `wait_job.sh <job>
'<remote command>'`, `stage.sh` (`TREE=lfk|lfkc`, `EXTRA="models/marker_fk/<name>/fk.npz ..."`, `FORCE_STAGE=1` only when
nothing the tree's running jobs import has changed).

First numbers (0.3 mm marker noise, 0.5% force error; fingertip error, median / 99%): 300 poses 67 / 303 mm, 10,000 poses
5.1-5.6 / 25-26 mm, 30,000 4.0 / 14, 100,000 1.6 / 6.5, 1,000,000 0.6 / 2.8. Without force error in the recording, 30,000
poses give 0.4 / 5 mm: the arm's scatter while recording sets the accuracy, not the network. Settings (validation loss only):
weight decay 0.1 is best at 30,000 poses, width 128 at 10,000; combinations not tried yet.

All code is committed, tested and reviewed, including what flows need (merged from `learned-fk-flow`, 2026-12-27): robots by
name (`src/marker_fk/{robot,register}.py`), `build_flow_dataset.py`, `pick_flow_checkpoint.py`, the bundle's sha in a flow's
sidecar, `cluster/marker_fk_flow_data_job.sh`. Never run on a GPU or on the cluster yet.

## Next, in order

1. When the fits end: fetch the summaries, tell the orchestrator which nodes are free, read the curve (plain and chained:
   `report_fits.py results/marker_fk/fits`) and the settings (`--recipes`, validation loss only). Then one round of
   combinations at 10,000 and 30,000 poses, three subsets each: width 128 / 256 / 512 with weight decay 0.1 / 0.3 / 1, for
   the chained network, and for the plain one only if chaining does not clearly win (54 fits per structure, about 40 min
   on 3 nodes). Tommy (2026-12-27): 0.5 cm typical error may be workable, do not hold later stages for it. Show him the
   curve as a chart.
2. When 6651820 ends: `cd results/_stage/lfkc && SC_ROOT=learned-ik-lfkc bash cluster/collect_results.sh --stage LFKA`, copy
   the runs to the worktree's `results/gvs_pushrod9_o1/benchmark/`, `report_on_arm.py <runs>`. The same for LFKJSV when
   6651848 ends (clone and tree lfk). A 12-attempt preview at 10,000 poses (plain scene, laptop): grasps 12/12 solved, 10
   hold, the other 2 press the palm 3.7 mm into the mug; poses 6/12 solved, all 6 hold, 5.5 mm off. The question is
   whether SOLVED cells hold, and how that depends on the sample count, the margins and the overlap allowed.
   **Tommy decides whether flows are trained.** He sets no overlap allowance in advance (2026-12-27: *"Let's see what we get
   and decide then"*): show the holding share at every depth and pick no threshold.
3. Flows, on his go. Network samples: `JOB_ENV="BUNDLE=<name> SOURCE=network" ... marker_fk_flow_data_job.sh`, then
   `ROBOT=gvs_pushrod9_o1_mfk_<sha8> submit_train.sh <run> 4 96:00:00 -- --max_steps=620000 --nb_nodes=6 --dim_latent_space=9
   --learning_rate=1.5e-4 --step_lr_every=2441` as the arm's existing flow (17.5 h on 4 nodes). Recorded pairs: `SOURCE=recording`,
   robot `..._rec`; it overfits, so save often (`--checkpoint_every=1000`), `RUN_EXPORT=0`, and `pick_flow_checkpoint.py`. 9,000
   training pairs are 17 steps per epoch on 2 GPUs and the trainer stops at 5,000 epochs, so at most 85,000 steps.
   SuperCloud goes down the evening of Jan 11.
4. End-effector space against actuation space on the same machine type and PROCS (rerun the actuation rows beside it: the
   LFKA seconds are from a CPU node), then the verdict in the document.
5. At the end: `~/learned-ik-lfkc` can go; deleting
   cluster files needs Tommy's OK.

## Waiting on Tommy

Decided 2026-12-27: no version of the arm with gravity ("Do not worry about gravity"); the check of the other robots'
saved results for extra failures near half-turns is approved, and its result goes into the study's document.

- When flows are trained: use a continuous rotation input, which removes that jump but changes the shared formulation?
