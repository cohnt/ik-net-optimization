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

## State, 2026-12-27 15:50

**The network for the flows: `chain10000`** (sha b26607bc, robots `gvs_pushrod9_o1_mfk_b26607bc` and `..._rec`): chained, width
512, weight decay 0.3, 10,000 poses, recording 0; best validation loss of ten settings. Fingertip 2.2 mm typical, 8.1 mm
worst 1%, 21 mm single worst. 10,000 poses is the count taken from Tommy's 0.5 cm remark; he has not formally picked one.

**Flow training runs since 15:42** (Tommy, 14:58: *"it's probably worth launching the ikflow training job(s)"*; 15:23: also use
CSAIL and Engaging for GPU jobs, *"obviously not for things that require exact parity"*). One node or one GPU per training: four V100
nodes took 0.10 s per step, one takes 0.07, because the nodes wait on each other. Same recipe everywhere: 2048 samples per
step, 620,000 steps, 6 blocks, latent 9, learning rate 1.5e-4, `--step_lr_every=2441`.

| job | where | what | state |
| --- | --- | --- | --- |
| 6652600 | SuperCloud `lfk`, 1 volta node | main flow, 25M samples of `chain10000`; run `gvs_pushrod9_o1_mfk_b26607bc_n6`, exports itself | running since 15:42 |
| 3768520, 3768613 | CSAIL, preemptible | the same flow, tried on the only two idle GPU nodes: both failed at once, nothing trained | CUDA does not start on `isola-ada6000-1` and `sitzmann-a100-1` ("unknown error", though `nvidia-smi` and the driver module look fine); every other GPU there was taken |
| 6652603 | SuperCloud `lfk`, 1 volta node | flow on the 9,000 recorded pairs, batch 512, 30,000 steps, a checkpoint per 1,000; then `pick_flow_checkpoint.py` | running since 15:50 |
| 6651818, 6652229 | SuperCloud `lfkc`, xeon-p8 | LFKA (actuation space, IPOPT, plain networks): 18 of 24 runs done and checked; grasps with margins still run; then their on-arm check | until about 16:00 |
| 6652615, 6652616 | SuperCloud `lfkf`, xeon-p8 | LFKB: the same on `chain10000`, 6 runs; then their on-arm check | running since 15:34 |
| 34865535 | Engaging, CPU, preemptible | rebuild of the image (the laptop's record of its hash was lost): then `submit.sh record-sif` from the clone `lfke` | running since 15:44. Its scheduler quoted two days or more for any GPU job, even 45 min |
| 6652760-62 | SuperCloud `lfkf`, 1 volta node each | tuned chained networks at 3,000, 1,000 and 30,000 poses (27 fits each): how few recordings are enough | queued 15:50 |

Done: every fit (`results/marker_fk/fits`, 242 summaries), LFKJSV's two runs without margins (the rest stopped). Results are in the document.
Ready, not submitted: `manifest_stageLFKBSV.txt` (AL-SVGD on `chain10000`, 6 runs).

Trees, each with a clone in `results/_stage/`: SuperCloud `~/learned-ik-{lfk,lfkc,lfkf}`; CSAIL clone `lfkcs` (roots
`70ca3d910048`, `57c3b5dc7120`, and `train/chain10000_n6`, empty); Engaging clone `lfke`. Training needs no Drake, so CSAIL's job builds a pinned environment on the node's disk
(`cluster/light_env.sh`, a few minutes); benchmarks there would need the image (2 h to build).

`sbatch` takes options only BEFORE the script: the first three on-arm checks (6651820, 6651848, 6652167) ran with one core
because of that and were cancelled. `submit_job.sh` now refuses it; give them as `SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 48
-t 02:00:00 -J <name> -o <name>.log-%j"`.

Background watchers of this session report the ends (logs in `results/_watch/`); if they are gone, ask `sacct`.

Watchers and helpers, all in `results/_watch/` (gitignored): `fits.sh` / `fits_c.sh "<job>:<name> ..."`, `wait_job.sh <job>
'<remote command>'`, `stage.sh` (`TREE=lfk|lfkc|lfkf`, `EXTRA="models/marker_fk/<name>/fk.npz ..."`, about 3 min;
`FORCE_STAGE=1` only when nothing the tree's running jobs import has changed).

First numbers (0.3 mm marker noise, 0.5% force error; fingertip error, median / 99%): 300 poses 67 / 303 mm, 10,000 poses
5.1-5.6 / 25-26 mm, 30,000 4.0 / 14, 100,000 1.6 / 6.5, 1,000,000 0.6 / 2.8. Without force error in the recording, 30,000
poses give 0.4 / 5 mm: the arm's scatter while recording sets the accuracy, not the network. Settings (validation loss only):
weight decay 0.1 is best at 30,000 poses, width 128 at 10,000; combinations not tried yet.

All code is committed, tested and reviewed, including what flows need (merged from `learned-fk-flow`, 2026-12-27): robots by
name (`src/marker_fk/{robot,register}.py`), `build_flow_dataset.py`, `pick_flow_checkpoint.py`, the bundle's sha in a flow's
sidecar, `cluster/marker_fk_flow_data_job.sh`. Never run on a GPU or on the cluster yet.

## Next, in order

1. **Tommy picks the sample count**; the tuned chained network at 1,000, 3,000 and 30,000 poses would inform it.
2. LFKA's last runs, LFKB: collect, `report_on_arm.py`. He sets no overlap allowance in advance (2026-12-27: *"Let's see what we get
   and decide then"*): show the holding share at every depth and pick no threshold.
3. When a flow is done: SuperCloud exports `models/<robot>/<robot>__n6__step620000` (convert it to `.npz` there). Then `gen_marker_fk_manifest.py <STAGE> --bundles chain10000 --arms
   learned --checkpoint <npz>`. SuperCloud goes down the evening of Jan 11.
4. End-effector space against actuation space on the same machine type and PROCS (rerun the actuation rows beside it: the
   LFKA seconds are from a CPU node), then the verdict in the document.
5. At the end: `~/learned-ik-lfkc` can go; deleting
   cluster files needs Tommy's OK.

## Waiting on Tommy

Decided 2026-12-27: no version of the arm with gravity ("Do not worry about gravity"); the check of the other robots'
saved results for extra failures near half-turns is approved, and its result goes into the study's document.

- When flows are trained: use a continuous rotation input, which removes that jump but changes the shared formulation?
