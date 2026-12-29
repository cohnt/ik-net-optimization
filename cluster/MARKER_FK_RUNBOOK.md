# Marker-based forward model (branch `learned-fk`): runbook

The question, definitions and results are in `docs/learned-fk-feasibility.md` (start at "Where this stands"); the rules fixed before each experiment, and what changed when, in
`docs/learned-fk-eval-plan.md`; Tommy's rulings in the memory `learned-fk-feasibility`. This file: what is left to do, what the names mean, how to run it again, where the data are.

## State, 16:47 on 2026-12-29

**All experiments are done and written up. Nothing is running, and nothing more is planned** (Tommy, 13:12: *"No need. All of this is ultimately exploratory, and will depend on the real arm. Let's not be ridiculous about
planning for every possible outcome."*): propose no further runs.

**Closed with sample count, margins and contact depth open** (Tommy, Dec 29, about 16:50: *"We will close the study without deciding these factors"*). They are in his Todoist task on default settings and headline experiments; 10,000 poses
was only a working value. **Merge and cleanup approved** (Tommy, Dec 29, about 16:52: *"Yes, merge once the tests pass (with the
orchestrator's permission and/or coordination). Then proceed with cleanup"*). In this order: learned-ik-orchestrator merges; the cluster files go, as jobs; what exists only in this worktree moves to the main checkout.

**Ready to merge.** Main e2a7a50 is merged in (5d7bce4). Read for changed defaults: none. In the shared code everything new is behind `grasp_anchor` (default `generating_pose`) or `RECORDS_CONFIG` (only this study's programs), and no
existing random draw moves. Changed for everyone: CSAIL's shared GPU jobs go under `-A csail`, and robots register this study's networks if their weights are present. The branch adds 3.4 MB, 821 generated scene files among it.
**Tests**: the full fast suite on 5d7bce4 (jobs 6675203, 6675204, 6675206): 58 of 59 files. The 59th, `test_csail_scripts.py`, gave its fake work items a budget of exactly the 60 s below which `run_items.sh` refuses an item, so a tick
of the clock lost one now and then; it has 90 s now (f2713da) and passes on a CPU node (6675625) and the laptop. Only that file and documents changed after 5d7bce4.

## Names

Networks (`models/marker_fk/<name>/`; `_r1`, `_r2` are the second and third recording) and their recordings:

| name | recorded |
| --- | --- |
| `chain1k`, `chain3k`, `chain10k`, `chain30k` | settled poses, 0.3 mm marker noise, 0.5% force error; the ones the evaluation runs on |
| `exact1k`, `exact3k`, `exact10k` | settled poses, exact |
| `walk300` ... `walk10k`, `faces300` ... `faces10k` | random walk without and with motions along the boundary, by path length, exact |
| `readwalk1k`, `read1k`, `read3k` | the same two walks at 256 (3k: 770) settling times, corrected for the lag read off the recording, exact |
| `quarter1k`, `half1k`, `early1k` | settled poses read after 0.25, 0.5 (lag corrected) and 1.5 settling times (lag ignored), exact |
| `freshwalk1k`, `slowwalk1k` | `readwalk1k` with noise and scatter, new at every sample or changing slowly |
| `n10000` ... `n1000000`, `chain10000` | early networks at default settings |

Flows: `models/gvs_pushrod9_o1_mfk_<first 8 of the network's sha>_rec` learned from the recording (flow B), without `_rec` from 25M samples of the network (flow A).

Stages (`cluster/manifest_stage<STAGE>.txt`, runs `sc_<STAGE>_*`): LFKE, LFKEQ, LFKEA, LFKU the evaluation at 10,000 poses; LFKM1, LFKM3, LFKM10, LFKM30, LFKUN by number of poses; LFKMI IPOPT, LFKMA flow A and LFKMQ actuation-space AL-SVGD at
the other counts; LFKW*, LFKX* recordings in motion and their settled baseline; LFKRT, LFKRV, LFKRD quick recordings; LFKRN the quick walk with noise and scatter; LFKT*, LFKS* smokes and the settings search; LFKA, LFKB, LFKJSV, LFKNC, LFKNP
actuation space, early.

## Run it again

Every script says at its top how it is called. One recording to the check on the arm: `marker_fk_data_job.sh` or `marker_fk_walk_job.sh` (record), `marker_fk_fit_job.sh` with a list `marker_fk_fits_*.txt` (fit),
`scripts/marker_fk/adopt.py` (make it solvable; commit its JSON and scenes), `marker_fk_flow_scan_job.sh` with `marker_fk_flows_*.txt` (flow, picked by held-out loss), `gen_marker_fk_manifest.py` and `submit_bench.sh` (solve),
`marker_fk_check_job.sh` with `STAGE=` (apply to the simulated arm), `collect_results.sh --stage`, `scripts/marker_fk/summary_tables.py [--by-recording]`; for recordings in motion `report_motion.py`.

```bash
BRANCH=learned-fk CKPTS="<weights to ship>" bash cluster/make_staging_clone.sh $PWD/results/_stage/lfk    # commit first; never stage from the worktree itself
cd results/_stage/lfk && export SC_ROOT=learned-ik-lfk && bash cluster/stage_code.sh
JOB_ENV='LEARNED_IK_ROOT=$HOME/learned-ik-lfk FITS=$HOME/learned-ik-lfk/repo/cluster/<list>.txt' \
  bash cluster/submit_job.sh cluster/marker_fk_fit_job.sh -g volta:2 -s 40 -q xeon-g6-volta -T 04:00:00 -J lfk_fit
```
`LEARNED_IK_ROOT` is required: without it a job looks for its code in the main tree. The venv, Drake and sysdeps of a tree are read-only links into `~/learned-ik`: never install through them.

## Where the data are

- **This worktree** (gitignored, so a removed worktree loses it): the weights of all 67 flows and 66 networks named in a manifest (`models/*_mfk_*`, `models/marker_fk/*/fk.npz`), every run with its arm check
  (`results/gvs_pushrod9_o1`, `results/_solver_logs`, `results/_early/LFKB`), the fits' error tables and training logs (`results/marker_fk`). `results/_stage` holds only clones made by the commands above.
- **SuperCloud**: `~/learned-ik-lfk` (recordings, fits, the large flow's training), `-lfkc`, `-lfkf`, `-lfkg`, `-lfkh`, `-lfkt`, `-lfkw` (solves, tests), about 104 GB. **Only there** (compared file by file on Dec 29; lists in `results/_watch/listing/`): 78 GB of
  intermediate training checkpoints and 3 GB of their exports, weights of fits that were not adopted (245 MB), the simulated recordings (2.2 GB, made again from their seeds), cells of runs stopped early.
- **CSAIL**: `/data/locomotion/scratch/tcohn/learned-ik`, about 15 GB (staged trees, `train/`, the image `lik-noble-d86df407f9e2-3785949.sif`, `cache/`); everything needed from it is here.
- **Engaging**: an old image and trees, not looked at since (needs a login).

An independent recount of every reported row from its raw cells: `results/_watch/critic/recount_all.py <globs>`, then `critic/doc_check.py` looks the documents' table lines up in it. Last run 16:47: 192 rows, no difference, no line missing.

## Traps

- `sbatch` reads options only before the script: `SUBMIT_CMD="sbatch -p xeon-p8 -N 1 -n 1 -c 48 -t 02:00:00 -J <name> -o <name>.log-%j"`. `sbatch --wrap` runs under `sh`: no brace expansion.
- A worker claims nothing once its item allowance (8 h) no longer fits in the job: `WALL=12:00:00` claims for 4 h only. Full runs got `ITEM_TIMEOUT=57600 WALL=36:00:00`; when the queue is full, short jobs fit its gaps
  (`ITEM_TIMEOUT=5400 WALL=01:40:00`).
- A rerun into a used stage needs `state/manifest_stage<STAGE>` cleared or a new stage name. If a flow job fails, the runs that wait for it stay `DependencyNeverSatisfied`: cancel, fix, submit both; finished recipes are skipped.
- Collect from the worktree, not from a clone; the collector files `on_arm.json` under `results/_solver_logs/`, where `report_on_arm.py` finds it.
- Nodes that lost the shared file system: volta d-8-2-2, d-7-12-2; CPU d-16-4-3 was left out of the arm checks too. CSAIL's idle A100s (`sitzmann-a100-1`) do not start CUDA.
- The benchmark refuses to continue a half-done row whose recorded settings differ from the new run's, which a newer commit can cause: move its partial cells aside and start it again.
