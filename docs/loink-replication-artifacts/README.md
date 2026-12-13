# LOInK replication: the small artifacts

These are the small files from `results/loink_replication/` (gitignored), kept here because
parts of the recipe exist only in them. The bulky outputs (the two HSA datasets, `hsa/train*.npz`,
`planar3dof/data_lc1.0.npz`, every `model.pt` and `val_idx.npy`, ~1.1 GB) were deleted on
2026-12-13 (Thomas's call) as regenerable. The code is at the git tag `archive/chart-loink`,
under `scripts/loink_replication/`. The write-up and every headline number are in
`docs/loink-replication.md`; the K-ladder table is in `docs/notes-chart.md`.

The layout mirrors `results/loink_replication/`: per-run `final.json`, `*.stdout`, `*.uptime`,
`summary.json`, eval logs, datagen logs, and the figure PNGs (fig3/4/8/9/10). The figures exist
only here; regenerating them means retraining, which is seeded but not pixel-identical.
`npz_metadata.json` holds each deleted `.npz`'s embedded metadata, array shapes and small arrays
(offsets, normalisation means and SDs).

## Regenerating

Everything is seeded (seed 0) and runs on a CPU: about 9 min per dataset and 2-8 min per training
run, ~2 h in total. It needs soromox 0.5.0, jax 0.11.2 and optimistix 0.1.0 (pinned in
`cluster/engaging/constraints.txt`).

- **HSA datasets.** These ran with `--chunk 10000`. The committed default is 1000, and the chunk
  index seeds each draw, so the chunk size must be given:
  - `python scripts/loink_replication/hsa_dataset.py --n 2000000 --seed 0 --chunk 10000 --out results/loink_replication/hsa_n2000000_seed0.npz`
  - The symmetric-U set adds `--u-lo-frac -1.0` (out: `hsa_symU_n2000000_seed0.npz`).
- **Training sets and runs.** `hsa/train.npz`, `train_symU.npz` and `train_ubar_mid.npz`
  (`--u-bar mid`) are derived from those datasets by `hsa.py`; see each file's `src` in
  `npz_metadata.json`. Each run's settings are in its `final.json` and `.stdout`.
- **`planar3dof/mirror_convention_probe/`** cannot be produced by the committed code without an
  edit. Its data uses the all-counter-clockwise convention, `SIGN = (1, 1, 1)`, while
  `planar3dof.py` hard-codes `SIGN = (1, -1, -1)` (line 54) with no flag. Its bulky files
  (`data_lc1.0.npz`, `data_lc1.0_c.npz`, `model.pt`) are kept only locally, in
  `results/loink_replication/planar3dof/mirror_convention_probe/`.

## Caveats (from a review on 2026-12-13)

- No command line or git hash was recorded. The outputs were written on 2026-10-22, 20:35-23:20,
  from an uncommitted tree. The scripts were first committed in 37b92f1 (23:26), and
  `k_ladder/iiwa14.json` predates 88e18a6.
- The trainer changed partway through: the 15 planar `final.json` files lack the `clip_grad` key
  that the HSA ones have.
- So "the committed code reproduces these files" is inferred from the defaults plus the settings
  recorded here, not verified.
- The `runs` table in both `summary.json` files has no committed generator.
