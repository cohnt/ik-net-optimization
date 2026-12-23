# Obstacles: a harder benchmark (campaign notes)

Branch `obstacles`, from 2026-11-25. Thomas asked for the open item "a harder problem
formulation", starting with obstacles: on native starts learned + AL-SVGD is 480/480 on every
row, and joint space + AL-SVGD and learned + IPOPT are within a few cells of it
(`docs/svgd-2x2-tables.md`). Merging is Thomas's call.

**What did not make the problem harder, and the lesson.** Scene clutter (stage HARDMUG) moved
-6 to +5 cells of 480. The shelf-depth inset moved 2-10 of 60, with no trend. Obstacles away from
the target's neighbourhood do not bind; they have to be where the arm has to go.

## The two families (both fixed before any result was seen)

The ladders and every constant below were fixed in the plan Thomas approved on 2026-11-25,
before any solve. **Never re-ladder, never select a rung, and report every rung.**

**All four record robots share one layout**, so one rule gives every robot the same obstacles.
- The base is welded at the world origin.
- The four shelf units are at (0.30, +-0.55) and (-0.45, +-0.55), z 0.4, yaw 235 / 135
  (`SHELF_WELDS`).
- Each unit is open at both faces; the face toward the base is 4-16 deg off the base line.

### OBST: random spheres near each target (`src/obstacles/per_target.py`)

- **Geometry.** Spheres of radius 0.04 m, welded in memory (`obstacle_###`), checked by the same
  `MinimumDistanceLowerBoundConstraint` as all other geometry, for every arm and solver.
- **Placement.** Centres are uniform in a ball of radius 0.30 m about the target's containment
  point: `between_fingers`, which is the mug centre on the grasp task.
- **Screen.** Exact Drake signed distance on a diagram that holds the candidate (and, on the
  grasp task, the mug) as FREE bodies, so the anchored-vs-anchored trap cannot hide an overlap.
  A candidate is rejected if any of these holds:
  - it is closer than 0.03 m to any robot or gripper geometry at the witness q* (the target's
    generating configuration);
  - it is closer than 0.01 m to any shelf, table or the target mug;
  - its centre is closer than 2r + 0.01 to an obstacle already accepted;
  - its centre z is below r.
- **Certificate.** `CertifyWitness` checks q* on the actual solve diagram: the collision
  constraint's value is below 1 and the robot-obstacle clearance is at least 0.03 m. A failure
  raises; nothing is redrawn silently.
- **RNG.** `default_rng([seed, "obst", crc32(robot/task), target])`. Every candidate consumes a
  fixed block of draws, so the sets are pure in (seed, robot, task, target), independent of
  sharding, and leave the grid's own stream untouched.
- **Ladder: {0, 8, 16, 32, 64} obstacles per target.** Rung n is the first n accepted, so the
  rungs are nested. The cap is 1000 candidates per obstacle; achieved counts are recorded,
  never padded.
- **Same grid on every rung.** Targets, guesses and `grid_hash` are identical across rungs.
  Only the fingerprint moves (its payload is the rule plus every centre). Rung 0 is the
  record's scene and grid, bit for bit (`tests/data/record_scene_fingerprints.json`).
- **Guesses** are drawn on the base scene, the precedent the mug set, so a start may sit in
  collision ("we're not assuming feasible initial guesses"). Every cell records
  `start_collision_value`.

### PILLAR: floor-to-ceiling cylinders (`src/obstacles/pillars.py`)

- **Rule.** One cylinder per shelf unit, z from 0 to 2 m. Its axis is on the horizontal
  segment from the base to the centre of the unit's base-facing opening, with its surface
  0.05 m from that centre along the segment.
- **Ladder: radius {0, 0.04, 0.08, 0.12} m.** The rungs are nested.
- **Scenes.** Generated as `models/<robot>/*_pillars_rXXX.yaml`: the hardened YAML verbatim
  plus four pillars (`src/obstacles/generate_pillar_scenes.py`; a test checks they are
  byte-equal to the generator's output).
- **Targets and guesses are redrawn on each pillar scene**, so the grids differ between rungs.
  Sampler acceptance falls with radius; measure it with `scripts/probe_shelf_acceptance.py
  --scene`, against the trip criterion at `MAX_CONSECUTIVE_REJECTIONS`.

## Geometry probe (2026-11-25, before any solve)

`scripts/probe_obstacles.py`: every row x {rung 0, OBST 8/16/32/64, pillars r040/080/120},
`--prepare-only` on the record grid (60 x 8, seed 1). It measures scenes, not methods.

- **Rung 0 is the record** on all 8 rows: `grid_hash` and fingerprint equal.
- **OBST.** All 60 certificates pass on every row and rung. Witness clearance is at least
  0.0300 m, and the constraint value at q* is at most 0.9971.
  - Rungs 8, 16 and 32 are complete on every target.
  - Rung 64 leaves 2-4 targets per row short, with at least 51-60 obstacles (the per-target
    cap of 1000 candidates).
  - Guesses that start in collision, of 480:

    | Rung | Count |
    | --- | --- |
    | 0 | 0-2 (the mug precedent) |
    | 8 | 3-17 |
    | 32 | 14-33 |
    | 64 | 21-44 |

- **PILLAR.** Target acceptance falls with radius (rung 0 -> r040 -> r080 -> r120):

  | Robot | Rung 0 | r040 | r080 | r120 |
  | --- | --- | --- | --- | --- |
  | Panda | 1.8e-3 | 4.8e-4 | 1.5e-4 | ~5e-5 |
  | iiwa | 3.3e-3 | 8.4e-4 | 2.4e-4 | ~4e-5 |
  | screw | 3.0e-3 | 8.5e-4 | 4.7e-4 | 1.5e-4 |
  | soft PCS | 4.8e-3 | 2.2e-3 | 1.4e-3 | 4.1e-4 |

  - **r120 trips the sampler's guard on seed 1 for Panda (10 of 60 targets) and iiwa (7 of
    60), both tasks.** The rung cannot be built at `MAX_CONSECUTIVE_REJECTIONS = 50000`.
  - P(trip over 60 targets) is above the plan's 1% criterion on Panda r080 (2-3%) and screw
    r120 (3-4%), though seed 1 passes on both.
  - No pillar guess starts in collision: guesses are drawn on the pillar scene.
  - **Ruling (Thomas, 2026-11-26): r120 raises the sampler's abort threshold to 500000**
    (`--max-target-rejections`, r120 items only, `cluster/gen_manifest.py`). The threshold
    only stops the sampler; accepted draws are unchanged. Re-probed, all 60 targets build:
    Panda 3.2-3.4e-5 acceptance, 1.7-1.9M draws, 9-10 min on one core; iiwa 4.3-4.5e-5,
    1.3-1.4M draws, about 5 min. P(trip over 60) is below 1e-5. The ladder is unchanged.

## Traps

- **AL-SVGD rebuilds its scene from `SceneSpec`**, in its collision checker, its clearances
  backend and its native redraws. `SceneSpec.obstacles` and the `_scene_spec` fallback carry
  the centres, and a plant/diagram count check raises on any mismatch. Anything that rebuilds a
  solve scene must go through `BuildTargetDiagram` or `SceneSpec.build_diagram`.
- **`diagram.extra_obstacles` is a Python attribute.** A diagram rebuilt any other way loses
  it.
- **The fingerprint payload must be passed by every caller**; nothing forces it.
- **Obstacle sets come from Drake distance queries.** Shards on different CPU models could in
  principle flip a candidate at the margin. The merger's `scene_fingerprint` check refuses
  such a merge, so it cannot pass silently.

## Measurement

- **Arms:** learned and joint space.
- **Solvers:** AL-SVGD (pin V4, clearances backend, learned kernel `cz`, joint-space kernel
  `q`) and IPOPT. SNOPT is optional and Thomas's call.
- **Rows:** the four record robots, grasp and pose, native starts, 480 cells, 180 s clock,
  seed 1, `--compile --set flow_cuda_graph=True`, the record's budgets.
- **Each item is the record's own item** with only the obstacle arguments and tag changed.
- **Compute: Engaging / CSAIL preemptible GPUs, not SuperCloud** (Tommy, 2026-11-25: *"I'm not
  super worried about results not all being comparable, as long as there's A/B within the
  campaign"*).
  - Each family runs on ONE cluster and ONE GPU type, its own rung 0 included, at one solve per
    GPU. On Engaging the CPU model is pinned too.
  - **Rung 0 is therefore re-run on the campaign's hardware.** Its seconds never sit beside the
    record's V100 rows.
  - All rungs share one Drake: release 1.58.0, the pin Tommy approved on 2026-11-25.
  - A preempted job resumes from its per-cell JSONL; a cell killed mid-solve is re-solved from
    scratch.
- **Order:** OBST first and reported, then PILLAR. Every submission is cleared with
  learned-ik-orchestrator first.
- **Reporting:** success, cost on shared cells, wall clock, and time-matched success, per family
  x rung x row. Exact McNemar within a rung; never pair cells across rungs (different
  fingerprints). Cap check (`timed_out` and `hit_iteration_cap`) on every row before any
  verdict.

## PILLAR run (SuperCloud volta, 2026-12-04/05)

- **Where:** SuperCloud `xeon-g6-volta` (V100), 4 nodes, PROCS=2 (one solve per GPU), isolated
  tree `~/learned-ik-pil`, jobs 6386610-13. OBSTV ran there too, not on Engaging/CSAIL as
  "Measurement" above planned.
- **Size:** 96 runs, 1792 items (448 per rung). The jobs ran 04:26 Dec 4 to 04:44 Dec 5 (24.3 h,
  ~194 GPU-h). Every item finished: no overrun kills, no orphan claims.
- **Per-rung makespan:** r000 2.3 h, r040 3.0 h, r080 5.0 h, r120 13.9 h.
- **r120's cost is target sampling.** Every shard redraws the whole 60-target grid. A Panda grasp
  r120 shard spent ~15 min of its 31 min sampling (1.87M candidates at 3.2e-5 acceptance,
  against 0.40M at r080) and 15 min solving.
- **Tables:** `docs/obstacle-tables.md`, "PILLAR". PILLAR rung 0 is the hardened scene; its
  success matches OBSTV rung 0 on every row except screw JS+SVGD (462 v 461 grasp, 477 v 476 pose;
  AL-SVGD is not bit reproducible).
- **Cap check:** IPOPT is never at its iteration cap; every budget stop is the 180 s clock.
  - Runs at >= 24 clock-bound cells: JS+SVGD on 12 row x rungs (r120 on every row but soft PCS pose;
    also r040/r080 on iiwa and screw grasp, r080 on Panda pose).
  - L+IPOPT at r120 on Panda, iiwa and screw grasp (26 / 31 / 35 cells).
  - L+SVGD: at most 9 timed-out cells, on Panda pose r120.

## cusp7 PILLARC r120 (2026-12-03)

- The geometry probe tripped cusp7's target sampler at 500000 consecutive rejections on both tasks
  (5 of 60 targets from 1.2M draws, acceptance ~4e-6). PILLARC r040/r080 and every OBSTC rung
  build.
- Stage CUSPOBST (jobs 6386804-07, tree `~/learned-ik-pilc`) ran OBSTC plus PILLARC 000/040/080.
  r120 was left out of it and ran later as its own stage, CUSPR120 (next sections). The ladder is unchanged.

## CUSPOBST run (SuperCloud volta, 2026-12-05)

- **Where:** SuperCloud `xeon-g6-volta` (V100), 4 nodes, PROCS=2, tree `~/learned-ik-pilc`, jobs
  6386804-07. The items are cusp7's record items (sc_CUSP IPOPT, sc_SVGD_CUSP pin4 / pin4kq) with
  only the obstacle arguments and the tag changed.
- **Size:** 48 runs, 896 items (112 per rung). The jobs ran 04:45 to 20:30 Dec 5 (15.3-15.6 h each,
  ~124 GPU-h). Every item finished: no overrun kills, no orphan claims, all four COMPLETED 0:0.
- **Tables:** `docs/obstacle-tables.md`, cusp rows in "OBSTV" and "PILLAR" (PILLAR r120 prints
  `missing`). The reporter gives cusp rows their own permutation stream, so the four record robots'
  time-matched estimates are byte-identical to the tables without cusp.
- **Rung 0:** OBSTC0 and PILLARC000 share `grid_hash` and `scene_fingerprint` with the cusp record
  (sc_CUSP / sc_SVGD_CUSP) and match its success on every combination except PILLARC000 grasp
  JS+SVGD (437 v 438; AL-SVGD is not bit reproducible).
- **Cap check:** IPOPT is never at its iteration cap; every budget stop is the 180 s clock.
  - Runs at >= 24 clock-bound cells: JS+SVGD on every grasp row x rung (OBSTC 42 / 87 / 138 / 266 /
    374, PILLARC 43 / 138 / 206) and on PILLARC r080 pose (29).
  - L+IPOPT: at most 12 timed-out cells (PILLARC r080 grasp). L+SVGD: none.

## CUSPR120 run: cusp7 PILLARC r120 (SuperCloud volta, 2026-12-08/09)

- **Go-ahead:** Tommy, 2026-12-08 ("Handle 2"), via the orchestrator, which cleared the sizing.
- **Items:** stage CUSPR120 (`cluster/gen_manifest.py`). It is PILLARC's 112 r120 lines verbatim,
  with the same ids, tags (`sc_PILLARC120_`) and shard layout (IPOPT 8 shards, AL-SVGD 24), plus
  two changes:
  - **`--max-target-rejections 10000000`** instead of 500000. Acceptance is ~4-7e-6, so 500000
    trips. At 1e7, P(trip over 60 targets) is ~0 at 4.2e-6 and ~8e-5 at the 95% lower bound
    1.35e-6. The threshold only stops the sampler.
  - **`--target-sampler fast`.** It returns the plain sampler's targets in the same order and
    leaves the generator in the same state (`src/fast_target_sampling.py`).
  - `tests/test_report_obstacles.py` pins both changes against PILLARC's lines.
- **What licenses the fast sampler on r120: the identity check** (SC job 6414069, mobile-base
  branch).
  - 120/120 plain/fast pairs were identical in `grid_hash` and generator state. They include
    PILLARC r040/r080 and every other fixed-base OBSTV, PILLAR and OBSTC grid.
  - 78/78 recorded fixed-base grid hashes matched their runs.
  - r120 itself was timed there, not identity-checked on a full grid: the plain sampler needs
    ~69 min per 60-target grid.
  - Since main 57e7a37, `fast` is the default sampler. The CUSPR120 lines still name it.
- **Where:** SuperCloud `xeon-g6-volta` (V100), 4 nodes, PROCS=2, MPS=0, WALL 18 h. Tree
  `~/learned-ik-pilc`, staged at 0cfb69f (`pillar` = main 57e7a37 + stage CUSPR120). Jobs
  6414751-54 ran 21:09 Dec 8 to 03:36-04:09 Dec 9 (6.45-7.00 h each).
  - 27.07 node-h = **54.1 GPU-h**, against the cleared estimate of ~70 (60-80).
  - All four jobs COMPLETED 0:0; 112/112 items done, no overrun kills.
  - The run metadata records neither the commit nor the sampler. Both come from the staged tree
    and the manifest.
- **Sampling:**
  - Every shard drew the same grid: grasp 9,759,148 candidates (acceptance 6.15e-6,
    `11e549c8db64-mug`), pose 8,928,013 (6.72e-6, `ec439ec2ed5e-pose`). One `scene_fingerprint`
    per task.
  - On volta, sampling plus startup took a median 22.1 min per grasp item and 14.7 per pose item.
  - Local timing (one core, prepare-only): fast 0.049 ms/draw, plain 0.190 (3.9x). SC xeon-p8:
    fast 0.128 / 0.136, plain 0.494 / 0.489 (grasp / pose).
- **Tables:** the cusp r120 rows in `docs/obstacle-tables.md` "PILLAR". Each of these rows draws
  its time-matched permutations from a stream of its own, so every other row is byte-identical
  to the tables before r120 (only the `missing` lines changed).
- **Cap check:** IPOPT is never at its iteration cap; every budget stop is the 180 s clock.
  - JS+SVGD: 282 timed-out cells on grasp and 90 on pose. Under the aggregate rule (next
    section) both rows read "proposed in aggregate" v B.
  - L+IPOPT: 12 on grasp, 6 on pose. L+SVGD and JS+IPOPT: none.

## Clock-bound comparisons judged in aggregate (reporter, 2026-12-09)

- **The rule:** Thomas, 2026-12-09 (CLAUDE.md's cap check, `docs/notes-rules-and-benchmarking.md`).
  A clock-bound row's success McNemar cannot stand alone, but an arm that is much slower, often
  clock-stopped and less successful is worse in aggregate. It is a guiding principle, not a strict
  rule (main e829cb7). Lifting a cap is lower priority and often unnecessary, but not ruled out,
  and the label does not rule it out either.
- **How `scripts/report_obstacles.py` reads it:**
  - A run is CLOCK-BOUND when it has at least 24 clock stops (`timed_out`, AL-SVGD `wall_clock`),
    fewer than 24 iteration-budget stops (`hit_iteration_cap`, AL-SVGD `step_cap`), and no error
    cells.
  - A flagged comparison gets "`<winner>` in aggregate (`<loser>` clock-bound, wall Nx)" only when
    the clock-bound arm loses at p < 0.05, to an arm with no flag, at
    `AGGREGATE_WALL_RATIO` = 2x or more of the winner's mean wall.
  - Every other flagged comparison stays `no verdict`: an iteration-budget-bound run, an error
    cell, or a clock-bound winner. The cap-check table marks a clock-bound run `**CLOCK-BOUND**`
    and every other flagged run `**NO VERDICT**`.
- **What it changed in `docs/obstacle-tables.md` (OBSTV + PILLAR):** only labels; every number is
  byte-identical.
  - Every one of the 40 flagged comparisons is clock-only.
  - 37 now read "in aggregate": all JS+SVGD v proposed (OBSTV 14, PILLAR 18); PILLAR r120 grasp
    L+IPOPT v proposed (Panda, iiwa, screw); and OBSTV soft PCS grasp rung 64 JS+IPOPT, both
    v proposed and v L+IPOPT. Their wall ratios run from 5.6x (Panda pose r120, JS+SVGD v
    proposed) to 103x, so the 2x threshold decides none of them.
  - 3 stay `no verdict`: PILLAR r120 grasp L+IPOPT v JS+IPOPT on Panda, iiwa and screw, where
    the clock-bound arm (L+IPOPT) is the winner.

## OBSTP: the paired-start twins (SuperCloud volta, 2026-12-22/23)

Stage OBSTP (Tommy 2026-12-21: "launch") re-ran the LEARNED arms of OBSTV, PILLAR, CUSPOBST and
CUSPR120 from the paired start (`cluster/gen_paired_manifest.py`; 2880 items, 4 volta jobs
6577265/66/67/69, PROCS=2 MPS=0, ~28.5 h each, all COMPLETED 2026-12-23 10:29-10:37). Joint space is
not re-run: its two protocols coincide, so the JS corners are the native runs'. Tables
`docs/obstacle-tables-paired.md` (`python scripts/report_obstacles.py --start paired --family OBSTV
--family PILLAR --write docs/obstacle-tables-paired.md`); every twin passed the pairing check
against its native runs (grid, scene fingerprint, cell set), none missing.

Numbers only: L+SVGD (proposed) is 480/480 on every row and rung of both families from the paired
start (native: all but Panda pose r120, 471). L+IPOPT drops from native on most rows, most on pose
(e.g. Panda pose rung 0: 395 paired v 458 native). Verdict tally, paired (native): proposed v A
75 proposed incl. 11 in aggregate, 4 tie (64 incl. 3, 26 tie); proposed v B and v base unchanged
(never a corner win); L+IPOPT v JS+IPOPT 69 learned, 10 tie, 11 no verdict (83 incl. 1, 4 tie, 3 no
verdict); no comparison goes to a corner or to JS under either start. PILLAR rung 000 is OBSTV
rung 0's scene, so it is counted in both tallies.

## Pillars on a moving base: what the rule would need

- **The rule has no anchor there.** Each pillar sits on the segment from the fixed base (the world
  origin) to its unit's opening, positioned from `SHELF_WELDS`. On the mobile scene the base pose
  `b` is a variable in [-2, 2]^2 m, and the shelves are `MOBILE_SHELF_WELDS` (four units around a
  central table, facing its centre). An anchor that does not depend on `b` is a spec choice for
  Tommy. One candidate is a fixed stand-off along each opening's normal. On the fixed base that is
  not identical to the current rule (the openings are 4-16 deg off the base line).
- **Screening:** the fixed-base screen checks pillars against shelves and tables at 0.01 m. On the
  mobile scene, floor-to-ceiling pillars in front of shelves standing on the central table may
  cross the table. The screen must cover the table, and the pillar's z extent may have to change.
- **The platform:** the KMP200 collision box (1.12 x 0.63 x 0.67 m) moves with `b`. Pillars remove
  base poses. Base starts (uniform / facing / home) can land in a pillar, and are recorded as
  `starts_in_collision`. Whether the home pose stays collision-free must be checked per rung.
- **Targets:** mobile acceptance is already ~1/9000 at a 2e6 rejection cap. Fixed-base r120 cut
  Panda acceptance ~55x below rung 0, and every shard pays the full grid draw. Re-probe acceptance
  and draw time per robot x rung before sizing any stage.
- **Scenes:** `generate_pillar_scenes.py` reads the hardened YAMLs. A mobile variant would read the
  `src/mobile_base/generate_scenes.py` outputs, with new fingerprints and a byte-equality test.
