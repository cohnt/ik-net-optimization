# Evaluation of the two spaces on the learned forward network: the plan

Written 2026-12-27, 16:45, before any end-effector-space (EE) solve on a learned forward network. Definitions of "solved",
"holds" and "works" are in `docs/learned-fk-feasibility.md`, "What counts as success"; they do not change here. Tommy,
16:26: *"Run smokes first, then settings searches, finally the full runs. Fixed base only for these experiments."*

## Questions

1. Does EE space with the learned forward network and a learned flow **work**: do at least 95% of all cells hold on the
   simulated arm, on grasp and on pose? Below that it does not work, whatever it beats.
2. How does it compare with actuation space on the same forward network?
3. Is a flow trained on the 9,000 recorded pairs enough, or does it need samples of the forward network?
4. How much must the arm repeat for that to survive?

## What is fixed

- Forward network `chain10000` (sha b26607bc) for every arm: chained, 10,000 recorded poses with 0.3 mm marker noise and 0.5%
  force error. The exact simulator draws the targets and plays the arm; no solver sees it.
- Two flows: **A**, 25M samples of that network, final checkpoint (step 620,000; no choice of checkpoint); **B**, the 9,000
  recorded pairs, the checkpoint with the best likelihood on the 1,000 held-out pairs (`pick_flow_checkpoint.py`), chosen
  before any solve.
- The formulations, constraints, tolerances and the 180 s clock are the record's. Fixed base, hardened scene, shelf targets.
- Solvers: IPOPT at its fielded settings; AL-SVGD at the pin `SVGD_PINNED_V4` (kernel `cz` in EE space, `q` in actuation space).
- Timed runs: SuperCloud V100 nodes, one solve per GPU, compiled, CUDA graphs on for the flow. Every pair that is compared
  runs on that node type. (LFKA's and LFKB's seconds are CPU-node seconds and stand beside nothing.)

## E1. Smokes

Flow B as soon as it is exported, later flow A: 2 targets x 2 starts for each of IPOPT / AL-SVGD x grasp / pose x native / shared
start, full margins, then `check_on_arm.py` and `report_on_arm.py` on the result, beside actuation space on the same cells.
Passing means: no exception; the flow named by its sidecar is the bundle's; the shared start is reproduced (`start_q_error` at
the record's level, 1e-6); both spaces report the same scene fingerprint and target grid; the returned point re-evaluated
independently in float64 satisfies every row the program claims; the arm check runs on the EE rows.

## E2. Settings search, on other targets

**Tuning cells never enter a reported number**: seed 2 (its own targets and starts), 20 targets x 4 starts = 80 cells per setting
and task; finalists on seed 3 as well (another 80). Reported runs use seed 1.

Searched, for each method (space x solver) separately and with the same number of settings tried:

- **Margins** (both spaces, both solvers): none, half, full.
- **AL-SVGD** (both spaces), one change at a time from the pin: step size 0.1 / 1.0 (pin 0.3), particles 32 / 128 (64),
  Levenberg damping 1 / 100 (10).
- **IPOPT in EE space**, one change at a time: correction penalty 1 / 100 (10); start-latent trust region off. In actuation space there
  is no counterpart, so it gets its record settings; IPOPT's own options stay at their defaults (that axis is closed).

**Rule, fixed now.** Score: share of all cells that hold with no contact, zero execution error. A setting replaces the
default only if it is at least as good on both tasks and better on their sum by an exact McNemar test over the pooled
tuning cells (p < 0.05, both seeds); ties go to the default. One setting per method for both tasks, never per task.
Margins: the level with the best score summed over the four methods, one level for all (rows at different margins are
different problems and are never compared).

## E3. Full runs

Seed 1, 60 targets x 8 starts, 480 cells per row. {flow A, flow B, actuation space} x {IPOPT, AL-SVGD} x {grasp, pose}, EE space
from both starts (actuation space's two coincide), at the chosen margins and with none. Every returned command is applied to
the arm: exactly, then with rod errors of 0.1 to 1% and common gain errors of 0.25 to 2%, 8 draws each.

Reported per row, all of them printed: solved; holds at allowed overlaps 0 / 2 / 5 / 10 / 20 mm by position tolerance; the same under
execution error; what touches what; interval over targets (bootstrap); iterations (IPOPT only), cost on cells both spaces
solve, seconds. EE against actuation space on the same cells: exact McNemar on "holds" with no contact and at 5 mm.
Clock-stopped cells are counted per row; a row with 24 or more is flagged. No threshold on contact depth is picked for
Tommy (*"Let's see what we get and decide then"*).

## Known limits, stated with the result

One recording, one forward network, one training run per flow; the arm is a stand-in (no gravity, independent segments,
perfect marker placement); margins use the simulator's true body shape; the contact depth is of rigid shapes.
