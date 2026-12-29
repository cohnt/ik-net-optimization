# Evaluation of the two spaces on the learned forward network: the plan

Written 2026-12-27, 16:45, and revised at 16:55 after a critic's review, both before any end-effector-space (EE) solve on a
learned forward network. Definitions of "solved",
"holds" and "works" are in `docs/learned-fk-feasibility.md`, "What counts as success"; they do not change here. Tommy,
16:26: *"Run smokes first, then settings searches, finally the full runs. Fixed base only for these experiments."*

## Questions

1. Does EE space with the learned forward network and a learned flow **work**: do at least 95% of all cells hold on the
   simulated arm, on grasp and on pose, **in one and the same configuration**? Below that it does not work, whatever it beats.
2. How does it compare with actuation space on the same forward network? Answered from the **shared** start, where both spaces
   begin at the same actuation; the native start is reported beside it.
3. Is a flow trained on the 9,000 recorded pairs enough, or does it need samples of the forward network?
4. How much must the arm repeat for that to survive?

## What is fixed

- Forward network `chain10k` (sha b26607bc) for every arm: chained, 10,000 recorded poses with 0.3 mm marker noise and 0.5%
  force error. **10,000 is a working value, not a choice** (Tommy, 17:00: *"10000 has not been picked. Nothing is being picked
  yet"*); the same goes for margins and contact depth. The headline row below is a rule for reading these runs, no more. The exact simulator draws the targets and plays the arm; no solver sees it.
- Two flows: **A**, 25M samples of that network, final checkpoint (step 620,000; no choice of checkpoint); **B**, the 9,000
  recorded pairs, the checkpoint with the best likelihood on the 1,000 held-out pairs (`pick_flow_checkpoint.py`), chosen
  before any solve.
- The formulations, constraints, tolerances and the 180 s clock are the record's. Fixed base, hardened scene, shelf targets.
- Solvers: IPOPT at its fielded settings; AL-SVGD at the pin `SVGD_PINNED_V4` (kernel `cz` in EE space, `q` in actuation space).
- Timed runs: SuperCloud V100 nodes, one solve per GPU, compiled, CUDA graphs on for the flow. Every pair that is compared
  runs on that node type. (LFKA's and LFKB's seconds are CPU-node seconds and stand beside nothing.)

**The headline row** is named before any seed-1 run: one solver, one margin level and one flow, picked on tuning cells; both
tasks must pass in it, from the shared start, which a robot can always build (it is wherever the arm is). Every other row is
secondary and is still printed. Its verdict carries the interval over targets: 456 of 480 on 60 targets is not a sharp 95%.

How it is picked, completed at 20:14 before any tuning run of the new flow B or of the control had started: the solver, margin level
and flow with the most cells holding on seed 2 (no contact, no execution error, grasp and pose summed, shared start, default
settings unless the search replaced them). A tie between flows goes to flow A, between margin levels to the fuller one, since
margins are what guards an arm that does not repeat; between solvers to the one with fewer clock stops. The control is never the
headline; it is printed right under it.

**Named at 23:30, before any seed-1 run of end-effector space: AL-SVGD, full margins, flow B (the 9,000 recorded pairs).** Cells of 320
that hold on seed 2, grasp + pose, shared start:

| end-effector space | no margins | half | full |
| --- | --- | --- | --- |
| AL-SVGD, flow A at step 60,000 | 156 + 159 = 315 | 160 + 156 = 316 | 160 + 155 = 315 |
| AL-SVGD, flow B | not run | not run | 160 + 156 = **316** |
| IPOPT, flow A at step 60,000 | 146 + 139 = 285 | 155 + 135 = 290 | 156 + 146 = 302 |
| IPOPT, flow B | not run | not run | 159 + 136 = 295 |

Two rows have 316, and the tie rules, which had no order among themselves, point apart: flow A at half margins, flow B at full. **Both
readings were open, and this one was chosen after seeing these numbers**, though before any reported run: the level first, because it
is one for all methods and stays at full unless another wins its confirmation (E2), which one cell in 320 cannot do. At full margins
flow B is ahead by one cell. That is chance and says nothing about which flow is better; flow A's rows stand beside it.
(Added at 00:20, when the last tuning runs were in: over the four methods at default settings, full margins hold the most, 1,165 of 1,280
cells against 1,159 at half and 1,154 with none, so no other level goes to seed 3 and full stays.)

**An assumption to state with every EE grasp row.** A grasp's native start conditions the flow on the pose of the
configuration the target was generated from: a gripper pose, orientation included, known to be reachable (accepted for the
record, 2026-10-09). A robot sees a mug, not such a pose. That pose enters twice: in the start (IPOPT's native start, and 63 of
AL-SVGD's 64 particles from either start) and in the box that limits the conditioning pose to 25 cm around it, which IPOPT from
the shared start sees as well.

**The control, approved by Tommy (17:00): the same grasp rows knowing only where the mug is.** The gripper's orientation at the
start is drawn at random, one draw per cell for IPOPT's native start and one per particle for AL-SVGD's swarm, with the grasp
point at the mug's centre; the box, as wide as before, is centred on the mug. Everything else, the latents included, is the
record's. `--set grasp_anchor=mug_position`, off by default, beside the record's rule and never instead of it. It is the row
that speaks for a real robot. Pose targets carry no such information. (Written before any of its results; that the box is
centred on the known pose was only noticed while writing the option.)

**Margins on poses: changed at 19:00, from tuning cells, before any reported run of EE space.** The search stalled on AL-SVGD's pose
runs, and the reason was the margins. A pose target prescribes where the gripper goes. At full margins (6 mm) 7 of the 40 tuning
targets and 6 of the 60 reported ones put the gripper itself closer than that to a shelf, so no method can solve them: 82.5%
and 90% are then the most any method can reach, and AL-SVGD spends the whole clock on each such cell. A gripper margin on a
pose can only refuse targets, never make a solution safer. So from here on **a margin level means gripper and body on grasps, body only
on poses** (scenes `body50`, `body100`), so the target's own place can no longer rule it out. **The body's margin still can** (corrected at
23:33): on seed 2 no method, solver or start solves target 9 at half or full body margins, while end-effector space solves it from every
start without margins. Reported targets lost this way are counted beside the pose rows: at 60 targets, each costs 1.7 points of every
method's share. The search's AL-SVGD pose runs that had
not started are replaced by runs in those scenes (stages LFKTP, LFKTPC); six that were running are kept and compared with their
own default in the same scene.

## E1. Smokes

On tuning targets (seed 2). Flow B as soon as it is exported, and flow A's newest checkpoint: 2 targets x 2 starts for each of IPOPT / AL-SVGD x grasp / pose x native / shared
start, full margins, then `check_on_arm.py` and `report_on_arm.py` on the result, beside actuation space on the same cells.
Passing means: no exception; the flow named by its sidecar is the bundle's; the shared start is reproduced (`start_q_error` at
the record's level, 1e-6); both spaces report the same scene fingerprint and target grid; the returned point re-evaluated
independently in float64 satisfies every row the program claims; the arm check runs on the EE rows.

**Done, 17:10** (stage LFKSM, flow A at step 60,000 and flow B at step 1,000, 20 runs of 4 cells): nothing crashed, the shared
start is exact, both spaces have the same targets, starts and scenes, each run used the flow it names. EE space solved 63 of 64
cells and all 63 landed on the arm without contact. Four cells a run say that it runs, not how well.

## E2. Settings search, on other targets

**Tuning cells never enter a reported number.** Ranking on seed 2, confirmation on seed 3 (each its own targets and starts),
40 targets x 4 starts = 160 cells per setting and task; reported runs use seed 1. From the shared start. With flow A: its newest
checkpoint when the search starts, its final one for the confirmation.

Searched for each method (space x solver), with equally many settings in both spaces, one change at a time:

| | end-effector space | actuation space |
| --- | --- | --- |
| margins (on poses: the arm's body only) | none, half, **full** | none, half, **full** |
| AL-SVGD | step size 0.1 / **0.3** / 1.0; particles 32 / **64** / 128; damping 1 / **10** / 100 | the same |
| IPOPT | correction penalty 1 / **10** / 100 | centring weight 1e-4 / 1e-2 / **1** |

Bold is the default: the record's settings, and full margins, which is what the margins were defined for. IPOPT's own options
stay closed. The two spaces have always weighted the shared centring cost differently (1e-4 in EE space, 1 in actuation
space), so actuation space gets EE space's weight as one of its settings.

**Rule, fixed now.** Score: share of all cells that hold with no contact, zero execution error, both tasks summed. Seed 2 only
ranks. For each method the best non-default setting, if it beats the default there, is run once on seed 3 beside the default,
and replaces it only if it wins there by an exact McNemar test (p < 0.05, tasks pooled) and neither task is worse. One setting per
method for both tasks. Margins: the same rule on the four methods' sum, one level for all, since rows at different margins are
different problems. At this size only large effects can show (12 cells gained against 4 lost gives p = 0.08): **the search guards
against a bad setting, it does not tune finely**, and most defaults should survive it.

`scripts/marker_fk/rank_settings.py` applies this rule. The search (stages LFKT and LFKTC, submitted 17:10) uses flow A at step
60,000.

**Three settings of AL-SVGD in actuation space were stopped early (23:17 to 23:26), because they could no longer win.** At full margins the
default holds 137 of 160 grasps and 156 of 160 poses. 32 particles hold 127 grasps and damping 1 holds 122; step size 0.1 had lost 56
of its first 116. Even with every pose they would stay below the default. Step size 0.1 was stopped part way on both tasks, and the
pose halves of the other two were not run.

**What goes to seed 3.** Each method has a setting that beat its default on seed 2: actuation AL-SVGD by far (of 160 grasps, damping 100
holds 159 and step size 1.0 holds 157, the default 137; their poses decide between them), end-effector IPOPT with correction penalty 100 by 4 cells in 320,
end-effector AL-SVGD with damping 100 and actuation IPOPT with centring weight 0.01 by one cell each. All are confirmed as the rule says,
though a lead of one to four cells cannot pass it unless seed 3 shows far more. The two IPOPT settings were ranked on the older pose scene
with a gripper margin, against their default there; seed 3 uses the body-only one. For end-effector AL-SVGD the search could not tell
settings apart: each solves every grasp and every pose target that any run solves in its scene.

**Seed 3, 01:30: neither actuation-space setting passes, so both methods keep their defaults.** Cells of 320 that hold:

| method | setting | seed 2, against the default | seed 3, against the default | gained / lost on seed 3 | p |
| --- | --- | --- | --- | --- | --- |
| actuation AL-SVGD | damping 100 | 315 / 293 | 308 / 307 | 8 / 7 | 1 |
| actuation IPOPT | centring weight 0.01 | 238 / 237 | 249 / 255 | 12 / 18 | 0.36 |

Damping 100's lead was a matter of which targets were drawn: the default lost 23 of 160 grasps on seed 2 and 9 on seed 3, damping 100 lost 1
and 10. The 23 cells gained on seed 2 lie on 12 targets, and starts of one target are not independent, so that p-value (3e-6) claimed far more than
it showed. **How often actuation space loses a grasp depends on the targets**, 6 to 14% here.

**Seed 3, 04:06: the end-effector settings do not pass either, so all four methods keep their defaults and the search is closed.** Both with flow A's final
checkpoint. IPOPT, correction penalty 100: 280 against 278 cells of 320, 29 gained and 27 lost, p = 0.89 (stage LFKTF). AL-SVGD, damping 100: both settings hold
320 of 320, damping 100 taking longer (LFKTFS).

Flow B's own training is a separate search, on held-out likelihood alone (`cluster/marker_fk_flows_recorded.txt`): the 25M-sample
recipe overfits 9,000 pairs within 1,000 steps. If flow B still fails, the statement is "these recipes were not enough".
**Done, 17:17:** of 14 recipes the standard one, stopped at step 1,400, has the best held-out loss (-15.0); every narrower network is
worse. That checkpoint is flow B.

Actuation space at other sample counts (stage LFKNC, seed 1) was submitted at 17:20, before the headline row was named. Its results
are opened only after.

## E3. Full runs

In two stages: LFKE, everything that does not need flow A (actuation space, flow B, the control with flow B), and LFKEA, flow A's rows and
the control with flow A, from its final checkpoint. The control runs at full margins only. Actuation space's four AL-SVGD rows wait for the confirmation of their setting and run
once, with the setting it leaves. Both at full margins and with none whatever the search says about
margins, because they trade cells against sturdiness and that choice is Tommy's.

Seed 1, 60 targets x 8 starts, 480 cells per row. {flow A, flow B, actuation space} x {IPOPT, AL-SVGD} x {grasp, pose}, EE space
from both starts (actuation space's two coincide), at the chosen margins and with none. Every returned command is applied to
the arm: exactly, then with rod errors of 0.1 to 1% and common gain errors of 0.25 to 2%, 8 draws each.

Runs whose solver settings differ by the search's outcome may be compared; the settings are printed beside the comparison. Any
other difference still stops the report.

Reported per row, all of them printed: solved; holds at allowed overlaps 0 / 2 / 5 / 10 / 20 mm by position tolerance; the same under
execution error; what touches what; interval over targets (bootstrap); iterations (IPOPT only), cost on cells both spaces
solve on the network, median seconds of solved cells, and in EE space how much the correction does. EE against actuation space on the
same cells: exact McNemar on "holds" with no contact and at 5 mm, and, because the 8 starts of a target are not independent, the
difference with an interval over targets. Also at matched time: actuation space restarts from its own recorded starts for as long
as the EE solve took, and answers with the first solution it finds on the network. A row with 24 or more clock-stopped cells is
flagged. No threshold on contact depth is picked for
Tommy (*"Let's see what we get and decide then"*).

## E4. Other sample counts, and other recordings (written at 03:43 on Dec 28, before any of these runs)

Two gaps of E3: every row rests on one recording of 10,000 poses, and the sample count is not picked. The headline method needs nothing but a
recording, since its forward network and its flow both come from it, and the flow trains in minutes. So the whole chain is repeated.

- **Counts 1,000, 3,000, 10,000 and 30,000, three recordings each**, disjoint within a count (recording 0 of a larger count contains that of
  a smaller one). Recordings 1 and 2 already have their networks from the choice of training settings, same recipe; the margins come from each
  network's own errors.
- **Flow.** At each count the 14 recipes of flow B are ranked on recording 0 by the loss on its held-out pairs, and recordings 1 and 2 get the
  winner. The checkpoint is chosen on each recording's own held-out pairs. At 30,000 poses every recipe runs three times as long. At 10,000,
  recording 0 keeps the flow it has (step 1,400). At 1,000 poses a batch is an epoch and training stops after 5,000 of them, so the four narrowest
  recipes get 5,000 steps, not the 8,000 or 12,000 they ask for. The four jobs go on if a recipe crashes: their logs are read before their flows count.
  **Changed for 1,000 poses at 08:45, before any solve at that count:** all 14 recipes were best at the first checkpoint they had saved, the winner at step 100
  (held-out loss -5.2; +3.5 at step 200), so the ranking compared where the first checkpoints lay. The same recipes are ranked again with ten times as many
  checkpoints (`marker_fk_flows_recorded_dense.txt`), and those flows are used. At 3,000 poses the winner's best step is its fourth or fifth checkpoint, at 10,000 its
  thirteenth to fifteenth: no change there. (09:27: the same recipe wins, every recipe now best inside its range. Recording 0 keeps its flow, step 100; the other two
  move to steps 80 and 70 and their held-out loss from -2.8 to -4.5 and from -1.8 to -4.1. At 30,000 it wins too, at steps 4,500 to 4,800 of 6,000.)
- **Rows** (seed 1, 480 cells, the reported targets): the headline's setting, AL-SVGD at full margins from the shared start, on grasp and pose,
  and the control that knows only the mug's position, for every recording (stages LFKM1, LFKM3, LFKM10, LFKM30). On recording 0 also: no margins; IPOPT
  from both starts (LFKMI); actuation space under AL-SVGD (LFKMQ; under IPOPT it exists, LFKNC and LFKNP); flow A's recipe at 3,000 and 30,000 (LFKMA).
- **Reading.** Every recording is printed, not an average. The method works at a count if at least 95% of all cells hold on both tasks **with each
  of the three recordings**. If one fails, the count is not enough, whatever the other two do. For 10,000 poses this is a test the headline row can
  still fail. Nothing is picked: the table is for Tommy's choice of a count.

**Result at 10,000 poses (08:24): the method works with each of the three recordings.** 480 of 480 grasps and 480 of 480 poses hold with no contact on recordings 1 and 2, as
on recording 0; the control that knows only the mug's position holds 480 and 479 of 480. The winning recipe is the same, stopped at steps 1,300 and 1,500.

**Result of the side rows on recording 0 (LFKMI collected 08:22, LFKMA 11:07 on Dec 29; table in the feasibility document).** Nobody wrote down an expectation for them. IPOPT reaches 95% on both tasks
from the flow's own start only, from 10,000 poses on with the recording's flow and from 3,000 on with flow A's recipe; from the shared start with neither at any count. Under AL-SVGD with margins the two flows are level at 3,000
and 30,000 as at 10,000. All 30 rows have their 480 cells; two of LFKMA's were restarted from scratch (their first halves were from an older commit, which the benchmark refuses to continue).
**Actuation space under AL-SVGD (LFKMQ, 12 rows, collected 14:27 on Dec 29)** misses 95% with margins at every count (30,000: 87.9 / 97.7), all of it cells that ran out the clock from 10,000 poses on; without
margins it reaches it at 30,000 (96.7 / 98.8). The independent recount of the 12 rows differs nowhere.

## E5. Margins that nobody has to measure (added at 03:56 on Dec 28 after the critic's review of E3, before any of these runs)

Full margins are the network's 99% errors against the simulator's **true** shape. End-plate markers would not show that on a real arm, so the
headline uses knowledge a real arm does not have. On grasps it is little: the gripper's 6 mm is the cap, not a measurement, the same clearance holds for every
pair, and only 10 of the 37 spheres ask for more. On poses every sphere's margin is a measured one.

The control: every sphere keeps 6 mm from everything around the arm, on grasps so does the gripper (scenes `margin6mm`, `body6mm`; the one sphere just
above the table has no room for a margin in any scene, and two spheres of the arm itself keep 6 mm from each other on grasps, 11 on poses). The 6 mm follow from the mug's 9.5 mm of
clearance and from no error of any network. Rows: the headline's setting on grasp and pose, and the control that knows only the mug's position, at
10,000 poses (LFKU) and at 1,000, 3,000 and 30,000 with each network's own recorded-pairs flow (LFKUN), recording 0.

**Reading.** If at least 95% of all cells hold on both tasks, the method does not need the measured margins at that count. If not, the full-margin result
is reported as resting on them.

**Result at 10,000 poses (06:45): 480 of 480 grasps, 480 of 480 poses, and 480 of 480 grasps of the control hold with no contact**, as with the measured
margins, and the same shares hold under every execution error (within 0.5 points). The headline does not need the measured margins there.

**At the other counts (13:02), recording 0, against the measured margins:** 1,000 poses 85.8 against 86.2% of grasps, 80.4 against 78.8% of poses, 82.7 against 80.6% of the control's grasps; 3,000 poses 98.8
against 98.3, 99.0 against 98.8, 99.0 against 98.5; 30,000 poses 100% everywhere. So a margin that measures nothing does as well at every count, and 1,000 poses fail with either.

**Also changed in the report after that review:** comparisons are counted by target as well (the lead of end-effector over actuation space on AL-SVGD's
poses, p = 0.001 by cell, is 3 targets, p = 0.25); the interval of a row in which every cell holds is the exact one over targets (94-100, not 100-100);
AL-SVGD's "shared" start is labelled as what it is, one particle of 64; both kinds of execution error, every contact depth, iterations and cost are printed; and
actuation space of **either** solver is shown restarted within each end-effector solve's time.

## E6. Recordings made in motion (Tommy, 11:40 on Dec 28; written before any of these runs)

Stopping at every pose wastes most of the time. Tommy: two new sets, *"Data collected via a random walk around C-space (suppose hit-and-run around the box polytope)"* and *"Data
collected via a random walk, plus additional motions along the boundary to give extra coverage. Assume the data are accurate, and then assess the time needed to collect that data
in terms of the settling time of the arm to achieve that accuracy."*

- **walk**: hit-and-run through the box of actuations (a random direction, then a uniformly random point of the chord), recorded all along the way, 20 samples per unit of path length (one
  rod's whole range is 2). **faces**: the same, but half of the path runs along the box's faces: one rod at its nearer limit (half of the time a second one too, a quarter of the time a
  third, ...) while the others go on walking, for 10 units at a time. Compared at equal total length, so the boundary's share is paid for (`src/marker_fk/paths.py`).
- **Exact data in every kind**, as he asked: no lag, no marker noise, no force error. The settled recordings so far had noise and force error, so settled poses are fitted again with exact
  data: **settled**, the baseline here. Rows of E3 to E5 are not comparable with these.
- **Networks**: path lengths 1,000, 3,000, 10,000 and 30,000 (300 added after the first fits) against as many settled poses; the chained network at width 512, the weight decay of each kind and size chosen on recording 0 by
  validation loss (blocks of 50 samples, 2.5 units of path, are held out, not single samples; 1.25 units at 300), then recordings 1 and 2 with that one.
- **The whole chain** (flow from the recording by the recipe that won at every count, AL-SVGD from the shared start on grasp, pose and the control, the check on the arm): Tommy, 12:37:
  *"train everything all the way through and do eval for both options, for varying amounts of data"*. Path lengths 300, 1,000, 3,000 and 10,000 for both walks, 1,000, 3,000 and 10,000 settled poses,
  three recordings each.
- **Margins: the fixed 6 mm of E5 in every row** (decided at 12:45, before any solve on these networks). Measured margins shrink with the network's error, to 1.6 mm for the best network here, and a
  thinner margin leaves less room for an arm that lands elsewhere: better networks would have looked worse there.
- **Time**, in settling times T (a step is within 2% after T; one lag, so T is 3.9 lags): waiting at settled poses until each is right within e, against moving so slowly that the shape trails
  its command by no more than e. For the lengths at which the networks are equally accurate. No correction for the lag. (`report_motion.py`.)

**How fast may the arm move? (added 13:10, after a critic's review of the timing, before these runs.)** That every sample be right within e is stricter than a network needs: the walk passes
everywhere in both directions, so what a lag does to it partly averages out, and a lag that is known can be taken out of the command altogether. So it is measured: the first recording of path
length 10,000 again, by an arm that trails its command by a path length of 0.03, 0.1, 0.3 or 1 (13, 43, 130, 430 mm at the fingertip; one settling time per 3.9 times that length), learned from the
command as it is, and from the command passed through a lag judged a fifth too short. In fairness the same for settled poses: 10,000 of them recorded a quarter, half and one settling time after
each jump of the command. Networks only, at weight decay 0.1; the time each needs then follows from how much accuracy is lost.

**Where the rest ran (Dec 28, from 17:00).** Paths 300 and 1,000, the settled baselines at 1,000 and 3,000: SuperCloud V100s, as path 3,000. Path 10,000 and its settled baseline: CSAIL RTX 3090s
(the A100s Tommy had approved do not start CUDA). Each comparison at one length is on one GPU type, and no seconds are compared. One grasp row at CSAIL (`faces10k_r1`) was stopped before its first
solve by the guard that the swarm's arm map equals Drake's: 1.3e-5 apart, where rounding gives 1e-15. The guard had never fired in 268 rows; the same card then passed 1,700 batches with the same network without
one error, as did the four others. Taken as a one-off fault of a card without error correction, and run again. It could not have entered a result: every solution is verified on the CPU and checked on the
arm on another cluster.

**How well must the lag be known? (added 17:45, after the second list.)** Correcting the command with a lag judged a fifth too short does not make the walk the faster recording at the accuracy that is needed; with
the exact lag it is the faster one by far. The crossing lies between, so: the boundary walk with the lag judged 10% and 5% too short, and settled poses recorded a quarter and half a settling time after each
jump and corrected the same way (they profit from a known lag too); 1,000 settled poses at 1.5 and 2 settling times. Networks only.

**A fourth critic (20:20) recomputed about 195 numbers of the write-up**: the tables were right; three figures in the text were not (corrected), and two conclusions went too far. The comparison of recording times had
given the exact lag to the walk only and had overlooked that the recording itself shows the lag; and the reason given for the plain walk's lead at 300 (the faces lie where solutions do not) does not hold near the
limits. Hence the fifth list of fits: full ones near the true lag for both ways of recording, and a scan of the judged lag by validation loss alone, without noise and with 0.3 mm of it.

**Quick recordings, the whole chain (23:40).** The scan put the lag at 0.9974 (boundary walk) and 1.0005 (settled poses read early) of the true one; with those, one recording each went through flow, solves and arm (stage LFKRT). The
fast boundary walk of 256 settling times passes on both tasks, the one of 770 holds every cell, settled poses read after 0.25 settling times miss on poses. Three recordings make a verdict: two more of the 256, each with the lag
read off itself, and the plain walk at the same speed, since Tommy asked about both. **Their lags (00:08 on Dec 29)**: boundary walk, recordings 1 and 2, 0.9994 and 0.9933; plain walk, 0 to 2, 1.0011, 0.9999 and 1.0001.
At those the networks are as good as the first (typical 2.4 to 3.7 mm, worst 1% 17 to 42), so all five go through flow, solves and arm (stage LFKRV, 15 rows: grasps, poses, the control).
**Two flows are trained again (00:40, before any solve of LFKRV was seen).** Boundary walk, recordings 1 and 2: the best checkpoint is the first one saved, step 50 (held-out loss -2.0 and -4.4; +11.3 and -1.1 at step 100).
LFKRT and LFKRV save one every 50 steps, the earlier recordings of this size every 25. As in E4 at 1,000 poses, the same recipe runs again with a checkpoint every 10 steps, up to 400, and the best by held-out loss is
kept. Its rows (stage LFKRD) are reported beside those of the first two flows, whichever does better. (00:55: recording 1 keeps step 50, the identical flow, so no further rows; recording 2 moves to step 160 at
practically the same loss, -4.5 against -4.4: three rows. The finer spacing bought nothing.)
**Result (02:10): both fast walks pass on both tasks with each of three recordings.** Boundary walk: grasps 98.8, 100, 99.6, poses 100, 98.3, 97.5; plain walk: 100, 99.6, 100 and 100, 99.4, 99.2 (recording 1 of the boundary
walk is LFKRT's). The second flow of recording 3: 99.2 and 98.5, no different.

**E6 is complete for Tommy's two options (02:45 on Dec 29): both pass from path 1,000 on with each of three recordings, neither at 300.** All 72 rows (two walks, four lengths, three recordings, three kinds of row) are solved and checked.
At 300 the plain walk is ahead on grasps in all six comparisons and level on poses.

**Result at path 3,000 (16:02): both options pass with each of the three recordings, and nothing separates them.** All 18 rows (grasp, pose, the control) hold 480 of 480 on the arm with no contact, and
95% still hold up to a typical landing error of 4.2-4.5 mm (independent errors) and 3.2-3.5 mm (common ones), as with the best networks of E4. Path 1,000, 300 and the settled baseline at 1,000 go
before 10,000 now.

**A fifth critic (11:12 on Dec 29) read the one-page answer, the timing section and the table by solver and flow against the rest of the document**, without running code. The tables' cells were right; the text went too far
in nine places, all corrected: it recommended recording in motion without saying that no such recording was ever tried with noise or scatter; it left out the margins; it gave the landing error allowed at 10,000 poses
for every count; it wrote "passes" for single recordings; it said either way of recording takes 250 to 770 settling times, where settled poses fail at 250. **Open since: a walk recorded with noise and scatter.**

**Independent recount (11:40 on Dec 29)**: all 162 rows of E6, the quick recordings, LFKMI and LFKMA from their raw cells, with separate code: solved, holding with no contact and with 5 mm allowed, clock stops, median
seconds and both allowed landing errors agree with the report code in every row, and the document's table lines with the recount. The same code with a rule made wrong on purpose reported every row it was given.

## E7. The quick walk recorded with noise and scatter (Tommy: "Yes", Dec 29; written at 12:21, before any of these runs)

**Why.** E6 took the data as accurate. The 256 settling times of a quick walk rest on that, and it matters: 1,000 settled poses hold in at least 99.8% of all cells when recorded exactly, in 79 to 88% with
marker noise and an arm that scatters. The question to Tommy was whether to run the random walk "with marker noise and scatter": six recordings, all the way through to the check on the arm.

**What is recorded.** The plain walk of E6's quick recordings (stage LFKRV): the same path (seed 0; three recordings of path 1,000, one after the other), the arm trailing its command by a path of 1 (430 mm, 256
settling times a recording), 20 samples a unit. New are the two errors of the settled recordings, at their sizes: 0.3 mm on every marker coordinate, new at every sample; and on each rod 0.5% of its maximum
(the fingertip typically 6 mm away), added to where the arm is, after its lag. How fast such an error changes on a real arm is not known, so there are two kinds, three recordings each:

- **fresh**: a new error at every sample. The kindest case: 20 of them per unit of path average out.
- **slow**: an error that changes along the path, its correlation falling to 1/e over one unit (about two moves of the walk, or one lag of the arm). Over 1,000 units that is about as many separate errors as 1,000 settled
  poses have. Errors slower than that come close to an arm that has changed for good; this does not cover them.

**The chain**, everything read off the same recording, as a real arm's owner would have to: the lag by the scan of E6 (short fits at 0.97 to 1.03 of the true one, lowest held-out loss, parabola); the network at that lag,
its weight decay among 0.1, 0.3 and 1 by the recording's own held-out loss (with 1 the winner, 3 is tried too); the flow with E6's recipe, its checkpoint by held-out likelihood (best at the first or last one saved: again,
with others saved); AL-SVGD from the shared start with the fixed 6 mm margin; grasps, poses, and grasps that know only the mug's position; the check on the arm (stage LFKRN, 18 rows).

**Reading.** For each kind: 256 settling times are enough if at least 95% of all 480 cells hold with no contact on both tasks with each of its three recordings. If only the fresh kind passes, the answer depends on how fast
an arm's errors change, and that goes on the list of things to measure. Compared with the exact walk cell by cell. Nothing is tuned on these targets.

**Expected**: fresh passes. Slow is open: if a unit of path is worth one settled pose with noise too, it should fail like 1,000 noisy settled poses do.

**Nothing longer follows** (Tommy, 13:12, asked about 3,000 for the slow kind): *"No need. All of this is ultimately exploratory, and will depend on the real arm. Let's not be ridiculous about planning for every possible
outcome."* These six recordings are the last experiment of this study.

**Result (all 18 rows checked on the arm at 16:36; recounted at 16:41 with separate code, no difference): by the rule above neither kind passes.** By recording, no contact:

| kind | grasps | poses | knows only the mug's position |
| --- | --- | --- | --- |
| fresh | 99.4, 98.3, 98.8 | 98.5, 97.9, **94.4** | 98.3, 97.3, 97.5 |
| slow | 76.5, 82.1, 74.6 | 67.5, 66.5, 67.1 | 77.1, 75.2, 68.8 |

- **Fresh was expected to pass and does not**: with recording 3 it holds 453 of 480 poses, 456 are needed. It is level with 3,000 settled poses that carry the same errors, which pass as narrowly (460).
- **Slow fails, no better than 1,000 noisy settled poses** (clearly worse on poses, on grasps with one recording of three). The count given above for it, "about as many separate errors as 1,000 settled poses have", was too kind: with a correlation that falls to 1/e over one unit, independent values
  are usually counted one per two units, so 500.
- Tables, comparisons and what it means for a real arm: feasibility document, end of "Recording while the arm moves".
- The last critic (16:47) read the text against the raw cells: every number right, four sentences too strong (how the slow kind compares on grasps, what "counts" in a recording, which cells the narrow miss consists of, what motion
  averages out), all corrected.

## Known limits, stated with the result

In E3 one recording, one forward network, one training run per flow (E4 repeats the headline on others); margin levels were already seen on seed 1 in actuation space, on
other networks (LFKA); the arm is a stand-in (no gravity, independent segments,
perfect marker placement); margins use the simulator's true body shape; the contact depth is of rigid shapes.

**A third critic read the written results (09:35)**, with its own code: two ranges were wrong in the text, no number in a table. It found the conclusions too strong where they left out that the arm
must repeat better than the recordings assume, that three starts would also carry actuation space over the bar, that solutions which know only the mug's position cost more and
often sit at a rod's limit, and that the way to the final posture is not checked. All of that is in the document now.
