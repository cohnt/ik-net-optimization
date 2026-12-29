# Can the IK optimization run on a real soft arm from motion-capture data alone?

Branch `learned-fk`, 2026-12-27 to 2026-12-29. **Closed on Dec 29, with sample count, margins and contact depth left open** (Tommy: *"We will close the study without deciding these factors"*): they depend on the real arm and
are on his list of decisions. The last experiment was the quick random walk recorded with noise and by an arm that scatters (plan, E7).

## The question

On the real soft arm there is no forward model. All that can be recorded is pairs of actuation input and 3D
Vicon marker positions. This is a feasibility study in simulation, not a port: the arm is not built, its type
is unknown, and little of this code is expected to transfer (Tommy, 2026-12-27). We take the arm as it comes;
at most we might influence where markers go. The output is a set of conditions to check when it arrives.

1. How accurate is a forward network for a given number of recorded samples?
2. Are markers on the segment end plates enough for collision avoidance?
3. Do solutions computed on the network hold up on the simulated arm, and how repeatable must it be?
4. Can the flow train on the recorded pairs, or does it need samples from the forward network?

The bar is defined under "What counts as success".

## Where this stands (2026-12-29)

**On the simulated stand-in it works: end-effector space under AL-SVGD, with collision margins, from 3,000 settled poses up.** "Works": at least 95% of all 480 cells reach the target
with no contact, on both tasks, with each of three recordings. All of it is this stand-in; what it makes too easy is listed near the end.

1. **Accuracy.** Recorded with marker noise and by an arm that scatters (7.6 mm typically), the network's fingertip is typically 8.4 / 4.5 / 2.2 / 1.4 mm off at 1,000 / 3,000 / 10,000 /
   30,000 settled poses (worst 1%: 36 / 18 / 8 / 5 mm).
2. **End-plate markers suffice for collision avoidance here, with margins**: circular arcs between plates miss the true body by 4.8 mm at the 99th percentile. Without margins grasps miss the
   bar up to 10,000 poses (58, 76, 89% hold). A uniform 6 mm, which nobody has to measure, did as well as each sphere's measured error (AL-SVGD, one recording of each size).
3. **Solutions hold on the arm if it repeats well.** 95% still hold when a repeated command typically lands 3 to 4 mm off (0.4-0.5% of the arm's length) with 10,000 poses, 1.7 to 2.5 mm
   with 3,000. That is about half the scatter assumed while recording, or less: such an arm can teach the network (from settled poses) and then misses the bar itself. Published arms repeat to 0.3-1%.
4. **The flow can learn from the recording alone**: under AL-SVGD with margins it did as well as one trained on 25 million samples of the network (3,000, 10,000 and 30,000 poses, one
   recording each).

What to record, side by side; the lowest of three recordings, grasps / poses:

| recording | the data | time | holds, no contact | typical landing error allowed, mm: rods err together / each on its own |
| --- | --- | --- | --- | --- |
| 1,000 settled poses | noise and scatter | 1-3 h at 4-12 s a pose | 81.5 / 78.8%, fails | none |
| 3,000 settled poses | noise and scatter | 3-10 h | 98.3 / 95.8% | 1.7 / 2.5 |
| 10,000 settled poses | noise and scatter | 11-33 h | 100 / 100% | 3.0 / 4.0 |
| 30,000 settled poses | noise and scatter | 33-100 h | 100 / 100% | 3.1 / 4.1 |
| random walk, path 1,000, corrected for the arm's lag | noise, and scatter that is new at every sample | 256 settling times | 98.3 / 94.4%, misses by 3 cells of 480 | none |
| the same | noise, and scatter that changes slowly along the path | 256 settling times | 74.6 / 66.5%, fails | none |
| the same | **exact** | 256 settling times | 99.6 / 99.2% | 3.0 / 3.9 |
| random walk with motions along the boundary, path 1,000, corrected | **exact** | 256 settling times | 98.8 / 97.5% | 2.5 / 3.9 |

**Compare only rows with the same kind of data.** With exact data the quick walk passes, as 1,000 *settled* poses do (at least 99.8%). With noise and scatter it does not: it does about as well as 3,000 settled poses if the
arm's error is new at every sample, and no better than 1,000 if the error changes slowly. A longer walk with noise was not tried. In motion the arm always followed with exactly the kind of lag that is then corrected. Margins are the
measured ones for settled poses, a fixed 6 mm in motion.

These grasps start from a gripper pose known to be good. Knowing only where the mug is also passes from 3,000 poses on, at a higher cost and with more rods at their limits.

**Against deciding over the actuation directly** (one recording of each size, one start, margins): that misses the bar under both solvers at every count; at 10,000 poses on grasps under AL-SVGD (89.4%) and on
poses under IPOPT (66.2%). But IPOPT's failures are quick (three starts a target would bring it to practically every grasp and 96% of poses), and with 30,000 poses AL-SVGD reaches 95% without margins
(96.7 / 98.8). So the case for end-effector space here rests on one start, on matched time and on margins.

**To check on the real arm:**

1. *Does a repeated command land within 3-4 mm (0.4-0.5% of the length), typically?* Also hours later, and coming from elsewhere: drift and hysteresis were not simulated and would use up the same
   allowance. From 10,000 poses on, this is the limit here, not the recording.
2. *Does it follow its command with one lag, the same everywhere, and how fast do its errors change?* Watch a few steps until the arm is still, then run one short path several times at the intended speed and hold it
   against settled poses, since swinging may not show in the steps. If it creeps or swings, wait at every pose or model the motion. Differences between the passes that change from sample to sample largely average out in motion;
   differences that last (here: a quarter of a settling time) hardly do, and the recording would have to be longer; how much longer was not tried.
3. *How far is the body from an arc between two plates?* Here 4.8 mm at the 99th percentile, which a 6 mm margin covered; the mug leaves the gripper 9.5 mm a side, so there is
   little room for more. A ring of three markers mid-segment brought it to 0.4 mm.
4. *Can the whole range of commands be recorded?* Slack cables, for instance, would leave gaps. Neither gaps nor markers out of sight were simulated.
5. *Are gripper, targets and obstacles known in the motion-capture frame?* Half a degree between two frames is 7 mm at the tip.

## Setup

The GVS push-rod arm (`gvs_pushrod9_o1`, gravity off) stands in for the real one, because the repo already
simulates it from actuation to shape. It makes the recordings, draws the targets, and checks solutions
afterwards. The optimizer never sees it, and only `src/marker_fk/gvs_standin.py` knows what kind of arm it is.

    actuation -> network -> end-effector pose, marker positions on the other plates
              -> shape layer (fixed): each plate's centre and axis, circular arcs between plates, spheres
              -> Drake: the same constraints, costs, formulations and solvers as every other robot

- The end-effector pose label is a rigid fit to the end plate's own markers.
- Margins: each sphere keeps its own 99th-percentile error clear, the gripper the end-effector's.
- Marker layout is a placeholder (three markers per plate, 40 mm from the backbone) and one edit to change.

Tommy's decisions so far: this stand-in as it is, without gravity; plates at segment ends, not final; he picks the
sample count from the error curve; the flow is trained both ways (network samples, recorded pairs) and compared. He
also decides whether flows are trained at all, after the actuation-space runs on the network. On the first numbers
(2026-12-27) he judged the 10,000-pose network's error possibly workable and asked not to hold later stages for accuracy,
so those runs go ahead at 10,000 poses, as a working value (*"10000 has not been picked. Nothing is being picked yet"*); a chained network (each plate relative to the one below it) is tried beside it. After
the first on-arm results he gave the go for both flows. He sets no allowed contact depth in advance: *"Let's see what we
get and decide then."*

## What counts as success (fixed 2026-12-27, before any network was fitted)

Written after an adversarial review of the design, so that results cannot shape the definitions.

- **The comparison (Tommy, 2026-12-27): actuation space against end-effector space, both on the same learned forward
  network.** Actuation space (`numerical`) decides over the actuation directly. End-effector space (`learned`) decides
  over pose, latent and correction through the learned inverse as well. Same cells, bundle, scene, solver, compared
  cell by cell. *"We don't need an exact arm baseline"*: no result of the exact model appears beside them. The exact
  model only plays the real arm: it makes the recordings, supplies targets the arm can reach, and checks solutions.
- **Headline: solved on the network AND holds on the simulated arm, as a share of ALL cells of a row (480)**, never
  of the solved ones: margins remove the tight targets first, so a share of solved cells would look good while
  targets are lost. Beside it: the same share over targets, and iterations, cost on shared cells and wall clock.
- **Holds, grasp:** with the returned actuation applied to the exact arm in its own scene, nothing touches
  (minimum signed distance above zero over every pair, mug included), and the fingertip frame is within 10 mm of
  the mug's axis and within the solver's own height range plus 10 mm.
- **Holds, pose:** nothing touches, and the end-effector is within 10 mm and 5 degrees of the target.
- Both are also shown as a curve over the tolerance. 10 mm is 1.25% of this arm's length; real soft arms repeat to
  0.3-1%, so a tighter bar would judge the arm rather than the method.
- **The real arm gives way** (Tommy, 2026-12-27: *"In real life, the arm will have a decent degree of compliance"*), so a
  light touch need not be a failure, and "nothing touches" is the strict reading. Beside it stands the share that holds
  when overlaps up to 2, 5, 10 or 20 mm are allowed, against position tolerances from 5 to 30 mm, with what touches what
  (finger and mug, gripper and shelf, arm and shelf). The simulated arm does not give way: an overlap is how far it would
  have to. How much is acceptable is Tommy's to say.
- **The effort succeeds if the end-effector-space method works.** Works means: with a perfectly repeatable arm and a
  sample count worth recording, at least 95% of all cells hold. Every target was generated from a collision-free pose
  of the arm, so every cell has a solution, except where a margin removes it (poses, see the margins below). Both halves are
  Tommy's (2026-12-27):
  - *"If joint space fails, and EE-space fails 'less', that's not okay."* Below the bar is not working, whatever it beats.
  - *"We don't need to beat the baseline for this effort to be a success."* Actuation space is a reference, not a hurdle:
    the long-term aim is constrained planning, which has structural reasons to prefer end-effector space. Planning is
    out of scope here; this study stays with optimization IK.
- Both methods solve on the same network, so neither can hold where the network is wrong. How often SOLVED cells hold in
  actuation space therefore tests the network itself, before any flow is trained.
- **Margins are run at 0, 50% and 100%** of their measured size, reporting solved and held together: Drake has one
  clearance bound for all pairs, so the gripper's margin also applies between finger and mug, where only 9.5 mm
  exists, and a failure could be the margin rule's rather than the network's. A gripper margin of 9.5 mm or more is
  impossible (no grasp could satisfy it), and one just below leaves the solver no room, so anything above 6 mm is cut
  to 6 mm and the report says so. (Before any result, 2026-12-27: this first said only margins of 9.5 mm or more are cut.)
  **On poses the gripper gets no margin** (since 19:00, 2026-12-27): the target prescribes its place, so a margin there can only refuse
  targets. At 6 mm it made 6 of the 60 pose targets impossible for every method (7 of 40 on the tuning set); earlier pose rows with
  margins (stage LFKA) carry that loss.
- **Errors are reported where the optimizer lands**, beside the uniform-test errors the margins come from, with the
  share of solutions at the actuation limits: an optimizer may prefer points where the network flatters itself.
- **Repeatability is reported in fingertip millimetres**, for two kinds of error: independent jitter per input, and
  one common gain error on all inputs. The number to carry to another arm: of the cells that hold without error, the
  share that still hold when the fingertip lands so many millimetres away. If it differs between the two kinds,
  millimetres alone do not transfer. The error is added to the command even at the force limit: it stands for the arm
  not doing what it was told, not for a different command.

Comparisons that will look meaningful and are not: seconds across machines; rows at different margins (different
scenes); and flow A against flow B as "network samples against recorded pairs", since they also differ in data volume,
label noise and stopping rule.

## Results

### Both spaces on the learned network: the evaluation at 10,000 poses

Stages LFKE, LFKEQ, LFKEA and LFKU, 2026-12-28: seed 1, 60 targets with 8 starts each, one recording of 10,000 poses (a working value, not a
choice). All four methods at their default settings; the search on other targets replaced none (`docs/learned-fk-eval-plan.md`, E2). Share of
all 480 cells that hold on the arm, **no contact / contact up to 5 mm**. The row in bold was named as the headline before any of these runs.

| decides over | solver | start | grasp, margins | pose, margins | grasp, none | pose, none |
| --- | --- | --- | --- | --- | --- | --- |
| **end-effector pose, flow from the recording** | **AL-SVGD** | **shared** | **100 / 100** | **100 / 100** | 89.2 / 100 | 99.6 / 100 |
| | AL-SVGD | native | 100 / 100 | 100 / 100 | 87.3 / 100 | 99.8 / 100 |
| | IPOPT | shared | 94.8 / 95.0 | 85.4 / 85.4 | 91.5 / 99.4 | 86.9 / 86.9 |
| | IPOPT | native | 100 / 100 | 98.8 / 98.8 | 97.1 / 99.6 | 98.5 / 98.5 |
| end-effector pose, flow from 25M network samples | AL-SVGD | shared | 100 / 100 | 100 / 100 | 92.7 / 100 | 99.8 / 100 |
| | AL-SVGD | native | 100 / 100 | 100 / 100 | 94.2 / 100 | 100 / 100 |
| | IPOPT | shared | 92.3 / 92.3 | 82.1 / 82.1 | 89.6 / 98.3 | 81.9 / 81.9 |
| | IPOPT | native | 100 / 100 | 100 / 100 | 96.0 / 100 | 100 / 100 |
| actuation | AL-SVGD | | 89.4 / 89.4 | 97.7 / 97.9 | 90.2 / 99.8 | 97.9 / 97.9 |
| actuation | IPOPT | | 96.5 / 96.5 | 66.2 / 66.2 | 84.8 / 97.7 | 65.6 / 65.6 |

How to read it. *Margins* are each sphere's measured 99% error, and on grasps 6 mm for the gripper. *Shared*: both spaces begin at the same command;
under AL-SVGD that is one of the 64 particles, the others are draws of the flow. *Native*: the flow's own start. 480 of 480 means 94-100% over targets
like these (exact 95% interval, 60 targets).

- **End-effector space works under AL-SVGD, with margins and an arm that repeats perfectly**: every cell of both tasks holds, with either flow, from either start (under AL-SVGD
  the two starts differ in one particle of 64). Under IPOPT it works from the native start only, which on grasps begins at a gripper pose known to be good; from the
  shared start, with margins, 19 to 36 of its 480 cells run out the clock.
- **The headline setting holds with each of three recordings.** The whole chain again on two more, disjoint recordings of 10,000 poses (own network, own flow, own margins; same
  targets; stage LFKM10): 480 of 480 grasps and 480 of 480 poses with no contact on both, and 480 and 479 grasps when only the mug's position is known.
- **Actuation space misses the bar from one start, not from several.** AL-SVGD falls short on grasps (all 51 failures ran out the 180 s), IPOPT on poses (162 failures, but quick
  ones, 0.7 s). Three starts per target instead of one would bring IPOPT to practically every grasp and 96% of poses, two to 89% (counted afterwards, from the eight starts
  each target has). **So success alone is no reason to prefer end-effector space.** In matched time it leads: within an end-effector AL-SVGD solve, restarted actuation IPOPT
  reaches 97.5-98% of grasps and 85-92% of poses. Without margins and with 2 mm of contact allowed, actuation AL-SVGD passes on both tasks (99.2 / 97.9).
- **The recording alone is enough for the flow** (question 4): under AL-SVGD with margins the flow trained on the 9,000 recorded pairs, about ten minutes on one V100, passes as the
  one trained on 25 million samples of the network does (ten hours on two). Both hold everything, so a small difference could not show. Without margins the small flow's grasps
  touch more often (11-13% against 6-7% of cells; p = 0.04 by target from the native start, 0.26 from the shared one). Under IPOPT, when only the mug's position is known, it
  is the better one (95.0 against 89.4% native, 92.9 against 88.1% shared; p = 0.002 and 0.009).
- **A uniform 6 mm margin that measures nothing does as well as the measured margins**: 480 of 480 on grasps, on poses and on the control below, and within about two points of the measured ones at 1,000, 3,000
  and 30,000 poses too (a check added after the first results; plan, E5). The gripper's margin is 6 mm in both. A real arm could use it; end-plate markers could not measure the others. Without margins 6-13% of
  AL-SVGD's end-effector grasps touch something, nearly always by less than 2 mm; poses hardly ever do.
- **Knowing only where the mug is suffices for AL-SVGD, at a price, and not for IPOPT.** The record's grasp start uses the gripper pose the target was generated from, which a robot
  does not have. Without it AL-SVGD still holds 480 of 480 from either start with either flow, but the solutions cost 1.07-1.10, against 0.55-0.58 with that pose and
  0.64 in actuation space, and 28-39% of them have a rod at its limit (above 0.95 of its force), against 3-6% with that pose (actuation space 5%, both under AL-SVGD).
  A real rod is least predictable there. IPOPT's native start falls from 100% to 95.0% (the recording's flow) and 89.4% (the large one), below actuation space's 96.5%.
- **Time and cost.** Median seconds on a V100, grasp / pose: end-effector AL-SVGD 1.8 / 1.0-1.5; IPOPT 0.5-1.3 / 0.35 native, 2.1-2.8 / 1.6-1.7 shared; actuation AL-SVGD 2.8 / 1.6,
  IPOPT 0.85 / 0.36. Cost on cells both solve: under AL-SVGD 0.55-0.58 against actuation space's 0.64 on grasps, 0.77-0.89 against 0.76 on poses; under IPOPT 0.59-0.81
  against 0.29 and 0.83-1.04 against 0.71. As in the record, the centring term has weight 1e-4 in end-effector space and 1 in actuation space, which favours the latter here.

### How many recorded poses

Stages LFKM1, LFKM3, LFKM10 and LFKM30 (plan, E4): the headline setting (AL-SVGD, full margins, shared start), with network, margins and flow all learned from one recording of that size;
three disjoint recordings a count, one number each. Share of 480 cells that hold on the arm with no contact when it repeats perfectly; then how large the typical (median) landing error
may be while 95% still hold, over both tasks and all recordings.

| recorded poses | recording time, 4-12 s a pose | grasps | poses | grasps, knowing only the mug's position | 95% hold up to: each rod errs on its own | all rods err together |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 1-3 h | 86.2, 87.7, 81.5 | 78.8, 80.6, 82.7 | 80.6, 83.8, 84.0 | never | never |
| 3,000 | 3-10 h | 98.3, 98.8, 99.0 | 98.8, 98.3, 95.8 | 98.5, 98.5, 96.5 | 2.5-3.1 mm | 1.7-2.4 mm |
| 10,000 | 11-33 h | 100, 100, 100 | 100, 100, 100 | 100, 100, 99.8 | 4.0-4.5 mm | 3.0-3.4 mm |
| 30,000 | 33-100 h | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 4.1-4.5 mm | 3.1-3.5 mm |

- **1,000 poses are not enough**: nearly everything is solved on the network, and one grasp in seven and one pose in five touch or miss on the arm. The margins such a rough network asks for
  also put one of the 60 pose targets out of reach.
- **3,000 pass with each recording**, once narrowly (95.8% of poses), and leave little for an arm that does not land where it should.
- **10,000 hold everything and allow 1 to 1.5 mm more landing error.**
- **30,000 add nothing on top of margins.** From 10,000 on the arm's repeatability is the limit, not the network.
- **Margins matter more the less was recorded.** Without them, on recording 0: 58, 76, 89 and 97% of grasps hold with no contact at 1,000, 3,000, 10,000 and 30,000 poses, against 86, 98, 100 and
  100% with them. Poses hardly need them (80, 98, 99.6 and 100% against 79, 99, 100 and 100%).

### Other solver, other start, other flow, by number of recorded poses

Stages LFKMI, LFKMA and LFKMQ (plan, E4), 2026-12-29: recording 0 of each size, full margins, 480 cells a row. Share that holds on the arm with no contact, **grasps / poses**. One recording
each, so a row can fail a count but not confirm it (only the first row was run on all three recordings, above).

| decides over | flow learned from | solver | start | 1,000 | 3,000 | 10,000 | 30,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| end-effector pose | the recording | AL-SVGD | shared | 86.2 / 78.8 | **98.3 / 98.8** | **100 / 100** | **100 / 100** |
| | 25M network samples | AL-SVGD | shared | not run | **99.6 / 99.2** | **100 / 100** | **100 / 100** |
| | the recording | IPOPT | native | 84.0 / 74.4 | 98.5 / 92.7 | **100 / 98.8** | **99.8 / 99.8** |
| | 25M network samples | IPOPT | native | not run | **99.0 / 96.5** | **100 / 100** | **100 / 100** |
| | the recording | IPOPT | shared | 80.6 / 57.5 | 93.8 / 79.6 | 94.8 / 85.4 | 93.5 / 84.8 |
| | 25M network samples | IPOPT | shared | not run | 87.7 / 80.8 | 92.3 / 82.1 | 92.1 / 82.3 |
| actuation | | AL-SVGD | | 72.5 / 75.0 | 86.5 / 94.8 | 89.4 / 97.7 | 87.9 / 97.7 |
| actuation | | IPOPT | | 84.6 / 52.9 | 93.8 / 64.6 | 96.5 / 66.2 | 95.8 / 64.0 |

Bold: at least 95% on both tasks.

- **Under AL-SVGD with margins the large flow gains nothing measurable at 3,000, 10,000 or 30,000 poses**: level on grasps, on poses and when only the mug's position is known (98.1 against
  98.5% at 3,000; p at least 0.22 by target). At 10,000 poses the recording's flow trained in about ten minutes on one V100, the large one in ten hours on two. Without margins the large
  flow's grasps touch less often at 3,000 poses (84.4 against 75.8% hold, p = 0.001 by target), no longer at 30,000 (95.8 against 97.1%).
- **Under IPOPT from the flow's own start the large flow saves recording**: at 3,000 poses 96.5 against 92.7% of poses hold (21 targets better, 4 worse, p = 0.0009), so it reaches 95% on both
  tasks one count earlier, on this one recording. From 10,000 on both flows do. That start is, on grasps, the gripper pose the target was generated from.
- **From the shared start IPOPT misses 95% with either flow at every count**, and from 3,000 on ten times the recording brings at most 5 points: what is missing are cells it does not solve on the
  network (at 30,000 poses every solution it finds holds on the arm, with either flow); 9 to 42 of a row's 480 run out the clock. The large flow is no better there, and worse on grasps
  at 3,000 (87.7 against 93.8%, p = 0.02 by target).
- **Actuation space with margins misses 95% at every count, under both solvers.** Under AL-SVGD it is the grasps, which stop improving at 86 to 89%: from 3,000 poses on nearly all that is missing (58 of
  58 at 30,000) ran out the 180 s, so more recording does not help. **Without margins AL-SVGD does reach 95% there, at 30,000 poses** (96.7 / 98.8; 80.0 / 96.2 at 3,000), as end-effector space
  does (97.1 / 100).

### How far off the arm may land

Of the cells that hold when the command is executed exactly: the share that still hold with no contact when the fingertip lands this far from where the
exact command would put it (headline row; 8 draws per cell and error size, 15,000 draws per line):

| landing off by, mm | 0-1 | 1-2 | 2-3 | 3-5 | 5-7 | 7-10 | 10-15 | over 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grasp, independent error on each rod | 100% | 100% | 100% | 100% | 94% | 79% | 43% | 15% |
| grasp, one common error on all rods | 100% | 100% | 100% | 99% | 96% | 84% | 54% | 19% |
| pose, independent error | 100% | 100% | 100% | 99% | 98% | 92% | 42% | 1% |
| pose, common error | 100% | 100% | 100% | 99% | 96% | 90% | 35% | 0% |

- **Within 5 mm of its usual place practically everything still holds; past 10 mm (1.25% of this arm's length) little does.** On this arm the two kinds of error agree up to 10 mm, so
  a requirement can be stated in millimetres at the fingertip. (On poses 10 mm is also the tolerance itself.) The two other recordings give the same shares, within 4 points.
- **To keep 95% of all cells, the typical (median) landing error may be 3 to 4 mm, 0.4-0.5% of the arm's length**: 4.0-4.5 mm when each rod errs on its own, 3.0-3.4 when all err
  together (their large errors are larger), over both tasks and three recordings. With independent errors 96.6% of grasps and 98.6% of poses hold at 3.8 mm with no contact, 74.9 and
  77.8% at 7.6 mm (with contact up to 5 mm: 99.4 and 99.6%, then 85.2 and 79.3%).
- **That is half the scatter these recordings are simulated with** (0.5% force error, 7.6 mm typically). An arm that repeats no better at run time than that does not pass,
  although a network can be learned from it: averaging over a recording removes scatter, a single execution does not.
- On grasps the margins buy this: without them 3.8 mm leaves 70.7% with no contact (97.6% with 5 mm allowed). Poses do as well without (98.5%).

### Recording while the arm moves

Tommy, 2026-12-28: instead of stopping at every pose, a random walk through the box of actuations, recorded all along, and the same with extra motions along the boundary; *"Assume the data are accurate, and
then assess the time needed to collect that data in terms of the settling time of the arm to achieve that accuracy."* Plan, E6; `report_motion.py`.

- **walk**: hit-and-run, a random direction and then a uniformly random point of the chord. **Walk and faces**: half of the path runs along the box's faces of every dimension, one rod held at its limit half of
  that time, two a quarter, three an eighth, and so on, while the others go on walking. A path is measured in units of actuation (one rod's whole range is 2); one unit moves the fingertip about 450 mm.
- Exact data here (no noise, no force error), so these rows do not compare with the sections above; settled poses were fitted again with exact data as the baseline.

**Accuracy of the network by amount**, fingertip error, typical / worst 1%, mm, median of three recordings (30,000: one):

| settled poses, or units of path | settled | walk | walk and faces | walk and faces, equal time on faces of every dimension |
| --- | --- | --- | --- | --- |
| 300 | 11 / 61 (one) | 5.7 / 46 | 6.7 / 45 | 7.7 / 38 |
| 1,000 | 1.7 / 14 | 1.4 / 14 | 1.4 / 8.7 | 1.5 / 7.3 |
| 3,000 | 0.53 / 3.8 | 0.59 / 5.6 | 0.52 / 2.9 | 0.53 / 2.2 |
| 10,000 | 0.32 / 1.6 | 0.33 / 3.9 | 0.30 / 1.2 | 0.30 / 1.0 |
| 30,000 | 0.21 / 1.4 | 0.24 / 2.3 | 0.20 / 0.9 | 0.20 / 0.7 |

**The same networks where good solutions are** (`error_at_solutions.py`: all at one set of places, the 12,960 solutions found with the networks of 10,000), typical fingertip error, mm, median of three recordings; grasps / poses
/ grasps that know only the mug's position:

| settled poses, or units of path | settled | walk | walk and faces | equal time on faces of every dimension |
| --- | --- | --- | --- | --- |
| 300 | - | **2.4 / 3.4 / 3.7** | 3.7 / 5.0 / 5.2 | 4.4 / 5.0 / 6.8 |
| 1,000 | 1.0 / 1.1 / 1.2 | **0.6 / 0.8 / 0.9** | 0.7 / 0.9 / 1.0 | 0.9 / 1.1 / 1.3 |
| 3,000 | 0.33 / 0.36 / 0.42 | 0.30 / 0.37 / 0.41 | 0.37 / 0.39 / 0.45 | 0.34 / 0.37 / 0.44 |
| 10,000 | 0.26 / 0.27 / 0.29 | 0.16 / 0.18 / 0.22 | 0.24 / 0.24 / 0.26 | 0.24 / 0.25 / 0.28 |

- **The more time on the boundary, and on its small faces, the smaller the worst error anywhere in the box** (single worst at 1,000: 58 mm with the plain walk, 37 with the faces, 29 with equal time) **and the larger the
  error where good solutions are, as long as the path is short.** From 3,000 on it makes no difference that matters. Equal time on every face (Tommy, 19:40) was therefore not taken to the arm.
- **The motions along the faces make the network better over the whole box**: at equal total length they cut the worst 1% by a third to two thirds from 1,000 on. The plain walk keeps away from the limits (its samples lie nearer the
  middle of the box than uniform poses do), and that is where its large errors are.
- **A unit of path is worth about one settled pose** by the network's typical error (0.8 to 1.2 for either walk); by its worst 1%, 1.3 to 1.5 with the faces and 0.3 to 1 without. That is geometry: in nine
  dimensions a path of N units covers the box about as well as N poses.

**Solved and checked on the arm**, end-effector space, AL-SVGD from the shared start, a flow trained on the same recording, the fixed 6 mm margin; % of all 480 cells that hold with no contact, by recording:

| path length | walk: grasps | poses | knows only the mug's position | walk and faces: grasps | poses | knows only the mug's position |
| --- | --- | --- | --- | --- | --- | --- |
| 300 | 96.9, 98.1, 99.0 | 82.1, 90.8, 98.5 | 97.7, 98.8, 99.0 | 95.2, 94.0, 94.8 | 89.8, 82.7, 95.0 | 95.0, 95.8, 93.5 |
| 1,000 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 99.8, 100 | 100, 100, 100 | 100, 99.8, 100 |
| 3,000 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 |
| 10,000 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 | 100, 100, 100 |

Settled poses with exact data, the baseline: 1,000 hold 100, 100, 100 (grasps), 100, 100, 99.8 (poses) and 100, 100, 100 (knows only the mug's position); 3,000 and 10,000 hold every cell.

- **Both pass from 1,000 on, with every recording, and nothing separates them there**; so do 1,000, 3,000 and 10,000 settled poses. At 1,000 two cells of 8,640 fail (walk and faces, recording 2, one grasp of each kind),
  from 3,000 on none, and what the arm may be off by when it lands is already the same as with the best networks (typically 4.2 mm on grasps, 4.5 on poses for independent errors on the rods, 3.3 and 3.2 for a common one).
- **At 300 neither passes** (both tasks at 95% with every recording): the plain walk with one recording of three, the walk with the faces with none. **The plain walk is the better one on grasps**, in all six comparisons,
  by 1.7 to 5.5 points; **on poses nothing separates them** (82.1, 90.8, 98.5 against 89.8, 82.7, 95.0). (Until 02:45 on Dec 29 this read "in all eight comparisons made"; the ninth, poses with recording 1, goes the other way.)
  Its networks are the better ones where good solutions are: at one common set of places, the solutions found with the 10,000 networks, they are typically 2.3-2.7 mm off on grasps against 3.2-4.1, on poses 2.9-3.4
  against 4.4-5.6, although over the whole box both kinds are equally far off (5.7 / 46 against 6.7 / 45). That holds near the rods' limits too, so it is not simply that the faces lie where the solutions do not. Each
  run's flow learned from its own recording as well, and with the faces more solutions end near a limit at 300 (grasps 18-33% against 5-18%): network and flow differ together and were not separated.
- Good solutions mostly keep away from the limits: 4% of the grasps and 13% of the poses found with accurate networks have a rod within 5% of one, against 37% of uniform poses; but 38% of the grasps that know only
  the mug's position do.
- Part of the loss at 300 is in the solving: in four of the six pose rows one to four of the 60 targets have no solution on that network.

**How long it takes with exact data: 256 settling times for either walk if the arm's lag is corrected, which the recording itself shows; about 1,500 if it is ignored, and then only by waiting at every pose. With
noise and scatter 256 are not enough (end of this section).** (Rewritten on Dec 28 at 21:10
and on Dec 29 at 11:15 after critics; an earlier version gave settled poses the lead.) The arm is taken to follow its command with one lag; after one settling time T a step is within 2%. Recorded: the boundary walk by an arm that moves so fast that the fingertip trails its
command by so much, and settled poses before they are quite reached; learned from the command as sent, or from the command passed through the lag as it is judged.

*The lag is read off the recording*: networks learned with the lag judged at several values, compared by their loss on blocks held out of that same recording, which a real one has too (short fits, 15,000 steps). The
loss falls tenfold and more towards the right value and rises again beyond it:

| recorded | settling times | lag it points to, over the true one | the same with 0.3 mm marker noise |
| --- | --- | --- | --- |
| walk and faces, 1,000, trailing by 430 mm, three recordings | 256 | 0.997, 0.999, 0.993 | 0.998 (the first) |
| walk, 1,000, trailing by 430 mm, three recordings | 256 | 1.001, 1.000, 1.000 | |
| 1,000 settled poses, 0.25 T each | 250 | 1.0005 | 1.0005 |

*What the networks are worth*, fingertip error, typical / worst 1%, mm, over the whole box and at the good solutions (grasps, `error_at_solutions.py`); one recording each (the five other quick recordings of
256 settling times: 2.4 to 3.7 / 17 to 42 over the box):

| lag | recorded | settling times | over the box | at good grasps |
| --- | --- | --- | --- | --- |
| ignored | 1,000 settled poses, 1.5 T each | **1,500** | 4.3 / 21 | 3.4 / 7.6 |
| | 1,000 settled poses, 2 T each | **2,000** | 1.7 / 13 | 1.0 / 3.6 |
| | walk and faces, 3,000, trailing by 13 mm | 25,600 | 8.9 / 31 | |
| known | walk and faces, 1,000, trailing by 430 mm | **256** | 2.8 / 21 | 1.5 / 6.6 |
| | walk and faces, 3,000, trailing by 430 mm | **770** | 0.8 / 6.3 | 0.5 / 1.7 |
| | 1,000 settled poses, 0.25 T each | 250 | 5.3 / 525 | 0.9 / 12.5 |
| | 1,000 settled poses, 0.5 T each | 500 | 1.9 / 34 | 0.8 / 4.0 |
| 1% off | walk and faces, 1,000, trailing by 430 mm | 256 | 5.0 / 27 | 2.9 / 12 |
| | walk and faces, 3,000, trailing by 430 mm | 770 | 2.3 / 10 | 1.6 / 7.1 |
| | 1,000 settled poses, 0.5 T each | 500 | 5.4 / 50 | 3.6 / 8.9 |
| 5% off | walk and faces, 3,000, trailing by 130 mm | 2,600 | 5.1 / 19 | |

*On the arm* (stages LFKRT, LFKRV: network and flow from the quick recording, the lag as read off that same recording, solved and checked like the rows above), % of 480 cells that hold with no contact:

| recorded | settling times | recording | grasps | poses | knows only the mug's position | 95% still hold up to a typical landing error of, mm, grasps / poses, independent (common) |
| --- | --- | --- | --- | --- | --- | --- |
| walk and faces, 1,000, trailing by 430 mm | **256** | 1 | 98.8 | 100 | 99.8 | 3.9 / 4.2 (3.0 / 2.8) |
| | | 2 | 100 | 98.3 | 100 | 4.1 / 4.1 (3.4 / 2.9) |
| | | 3 | 99.6 | 97.5 | 100 | 3.9 / 3.9 (3.0 / 2.5) |
| walk, 1,000, trailing by 430 mm | **256** | 1 | 100 | 100 | 99.8 | 4.1 / 4.4 (3.3 / 3.2) |
| | | 2 | 99.6 | 99.4 | 99.4 | 3.9 / 4.3 (3.2 / 3.0) |
| | | 3 | 100 | 99.2 | 99.6 | 4.2 / 4.2 (3.4 / 3.1) |
| walk and faces, 3,000, trailing by 430 mm | 770 | 1 | 100 | 100 | 100 | 4.2 / 4.5 (3.4 / 3.2) |
| 1,000 settled poses, 0.25 T each | 250 | 1 | 96.5 | **93.8** | 95.2 | 2.6 / fails (2.2 / fails) |
| 1,000 settled poses, 0.5 T each | 500 | 1 | 99.8 | 99.4 | 99.8 | 4.0 / 4.4 (3.2 / 3.1) |
| 1,000 settled poses, 1.5 T each, lag ignored | 1,500 | 1 | 97.7 | 98.1 | 98.8 | 2.6 / 3.8 (2.1 / 2.3) |

**So 256 settling times are enough on this arm, with either walk, if the data are accurate: at least 95% hold on both tasks with each of three recordings.** Nothing here favours the time spent along the faces. Settled poses read after a quarter of a
settling time miss the bar on poses (one recording); the other three rows with one recording each carry no verdict. Every cell was solved but eight, one row's poses of the boundary walk (recording 2, 472 of 480, the
eight stopped by the clock). With a second flow for the boundary walk's recording 3, kept at a later step (plan, E6), it holds 99.2, 98.5 and 99.2.

- **What saves the time is correcting for the lag**, and an arm that does follow with one lag gives it away: nothing need be known beforehand. The walks then pass at 256 settling times (three recordings each);
  settled poses fail at 250 and pass at 500 (one recording each).
- **At about 250 settling times the walk passes and settled poses do not** (one settled recording): read that early they never reach the ends of the range, so their networks are wildly wrong there (worst 1%
  525 mm; 34 at 500), though typically closer where good solutions are (0.9 against 1.5 mm; worst 1% 12.5 against 6.6). No walk was run at 500, where settled poses pass.
- **Ignoring the lag, only waiting works** (tried on the arm at 1.5 settling times a pose, one recording: it passes, but allows only 2.1 to 2.6 mm of landing error on grasps): while waiting the error dies off exponentially (15 mm left after one settling time, 2 mm after one and a half); in motion it only falls in proportion to the speed.
- **The lag has to be right within about 1%.** The values read off the six quick walks were at most 0.7% off, and those pass. At 1% off the typical error over the box is already two to three times as large
  (networks only; not tried on the arm).
- **All of this stands on accurate data**; the quick walk with noise and scatter follows below.
- **And on the arm having one lag**, the same for every rod and everywhere. An arm that creeps, swings, or lags differently from place to place needs a better model of its motion, or waiting; the losses above would
  show it, by not falling as far as a settled recording's. The first thing to try on the real arm is a few steps of the command, watched until the arm is still.

*The quick walk with noise and scatter* (stage LFKRN, Dec 29; plan, E7): same path, speed and samples (20 a unit of path), with the errors of the settled recordings: 0.3 mm on every marker coordinate, and on each rod 0.5% of its
maximum, which puts the fingertip typically 6 mm away over the whole range of commands and 7.5 mm where solutions lie. How fast such an error changes on a real arm is not known, so there are two kinds: new at every sample, or
changing slowly along the path, its correlation falling to 1/e over one unit, which at this speed is a quarter of a settling time. Lag, network and flow come from that recording alone, margins are the fixed 6 mm; % of 480 cells that hold with no contact:

| the arm's error | settling times | recording | grasps | poses | knows only the mug's position | 95% still hold up to a typical landing error of, mm, grasps / poses, independent (common) |
| --- | --- | --- | --- | --- | --- | --- |
| new at every sample | 256 | 1 | 99.4 | 98.5 | 98.3 | 3.9 / 3.7 (2.9 / 2.3) |
| | | 2 | 98.3 | 97.9 | 97.3 | 2.9 / 2.9 (2.4 / 2.0) |
| | | 3 | 98.8 | **94.4** | 97.5 | 3.1 / fails (2.5 / fails) |
| changes slowly | 256 | 1 | 76.5 | 67.5 | 77.1 | fails / fails (fails / fails) |
| | | 2 | 82.1 | 66.5 | 75.2 | fails / fails (fails / fails) |
| | | 3 | 74.6 | 67.1 | 68.8 | fails / fails (fails / fails) |

- **Neither kind passes.** *New at every sample* misses by 3 cells: 453 of 480 poses with recording 3, where 456 are needed (458 with 2 mm of contact allowed). 24 of the 27 lost cells are three of the 60
  targets, lost from every start: one has no solution on that network, one lands 19 mm off, one touches by 2-3 mm. On these tasks this walk is level with 3,000 settled poses that carry the same errors (98.3-99.0% of grasps,
  95.8-98.8% of poses; p at least 0.22 by target with each recording), which pass just as narrowly.
- *Changing slowly* fails, and does no better than 1,000 settled poses with the same errors (81.5-87.7 / 78.8-82.7%): on poses it is 11 to 16 points lower (p = 0.016, 0.008, 0.041 by target), on grasps 6 to 10, which is clear with
  one recording of three (p = 0.016, 0.15, 0.38). With 5 mm of contact allowed 84-88% of grasps hold, and hardly more poses.
- **How fast the error changes matters as much as how much is recorded**: path, speed and number of samples are the same in both kinds, and slow errors leave the network's typical error 2.5 to 3 times as large (table). The lag is
  still read to within 0.3% (new at every sample) and 0.8% (slow).

  | fingertip error, typical / worst 1%, mm, range over three recordings | over the whole range of commands | at good grasps |
  | --- | --- | --- |
  | quick walk, exact | 2.6-2.9 / 31-41 | 0.9-1.2 / 4-6 |
  | quick walk, error new at every sample | 5.3-6.0 / 40-54 | 2.2-2.4 / 8-12 |
  | quick walk, error changes slowly | 13-15 / 78-83 | 6.0-7.6 / 23-31 |
  | 3,000 settled poses, noise and scatter | 4.4-4.6 / 18-19 | 3.1-3.7 / 10-13 |
  | 1,000 settled poses, noise and scatter | 8.3-9.0 / 36-40 | 5.4-6.3 / 15-20 |

  Over the whole range of commands the walk stays the worse recording: with either kind of error its worst 1% are two to four and a half times those of 3,000 settled poses. (It seldom goes near the limits, see above.)
- Margins differ: measured ones for settled poses, 6 mm here. With 1,000 settled poses both were tried on one recording and lie within 2 points.
- How long such a recording would have to be was not tried (Tommy: *"No need. All of this is ultimately exploratory, and will depend on the real arm"*).

### The forward network: accuracy by number of recorded poses

Fingertip error on 20,000 fresh poses: typical (median) / worst 1% / single worst, mm. Default settings (width 512, depth 4,
weight decay 1e-6), median over 3-5 recordings up to 30,000 poses. `report_fits.py`.

| recorded poses | plain, realistic recording | chained, realistic recording | plain, perfect recording | chained, perfect recording |
| --- | --- | --- | --- | --- |
| 300 | 55 / 291 / 622 | 26 / 127 / 352 | 55 / 288 / 647 | 23 / 128 / 342 |
| 1,000 | 17 / 133 / 367 | 11 / 52 / 134 | 13 / 126 / 373 | 7.7 / 44 / 107 |
| 3,000 | 8.0 / 59 / 234 | 6.3 / 28 / 92 | 4.1 / 56 / 241 | 2.4 / 19 / 87 |
| 10,000 | 5.1 / 26 / 132 | 4.9 / 16 / 47 | 0.8 / 15 / 133 | 0.4 / 4.0 / 24 |
| 30,000 | 4.0 / 14 / 78 | 4.0 / 12 / 34 | 0.4 / 5.0 / 58 | 0.25 / 1.7 / 10 |
| 100,000 | 1.6 / 6.5 / 42 | 1.8 / 6.8 / 16 | 0.3 / 2.8 / 26 | 0.2 / 1.1 / 6 |
| 1,000,000 | 0.6 / 2.8 / 24 | 0.5 / 1.8 / 5 | 0.3 / 1.8 / 12 | 0.2 / 0.9 / 4 |

Realistic: 0.3 mm marker noise and 0.5% force error (the same command lands 6-8 mm apart). Perfect: neither.

- **The chained network** (each plate relative to the one below, multiplied up) **is worth more data where data is scarce**
  and is adopted: to match its worst 1%, the plain network needs about 3 times the poses up to 3,000, twice at 10,000 and
  little more at 30,000-100,000; the single worst error and rotation gain more. At 10,000 poses the worst 1% falls from 26 to
  16 mm and its rotation error from 11 to 3.9 degrees. This stand-in favours it, since its segments do not influence each other; the network does not assume that
  (every joint sees all nine inputs), but on an arm that couples them the gain may be smaller.
- **The arm's scatter while recording, not the marker noise, sets the typical error** from 3,000 poses up.
- **Training settings matter where data is scarce**, chosen by validation loss, which a real recording has too. One change
  at a time on the plain network: width 128 at 10,000 poses (typical 5.1 to 3.6 mm, worst 1% 26 to 22), weight decay 0.1 at
  30,000 (4.0 to 2.0, 14 to 10). On the chained network, a grid of width by weight decay (nine settings, three recordings
  each): **width 512 with weight decay 0.3 is best at 1,000, 3,000 and 10,000 poses** and within 1% of the best at 30,000 (weight
  decay 0.1). At 10,000 it halves the typical error of the default settings:

| recorded poses, chained and tuned (median of three recordings) | typical | worst 1% | single worst | rotation, worst 1% |
| --- | --- | --- | --- | --- |
| 1,000 | 8.4 mm | 36 mm | 98 mm | 7.6 deg |
| 3,000 | 4.5 mm | 18 mm | 57 mm | 3.8 deg |
| 10,000 | 2.2 mm | 8.1 mm | 21 mm | 1.7 deg |
| 30,000 | 1.4 mm | 5.0 mm | 11 mm | 1.1 deg |

  The network the flows are trained on, `chain10k`, is the 10,000-pose recording 0: 2.2 / 7.8 / 20 mm, 1.7 degrees.

### Earlier, on plain networks (stages LFKA, LFKJSV)

Actuation space on networks without the chain and at default settings, 10,000 to a million recorded poses; tables in this file's history (7e705e3). What carries over:

- **Margins do what ten times the recording would.** Without them IPOPT's grasps hold with no contact in 39% of cells at 10,000 poses, 49% at 30,000, 95% at
  100,000 and 98% at a million; with them in 93.5, 97, 95 and 97%. Half the sphere margins do almost as well.
- **With margins the arm's repeatability matters more than the network's accuracy**: 10,000 poses stay within 6 points of a million at every landing error, while going
  from 0 to 7.6 mm costs both about 35 points.
- What touches without margins is mostly finger and mug, then the palm on the mug or a shelf, then arm and shelf; 95% of the deepest overlaps were under 3.7 mm.

### Actuation space by number of recorded poses, on the chained and tuned networks

Stages LFKNC and LFKNP: IPOPT directly over the actuation, 480 cells per row, one recording per count (0.3 mm marker noise, 0.5% force error).
Opened at 23:32 on 2026-12-27, after the headline row of the evaluation was named (`docs/learned-fk-eval-plan.md`). Share of all cells that hold on the
simulated arm, with no contact / with contact up to 5 mm; margins on grasps are the full ones, on poses the arm's body only:

| recorded poses | grasp, margins | grasp, none | grasp, margins, lands about 4 mm off | pose, margins | pose, none |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 84.6 / 90.4% | 45.8 / 78.8% | 73.3 / 85.4% | 52.9% | 50.8% |
| 3,000 | 93.8 / 93.8% | 58.5 / 97.9% | 86.2 / 92.3% | 64.6% | 64.8% |
| 10,000 | 95.4 / 95.4% | 84.6 / 97.5% | 91.1 / 94.8% | 66.0% | 66.2% |
| 30,000 | 95.8 / 95.8% | 94.6 / 96.9% | 92.4 / 95.4% | 64.0% | 64.8% |

- **With margins, a solution found on the network is nearly always good on the arm from 3,000 poses up**: 450 of 455 solved grasps hold at 3,000 and
  every one at 10,000 and 30,000. At 1,000 it is 406 of 462.
- **What is lost beyond that is the solver's.** From 3,000 poses up IPOPT in actuation space leaves 4-5% of grasps and about a third of poses unsolved from its single start, and
  ten times the recording does not change that.
- Without margins the network's error shows directly: grasps with no contact go from 46 to 95% between 1,000 and 30,000 poses.
- These ran on CPU nodes. The evaluation ran the 10,000-pose rows again on GPU nodes: 96.5 and 66.2% with margins.

## Measured while planning (2026-12-27)

All on the stand-in, with perfect marker readings. Percentages of force are of each rod's maximum and mean
nothing on another arm; the fingertip millimetres are the transferable number.

**The grasp's error budget.** A mug centred in the gripper has 9.5 mm of clearance on each side. Position
errors up to 7 mm did not touch it in any of 200 sampled directions; at 10 mm, 6% did.

**Existing solutions leave almost none of it.** On the exact model's record rows the closest pair is often
finger to mug, at a median 1.2-1.4 mm, because nothing asks the solver to keep a margin.

**Repeatability may decide it on its own.** The same command with slightly different rod forces, 500 poses,
fingertip displacement with a perfect forward model:

| force error | median | 95% | within 7 mm |
| --- | --- | --- | --- |
| 0.25% | 2.9 mm | 6.9 mm | 95% |
| 0.5% | 5.9 mm | 14.2 mm | 62% |
| 1% | 11.7 mm | 27.9 mm | 21% |

**Body shape from markers**, error of the 37 sphere centres:

| markers | method | 99% | max |
| --- | --- | --- | --- |
| end plates only | cubic through centres and axes | 11.8 mm | 18.9 mm |
| end plates only | circular arcs (used) | 4.8 mm | 9.0 mm |
| plus one marker per segment on the body | arcs, bent to pass through it | 3.8 mm | 7.0 mm |
| plus a ring of three per segment | arcs | 0.4 mm | 0.6 mm |

## What real soft arms do, from the literature (2026-12-27)

Collected by a search agent; the first three rows were re-checked against the papers' text. Percentages are of
arm length. Papers define repeatability differently (standard deviation, maximum, "most below").

| Source | Arm | Repeating a command lands within | Recorded poses |
| --- | --- | --- | --- |
| [TRUNC](https://arxiv.org/abs/2412.02650) (checked) | cable-driven, 9 motors, 710 mm | SD 2.1 mm (0.3%) in random order, 0.4 mm along a fixed trajectory; hysteresis reset before each trial | 18,300 |
| [Good et al.](https://arxiv.org/abs/2501.09819) (checked) | handed shearing auxetic, 590 mm | "path variance below 5 mm" (0.85%) over 45 cycles | |
| [Bern et al. 2020](https://crl.ethz.ch/papers/RoboSoft2020.pdf) (checked) | cable-driven foam, 200 mm | "never quite returns"; no number | 343 grid points, about 300 per hour; learned forward model off by 4.4 mm |
| [Appl. Sci. 10:1447](https://www.mdpi.com/2076-3417/10/4/1447) | pneumatic bellows, 762 mm | 8 mm at worst (about 1%) | |
| [Actuators 14:399](https://www.mdpi.com/2076-0825/14/8/399) | pneumatic, 105 mm | SD 0.35-0.72 mm (0.3-0.7%) | |
| [Jiang et al.](https://arxiv.org/abs/2007.04047) | pneumatic honeycomb | | 2,000 per segment, 6 s each |

What this fixes for the study:
- **Repeatability of 0.3-1% of length is typical**, 2-8 mm on a 0.8 m arm: right at the grasp's 7-9.5 mm budget.
  The force-error sweep (0.1-1%, median 1-12 mm at the fingertip) covers that range. Nothing usable was found for
  push-rod arms or for drift over hours.
- **300 to 18,000 recorded poses is what people do**, 4-12 s per settled pose. The accuracy curve starts at 300;
  its points above 30,000 show where the network would end up, not something to expect from hardware.
- **Marker noise is small**: Vicon static error 0.15 mm, frame-to-frame 0.015 mm
  ([Merriaux et al.](https://www.mdpi.com/1424-8220/17/7/1591)). The 0.3 mm condition is pessimistic.
- TRUNC notes that randomly sampling cable lengths gives ill-defined shapes (slack cables), so a real recording
  may not be able to cover the actuation box uniformly as this study does.

## What this stand-in makes too easy

A positive result here is about a smooth, repeatable, unloaded arm. Known ways a real one is harder:

- **Its segments do not influence each other.** Gravity is off and each rod acts only within its own segment, so the
  shape is three independent bends joined end to end. On a real arm load and tendons couple them, and the shape
  between plates departs further from an arc. With gravity on, this arm as specified could not stand (its rubber
  buckles under its own weight at about 0.24 m of length, against 0.8 m), so a loaded variant needs a stiffer one.
- **Jitter averages out in training; hysteresis, creep and drift do not.** A day-long recording of an arm that slowly
  changes teaches the network an arm that no longer exists. That shows up as a fingertip offset at run time, which is
  what the repeatability sweep's millimetres measure, but it is not simulated as such.
- **Markers are placed perfectly.** On the real arm the gripper's mounting relative to its markers must be calibrated,
  and targets and obstacles must be located by the same motion-capture system; half a degree between two frames is
  7 mm at the tip.
- **Plates and markers do not collide with anything.** The placeholder 40 mm plates would stick out 5 mm past the arm's
  collision spheres at the first plate and 12 mm at the second.
- **Only the final posture is checked, not the way there.** Solutions that hold clear everything by 3 mm at the median and 2 mm in the closest twentieth; an approach that sweeps
  through the mug or a shelf would not show here.
- **Margins use the simulator's true body shape**, which end-plate markers cannot reveal. On the real arm they would
  need a one-off session with extra markers.

Also not covered: occluded markers, and correcting with Vicon feedback after a command lands (it would change the
method; Tommy's call, not planned).

## Side finding: the learned map jumps where the target orientation crosses a half-turn (2026-12-27)

Not specific to this study. The flow is conditioned on a quaternion with `w >= 0`, in training and in every
program (`CToPose7`, `TaskVarsToPose7`), so its input changes sign when the conditioning orientation passes a
half-turn from the base frame. Measured on the trained GVS flow (`gvs_pushrod9_o1__n6`, 74 held-out poses within
0.5 degrees of a half-turn, 12 latents each), largest change over the nine inputs, which span -1 to 1:

| change | median | 95% |
| --- | --- | --- |
| sign flipped, same physical pose, same latent | 0.38 | 1.49 |
| a real rotation of 0.5 degrees | 0.010 | 0.05 |
| a real rotation of 5 degrees | 0.11 | 0.47 |

Both sides are equally good answers (tip error 2.5 and 2.6 mm), so it is a tear between valid solutions: gradients
are right on either side, but a solver step across it lands elsewhere. On this arm 8% of poses lie within 10 degrees
of a half-turn. The exact-model rows still solve 480 of 480 from the native start, so it costs nothing visible there.

**On the other robots it costs a little time and no solutions** (2026-12-27, saved pose rows of every fielded stage under
IPOPT, SNOPT and the since removed NLopt, `scripts/probe_half_turns.py`). Targets near a half-turn against the rest, per distinct target,
relative to each row's mean; joint space on the same cells is the control, since nothing in it jumps:

| start | targets within | learned: failures | learned: iterations | joint space: failures | joint space: iterations |
| --- | --- | --- | --- | --- | --- |
| native | 10 deg (41) | +0.6 points (p = 0.82) | x1.08 (p = 0.37) | +0.8 points | x1.01 |
| shared | 10 deg (41) | -1.9 points (p = 0.49) | **x1.14 (p = 0.04)** | +0.8 points | x1.01 |
| shared | 5 deg (21) | +0.3 points (p = 0.94) | **x1.29 (p = 0.004)** | +2.8 points | x1.03 |

An effect on failures above about 5 points at 10 degrees would have shown. AL-SVGD solved every one of these cells but
nine, near a half-turn or not. Limits: the start of a solve is not saved, so whether its path crossed a half-turn is
unknown; the close targets are the Panda's, iiwa's, screw arm's and cuspidal arm's (the soft PCS arm has none within
10 degrees); grasp targets leave orientation free and are not tested.

Removing the jump needs a continuous rotation input and retrained flows; for single solves this is no reason to do it.
For planning along a path in end-effector space, the long-term aim, a jump like this would matter more.
