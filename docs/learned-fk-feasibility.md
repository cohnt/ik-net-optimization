# Can the IK optimization run on a real soft arm from motion-capture data alone?

Branch `learned-fk`, started 2026-12-27. Status: forward networks fitted, actuation space measured, flows about to
train. Results so far are under "Results"; they are filled in as they are measured.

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
  margins (LFKA, below) carry that loss.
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

## Results (2026-12-27, so far)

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

### Solutions found in actuation space, applied to the arm

Stage LFKA: IPOPT directly over the actuation, 480 cells per row, networks trained on recordings with 0.3 mm marker noise
and 0.5% force error (plain structure, default settings). `scripts/marker_fk/report_on_arm.py`.

**Grasps: 97-99% are solved, and what holds depends on the contact allowed.** No margins in the scene, an arm that repeats
perfectly, share of all cells that hold:

| recorded poses | solved | no contact | up to 2 mm | up to 5 mm |
| --- | --- | --- | --- | --- |
| 10,000 | 99% | 39% | 80% | 98% |
| 30,000 | 98% | 49% | 86% | 98% |
| 100,000 | 97% | 95% | 97% | 97% |
| 1,000,000 | 98% | 98% | 98% | 98% |

**With safety margins in the scene, most of that contact is gone.** The same networks and solver, every sphere and the
gripper grown by their measured 99% error, as far as the scene allows: the gripper by at most 6 mm, which leaves 3.5 of the
mug's 9.5 mm (the 10,000-pose network asked for 45, the 30,000-pose one for 22), a sphere by at most 16 mm:

| recorded poses | solved | no contact | up to 2 mm | up to 5 mm |
| --- | --- | --- | --- | --- |
| 10,000 | 96% | 93.5% | 95.6% | 95.6% |
| 30,000 | 97% | 97% | 97% | 97% |
| 100,000 | 95% | 95% | 95% | 95% |
| 1,000,000 | 97% | 97% | 97% | 97% |

Half the sphere margins do almost as well (91% with no contact at 10,000 poses, 96-98% above; the gripper's is still 6 mm
there). So margins do most of what tolerating contact would: at 10,000 poses 93.5% hold with no contact at all, just under
the 95% bar, and 95.6% with 2 mm allowed. These margins were measured against the simulator's true shape, which a real arm
would not reveal. They cost solve time in the slow cells (mean 2.9 to 9.8 s at 10,000 poses, median 1.1 to 1.4 s).

What touches at 10,000 poses without margins: finger and mug (184 cells), the gripper and anything else (119, mostly the palm on the mug,
the rest shelves), arm and shelf (42). 95% of the deepest overlaps are under 3.7 mm; the worst is 24 mm.

**Poses: 64-66% are solved, whatever the network, and 96-100% of those hold** with no contact allowed (10 mm, 5 degrees).
The network is good enough; this solver in actuation space is what fails. Margins cost poses: 54-59% solved up to 100,000
poses, 62-64% at a million.

**AL-SVGD solves nearly everything in actuation space**, on the same 10,000-pose network without margins (stage LFKJSV, two
runs; the runs with margins were stopped, that network being replaced). Share of all cells that hold:

| task | solved | no contact | up to 2 mm | up to 5 mm | up to 10 mm | seconds (median) |
| --- | --- | --- | --- | --- | --- | --- |
| grasp | 99.6% | 74% | 90% | 96.5% | 98.8% | 2.4 |
| pose | 97.3% | 94% | 95.6% | 95.8% | 95.8% | 1.5 |

Its solutions also touch less than IPOPT's (25% of the solved grasps against 60%). The 13 unsolved poses ran out the clock.

**An arm that does not repeat.** Grasps, IPOPT, share of all cells that hold with no contact / up to 5 mm, by the
typical distance the error moves the fingertip (independent error per rod, 0.1 / 0.25 / 0.5 / 1% of its force):

| recorded poses | 0 mm | 1.6 mm | 3.9 mm | 7.6 mm | 15 mm |
| --- | --- | --- | --- | --- | --- |
| 10,000 | 39 / 98% | 42 / 96% | 39 / 88% | 29 / 65% | 13 / 31% |
| 100,000 | 95 / 97% | 78 / 97% | 57 / 94% | 36 / 71% | 16 / 33% |
| 1,000,000 | 98 / 98% | 83 / 98% | 58 / 95% | 36 / 71% | 16 / 33% |
| 10,000, full margins | 94 / 96% | 92 / 95% | 83 / 91% | 60 / 74% | 28 / 37% |
| 100,000, full margins | 95 / 95% | 95 / 95% | 92 / 95% | 66 / 79% | 29 / 40% |
| 1,000,000, full margins | 97 / 97% | 97 / 97% | 88 / 96% | 59 / 79% | 25 / 39% |

Real soft arms repeat to 0.3-1% of their length (below), 2-8 mm here: inside this table's steep part. **With margins, the arm's
repeatability matters more than the network's accuracy**: 10,000 poses stay within 6 points of a million in every column,
while going from 0 to 7.6 mm costs both about 35 points with no contact allowed and 20 with 5 mm. (Without margins the
network matters more: 39 against 98% at 0 mm.)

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
- **What is lost beyond that is the solver's.** IPOPT in actuation space leaves 4-5% of grasps and about a third of poses unsolved at every count, so
  no amount of recording lifts the pose rows.
- Without margins the network's error shows directly: grasps with no contact go from 46 to 95% between 1,000 and 30,000 poses.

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
IPOPT, SNOPT and NLopt, `scripts/probe_half_turns.py`). Targets near a half-turn against the rest, per distinct target,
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
