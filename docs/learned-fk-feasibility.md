# Can the IK optimization run on a real soft arm from motion-capture data alone?

Branch `learned-fk`, started 2026-12-27. Status: building stage 1. Results are filled in as they are measured.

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
so those runs go ahead at 10,000 poses; a chained network (each plate relative to the one below it) is tried beside it.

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
  of the arm, so every cell has a solution. Both halves are Tommy's (2026-12-27):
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
