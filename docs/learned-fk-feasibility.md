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

Proposed bar: with a perfectly repeatable arm and a sample count worth recording, at least 95% of solutions
reach the target on the simulated arm without contact; then the repeatability at which that stops holding.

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

Tommy's decisions so far: this stand-in as it is; plates at segment ends, not final; he picks the sample count
from the error curve; the flow is trained both ways (network samples, recorded pairs) and compared. He also
decides whether flows are trained at all, after the joint-space runs on the network.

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

## Not covered

Gravity, load, creep, hysteresis beyond the force-error sweep, occluded markers, collisions of the plates and
markers themselves. The margins use the simulator's true body shape, which end-plate markers alone cannot
reveal on a real arm. Correcting with Vicon feedback after a command lands would change the method; it is
Tommy's call and not planned.
