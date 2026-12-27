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

## Not covered

Gravity, load, creep, hysteresis beyond the force-error sweep, occluded markers, collisions of the plates and
markers themselves. The margins use the simulator's true body shape, which end-plate markers alone cannot
reveal on a real arm. Correcting with Vicon feedback after a command lands would change the method; it is
Tommy's call and not planned.
