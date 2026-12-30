# Decision log: settings and experiments after the full results matrix

Decisions Tommy made on 2026-12-29, one at a time, from the existing results (fixed-base record, obstacle
ladders, mobile-base full matrix, GUARDQ). These cover what to run from now on. **What goes in the paper is
deliberately not decided here** (Tommy: "We don't have to decide what goes in the paper yet"). Every existing
measurement stays reported as measured; nothing below deletes or re-labels a result.

## 1. AL-SVGD settings and the runaway rule

- The V4 pin settings stay.
- **A runaway rule becomes part of AL-SVGD** (Tommy: "totally reasonable, especially since the network is
  *known* to have this sort of behavior"). It is a stated part of the method, not a workaround:
  - test: the configuration's magnitude, `|q|_inf`, the same on every robot;
  - threshold: one fixed absolute value, **10**, for both isolation and redraw (replaces the 1e3 strain
    guard and folds in `svgd_resample_q_max`);
  - tested at **every inner step**: a particle past 10 leaves the kernel average, repulsion and median
    bandwidth at once, cannot be feasible or selected, and stays isolated until the redraw;
  - redrawn **only at the check**, from the native distribution with zero multipliers, so every new particle
    gets its full K steps before its first dual step.
- `svgd_runaway_check=step` (arm C, per-step redraw) is replaced by this rule and no longer run.
- The Drake segfault workaround (`FCL_GUARD_ABS_Q`) is untouched and independent.
- Not now: step shortening and particle-filter-style redraws (Todoist, Learned IK > Coding).
- **Rejection-sampled starts: measured, not adopted** (Tommy, 2026-12-30, after the smoke numbers: "it's
  simpler to not include the rejection sampling rule, and it opens us up to weird arguments about the
  initial guess distribution"). Starts stay as they are for every method; the rule above stands, and its
  small extra cost where much of the swarm is isolated is accepted. Numbers: `docs/notes-mobile-base.md`,
  "Rejection-sampling the starts" (branch `runaway-rule`).
- Build: Todoist "Build AL-SVGD's runaway rule..." (the unified-guard task).

Evidence: `docs/notes-mobile-base.md` ("The runaway-coupling smoke"; "Why learned + AL-SVGD collapses on the soft
PCS arm"); `docs/mobile-base-full-tables.md` (C v P: 45 of 60 rows tie).

## 2. Obstacles: obstacle-free and pillars r = 12 cm

Future runs use two scenes: **no obstacles** and **pillars r = 0.12 m** (the PILLAR ladder's top rung, fixed in
advance). The sphere ladder (OBSTV) and the other pillar rungs stay as measured and are not re-run.

Why: pillars degrade every comparison on both tasks; spheres barely move pose; pillars are the only obstacles
where the proposed method itself falls short; one fixed scene per robot.

Caveats (Fable critic review, accepted):
- **Not a controlled contrast:** pillar scenes redraw targets and guesses, so the r120 grid differs from the
  obstacle-free grid. A difference between the two scenes is not purely the obstacle's effect.
- On the fixed base, learned + IPOPT is clock-bound on Panda, iiwa and screw grasp at r120 (26, 31, 35 stops),
  so those rows carry no learned-v-joint-space IPOPT verdict.
- The soft PCS arm barely notices pillars; only spheres moved its baselines.
- The mobile pillar rule is a different geometry (re-anchored, it also blocks the platform): do not pool fixed
  and mobile r120 rows.
- The choice is informed by results; it cuts against the proposed method (pillars are where it looks worst).
  Both full ladders stay reported.

## 3. Start protocol: native

Future runs use the **native** start only. **Paired** starts return as an ablation in the final rerun (learned
arms; joint space's two protocols coincide). Existing paired results stay.

## 4. Mobile base start: uniform

Mobile-base runs use the **uniform** base start (Tommy: "a simpler and more straightforward story"). Informed by
results: the facing rows hold the two rigid-arm shortfalls (mobile Panda pose r120 facing, P 474 v B 480; mobile
screw pose r120 facing, P 426, clock-bound). Facing results stay as measured.

## 5. Arms: the 2x3

{learned, joint space} x {IPOPT, SNOPT, AL-SVGD}. C is gone (decision 1); the analytic arm is not run. SNOPT has
never run on the mobile base or with pillars, so those rows are new runs.

## 6. Robots, tasks, bases

All five robots (Panda, iiwa, screw7_p050, soft12, cusp7). **Fixed-base pose** and **mobile-base grasp** only:
the classic IK problem and the hard one, the pairing where every comparison discriminates. Fixed grasp and mobile
pose stay as measured.

**The standard matrix:** 5 robots x {fixed pose, mobile grasp (uniform)} x {none, r120} = 20 rows, x the six
arms, native start.

## 7. What runs, in order

1. Build the runaway rule and run its checks (unified-guard task).
2. **Interim:** soft PCS mobile grasp (uniform, none and r120) under the new rule, learned + AL-SVGD, against
   the existing arms. If it does not look good, back to the drawing board.
3. **Final unified rerun:** the standard matrix under the new pin, plus the paired ablation, on SuperCloud V100s
   at one solve per GPU. **Chained to the interim with a Slurm dependency, no pass condition** (Tommy: "Worst
   case, some wasted compute. I'd rather that than set a hard pass condition"): both are submitted together, the
   final rerun starts when the interim ends, and is cancelled by hand if the interim looks bad. Rough size
   400-500 solve-hours, an estimate for capacity planning, not a limit (Tommy sets no compute limits); the
   session sizes it properly and reports it before submitting the pair.
   SuperCloud maintenance is 2027-01-11/12.

## Still open

- Learned FK: sample count, margins and contact depth, until a real arm exists.
- Everything about paper content and presentation.
