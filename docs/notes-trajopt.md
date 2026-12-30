# Learned IK as a change of variables for trajectory optimization: design notes

From a discussion with Tommy on 2026-12-30. **Nothing is built.** This is future work, after optimization IK is wrapped up. Notes for whoever
starts it, not paper text.

## The idea

Tommy's constrained-planning recipe with a learned chart in place of the analytic one. Decision variables are spline control points of
`(X(s), z(s), q_c(s))`: pose, latent, correction. The configuration is `q(s) = IK_hat(X(s), z(s)) + q_c(s)`; cost, collision and joint limits
live in configuration space; gradients go through the network. Start and goal are **fixed configurations** (motion planning). Solver: AL-SVGD.

## Settled with Tommy

| point | decision |
| --- | --- |
| initial guess | ONE RRT path, planned in the latent space (prior work does this), rejecting edges with a latent jump |
| several RRT paths | **no**: too slow, and "we care more about local optimality than global optimality" |
| latent jumps | not a major concern given that RRT. Keep a bound on the configuration-space step as a helper constraint, on **points along the curve**, not on the control points (a spline's control points are usually not on the path) |
| other particles | the RRT path plus smooth noise (below); he found all five parts sensible |
| number of particles | may go below 64 |

**The other particles:**
1. STOMP's noise on the control points: `N(0, (A^T A)^-1)`, A the second-difference matrix, per channel. Smooth, and zero at both fixed ends.
2. Noise only pose and latent; corrections start at zero. The chart keeps the path near the constraint, so Power's tangent-space projection is not needed.
3. Size the noise in JOINT space through the network's Jacobian, so it shrinks where the network is steep. Mix small and large noise over the swarm.
4. Check each particle for jumps and halve its noise until it passes; at worst it becomes the RRT path. Nothing is thrown away, so this is not the
   rejection sampling Tommy dropped for IK on the same day (`docs/decision-log.md`, "Rejection-sampled starts").
5. A runaway is redrawn as a copy of a healthy particle plus fresh smooth noise, not from the native draw, which is hopeless here.

Particle 0 is the RRT path itself, and every compared solver should start from that same path.

## The kernel

- **Problem.** In hundreds of dimensions all pairwise distances are nearly equal, and the median bandwidth then gives every pair a similarity near 1/N
  (`h = med^2 / log N`). Repulsion fades against the gradient, roughly as 1/dimension, and each particle blends in everyone's gradient equally.
- **Fix** (Power and Berenson; the same idea in Stein MPC). Average ordinary kernels over short sliding windows of the path, each with its own median
  bandwidth. Power's window is 3 time steps. For us: average the current pose x latent kernel over windows of control points.
- **Test whether it matters.** In IK the kernel did not change the learned arm's success; it stopped the swarm in fewer steps, and the spread of solutions
  came from the starting draws (`docs/svgd-solver.md`, R1K and the kernel-space screen). The ablation to beat: independent particles, keep the best.

## Size

- 10 to 20 control points x (6 pose + 7 latent + 7 correction) is 200 to 400 variables. Power has about 200 with 4 to 8 particles, Stein MPC 448 with 4.
- With 100 checked points along the curve, one particle needs about 100 network evaluations per step against 1 in IK:
  8 particles are 12 times today's batch of 64. This argues for fewer particles.
- A sampling warm-up is probably not needed: CEM changed nothing in IK, and cuRobo's helps weak seeds, not planner seeds.

## Open

- The pose constraint returns with the correction, so it holds only where it is imposed. The analytic chart holds it everywhere: how dense must the samples be?
- How to parametrize `q_c(s)`: a free correction at every knot gives the optimizer more variables than joint-space trajectory optimization. The comparison that
  matters is joint-space trajectory optimization from the same RRT path.
- Cost: path length or energy in configuration space needs `IK_hat` at the samples; a metric pulled back into the chart needs second derivatives of the network.
- Speed. The earlier IKFlow bimanual RRT / PRM in this repository (Feb to Jun 2026, last at b072dc9) was set aside: planning was too slow, and so was
  finding singularities.

## Our own evidence

- Fibre probe (branch `fibre-topology`, `docs/notes-fibre.md`): moving along straight latent lines, the CONFIGURATION jumps on 5% of lines on the soft PCS arm and
  60 to 89% on the rigid arms; the soft arm's in-limit solutions are one connected set in 92 of 96 cases. The soft arm is the friendliest first robot.
- The chart runs away outside its reach (`|q|` up to 1e16), so poses along the path must stay reachable.

## The recipe

Minimal coordinates, one IK branch fixed for the whole plan, cost and constraints in configuration space, a bidirectional RRT plus shortcutting as the
start, TOPP-RA for timing. The analytic-chart version is "Constrained Bimanual Planning with Analytic Inverse Kinematics" (ICRA 2024); it does not state
the spline, the number of knots or the collision samples, so read the code for those. Where the code and the equations are on Tommy's laptop: memory note
`learned-ik-trajopt-design`.

## Literature

Read by a subagent on 2026-12-30: F = full text, P = part of it, A = abstract. Check anything before citing it.

**Nobody was found who optimizes a trajectory through a learned IK chart with a correction inside the optimizer.** That rests on about eight searches,
without the forward citations of IKFlow or CppFlow and without anything paywalled. No more searching is wanted (Tommy).

| paper | what matters here |
| --- | --- |
| CppFlow, arXiv 2309.09102 (F) | IKFlow proposes joint paths with each latent held fixed, dynamic programming stitches them, then Levenberg-Marquardt in JOINT space |
| MC-MPPI, 2605.24813 (F) | MPPI in a VAE latent of one constraint, correction by a separate QP; without it the two-arm grasp broke after 3.4 s. Noise constant in time converged about 7x faster than per-step noise |
| Rogel Garcia, Kyaw, Kelly, 2606.26408 (P) | straight latent lines stay within mm of known IK manifolds but switch sharply between branches |
| LOInK, 2609.21275 (P) | bi-Lipschitz learned IK, so output speed is bounded; assumes one connected solution set |
| Hung et al., 2210.11779 (F); Wang et al., 2612.30861 (F) | gradients through a decoder; both need a penalty that keeps the latent near the prior |
| Zhang et al., 2512.24272 (F); Jeon et al., 2603.25298 (F) | latent RRT with waypoints pushed off obstacles by a learned distance gradient; choosing start and goal in one component |
| Power and Berenson (CSVTO), 2308.12110 (F) | particles from a random control prior, rolled out; between control steps, resampled copies plus noise projected on the constraint tangent space; windowed kernel; no ablation of either |
| Stein MPC, 2011.07641 (F); Lambert and Boots, 2107.05146 (F); Tabor and Hermans, 2506.00589 (F) | prior correlated in time; Gaussian-process prior; starting distribution not stated |
| Path signatures, 2308.04071 (F) | uniform random spline knots, but only 2 or 3 of them |
| STOMP, ICRA 2011 (F, sections III and IV) | the noise above, 5 samples per iteration around one straight line; 210 of 210 problems unconstrained, 196 of 210 with an upright gripper |
| cuRobo, 2310.17274 (P) | one planner seed 90% success against 86% for 128 simpler seeds, 12 planner seeds 96% (READ OFF A CHART); planner seeds roughly double planning time |

**The "latent jump"** (Park, Jeon, Park, IEEE/ASME T-Mech 2024, doi 10.1109/TMECH.2024.3399594). Closed access, so known only from the abstract and
the released code (github.com/psh117/ljcmp), not run. The abstract: it "mitigates topological problems". In the code, when a decoded path fails, the planner keeps the last good
configuration, takes one projected step in configuration space toward a verified configuration of the other tree, encodes the result and resumes in latent space. Any failure
triggers it, collisions included, and nothing guarantees the two sides connect.

CoMPNetX and C-NTFields plan in configuration space, not in a network's latent space (CoMPNet not checked).
