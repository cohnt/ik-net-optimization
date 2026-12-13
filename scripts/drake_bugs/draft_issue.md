# DRAFT, not filed. Target: flexible-collision-library/fcl (primary). Short companion for RobotLocomotion/drake at the bottom.

## FCL issue

**Title:** Null-pointer dereference (SIGSEGV) in EPA polytope expansion (`gjk_libccd-inl.h`) for convex/ellipsoid/sphere pairs far from the origin

**Versions:** FCL ae86ecd (master incl. #670 "Make EPA polytope expansion deterministic"); the FCL 708d2e1 bundled in Drake 1.58.0 and the FCL in Drake 1.59.0 also crash (reached through Drake's `ComputeSignedDistancePairwiseClosestPoints`, which falls back to `fcl::distance` for sphere/convex, sphere/ellipsoid, convex/convex, ellipsoid/*). Linux x86_64, Ubuntu 24.04, single thread.

**What happens:** `fcl::distance` with signed distance enabled on two shapes whose centers are ~1e11-1e14 m from the origin and near contact (overlapping to ~1e-2 m apart) sometimes segfaults, sometimes throws (`ClassifyInternalEdge(): An edge is being classified as internal that has already been classified as border`, or `Error with configuration`), sometimes returns. Inputs that large come from optimisers that let a joint variable run away (we hit joint values of 1e22-1e37 rad on a screw-joint arm); the coordinates are finite doubles, so no NaN/inf check helps.

**Repro (pure pydrake, no assets; crashes Drake 1.59.0 wheel and a Drake master build, passes 1.58.0 wheel):**
`min_ellipsoid_ellipsoid_segv.py` (two Ellipsoid(0.05,0.08,0.03) at the same centre ~1e14 m from the origin, overlapping with different orientations, poses hard-coded; calls `QueryObject.ComputeSignedDistancePairwiseClosestPoints(0.101)`). Full set with per-version results: `run_all.py` / README table (sphere vs convex mesh: 1.58.0, 1.59.0 and master all crash on some pose; an 80-vertex inline convex hull reproduces on 1.59.0 and master).

**Observed:** `Segmentation fault` (rc 139). gdb on the sphere-vs-finger-mesh case: SIGSEGV at `mov 0x38(%rsi),%r9` with `rsi == 0`; 0x38 is `offsetof(ccd_pt_face_t, edge[0])`. The frame sits ~10 frames below Drake's `ComputeSignedDistancePairwiseClosestPoints` -> `fcl::distance` -> EPA (symbols stripped in the Drake build; to be symbolised, see below). Ellipsoid case: same call chain, different faulting instruction one function away.

**Expected:** a thrown `FailedAtThisConfiguration` (as for the other degenerate polytope cases) or a result, never a crash.

**Suspected cause (read from source, not yet confirmed with a symbolised trace):** in `ComputeVisiblePatchRecursive` (include/fcl/narrowphase/detail/convexity_based_algorithm/gjk_libccd-inl.h, ~l.1326-1327)
```
ccd_pt_face_t* g = edge->faces[0] == &f ? edge->faces[1] : edge->faces[0];
assert(g != nullptr);
```
the `assert` is compiled out in release builds. If the polytope has become degenerate, `g` can be null and `isOutsidePolytopeFace(&polytope, g, ...)` (l.1188-1195, `f->edge[0]->vertex[0]`) dereferences it; the fault offset matches `g->edge[0]`. A cheap hardening would be to throw `FCL_THROW_FAILED_AT_THIS_CONFIGURATION` when `g == nullptr` (and for other half-built polytope invariants), as is already done for the border/internal classification conflicts. Whether magnitudes ~1e13 also warrant a conditioning guard (relative tolerances are meaningless once `|p| * eps` exceeds the shape size) is a separate design question.

**To confirm:** build FCL ae86ecd (or Drake with `-c dbg`) with `-g -O1 -fsanitize=address,undefined` and run `fcl::distance` on the case; the ASan report names the function and null source. This is a cluster job, not done on the laptop.

## Drake companion (separate, smaller)

**Title:** `BoxBoxGradient()` aborts with "Unreachable code was reached" for two boxes far from the origin (1.58.0; fixed or not hit in 1.59.0)

Repro `min_box_box_abort.py` (two Box(0.1,0.2,0.3), coincident origins at ~1e13-1e14 m): `ComputeSignedDistancePairwiseClosestPoints` -> `distance_to_shape_touching.cc:228` `DRAKE_UNREACHABLE`, rc 134 on 1.58.0 and master of 2026-10-27, passes on 1.59.0. Probably already fixed; only worth filing if 1.59.0 passes by accident (try other poses with `run_all.py`; 64/64 recorded abort cases pass on 1.59.0).

Also worth raising on the Drake side: SceneGraph could reject or clamp poses with |p| beyond a stated limit, since FCL's behaviour there is undefined.
