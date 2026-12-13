<!-- DRAFT, not filed. Target: RobotLocomotion/drake, bug form. Tommy files.
     Before filing: run the inline script below once in a clean 1.59.0 venv (it is a tidied copy of
     fcl_repro/min_ellipsoid_ellipsoid_segv.py, not yet run in this form); make the gist (drop the
     results_*.txt local paths); check ae86ecd is still FCL master. -->

**Title:** QueryObject::ComputeSignedDistancePairwiseClosestPoints segfaults for convex shapes far from the origin

### What happened?

`ComputeSignedDistancePairwiseClosestPoints` crashes the process with a segmentation fault when
two shapes that use the FCL distance fallback (ellipsoids, spheres against convex meshes, convex
against convex) are near contact about 1e11–1e14 m from the world origin. The coordinates are
large but finite, so no NaN/inf check stops them. We hit this when optimizing through an
invertible neural network, which put the robot far from the origin. The segfault crashed the
entire program, outside of any error handling we could wrap the query in.

Minimal reproduction (no assets):

```python
import numpy as np
from pydrake.geometry import (Ellipsoid, FramePoseVector, GeometryFrame, GeometryInstance,
                              ProximityProperties, SceneGraph)
from pydrake.math import RigidTransform, RotationMatrix

p = np.array([43153267287168.49, 88179500725778.06, -33953729409742.08])
R_A = np.array([[0.26105178955343883, -0.812270902751355, 0.5216013264117012],
                [-0.9003752634059274, -0.010032060117285635, 0.4349985549591056],
                [-0.34810393306834947, -0.5831940828860509, -0.7339675152682468]])
R_B = np.array([[-0.3685374751957531, -0.385516006002137, -0.84590634144242],
                [-0.3926302805424446, 0.8893608341862076, -0.2342621809357503],
                [0.842627789820334, 0.2457940514572582, -0.47912805395919555]])

scene_graph = SceneGraph()
source_id = scene_graph.RegisterSource("repro")
poses = FramePoseVector()
for name, R in (("A", R_A), ("B", R_B)):
    frame_id = scene_graph.RegisterFrame(source_id, GeometryFrame(name))
    instance = GeometryInstance(RigidTransform(), Ellipsoid(0.05, 0.08, 0.03), name)
    instance.set_proximity_properties(ProximityProperties())
    scene_graph.RegisterGeometry(source_id, frame_id, instance)
    poses.set_value(frame_id, RigidTransform(RotationMatrix(R), p))
context = scene_graph.CreateDefaultContext()
scene_graph.get_source_pose_port(source_id).FixValue(context, poses)
query_object = scene_graph.get_query_output_port().Eval(context)
print(query_object.ComputeSignedDistancePairwiseClosestPoints(max_distance=0.101))
```

(Two identical ellipsoids at the same centre, ~1e14 m from the origin, different orientations.)

Actual output:

```
Segmentation fault (core dumped)
```

Native backtrace (`gdb -batch -ex run -ex bt`, Drake 1.59.0 wheel; frames #0–#10 are unnamed in
the stripped `libdrake.so`):

```
Thread 1 "python" received signal SIGSEGV, Segmentation fault.
#0  0x00007fffbf0229e4 in ?? () from .../pydrake/lib/libdrake.so
...
#10 0x00007fffbf0b48a3 in ?? () from .../pydrake/lib/libdrake.so
#11 drake::geometry::internal::ProximityEngine<double>::Impl::ComputeSignedDistancePairwiseClosestPoints(...) const
#12 drake::geometry::internal::ProximityEngine<double>::ComputeSignedDistancePairwiseClosestPoints(...) const
#13 drake::geometry::QueryObject<double>::ComputeSignedDistancePairwiseClosestPoints(double) const
```

Expected: a result, or a thrown exception naming the pair (as the same query already does for
nearby inputs, e.g. FCL's "ClassifyInternalEdge ... already been classified as border" or "Error
with configuration"); never a crash.

The magnitude matters: scaling both translations by 0.1 or 10 makes this particular case return.
Which inputs crash is chaotic and differs between versions, but every version we tried crashes on
some input:

| Shapes (all near contact, ~1e11–1e14 m out) | 1.58.0 | 1.59.0 | master build (2026-10-27, FCL ae86ecd) |
| --- | --- | --- | --- |
| ellipsoid / ellipsoid (above) | returns | segfault | segfault |
| sphere / 80-vertex convex hull (inline OBJ via `InMemoryMesh`) | returns | segfault | segfault |
| sphere, ellipsoid or convex / a convex finger mesh | segfault | segfault | segfault |

A repro set covering all known cases (38, each run in a child process, per-version results) is in
this gist: `<gist link>`. Cylinder, capsule and box pairs never crashed in our fuzzing.

Hypothesis (read from source, not confirmed with symbols): these pairs go through
`RequiresFallback()` / `CalcDistanceFallback()` in
`geometry/proximity/distance_to_shape_callback.cc`, i.e. `fcl::distance`, and the crash is in
FCL's EPA polytope expansion. In `ComputeVisiblePatchRecursive`
([gjk_libccd-inl.h#L1326-L1327 @ ae86ecd](https://github.com/flexible-collision-library/fcl/blob/ae86ecde788086110f8a4cea54ae1949df8a21d3/include/fcl/narrowphase/detail/convexity_based_algorithm/gjk_libccd-inl.h#L1326-L1327))
the neighbouring face `g` is guarded only by an `assert`, compiled out in release builds; when
the polytope degenerates, `g` is null and `isOutsidePolytopeFace()` reads `g->edge[0]`. The
faulting instruction (`mov 0x38(%rsi),%r9`, `rsi == 0`; 0x38 = `offsetof(ccd_pt_face_t,
edge[0])`) matches. If so, the fix belongs in FCL (throw `FailedAtThisConfiguration` there, as
for the other degenerate-polytope cases). [Optional, Tommy's call: "I'm happy to open the FCL PR."] A Drake-side option is
to reject or clamp query poses beyond some documented magnitude, where FCL's tolerances are
meaningless anyway.

### Version

1.59.0 (pip wheel). Also reproduced on 1.58.0 (pip) and on a master source build
(built 2026-10-27; FCL ae86ecd).

### What operating system are you using?

Ubuntu 24.04

### What installation option are you using?

pip install drake
