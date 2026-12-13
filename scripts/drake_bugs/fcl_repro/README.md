# Segfaults / aborts in Drake proximity queries at huge translations

Run: `python run_all.py` (any pydrake; each case in its own forked child, prints PASS / RAISE / SIGSEGV / SIGABRT).
Pure pydrake + numpy. Single cases: `min_ellipsoid_ellipsoid_segv.py`, `min_box_box_abort.py` (primitives only, no assets).

Builds tested (CPU, 1 thread, one process at a time):
- **158** = `pip install drake==1.58.0` wheel (bundled FCL 708d2e1)
- **159** = `pip install drake` latest wheel at test time, 1.59.0
- **dev** = laptop build ~/opt/rlg/drake-build (Drake master of 2026-10-27, "unknown" version, FCL ae86ecd = PR #670)

Asset preference used: `primitives only` > `inline vertices` (80-vertex convex hull of the finray finger, OBJ text embedded in
cases.json, loaded via `Mesh(InMemoryMesh(mesh_file=MemoryFile(...)))`, works on all three builds) > `needs finray_finger.obj`
(`meshes/finray_finger.obj`, copied from learned-ik-mobile-base/models/wsg_finray/meshes/one_piece_wide_grasp_finray_finger.obj;
2214 vertices, 147 on the hull; not a Drake-shipped asset). Drake-shipped drake_models wsg_50 fingers (finger_with_tip/without_tip,
bubble_finger, ellipsoid_bubble_geometry .gltf) were fuzzed 45 s each on dev vs a sphere: only RAISEs (FCL "Error with
configuration" / ClassifyInternalEdge), no crash found yet.

Pose magnitudes 1e9-1e15 m (found cases ~1e11-1e14), relative offset 1e-6..0.3 m or 0, random orientations, query
ComputeSignedDistancePairwiseClosestPoints(0.101) unless noted. Shapes: sphere r=0.055, box (0.1,0.2,0.3), ellipsoid (0.05,0.08,0.03).

Case ids: `found_<build>:...` = first crash the fuzzer hit on that build; `drake158_trace*` = the 1.58.0 crashes bisected from the four
recorded SEGV2 clearance traces (row, then geometry pair); `*_hull80_inline` = same poses, finger replaced by the 80-vertex hull.

| case | shapes | query | assets | 1.58.0 | 1.59.0 | dev (FCL ae86ecd) |
|---|---|---|---|---|---|---|
| found_dev:box__box:0 | box/box | pairwise | primitives only | SIGABRT | PASS | SIGABRT |
| found_dev:convex_finray__convex_finray:0 | convex/convex | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_dev:convex_finray__mesh_finray:0 | convex/mesh | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_dev:ellipsoid__convex_finray:0 | ellipsoid/convex | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_dev:ellipsoid__mesh_finray:0 | ellipsoid/mesh | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_dev:mesh_finray__mesh_finray:0 | mesh/mesh | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_dev:sphere__convex_finray:0 | sphere/convex | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| found_dev:sphere__mesh_finray:0 | sphere/mesh | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| found_158:box__box:0 | box/box | pairwise | primitives only | SIGABRT | PASS | SIGABRT |
| found_158:convex_finray__convex_finray:0 | convex/convex | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| found_158:convex_finray__mesh_finray:0 | convex/mesh | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_158:ellipsoid__convex_finray:0 | ellipsoid/convex | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_158:ellipsoid__ellipsoid:0 | ellipsoid/ellipsoid | pair | primitives only | PASS | SIGSEGV | SIGSEGV |
| found_158:ellipsoid__mesh_finray:0 | ellipsoid/mesh | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_158:mesh_finray__mesh_finray:0 | mesh/mesh | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| found_159:convex_finray__convex_finray:0 | convex/convex | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_159:convex_finray__mesh_finray:0 | convex/mesh | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| found_159:ellipsoid__convex_finray:0 | ellipsoid/convex | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_159:ellipsoid__ellipsoid:0 | ellipsoid/ellipsoid | pairwise | primitives only | PASS | SIGSEGV | SIGSEGV |
| found_159:ellipsoid__mesh_finray:0 | ellipsoid/mesh | pairwise | needs finray_finger.obj | SIGSEGV | SIGSEGV | SIGSEGV |
| found_159:mesh_finray__mesh_finray:0 | mesh/mesh | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| found_159:sphere__convex_finray:0 | sphere/convex | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| found_159:sphere__mesh_finray:0 | sphere/mesh | pairwise | needs finray_finger.obj | PASS | SIGSEGV | SIGSEGV |
| inline_hull80_sphere | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | SIGSEGV | SIGSEGV |
| drake158_trace1_noobst_shard2_row22_upper_arm_sphere9__finray_mesh_file | sphere/mesh | pairwise | needs finray_finger.obj | SIGSEGV | RAISE | RAISE |
| drake158_trace1_noobst_shard2_row22_upper_arm_sphere9__hull80_inline | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | PASS | PASS |
| drake158_trace1_noobst_shard2_row22_forearm_sphere0__finray_mesh_file | sphere/mesh | pairwise | needs finray_finger.obj | SIGSEGV | RAISE | RAISE |
| drake158_trace1_noobst_shard2_row22_forearm_sphere0__hull80_inline | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | PASS | PASS |
| drake158_trace2_noobst_shard3_row7_upper_arm_sphere7__finray_mesh_file | sphere/mesh | pairwise | needs finray_finger.obj | SIGSEGV | PASS | PASS |
| drake158_trace2_noobst_shard3_row7_upper_arm_sphere7__hull80_inline | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | PASS | PASS |
| drake158_trace3_obst_shard2a_row22_upper_arm_sphere9__finray_mesh_file | sphere/mesh | pairwise | needs finray_finger.obj | SIGSEGV | RAISE | RAISE |
| drake158_trace3_obst_shard2a_row22_upper_arm_sphere9__hull80_inline | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | PASS | PASS |
| drake158_trace3_obst_shard2a_row22_forearm_sphere0__finray_mesh_file | sphere/mesh | pairwise | needs finray_finger.obj | SIGSEGV | RAISE | RAISE |
| drake158_trace3_obst_shard2a_row22_forearm_sphere0__hull80_inline | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | PASS | PASS |
| drake158_trace4_obst_shard2b_row22_upper_arm_sphere9__finray_mesh_file | sphere/mesh | pairwise | needs finray_finger.obj | SIGSEGV | RAISE | RAISE |
| drake158_trace4_obst_shard2b_row22_upper_arm_sphere9__hull80_inline | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | PASS | PASS |
| drake158_trace4_obst_shard2b_row22_forearm_sphere0__finray_mesh_file | sphere/mesh | pairwise | needs finray_finger.obj | SIGSEGV | RAISE | RAISE |
| drake158_trace4_obst_shard2b_row22_forearm_sphere0__hull80_inline | sphere/mesh_inline_obj | pairwise | inline vertices (80) | PASS | PASS | PASS |

Reading it: crashes are chaotic in the inputs (a pose that crashes one build passes or merely raises on another), but every
shape combination involving a Convex/Mesh or Ellipsoid crashes on all three builds with some pose. Box/box is not an FCL crash:
it is a Drake DRAKE_UNREACHABLE abort in BoxBoxGradient (distance_to_shape_touching.cc:228), present in 1.58.0 and dev, not in 1.59.0.
The 1.58-found ellipsoid/ellipsoid `pair` case does not reproduce standalone on 1.58.0 (crashed inside the multi-query fuzz loop).
The 1.58 trace cases (sphere r=0.055 v finray Mesh, upper_arm_sphere9 / forearm_sphere0 / upper_arm_sphere7) only reproduce with the
full file mesh; the 80-vertex hull passes at those exact poses.

Fuzz matrix (tools_fuzz.py, 15 s per pair per build, 11 shape types incl. HalfSpace, all pairs; queries pairwise(0.101), pairwise(inf),
pair, penetration, hascoll): crashes only for pairs containing the finray mesh/convex, ellipsoid/ellipsoid (1.58, 1.59) and box/box (abort).
Queries that crashed: only ComputeSignedDistancePairwiseClosestPoints (and once ...PairClosestPoints). ComputePointPairPenetration
and HasCollisions never crashed in the fuzz (they ran after the distance queries on each sample, so a distance crash would mask them; weak evidence). Common raise: FCL "Error with configuration"
(FCL_THROW_FAILED_AT_THIS_CONFIGURATION), also ClassifyInternalEdge.

Extra meshes in meshes/ (wsg_body, panda_link5, panda_finger; from learned-ik-mobile-base/models/{wsg_finray/meshes,panda/collision_geometries}) were only used by tools_fuzz.py; none crashed.
