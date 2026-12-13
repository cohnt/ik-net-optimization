"""Minimal repro of an FCL segfault: Drake's ComputeSignedDistancePairwiseClosestPoints on a sphere
and a convex mesh (the wsg finray finger) ~1e12 m from the origin, ~1e-4 m apart. SIGSEGV (rc 139),
deterministic, single-threaded, no MultibodyPlant. Found 2026-12-13 by perturbing a screw-arm AL-SVGD
runaway (forearm_sphere4 v finray::collision); the crash is inside libdrake's bundled FCL narrowphase
(stripped, so frame names are unrecovered), called from ProximityEngine.
  - crashes: Drake 1.59.0 (pip wheel) and the laptop's post-1.58 dev build (FCL ae86ecd);
  - returns: Drake 1.58.0 on THIS input (1.58.0 crashes on others: the FULLB screw items);
  - scaling both translations by 0.1, 1e-3, 1e-6, 10 or 100 makes it return (a precision corner).
Why the project guards against it: src/svgd/collision_backend.py, FCL_GUARD_ABS_Q.
Usage: python scripts/drake_bugs/fcl_sphere_mesh_segv.py [path/to/mesh.obj]
"""
import sys, faulthandler
import numpy as np
from pydrake.geometry import (SceneGraph, GeometryFrame, GeometryInstance, ProximityProperties,
                              Sphere, Mesh, FramePoseVector)
from pydrake.math import RigidTransform, RotationMatrix

faulthandler.enable()
import os
mesh_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))),
    "models", "wsg_finray", "meshes", "one_piece_wide_grasp_finray_finger.obj")
poses = {
    "sphere": (np.array([482987365046.624, -513154846684.419, -1288966741455.616]), np.array([[-0.09257042861204988, -0.8815880489355873, 0.4628533544444996], [-0.1531828269996208, -0.44670628718982064, -0.8814695198913512], [0.983852497714462, -0.15249919658486621, -0.09369235711617403]])),
    "mesh": (np.array([482987365046.64655, -513154846684.3583, -1288966741455.607]), np.array([[0.8828097626389296, -0.01193644990404808, 0.4695790073598743], [0.46810838272075816, -0.060656340531416525, -0.8815868365509394], [0.039005961287383595, 0.9980873356159897, -0.04796045732707448]])),
}
sg = SceneGraph()
src = sg.RegisterSource("s")
fpv = FramePoseVector()
for name, shape in (("sphere", Sphere(0.055)), ("mesh", Mesh(mesh_path, 1.0))):
    f = sg.RegisterFrame(src, GeometryFrame(name))
    gi = GeometryInstance(RigidTransform(), shape, name)
    gi.set_proximity_properties(ProximityProperties())
    sg.RegisterGeometry(src, f, gi)
    p, R = poses[name]
    fpv.set_value(f, RigidTransform(RotationMatrix(R), p))
ctx = sg.CreateDefaultContext()
sg.get_source_pose_port(src).FixValue(ctx, fpv)
qo = sg.get_query_output_port().Eval(ctx)
print("calling", flush=True)
print(qo.ComputeSignedDistancePairwiseClosestPoints(0.101))
