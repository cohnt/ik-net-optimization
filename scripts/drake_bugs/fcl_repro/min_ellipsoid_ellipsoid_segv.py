"""Two ellipsoids at the SAME centre ~1e14 m from the origin (overlapping, different orientations):
SIGSEGV in FCL's EPA on Drake 1.59.0 and a post-1.58 master build (FCL ae86ecd); returns on 1.58.0.
Pure pydrake, no assets.  python min_ellipsoid_ellipsoid_segv.py"""
import numpy as np
from pydrake.geometry import (SceneGraph, GeometryFrame, GeometryInstance, ProximityProperties,
                              FramePoseVector, Box, Ellipsoid)
from pydrake.math import RigidTransform, RotationMatrix
shapes = [Ellipsoid(0.05, 0.08, 0.03), Ellipsoid(0.05, 0.08, 0.03)]
poses = [(np.array([43153267287168.49, 88179500725778.06, -33953729409742.08]), np.array([[0.26105178955343883, -0.812270902751355, 0.5216013264117012], [-0.9003752634059274, -0.010032060117285635, 0.4349985549591056], [-0.34810393306834947, -0.5831940828860509, -0.7339675152682468]])), (np.array([43153267287168.49, 88179500725778.06, -33953729409742.08]), np.array([[-0.3685374751957531, -0.385516006002137, -0.84590634144242], [-0.3926302805424446, 0.8893608341862076, -0.2342621809357503], [0.842627789820334, 0.2457940514572582, -0.47912805395919555]]))]
sg = SceneGraph(); src = sg.RegisterSource("s"); fpv = FramePoseVector(); ids = []
for k, (shape, (p, R)) in enumerate(zip(shapes, poses)):
    f = sg.RegisterFrame(src, GeometryFrame(f"f{k}"))
    gi = GeometryInstance(RigidTransform(), shape, f"g{k}"); gi.set_proximity_properties(ProximityProperties())
    ids.append(sg.RegisterGeometry(src, f, gi))
    fpv.set_value(f, RigidTransform(RotationMatrix(R), p))
ctx = sg.CreateDefaultContext(); sg.get_source_pose_port(src).FixValue(ctx, fpv)
qo = sg.get_query_output_port().Eval(ctx)
print("calling", flush=True)
print(qo.ComputeSignedDistancePairwiseClosestPoints(0.101))
print("returned normally")
