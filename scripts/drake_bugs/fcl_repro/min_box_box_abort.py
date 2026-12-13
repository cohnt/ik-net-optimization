"""Two boxes ~1e13 m from the origin, coincident origins: DRAKE abort in BoxBoxGradient (distance_to_shape_touching.cc:228) on dev build and 1.58.0; 1.59.0 passes.
Pure pydrake, no assets.  python min_box_box_abort.py"""
import numpy as np
from pydrake.geometry import (SceneGraph, GeometryFrame, GeometryInstance, ProximityProperties,
                              FramePoseVector, Box, Ellipsoid)
from pydrake.math import RigidTransform, RotationMatrix
shapes = [Box(0.1, 0.2, 0.3), Box(0.1, 0.2, 0.3)]
poses = [(np.array([-56335201931918.2, -29585985337960.918, -58105216659088.89]), np.array([[-0.028413908858623355, 0.655082003842073, -0.7550233228355453], [-0.14274713800734606, 0.7449276736489017, 0.651694725790187], [0.9893512542944924, 0.12629461300581848, 0.07234477418324699]])), (np.array([-56335201931918.2, -29585985337960.918, -58105216659088.89]), np.array([[0.4499686151139541, -0.21695944216958724, -0.8662891237144167], [-0.7296216514558327, 0.4700425283287175, -0.4967013864377774], [0.5149567857007943, 0.8555633360633265, 0.053206079022024094]]))]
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
