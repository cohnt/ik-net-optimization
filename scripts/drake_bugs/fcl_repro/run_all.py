#!/usr/bin/env python3
"""Run every case in cases.json, each in its own child process, with whatever pydrake is importable.
   python run_all.py [--cases cases.json] [--only SUBSTR] [--summary]
Prints one line per case: PASS / RAISE (message) / SIGSEGV / SIGABRT. Pure pydrake + numpy."""
import argparse, json, os, signal, sys
import numpy as np
import pydrake
from pydrake.geometry import (SceneGraph, GeometryFrame, GeometryInstance, ProximityProperties, FramePoseVector,
                              Sphere, Box, Ellipsoid, Cylinder, Capsule, Mesh, Convex, InMemoryMesh)
from pydrake.common import MemoryFile
from pydrake.math import RigidTransform, RotationMatrix
HERE = os.path.dirname(os.path.abspath(__file__))

def make_shape(s):
    t = s["type"]
    if t == "sphere": return Sphere(s["radius"])
    if t == "box": return Box(*s["size"])
    if t == "ellipsoid": return Ellipsoid(*s["radii"])
    if t == "cylinder": return Cylinder(s["radius"], s["length"])
    if t == "capsule": return Capsule(s["radius"], s["length"])
    if t == "mesh": return Mesh(os.path.join(HERE, s["file"]), 1.0)
    if t == "convex": return Convex(os.path.join(HERE, s["file"]), 1.0)
    if t == "mesh_inline_obj": return Mesh(InMemoryMesh(mesh_file=MemoryFile(s["obj"], ".obj", "inline")), 1.0)
    raise ValueError(t)

def run_case(c):
    sg = SceneGraph(); src = sg.RegisterSource("s"); fpv = FramePoseVector(); ids = []
    for k, (s, p) in enumerate(zip(c["shapes"], c["poses"])):
        f = sg.RegisterFrame(src, GeometryFrame(f"f{k}"))
        gi = GeometryInstance(RigidTransform(), make_shape(s), f"g{k}"); gi.set_proximity_properties(ProximityProperties())
        ids.append(sg.RegisterGeometry(src, f, gi))
        fpv.set_value(f, RigidTransform(RotationMatrix(np.array(p["R"])), np.array(p["p"])))
    ctx = sg.CreateDefaultContext(); sg.get_source_pose_port(src).FixValue(ctx, fpv)
    qo = sg.get_query_output_port().Eval(ctx)
    q = c["query"]
    if q == "pairwise": qo.ComputeSignedDistancePairwiseClosestPoints(c["max_distance"])
    elif q == "pair": qo.ComputeSignedDistancePairClosestPoints(ids[0], ids[1])
    elif q == "penetration": qo.ComputePointPairPenetration()
    elif q == "hascoll": qo.HasCollisions()
    else: raise ValueError(q)

def child(c):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            run_case(c); msg = "PASS"
        except Exception as e:
            msg = "RAISE " + " ".join(str(e).split())[:140]
        os.write(w, msg.encode()); os._exit(0)
    os.close(w); data = os.read(r, 4096).decode(); os.close(r)
    _, st = os.waitpid(pid, 0)
    if os.WIFSIGNALED(st): return "SIG" + signal.Signals(os.WTERMSIG(st)).name.replace("SIG", "")
    return data

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", default=os.path.join(HERE, "cases.json")); ap.add_argument("--only", default="")
    a = ap.parse_args()
    print("pydrake:", pydrake.__file__, flush=True)
    tally = {}
    for c in json.load(open(a.cases)):
        if a.only not in c["id"]: continue
        r = child(c); tally[r.split()[0]] = tally.get(r.split()[0], 0) + 1
        print(f'{c["id"]:60s} {"/".join(s["type"] for s in c["shapes"]):22s} {c["query"]:9s} {r}', flush=True)
    print("tally:", tally)
