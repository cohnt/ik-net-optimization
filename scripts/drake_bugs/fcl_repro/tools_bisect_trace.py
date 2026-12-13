"""usage: bisect_trace.py TRACE.npz OUT.json  -- per-row then per-pair bisect, children forked sequentially."""
import sys, os, json, numpy as np
MB="/home/tommy/Documents/programming/work/rlg/analytic-and-optimization-ik/learned-ik-mobile-base"
sys.path.insert(0, MB)
import pydrake; print("drake", pydrake.__file__, flush=True)
from pydrake.common import Parallelism
from pydrake.geometry import *
from pydrake.math import RigidTransform
from src.svgd.collision_backend import ClearanceEvaluator, scene_spec_from_trace
tr,outp=sys.argv[1],sys.argv[2]
with np.load(tr, allow_pickle=False) as z:
    Q=np.array(z["Q"]); infl=float(z["influence"]); spec=scene_spec_from_trace(z["spec_json"], z["repo_root"])
ev=ClearanceEvaluator.from_spec(spec, parallelism=Parallelism(1))
m=ev.model; plant=m.plant(); sg=m.scene_graph(); insp=sg.model_inspector()
def child(fn):
    pid=os.fork()
    if pid==0:
        try: fn(); os._exit(0)
        except Exception as e: os._exit(3)
    _,st=os.waitpid(pid,0)
    return "SIGSEGV" if os.WIFSIGNALED(st) else ("raise" if os.WEXITSTATUS(st)==3 else "ok")
def desc(s):
    t=type(s).__name__
    d={"type":t}
    if t=="Sphere": d["radius"]=s.radius()
    elif t=="Box": d["size"]=[float(x) for x in s.size()]
    elif t=="Cylinder": d.update(radius=s.radius(),length=s.length())
    elif t=="Capsule": d.update(radius=s.radius(),length=s.length())
    elif t in("Mesh","Convex"): d.update(file=s.source().description(),scale=[float(x) for x in s.scale3()])
    return d
cands=sorted(insp.GetCollisionCandidates())
res={"trace":tr,"rows":[],"cases":[]}
rowres={}
for i,q in enumerate(Q):
    rowres[i]=child(lambda: ev.checker.CalcRobotClearances([np.ascontiguousarray(q)],infl,Parallelism(1)))
res["rows"]=rowres
print({k:v for k,v in rowres.items() if v!="ok"},flush=True)
for i,r in rowres.items():
    if r=="ok": continue
    pctx=plant.CreateDefaultContext(); plant.SetPositions(pctx,Q[i])
    poses={}
    for a,b in cands:
        for g in (a,b):
            if g not in poses:
                fid=insp.GetFrameId(g); poses[g]=plant.EvalBodyPoseInWorld(pctx,plant.GetBodyFromFrameId(fid))@insp.GetPoseInFrame(g)
    def test(a,b):
        sg2=SceneGraph(); src=sg2.RegisterSource("s"); fr=[]
        for k,g in enumerate((a,b)):
            f=sg2.RegisterFrame(src,GeometryFrame(f"f{k}")); gi=GeometryInstance(RigidTransform(),insp.GetShape(g).Clone(),f"g{k}")
            gi.set_proximity_properties(ProximityProperties()); sg2.RegisterGeometry(src,f,gi); fr.append(f)
        c=sg2.CreateDefaultContext(); fpv=FramePoseVector()
        for f,g in zip(fr,(a,b)): fpv.set_value(f,poses[g])
        sg2.get_source_pose_port(src).FixValue(c,fpv)
        sg2.get_query_output_port().Eval(c).ComputeSignedDistancePairwiseClosestPoints(infl)
    for k,(a,b) in enumerate(cands):
        o=child(lambda: test(a,b))
        if o!="ok":
            case={"row":i,"result":o,"A":insp.GetName(a),"B":insp.GetName(b),"shapeA":desc(insp.GetShape(a)),"shapeB":desc(insp.GetShape(b)),
                  "pA":[float(x) for x in poses[a].translation()],"RA":poses[a].rotation().matrix().tolist(),
                  "pB":[float(x) for x in poses[b].translation()],"RB":poses[b].rotation().matrix().tolist(),"max_distance":infl}
            res["cases"].append(case); print(o,i,case["A"],case["B"],flush=True)
json.dump(res,open(outp,"w"))
