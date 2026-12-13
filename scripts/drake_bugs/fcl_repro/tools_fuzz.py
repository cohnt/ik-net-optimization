"""Pure-pydrake fuzzer: two shapes far from origin, near contact. Supervisor forks short slices;
a slice killed by a signal records its last input as a crash case."""
import sys, os, json, time, signal, faulthandler
import numpy as np
from pydrake.geometry import *
from pydrake.math import RigidTransform, RotationMatrix
MESH=os.path.join(os.path.dirname(os.path.abspath(__file__)),"meshes")
def shape(n):
    if n.startswith("file:"): return Mesh(n[5:],1.0)
    return {"sphere":lambda:Sphere(0.055),"box":lambda:Box(0.1,0.2,0.3),"cyl":lambda:Cylinder(0.04,0.1),
     "capsule":lambda:Capsule(0.03,0.1),"ellipsoid":lambda:Ellipsoid(0.05,0.08,0.03),"halfspace":lambda:HalfSpace(),
     "convex_finray":lambda:Convex(MESH+"/finray_finger.obj",1.0),"mesh_finray":lambda:Mesh(MESH+"/finray_finger.obj",1.0),
     "mesh_wsgbody":lambda:Mesh(MESH+"/wsg_body.obj",1.0),"mesh_panda5":lambda:Mesh(MESH+"/panda_link5.obj",1.0),
     "mesh_pandafinger":lambda:Mesh(MESH+"/panda_finger.obj",1.0)}[n]()
def rrot(rng):
    return RotationMatrix(RigidTransform.Identity().rotation().ToQuaternion() if False else __import__("pydrake.math",fromlist=["RollPitchYaw"]).RollPitchYaw(*rng.uniform(-np.pi,np.pi,3)).ToRotationMatrix())
def build(na,nb):
    sg=SceneGraph(); src=sg.RegisterSource("s"); fr=[]; gid=[]
    for k,n in enumerate((na,nb)):
        f=sg.RegisterFrame(src,GeometryFrame(f"f{k}"))
        gi=GeometryInstance(RigidTransform(),shape(n),f"g{k}"); gi.set_proximity_properties(ProximityProperties())
        gid.append(sg.RegisterGeometry(src,f,gi)); fr.append(f)
    return sg,src,fr,gid
def sample(rng):
    M=10**rng.uniform(9,15); u=rng.normal(size=3); u/=np.linalg.norm(u); pA=M*u
    d=10**rng.uniform(-6,-0.5) if rng.random()<0.9 else 0.0
    v=rng.normal(size=3); v/=np.linalg.norm(v); pB=pA+d*v
    return pA,pB,rrot(rng),rrot(rng)
def slice_run(na,nb,seed,secs,logf):
    faulthandler.disable()
    rng=np.random.default_rng(seed); sg,src,fr,gid=build(na,nb); ctx=sg.CreateDefaultContext()
    counts={}; t0=time.time(); n=0
    while time.time()-t0<secs:
        pA,pB,RA,RB=sample(rng)
        fpv=FramePoseVector(); fpv.set_value(fr[0],RigidTransform(RA,pA)); fpv.set_value(fr[1],RigidTransform(RB,pB))
        sg.get_source_pose_port(src).FixValue(ctx,fpv)
        qo=sg.get_query_output_port().Eval(ctx)
        rec={"na":na,"nb":nb,"pA":pA.tolist(),"pB":pB.tolist(),"RA":RA.matrix().tolist(),"RB":RB.matrix().tolist()}
        for qn,fn in (("pairwise",lambda:qo.ComputeSignedDistancePairwiseClosestPoints(0.101)),
                      ("pairwise_inf",lambda:qo.ComputeSignedDistancePairwiseClosestPoints()),
                      ("pair",lambda:qo.ComputeSignedDistancePairClosestPoints(gid[0],gid[1])),
                      ("penetration",lambda:qo.ComputePointPairPenetration()),
                      ("hascoll",lambda:qo.HasCollisions())):
            rec["q"]=qn; open(logf,"w").write(json.dumps(rec))
            try: fn(); r="ok"
            except Exception as e:
                m=str(e); r="raise:"+("ClassifyInternalEdge" if "ClassifyInternalEdge" in m else m.splitlines()[0][:80])
            counts[(qn,r)]=counts.get((qn,r),0)+1
        n+=1
    os.write(1,(json.dumps({"counts":{f"{k[0]}|{k[1]}":v for k,v in counts.items()},"n":n})+"\n").encode())
    os._exit(0)
if __name__=="__main__":
    na,nb,total,seed0,out=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
    tot={}; crashes=[]; t0=time.time(); s=seed0
    while time.time()-t0<total:
        r,w=os.pipe(); pid=os.fork()
        if pid==0:
            os.close(r); os.dup2(w,1); slice_run(na,nb,s,min(5,total),f"{out}.last.json")
        os.close(w); data=b""
        while True:
            c=os.read(r,65536)
            if not c: break
            data+=c
        os.close(r); _,st=os.waitpid(pid,0)
        if os.WIFSIGNALED(st):
            rec=json.load(open(f"{out}.last.json")); rec["sig"]=os.WTERMSIG(st); crashes.append(rec)
        else:
            try:
                for k,v in json.loads(data)["counts"].items(): tot[k]=tot.get(k,0)+v
            except Exception: pass
        s+=1000
    json.dump({"pair":[na,nb],"counts":tot,"crashes":crashes},open(out,"w"))
    print(na,nb,"crashes",len(crashes),{k:v for k,v in tot.items() if "|ok" not in k},flush=True)
