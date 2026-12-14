"""Learn an energetic sheaf for two-channel molecular contact response.

Actual water geometry, independent quadratic contact model, not electronic
structure or a calibrated force field. Train/holdout geometries disjoint.
The full rank-two reference includes all edges. Reduced candidates choose
support, stalk dimension and latent rank; reference audit uses vertex
responses in common two-channel physical coordinates.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from perc_cpu import isolate
isolate()
from tope.quantum.perc import (AdaptiveComplex,Representation,EnergeticSheafModel,
    fit_energetic_sheaf,PERCSolver)

EDGES=((0,1),(0,2),(1,2))
def geometry(angle):
    a=np.deg2rad(angle)
    return np.array([[0.,0.,0.],[.9572,0.,0.],[.9572*np.cos(a),.9572*np.sin(a),0.]])
def chart(edges,rank,dim):
    res=Representation(AdaptiveComplex.build(3,edges),2,rank,0,"float64","rhf")
    return res,{s:dim for s in res.complex.closure}
def features(R,dims,feedback):
    return {c:[len(c)/2.,float(np.linalg.norm(R[c[0]]-R[c[-1]])),float(np.linalg.norm(feedback.get(c,np.zeros(dims[c]))))] for c in dims}
def source(dims):
    return {c:np.array([.15*(c[0]+1),-.1])[:d] if len(c)==1 else np.zeros(d) for c,d in dims.items()}

def reference(R):
    r,d=chart(EDGES,2,2);cells=sorted(d,key=lambda c:(len(c),c));i={c:k for k,c in enumerate(cells)}
    G={c:np.diag([1.0,1.5]) for c in cells}
    W={c:float(1/(1+np.linalg.norm(R[c[0]]-R[c[-1]]))) for c in cells}
    maps={};K=np.kron(np.eye(len(cells)),np.diag([1.,1.5]))
    for c in EDGES:
        for a in c:
            f=(a,);maps[f,c]=np.eye(2)
            # Independent direct block assembly (no PERC stiffness call).
            u,v=i[f],i[c]
            for j in range(2):
                K[2*u+j,2*u+j]+=W[c];K[2*v+j,2*v+j]+=W[c]
                K[2*u+j,2*v+j]-=W[c];K[2*v+j,2*u+j]-=W[c]
    b=source(d);B=np.concatenate([b[c] for c in cells]);x=np.linalg.solve(K,B)
    return dict(resolution=r,stalk_dims=d,latent_rank=2,sources=b,maps=maps,metrics=G,weights=W,
                stalks={c:x[2*j:2*j+2] for c,j in i.items()},energy=float(-.5*B@x))

def run(steps):
    torch.manual_seed(42);torch.set_num_threads(1)
    model=EnergeticSheafModel(3,2,width=16,metric_floor=.2)
    rows=[]
    for angle in (90.,100.,110.,120.):
        R=geometry(angle);ref=reference(R)
        for feedback in ({},ref["stalks"]):
            rows.append(dict(group=angle,features=features(R,ref["stalk_dims"],feedback),**ref))
    start=time.perf_counter()
    fit=fit_energetic_sheaf(model,rows,steps=steps,lr=.015,loss_weights={"maps":1.,"metrics":2.,"weights":1.,"stalks":2.,"energy":2.})
    training_seconds=time.perf_counter()-start;out=[]
    for angle in (95.,104.5,115.):
        R=geometry(angle);truth=reference(R)
        low,dl=chart(EDGES[:2],1,1);medium,dm=chart(EDGES,1,2);full,df=chart(EDGES,2,2)
        def audit(rep,state):
            v=[]
            for c in ((0,),(1,),(2,)):
                x=state["stalks"][c];v.append(np.linalg.norm(np.pad(x,(0,2-len(x)))-truth["stalks"][c])**2)
            return dict(stalk_error=float(np.sqrt(sum(v))),energy=abs(state["energy"]-truth["energy"]),
                betti_error=abs(rep.chain.betti()[1]-1))
        result=PERCSolver().solve_energetic_sheaf(low,lambda current,state:[(low,dl,1),(medium,dm,1),(full,df,2)],model,
            lambda res,dims,ctx:features(R,dims,ctx),lambda rep:source(rep.stalk_dims),audit,
            {"stalk_error":.035,"energy":.02,"betti_error":0.,"chain_defect":1e-9},
            max_iterations=30,state_tol=1e-6,representation_tol=1e-6,feedback=.6)
        rep=result.representation
        out.append(dict(angle=angle,converged=result.converged,reason=result.reason,iterations=len(result.history),
            latent_rank=rep.latent_rank,stalk_dims=sorted(set(rep.stalk_dims.values())),active_cells=len(rep.complex.active),
            errors=audit(rep,result.state),residual=result.state["residual"],chain_defect=rep.sheaf().max_defect))
    return dict(scope="two-channel harmonic contact model on water geometry; not quantum or calibrated mechanical response",
        training_groups=fit["training_groups"],loss_initial=fit["loss"][0],loss_final=fit["loss"][-1],training_seconds=training_seconds,heldout=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=180);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    data=run(a.steps);s=json.dumps(data,indent=2,allow_nan=False);print(s);a.output.write_text(s+"\n")
