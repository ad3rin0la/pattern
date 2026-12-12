"""Transferability pilot with independent FCI E/F/spin/field labels.

All observables on the SAME held-out FCI geometries. Auxiliary improved
counterpoise and periodic manifest rows are adapted with explicit
reference contexts; unavailable labels remain masked.
"""
import argparse,json,math
from itertools import combinations
from pathlib import Path
from perc_cpu import isolate
isolate()
import numpy as np
import torch
from tope.quantum.perc.global_cumulants import connected_cumulant
from tope.quantum.perc.observable_training import train_observables

HA=27.211386245988
FIELD=.02

def coordinates(n,shape,d):
    i=np.arange(n,dtype=float)
    if shape=="linear":x=i*d;y=np.zeros(n)
    elif shape=="zigzag":x=i*d;y=.35*d*(i%2)
    elif shape=="bent":x=i*d;y=.09*d*i**2
    elif shape=="dimerized":
        x=np.r_[0,np.cumsum(d*(1+.18*(-1.)**i[:-1]))];y=.13*d*np.sin(i)
    else:raise ValueError("unknown family")
    R=np.column_stack((x,y,.07*d*np.cos(i*1.4) if shape in ("bent","dimerized") else np.zeros(n)))
    return R-R.mean(0)

def fci_labels(R,*,step=.003):
    from pyscf import gto,scf,ao2mo,fci
    n=len(R);ne=(n//2,n//2)
    def setup(x):
        mol=gto.M(atom=[("H",tuple(r)) for r in x],basis="sto-3g",unit="Angstrom",verbose=0)
        S=mol.intor("int1e_ovlp");s,u=np.linalg.eigh(S);X=(u*s**-.5)@u.T
        h=X.T@scf.hf.get_hcore(mol)@X;g=ao2mo.kernel(mol,X)
        dip=X.T@mol.intor_symmetric("int1e_r",comp=3)[0]@X
        nuc=mol.energy_nuc();mu=mol.atom_coords()[:,0].sum()
        return h,g,dip,nuc,mu
    def solve(a,t=0):
        h,g,dip,nuc,mu=a
        solver=fci.direct_spin1.FCI();solver.conv_tol=1e-11
        e,c=solver.kernel(h+t*FIELD*dip,g,n,ne)
        if not solver.converged:raise RuntimeError("FCI not converged")
        return (e+nuc-t*FIELD*mu)*HA,c
    a=setup(R);e,ci=solve(a)
    atom=gto.M(atom="H 0 0 0",basis="sto-3g",spin=1,verbose=0)
    atomic=float(scf.hf.get_hcore(atom)[0,0]/atom.intor("int1e_ovlp")[0,0])*HA
    F=np.zeros_like(R)
    for j in range(n):
        for k in range(3):
            dx=np.zeros_like(R);dx[j,k]=step
            F[j,k]=-(solve(setup(R+dx))[0]-solve(setup(R-dx))[0])/(2*step)
    t=np.array([-1.,-.5,0,.5,1.])
    response=np.polynomial.polynomial.polyfit(t,[solve(a,v)[0]-e for v in t],4)[1:]
    strings=fci.cistring.make_strings(range(n),ne[0])
    occ=np.array([[(int(s)>>i)&1 for i in range(n)] for s in strings])
    sz=(occ[:,None,:]-occ[None,:,:])/2;prob=np.abs(ci)**2
    def moment(s):return float(np.sum(prob*np.prod(sz[...,list(s)],axis=-1)))
    spin=[dict(sites=list(s),value=connected_cumulant(s,moment)) for k in range(2,n+1) for s in combinations(range(n),k)]
    return dict(energy=e-n*atomic,forces=F.tolist(),response=response.tolist(),spin_coefficients=spin)

def generate(frames):
    rows=[]
    for shape,split in (("linear","train"),("zigzag","train"),("bent","validation"),("dimerized","test")):
        for n in (4,6):
            family=f"fci-{shape}-{n}"
            for j,d in enumerate(np.linspace(1.,2.3,frames)):
                R=coordinates(n,shape,d);labels=fci_labels(R)
                row=dict(id=f"{family}-{j}",family=family,split=split,context="fci-sto3g-isolated-H",z=[1]*n,positions=R.tolist(),
                         groups=[[i] for i in range(n)],direction=[1,0,0],**labels)
                rows.append(row);print(json.dumps(dict(id=row["id"],energy=row["energy"])),flush=True)
    return rows

def adapt_manifest(path):
    rows=[]
    for line in path.read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line);x=r["results"];opt=r.get("options",{})
        base=dict(id="aux-"+r["id"],family="aux-"+r["family"],split=r["split"],z=r["z"],positions=r["positions"])
        if r["kind"]=="fragment":
            c=[v for v in x["coefficients"] if len(v["sites"])>=2]
            e=sum(v["energy"] for v in c)
            f=sum(np.asarray(v["forces"]) for v in c).tolist() if c and all(v.get("forces") is not None for v in c) else None
            response=None
            if c and all(v.get("response") is not None for v in c):
                # reference labels -d^jE/dF^j -> energy Taylor coefficients.
                response=(-sum(np.asarray(v["response"]) for v in c)*np.array([FIELD**j/math.factorial(j) for j in range(1,5)])).tolist()
            rows.append(dict(base,context=f"cp-{r['method']}-{opt.get('basis','6-31g')}",groups=r["fragments"],charges=r.get("fragment_charges"),
                             energy=e,forces=f,fragment_coefficients=c,response=response))
        else:
            ctx="periodic-"+r["method"]+"-"+json.dumps({k:v for k,v in opt.items() if k not in ("forces","step")},sort_keys=True)
            rows.append(dict(base,context=ctx,groups=[[i] for i in range(len(r["z"]))],cell=r["cell"],absolute=True,energy=x["energy"],forces=x.get("forces")))
    return rows

def adapt_cp_jets(path):
    rows=[]
    for j,line in enumerate(path.read_text().splitlines()):
        if not line.strip():continue
        r=json.loads(line);c=[v for v in r["coefficients"] if len(v["sites"])>=2]
        response=(-sum(np.asarray(v["response"]) for v in c)*np.array([FIELD**k/math.factorial(k) for k in range(1,5)])).tolist()
        rows.append(dict(id=f"cp-jets-{j}",family="cp-asymmetric-h2",split="train",context=f"cp-{r['method']}-{r['basis']}",z=r["z"],positions=r["positions"],groups=r["fragments"],
                         direction=[1,0,0],energy=sum(v["energy"] for v in c),forces=sum(np.asarray(v["forces"]) for v in c).tolist(),response=response,fragment_coefficients=c))
    return rows

def main():
    from pyscf import lib
    lib.num_threads(1);torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--hybrid-tt",action="store_true");p.add_argument("--frames",type=int,default=3);p.add_argument("--epochs",type=int,default=40);p.add_argument("--manifest-data",type=Path);p.add_argument("--cp-jets",type=Path);a=p.parse_args()
    rows=generate(a.frames);aux=[]
    if a.manifest_data:aux+=adapt_manifest(a.manifest_data)
    if a.cp_jets:aux+=adapt_cp_jets(a.cp_jets)
    # Explicitly reject unseen electronic reference contexts, rather than
    # silently evaluating randomly initialized method embeddings.
    trained={r["context"] for r in rows+aux if r["split"]=="train"}
    rejected=[r["id"] for r in aux if r["context"] not in trained]
    rows+=[r for r in aux if r["context"] in trained]
    a.data.write_text("\n".join(map(json.dumps,rows))+"\n")
    report=dict(records=len(rows),excluded_unseen_context=rejected,field_scale_au=FIELD,
                note="FCI/STO-3G, finite difference nuclear forces and five-point field polynomial; held-out geometries by shape/size family.")
    configs=[("fixed",False,None),("adaptive",True,None)]
    if a.hybrid_tt:configs.append(("hybrid_tt",True,{"spin":"tt","response2":"tt","response4":"tt"}))
    for name,adaptive,representations in configs:
        model,result=train_observables(rows,width=12,epochs=a.epochs,adaptive=adaptive,select=adaptive,representations=representations)
        report[name]=result
        torch.save(dict(state_dict=model.state_dict(),contexts=model.contexts,caps=model.caps,selected_caps=result["selected_caps"],width=model.width,adaptive=adaptive,representations=model.representations,field_scale=FIELD),a.checkpoint.with_name(name+"-"+a.checkpoint.name))
        a.output.write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(model=name,selected_caps=result["selected_caps"],test=result["test"]["metrics"],joint_test=result["joint_test"]["metrics"],accepted=result["test"]["accepted"],missing=result["test"]["missing"])),flush=True)
if __name__=="__main__":main()
