"""Independent multireference geometries with Cartesian field and spin tensors.

FCI/STO-3G on H4/H6 singlets; RHF baseline and MP2 intermediate.
All labels use the same absolute electronic+nuclear energy convention.
Full field-polynomial fits are approximate; report condition/residual.
"""
import argparse,json,math
from itertools import combinations
from pathlib import Path
from perc_cpu import isolate
isolate()
import numpy as np
import torch
from tope.quantum.perc.cartesian_response import fit_field_tensors
from tope.quantum.perc.spin_tensor_reference import fci_spin_state,SpinMoments
from tope.quantum.perc.electronic_baseline import delta_record
from tope.quantum.perc.hierarchical_training import fit_hierarchical,acquire_observable_batch,active_learning_round,TOL
from tope.quantum.perc.observable_potential import CHANNELS
HA=27.211386245988;BOHR=1.8897261254578281;FIELD=.02
CONVENTION="absolute molecular electronic+nuclear energy, STO-3G; Fscale=.02 au"

def geom(n,kind,d):
    i=np.arange(n,dtype=float)
    if kind=="line":R=np.c_[i*d,i*0,i*0]
    elif kind=="zigzag":R=np.c_[i*d,.3*d*(i%2),i*0]
    elif kind=="ring":R=d/(2*np.sin(np.pi/n))*np.c_[np.cos(2*np.pi*i/n),np.sin(2*np.pi*i/n),i*0]
    elif kind=="bent":R=np.c_[i*d,.07*d*i*i,.1*d*np.sin(i)]
    elif kind=="dimer":R=np.c_[np.r_[0,np.cumsum(d*(1+.2*(-1.)**i[:-1]))],.13*d*np.sin(i),i*0]
    elif kind=="ladder":R=np.c_[np.floor(i/2)*d,(i%2)*d,.08*d*np.cos(i)]
    elif kind=="twisted":R=np.c_[i*d,.28*d*np.cos(i*1.6),.28*d*np.sin(i*1.6)]
    elif kind=="arc":R=d*np.c_[np.sin(i*.45)/.45,(1-np.cos(i*.45))/.45,.12*np.sin(i)]
    else:raise ValueError("unknown geometry")
    return R-R.mean(0)

def references(R,*,step=.003,field_scale=FIELD):
    from pyscf import gto,scf,ao2mo,fci,mp
    n=len(R);ne=(n//2,n//2)
    def setup(x):
        mol=gto.M(atom=[("H",tuple(r)) for r in x],basis="sto-3g",unit="Angstrom",verbose=0)
        S=mol.intor("int1e_ovlp");s,u=np.linalg.eigh(S);X=(u*s**-.5)@u.T
        h=scf.hf.get_hcore(mol);dip=mol.intor_symmetric("int1e_r",comp=3)
        return mol,X,h,dip,ao2mo.kernel(mol,X),mol.energy_nuc(),mol.atom_coords().sum(0)
    def fci_energy(a,f):
        mol,X,h,dip,g,en,mu=a;F=field_scale*np.asarray(f)
        solver=fci.direct_spin1.FCI();solver.conv_tol=1e-11
        e,c=solver.kernel(X.T@(h+np.einsum("x,xij->ij",F,dip))@X,g,n,ne)
        if not solver.converged:raise RuntimeError("FCI failed")
        return (e+en-F@mu)*HA,c
    def rhf(a,f,gradient=False):
        mol,X,h,dip,g,en,mu=a;F=field_scale*np.asarray(f);mf=scf.RHF(mol);mf.conv_tol=1e-11
        if np.any(F):
            hh=h+np.einsum("x,xij->ij",F,dip);nn=en-F@mu
            mf.get_hcore=lambda *args:hh;mf.energy_nuc=lambda *args:nn
        mf.kernel()
        if not mf.converged:raise RuntimeError("RHF failed")
        return mf
    a=setup(R);e,ci=fci_energy(a,np.zeros(3))
    ss,_=fci.spin_op.spin_square(ci,n,ne)
    if ss>1e-6:raise RuntimeError("FCI root is not singlet")
    mf=rhf(a,np.zeros(3));eb=float(mf.e_tot)*HA;fb=-mf.nuc_grad_method().kernel()*HA*BOHR
    low=mp.MP2(mf);low.kernel();el=float(low.e_tot)*HA;fl=-low.nuc_grad_method().kernel()*HA*BOHR
    force=np.zeros_like(R)
    for i in range(R.size):
        d=np.zeros_like(R);d.flat[i]=step
        force.flat[i]=-(fci_energy(setup(R+d),np.zeros(3))[0]-fci_energy(setup(R-d),np.zeros(3))[0])/(2*step)
    rng=np.random.default_rng(77);x=rng.uniform(-1,1,(30,3))
    points=np.vstack([np.zeros((1,3)),x,-x])
    high_values=[fci_energy(a,f)[0]-e for f in points]
    base_values=[float(rhf(a,f).e_tot)*HA-eb for f in points]
    ht,hdiag=fit_field_tensors(points,high_values);bt,bdiag=fit_field_tensors(points,base_values)
    strings=fci.cistring.make_strings(range(n),ne[0])
    sm=SpinMoments(fci_spin_state(ci,strings,strings,n),n)
    qs=[s for k in range(2,n+1) for s in combinations(range(n),k)]
    spin={str(k):[sm.connected(s,(2,)*k) for s in qs if len(s)==k] for k in range(2,n+1)}
    st={str(k):[sm.tensor(s).tolist() for s in qs if len(s)==k] for k in (2,4)}
    base=dict(reference_convention=CONVENTION,energy=eb,forces=fb.tolist(),cartesian=[t.tolist() for t in bt])
    high=dict(reference_convention=CONVENTION,energy=float(e),forces=force.tolist(),cartesian=[t.tolist() for t in ht],
              spin=spin,spin_tensors=st,spin_queries=[list(s) for s in qs],field_fit=hdiag,baseline_field_fit=bdiag,spin_squared=float(ss))
    lo=dict(reference_convention=CONVENTION,energy=el,forces=fl.tolist())
    return delta_record(high,base),delta_record(lo,base)

def generate(frames):
    rows=[];fail=[]
    families=[("line","train"),("zigzag","train"),("ring","train"),("bent","validation"),("ladder","calibration"),("arc","calibration"),("dimer","test"),("twisted","test")]
    for shape,split in families:
        for n in (4,6):
            for j,d in enumerate(np.linspace(1.05,2.35,frames) if frames>1 else [1.5]):
                R=geom(n,shape,d);family=f"H-{shape}-{n}";prefix=f"{family}-{j}"
                try:
                    hi,lo=references(R)
                    # Fixed leaf membership on this geometry family.
                    base=dict(family=family,split=split,context="RHF-delta-STO3G",z=[1]*n,positions=R.tolist(),groups=[[i] for i in range(n)],
                              hierarchy=[list(range(i,min(i+2,n))) for i in range(0,n,2)])
                    rows.extend([dict(base,id=prefix+"-high",fidelity="high",**hi),dict(base,id=prefix+"-low",fidelity="low",**lo)])
                    print(json.dumps(dict(id=prefix,high_delta=hi["energy"],spin_squared=hi["spin_squared"],fit=hi["field_fit"])),flush=True)
                except Exception as ex:
                    fail.append(dict(id=prefix,error=str(ex)));print(json.dumps(fail[-1]),flush=True)
    return rows,fail

def main():
    from pyscf import lib
    lib.num_threads(1);torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--data",type=Path,required=True)
    p.add_argument("--active-round",action="store_true");p.add_argument("--frames",type=int,default=2);p.add_argument("--epochs",type=int,default=12);p.add_argument("--checkpoint",type=Path,required=True);a=p.parse_args()
    rows,fail=generate(a.frames);a.data.write_text("\n".join(map(json.dumps,rows))+"\n")
    report=dict(records=len(rows),failures=fail,reference=CONVENTION)
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps(dict(records=len(rows),failures=fail)),flush=True)
    caps={m:(6,4 if m!="spin" else 8) for m in CHANNELS}
    models,result,cal=fit_hierarchical(rows,caps=caps,width=8,epochs=a.epochs)
    report["adaptive"]=result
    # A zero delta is the independent RHF baseline. Compare identical
    # held-out FCI high-fidelity rows, not mixed method error metrics.
    high=[r for r in rows if r["split"]=="test" and r["fidelity"]=="high"]
    residuals={"energy":[r["energy"]/len(r["z"]) for r in high],"forces":[v for r in high for v in np.asarray(r["forces"]).ravel()]}
    for j in range(4):residuals[f"response{j+1}"]=[v for r in high for v in np.asarray(r["cartesian"][j]).ravel()]
    report["rhf_baseline_only"]={k:float(np.sqrt(np.mean(np.square(v)))) for k,v in residuals.items()}
    for i,m in enumerate(models):torch.save(dict(state_dict=m.state_dict(),caps=m.caps,width=m.width,contexts=m.contexts,adaptive=m.adaptive,reference=CONVENTION),a.checkpoint.with_name(str(i)+"-"+a.checkpoint.name))
    # Unlabelled candidate configurations, never held-out families.
    pool=[]
    for i,d in enumerate((1.2,1.7,2.1)):
        n=6;R=geom(n,"zigzag",d)
        pool.append(dict(id=f"pool-{i}",family="pool-zigzag6",split="pool",context="RHF-delta-STO3G",z=[1]*n,positions=R.tolist(),groups=[[i] for i in range(n)],
                         hierarchy=[[0,1],[2,3],[4,5]],fidelity="high",spin_queries=[list(s) for k in range(2,n+1) for s in combinations(range(n),k)]))
    report["acquisition"]=[{k:v for k,v in r.items() if k!="record"} for r in acquire_observable_batch(models,pool,TOL,2,calibration=cal,excluded_families={r["family"] for r in rows if r["split"]!="train"})]
    if a.active_round:
        # Avoid duplicate spin_queries when merging the independently labelled row.
        def oracle(r):
            hi,lo=references(np.asarray(r["positions"]))
            base={k:v for k,v in r.items() if k not in ("id","split","fidelity","spin_queries")}
            return [dict(base,id=r["id"]+"-high",split="train",fidelity="high",**hi),dict(base,id=r["id"]+"-low",split="train",fidelity="low",**lo)]
        expanded,acq=active_learning_round(models,rows,pool,TOL,2,oracle)
        report["active_round"]=acq
        if acq["added"]:
            updated,rr,_=fit_hierarchical(expanded,caps=caps,width=8,epochs=a.epochs)
            report["after_active_round"]=rr
            a.data.with_name("active-"+a.data.name).write_text("\n".join(map(json.dumps,expanded))+"\n")
            for i,m in enumerate(updated):torch.save(dict(state_dict=m.state_dict(),caps=m.caps,width=m.width,contexts=m.contexts,adaptive=m.adaptive,reference=CONVENTION),a.checkpoint.with_name("active-"+str(i)+"-"+a.checkpoint.name))
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps(dict(baseline=report["rhf_baseline_only"],test=result["test"],joint_test=result["joint_test"],calibration=result["calibration"],acquisition=report["acquisition"],active_round=report.get("active_round"),after_active_round=report.get("after_active_round",{}).get("joint_test"))),flush=True)
if __name__=="__main__":main()
