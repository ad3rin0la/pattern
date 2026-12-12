"""Physical rank pilot: exact active-space correlation and CP response jets.

Use small reproducible systems; thresholds are absolute contraction
error budgets, not universal rank requirements or chemical accuracy.
"""
import argparse,json,math,time
from pathlib import Path
from perc_cpu import isolate
isolate()
import numpy as np
import torch
from tope.quantum.perc.counterpoise_reference import counterpoise_jets,counterpoise_expansion
from tope.quantum.perc.response_rank import audit_jet_ranks,correlation_ranks,shared_jet_rank
from tope.quantum.perc.global_cumulants import connected_cumulant
from tope.quantum.perc.periodic_reference import periodic_jet

def fci_correlations(spacing):
    from pyscf import gto,scf,ao2mo,fci
    from itertools import combinations
    n=6
    R=np.array([[i*spacing,.12*(i%2),0.] for i in range(n)])
    mol=gto.M(atom=[("H",tuple(r)) for r in R],basis="sto-3g",unit="Angstrom",verbose=0)
    # Orthogonalized AO orbitals define fixed localized occupation modes.
    S=mol.intor("int1e_ovlp");s,u=np.linalg.eigh(S);X=(u*s**-.5)@u.T
    h=X.T@scf.hf.get_hcore(mol)@X
    g=ao2mo.kernel(mol,X)
    solver=fci.direct_spin1.FCI();solver.conv_tol=1e-11
    energy,ci=solver.kernel(h,g,n,(3,3))
    if not solver.converged:raise RuntimeError("FCI not converged")
    strings=fci.cistring.make_strings(range(n),3)
    occ=np.array([[(int(s)>>i)&1 for i in range(n)] for s in strings])
    number=occ[:,None,:]+occ[None,:,:];prob=np.abs(ci)**2
    def moment(s):return float(np.sum(prob*np.prod(number[...,list(s)],axis=-1)))
    sz=(occ[:,None,:]-occ[None,:,:])/2
    def spin_moment(s):return float(np.sum(prob*np.prod(sz[...,list(s)],axis=-1)))
    result=[];spin_result=[]
    for k in (2,3,4,5,6):
        for fn,dest in ((moment,result),(spin_moment,spin_result)):
            entries={s:torch.tensor(connected_cumulant(s,fn),dtype=torch.double) for s in combinations(range(n),k)}
            v=correlation_ranks(n,k,entries,ranks=(1,2,4,8,16,32),tolerance=1e-3)
            dest.append(dict(order=k,**v,max_coefficient=max(abs(float(x)) for x in entries.values())))
    return dict(spacing=spacing,energy_Ha=float(energy+mol.energy_nuc()),results=result,spin_results=spin_result,
                note="Exact FCI within STO-3G; connected charge occupation and longitudinal spin cumulants in Lowdin AO frame.")

def cp_rank(jet_rows=None):
    from itertools import combinations
    # Deliberately asymmetric four H2 units so odd response is not
    # identically zero by imposed inversion symmetry.
    centers=np.array([[0,0,0],[2.8,0,0],[.4,3.1,0],[3.5,2.6,.4]])
    R=np.array([c+np.array([.08*i,0,s*.37]) for i,c in enumerate(centers) for s in (-1,1)])
    z=[1]*8;groups=[[2*i,2*i+1] for i in range(4)]
    out=[]
    for method in ("rhf","mp2"):
        jets=counterpoise_jets(z,R,groups,basis="sto-3g",method=method,step=.003,field_step=.01)
        if jet_rows is not None:
            jet_rows.append(dict(method=method,basis="sto-3g",z=z,positions=R.tolist(),fragments=groups,
                field_step=.01,coordinate_step=.003,field_axis=0,
                coefficients=[dict(sites=list(s),**{k:v.tolist() if hasattr(v,"tolist") else v for k,v in j.items()}) for s,j in jets.items()]))
        # Scale nth derivative by F^n/n! so response tolerance is in eV.
        response_scale=np.array([.02**k/math.factorial(k) for k in range(1,5)])
        for s,j in jets.items():j["response"]=j["response"]*response_scale
        for k in (2,3,4):
            a={s:v for s,v in jets.items() if len(s)==k}
            rank=audit_jet_ranks(4,k,a,ranks=(1,2,4,8,16),energy_tol=1e-5,force_tol=1e-4,response_tol=1e-5)
            shared=shared_jet_rank(4,k,a,ranks=(1,2,4,8,16,32,64),energy_tol=1e-5,force_tol=1e-4,response_tol=1e-5)
            out.append(dict(method=method,order=k,**rank,shared=shared))
    return out

def chemical_cases():
    # Finite subset pilot, explicit charges, active-space selection.
    water=np.array([[0,0,0],[.76,0,.59],[-.76,0,.59]])
    cases=[("water-dimer",[8,1,1]*2,np.vstack([water,water+[0,0,3.]]),[[0,1,2],[3,4,5]],[0,0],["rhf","mp2","ccsd(t)"]),
           ("sodium-chloride",[11,17],np.array([[0,0,0],[0,0,2.8]]),[[0],[1]],[1,-1],["rhf","mp2"]),
           ("zinc-water",[30,8,1,1],np.vstack([[0,0,0],water+[0,0,2.1]]),[[0],[1,2,3]],[2,0],["rhf"]),
           ("stretched-h2-dimer",[1]*4,np.array([[0,0,0],[0,0,1.5],[3,0,0],[3,0,1.5]]),[[0,1],[2,3]],[0,0],["casscf","nevpt2"])]
    result=[]
    for name,z,R,g,q,methods in cases:
        for method in methods:
            try:
                def opts(s):
                    a=dict(charge=sum(q[i] for i in s))
                    if method in ("casscf","nevpt2"):a["active"]=(2*len(s),2*len(s))
                    return a
                v=counterpoise_expansion(z,R,g,method=method,basis="6-31g" if method in ("casscf","nevpt2") else "sto-3g",subset_options=opts)
                result.append(dict(family=name,method=method,interaction_eV=sum(x for s,x in v.items() if len(s)>1)))
            except Exception as e:result.append(dict(family=name,method=method,error=str(e)))
    return result

def main():
    from pyscf import lib
    lib.num_threads(1);torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--skip-cp",action="store_true");p.add_argument("--jets-output",type=Path);a=p.parse_args()
    report=dict(fci=[],cp_rank=[],chemical=[],periodic=[],failures=[])
    def save():
        a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    for d in (.9,1.6,2.5):
        try:report["fci"].append(fci_correlations(d))
        except Exception as e:report["failures"].append(dict(case=f"fci-{d}",error=str(e)))
    save()
    if not a.skip_cp:
        try:
            jet_rows=[];report["cp_rank"]=cp_rank(jet_rows)
            if a.jets_output:a.jets_output.write_text("\\n".join(map(json.dumps,jet_rows))+"\\n")
        except Exception as e:report["failures"].append(dict(case="cp_rank",error=str(e)))
    save()
    report["chemical"]=chemical_cases();save()
    try:
        v=periodic_jet([1,1],[[2,2,2],[2,2,2.74]],[5,5,5],method="pbe",pseudo="gth-pbe",mesh=[17]*3,forces=False)
        report["periodic"].append(v)
    except Exception as e:report["failures"].append(dict(case="periodic",error=str(e)))
    save()
    if not report["fci"] or (not a.skip_cp and not report["cp_rank"]):raise RuntimeError("rank pilot incomplete")
if __name__=="__main__":main()
