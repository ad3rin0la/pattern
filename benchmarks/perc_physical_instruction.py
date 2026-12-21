"""Native molecular instruction benchmark, H/STO-3G plus supplied DF active spaces.

Small H chain integral oracle constructs a Coulomb pair matrix, NOT a Fock
vector. Metal cases require provenance-bearing orthonormal DF inputs.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import erf
try:
    from tope.quantum.perc.physical_instruction import PhysicalInstructionEngine
    from tope.quantum.perc.block_response import density_sources,transfer_sources
except ModuleNotFoundError as exc:
    if exc.name!="tope":raise
    from physical_instruction import PhysicalInstructionEngine
    from block_response import density_sources,transfer_sources


def hydrogen_chain(n,distance):
    """Normalized contracted H 1s STO-3G, atomic units, Löwdin orbital chart."""
    a=np.array([3.42525091,.62391373,.16885540])
    w=np.array([.15432897,.53532814,.44463454])*(2*a/np.pi)**.75
    p=a[:,None]+a;mu=a[:,None]*a/p
    w/=np.sqrt(np.sum(w[:,None]*w*(np.pi/p)**1.5))
    x=distance*np.arange(n)
    A=x[:,None,None,None];B=x[None,:,None,None]
    p=p[None,None,:,:];mu=mu[None,None,:,:]
    P=(a[None,None,:,None]*A+a[None,None,None,:]*B)/p
    K=np.exp(-mu*(A-B)**2)
    weight=(w[:,None]*w)[None,None,:,:]
    def boys(t):
        return np.where(t<1e-12,1-t/3, .5*np.sqrt(np.pi/np.maximum(t,1e-300))*erf(np.sqrt(t)))
    overlap=(np.pi/p)**1.5*K
    S=np.sum(weight*overlap,axis=(2,3))
    kin=np.sum(weight*mu*(3-2*mu*(A-B)**2)*overlap,axis=(2,3))
    V=-np.sum(weight*2*np.pi/p*K*sum(boys(p*(P-C)**2) for C in x),axis=(2,3))
    pp=np.broadcast_to(p,P.shape).ravel();R=P.ravel()
    ww=(K*weight).ravel()
    t=pp[:,None]*pp/(pp[:,None]+pp)*(R[:,None]-R)**2
    J=2*np.pi**2.5*ww[:,None]*ww/(pp[:,None]*pp*np.sqrt(pp[:,None]+pp))*boys(t)
    J=J.reshape(n*n,9,n*n,9).sum((1,3))
    d,U=np.linalg.eigh(S);X=(U/np.sqrt(d))@U.T
    d,U=np.linalg.eigh((J+J.T)/2)
    if min(d)<-1e-9:raise ValueError("nonpositive Coulomb pair matrix")
    keep=d>1e-13
    L=(U[:,keep]*np.sqrt(d[keep])).T.reshape(-1,n,n)
    L=np.einsum("pa,Qpq,qb->Qab",X,L,X,optimize=True)
    L=(L+L.swapaxes(1,2))/2
    constant=sum(1/(x[j]-x[i]) for i in range(n) for j in range(i+1,n))
    return X.T@(kin+V)@X,L,constant


def run_case(engine,name,h,L,c,occupations,frame,*,rank=16,basis=24,operator_rank=16,repeat=True,upstream_error=0.):
    start=perf_counter()
    op=engine.operators.density_fitted(h,L,constant=c,max_rank=operator_rank,tolerance=1e-10)
    if upstream_error:
        from dataclasses import replace
        op=replace(op,operator_error_bound=op.operator_error_bound+upstream_error)
    g=engine.ground(op,occupations,frame=frame,max_rank=rank,sweeps=3,tolerance=1e-7)
    row=dict(case=name,orbitals=len(h),energy=g.certificate.energy,ground_residual=g.certificate.residual,
             ground_certified=g.certificate.ground_certified,mpo_rank=op.rank,mps_rank=g.state.rank,
             operator_error_bound=op.operator_error_bound,ground_seconds=perf_counter()-start)
    if not g.certificate.eigenpair_converged:
        return dict(row,status="unresolved_ground")
    # One charge, one spin and one particle-transfer source on first interface.
    src=density_sources(len(h));src=(src[0],src[len(h)])+tuple(transfer_sources(len(h),[(0,1)]))
    kw=dict(max_rank=rank,max_basis=basis,tolerance=1e-7)
    a=engine.solve(op,g.state,src,frame=frame,**kw)
    b=engine.solve(op,g.state,src,frame=frame,explore=True,**kw) if repeat and a.diagnostics["accepted"] else a
    delta=float(np.linalg.norm(a.response.susceptibility-b.response.susceptibility,2))
    return dict(row,status="accepted_response" if b.diagnostics["accepted"] else "unresolved_response",
                channels=len(src),cold=a.diagnostics["trials"],routes=b.diagnostics["trials"],
                selected=b.diagnostics["selected"],response_singular_values=b.diagnostics["response_singular_values"],policy_training=b.diagnostics["training"],
                susceptibility_difference=delta,accepted_route_susceptibility_spread=b.diagnostics["accepted_route_susceptibility_spread"],memory=b.diagnostics["memory"],cache=b.diagnostics["operator_cache"])


def load_active(path,expected):
    with np.load(path,allow_pickle=False) as f:
        h=f["h"];L=f["factors"];c=float(f["constant"]);occ=f["occupations"].tolist()
        provenance=str(f["provenance"].item())
    if not provenance or len(h)!=expected[0] or len(occ)!=len(h) or sum([0,1,1,2][i] for i in occ)!=expected[1]:
        raise ValueError("active-space dimensions/provenance mismatch")
    return h,L,c,occ,provenance


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--h-sites",type=int,nargs="+",default=[2,4]);p.add_argument("--no-repeat",action="store_true")
    p.add_argument("--ca",type=Path);p.add_argument("--fe2s2",type=Path);p.add_argument("--nitrogenase",type=Path)
    p.add_argument("--operator-rank",type=int,default=16);p.add_argument("--rank",type=int,default=16);p.add_argument("--df-max-rank",type=int,default=256);p.add_argument("--basis",type=int,default=24)
    args=p.parse_args();engine=PhysicalInstructionEngine();rows=[]
    for n in args.h_sites:
        if n<2 or n%2 or n>8:raise ValueError("small STO-3G pair-matrix oracle requires even n=2..8")
        h,L,c=hydrogen_chain(n,1.4)
        rows.append(run_case(engine,"H"+str(n),h,L,c,[1,2]*(n//2),("H",n),rank=args.rank,basis=args.basis,operator_rank=args.operator_rank,repeat=not args.no_repeat))
    for label,path,active in (("carbonic anhydrase CAS(6e,6o)",args.ca,(6,6)),
                               ("Fe2S2 CAS(30e,20o)",args.fe2s2,(20,30)),
                               ("nitrogenase FeMoco CAS(54e,54o)",args.nitrogenase,(54,54))):
        if path is None:
            rows.append(dict(case=label,status="not_run",reason="physical DF active-space input not supplied"))
            continue
        try:
            upstream=0.
            if path.suffix.lower()==".npz":
                h,L,c,occ,prov=load_active(path,active)
            else:
                from perc_fcidump_df import read_fcidump_df
                h,L,c,occ,df=read_fcidump_df(path,max_rank=args.df_max_rank)
                if (df["norb"],df["nelec"])!=active:raise ValueError("FCIDUMP active-space dimensions mismatch")
                prov=dict(path=str(path),factorization=df)
                upstream=df["conditional_full_fock_error_bound"]
                # Trace bound is for the packed pair metric, not the electronic
                # Hamiltonian. Explicitly retain this distinction.

            rows.append(dict(run_case(engine,label,h,L,c,occ,label,rank=args.rank,basis=args.basis,operator_rank=args.operator_rank,repeat=not args.no_repeat,upstream_error=upstream),provenance=prov))
        except (ValueError,MemoryError,np.linalg.LinAlgError) as e:
            rows.append(dict(case=label,status="not_resolved",reason=str(e)))
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
