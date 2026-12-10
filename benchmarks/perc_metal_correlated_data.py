"""Measured multireference metal E/F pilot and candidate timing data.

Use identical basis, charge, spin and active-space convention per family.
Each geometry is independent; no guarantee of continuity of orbital root.
JSONL: correlation ladders in eV/angstrom with measured wall seconds.
No synthetic labels. All failed cases are recorded.
"""
import argparse,json,time
from pathlib import Path
from perc_cpu import isolate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--frames",type=int,default=3)
    p.add_argument("--basis",default="sto-3g")
    p.add_argument("--dynamic",action="store_true")
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args()
    if a.isolated:isolate()
    import numpy as np
    from pyscf import lib,gto,scf,mcscf,mrpt
    from tope.quantum.perc.metal_reference import nuclear_gradient
    lib.num_threads(a.threads)
    HA=27.211386245988;B=1.8897261254578281
    # Frontier active windows are pilot-only; not optimized chemical CAS.
    families=[("train",22,1,1,1.8),("train",26,1,1,1.6),
              ("train",29,1,0,1.5),("train",22,9,1,1.85),
              ("calibration",26,9,1,1.8),("calibration",23,1,0,1.7),
              ("test",28,1,1,1.6),("test",27,9,0,1.85)]
    def evaluate(z,R,spin,level):
        mol=gto.M(atom=[(int(i),tuple(r)) for i,r in zip(z,R)],unit="Bohr",basis=a.basis,spin=spin,verbose=0)
        mf=scf.ROHF(mol) if spin else scf.RHF(mol)
        mf.conv_tol=1e-10;mf.max_cycle=150;mf.kernel()
        if not mf.converged:
            mf=mf.newton();mf.kernel()
        if not mf.converged:raise RuntimeError("SCF not converged")
        if level==0:return float(mf.e_tot),np.asarray(mf.nuc_grad_method().kernel()),mol.nao_nr()
        ncas=3 if spin else 2;ne=(2,1) if spin else (1,1)
        mc=(mcscf.CASCI if level==1 else mcscf.CASSCF)(mf,ncas,ne)
        mc.fix_spin_(shift=.5,ss=(spin/2)*(spin/2+1))
        mc.conv_tol=1e-9;mc.kernel()
        if hasattr(mc,"converged") and not mc.converged:raise RuntimeError("CAS solver failed")
        ss=mc.fcisolver.spin_square(mc.ci,ncas,ne)[0]
        if abs(ss-(spin/2)*(spin/2+1))>1e-5:raise RuntimeError("spin target failed")
        if level==3:return float(mc.e_tot+mrpt.NEVPT(mc).kernel()),None,mol.nao_nr()
        return float(mc.e_tot),np.asarray(mc.nuc_grad_method().kernel()),mol.nao_nr()
    rows=[];fail=[]
    for split,z1,z2,spin,r in families:
        z=[z1,z2];group=f"{z1}-{z2}-s{spin}"
        for i,scale in enumerate(np.linspace(.9,1.15,a.frames)):
            R=np.array([[0.,0.,0.],[0.,0.,r*scale]])
            try:
                E=[];F=[];cost=[];ao=None
                for lev in range(4 if a.dynamic else 3):
                    t=time.perf_counter();e,g,ao=evaluate(z,R*B,spin,lev)
                    if g is None:g,_=nuclear_gradient(lambda x:evaluate(z,x,spin,lev)[0],R*B,refine=False)
                    E.append(e*HA);F.append((-g*HA*B).tolist());cost.append(time.perf_counter()-t)
                # Same pointwise offset is applied to all candidate energies.
                # Forces are unchanged; absolute energy remains separately stored.
                # Do not use centered jets as global PES chart values.
                rows.append(dict(id=f"{group}-{i}",group=group,split=split,z=z,charge=0,spin=spin,
                     positions=R.tolist(),cells=[[0,1]],energies=[v-E[0] for v in E],absolute_energies_eV=E,
                     forces=F,costs=cost,ao=ao,correlation_levels=list(range(len(E))),
                     descriptors=[[2,ao,lev,64] for lev in range(len(E))],
                     reference=f"{a.basis} spin-targeted frontier CAS ladder; measured wall time; level encoded in spatial slot"))
            except Exception as exc:fail.append(dict(group=group,frame=i,error=str(exc)))
    a.output.write_text("\n".join(map(json.dumps,rows))+"\n")
    a.output.with_suffix(".failures.json").write_text(json.dumps(fail,indent=2))
    print(json.dumps(dict(count=len(rows),failures=fail,groups=sorted({r["group"] for r in rows}))))
    if set(r["split"] for r in rows)!={"train","calibration","test"}:raise RuntimeError("incomplete split")
if __name__=="__main__":main()
