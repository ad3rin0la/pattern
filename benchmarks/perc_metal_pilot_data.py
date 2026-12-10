"""Generate a small spin-conditioned metal cluster pilot with explicit failures."""
import argparse,json
from pathlib import Path
from perc_cpu import isolate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--extended",action="store_true")
    args=p.parse_args()
    if args.isolated:isolate()
    import numpy as np
    from pyscf import lib
    from tope.quantum.perc.metal_reference import reference_energy
    lib.num_threads(args.threads)
    HA=27.211386245988;BOHR=1.8897261254578281
    families=[("train",[22,1],3,0,1.8),("train",[26,1],5,0,1.6),
              ("train",[29,1],0,0,1.5),("validation",[22,9],1,0,1.85),
              ("test",[26,9],3,0,1.8)]
    if args.extended:
        families += [("train",[22,8,1,1],2,2,2.1),("train",[26,8,1,1],4,2,2.1),
                     ("validation",[29,8,1,1],1,2,2.05),("test",[28,8,1,1],2,2,2.05)]
    atom_spins={1:1,9:1,8:2,22:2,26:4,29:1,28:2}
    refs={};failures=[]
    for z in sorted({a for _,zs,_,_,_ in families for a in zs}):
        try:refs[z]=reference_energy([z],[[0.,0.,0.]],spin=atom_spins[z]).energy
        except Exception as exc:failures.append(dict(atom=z,error=str(exc)))
    rows=[]
    for split,z,spin,charge,r in families:
        group="-".join(map(str,z))+f":q{charge}:s{spin}"
        if any(a not in refs for a in z):
            failures.append(dict(group=group,error="missing atomic reference"));continue
        for i,scale in enumerate((.85,.95,1.,1.1,1.25)):
            R=np.array([[0.,0.,0.],[0.,0.,r*scale]])
            if len(z)==4:R=np.concatenate((R, R[1]+np.array([[.76,0.,.58],[-.76,0.,.58]])))
            try:
                v=reference_energy(z,R*BOHR,charge=charge,spin=spin,gradient=True)
                rows.append(dict(id=f"{group}-{i}",group=group,split=split,z=z,
                     positions=R.tolist(),energy=(v.energy-sum(refs[a] for a in z))*HA,
                     forces=(-v.gradient*HA*BOHR).tolist(),charge=charge,spin=spin,
                     reference="UHF/def2-SVP spherical neutral-atom subtraction",
                     spin_squared=v.spin_squared))
            except Exception as exc:failures.append(dict(group=group,frame=i,error=str(exc)))
    args.output.write_text("\n".join(map(json.dumps,rows))+"\n")
    args.output.with_suffix(".failures.json").write_text(json.dumps(failures,indent=2))
    print(json.dumps(dict(success=len(rows),failed=len(failures),groups=sorted({r["group"] for r in rows}),failures=failures)))
    if set(r["split"] for r in rows)!={"train","validation","test"}:raise RuntimeError("incomplete data splits")
if __name__=="__main__":main()
