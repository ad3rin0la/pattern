"""Generate a SMALL metal hydride pilot, not a transferable training corpus.

Use neutral atom reference subtraction, UHF/def2-SVP, fixed spin labels.
Whole metal/ligand families are held out. Labels are computed, never invented.
"""
import argparse,json
from pathlib import Path
from perc_cpu import isolate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    args=p.parse_args()
    if args.isolated:isolate()
    import numpy as np
    from pyscf import lib
    from tope.quantum.perc.metal_reference import reference_energy
    lib.num_threads(args.threads)
    HA=27.211386245988;BOHR=1.8897261254578281
    # Explicit 2Ms labels, not asserted ground state multiplicities.
    families=[("train",22,1,3,1.8),("train",26,1,5,1.6),("train",29,1,0,1.5),
              ("validation",22,9,1,1.85),("test",26,9,3,1.8)]
    atom_spins={1:1,9:1,22:2,26:4,29:1}
    refs={z:reference_energy([z],[[0.,0.,0.]],spin=s).energy for z,s in atom_spins.items()}
    rows=[]
    for split,a,b,spin,r in families:
        for i,scale in enumerate((.85,.95,1.,1.1,1.25)):
            R=np.array([[0.,0.,0.],[0.,0.,r*scale]])
            v=reference_energy([a,b],R*BOHR,spin=spin,gradient=True)
            rows.append(dict(id=f"{a}-{b}-{i}",group=f"{a}-{b}",split=split,z=[a,b],
                             positions=R.tolist(),energy=(v.energy-refs[a]-refs[b])*HA,
                             forces=(-v.gradient*HA*BOHR).tolist(),charge=0,spin=spin,
                             reference="UHF/def2-SVP spherical neutral-atom subtraction"))
    args.output.write_text("\n".join(map(json.dumps,rows))+"\n")
if __name__=="__main__":main()
