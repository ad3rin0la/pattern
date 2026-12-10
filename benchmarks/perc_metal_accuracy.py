"""PySCF AO-SCF parity and scaling, not chemical accuracy.

Same AO integrals and starting density isolate native solver error.
Warm timings exclude integral construction. Every failed case is recorded.
"""
import argparse,json,platform,time,statistics
from pathlib import Path
from perc_cpu import isolate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--repeat",type=int,default=3)
    args=p.parse_args()
    if args.repeat<1 or args.threads<1:p.error("positive threads and repeat required")
    if args.isolated:isolate()
    import torch,pyscf
    from pyscf import gto,scf,lib
    from tope.quantum.perc.open_shell import uhf
    torch.set_num_threads(args.threads);lib.num_threads(args.threads)
    cases=[("H","H 0 0 0",0,1),("O","O 0 0 0",0,2),
           ("Ti","Ti 0 0 0",0,2),("Fe","Fe 0 0 0",0,4),
           ("Cu","Cu 0 0 0",0,1),("Zn","Zn 0 0 0",0,0),
           ("TiH","Ti 0 0 0; H 0 0 3.4",0,3),
           ("FeH","Fe 0 0 0; H 0 0 3.0",0,5)]
    results=[]
    for label,atom,charge,spin in cases:
        for basis in ("sto-3g","def2-svp"):
            row=dict(case=label,basis=basis,charge=charge,spin=spin)
            try:
                mol=gto.M(atom=atom,unit="Bohr",basis=basis,charge=charge,spin=spin,cart=True,verbose=0)
                mf=scf.UHF(mol);mf.conv_tol=1e-10
                t=time.perf_counter();mf.kernel();row["pyscf_cold_scf_s"]=time.perf_counter()-t
                if not mf.converged:raise RuntimeError("PySCF SCF not converged")
                n=mol.nao_nr();row["ao"]=n
                if n>100:raise RuntimeError("dense AO cap exceeded")
                t=time.perf_counter();g=mol.intor("int2e");row["eri_s"]=time.perf_counter()-t
                row["eri_bytes"]=g.nbytes
                T=lambda a:torch.as_tensor(a,dtype=torch.float64)
                h,G,S,d=T(mf.get_hcore()),T(g),T(mf.get_ovlp()),T(mf.make_rdm1())
                a=[];b=[]
                for _ in range(args.repeat):
                    t=time.perf_counter();r=uhf(h,G,S,mol.nelectron,spin=spin,constant=mol.energy_nuc(),initial_density=d,occupation="maximum_overlap",tolerance=1e-7)
                    a.append(time.perf_counter()-t)
                    t=time.perf_counter();warm=scf.UHF(mol);warm.conv_tol=1e-10;warm.kernel(dm0=d.numpy());b.append(time.perf_counter()-t)
                    if not warm.converged:raise RuntimeError("warm reference SCF failed")
                row.update(status="ok",native_warm_s=statistics.median(a),pyscf_warm_s=statistics.median(b),
                           native_energy=float(r.energy),reference_energy=mf.e_tot,
                           abs_error_hartree=abs(float(r.energy)-mf.e_tot),
                           native_s2=float(r.spin_squared),reference_s2=float(mf.spin_square()[0]),
                           residual=float(r.residual),native_iterations=r.iterations)
            except Exception as e:row.update(status="failed",error=str(e))
            results.append(row)
    args.output.write_text(json.dumps(dict(platform=platform.platform(),torch=torch.__version__,
        pyscf=pyscf.__version__,threads=args.threads,repeat=args.repeat,cases=results),indent=2))
    print(args.output.read_text())
    return int(any(r["status"]!="ok" or r.get("abs_error_hartree",1)>1e-6 for r in results))

if __name__=="__main__":raise SystemExit(main())
