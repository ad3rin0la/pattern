"""Reproducible PERC CPU benchmark, timings plus numerical parity.

Run from repo root. --isolated loads the PERC subtree only (not the ToPE
protein pipeline's optional graph dependencies). This does not test full
package import compatibility. --profile writes cProfile stats for inspection.
"""
import argparse
import cProfile
import importlib.machinery
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def isolate():
    for name,folder in (("tope",ROOT/"tope"),("tope.quantum",ROOT/"tope/quantum")):
        module=types.ModuleType(name);module.__path__=[str(folder)]
        module.__package__=name
        module.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True)
        sys.modules[name]=module


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--tests",action="store_true")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--openmp",action="store_true")
    p.add_argument("--profile",type=Path)
    p.add_argument("--system",choices=("h2","water"),default="h2")
    args=p.parse_args()
    if args.repeat<1 or args.threads<1:p.error("positive repetitions and threads required")
    os.environ["OMP_NUM_THREADS"]=str(args.threads)
    os.environ["MKL_NUM_THREADS"]=str(args.threads)
    if args.isolated:isolate()
    import torch
    torch.set_num_threads(args.threads)
    if args.tests:
        import pytest
        os.environ["PERC_TEST_OPENMP"]="1" if args.openmp else "0"
        tests=sorted(str(x) for x in (ROOT/"tests").glob("test_perc*.py"))
        return pytest.main(["-o","addopts=","-q",*tests])
    import tempfile
    from tope.quantum.perc import molecular_integrals,molecular_rhf,rhf_analytic_forces
    from tope.quantum.perc.native.gaussian import build,library
    from tope.quantum.perc.compression import fit_thc,select_thc_points
    from tope.quantum.perc.dft import ao_values,box_grid
    z,R=([1,1],[[0.,0.,0.],[0.,0.,1.4]]) if args.system=="h2" else ([8,1,1],[[0.,0.,0.],[0.,1.43233673,1.10715266],[0.,-1.43233673,1.10715266]])
    def timing(fn):
        times=[]
        for _ in range(args.repeat):
            t=time.perf_counter();v=fn();times.append(time.perf_counter()-t)
        return v,{"median_s":statistics.median(times),"runs_s":times}
    with tempfile.TemporaryDirectory() as tmp:
        lib=build(output=Path(tmp)/"gaussian.so",openmp=args.openmp)
        result={"system":args.system,"platform":platform.platform(),"torch":torch.__version__,
                "threads":args.threads,"openmp":bool(library(lib).perc_openmp()),"timings":{}}
        reference={}
        for backend in ("python","cpp"):
            kw=dict(backend=backend,native_library=lib)
            for rep in ("dense","cholesky"):
                obj,t=timing(lambda:molecular_integrals(z,R,eri_format=rep,**kw))
                result["timings"][backend+"_"+rep]=t
                reference[backend+"_"+rep]=obj
            hf,t=timing(lambda:molecular_rhf(z,R,eri_format="cholesky",**kw))
            result["timings"][backend+"_rhf"]=t
            result[backend+"_energy"]=float(hf.energy)
            # Water Python analytic gradients can be very expensive; separate H2 benchmark.
            if args.system=="h2":
                f,t=timing(lambda:rhf_analytic_forces(z,R,**kw))
                result["timings"][backend+"_gradient"]=t
                result[backend+"_forces"]=f[1].tolist()
        a,b=reference["python_dense"],reference["cpp_dense"]
        result["max_abs_eri_error"]=float((a.eri-b.eri).abs().max())
        c=reference["cpp_cholesky"]
        pts,_=box_grid(R,spacing=.7,padding=3.)
        X,ids=select_thc_points(ao_values(c.aos,R,pts),min(c.eri.n*(c.eri.n+1)//2,24))
        for solver in ("pinv","lstsq"):
            fit,t=timing(lambda:fit_thc(c.eri,X,solver=solver))
            result["timings"]["thc_"+solver]=t
            result["thc_"+solver+"_residual"]=fit.factor_residual
        if args.profile:
            profile=cProfile.Profile()
            profile.runcall(molecular_integrals,z,R,eri_format="cholesky")
            profile.dump_stats(str(args.profile))
        print(json.dumps(result,indent=2))
        if result["max_abs_eri_error"]>1e-9 or abs(result["python_energy"]-result["cpp_energy"])>1e-8:
            return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
