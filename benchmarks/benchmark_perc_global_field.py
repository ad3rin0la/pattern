"""Reproducible CPU microbenchmarks; no dense kernels in compressed timings.

Run python -m benchmarks.benchmark_perc_global_field. Synthetic separable
source/operator family has known tail; independently compare energy, force and
response to full-rank action. An independent-channel family defeats fixed rank.
"""
import json
import math
from time import perf_counter
import torch
from tope.quantum.perc.global_field import FactorizedField, GlobalFieldEngine, OperatorMemory


def timed(fn, repeats=7):
    fn()
    times = []
    for _ in range(repeats):
        t = perf_counter()
        fn()
        times.append(perf_counter()-t)
    return sorted(times)[len(times)//2]


def run():
    torch.set_num_threads(1)
    dtype = torch.float64
    rows = []
    # Orthogonal Fourier cosine channels sampled on an evenly spaced ring.
    # Perturb source with coordinate-dependent amplitudes; same retained
    # channels jointly reconstruct energy, response and force.
    for n in (128,512,2048,8192,32768):
        x = torch.arange(n,dtype=dtype)*2*math.pi/n
        full = 48
        u = (2/n)**.5*torch.cos(x[:,None]*torch.arange(1,full+1,dtype=dtype))
        coeff = torch.exp(-torch.arange(full,dtype=dtype)*.7)
        modes = torch.arange(1,full+1,dtype=dtype)
        # Excite every mode including discarded directions.
        source = (torch.cos(x[:,None]*modes)/modes).sum(1)+.2
        exact = FactorizedField(u,coeff)
        for eps in (1e-3,1e-6,1e-9):
            rank = int((coeff>eps).sum())
            approximate = FactorizedField(u[:,:rank].contiguous(),coeff[:rank])
            ref = exact.apply(source)
            got = approximate.apply(source)
            # Model E=.5 f(x)^T K f(x), with f(x)=sin(x)+cos(3x)+.2
            derivative = -torch.sin(x[:,None]*modes).sum(1)
            # Known spectral tail gives a uniform pointwise certificate on
            # this synthetic grid; unlike generic observed residuals this
            # uses the exact omitted coefficients, not a fitted decay.
            amplitudes = (u.T @ source).abs()*coeff
            force_bound = math.sqrt(2/n)*float(amplitudes[rank:].sum())*float(derivative.abs().max())
            joint_rank = next(j for j in range(rank,full+1)
                              if math.sqrt(2/n)*float(amplitudes[j:].sum())*
                              float(derivative.abs().max()) <= eps)
            joint = FactorizedField(u[:,:joint_rank],coeff[:joint_rank])
            joint_error = ref-joint.apply(source)
            rows.append(dict(n=n,epsilon=eps,rank=rank,joint_force_rank=joint_rank,
                         force_bound=force_bound,
                         joint_force_error=float((joint_error*derivative).abs().max()),
                         operator_tail=float(coeff[rank]) if rank<full else 0.,
                         energy_per_site_error=float((source@(ref-got)).abs()/(2*n)),
                         force_max_error=float(((ref-got)*derivative).abs().max()),
                         response_relative_error=float((ref-got).norm()/ref.norm()),
                         factor_bytes=(approximate.basis.numel()+rank)*8,
                         dense_kernel_bytes=n*n*8,
                         apply_seconds=timed(lambda: approximate.apply(source))))
    # Each diagonal basis vector is independent in Hilbert-Schmidt norm;
    # a capped bank must reject new channels (not hide them).
    negative = []
    for n in (4,8,16,32):
        mem = OperatorMemory(max_channels=4)
        errors=[]
        for j in range(n):
            a = torch.zeros(n,n,dtype=dtype); a[j,j]=1.
            errors.append(mem.discover("fixed",a))
        negative.append(dict(n=n,rank=len(mem.banks["fixed"]),unresolved=sum(e>1e-8 for e in errors)))
    # Same span/different coefficients, a fresh residual is required.
    mem=OperatorMemory(max_channels=4)
    a=torch.diag(torch.tensor([1.,0.],dtype=dtype))
    b=torch.diag(torch.tensor([0.,1.],dtype=dtype))
    mem.discover("trajectory",a); mem.discover("trajectory",b)
    reuse=max(float(mem.residual("trajectory",math.cos(t)*a+math.sin(t)*b).norm()) for t in range(100))
    return dict(torch_version=torch.__version__,threads=1,device="cpu",rows=rows,
                independent_channels=negative,temporal_reuse_max_residual=reuse)


def native_hydrogen():
    """Fixed-geometry real STO-3G H chains, integral compression only."""
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from tope.quantum.perc.native.gaussian import build
    from tope.quantum.perc.integrals import molecular_integrals
    from tope.quantum.perc.electronic import rhf
    rows = []
    with TemporaryDirectory() as tmp:
        lib = build(output=Path(tmp)/"gaussian.so")
        for n in (2,4,8,12,16):
            r = torch.zeros(n,3,dtype=torch.double)
            r[:,0] = 1.4*torch.arange(n,dtype=r.dtype)
            t=perf_counter()
            ints=molecular_integrals([1]*n,r,backend="cpp",native_library=lib,
                                    eri_format="cholesky",cholesky_tolerance=1e-8)
            elapsed=perf_counter()-t
            row=dict(n=n,rank=ints.eri.rank,packed_factor_bytes=ints.eri.packed.numel()*8,
                     dense_eri_bytes=n**4*8,entry_residual=ints.eri.total_entry_bound,
                     factorization_seconds=elapsed)
            # Full dense reference for small chains only; no full CI.
            if n<=8:
                direct=molecular_integrals([1]*n,r,backend="cpp",native_library=lib)
                p=torch.eye(n,dtype=torch.double)
                j,k=ints.eri.jk(p)
                ej=torch.einsum("pqrs,rs->pq",direct.eri,p)
                ek=torch.einsum("prqs,rs->pq",direct.eri,p)
                row["jk_max_error"]=float(max((j-ej).abs().max(),(k-ek).abs().max()))
                try:
                    a=rhf(ints.core,ints.eri,ints.overlap,n,constant=ints.constant)
                    b=rhf(direct.core,direct.eri,direct.overlap,n,constant=direct.constant)
                    row["rhf_energy_error_hartree"]=float((a.energy-b.energy).abs())
                except RuntimeError as exc:
                    row["rhf_status"]=str(exc)
            rows.append(row)
    return rows


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.native:
        result["native_hydrogen"]=native_hydrogen()
    print(json.dumps(result,indent=2))
