"""Additional native PERC references: correlated small systems and joint labels.

All quantities atomic units. No external electronic solver. DMRG is capped
to small active spaces; finite-difference forces are expensive. FP32 is a
numerical solver audit, not a proof of a differentiable lower-precision PES.
"""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class CorrelatedReference:
    energy: torch.Tensor
    rhf_energy: torch.Tensor
    correlation_energy: torch.Tensor
    natural_occupations: torch.Tensor
    occupation_nonidempotency: torch.Tensor
    sweep_difference: float


def _singlet_density(model, n):
    """Interleaved one-body density by local tree contractions in a real singlet."""
    from ..mps_solver import ProductTerm, fermion_string
    from .su2_dmrg import group_spinorbital_terms
    density = torch.zeros((2*n, 2*n), dtype=torch.double)
    for p in range(0, 2*n, 2):
        for q in range(0, p+1, 2):
            term = ProductTerm(1., fermion_string(2*n, [(p, True), (q, False)]))
            value = model.expectation(group_spinorbital_terms([term]))
            density[p,q] = density[q,p] = value
            density[p+1,q+1] = density[q+1,p+1] = value
    return density


def native_correlated(z,r,*,bond_dim=16,sweeps=8,max_spatial=4,sweep_tol=1e-7,
                      spinor_bundle=None, engine="geometric", **options):
    """All-orbital small closed-shell DMRG, using native integrals and MPOs.

    The default singlet tree uses bond_dim as a reduced multiplet cap.
    Set engine="sector" for the original fixed-projection MPS solver.
    Refinement in bond dimension and independent FCI needed before using as
    a general ground-state benchmark. Sweep agreement alone is not proof.
    """
    from ..integrals import molecular_integrals
    from ..electronic import rhf
    from ..correlated import ao_to_mo,sector_dmrg,reduced_density_matrices
    from ..spinor import SpinorHamiltonian
    opts=dict(options);opts.update(eri_format="cholesky",cholesky_tolerance=1e-11,max_ao=max_spatial)
    ints=molecular_integrals(z,r,**opts)
    if len(ints.aos)>max_spatial:raise ValueError("correlated orbital cap exceeded")
    hf=rhf(ints.core,ints.eri,ints.overlap,ints.electrons,constant=ints.constant)
    h,g=ao_to_mo(ints.core,ints.eri,hf.orbitals)
    if engine not in ("geometric", "sector"):
        raise ValueError("expected geometric or sector DMRG")
    ham = SpinorHamiltonian.from_spatial(h, g, spinor_bundle)
    H,info=ham.factor_mpo(max_rank=64,tolerance=1e-12)
    occ=[1]*ints.electrons+[0]*(2*len(h)-ints.electrons)
    if engine == "sector" or len(h) == 1:
        e,psi,history=sector_dmrg(H,occ,bond_dim=bond_dim,sweeps=sweeps,tolerance=sweep_tol/10)
        gamma,_=reduced_density_matrices(psi,two_body=False,max_spin_orbitals=2*max_spatial)
    else:
        from ..correlated import molecular_su2_dmrg
        # Squared MO coefficients give a routing heuristic, not an observable.
        weights = hf.orbitals.detach().square()
        centers = weights.T @ torch.as_tensor(r).to(weights)[[ao.atom for ao in ints.aos]]
        centers = centers / weights.sum(0)[:, None]
        result = molecular_su2_dmrg(H, occ, centers, twoS=0, caps=(bond_dim,),
                                    sweeps=sweeps, greedy_bonds=False)
        history = result.model.history
        e = h.new_tensor(result.energy)
        gamma = _singlet_density(result.model, len(h))
    change=float(abs(history[-1]-history[-2])) if len(history)>1 else (0. if len(h)==1 else float("inf"))
    if change>sweep_tol:raise RuntimeError("DMRG sweep convergence not established")
    e=e+ints.constant
    if e>hf.energy+1e-6:raise RuntimeError("correlated energy above RHF reference")
    occ=torch.linalg.eigvalsh((gamma+gamma.mH)/2).real
    if occ.min()<-1e-6 or occ.max()>1+1e-6 or abs(float(occ.sum())-ints.electrons)>1e-6:
        raise RuntimeError("invalid correlated occupation spectrum")
    diagnostic=(occ*(1-occ)).sum().clamp_min(0)
    return CorrelatedReference(e,hf.energy,e-hf.energy,occ,diagnostic,change)


def correlated_subset(*,step=1e-3,**options):
    """Central differences of independently optimized correlated energies."""
    if step<=0 or not math.isfinite(step):raise ValueError("invalid step")
    def solve(z,r,**subset_options):
        kw={**options,**subset_options}
        e=native_correlated(z,r,**kw).energy
        f=torch.zeros_like(r)
        for i in range(len(r)):
            for a in range(3):
                d=torch.zeros_like(r);d[i,a]=step
                f[i,a]=-(native_correlated(z,r+d,**kw).energy-native_correlated(z,r-d,**kw).energy)/(2*step)
        return e,f
    return solve


def native_fragment_energy(z,r,fragments,*,fragment_charges=None,max_fragments=6,**options):
    """All subset native RHF energies, no force claims for large expansions."""
    from ..integrals import molecular_rhf
    n=len(fragments)
    if not 1<=n<=max_fragments or any(not f for f in fragments) or sorted(i for f in fragments for i in f)!=list(range(len(z))):
        raise ValueError("fragments must partition atoms")
    if fragment_charges is not None and (len(fragment_charges)!=n or any(int(q)!=q for q in fragment_charges)):
        raise ValueError("one integer charge per fragment")
    values={0:r.new_zeros(())}
    for mask in range(1,1<<n):
        ids=sorted(i for k,frag in enumerate(fragments) if mask&(1<<k) for i in frag)
        charge=sum(q for k,q in enumerate(fragment_charges) if mask&(1<<k)) if fragment_charges is not None else 0
        values[mask]=molecular_rhf([int(z[i]) for i in ids],r[ids],charge=charge,**options).energy
    full=values[(1<<n)-1].clone()
    for k in range(n):
        for mask in range(1<<n):
            if mask&(1<<k):values[mask]=values[mask]-values[mask^(1<<k)]
    orders=torch.stack([sum((v for m,v in values.items() if m.bit_count()<=k),r.new_zeros(())) for k in range(1,n+1)])
    torch.testing.assert_close(orders[-1],full,atol=1e-9,rtol=1e-9)
    return orders,{tuple(i for i in range(n) if mask&(1<<i)):v for mask,v in values.items()}


def precision_audit(z,r,*,native_library=None,charge=0,max_ao=24):
    """FP32 stationary RHF solve, FP64 energy/gradient reference and audit.

    Forces use native exact-integral derivatives with FP32 P/W promoted
    to double. This is an approximate numerical force, not a conservative
    independent FP32 potential or a production resolution chart.
    """
    import numpy as np
    from ..integrals import molecular_integrals
    from ..electronic import rhf
    from ..gradients import rhf_analytic_forces
    from ..native.gaussian import GaussianContext
    kw=dict(backend="cpp",native_library=native_library,charge=charge,max_ao=max_ao)
    a=molecular_integrals(z,r,**kw)
    ref,f,_=rhf_analytic_forces(z,r,**kw)
    low=rhf(a.core.float(),a.eri.float(),a.overlap.float(),a.electrons,
            constant=a.constant.float(),tolerance=2e-5,max_iter=300)
    P=low.density.double()
    C=low.orbitals[:,:a.electrons//2].double()
    W=2*(C*low.orbital_energies[:a.electrons//2].double())@C.T
    R=r.detach().double().cpu().numpy()
    with GaussianContext(a.aos,R,path=native_library) as ctx:
        g=torch.from_numpy(ctx.gradient(R,np.asarray(z,dtype=float),P.numpy(),W.numpy()))
    return {"energy":low.energy.double(),"forces":g,"reference_energy":ref.energy,
            "reference_forces":f,"energy_error":float(abs(low.energy.double()-ref.energy)),
            "force_error":float((g-f).norm()),"iterations":low.iterations if hasattr(low,"iterations") else None}


def compressed_rank_reference(z,r,rank,*,native_library=None,charge=0,max_ao=24):
    """Native fixed-pivot Cholesky chart at the sampled geometry.

    Pivots are generated at this reference geometry; for dynamics freeze
    a chart family over its support. These labels do not certify all R.
    """
    from ..integrals import molecular_integrals
    from ..gradients import rhf_analytic_forces
    kw=dict(backend="cpp",native_library=native_library,charge=charge,max_ao=max_ao,
            eri_format="cholesky")
    a=molecular_integrals(z,r,**kw)
    p=a.eri.pivots[:rank]
    if not p:raise ValueError("nonempty rank required")
    hf,f,_=rhf_analytic_forces(z,r,fixed_pivots=p,**kw)
    return hf.energy,f,p
