"""Four-way fixed-accuracy arithmetic/geometry ablation with independent FCI.

Run from repository root:
  python benchmarks/perc_arithmetic_gyrocomplex.py --isolated --output result.json
Uses fixed native spin-sector product Hamiltonian and same tree DMRG optimizer.
Geometry ablation adds topology candidates, not new physical interactions.
Independent determinant FCI uses the SAME integrals. Includes compilation cost.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import platform

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def run(systems, energy_tol, observable_tol, caps, sweeps):
    import torch
    from tope.quantum.perc import molecular_integrals
    from tope.quantum.perc.correlated import ao_to_mo, molecular_terms
    from tope.quantum.perc.arithmetic import ArithmeticHamiltonian
    from tope.quantum.perc.compression.spin_tree import orbital_site, chain, balanced, expect
    from tope.quantum.perc.compression.su2_dmrg import adaptive_su2_dmrg, group_spinorbital_terms
    from tope.quantum.perc.compression.metal_benchmark import reference,unpack
    from tope.quantum.perc.compression.benchmark_su2_dmrg import molecular
    from itertools import combinations
    torch.set_num_threads(1)
    D=torch.float64

    def hydrogen(n):
        coords=torch.zeros(n,3,dtype=D)
        coords[:,2]=torch.arange(n,dtype=D)*1.8
        ints=molecular_integrals([1]*n,coords)
        ev,V=torch.linalg.eigh(ints.overlap)
        C=(V/ev.sqrt())@V.T
        h,g=ao_to_mo(ints.core,ints.eri,C)
        pairs=[(i,j) for i in range(n) for j in range(i+1)]
        row=dict(system=f'H{n} STO-3G',n=n,na=n//2,nb=n//2,twoS=0,
                 h=[float(h[i,j]) for i,j in pairs],
                 g=[float(g[i,j,k,l]) for a,(i,j) in enumerate(pairs) for k,l in pairs[:a+1]],
                 ec=float(ints.constant))
        return row,coords,'atom-centred symmetric orthogonalized AO indices; 1.8 bohr spacing'

    cases={}
    for n in (2,4):
        if f'h{n}' in systems:
            cases[f'h{n}']=hydrogen(n)
    if 'fe2s2' in systems:
        row=next(r for r in json.loads((ROOT/'tope/quantum/perc/compression/metal_integrals.json').read_text())
                 if r['system'].startswith('Fe2S2'))
        cases['fe2s2']=(row,torch.arange(row['n'],dtype=D)[:,None],
                        'archived integrals, orbital index coordinates only (no chemical geometry)')
    if 'hubbard' in systems:
        # A two-dimer Hubbard control. Site order mismatches physical proximity.
        n=4
        h=torch.zeros(n,n,dtype=D);g=torch.zeros((n,)*4,dtype=D)
        for i,j in ((0,2),(1,3)):
            h[i,j]=h[j,i]=-1.
        for i in range(n):
            g[i,i,i,i]=4.
        pairs=[(i,j) for i in range(n) for j in range(i+1)]
        row=dict(system='Two nonlocal Hubbard dimers',n=n,na=2,nb=2,twoS=0,
                 h=[float(h[i,j]) for i,j in pairs],
                 g=[float(g[i,j,k,l]) for a,(i,j) in enumerate(pairs) for k,l in pairs[:a+1]],ec=0.)
        cases['hubbard']=(row,torch.tensor([[0.],[10.],[1.],[11.]],dtype=D),
                          'two disjoint interacting dimers; physical pairs (0,2),(1,3)')
    output=dict(torch=torch.__version__,platform=platform.platform(),threads=1,
                accuracy=dict(energy_hartree=energy_tol,charge_and_spin=observable_tol),
                caps=caps,sweeps=sweeps,
                method='Existing compact product terms and SU2 tree DMRG for all modes; '
                       'arithmetic modes additionally compile exact dependencies; '
                       'geometric modes search chain, balanced and distance-derived tree; joint mode also reconstructs live weights from their coefficient sphere; '
                       'all candidates audited against independent determinant FCI.',
                results=[])
    for name,(row,positions,geometry) in cases.items():
        t0=time.perf_counter()
        state,refops,E,dim,spin_dim=reference(row)
        # Existing PERC compaction already merges bit-identical product words.
        H,obs=molecular(row)
        targets={k:float(expect(state,refops[k])) for k in obs}
        audit={'energy':E-row['ec'],**targets}
        target=(row['na']+row['nb'],row['twoS'],row['na']-row['nb'])
        n=row['n'];sites=[orbital_site()]*n
        h,g=unpack(row)
        raw=group_spinorbital_terms(molecular_terms(torch.tensor(h,dtype=D),torch.tensor(g,dtype=D)))
        ref_s=time.perf_counter()-t0
        t0=time.perf_counter()
        plan=ArithmeticHamiltonian.compile(H,max_entries=2_000_000)
        compiled=plan.terms()
        compile_s=time.perf_counter()-t0
        cert=plan.module.certificate
        # A topology derived exclusively from positions, not FCI.
        base=chain(range(n))
        def geo_cluster(ids):
            if len(ids)==1:
                return ids[0]
            # Greedy nearest-cluster linkage below, ties reproducibly ordered.
            clusters=list(ids);distance=torch.cdist(positions,positions)
            from tope.quantum.perc.compression.spin_tree import leaves
            while len(clusters)>1:
                i,j=min(combinations(range(len(clusters)),2),
                        key=lambda p:(float(distance[list(leaves(clusters[p[0]]))][:,list(leaves(clusters[p[1]]))].mean()),p))
                pair=(clusters[i],clusters[j])
                clusters=[a for k,a in enumerate(clusters) if k not in (i,j)]+[pair]
            return clusters[0]
        geo=tuple(dict.fromkeys((base,balanced(range(n)),geo_cluster(list(range(n))))))
        # Freeze all inputs before measuring solve; common reference time
        # reported separately. Arithmetic compilation charged once per mode.
        case=dict(system=row['system'],geometry=geometry,reference_energy=E,
                  determinant_dimension=dim,spin_dimension=spin_dim,
                  raw_term_count=len(raw),existing_compact_terms=len(H),
                  arithmetic_rank=cert.rank,local_arithmetic_ranks=plan.local_ranks,
                  certificate_method=cert.method,primes_used=cert.primes_used,
                  compile_seconds=compile_s,reference_setup_seconds=ref_s,
                  modes=[])
        for mode,arithmetic,geometric in (
            ('numerical',False,False),('geometric',False,True),
            ('arithmetic',True,False),('joint',True,True)
        ):
            t0=time.perf_counter()
            chosen=compiled if arithmetic else H
            result=dict(mode=mode,terms=len(chosen),
                        candidate_trees=len(geo) if geometric else 1)
            if arithmetic and geometric:
                # Instantiate the joint Hamiltonian from its continuous
                # hyperspherical coefficient fiber, without quantization.
                radius,direction=plan.sphere()
                chosen=plan.spherical_terms(radius,direction)
                result['sphere_roundtrip_max_abs']=float((radius*direction-plan.weights()).abs().max())
                result['sphere_dimension']=direction.numel()-1
            try:
                r=adaptive_su2_dmrg(chosen,sites,positions,
                    target=target,observables=obs,tolerances={k:observable_tol for k in obs},
                    energy_tol=energy_tol,caps=caps,candidate_trees=geo if geometric else (base,),
                    sweeps=sweeps,refine_sweeps=1,local_limit=512,local_elements=3_000_000,
                    batch=64,audit_reference=audit)
                solve_seconds=time.perf_counter()-t0
                # Always re-audit the original product Hamiltonian and FCI
                # observables, not the approximant or high-cap solver itself.
                original=r.model.expectation(H)+row['ec']
                error=abs(original-E)
                oerrors={k:abs(r.model.expectation(op)-targets[k]) for k,op in obs.items()}
                result.update(passed=error<=energy_tol and max(oerrors.values(),default=0.)<=observable_tol,
                              total_energy=original,error_hartree=error,
                              compiled_energy_error=abs(original-(r.energy+row['ec'])),
                              max_observable_error=max(oerrors.values(),default=0.),
                              observable_errors=oerrors,cap=r.model.cap,tree=repr(r.model.tree),
                              **r.model.resources(positions),local_solves=r.model.local_solves,
                              solve_seconds=solve_seconds,check_seconds=time.perf_counter()-t0-solve_seconds,
                              total_seconds=time.perf_counter()-t0+(compile_s if arithmetic else 0.))
            except (ValueError,RuntimeError) as exc:
                result.update(passed=False,error=str(exc),total_seconds=time.perf_counter()-t0+(compile_s if arithmetic else 0.))
            case['modes'].append(result)
            print(json.dumps(dict(system=row['system'],**result)),flush=True)
        output['results'].append(case)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--isolated',action='store_true')
    p.add_argument('--systems',nargs='+',choices=('h2','h4','fe2s2','hubbard'),default=['h2','h4','fe2s2','hubbard'])
    p.add_argument('--energy-tol',type=float,default=1e-5)
    p.add_argument('--observable-tol',type=float,default=1e-4)
    p.add_argument('--caps',type=int,nargs='+',default=[1,2,4])
    p.add_argument('--sweeps',type=int,default=6)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.isolated:
        from perc_cpu import isolate
        isolate()
    r=run(a.systems,a.energy_tol,a.observable_tol,a.caps,a.sweeps)
    s=json.dumps(r,indent=2)+'\n'
    if a.output:
        a.output.write_text(s)
    else:
        print(s)
    return int(not all(m['passed'] for row in r['results'] for m in row['modes']))


if __name__=='__main__':
    raise SystemExit(main())
