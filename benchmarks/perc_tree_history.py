"""Run with python -m benchmarks.perc_tree_history. Atomic units except Cu model."""
if __name__ == "__main__":
    from benchmarks.perc_cpu import isolate
    isolate()
import torch
from tope.quantum.perc.integrals import molecular_integrals
from tope.quantum.perc.correlated import molecular_terms, ao_to_mo
from tope.quantum.perc.compression.spin_tree import orbital_site, balanced, spin_site
from tope.quantum.perc.compression.su2_dmrg import group_spinorbital_terms, ProductTerm
from tope.quantum.perc.compression.reduced_benchmark_helpers import spin_pair, dense
from tope.quantum.perc.tree_history import Chart, reference, TreeProvider


def molecule(coords):
    n = len(coords)
    r = [[x,0.,0.] for x in coords]
    ints = molecular_integrals([1]*n,r,charge=n-2)
    d,u = torch.linalg.eigh(ints.overlap)
    z = (u*d.rsqrt())@u.T
    terms = molecular_terms(*ao_to_mo(ints.core,ints.eri,z),threshold=1e-13)
    grouped = group_spinorbital_terms(terms)
    # Small control only: one alpha and one beta electron.
    ids = [i for i in range(4**n) if sum((i>>j)&1 for j in range(0,2*n,2))==1
           and sum((i>>j)&1 for j in range(1,2*n,2))==1]
    return grouped, float(ints.constant), torch.linalg.eigvalsh(dense(grouped)[ids][:,ids])[0]


def copper(j):
    # Alternating Cu(II) spin-1/2 exchange model, in units of J1.
    terms = [ProductTerm(t.coefficient*w,t.operators)
             for i,w in enumerate([1.,j,1.,j]) for t in spin_pair(4,i,(i+1)%4)]
    return terms,0.,torch.linalg.eigvalsh(dense(terms))[0]


def scan(name, points, sites, target):
    n = len(sites)
    model = reference(points[0][0],sites,torch.arange(n)[:,None].double(),
                      target=target,caps=(4,),candidate_trees=[balanced(range(n))])
    provider = TreeProvider(Chart(model),lambda i:[points[i][0]],tol=2e-6,sweeps=5)
    history = None
    for i,(_,offset,ref) in enumerate(points):
        history = provider.evaluate(i,history)
        e = history.energies[0]
        replay = provider.evaluate(i,history)
        print(name,i,float(e+offset),float(abs(e-ref)),len(history.pivots),len(replay.pivots),flush=True)
        torch.testing.assert_close(e,ref,atol=2e-6,rtol=0)


if __name__=='__main__':
    torch.set_num_threads(1)
    scan("H2",[molecule([0.,r]) for r in (1.4,3.,6.)],[orbital_site()]*2,(2,0,0))
    scan("linear-H3+",[molecule([-2.,x,2.]) for x in (-.5,0.,.5)],[orbital_site()]*3,(2,0,0))
    scan("Cu4-model",[copper(j) for j in (.2,1.,2.)],[spin_site()]*4,(0,0,0))
