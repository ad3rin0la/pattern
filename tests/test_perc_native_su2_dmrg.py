import math
import torch
from tope.quantum.perc.compression.spin_tree import spin_site, orbital_site, balanced, chain
from tope.quantum.perc.compression.su2_dmrg import SU2TreeDMRG, ProductTerm, adaptive_su2_dmrg, molecular_su2_dmrg, _prepare
D=torch.float64
I=torch.eye(2,dtype=D);X=torch.tensor([[0.,1.],[1.,0.]],dtype=D);Z=torch.diag(torch.tensor([-1.,1.],dtype=D));J=torch.tensor([[0.,-1.],[1.,0.]],dtype=D)

def spin_pair(n,i,j):
    out=[]
    for coef,o in [(0.25,X),(-0.25,J),(0.25,Z)]:
        a=[I]*n;a[i]=a[j]=o;out.append(ProductTerm(coef,tuple(a)))
    return out

def dense(terms):
    ans=0
    for t in terms:
        v=t.operators[0]
        for w in t.operators[1:]:v=torch.kron(v.contiguous(),w.contiguous())
        ans=ans+t.coefficient*v
    return ans

def jw(n,factors):
    eye=I;z=-Z;a=torch.tensor([[0.,1.],[0.,0.]],dtype=D);r=[eye.clone() for _ in range(n)]
    for i,cr in factors:
        for j in range(i):r[j]=r[j]@z
        r[i]=r[i]@(a.T if cr else a)
    return tuple(r)

def hubbard(n,U=4.,edges=None):
    edges=edges or [(i,i+1) for i in range(n-1)];out=[]
    for i,j in edges:
        for s in range(2):
            for a,b in ((i,j),(j,i)):out.append(ProductTerm(-1.,jw(2*n,[(2*a+s,True),(2*b+s,False)])))
    for i in range(n):out.append(ProductTerm(U,jw(2*n,[(2*i,True),(2*i,False),(2*i+1,True),(2*i+1,False)])))
    return out

def test_spin():
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);s2=[ProductTerm(.75*n,(I,)*n)]+[ProductTerm(2*t.coefficient,t.operators) for i in range(n) for j in range(i+1,n) for t in spin_pair(n,i,j)]
    model=SU2TreeDMRG([spin_site()]*n,chain(range(n)),(0,0,0),cap=2);e=model.sweep(h,4)
    assert abs(e-float(torch.linalg.eigvalsh(dense(h))[0]))<1e-10
    assert abs(model.expectation(s2))<1e-10
    before=model.expectation(h);model.canonicalize();assert abs(before-model.expectation(h))<1e-10

def test_hubbard():
    h=hubbard(2);r=molecular_su2_dmrg(h,[1,0,0,1],[[0.],[1.]],twoS=0,caps=(1,2),sweeps=3,refine_sweeps=0,candidate_trees=[(0,1),(1,0)])
    assert abs(r.energy-(4-math.sqrt(32))/2)<1e-10

def test_nonlocal():
    n=6; pairs=[(0,3),(1,4),(2,5)];h=sum((spin_pair(n,i,j) for i,j in pairs),[]);corr=torch.zeros(n,n,dtype=D)
    for i,j in pairs:corr[i,j]=corr[j,i]=1
    obs={f'p{i}':spin_pair(n,a,b) for i,(a,b) in enumerate(pairs)}
    r=adaptive_su2_dmrg(h,[spin_site()]*n,torch.arange(n,dtype=D)[:,None],target=(0,0,0),observables=obs,tolerances={k:1e-8 for k in obs},caps=(1,2),candidate_trees=[chain(range(n)),((0,3),((1,4),(2,5)))],correlation=corr,cells=pairs,sweeps=6,refine_sweeps=1)
    assert abs(r.energy+2.25)<1e-9
    assert all(abs(v+.75)<1e-9 for v in r.observables.values())
    assert r.model.tree==((0,3),((1,4),(2,5)))

def test_parity_reorder():
    # compare every grouped product term transformed by arbitrary orbital swap
    from tope.quantum.perc.compression.spin_tree import _permutation
    from tope.quantum.perc.compression.su2_dmrg import group_spinorbital_terms
    sites=[orbital_site()]*3;order=(2,0,1);idx,sign=_permutation(sites,order)
    for t in group_spinorbital_terms(hubbard(3)):
        c,w=_prepare([t],sites,order);v=ProductTerm(float(c[0]),tuple(w[i][0] for i in order));ref=dense([t]);a=ref[idx][:,idx]*sign[:,None]*sign[None,:]
        assert torch.allclose(dense([v]),a)

def test_truncation_audit():
    n=6;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);obs={'local':spin_pair(n,2,3)}
    r=adaptive_su2_dmrg(h,[spin_site()]*n,torch.arange(n,dtype=D)[:,None],target=(0,0,0),observables=obs,tolerances={'local':1e-9},energy_tol=1e-9,caps=(1,3),candidate_trees=[chain(range(n))],sweeps=6,refine_sweeps=0)
    assert abs(r.energy-float(torch.linalg.eigvalsh(dense(h))[0]))<1e-9
    assert any(not z['feasible'] for z in r.records)
    assert r.errors['energy']<=1e-9

def test_mpo_direct():
    from tope.quantum.perc.compression.su2_dmrg import _MPO
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);k=len(h)
    a=torch.stack([t.coefficient*t.operators[0] for t in h])[None];b=[]
    for i in range(1,n-1):
        w=torch.zeros(k,k,2,2,dtype=D)
        for j,t in enumerate(h):w[j,j]=t.operators[i]
        b.append(w)
    c=torch.stack([t.operators[-1] for t in h])[:,None];mpo=_MPO((a,*b,c))
    r=adaptive_su2_dmrg(mpo,[spin_site()]*n,torch.arange(n,dtype=D)[:,None],target=(0,0,0),caps=(1,2),candidate_trees=[balanced(range(n)),chain(range(n))],sweeps=4,refine_sweeps=0)
    assert abs(r.energy-float(torch.linalg.eigvalsh(dense(h))[0]))<1e-10
    assert abs(r.model.expectation(mpo)-r.model.expectation(h))<1e-10

def test_pilot_topology_and_large_state():
    n=6;pairs=[(0,3),(1,4),(2,5)];h=sum((spin_pair(n,i,j) for i,j in pairs),[])
    obs={(i,j):spin_pair(n,i,j) for i in range(n) for j in range(i+1,n)}
    r=adaptive_su2_dmrg(h,[spin_site()]*n,torch.arange(n,dtype=D)[:,None],target=(0,0,0),caps=(1,2),candidate_trees=[chain(range(n))],pair_observables=obs,sweeps=5,refine_sweeps=0)
    assert abs(r.energy+2.25)<1e-9 and len({z['tree'] for z in r.records})>1
    # Hilbert dimension 2^20; no global reference or state constructed.
    n=20;h=sum((spin_pair(n,i,i+1) for i in range(0,n,2)),[])
    m=SU2TreeDMRG([spin_site()]*n,balanced(range(n)),(0,0,0),cap=1,local_limit=256)
    assert abs(m.sweep(h,4)+7.5)<1e-9

def test_external_reference_rejects():
    import pytest
    h=spin_pair(2,0,1)
    with pytest.raises(ValueError,match='no audited feasible'):
        adaptive_su2_dmrg(h,[spin_site()]*2,[[0.],[1.]],target=(0,0,0),caps=(1,),candidate_trees=[(0,1)],sweeps=2,audit_reference={'energy':-1.})
