import math,time
import torch
import pytest
from tope.quantum.perc.compression.reduced_benchmark_helpers import spin_pair,hubbard,dense,I,X,Z
from tope.quantum.perc.compression.spin_tree import spin_site,orbital_site,chain,balanced,cg
from tope.quantum.perc.compression.su2_dmrg import ProductTerm,_MPO,group_spinorbital_terms
from tope.quantum.perc.compression.reduced_engine import (recouple6,recouple9,reduced_expectation,MatrixFreeSU2,ReorderedSU2,rotate_right,observable_truncate,adaptive_reduced_dmrg,molecular_reduced_dmrg,reorder_mpo)
from tope.quantum.perc.compression.native_blocks import NativeGram,build_native
D=torch.float64

def test_wigner_recoupling():
    for a,b,c,J in [(1,1,1,1),(2,1,1,2),(1,2,2,1),(2,2,2,2)]:
        for x in range(abs(a-b),a+b+1,2):
            if not abs(x-c)<=J<=x+c:continue
            L=torch.einsum('abi,icd->abcd',cg(a,b,x),cg(x,c,J))
            for y in range(abs(b-c),b+c+1,2):
                if not abs(a-y)<=J<=a+y:continue
                R=torch.einsum('bci,aid->abcd',cg(b,c,y),cg(a,y,J))
                assert abs(float((L*R).sum())/(J+1)-recouple6(a,b,c,J,x,y))<1e-12
    assert abs(recouple9(1,0,1,1,0,1,0,0,0)-1)<1e-12

def test_reduced_non_singlet():
    m=MatrixFreeSU2([spin_site()]*3,(0,(1,2)),(0,1,1),cap=2)
    for terms in [spin_pair(3,0,2),[ProductTerm(1.,(Z,X,Z))],[ProductTerm(1.,(Z,I,I))]]:
        assert abs(float(reduced_expectation(m,terms))-m.expectation(terms))<1e-12

def test_lanczos_both_backends():
    h=sum((spin_pair(4,i,i+1) for i in range(3)),[]);ref=float(torch.linalg.eigvalsh(dense(h))[0])
    for backend in ('magnetic','reduced'):
        m=MatrixFreeSU2([spin_site()]*4,chain(range(4)),(0,0,0),cap=2,backend=backend)
        assert abs(m.sweep(h,3)-ref)<1e-10 and m.matvecs>0
        if backend=='reduced':assert m.max_magnetic_dimension==0

def test_two_node_and_recoupling():
    h=sum((spin_pair(6,i,i+1) for i in range(5)),[]);m=MatrixFreeSU2([spin_site()]*6,chain(range(6)),(0,0,0),cap=1);m.sweep(h,4);before=m.expectation(h)
    child=m.nodes[2];old=sum(child.sectors.values());m.expand_edge(child);assert sum(child.sectors.values())>old and abs(m.expectation(h)-before)<1e-10
    z=rotate_right(m,m.tree);assert abs(z.expectation(h)-before)<1e-10
    for i in range(5):assert abs(z.expectation(spin_pair(6,i,i+1))-m.expectation(spin_pair(6,i,i+1)))<1e-10
    z.canonicalize();assert abs(z.expectation(h)-before)<1e-10

def test_two_node_improves_and_audits():
    h=sum((spin_pair(6,i,i+1) for i in range(5)),[]);m=MatrixFreeSU2([spin_site()]*6,chain(range(6)),(0,0,0),cap=1);m.sweep(h,4);before=m.expectation(h)
    z,report=m.two_node_step(m.nodes[2].tree,h,1,observables={'spin':spin_pair(6,2,3)},tolerances={'spin':1e-10},energy_tol=1e-10)
    assert z.expectation(h)<=before+1e-10
    if not report['accepted']:assert abs(z.expectation(h)-report['reference']['energy'])<1e-10

def test_reordered_mpo_reduced():
    h=group_spinorbital_terms(hubbard(2));w=_MPO((torch.stack([t.coefficient*t.operators[0] for t in h])[None],torch.stack([t.operators[-1] for t in h])[:,None]));m=ReorderedSU2([orbital_site()]*2,(1,0),(2,0,0),backend='reduced')
    assert abs(float(reduced_expectation(m,w))-m.expectation(h))<1e-12
    assert abs(m.sweep(w,3)-(4-math.sqrt(32))/2)<1e-10
    assert abs(m.expectation(w)-m.expectation(h))<1e-12 and m.mpo_swap_reports[-1]['max_rank']<=6
    with pytest.raises(ValueError,match='rank cap'):reorder_mpo(w,m.sites,(1,0),max_rank=1)

def test_native_blocks(tmp_path):
    f=NativeGram(build_native(tmp_path/'reduced.so'));g=torch.Generator().manual_seed(5);a=[torch.randn(9,5,dtype=D,generator=g),torch.randn(3,5,dtype=D,generator=g)];assert torch.allclose(f(a,5),sum(x.T@x for x in a),atol=1e-12)
    m=MatrixFreeSU2([spin_site()]*4,chain(range(4)),(0,0,0),native_gram=f);h=spin_pair(4,0,1);v=m.expectation(h);m.canonicalize();assert abs(v-m.expectation(h))<1e-12

def test_observable_audit_and_external_reference():
    h=sum((spin_pair(6,i,i+1) for i in range(5)),[]);o={'pair':spin_pair(6,2,3)};r=adaptive_reduced_dmrg(h,[spin_site()]*6,torch.arange(6,dtype=D)[:,None],target=(0,0,0),observables=o,tolerances={'pair':1e-8},cap=3,compression_caps=(1,2),candidate_trees=[chain(range(6))],sweeps=4,rotation_budget=1,two_node_budget=1)
    assert abs(r.energy-float(torch.linalg.eigvalsh(dense(h))[0]))<1e-8 and r.errors['pair']<1e-8
    assert any(not z['feasible'] for z in r.records if 'feasible' in z)
    with pytest.raises(ValueError,match='no audited feasible'):adaptive_reduced_dmrg(spin_pair(2,0,1),[spin_site()]*2,[[0],[1]],target=(0,0,0),cap=1,candidate_trees=[(0,1)],audit_reference={'energy':-2.},rotation_budget=0)

def test_molecular_adapter():
    r=molecular_reduced_dmrg(hubbard(2),[1,0,0,1],[[0],[1]],twoS=0,cap=2,candidate_trees=[(0,1)],sweeps=2,rotation_budget=0)
    assert abs(r.energy-(4-math.sqrt(32))/2)<1e-10
