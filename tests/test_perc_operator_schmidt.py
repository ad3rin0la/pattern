import numpy as np
import pytest
import torch
import json
from pathlib import Path
from tope.quantum.perc.compression.operator_schmidt import (gram_environments, schmidt_cut, collective_tree, collective_dense, compress_tree, choose_rank, WorkspaceLimit, SchmidtSU2, ProjectedEnvironment, ProjectedSU2, prune_state_sectors,joint_schmidt_search, charge_labels)
from tope.quantum.perc.compression.weighted_complementary import weighted_tree, dense_audit, WeightedEnvironment, GroupedWigner, build_weighted, WeightedSU2
from tope.quantum.perc.compression.direct_integrals import IntegralColumns
from tope.quantum.perc.compression.spin_tree import balanced,orbital_site
from tope.quantum.perc.compression.su2_dmrg import D
from tope.quantum.perc.compression.metal_benchmark import unpack

@pytest.fixture(scope='session')
def kernel(tmp_path_factory):
    return GroupedWigner(build_weighted(tmp_path_factory.mktemp('schmidt')/'weighted.so'),allow_fallback=True)

def source(n):
    gen=torch.Generator().manual_seed(61+n);h=torch.randn(n,n,generator=gen,dtype=D);h=(h+h.T)/2;L=torch.randn(3,n,n,generator=gen,dtype=D)*.1;L=(L+L.transpose(1,2))/2;return IntegralColumns.dense(h,torch.einsum('xpq,xrs->pqrs',L,L),.2)

def metal():
    row=json.loads(Path(__import__('tope.quantum.perc.compression.metal_benchmark',fromlist=['__file__']).__file__).with_name('metal_integrals.json').read_text())[0];h,g=unpack(row);return IntegralColumns.dense(h,g,0.)

def test_physical_spectrum(kernel):
    H=weighted_tree(source(3),balanced(range(3)),kernel);G,E=gram_environments(H);A=dense_audit(H);n=3;l,r=H.children[-1];dl=4;dr=16
    s=torch.linalg.svdvals(A.reshape(dl,dr,dl,dr).permute(0,2,1,3).reshape(dl*dl,dr*dr))/2**n;v=schmidt_cut(G[l],E[l],l).singular_values
    torch.testing.assert_close(torch.tensor(v[:len(s)]),s[:len(v)],atol=5e-8,rtol=1e-9)
    assert abs(G[-1][H.root,H.root]-float(A.square().sum()/4**n))<1e-10
    with pytest.raises(WorkspaceLimit):gram_environments(H,workspace=1)

def test_scalar_operator_compression(kernel):
    H=weighted_tree(metal(),balanced(range(4)),kernel);Z,report=collective_tree(H,budget=.01,force_root=True,local_exact=False);A=dense_audit(H);B=collective_dense(Z)
    assert report['root_accepted'] and report['root_rank']<H.channels[H.children[-1][0]]
    assert abs(float((A-B).norm())-report['root_residual_frobenius'])<1e-9
    assert float((A-B).norm())<=.01+1e-10 and float((B-B.T).norm())<1e-9
    I=torch.eye(4,dtype=D);S=torch.zeros(4,4,dtype=D);S[2,1]=1;Q=torch.diag(torch.tensor([0.,1.,1.,2.],dtype=D))
    def total(o):
        out=0
        for i in range(4):
            x=o if i==0 else I
            for j in range(1,4):x=torch.kron(x,o if j==i else I)
            out=out+x
        return out
    assert float((B@total(S)-total(S)@B).norm())<1e-8
    assert float((B@total(Q)-total(Q)@B).norm())<1e-8
    with pytest.raises(ValueError,match='rank cap'):collective_tree(H,budget=1e-8,rank_cap=1)

def test_bond_projection_bound(kernel):
    H=weighted_tree(metal(),balanced(range(4)),kernel);Z,r=compress_tree(H,budget=.1,accept_growth=True);assert sum(Z.channels)<sum(H.channels);assert float((dense_audit(H)-dense_audit(Z)).norm())<=r['operator_bound']+1e-8

def test_collective_sweep(kernel):
    s=source(3);t=(2,(0,1));H=weighted_tree(s,t,kernel);Z,r=collective_tree(H,budget=1e-8,force_root=True);assert float((dense_audit(H)-collective_dense(Z)).norm())<1e-9
    for target in [(2,0,0),(2,2,2),(3,1,1)]:
        m=SchmidtSU2([orbital_site()]*3,t,target,2,native_kernel=kernel);assert abs(m.expectation(H)-m.expectation(Z))<1e-9;e=m.sweep(Z,2);assert abs(e-m.expectation(H))<1e-9

def test_projected_local_action(kernel):
    s=metal();t=balanced(range(4));H=weighted_tree(s,t,kernel);m=WeightedSU2([orbital_site()]*4,t,(4,0,0),2,native_kernel=kernel);a=WeightedEnvironment(m,H);b=ProjectedEnvironment(m,H,projection_mode='irrep');p=sum(x.numel() for x in m.root.blocks.values());v=torch.randn(p,dtype=D);u=a.local_action(m.root)(v);z=b.local_action(m.root)(v);torch.testing.assert_close(u,z,atol=1e-9,rtol=1e-10)
    assert b.projection_records[-1]['accepted']
    # Force bounded streaming path for projected map; same result.
    b=ProjectedEnvironment(m,H,projection_mode='irrep',max_action_jobs=2,batch_jobs=2);torch.testing.assert_close(u,b.local_action(m.root)(v),atol=1e-9,rtol=1e-10)

def test_projected_sweep_and_prune(kernel):
    H=weighted_tree(metal(),balanced(range(4)),kernel);m=ProjectedSU2([orbital_site()]*4,H.tree,(4,0,0),2,native_kernel=kernel);e=m.sweep(H,3);assert abs(e-m.expectation(H))<1e-9;assert any(x['accepted'] for x in m.projection_records)
    z,rows=prune_state_sectors(m,discarded_weight=1e-6);assert rows and z.resources([[0.],[1.],[2.],[3.]])['reduced_parameters']<m.resources([[0.],[1.],[2.],[3.]])['reduced_parameters'];assert abs(z.expectation(H)-e)<1e-6

def test_joint_audit(kernel):
    s=metal();m,H,r,rows,ref=joint_schmidt_search(s,[[0.],[1.],[2.],[3.]],target=(4,0,0),native_kernel=kernel,caps=(2,),operator_budgets=(.1,),state_budgets=(1e-6,),sweeps=2,refine_sweeps=0,energy_tol=1e-6,force_root=True)
    assert r['feasible'] and abs(m.expectation(s)-ref['energy'])<1e-6
    assert any(x.get('stage')=='collective' and not x['feasible'] for x in rows)

def test_pair_fixed_particle_bound(kernel):
    from tope.quantum.perc.compression.pair_schmidt import pair_collective
    H=weighted_tree(metal(),balanced(range(4)),kernel);A=dense_audit(H)
    for N in (4,6):
        Z,r=pair_collective(H,electrons=N,budget=.01,force=True);B=collective_dense(Z);ids=[i for i in range(256) if i.bit_count()==N]
        assert r['accepted'] and Z.bound_kind=='fixed_particle_pair_transfer' and r['bound']<=.01+1e-10
        assert float(torch.linalg.matrix_norm((A-B)[ids][:,ids],ord=2))<=r['bound']+1e-10
        assert float((B-B.T).norm())<1e-10
        assert r['blocks'][0]['magnetic_multiplicity']==1 and r['blocks'][1]['magnetic_multiplicity']==3
        assert r['pair_density_trace']==(6 if N==4 else 1)
        I=torch.eye(4,dtype=D);S=torch.zeros(4,4,dtype=D);S[2,1]=1;P=0
        for i in range(4):
            M=S if i==0 else I
            for j in range(1,4):M=torch.kron(M,S if i==j else I)
            P=P+M
        assert float((B@P-P@B).norm())<1e-10

def test_pair_native_reordered(kernel):
    from tope.quantum.perc.compression.pair_schmidt import pair_collective
    s=metal();H=weighted_tree(s,((3,1),(2,0)),kernel);Z,r=pair_collective(H,electrons=4,budget=0.,force=True);assert r['accepted']
    A=dense_audit(H);assert float((A-collective_dense(Z)).norm())<1e-10
    m=SchmidtSU2([orbital_site()]*4,H.tree,(4,0,0),2,native_kernel=kernel);assert abs(m.expectation(H)-m.expectation(Z))<1e-10;e=m.sweep(Z,2);assert abs(e-m.expectation(H))<1e-10

def test_exact_sparse_pair_zeros(kernel):
    from tope.quantum.perc.compression.pair_schmidt import pair_collective
    h=torch.zeros(4,4,dtype=D);g=torch.zeros((4,)*4,dtype=D)
    for i in range(4):g[i,i,i,i]=1.
    s=IntegralColumns.dense(h,g,.1);H=weighted_tree(s,balanced(range(4)),kernel);Z,r=pair_collective(H,electrons=4,budget=.1,force=True);assert r['accepted'] and r['bound']<1e-12;assert float((dense_audit(H)-collective_dense(Z)).norm())<1e-10

def test_selective_growth(kernel):
    from tope.quantum.perc.compression.selective_rank import grow_selective
    s=metal();H=weighted_tree(s,balanced(range(4)),kernel);m=SchmidtSU2([orbital_site()]*4,H.tree,(4,0,0),1,native_kernel=kernel);e=m.sweep(H,2);old=m.resources([[0.],[1.],[2.],[3.]])['reduced_parameters'];z,r=grow_selective(m,cap=4,local_limit=64,total_limit=old+8,noise=0.);assert r['additions'];assert r['final']['parameters']<=old+8;assert abs(z.expectation(H)-e)<1e-10
    z,r=grow_selective(m,cap=4,local_limit=64,total_limit=old+8);en=z.sweep(H,2);assert en<=e+1e-8
