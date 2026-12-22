"""Exact, differentiable and physical integration regressions for PERC-ATG."""
from fractions import Fraction as F
import math
import pytest
import sympy as sp
import torch
from tope.quantum.perc import AdaptiveComplex
from tope.quantum.perc.arithmetic import (
    ArithmeticHamiltonian, ArithmeticGyrocell, ArithmeticHodge, AtomicSector,
    AtomicChart, AtomicAtlas, GeneratorModule, RationalAnchor, align_phase,
    compile_fermion_hamiltonian, coupled_harmonic, discover_dependencies,
    harmonic_pair, harmonic_product_coordinates, harmonic_triple,
    parallel_transport, polar_coefficients, projective_height, rational_reconstruct,
    sphere_moment, sphere_retract, spin_coupling, tangent_projection,
)
from tope.quantum.perc.atg_ccann import compiled_linear_messages
from tope.quantum.perc.mps_solver import ProductTerm, su2_dmrg
from tope.quantum.perc.correlated import molecular_su2_dmrg
from tope.quantum.perc.compression.spin_tree import spin_site, orbital_site, chain
from tope.quantum.perc.compression.reduced_benchmark_helpers import dense, hubbard, spin_pair

D=torch.float64

def test_modular_reconstruction_and_bad_prime():
    columns=[{'x':101},{'y':1},{'x':F(13,107),'y':F(17,29)}]
    cert=discover_dependencies(columns,exact_fallback=False)
    assert cert.rank==2 and cert.method=='modular'
    assert 101 in cert.primes_skipped and 107 in cert.primes_skipped
    assert cert.coordinates==((F(1),F(0),F(13,10807)),(F(0),F(1),F(17,29)))
    assert len(cert.primes_used)>1
    a=1234
    # numerator exceeds the symmetric reconstruction bound; use a larger modulus.
    q=10000019
    assert rational_reconstruct(a*pow(37,-1,q)%q,q)==F(a,37)
    assert discover_dependencies([{},{}]).rank==0
    with pytest.raises(ValueError):
        discover_dependencies(columns,primes=(101,),exact_fallback=False)
    assert discover_dependencies(columns,primes=(101,)).method=='exact-fallback'
    with pytest.raises(TypeError):
        discover_dependencies([{'x':.1}])
    with pytest.raises(ValueError):
        discover_dependencies(columns,max_entries=1)
    with pytest.raises(ValueError):
        discover_dependencies(columns,primes=(9,))


def test_operator_algebra_noncommutative_and_transfer():
    # Complete two-by-two matrix-unit algebra, with a redundant generator.
    keys=[(i,j) for i in range(2) for j in range(2)]
    mod=GeneratorModule.build([{k:1} for k in keys]+[{(0,0):1,(1,1):1}])
    assert mod.certificate.rank==4
    def mul(a,b):
        return {(a[0],b[1]):1} if a[1]==b[0] else {}
    table=mod.product_table(mul)
    assert table[0][1*4+2]==1 and table[3][2*4+1]==1
    bad=GeneratorModule.build([{(0,1):1},{(1,0):1}])
    with pytest.raises(ValueError):
        bad.product_table(mul)
    c=torch.randn(5,dtype=D,requires_grad=True)
    result=mod.reduce(c)
    result.square().sum().backward()
    assert torch.allclose(c.grad[-1],2*(result[0]+result[3]))
    assert projective_height([F(4,5),F(3,5)])==math.log(4)
    assert projective_height([8,6])==math.log(4)


def test_rational_atlas_and_cell():
    anchor=RationalAnchor.stereographic([F(1,2)])
    assert anchor.coordinates==(F(4,5),F(3,5))
    assert anchor.tensor().square().sum().item()==pytest.approx(1)
    a=GeneratorModule.build([{'x':1},{'y':1},{'x':2,'y':1}])
    b=GeneratorModule.build([{'x':1,'y':1},{'y':1}])
    atlas=AtomicAtlas()
    s=AtomicSector(26,2,0,'a');t=AtomicSector(26,2,0,'b')
    atlas.register(AtomicChart(s,a,(anchor,)))
    atlas.register(AtomicChart(t,b,(anchor,)))
    # Share a structural module with another charge/spin sector, not a
    # physical electronic map between the sectors.
    u=AtomicSector(26,3,1,'a')
    atlas.register(AtomicChart(u,a,(anchor,)))
    c=torch.tensor([2.,3.],dtype=D,requires_grad=True)
    assert torch.equal(atlas.transfer(s,t,c),torch.tensor([2.,1.],dtype=D))
    with pytest.raises(ValueError):
        atlas.transfer(s,u,c)
    cell=ArithmeticGyrocell(torch.tensor([[.1,0.],[0.,.2]],dtype=D),a)
    full=torch.tensor([1.,2.,3.],dtype=D,requires_grad=True)
    point,r,unit=cell.evaluate(torch.tensor([1.,2.],dtype=D),full)
    assert point.norm()<1 and torch.allclose(unit.norm(),torch.ones((),dtype=D))
    recovered=cell.reconstruct(r*unit)
    assert recovered['x'].item()==pytest.approx(7.) and recovered['y'].item()==pytest.approx(5.)
    (recovered['x']+recovered['y']).backward()
    assert torch.allclose(full.grad,torch.tensor([1.,1.,3.],dtype=D))


def test_differentiable_sphere_transport():
    x=torch.tensor([1.,0.,0.],dtype=D)
    y=torch.tensor([0.,1.,0.],dtype=D)
    v=torch.tensor([0.,3.,4.],dtype=D)
    w=parallel_transport(x,y,v)
    assert torch.allclose(w,torch.tensor([-3.,0.,4.],dtype=D))
    assert torch.allclose(parallel_transport(y,x,w),v)
    assert torch.allclose(w.norm(),v.norm())
    with pytest.raises(ValueError):
        parallel_transport(x,-x,v)
    params=torch.tensor([.8,.6,.2],dtype=D,requires_grad=True)
    assert torch.autograd.gradcheck(lambda p: parallel_transport(x,polar_coefficients(p)[1],v),(params,))
    q=sphere_retract(x,v,.1)
    assert torch.allclose(q.norm(),torch.ones((),dtype=D))
    z=torch.tensor([1.,0.],dtype=torch.complex128)
    target=torch.tensor([0.6j,.8],dtype=torch.complex128)
    vector=torch.tensor([1j,2.],dtype=torch.complex128)
    w=parallel_transport(z,target,vector)
    assert (target.conj()*w).sum().real.abs()<1e-12
    assert torch.allclose(w.norm(),vector.norm())
    assert torch.allclose(align_phase(z,target)[0],torch.tensor(.6,dtype=z.dtype))


def test_harmonic_and_spin_exact():
    # S^3 (4 real dimensions), normalized measure.
    x={(1,0,0,0):1};y={(0,1,0,0):1};constant={(0,0,0,0):1}
    h={(2,0,0,0):1,(0,2,0,0):-1}
    assert sphere_moment((2,0,0,0))==F(1,4)
    assert sphere_moment((2,2,0,0))==F(1,24)
    assert harmonic_pair(x,y)==0 and harmonic_pair(x,x)==F(1,4)
    assert harmonic_triple(x,x,constant)==F(1,4)
    assert harmonic_triple(x,x,h)==F(1,12)
    assert harmonic_triple(x,x,x)==0
    assert harmonic_product_coordinates(x,x,[constant,h])==(F(1,4),F(1,2))
    assert spin_coupling(1,1,1,-1,0,0)==sp.sqrt(2)/2
    assert spin_coupling(1,1,1,1,0,0)==0
    assert coupled_harmonic(x,x,h,(1,1,1,-1,0,0))==sp.sqrt(2)/24
    with pytest.raises(ValueError):
        harmonic_pair({(2,0,0,0):1},constant)


def test_hodge_topology_and_green():
    cycle=AdaptiveComplex.build(3,[(0,1),(1,2),(0,2)])
    disk=AdaptiveComplex.build(3,[(0,1,2)])
    assert ArithmeticHodge(cycle).betti()==(1,1)
    h=ArithmeticHodge(disk)
    assert h.betti()==(1,0,0)
    assert (h.boundary(1)@h.boundary(2)).nnz==0
    metrics=[torch.linspace(1.,2.,len(h.cells(k)),dtype=D) for k in range(3)]
    for k in range(3):
        L=h.laplacian(k,metrics);G=h.green(k,metrics)
        assert torch.allclose(L@G@L,L,atol=1e-10)
        assert torch.allclose(G@L@G,G,atol=1e-10)
    assert ArithmeticHodge(AdaptiveComplex.build(2)).betti()==(2,)


def test_exact_product_compile_live_weights_and_budget():
    I=torch.eye(2,dtype=D)
    X=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
    Z=torch.diag(torch.tensor([1.,-1.],dtype=D))
    obs=[(I,X),(Z,X),(I+Z,X),(torch.zeros_like(I),I)]
    c=torch.tensor([.1,.3,.7,.9],dtype=D,requires_grad=True)
    terms=tuple(ProductTerm(v,o) for v,o in zip(c,obs))
    plan=ArithmeticHamiltonian.compile(terms)
    assert plan.module.certificate.rank==2
    actual=dense(plan.terms());expected=dense(terms)
    assert torch.allclose(actual,expected,atol=1e-14)
    g,=torch.autograd.grad(actual.square().sum(),c,retain_graph=True)
    ref,=torch.autograd.grad(expected.square().sum(),c)
    assert torch.allclose(g,ref)
    changed=torch.tensor([2.,1.,-.3,.1],dtype=D)
    assert torch.allclose(dense(plan.terms(changed)),dense(tuple(ProductTerm(v,o) for v,o in zip(changed,obs))))
    with pytest.raises(ValueError):
        ArithmeticHamiltonian.compile([ProductTerm(1.,(.1*X,I))])
    with pytest.raises(ValueError):
        ArithmeticHamiltonian.compile(terms,max_entries=1)


def test_compiler_fermionic_words_and_dmrg():
    # Explicit three-body interaction n_0 n_1 n_2 is a generative word,
    # not a pairwise integral approximation.
    word=tuple((i,create) for i in range(3) for create in (True,False))
    plan=compile_fermion_hamiltonian(4,[(2.1,word),(.2,word)])
    assert plan.module.certificate.rank==1
    assert torch.trace(dense(plan.terms())).item()==pytest.approx(4.6)
    # Existing public solvers accept the new opt-in compiler engine.
    h=hubbard(2)
    result=molecular_su2_dmrg(h,[1,0,0,1],[[0.],[1.]],twoS=0,
                               engine='arithmetic',caps=(1,2),sweeps=3,refine_sweeps=0,
                               candidate_trees=[(0,1)],energy_tol=1e-8,
                               audit_reference={'energy':(4-math.sqrt(32))/2})
    assert abs(result.energy-(4-math.sqrt(32))/2)<1e-8
    h=spin_pair(2,0,1)*2
    r=su2_dmrg(h,[spin_site()]*2,[[0.],[1.]],target=(0,0,0),caps=(1,),
               engine='arithmetic',candidate_trees=[(0,1)],sweeps=3,
               audit_reference={'energy':-1.5})
    assert abs(r.energy+1.5)<1e-8


def test_existing_atg_messages_modular_path():
    cols=[{'x':1},{'x':2},{'y':1}]
    x=torch.randn(3,2,1,dtype=D,requires_grad=True)
    a=torch.eye(2,dtype=D);b=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
    ops=[a,2*a,b]
    e=compiled_linear_messages(cols,x,ops)
    m=compiled_linear_messages(cols,x,ops,method='modular')
    assert torch.allclose(e,m)
    assert torch.equal(torch.autograd.grad(e.sum(),x,retain_graph=True)[0],
                       torch.autograd.grad(m.sum(),x)[0])


def test_compiled_harmonic_frames_and_differentiable_contractions():
    from tope.quantum.perc.arithmetic import RationalHarmonicFrame,HarmonicCouplingPlan
    f=RationalHarmonicFrame.build(4,1)
    s=RationalHarmonicFrame.build(4,0)
    q=RationalHarmonicFrame.build(4,2)
    assert [len(x.basis) for x in (s,f,q)]==[1,4,9]
    plans=[HarmonicCouplingPlan.build(f,f,u) for u in (s,q)]
    p=torch.randn(7,4,dtype=D)
    p=p/p.norm(dim=-1,keepdim=True)
    a=torch.randn(4,dtype=D,requires_grad=True)
    b=torch.randn(4,dtype=D,requires_grad=True)
    result=sum(t.target.evaluate(p)@t.contract(a,b) for t in plans)
    ref=(f.evaluate(p)@a)*(f.evaluate(p)@b)
    assert torch.allclose(result,ref,atol=1e-12)
    assert torch.autograd.gradcheck(lambda x,y: sum(t.target.evaluate(p)@t.contract(x,y) for t in plans),(a,b))
    forbidden=HarmonicCouplingPlan.build(f,f,f)
    assert not forbidden.contract(a,b).any()
    with pytest.raises(ValueError):
        RationalHarmonicFrame.build(12,12,max_elements=1000)


def test_sparse_hodge_action_and_gradients():
    h=ArithmeticHodge(AdaptiveComplex.build(4,[(0,1,2),(1,2,3)]))
    metrics=[torch.linspace(1.,2.,len(h.cells(k)),dtype=D,requires_grad=True) for k in range(3)]
    for k in range(3):
        f=torch.randn(len(h.cells(k)),3,dtype=D,requires_grad=True)
        a=h.laplacian_action(k,metrics,f)
        b=h.laplacian(k,metrics)@f
        assert torch.allclose(a,b,atol=1e-12)
        ag=torch.autograd.grad(a.square().sum(),[*metrics,f],allow_unused=True,retain_graph=True)
        bg=torch.autograd.grad(b.square().sum(),[*metrics,f],allow_unused=True)
        for x,y in zip(ag,bg):
            assert (x is None and y is None) or torch.allclose(x,y,atol=1e-9)


def test_compiler_spherical_route():
    h=spin_pair(2,0,1)
    plan=ArithmeticHamiltonian.compile(h)
    r,u=plan.sphere()
    assert torch.allclose(dense(plan.spherical_terms(r,u)),dense(h),atol=1e-14)
    c=plan.coefficients.clone().requires_grad_()
    r,u=plan.sphere(c)
    loss=dense(plan.spherical_terms(r,u)).square().sum()
    baseline=dense(plan.terms(c)).square().sum()
    assert torch.allclose(torch.autograd.grad(loss,c,retain_graph=True)[0],
                          torch.autograd.grad(baseline,c)[0],atol=1e-14)
    result=plan.solve([spin_site()]*2,[[0.],[1.]],coefficient_sphere=(r.detach(),u.detach()),
                      target=(0,0,0),caps=(1,),candidate_trees=[(0,1)],sweeps=3,
                      audit_reference={'energy':-.75})
    assert abs(result.energy+.75)<1e-10


def test_connected_manybody_frontend():
    from tope.quantum.perc import compile_connected_interactions
    # 3-body diagonal + Hermitian conditional excitation. Both coefficients
    # remain continuous and differentiable, without Coulomb integrals.
    g=torch.tensor(2.3,dtype=D,requires_grad=True)
    k=torch.tensor(.7,dtype=D,requires_grad=True)
    rows=(0,1,2);cols=(0,1,2)
    plan=compile_connected_interactions(3,[(rows,cols,g),((0,1,2),(0,1,4),k)],
                                        one_body=torch.eye(3,dtype=D),constant=.2)
    H=dense(plan.terms())
    assert H.shape==(64,64) and torch.allclose(H,H.T,atol=1e-14)
    word=lambda r,c: tuple((i,True) for i in r)+tuple((i,False) for i in reversed(c))
    ref=compile_fermion_hamiltonian(6,[(g,word(rows,cols)),(k/2,word((0,1,2),(0,1,4))),
        (k/2,word((0,1,4),(0,1,2))),(.2,())]+
        [(1.,((i,True),(i,False))) for i in range(6)])
    assert torch.allclose(H,dense(ref.terms()),atol=1e-14)
    assert torch.isfinite(torch.autograd.grad(H.square().sum(),g,retain_graph=True)[0])
    assert torch.isfinite(torch.autograd.grad(H.square().sum(),k)[0])
    with pytest.raises(ValueError):
        compile_connected_interactions(2,[((0,1),(0,2),1.)])
