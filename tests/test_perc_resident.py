import pytest
import torch

from tope.quantum.perc.execution import Execution, available_devices
from tope.quantum.perc.mps_solver import ProductTerm, two_site_dmrg
from tope.quantum.perc.resident import ProductPlan, GraphCache, audited_weighted_product
from tope.quantum.perc.resident_md import ResidentVerlet, RHFProvider


@pytest.fixture(params=["cpu", "cuda"])
def run(request):
    if request.param not in available_devices():
        pytest.skip("device unavailable")
    return Execution(request.param)


def test_compiled_recycled_sweeps(run):
    z = torch.diag(torch.tensor([1., -1.], dtype=torch.double))
    x = torch.tensor([[0.,1.],[1.,0.]], dtype=torch.double)
    eye = torch.eye(2, dtype=torch.double)
    terms = [ProductTerm(-.3, (x,eye,eye)), ProductTerm(-.4,(x,eye,eye)),
             ProductTerm(-1.,(z,z,eye)), ProductTerm(-1.,(eye,z,z)),
             ProductTerm(-.2,(eye,eye,x))]
    plan = ProductPlan(terms, run)
    assert plan.unique == len(terms)-1
    weights = [t.coefficient for t in terms]
    graph = GraphCache(enabled=False)
    e, states, _ = two_site_dmrg(plan, [0]*3, execution=run,
                                  coefficients=weights, graph=graph, sweeps=5)
    ref, _, _ = two_site_dmrg(terms, [0]*3, sweeps=5)
    torch.testing.assert_close(e.cpu(), ref, atol=1e-9, rtol=1e-9)
    weights[-1] = -.5
    changed = [ProductTerm(w,t.operators) for w,t in zip(weights,terms)]
    warm, new, _ = two_site_dmrg(plan, [0]*3, execution=run,
         coefficients=weights, initial_tensors=states, sweeps=5)
    cold, _, _ = two_site_dmrg(changed, [0]*3, execution=run, sweeps=5)
    torch.testing.assert_close(warm, cold, atol=1e-9, rtol=1e-9)
    assert all(t.device.type == run.device.type for t in new)


def test_precision_fallback(run):
    a = run.tensor(torch.tensor([[1.00000001,2.], [3.,4.]], dtype=torch.double))
    w = run.tensor(torch.tensor([.1,.2], dtype=torch.double))
    expected = (a.T*w) @ a
    actual, error, accepted = audited_weighted_product(a,a,w,mixed=True,atol=0)
    assert not accepted and error > 0
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_graph_replay(run):
    cache = GraphCache(enabled=True)
    a = run.tensor(torch.arange(12,dtype=torch.double).reshape(3,4))
    b = run.tensor(torch.arange(6,dtype=torch.double).reshape(3,2))
    w = a.new_tensor([1.,2.,3.])
    first, _, _ = audited_weighted_product(a,b,w,graph=cache)
    saved = first.clone()
    second, _, _ = audited_weighted_product(a+1,b,w*2,graph=cache)
    torch.testing.assert_close(first,saved)
    torch.testing.assert_close(second,((a+1).T*(w*2))@b)
    if run.device.type == "cuda":
        assert cache.captures == 1 and cache.replays == 2
    else:
        assert cache.captures == cache.replays == 0


def test_resident_harmonic_verlet(run):
    def provider(r, previous):
        return .5*r.square().sum(), -r, 1 if previous is None else previous+1
    md = ResidentVerlet(run,provider,[1.],.01)
    initial = md.initialize([[1.,0.,0.]],[[0.,0.,0.]]).total
    for _ in range(100):
        state = md.step()
    assert state.electronic == 101
    assert state.positions.device.type == run.device.type
    assert abs(float(state.total-initial)) < 2e-5


def test_resident_rhf_md(run):
    md = ResidentVerlet(run,RHFProvider([1,1],run),[1836.,1836.],.1)
    initial = md.initialize([[0.,0.,0.],[0.,0.,1.4]],
                            [[0.,0.,-.0001],[0.,0.,.0001]])
    state = md.step()
    assert state.electronic.density.device.type == run.device.type
    assert state.forces.device.type == run.device.type
    assert float(state.electronic.residual) <= 1e-10
    assert abs(float(state.total-initial.total)) < 1e-7


def test_resident_correlated_tree(run):
    from tope.quantum.perc.resident_md import TreeProvider
    from tope.quantum.perc.gradients import device_tree_forces
    provider = TreeProvider([1,1],run)
    r = run.tensor(torch.tensor([[0.,0.,0.],[0.,0.,1.4]], dtype=torch.double))
    e, force, state = provider(r,None)
    tree = provider.cache["tree"]
    assert all(a.device.type == run.device.type for a in tree.cores.values())
    displaced = r.clone()
    displaced[1,2] += .01
    next_e, next_f, _ = provider(displaced,state)
    assert provider.cache["tree"] is tree
    ref_e, ref_f = device_tree_forces([1,1],displaced,run)
    torch.testing.assert_close(next_e,ref_e,atol=1e-9,rtol=1e-9)
    torch.testing.assert_close(next_f,ref_f,atol=1e-7,rtol=1e-7)
    model = provider.export()
    assert all(b.device.type == "cpu" for n in model.nodes for b in n.blocks.values())


def test_compiled_complementary_blocks(run):
    from tope.quantum.perc.resident import ReducedPlan
    blocks = {i: run.tensor(torch.arange(12,dtype=torch.double).reshape(3,2,2)+i)
              for i in range(4)}
    weights = run.tensor(torch.tensor([.5,-1.,2.],dtype=torch.double))
    plan = ReducedPlan(blocks,run,batch=2)
    for factor in (1.,2.):
        current = {k: v*factor for k,v in blocks.items()}
        result = plan.reduce(weights,current)
        for k,v in current.items():
            torch.testing.assert_close(result[k],torch.einsum("t,tij->ij",weights,v))
    assert not plan.compatible({0:blocks[0]},run,batch=2)


def test_staged_transfer_and_local_matrix(run):
    from tope.quantum.perc.compression.transfer_kernels import transfer, product_local_matrix
    rng = torch.Generator().manual_seed(21)
    def rnd(*shape):
        return run.tensor(torch.randn(*shape,generator=rng,dtype=torch.double))
    l,r,c,d = rnd(5,2,2),rnd(5,3,3),rnd(2,3,4),rnd(5,4,4)
    cases = [
        (transfer(l,r,c),torch.einsum("tab,tcd,ace,bdf->tef",l,r,c,c)),
        (transfer(r,d,c.permute(1,2,0)),torch.einsum("tcd,tef,ace,bdf->tab",r,d,c,c)),
        (transfer(l,d,c.permute(0,2,1)),torch.einsum("tab,tef,ace,bdf->tcd",l,d,c,c))]
    for actual,expected in cases:
        torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10)
    b,w=rnd(2,3,4,6),rnd(5)
    expected=b.reshape(-1,6).T @ torch.einsum("tab,tcd,tef,bdfq,t->aceq",l,r,d,b,w).reshape(-1,6)
    torch.testing.assert_close(product_local_matrix(l,r,d,b,w),expected,atol=1e-10,rtol=1e-10)


def test_static_ritz_rank_deficient(run):
    from tope.quantum.perc.compression.transfer_kernels import static_ritz
    m=run.tensor(torch.diag(torch.tensor([1.,.1,0.],dtype=torch.double)))
    h=run.tensor(torch.diag(torch.tensor([2.,.1,-100.],dtype=torch.double)))
    old=m.new_tensor([1.,0.,0.])
    v,ok=static_ritz(m,h,old)
    assert ok
    torch.testing.assert_close((v@h@v)/(v@m@v),m.new_tensor(1.))
    broken=h.clone()
    broken[0,1]=4.
    v,ok=static_ritz(m,broken,old)
    assert not ok
    torch.testing.assert_close(v,old)


def test_bounded_precision(run):
    from tope.quantum.perc.resident import bounded_weighted_product
    a=run.tensor(torch.tensor([[1.,2.],[3.,4.]],dtype=torch.double))
    w=a.new_tensor([.1,.2])
    ref=(a.T*w)@a
    result,bound,accepted=bounded_weighted_product(a,a,w,atol=1e-4)
    if accepted:
        assert float((result-ref).abs().max())<=float(bound)+1e-14
    else:
        torch.testing.assert_close(result,ref)
    result,_,accepted=bounded_weighted_product(a,a,w,atol=0.)
    assert not accepted
    torch.testing.assert_close(result,ref)


def test_graph_and_deferred_production_sweep(run):
    from tope.quantum.perc.compression.spin_tree import balanced, spin_site
    from tope.quantum.perc.compression.su2_dmrg import SU2TreeDMRG
    from tope.quantum.perc.compression.reduced_benchmark_helpers import spin_pair,dense
    terms=sum((spin_pair(4,i,i+1) for i in range(3)),[])
    ref=torch.linalg.eigvalsh(dense(terms))[0]
    optimized=Execution(run.device.type,cuda_graphs=True,deferred_audit=True)
    model=SU2TreeDMRG([spin_site()]*4,balanced(range(4)),(0,0,0),batch=4)
    e=model.sweep(terms,4,execution=optimized)
    assert abs(e-float(ref))<1e-10
    if run.device.type=="cuda":
        assert optimized.graph.replays>0
    optimized.graph.clear()


def test_resident_hamiltonian_messages_reused(run):
    from tope.quantum.perc.resident_md import TreeProvider
    provider=TreeProvider([1,1],run)
    r=run.tensor(torch.tensor([[0.,0.,0.],[0.,0.,1.4]],dtype=torch.double))
    e,f,state=provider(r,None)
    session=provider.cache["tree"]
    ham=session.ham
    r2=r.clone()
    r2[1,2]+=.01
    provider(r2,state)
    assert session.ham is ham
