import pytest
import torch
from tope.quantum.perc.tree_history import (Chart, pack, reference, residual_grams,
    TreeProvider, TreeRing, LocalGenerator, stationary_transport, block_sweep)
from tope.quantum.perc.compression.su2_dmrg import SU2TreeDMRG, _MPO
from tope.quantum.perc.compression.spin_tree import spin_site, balanced
from tope.quantum.perc.compression.reduced_benchmark_helpers import spin_pair, dense, D
from tope.quantum.perc.quantum_paths import RingSampler


def setup():
    a = spin_pair(4,0,1)+spin_pair(4,2,3)
    b = a+spin_pair(4,1,2)
    m = reference(a,[spin_site()]*4,torch.arange(4)[:,None].double(),
                  target=(0,0,0),caps=(2,),candidate_trees=[balanced(range(4))])
    return m,a,b


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_block(device):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    m,a,b = setup()
    c = Chart(m,device)
    provider = TreeProvider(c,lambda x:[b,b,a],split=True)
    s = provider.evaluate(None)
    assert len(s.pivots)==1 and not s.fallback
    assert not provider.evaluate(None,s).pivots
    assert s.energies[0].item()==pytest.approx(torch.linalg.eigvalsh(dense(b))[0].item())
    assert s.energies[2].item()==pytest.approx(-1.5)


def test_split():
    m,a,b = setup()
    c = Chart(m)
    p = pack(m,'cpu')
    op = c.operator(b)
    f,t,n = residual_grams(c,[p,p],[op,op])
    assert f[0,0].item()==pytest.approx(.1875)
    torch.testing.assert_close(n,f)
    assert t.abs().max()<1e-10
    net = LocalGenerator(2,4,10).double()
    loss = c.energy(net(torch.randn(len(p),2,dtype=D),p),op)
    loss.backward()
    assert net.read.weight.grad.norm()>0


def test_large_and_ring():
    n=20
    m=SU2TreeDMRG([spin_site()]*n,balanced(range(n)),(0,0,0),cap=1)
    a=spin_pair(n,0,1)
    m.sweep(a,2)
    c=Chart(m)
    assert c.energy(pack(m,'cpu'),c.operator(a)).item()==pytest.approx(-.75)
    m,a,b=setup()
    ring=TreeRing(TreeProvider(Chart(m),lambda x:[a]*len(x)),lambda x:-1.,
                  lambda x:x.new_tensor(-1.5))
    samples,old,_=RingSampler(ring,1.,1.,.1).run(torch.zeros(2,dtype=D),2)
    assert samples.shape==(2,2) and not old.tree.pivots


def test_mpo_transport():
    m,a,b = setup()
    c = Chart(m)
    p = pack(m,'cpu')
    k = len(b)
    w = [torch.stack([t.coefficient*t.operators[0] for t in b])[None]]
    for i in (1,2):
        core = torch.zeros(k,k,2,2,dtype=D)
        for j,t in enumerate(b):
            core[j,j] = t.operators[i]
        w.append(core)
    w.append(torch.stack([t.operators[3] for t in b])[:,None])
    op = c.operator(_MPO(tuple(w)))
    assert residual_grams(c,[p],[op],tangent=False)[0].item()==pytest.approx(.1875)
    # Start from a nonsingular stationary state for response.
    solved = TreeProvider(c,lambda x:[b]).evaluate(None).params[0]
    perturb = c.operator(a)
    delta = stationary_transport(c,solved,op,perturb)
    def value(step):
        return c.energy([z+step*d for z,d in zip(solved,delta)],perturb)
    fd = (value(1e-4)-value(-1e-4))/2e-4
    def exact(step):
        v = torch.linalg.eigh(dense(b)+step*dense(a))[1][:,0]
        return v@dense(a)@v
    torch.testing.assert_close(fd,(exact(1e-4)-exact(-1e-4))/2e-4,atol=1e-6,rtol=0)


def test_minres_indefinite_singular_and_failed_solve():
    from tope.quantum.perc.tree_history import implicit_response, minres
    values = torch.tensor([-3.,-1.,0.,1.,3.],dtype=D)
    rhs = torch.stack((values,values.square()),1)
    result = implicit_response(lambda x: values*x,rhs)
    torch.testing.assert_close(result,-torch.linalg.pinv(values.diag())@rhs)
    with pytest.raises(ArithmeticError,match='MINRES residual'):
        minres(lambda x: values*x,values,maxiter=1)
    with pytest.raises(ArithmeticError,match='MINRES residual'):
        minres(lambda x: x*0,values)


def test_matrix_free_dense_parity(monkeypatch):
    m,a,b = setup()
    c = Chart(m)
    p = TreeProvider(c,lambda x:[b]).evaluate(None).params[0]
    op,pert = c.operator(b),c.operator(a)
    sizes = [z.numel() for z in p]
    x = torch.cat(p)
    h = torch.autograd.functional.hessian(lambda z:c.energy(z.split(sizes),op),x)
    rhs = torch.autograd.functional.jacobian(lambda z:c.energy(z.split(sizes),pert),x)
    expected = -torch.linalg.pinv(h,hermitian=True,rtol=1e-10)@rhs
    v = c.cores(p)
    d = [v | {node.tree:col} for node,basis in zip(m.nodes,c.bases)
         for col in basis.unbind(-1)]
    metric = c.matrix(d,d,c.identity)
    e = c.energy(p,pert)
    r = (c.matrix(d,[v],pert)-e*c.matrix(d,[v],c.identity)).flatten()
    coeff = torch.linalg.pinv(metric,hermitian=True,rtol=1e-11)@r

    def forbidden(*args,**kwargs):
        pytest.fail("dense reduced matrix path used")
    monkeypatch.setattr(c,"matrix",forbidden)
    monkeypatch.setattr(torch.linalg,"pinv",forbidden)
    monkeypatch.setattr(torch.autograd.functional,"hessian",forbidden)
    with torch.no_grad():
        torch.testing.assert_close(c.tangent(v,pert,e),coeff)
        actual = stationary_transport(c,p,op,pert)
        torch.testing.assert_close(torch.cat(actual),expected)
        full,tan,normal = residual_grams(c,[p,p],[pert,pert])
        torch.testing.assert_close(full,tan)
        assert normal.abs().max()<1e-10
