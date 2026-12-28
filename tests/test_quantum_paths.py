import torch
from tope.quantum.perc.quantum_paths import ReferenceGenerator, RingSampler, tree_reference
from tope.quantum.perc.joint_history import JointHistoryProvider
from tope.quantum.perc.compression.spin_tree import spin_site
from tope.quantum.perc.compression.reduced_benchmark_helpers import spin_pair, dense


def test_tree_generator_and_moving_force():
    torch.manual_seed(31)
    terms = spin_pair(2,0,1)
    h = dense(terms)
    seed, audit = tree_reference(terms, [spin_site()]*2, [[0.],[1.]],
                                 target=(0,0,0), candidate_trees=[(1,0)], caps=(1,))
    torch.testing.assert_close(h@seed, audit.energy*seed)
    net = ReferenceGenerator(1,4).double()
    x = h.new_tensor([[.12],[.23]])
    opt = torch.optim.Adam(net.parameters(), lr=.005)
    before = net.loss(x,seed,h).item()
    for _ in range(20):
        opt.zero_grad()
        loss = net.loss(x,seed,h)
        loss.backward()
        opt.step()
    assert net.loss(x,seed,h) < before
    provider = JointHistoryProvider(lambda z: (h.expand(1,len(z),4,4),.24),
                                    'spin',seed,rotation=net,tol=1.)
    e, force, history = provider(x)
    assert history.full_solves == 0 and force.norm() > 1e-7
    dx = torch.zeros_like(x)
    dx[0] = 1e-5
    fd = (provider(x-dx)[0]-provider(x+dx)[0])/2e-5
    torch.testing.assert_close(fd,force[0,0])
    path, _, stats = RingSampler(provider,1.,1.,.1).run(x,5,warmup=3)
    assert path.shape == (5,2,1) and stats['scale'] != .1


def test_same_decisions_as_exact():
    q = torch.eye(2,dtype=torch.double)
    def simulate(lower):
        def build(z):
            return (q[1].diag()+z[...,None,None]*q.flip(0))[None], lower
        provider = JointHistoryProvider(build,'pair',q[:,:1],tol=10.)
        sampler = RingSampler(provider,2.,1.,.6,external=lambda z: z.square().mean(),
                              generator=torch.Generator().manual_seed(42))
        return sampler.run(q.new_ones(3),40,warmup=8)
    paths, _, counts = simulate(1.)
    reference, _, _ = simulate(None)
    assert counts['audits'] > 0 and 0 < counts['accepted'] < 40
    torch.testing.assert_close(paths,reference)


def test_transition():
    from tope.quantum.perc.quantum_paths import SmoothTransition
    def chart(x, old):
        return x.detach().square().sum(), -2*x.detach(), None
    def other(x, old):
        return x.detach().sum(), -torch.ones_like(x), None
    blend = SmoothTransition(chart,other,lambda x: x.sum())
    x = torch.tensor([.4],dtype=torch.double)
    fd = (blend(x-1e-5)[0]-blend(x+1e-5)[0])/2e-5
    torch.testing.assert_close(blend(x)[1][0],fd)
