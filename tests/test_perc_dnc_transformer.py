"""Standalone CPU integration tests against the native correlated response solver."""
import unittest
from dataclasses import replace
import numpy as np
try:
    from tope.quantum.perc.correlation_field import ChargeMPO,solve_correlation_field
    from tope.quantum.perc.block_response import solve_block_response,density_sources,transfer_sources
    from tope.quantum.perc.dnc_transformer import (GeneratorTransformer,GeneratorMemory,
        DNCTransformer,bounded,site_features)
except ModuleNotFoundError as exc:
    if exc.name!="tope":raise
    from correlation_field import ChargeMPO,solve_correlation_field
    from block_response import solve_block_response,density_sources,transfer_sources
    from dnc_transformer import GeneratorTransformer,GeneratorMemory,DNCTransformer,bounded,site_features


def fixture(hopping=1.,n=2):
    h=ChargeMPO.hubbard(n,hopping=hopping)
    ground=solve_correlation_field(h,[1,2]*(n//2),max_rank=16,sweeps=3).state
    sources=density_sources(n)+transfer_sources(n,[(i,i+1) for i in range(n-1)])
    return h,ground,sources


def test_attention_gradient_and_training():
    rng=np.random.default_rng(31);c=GeneratorTransformer(width=6,heads=2)
    q=bounded(rng.normal(size=(5,6)));keys=bounded(rng.normal(size=(4,6)))
    targets=np.eye(4)[[0,1,0,3,2]]
    loss,gradq,gradk=c.read_loss_gradient(q,keys,targets)
    for matrix,gradient in [(c.read_q,gradq),(c.read_k,gradk)]:
        for index in [(0,1),(3,4)]:
            v=matrix[index];eps=1e-5
            matrix[index]=v+eps;a=c.read_loss_gradient(q,keys,targets)[0]
            matrix[index]=v-eps;b=c.read_loss_gradient(q,keys,targets)[0]
            matrix[index]=v
            assert abs((a-b)/(2*eps)-gradient[index])<1e-9
    losses=c.fit_read_head(q,keys,targets,steps=80,learning_rate=.5)
    assert losses[-1]<losses[0]-.05
    print("routing loss",losses[0],losses[-1])


def test_hodge_and_local():
    c=GeneratorTransformer()
    features=np.random.default_rng(2).normal(size=(8,6))
    t,cert=c.encode(features)
    assert t.shape==(8,c.width) and np.max(np.linalg.norm(t,axis=1))<=1.
    assert cert["solution_error_bound"]<1e-6
    # Changing geometry/adjacency should affect contextual embeddings.
    shifted=features.copy();shifted[0]+=.5
    u,_=c.encode(shifted)
    assert np.linalg.norm(u[-1]-t[-1])>1e-8


def test_native_recall_and_transfer():
    h,ground,src=fixture()
    m=GeneratorMemory(capacity=12,max_bytes=1_000_000)
    engine=DNCTransformer(memory=m,top_k=12)
    opt=dict(max_rank=4,max_basis=8,tolerance=1e-9,gap_lower_bound=.01)
    r=engine.solve(h,ground,src,frame="fixed orbitals",**opt)
    assert r.diagnostics["accepted"] and r.diagnostics["attempts"][0]["mode"]=="compute"
    assert r.diagnostics["write"]["committed"] and m.stats["slots"]>0
    cached=engine.solve(h,ground,src,frame="fixed orbitals",write=False,collect_training=True,**opt)
    assert cached.diagnostics["accepted"] and len(cached.diagnostics["attempts"])==1
    assert cached.diagnostics["attempts"][0]["mode"]=="retrieve"
    assert np.allclose(cached.response.susceptibility,r.response.susceptibility,atol=1e-9)
    batch=cached.diagnostics["training"]
    assert len(batch["targets"])>0 and np.allclose(batch["targets"].sum(1),1)
    fit=engine.controller.fit_read_head(**batch,steps=30,learning_rate=.5)
    assert fit[-1]<fit[0]
    print("physical read-head loss",fit[0],fit[-1])
    assert engine.memory.snapshot("another orbital gauge",ground).entries==()
    h2,g2,s2=fixture(.87)
    moved=engine.solve(h2,g2,s2,frame="fixed orbitals",environment=np.full(2,.87),**opt)
    ref=solve_block_response(h2,g2,s2,**opt)
    assert moved.diagnostics["accepted"]
    assert np.allclose(moved.response.susceptibility,ref.susceptibility,atol=1e-9)
    print("dimer cold/recall/new hopping",r.diagnostics["attempts"],
          cached.diagnostics["attempts"],moved.diagnostics["attempts"])
    # Capacity-limited retrieval must refine or recalculate; never return a
    # stale one-direction susceptibility as though it passed.
    engine.top_k=1
    one=engine.solve(h,ground,src,frame="fixed orbitals",write=False,**opt)
    assert one.diagnostics["accepted"]
    assert not one.diagnostics["attempts"][0]["converged"]
    assert len(one.diagnostics["attempts"])>=2
    assert np.allclose(one.response.susceptibility,r.response.susceptibility,atol=1e-9)
    print("limited retrieval",one.diagnostics["attempts"])


def test_memory_transactions_and_limits():
    h,g,src=fixture();r=solve_block_response(h,g,src,max_rank=4,max_basis=8)
    c=GeneratorTransformer(width=6,heads=2)
    m=GeneratorMemory(capacity=2,max_bytes=15000)
    key=bounded(np.arange(6.));proposals=[(key,.25) for _ in r.generators]
    snap=m.snapshot("chart",g)
    w=m.commit(snap,"chart",g,r,proposals,tolerance=1e-7)
    assert w["committed"] and m.stats["slots"]<=2 and m.stats["bytes"]<=15000
    assert not m.commit(snap,"chart",g,r,proposals,tolerance=1e-7)["committed"]
    invalid=replace(r,converged=False)
    old=m.stats.copy()
    with np.testing.assert_raises(ValueError):
        m.commit(m.snapshot("chart",g),"chart",g,invalid,proposals,tolerance=1e-7)
    assert m.stats==old
    # The snapshot cannot mutate stored tensors/keys.
    copy=m.snapshot("chart",g)
    slot=copy.entries[0].slot;copy.entries[0].key[:]=100
    copy.entries[0].state.tensors[0][:]=0
    internal=m.snapshot("chart",g)
    assert internal.entries[0].slot==slot
    assert np.linalg.norm(internal.entries[0].key)<=1
    # Repeated gated writes of the same normalized generator.
    single=replace(r,generators=[r.generators[-1]])
    for i in range(1000):
        p=[(bounded(np.sin(np.arange(6.)+i)),.1)]
        m.commit(m.snapshot("chart",g),"chart",g,single,p,tolerance=1e-7)
    e=m.snapshot("chart",g).entries
    assert all(np.linalg.norm(v.key)<=1+1e-12 for v in e)
    assert m.stats["slots"]<=2 and m.stats["bytes"]<=15000
    assert all(v.parent is None or v.parent in {w.slot for w in e} for v in e)
    print("bounded memory after 1000 commits",m.stats)


def test_cold_fallback():
    # Store only the transfer correction, then ask for independent charge/spin
    # directions with a two-dimensional budget. Warm start displaces one source.
    h,g,src=fixture();engine=DNCTransformer(top_k=1)
    first=engine.solve(h,g,src[-1:],frame="chart",max_rank=4,max_basis=2,tolerance=1e-9)
    assert first.diagnostics["accepted"]
    assert engine.memory.stats["slots"]==1
    r=engine.solve(h,g,src[:-1],frame="chart",max_rank=4,max_basis=2,tolerance=1e-9,write=False)
    assert r.diagnostics["accepted"]
    assert [a["mode"] for a in r.diagnostics["attempts"]]==["retrieve","refine","compute"]
    cold=solve_block_response(h,g,src[:-1],max_rank=4,max_basis=2,tolerance=1e-9)
    assert np.allclose(r.response.susceptibility,cold.susceptibility,atol=1e-9)
    print("unrelated transfer memory fallback",r.diagnostics["attempts"])


def test_unresolved_no_write():
    h,g,src=fixture()
    engine=DNCTransformer(top_k=2)
    r=engine.solve(h,g,src,frame="chart",max_rank=4,max_basis=1,tolerance=1e-10)
    assert not r.diagnostics["accepted"] and not r.diagnostics["write"]["committed"]
    assert engine.memory.stats["slots"]==0
    # Explicit stricter susceptibility budget requires an external gap.
    with np.testing.assert_raises(ValueError):
        engine.solve(h,g,src,frame="chart",max_susceptibility_error=1e-8)


if __name__=="__main__":
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in
                            list(globals().items()) if name.startswith("test_"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
