"""CPU instruction integration and optional device checks."""
import unittest
import numpy as np
try:
    from tope.quantum.perc.physical_instruction import (OperatorMemory,PhysicalInstructionEngine,
        OrbitalTransport,FrozenCCANNWeights)
    from tope.quantum.perc.correlation_field import ChargeMPO,ChargeMPS
    from tope.quantum.perc.block_response import density_sources,transfer_sources,overlap,norm
    from tope.quantum.perc.device_memory import DeviceMemory,DeviceGeneratorTransformer
except ModuleNotFoundError as exc:
    if exc.name!="tope":raise
    from physical_instruction import OperatorMemory,PhysicalInstructionEngine,OrbitalTransport,FrozenCCANNWeights
    from correlation_field import ChargeMPO,ChargeMPS
    from block_response import density_sources,transfer_sources,overlap,norm
    from device_memory import DeviceMemory,DeviceGeneratorTransformer


class TestInstructions(unittest.TestCase):
    def test_cache_content(self):
        memory=OperatorMemory(max_bytes=100000,max_entries=16)
        h=ChargeMPO.hubbard(2);g=ChargeMPS.product([1,2])
        c=memory.compile(h);a=c.element(g,g)
        self.assertIs(c,memory.compile(h))
        self.assertEqual(c.element(g,g),a)
        self.assertGreaterEqual(memory.stats["hits"],2)
        changed=h.cores[0].copy();changed*=2
        hh=ChargeMPO((changed,h.cores[1]),h.charges)
        self.assertIsNot(memory.compile(hh),c)
        # Hamiltonian and DF cache are snapshots.
        df=memory.density_fitted(np.eye(2),np.ones((1,2,2))*.1,max_rank=8)
        df.cores[0][:]=0
        self.assertGreater(np.linalg.norm(memory.density_fitted(np.eye(2),np.ones((1,2,2))*.1,max_rank=8).cores[0]),0)
        self.assertLessEqual(memory.stats["bytes"],100000)

    def test_orbital_transport(self):
        # Swap two occupied spin orbitals: fermionic minus sign.
        g=ChargeMPS.product([1,2])
        swap=OrbitalTransport("a","b",((0,np.array([[0,1],[1,0]])),))
        b,cert=swap.apply(g,max_rank=4)
        self.assertTrue(cert["accepted"])
        self.assertAlmostEqual(overlap(ChargeMPS.product([2,1]),b).real,-1.)
        u=np.array([[.8,.6j],[.6j,.8]])
        x,c=OrbitalTransport("a","b",((0,u),)).apply(g,max_rank=4)
        self.assertTrue(c["accepted"])
        y,c=OrbitalTransport("b","a",((0,u.conj().T),)).apply(x,max_rank=4)
        self.assertAlmostEqual(overlap(g,y).real,1.,places=10)
        U,_=np.linalg.qr(np.random.default_rng(17).normal(size=(3,3))+1j*np.random.default_rng(12).normal(size=(3,3)))
        full=OrbitalTransport.from_overlap("a","b",U)
        M=np.eye(3,dtype=complex)
        for i,G in full.gates:M[i:i+2]=G@M[i:i+2]
        np.testing.assert_allclose(M,U,atol=1e-12)
        with self.assertRaises(ValueError):OrbitalTransport.from_overlap("a","b",U*.8)
        _,c=OrbitalTransport("a","b",((0,u),)).apply(g,max_rank=1)
        self.assertFalse(c["accepted"])

    def test_end_to_end(self):
        engine=PhysicalInstructionEngine()
        src=density_sources(2)+transfer_sources(2,[(0,1)])
        options=dict(max_rank=4,max_basis=8,tolerance=1e-9)
        def solve(t,frame,**kw):
            h=ChargeMPO.hubbard(2,hopping=t)
            exact=(4-np.sqrt(16+16*t*t))/2
            g=engine.ground(h,[1,2],frame=frame,max_rank=4,ground_lower_bound=exact)
            self.assertTrue(g.certificate.ground_certified)
            r=engine.solve(h,g.state,src,frame=frame,**options,**kw)
            self.assertTrue(r.diagnostics["accepted"])
            return g,r
        g,a=solve(1.,"a",explore=True)
        g,b=solve(1.,"a",explore=True)
        self.assertTrue(g.history[0]["guided"])
        self.assertFalse(g.history[-1]["guided"])
        self.assertEqual(set(x["mode"] for x in b.diagnostics["trials"]),set(engine.policy.actions))
        self.assertLess(b.diagnostics["training"]["loss_after"],b.diagnostics["training"]["loss_before"])
        np.testing.assert_allclose(a.response.susceptibility,b.response.susceptibility,atol=1e-9)
        tr=OrbitalTransport("a","b",((0,np.eye(2)),))
        _,c=solve(.87,"b",transport=tr,explore=True)
        self.assertGreater(c.diagnostics["transported"],0)
        self.assertTrue(any(t["mode"]=="reconstruct" and t["accepted"] for t in c.diagnostics["trials"]))
        # Supervised chart control, NOT trained molecular CCANN weights.
        chart=tuple("source"+str(i) for i in range(len(src)))
        target=lambda r:np.array([2+float(r.response.susceptibility[0,0])])
        _,d=solve(.94,"a")
        f=FrozenCCANNWeights.fit(chart,[a,c],{"atomic.bias":np.stack([target(a),target(c)])},
                                [b],{"atomic.bias":np.stack([target(b)])},tolerance=1e-9)
        np.testing.assert_allclose(f.generate(b,source_chart=chart)["atomic.bias"],target(b),atol=1e-9)
        with self.assertRaises(ValueError):
            FrozenCCANNWeights.fit(chart,[a,c],{"atomic.bias":np.stack([target(a),target(c)])},
                                 [d],{"atomic.bias":np.array([[99.]])},tolerance=1e-9)

    def test_unresolved(self):
        e=PhysicalInstructionEngine();h=ChargeMPO.hubbard(2)
        g=e.ground(h,[1,2],frame="a",max_rank=4).state
        r=e.solve(h,g,density_sources(2)+transfer_sources(2,[(0,1)]),frame="a",max_basis=1,max_rank=4,tolerance=1e-10)
        self.assertFalse(r.diagnostics["accepted"]);self.assertEqual(e.dnc.memory.stats["slots"],0)

    def test_device_if_available(self):
        try:import torch
        except ImportError:self.skipTest("PyTorch not installed")
        for device in ["cpu"]+(["cuda"] if torch.cuda.is_available() else []):
            m=DeviceMemory(device,max_bytes=10000);g=ChargeMPS.product([1,2])
            self.assertAlmostEqual(m.overlap(g,g).real,1.)
            t=DeviceGeneratorTransformer(width=6,heads=2,device=device)
            q=np.ones((2,6));k=np.eye(6)
            from numpy.testing import assert_allclose
            assert_allclose(t.read(q,k)[0],np.ones((2,6))/6)
            self.assertLessEqual(m.bytes,m.max_bytes)


if __name__=="__main__":unittest.main(verbosity=2)
