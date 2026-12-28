import pytest
import torch
from tope.quantum.perc.parallel_innovation import Generator, correct, fragments, parallel_step


def test_rank_and_column_audit():
    a = torch.diag_embed(torch.tensor([[1.,2.,3.],[4.,5.,6.]], dtype=torch.double))
    b = torch.zeros(2,3,5,dtype=a.dtype)
    b[1,0,:3] = 3
    b[1,1,4] = 1
    out = correct(a,b,b*0,limit=1,coarse=a[:,:,:1])
    assert out.ranks.tolist() == [0,1]
    assert out.fallback.nonzero().tolist() == [[1,4]]
    torch.testing.assert_close(out.state,torch.linalg.solve(a,b))
    with pytest.raises(ValueError):
        correct(a,b,b*float('nan'))


def test_generated_step_and_force():
    torch.manual_seed(1)
    model = Generator(3,3,8,2).double()
    p = torch.randn(4,3,dtype=torch.double,requires_grad=True)
    a = torch.eye(3,dtype=p.dtype)[None]*2
    memory = p.new_zeros(2,8)
    slots = torch.tensor([0,0,1,1])
    edges = torch.tensor([[0,1,2,3],[1,1,3,3]])
    args = (p,slots,edges,torch.arange(4).view(2,2),memory)
    _,latent = model(*args)
    out,e,f,m = parallel_step(model,*args,slots,a,p.T[None],p,slots,2,tol=1e-10)
    torch.testing.assert_close(m,latent.view(2,2,8).mean(1))
    torch.testing.assert_close(f,p.view(2,2,3).sum(1)/2)
    torch.testing.assert_close(e,-p.square().sum()/4)
    assert not out.fallback.any() and not memory.any()


def test_h2_fragments():
    from tope.quantum.perc import molecular_integrals,molecular_rhf,ao_to_mo,molecular_terms,sector_dmrg
    jobs = []
    for distance in [1.4, 2.]:
        r = torch.tensor([[0.,0.,0.],[0.,0.,distance]],dtype=torch.double)
        ints = molecular_integrals([1,1],r)
        hf = molecular_rhf([1,1],r)
        jobs.append((molecular_terms(*ao_to_mo(ints.core,ints.eri,hf.orbitals)),
                     [1,1,0,0],dict(bond_dim=8)))
    for (e,_,_), (t,o,opts) in zip(fragments(jobs),jobs):
        torch.testing.assert_close(e,sector_dmrg(t,o,**opts)[0])


def test_mixed_factorizations():
    a = torch.stack([torch.eye(3), torch.eye(3)+torch.ones(3,3)*2]).double()
    b = torch.eye(3,dtype=a.dtype).expand(2,-1,-1)
    out = correct(a,b,b*0,limit=1)
    assert out.fallback.sum() >= 4
    torch.testing.assert_close(out.state,torch.linalg.solve(a,b))
    with pytest.raises(torch.linalg.LinAlgError):
        correct(-a,b,b*0)
