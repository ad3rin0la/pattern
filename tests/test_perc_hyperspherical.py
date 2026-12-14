import math
import torch
from tope.quantum.perc.hyperspherical import (
    jacobi_coordinates,jacobi_rotation,balanced,harmonic_labels,
    harmonic_dimension,evaluate,recouple,invariant_stalk,compress_split,
    angular_operator,casimir)
from tope.quantum.perc.hyperspherical_embedding import (
    spectral_parameters,chart_features,connected_correction,align_subspace,
    cusp_log_factor)
from tope.quantum.perc.hyperspherical_channels import (
    rotation_generators,antisymmetrize,complement_basis,feshbach,radial_hamiltonian)

D=torch.double

def geometry():
    return torch.tensor([[.2,.1,-.4],[.7,.5,.1],[-.3,.8,.4]],dtype=D)

def test_jacobi_recoupling_and_casimir():
    r=geometry();m=torch.tensor([1.,16.,2.],dtype=D)
    a=((0,1),2);b=(0,(1,2))
    x=jacobi_coordinates(r,m,a);y=jacobi_coordinates(r,m,b)
    Q=jacobi_rotation(m,a,b)
    assert torch.allclose(y,Q@x,atol=1e-12)
    assert torch.allclose(x.square().sum(),y.square().sum(),atol=1e-12)
    c=balanced(range(6));t=(((0,1),2),((3,4),5))
    for k in range(4):
        assert len(tuple(harmonic_labels(c,k)))==harmonic_dimension(6,k)
    M=recouple(c,t,2,torch.kron(Q.contiguous(),torch.eye(3,dtype=D)))
    assert M.orthogonality_error<1e-9
    G=rotation_generators(c,2)
    assert torch.allclose(-sum(v@v for v in G.values()),casimir(6,2)*torch.eye(20,dtype=D),atol=1e-8)
    # For operators acting on column basis coefficients [G01,G12]=G02.
    assert torch.allclose(G[0,1]@G[1,2]-G[1,2]@G[0,1],G[0,2],atol=1e-8)

def test_harmonic_laplacian_and_off_diagonal_channels():
    tree=balanced(range(6))
    x=torch.randn(6,dtype=D,generator=torch.Generator().manual_seed(4)).requires_grad_()
    for k in (2,3):
        vals=evaluate(x,tree,tuple(harmonic_labels(tree,k)))
        for v in vals:
            grad=torch.autograd.grad(v,x,create_graph=True,retain_graph=True)[0]
            lap=sum(torch.autograd.grad(grad[i],x,retain_graph=True)[0][i] for i in range(6))
            assert abs(float(lap))<1e-9
    # Exact S0 quadrature: constant and odd harmonics, odd potential.
    vals=torch.tensor([[1.,-1.],[1.,1.]],dtype=D)
    V=angular_operator(vals,vals[:,1],torch.full((2,),.5,dtype=D))
    assert torch.allclose(V,torch.tensor([[0.,1.],[1.,0.]],dtype=D))

def test_invariant_stalk_and_force():
    r=geometry().requires_grad_();m=torch.tensor([1.,16.,2.],dtype=D)
    f=invariant_stalk(r,m,6)
    Q=torch.linalg.qr(torch.randn(3,3,dtype=D,generator=torch.Generator().manual_seed(2))).Q
    p=[2,0,1]
    assert torch.allclose(f,invariant_stalk((r@Q+3)[p],m[p],6),atol=1e-10)
    E=f.square().sum()
    g=torch.autograd.grad(E,r)[0]
    assert g.sum(0).norm()<1e-10
    eps=1e-5;dr=torch.zeros_like(r);dr[0,1]=eps
    fd=(invariant_stalk(r+dr,m,6).square().sum()-invariant_stalk(r-dr,m,6).square().sum())/(2*eps)
    assert torch.allclose(g[0,1],fd,atol=1e-7,rtol=1e-5)

def test_sheaf_bridge_and_compatibility():
    from tope.quantum.perc.adaptive_complex import AdaptiveComplex
    from tope.quantum.perc.topology_refinement import Representation
    from tope.quantum.perc.hierarchical_incidence import EnergeticSheafModel,TransferableSheafCoupling
    torch.manual_seed(1)
    r=geometry().requires_grad_();m=torch.ones(3,dtype=D)
    rep=Representation(AdaptiveComplex.build(3,[(0,1,2)]),3,2,0,"float64","dmrg")
    dims={c:2 for c in rep.complex.closure}
    model=EnergeticSheafModel(4,2)
    coupling=TransferableSheafCoupling(6,1)
    feat=chart_features(r,m,dims,4)
    maps,_,_=model(rep,feat,dims,latent_rank=1)
    assert torch.allclose(maps[((0,1),(0,1,2))]@maps[((0,),(0,1))],
                          maps[((0,2),(0,1,2))]@maps[((0,),(0,2))],atol=1e-10)
    templates={c:torch.eye(2,dtype=D).expand(2,1,2,2).clone() for c in dims}
    sources={c:torch.ones(2,dtype=D) if c in rep.complex.active else torch.zeros(2,dtype=D) for c in dims}
    p=spectral_parameters(r,m,rep,dims,model,coupling,templates,sources,kmax=4,latent_rank=1)
    assert torch.linalg.cholesky_ex(p["K"])[1]==0
    assert p["W"].shape==(14,2,2)
    x=torch.linalg.solve(p["K"],p["b"])
    E=-.5*x@p["b"]+p["W"].square().sum()
    g=torch.autograd.grad(E,r)[0]
    assert torch.isfinite(g).all() and g.sum(0).norm()<1e-9

def test_compression_complement_and_fragmentation():
    A=torch.arange(24,dtype=D).reshape(2,3,4)
    L,R,err=compress_split(A,2,1)
    assert torch.allclose((L@R-A).norm(),err,atol=1e-10)
    P=torch.eye(4,dtype=D)[:,:2]
    Q,_=complement_basis(P,torch.eye(4,dtype=D))
    assert Q.shape==(4,2) and (P.mT@Q).norm()<1e-10
    H=feshbach(torch.zeros(1,1,dtype=D),torch.ones(1,1,dtype=D),torch.ones(1,1,dtype=D),0.)
    assert H.item()==-1
    aligned,s=align_subspace(P,P.flip(1))
    assert torch.allclose(aligned,P)
    r=torch.tensor([[0.,0.,0.],[9.,0.,0.]],dtype=D,requires_grad=True)
    E=connected_correction(r,{(0,):r.new_tensor(2.),(1,):r.new_tensor(3.),(0,1):r.new_tensor(7.)},lower=2.,upper=4.)
    assert E.item()==5 and torch.autograd.grad(E,r)[0].norm()==0

def test_cusp_antisymmetry_and_radial():
    e=torch.tensor([[.1,0.,0.],[.5,0.,0.]],dtype=D);s=torch.tensor([0,1])
    f=lambda x,spin:x[0,0]+2*x[1,0]
    assert torch.allclose(antisymmetrize(f,e,s),-antisymmetrize(f,e.flip(0),s.flip(0)))
    z=torch.zeros((1,3),dtype=D)
    v=cusp_log_factor(e,z,[1.],s)
    assert torch.allclose(v,cusp_log_factor(e.flip(0),z,[1.],s.flip(0)))
    grid=torch.linspace(.1,2.,20,dtype=D)
    angular=torch.zeros((len(grid),2,2),dtype=D)
    angular[:,0,1]=angular[:,1,0]=.2
    H=radial_hamiltonian(grid,angular)
    assert torch.allclose(H,H.mT)
    assert abs(float(torch.linalg.eigvalsh(H)[1]-torch.linalg.eigvalsh(H)[0])-.4)<1e-9


def test_joint_angular_search_and_transition_force():
    from tope.quantum.perc.adaptive_complex import AdaptiveComplex
    from tope.quantum.perc.topology_refinement import Representation
    from tope.quantum.perc.hyperspherical_embedding import (
        SpectralCandidate,select_spectral_candidates,blend_spectral_energies,smooth_gate)
    rep=Representation(AdaptiveComplex.build(3,[(0,1,2)]),3,2,0,"float64","dmrg")
    cells=sorted(rep.complex.closure)
    a=SpectralCandidate(rep,tuple((c,2) for c in cells))
    b=SpectralCandidate(rep,tuple((c,4) for c in cells))
    def evaluate(candidate):
        k=dict(candidate.angular_caps)[(0,1,2)]
        return None,float(k),{"energy":1/k,"force":2/k}
    selected,_,records=select_spectral_candidates([a,b],evaluate,{"energy":.3,"force":.6})
    assert selected==b and not records[0]["accepted"]
    r=torch.tensor(1.5,dtype=D,requires_grad=True)
    w=smooth_gate(r,1.,2.)
    E=blend_spectral_energies(torch.stack([r*0+1,r*0+3]),torch.stack([w,1-w]))
    assert torch.allclose(torch.autograd.grad(E,r)[0],r.new_tensor(3.75))
