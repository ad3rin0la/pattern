"""General PERC multifidelity multimodal conservative potential.

Fidelity names are caller-defined matched energy references. Increment
heads learn differences, not assumed monotonic energy corrections.
"""
import torch
from torch import nn
from .foundation import PhysicalCCANN
from .multimodal_encoder import MultimodalEncoder,candidate_cells
from .modality_fusion import TensorModalFusion
from .energy_decomposition import StateReference,conservative_forces
from .multimodal_resolution import ModalResolution,activity_proxy
from .sparse_cells import sparse_cells

class MultimodalPERC(nn.Module):
    def __init__(self,width=24,rank=4,order=3,fidelities=("mean_field","static","dynamic"),
                 multimodal=True,adaptive=True,multifidelity=True,r_on=4.,r_off=5.):
        super().__init__()
        if not fidelities or len(set(fidelities))!=len(fidelities) or not 2<=order<=6:
            raise ValueError("invalid fidelity or order")
        self.fidelities=tuple(fidelities);self.order=order
        self.multimodal=multimodal;self.adaptive=adaptive;self.multifidelity=multifidelity
        self.encoder=MultimodalEncoder(width,r_on,r_off)
        self.base=PhysicalCCANN(width=width,kinds=order-1,fidelities=1,r_on=r_on,r_off=r_off)
        self.reference=StateReference(width)
        from .orbital_tensors import OrbitalGaugeLayer
        self.orbital_head=OrbitalGaugeLayer()
        self.fusion=nn.ModuleList(TensorModalFusion(width,rank) for _ in fidelities)
        self.resolution=ModalResolution(width)
        self.atomic_delta=nn.ModuleList(nn.Linear(width,1) for _ in fidelities)
        self.state_delta=nn.ModuleList(StateReference(width) for _ in fidelities)
    def forward(self,z,R,*,charge=0,spin=0,fidelity=None,cells=None,provider=None,diagnostics=False,compact=False,cell=None,environment=None):
        from .foundation import PhysicalCell
        level=len(self.fidelities)-1 if fidelity is None else (self.fidelities.index(fidelity) if isinstance(fidelity,str) else fidelity)
        if not 0<=level<len(self.fidelities):raise ValueError("invalid fidelity")
        cells=sparse_cells(R,self.encoder.r_off,self.order,cell=cell) if cells is None else tuple(cells)
        physical=tuple(c if hasattr(c,"sites") else PhysicalCell(tuple(c),len(c)-2) for c in cells)
        h,x,cut,pred=self.encoder(z,R,physical,charge=charge,spin=spin,provider=provider,
                                  enabled=("electronic","spin","correlation","polarization") if self.multimodal else (),cell=cell)
        order_w=self.resolution(x,physical,adaptive=self.adaptive)
        E=self.reference(z,charge,spin)+self.base(z,R,physical,charge=charge,spin=spin,cell=cell)
        # For independent-fidelity ablation, only one head is evaluated.
        ids=range(level+1) if self.multifidelity else [level]
        parts=[];gates=[];cost=R.sum()*0
        for i in ids:
            v,g=self.fusion[i](x,adaptive=self.adaptive,enabled=self.multimodal,compact=compact)
            term=(cut*order_w*v).sum()+self.atomic_delta[i](h).sum()+self.state_delta[i](z,charge,spin)
            E=E+term;parts.append(term);gates.append(g)
            cost=cost+activity_proxy(order_w,g,cut)
        if environment is not None:E=E+environment(R)
        if diagnostics:return E,dict(modalities=pred,corrections=torch.stack(parts),rank_gates=gates,order_weights=order_w,cost_proxy=cost)
        return E
    def orbital_prediction(self,P,G):
        """Optional low-fidelity tensors -> high-fidelity equivariant tensors."""
        return self.orbital_head(P,G)

    def energy_forces(self,z,R,*,create_graph=False,**kwargs):
        if not R.requires_grad:R=R.detach().requires_grad_(True)
        E,d=self(z,R,diagnostics=True,**kwargs)
        return E,conservative_forces(E,R,create_graph=create_graph),d
