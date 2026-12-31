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
                 multimodal=True,adaptive=True,multifidelity=True,r_on=4.,r_off=5.,global_order=0,global_rank=8):
        super().__init__()
        if not fidelities or len(set(fidelities))!=len(fidelities) or not 2<=order<=6:
            raise ValueError("invalid fidelity or order")
        if global_order not in (0,2,3,4,5,6):raise ValueError("invalid global order")
        self.global_order=global_order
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
        from .nonlocal_modal_fusion import GlobalManyBodyFusion
        self.global_fusion=nn.ModuleList(GlobalManyBodyFusion(width,global_rank,max_order=global_order,local_order=order,near_on=r_on,near_off=r_off) for _ in fidelities) if global_order else nn.ModuleList()
    def forward(self,z,R,*,charge=0,spin=0,fidelity=None,cells=None,provider=None,diagnostics=False,compact=False,cell=None,environment=None,global_complex=None,periodic_manybody=None,general_tensor=None):
        from .foundation import PhysicalCell
        level=len(self.fidelities)-1 if fidelity is None else (self.fidelities.index(fidelity) if isinstance(fidelity,str) else fidelity)
        if not 0<=level<len(self.fidelities):raise ValueError("invalid fidelity")
        if self.global_order and cells is not None:raise ValueError("global complement requires complete dynamically enumerated local cells")
        cells=sparse_cells(R,self.encoder.r_off,self.order,cell=cell) if cells is None else tuple(cells)
        physical=tuple(c if hasattr(c,"sites") else PhysicalCell(tuple(c),len(c)-2) for c in cells)
        if self.global_order and global_complex is None:raise ValueError("global many-body chart requires fixed hierarchy")
        h,x,cut,pred,atom_modal=self.encoder(z,R,physical,charge=charge,spin=spin,provider=provider,
                                  enabled=("electronic","spin","correlation","polarization") if self.multimodal else (),cell=cell,return_atom_features=True)
        order_w=self.resolution(x,physical,adaptive=self.adaptive)
        E=self.reference(z,charge,spin)+self.base(z,R,physical,charge=charge,spin=spin,cell=cell)
        # For independent-fidelity ablation, only one head is evaluated.
        ids=range(level+1) if self.multifidelity else [level]
        parts=[];gates=[];cost=R.sum()*0;global_parts=[];global_activity=R.sum()*0
        for i in ids:
            v,g=self.fusion[i](x,adaptive=self.adaptive,enabled=self.multimodal,compact=compact)
            term=(cut*order_w*v).sum()+self.atomic_delta[i](h).sum()+self.state_delta[i](z,charge,spin)
            if self.global_order:
                ge,gd=self.global_fusion[i](R,atom_modal,global_complex,adaptive=self.adaptive,cell=cell)
                term=term+ge;global_parts.append(gd["global_by_order"]);global_activity=global_activity+gd["global_activity"]
            E=E+term;parts.append(term);gates.append(g)
            cost=cost+activity_proxy(order_w,g,cut)
        if general_tensor is not None:E=E+general_tensor(R)
        if environment is not None:E=E+environment(R)
        if periodic_manybody is not None:
            if cell is None:raise ValueError("periodic image correction requires cell")
            E=E+periodic_manybody(R,cell)
        if diagnostics:return E,dict(modalities=pred,corrections=torch.stack(parts),rank_gates=gates,order_weights=order_w,cost_proxy=cost+global_activity,global_by_order=torch.stack(global_parts).sum(0) if global_parts else R.new_zeros(0),global_activity=global_activity)
        return E
    def orbital_prediction(self,P,G):
        """Optional low-fidelity tensors -> high-fidelity equivariant tensors."""
        return self.orbital_head(P,G)

    def energy_forces(self,z,R,*,create_graph=False,**kwargs):
        if not R.requires_grad:R=R.detach().requires_grad_(True)
        E,d=self(z,R,diagnostics=True,**kwargs)
        return E,conservative_forces(E,R,create_graph=create_graph),d
