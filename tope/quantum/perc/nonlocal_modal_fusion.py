"""Nonlocal multimodal interaction through fixed hierarchical charts.

The scalar energy is a learned residual, not a Coulomb or response
operator. Each disjoint far block couples pooled atom/modal features
through low-rank channels; exact near interactions remain in local PES.
"""
import torch
from torch import nn
from .multimodal_encoder import smoothstep
from .global_complex import GlobalComplex

class NonlocalModalFusion(nn.Module):
    def __init__(self,width,rank=8,modalities=6,*,near_on=4.,near_off=5.):
        super().__init__()
        if min(width,rank,modalities)<1 or not 0<=near_on<near_off:raise ValueError("invalid dimensions")
        self.width=width;self.rank=rank;self.modalities=modalities;self.near_on=near_on;self.near_off=near_off
        self.project=nn.ModuleList(nn.Linear(width,rank,bias=False) for _ in range(modalities))
        self.gate=nn.Sequential(nn.Linear(2*rank+2,rank),nn.SiLU(),nn.Linear(rank,rank))
        self.coupling=nn.Parameter(torch.ones(modalities,modalities,rank)/modalities)
        self.radial=nn.Sequential(nn.Linear(2,rank),nn.SiLU(),nn.Linear(rank,rank))
    def forward(self,R,features,complex,*,adaptive=True):
        if features.shape!=(len(R),self.modalities,self.width) or complex.natoms!=len(R):raise ValueError("invalid global features")
        # Bottom-up moments: each atom enters each tree level once.
        H=torch.stack([m(features[:,i]) for i,m in enumerate(self.project)],dim=1)
        E=R.sum()*0;activity=E
        C=(self.coupling+self.coupling.transpose(0,1))/2
        def walk(node):
            nonlocal E,activity
            if not node.children:
                ids=list(node.sites)
                x=R[ids];h=H[ids]
                # Leaf pairs beyond local cutoff are still included.
                ij=torch.triu_indices(len(ids),len(ids),1,device=R.device)
                if ij.numel():
                    a,b=ij;d=(x[a]-x[b]).square().sum(-1)
                    E0,g=self.block(h[a],h[b],d,torch.zeros_like(d),C,adaptive)
                    E=E+E0.sum();activity=activity+g.sum()
                return x.sum(0),h.sum(0),len(ids),x.square().sum()
            states=[walk(c) for c in node.children]
            for i,(s,h,n,q) in enumerate(states):
                for t,k,m,p in states[:i]:
                    d=(s/n-t/m).square().sum()
                    extent=(q/n-(s/n).square().sum()+p/m-(t/m).square().sum()).clamp_min(0)
                    # Mean squared pair separation equals center distance
                    # squared + summed within-cluster variances.
                    e,g=self.block(h/n,k/m,d+extent,extent,C,adaptive)
                    E=E+n*m*e;activity=activity+g.sum()
            return (sum(s[0] for s in states),sum(s[1] for s in states),
                    sum(s[2] for s in states),sum(s[3] for s in states))
        walk(complex.root)
        return E,activity
    def block(self,a,b,d2,extent,C,adaptive):
        geo=torch.stack((torch.log1p(d2),torch.log1p(extent)),-1)
        # Symmetric score and symmetric modal interaction.
        u=a.mean(-2);v=b.mean(-2)
        raw=self.gate(torch.cat((u+v,(u-v).square(),geo),-1))
        gate=smoothstep((raw+1)/2) if adaptive else torch.ones_like(raw)
        gate=torch.cat((torch.ones_like(gate[...,:1]),gate[...,1:].cumprod(-1)),-1)
        pair=torch.einsum("...ar,abr,...br->...r",a,C,b)
        w=smoothstep((d2-self.near_on**2)/(self.near_off**2-self.near_on**2))
        energy=w*(pair*gate*self.radial(geo)).sum(-1)/(1+d2)
        return energy,gate


class GlobalManyBodyFusion(nn.Module):
    """Hierarchical symmetric CP over distinct sites and multimodal latents.

    Each physical order has learned modality-channel weights, hierarchy
    incidence messages and independent rank promotion. Global cells use
    the exact complement of the smooth local clique weight.
    """
    def __init__(self,width,rank=8,modalities=5,max_order=6,*,local_order=None,near_on=4.,near_off=5.):
        super().__init__()
        from .hierarchical_incidence import HierarchicalIncidence
        if min(width,rank,modalities)<1 or not 2<=max_order<=6 or not 0<=near_on<near_off:raise ValueError("invalid global configuration")
        self.max_order=max_order;self.local_order=max_order if local_order is None else local_order;self.rank=rank;self.width=width;self.modalities=modalities
        self.near_on=near_on;self.near_off=near_off
        self.incidence=HierarchicalIncidence(width)
        self.project=nn.ModuleList(nn.Linear(width,rank,bias=False) for _ in range(modalities))
        self.context=nn.Linear(width,rank,bias=False)
        self.global_geometry=nn.Sequential(nn.Linear(2,width),nn.SiLU(),nn.Linear(width,width))
        # Each CP rank channel has a factorized physical/modal interaction.
        self.mix=nn.Parameter(torch.randn(max_order-1,modalities,rank)/modalities**.5)
        self.readout=nn.Parameter(torch.zeros(max_order-1,rank))
        self.rank_gate=nn.Linear(width,(max_order-1)*rank)
        self.order_gate=nn.Linear(width,max_order-1)
    def forward(self,R,features,complex,*,adaptive=True,cell=None):
        from .global_manybody import global_channels
        if features.shape!=(len(R),self.modalities,self.width) or complex.natoms!=len(R):
            raise ValueError("invalid global modal features")
        h,states=self.incidence(features.mean(1),complex)
        P=torch.stack([m(features[:,i]) for i,m in enumerate(self.project)],dim=1)
        # Bounded factors; sum of products retains arbitrary-order terms.
        v=torch.tanh(torch.einsum("nmr,kmr->nkr",P,self.mix)+self.context(h)[:,None,:])
        # One polynomial pass per order-specific channel bundle.
        channels=global_channels(R,v.flatten(1),complex,self.max_order,r_on=self.near_on,r_off=self.near_off,local_order=self.local_order,cell=cell)
        totals=[R.sum()*0 for _ in range(self.max_order-1)];activity=R.sum()*0
        for s,a in channels.items():
            pos=R[list(s)]
            from .periodic_manybody import torus_spread
            spread=(pos-pos.mean(0)).square().sum(-1).mean() if cell is None else torus_spread(pos,cell)
            length2=spread/(self.near_off**2)
            geo=torch.stack((torch.log1p(length2),R.new_tensor(len(s)).log()))
            x=states[s]+self.global_geometry(geo)
            g=smoothstep((self.rank_gate(x).reshape(self.max_order-1,self.rank)+1)/2)
            g=torch.cat((torch.ones_like(g[:,:1]),g[:,1:].cumprod(-1)),-1)
            o=smoothstep((self.order_gate(x)+1)/2).cumprod(0)
            if not adaptive:g=torch.ones_like(g);o=torch.ones_like(o)
            # Each node represents its owned atom subsets. A smooth
            # scale-dependent normalization limits growth with cluster size.
            for k in range(2,min(len(s),self.max_order)+1):
                j=k-2
                coeff=a[k-1].reshape(self.max_order-1,self.rank)[j]
                e=(coeff*g[j]*self.readout[j]).sum()*o[j]/(max(1,len(s))*(1+length2))**(k-1)
                totals[j]=totals[j]+e;activity=activity+g[j].sum()*o[j]
        terms=torch.stack(totals)
        return terms.sum(),dict(global_by_order=terms,global_activity=activity)
