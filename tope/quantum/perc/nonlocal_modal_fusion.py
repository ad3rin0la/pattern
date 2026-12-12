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
