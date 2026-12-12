"""Periodic higher-order image sums and smooth torus geometry.

Orthorhombic cell, fixed cell vectors. Every unordered set of distinct
physical image sites is counted once per primitive cell via 1/k anchor
weight. Repeated base atom indices in different images are allowed.
Finite support (all pair distances < cutoff), not an unscreened
conditionally convergent infinite many-body lattice sum.
"""
from itertools import product,combinations
import math
import torch
from .sparse_cells import box_lengths
from .multimodal_encoder import smoothstep

def torus_spread(R,cell):
    """Smooth periodic mean pair chord-distance squared / 2."""
    L=box_lengths(cell,R)
    theta=2*math.pi*R/L
    a=theta.cos().mean(0);b=theta.sin().mean(0)
    return ((L/(2*math.pi)).square()*(1-a.square()-b.square())).sum().clamp_min(0)

def periodic_image_energy(R,cell,order,kernel,*,r_on,r_off,max_terms=200000,max_images=200000):
    """Sum a symmetric k-site energy kernel over finite-support image cells.

    kernel(base_indices, image_positions) returns one scalar per tuple.
    It must be permutation and translation invariant; smooth pair cutoffs
    are applied here. All energy/force units belong to kernel.
    """
    from scipy.spatial import cKDTree
    import numpy as np
    if R.ndim!=2 or R.shape[1]!=3 or not len(R) or not torch.isfinite(R).all() or not 2<=order<=6 or not 0<=r_on<r_off:
        raise ValueError("invalid periodic many-body inputs")
    L=box_lengths(cell,R)
    X=R-L*torch.floor(R/L).detach()
    shells=[math.ceil(r_off/float(l))+1 for l in L]
    shifts=list(product(*(range(-s,s+1) for s in shells)))
    if len(shifts)*len(R)>max_images:raise ValueError("periodic image cap exceeded")
    T=R.new_tensor(shifts)*L
    images=(X[None]+T[:,None]).reshape(-1,3)
    n=len(R);zero=shifts.index((0,0,0))*n
    tree=cKDTree(images.detach().cpu().double().numpy())
    neighbors=tree.query_ball_point(X.detach().cpu().double().numpy(),r_off)
    e=R.sum()*0;count=0
    for i,near in enumerate(neighbors):
        anchor=zero+i
        near=sorted(j for j in near if j!=anchor)
        for tail in combinations(near,order-1):
            ids=(anchor,)+tail;y=images[list(ids)]
            a,b=torch.triu_indices(order,order,1,device=R.device)
            d2=(y[a]-y[b]).square().sum(-1)
            if bool((d2.detach()>=r_off**2).any()):continue
            if bool((d2.detach()<=1e-20).any()):raise ValueError("coincident periodic sites")
            count+=1
            if count>max_terms:raise ValueError("periodic tuple cap exceeded")
            w=(1-smoothstep((d2-r_on**2)/(r_off**2-r_on**2))).prod()
            value=kernel(tuple(j%n for j in ids),y)
            if value.ndim or not torch.isfinite(value):raise ValueError("invalid image kernel")
            e=e+w*value/order
    return e,dict(anchored_terms=count,order=order,cutoff=r_off)

def axilrod_teller_kernel(c9,*,softening=.2):
    """Damped illustrative three-body triple-dipole dispersion kernel.

    c9 is a symmetric callback of base site indices, in eV Angstrom^9.
    Softened denominator is a model choice, not ab initio damping.
    """
    if softening<=0:raise ValueError("positive softening required")
    def kernel(ids,x):
        if len(ids)!=3:raise ValueError("three sites required")
        a=x[1]-x[0];b=x[2]-x[0];c=x[2]-x[1]
        ra=a.norm();rb=b.norm();rc=c.norm()
        cos0=(a@b)/(ra*rb);cos1=(-a@c)/(ra*rc);cos2=(b@c)/(rb*rc)
        den=((ra.square()+softening**2)*(rb.square()+softening**2)*(rc.square()+softening**2)).pow(1.5)
        return c9(ids)*(1+3*cos0*cos1*cos2)/den
    return kernel
