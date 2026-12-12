"""Matrix-free hierarchical Coulomb and dispersion blocks.

Fixed near/far block membership. Multipole expansion through quadratic
order is rank <= 10 per far block, with differentiable centers. The
geometry-dependent error is not guaranteed by the initial opening angle.
Coordinates in angstrom, raw kernels 1/angstrom^p. No periodic images.
"""
import torch
from torch import nn

def _ids(s,x):return torch.tensor(s,device=x.device,dtype=torch.long)

def _exact_block(x,y,V,*,power,softening,same=False):
    d=x[:,None]-y[None,:];r2=d.square().sum(-1)+softening**2
    if same:
        eye=torch.eye(len(x),dtype=torch.bool,device=x.device)
        r2=r2.masked_fill(eye,1.)
    if (r2<=0).any():raise ValueError("coincident sites")
    K=r2.pow(-power/2)
    return K.masked_fill(eye,0.)@V if same else K@V

def _far_apply(x,y,V,*,power,softening,order):
    """Taylor expansion around current block centers, without |A|x|B|."""
    a=x-x.mean(0);b=y-y.mean(0);d=x.mean(0)-y.mean(0)
    r2=d.square().sum()+softening**2
    if r2<=0:raise ValueError("coincident block centers; invalid chart")
    f=r2.pow(-power/2)
    s=V.sum(0);out=f*s.expand(len(a),-1)
    if order>=1:
        g=-power*r2.pow(-power/2-1)*d
        M=b.T@V
        out=out+(a@g)[:,None]*s-(g@M)[None,:]
    if order>=2:
        H=power*(power+2)*r2.pow(-power/2-2)*torch.outer(d,d)-power*r2.pow(-power/2-1)*torch.eye(3,dtype=x.dtype,device=x.device)
        out=out+.5*torch.einsum("ni,ij,nj->n",a,H,a)[:,None]*s
        out=out-a@H@M+.5*(torch.einsum("ni,ij,nj->n",b,H,b)@V)[None,:]
    return out

class HierarchicalOperator:
    def __init__(self,complex,R,*,opening=.35,order=2,power=1.,softening=0.,min_distance=0.):
        if order not in (0,1,2) or power<=0 or softening<0:raise ValueError("invalid kernel")
        self.n=complex.natoms;self.near,self.far=complex.pair_blocks(R,opening=opening,min_distance=min_distance)
        self.order=order;self.power=power;self.softening=softening
    def apply(self,R,v,*,dense=False):
        if R.shape!=(self.n,3) or v.ndim not in (1,2) or len(v)!=self.n or not torch.isfinite(R).all() or not torch.isfinite(v).all():
            raise ValueError("invalid operator input")
        vector=v.ndim==1;V=v[:,None] if vector else v
        out=torch.zeros_like(V);kw=dict(power=self.power,softening=self.softening)
        for a,b in self.near:
            i,j=_ids(a,R),_ids(b,R);same=a==b
            out=out.index_add(0,i,_exact_block(R[i],R[j],V[j],same=same,**kw))
            if not same:out=out.index_add(0,j,_exact_block(R[j],R[i],V[i],**kw))
        for a,b in self.far:
            i,j=_ids(a,R),_ids(b,R)
            def block(x,y,w):
                return _exact_block(x,y,w,**kw) if dense else _far_apply(x,y,w,order=self.order,**kw)
            out=out.index_add(0,i,block(R[i],R[j],V[j])).index_add(0,j,block(R[j],R[i],V[i]))
        return out[:,0] if vector else out
    def energy(self,R,v,*,dense=False):
        return .5*(v*self.apply(R,v,dense=dense)).sum()
    def stats(self):
        near=sum(len(a)*(len(a)-1)//2 if a==b else len(a)*len(b) for a,b in self.near)
        far=sum(len(a)*len(b) for a,b in self.far)
        return dict(near_pairs=near,far_pairs=far,far_blocks=len(self.far),far_rank=(1,4,10)[self.order],
                    dense_pairs=self.n*(self.n-1)//2)

class GlobalPairEnergy(nn.Module):
    """Fixed charges or factorized dispersion weights, explicit units.

    For Coulomb in eV/angstrom use scale=14.399645478; dispersion
    convention uses negative scale. Do not add to unmatched total PES.
    """
    def __init__(self,operator,weights,*,scale=1.):
        super().__init__();self.operator=operator;self.scale=scale
        self.register_buffer("weights",torch.as_tensor(weights))
    def forward(self,R):
        return self.scale*self.operator.energy(R,self.weights.to(R))


def elementary_channels(v,max_order):
    """Coefficient of t^k in product_i (1+t*v_i), for each CP channel."""
    if v.ndim!=2 or max_order<0:raise ValueError("invalid polynomial factors")
    p=[v.new_ones(v.shape[1])]+[v.new_zeros(v.shape[1]) for _ in range(max_order)]
    for x in v:
        p=[p[0]]+[p[k]+x*p[k-1] for k in range(1,max_order+1)]
    return torch.stack(p)

def polynomial_product(a,b):
    if a.shape!=b.shape:raise ValueError("polynomial dimensions differ")
    return torch.stack([sum(a[j]*b[k-j] for j in range(k+1)) for k in range(len(a))])

def hierarchical_channels(v,complex,max_order):
    """Exact disjoint owner contributions for a symmetric CP tensor.

    No N^k storage. A node contributes its full elementary coefficients
    minus the coefficients wholly inside each immediate child.
    """
    if len(v)!=complex.natoms:raise ValueError("invalid factor sites")
    owned={}
    def walk(c):
        if not c.children:
            p=elementary_channels(v[list(c.sites)],max_order)
            owned[c.sites]=p[1:]
            return p
        children=[walk(d) for d in c.children];p=children[0]
        for q in children[1:]:p=polynomial_product(p,q)
        owned[c.sites]=p[1:]-sum(q[1:] for q in children)
        return p
    walk(complex.root)
    return owned

def tt_distinct_contract(cores,weights=None,*,max_order=8):
    """Sum a general ordered TT over distinct indices, symmetrized by k!.

    Dynamic programming over occupied mode masks costs O(N*2^k*k)
    state updates (bond contractions also depend on ranks). Each state
    stores partially contracted TT with unassigned orbital axes intact;
    implementation uses explicit rank-edge products, capped by k/rank.
    For scalable symmetric CP use hierarchical_channels instead.
    """
    from math import factorial
    k=len(cores)
    if not 1<=k<=max_order or cores[0].shape[0]!=1 or cores[-1].shape[-1]!=1:
        raise ValueError("invalid TT order")
    n=cores[0].shape[1]
    if any(c.ndim!=3 or c.shape[1]!=n for c in cores) or any(a.shape[-1]!=b.shape[0] for a,b in zip(cores,cores[1:])):
        raise ValueError("incompatible TT cores")
    # Distinct-index inclusion/exclusion on equality partitions avoids
    # enumerating atom tuples. Each block sums product of core slices.
    from .global_cumulants import set_partitions
    if k>6:raise ValueError("equality partition contraction cap is six")
    w=cores[0].new_ones(n) if weights is None else weights
    if w.shape!=(n,):raise ValueError("invalid weights")
    e=cores[0].new_zeros(())
    for p in set_partitions(tuple(range(k))):
        owner={i:j for j,b in enumerate(p) for i in b}
        args=[]
        for i,c in enumerate(cores):
            args.extend((c*w[None,:,None],[i,k+1+owner[i],i+1]))
        coeff=1
        for b in p:coeff*=(-1)**(len(b)-1)*factorial(len(b)-1)
        e=e+coeff*torch.einsum(*args,[])
    return e/factorial(k)

def tucker_contract(core,factors,vectors):
    """Arbitrary-order Tucker contraction, never expands physical tensor."""
    if core.ndim!=len(factors) or len(factors)!=len(vectors):raise ValueError("invalid Tucker modes")
    x=core
    for f,v in zip(factors,vectors):
        if f.ndim!=2 or v.shape!=(f.shape[0],) or x.shape[0]!=f.shape[1]:raise ValueError("Tucker dimension mismatch")
        x=torch.tensordot(f.T@v,x,dims=1)
    return x

def tucker_distinct_contract(core,factors,weights=None):
    """Distinct-site sum of a symmetrized Tucker tensor via partition lattice."""
    from math import factorial
    from .global_cumulants import set_partitions
    k=core.ndim
    if not 1<=k<=6 or len(factors)!=k:raise ValueError("Tucker order cap is six")
    n=factors[0].shape[0];w=core.new_ones(n) if weights is None else weights
    if w.shape!=(n,) or any(f.shape!=(n,core.shape[i]) for i,f in enumerate(factors)):raise ValueError("invalid Tucker factors")
    e=core.new_zeros(())
    for p in set_partitions(tuple(range(k))):
        owner={i:j for j,b in enumerate(p) for i in b}
        args=[core,list(range(k))];coeff=1
        for i,f in enumerate(factors):args.extend((f*w[:,None],[k+owner[i],i]))
        for b in p:coeff*=(-1)**(len(b)-1)*factorial(len(b)-1)
        e=e+coeff*torch.einsum(*args,[])
    return e/factorial(k)
