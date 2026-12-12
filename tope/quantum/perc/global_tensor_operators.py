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
