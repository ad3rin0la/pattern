"""Reference bridges: CCANN cells, Cartesian response and conservative MD."""
from itertools import combinations, product
import math
import time
import torch
D=torch.float64

def generate_cells(positions, max_order, cutoff, correlation=None, correlation_floor=None, max_cells=50000):
    """Fixed chart candidates, downward closed. Long-range correlation overrides cutoff.
    Use a union over reference geometries before MD; do not rebuild inside a force call.
    """
    x=torch.as_tensor(positions,dtype=D);n=len(x);d=torch.cdist(x,x)
    if x.ndim!=2 or not torch.isfinite(x).all() or not 1<=max_order<=n or cutoff<=0:raise ValueError('invalid cell controls')
    good=d<=cutoff
    if correlation_floor is not None:
        c=torch.as_tensor(correlation,dtype=D)
        if c.shape!=d.shape or not torch.isfinite(c).all() or not torch.allclose(c,c.T) or correlation_floor<0:raise ValueError('invalid correlation')
        good|=c>=correlation_floor
    out=[];level=[(i,) for i in range(n)]
    for k in range(2,max_order+1):
        nxt=[]
        for c in level:
            for j in range(c[-1]+1,n):
                if all(bool(good[i,j]) for i in c):
                    nxt.append(c+(j,))
                    if len(out)+len(nxt)>max_cells:raise ValueError('cell cap exceeded')
        out.extend(nxt);level=nxt
    return tuple(out)

def ccann_order_charts(model,z,positions,*,max_order,cutoff,correlation=None,correlation_floor=None,cell_factory=None,long_range_head=None,**kwargs):
    """Actual PhysicalCCANN callbacks with fixed cell sets by interaction order."""
    if cell_factory is None:
        from ..foundation import PhysicalCell
        cell_factory=PhysicalCell
    cells=generate_cells(positions,max_order,cutoff,correlation,correlation_floor)
    def chart(k):
        selected=tuple(cell_factory(c) for c in cells if len(c)<=k)
        long=tuple(c for c in cells if len(c)<=k and float(torch.cdist(torch.as_tensor(positions,dtype=D)[list(c)],torch.as_tensor(positions,dtype=D)[list(c)]).max())>cutoff)
        return lambda x:model(z,x,selected,**kwargs)+(long_range_head(z,x,long,correlation) if long_range_head is not None and long else x.sum()*0)
    return tuple(chart(k) for k in range(1,max_order+1)),cells

def field_response(energy,scale=.01,seed=17,npoints=160,max_order=4):
    """Fit all symmetric Cartesian energy derivatives with held-out energy check.
    Return physical derivatives (no minus sign); convention alpha=-D2 etc.
    """
    if not 1<=max_order<=4 or scale<=0:raise ValueError('invalid field controls')
    ex=[(a,b,k-a-b) for k in range(max_order+1) for a in range(k+1) for b in range(k-a+1)]
    if npoints<len(ex)+10:raise ValueError('insufficient samples')
    g=torch.Generator().manual_seed(seed);x=2*torch.rand(npoints,3,dtype=D,generator=g)-1
    def design(p):return torch.stack([p[:,0]**a*p[:,1]**b*p[:,2]**c for a,b,c in ex],1)
    X=design(x);y=torch.stack([torch.as_tensor(energy(scale*p),dtype=D) for p in x]);k=npoints-20;cond=float(torch.linalg.cond(X[:k]));
    if not torch.isfinite(y).all() or cond>1e6:raise ValueError('invalid field data')
    c=torch.linalg.lstsq(X[:k],y[:k]).solution;cs=dict(zip(ex,c));out={}
    for k1 in range(1,max_order+1):
        t=torch.zeros((3,)*k1,dtype=D)
        for ix in product(range(3),repeat=k1):
            a=tuple(ix.count(i) for i in range(3));t[ix]=cs[a]*math.prod(math.factorial(v) for v in a)/scale**k1
        out[k1]=t
    return out,dict(condition=cond,heldout_rmse=float(((X[k:]@c-y[k:])**2).mean().sqrt()))

def audit_response(reference,candidate,tolerances):
    err={k:float((candidate[k]-v).abs().max()) for k,v in reference.items()}
    return err,all(math.isfinite(v) and v<=tolerances[k] for k,v in err.items())

def smooth_energy(x,charts,scores):
    if len(scores)!=len(charts)-1:raise ValueError('one score per boundary')
    rem=x.new_ones(());w=[]
    for s in scores:
        u=s(x).clamp(0,1);g=u**3*(10-15*u+6*u*u);w.append(rem*(1-g));rem=rem*g
    w=torch.stack([*w,rem]);return sum(a*f(x) for a,f in zip(w,charts)),w

def trajectory(x,v,mass,energy,dt,steps):
    """Velocity Verlet for a fixed smooth scalar energy; units consistent by caller."""
    x=x.detach().clone();v=v.detach().clone();mass=torch.as_tensor(mass).to(x)
    if dt<=0 or steps<1 or (mass<=0).any():raise ValueError('invalid integration controls')
    def ef(r):
        with torch.enable_grad():
            t=r.detach().requires_grad_(True);e=energy(t);f=-torch.autograd.grad(e,t)[0]
        return e.detach(),f.detach()
    e,f=ef(x);out=[float(e+(.5*mass*v.square()).sum())];path=[x.clone()]
    for _ in range(steps):
        v=v+.5*dt*f/mass;x=x+dt*v;e,f=ef(x);v=v+.5*dt*f/mass;out.append(float(e+(.5*mass*v.square()).sum()));path.append(x.clone())
    return torch.stack(path),torch.tensor(out,dtype=D)

class NeighborRanker:
    """Nearest-neighbor ranking using normalized descriptors; group holdout audit.
    Never certifies feasibility. Distance is an OOD diagnostic, not probability.
    """
    def fit(self,x,y,k=5):
        x=torch.as_tensor(x,dtype=D);y=torch.as_tensor(y,dtype=D)
        if x.ndim!=2 or y.shape!=(len(x),) or not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all() or k<1:raise ValueError('invalid training')
        self.mu=x.mean(0);sd=x.std(0,unbiased=False);self.sd=torch.where(sd>1e-8,sd,self.mu.abs().clamp_min(1.));self.x=(x-self.mu)/self.sd;self.y=y;self.k=min(k,len(x));return self
    def predict(self,x):
        q=(torch.as_tensor(x,dtype=D)-self.mu)/self.sd;d=torch.cdist(q,self.x);v,i=d.topk(self.k,largest=False);w=1/(v+1e-6);return (w*self.y[i]).sum(-1)/w.sum(-1),v[:,0]

def exact_cartesian_response(H,perturbations,max_order=4,gap_tol=1e-9):
    """Nondegenerate Rayleigh-Schroedinger multivariate derivatives of H+sum F_i V_i.
    Intermediate normalization; exact (up to numerical roundoff) for this finite
    Hermitian Hamiltonian, not for a basis or electronic model beyond it.
    Returns energy derivative tensors and wavefunction Taylor coefficients.
    """
    H=torch.as_tensor(H);dtype=torch.complex128 if H.is_complex() or torch.as_tensor(perturbations).is_complex() else D;H=H.to(dtype);V=torch.as_tensor(perturbations).to(dtype)
    if H.ndim!=2 or H.shape[0]!=H.shape[1] or len(H)<2 or V.shape!=(3,*H.shape) or not 1<=max_order<=4 or not torch.isfinite(H).all() or not torch.isfinite(V).all() or not torch.allclose(H,H.mH) or not torch.allclose(V,V.mH):raise ValueError('invalid Hermitian field Hamiltonian')
    vals,U=torch.linalg.eigh(H);e0=vals[0];v=U[:,0];gap=vals[1]-e0
    if gap<gap_tol:raise ValueError('degenerate or near-degenerate ground state')
    R=(U[:,1:]/(e0-vals[1:]))@U[:,1:].mH;zero=(0,0,0);p={zero:v};e={zero:e0};out={}
    for k in range(1,max_order+1):
        for a in (a for a in product(range(k+1),repeat=3) if sum(a)==k):
            z=torch.zeros_like(v)
            for i in range(3):
                if a[i]:b=list(a);b[i]-=1;z=z+V[i]@p[tuple(b)]
            e[a]=torch.vdot(v,z).real
            for b in (b for b in product(*(range(j+1) for j in a)) if 0<sum(b)<k):z=z-e[b]*p[tuple(x-y for x,y in zip(a,b))]
            p[a]=R@z
        t=torch.zeros((3,)*k,dtype=D)
        for ix in product(range(3),repeat=k):
            a=tuple(ix.count(i) for i in range(3));t[ix]=e[a]*math.prod(math.factorial(j) for j in a)
        out[k]=t
    return out,p,dict(ground_energy=float(e0),gap=float(gap))

def response_subspaces(H,V,tolerances,max_order=4):
    """Search response-informed subspaces, audit all Cartesian components.
    Candidate bases are nested spans of Taylor wavefunction jets, in fixed gauge.
    This finite reference algorithm requires a dense Hamiltonian.
    """
    H=torch.as_tensor(H);V=torch.as_tensor(V);ref,p,meta=exact_cartesian_response(H,V,max_order);rows=[]
    for order in range(1,max_order+1):
        a=torch.stack([v for k,v in p.items() if sum(k)<=order],1);u,s,_=torch.linalg.svd(a,full_matrices=False);r=max(2,int((s>1e-11).sum()));B=u[:,:r];Hr=B.mH@H.to(B)@B;Vr=torch.stack([B.mH@x.to(B)@B for x in V]);out,_,_=exact_cartesian_response(Hr,Vr,max_order);err,ok=audit_response(ref,out,tolerances);rows.append(dict(order=order,rank=r,errors=err,feasible=ok,matrix_elements=r*r))
    return rows,ref,meta


class CorrelatedCellHead(torch.nn.Module):
    """Trainable scalar correction for fixed long-range cells. Correlation inputs
    must be constant during MD or differentiable functions of current geometry.
    A learned head is not a physical interaction law until reference trained.
    """
    def __init__(self,width=16,max_order=6,length=4.):
        super().__init__();self.atomic=torch.nn.Embedding(119,width);self.order=torch.nn.Embedding(max_order+1,width);self.length=length;self.max_order=max_order
        self.net=torch.nn.Sequential(torch.nn.Linear(2*width+4,width),torch.nn.SiLU(),torch.nn.Linear(width,1))
    def forward(self,z,x,cells,correlation):
        corr=correlation(x) if callable(correlation) else torch.as_tensor(correlation,dtype=x.dtype,device=x.device);h=self.atomic(z);energy=x.sum()*0
        for c in cells:
            if not 2<=len(c)<=self.max_order:raise ValueError('cell order outside model')
            i,j=torch.triu_indices(len(c),len(c),1,device=x.device);ids=torch.tensor(c,device=x.device);a,b=ids[i],ids[j];r=(x[a]-x[b]).square().sum(-1)/self.length**2;v=corr[a,b];f=torch.stack((torch.log1p(r).mean(),torch.exp(-r).mean(),v.mean(),v.square().mean())).to(h);w=self.net(torch.cat((h[ids].mean(0),self.order.weight[len(c)],f))).squeeze();energy=energy+w
        return energy
