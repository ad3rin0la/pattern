"""Hierarchical, Cartesian-field extension of the shared ObservablePERC backend.

Fixed tree, exact distinct-subset CP contractions, optional queried spin
coefficients. Owner-dependent readouts, no dense atom-pair matrix. Two
fidelity charts (low and high) share a baseline and a gated correction.
Rank means CP channel count, not TT bond dimension. The existing explicit
CP/TT ObservablePERC remains available for detailed finite-system audits.
"""
import math
import itertools
import torch
from torch import nn
from .observable_potential import ObservablePERC,CHANNELS,DEFAULT_CAPS,ObservableResolution
from .global_tensor_operators import hierarchical_channels
from .global_complex import GlobalComplex
from .sparse_cells import neighbor_pairs,displacement
from .multimodal_encoder import smoothstep
from .cartesian_response import tensor_basis,field_energy

def pairings(s):
    if not s:yield ();return
    for i in range(1,len(s)):
        for p in pairings(s[1:i]+s[i+1:]):yield ((s[0],s[i]),)+p

def singlet_spin_tensor(s,X,coefficient,correction=None):
    """SU(2)-invariant even-order tensor with geometry-dependent pairings.

    Sum of pair weights is one, so z...z equals the scalar cumulant.
    This parameterization is restricted; does not enforce quantum
    N-representability. Intended for time-reversal-invariant singlets.
    """
    k=len(s)
    if k not in (2,4):raise ValueError("spin tensor head supports orders 2 and 4")
    ps=list(pairings(tuple(range(k))))
    d=torch.stack([sum((X[s[i]]-X[s[j]]).square().sum() for i,j in p) for p in ps])
    w=coefficient*torch.softmax(-d/4,0)
    if correction is not None:
        if correction.shape!=w.shape:raise ValueError('pairing correction shape')
        w=w+correction-correction.mean()
    I=torch.eye(3,dtype=X.dtype,device=X.device)
    T=X.new_zeros((3,)*k)
    for a,p in zip(w,ps):
        args=[]
        for i,j in p:args.extend((I,[i,j]))
        T=T+a*torch.einsum(*args,list(range(k)))
    return T

class HierarchicalObservableHead(nn.Module):
    def __init__(self,width,order,rank):
        super().__init__();self.order=order;self.rank=rank
        self.resolution=ObservableResolution(width,order,rank)
        self.spatial=nn.Linear(width,order-1);self.fidelity=nn.Linear(width,order-1)
        self.factors=nn.Linear(width,(order-1)*rank)
        self.read=nn.Linear(width,(order-1)*rank)
        nn.init.constant_(self.spatial.bias,.5);nn.init.constant_(self.fidelity.bias,.5)
        self.vector_weights=nn.Linear(width,rank)
        self.tensor_mix=nn.Parameter(torch.ones(order-1,rank,5)*.1)
    def forward(self,H,coarse,X,tree,states,*,adaptive,cap,high,queries=(),response_degree=0,even_spin=False):
        n=len(H);K=self.order;rank=self.rank
        f=torch.tanh(self.factors(H)).reshape(n,K-1,rank)
        c=torch.tanh(self.factors(coarse)).reshape(n,K-1,rank)
        fine=hierarchical_channels(f.flatten(1),tree,K)
        rough=hierarchical_channels(c.flatten(1),tree,K)
        zero=X.sum()*0;total=zero;activity=zero;coeffs={};diagnostics={}
        tensors=X.new_zeros((3,)*response_degree) if response_degree else None
        owned_queries={}
        for q in queries:owned_queries.setdefault((tree.interaction_owner(q).sites,len(q)),[]).append(q)
        for s,a in fine.items():
            h=states[s];o,g=self.resolution(h,adaptive,cap)
            sp=smoothstep((self.spatial(h)+1)/2) if adaptive else torch.ones_like(o)
            fi=smoothstep((self.fidelity(h)+1)/2) if adaptive and high else torch.ones_like(o)
            read=self.read(h).reshape(K-1,rank)
            ids=list(s);Y=X[ids]-X[ids].mean(0);spread=Y.square().sum(-1).mean()
            # Normalize channel growth and decay at large separation.
            # Rank-specific Cartesian covariant vectors/second moments.
            if response_degree:
                w=torch.tanh(self.vector_weights(H[ids]))
                V=w.T@Y/len(ids)/(1+spread).sqrt()
                Q=torch.einsum("nr,ni,nj->rij",1+w.square(),Y,Y)/len(ids)/(1+spread)
            weights=X.new_zeros((rank,5)) if response_degree else None
            for k in range(2,min(K,len(s))+1):
                if even_spin and k%2:continue
                j=k-2;gk=o[j]*g[j]*fi[j]*read[j]/((max(1,len(s))*(1+spread))**(k-1)*math.sqrt(rank))
                aa=a[k-1].reshape(K-1,rank)[j];bb=rough[s][k-1].reshape(K-1,rank)[j]
                channel=(sp[j]*aa+(1-sp[j])*bb)*gk
                total=total+channel.sum()
                if response_degree:weights=weights+channel[:,None]*self.tensor_mix[j]
                diagnostics[(s,k)]=(o[j],g[j],sp[j],fi[j])
                activity=activity+o[j]*g[j].sum()*(1+sp[j]+(fi[j] if high else 0))
                for q in owned_queries.get((s,k),()):
                    aa=f[list(q),j].prod(0);bb=c[list(q),j].prod(0)
                    coeffs[q]=((sp[j]*aa+(1-sp[j])*bb)*gk).sum()
            if response_degree and len(s)>=2:
                from .cartesian_response import weighted_tensor_basis
                tensors=tensors+weighted_tensor_basis(V,Q,weights,response_degree)
        return total,tensors,coeffs,activity,diagnostics

class HierarchicalObservablePERC(ObservablePERC):
    """Scalable finite molecular chart, singleton or fragment sites.

    Hierarchy must be fixed by caller for a trajectory. The hierarchy is
    over groups (not atom indices). Baseline(R,field) is optional and must
    use matched reference units/conventions; training uses residual labels.
    The two fidelity levels are learned LOW and HIGH residuals. They are
    NOT electronic solver invocations or a guarantee of cheaper FLOPs.
    """
    def __init__(self,width=16,caps=None,contexts=("residual",),adaptive=True,r_on=4.,r_off=5.):
        nn.Module.__init__(self);self.width=width;self.caps=dict(DEFAULT_CAPS if caps is None else caps)
        if set(self.caps)!=set(CHANNELS) or any(not 2<=k<=6 or r<1 for k,r in self.caps.values()):raise ValueError("invalid caps")
        self.contexts=tuple(contexts);self.adaptive=adaptive;self.selected_caps=None
        self.r_on=r_on;self.r_off=r_off
        if not self.contexts or not 0<=r_on<r_off:raise ValueError("invalid chart")
        self.atom=nn.Embedding(119,width);self.ctx=nn.Embedding(len(contexts),width)
        self.internal=nn.Linear(3,width)
        self.radial=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,width))
        self.low=nn.ModuleDict({m:HierarchicalObservableHead(width,*self.caps[m]) for m in CHANNELS})
        self.high=nn.ModuleDict({m:HierarchicalObservableHead(width,*self.caps[m]) for m in CHANNELS})
        self.spin_energy=nn.Parameter(torch.zeros(len(contexts)))
        self.spin_pair=nn.ModuleDict({m:nn.Sequential(nn.Linear(2*width+1,width),nn.SiLU(),nn.Linear(width,self.caps['spin'][1])) for m in ('low','high')})
    def forward(self,z,R,groups,*,context,hierarchy,charges=None,field_vector=None,fidelity="high",caps=None,
                spin_queries=(),coefficient_queries=(),diagnostics=False,baseline=None,cell=None):
        if cell is not None:raise ValueError("hierarchical Cartesian molecular chart has no periodic response convention")
        if R.shape!=(len(z),3) or sorted(i for g in groups for i in g)!=list(range(len(z))) or any(not g for g in groups):raise ValueError("invalid groups")
        if fidelity not in ("low","high") or hierarchy.natoms!=len(groups):raise ValueError("invalid fidelity or hierarchy")
        caps=self.selected_caps if caps is None else caps
        q=R.new_zeros(len(groups)) if charges is None else torch.as_tensor(charges,dtype=R.dtype,device=R.device)
        if q.shape!=(len(groups),):raise ValueError("invalid charges")
        ci=self.contexts.index(context);h=[];centers=[]
        for j,g in enumerate(groups):
            x=R[list(g)];c=x.mean(0)
            h.append(self.atom(z[list(g)]).mean(0)+self.ctx.weight[ci]+self.internal(torch.stack((R.new_tensor(len(g)).log(),q[j],(x-c).square().sum(-1).mean()))))
            centers.append(c)
        H=torch.stack(h);X=torch.stack(centers)
        i,j=neighbor_pairs(X,self.r_off).T
        d=(X[i]-X[j]).square().sum(-1)
        w=1-smoothstep((d-self.r_on**2)/(self.r_off**2-self.r_on**2))
        msg=self.radial(torch.exp(-d[:,None]/R.new_tensor([.5,2.,8.,32.])))*w[:,None]
        H=H+torch.zeros_like(H).index_add(0,i,msg).index_add(0,j,msg)
        states={s.sites:H[list(s.sites)].mean(0) for s in hierarchy.nodes()}
        coarse=torch.zeros_like(H)
        for s in hierarchy.leaves():
            ids=torch.tensor(s.sites,device=H.device);coarse=coarse.index_add(0,ids,states[s.sites].expand(len(ids),-1))
        f=R.new_zeros(3) if field_vector is None else torch.as_tensor(field_vector,dtype=R.dtype,device=R.device)
        if f.shape!=(3,):raise ValueError("Cartesian field vector required")
        zero=R.sum()*0;totals={m:zero for m in CHANNELS};queries={m:{} for m in CHANNELS}
        tensors=[R.new_zeros((3,)*k) for k in range(1,5)];activity=zero;gates={}
        for name,heads in (("low",self.low),("high",self.high)):
            if name=="high" and fidelity=="low":continue
            for m in CHANNELS:
                degree=int(m[-1]) if m.startswith("response") else 0
                qs=tuple(set(spin_queries)|set(coefficient_queries)) if m=="spin" else coefficient_queries if m in ("energy","force") else ()
                a,T,c,cost,g=heads[m](H,coarse,X,hierarchy,states,adaptive=self.adaptive,cap=None if caps is None else caps.get(m),
                                      high=name=="high",queries=qs,response_degree=degree,even_spin=m=='spin')
                totals[m]=totals[m]+a;activity=activity+cost;gates[(name,m)]=g
                if degree:tensors[degree-1]=tensors[degree-1]+T
                for s,v in c.items():queries[m][s]=queries[m].get(s,zero)+v
        E=totals["energy"]+totals["force"]+self.spin_energy[ci]*totals["spin"]+field_energy(tensors,f)
        if baseline is not None:E=E+baseline(R,f)
        if diagnostics:
            spin=queries["spin"]
            st={}
            for s,v in spin.items():
                if len(s)==2:st[s]=singlet_spin_tensor(s,X,v)
                elif len(s)==4:
                    ps=list(pairings(tuple(range(4))));owner=hierarchy.interaction_owner(s).sites
                    corr=R.new_zeros(len(ps))
                    for name in ("low","high"):
                        if (name,"spin") not in gates or (owner,4) not in gates[(name,"spin")]:continue
                        o,g,sp,fi=gates[(name,"spin")][(owner,4)]
                        # Independent signed invariant components; the trace-free
                        # correction does not change the longitudinal cumulant.
                        values=[]
                        for p in ps:
                            factors=[]
                            for i,j in p:
                                a,b=s[i],s[j];r2=(X[a]-X[b]).square().sum()
                                f=torch.cat((H[a]+H[b],(H[a]-H[b]).square(),torch.log1p(r2).reshape(1)))
                                factors.append(torch.tanh(self.spin_pair[name](f))/(1+r2))
                            values.append((factors[0]*factors[1]*g).sum()*o*fi/math.sqrt(len(g)))
                        corr=corr+torch.stack(values)
                    st[s]=singlet_spin_tensor(s,X,v,corr)
            # Coefficient queries refer to residual energy, not baseline.
            cs={s:queries["energy"].get(s,zero)+queries["force"].get(s,zero)+self.spin_energy[ci]*spin.get(s,zero) for s in coefficient_queries}
            return E,dict(spin=spin,spin_tensors=st,cartesian=tensors,coefficients=cs,gates=gates,cost_proxy=activity)
        return E
