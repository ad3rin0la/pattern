"""Compressed joint MPO for PERC-EN; exact-arithmetic error accounting."""
import torch
import math
from .electron_nuclear import Hamiltonian, norm, ranks, round_bonds, TensorTrain, AdaptiveEN, scale, schmidt_weights

class MPOHamiltonian(Hamiltonian):
    def __init__(self, terms, n_electronic, *, mpo_tolerance=1e-11, mpo_cap=128):
        super().__init__(terms,n_electronic)
        if mpo_tolerance<0 or mpo_cap<1: raise ValueError('invalid MPO controls')
        n=len(self.shape); L=len(self.terms); cores=[]
        for j,d in enumerate(self.shape):
            a=torch.zeros((1 if j==0 else L,d*d,1 if j==n-1 else L),dtype=torch.complex128)
            for k,t in enumerate(self.terms):
                a[0 if j==0 else k,:,0 if j==n-1 else k]=t.operators[j].reshape(-1)*(t.coefficient if j==0 else 1)
            cores.append(a)
        train,self.operator_error,self.operator_tails=round_bonds(TensorTrain(tuple(cores)),(min(mpo_cap,L),)*(n-1),mpo_tolerance)
        self.mpo=tuple(a.reshape(a.shape[0],d,d,a.shape[2]) for a,d in zip(train.cores,self.shape))
        self.mpo_parameters=train.parameters; self.mpo_ranks=ranks(train)
        self._ops=tuple(torch.stack(site) for site in zip(*(t.operators for t in self.terms)))
        self._weights=torch.tensor([complex(t.coefficient) for t in self.terms],dtype=torch.complex128)
        self._shifted=[]
        for j,(w,d) in enumerate(zip(self.mpo,self.shape)):
            l,_,_,r=w.shape
            a=w.new_zeros((l+(j>0),d,d,r+(j<n-1)))
            a[:l,:,:,:r]=w
            a[-1,:,:,-1]=torch.eye(d,dtype=w.dtype)
            self._shifted.append(a)

    def energy(self,x):
        # Batched contractions against the ORIGINAL terms, not approximate MPO.
        env=x.cores[0].new_ones((len(self.terms),1,1))
        for a,o in zip(x.cores,self._ops):
            env=torch.einsum('tab,api,tpq,bqj->tij',env,a.conj(),o,a)
        return float(torch.sum(self._weights*env[:,0,0]).real)

    def action(self,x,caps,tolerance,shift=0.,batch=4):
        if x.shape!=self.shape: raise ValueError('state shape mismatch')
        ws=self.mpo
        if shift:
            first=self._shifted[0].clone();first[:,:,:,-1]*=-shift
            ws=(first,*self._shifted[1:])
        out=[]
        for w,a in zip(ws,x.cores):
            z=torch.einsum('apqb,cqd->acpbd',w,a)
            out.append(z.reshape(w.shape[0]*a.shape[0],a.shape[1],w.shape[-1]*a.shape[-1]))
        result,e,s=round_bonds(TensorTrain(tuple(out)),caps,tolerance)
        return result,e+self.operator_error*norm(x),s


class ReuseAdaptiveEN(AdaptiveEN):
    """Same certificate and acceptance test; retain bond headroom, enrich together."""
    def run(self,initial,t_end,dt,callback=None,*,rank_refiner=None):
        if initial.shape!=self.H.shape or t_end<=0 or dt<=0: raise ValueError('invalid initial state/time')
        x=TensorTrain(tuple(a.to(device='cpu',dtype=torch.complex128) for a in initial.cores))
        n=norm(x)
        if n<1e-15: raise ValueError('zero initial state')
        x=scale(x,1/n);E0=self.H.energy(x);err=0.;t=0.;hist=[]
        if any(a>b for a,b in zip(ranks(x),self.limits)): raise ValueError('initial rank exceeds cap')
        # Try a modest reduction on every bond; recurrence errors charge any omitted directions.
        caps=[min(l,k+2) for k,l in zip(ranks(x),self.limits)];h=dt
        while t<t_end-1e-12:
            h=min(h,t_end-t);attempt=0
            while True:
                attempt+=1
                if attempt>self.c.max_attempts: raise RuntimeError('adaptive step attempt limit')
                alloc=max(0.,self.budget-err)*h/(t_end-t)
                y,e,s,info=self._trial(x,h,tuple(caps),alloc)
                ed=abs(self.H.energy(y)-E0) if y is not None else math.inf
                if e<=alloc and ed<=self.c.energy_tolerance: break
                eligible=[i for i in range(len(caps)) if caps[i]<self.limits[i] and s[i]>max(1e-14,alloc*1e-4)]
                if eligible:
                    if rank_refiner is not None and attempt == 1:
                        suggested=tuple(rank_refiner(x,tuple(caps),tuple(s),tuple(eligible),alloc))
                        if suggested and set(suggested).issubset(eligible):
                            eligible=list(dict.fromkeys(suggested))
                    for i in eligible: caps[i]=min(self.limits[i],max(caps[i]+1,math.ceil(1.5*caps[i])))
                else:
                    h*=.5
                    if h<self.c.min_dt: raise RuntimeError('certificate/energy unmet at minimum step; increase rank/order or loosen tolerance')
            x=y;t+=h;err+=e
            weights=schmidt_weights(x,self.H.ne-1)
            rec=dict(t=t,dt=h,bound=err,increment=e,attempts=attempt,ranks=ranks(x),caps=tuple(caps),
                     electronic_bonds=ranks(x)[:self.H.ne-1],interface_bond=ranks(x)[self.H.ne-1],
                     nuclear_bonds=ranks(x)[self.H.ne:],parameters=x.parameters,energy_error=ed,
                     schmidt_tail=float(weights[1:].sum()),schmidt_tail_error_bound=min(1.,err),
                     observable_bounds={o.name:o.diameter*min(1.,err) for o in self.obs},
                     observables=self.H.values(x,self.obs),**info)
            hist.append(rec)
            if callback: callback(x,rec)
            caps=[min(l,max(k+1,oldcap-1)) for k,l,oldcap in zip(ranks(x),self.limits,caps)]
            h=min(dt,2*h)
        return x,hist



class UnbatchedMPOHamiltonian(MPOHamiltonian):
    """Ablation: original product-term energy contractions, compressed action."""
    energy=Hamiltonian.energy
