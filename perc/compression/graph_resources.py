"""Bounded general graph tensor-network charts (loops permitted).
Dense audit/variational prototype, not symmetry-adapted. Graphs use one
physical leg per vertex, one virtual leg per edge; caller may supply graphs.
"""
from itertools import combinations
import math
import torch
import networkx as nx
from .spin_tree import expect,mean_width
D=torch.float64

def candidate_graphs(positions,correlation=None,cells=(),max_extra=2):
    x=torch.as_tensor(positions,dtype=D);n=len(x);d=torch.cdist(x,x);d=d/max(float(d.max()),1e-15);c=torch.zeros_like(d) if correlation is None else torch.as_tensor(correlation,dtype=D)
    if n<2 or x.ndim!=2 or c.shape!=d.shape or not torch.isfinite(x).all() or not torch.isfinite(c).all() or not torch.allclose(c,c.T) or (c<0).any() or max_extra<0:raise ValueError('invalid graph controls')
    c=c/max(float(c.max()),1e-15);a=torch.zeros_like(d)
    for cell in cells:
        ids=tuple(cell)
        if len(ids)<2 or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=n:raise ValueError('invalid cell')
        for i,j in combinations(ids,2):a[i,j]+=mean_width(x[list(ids)])/len(ids);a[j,i]=a[i,j]
    a=a/max(float(a.max()),1e-15);edges=list(combinations(range(n),2));score={e:float(d[e]-c[e]-a[e]) for e in edges}
    G=nx.Graph();G.add_nodes_from(range(n));G.add_weighted_edges_from((i,j,v) for (i,j),v in score.items());mst=tuple(sorted(tuple(sorted(e)) for e in nx.minimum_spanning_tree(G).edges()))
    path=tuple((i,i+1) for i in range(n-1));star=tuple((0,i) for i in range(1,n));ring=tuple(sorted(set(path+((0,n-1),))))
    out={path,star,ring,mst};base=set(mst)
    for e in sorted((e for e in edges if e not in base),key=lambda e:(score[e],e))[:max_extra]:base.add(e);out.add(tuple(sorted(base)))
    return tuple(sorted(out,key=lambda e:(len(e),e)))

class GraphState:
    def __init__(self,dims,edges,ranks,seed=0,dtype=D,max_dim=4096,max_core=200000):
        self.dims=tuple(dims);self.n=len(dims);self.edges=tuple(tuple(sorted(e)) for e in edges);self.ranks=tuple(ranks)
        if self.n<2 or math.prod(dims)>max_dim or self.n+len(edges)>52 or len(set(self.edges))!=len(edges) or len(ranks)!=len(edges) or any(len(e)!=2 or not 0<=e[0]<e[1]<self.n for e in self.edges) or any(r<1 for r in ranks):raise ValueError('invalid graph')
        g=nx.Graph();g.add_nodes_from(range(self.n));g.add_edges_from(self.edges)
        if not nx.is_connected(g):raise ValueError('connected graph required')
        self.inc=tuple(tuple(k for k,e in enumerate(self.edges) if i in e) for i in range(self.n));gen=torch.Generator().manual_seed(seed);self.params=[]
        for i,inc in enumerate(self.inc):
            sh=(dims[i],)+tuple(ranks[j] for j in inc)
            if math.prod(sh)>max_core:raise ValueError('core cap exceeded')
            self.params.append(torch.nn.Parameter(torch.randn(sh,dtype=dtype,generator=gen)/math.sqrt(math.prod(sh))))
    def state(self):
        args=[]
        for i,(a,inc) in enumerate(zip(self.params,self.inc)):args.extend((a,[i]+[self.n+k for k in inc]))
        y=torch.einsum(*args,list(range(self.n))).reshape(-1);return y/y.norm().clamp_min(1e-30)
    def fit(self,reference,ops,tolerances,steps=100,state_tol=None):
        ref=torch.as_tensor(reference).to(self.params[0]).reshape(-1);ref=ref/ref.norm();targets={k:expect(ref,o).detach() for k,o in ops.items()};best=None
        def score():
            nonlocal best
            y=self.state();errs={k:float((expect(y,o)-v).abs().detach()) for (k,o),v in zip(ops.items(),targets.values())};fid=float((1-torch.vdot(ref,y).abs().square()).clamp_min(0).detach());v=max([errs[k]/max(tolerances[k],1e-15) for k in errs]+([fid/max(state_tol,1e-15)] if state_tol is not None else []))
            if best is None or v<best[0]:best=(v,errs,fid,[p.detach().clone() for p in self.params])
            return v<=1
        if not score() and steps:
            opt=torch.optim.LBFGS(self.params,lr=.7,max_iter=steps,line_search_fn='strong_wolfe',tolerance_grad=1e-12,tolerance_change=1e-15)
            def closure():
                opt.zero_grad();y=self.state();loss=sum(((expect(y,o)-targets[k]).abs()/max(float(targets[k].abs()),.1)).square() for k,o in ops.items());
                if state_tol is not None:loss=loss+(1-torch.vdot(ref,y).abs().square()).clamp_min(0)
                loss.backward();return loss
            opt.step(closure);score()
        with torch.no_grad():
            for p,v in zip(self.params,best[3]):p.copy_(v)
        return dict(errors=best[1],infidelity=best[2],feasible=best[0]<=1)
    def resources(self,positions):
        x=torch.as_tensor(positions,dtype=D);return dict(parameters=sum(p.numel() for p in self.params),geometry=sum(float((x[i]-x[j]).norm())*math.log2(r) for (i,j),r in zip(self.edges,self.ranks)))

def optimize_graphs(reference,dims,positions,operators,tolerances,*,graphs=None,correlation=None,cells=(),rank_caps=(1,2),steps=100,restarts=2,max_candidates=32,state_tol=None):
    graphs=candidate_graphs(positions,correlation,cells) if graphs is None else graphs;best=None;rows=[];count=0
    for e in graphs:
        rank_options=list(dict.fromkeys([tuple([k]*len(e)) for k in rank_caps]+[tuple(max(rank_caps) if j!=i else min(rank_caps) for j in range(len(e))) for i in range(len(e))]))
        for r in rank_options:
            if count>=max_candidates:break
            count+=1;result=None
            for seed in range(restarts):
                m=GraphState(dims,e,r,seed=seed,dtype=torch.complex128 if torch.as_tensor(reference).is_complex() else D);audit=m.fit(reference,operators,tolerances,steps,state_tol);res=m.resources(positions);row=dict(edges=e,ranks=r,**audit,**res,objective=res['parameters']+.1*res['geometry']);result=row
                if audit['feasible']:
                    if best is None or row['objective']<best[0]:best=(row['objective'],m,row)
                    break
            rows.append(result)
    if best is None:raise ValueError('no feasible graph found')
    return best[1],best[2],rows
