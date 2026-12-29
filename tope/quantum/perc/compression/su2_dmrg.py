"""Native SU(2) x U(1) tree-DMRG (real CPU reference implementation).

No global wavefunction, global Hamiltonian, or dense reference is needed by
sweeps. Local magnetic environments are contracted in batches and projected
onto the reduced Clebsch--Gordan parameter space. The one-node generalized
Ritz solve is dense and capped; this is not a reduced-Wigner MPO engine or a
production two-site algorithm. Direct MPOs require ordered contiguous trees.
Tree charts are solved independently.
"""
from dataclasses import dataclass
from itertools import combinations
import copy
import math
import time
import torch
from .spin_tree import cg, leaves, chain, trees, orbital_site, mean_width

D = torch.float64

@dataclass(frozen=True)
class ProductTerm:
    coefficient: float
    operators: tuple

@dataclass
class _Node:
    tree: object
    sectors: dict
    blocks: dict
    left: object = None
    right: object = None
    parent: object = None
    leaf: object = None


def _slices(sectors):
    out = {}; offset = 0
    for k,m in sectors.items():
        n = m*(k[1]+1); out[k] = slice(offset,offset+n); offset += n
    return out,offset


def _fusions(a,b):
    for ka,ma in a.items():
        for kb,mb in b.items():
            for j in range(abs(ka[1]-kb[1]),ka[1]+kb[1]+1,2):
                yield ka,kb,(ka[0]+kb[0],j),ma,mb


def _leaf(site):
    sectors={}; idx={}; off=0
    for k in site.irreps:
        sectors[k]=sectors.get(k,0)+1; idx.setdefault(k,[]).extend(range(off,off+k[1]+1)); off+=k[1]+1
    return sectors,torch.eye(site.dim,dtype=D)[:,[i for k in sectors for i in idx[k]]]


def _parity(o,site):
    if not site.fermion:return 0
    p=torch.tensor(site.charges)%2; odd=p[:,None]!=p[None,:]
    even_n=bool((o[~odd].abs()>0).any()); odd_n=bool((o[odd].abs()>0).any())
    if even_n and odd_n:raise ValueError('fermionic local operator must have definite parity; split into even/odd terms')
    return int(odd_n)


@dataclass(frozen=True)
class _MPO:
    cores: tuple


def _prepare(terms,sites,order):
    """Conjugate product operators by the graded orbital permutation.

    For an inversion (i,j), G O G contributes (-1)^(p_i p_j) and
    right parity factors P_i^p_j P_j^p_i. Operators are kept indexed by
    original site IDs. This also supports hopping terms with odd local factors.
    """
    n=len(sites); loc={i:j for j,i in enumerate(order)}
    if hasattr(terms,'cores'):
        if tuple(order)!=tuple(range(n)):raise ValueError('direct MPO requires contiguous ordered tree; supply product terms for graded reordering')
        w=tuple(torch.as_tensor(a) for a in terms.cores)
        if len(w)!=n or any(a.ndim!=4 or a.is_complex() or a.shape[2:]!=(site.dim,site.dim) or not torch.isfinite(a).all() for a,site in zip(w,sites)) or w[0].shape[0]!=1 or w[-1].shape[1]!=1 or any(a.shape[1]!=b.shape[0] for a,b in zip(w,w[1:])):raise ValueError('invalid real MPO')
        return _MPO(tuple(a.to(dtype=D,device='cpu') for a in w))
    inv=[(i,j) for i,j in combinations(range(n),2) if sites[i].fermion and sites[j].fermion and loc[i]>loc[j]]
    ps=[torch.diag(torch.tensor([(-1.)**q for q in s.charges],dtype=D)) for s in sites]
    ws=[]; coeff=[]
    for term in terms:
        if len(term.operators)!=n:raise ValueError('term/site mismatch')
        if abs(complex(term.coefficient).imag)>0:raise ValueError('real Hamiltonian required')
        w=[]
        for o,s in zip(term.operators,sites):
            o=torch.as_tensor(o)
            if o.is_complex() or o.shape!=(s.dim,s.dim) or not torch.isfinite(o).all():raise ValueError('real finite local matrix required')
            w.append(o.to(dtype=D,device='cpu'))
        c=float(complex(term.coefficient).real)
        if not math.isfinite(c):raise ValueError('invalid coefficient')
        if c==0 or any(not bool(o.any()) for o in w):continue
        if inv:
            p=[_parity(o,s) for o,s in zip(w,sites)];mask=[0]*n
            for i,j in inv:
                c*=(-1)**(p[i]*p[j]);mask[i]^=p[j];mask[j]^=p[i]
            w=[o@P if m else o for o,P,m in zip(w,ps,mask)]
        ws.append(w);coeff.append(c)
    if not ws: # legitimate zero operator
        ws=[[torch.eye(s.dim,dtype=D) for s in sites]];coeff=[0.]
    return torch.tensor(coeff,dtype=D),tuple(torch.stack([w[i] for w in ws]) for i in range(n))


class SU2TreeDMRG:
    """Finite tree, fixed target (N,2S,2M), independent multiplicities per irrep.

    Initialization uses fusion rules, never an exact wavefunction. Every local
    tensor is a reduced intertwiner multiplied by fixed CG coefficients.
    Supports parity-graded orbital permutations for product-term operators.
    """
    def __init__(self,sites,tree,target,cap=2,*,seed=0,local_limit=256,local_elements=2_000_000,batch=64,sector_caps=None):
        self.sites=tuple(sites);self.tree=tree;self.target=tuple(target);self.order=leaves(tree);self.cap=cap
        self.local_limit=local_limit;self.local_elements=local_elements;self.batch=batch
        if len(sites)<2 or sorted(self.order)!=list(range(len(sites))) or min(cap,local_limit,local_elements,batch)<1:raise ValueError('invalid tree or controls')
        q,j,m=self.target
        if any(not isinstance(v,int) for v in target) or j<0 or abs(m)>j or (m+j)%2:raise ValueError('invalid target')
        self.gen=torch.Generator().manual_seed(seed);self.nodes=[]
        # Optional nonuniform multiplet ceilings. Unspecified sectors start
        # at one, rather than allocating the full global rank everywhere.
        sector_caps=None if sector_caps is None else {t:dict(v) for t,v in sector_caps.items()}
        if sector_caps is not None:
            if any(not isinstance(k,tuple) or len(k)!=2 or any(not isinstance(x,int) for x in k) or k[1]<0 or not isinstance(v,int) or not 1<=v<=cap for z in sector_caps.values() for k,v in z.items()):raise ValueError('invalid sector caps')
        self.sector_caps=sector_caps

        def build(t,root=False):
            if isinstance(t,int):
                s,B=_leaf(self.sites[t]);return _Node(t,s,{},leaf=B)
            l=build(t[0]);r=build(t[1]);d={}
            for ka,kb,k,ma,mb in _fusions(l.sectors,r.sectors):
                if not root or k==(q,j):d[k]=d.get(k,0)+ma*mb
            if not d:raise ValueError('target unavailable')
            d={k:(1 if root else min(v,cap if sector_caps is None else sector_caps.get(t,{}).get(k,1))) for k,v in sorted(d.items())}
            n=_Node(t,d,{},l,r);l.parent=r.parent=n
            for ka,kb,k,ma,mb in _fusions(l.sectors,r.sectors):
                if k in d:n.blocks[ka,kb,k]=torch.randn(ma,mb,d[k],dtype=D,generator=self.gen)/math.sqrt(max(1,ma*mb))
            self.nodes.append(n);return n
        self.root=build(tree,True)
        # Remove irreps that cannot reach target given the initial topology.
        def prune(n):
            if n.leaf is not None:return
            for side,ch in enumerate((n.left,n.right)):
                if ch.leaf is not None:continue
                keys={k[side] for k in n.blocks}
                ch.sectors={k:v for k,v in ch.sectors.items() if k in keys}
                ch.blocks={k:v for k,v in ch.blocks.items() if k[2] in keys};prune(ch)
        prune(self.root)
        self.identity=_prepare([ProductTerm(1.,tuple(torch.eye(s.dim,dtype=D) for s in self.sites))],self.sites,self.order)
        self.history=[];self.converged=False;self.local_solves=0;self.max_local_dimension=0;self.max_magnetic_dimension=0

    def _core(self,n,basis=False):
        ls,dl=_slices(n.left.sectors);rs,dr=_slices(n.right.sectors);os,do=_slices(n.sectors)
        root=n is self.root;do=1 if root else do
        p=sum(v.numel() for v in n.blocks.values())
        if dl*dr*do>self.local_elements or (basis and (p>self.local_limit or dl*dr*do*p>self.local_elements)):
            raise ValueError('local reduced/magnetic basis exceeds configured cap')
        out=torch.zeros((dl,dr,do,p) if basis else (dl,dr,do),dtype=D);off=0
        for (ka,kb,k),a in n.blocks.items():
            g=cg(ka[1],kb[1],k[1])
            if root:g=g[:,:,(self.target[2]+k[1])//2: (self.target[2]+k[1])//2+1]
            ma,mb,mc=a.shape; sl=(ls[ka],rs[kb],slice(0,1) if root else os[k]);na,nb,nc=g.shape
            if basis:
                for i in range(ma):
                    for j in range(mb):
                        for l in range(mc):
                            out[sl[0].start+i*na:sl[0].start+(i+1)*na,sl[1].start+j*nb:sl[1].start+(j+1)*nb,sl[2].start+l*nc:sl[2].start+(l+1)*nc,off]=g;off+=1
            else:out[sl]=torch.einsum('abc,ijk->aibjck',a,g).reshape(ma*na,mb*nb,mc*nc)
        return out

    def _env(self,ops,cores,active=None):
        up={};outside={};nt=ops[0].shape[0]
        def visit(n):
            k=id(n)
            if n.leaf is not None:v=torch.einsum('pa,tpq,qb->tab',n.leaf,ops[n.tree],n.leaf)
            else:
                A=visit(n.left);B=visit(n.right);C=cores[k]
                v=torch.einsum('tab,tcd,ace,bdf->tef',A,B,C,C)
            up[k]=v;return v
        visit(self.root)
        if active is None:return up[id(self.root)][:,0,0]
        # Build only environments on path from root to active node.
        path=[];p=active
        while p.parent is not None:path.append(p);p=p.parent
        E=torch.ones(nt,1,1,dtype=D)
        for child in reversed(path):
            par=child.parent;C=cores[id(par)]
            if child is par.left:E=torch.einsum('tcd,tef,ace,bdf->tab',up[id(par.right)],E,C,C)
            else:E=torch.einsum('tab,tef,ace,bdf->tcd',up[id(par.left)],E,C,C)
        return up[id(active.left)],up[id(active.right)],E

    def _mpo_env(self,w,cores,active=None):
        # MPO virtual boundaries follow the original contiguous leaf ordering.
        up={}
        def visit(n):
            k=id(n)
            if n.leaf is not None:v=torch.einsum('pa,xypq,qb->xyab',n.leaf,w[n.tree],n.leaf)
            else:
                A=visit(n.left);B=visit(n.right);C=cores[k]
                v=torch.einsum('xyab,yzcd,ace,bdf->xzef',A,B,C,C)
            up[k]=v;return v
        visit(self.root)
        if active is None:return up[id(self.root)].reshape(())
        path=[];p=active
        while p.parent is not None:path.append(p);p=p.parent
        E=torch.ones(1,1,1,1,dtype=D)
        for ch in reversed(path):
            p=ch.parent;C=cores[id(p)]
            if ch is p.left:E=torch.einsum('yzcd,xzef,ace,bdf->xyab',up[id(p.right)],E,C,C)
            else:E=torch.einsum('xyab,xzef,ace,bdf->yzcd',up[id(p.left)],E,C,C)
        return up[id(active.left)],up[id(active.right)],E

    def _chunks(self,prepared):
        c,w=prepared
        for i in range(0,len(c),self.batch):yield c[i:i+self.batch],tuple(z[i:i+self.batch] for z in w)

    def _matrix(self,n,prepared,cores,B):
        p=B.shape[-1];H=torch.zeros(p,p,dtype=D)
        if isinstance(prepared,_MPO):
            L,R,E=self._mpo_env(prepared.cores,cores,n)
            v=torch.einsum('xyab,yzcd,xzef,bdfq->aceq',L,R,E,B)
            return B.reshape(-1,p).T@v.reshape(-1,p)
        # Bound batched local magnetic action workspace as well.
        max_batch=max(1,self.local_elements//B.numel())
        c,w=prepared
        for i in range(0,len(c),min(self.batch,max_batch)):
            j=i+min(self.batch,max_batch);coef=c[i:j];ops=tuple(z[i:j] for z in w)
            L,R,E=self._env(ops,cores,n)
            # Project each local effective action directly onto reduced basis.
            v=torch.einsum('tab,tcd,tef,bdfq,t->aceq',L,R,E,B,coef)
            H+=B.reshape(-1,p).T@v.reshape(-1,p)
        return H

    def _norm(self,cores=None):
        cores={id(n):self._core(n) for n in self.nodes} if cores is None else cores
        return self._env(self.identity[1],cores)[0]

    @torch.no_grad()
    def expectation_prepared(self,prepared):
        cores={id(n):self._core(n) for n in self.nodes};norm=self._norm(cores)
        if not torch.isfinite(norm) or norm<=1e-28:raise ValueError('zero tree norm')
        if isinstance(prepared,_MPO):return float(self._mpo_env(prepared.cores,cores))/float(norm)
        return sum(float(torch.dot(c,self._env(w,cores))) for c,w in self._chunks(prepared))/float(norm)

    def expectation(self,terms):return self.expectation_prepared(_prepare(terms,self.sites,self.order))

    @torch.no_grad()
    def sweep(self,hamiltonian,sweeps=6,tolerance=1e-9,*,execution=None):
        if sweeps<1:raise ValueError('positive sweeps required')
        if execution is not None:
            from .tree_execution import device_sweep
            return device_sweep(self, hamiltonian, sweeps, tolerance, execution,
                                graph=getattr(execution, 'graph', None),
                                profile=getattr(execution, 'profile_sweeps', False))
        H=_prepare(hamiltonian,self.sites,self.order);self.converged=False
        for _ in range(sweeps):
            for n in (*self.nodes,*reversed(self.nodes)):
                cores={id(k):self._core(k) for k in self.nodes};B=self._core(n,True);p=B.shape[-1]
                N=self._matrix(n,self.identity,cores,B);A=self._matrix(n,H,cores,B)
                if not torch.allclose(A,A.T,atol=1e-8,rtol=1e-7):raise ValueError('local Hamiltonian not Hermitian')
                ev,U=torch.linalg.eigh((N+N.T)/2);keep=ev>max(1e-16,float(ev[-1])*1e-12)
                if not keep.any():raise ValueError('singular local norm')
                Q=U[:,keep]/ev[keep].sqrt();a=Q.T@((A+A.T)/2)@Q
                _,V=torch.linalg.eigh(a);v=Q@V[:,0];off=0
                for k,t in n.blocks.items():n.blocks[k]=v[off:off+t.numel()].reshape(t.shape).clone();off+=t.numel()
                self.local_solves+=1;self.max_local_dimension=max(self.max_local_dimension,p);self.max_magnetic_dimension=max(self.max_magnetic_dimension,B.numel()//p)
            e=self.expectation_prepared(H);self.history.append(e)
            if len(self.history)>1 and abs(self.history[-1]-self.history[-2])<=tolerance:self.converged=True;break
        return self.history[-1]

    def _change(self,n,k,X,Y):
        """Change reduced outgoing multiplicity, absorb inverse/projection above."""
        for key,a in list(n.blocks.items()):
            if key[2]==k:n.blocks[key]=torch.einsum('abc,cd->abd',a,X)
        p=n.parent;side=0 if p.left is n else 1
        for key,a in list(p.blocks.items()):
            if key[side]==k:p.blocks[key]=torch.einsum('ka,abc->kbc',Y,a) if side==0 else torch.einsum('kb,abc->akc',Y,a)
        n.sectors[k]=X.shape[1]

    @torch.no_grad()
    def canonicalize(self):
        # Bottom-up isometrization by reduced Gram blocks; no global state.
        for n in self.nodes[:-1]:
            C=self._core(n);s,_=_slices(n.sectors);G=C.reshape(-1,C.shape[-1]).T@C.reshape(-1,C.shape[-1])
            for k,sl in s.items():
                m=n.sectors[k];d=k[1]+1;g=torch.einsum('aibi->ab',G[sl,sl].reshape(m,d,m,d))/d
                ev,U=torch.linalg.eigh((g+g.T)/2);keep=ev>max(1e-28,float(ev[-1])*1e-13)
                # Keep a zero-weight channel if an entire irrep is inactive;
                # the pseudoinverse makes its parent contribution zero.
                if not keep.any():keep[-1]=True
                e=ev[keep].clamp_min(1e-28);V=U[:,keep]
                self._change(n,k,V/e.sqrt(),e.sqrt()[:,None]*V.T)
        return self

    @torch.no_grad()
    def truncate(self,cap,*,bond_caps=None):
        """Project each bond by multiplet-summed reduced density eigenvectors.

        Returns a copy; no in-place change of the reference. Acceptance must
        be independently audited on full operators after truncation.
        """
        if cap<1:raise ValueError('positive cap required')
        out=copy.deepcopy(self);out.cap=cap;bond_caps={} if bond_caps is None else dict(bond_caps)
        if any(t not in [n.tree for n in out.nodes[:-1]] or not isinstance(k,int) or k<1 for t,k in bond_caps.items()):raise ValueError('invalid bond caps')
        out.canonicalize()
        for n in out.nodes[:-1]:
            limit=bond_caps.get(n.tree,cap)
            if max(n.sectors.values())<=limit:continue
            # A preceding child projection changes its parent's norm metric.
            out.canonicalize()
            cores={id(k):out._core(k) for k in out.nodes};_,_,E=out._env(out.identity[1],cores,n);E=E[0];s,_=_slices(n.sectors)
            for k,sl in s.items():
                m=n.sectors[k];d=k[1]+1
                if m<=limit:continue
                g=torch.einsum('aibi->ab',E[sl,sl].reshape(m,d,m,d));_,U=torch.linalg.eigh((g+g.T)/2);V=U[:,-limit:]
                out._change(n,k,V,V.T)
        return out

    def resources(self,positions,cells=(),correlation=None):
        x=torch.as_tensor(positions,dtype=D);n=len(x);c=torch.zeros(n,n,dtype=D) if correlation is None else torch.as_tensor(correlation,dtype=D)
        if x.ndim!=2 or n!=len(self.sites) or c.shape!=(n,n) or not torch.isfinite(x).all() or not torch.isfinite(c).all() or (c<0).any() or not torch.allclose(c,c.T):raise ValueError('invalid resource metadata')
        widths=[mean_width(x[list(z)]) for z in cells];geo=top=cor=0.;reduced=expanded=0;rank=1
        for a in self.nodes:
            reduced+=sum(v.numel() for v in a.blocks.values());dl=_slices(a.left.sectors)[1];dr=_slices(a.right.sectors)[1];d=1 if a is self.root else _slices(a.sectors)[1];expanded+=dl*dr*d;rank=max(rank,d)
            if a.parent is None:continue
            ids=set(leaves(a.tree));rest=set(range(n))-ids;parent=list(leaves(a.parent.tree));l=math.log2(d)
            geo+=float((x[list(ids)].mean(0)-x[parent].mean(0)).norm())*l
            top+=sum(w for z,w in zip(cells,widths) if ids.intersection(z) and rest.intersection(z))*l
            cor+=float(c[list(ids)][:,list(rest)].sum())*l
        return dict(reduced_parameters=reduced,expanded_parameters=expanded,max_magnetic_rank=rank,geometry=geo,topology=top,correlation=cor)


@dataclass
class DMRGResult:
    model: SU2TreeDMRG
    energy: float
    reference_energy: float
    observables: dict
    errors: dict
    records: tuple
    reference_observables: dict


def adaptive_su2_dmrg(hamiltonian,sites,positions,*,target,observables=None,tolerances=None,energy_tol=1e-6,caps=(1,2),candidate_trees=None,cells=(),correlation=None,sweeps=6,refine_sweeps=2,seed=0,local_limit=256,local_elements=2_000_000,batch=64,weights=(1.,.1,.1,.1),greedy_bonds=True,pair_observables=None,max_topology_additions=4,audit_reference=None):
    """Solve high-cap tree charts, then audit density-matrix truncations.

    Reference is lowest energy among completed high-cap candidates (not a
    certified ground state), or an explicit external audit reference. Optional pair observables generate additional
    correlation-guided topology charts from a variational pilot state. Lower caps are tested after projection, optionally
    with local energy refinement. The lowest-cost audited candidate wins.
    """
    from ..spinor import tree_input
    hamiltonian = tree_input(hamiltonian, sites, positions)
    def freeze(v):return v if hasattr(v,'cores') else tuple(v)
    h=freeze(hamiltonian);obs={} if observables is None else {k:freeze(v) for k,v in observables.items()};tol={} if tolerances is None else tolerances
    if 'energy' in obs or set(obs)!=set(tol) or any(not math.isfinite(v) or v<0 for v in (energy_tol,*tol.values(),*weights)) or len(weights)!=4 or not caps or min(caps)<1:raise ValueError('invalid audit controls')
    direct=hasattr(h,'cores') or any(hasattr(v,'cores') for v in obs.values())
    if candidate_trees is None:
        charts=trees(positions,correlation,cells,seeds=0)
        if direct:
            # Ordered reassociations: all trees for <=5 leaves, bounded larger pool.
            def ordered(ids):
                if len(ids)==1:return (ids[0],)
                return tuple((a,b) for i in range(1,len(ids)) for a in ordered(ids[:i]) for b in ordered(ids[i:]))
            n=len(sites);ids=tuple(range(n))
            charts=ordered(ids) if n<=5 else tuple(t for t in charts if leaves(t)==ids)
    else:charts=tuple(candidate_trees)
    if direct and any(leaves(t)!=tuple(range(len(sites))) for t in charts):raise ValueError('direct MPO requires ordered contiguous trees')
    if not charts:raise ValueError('no tree candidates')
    if max_topology_additions<0:raise ValueError('invalid topology budget')
    pairs={} if pair_observables is None else {k:freeze(v) for k,v in pair_observables.items()}
    if any(len(k)!=2 or not 0<=k[0]<k[1]<len(sites) for k in pairs):raise ValueError('invalid pair observable indices')
    if any(hasattr(v,'cores') for v in pairs.values()) and not direct:raise ValueError('pair MPOs require ordered MPO topology mode')
    high=[];records=[];queue=list(dict.fromkeys(charts));added=False
    for t in queue:
        start=time.perf_counter()
        try:
            m=SU2TreeDMRG(sites,t,target,max(caps),seed=seed,local_limit=local_limit,local_elements=local_elements,batch=batch);e=m.sweep(h,sweeps);high.append((e,m,time.perf_counter()-start))
        except ValueError as exc:
            if 'exceeds configured cap' not in str(exc) and 'target unavailable' not in str(exc):raise
            records.append(dict(tree=repr(t),status='skipped',reason=str(exc)))
        if pairs and high and not added:
            # Learn pair affinities from the initial variational state, not FCI.
            # Absolute supplied pair expectations are a routing proxy, not MI.
            pilot=min(high,key=lambda v:v[0])[1];measured=torch.zeros(len(sites),len(sites),dtype=D)
            for (i,j),op in pairs.items():measured[i,j]=measured[j,i]=abs(pilot.expectation(op))
            correlation=measured if correlation is None else torch.as_tensor(correlation,dtype=D)+measured
            extra=[u for u in trees(positions,correlation,cells,seeds=0) if u not in queue and (not direct or leaves(u)==tuple(range(len(sites))))]
            queue.extend(extra[:max_topology_additions]);added=True
    if not high:raise ValueError('no high-cap solution')
    ref_e,ref,_=min(high,key=lambda v:v[0]);rv={k:ref.expectation(v) for k,v in obs.items()};best=None
    if audit_reference is not None:
        if set(audit_reference)!={'energy',*obs} or any(not math.isfinite(float(v)) for v in audit_reference.values()):raise ValueError('external audit requires energy and every named observable')
        ref_e=float(audit_reference['energy']);rv={k:float(audit_reference[k]) for k in obs}
    for _,model,elapsed in high:
        for cap in sorted(set(caps)):
            start=time.perf_counter();m=model if cap==max(caps) else model.truncate(cap)
            variants=[('high' if cap==max(caps) else 'projected',m)]
            if cap!=max(caps) and refine_sweeps:
                z=copy.deepcopy(m);z.sweep(h,refine_sweeps);variants.append(('refined',z))
            for stage,z in variants:
                e=z.expectation(h);vals={k:z.expectation(v) for k,v in obs.items()};errors={'energy':abs(e-ref_e),**{k:abs(vals[k]-rv[k]) for k in obs}}
                ok=errors['energy']<=energy_tol+1e-12 and all(errors[k]<=tol[k]+1e-12 for k in obs)
                r=z.resources(positions,cells,correlation);cost=sum(w*r[k] for w,k in zip(weights,('reduced_parameters','geometry','topology','correlation')))
                row=dict(tree=repr(z.tree),cap=cap,stage=stage,energy=e,errors=errors,feasible=ok,sweep_converged=z.converged,objective=cost,solve_seconds=elapsed,compression_seconds=time.perf_counter()-start,**r);records.append(row)
                if ok and (best is None or (cost,e)<best[:2]):best=(cost,e,z,vals,errors)
    if best is None:raise ValueError('no audited feasible candidate')
    if greedy_bonds:
        # One pass of independent bond reductions; each accepted projection is
        # audited against the same high-cap reference, not the previous state.
        # No monotonicity assumption about observable errors.
        for t in [n.tree for n in best[2].nodes[:-1]]:
            while True:
                m=best[2];n=next(n for n in m.nodes if n.tree==t);k=max(n.sectors.values())
                if k<=min(caps):break
                start=time.perf_counter();z=m.truncate(max(caps),bond_caps={t:k-1})
                e=z.expectation(h);vals={name:z.expectation(v) for name,v in obs.items()};errors={'energy':abs(e-ref_e),**{name:abs(vals[name]-rv[name]) for name in obs}}
                ok=errors['energy']<=energy_tol+1e-12 and all(errors[name]<=tol[name]+1e-12 for name in obs)
                r=z.resources(positions,cells,correlation);cost=sum(w*r[name] for w,name in zip(weights,('reduced_parameters','geometry','topology','correlation')))
                records.append(dict(tree=repr(z.tree),cap=max(caps),stage='bond_projection',bond=repr(t),bond_cap=k-1,energy=e,errors=errors,feasible=ok,objective=cost,compression_seconds=time.perf_counter()-start,**r))
                if not ok or cost>=best[0]-1e-12:break
                best=(cost,e,z,vals,errors)
    return DMRGResult(best[2],best[1],ref_e,best[3],best[4],tuple(records),rv)


def group_spinorbital_terms(terms):
    """Adapt PERC native ProductTerm spin-orbital strings to spatial sites."""
    if hasattr(terms,'cores'):
        if not hasattr(terms,'group_spin_pairs'):raise ValueError('native spin-orbital MPO requires group_spin_pairs')
        return terms.group_spin_pairs()
    out=[]
    for t in terms:
        if len(t.operators)%2 or any(o.shape!=(2,2) for o in t.operators):raise ValueError('interleaved spin-orbital product terms required')
        out.append(ProductTerm(t.coefficient,tuple(torch.kron(a.contiguous(),b.contiguous()) for a,b in zip(t.operators[::2],t.operators[1::2]))))
    return tuple(out)


def molecular_su2_dmrg(terms,occupations,positions,*,twoS,observables=None,**kwargs):
    """Native molecular interface: occupations specify N and M, not initial state."""
    from ..spinor import molecular_input
    terms = molecular_input(terms, occupations, positions)
    if len(occupations)%2 or any(p not in (0,1) for p in occupations):raise ValueError('invalid occupations')
    n=len(occupations)//2;na=sum(occupations[::2]);nb=sum(occupations[1::2]);obs=None if observables is None else {k:group_spinorbital_terms(v) for k,v in observables.items()}
    if kwargs.get('pair_observables') is not None:kwargs['pair_observables']={k:group_spinorbital_terms(v) for k,v in kwargs['pair_observables'].items()}
    return adaptive_su2_dmrg(group_spinorbital_terms(terms),[orbital_site() for _ in range(n)],positions,target=(na+nb,twoS,na-nb),observables=obs,**kwargs)
