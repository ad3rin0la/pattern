"""Physical-operator Schmidt compression of weighted complementary trees.

Normalized Hilbert--Schmidt metrics are contracted recursively, without a
4**n Hamiltonian. A bond is compressed by a projector in its operator space,
not by SVD of unnormalized integral coefficients. Complete degenerate
Schmidt clusters are retained (scalar/adjoint symmetry in exact arithmetic).
Sparse work and output sizes are explicitly capped. All approximate candidates
must be checked against the original Hamiltonian and user observables.
"""
from dataclasses import dataclass, replace
import math,time,copy
import numpy as np
import scipy.sparse as sp
import torch
from .weighted_complementary import WeightedTree, WeightedSU2, weighted_tree, warm_rank
from .spin_tree import leaves, balanced, orbital_site
from .direct_integrals import IntegralColumns
from .su2_dmrg import D,_slices

class WorkspaceLimit(ValueError):pass

def _cap(n,limit,label):
    if n>limit:raise WorkspaceLimit(f'{label}: {n} exceeds workspace cap {limit}')

def _sparse(a):return sp.csr_matrix(a,dtype=np.float64)

def _core(tree,i,axis):
    l,r=tree.children[i];p=tree.channels[i];a=tree.channels[l];b=tree.channels[r]
    rows=tree.edges[i];v=np.asarray(rows,dtype=np.float64).reshape(-1,4);o,x,y=v[:,:3].astype(np.int64).T
    if axis==0:rr,cc,shape=o,x*b+y,(p,a*b)
    elif axis==1:rr,cc,shape=x,o*b+y,(a,p*b)
    else:rr,cc,shape=y,o*a+x,(b,p*a)
    return sp.csr_matrix((v[:,3],(rr,cc)),shape=shape)

def _metric(A,G,F,limit):
    """A (k x (m*n)) times kron(G,F) times A^T, bounded sparse work."""
    G,F=_sparse(G),_sparse(F);nn=G.nnz*F.nnz
    _cap(nn,limit,'Kronecker metric nonzeros');_cap(A.shape[0]**2,limit,'Gram entries')
    K=sp.kron(G,F,format='csr')
    # Conservative per-row multiplication bound, avoids unbounded sparse fill.
    # Use chunks by output rows to limit intermediates even when the metric is dense.
    out=np.empty((A.shape[0],A.shape[0]));maxrow=max(1,int(np.max(np.diff(K.indptr),initial=0)))
    for i in range(A.shape[0]):
        _cap(min(A.shape[1],A[i].nnz*maxrow),limit,'Gram row fill')
        out[i]=((A[i]@K)@A.T).toarray()[0]
    return (out+out.T)*.5

def gram_environments(tree,*,workspace=8_000_000):
    """Normalized HS inner products for subtree operators and complementary operators."""
    G=[]
    for i,(l,r) in enumerate(tree.children):
        if l<0:
            B=np.zeros((tree.channels[i],16));
            for k,M in tree.matrices[i].items():B[k]=M.detach().cpu().numpy().reshape(-1)/2
            G.append(B@B.T)
        else:G.append(_metric(_core(tree,i,0),G[l],G[r],workspace))
    E=[None]*len(G);E[-1]=np.zeros_like(G[-1]);E[-1][tree.root,tree.root]=1.
    for i in reversed(range(len(G))):
        l,r=tree.children[i]
        if l<0:continue
        E[l]=_metric(_core(tree,i,1),E[i],G[r],workspace)
        E[r]=_metric(_core(tree,i,2),E[i],G[l],workspace)
    return G,E

def _eigh_psd(G):
    v,U=np.linalg.eigh((G+G.T)*.5);scale=max(float(np.max(np.abs(v),initial=0)),1e-300)
    if min(v,default=0)<-1e-10*scale:raise ValueError('non-PSD operator Gram')
    return np.maximum(v,0),U

def _clusters(s,rtol=1e-8):
    """Entire near-degenerate clusters, including magnetic partners."""
    groups=[]
    for i,v in enumerate(s):
        if not groups or abs(v-s[groups[-1][0]])>max(rtol*max(v,s[groups[-1][0]],1e-300),1e-11*max(s[0],1e-300)):groups.append([i])
        else:groups[-1].append(i)
    return groups

@dataclass(frozen=True)
class CutSchmidt:
    node:int
    singular_values:np.ndarray
    embed:np.ndarray # original channels x orthonormal Schmidt vectors
    coordinates:np.ndarray # Schmidt vectors x original channels
    total_norm:float
    dropped_metric_norm:float


def schmidt_cut(G,E,node,*,metric_rtol=1e-13):
    """Diagonalize the physical Schmidt spectrum using two Gram matrices.
    The null Gram subspace is removed; its omitted physical norm is recorded.
    """
    v,U=_eigh_psd(G);keep=v>metric_rtol*max(float(v.max()),1e-300)
    if not keep.any():raise ValueError('zero subtree operator space')
    V=U[:,keep];s=np.sqrt(v[keep]);T=s[:,None]*V.T
    a,W=_eigh_psd(T@E@T.T);order=np.argsort(a)[::-1];a=a[order];W=W[:,order]
    omitted=max(0.,float(np.sum(v[~keep]*np.diag(U[:,~keep].T@E@U[:,~keep]))))
    return CutSchmidt(node,np.sqrt(a),(V/s)@W,W.T@T,math.sqrt(max(0.,float(np.sum(G*E)))),math.sqrt(omitted))


def choose_rank(cut,*,budget,orbitals,rank_cap=None,cluster_rtol=1e-8):
    """Use global Frobenius bound on a single cut, including metric null loss.
    Budget is in operator units, not relative coefficient units. Reject a rank
    cap incompatible with tolerance or complete degenerate multiplets.
    """
    if not math.isfinite(budget) or budget<0 or (rank_cap is not None and rank_cap<1):raise ValueError('invalid operator budget or rank cap')
    s=cut.singular_values;groups=_clusters(s,cluster_rtol);target=budget/(2.**orbitals)
    rank=len(s);tail=cut.dropped_metric_norm**2
    if math.sqrt(tail)>target+1e-15:raise ValueError('metric null loss exceeds budget')
    for group in reversed(groups):
        if rank-len(group)<1:break
        t=tail+float(np.dot(s[group],s[group]));
        if math.sqrt(t)>target:break
        tail=t;rank-=len(group)
    if rank_cap is not None and rank>rank_cap:raise ValueError('rank cap violates operator budget or multiplet cluster')
    return rank,math.sqrt(tail)*2.**orbitals


def _transform(A,T,workspace):
    _cap(T.size,workspace,'basis transform');_cap(A.shape[1]*T.shape[0],workspace,'transformed edge workspace')
    return _sparse(T)@A

def _rows(A,axis,dims,workspace):
    A=A.tocoo();_cap(A.nnz,workspace,'transformed edge entries');p,a,b=dims;out=[]
    for x,y,v in zip(A.row,A.col,A.data):
        if v==0.:continue
        if axis==0:o,l,r=x,y//b,y%b
        elif axis==1:o,l,r=y//b,x,y%b
        else:o,l,r=y//a,y%a,x
        out.append((int(o),int(l),int(r),float(v)))
    return tuple(sorted(out))


def project_cut(tree,cut,rank,*,workspace=8_000_000):
    """Insert an orthogonal physical operator projector at one edge.
    Transform sparse adjacent coefficient tensors; no physical dense operator.
    Exact rank loss for null directions, approximate for discarded singulars.
    """
    i=cut.node
    if not 0<=i<len(tree.nodes)-1 or not 1<=rank<=len(cut.singular_values):raise ValueError('invalid bond projection')
    p,axis=next((j,k+1) for j,ch in enumerate(tree.children) for k,x in enumerate(ch) if x==i)
    emb=cut.embed[:,:rank];coords=cut.coordinates[:rank];C=list(tree.channels);C[i]=rank;edges=list(tree.edges);mat=list(tree.matrices)
    l,r=tree.children[i]
    if l<0:
        old=np.stack([tree.matrices[i].get(k,torch.zeros(4,4,dtype=D)).numpy() for k in range(tree.channels[i])]);m=np.einsum('ak,aij->kij',emb,old);mat[i]={k:torch.from_numpy(x.copy()) for k,x in enumerate(m)}
    else:edges[i]=_rows(_transform(_core(tree,i,0),emb.T,workspace),0,(rank,C[l],C[r]),workspace)
    l,r=tree.children[p];edges[p]=_rows(_transform(_core(tree,p,axis),coords,workspace),axis,(C[p],C[l],C[r]),workspace)
    return replace(tree,channels=tuple(C),edges=tuple(edges),matrices=tuple(mat),raw_labels=())


def tree_cost(tree,*,channel_weight=16.,edge_weight=1.):
    return channel_weight*sum(tree.channels)+edge_weight*sum(map(len,tree.edges))


def compress_tree(tree,*,budget,workspace=8_000_000,channel_weight=16.,edge_weight=1.,max_cuts=None,accept_growth=False,metric_rtol=1e-13):
    """Sequential HS Schmidt compression, accepting only feasible cost decreases.
    Each accepted projection consumes its conservative Frobenius error budget.
    Recompute Gram environments after each change; no stale cut spectra.
    Local dense matrices are bounded by workspace; skipped cuts are recorded.
    """
    if budget<0 or not math.isfinite(budget) or min(channel_weight,edge_weight)<0:raise ValueError('invalid compression controls')
    out=tree;used=0.;rows=[];n=len(tree.order)
    # Prioritize costly internal bonds (not physical leaf bases).
    cuts=sorted((i for i,ch in enumerate(tree.children[:-1]) if ch[0]>=0),key=lambda i:tree.channels[i],reverse=True)
    if max_cuts is not None:cuts=cuts[:max_cuts]
    G=E=None
    for i in cuts:
        try:
            if G is None:G,E=gram_environments(out,workspace=workspace)
            cut=schmidt_cut(G[i],E[i],i,metric_rtol=metric_rtol);rank,err=choose_rank(cut,budget=max(0.,budget-used),orbitals=n)
            row=dict(node=repr(out.nodes[i]),old_rank=out.channels[i],rank=rank,error_bound=err,schmidt_rank=len(cut.singular_values),spectrum=cut.singular_values.tolist(),accepted=False)
            if rank>=out.channels[i]:row['reason']='no rank reduction'
            else:
                z=project_cut(out,cut,rank,workspace=workspace);cost0=tree_cost(out,channel_weight=channel_weight,edge_weight=edge_weight);cost1=tree_cost(z,channel_weight=channel_weight,edge_weight=edge_weight);row.update(cost_before=cost0,cost_after=cost1,edges_before=sum(map(len,out.edges)),edges_after=sum(map(len,z.edges)))
                if cost1<cost0 or accept_growth:out=z;used+=err;G=E=None;row['accepted']=True
                else:row['reason']='coefficient fill outweighs rank savings'
            rows.append(row)
        except (WorkspaceLimit,ValueError) as exc:rows.append(dict(node=repr(out.nodes[i]),accepted=False,reason=str(exc)))
    return out,dict(operator_bound=used,requested_budget=budget,records=rows,original=tree.stats(),compressed=out.stats())


def charge_labels(tree):
    """Exact (delta N, twice delta M) grades of original complementary labels.
    Returns None for mixed/zero labels. No claim that a grade is a total-spin irrep.
    """
    q=np.array([0,1,1,2]);m=np.array([0,-1,1,0]);out=[]
    for i,(l,r) in enumerate(tree.children):
        z=[set() for _ in range(tree.channels[i])]
        if l<0:
            for k,M in tree.matrices[i].items():
                for a,b in np.argwhere(M.numpy()!=0):z[k].add((int(q[a]-q[b]),int(m[a]-m[b])))
        else:
            for p,a,b,c in tree.edges[i]:
                if c and out[l][a] is not None and out[r][b] is not None:z[p].add(tuple(x+y for x,y in zip(out[l][a],out[r][b])))
                elif c:z[p].add(None)
        out.append(tuple(next(iter(v)) if len(v)==1 else None for v in z))
    return out


def graded_schmidt(G,E,node,labels,*,metric_rtol=1e-13):
    """Schmidt by charge and magnetic transfer, globally sorted singulars.
    Spin partners are selected together via the full spectrum degeneracies.
    A zero/mixed grade falls back to the unpartitioned physical metric.
    """
    if any(x is None for x in labels):return schmidt_cut(G,E,node,metric_rtol=metric_rtol)
    ids=[np.array([i for i,x in enumerate(labels) if x==g]) for g in sorted(set(labels))]
    # Check the block structure; never silently discard off-block coefficients.
    mask=np.array([[a!=b for b in labels] for a in labels]);scale=max(np.max(np.abs(G)),np.max(np.abs(E)),1.)
    if max(np.max(np.abs(G[mask]),initial=0),np.max(np.abs(E[mask]),initial=0))>1e-11*scale:return schmidt_cut(G,E,node,metric_rtol=metric_rtol)
    vals=[];emb=[];coords=[];lost=0.;n=len(labels)
    for ix in ids:
        if not np.any(G[np.ix_(ix,ix)]):continue
        x=schmidt_cut(G[np.ix_(ix,ix)],E[np.ix_(ix,ix)],node,metric_rtol=metric_rtol);lost+=x.dropped_metric_norm**2
        A=np.zeros((n,len(x.singular_values)));B=np.zeros((len(x.singular_values),n));A[ix]=x.embed;B[:,ix]=x.coordinates
        vals.extend(x.singular_values);emb.append(A);coords.append(B)
    if not vals:raise ValueError('empty graded operator space')
    ix=np.argsort(vals)[::-1];return CutSchmidt(node,np.asarray(vals)[ix],np.concatenate(emb,axis=1)[:,ix],np.concatenate(coords,axis=0)[ix],math.sqrt(max(0.,float(np.sum(G*E)))),math.sqrt(lost))


@dataclass(frozen=True)
class CollectiveTree(WeightedTree):
    # per node: (output, ((left_channel,weight),...), ((right_channel,weight),...))
    collective:tuple=()
    bound:float=0.
    bound_kind:str="global_frobenius"
    def stats(self):
        r=super().stats();f=sum(len(x) for x in self.collective);c=sum(len(a)+len(b) for z in self.collective for _,a,b in z)
        # Root/other replaced sparse tables deliberately retained in base tree for
        # independent inspection only, not used by collective env contractions.
        r.update(collective_groups=f,collective_coefficients=c,active_sparse_transitions=sum(len(e) for i,e in enumerate(self.edges) if not self.collective[i]),operator_bound=self.bound,operator_bound_kind=self.bound_kind)
        return r


def _factor_rows(A,B,p):
    return tuple((p,tuple((i,float(v)) for i,v in enumerate(A[:,k]) if v!=0.),tuple((i,float(v)) for i,v in enumerate(B[:,k]) if v!=0.)) for k in range(A.shape[1]))


def _group_rows(rows,l,r):
    from collections import defaultdict
    groups=[defaultdict(list),defaultdict(list)]
    for p,a,b,c in rows:groups[0][p,a].append((b,c));groups[1][p,b].append((a,c))
    axis=int(len(groups[1])<len(groups[0]))
    return tuple((p,((i,1.),) if axis==0 else tuple(v),tuple(v) if axis==0 else ((i,1.),)) for (p,i),v in groups[axis].items())


def _exact_local_factors(tree,i,*,workspace,coefficient_weight=.03):
    """Choose exact rank factorizations by output label; retain sparse grouping
    when dense factors are more expensive. No approximate per-word screening.
    """
    from collections import defaultdict
    groups=defaultdict(list);l,r=tree.children[i]
    for p,a,b,c in tree.edges[i]:groups[p].append((p,a,b,c))
    out=[];wins=0
    for p,rows in groups.items():
        base=_group_rows(rows,tree.channels[l],tree.channels[r]);L=sorted({a for _,a,b,c in rows});R=sorted({b for _,a,b,c in rows});li={a:k for k,a in enumerate(L)};ri={b:k for k,b in enumerate(R)}
        if len(L)*len(R)>workspace or min(len(L),len(R))<2:out.extend(base);continue
        C=np.zeros((len(L),len(R)))
        for _,a,b,c in rows:C[li[a],ri[b]]+=c
        u,s,v=np.linalg.svd(C,full_matrices=False);rank=int(np.sum(s>max(s[0]*1e-14,1e-300)))
        # Only remove numerical nulls, never intentionally approximate individual channels.
        if not rank or rank>=len(base) or np.linalg.norm(C-(u[:,:rank]*s[:rank])@v[:rank])>1e-13*max(np.linalg.norm(C),1e-300):out.extend(base);continue
        aa=u[:,:rank]*np.sqrt(s[:rank]);bb=v[:rank].T*np.sqrt(s[:rank]);fac=tuple((p,tuple((a,float(aa[j,k])) for j,a in enumerate(L) if aa[j,k]!=0),tuple((b,float(bb[j,k])) for j,b in enumerate(R) if bb[j,k]!=0)) for k in range(rank))
        cost=lambda z:len(z)+coefficient_weight*sum(len(a)+len(b) for _,a,b in z)
        if cost(fac)<cost(base):out.extend(fac);wins+=1
        else:out.extend(base)
    return tuple(out),wins


def collective_tree(tree,*,budget=0.,workspace=8_000_000,coefficient_weight=.03,force_root=False,local_exact=True,rank_cap=None):
    """Factor root in physical operator metric; exact local coefficient factors.
    Root factors are retained as collective sums, never pushed into child cores.
    Numerical roundoff is not included in the mathematical discarded-tail bound.
    """
    if isinstance(tree,CollectiveTree):raise ValueError('use original weighted tree')
    G,E=gram_environments(tree,workspace=workspace);l,r=tree.children[-1];labels=charge_labels(tree);cut=graded_schmidt(G[l],E[l],l,labels[l]);rank,err=choose_rank(cut,budget=budget,orbitals=len(tree.order),rank_cap=rank_cap)
    _cap(tree.channels[l]*tree.channels[r],workspace,"root coefficient matrix");C=_core(tree,len(tree.nodes)-1,0).toarray().reshape(tree.channels[l],tree.channels[r]);A=cut.embed[:,:rank];B=C.T@cut.coordinates[:rank].T
    # Independent residual in normalized operator metric (orthogonal factors).
    delta=C-A@B.T;gL,gR=G[l],G[r];vL,UL=_eigh_psd(gL);vR,UR=_eigh_psd(gR)
    physical=np.sqrt(vL)[:,None]*(UL.T@delta@UR)*np.sqrt(vR)[None,:];actual=float(np.linalg.norm(physical)*2**len(tree.order));err=max(err,actual)
    root=_factor_rows(A,B,tree.root);base=_group_rows(tree.edges[-1],tree.channels[l],tree.channels[r]);cost=lambda z:len(z)+coefficient_weight*sum(len(a)+len(b) for _,a,b in z)
    use_root=bool((force_root or cost(root)<cost(base)) and err<=budget+1e-9*max(1.,cut.total_norm))
    rows=[() for _ in tree.nodes];wins=0
    if local_exact:
        for i,ch in enumerate(tree.children[:-1]):
            if ch[0]>=0:
                f,w=_exact_local_factors(tree,i,workspace=workspace,coefficient_weight=coefficient_weight)
                if w:rows[i]=f;wins+=w
    if use_root:rows[-1]=root
    z=CollectiveTree(**tree.__dict__,collective=tuple(rows),bound=err if use_root else 0.)
    return z,dict(root_original_groups=len(base),root_rank=rank,root_collective_groups=len(root),root_accepted=use_root,root_residual_frobenius=actual,operator_bound=z.bound,local_factorized_outputs=wins,spectrum=cut.singular_values.tolist(),root_cost_before=cost(base),root_cost_after=cost(root),original=tree.stats(),compressed=z.stats())


from .weighted_complementary import WeightedEnvironment,AccumJob,NativeEnvironment
import ctypes as C

class CollectiveEnvironment(WeightedEnvironment):
    """Use sparse C++ linear combinations on both sides of a collective link.
    Adjoint propagation distributes the collective environment back into the
    original channel labels; this is essential for consistent Lanczos actions.
    """
    def _factors(self,n,L,R):
        for p,a,b in self.tree.collective[self.idx[n.tree]]:
            X=self._accumulate(a,L);Y=self._accumulate(b,R)
            if X and Y:self.weighted_groups+=1;yield p,a,b,X,Y
    def _weighted_links(self,n,L,R,axis=None):
        if not self.tree.collective[self.idx[n.tree]]:yield from super()._weighted_links(n,L,R,axis);return
        if axis is not None:raise RuntimeError('collective adjoint must distribute factors')
        for p,a,b,X,Y in self._factors(n,L,R):yield p,0,X,Y
    def downward(self,n):
        key=id(n)
        if n.parent is None or not self.tree.collective[self.idx[n.parent.tree]]:return super().downward(n)
        if key in self.down:self._touch('down',key);return self.down[key]
        p=n.parent;L,R=self.upward(p.left),self.upward(p.right);E=self.downward(p);B=p.blocks;axis=0 if n is p.left else 1;v={};jobs=[]
        if hasattr(p,'_implicit_layout'):raise ValueError('implicit fusion downward not supported')
        # Each collective adjoint is immediately scattered, bounding temporary
        # memory by one collective operator instead of retaining all of them.
        for o,a,b,X,Y in self._factors(p,L,R):
            if o not in E:continue
            tmp={}
            for t in self._tasks(p,X,Y):
                if t.out not in E[o]:continue
                k=t.left if axis==0 else t.right;ref=(X if axis==0 else Y)[k]
                if k not in tmp:tmp[k]=torch.zeros_like(ref,memory_format=torch.contiguous_format)
                eq,xs,z,f=self.helper._job(t,[X[t.left],Y[t.right],B[t.bra],B[t.ket],t.coupling],E[o][t.out],axis,tmp[k]);self._append(jobs,(eq,xs,z,f))
            self._run(jobs);refs=[];acc=[];src=L if axis==0 else R
            for j,c in (a if axis==0 else b):
                z=v.setdefault(j,{})
                for k,x in tmp.items():
                    if k not in src.get(j,{}):continue
                    if k not in z:z[k]=torch.zeros_like(x,memory_format=torch.contiguous_format)
                    refs.append(x);acc.append(AccumJob(x.data_ptr(),z[k].data_ptr(),x.numel(),c))
                    if len(acc)>=self.batch_jobs:
                        if self.kernel.lib.perc_weighted_accumulate((AccumJob*len(acc))(*acc),len(acc)):raise RuntimeError('collective adjoint scatter failed')
                        self.accumulations+=len(acc);acc.clear();refs.clear()
            if acc:
                if self.kernel.lib.perc_weighted_accumulate((AccumJob*len(acc))(*acc),len(acc)):raise RuntimeError('collective adjoint scatter failed')
                self.accumulations+=len(acc)
        self.down[key]=v;self.down_builds+=1;self._memory('down',key);return v

class SchmidtSU2(WeightedSU2):
    def _contexts(self,H):
        if isinstance(H,CollectiveTree):return [CollectiveEnvironment(self,H,batch_jobs=self.batch_jobs,max_cached_elements=self.max_cached_elements,max_action_jobs=self.max_action_jobs)]
        return super()._contexts(H)


def collective_dense(tree,max_dim=4096):
    """Independent small audit: expand collective maps into coefficient tables."""
    from collections import defaultdict
    from .weighted_complementary import dense_audit
    rows=list(tree.edges)
    for i,fs in enumerate(tree.collective):
        if not fs:continue
        z=defaultdict(float)
        for p,a,b in fs:
            for l,x in a:
                for r,y in b:z[p,l,r]+=x*y
        rows[i]=tuple((*k,v) for k,v in z.items() if v)
    base=WeightedTree(tree.tree,tree.order,tree.nodes,tree.children,tree.channels,tuple(rows),tree.matrices,tree.root,tree.canonical_terms,tree.raw_channels)
    return dense_audit(base,max_dim)

@torch.no_grad()
def prune_state_sectors(model,*,discarded_weight,minimum=1):
    """Independent multiplicity ranks per bond/irrep via reduced norm RDM.
    The requested discarded weight is a per-bond cap, not a global fidelity
    bound; the caller must audit physical observables after all projections.
    """
    if not math.isfinite(discarded_weight) or not 0<=discarded_weight<1 or minimum<1:raise ValueError('invalid state compression controls')
    out=copy.deepcopy(model);report=[]
    for n in out.nodes[:-1]:
        out.canonicalize();env=NativeEnvironment(out,out.identity,kernel=out.native_kernel);E=env.downward(n);norm=float(env.value());data={};candidates=[]
        if norm<=1e-28:raise ValueError('zero state norm')
        for k,m in n.sectors.items():
            if m<=minimum:continue
            g=E.get((k,k,0));g=torch.zeros(m,m,dtype=D) if g is None else g.reshape(m,m);v,U=torch.linalg.eigh((g+g.T)/2);v=v.clamp_min(0)/norm;data[k]=(v,U,m)
            for i in range(m-minimum):candidates.append((float(v[i]),k,i))
        drop={k:0 for k in data};used=0.
        for w,k,i in sorted(candidates):
            if used+w>discarded_weight:break
            if i!=drop[k]:continue
            drop[k]+=1;used+=w
        for k,d in drop.items():
            if d:
                _,U,m=data[k];V=U[:,d:].contiguous();out._change(n,k,V,V.T);report.append(dict(bond=repr(n.tree),sector=list(k),old_rank=m,rank=m-d,bond_discarded_weight=used))
    for n in out.nodes:
        n.blocks={k:v.contiguous() for k,v in n.blocks.items()}
    return out,report

@torch.no_grad()
def joint_schmidt_search(source,positions,*,target,native_kernel,tree=None,caps=(1,2),operator_budgets=(0.,),state_budgets=(0.,),observables=None,tolerances=None,energy_tol=1e-6,sweeps=3,refine_sweeps=1,workspace=8_000_000,coefficient_weight=.03,weights=(1.,.1,.01),runtime_weight=0.,geometry_weight=.1,correlation_weight=.1,topology_weight=.1,correlation=None,cells=(),force_root=False,local_exact=False,projected=False,pair_budgets=(),audit_reference=None,warm_model=None,transport_max_dim=4096,**kwargs):
    """Joint bounded search over operator Schmidt and state irrep ranks.
    Full unscreened energy and all observables are independently audited.
    Reference is high-cap variational state unless explicitly supplied.
    Cost includes state coefficients, contraction groups, coefficient entries
    and optional measured one-sweep timing. Baseline sparse maps always compete.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    obs={} if observables is None else dict(observables);tol={} if tolerances is None else dict(tolerances)
    if set(obs)!=set(tol) or 'energy' in obs or not caps or min(caps)<1 or len(weights)!=3 or any(not math.isfinite(v) or v<0 for v in (*operator_budgets,*pair_budgets,*state_budgets,*tol.values(),energy_tol,runtime_weight,geometry_weight,correlation_weight,topology_weight,*weights)):raise ValueError('invalid joint search controls')
    if any(w>=1 for w in state_budgets):raise ValueError('state budgets must be below one')
    t=balanced(range(source.n)) if tree is None else tree;original=weighted_tree(source,t,native_kernel)
    def solve(H,cap,cls=SchmidtSU2):
        m=cls([orbital_site()]*source.n,t,target,cap,native_kernel=native_kernel,**kwargs)
        start=time.perf_counter()
        if warm_model is not None and transport_max_dim>0:
            from .state_transport import transport_state
            try:
                m,report=transport_state(warm_model,t,cap=cap,max_dim=transport_max_dim,destination=m,min_fidelity=.999999)
                m.topology_transport=report
            except (ValueError,RuntimeError) as exc:
                # Rebuild because a failed projection may have mutated destination.
                m=cls([orbital_site()]*source.n,t,target,cap,native_kernel=native_kernel,**kwargs)
                m.topology_transport={"rejected":str(exc)}
        m.sweep(H,sweeps)
        return m,(time.perf_counter()-start)/max(1,len(m.history))
    ref,rt=solve(original,max(caps));truth={'energy':ref.expectation(original),**{k:ref.expectation(o) for k,o in obs.items()}}
    if audit_reference is not None:
        if set(audit_reference)!=set(truth) or any(not math.isfinite(float(v)) for v in audit_reference.values()):raise ValueError('external reference keys mismatch')
        truth=dict(audit_reference)
    best=None;records=[]
    def audit(m,H,tag,budget,cap,state_budget,report,seconds):
        nonlocal best
        vals={'energy':m.expectation(original),**{k:m.expectation(o) for k,o in obs.items()}};err={k:abs(v-truth[k]) for k,v in vals.items()};ok=err['energy']<=energy_tol and all(err[k]<=tol[k] for k in obs)
        res=m.resources(positions,cells=cells,correlation=correlation);stats=H.stats();groups=0;coeff=0
        for i,e in enumerate(H.edges):
            fs=H.collective[i] if isinstance(H,CollectiveTree) else ()
            if not fs:
                l,r=H.children[i]
                if l<0:continue
                fs=_group_rows(e,H.channels[l],H.channels[r])
            groups+=len(fs);coeff+=sum(len(a)+len(b) for _,a,b in fs)
        cost=sum(w*v for w,v in zip(weights,(res['reduced_parameters'],groups,coeff)))+runtime_weight*seconds+geometry_weight*res["geometry"]+correlation_weight*res["correlation"]+topology_weight*res["topology"];row=dict(stage=tag,operator_budget=budget,cap=cap,state_budget=state_budget,energy=vals['energy'],errors=err,values=vals,feasible=ok,cost=cost,contraction_groups=groups,coefficient_entries=coeff,seconds_per_sweep=seconds,sector_changes=report,max_local_dimension=max(sum(x.numel() for x in n.blocks.values()) for n in m.nodes),**res,operator=stats);row['state_transport']=getattr(m,'topology_transport',None);records.append(row)
        if ok and (best is None or (cost,vals['energy'])<best[:2]):best=(cost,vals['energy'],m,H,row)
    def state_variants(m,H,tag,budget,cap,seconds):
        audit(m,H,tag,budget,cap,0.,[],seconds)
        for w in sorted(set(state_budgets)):
            if w<=0:continue
            z,report=prune_state_sectors(m,discarded_weight=w)
            if not report:continue
            # Preserve the projected state if a later unconstrained energy
            # refinement improves E while damaging a different observable.
            audit(z,H,tag+'_sector_pruned',budget,cap,w,report,seconds)
            if refine_sweeps:
                y=copy.deepcopy(z);start=time.perf_counter();hist=len(y.history);y.sweep(H,refine_sweeps);sec=(time.perf_counter()-start)/max(1,len(y.history)-hist)
                audit(y,H,tag+'_sector_refined',budget,cap,w,report,sec)
    for cap in sorted(set(caps)):
        m,seconds=(ref,rt) if cap==max(caps) else solve(original,cap)
        state_variants(m,original,'sparse',0.,cap,seconds)
        if projected:
            z,sec=solve(original,cap,ProjectedSU2);state_variants(z,original,'projected',0.,cap,sec)
    for b in sorted(set(operator_budgets)):
        try:H,r=collective_tree(original,budget=b,workspace=workspace,coefficient_weight=coefficient_weight,force_root=force_root,local_exact=local_exact)
        except (WorkspaceLimit,ValueError) as exc:records.append(dict(stage='operator_skipped',operator_budget=b,reason=str(exc)));continue
        if not any(H.collective):records.append(dict(stage='operator_skipped',operator_budget=b,reason='no lower-cost collective map'));continue
        for cap in sorted(set(caps)):
            m,sec=solve(H,cap);state_variants(m,H,'collective',b,cap,sec)
    if pair_budgets:
        from .pair_schmidt import pair_collective
        for b in sorted(set(pair_budgets)):
            try:H,r=pair_collective(original,electrons=target[0],budget=b,force=force_root,coefficient_weight=coefficient_weight)
            except (WorkspaceLimit,ValueError) as exc:records.append(dict(stage='pair_skipped',operator_budget=b,reason=str(exc)));continue
            if not any(H.collective):records.append(dict(stage='pair_skipped',operator_budget=b,reason='no lower-cost pair map'));continue
            for cap in sorted(set(caps)):
                m,sec=solve(H,cap);state_variants(m,H,'pair_collective',b,cap,sec)
    if best is None:raise ValueError('no feasible joint candidate')
    return best[2],best[3],best[4],tuple(records),truth


def _projected_basis(env,channels,*,workspace=1_000_000,rtol=2e-14):
    """Rank-reveal projected environments separately by exact Wigner support.
    No state reconstruction. Avoid mixing different reduced spin-block keys.
    Returns an exact-to-roundoff basis and old->new channel coordinates.
    """
    from collections import defaultdict
    groups=defaultdict(list)
    for i,d in env.items():
        if d:groups[tuple(sorted(d))].append(i)
    result={};rows=[];cols=[];data=[];oldsize=0;newsize=0
    for keys,ids in groups.items():
        shapes=[env[ids[0]][k].shape for k in keys];sizes=[math.prod(s) for s in shapes];d=sum(sizes);oldsize+=len(ids)*d
        # Only rank reveal when a dependency can be meaningful and bounded.
        if len(ids)<2 or len(ids)*d>workspace:
            for i in ids:
                j=len(result);result[j]=env[i];rows.append(j);cols.append(i);data.append(1.);newsize+=d
            continue
        A=np.stack([np.concatenate([env[i][k].numpy().reshape(-1) for k in keys]) for i in ids])
        u,s,v=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>max(s[0]*rtol,1e-300)))
        if rank>=len(ids) or np.linalg.norm(A-(u[:,:rank]*s[:rank])@v[:rank])>rtol*max(np.linalg.norm(A),1e-300)*4:
            for i in ids:
                j=len(result);result[j]=env[i];rows.append(j);cols.append(i);data.append(1.);newsize+=d
            continue
        for k in range(rank):
            j=len(result);off=0;z={}
            for label,shape,size in zip(keys,shapes,sizes):z[label]=torch.from_numpy(v[k,off:off+size].reshape(shape).copy());off+=size
            result[j]=z;newsize+=d
            for i,x in zip(ids,u[:,k]*s[k]):
                if x:rows.append(j);cols.append(i);data.append(x)
    T=sp.csr_matrix((data,(rows,cols)),shape=(len(result),channels))
    return result,T,oldsize,newsize


class ProjectedEnvironment(WeightedEnvironment):
    """Exact-to-roundoff state-projected channel compression for local actions.
    Each active node's left/right operator environments are rank-revealed in
    their actual reduced multiplicity spaces. Coefficient maps are transformed
    only for the local action and never alter the global Hamiltonian.
    A cost gate rejects fill-in or unsupported workspace. Downward/upward
    messages remain the original exact weighted environment.
    """
    def __init__(self,*args,projection_workspace=1_000_000,projection_mode="irrep",**kwargs):
        super().__init__(*args,**kwargs);self.projection_workspace=projection_workspace;self.projection_mode=projection_mode;self.projection_records=[]
    def local_action(self,n):
        i=self.idx[n.tree];l,r=self.tree.children[i];L,R=self.upward(n.left),self.upward(n.right);E=self.downward(n)
        basis=_irrep_projected_basis if self.projection_mode=="irrep" else _projected_basis
        X,A,lo,ln=basis(L,self.tree.channels[l],workspace=self.projection_workspace);Y,B,ro,rn=basis(R,self.tree.channels[r],workspace=self.projection_workspace)
        # Only accept when actual Wigner jobs decrease; sparse groups evaluated
        # using spin support, not merely count of labels.
        groups=self.groups[i];orig_rows=self.tree.edges[i]
        if not X or not Y or (len(X)>=len(L) and len(Y)>=len(R) and self.projection_mode!="irrep"):
            self.projection_records.append(dict(node=repr(n.tree),accepted=False,reason='no projected rank reduction'));return super().local_action(n)
        if len(X)*len(Y)*max(1,self.tree.channels[i])>self.projection_workspace:
            self.projection_records.append(dict(node=repr(n.tree),accepted=False,reason='coefficient workspace cap'));return super().local_action(n)
        from collections import defaultdict
        by=defaultdict(list)
        for p,a,b,c in orig_rows:by[p].append((a,b,c))
        new=[]
        for p,rows in by.items():
            x,y,v=zip(*rows);C0=sp.csr_matrix((v,(x,y)),shape=(self.tree.channels[l],self.tree.channels[r]));C1=(A@C0@B.T).tocoo()
            new.extend((p,int(a),int(b),float(c)) for a,b,c in zip(C1.row,C1.col,C1.data) if c!=0.)
        def group(rows):
            a,b=defaultdict(list),defaultdict(list)
            for p,l,r,c in rows:a[p,l].append((r,c));b[p,r].append((l,c))
            return dict(a),dict(b)
        projected=group(new)
        # Compare exact native task count including output support. The work
        # estimator uses union keys only (no extra Wigner contractions).
        def estimate(gs,L,R):
            axis=int(len(gs[1])<len(gs[0]));count=0;acc=0
            for (p,j),rs in gs[axis].items():
                if p not in E:continue
                X=(L if axis==0 else R).get(j,{})
                Y={k:v for i,c in rs for k,v in (R if axis==0 else L).get(i,{}).items()};acc+=sum(len((R if axis==0 else L).get(i,{})) for i,c in rs)
                if X and Y:
                    count+=sum(t.out in E[p] for t in self._tasks(n,X if axis==0 else Y,Y if axis==0 else X))
            return count,acc
        before,ab=estimate(groups,L,R);after,aa=estimate(projected,X,Y);ok=after+.03*aa<before+.03*ab
        self.projection_records.append(dict(node=repr(n.tree),accepted=ok,left_before=len(L),left_after=len(X),right_before=len(R),right_after=len(Y),coeff_before=len(orig_rows),coeff_after=len(new),tasks_before=before,tasks_after=after,acc_before=ab,acc_after=aa,environment_elements_before=lo+ro,environment_elements_after=ln+rn))
        if not ok:return super().local_action(n)
        a={k:torch.zeros_like(v) for k,v in n.blocks.items()};y={k:torch.zeros_like(v) for k,v in a.items()};axis=int(len(projected[1])<len(projected[0]))
        def batches():
            jobs=[];elements=0
            for (p,j),rs in projected[axis].items():
                if p not in E:continue
                A0=(X if axis==0 else Y).get(j,{});B0=self._accumulate(rs,Y if axis==0 else X)
                if not A0 or not B0:continue
                L0,R0=(A0,B0) if axis==0 else (B0,A0);elements+=sum(v.numel() for v in (*L0.values(),*R0.values()))
                for t in self._tasks(n,L0,R0):
                    if t.out not in E[p]:continue
                    args=[L0[t.left],R0[t.right],a[t.bra],a[t.ket],t.coupling]
                    for j0,k in ((2,t.bra),(3,t.ket)):
                        eq,xs,z,f=self.helper._job(t,args,E[p][t.out],j0,y[k]);jobs.append((eq,xs,z,.5*f))
                        if len(jobs)>=min(self.batch_jobs,self.max_action_jobs):yield self.kernel.schedule(jobs),len(jobs),elements;jobs=[];elements=0
            if jobs:yield self.kernel.schedule(jobs),len(jobs),elements
        runs=[];count=elements=0;stream=False
        for run,nj,ne in batches():
            count+=nj;elements+=ne
            if count>self.max_action_jobs or elements>self.max_cached_elements:runs.clear();stream=True;self.streamed_actions+=1;break
            runs.append(run)
        def action(vec):
            off=0
            for k,x in a.items():x.copy_(vec[off:off+x.numel()].reshape(x.shape));y[k].zero_();off+=x.numel()
            for run in ( (r for r,_,_ in batches()) if stream else runs):run()
            return torch.cat([x.flatten() for x in y.values()])
        return action

class ProjectedSU2(WeightedSU2):
    def sweep(self,*args,**kwargs):
        e=super().sweep(*args,**kwargs)
        if hasattr(self,"_last_projection_context"):
            self.projection_records=list(self._last_projection_context.projection_records);del self._last_projection_context
        return e
    def __init__(self,*args,projection_workspace=1_000_000,projection_mode="irrep",**kwargs):
        super().__init__(*args,**kwargs);self.projection_workspace=projection_workspace;self.projection_mode=projection_mode;self.projection_records=[]
    def expectation_prepared(self,H):
        if isinstance(H,WeightedTree) and not isinstance(H,CollectiveTree):
            return WeightedEnvironment(self,H,batch_jobs=self.batch_jobs,max_cached_elements=self.max_cached_elements,max_action_jobs=self.max_action_jobs).value()/NativeEnvironment(self,self.identity,kernel=self.native_kernel).value()
        return super().expectation_prepared(H)
    def _contexts(self,H):
        if isinstance(H,WeightedTree):
            if isinstance(H,CollectiveTree):return [CollectiveEnvironment(self,H,batch_jobs=self.batch_jobs,max_cached_elements=self.max_cached_elements,max_action_jobs=self.max_action_jobs)]
            ctx=ProjectedEnvironment(self,H,batch_jobs=self.batch_jobs,max_cached_elements=self.max_cached_elements,max_action_jobs=self.max_action_jobs,projection_workspace=self.projection_workspace,projection_mode=self.projection_mode);self._last_projection_context=ctx;return [ctx]
        return super()._contexts(H)


def _irrep_projected_basis(env,channels,*,workspace=1_000_000,rtol=2e-14):
    """Exact rank reveal in each (charge transfer, tensor rank, component).
    Each new operator carries a single irreducible tensor component; zero pad
    only within that sector. This avoids mixing spin ranks in a collective
    environment. Identity decomposition is not retained when it costs more.
    """
    from collections import defaultdict
    entries=defaultdict(lambda:defaultdict(dict));oldsize=sum(x.numel() for d in env.values() for x in d.values())
    for i,d in env.items():
        for key,x in d.items():
            A,a,k=key
            for q in range(k+1):
                z=x[...,q]
                if bool(z.abs().max()>0):entries[A[0]-a[0],k,q][i][key]=z
    result={};rows=[];cols=[];data=[];newsize=0
    for (charge,k,q),parts in entries.items():
        keys=sorted({key for d in parts.values() for key in d});ids=sorted(parts);shapes={key:next(d[key].shape for d in parts.values() if key in d) for key in keys};sizes={key:math.prod(shapes[key]) for key in keys};dim=sum(sizes.values())
        if dim*len(ids)>workspace:return _projected_basis(env,channels,workspace=workspace,rtol=rtol)
        M=np.zeros((len(ids),dim));off=0
        for key in keys:
            for row,i in enumerate(ids):
                if key in parts[i]:M[row,off:off+sizes[key]]=parts[i][key].numpy().reshape(-1)
            off+=sizes[key]
        u,s,v=np.linalg.svd(M,full_matrices=False);rank=int(np.sum(s>max(s[0]*rtol,1e-300)))
        if np.linalg.norm(M-(u[:,:rank]*s[:rank])@v[:rank])>rtol*max(np.linalg.norm(M),1e-300)*4:return _projected_basis(env,channels,workspace=workspace,rtol=rtol)
        for j in range(rank):
            idx=len(result);out={};off=0
            for key in keys:
                z=torch.zeros((*shapes[key],k+1),dtype=D);z[...,q]=torch.from_numpy(v[j,off:off+sizes[key]].reshape(shapes[key]).copy());off+=sizes[key]
                if bool(z.abs().max()>0):out[key]=z;newsize+=z.numel()
            result[idx]=out
            for i,x in zip(ids,u[:,j]*s[j]):
                if x:rows.append(idx);cols.append(i);data.append(x)
    return result,sp.csr_matrix((data,(rows,cols)),shape=(len(result),channels)),oldsize,newsize


# Native topology and rank search over the same physical reference.
import math
import torch
from ..adaptive_complex import AdaptiveComplex
from ..hierarchical_partition import correlation_hierarchy

def spin_tree_from_complex(complex,correlation):
    """Use correlation and active hyperedges to build an actual binary orbital tree."""
    a=torch.as_tensor(correlation,dtype=torch.float64).detach().cpu().clone()
    if a.shape!=(complex.nsites,complex.nsites) or not torch.isfinite(a).all() or (a<0).any() or not torch.allclose(a,a.T):
        raise ValueError("invalid orbital affinities")
    a=a/max(float(a.max()),1e-30)
    for c in complex.active:
        if len(c)>1:
            for i in c:
                for j in c:
                    if i!=j:a[i,j]+=1./(len(c)-1)
    hierarchy=correlation_hierarchy(a.numpy())
    def convert(c):
        if not c.children:
            if len(c.sites)!=1:raise ValueError("orbital leaf must be singleton")
            return c.sites[0]
        return tuple(convert(d) for d in c.children)
    return convert(hierarchy.root)

def adaptive_schmidt_search(source,positions,*,target,native_kernel,correlation=None,cells=(),
                        max_topologies=3,correlation_threshold=.05,audit_reference=None,transport_max_dim=4096,**options):
    """Rebuild and optimize native SU(2) trees, all against one reference.

    The existing joint_schmidt_search varies state/Schmidt ranks. adaptive energetic topology uses
    pilot orbital information to propose another tree and interaction cells.
    No claim of lossless warm transfer across arbitrary trees.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    from .spin_tree import balanced,trees
    from .operator_schmidt import joint_schmidt_search
    from .weighted_complementary import orbital_information
    if max_topologies<1 or not math.isfinite(correlation_threshold) or correlation_threshold<0:
        raise ValueError("invalid adaptive energetic topology DMRG controls")
    if "tree" in options or "warm_model" in options:raise ValueError("adaptive energetic topology owns candidate trees and warm states")
    if source.n<2:raise ValueError("at least two spatial orbitals required")
    x=torch.as_tensor(positions,dtype=torch.float64).detach().cpu()
    if x.shape!=(source.n,3):raise ValueError("orbital centroids required")
    cells=tuple(s for s in AdaptiveComplex.build(source.n,cells).active if len(s)>1)
    pilot_tree=balanced(range(source.n))
    pilot=joint_schmidt_search(source,x,target=target,native_kernel=native_kernel,tree=pilot_tree,
                              audit_reference=audit_reference,correlation=correlation,cells=cells,**options)
    truth=pilot[4]
    a=orbital_information(pilot[0]) if correlation is None else torch.as_tensor(correlation,dtype=torch.float64)
    a=a.detach().cpu()
    if a.shape!=(source.n,source.n) or not torch.isfinite(a).all() or (a<0).any() or not torch.allclose(a,a.T):raise ValueError("invalid orbital affinities")
    edges=[(i,j) for i in range(source.n) for j in range(i+1,source.n) if float(a[i,j])>correlation_threshold]
    c=AdaptiveComplex.build(source.n,tuple(cells)+tuple(edges))
    active=tuple(sorted(s for s in c.active if len(s)>1))
    proposals=[spin_tree_from_complex(c,a),*trees(x,a,active,seeds=0)]
    seen={pilot_tree};best=pilot;best_tree=pilot_tree
    # Re-audit the original tree with the same resource-score context as all
    # alternate trees. The initial pilot is used only to establish truth/MI.
    records=[dict(row,selected_tree=repr(pilot_tree),stage_context="pilot") for row in pilot[3]]
    baseline=joint_schmidt_search(source,x,target=target,native_kernel=native_kernel,tree=pilot_tree,
                               correlation=a,cells=active,audit_reference=truth,**options)
    best=baseline
    records.extend(dict(row,selected_tree=repr(pilot_tree),stage_context="common") for row in baseline[3])
    for t in proposals:
        if len(seen)>=max_topologies:break
        if t in seen:continue
        seen.add(t)
        try:
            r=joint_schmidt_search(source,x,target=target,native_kernel=native_kernel,tree=t,
                               correlation=a,cells=active,audit_reference=truth,warm_model=pilot[0],transport_max_dim=transport_max_dim,**options)
        except (ValueError,RuntimeError) as exc:
            records.append(dict(selected_tree=repr(t),stage="topology_rejected",reason=str(exc)));continue
        records.extend(dict(row,selected_tree=repr(t),stage_context="common") for row in r[3])
        if (r[2]["cost"],r[2]["energy"])<(best[2]["cost"],best[2]["energy"]):best=r;best_tree=t
    return best[0],best[1],dict(best[2],selected_tree=repr(best_tree),active_cells=active,
                topologies_evaluated=len(seen),independent_reference=audit_reference is not None),tuple(records),truth

def topology_adaptive_dmrg(source,positions,*,target,native_kernel,correlation,cells=(),**options):
    """Use the existing reduced-engine warm rotations and observable truncation."""
    from ..spinor import integral_source
    source = integral_source(source)
    from .weighted_complementary import adaptive_weighted_dmrg
    from .spin_tree import balanced
    if "candidate_trees" in options:raise ValueError("adaptive energetic topology owns candidate trees")
    c=AdaptiveComplex.build(source.n,cells)
    candidates=tuple(dict.fromkeys([balanced(range(source.n)),spin_tree_from_complex(c,correlation)]))
    return adaptive_weighted_dmrg(source,positions,target=target,native_kernel=native_kernel,
               correlation=correlation,cells=tuple(s for s in c.active if len(s)>1),
               candidate_trees=candidates,**options)
