"""Integral-weighted recursive operator trees, native C++ coefficients and Wigner kernels.
Spin-resolved orbital labels, irreducible reduced state environments. No dense
global operator. Exact algebra before optional audited coefficient screening.
"""
from dataclasses import dataclass
from collections import defaultdict,OrderedDict
from pathlib import Path
import ctypes as C
import math,subprocess
import numpy as np
import torch
from .su2_dmrg import D
from .spin_tree import cg,leaves,orbital_site
from .reduced_engine import recouple9,decompose_operator,operator_basis
from .native_wigner import NativeEnvironment,NativeSU2
from .complementary import GroupedWigner
from .direct_integrals import IntegralColumns
from .implicit_fusion import implicit_upward

class Edge(C.Structure):
    _fields_=[('node',C.c_int),('out',C.c_int),('left',C.c_int),('right',C.c_int),('coefficient',C.c_double)]
class AccumJob(C.Structure):
    _fields_=[('source',C.c_void_p),('target',C.c_void_p),('size',C.c_uint64),('scale',C.c_double)]
class Leaf(C.Structure):
    _fields_=[('node',C.c_int),('out',C.c_int),('word',C.c_uint64),('parity',C.c_int),('coefficient',C.c_double)]

def build_weighted(output,compiler='c++'):
    root=Path(__file__).parent;output=Path(output).resolve()
    subprocess.run([compiler,'-O3','-std=c++17','-shared','-fPIC',*[str(root/f) for f in ('wigner_kernels.cpp','complementary_kernels.cpp','weighted_kernels.cpp')],'-lblas','-o',str(output)],check=True)
    return output

def leaf_op(word,parity):
    z=torch.diag(torch.tensor([1.,-1.],dtype=D));I=torch.eye(2,dtype=D);a=torch.tensor([[0.,1.],[0.,0.]],dtype=D)
    ops=(torch.kron(a,I),torch.kron(z,a));P=torch.kron(z,z);tokens=[]
    while word:tokens.append((word&127)-1);word>>=7
    out=torch.eye(4,dtype=D)
    for t in reversed(tokens):
        o=ops[(t//2)%2];out=out@(o.T if t%2 else o)
    return out@P if parity else out

@dataclass(frozen=True)
class WeightedTree:
    tree:object
    order:tuple
    nodes:tuple
    children:tuple
    channels:tuple
    edges:tuple
    matrices:tuple
    root:int
    canonical_terms:int
    raw_channels:tuple=()
    raw_labels:tuple=() # (kind, parity, encoded word), before shared leaf basis
    def stats(self):
        return dict(canonical_terms=self.canonical_terms,max_channels=max(self.channels),total_channels=sum(self.channels),transition_count=sum(map(len,self.edges)),root_child_channels=sum(self.channels[i] for i in self.children[-1]),channels_by_node=list(self.channels),raw_total_channels=sum(self.raw_channels or self.channels))

@torch.no_grad()
def weighted_tree(source,tree,kernel,*,max_channels=4000,max_transitions=2_000_000,canonical_leaves=True):
    n=source.n;order=leaves(tree)
    if sorted(order)!=list(range(n)) or not 2<=n<=31:raise ValueError('invalid integral tree')
    nodes=[];bounds=[];children=[]
    def build(t):
        if isinstance(t,int):lo=order.index(t);i=len(nodes);nodes.append(t);bounds.extend((lo,lo+1,-1,-1));children.append((-1,-1));return i
        a,b=map(build,t);i=len(nodes);nodes.append(t);bounds.extend((bounds[4*a],bounds[4*b+1],a,b));children.append((a,b));return i
    build(tree);p=n*(n+1)//2
    h=np.asarray(source.h,dtype=np.float64);g=np.stack([np.asarray(source.column(i),dtype=np.float64) for i in range(p)],1)
    if not np.isfinite(h).all() or not np.isfinite(g).all() or not math.isfinite(source.constant) or not np.allclose(h,h.T,atol=1e-11,rtol=0) or not np.allclose(g,g.T,atol=1e-11,rtol=0):raise ValueError('invalid symmetric integrals')
    def idx(a,b):a,b=max(a,b),min(a,b);return a*(a+1)//2+b
    ix=[idx(order[i],order[j]) for i in range(n) for j in range(i+1)];h=np.ascontiguousarray(h[np.ix_(order,order)]);g=np.ascontiguousarray(g[np.ix_(ix,ix)]);b=np.asarray(bounds,dtype=np.int32);lib=kernel.lib;ptr=C.POINTER(C.c_double)
    lib.perc_weighted_build.argtypes=[C.c_int,C.c_int,C.POINTER(C.c_int),ptr,ptr,C.c_double];lib.perc_weighted_build.restype=C.c_void_p
    for name,t in [('terms',C.c_int),('root',C.c_int),('edge_count',C.c_uint64),('leaf_count',C.c_uint64),('edges',C.POINTER(Edge)),('leaves',C.POINTER(Leaf))]:
        f=getattr(lib,'perc_weighted_'+name);f.argtypes=[C.c_void_p];f.restype=t
    lib.perc_weighted_channels.argtypes=[C.c_void_p,C.c_int];lib.perc_weighted_channels.restype=C.c_int
    lib.perc_weighted_free.argtypes=[C.c_void_p];lib.perc_weighted_free.restype=None
    q=lib.perc_weighted_build(n,len(nodes),b.ctypes.data_as(C.POINTER(C.c_int)),h.ctypes.data_as(ptr),g.ctypes.data_as(ptr),float(source.constant))
    if not q:raise RuntimeError('weighted compiler failed')
    try:
        channels=tuple(lib.perc_weighted_channels(q,i) for i in range(len(nodes)));ne=lib.perc_weighted_edge_count(q);nl=lib.perc_weighted_leaf_count(q)
        if max(channels)>max_channels or ne+nl>max_transitions:raise ValueError('weighted channel or transition cap')
        edges=[[] for _ in nodes];matrices=[{} for _ in nodes];data=lib.perc_weighted_edges(q)
        for i in range(ne):r=data[i];edges[r.node].append((r.out,r.left,r.right,r.coefficient))
        data=lib.perc_weighted_leaves(q)
        for i in range(nl):r=data[i];m=matrices[r.node];m[r.out]=m.get(r.out,0)+r.coefficient*leaf_op(r.word,r.parity)
        labels=[]
        if hasattr(lib,'perc_weighted_label'):
            label=lib.perc_weighted_label;label.argtypes=[C.c_void_p,C.c_int,C.c_int,C.POINTER(C.c_int),C.POINTER(C.c_int),C.POINTER(C.c_uint64)];label.restype=C.c_int
            for i,count in enumerate(channels):
                v=[]
                for j in range(count):
                    kind=C.c_int();parity=C.c_int();word=C.c_uint64()
                    if label(q,i,j,C.byref(kind),C.byref(parity),C.byref(word)):raise RuntimeError('weighted label read failed')
                    v.append((kind.value,parity.value,word.value))
                labels.append(tuple(v))
        out=WeightedTree(tree,order,tuple(nodes),tuple(children),channels,tuple(tuple(v) for v in edges),tuple(matrices),lib.perc_weighted_root(q),lib.perc_weighted_terms(q),raw_labels=tuple(labels))
        return canonicalize_leaf_channels(out) if canonical_leaves else out
    finally:lib.perc_weighted_free(q)

@torch.no_grad()
def canonicalize_leaf_channels(tree):
    """Exact shared irreducible local operator basis (16 components per orbital).
    Converts all weighted leaf matrices to the same charge/spin-tensor basis,
    then pushes the coefficients into the parent's sparse transition table.
    No SVD truncation; floating roundoff only. Internal labels remain spin resolved.
    """
    if tree.raw_channels:return tree
    sectors=[((0,0),0),((1,1),1),((2,0),3)];basis=[]
    for (A,i),(a,j) in [(x,y) for x in sectors for y in sectors]:
        for k in range(abs(A[1]-a[1]),A[1]+a[1]+1,2):
            G=operator_basis(A[1],a[1],k)
            for q in range(k+1):
                z=torch.zeros(4,4,dtype=D);z[i:i+A[1]+1,j:j+a[1]+1]=G[:,:,q];z/=z.norm();basis.append(z)
    B=torch.stack(basis);assert len(B)==16
    transforms={};channels=list(tree.channels);matrices=list(tree.matrices);edges=list(tree.edges)
    for i,t in enumerate(tree.nodes):
        if not isinstance(t,int):continue
        old=tree.matrices[i];rows={a:torch.einsum('kij,ij->k',B,M) for a,M in old.items()};used=sorted({k for v in rows.values() for k,x in enumerate(v) if float(x)!=0.});idx={k:j for j,k in enumerate(used)};channels[i]=len(used);matrices[i]={idx[k]:B[k].clone() for k in used};transforms[i]={a:[(idx[k],float(v[k])) for k in used if float(v[k])!=0.] for a,v in rows.items()}
    for i,(l,r) in enumerate(tree.children):
        if l<0 or (l not in transforms and r not in transforms):continue
        out=defaultdict(float)
        for p,a,b,c in edges[i]:
            for aa,u in transforms[l].get(a,()) if l in transforms else ((a,1.),):
                for bb,v in transforms[r].get(b,()) if r in transforms else ((b,1.),):out[p,aa,bb]+=c*u*v
        edges[i]=tuple((*k,v) for k,v in sorted(out.items()) if v!=0.)
    return WeightedTree(tree.tree,tree.order,tree.nodes,tree.children,tuple(channels),tuple(edges),tuple(matrices),tree.root,tree.canonical_terms,tree.channels,tree.raw_labels)

def dense_audit(tree,max_dim=4096):
    if 4**len(tree.order)>max_dim:raise ValueError('dense audit cap')
    vals=[]
    for i,t in enumerate(tree.nodes):
        if isinstance(t,int):v=tree.matrices[i]
        else:
            a,b=tree.children[i];v={}
            for p,l,r,c in tree.edges[i]:
                if l in vals[a] and r in vals[b]:v[p]=v.get(p,0)+c*torch.kron(vals[a][l].contiguous(),vals[b][r].contiguous())
        vals.append(v)
    return vals[-1][tree.root] if tree.root in vals[-1] else torch.zeros(4**len(tree.order),4**len(tree.order),dtype=D)

class WeightedEnvironment:
    """Cache weighted reduced messages per subtree/channel. Native contractions
    are streamed in bounded job batches; local actions reuse reduced messages.
    Memory cap bounds cached numeric entries, not Python metadata or BLAS scratch.
    """
    def __init__(self,model,tree,*,batch_jobs=2048,max_cached_elements=8_000_000,max_action_jobs=500_000):
        self.model=model;self.tree=tree;self.kernel=model.native_kernel;self.batch_jobs=batch_jobs;self.max_cached_elements=max_cached_elements
        if min(batch_jobs,max_cached_elements,max_action_jobs)<1:raise ValueError('invalid environment caps')
        self.max_action_jobs=max_action_jobs;self.accumulations=0;self.weighted_groups=0;self.streamed_actions=0;self.up={};self.down={};self.plans=OrderedDict();self._recency=OrderedDict();self.evicted_messages=0;self.up_builds=0;self.down_builds=0;self.peak_cached_elements=0
        self.idx={t:i for i,t in enumerate(tree.nodes)};self.helper=NativeEnvironment(model,model.identity,kernel=self.kernel)
        self.kernel.lib.perc_weighted_accumulate.argtypes=[C.POINTER(AccumJob),C.c_uint64];self.kernel.lib.perc_weighted_accumulate.restype=C.c_int
        self.groups=[]
        for rows in tree.edges:
            a,b=defaultdict(list),defaultdict(list)
            for p,l,r,c in rows:a[p,l].append((r,c));b[p,r].append((l,c))
            self.groups.append((dict(a),dict(b)))
    def _run(self,jobs):
        if jobs:self.kernel.schedule(jobs)();jobs.clear()
    def _append(self,jobs,job):
        jobs.append(job)
        if len(jobs)>=self.batch_jobs:self._run(jobs)
    @staticmethod
    def _size(env):return sum(x.numel() for blocks in env.values() for x in blocks.values())
    def _touch(self,kind,key):
        tag=kind,key;self._recency.pop(tag,None);self._recency[tag]=None
    def _memory(self,kind,key):
        cache=self.up if kind=='up' else self.down
        if self._size(cache[key])>self.max_cached_elements:raise ValueError('single weighted environment exceeds cache element cap')
        self._touch(kind,key);count=sum(self._size(env) for cache in (self.up,self.down) for env in cache.values())
        while count>self.max_cached_elements:
            (k,i),_=self._recency.popitem(last=False);d=self.up if k=='up' else self.down
            if i in d:count-=self._size(d.pop(i));self.evicted_messages+=1
        self.peak_cached_elements=max(self.peak_cached_elements,count)
    def _tasks(self,n,L,R):
        key=id(n),tuple(L),tuple(R)
        if key not in self.plans:
            self.helper.plans.pop(id(n),None);self.plans[key]=self.helper._tasks(n,L,R)
            if len(self.plans)>4096:self.plans.popitem(last=False)
        else:self.plans.move_to_end(key)
        return self.plans[key]
    def _accumulate(self,rows,env):
        out={};jobs=[];refs=[];elements=0
        def flush():
            if jobs:
                if self.kernel.lib.perc_weighted_accumulate((AccumJob*len(jobs))(*jobs),len(jobs)):raise RuntimeError('native sparse accumulation failed')
                self.accumulations+=len(jobs);jobs.clear();refs.clear()
        for i,c in rows:
            for key,x in env.get(i,{}).items():
                if key not in out:
                    elements+=x.numel()
                    if elements>self.max_cached_elements:raise ValueError('weighted temporary element cap')
                    out[key]=torch.zeros_like(x,memory_format=torch.contiguous_format)
                x=x.contiguous();refs.append(x);jobs.append(AccumJob(x.data_ptr(),out[key].data_ptr(),x.numel(),c))
                if len(jobs)>=self.batch_jobs:flush()
        flush();return out
    def _weighted_links(self,n,L,R,axis=None):
        groups=self.groups[self.idx[n.tree]]
        if axis is None:axis=0 if len(groups[0])<=len(groups[1]) else 1
        for (p,i),rows in groups[axis].items():
            X=(L if axis==0 else R).get(i)
            if not X:continue
            Y=self._accumulate(rows,R if axis==0 else L)
            if not Y:continue
            self.weighted_groups+=1
            yield p,i,(X if axis==0 else Y),(Y if axis==0 else X)
    def upward(self,n):
        key=id(n)
        if key in self.up:self._touch('up',key);return self.up[key]
        i=self.idx[n.tree];v={};jobs=[]
        if n.leaf is not None:
            for a,o in self.tree.matrices[i].items():v[a]=decompose_operator((n.leaf.T@o@n.leaf)[None],n.sectors)
        else:
            L,R=self.upward(n.left),self.upward(n.right);B=n.blocks;eq=self.helper.eq+'->'+self.helper.outlabels
            for p,i,X,Y in self._weighted_links(n,L,R):
                z=v.setdefault(p,{})
                if hasattr(n,'_implicit_layout'):
                    for k,a in implicit_upward(self.helper,n,X,Y).items():z[k]=z.get(k,0)+a
                    continue
                for t in self._tasks(n,X,Y):
                    xs=(X[t.left],Y[t.right],B[t.bra],B[t.ket],t.coupling)
                    if t.out not in z:z[t.out]=self.helper._output(eq,xs)
                    self._append(jobs,(eq,xs,z[t.out],t.factor))
            self._run(jobs)
        self.up[key]=v;self.up_builds+=1;self._memory('up',key);return v
    def downward(self,n):
        key=id(n)
        if key in self.down:self._touch('down',key);return self.down[key]
        if n.parent is None:
            q,j,m=self.model.target;v={self.tree.root:{}};out=v[self.tree.root];i=(m+j)//2
            for (A,a,k),x in self.upward(n).get(self.tree.root,{}).items():
                g=torch.zeros_like(x)
                if A==a==(q,j) and k%2==0:g[0,0,0,k//2]=operator_basis(j,j,k)[i,i,k//2]
                out[A,a,k]=g
        else:
            p=n.parent;L,R=self.upward(p.left),self.upward(p.right);E=self.downward(p);B=p.blocks;axis=0 if n is p.left else 1;v={};jobs=[]
            if hasattr(p,'_implicit_layout'):raise ValueError('implicit fusion downward not supported')
            for o,i,X,Y in self._weighted_links(p,L,R,axis):
                if o not in E:continue
                out=v.setdefault(i,{})
                for t in self._tasks(p,X,Y):
                    if t.out not in E[o]:continue
                    k=t.left if axis==0 else t.right;ref=(X if axis==0 else Y)[k]
                    if k not in out:out[k]=torch.zeros_like(ref,memory_format=torch.contiguous_format)
                    eq,xs,z,f=self.helper._job(t,[X[t.left],Y[t.right],B[t.bra],B[t.ket],t.coupling],E[o][t.out],axis,out[k]);self._append(jobs,(eq,xs,z,f))
            self._run(jobs)
        self.down[key]=v;self.down_builds+=1;self._memory('down',key);return v
    def value(self):
        root=self.model.root;v=self.upward(root).get(self.tree.root,{});g=self.downward(root)[self.tree.root]
        return sum(float((x*g[k]).sum()) for k,x in v.items())
    def invalidate(self,n):
        anc=set();p=n
        while p is not None:anc.add(id(p));self.up.pop(id(p),None);self._recency.pop(('up',id(p)),None);p=p.parent
        for k in list(self.down):
            if k not in anc:self.down.pop(k,None);self._recency.pop(('down',k),None)
    def local_action(self,n):
        L,R=self.upward(n.left),self.upward(n.right);E=self.downward(n);a={k:torch.zeros_like(v) for k,v in n.blocks.items()};y={k:torch.zeros_like(v) for k,v in a.items()}
        # Cache native schedules while the explicit retention budget allows;
        # otherwise re-stream weighted groups on each Lanczos application.
        # This bounds job retention, not total arithmetic or Python metadata.
        def batches():
            jobs=[];elems=0
            for p,i,X,Y in self._weighted_links(n,L,R):
                if p not in E:continue
                elems+=sum(v.numel() for v in (*X.values(),*Y.values()))
                for t in self._tasks(n,X,Y):
                    if t.out not in E[p]:continue
                    args=[X[t.left],Y[t.right],a[t.bra],a[t.ket],t.coupling]
                    for axis,k in ((2,t.bra),(3,t.ket)):
                        eq,xs,z,f=self.helper._job(t,args,E[p][t.out],axis,y[k]);jobs.append((eq,xs,z,.5*f))
                        if len(jobs)>=min(self.batch_jobs,self.max_action_jobs):
                            yield self.kernel.schedule(jobs),len(jobs),elems;jobs=[];elems=0
            if jobs:yield self.kernel.schedule(jobs),len(jobs),elems
        runs=[];count=0;elements=0;stream=False
        for run,njobs,elems in batches():
            count+=njobs;elements+=elems
            if count>self.max_action_jobs or elements>self.max_cached_elements:
                runs.clear();stream=True;self.streamed_actions+=1;break
            runs.append(run)
        def mv(vec):
            off=0
            for k,x in a.items():x.copy_(vec[off:off+x.numel()].reshape(x.shape));y[k].zero_();off+=x.numel()
            if stream:
                for run,_,_ in batches():run()
            else:
                for run in runs:run()
            return torch.cat([x.flatten() for x in y.values()])
        return mv

class WeightedSU2(NativeSU2):
    def __init__(self,*args,max_channels=4000,max_transitions=2_000_000,batch_jobs=2048,max_cached_elements=8_000_000,max_action_jobs=500_000,**kwargs):
        super().__init__(*args,**kwargs);self.max_channels=max_channels;self.max_transitions=max_transitions;self.batch_jobs=batch_jobs;self.max_cached_elements=max_cached_elements;self.max_action_jobs=max_action_jobs
    def prepare(self,op):
        if isinstance(op,WeightedTree):
            if op.tree!=self.tree or len(op.order)!=len(self.sites):raise ValueError('compiled operator tree mismatch')
            return op
        if isinstance(op,IntegralColumns):return weighted_tree(op,self.tree,self.native_kernel,max_channels=self.max_channels,max_transitions=self.max_transitions)
        return super().prepare(op)
    def _contexts(self,H):
        if isinstance(H,WeightedTree):return [WeightedEnvironment(self,H,batch_jobs=self.batch_jobs,max_cached_elements=self.max_cached_elements,max_action_jobs=self.max_action_jobs)]
        return super()._contexts(H)
    def expectation_prepared(self,H):
        if isinstance(H,WeightedTree):return self._contexts(H)[0].value()/NativeEnvironment(self,self.identity,kernel=self.native_kernel).value()
        return super().expectation_prepared(H)
    @torch.no_grad()
    def sweep(self,hamiltonian,sweeps=6,tolerance=1e-9):
        if not isinstance(hamiltonian,(IntegralColumns,WeightedTree)):return super().sweep(hamiltonian,sweeps,tolerance)
        if sweeps<1:raise ValueError('positive sweeps required')
        H=self.prepare(hamiltonian);ctx=self._contexts(H);norm=NativeEnvironment(self,self.identity,kernel=self.native_kernel);self.converged=False
        for _ in range(sweeps):
            for n in (*self.nodes,*reversed(self.nodes)):self._solve(n,ctx,norm,tolerance/10)
            e=ctx[0].value()/norm.value();self.history.append(e)
            if len(self.history)>1 and abs(e-self.history[-2])<=tolerance:self.converged=True;break
        w=ctx[0];self.plan_stats.append(dict(upward=w.up_builds,downward=w.down_builds,weighted_groups=w.weighted_groups,native_sparse_accumulations=w.accumulations,peak_cached_elements=w.peak_cached_elements,streamed_actions=w.streamed_actions,evicted_messages=w.evicted_messages,native_calls=self.native_kernel.calls,native_jobs=self.native_kernel.jobs));return self.history[-1]
    def two_node_step(self,child,hamiltonian,cap,**kwargs):
        from .implicit_fusion import implicit_two_node_step
        return implicit_two_node_step(self,child,hamiltonian,cap,**kwargs)

def adaptive_weighted_dmrg(source,positions,*,target,native_kernel,**kwargs):
    from ..spinor import integral_source
    source = integral_source(source)
    from .reduced_engine import adaptive_reduced_dmrg
    kwargs.pop('backend',None)
    return adaptive_reduced_dmrg(source,[orbital_site()]*source.n,positions,target=target,model_class=WeightedSU2,backend='reduced',native_kernel=native_kernel,**kwargs)

@torch.no_grad()
def orbital_information(model,pairs=None):
    """Occupation-basis orbital mutual information in original site ordering.
    Real fixed N,M wavefunctions. Computes small one/two-site RDMs by product
    operator expectation, using native graded permutation; no global state.
    Pair conventions depend on orbital order. This is not an orbital-rotation
    invariant entanglement measure.
    """
    from .su2_dmrg import ProductTerm
    from itertools import combinations,product
    n=len(model.sites)
    if any(not s.fermion or s.dim!=4 for s in model.sites):raise ValueError('spatial orbital model required')
    I=torch.eye(4,dtype=D);units=torch.eye(16,dtype=D).reshape(4,4,4,4);q=[(0,0),(0,1),(1,0),(1,1)]
    def entropy(a):
        ev=torch.linalg.eigvalsh((a+a.T)/2)
        if float(ev.min())<-1e-8 or abs(float(ev.sum())-1)>1e-8:raise ValueError('invalid orbital RDM')
        ev=ev.clamp_min(0);return float(-(ev*ev.clamp_min(1e-30).log2()).sum())
    def val(entries):
        o=[I]*n
        for i,a,b in entries:o[i]=units[b,a]
        return model.expectation([ProductTerm(1.,tuple(o))])
    one=[entropy(torch.diag(torch.tensor([val([(i,a,a)]) for a in range(4)],dtype=D))) for i in range(n)];out=torch.zeros(n,n,dtype=D)
    for i,j in (combinations(range(n),2) if pairs is None else pairs):
        if not 0<=i<j<n:raise ValueError('invalid orbital pair')
        r=torch.zeros(16,16,dtype=D)
        for a,b in product(range(16),repeat=2):
            if b<a:continue
            x,y=divmod(a,4);u,v=divmod(b,4)
            if tuple(q[x][s]+q[y][s] for s in range(2))!=tuple(q[u][s]+q[v][s] for s in range(2)):continue
            r[a,b]=r[b,a]=val([(i,x,u),(j,y,v)])
        out[i,j]=out[j,i]=max(0.,one[i]+one[j]-entropy(r))
    return out

@dataclass(frozen=True)
class ScreenedIntegrals:
    source:IntegralColumns
    omitted_records:int
    operator_bound:float
    original_records:int

@torch.no_grad()
def screen_integrals(source,positions,correlation,*,budget):
    """Remove complete real spatial integral symmetry orbits (SU(2) scalar).
    Correlation/geometric score ranks omissions; conservative triangle bound
    includes permutation multiplicities and all spin sums. No energy-only
    argument is used to guarantee accuracy of nonenergy observables.
    """
    n=source.n;x=torch.as_tensor(positions,dtype=D);corr=torch.as_tensor(correlation,dtype=D)
    if x.ndim!=2 or len(x)!=n or corr.shape!=(n,n) or not torch.isfinite(x).all() or not torch.isfinite(corr).all() or (corr<0).any() or not torch.allclose(corr,corr.T) or not math.isfinite(budget) or budget<0:raise ValueError('invalid screening controls')
    dist=torch.cdist(x,x);dist/=max(float(dist.max()),1e-30);corr=corr/max(float(corr.max()),1e-30)
    pairs=[(i,j) for i in range(n) for j in range(i+1)];g=torch.stack([torch.as_tensor(source.column(i),dtype=D) for i in range(len(pairs))],1).clone();rows=[]
    if not torch.isfinite(g).all() or not torch.allclose(g,g.T,atol=1e-12,rtol=0):raise ValueError('symmetric real integral columns required')
    for a,(p,q) in enumerate(pairs):
        for b,(r,s) in enumerate(pairs[:a+1]):
            v=float(g[a,b]);
            if not v:continue
            ids=list({p,q,r,s});importance=float(corr[ids][:,ids].max());width=float(dist[ids][:,ids].max())
            bound=2*abs(v)*(1 if p==q else 2)*(1 if r==s else 2)*(1 if a==b else 2)
            rows.append((bound*(1+importance)/(1+width),bound,a,b))
    bound=0.;omitted=0
    for _,v,a,b in sorted(rows):
        if bound+v<=budget:bound+=v;omitted+=1;g[a,b]=g[b,a]=0.
    return ScreenedIntegrals(IntegralColumns(source.h,g.diag().clone(),lambda i:g[:,i],source.constant),omitted,bound,len(rows))

@torch.no_grad()
def screened_weighted_search(source,positions,*,target,native_kernel,budgets=(0.,),correlation=None,observables=None,tolerances=None,energy_tol=1e-6,cap=2,sweeps=3,tree=None,operator_weight=.01,**kwargs):
    """Bounded same-topology rank/screening search with independent exact-source
    physical audits. MI may be supplied externally or calculated from pilot.
    Does not assert globally optimal state or integral cutoff.
    """
    from ..spinor import integral_source
    source = integral_source(source)
    from .spin_tree import balanced
    obs={} if observables is None else dict(observables);tol={} if tolerances is None else dict(tolerances)
    if set(obs)!=set(tol) or 'energy' in obs or any(not math.isfinite(v) or v<0 for v in [energy_tol,operator_weight,*tol.values(),*budgets]):raise ValueError('invalid physical tolerances')
    t=balanced(range(source.n)) if tree is None else tree
    caps=(cap,) if isinstance(cap,int) else tuple(sorted(set(cap)))
    if not caps or min(caps)<1:raise ValueError('invalid rank caps')
    def solve(s,c):
        m=WeightedSU2([orbital_site()]*source.n,t,target,c,native_kernel=native_kernel,**kwargs);m.sweep(s,sweeps);return m
    pilot=solve(source,max(caps));ref={'energy':pilot.expectation(source),**{k:pilot.expectation(v) for k,v in obs.items()}}
    if correlation is None:correlation=orbital_information(pilot)
    records=[];best=None
    for b in sorted(set((0.,*budgets))):
        sc=screen_integrals(source,positions,correlation,budget=b);alg=weighted_tree(sc.source,t,native_kernel);stats=alg.stats()
        for c in caps:
            m=pilot if sc.omitted_records==0 and c==max(caps) else solve(sc.source,c);vals={'energy':m.expectation(source),**{k:m.expectation(v) for k,v in obs.items()}};errors={k:abs(vals[k]-v) for k,v in ref.items()}
            ok=errors['energy']<=energy_tol and all(errors[k]<=tol[k] for k in obs);res=m.resources(positions,correlation=correlation);cost=res['reduced_parameters']+.1*(res['geometry']+res['correlation'])+operator_weight*(stats['total_channels']+stats['transition_count']);record=dict(budget=b,cap=c,omitted_records=sc.omitted_records,operator_bound=sc.operator_bound,values=vals,errors=errors,feasible=ok,cost=cost,**stats);records.append(record)
            if ok and (best is None or (cost,vals['energy'])<best[:2]):best=(cost,vals['energy'],m,record)
    if best is None:raise ValueError('no feasible screened candidate')
    return best[2],best[3],tuple(records),ref

@torch.no_grad()
def warm_rank(model,cap,*,noise=1e-3,seed=17):
    """Embed a solved fixed-topology tree in a larger multiplet chart.
    Zero noise is exact embedding; nonzero noise seeds newly opened channels
    to avoid null local norm directions. No automatic loss of old channels.
    """
    if not isinstance(cap,int) or cap<model.cap or not math.isfinite(noise) or noise<0:raise ValueError('invalid rank continuation')
    out=WeightedSU2(model.sites,model.tree,model.target,cap,seed=seed,native_kernel=model.native_kernel,local_limit=model.local_limit,local_elements=model.local_elements,batch=model.batch,max_channels=model.max_channels,max_transitions=model.max_transitions,batch_jobs=model.batch_jobs,max_cached_elements=model.max_cached_elements,max_action_jobs=model.max_action_jobs)
    for old,new in zip(model.nodes,out.nodes):
        if old.tree!=new.tree:raise ValueError('rank continuation tree mismatch')
        for x in new.blocks.values():x.mul_(noise)
        for key,x in old.blocks.items():
            if key not in new.blocks or any(a>b for a,b in zip(x.shape,new.blocks[key].shape)):raise ValueError('new chart cannot contain old sector layout')
            new.blocks[key][tuple(slice(0,d) for d in x.shape)]=x
    return out
