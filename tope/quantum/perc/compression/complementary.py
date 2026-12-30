"""Native integral-direct complementary operator algebra at an orbital cut.

C++ projects the spin-summed integral Hamiltonian onto scalar products of
irreducible spinor words. The solver recurses through reduced word environments;
explicit local magnetic matrices are used only by the capped independent audit.
This is a reference-scale implementation, not a production QC complementary engine.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import ctypes as C
import math, subprocess
import numpy as np
import torch
from .native_wigner import NativeWigner, Job
from .spin_tree import cg
from .su2_dmrg import D


def build_complementary(output,compiler='c++'):
    root=Path(__file__).parent;output=Path(output).resolve()
    subprocess.run([compiler,'-O3','-std=c++17','-shared','-fPIC',str(root/'wigner_kernels.cpp'),str(root/'complementary_kernels.cpp'),'-lblas','-o',str(output)],check=True)
    return output

class GroupedWigner(NativeWigner):
    """Vendor LP64 grouped-batched GEMM, with explicit opt-in fallback.

    MKL symbol is exported by many CPU PyTorch wheels; a separate vendor
    library path can be supplied. This must be LP64 cblas_dgemm_batch ABI.
    """
    def __init__(self,path,*,vendor_path=None,allow_fallback=False,mode="grouped"):
        super().__init__(path);self.mode=mode
        if mode not in ("grouped","vendor_serial"):raise ValueError("invalid vendor mode")
        self.vendor_calls=0;self.vendor_matrices=0;self.fallback_steps=0
        try:
            self.vendor=C.CDLL(str(vendor_path or Path(torch.__file__).parent/'lib/libtorch_cpu.so'))
            self.symbol=C.cast(self.vendor.cblas_dgemm_batch,C.c_void_p)
        except (OSError,AttributeError):
            if not allow_fallback:raise RuntimeError('LP64 grouped CBLAS symbol unavailable')
            self.symbol=None
        self.lib.perc_wigner_run_grouped.argtypes=[C.POINTER(Job),C.c_int64,C.c_void_p,C.POINTER(C.c_int64)];self.lib.perc_wigner_run_grouped.restype=C.c_int
        self.lib.perc_wigner_run_vendor_serial.argtypes=[C.POINTER(Job),C.c_int64,C.c_void_p,C.POINTER(C.c_int64)];self.lib.perc_wigner_run_vendor_serial.restype=C.c_int
    def run_jobs(self,jobs):
        if self.symbol is None:return super().run_jobs(jobs)
        stats=(C.c_int64*3)()
        rc=self.lib.perc_wigner_run_grouped(jobs,len(jobs),self.symbol,stats) if self.mode=="grouped" else self.lib.perc_wigner_run_vendor_serial(jobs,len(jobs),self.symbol,stats)
        if rc:raise RuntimeError("vendor Wigner contraction failed")
        self.vendor_calls+=stats[0];self.vendor_matrices+=stats[1];self.fallback_steps+=stats[2]

class Row(C.Structure):
    _fields_=[('left',C.c_uint64),('right',C.c_uint64),('coefficient',C.c_double)]


def decode(code):
    w,p=int(code)>>16,int(code)&65535;word=[];path=[]
    while w:
        t=(w&63)-1;word.append((t//2,bool(t%2)));w>>=6
    while p:path.append((p&7)-1);p>>=3
    return tuple(reversed(word)),tuple(reversed(path))


def rank(code):
    return ((int(code)&7)-1) if code else 0

@dataclass(frozen=True)
class CutAlgebra:
    n:int
    cut:int
    rows:tuple
    @property
    def groups(self):
        out=defaultdict(list)
        for l,r,c in self.rows:out[l].append((r,c))
        return dict(out)
    def stats(self):
        cross=Counter(); ranks=Counter()
        for l,r,c in self.rows:
            a,_=decode(l);b,_=decode(r)
            if not a or not b:kind='local'
            elif len(a)==len(b)==1:kind='hopping'
            elif len(a)==len(b)==2:kind='Q' if sum(z[1] for z in a)==1 else 'P'
            else:kind='R'
            cross[kind]+=1;ranks[rank(l)]+=1
        return dict(rows=len(self.rows),left_channels=len(self.groups),families=dict(cross),twice_operator_rank=dict(ranks))


def complementary_cut(source,cut,kernel,*,max_pairs=1000):
    n=source.n;p=n*(n+1)//2
    if not 1<=cut<n<=31 or p>max_pairs:raise ValueError('cut or pair-matrix cap')
    h=np.ascontiguousarray(source.h,dtype=np.float64);g=np.ascontiguousarray(np.stack([np.asarray(source.column(i)) for i in range(p)],axis=1),dtype=np.float64)
    if not np.isfinite(h).all() or not np.isfinite(g).all() or not np.allclose(h,h.T,rtol=0,atol=1e-10) or not np.allclose(g,g.T,rtol=0,atol=1e-10):raise ValueError('real symmetric integral source required')
    lib=kernel.lib;ptr=C.POINTER(C.c_double)
    lib.perc_complementary_build.argtypes=[C.c_int,C.c_int,ptr,ptr,C.c_double];lib.perc_complementary_build.restype=C.c_void_p
    lib.perc_complementary_size.argtypes=[C.c_void_p];lib.perc_complementary_size.restype=C.c_uint64
    lib.perc_complementary_data.argtypes=[C.c_void_p];lib.perc_complementary_data.restype=C.POINTER(Row)
    lib.perc_complementary_free.argtypes=[C.c_void_p];lib.perc_complementary_free.restype=None
    q=lib.perc_complementary_build(n,cut,h.ctypes.data_as(ptr),g.ctypes.data_as(ptr),float(source.constant))
    if not q:raise RuntimeError('native complementary build failed')
    try:
        data=lib.perc_complementary_data(q);rows=tuple((int(data[i].left),int(data[i].right),float(data[i].coefficient)) for i in range(lib.perc_complementary_size(q)))
    finally:lib.perc_complementary_free(q)
    return CutAlgebra(n,cut,rows)

@lru_cache(maxsize=128)
def _jw(n,p,create):
    eye=torch.eye(2,dtype=D);z=torch.diag(torch.tensor([1.,-1.],dtype=D));a=torch.tensor([[0.,1.],[0.,0.]],dtype=D)
    out=torch.ones(1,1,dtype=D)
    for i in range(n):out=torch.kron(out,z if i<p else (a.T.contiguous() if create else a) if i==p else eye)
    return out


def word_components(code,offset,n):
    word,path=decode(code);d=4**n;k=rank(code)
    if n>4:raise ValueError('local magnetic audit cap')
    out=torch.zeros(k+1,d,d,dtype=D)
    for s in product((-1,1),repeat=len(word)):
        j=m=0;v=1.;ops=torch.eye(d,dtype=D)
        for (p,create),J,mi in zip(word,path,s):
            if abs(m+mi)>J:v=0.;break
            v*=float(cg(j,1,J)[(m+j)//2,(mi+1)//2,(m+mi+J)//2]);j=J;m+=mi
            spin=mi if create else -mi
            if not create and mi==-1:v=-v
            ops=ops@_jw(2*n,2*(p-offset)+(spin==-1),create)
        if v:out[(m+k)//2]+=v*ops
    return out


def cut_products(algebra):
    """Yield left word and accumulated right complementary matrix components.

    This groups all integral-weighted P/Q/R terms before the root contraction.
    Only capped local block matrices; no global Hamiltonian allocation.
    """
    n,l=algebra.n,algebra.cut;r=n-l
    if max(l,r)>4:raise ValueError('local magnetic audit cap')
    left_parity=torch.diag(torch.tensor([(-1.)**i.bit_count() for i in range(4**l)],dtype=D));right_cache={}
    for a,rows in algebra.groups.items():
        L=word_components(a,0,l);k=rank(a)
        R=torch.zeros(k+1,4**r,4**r,dtype=D)
        for b,c in rows:
            if b not in right_cache:right_cache[b]=word_components(b,l,r)
            R+=c*right_cache[b]
        # Graded product: all right operators carry left parity if odd.
        if k%2:L=L@left_parity
        yield L,R


def dense_audit(algebra,max_dim=4096):
    d=4**algebra.n
    if d>max_dim:raise ValueError('global audit cap')
    H=torch.zeros(d,d,dtype=D)
    for L,R in cut_products(algebra):
        k=len(L)-1
        for i in range(k+1):H+=((-1.)**(k-i)/math.sqrt(k+1))*torch.kron(L[i].contiguous(),R[k-i].contiguous())
    return H

# Production-shaped reference path: irreducible word environments propagate
# through the existing native Wigner tree without local magnetic matrices.
from .native_wigner import NativeEnvironment,NativeSU2
from .reduced_engine import recouple9
from .spin_tree import leaves
from .active_space import project_active_space
from .direct_integrals import IntegralColumns

class WordEnvironment:
    def __init__(self,model,node,code,offset,length,parity):
        self.node=node;self.rank=rank(code);self.ids=set(leaves(node.tree));word,path=decode(code)
        eye=torch.eye(2,dtype=D);Z=torch.diag(torch.tensor([1.,-1.],dtype=D));a=torch.tensor([[0.,1.],[0.,0.]],dtype=D);coeff=[];ops=[]
        for s in product((-1,1),repeat=len(word)):
            if sum(s)!=self.rank:continue
            v=1.;j=m=0;w=[eye.clone() for _ in range(2*length)]
            for (p,create),J,mi in zip(word,path,s):
                if abs(m+mi)>J:v=0.;break
                v*=float(cg(j,1,J)[(m+j)//2,(mi+1)//2,(m+mi+J)//2]);j=J;m+=mi
                spin=mi if create else -mi
                if not create and mi==-1:v=-v
                idx=2*(p-offset)+int(spin==-1)
                for i in range(idx):w[i]=w[i]@Z
                w[idx]=w[idx]@(a.T if create else a)
            if not v:continue
            if parity:w=[b@Z for b in w]
            full=[torch.eye(4,dtype=D) for _ in model.sites]
            for p in range(length):full[model.order[offset+p]]=torch.kron(w[2*p].contiguous(),w[2*p+1].contiguous())
            coeff.append(v);ops.append(full)
        if not coeff:raise ValueError('empty coupled word')
        self.coeff=torch.tensor(coeff,dtype=D)
        self.env=NativeEnvironment(model,(self.coeff,tuple(torch.stack([v[i] for v in ops]) for i in range(len(model.sites)))),kernel=model.native_kernel)
    def reduced(self, *, execution=None, graph=None):
        if execution is not None:
            blocks = {k: v[..., self.rank] for k, v in self.env.upward(self.node).items()
                      if k[2] == self.rank}
            from ..resident import ReducedPlan
            plan = getattr(self, '_resident_reduced_plan', None)
            if plan is None or not plan.compatible(blocks, execution):
                plan = self._resident_reduced_plan = ReducedPlan(blocks, execution)
            return plan.reduce(self.coeff, blocks, graph=graph)
        out={}
        for k,v in self.env.upward(self.node).items():
            if k[2]==self.rank:out[k]=torch.einsum('t,tij->ij',self.coeff,v[...,self.rank])
        return out
    def seed(self,g):
        self.env.down.clear();out={}
        for k,v in self.env.upward(self.node).items():
            a=torch.zeros_like(v)
            if k in g:a[...,self.rank]=self.coeff[:,None,None]*g[k]
            out[k]=a
        self.env.down[id(self.node)]=out
    def invalidate(self,n):
        if set(leaves(n.tree))<=self.ids:self.env.invalidate(n)
        self.env.down.clear()

class ComplementaryEnvironment:
    """Exact scalar complementary operators at root; reduced word recursion
    and adjoint propagation at every internal node. No full magnetic state.

    Reference implementation: one cached environment per irreducible word.
    Integral coefficient table and word environments still need aggressive
    canonicalization/streaming for large active spaces.
    """
    def __init__(self,model,algebra,*,max_channels=4000,max_jobs=100000):
        self.model=model;self.algebra=algebra;self.kernel=model.native_kernel;self.max_jobs=max_jobs
        left=set(a for a,b,c in algebra.rows);right=set(b for a,b,c in algebra.rows)
        if len(left)+len(right)>max_channels:raise ValueError('complementary word channel cap')
        self.left={a:WordEnvironment(model,model.root.left,a,0,algebra.cut,rank(a)%2) for a in sorted(left)}
        self.right={b:WordEnvironment(model,model.root.right,b,algebra.cut,algebra.n-algebra.cut,False) for b in sorted(right)}
    @property
    def up_builds(self):return sum(w.env.up_builds for w in (*self.left.values(),*self.right.values()))
    @property
    def down_builds(self):return sum(w.env.down_builds for w in (*self.left.values(),*self.right.values()))
    def invalidate(self,n):
        for w in (*self.left.values(),*self.right.values()):w.invalidate(n)
    def tasks(self):
        L={k:w.reduced() for k,w in self.left.items()};R={k:w.reduced() for k,w in self.right.items()};B=self.model.root.blocks;j=self.model.target[1];tasks=[]
        # Coefficient-weighted right complementary environment per left word.
        for a,rows in self.algebra.groups.items():
            combined={}
            for b,c in rows:
                for key,v in R[b].items():combined[key]=combined.get(key,0)+c*v
            for lk,l in L[a].items():
                A,aa,k=lk
                for rk,r in combined.items():
                    BB,bb,k2=rk
                    if k!=k2:continue
                    for bra in B:
                        if bra[:2]!=(A,BB):continue
                        for ket in B:
                            if ket[:2]!=(aa,bb):continue
                            f=recouple9(aa[1],k,A[1],bb[1],k,BB[1],j,0,j)
                            if abs(f)>1e-15:tasks.append((a,lk,rk,bra,ket,l,r,f))
                            if len(tasks)>self.max_jobs:raise ValueError('complementary contraction job cap')
        return tasks,R
    def value(self):
        tasks,_=self.tasks();B=self.model.root.blocks;out=torch.zeros((),dtype=D)
        self.kernel.schedule([('ij,uv,iux,jvx->',(l,r,B[bra],B[ket]),out,f) for _,_,_,bra,ket,l,r,f in tasks])()
        return float(out)
    def local_action(self,n):
        tasks,R=self.tasks();B=self.model.root.blocks
        if n is self.model.root:
            x={k:torch.zeros_like(v) for k,v in B.items()};y={k:torch.zeros_like(v) for k,v in B.items()};jobs=[]
            for _,_,_,bra,ket,l,r,f in tasks:
                jobs.extend([('ij,uv,jvx->iux',(l,r,x[ket]),y[bra],.5*f),('ij,uv,iux->jvx',(l,r,x[bra]),y[ket],.5*f)])
            run=self.kernel.schedule(jobs)
            def mv(v):
                off=0
                for k,z in x.items():z.copy_(v[off:off+z.numel()].reshape(z.shape));off+=z.numel();y[k].zero_()
                run();return torch.cat([v.flatten() for v in y.values()])
            return mv
        isleft=set(leaves(n.tree))<=set(leaves(self.model.root.left.tree));jobs=[];seeds={}
        for a,lk,rk,bra,ket,l,r,f in tasks:
            key=lk if isleft else rk;out=seeds.setdefault(a,{})
            if key not in out:out[key]=torch.zeros_like(l if isleft else r)
            jobs.append(('uv,iux,jvx->ij',(r,B[bra],B[ket]),out[key],f) if isleft else ('ij,iux,jvx->uv',(l,B[bra],B[ket]),out[key],f))
        self.kernel.schedule(jobs)()
        if not isleft:
            tmp={}
            for a,rows in self.algebra.groups.items():
                for b,c in rows:
                    out=tmp.setdefault(b,{})
                    for key,v in seeds.get(a,{}).items():
                        if key in R[b]:out[key]=out.get(key,0)+c*v
            seeds=tmp
        ws=self.left if isleft else self.right;actions=[]
        for a,w in ws.items():
            if a in seeds:w.seed(seeds[a]);actions.append(w.env.local_action(n))
        return lambda v:sum((a(v) for a in actions),torch.zeros_like(v))

class ComplementarySU2(NativeSU2):
    """C++ coupled complementary algebra + native reduced tree sweeps.
    Integral source is exact (no density-factor approximation). Arbitrary
    orbital order handled by permuting integral columns before channel build.
    """
    def __init__(self,*args,max_channels=4000,max_jobs=100000,**kw):
        super().__init__(*args,**kw);self.max_channels=max_channels;self.max_jobs=max_jobs
    def prepare(self,op):
        if isinstance(op,IntegralColumns):
            if op.n!=len(self.sites) or any(not s.fermion or s.dim!=4 for s in self.sites):raise ValueError('spatial orbital source required')
            if self.order!=tuple(range(op.n)):op=project_active_space(op,2*op.n,self.order,()).source
            return complementary_cut(op,len(leaves(self.root.left.tree)),self.native_kernel)
        return super().prepare(op)
    def _contexts(self,H):
        if isinstance(H,CutAlgebra):return [ComplementaryEnvironment(self,H,max_channels=self.max_channels,max_jobs=self.max_jobs)]
        return super()._contexts(H)
    def expectation_prepared(self,H):
        if isinstance(H,CutAlgebra):
            norm=NativeEnvironment(self,self.identity,kernel=self.native_kernel).value()
            if norm<=1e-28:raise ValueError('zero norm')
            return self._contexts(H)[0].value()/norm
        return super().expectation_prepared(H)
    def two_node_step(self,child,hamiltonian,cap,**kwargs):
        from .implicit_fusion import implicit_two_node_step
        return implicit_two_node_step(self,child,hamiltonian,cap,**kwargs)


def adaptive_complementary_dmrg(source,positions,*,target,native_kernel,**kwargs):
    """Exact integral source, adaptive geometry/topology and observable audits."""
    from ..spinor import integral_source
    source = integral_source(source)
    from .reduced_engine import adaptive_reduced_dmrg
    from .spin_tree import orbital_site
    kwargs.pop('backend',None)
    return adaptive_reduced_dmrg(source,[orbital_site()]*source.n,positions,target=target,model_class=ComplementarySU2,backend='reduced',native_kernel=native_kernel,**kwargs)
