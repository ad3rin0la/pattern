"""C++17/CBLAS reduced Wigner schedule executor, real CPU FP64.

Opt-einsum chooses binary contraction paths once. C++ executes an entire
node's Wigner schedule (including both local action adjoints) per call.
No implicit compilation. No global operator or local dense H is formed.
"""
from pathlib import Path
import ctypes as C
import subprocess
import torch
import opt_einsum as oe


def build_wigner(output,compiler='c++'):
    output=Path(output).resolve()
    subprocess.run([compiler,'-O3','-std=c++17','-shared','-fPIC',str(Path(__file__).with_name('wigner_kernels.cpp')),'-lblas','-o',str(output)],check=True)
    return output

class Job(C.Structure):
    _fields_=[('plan',C.c_void_p),('ptr',C.c_void_p*6),('out',C.c_void_p),('factor',C.c_double)]

class NativeWigner:
    def __init__(self,path):
        self.lib=C.CDLL(str(Path(path).resolve()));self.plans={};self.calls=0;self.jobs=0
        self.lib.perc_plan_new.argtypes=[C.c_int];self.lib.perc_plan_new.restype=C.c_void_p
        self.lib.perc_plan_free.argtypes=[C.c_void_p];self.lib.perc_plan_free.restype=None
        self.lib.perc_plan_step.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_char_p,C.c_char_p,C.c_char_p,C.POINTER(C.c_int64)];self.lib.perc_plan_step.restype=C.c_int
        self.lib.perc_wigner_run.argtypes=[C.POINTER(Job),C.c_int64];self.lib.perc_wigner_run.restype=C.c_int
    def __deepcopy__(self,memo):return self
    def __del__(self):
        for p in getattr(self,'plans',{}).values():self.lib.perc_plan_free(p)
    def run_jobs(self,jobs):
        if self.lib.perc_wigner_run(jobs,len(jobs)):raise RuntimeError("native Wigner contraction failed")
    def plan(self,eq,shapes):
        key=eq,shapes
        if key in self.plans:return self.plans[key]
        labels=eq.split('->')[0].split(',');dims=(C.c_int64*256)()
        for s,sh in zip(labels,shapes):
            if len(s)!=len(sh) or len(set(s))!=len(s):raise ValueError('invalid native labels')
            for a,n in zip(s,sh):
                if dims[ord(a)] not in (0,n):raise ValueError('native dimension mismatch')
                dims[ord(a)]=n
        expr=oe.contract_expression(eq,*shapes,optimize='greedy');p=self.lib.perc_plan_new(len(shapes))
        if not p:raise ValueError('native contraction input cap')
        ids=list(range(len(shapes)))
        try:
            for pos,_,sub,_,_ in expr.contraction_list:
                if len(pos)!=2:raise ValueError('native engine requires binary contractions')
                a,b=[ids[i] for i in pos];x,y=sub.split('->')[0].split(',');o=sub.split('->')[1]
                if self.lib.perc_plan_step(p,a,b,x.encode(),y.encode(),o.encode(),dims):raise ValueError('native contraction workspace cap')
                for i in sorted(pos,reverse=True):ids.pop(i)
                # IDs of intermediates follow their creation order.
                # Number of removed active operands equals completed steps.
                ids.append(2*len(shapes)-len(ids)-2)
        except Exception:
            self.lib.perc_plan_free(p);raise
        self.plans[key]=p;return p
    def schedule(self,tasks):
        """(equation, operands, output, scale); outputs accumulated in place.

        Buffers remain alive for schedule lifetime. Inputs can be changed in
        place between applications (e.g. local Lanczos coordinates).
        """
        refs=[];rows=[]
        for eq,xs,out,f in tasks:
            if any(x.device.type!='cpu' or x.dtype!=torch.float64 or x.requires_grad for x in (*xs,out)) or not out.is_contiguous():raise ValueError('native CPU FP64 no-grad contiguous outputs required')
            labels,output=eq.split('->');dims={a:d for labels_i,x in zip(labels.split(','),xs) for a,d in zip(labels_i,x.shape)}
            if tuple(out.shape)!=tuple(dims[a] for a in output):raise ValueError('native output shape mismatch')
            xs=tuple(x.contiguous() for x in xs);refs.extend((*xs,out));p=self.plan(eq,tuple(tuple(x.shape) for x in xs));ptr=(C.c_void_p*6)(*[x.data_ptr() for x in xs]);rows.append(Job(p,ptr,out.data_ptr(),f))
        jobs=(Job*len(rows))(*rows)
        def run():
            _=refs
            self.run_jobs(jobs)
            self.calls+=1;self.jobs+=len(jobs)
        return run

from .compiled_wigner import Environment,CompiledSU2,PreparedSum
from .su2_dmrg import _MPO,D
from .reduced_engine import decompose_operator,reorder_mpo
from dataclasses import dataclass

@dataclass(frozen=True)
class DensitySquare:
    """Unsquared one-body MPO. Paired virtual indices only at leaf recursion."""
    mpo:object
    scale:float=.5

class NativeEnvironment(Environment):
    def __init__(self,model,prepared,*,kernel):
        self.kernel=kernel;self.square=prepared if isinstance(prepared,DensitySquare) else None
        super().__init__(model,prepared.mpo if self.square else prepared,device='cpu')
    def _leaf_value(self,n):
        b=n.leaf;o=self.ops[n.tree]
        if self.square:
            # Contract both density operators on this physical site only; the
            # resulting local pair-channel block is never retained as an MPO.
            l,r,d,_=o.shape
            if l*l*r*r*d*d>self.model.local_elements:raise ValueError('local density recursion workspace cap')
            o=torch.einsum('abpq,cdqs->acbdps',o,o).reshape(l*l,r*r,d,d)
            if n.tree==self.model.order[0]:o=o*self.square.scale
        if self.mpo:
            x=torch.einsum('pa,ltpq,qb->ltab',b,o,b)
            return {k:z.reshape(o.shape[0],o.shape[1],*z.shape[1:]) for k,z in decompose_operator(x.flatten(0,1),n.sectors).items()}
        return decompose_operator(torch.einsum('pa,tpq,qb->tab',b,o,b),n.sectors)
    @staticmethod
    def _output(eq,xs):
        labels,o=eq.split('->');dims={a:d for s,x in zip(labels.split(','),xs) for a,d in zip(s,x.shape)}
        return torch.zeros(tuple(dims[a] for a in o),dtype=D)
    def upward(self,n):
        key=id(n)
        if key in self.up:return self.up[key]
        if n.leaf is not None:v=self._leaf_value(n)
        else:
            L,R=self.upward(n.left),self.upward(n.right)
            if hasattr(n,'_implicit_layout'):
                from .implicit_fusion import implicit_upward
                v=implicit_upward(self,n,L,R);self.up[key]=v;self.up_builds+=1;return v
            B=self._blocks(n);v={};jobs=[];eq=self.eq+'->'+self.outlabels
            for t in self._tasks(n,L,R):
                xs=(L[t.left],R[t.right],B[t.bra],B[t.ket],t.coupling)
                if t.out not in v:v[t.out]=self._output(eq,xs)
                jobs.append((eq,xs,v[t.out],t.factor))
            self.kernel.schedule(jobs)()
        self.up[key]=v;self.up_builds+=1;return v
    def _job(self,t,args,g,axis,out):
        labels=[v for i,v in enumerate(self.labels) if i!=axis];xs=tuple(v for i,v in enumerate(args) if i!=axis)+(g,)
        eq=','.join([*labels,self.outlabels])+'->'+self.labels[axis]
        return eq,xs,out,t.factor
    def downward(self,n):
        key=id(n)
        if key in self.down:return self.down[key]
        if n.parent is None:v=self._root_down()
        else:
            p=n.parent;L,R=self.upward(p.left),self.upward(p.right);E=self.downward(p);B=self._blocks(p);axis=0 if n is p.left else 1;v={};jobs=[]
            for t in self._tasks(p,L,R):
                if t.out not in E:continue
                k=t.left if axis==0 else t.right;ref=(L if axis==0 else R)[k]
                if k not in v:v[k]=torch.zeros_like(ref,memory_format=torch.contiguous_format)
                jobs.append(self._job(t,[L[t.left],R[t.right],B[t.bra],B[t.ket],t.coupling],E[t.out],axis,v[k]))
            self.kernel.schedule(jobs)()
        self.down[key]=v;self.down_builds+=1;return v
    def local_action(self,n):
        L,R=self.upward(n.left),self.upward(n.right);E=self.downward(n);tasks=self._tasks(n,L,R)
        a={k:torch.zeros_like(v,memory_format=torch.contiguous_format) for k,v in n.blocks.items()};y={k:torch.zeros_like(v) for k,v in a.items()};jobs=[]
        for t in tasks:
            if t.out not in E:continue
            args=[L[t.left],R[t.right],a[t.bra],a[t.ket],t.coupling]
            for axis,k in ((2,t.bra),(3,t.ket)):
                eq,xs,o,f=self._job(t,args,E[t.out],axis,y[k]);jobs.append((eq,xs,o,.5*f))
        run=self.kernel.schedule(jobs)
        def mv(vec):
            off=0
            for k,x in a.items():x.copy_(vec[off:off+x.numel()].reshape(x.shape));y[k].zero_();off+=x.numel()
            run();return torch.cat([v.flatten() for v in y.values()])
        return mv

class NativeSU2(CompiledSU2):
    """C++ numerical Wigner schedule backend, inherited adaptive tree driver."""
    def __init__(self,*args,native_kernel,**kwargs):
        if kwargs.get('contraction_device','cpu')!='cpu':raise ValueError('native Wigner CPU only')
        super().__init__(*args,**kwargs);self.native_kernel=native_kernel
    def prepare(self,op):
        if isinstance(op,DensitySquare):
            # Reorder the UNSQUARED density channel before local multiplication.
            return DensitySquare(super().prepare(op.mpo),op.scale)
        if hasattr(op,'build_recursive'):
            parts,rep=op.build_recursive();self.integral_report=rep
            return PreparedSum(tuple(self.prepare(x) for x in parts))
        return super().prepare(op)
    def _contexts(self,H):
        items=H.items if isinstance(H,PreparedSum) else (H,);ctx=[]
        for x in items:
            if isinstance(x,(_MPO,DensitySquare)):ctx.append(NativeEnvironment(self,x,kernel=self.native_kernel))
            else:ctx.extend(NativeEnvironment(self,(c,w),kernel=self.native_kernel) for c,w in self._chunks(x))
        return ctx
    def expectation_prepared(self,H):
        if isinstance(H,PreparedSum) and any(isinstance(x,DensitySquare) for x in H.items):
            norm=NativeEnvironment(self,self.identity,kernel=self.native_kernel).value()
            if norm<=1e-28:raise ValueError('zero norm')
            return sum(e.value() for e in self._contexts(H))/norm
        return super().expectation_prepared(H)
    @torch.no_grad()
    def sweep(self,hamiltonian,sweeps=6,tolerance=1e-9):
        if sweeps<1:raise ValueError('positive sweeps required')
        H=self.prepare(hamiltonian);ctx=self._contexts(H);norm=NativeEnvironment(self,self.identity,kernel=self.native_kernel);self.converged=False
        for _ in range(sweeps):
            for n in (*self.nodes,*reversed(self.nodes)):self._solve(n,ctx,norm,tolerance/10)
            e=sum(v.value() for v in ctx)/norm.value();self.history.append(e)
            if len(self.history)>1 and abs(e-self.history[-2])<=tolerance:self.converged=True;break
        self.plan_stats.append(dict(upward=sum(e.up_builds for e in [*ctx,norm]),downward=sum(e.down_builds for e in [*ctx,norm]),native_calls=self.native_kernel.calls,native_jobs=self.native_kernel.jobs,native_plans=len(self.native_kernel.plans)))
        return self.history[-1]
    @torch.no_grad()
    def optimize_node(self,n,H,tol=1e-10):
        self._solve(n,self._contexts(H),NativeEnvironment(self,self.identity,kernel=self.native_kernel),tol)

    def two_node_step(self,child,hamiltonian,cap,**kwargs):
        from .implicit_fusion import implicit_two_node_step
        return implicit_two_node_step(self,child,hamiltonian,cap,**kwargs)


def adaptive_native_dmrg(hamiltonian,sites,positions,*,native_kernel,**kwargs):
    """Native C++ tree solve with the existing audited topology/rank driver."""
    from .reduced_engine import adaptive_reduced_dmrg
    kwargs.pop('backend',None)
    return adaptive_reduced_dmrg(hamiltonian,sites,positions,model_class=NativeSU2,backend='reduced',native_kernel=native_kernel,**kwargs)


def molecular_native_dmrg(terms,occupations,positions,*,twoS,native_kernel,observables=None,**kwargs):
    from ..spinor import molecular_input
    terms = molecular_input(terms, occupations, positions)
    from .su2_dmrg import group_spinorbital_terms
    from .spin_tree import orbital_site
    if len(occupations)%2 or any(v not in (0,1) for v in occupations):raise ValueError('invalid occupations')
    n=len(occupations)//2;na=sum(occupations[::2]);nb=sum(occupations[1::2]);obs=None if observables is None else {k:group_spinorbital_terms(v) for k,v in observables.items()}
    if kwargs.get('pair_observables') is not None:kwargs['pair_observables']={k:group_spinorbital_terms(v) for k,v in kwargs['pair_observables'].items()}
    h=terms if hasattr(terms,'build_recursive') else group_spinorbital_terms(terms)
    return adaptive_native_dmrg(h,[orbital_site()]*n,positions,target=(na+nb,twoS,na-nb),observables=obs,native_kernel=native_kernel,**kwargs)
