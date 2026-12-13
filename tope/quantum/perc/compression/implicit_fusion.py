"""Implicit two-node fusion update for native reduced tree DMRG.

Temporary fusion maps are represented by row intervals, not identity tensors.
Only the fused parent variational blocks are allocated. Reduced environments
for the child are assembled from the two input environments using CG/9j
recoupling and scatter into those row intervals. The split uses per-sector
SVD followed by an independent physical audit; no claim of global optimality.
"""
import copy,math
import torch
from .su2_dmrg import _fusions,D
from .spin_tree import cg
from .reduced_engine import recouple9


def implicit_upward(env,node,L,R):
    out={};jobs=[];pending=[];layout=node._implicit_layout
    by={}
    for a,b,k,ma,mb,off in layout:by.setdefault((a,b),[]).append((k,ma,mb,off))
    eq='ltijq,truvs,qsk->lriujvk' if env.mpo else 'tijq,tuvr,qrs->tiujvs'
    for (A,a,k),l in L.items():
        for (B,b,q),r in R.items():
            for C,ma,mb,i in by.get((A,B),()):
                for c,na,nb,j in by.get((a,b),()):
                    for m in range(abs(k-q),k+q+1,2):
                        if not abs(c[1]-m)<=C[1]<=c[1]+m or (c[1]+m+C[1])%2:continue
                        f=recouple9(a[1],k,A[1],b[1],q,B[1],c[1],m,C[1])
                        if abs(f)<1e-15:continue
                        g=cg(k,q,m);xs=(l,r,g);z=env._output(eq,xs);key=C,c,m
                        prefix=z.shape[:2] if env.mpo else z.shape[:1]
                        if key not in out:
                            shape=(*prefix,node.sectors[C],node.sectors[c],m+1)
                            if math.prod(shape)>env.model.local_elements:raise ValueError('implicit fusion environment cap')
                            out[key]=torch.zeros(shape,dtype=D)
                        jobs.append((eq,xs,z,f));pending.append((key,z.reshape(*prefix,ma*mb,na*nb,m+1),i,j,ma*mb,na*nb))
    env.kernel.schedule(jobs)()
    for key,z,i,j,ma,na in pending:out[key][...,i:i+ma,j:j+na,:]+=z
    return out


def expand_implicit(model,child):
    if child.parent is None or child.leaf is not None:raise ValueError('internal nonroot edge required')
    p=child.parent;side=0 if p.left is child else 1;d={};layout=[]
    for a,b,k,ma,mb in _fusions(child.left.sectors,child.right.sectors):
        off=d.get(k,0);d[k]=off+ma*mb;layout.append((a,b,k,ma,mb,off))
    L=d if side==0 else p.left.sectors;R=d if side==1 else p.right.sectors
    allowed=[(a,b,k,ma,mb) for a,b,k,ma,mb in _fusions(L,R) if k in p.sectors]
    active={z[side] for z in allowed};d={k:m for k,m in d.items() if k in active};layout=[z for z in layout if z[2] in d]
    if sum(ma*mb*p.sectors[k] for a,b,k,ma,mb in allowed)>model.local_limit:raise ValueError('implicit fused local dimension exceeds configured cap')
    old=child.blocks;new={}
    for a,b,k,ma,mb in allowed:
        v=p.blocks.get((a,b,k));shape=(ma,mb,p.sectors[k]);t=torch.zeros(shape,dtype=D)
        if v is not None:
            ch=(a,b)[side]
            for A,B,C,na,nb,off in layout:
                if C!=ch or (A,B,C) not in old:continue
                X=old[A,B,C].reshape(na*nb,-1)
                if side==0:t[off:off+na*nb]=torch.einsum('ia,abc->ibc',X,v)
                else:t[:,off:off+na*nb]=torch.einsum('jb,abc->ajc',X,v)
        new[a,b,k]=t
    child.sectors=d;child.blocks={};child._implicit_layout=layout;p.blocks=new
    return p,side,sum(ma*mb*d[k] for a,b,k,ma,mb,off in layout)


def split_implicit(model,child,side,cap=None):
    p=child.parent;layout=child._implicit_layout;d=dict(child.sectors);new={};bases={}
    for k,m in d.items():
        blocks=[v.movedim(side,0).reshape(m,-1) for key,v in p.blocks.items() if key[side]==k]
        if not blocks:continue
        u,s,_=torch.linalg.svd(torch.cat(blocks,1),full_matrices=False)
        # Keep all SVD directions when no cap is imposed (exact up to roundoff).
        r=len(s) if cap is None else min(cap,len(s));bases[k]=u[:,:r].contiguous();child.sectors[k]=r
    for a,b,k,ma,mb,off in layout:
        if k in bases:new[a,b,k]=bases[k][off:off+ma*mb].reshape(ma,mb,-1).clone()
    child.blocks=new;del child._implicit_layout
    for key,v in list(p.blocks.items()):
        U=bases[key[side]];p.blocks[key]=torch.einsum('ak,abc->kbc',U,v) if side==0 else torch.einsum('bk,abc->akc',U,v)
    return model


def _expect_native(model,op):
    from .native_wigner import NativeEnvironment
    norm=NativeEnvironment(model,model.identity,kernel=model.native_kernel).value()
    if norm<=1e-28:raise ValueError('zero fused state norm')
    return sum(e.value() for e in model._contexts(model.prepare(op)))/norm

@torch.no_grad()
def implicit_two_node_step(model,tree,hamiltonian,cap,*,observables=None,tolerances=None,energy_tol=1e-7):
    obs={} if observables is None else dict(observables);tol={} if tolerances is None else dict(tolerances)
    if cap<1 or set(obs)!=set(tol) or 'energy' in obs or any(not math.isfinite(v) or v<0 for v in (energy_tol,*tol.values())):raise ValueError('invalid two-node controls')
    out=copy.deepcopy(model);ch=next(n for n in out.nodes if n.tree==tree);p,side,saved=expand_implicit(out,ch)
    out.optimize_node(p,out.prepare(hamiltonian))
    ref={'energy':_expect_native(out,hamiltonian),**{k:_expect_native(out,o) for k,o in obs.items()}}
    exact=copy.deepcopy(out);split_implicit(exact,next(n for n in exact.nodes if n.tree==tree),side)
    if abs(exact.expectation(hamiltonian)-ref['energy'])>1e-8:raise RuntimeError('implicit fusion split energy audit failed')
    split_implicit(out,ch,side,cap);values={'energy':out.expectation(hamiltonian),**{k:out.expectation(o) for k,o in obs.items()}}
    err={k:abs(v-ref[k]) for k,v in values.items()};ok=err['energy']<=energy_tol+1e-12 and all(err[k]<=tol[k]+1e-12 for k in obs)
    return (out if ok else exact),dict(accepted=ok,errors=err,reference=ref,values=values,avoided_identity_elements=saved)
