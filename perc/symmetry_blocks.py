"""Shared block contraction plans for spatial-orbital PERC charge tensors.

Plans compile charge-key joins and NumPy's numerical einsum paths. They never
assemble a Fock-space vector. Dense *local* adapters preserve ChargeMPS/MPO
compatibility. All contractions are complex-safe. CPU reference backend.
"""
from collections import defaultdict
from functools import lru_cache
import numpy as np

PHYSICAL = ((0,0),(1,0),(0,1),(1,1))
ZERO = (0,0)


@lru_cache(maxsize=1024)
def _path(expr, shapes):
    # zero-stride operands avoid allocating dummy numerical workspaces
    args = [np.broadcast_to(0., s) for s in shapes]
    return np.einsum_path(expr, *args, optimize="greedy")[0]


def contraction(expr, *args):
    return np.einsum(expr, *args,
                     optimize=_path(expr, tuple(a.shape for a in args)))


class Plan:
    """Compile sparse joins by logical index names; execute on block values."""
    def __init__(self, inputs, output, supports, expression):
        self.expression = expression
        self.steps = []
        # Join only matching index assignments; repeated labels enforce equality.
        partial = [({}, ())]
        for labels, keys in zip(inputs, supports):
            shared = tuple(x for x in labels if partial and x in partial[0][0])
            index = defaultdict(list)
            for key in keys:
                d = dict(zip(labels,key))
                if len(key) != len(labels):
                    raise ValueError("invalid block key")
                if any(d[x] != y for x,y in zip(labels,key)):
                    continue
                index[tuple(d[x] for x in shared)].append((key,d))
            partial = [(old|new, ks+(key,)) for old,ks in partial
                       for key,new in index[tuple(old[x] for x in shared)]]
        self.steps = [(tuple(d[x] for x in output), keys) for d,keys in partial]

    def __call__(self, *blocks):
        out = {}
        for target, keys in self.steps:
            val = contraction(self.expression, *(b[k] for b,k in zip(blocks,keys)))
            if target in out:
                out[target] += val
            else:
                out[target] = val
        return out


@lru_cache(maxsize=256)
def _plan(inputs, output, supports, expr):
    return Plan(inputs, output, supports, expr)


def join(inputs, output, expr, *blocks):
    return _plan(tuple(inputs),output,tuple(tuple(sorted(b)) for b in blocks),expr)(*blocks)


def groups(charges):
    out = defaultdict(list)
    for i,q in enumerate(charges):
        out[tuple(map(int,q))].append(i)
    return {q:np.asarray(ids) for q,ids in out.items()}


def state_blocks(a, left, right):
    out = {}; rg=groups(right)
    for l,ii in groups(left).items():
        for p,q in enumerate(PHYSICAL):
            r = tuple(x+y for x,y in zip(l,q))
            jj = rg.get(r)
            if jj is not None:
                out[l,p,r] = a[:,p,:][np.ix_(ii,jj)].copy()
    return out


def operator_blocks(w, left, right):
    out={}; rg=groups(right)
    for l,ii in groups(left).items():
        for p,x in enumerate(PHYSICAL):
            for s,y in enumerate(PHYSICAL):
                r=tuple(a+b-c for a,b,c in zip(l,x,y))
                jj=rg.get(r)
                if jj is not None:
                    block=w[:,:,p,s][np.ix_(ii,jj)]
                    if np.any(block):
                        out[l,r,p,s]=block.copy()
    return out


def left_step(env, bra, w, ket):
    return join(("wab","apc","wxpq","bqd"),"xcd",
                "wab,ac,wx,bd->xcd",env,
                {k:v.conj() for k,v in bra.items()},w,ket)


def right_step(env, bra, w, ket):
    return join(("xcd","apc","wxpq","bqd"),"wab",
                "xcd,ac,wx,bd->wab",env,
                {k:v.conj() for k,v in bra.items()},w,ket)


def unit(charge=ZERO):
    return {(ZERO,charge,charge):np.ones((1,1,1))}


class SweepCache:
    """Incremental complementary environments; owned by one sweep/state."""
    def __init__(self, mpo, state, compiled=None):
        self.w=compiled.blocks if compiled is not None else [operator_blocks(w,l,r) for w,l,r in
                zip(mpo.cores,mpo.charges,mpo.charges[1:])]
        self.a=[state_blocks(a,l,r) for a,l,r in
                zip(state.tensors,state.charges,state.charges[1:])]
        self.n=len(self.a); self.sector=state.sector
        self.left={0:unit()}; self.right={self.n:unit(self.sector)}
        self.builds=0

    def prefix(self,i):
        if i not in self.left:
            j=max(k for k in self.left if k<i)
            for k in range(j,i):
                self.left[k+1]=left_step(self.left[k],self.a[k],self.w[k],self.a[k])
                self.builds+=1
        return self.left[i]

    def suffix(self,i):
        if i not in self.right:
            j=min(k for k in self.right if k>i)
            for k in range(j-1,i-1,-1):
                self.right[k]=right_step(self.right[k+1],self.a[k],self.w[k],self.a[k])
                self.builds+=1
        return self.right[i]

    def update_pair(self,i,state):
        for j in (i,i+1):
            self.a[j]=state_blocks(state.tensors[j],state.charges[j],state.charges[j+1])
        self.left={k:v for k,v in self.left.items() if k<=i}
        self.right={k:v for k,v in self.right.items() if k>=i+2}


class TwoSiteAction:
    """Compile four charge-compatible stages for the allowed local vector."""
    def __init__(self, ql, qr, left, right, w, z, dtype):
        self.gl=groups(ql); self.gr=groups(qr); self.dtype=np.dtype(dtype)
        self.blocks={}; self.slices={}; pos=0
        for a,ii in self.gl.items():
            for p,x in enumerate(PHYSICAL):
                for q,y in enumerate(PHYSICAL):
                    c=tuple(i+j+k for i,j,k in zip(a,x,y))
                    if c in self.gr:
                        shape=(len(ii),len(self.gr[c]))
                        key=(a,p,q,c); self.blocks[key]=np.zeros(shape,dtype=dtype)
                        self.slices[key]=slice(pos,pos+np.prod(shape)); pos+=np.prod(shape)
        self.size=int(pos); self.shape=(len(ql),4,4,len(qr))
        self.values=(right,z,w,left)
        supports=tuple(self.blocks)
        specs=[(("yij","bqsj"),"ybqsi","yij,bj->ybi",right),
               (("xyrs","ybqsi"),"xbqri","xy,ybi->xbi",z),
               (("wxpq","xbqri"),"wbpri","wx,xbi->wbi",w),
               (("wab","wbpri"),"apri","wab,wbi->ai",left)]
        self.plans=[]
        for labels,out,expr,b in specs:
            plan=_plan(labels,out,(tuple(sorted(b)),tuple(sorted(supports))),expr)
            self.plans.append(plan)
            supports=tuple(sorted({k for k,_ in plan.steps}))

    def pack(self,theta):
        v=np.empty(self.size,dtype=self.dtype)
        for (a,p,q,c),sl in self.slices.items():
            v[sl]=theta[:,p,q,:][np.ix_(self.gl[a],self.gr[c])].ravel()
        return v

    def unpack(self,v):
        theta=np.zeros(self.shape,dtype=self.dtype)
        for (a,p,q,c),sl in self.slices.items():
            theta[:,p,q,:][np.ix_(self.gl[a],self.gr[c])]=v[sl].reshape(self.blocks[a,p,q,c].shape)
        return theta

    def __call__(self,v):
        out={k:v[s].reshape(self.blocks[k].shape) for k,s in self.slices.items()}
        for plan, value in zip(self.plans,self.values):
            out=plan(value,out)
        result=np.zeros(self.size,dtype=self.dtype)
        for k,s in self.slices.items():
            if k in out:result[s]=out[k].ravel()
        return result


def sector_svd(matrix,row_charges,col_charges):
    """All independent Schmidt channels, globally sorted across charge blocks."""
    cols=groups(col_charges); pieces=[]
    for q,ii in groups(row_charges).items():
        jj=cols.get(q)
        if jj is None:continue
        u,s,vh=np.linalg.svd(matrix[np.ix_(ii,jj)],full_matrices=False)
        pieces.extend((float(val),np.asarray(q),ii,jj,u[:,k],vh[k])
                      for k,val in enumerate(s))
    return sorted(pieces,key=lambda x:x[0],reverse=True)


def state_overlap(bra,ket):
    if len(bra.tensors)!=len(ket.tensors):raise ValueError("incompatible lengths")
    if bra.sector!=ket.sector:return 0.
    env={(ZERO,ZERO):np.ones((1,1))}
    for i,(x,y) in enumerate(zip(bra.tensors,ket.tensors)):
        a=state_blocks(x,bra.charges[i],bra.charges[i+1])
        b=state_blocks(y,ket.charges[i],ket.charges[i+1])
        env=join(("ab","apc","bpd"),"cd","ab,ac,bd->cd",
                 env,{k:v.conj() for k,v in a.items()},b)
    return env.get((bra.sector,ket.sector),np.zeros((1,1))).item()


class CompiledMPO:
    """Immutable numerical operator snapshot shared across Ritz/response calls."""
    def __init__(self,mpo):
        self.n=mpo.n
        self.charges=tuple(q.copy() for q in mpo.charges)
        self.blocks=tuple(operator_blocks(w,l,r) for w,l,r in
                          zip(mpo.cores,self.charges,self.charges[1:]))
        self.dtype=np.result_type(*mpo.cores)

    def element(self,bra,ket):
        if len(bra.tensors)!=self.n or len(ket.tensors)!=self.n:
            raise ValueError("incompatible lengths")
        if bra.sector!=ket.sector:return 0.
        env=unit()
        for i,op in enumerate(self.blocks):
            a=state_blocks(bra.tensors[i],bra.charges[i],bra.charges[i+1])
            b=state_blocks(ket.tensors[i],ket.charges[i],ket.charges[i+1])
            env=left_step(env,a,op,b)
        return env.get((ZERO,bra.sector,ket.sector),np.zeros((1,1,1))).item()

    def apply(self,state,max_elements):
        """Charge-block MPO x MPS; return local compatibility arrays and labels."""
        if len(state.tensors)!=self.n:raise ValueError("incompatible lengths")
        labels=[(x[:,None,:]+y[None,:,:]).reshape(-1,2)
                for x,y in zip(self.charges,state.charges)]
        if sum(len(l)*4*len(r) for l,r in zip(labels,labels[1:]))>max_elements:
            raise ValueError("MPO-MPS allocation cap exceeded")
        tensors=[]
        for i,op in enumerate(self.blocks):
            lb,rb=groups(self.charges[i]),groups(self.charges[i+1])
            ls,rs=groups(state.charges[i]),groups(state.charges[i+1])
            a=state_blocks(state.tensors[i],state.charges[i],state.charges[i+1])
            out=np.zeros((len(labels[i]),4,len(labels[i+1])),
                         dtype=np.result_type(self.dtype,state.tensors[i]))
            for (w,x,p,q),(v) in op.items():
                for (b,s,d),u in a.items():
                    if q!=s:continue
                    ii=(lb[w][:,None]*len(state.charges[i])+ls[b]).ravel()
                    jj=(rb[x][:,None]*len(state.charges[i+1])+rs[d]).ravel()
                    value=contraction("wx,bd->wbxd",v,u).reshape(len(ii),len(jj))
                    out[:,p,:][np.ix_(ii,jj)]+=value
            tensors.append(out)
        return tensors,labels


def matrix_element(bra,mpo,ket):
    return CompiledMPO(mpo).element(bra,ket)


@lru_cache(maxsize=256)
def fusion_recoupling(j1,j2,j3,total):
    """Reduced F move, doubled spin labels, Condon–Shortley CG convention.

    Returns source/target intermediate-spin lists and real recoupling matrix
    F[b,a] mapping ((j1,j2)a,j3)total to (j1,(j2,j3)b)total.
    No magnetic-index tensor is expanded.
    """
    from sympy import Rational
    from sympy.physics.wigner import wigner_6j
    if any(not isinstance(j,int) or j<0 for j in (j1,j2,j3,total)):
        raise ValueError("doubled spins must be nonnegative integers")
    def f(a,b):return range(abs(a-b),a+b+1,2)
    aa=tuple(a for a in f(j1,j2) if total in f(a,j3))
    bb=tuple(b for b in f(j2,j3) if total in f(j1,b))
    phase=(-1)**((j1+j2+j3+total)//2)
    r=lambda x:Rational(x,2)
    F=np.array([[phase*np.sqrt((a+1)*(b+1))*float(wigner_6j(
                  r(j1),r(j2),r(a),r(j3),r(total),r(b)))
                  for a in aa] for b in bb]).reshape(len(bb),len(aa))
    F.setflags(write=False)
    return aa,bb,F


def recouple_reduced(blocks,j1,j2,j3,total):
    """Recouple equal external multiplicity shapes; no magnetic expansion."""
    aa,bb,F=fusion_recoupling(j1,j2,j3,total)
    if set(blocks)!=set(aa):raise ValueError("incomplete fusion channel")
    values=np.stack([blocks[a] for a in aa])
    return dict(zip(bb,np.tensordot(F,values,axes=(1,0))))
