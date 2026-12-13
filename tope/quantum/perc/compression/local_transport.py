"""Local SU(2) recoupling and graded sibling swaps without dense states."""
import copy
import torch
from .su2_dmrg import _Node,_fusions,D,_prepare,ProductTerm
from .reduced_engine import rotate_right,recouple6
from .spin_tree import leaves

def _node(root,path):
    for k in path:root=root.left if k==0 else root.right
    return root

def _rebuild(m):
    nodes=[]
    def visit(n):
        if n.leaf is not None:return n.tree
        n.tree=(visit(n.left),visit(n.right));nodes.append(n);return n.tree
    m.tree=visit(m.root);m.nodes=nodes;m.order=leaves(m.tree)
    m.identity=_prepare([ProductTerm(1.,tuple(torch.eye(s.dim,dtype=D) for s in m.sites))],m.sites,m.order)
    return m

def _left(m,path):
    p=_node(m.root,path);old=p.right
    if old.leaf is not None:raise ValueError("right child must be internal")
    A,B,C=p.left,old.left,old.right;layout=[];d={}
    for a,b,x,ma,mb in _fusions(A.sectors,B.sectors):
        if not any(k in p.sectors for _,_,k,_,_ in _fusions({x:1},C.sectors)):continue
        off=d.get(x,0);d[x]=off+ma*mb;layout.append((a,b,x,ma,mb,off))
    work=sum(ma*mb*d[x] for a,b,x,ma,mb,_ in layout)
    work+=sum(d[x]*mc*mj for x in d for c,mc in C.sectors.items() for J,mj in p.sectors.items() if J[0]==x[0]+c[0] and abs(x[1]-c[1])<=J[1]<=x[1]+c[1] and (x[1]+c[1]+J[1])%2==0)
    if work>m.local_elements:raise ValueError("local recoupling cap exceeded")
    left=_Node((A.tree,B.tree),d,{},A,B,p);A.parent=B.parent=left;C.parent=p
    new={}
    for a,b,x,ma,mb,off in layout:
        T=torch.zeros(ma*mb,d[x],dtype=D);T[:,off:off+ma*mb]=torch.eye(ma*mb,dtype=D);left.blocks[a,b,x]=T.reshape(ma,mb,-1)
        for c,mc in C.sectors.items():
            for J,mJ in p.sectors.items():
                if J[0]!=x[0]+c[0] or not abs(x[1]-c[1])<=J[1]<=x[1]+c[1] or (x[1]+c[1]+J[1])%2:continue
                z=torch.zeros(ma,mb,mc,mJ,dtype=D)
                for (bb,cc,y),u in old.blocks.items():
                    if (bb,cc)!=(b,c) or (a,y,J) not in p.blocks:continue
                    z+=recouple6(a[1],b[1],c[1],J[1],x[1],y[1])*torch.einsum('ayj,bcy->abcj',p.blocks[a,y,J],u)
                key=x,c,J
                if key not in new:new[key]=torch.zeros(d[x],mc,mJ,dtype=D)
                new[key][off:off+ma*mb]=z.reshape(ma*mb,mc,mJ)
    p.left=left;p.right=C;p.blocks=new
    return _rebuild(m)

def _swap(m,path):
    p=_node(m.root,path)
    # Only leaf siblings, so graded parity is unambiguous.
    if p.left.leaf is None or p.right.leaf is None:raise ValueError("leaf sibling swap required")
    fermion=m.sites[p.left.tree].fermion and m.sites[p.right.tree].fermion
    p.blocks={(b,a,J):u.transpose(0,1).contiguous()*((-1)**((a[1]+b[1]-J[1])//2+(a[0]*b[0] if fermion else 0))) for (a,b,J),u in p.blocks.items()}
    p.left,p.right=p.right,p.left
    return _rebuild(m)

def _normalize_path(t,path=()):
    """Return right-comb and sequence of right rotations at paths."""
    if isinstance(t,int):return t,[]
    moves=[]
    while not isinstance(t[0],int):
        t=(t[0][0],(t[0][1],t[1]));moves.append(path)
    r,steps=_normalize_path(t[1],path+(1,))
    return (t[0],r),moves+steps

@torch.no_grad()
def local_transport(model,tree,*,max_moves=1000,max_multiplicity=128):
    """Exact bounded local transport via recoupling and adjacent graded swaps.

    No global Hilbert-space reconstruction. No truncation or fidelity claim
    after rank reduction. Return base native SU2TreeDMRG to avoid stale
    backend caches; rebuild backend plans explicitly before further solving.
    """
    from .su2_dmrg import SU2TreeDMRG
    if sorted(leaves(tree))!=list(range(len(model.sites))) or max_moves<1 or max_multiplicity<1:raise ValueError("invalid target tree or limits")
    out=SU2TreeDMRG(model.sites,model.tree,model.target,model.cap,local_limit=model.local_limit,local_elements=model.local_elements,batch=model.batch)
    out.root=copy.deepcopy(model.root);_rebuild(out)
    before=float(out._norm())
    moves=0
    def check(m):
        nonlocal moves
        moves+=1
        if moves>max_moves or any(max(n.sectors.values(),default=0)>max_multiplicity for n in m.nodes):raise ValueError("transport move or multiplicity cap exceeded")
        return m
    def right(m,path):
        return check(rotate_right(m,_node(m.root,path).tree))
    _,steps=_normalize_path(out.tree)
    for path in steps:out=right(out,path)
    want=list(leaves(tree));order=list(out.order)
    for i,v in enumerate(want):
        j=order.index(v)
        while j>i:
            k=j-1;path=(1,)*k
            if k==len(order)-2:out=check(_swap(out,path))
            else:
                out=check(_left(out,path));out=check(_swap(out,path+(0,)));out=right(out,path)
            order[k],order[j]=order[j],order[k];j-=1
    _,steps=_normalize_path(tree)
    for path in reversed(steps):out=check(_left(out,path))
    _rebuild(out)
    after=float(out._norm())
    if out.tree!=tree or abs(after-before)>1e-8*max(1.,abs(before)):raise RuntimeError("local transport norm/tree audit failed")
    out.cap=max(model.cap,max(max(n.sectors.values()) for n in out.nodes))
    return out,dict(moves=moves,norm_before=before,norm_after=after,dense=False,maximum_multiplicity=out.cap)
