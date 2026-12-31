"""Bounded SU(2)-preserving arbitrary tree transport with fermionic parity.

Dense only for small active spaces. Never claim scalable arbitrary rewire.
"""
import math
import torch
from .spin_tree import SpinTree,_permutation

@torch.no_grad()
def dense_tree_state(model,*,max_dim=4096):
    dim=math.prod(s.dim for s in model.sites)
    if dim>max_dim:raise ValueError("state transport dense cap exceeded")
    def visit(n):
        if n.leaf is not None:return n.leaf
        A=visit(n.left);B=visit(n.right);C=model._core(n)
        return torch.einsum("ia,jb,abc->ijc",A,B,C).reshape(len(A)*len(B),-1)
    y=visit(model.root).reshape(-1)
    ids,sign=_permutation(model.sites,model.order)
    out=torch.zeros_like(y);out[ids]=y*sign
    if not torch.isfinite(out).all() or out.norm()<=0:raise RuntimeError("invalid source state")
    return out/out.norm()

@torch.no_grad()
def transport_state(model,tree,*,cap=None,max_dim=4096,min_fidelity=1-1e-10,destination=None):
    """Project in the new SU(2) fusion basis; return native model, audit.
    No optimization sweep is performed: fidelity measures actual transfer."""
    if not 0<=min_fidelity<=1:raise ValueError("invalid fidelity")
    cap=model.cap if cap is None else cap
    old=dense_tree_state(model,max_dim=max_dim)
    fit=SpinTree(model.sites,tree,old,model.target,cap=cap,max_dim=max_dim)
    # Build native model of same class and replace its reduced intertwiners.
    # Backend-specific options are deliberately not guessed: deepcopy and
    # reconstruct using native base class for a reference transfer.
    from .su2_dmrg import SU2TreeDMRG
    out=destination if destination is not None else SU2TreeDMRG(model.sites,tree,model.target,cap,local_limit=model.local_limit,
                    local_elements=model.local_elements,batch=model.batch)
    if out.sites!=model.sites or out.tree!=tree or out.target!=model.target or out.cap!=cap:
        raise ValueError('incompatible native destination')
    def copy_blocks(dst,src):
        if dst.leaf is not None:return
        copy_blocks(dst.left,src.left);copy_blocks(dst.right,src.right)
        dst.sectors={key:v.shape[1] for key,v in src.maps.items()}
        dst.blocks={}
        for key,M in src.maps.items():
            off=0
            for a,b,ma,mb in src.labels[key]:
                dst.blocks[a,b,key]=M[off:off+ma*mb].reshape(ma,mb,-1).detach().clone()
                off+=ma*mb
            if off!=len(M):raise RuntimeError("fusion layout mismatch")
    copy_blocks(out.root,fit.root)
    new=dense_tree_state(out,max_dim=max_dim)
    overlap=float(torch.dot(old,new))
    if overlap<0:
        for k in out.root.blocks:out.root.blocks[k]=-out.root.blocks[k]
        overlap=-overlap
    fidelity=min(1.,overlap**2)
    if fidelity<min_fidelity:raise RuntimeError("tree transfer fidelity below tolerance")
    return out,dict(fidelity=fidelity,discarded_weight=max(0.,1-fidelity),
                    dimension=len(old),source_tree=repr(model.tree),target_tree=repr(tree))
