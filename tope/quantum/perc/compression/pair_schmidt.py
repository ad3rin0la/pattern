"""Spin-coupled pair-transfer compression with fixed-N (or hole) bound.

Unlike a generic Hilbert--Schmidt projection, this preserves the two-body
operator degree. Singlet and triplet modes are retained independently, all
three magnetic triplet components together, and the adjoint transfer exactly.
No approximation is made to the rest of the Hamiltonian.
"""
from dataclasses import dataclass
import math
import numpy as np
from .operator_schmidt import CollectiveTree,_group_rows


def _word(w):
    t=[]
    while w:t.append((w&127)-1);w>>=7
    return tuple(reversed(t))


def _pair_maps(labels):
    out=[{},{}]
    for i,(kind,par,w) in enumerate(labels):
        t=_word(w)
        if kind==0 and par==0 and len(t)==2 and t[0]%2==t[1]%2:
            a,b=t[0]//2,t[1]//2
            if a<b:out[t[0]%2][a,b]=i
    return out # annihilation, creation; word order is ascending mode


def _pair_bases(pairs):
    """Columns in ascending spin-orbital pair basis, common spatial order."""
    pos={p:i for i,p in enumerate(pairs)};sites=sorted({p//2 for z in pairs for p in z});d=len(pairs);sing=[];trip=[[],[],[]]
    def vec(items):
        z=np.zeros(d)
        for k,v in items:z[pos[k]]=v
        return z
    s=1/math.sqrt(2)
    for i,p in enumerate(sites):
        if (2*p,2*p+1) in pos:sing.append(vec([((2*p,2*p+1),1.)]))
        for r in sites[i+1:]:
            updown=(2*p,2*r+1);downup=(2*p+1,2*r);upup=(2*p,2*r);downdown=(2*p+1,2*r+1)
            if not all(k in pos for k in (updown,downup,upup,downdown)):raise ValueError('incomplete pair spin multiplet')
            sing.append(vec([(updown,s),(downup,-s)]));trip[0].append(vec([(upup,1.)]));trip[1].append(vec([(updown,s),(downup,s)]));trip[2].append(vec([(downdown,1.)]))
    return np.stack(sing,1),tuple(np.stack(x,1) if x else np.zeros((d,0)) for x in trip)


def pair_transfer_matrix(tree):
    """Extract +2/-2 pair transfer in ordinary two-particle basis.
    Root children must both be internal so raw channel labels are retained.
    All four-fermion terms have already been antisymmetrized by the C++ compiler.
    """
    if not tree.raw_labels:raise ValueError('rebuild weighted compiler with label metadata')
    l,r=tree.children[-1]
    if min(tree.children[l])<0 or min(tree.children[r])<0:raise ValueError('pair cut needs >=2 orbitals on both sides')
    if isinstance(tree,CollectiveTree):raise ValueError('use original weighted tree')
    A,B=_pair_maps(tree.raw_labels[l]),_pair_maps(tree.raw_labels[r]);L=sorted(set(A[0])|set(A[1]));R=sorted(set(B[0])|set(B[1]));li={p:i for i,p in enumerate(L)};ri={p:i for i,p in enumerate(R)}
    # Sparse integral archives may omit zero channels entirely; complete the
    # two-particle basis with zero rows/columns instead of failing.
    from itertools import combinations
    mL=len(_leaves(tree.nodes[l]));mR=len(tree.order)-mL
    L=list(combinations(range(2*mL),2));R=list(combinations(range(2*mL,2*(mL+mR)),2));li={p:i for i,p in enumerate(L)};ri={p:i for i,p in enumerate(R)}
    revA=[{v:k for k,v in z.items()} for z in A];revB=[{v:k for k,v in z.items()} for z in B];C=np.zeros((len(L),len(R)));D=np.zeros_like(C);rest=[]
    for p,a,b,v in tree.edges[-1]:
        if p==tree.root and a in revA[1] and b in revB[0]:C[li[revA[1][a]],ri[revB[0][b]]]-=v
        elif p==tree.root and a in revA[0] and b in revB[1]:D[li[revA[0][a]],ri[revB[1][b]]]-=v
        else:rest.append((p,a,b,v))
    if not np.allclose(C,D,atol=1e-12,rtol=1e-11):raise ValueError('pair adjoint mismatch')
    return C,L,R,A,B,tuple(rest)


def _leaves(t):return (t,) if isinstance(t,int) else _leaves(t[0])+_leaves(t[1])


def pair_collective(tree,*,electrons,budget,force=False,coefficient_weight=.03):
    """Compress root pair-transfer only. Bound: min(C(N,2),C(holes,2))*s_tail.
    This uses trace of the N-particle or hole 2-RDM and spectral norm of the
    Hermitian off-diagonal two-particle coefficient residual. No Fock-space
    dimension factor. Other root sectors retain the original sparse grouping.
    """
    n=len(tree.order)
    if not isinstance(electrons,int) or not 0<=electrons<=2*n or not math.isfinite(budget) or budget<0:raise ValueError('invalid fixed-N pair budget')
    C,L,R,A,B,rest=pair_transfer_matrix(tree);UL,TL=_pair_bases(L);UR,TR=_pair_bases(R);blocks=[(UL.T@C@UR,((UL,UR),)),(TL[0].T@C@TR[0],tuple(zip(TL,TR)))]
    reconstruction=UL@blocks[0][0]@UR.T
    for U,V in zip(TL,TR):reconstruction+=U@blocks[1][0]@V.T
    if np.linalg.norm(C-reconstruction)>1e-11*max(1.,np.linalg.norm(C)):raise ValueError('pair transfer is not spin scalar')
    mult=math.comb(min(electrons,2*n-electrons),2);cutoff=budget/mult if mult else math.inf
    factors=[];reports=[];approx=np.zeros_like(C)
    for S,(M,charts) in enumerate(blocks):
        u,s,v=np.linalg.svd(M,full_matrices=False);rank=int(np.sum(s>cutoff));reports.append(dict(spin=S,dimension=list(M.shape),rank=rank,magnetic_multiplicity=2*S+1,singular_values=s.tolist()))
        for U,V in charts:
            a=(U@u[:,:rank])*np.sqrt(s[:rank]);b=(V@v[:rank].T)*np.sqrt(s[:rank]);approx+=a@b.T
            for k in range(rank):
                # Raw annihilation word has opposite sign to pair-creation adjoint.
                for c in (0,1):
                    left=tuple((A[c][p],float(a[i,k])) for i,p in enumerate(L) if p in A[c] and a[i,k]!=0.)
                    right=tuple((B[1-c][p],-float(b[j,k])) for j,p in enumerate(R) if p in B[1-c] and b[j,k]!=0.)
                    if left and right:factors.append((tree.root,left,right))
    # Reconstruct actual implemented coefficients including absent raw labels.
    actual=[];li={p:i for i,p in enumerate(L)};ri={p:i for i,p in enumerate(R)}
    for c in (0,1):
        z=np.zeros_like(C);revL={v:p for p,v in A[c].items()};revR={v:p for p,v in B[1-c].items()}
        for _,a,b in factors:
            for l,x in a:
                if l not in revL:continue
                for r,y in b:
                    if r in revR:z[li[revL[l]],ri[revR[r]]]-=x*y
        actual.append(z)
    if not np.allclose(actual[0],actual[1],rtol=1e-11,atol=1e-13) or not np.allclose(actual[1],approx,rtol=1e-11,atol=1e-13):raise ValueError('compressed pair basis missing required adjoint/spin partner')
    residual=max(float(np.linalg.norm(C-x,ord=2)) for x in actual);bound=mult*residual
    l,r=tree.children[-1];base=_group_rows(tree.edges[-1],tree.channels[l],tree.channels[r]);new=(*_group_rows(rest,tree.channels[l],tree.channels[r]),*factors);cost=lambda z:len(z)+coefficient_weight*sum(len(a)+len(b) for _,a,b in z)
    accepted=bool((force or cost(new)<cost(base)) and bound<=budget+1e-10*max(1.,np.linalg.norm(C)))
    plans=[() for _ in tree.nodes]
    if accepted:plans[-1]=new
    result=CollectiveTree(**tree.__dict__,collective=tuple(plans),bound=bound if accepted else 0.,bound_kind="fixed_particle_pair_transfer")
    return result,dict(accepted=accepted,electrons=electrons,holes=2*n-electrons,pair_density_trace=mult,budget=budget,bound=bound,residual_pair_spectral_norm=residual,blocks=reports,old_groups=len(base),new_groups=len(new),old_cost=cost(base),new_cost=cost(new),operator=result.stats())
