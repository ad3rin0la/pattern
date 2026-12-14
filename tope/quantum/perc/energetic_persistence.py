"""Exact finite simplicial superlevel persistence over F2 (small complexes)."""
import math
from .adaptive_complex import faces,canonical

def persistence(scores,*,max_faces=4000):
    # Faces must enter before cofaces: raise each face to max coface score.
    weight={}
    for cell,v in scores.items():
        c=canonical(cell);v=float(v)
        if not math.isfinite(v):raise ValueError("nonfinite filtration")
        if (1<<len(c))-1>max_faces:raise ValueError("persistence budget exceeded")
        for f in faces(c):
            weight[f]=max(v,weight.get(f,-math.inf))
            if len(weight)>max_faces:raise ValueError("persistence budget exceeded")
    order=sorted(weight,key=lambda c:(-weight[c],len(c),c));idx={c:i for i,c in enumerate(order)}
    pivots={};births=set();deaths={}
    for j,c in enumerate(order):
        col={idx[c[:i]+c[i+1:]] for i in range(len(c))} if len(c)>1 else set()
        while col and max(col) in pivots:col^=pivots[max(col)]
        if col:
            p=max(col);pivots[p]=col;deaths[p]=j
        else:births.add(j)
    return tuple((len(order[i])-1,weight[order[i]],weight[order[deaths[i]]] if i in deaths else -math.inf,order[i]) for i in sorted(births))


def _rank_barcodes(chains,inclusions,levels,*,tol=1e-9,max_dense=512,max_stages=64):
    """Rank invariant over R for nested chain subspaces of a common ambient.
    Inclusions are orthonormal columns per rank; verify nesting and chain maps.
    Finite numerical reference: O(stages^2) rank evaluations.
    """
    import numpy as np
    from scipy.linalg import null_space
    from .topological_renormalization import chain_map_defect
    if not chains or len(chains)!=len(levels) or len(chains)!=len(inclusions) or len(chains)>max_stages or not 0<tol<1:raise ValueError("invalid persistence controls")
    if any(max(c.dims)>max_dense for c in chains) or any(Q.shape[0]>max_dense for stage in inclusions for Q in stage):raise ValueError("persistence dense budget exceeded")
    if any(len(c.dims)!=len(chains[0].dims) for c in chains):raise ValueError("rank mismatch")
    rank=lambda X:int(np.linalg.matrix_rank(X,tol=tol)) if min(X.shape) else 0
    for i in range(len(chains)-1):
        P=[]
        for A,B in zip(inclusions[i],inclusions[i+1]):
            X=B.T@A
            if np.linalg.norm(A-B@X)>tol*max(1.,np.linalg.norm(A)):raise ValueError("filtration not nested")
            P.append(X)
        if not chain_map_defect(chains[i],chains[i+1],P,atol=tol,rtol=tol)["passed"]:raise ValueError("filtration inclusion is not a chain map")
    N=len(chains);out=[];ranks={}
    for k in range(len(chains[0].dims)):
        Z=[];D=[]
        for c,Q in zip(chains,inclusions):
            A=c.boundary(k).toarray()
            if min(A.shape):
                _,s,Vh=np.linalg.svd(A,full_matrices=True);V=Vh[int((s>tol).sum()):].T
            else:V=np.eye(c.dim(k))
            Z.append(Q[k]@V);D.append(Q[k]@c.boundary(k+1).toarray())
        r=np.zeros((N,N+1),dtype=int)
        for i in range(N):
            for j in range(i,N):
                r[i,j]=rank(np.column_stack((Z[i],D[j])))-rank(D[j])
        ranks[k]=r[:,:N]
        for b in range(N):
            for d in range(b+1,N+1):
                count=int(r[b,d-1]-(r[b-1,d-1] if b else 0)-r[b,d]+(r[b-1,d] if b else 0))
                if count<0:raise RuntimeError("inconsistent numerical rank invariant")
                if count:out.append((k,levels[b],levels[d] if d<N else None,count))
    return dict(intervals=tuple(out),ranks=ranks,field="R",levels=tuple(levels))

def embedded_persistence(scores,*,kind="infimum",tol=1e-9,max_dense=512,max_stages=64,max_faces=100000):
    """Descending physical hyperedge filtration, without raising face scores.
    Intervals (rank,birth,death,multiplicity); None survives final stage.
    """
    from .complex import ChainComplex,embedded_chains
    weights={canonical(c):float(v) for c,v in scores.items()}
    if not weights or not all(math.isfinite(v) for v in weights.values()):raise ValueError("invalid physical filtration")
    levels=sorted(set(weights.values()),reverse=True)
    if len(levels)>max_stages:raise ValueError("stage cap exceeded")
    closed=set()
    for c in weights:
        if (1<<len(c))-1>max_faces:raise ValueError("face budget exceeded")
        closed.update(faces(c))
        if len(closed)>max_faces:raise ValueError("face budget exceeded")
    ambient=ChainComplex.simplicial({k:tuple(sorted(c for c in closed if len(c)==k+1)) for k in range(max(map(len,closed)))})
    chains=[];inc=[]
    for t in levels:
        c,Q=embedded_chains([s for s,v in weights.items() if v>=t],ambient,kind=kind,tol=tol,max_dense=max_dense)
        chains.append(c);inc.append(Q)
    return _rank_barcodes(chains,inc,levels,tol=tol,max_dense=max_dense,max_stages=max_stages)

def sheaf_persistence(sheaf,scores,*,tol=1e-9,max_dense=512,max_stages=64):
    """Fixed-sheaf dual-chain persistence under closed sublevel inclusions
    (descending scores). Dualizes contravariant cohomology restrictions.
    Does not identify independently retrained sheaves across thresholds.
    """
    import numpy as np
    from .complex import ChainComplex
    from .hierarchical_incidence import CellularSheaf
    if not isinstance(sheaf,CellularSheaf):raise ValueError("fixed sheaf required")
    if max(sheaf.dual_chain.dims)>max_dense:raise ValueError("sheaf persistence dense cap")
    if set(scores)!=set(sheaf.stalk_dims) or not all(math.isfinite(v) for v in scores.values()):raise ValueError("one finite score per cell required")
    if any(scores[f]<scores[c] for f,c in sheaf.maps):raise ValueError("sheaf filtration must be face closed")
    levels=sorted(set(scores.values()),reverse=True)
    if len(levels)>max_stages:raise ValueError("stage cap exceeded")
    chains=[];inc=[]
    for t in levels:
        Q=[]
        for k,g in enumerate(sheaf.labels):
            ids=[i for c in g if scores[c]>=t for i in range(sheaf.offsets[c],sheaf.offsets[c]+sheaf.stalk_dims[c])]
            Q.append(np.eye(sheaf.dual_chain.dim(k))[:,ids])
        B={k:Q[k-1].T@sheaf.dual_chain.boundary(k)@Q[k] for k in range(1,len(Q))}
        chains.append(ChainComplex([v.shape[1] for v in Q],B,atol=tol,rtol=tol));inc.append(Q)
    return _rank_barcodes(chains,inc,levels,tol=tol,max_dense=max_dense,max_stages=max_stages)
