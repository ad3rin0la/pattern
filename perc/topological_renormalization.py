"""Exact dense Schur response reduction with source and observable lifting."""
import numpy as np

def schur_reduce(operator,source,keep):
    A=np.asarray(operator);b=np.asarray(source)
    n=len(A);k=tuple(keep)
    if A.shape!=(n,n) or b.ndim not in (1,2) or b.shape[0]!=n or not np.isfinite(A).all() or not np.isfinite(b).all() or not k or len(set(k))!=len(k) or min(k)<0 or max(k)>=n:
        raise ValueError("invalid reduction")
    d=tuple(i for i in range(n) if i not in k)
    if not d:return A[np.ix_(k,k)],b[list(k)],lambda x:np.asarray(x)[np.argsort(k)]
    Akk=A[np.ix_(k,k)];Akd=A[np.ix_(k,d)];Adk=A[np.ix_(d,k)];Add=A[np.ix_(d,d)]
    # Singular eliminated block raises: constrain zero modes explicitly.
    X=np.linalg.solve(Add,Adk);y=np.linalg.solve(Add,b[list(d)])
    def lift(x):
        x=np.asarray(x);z=y-X@x
        out=np.empty((n,)+x.shape[1:],dtype=np.result_type(x,z))
        out[list(k)]=x;out[list(d)]=z
        return out
    return Akk-Akd@X,b[list(k)]-Akd@y,lift


def chain_map_defect(fine,coarse,maps,*,atol=1e-9,rtol=1e-9):
    """Audit P_(k-1) B_k = B'_k P_k on every rank."""
    from .complex import ChainComplex
    from scipy import sparse
    if not isinstance(fine,ChainComplex) or not isinstance(coarse,ChainComplex) or len(fine.dims)!=len(coarse.dims) or len(maps)!=len(fine.dims):raise ValueError("incompatible chain maps")
    if not np.isfinite([atol,rtol]).all() or min(atol,rtol)<0:raise ValueError("invalid tolerance")
    P=tuple(sparse.csr_matrix(A) for A in maps)
    if any(A.shape!=(coarse.dim(k),fine.dim(k)) or not np.isfinite(A.data).all() for k,A in enumerate(P)):raise ValueError("invalid chain map shape")
    errors={}
    for k in range(1,len(P)):
        A=P[k-1]@fine.boundary(k);B=coarse.boundary(k)@P[k]
        e=float(sparse.linalg.norm(A-B));scale=max(float(sparse.linalg.norm(A)),float(sparse.linalg.norm(B)))
        errors[k]=dict(absolute=e,passed=e<=atol+rtol*scale)
    return dict(passed=all(v["passed"] for v in errors.values()),ranks=errors)

def chain_reduce(chain,*,max_pairs=1,pivot_tol=1e-10,tol=1e-8,max_dense=512):
    """Bounded algebraic cancellation over R with an audited contraction.

    Cancels nonzero boundary pivots; maintains P,I,H with PI=1 and
    1-IP=BH+HB. This preserves real homology, not necessarily local
    geometry, physical energy, integral torsion or filtration.
    Dense reference only; rejects excessive homotopy residuals.
    """
    from .complex import ChainComplex
    if not isinstance(chain,ChainComplex) or max_pairs<0 or max(chain.dims)>max_dense or not np.isfinite([pivot_tol,tol]).all() or min(pivot_tol,tol)<=0:
        raise ValueError("invalid chain reduction controls")
    chain.validate();n=len(chain.dims);current=chain
    P=[np.eye(d) for d in chain.dims];I=[np.eye(d) for d in chain.dims]
    H=[np.zeros((chain.dim(k+1),chain.dim(k))) for k in range(n)]
    moves=[]
    for _ in range(max_pairs):
        best=None
        for k in range(1,n):
            A=current.boundary(k).toarray()
            if A.size:
                i,j=np.unravel_index(np.argmax(np.abs(A)),A.shape);v=float(A[i,j])
                if abs(v)>pivot_tol and (best is None or abs(v)>abs(best[3])):best=(k,int(i),int(j),v)
        if best is None:break
        k,i,j,v=best;B=current.boundary(k).toarray().astype(float)
        left=np.delete(np.arange(current.dim(k-1)),i);right=np.delete(np.arange(current.dim(k)),j)
        p=[np.eye(d) for d in current.dims];q=[np.eye(d) for d in current.dims]
        p[k-1]=p[k-1][left];p[k-1][:,i]=-B[left,j]/v
        q[k-1]=q[k-1][:,left]
        p[k]=p[k][right];q[k]=q[k][:,right];q[k][j,:]=-B[i,right]/v
        h=np.zeros((current.dim(k),current.dim(k-1)));h[j,i]=1/v
        H[k-1]+=I[k]@h@P[k-1]
        P=[a@b for a,b in zip(p,P)];I=[a@b for a,b in zip(I,q)]
        D={l:p[l-1]@current.boundary(l)@q[l] for l in range(1,n)}
        current=ChainComplex([a.shape[0] for a in p],D,atol=tol,rtol=tol)
        moves.append((k,i,j,v))
    reports=[chain_map_defect(chain,current,P,atol=tol,rtol=tol),chain_map_defect(current,chain,I,atol=tol,rtol=tol)]
    residual=[]
    for k in range(n):
        original=np.eye(chain.dim(k));lhs=original-I[k]@P[k]
        rhs=chain.boundary(k+1)@H[k]
        if k:rhs=rhs+H[k-1]@chain.boundary(k)
        e=float(np.linalg.norm(lhs-rhs));pi=float(np.linalg.norm(P[k]@I[k]-np.eye(current.dim(k))))
        residual.append((e,pi))
        if max(e,pi)>tol*max(1.,np.linalg.norm(lhs),np.linalg.norm(rhs)):raise RuntimeError("chain contraction homotopy failed")
    if not all(r["passed"] for r in reports):raise RuntimeError("chain map failed")
    return current,tuple(P),tuple(I),tuple(H),dict(moves=tuple(moves),chain_maps=reports,homotopy_residuals=tuple(residual))


def sparse_chain_reduce(chain,*,births=None,max_pairs=100,pivot_tol=1e-10,tol=1e-8,max_nnz=1000000,device=None):
    """Sparse algebraic cancellation, optionally preserving a filtration.

    Only equal-birth pivots are canceled for ascending birth times. Sparse
    projection/inclusion/homotopy maps are retained and audited. Device
    option executes the pivot Schur update on CUDA/MPS/CPU, with host
    orchestration and independent CPU chain/map audits. Fill cap is not a
    guarantee of linear complexity; stop before a large pivot outer product.
    """
    from scipy import sparse as sp
    from .complex import ChainComplex
    if not isinstance(chain,ChainComplex) or max_pairs<0 or max_nnz<1 or not np.isfinite([pivot_tol,tol]).all() or min(pivot_tol,tol)<=0:raise ValueError("invalid sparse cancellation controls")
    chain.validate();current=chain;n=len(chain.dims)
    f=None if births is None else [np.asarray(v,dtype=float).copy() for v in births]
    original=None if f is None else [v.copy() for v in f]
    if f is not None:
        if len(f)!=n or any(v.shape!=(d,) or not np.isfinite(v).all() for v,d in zip(f,chain.dims)):raise ValueError("invalid filtration")
        for k in range(1,n):
            A=chain.boundary(k).tocoo()
            if np.any(f[k-1][A.row]>f[k][A.col]):raise ValueError("nonfiltered boundary")
    P=[sp.eye(d,format="csr") for d in chain.dims];I=[a.copy() for a in P]
    H=[sp.csr_matrix((chain.dim(k+1),chain.dim(k))) for k in range(n)]
    moves=[];reason="pair budget";peak=0
    def budget(*groups):
        nonlocal peak
        count=sum(A.nnz for g in groups for A in g);peak=max(peak,count)
        if count>max_nnz:raise ValueError("sparse map/fill budget exceeded")
    budget(P,I,H,[chain.boundary(k) for k in range(1,n)])
    for _ in range(max_pairs):
        best=None
        for k in range(1,n):
            A=current.boundary(k).tocoo()
            ok=np.abs(A.data)>pivot_tol
            if f is not None:ok &= f[k-1][A.row]==f[k][A.col]
            # Markowitz fill heuristic, pivot magnitude as secondary key.
            rr=np.bincount(A.row,minlength=A.shape[0]);cc=np.bincount(A.col,minlength=A.shape[1])
            for ix in np.flatnonzero(ok):
                i,j=int(A.row[ix]),int(A.col[ix]);v=float(A.data[ix]);fill=int(rr[i]-1)*int(cc[j]-1)
                score=(fill,-abs(v),k,i,j)
                if best is None or score<best[0]:best=(score,k,i,j,v)
        if best is None:reason="no eligible pivot";break
        score,k,i,j,v=best;B=current.boundary(k).astype(float)
        if score[0]+B.nnz>max_nnz:reason="pivot fill cap";break
        left=np.delete(np.arange(current.dim(k-1)),i);right=np.delete(np.arange(current.dim(k)),j)
        p=[sp.eye(d,format="csr") for d in current.dims];q=[a.copy() for a in p]
        p[k-1]=p[k-1][left]-B[left][:,[j]]@sp.csr_matrix(([1/v],([0],[i])),shape=(1,current.dim(k-1)))
        q[k-1]=q[k-1][:,left]
        p[k]=p[k][right]
        q[k]=q[k][:,right]-sp.csr_matrix(([1/v],([j],[0])),shape=(current.dim(k),1))@B[[i]][:,right]
        h=sp.csr_matrix(([1/v],([j],[i])),shape=(current.dim(k),current.dim(k-1)))
        H[k-1]=H[k-1]+I[k]@h@P[k-1]
        P=[a@b for a,b in zip(p,P)];I=[a@b for a,b in zip(I,q)]
        D={l:p[l-1]@current.boundary(l)@q[l] for l in range(1,n)}
        if device is not None:
            import torch
            from .device_contractions import device_cancel_pivot
            A=B.tocoo();dtype=torch.float32 if str(device).startswith("mps") else torch.float64
            r,c,val,shape=device_cancel_pivot(torch.as_tensor(A.row,dtype=torch.long,device=device),torch.as_tensor(A.col,dtype=torch.long,device=device),torch.as_tensor(A.data,dtype=dtype,device=device),A.shape,i,j,max_entries=max_nnz)
            candidate=sp.csr_matrix((val.detach().cpu().numpy(),(r.cpu().numpy(),c.cpu().numpy())),shape=shape)
            if sp.linalg.norm(candidate-D[k])>tol*max(1.,sp.linalg.norm(D[k])):raise RuntimeError("device pivot parity failed")
            D[k]=candidate.astype(float)
        for A in [*D.values(),*P,*I,*H]:A.eliminate_zeros()
        budget(P,I,H,D.values())
        current=ChainComplex([a.shape[0] for a in p],D,atol=tol,rtol=tol)
        if f is not None:f[k-1]=f[k-1][left];f[k]=f[k][right]
        moves.append((k,i,j,v))
    reports=[chain_map_defect(chain,current,P,atol=tol,rtol=tol),chain_map_defect(current,chain,I,atol=tol,rtol=tol)]
    residual=[]
    for k in range(n):
        lhs=sp.eye(chain.dim(k))-I[k]@P[k];rhs=chain.boundary(k+1)@H[k]
        if k:rhs=rhs+H[k-1]@chain.boundary(k)
        e=float(sp.linalg.norm(lhs-rhs));pi=float(sp.linalg.norm(P[k]@I[k]-sp.eye(current.dim(k))))
        if max(e,pi)>tol*max(1.,sp.linalg.norm(lhs),sp.linalg.norm(rhs)):raise RuntimeError("sparse contraction audit failed")
        residual.append((e,pi))
        if f is not None:
            for A,dst,src in ((P[k],f[k],original[k]),(I[k],original[k],f[k]),(H[k],original[k+1] if k+1<n else np.empty(0),original[k])):
                A=A.tocoo()
                if np.any(dst[A.row]>src[A.col]):raise RuntimeError("filtered contraction map failed")
    if not all(r["passed"] for r in reports):raise RuntimeError("sparse chain map audit failed")
    return current,tuple(P),tuple(I),tuple(H),dict(moves=tuple(moves),chain_maps=reports,homotopy_residuals=tuple(residual),births=f,reason=reason,peak_nnz=peak,device=device)
