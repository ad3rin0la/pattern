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
