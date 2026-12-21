"""Read real restricted FCIDUMP into a sparse pair operator and pivoted DF.

Input must be physical molecular integrals in an orthonormal spatial basis.
No determinant expansion or dense four-index integral tensor is allocated.
"""
import re
import numpy as np
from scipy.sparse import coo_matrix


def read_fcidump_df(path,*,tolerance=1e-10,max_rank=256):
    if tolerance<=0 or max_rank<1:raise ValueError("invalid DF controls")
    with open(path) as src:
        header=""
        for line in src:
            header+=line
            if "/" in line or "&END" in line.upper():break
            if len(header)>100000:raise ValueError("FCIDUMP header too long")
        def field(name):
            m=re.search(r"\b"+name+r"\s*=\s*([+-]?\d+)",header,re.I)
            if m is None:raise ValueError("missing FCIDUMP "+name)
            return int(m.group(1))
        n,nelec,ms2=map(field,("NORB","NELEC","MS2"))
        if re.search(r"\b(?:IUHF|UHF)\s*=\s*(?:1|\.TRUE\.)",header,re.I):
            raise ValueError("unrestricted FCIDUMP unsupported")
        if n<2 or (nelec+ms2)%2 or min(nelec+ms2,nelec-ms2)<0 or max(nelec+ms2,nelec-ms2)>2*n:
            raise ValueError("invalid restricted active-space metadata")
        pairs=[(i,j) for i in range(n) for j in range(i+1)]
        npair=len(pairs);h=np.zeros((n,n));constant=0.;entries={}
        def pair(i,j):
            i,j=max(i,j)-1,min(i,j)-1
            return i*(i+1)//2+j
        for line in src:
            if not line.strip():continue
            v,*idx=line.split()
            v=float(v.replace("D","E").replace("d","e"));i,j,k,l=map(int,idx)
            if not np.isfinite(v) or min(i,j,k,l)<0 or max(i,j,k,l)>n:raise ValueError("invalid integral record")
            if i==j==k==l==0:constant=v
            elif i and j and k==l==0:h[i-1,j-1]=h[j-1,i-1]=v
            elif min(i,j,k,l)>0:
                a,b=pair(i,j),pair(k,l);key=(max(a,b),min(a,b))
                if key in entries and abs(entries[key]-v)>1e-10:raise ValueError("inconsistent integral symmetry")
                entries[key]=v
            else:raise ValueError("unsupported FCIDUMP integral record")
    rows=[];cols=[];vals=[]
    for (i,j),v in entries.items():
        rows.append(i);cols.append(j);vals.append(v)
        if i!=j:rows.append(j);cols.append(i);vals.append(v)
    J=coo_matrix((vals,(rows,cols)),shape=(npair,npair)).tocsc()
    diag=J.diagonal().copy()
    if min(diag)<-tolerance:raise ValueError("negative Coulomb diagonal")
    L=np.zeros((npair,min(max_rank,npair)));rank=0
    # Stop on residual trace, a conditional PSD operator norm upper bound,
    # not solely the largest pivot. Integral input must be Coulomb PSD.
    while np.maximum(diag,0).sum()>tolerance and rank<L.shape[1]:
        p=int(np.argmax(diag));d=diag[p]
        if d<=0:break
        col=J.getcol(p).toarray().ravel()-L[:,:rank]@L[p,:rank]
        L[:,rank]=col/np.sqrt(d);diag-=L[:,rank]**2;rank+=1
        if np.min(diag)<-max(tolerance,1e-10):raise ValueError("inconsistent Coulomb PSD pivots")
    trace=float(np.maximum(diag,0).sum())
    if trace>tolerance:raise ValueError(f"DF rank cap reached: residual trace {trace:.6g}")
    factors=np.zeros((rank,n,n))
    for k,(i,j) in enumerate(pairs):factors[:,i,j]=factors[:,j,i]=L[k,:rank]
    na,nb=(nelec+ms2)//2,(nelec-ms2)//2
    occupations=[int(i<na)+2*int(i<nb) for i in range(n)]
    return h,factors,constant,occupations,dict(norb=n,nelec=nelec,ms2=ms2,df_rank=rank,
                                              residual_pair_trace=trace,conditional_full_fock_error_bound=8*npair*trace)
