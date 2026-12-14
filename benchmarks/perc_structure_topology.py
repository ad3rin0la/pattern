"""Geometry-derived protein topology and response control, no forcefield claim.

Input XYZ (all frames) or PDB (first model, CA atoms by default).
No coordinates are redistributed. Graph-only contact complexes: beta1 is
cycle rank, not cavity count. Inverse-distance weights and shift are
arbitrary test operators, not mechanical or ionic forcefield parameters.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve,cg

def xyz(path):
    lines=Path(path).read_text().splitlines();i=0;frames=[]
    while i<len(lines):
        if not lines[i].strip():i+=1;continue
        n=int(lines[i]);rows=[x.split() for x in lines[i+2:i+2+n]]
        if n<1 or len(rows)!=n or any(len(x)!=4 for x in rows):raise ValueError("invalid XYZ")
        frames.append((tuple(x[0] for x in rows),np.array([[float(t) for t in x[1:]] for x in rows])));i+=n+2
    if not frames or any(f[0]!=frames[0][0] for f in frames):raise ValueError("frame atom order changed")
    return frames

def pdb(path,all_atoms=False):
    ids=[];coords=[];seen=set()
    for s in Path(path).read_text().splitlines():
        if s.startswith("ENDMDL"):break
        if not s.startswith("ATOM  ") or len(s)<54 or s[16] not in (" ","A"):continue
        atom=s[12:16].strip()
        if not all_atoms and atom!="CA":continue
        key=s[21:27]+":"+atom
        if key in seen:raise ValueError("duplicate atom key; resolve alternate conformations")
        seen.add(key);ids.append(key);coords.append([float(s[30:38]),float(s[38:46]),float(s[46:54])])
    if not coords:raise ValueError("empty PDB selection")
    return [(tuple(ids),np.array(coords))]

def run(path,*,format="xyz",cutoff=2.5,all_atoms=False,perc=True,max_edges=200000):
    if cutoff<=0 or max_edges<1:raise ValueError("invalid cutoff")
    frames=xyz(path) if format=="xyz" else pdb(path,all_atoms)
    if perc:
        from perc_cpu import isolate
        isolate()
        from tope.quantum.perc import ChainComplex,PERCSolver
    out=[]
    for f,(symbols,R) in enumerate(frames):
        if R.shape!=(len(symbols),3) or not np.isfinite(R).all():raise ValueError("invalid coordinates")
        n=len(R);pairs=cKDTree(R).query_pairs(cutoff,output_type="ndarray");m=len(pairs);idx=np.arange(m)
        if m>max_edges:raise ValueError("contact edge budget exceeded")
        B=sp.csr_matrix((np.r_[-np.ones(m),np.ones(m)],(np.r_[pairs[:,0],pairs[:,1]],np.r_[idx,idx])),shape=(n,m))
        adj=sp.csr_matrix((np.ones(2*m),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(n,n));nc,labels=connected_components(adj)
        d=np.linalg.norm(R[pairs[:,0]]-R[pairs[:,1]],axis=1)
        if np.any(d<=0):raise ValueError("duplicate coordinates")
        w=1/d;K=B@sp.diags(w)@B.T+.2*sp.eye(n);b=R[:,2]-R[:,2].mean();x,info=cg(K,b,rtol=1e-11,maxiter=4000);ref=spsolve(K,b)
        err=float(np.linalg.norm(x-ref)/max(np.linalg.norm(ref),1e-30))
        if info or err>1e-8:raise RuntimeError("independent graph response failed")
        row=dict(frame=f,atoms=n,edges=m,beta0=int(nc),beta1=int(m-n+nc),cg_relative_error=err,cg_info=int(info))
        if perc:
            chain=ChainComplex([n,m],{1:B.astype(np.int64)})
            start=time.perf_counter();a=PERCSolver().solve_matrix_free_hodge_response(K,b,chain=chain,rank=0,rtol=1e-8)
            row["perc_seconds"]=time.perf_counter()-start
            row["perc_relative_error"]=float(np.linalg.norm(a["action"]-ref)/max(np.linalg.norm(ref),1e-30))
            row["perc_sector_reconstruction"]=a["reconstruction_error"]
            if row["perc_relative_error"]>1e-6:raise RuntimeError("PERC protein geometry response failed")
        out.append(row)
    return dict(scope="coordinate-derived graph response only; inverse distance edge weights; artificial shift 0.2",
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),cutoff_A=cutoff,frames=out,perc_executed=perc)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("structure");p.add_argument("--format",choices=["xyz","pdb"],default="xyz")
    p.add_argument("--cutoff",type=float,default=2.5);p.add_argument("--all-atoms",action="store_true");p.add_argument("--independent-only",action="store_true")
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=run(a.structure,format=a.format,cutoff=a.cutoff,all_atoms=a.all_atoms,perc=not a.independent_only)
    s=json.dumps(r,indent=2,allow_nan=False);print(s);a.output.write_text(s+"\n")
