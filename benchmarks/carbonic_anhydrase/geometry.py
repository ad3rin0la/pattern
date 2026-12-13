import numpy as np
from scipy.spatial.distance import cdist
from pathlib import Path
import csv,json,hashlib,sys
from collections import Counter

def read_xyz(p):
 l=Path(p).read_text().splitlines();i=0;xs=[];es=[]
 while i<len(l):
  if not l[i].strip():i+=1;continue
  n=int(l[i]);a=[s.split() for s in l[i+2:i+2+n]];assert len(a)==n;es.append([s[0] for s in a]);xs.append([[float(y) for y in s[1:4]] for s in a]);i+=n+2
 assert len(xs)==10 and all(e==es[0] for e in es) and np.isfinite(xs).all();return np.array(es[0]),np.array(xs)
def write_csv(path,rows):
 with open(path,'w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main(full,qm):
 root=Path(__file__).parent;e,x=read_xyz(qm);E,X=read_xyz(full);d=cdist(x[0],X[0]);d[e[:,None]!=E[None,:]]=np.inf;j=d.argmin(1);dist=d.min(1);mask=dist<1e-7;assert len(set(j[mask]))==sum(mask);assert np.max(np.linalg.norm(x[:,mask]-X[:,j[mask]],axis=-1))<1e-7
 mapping=[]
 for i in range(len(e)):
  parent=None
  if not mask[i]:
   a=np.where(mask & (e!='H'))[0];parent=int(a[np.argmin(np.linalg.norm(x[0,a]-x[0,i],axis=1))]+1)
  mapping.append(dict(qm_atom=i+1,element=e[i],full_atom=int(j[i]+1) if mask[i] else '',cap_parent_qm=parent or '',nearest_same_element_full_A=float(dist[i])))
 write_csv(root/'atom_mapping.csv',mapping)
 def r(i,a,b):return float(np.linalg.norm(x[i,a-1]-x[i,b-1]))
 pairs=[(142,141,159),(159,160,147),(147,149,103)];rows=[];s=0
 for i in range(len(x)):
  if i:s+=float(np.linalg.norm(x[i]-x[i-1]))
  row=dict(frame=i,arc_length_qm_A=s,qm_rmsd_A=float(np.sqrt(np.mean(np.sum((x[i]-x[0])**2,axis=1)))),full_rmsd_A=float(np.sqrt(np.mean(np.sum((X[i]-X[0])**2,axis=1)))))
  for k,(a,h,b) in enumerate(pairs,1):row.update({f'donorH{k}_A':r(i,a,h),f'acceptorH{k}_A':r(i,b,h),f'delta{k}_A':r(i,a,h)-r(i,b,h),f'donoracceptor{k}_A':r(i,a,b)})
  for a in (54,96,73,19,142):row[f'Zn_{a}_A']=r(i,137,a)
  rows.append(row)
 write_csv(root/'geometry.csv',rows)
 metadata=dict(full_atoms=len(E),qm_atoms=len(e),frames=len(x),full_formula=dict(Counter(E)),qm_formula=dict(Counter(e)),mapped_atoms=int(sum(mask)),cap_atoms=int(sum(~mask)),hashes={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [full,qm]},relay_qm_1based=pairs)
 (root/'geometry_metadata.json').write_text(json.dumps(metadata,indent=2));print(metadata)
if __name__=='__main__':main(*sys.argv[1:])
