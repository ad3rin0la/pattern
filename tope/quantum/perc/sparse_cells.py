"""Sparse cutoff neighbor graphs and clique enumeration.

Orthorhombic periodic cells only for local geometry. Ewald supports
general lattice matrices separately. A C2 cutoff makes neighbor changes
outside the support harmless; fixed explicit charts remain available.
"""
import torch
from scipy.spatial import cKDTree
import numpy as np

def box_lengths(cell,R):
    if cell is None:return None
    A=torch.as_tensor(cell,dtype=R.dtype,device=R.device)
    if A.shape==(3,):L=A
    elif A.shape==(3,3) and torch.allclose(A,torch.diag(A.diagonal())):L=A.diagonal()
    else:raise ValueError("local periodic graph requires orthorhombic box")
    if not torch.isfinite(L).all() or (L<=0).any():raise ValueError("invalid box")
    return L

def displacement(d,cell=None):
    L=box_lengths(cell,d)
    return d if L is None else d-L*torch.round(d/L).detach()

def neighbor_pairs(R,cutoff,*,cell=None,max_edges=2_000_000):
    if R.ndim!=2 or R.shape[1]!=3 or not len(R) or not torch.isfinite(R).all() or cutoff<=0:
        raise ValueError("invalid neighbor geometry")
    L=box_lengths(cell,R)
    if L is not None and cutoff>=float(L.min())/2:raise ValueError("cutoff must be less than half the shortest box length")
    x=R.detach().cpu().double().numpy()
    box=None if L is None else L.detach().cpu().double().numpy()
    if box is not None:x=np.mod(x,box)
    tree=cKDTree(x,boxsize=box)
    # Count without materializing potentially huge neighbor list.
    if (tree.count_neighbors(tree,cutoff)-len(x))//2>max_edges:raise ValueError("neighbor edge cap exceeded")
    a=tree.query_pairs(cutoff,output_type="ndarray")
    return torch.as_tensor(a.reshape(-1,2),dtype=torch.long,device=R.device)

def sparse_cells(R,cutoff,order=3,*,cell=None,max_cells=1_000_000):
    if not 2<=order<=6 or max_cells<1:raise ValueError("invalid cell controls")
    pairs=neighbor_pairs(R,cutoff,cell=cell,max_edges=max_cells)
    adj=[set() for _ in R]
    for i,j in pairs.cpu().tolist():adj[i].add(j);adj[j].add(i)
    out=[]
    def visit(prefix,neighbors):
        if len(prefix)>=2:
            if len(out)>=max_cells:raise ValueError("cell cap exceeded")
            out.append(tuple(prefix))
        if len(prefix)==order:return
        for j in sorted(neighbors):visit(prefix+[j],{k for k in neighbors&adj[j] if k>j})
    for i in range(len(R)):visit([i],{j for j in adj[i] if j>i})
    return tuple(out)
