"""Fixed nested atom partitions for global interaction charts.

Build once from a reference geometry or explicit chemical groups. Never
rebuild a chart implicitly during differentiation or production dynamics.
All coordinates and atom membership remain in the full phase space.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Cluster:
    sites: tuple
    children: tuple=()

class GlobalComplex:
    def __init__(self,root,natoms):
        self.root=root;self.natoms=natoms
        if natoms<1 or tuple(sorted(root.sites))!=tuple(range(natoms)):
            raise ValueError("root must cover all atoms")
        def validate(c):
            if not c.sites or len(set(c.sites))!=len(c.sites):raise ValueError("invalid cluster")
            if c.children:
                if sorted(i for d in c.children for i in d.sites)!=sorted(c.sites) or len(c.children)<2:
                    raise ValueError("children must partition parent")
                for d in c.children:validate(d)
        validate(root)
    @classmethod
    def from_geometry(cls,R,*,leaf_size=16):
        if R.ndim!=2 or R.shape[1]!=3 or not len(R) or leaf_size<1 or not torch.isfinite(R).all():
            raise ValueError("invalid hierarchy geometry")
        x=R.detach().cpu()
        def split(ids):
            if len(ids)<=leaf_size:return Cluster(tuple(ids))
            v=x[ids];axis=int((v.amax(0)-v.amin(0)).argmax())
            seq=sorted(ids,key=lambda i:(float(x[i,axis]),i));m=len(seq)//2
            return Cluster(tuple(ids),(split(seq[:m]),split(seq[m:])))
        return cls(split(list(range(len(x)))),len(x))
    @classmethod
    def from_groups(cls,groups,natoms):
        """Caller-defined disjoint leaves, binary hierarchy by input order."""
        nodes=[Cluster(tuple(sorted(g))) for g in groups]
        if not nodes:raise ValueError("empty groups")
        while len(nodes)>1:
            nxt=[]
            for i in range(0,len(nodes),2):
                pair=nodes[i:i+2]
                nxt.append(pair[0] if len(pair)==1 else Cluster(tuple(j for c in pair for j in c.sites),tuple(pair)))
            nodes=nxt
        return cls(nodes[0],natoms)
    def nodes(self):
        def walk(c):
            yield c
            for d in c.children:yield from walk(d)
        return tuple(walk(self.root))
    def leaves(self):
        return tuple(c for c in self.nodes() if not c.children)
    def pair_blocks(self,R,*,opening=.4,min_distance=0.):
        """Disjoint unordered near/far blocks from FIXED reference R.

        Acceptance uses enclosing radii sum / center separation. Blocks
        cover every unordered pair exactly once. Save the returned chart;
        its approximation must be audited as geometry evolves.
        """
        if R.shape!=(self.natoms,3) or not torch.isfinite(R).all() or not 0<opening<1 or min_distance<0:
            raise ValueError("invalid block controls")
        x=R.detach();geom={}
        for c in self.nodes():
            y=x[list(c.sites)];p=y.mean(0);geom[c.sites]=(p,float((y-p).norm(dim=1).max()))
        near=[];far=[]
        def cross(a,b):
            ca,ra=geom[a.sites];cb,rb=geom[b.sites];d=float((ca-cb).norm())
            if d>0 and d-ra-rb>=min_distance and (ra+rb)/d<=opening and (len(a.sites)>1 or len(b.sites)>1):
                far.append((a.sites,b.sites));return
            if not a.children and not b.children:near.append((a.sites,b.sites));return
            if a.children and (not b.children or ra>=rb):
                for c in a.children:cross(c,b)
            else:
                for c in b.children:cross(a,c)
        def same(c):
            if not c.children:near.append((c.sites,c.sites));return
            for i,a in enumerate(c.children):
                same(a)
                for b in c.children[:i]:cross(a,b)
        same(self.root)
        return tuple(near),tuple(far)
