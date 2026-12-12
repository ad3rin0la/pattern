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
        self._paths={}
        def paths(c,prefix):
            p=prefix+(c,)
            if c.children:
                for d in c.children:paths(d,p)
            else:
                for i in c.sites:self._paths[i]=p
        paths(root,())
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


    def interaction_owner(self,sites):
        """Unique smallest cluster containing a distinct-site hyperedge."""
        s=tuple(sites);target=set(s)
        if not target or len(target)!=len(s) or min(target)<0 or max(target)>=self.natoms:
            raise ValueError("invalid interaction sites")
        paths=[self._paths[i] for i in s];c=self.root
        for level in zip(*paths):
            if not all(d is level[0] for d in level):break
            c=level[0]
        return c

    def order_counts(self,max_order):
        """Count implicit unordered cells per owner, without enumeration."""
        from math import comb
        if max_order<1:raise ValueError("positive order required")
        return {c.sites:tuple(comb(len(c.sites),k)-sum(comb(len(d.sites),k) for d in c.children)
                             for k in range(1,max_order+1)) for c in self.nodes()}

    def occupancy_blocks(self,order,*,max_blocks=100000):
        """Compressed disjoint k-body blocks with repeated cluster slots.

        A block ((A,m),(B,n),...) denotes distinct subsets of size m in
        A and n in B. Each atom subset belongs to exactly one block.
        Split only until leaves; number of blocks can still be large.
        Use the owner-polynomial contraction for production instead.
        """
        if not 1<=order<=self.natoms or max_blocks<1:raise ValueError("invalid block order")
        leaves=self.leaves();out=[]
        def walk(i,left,parts):
            if left==0:
                if len(out)>=max_blocks:raise ValueError("occupancy block cap exceeded")
                out.append(tuple(parts));return
            if i==len(leaves):return
            for k in range(min(left,len(leaves[i].sites))+1):
                walk(i+1,left-k,parts+([(leaves[i].sites,k)] if k else []))
        walk(0,order,[])
        return tuple(out)
