"""Sparse Hasse incidence for explicit cells on atoms or coarse groups."""
import torch
from torch import nn

def hasse_edges(cells,*,require_closed=True):
    """Immediate subset relations in a graded explicit complex."""
    c=tuple(tuple(sorted(x)) for x in cells);idx={s:i for i,s in enumerate(c)}
    if len(idx)!=len(c) or any(not s or len(set(s))!=len(s) for s in c):raise ValueError("invalid cells")
    lo=[];hi=[]
    for j,s in enumerate(c):
        if len(s)<2:continue
        for i in range(len(s)):
            f=s[:i]+s[i+1:]
            if f not in idx:
                if require_closed:raise ValueError("missing face")
                continue
            lo.append(idx[f]);hi.append(j)
    return lo,hi

def tree_incidence(complex):
    nodes=complex.nodes();idx={c.sites:i for i,c in enumerate(nodes)}
    return nodes,[(idx[d.sites],idx[c.sites]) for c in nodes for d in c.children]

class HierarchicalIncidence(nn.Module):
    """Bottom-up then top-down tree propagation with optional Hasse edges.

    A fixed hierarchy gives global receptive field in two sweeps.
    """
    def __init__(self,width):
        super().__init__()
        self.up=nn.Sequential(nn.Linear(width,width),nn.SiLU())
        self.down=nn.Sequential(nn.Linear(width,width),nn.SiLU())
        self.face=nn.Linear(width,width,bias=False)
    def forward(self,h,complex):
        if h.ndim!=2 or len(h)!=complex.natoms:raise ValueError("invalid site features")
        state={}
        def up(c):
            if c.children:
                x=sum(len(d.sites)*up(d) for d in c.children)/len(c.sites)
            else:x=h[list(c.sites)].mean(0)
            state[c.sites]=x+self.up(x)
            return state[c.sites]
        up(complex.root);out=torch.zeros_like(h)
        def down(c,parent):
            nonlocal out
            x=state[c.sites]+self.down(parent)
            if c.children:
                for d in c.children:down(d,x)
            else:
                ids=torch.tensor(c.sites,device=h.device)
                out=out.index_add(0,ids,x.expand(len(ids),-1))
            state[c.sites]=x
        down(complex.root,torch.zeros_like(state[complex.root.sites]))
        return h+out,state
    def propagate_faces(self,features,cells):
        lo,hi=hasse_edges(cells)
        a=torch.tensor(lo,device=features.device,dtype=torch.long);b=torch.tensor(hi,device=features.device,dtype=torch.long)
        if len(features)!=len(cells):raise ValueError("cell features mismatch")
        u=features+torch.zeros_like(features).index_add(0,b,self.face(features[a]))
        return u+torch.zeros_like(u).index_add(0,a,self.face(u[b]))


def generalized_incidence(lower,upper,*,weight=None,max_entries=1000000):
    """Unsigned subset incidence between arbitrary ranks, or weighted maps.

    Rows are lower cells, columns upper cells. This is NOT a boundary.
    A custom weight(face,cell) is only evaluated on subset relations.
    """
    import numpy as np
    from scipy import sparse
    from itertools import combinations
    lower=tuple(tuple(c) for c in lower);upper=tuple(tuple(c) for c in upper)
    for group in (lower,upper):
        if len(set(group))!=len(group) or any(not c or tuple(sorted(set(c)))!=c for c in group):raise ValueError("invalid cells")
    lookup={c:i for i,c in enumerate(lower)}
    sizes=sorted({len(c) for c in lower});rr=[];cc=[];vv=[]
    from math import comb
    work=0
    for j,c in enumerate(upper):
        for k in sizes:
            if k>len(c):continue
            work+=comb(len(c),k)
            if work>max_entries:raise ValueError("incidence enumeration budget exceeded")
            for f in combinations(c,k):
                if f not in lookup:continue
                rr.append(lookup[f]);cc.append(j);vv.append(1. if weight is None else weight(f,c))
    if not np.isfinite(vv).all():raise ValueError("nonfinite physical incidence")
    return sparse.csr_matrix((vv,(rr,cc)),shape=(len(lower),len(upper)))

def incidence_gram(terms,n):
    """Sum I.H W I for explicit Hermitian PSD weights (diagonal only here)."""
    import numpy as np
    from scipy import sparse
    out=sparse.csr_matrix((n,n),dtype=np.complex128)
    for I,w in terms:
        I=sparse.csr_matrix(I);w=np.asarray(w)
        if I.shape[1]!=n or w.shape!=(I.shape[0],) or np.iscomplexobj(w) or not np.isfinite(w).all() or (w<0).any() or not np.isfinite(I.data).all():raise ValueError("invalid incidence Gram term")
        out+=I.conjugate().T@sparse.diags(w)@I
    return out

class CellularSheaf:
    """Covariant face-to-coface maps on a validated simplicial face poset.

    Stalks have cell-dependent dimensions. Cover restriction maps
    R[(face,coface)] go from lower to higher degree. Consistency of every
    diamond is checked separately from the signed coboundary product.
    """
    def __init__(self,chain,stalk_dims,restrictions,*,tol=1e-9,max_entries=1000000):
        import numpy as np
        from scipy import sparse
        from .complex import ChainComplex
        if not isinstance(chain,ChainComplex) or chain.labels is None or not 0<tol<1:raise ValueError("labelled simplicial chain required")
        chain.validate()
        labels=chain.labels;cells={c for g in labels for c in g}
        # Only canonical simplicial orientations are used for signed maps.
        ChainComplex.simplicial(dict(enumerate(labels)))
        if set(stalk_dims)!=cells or any(int(v)!=v or v<1 for v in stalk_dims.values()):raise ValueError("positive stalk dimension required for every cell")
        self.stalk_dims=dict(stalk_dims);self.labels=labels;self.maps={}
        covers={(c[:i]+c[i+1:],c) for c in cells if len(c)>1 for i in range(len(c))}
        if set(restrictions)!=covers:raise ValueError("one map per cover required")
        total=0
        for f,c in covers:
            A=np.asarray(restrictions[f,c])
            if np.iscomplexobj(A) or A.shape!=(stalk_dims[c],stalk_dims[f]) or not np.isfinite(A).all():raise ValueError("invalid restriction")
            total+=A.size
            if total>max_entries:raise ValueError("sheaf block budget exceeded")
            self.maps[f,c]=A.astype(float,copy=True)
        self.max_defect=0.
        from itertools import combinations
        for c in cells:
            if len(c)<3:continue
            for i,j in combinations(range(len(c)),2):
                a=c[:i]+c[i+1:];b=c[:j]+c[j+1:]
                f=tuple(v for t,v in enumerate(c) if t not in (i,j))
                A=self.maps[a,c]@self.maps[f,a];B=self.maps[b,c]@self.maps[f,b]
                err=float(np.linalg.norm(A-B));self.max_defect=max(self.max_defect,err)
                if err>tol*max(1.,np.linalg.norm(A),np.linalg.norm(B)):raise ValueError("sheaf restriction diamond inconsistent")
        dims=[];offsets={}
        for group in labels:
            off=0
            for c in group:offsets[c]=off;off+=stalk_dims[c]
            dims.append(off)
        self.offsets=offsets
        D={}
        for k in range(1,len(labels)):
            rr=[];cc=[];vv=[]
            for c in labels[k]:
                for i in range(len(c)):
                    f=c[:i]+c[i+1:];A=self.maps[f,c];r,s=np.nonzero(A)
                    rr.extend((r+offsets[c]).tolist());cc.extend((s+offsets[f]).tolist());vv.extend(((-1)**i*A[r,s]).tolist())
            D[k]=sparse.csr_matrix((vv,(rr,cc)),shape=(dims[k],dims[k-1]))
        self._D=D
        # Transposed coboundaries form a chain complex; sheaf cohomology
        # dimensions equal the real homology of this dual chain.
        self.dual_chain=ChainComplex(dims,{k:A.T for k,A in D.items()},atol=tol,rtol=tol)
    def coboundary(self,k):
        return self.dual_chain.boundary(k+1).T.tocsr()
    def hodge(self,rank,metrics=None,**options):
        """Hodge with explicitly supplied dual-chain metrics.

        Returned HodgeOperator acts in whitened DUAL coordinates; to use
        sheaf cochains use hodge_cochains below.
        """
        from .complex import HodgeOperator
        return HodgeOperator(self.dual_chain,rank,metrics,**options)

    def hodge_cochains(self,rank,metrics=None,**options):
        """Whitened sheaf cochain Hodge with supplied SPD cochain metrics.

        Dual-chain G^-1 whitening differs by an orthogonal frame for
        non-diagonal metrics. This method returns the dual-coordinate
        operator and explicitly maps cochains to dual via G.
        """
        import numpy as np
        from .complex import CellMetric,HodgeOperator
        metrics={} if metrics is None else metrics
        if set(metrics)-set(range(len(self.dual_chain.dims))):raise ValueError('unknown metric rank')
        M={k:CellMetric(v,self.dual_chain.dim(k),max_dense=options.get('max_dense',2048)) for k,v in metrics.items()}
        inverse={k:1/v.diagonal if v.diagonal is not None else v.solve(np.eye(v.n)) for k,v in M.items()}
        op=HodgeOperator(self.dual_chain,rank,inverse,**options)
        metric=M.get(rank,CellMetric(np.ones(self.dual_chain.dim(rank)),self.dual_chain.dim(rank)))
        return op,metric.apply,metric.solve


class ConsistentRestrictionMaps(nn.Module):
    """Learn shared latent frames with exact path composition.

    R_(f,c)=U_c U_f.T where each U has orthonormal columns.
    Shared-channel partial-isometry family, not all possible sheaves.
    """
    def __init__(self,chain,stalk_dims,latent_rank=1):
        super().__init__()
        from .complex import ChainComplex
        if not isinstance(chain,ChainComplex) or chain.labels is None or not stalk_dims or latent_rank<1 or latent_rank>min(stalk_dims.values()):raise ValueError("invalid shared channel")
        cells=tuple(c for g in chain.labels for c in g)
        if set(cells)!=set(stalk_dims):raise ValueError("stalk mismatch")
        self.chain=chain;self.stalk_dims=dict(stalk_dims);self.cells=cells;self.index={c:i for i,c in enumerate(cells)}
        self.frames=nn.ParameterList([nn.Parameter(torch.randn(stalk_dims[c],latent_rank,dtype=torch.float64)) for c in cells])
        self.covers=tuple((c[:i]+c[i+1:],c) for c in cells if len(c)>1 for i in range(len(c)))
    def forward(self):
        U=[torch.linalg.qr(x,mode="reduced").Q for x in self.frames]
        return {(f,c):U[self.index[c]]@U[self.index[f]].mT for f,c in self.covers}
    def fit(self,targets,*,steps=200,lr=.03):
        if not targets or set(targets)-set(self.covers) or steps<1 or lr<=0:raise ValueError("invalid training data")
        opt=torch.optim.Adam(self.parameters(),lr=lr);history=[]
        for _ in range(steps):
            opt.zero_grad();maps=self();loss=0.
            for k,y in targets.items():
                t=torch.as_tensor(y).to(maps[k])
                if t.shape!=maps[k].shape or not torch.isfinite(t).all():raise ValueError("invalid restriction target")
                loss=loss+(maps[k]-t).square().mean()
            loss=loss/len(targets);loss.backward();opt.step();history.append(float(loss.detach()))
        return tuple(history)
    def sheaf(self,*,tol=1e-8):
        return CellularSheaf(self.chain,self.stalk_dims,{k:v.detach().cpu().numpy() for k,v in self().items()},tol=tol)


class EnergeticSheafModel(nn.Module):
    """Shared descriptor-conditioned restriction frames, SPD cell metrics
    and positive coupling strengths. Cell features must use a declared
    common physical coordinate convention. No learned arbitrary boundary:
    the signed sheaf differential is generated by consistent cover maps.

    A common max_stalk ambient is used by the network; candidates choose
    actual stalk sizes and latent rank. The fidelity input is an explicit
    caller-defined categorical channel, not a new electronic solver.
    """
    def __init__(self,feature_dim,max_stalk,*,width=32,metric_floor=.05,fidelities=("rhf","rks","dmrg","multimodal","observable")):
        super().__init__()
        import math
        if min(feature_dim,max_stalk,width)<1 or not math.isfinite(metric_floor) or metric_floor<=0 or not fidelities or len(set(fidelities))!=len(fidelities):raise ValueError("invalid energetic sheaf model")
        self.feature_dim=feature_dim;self.max_stalk=max_stalk;self.metric_floor=metric_floor;self.fidelities=tuple(fidelities)
        self.encoder=nn.Sequential(nn.Linear(feature_dim+len(fidelities)+3,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.frame=nn.Linear(width,max_stalk*max_stalk)
        self.metric=nn.Linear(width,max_stalk*max_stalk)
        self.strength=nn.Linear(width,1)
        self.double()
    def forward(self,representation,features,stalk_dims,*,latent_rank):
        from .topology_refinement import Representation
        if not isinstance(representation,Representation) or representation.fidelity not in self.fidelities:raise ValueError("unsupported sheaf resolution")
        chain=representation.complex.chain_complex()
        cells=tuple(c for g in chain.labels for c in g)
        if set(features)!=set(cells) or set(stalk_dims)!=set(cells) or not 1<=latent_rank<=representation.rank or any(int(d)!=d or not latent_rank<=d<=self.max_stalk for d in stalk_dims.values()):raise ValueError("feature/stalk/rank mismatch")
        param=next(self.parameters())
        X=torch.stack([torch.as_tensor(features[c],dtype=param.dtype,device=param.device) for c in cells])
        if X.shape!=(len(cells),self.feature_dim) or not torch.isfinite(X).all():raise ValueError("invalid physical descriptors")
        fid=torch.nn.functional.one_hot(torch.tensor(self.fidelities.index(representation.fidelity),device=X.device),len(self.fidelities)).to(X).expand(len(cells),-1)
        controls=X.new_tensor([[len(c),representation.order,representation.rank] for c in cells])
        h=self.encoder(torch.cat((X,fid,controls),dim=1))
        frames={};metrics={};weights={}
        for i,c in enumerate(cells):
            d=stalk_dims[c]
            # Matrix exponential of a skew generator yields a smooth
            # orthogonal frame, avoiding QR sign/rank discontinuities.
            A=self.frame(h[i]).reshape(self.max_stalk,self.max_stalk)[:d,:d]
            U=torch.matrix_exp(A-A.mT)[:,:latent_rank]
            F=self.metric(h[i]).reshape(self.max_stalk,self.max_stalk)[:d,:d]
            frames[c]=U
            metrics[c]=F@F.mT+self.metric_floor*torch.eye(d,device=X.device,dtype=X.dtype)
            weights[c]=torch.nn.functional.softplus(self.strength(h[i])).squeeze()
        maps={(c[:i]+c[i+1:],c):frames[c]@frames[c[:i]+c[i+1:]].mT for c in cells if len(c)>1 for i in range(len(c))}
        return maps,metrics,weights

def energetic_sheaf_quadratic(representation,stalk_dims,maps,metrics,weights,sources,*,max_dofs=512):
    """Differentiable dense reference variational solve for learned sheaves.

    E(x)=1/2 sum x_c^T G_c x_c - sum b_c^T x_c
        +1/2 sum_{active cofaces c} w_c ||x_c-T_fc x_f||^2.
    Closure-only stalks are auxiliary variables with positive local metric;
    closure-only cofaces never contribute a physical coupling penalty.
    All quantities must be in one compatible (possibly nondimensional)
    energy convention. Metrics are cochain inner products AND local
    quadratic stiffnesses in this particular model, not by general identity.
    """
    cells=tuple(sorted(representation.complex.closure,key=lambda c:(len(c),c)))
    offsets={};n=0
    for c in cells:offsets[c]=slice(n,n+stalk_dims[c]);n+=stalk_dims[c]
    if n>max_dofs:raise ValueError("differentiable sheaf solve budget exceeded")
    if set(sources)!=set(cells):raise ValueError("one source per stalk required")
    if any(c not in representation.complex.active and torch.as_tensor(sources[c]).abs().max()>0 for c in cells):raise ValueError("closure-only source would activate auxiliary cell")
    G=torch.block_diag(*(metrics[c] for c in cells))
    b=torch.cat([torch.as_tensor(sources[c]).to(G) for c in cells])
    if b.shape!=(n,) or not torch.isfinite(b).all():raise ValueError("invalid source")
    K=G
    for (f,c),T in maps.items():
        if c not in representation.complex.active:continue
        A=G.new_zeros((stalk_dims[c],n));A[:,offsets[c]]=torch.eye(stalk_dims[c],device=G.device,dtype=G.dtype);A[:,offsets[f]]=-T
        K=K+weights[c]*(A.mT@A)
    x=torch.linalg.solve(K,b)
    return dict(stalks={c:x[s] for c,s in offsets.items()},energy=.5*x@(K@x)-b@x,stiffness=K,source=b,
                residual=torch.linalg.vector_norm(K@x-b)/torch.linalg.vector_norm(b).clamp_min(1e-30),offsets=offsets)


class TransferableSheafCoupling(nn.Module):
    """Shared descriptor-to-operator mixing, independent of orbital count.

    Physical templates have shape (stalk_dim,channels,norb,norb). They
    must be covariant in the declared orbital frame. Shared scalar
    coefficients preserve their orthogonal basis covariance. No orbital
    identity, atom index or fixed molecule size is encoded. Geometry
    derivatives pass through supplied differentiable descriptors/templates.
    """
    def __init__(self,feature_dim,channels,*,width=32,coupling_scale=.2,quartic_floor=.01,beta_scale=.5):
        super().__init__()
        import math
        if min(feature_dim,channels,width)<1 or not all(math.isfinite(x) and x>0 for x in (coupling_scale,quartic_floor,beta_scale)):raise ValueError("invalid coupling model")
        self.feature_dim=feature_dim;self.channels=channels;self.coupling_scale=coupling_scale;self.quartic_floor=quartic_floor;self.beta_scale=beta_scale
        self.net=nn.Sequential(nn.Linear(feature_dim,width),nn.SiLU(),nn.Linear(width,channels+2)).double()
    def forward(self,features,templates):
        if not features or set(features)!=set(templates):raise ValueError("one feature/template per cell required")
        p=next(self.parameters());W={};q={};beta={}
        for c,f in features.items():
            X=torch.as_tensor(f).to(p);A=torch.as_tensor(templates[c]).to(p)
            if X.ndim!=2 or X.shape[1]!=self.feature_dim or A.ndim!=4 or A.shape[:2]!=(len(X),self.channels) or A.shape[-1]!=A.shape[-2] or not torch.isfinite(X).all() or not torch.isfinite(A).all() or not torch.allclose(A,A.mT,atol=1e-12,rtol=0):raise ValueError("invalid descriptor/template chart")
            z=self.net(X)
            W[c]=self.coupling_scale*torch.einsum("ac,acij->aij",torch.tanh(z[:,:self.channels]),A)
            q[c]=torch.nn.functional.softplus(z[:,self.channels])+self.quartic_floor
            beta[c]=self.beta_scale*torch.tanh(z[:,-1])
        return W,q,beta
