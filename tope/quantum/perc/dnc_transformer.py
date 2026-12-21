"""Bounded DNC/Transformer routing over symmetry-resolved electronic generators.

Neural features and memory gates are advisory. Only the native charge-MPS
solver produces physical response; no learned coefficients enter its energy.
NumPy reference, sparse orbital topology and matrix-free screened Hodge head.
"""
from dataclasses import dataclass
from threading import RLock
from typing import Hashable
import numpy as np
from scipy import sparse
try:
    from .block_response import solve_block_response, norm, overlap
    from .correlation_field import densities, _local_expectations, NUMBER
    from .stokes import interval, ScreenedHodge
except ImportError:
    from block_response import solve_block_response, norm, overlap
    from correlation_field import densities, _local_expectations, NUMBER
    from stokes import interval, ScreenedHodge


def softmax(x,axis=-1):
    x=np.asarray(x,float)
    z=np.exp(x-np.max(x,axis=axis,keepdims=True))
    return z/z.sum(axis=axis,keepdims=True)


def bounded(x):
    """Smooth unit-ball descriptor; unlike normalization, defined at zero."""
    x=np.asarray(x,float)
    return x/np.sqrt(1+np.sum(x*x,axis=-1,keepdims=True))


def sigmoid(x):
    return .5*(1+np.tanh(.5*x))


class GeneratorTransformer:
    """One sparse multihead Transformer block and a trainable memory read head.

    Features: spin populations, orbital path coordinate, caller supplied scalar
    environment descriptor, and relative charge/spin sector. Local Q/K/V
    computations use incidences only. A screened 0-cochain Green solve is a
    separate global head. Memory read uses distinct Q, K, V projections.
    The CPU fit_read_head routine trains only the read projections.
    """
    def __init__(self,width=12,heads=3,seed=17,green_shift=1.,green_tolerance=1e-8):
        if (not isinstance(width,int) or not isinstance(heads,int) or heads<1 or
            width<max(heads,4) or width%heads or not np.isfinite(green_shift) or green_shift<=0 or
            not np.isfinite(green_tolerance) or green_tolerance<=0):
            raise ValueError("invalid Transformer dimensions or Green controls")
        self.width=width;self.heads=heads
        self.green_shift=green_shift;self.green_tolerance=green_tolerance
        rng=np.random.default_rng(seed)
        def w(m,n):return rng.normal(size=(m,n))/np.sqrt(m)
        self.input=w(6,width);self.q=w(width,width);self.k=w(width,width)
        self.v=w(width,width);self.out=w(width,width)
        self.global_projection=w(width,width)
        self.ff1=w(width,2*width);self.ff2=w(2*width,width)
        # Identity-aligned prior; read head can be fitted to audited routing labels.
        self.read_q=np.eye(width);self.read_k=np.eye(width)
        self.read_v=np.eye(width)
        self.write_q=np.eye(width);self.write_k=np.eye(width)
        self.write_gate=w(width,1)

    def encode(self,features,incidence=None):
        x=np.asarray(features,float)
        if x.ndim!=2 or x.shape[1]!=6 or len(x)<2 or not np.isfinite(x).all():
            raise ValueError("expected finite (sites,6) descriptors")
        n=len(x)
        D=interval(n) if incidence is None else sparse.csr_matrix(incidence,dtype=float)
        if D.shape[1]!=n or not np.isfinite(D.data).all():
            raise ValueError("invalid incidence")
        # Weighted oriented graph rows: exactly two entries with opposite signs.
        D.eliminate_zeros()
        if (np.any(np.diff(D.indptr)!=2) or
            not np.allclose(np.asarray(D.sum(axis=1)).ravel(),0,atol=1e-12)):
            raise ValueError("incidence must contain oriented weighted edges")
        unsigned=abs(D)
        adj=(unsigned.T@unsigned).tocsr()
        adj.setdiag(1.);adj.eliminate_zeros()
        x=np.tanh(x@self.input)
        q=(x@self.q).reshape(n,self.heads,-1)
        k=(x@self.k).reshape(n,self.heads,-1)
        v=(x@self.v).reshape(n,self.heads,-1)
        local=np.zeros_like(v)
        # At most O(|edges|*width) for sparse graph; no all-to-all site attention.
        for i in range(n):
            j=adj.indices[adj.indptr[i]:adj.indptr[i+1]]
            scores=np.einsum("hd,jhd->hj",q[i],k[j])/np.sqrt(q.shape[-1])
            local[i]=np.einsum("hj,jhd->hd",softmax(scores),v[j])
        green,certificate=ScreenedHodge(None,D,n,self.green_shift).inverse(
            x,self.green_tolerance)
        fused=x+local.reshape(n,-1)@self.out+green@self.global_projection
        tokens=bounded(fused+np.tanh(fused@self.ff1)@self.ff2)
        return tokens,certificate

    def read(self,queries,keys):
        q=np.asarray(queries,float);k=np.asarray(keys,float)
        if q.ndim!=2 or k.ndim!=2 or q.shape[1]!=self.width or k.shape[1]!=self.width:
            raise ValueError("invalid read dimensions")
        if not len(k):
            return np.zeros((len(q),0)),np.zeros_like(q)
        if not np.isfinite(q).all() or not np.isfinite(k).all():
            raise ValueError("nonfinite read")
        logits=(q@self.read_q)@(k@self.read_k).T/np.sqrt(self.width)
        weights=softmax(logits)
        return weights,weights@(k@self.read_v)

    def read_loss_gradient(self,queries,keys,targets):
        """Smooth cross-entropy gradient of distinct Q and K read projections."""
        q=np.asarray(queries,float);k=np.asarray(keys,float);y=np.asarray(targets,float)
        if (not len(q) or not len(k) or y.shape!=(len(q),len(k)) or
            not np.isfinite(y).all() or np.any(y<0) or not np.allclose(y.sum(1),1)):
            raise ValueError("targets must be probability rows over compatible slots")
        if (q.ndim!=2 or k.ndim!=2 or q.shape[1]!=self.width or k.shape[1]!=self.width
            or not np.isfinite(q).all() or not np.isfinite(k).all()):
            raise ValueError("invalid training features")
        Q=q@self.read_q;K=k@self.read_k;scale=np.sqrt(self.width)
        logits=Q@K.T/scale;shifted=logits-logits.max(1,keepdims=True)
        logp=shifted-np.log(np.exp(shifted).sum(1,keepdims=True))
        prob=np.exp(logp);d=(prob-y)/len(q)/scale
        return float(-np.sum(y*logp)/len(q)),q.T@d@K,k.T@d.T@Q

    def fit_read_head(self,queries,keys,targets,steps=50,learning_rate=.2):
        """Supervised, continuous read-head update; no training in force evaluation."""
        if not isinstance(steps,int) or steps<0 or not np.isfinite(learning_rate) or learning_rate<=0:
            raise ValueError("invalid training controls")
        losses=[]
        for _ in range(steps):
            loss,dq,dk=self.read_loss_gradient(queries,keys,targets)
            losses.append(loss)
            self.read_q-=learning_rate*dq;self.read_k-=learning_rate*dk
        losses.append(self.read_loss_gradient(queries,keys,targets)[0])
        return losses

    def propose_key(self,tokens,participation):
        """Reverse attention: physical support queries site tokens; gated write."""
        p=np.asarray(participation,float)
        if p.shape!=(len(tokens),) or not np.isfinite(p).all() or np.any(p<0):
            raise ValueError("invalid participation")
        base=(p@tokens)/(p.sum()+1e-15) if p.sum()>1e-14 else tokens.mean(0)
        logits=(base@self.write_q)@(tokens@self.write_k).T/np.sqrt(self.width)
        if p.sum()>1e-14:
            logits+=np.log(p/p.max()+1e-8)
        weights=softmax(logits)
        key=bounded(weights@tokens)
        gate=float(sigmoid((key@self.write_gate).item()))
        return key,gate


@dataclass(frozen=True)
class Entry:
    slot: int
    address: tuple
    key: np.ndarray
    state: object
    last_used: int
    reads: int
    residual: float
    parent: object=None


@dataclass(frozen=True)
class Snapshot:
    version: int
    entries: tuple


def _copy_entry(entry):
    return Entry(entry.slot,entry.address,entry.key.copy(),entry.state.copy(),
                 entry.last_used,entry.reads,entry.residual,entry.parent)


def _bytes(state,key):
    return sum(a.nbytes for a in (*state.tensors,*state.charges))+key.nbytes


class GeneratorMemory:
    """Versioned, bounded MPS memory. Writes are discrete certified transactions.

    Address contains an explicit caller-managed orbital-frame identifier,
    orbital count and particle/spin sector. Keys can be softly updated;
    wavefunctions are never erased/added elementwise. A single parent id
    records a temporal write link; evictions remove dangling links.
    """
    def __init__(self,capacity=64,max_bytes=32_000_000,duplicate_tolerance=1e-8):
        if (not isinstance(capacity,int) or capacity<1 or not isinstance(max_bytes,int)
            or max_bytes<1 or not 0<=duplicate_tolerance<1):
            raise ValueError("invalid memory budget")
        self.capacity=capacity;self.max_bytes=max_bytes
        self.duplicate_tolerance=duplicate_tolerance
        self._entries=[];self._version=0;self._next_slot=0;self._lock=RLock()

    @staticmethod
    def address(frame,state):
        if frame is None or not isinstance(frame,Hashable):
            raise ValueError("explicit hashable orbital frame required")
        return frame,len(state.tensors),state.sector

    def snapshot(self,frame,state):
        address=self.address(frame,state)
        with self._lock:
            return Snapshot(self._version,tuple(_copy_entry(e) for e in self._entries
                                                if e.address==address))

    @property
    def stats(self):
        with self._lock:
            return {"version":self._version,"slots":len(self._entries),
                    "bytes":sum(_bytes(e.state,e.key) for e in self._entries)}

    def commit(self,snapshot,frame,ground,result,proposals,read_slots=(),*,tolerance):
        """Snapshot -> propose -> validate -> commit, stale snapshots rejected.

        Only accepted native response results can commit. residual metadata is
        historical, and does not certify a future Hamiltonian.
        """
        address=self.address(frame,ground)
        residual=np.asarray(result.residuals,float)
        if (not np.isfinite(tolerance) or tolerance<=0 or not result.converged or
            not residual.size or not np.isfinite(residual).all() or np.any(residual<0)
            or residual.max()>tolerance or not np.isfinite(result.reference_residual)):
            raise ValueError("unresolved response cannot write memory")
        if len(proposals)!=len(result.generators):
            raise ValueError("one proposal required per generator")
        prepared=[]
        # Validate the entire proposal batch before mutating any state.
        for state,(key,gate) in zip(result.generators,proposals):
            state=state.copy().validate();key=np.asarray(key,float)
            if (self.address(frame,state)!=address or key.ndim!=1 or not key.size
                or not np.isfinite(key).all() or np.linalg.norm(key)>1+1e-12
                or not np.isfinite(gate) or not 0<=gate<=1
                or abs(norm(state)-1)>1e-7):
                raise ValueError("invalid generator/key/write gate")
            prepared.append((state,key.copy(),float(gate)))
        with self._lock:
            if snapshot.version!=self._version:
                return {"committed":False,"reason":"stale_snapshot","new":0,"merged":0,"evicted":0}
            # Staging list, only replacing entries; snapshot readers see no partial writes.
            entries=list(self._entries);tick=self._version+1;next_slot=self._next_slot
            selected=set(read_slots)&{e.slot for e in entries if e.address==address}
            entries=[Entry(e.slot,e.address,e.key,e.state,tick if e.slot in selected else e.last_used,
                           e.reads+int(e.slot in selected),e.residual,e.parent) for e in entries]
            counts={"committed":True,"new":0,"merged":0,"evicted":0,"skipped":0}
            parent=min(selected) if selected else None
            for state,key,gate in prepared:
                size=_bytes(state,key)
                if size>self.max_bytes:
                    counts["skipped"]+=1;continue
                same=[(i,e) for i,e in enumerate(entries) if e.address==address
                      and e.key.shape==key.shape]
                duplicate=next(((i,e) for i,e in same
                    if abs(overlap(e.state,state))>=1-self.duplicate_tolerance),None)
                if duplicate is not None:
                    i,e=duplicate
                    # Convex key update is norm-bounded; preserve original certified MPS.
                    updated=(1-gate)*e.key+gate*key
                    entries[i]=Entry(e.slot,address,updated,e.state,tick,e.reads,
                                     e.residual,e.parent)
                    counts["merged"]+=1;continue
                while entries and (len(entries)>=self.capacity or
                        sum(_bytes(e.state,e.key) for e in entries)+size>self.max_bytes):
                    victim=min(entries,key=lambda e:(e.last_used,e.reads,e.slot))
                    entries=[e for e in entries if e.slot!=victim.slot];counts["evicted"]+=1
                entries.append(Entry(next_slot,address,key,state,tick,0,float(residual.max()),parent))
                parent=next_slot;next_slot+=1;counts["new"]+=1
            live={e.slot for e in entries}
            self._entries=[Entry(e.slot,e.address,e.key,e.state,e.last_used,e.reads,e.residual,
                                 e.parent if e.parent in live and e.parent!=e.slot else None)
                           for e in entries]
            self._version=tick;self._next_slot=next_slot
            return counts


def site_features(ground,environment=None):
    n=len(ground.tensors);pop=densities(ground)
    env=np.zeros(n) if environment is None else np.asarray(environment,float)
    if env.shape!=(n,) or not np.isfinite(env).all():
        raise ValueError("environment must have one finite scalar per orbital")
    up,down=ground.sector
    return np.column_stack((pop,np.linspace(-1,1,n),np.tanh(env),
                            np.full(n,up/n),np.full(n,down/n)))


def source_support(source):
    """Cheap local MPO descriptor, not a physical response or gauge invariant."""
    I=np.eye(4)
    out=[]
    for w in source.cores:
        tr=np.trace(w,axis1=-2,axis2=-1)/4
        out.append(np.linalg.norm(w-tr[...,None,None]*I))
    out=np.array(out)
    return out/out.sum() if out.sum()>1e-15 else np.full(len(out),1/len(out))


def source_signature(source):
    """Heuristic charge/spin/off-diagonal operator character in fixed orbital frame."""
    I=np.eye(4)
    C=NUMBER[0]+NUMBER[1]-I;S=NUMBER[0]-NUMBER[1]
    charge=spin=transfer=0.
    for w in source.cores:
        charge+=np.linalg.norm(np.einsum("abpq,pq->ab",w,C))**2
        spin+=np.linalg.norm(np.einsum("abpq,pq->ab",w,S))**2
        diag=np.einsum("abpp,pq->abpq",w,I)
        transfer+=np.linalg.norm(w-diag)**2
    x=np.sqrt([charge,spin,transfer])
    return x/np.linalg.norm(x) if np.linalg.norm(x)>1e-14 else np.zeros(3)


def channel_key(context,signature):
    """Reserve three coordinates for operator character, independent of geometry."""
    out=np.array(context,copy=True);out[..., -3:]=signature
    return bounded(out)


def generator_signature(transitions):
    # Local charge/spin transition matrix elements are phase invariant in norm.
    # Unresolved local transition character is routed to the nonlocal/other group.
    t=np.asarray(transitions)
    c=np.linalg.norm(t[:,0]+t[:,1]);s=np.linalg.norm(t[:,0]-t[:,1])
    if np.hypot(c,s)<1e-10:return np.array([0.,0.,1.])
    return np.array([c,s,0.])/np.hypot(c,s)


@dataclass
class DNCResponse:
    response: object
    diagnostics: dict


class DNCTransformer:
    """Native solver controller: retrieved generators are proposals, not answers."""
    def __init__(self,controller=None,memory=None,top_k=24):
        if not isinstance(top_k,int) or top_k<0:raise ValueError("invalid retrieval budget")
        self.controller=GeneratorTransformer() if controller is None else controller
        self.memory=GeneratorMemory() if memory is None else memory
        self.top_k=top_k

    def solve(self,mpo,ground,sources,*,frame,environment=None,incidence=None,
              source_weights=None,write=True,max_susceptibility_error=None,
              collect_training=False,**options):
        if not sources or any(o.n!=mpo.n for o in sources) or len(ground.tensors)!=mpo.n:
            raise ValueError("incompatible electronic problem")
        if any(x in options for x in ("warm_generators","seed_sources","enrich_residual")):
            raise ValueError("warm basis policy belongs to DNCTransformer")
        tolerance=options.get("tolerance",1e-7)
        max_basis=options.get("max_basis",24)
        if not isinstance(max_basis,int) or max_basis<1 or not np.isfinite(tolerance) or tolerance<=0:
            raise ValueError("invalid solver budget")
        if max_susceptibility_error is not None and (
            not np.isfinite(max_susceptibility_error) or max_susceptibility_error<=0 or
            options.get("gap_lower_bound") is None):
            raise ValueError("susceptibility bound budget requires independent gap")
        ground.validate()
        tokens,green=self.controller.encode(site_features(ground,environment),incidence)
        if source_weights is None:
            weights=np.stack([source_support(o) for o in sources])
        else:
            weights=np.asarray(source_weights,float)
            if (weights.shape!=(len(sources),mpo.n) or not np.isfinite(weights).all()
                or np.any(weights<0) or np.any(weights.sum(1)<=0)):
                raise ValueError("invalid source support")
            weights=weights/weights.sum(1,keepdims=True)
        signatures=np.stack([source_signature(o) for o in sources])
        queries=channel_key(weights@tokens,signatures)
        snapshot=self.memory.snapshot(frame,ground)
        entries=[e for e in snapshot.entries if e.key.shape==(self.controller.width,)
                 and e.state.rank<=options.get("max_rank",32)]
        keys=np.stack([e.key for e in entries]) if entries else np.empty((0,self.controller.width))
        read,context=self.controller.read(queries,keys)
        # Multiple perturbations can activate different memory slots; deterministic top-k.
        ordering=np.argsort(-read.max(0),kind="stable") if entries else []
        selected=[entries[int(i)] for i in ordering[:min(self.top_k,max_basis)]]
        attempts=[];result=None
        def acceptable(r):
            return bool(r.converged and (max_susceptibility_error is None or
                (r.susceptibility_error_bound is not None and
                 r.susceptibility_error_bound<=max_susceptibility_error)))
        def trial(label,**overrides):
            # Pass only validated physical results back to memory.
            r=solve_block_response(mpo,ground,sources,**(options|overrides))
            attempts.append({"mode":label,"converged":acceptable(r),
                             "iterations":len(r.history),"rank":len(r.generators),
                             "residual":float(np.max(r.residuals))})
            return r
        if selected:
            try:
                result=trial("retrieve",warm_generators=[e.state for e in selected],
                             seed_sources=False,enrich_residual=False)
            except (ValueError,np.linalg.LinAlgError) as exc:
                attempts.append({"mode":"retrieve","converged":False,"reason":str(exc)})
            if result is None or not acceptable(result):
                # Reserve at least half of basis budget for independent physical sources.
                warm=[e.state for e in selected[:max_basis//2]]
                if warm:
                    try:result=trial("refine",warm_generators=warm)
                    except (ValueError,np.linalg.LinAlgError) as exc:
                        result=None;attempts.append({"mode":"refine","converged":False,"reason":str(exc)})
        if result is None or not acceptable(result):
            result=trial("compute")
        write_result={"committed":False,"reason":"disabled" if not write else "unresolved"}
        if write and acceptable(result):
            proposals=[]
            for g in result.generators:
                # Phase-invariant local transition weights from native MPS contractions.
                transitions=_local_expectations(ground.tensors,g.tensors)
                participation=np.linalg.norm(transitions,axis=1)
                key,gate=self.controller.propose_key(tokens,participation)
                proposals.append((channel_key(key,generator_signature(transitions)),gate))
            write_result=self.memory.commit(snapshot,frame,ground,result,proposals,
                                             [e.slot for e in selected],tolerance=tolerance)
        training=None
        if collect_training and acceptable(result) and entries and result.generators:
            # Physical supervision: slot overlap with the audited correction vectors.
            # Only small overlap/coefficient matrices; no determinant vectors.
            overlaps=np.array([[overlap(e.state,g) for g in result.generators]
                               for e in entries])
            relevance=np.abs(overlaps@result.coefficients).T**2
            valid=relevance.sum(1)>1e-20
            training={"queries":queries[valid].copy(),"keys":keys.copy(),
                      "targets":relevance[valid]/relevance[valid].sum(1,keepdims=True)}
        return DNCResponse(result,{"accepted":acceptable(result),"attempts":attempts,
             "selected_slots":[e.slot for e in selected],"compatible_slots":len(entries),
             "green":green,"read_weights":read,"read_context":context,
             "write":write_result,"memory":self.memory.stats,"training":training})
