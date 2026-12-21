"""Shared PERC instruction controller; learned decisions are proposals.

Only native contractions evaluate physical residuals. No mutable controller
state is used as a differentiable potential.
"""
from collections import OrderedDict, Counter
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from types import MappingProxyType
from time import perf_counter
import numpy as np
try:
    from .correlation_field import ChargeMPO, ChargeMPS, solve_correlation_field, Q
    from .block_response import solve_block_response, norm, overlap, round_state, scale
    from .symmetry_blocks import CompiledMPO
    from .density_fitted_blocks import density_fitted_charge_mpo
    from .dnc_transformer import (DNCTransformer, softmax, site_features, channel_key,
                                  generator_signature, _local_expectations)
except ImportError:
    from correlation_field import ChargeMPO, ChargeMPS, solve_correlation_field, Q
    from block_response import solve_block_response, norm, overlap, round_state, scale
    from symmetry_blocks import CompiledMPO
    from density_fitted_blocks import density_fitted_charge_mpo
    from dnc_transformer import (DNCTransformer, softmax, site_features, channel_key,
                                 generator_signature, _local_expectations)


def fingerprint(*arrays, tag=""):
    h=sha256(str(tag).encode())
    for a in arrays:
        a=np.ascontiguousarray(a)
        h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()


def operator_id(mpo):
    return fingerprint(*mpo.cores,*mpo.charges,tag=("MPO",mpo.operator_error_bound))


def state_id(state):
    return fingerprint(*state.tensors,*state.charges,tag="MPS")


class _CachedCompiled(CompiledMPO):
    def __init__(self,mpo,owner,key):
        super().__init__(mpo);self.owner=owner;self.key=key
        for a in self.charges:a.flags.writeable=False
        for op in self.blocks:
            for a in op.values():a.flags.writeable=False
        self.blocks=tuple(MappingProxyType(b) for b in self.blocks)

    def element(self,bra,ket):
        key=(self.key,state_id(bra),state_id(ket))
        value=self.owner._get(("element",key))
        if value is not None:return value
        value=super().element(bra,ket)
        self.owner._put(("element",key),value,256)
        return value


class OperatorMemory:
    """Bounded content-addressed Hamiltonian, DF construction and matrix elements.

    No cached environment crosses a changed tensor or integral digest. Sweep
    prefixes/suffixes are still incrementally invalidated by native SweepCache.
    Byte bound counts numerical payload + estimated per-element metadata;
    excludes Python allocator overhead and caller-owned copies.
    """
    def __init__(self,max_bytes=32_000_000,max_entries=4096):
        if max_bytes<1 or max_entries<1:raise ValueError("invalid cache budget")
        self.max_bytes=max_bytes;self.max_entries=max_entries
        self._items=OrderedDict();self._bytes=0;self.hits=0;self.misses=0;self._lock=RLock()

    def _get(self,key):
        with self._lock:
            if key not in self._items:self.misses+=1;return None
            self.hits+=1;self._items.move_to_end(key);return self._items[key][0]

    def _put(self,key,value,size):
        if size>self.max_bytes:return
        with self._lock:
            if key in self._items:self._bytes-=self._items.pop(key)[1]
            while self._items and (self._bytes+size>self.max_bytes or len(self._items)>=self.max_entries):
                self._bytes-=self._items.popitem(last=False)[1][1]
            self._items[key]=(value,size);self._bytes+=size

    @property
    def stats(self):
        with self._lock:return dict(entries=len(self._items),bytes=self._bytes,hits=self.hits,misses=self.misses)

    def compile(self,mpo):
        key=operator_id(mpo);compiled=self._get(("compiled",key))
        if compiled is None:
            compiled=_CachedCompiled(mpo,self,key)
            size=sum(a.nbytes for a in compiled.charges)+sum(a.nbytes+128 for b in compiled.blocks for a in b.values())
            self._put(("compiled",key),compiled,size)
        return compiled

    def density_fitted(self,h,factors,**options):
        key=("df",fingerprint(h,factors,tag=tuple(sorted(options.items()))))
        op=self._get(key)
        if op is None:
            op=density_fitted_charge_mpo(h,factors,**options)
            self._put(key,op,sum(a.nbytes for a in (*op.cores,*op.charges)))
        # Do not hand out arrays aliased to cached numerical payload.
        return ChargeMPO(tuple(a.copy() for a in op.cores),tuple(a.copy() for a in op.charges),op.operator_error_bound)


@dataclass(frozen=True)
class OrbitalTransport:
    """Explicit source→target one-particle unitary as adjacent gates.

    Each gate (i,U) maps creation coefficients on (i,i+1) by U, for both
    spins. The Fock lift uses exterior minors including fermionic swap signs.
    """
    source: object
    target: object
    gates: tuple

    @classmethod
    def from_unitary(cls,source,target,unitary):
        """Factor a full spatial-orbital unitary into adjacent Givens gates."""
        U=np.asarray(unitary,complex)
        if U.ndim!=2 or U.shape[0]!=U.shape[1] or len(U)<2 or not np.isfinite(U).all() or not np.allclose(U.conj().T@U,np.eye(len(U)),atol=1e-12,rtol=0):
            raise ValueError("expected unitary orbital map")
        A=U.copy();n=len(A);rot=[]
        for j in range(n-1):
            for i in reversed(range(j+1,n)):
                a,b=A[i-1,j],A[i,j];r=np.hypot(abs(a),abs(b))
                if r<1e-15:continue
                G=np.array([[a.conjugate(),b.conjugate()],[-b,a]])/r
                A[i-1:i+1]=G@A[i-1:i+1]
                rot.append((i-1,G.conj().T))
        phase=np.diag(A)
        gates=[]
        for i,v in enumerate(phase):
            k=min(i,n-2);D=np.eye(2,dtype=complex);D[i-k,i-k]=v/abs(v)
            gates.append((k,D))
        gates.extend(reversed(rot))
        return cls(source,target,tuple(gates))

    @classmethod
    def from_overlap(cls,source,target,cross_overlap,*,subspace_tolerance=1e-10):
        """Polar gauge alignment for effectively identical orthonormal spans.

        cross_overlap[p,q]=<target p|source q>. Reject genuine active-space
        changes; the polar factor is not an isometric Fock-space map in that case.
        """
        X=np.asarray(cross_overlap)
        if X.ndim!=2 or X.shape[0]!=X.shape[1] or len(X)<2 or not np.isfinite(X).all() or not 0<=subspace_tolerance<=1e-6:
            raise ValueError("invalid overlap chart")
        u,s,v=np.linalg.svd(X)
        if np.max(abs(s-1))>subspace_tolerance:raise ValueError("active orbital subspaces differ")
        return cls.from_unitary(source,target,u@v)

    def apply(self,state,max_rank=32,tolerance=1e-8):
        if self.source==self.target:raise ValueError("transport must name distinct frames")
        if max_rank<1 or tolerance<0 or not np.isfinite(tolerance):raise ValueError("invalid transport controls")
        out=state.copy().validate();original_norm=norm(out)
        if not np.isclose(original_norm,1.,rtol=0.,atol=1e-8):raise ValueError("transport expects normalized MPS")
        error=0.
        if out.rank>max_rank:raise ValueError("input exceeds transport rank budget")
        for i,U in self.gates:
            U=np.asarray(U,complex)
            if not 0<=i<len(out.tensors)-1 or U.shape!=(2,2) or not np.isfinite(U).all() or not np.allclose(U.conj().T@U,np.eye(2),atol=1e-12,rtol=0):
                raise ValueError("invalid adjacent orbital unitary")
            # Only 4 spin orbitals (two sites), not a system Fock vector.
            single=np.kron(U,np.eye(2))
            occ=[tuple(k for k in range(4) if ((p+4*q)>>k)&1) for p in range(4) for q in range(4)]
            gate=np.zeros((16,16),complex)
            for a,I in enumerate(occ):
                for b,J in enumerate(occ):
                    if len(I)==len(J) and all(sum(k%2==s for k in I)==sum(k%2==s for k in J) for s in (0,1)):
                        gate[a,b]=np.linalg.det(single[np.ix_(I,J)]) if I else 1.
            theta=np.einsum("apb,bqc->apqc",out.tensors[i],out.tensors[i+1])
            new=np.einsum("prqs,aqsi->apri",gate.reshape(4,4,4,4),theta)
            # Split exactly locally (no normalization of virtual environments).
            dl,_,_,dr=new.shape
            rows=(out.charges[i][:,None,:]+Q[None,:,:]).reshape(-1,2)
            cols=(out.charges[i+2][None,:,:]-Q[:,None,:]).reshape(-1,2)
            try:from .symmetry_blocks import sector_svd
            except ImportError:from symmetry_blocks import sector_svd
            pieces=[x for x in sector_svd(new.reshape(dl*4,4*dr),rows,cols) if x[0]>0]
            a=np.zeros((dl*4,len(pieces)),complex);b=np.zeros((len(pieces),4*dr),complex)
            for j,(s,q,ix,jx,u,v) in enumerate(pieces):a[ix,j]=u;b[j,jx]=s*v
            out.tensors[i:i+2]=[a.reshape(dl,4,-1),b.reshape(-1,4,dr)]
            out.charges[i+1]=np.array([x[1] for x in pieces])
            # Use actual global MPS overlap error from round, not local tails
            # in a noncanonical gauge. Sum errors by the triangle inequality.
            truncated=round_state(out,max_rank,cutoff=0.)
            try:from .block_response import add
            except ImportError:from block_response import add
            difference=norm(add(out,truncated,-1,10_000_000))
            error+=difference
            out=truncated
        if norm(out)<=1e-14:raise ValueError("transport annihilated state")
        error+=abs(norm(out)-1)
        out=scale(out,1/norm(out)).validate()
        return out,dict(error_bound=float(error),accepted=bool(error<=tolerance),sector=out.sector)


class RankAllocator:
    """Learns per-interface multiplicities from certified variational sweeps."""
    def __init__(self,capacity=32):
        if capacity<1:raise ValueError("invalid rank history capacity")
        self.capacity=capacity;self.entries=OrderedDict()

    def propose(self,frame,n,sector,max_rank):
        key=(frame,n,sector);value=self.entries.get(key)
        if value is None:return 1,None
        self.entries.move_to_end(key)
        rank,hints=value
        return min(max_rank,rank),[dict(x) for x in hints]

    def observe(self,frame,result):
        c=result.certificate
        # Only independently ground-certified results supervise allocation.
        if not c.ground_certified:return False
        key=(frame,len(result.state.tensors),result.state.sector)
        self.entries[key]=(result.state.rank,[Counter(map(tuple,q)) for q in result.state.charges[1:-1]])
        self.entries.move_to_end(key)
        while len(self.entries)>self.capacity:self.entries.popitem(last=False)
        return True


class InstructionPolicy:
    """Trainable softmax cost/feasibility policy; inference never authorizes physics."""
    actions=("compute","retrieve","communicate","reconstruct")
    def __init__(self):
        self.weights=np.zeros((5,4));self.samples=0

    def probabilities(self,features):
        return softmax(np.asarray(features,float)@self.weights)

    def learn(self,features,trials,steps=12,rate=.3):
        feasible=[a for a in trials if a["accepted"]]
        if not feasible:return None
        # Elapsed wall time measured over actual solver attempts.
        winner=min(feasible,key=lambda a:a["seconds"])["mode"]
        y=np.eye(4)[self.actions.index(winner)];x=np.asarray(features,float)
        before=-np.log(max(self.probabilities(x)@y,1e-300))
        for _ in range(steps):self.weights-=rate*np.outer(x,self.probabilities(x)-y)
        self.samples+=1
        return dict(target=winner,loss_before=float(before),loss_after=float(-np.log(max(self.probabilities(x)@y,1e-300))))


@dataclass(frozen=True)
class InstructionResult:
    response: object
    diagnostics: dict


class PhysicalInstructionEngine:
    """One controller for EN, response and CCANN proposals."""
    def __init__(self,dnc=None,operators=None,rank_allocator=None,policy=None):
        self.dnc=DNCTransformer() if dnc is None else dnc
        self.operators=OperatorMemory() if operators is None else operators
        self.ranks=RankAllocator() if rank_allocator is None else rank_allocator
        self.policy=InstructionPolicy() if policy is None else policy

    def ground(self,mpo,occupations,*,frame,**options):
        seed=ChargeMPS.product(occupations)
        rank,hints=self.ranks.propose(frame,mpo.n,seed.sector,options.get("max_rank",32))
        options.setdefault("initial_rank",rank);options.setdefault("sector_hints",hints)
        result=solve_correlation_field(mpo,occupations,operator_cache=self.operators,**options)
        self.ranks.observe(frame,result)
        return result

    def solve(self,mpo,ground,sources,*,frame,transport=None,explore=False,
              max_susceptibility_error=None,environment=None,incidence=None,**options):
        tolerance=options.get("tolerance",1e-7);max_rank=options.get("max_rank",32)
        budget=options.get("max_basis",24)
        if max_susceptibility_error is not None and (not np.isfinite(max_susceptibility_error) or max_susceptibility_error<=0 or options.get("gap_lower_bound") is None):
            raise ValueError("response error budget requires independent gap")
        if any(x in options for x in ("warm_generators","seed_sources","enrich_residual","operator_cache")):
            raise ValueError("instruction engine owns response routing")
        options=dict(options,operator_cache=self.operators)
        snap=self.dnc.memory.snapshot(frame,ground)
        warm_entries=[e for e in snap.entries if e.state.rank<=max_rank][:budget]
        warm=[e.state for e in warm_entries]
        moved=[];transport_rejections=[]
        if transport is not None:
            if transport.target!=frame:raise ValueError("transport target does not match query")
            previous=self.dnc.memory.snapshot(transport.source,ground)
            for e in previous.entries[:budget]:
                try:
                    v,audit=transport.apply(e.state,max_rank,tolerance)
                    if audit["accepted"]:moved.append(v)
                    else:transport_rejections.append(dict(slot=e.slot,error_bound=audit["error_bound"]))
                except ValueError as exc:
                    transport_rejections.append(dict(slot=e.slot,reason=str(exc)))
        # Separate exact-frame lookup, transported reconstruction and global
        # graph-attention proposal. All re-solve current projected equations.
        available={"compute":True,"retrieve":bool(warm),"communicate":bool(warm),
                   "reconstruct":bool(moved or warm)}
        x=np.array([1.,min(1.,mpo.n/20),len(warm)/max(1,budget),
                    len(moved)/max(1,budget),min(1.,len(sources)/20)])
        p=self.policy.probabilities(x)
        order=[self.policy.actions[i] for i in np.argsort(-p,kind="stable") if available[self.policy.actions[i]]]
        results={};trials=[];reads={};attention_batch=None
        def accepted(r):
            return bool(r.converged and (max_susceptibility_error is None or
              (r.susceptibility_error_bound is not None and r.susceptibility_error_bound<=max_susceptibility_error)))
        for mode in order:
            start=perf_counter()
            try:
                if mode=="communicate":
                    d=self.dnc.solve(mpo,ground,sources,frame=frame,environment=environment,incidence=incidence,
                                     write=False,max_susceptibility_error=max_susceptibility_error,collect_training=explore,**options)
                    r=d.response
                    reads[mode]=d.diagnostics["selected_slots"]
                    if d.diagnostics["accepted"]:attention_batch=d.diagnostics["training"]
                else:
                    kw=({"warm_generators":warm,"seed_sources":False,"enrich_residual":False}
                        if mode=="retrieve" else
                        {"warm_generators":(moved+warm)[:max(0,budget//2)]}
                        if mode=="reconstruct" else {})
                    r=solve_block_response(mpo,ground,sources,**(options|kw))
                    reads[mode]=[e.slot for e in warm_entries] if mode in ("retrieve","reconstruct") else []
                ok=accepted(r);results[mode]=r
                trials.append(dict(mode=mode,accepted=ok,seconds=perf_counter()-start,
                                   residual=float(max(r.residuals)),iterations=len(r.history),rank=len(r.generators)))
                if mode=="communicate":trials[-1]["attention_attempts"]=d.diagnostics["attempts"]
                if ok and not explore:break
            except (ValueError,np.linalg.LinAlgError,RuntimeError) as exc:
                trials.append(dict(mode=mode,accepted=False,seconds=perf_counter()-start,reason=str(exc)))
        valid=[a for a in trials if a["accepted"]]
        training=self.policy.learn(x,trials) if explore else None
        if training is not None and attention_batch is not None and len(attention_batch["targets"]):
            losses=self.dnc.controller.fit_read_head(**attention_batch,steps=12,learning_rate=.2)
            training["read_head_loss_before"]=float(losses[0]);training["read_head_loss_after"]=float(losses[-1])
        chosen=(min(valid,key=lambda a:a["seconds"]) if explore and valid else valid[0] if valid else None)
        device_warning=None
        if chosen is None:
            if not results:raise ValueError("all physical routes failed: "+str(trials))
            r=results.get("compute",next(iter(results.values())))
            written={"committed":False,"reason":"unresolved"}
        else:
            r=results[chosen["mode"]]
            tokens,_=self.dnc.controller.encode(site_features(ground,environment),incidence)
            proposals=[]
            for g in r.generators:
                transitions=_local_expectations(ground.tensors,g.tensors)
                key,gate=self.dnc.controller.propose_key(tokens,np.linalg.norm(transitions,axis=1))
                proposals.append((channel_key(key,generator_signature(transitions)),gate))
            written=self.dnc.memory.commit(snap,frame,ground,r,proposals,reads.get(chosen["mode"],()),tolerance=tolerance)
            device=getattr(self.dnc.controller,"device_memory",None)
            if device is not None and written.get("committed"):
                try:
                    for g in r.generators:device.blocks(g)
                except RuntimeError as exc:
                    device_warning=str(exc)
        # Singular values of the physical response map B→chi, obtained
        # from the small coefficient/overlap Gram matrix (no Fock vectors).
        if r.generators:
            G=np.array([[overlap(a,b) for b in r.generators] for a in r.generators])
            gram=r.coefficients.conj().T@G@r.coefficients
            spectrum=np.sqrt(np.maximum(0,np.linalg.eigvalsh((gram+gram.conj().T)/2)))[::-1]
        else:spectrum=np.zeros(len(sources))
        spread=None
        if len(valid)>1:
            base=results[valid[0]["mode"]].susceptibility
            spread=float(max(np.linalg.norm(results[a["mode"]].susceptibility-base,2) for a in valid))
        return InstructionResult(r,dict(accepted_route_susceptibility_spread=spread,response_singular_values=spectrum.tolist(),accepted=bool(valid),selected=None if chosen is None else chosen["mode"],
            trials=trials,training=training,transported=len(moved),transport_rejections=transport_rejections,device_warning=device_warning,probabilities=p.tolist(),write=written,
            operator_cache=self.operators.stats,memory=self.dnc.memory.stats))


class FrozenCCANNWeights:
    """Fit a frozen chart from audited response descriptors to teacher weights.

    Caller defines one fixed ordered source chart and supplies independent
    reference weights for the same named CCANN parameter(s). Held-out weight
    error is checked; it is NOT a molecular energy/force certificate.
    """
    def __init__(self,source_chart,coefficients,shapes,error):
        self.source_chart=tuple(source_chart);self._coefficients=coefficients.copy()
        self._coefficients.flags.writeable=False
        self.shapes=tuple(shapes);self.validation_error=error

    @staticmethod
    def _features(items,source_chart):
        rows=[]
        for result in items:
            if not result.diagnostics["accepted"]:raise ValueError("unvalidated response descriptor")
            s=np.asarray(result.response.susceptibility,float)
            if s.shape!=(len(source_chart),len(source_chart)) or not np.isfinite(s).all():
                raise ValueError("mismatched source chart")
            rows.append(np.r_[1.,s.ravel()])
        return np.stack(rows)

    @classmethod
    def fit(cls,source_chart,train,targets,validation,validation_targets,*,tolerance):
        source_chart=tuple(source_chart)
        if not source_chart or not np.isfinite(tolerance) or tolerance<=0:
            raise ValueError("invalid weight validation controls")
        X=cls._features(train,source_chart);V=cls._features(validation,source_chart)
        shapes=[];ys=[];vs=[]
        if not targets or set(targets)!=set(validation_targets):raise ValueError("target parameter names differ")
        for name in sorted(targets):
            y=np.asarray(targets[name],float);v=np.asarray(validation_targets[name],float)
            if y.ndim<2 or y.shape[0]!=len(X) or v.shape!=(len(V),*y.shape[1:]) or not np.isfinite(y).all() or not np.isfinite(v).all():
                raise ValueError("invalid teacher weight arrays")
            shapes.append((name,y.shape[1:]));ys.append(y.reshape(len(X),-1));vs.append(v.reshape(len(V),-1))
        Y=np.concatenate(ys,1);Z=np.concatenate(vs,1)
        coef=np.linalg.lstsq(X,Y,rcond=1e-10)[0]
        error=float(np.max(np.abs(V@coef-Z)))
        if not np.isfinite(error) or error>tolerance:raise ValueError("held-out operator weight error exceeds tolerance")
        return cls(source_chart,coef,shapes,error)

    def generate(self,result,*,source_chart):
        if tuple(source_chart)!=self.source_chart:raise ValueError("different physical source chart")
        values=(self._features([result],source_chart)@self._coefficients)[0]
        out={};i=0
        for name,shape in self.shapes:
            n=int(np.prod(shape));a=values[i:i+n].reshape(shape).copy()
            a.flags.writeable=False;out[name]=a;i+=n
        return out
