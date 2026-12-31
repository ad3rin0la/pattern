"""Optional PyTorch device-resident read attention and charge-block storage.

CPU DMRG and residual audits remain authoritative. No implicit CUDA fallback.
"""
from collections import OrderedDict
import numpy as np
try:
    from .symmetry_blocks import state_blocks, _plan, ZERO
    from .physical_instruction import fingerprint,state_id
    from .dnc_transformer import GeneratorTransformer
except ImportError:
    from symmetry_blocks import state_blocks, _plan, ZERO
    from physical_instruction import fingerprint,state_id
    from dnc_transformer import GeneratorTransformer


class DeviceMemory:
    def __init__(self,device="cuda",max_bytes=32_000_000):
        import torch
        self.torch=torch;self.device=torch.device(device)
        if self.device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        if max_bytes<1:raise ValueError("invalid device memory capacity")
        self.max_bytes=max_bytes;self.bytes=0;self._cache=OrderedDict()

    def _retain(self,key,build):
        if key in self._cache:
            self._cache.move_to_end(key);return self._cache[key][0]
        value,size=build()
        if size<=self.max_bytes:
            while self._cache and self.bytes+size>self.max_bytes:
                self.bytes-=self._cache.popitem(last=False)[1][1]
            self._cache[key]=(value,size);self.bytes+=size
        return value

    def array(self,a):
        a=np.asarray(a)
        def build():
            t=self.torch.as_tensor(a.copy(),device=self.device)
            return t,t.numel()*t.element_size()
        return self._retain(("array",fingerprint(a)),build)

    def blocks(self,state):
        def build():
            b=[{k:self.torch.as_tensor(v,device=self.device,dtype=self.torch.complex128)
                for k,v in state_blocks(a,l,r).items()}
               for a,l,r in zip(state.tensors,state.charges,state.charges[1:])]
            return b,sum(t.numel()*t.element_size() for site in b for t in site.values())
        return self._retain(("MPS",state_id(state)),build)

    def overlap(self,bra,ket):
        if len(bra.tensors)!=len(ket.tensors):raise ValueError("incompatible lengths")
        if bra.sector!=ket.sector:return 0.
        env={(ZERO,ZERO):self.torch.ones((1,1),device=self.device,dtype=self.torch.complex128)}
        for a,b in zip(self.blocks(bra),self.blocks(ket)):
            a={k:t.conj() for k,t in a.items()};args=(env,a,b)
            plan=_plan(("ab","apc","bpd"),"cd",tuple(tuple(sorted(x)) for x in args),"ab,ac,bd->cd")
            out={}
            for target,keys in plan.steps:
                t=self.torch.einsum(plan.expression,*(x[k] for x,k in zip(args,keys)))
                out[target]=out[target]+t if target in out else t
            env=out
        return env[(bra.sector,ket.sector)].item() if (bra.sector,ket.sector) in env else 0.


class DeviceGeneratorTransformer(GeneratorTransformer):
    """Drop-in read-head backend; trainable parameters and sparse Hodge on CPU."""
    def __init__(self,*args,device="cuda",max_device_bytes=32_000_000,**kwargs):
        super().__init__(*args,**kwargs)
        self.device_memory=DeviceMemory(device,max_device_bytes)

    def read(self,queries,keys):
        q=np.asarray(queries,float);k=np.asarray(keys,float)
        if q.ndim!=2 or k.ndim!=2 or q.shape[1]!=self.width or k.shape[1]!=self.width or not np.isfinite(q).all() or not np.isfinite(k).all():
            raise ValueError("invalid device read dimensions")
        if not len(k):return np.zeros((len(q),0)),np.zeros_like(q)
        m=self.device_memory
        Q=m.array(q)@m.array(self.read_q);K=m.array(k)@m.array(self.read_k)
        weights=m.torch.softmax(Q@K.T/np.sqrt(self.width),dim=-1)
        return weights.cpu().numpy(),(weights@(m.array(k)@m.array(self.read_v))).cpu().numpy()
