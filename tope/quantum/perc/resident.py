"""Reusable fixed-chart execution primitives for PERC.

Graph capture is opt-in, inference-only, single-stream and shape-specialized.
A change in topology/operator values requires rebuilding the owning plan.
"""
from collections import OrderedDict
import math
import torch


class GraphCache:
    """Bounded cache of pure tensor kernels; output is copied before reuse."""
    def __init__(self, enabled=False, max_entries=8):
        if max_entries < 1:
            raise ValueError("positive cache size required")
        self.enabled, self.max_entries = enabled, max_entries
        self.entries = OrderedDict()
        self.failed = set()
        self.captures = self.replays = 0

    def clear(self):
        self.entries.clear()
        self.failed.clear()

    def call(self, name, fn, *args):
        if (not self.enabled or not args or
                any(a.device.type != "cuda" or a.requires_grad for a in args)):
            return fn(*args)
        device = args[0].device
        if any(a.device != device for a in args):
            raise ValueError("graph inputs must share a device")
        stream = torch.cuda.current_stream(device)
        key = (name, stream.cuda_stream, tuple(
            (a.device, a.dtype, tuple(a.shape), tuple(a.stride())) for a in args))
        if key in self.failed:
            return fn(*args)
        if key not in self.entries:
            static = tuple(a.clone(memory_format=torch.preserve_format) for a in args)
            try:
                with torch.cuda.device(device):
                    side = torch.cuda.Stream(device=device)
                    side.wait_stream(stream)
                    with torch.cuda.stream(side), torch.no_grad():
                        for _ in range(3):
                            fn(*static)
                    stream.wait_stream(side)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=side), torch.no_grad():
                        out = fn(*static)
                    stream.wait_stream(side)
                self.entries[key] = (graph, static, out)
                self.captures += 1
                if len(self.entries) > self.max_entries:
                    # Keep graph allocations alive until outstanding work finishes.
                    stream.synchronize()
                    self.entries.popitem(last=False)
            except RuntimeError:
                # Unsupported kernels remain on the eager path.
                stream.synchronize()
                if len(self.failed) >= self.max_entries:
                    self.failed.clear()
                self.failed.add(key)
                return fn(*args)
        graph, static, out = self.entries[key]
        self.entries.move_to_end(key)
        for dst, src in zip(static, args):
            dst.copy_(src)
        graph.replay()
        self.replays += 1
        return out.clone()


def _weighted_product(left, right, weights):
    return (left.T * weights) @ right


def audited_weighted_product(left, right, weights, *, atol=1e-9,
                             graph=None, mixed=False):
    """Contract shared term axis without a dense per-term outer product.

    Mixed mode uses an explicit FP64 reference audit for each invocation.
    It is a correctness-first prototype, not yet a performance optimization.
    The audited output is for inference only; gradients use the native path.
    """
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("invalid absolute tolerance")
    if mixed and any(x.requires_grad for x in (left, right, weights)):
        raise ValueError("mixed audit is inference only")
    call = graph.call if graph is not None else lambda name, fn, *a: fn(*a)
    if mixed:
        if left.dtype != torch.float64 or right.dtype != left.dtype or weights.dtype != left.dtype:
            raise ValueError("mixed audit needs FP64 inputs")
        low = call("weighted-fp32", _weighted_product,
                   left.float(), right.float(), weights.float()).double()
        reference = call("weighted-fp64", _weighted_product, left, right, weights)
        error = (low-reference).abs().amax()
        accepted = bool(torch.isfinite(low).all() & (error <= atol))
        return (low if accepted else reference), error, accepted
    result = call("weighted-native", _weighted_product, left, right, weights)
    return result, None, False


class ProductPlan:
    """Compile exactly identical product strings once; update weights only.

    Operators are immutable snapshots; coefficients may change each solve.
    No approximate merging, no dropping of zero channels, and no dense
    many-body operator construction. This is a product-term plan, not a
    general Hasse/recoupling compiler.
    """
    def __init__(self, terms, execution):
        terms = tuple(terms)
        if not terms:
            raise ValueError("empty product plan")
        self.execution = execution
        self.count = len(terms)
        self.dims = tuple(o.shape[0] for o in terms[0].operators)
        groups, representatives, inverse = {}, [], []
        for term in terms:
            if len(term.operators) != len(self.dims):
                raise ValueError("operator/site mismatch")
            key = []
            for o, d in zip(term.operators, self.dims):
                if o.shape != (d,d) or o.is_complex():
                    raise ValueError("real square local operators required")
                a = o.detach().cpu().double().contiguous()
                if not torch.isfinite(a).all():
                    raise ValueError("nonfinite operator")
                key.append(a.numpy().tobytes())
            key = tuple(key)
            if key not in groups:
                groups[key] = len(representatives)
                representatives.append(term)
            inverse.append(groups[key])
        self.unique = len(representatives)
        self.inverse = torch.tensor(inverse, device=execution.device, dtype=torch.long)
        self.ops = tuple(execution.tensor(torch.stack(site)).detach().clone()
                         for site in zip(*(t.operators for t in representatives)))

    def weights(self, coefficients):
        if isinstance(coefficients, torch.Tensor):
            raw = self.execution.tensor(coefficients)
        else:
            raw = self.execution.tensor(torch.as_tensor(coefficients, dtype=torch.double))
        if raw.shape != (self.count,):
            raise ValueError("coefficient count mismatch")
        return raw.new_zeros(self.unique).index_add(0, self.inverse, raw)


def _reduce_blocks(weights, values):
    return torch.einsum("t,btij->bij", weights, values)


class ReducedPlan:
    """Reusable shape schedule for symmetry-resolved complementary reductions."""
    def __init__(self, blocks, execution, batch=32):
        if batch < 1:
            raise ValueError("positive batch required")
        self.execution, self.batch = execution, batch
        self.shapes = {k: tuple(v.shape) for k,v in blocks.items()}
        groups = {}
        for k, shape in self.shapes.items():
            if len(shape) != 3:
                raise ValueError("expected term/row/column block")
            groups.setdefault(shape, []).append(k)
        self.parts = tuple(tuple(keys[i:i+batch]) for keys in groups.values()
                           for i in range(0,len(keys),batch))

    def compatible(self, blocks, execution, batch=32):
        return (execution is self.execution and batch == self.batch and
                self.shapes == {k: tuple(v.shape) for k,v in blocks.items()})

    def reduce(self, coefficients, blocks, graph=None):
        if not self.compatible(blocks,self.execution,self.batch):
            raise ValueError("complementary block chart changed")
        w = self.execution.tensor(coefficients)
        if w.ndim != 1 or any(shape[0] != len(w) for shape in self.shapes.values()):
            raise ValueError("one coefficient per term required")
        result = {}
        for keys in self.parts:
            values = torch.stack([self.execution.tensor(blocks[k]) for k in keys])
            out = (_reduce_blocks(w, values) if graph is None else
                   graph.call("complementary-reduce", _reduce_blocks, w, values))
            result.update(zip(keys,out.unbind()))
        return result
