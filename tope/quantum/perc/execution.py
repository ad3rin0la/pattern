"""Explicit real tensor execution for PERC. Native solver environments stay on CPU."""
from collections import defaultdict
from dataclasses import replace

import torch


def available_devices():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


class Execution:
    """Prefer CUDA then Metal for auto. Explicit unavailable devices raise."""

    def __init__(self, device="cpu", *, cuda_graphs=False, graph_entries=32,
                 profile_sweeps=False, deferred_audit=False):
        available = available_devices()
        self.device = torch.device(available[-1] if device == "auto" else device)
        kind, index = self.device.type, self.device.index
        if kind not in available or (index is not None and
                (kind != "cuda" or index >= torch.cuda.device_count())):
            raise RuntimeError(f"Unavailable PERC device: {self.device}")
        self.dtype = torch.float32 if kind == "mps" else torch.float64
        from .resident import GraphCache
        self.graph = GraphCache(enabled=cuda_graphs and kind == "cuda",
                                max_entries=graph_entries)
        self.profile_sweeps = profile_sweeps
        self.deferred_audit = deferred_audit and kind == 'cuda'

    def tensor(self, x):
        if x.is_complex():
            raise ValueError("real tensors required")
        if x.device.type == "mps" and self.dtype == torch.float64:
            x = x.cpu()
        return x.to(device=self.device, dtype=self.dtype)

    def factors(self, eri):
        """Move packed ERIFactors once. Residual describes original factorization."""
        return replace(eri, packed=self.tensor(eri.packed))

    def reduced_blocks(self, coeff, blocks, *, batch=32):
        """Sum over terms in each (terms, rows, cols) symmetry sector."""
        if batch < 1 or coeff.ndim != 1:
            raise ValueError("expected positive batch and vector coefficients")
        weights = self.tensor(coeff)
        groups = defaultdict(list)
        for key, block in blocks.items():
            if block.ndim != 3 or len(block) != len(weights):
                raise ValueError("expected one matrix per coefficient")
            groups[block.shape].append(key)
        result = {}
        for keys in groups.values():
            for start in range(0, len(keys), batch):
                part = keys[start:start + batch]
                values = torch.stack([self.tensor(blocks[k]) for k in part])
                reduced = torch.einsum("t,btij->bij", weights, values)
                result.update(zip(part, reduced.unbind()))
        return result

    def eigh(self, matrix):
        """Small real symmetric solve. Metal uses an explicit host FP64 solve."""
        if matrix.is_complex():
            raise ValueError("real matrix required")
        if self.device.type == "mps":
            pair = torch.linalg.eigh(matrix.cpu().double())
            return tuple(self.tensor(x) for x in pair)
        return torch.linalg.eigh(self.tensor(matrix))

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
