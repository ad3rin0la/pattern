"""CPU reference discovery using PERC GyroMemory and a discrete solver gate."""
import numpy as np
import torch
from torch import nn

from .quantum.gyro_dnc import GyroMemory
from .electronic_density import ElectronicDensity, TensorTrain, electronic_distance2
from .state_continuation import continue_state


class ReferenceDiscovery(nn.Module):
    """One dictionary per fixed orbital frame, symmetry sector and dimension.

    Train forward() with retrieval labels. Discovery and eviction are discrete.
    A small residual alone cannot certify ground-state identity. Supply an
    independent energy ceiling or request periodic refreshes near crossings.
    """

    def __init__(self, features, dimension, capacity=16):
        super().__init__()
        if min(features, dimension, capacity) < 1:
            raise ValueError("Positive sizes required")
        self.memory = GyroMemory(capacity, features, init_radius=0.).double()
        self.controller = nn.Linear(features, features, bias=False).double()
        nn.init.eye_(self.controller.weight)
        self.register_buffer('states', torch.zeros(capacity, dimension, dtype=torch.cdouble))
        self.register_buffer('usage', torch.zeros(capacity, dtype=torch.double))
        self.register_buffer('valid', torch.zeros(capacity, dtype=torch.bool))

        self._anchors = [None] * capacity

    def get_extra_state(self):
        return self._anchors

    def set_extra_state(self, state):
        self._anchors = state

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + '_extra_state', [None] * len(self._anchors))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _features(self, features):
        # Use 5*M + probe width inputs for an ElectronicDensity in a fixed orbital order.
        if isinstance(features, ElectronicDensity):
            raw = torch.cat((features.features().flatten(), features.probe_values()))
            features = raw / (1 + torch.linalg.vector_norm(raw))
        key = torch.as_tensor(features, dtype=torch.double, device=self.controller.weight.device)
        if key.shape != (self.memory.mem_dim,) or not torch.isfinite(key).all():
            raise ValueError("Invalid feature vector")
        return key

    def _key(self, features):
        return self.memory.ball.expmap0(self._features(features))

    def forward(self, features):
        """Differentiable address probabilities over occupied slots."""
        if not self.valid.any():
            raise ValueError("Empty memory")
        return self._address(self._features(features), features)

    def _address(self, raw, features):
        query = self.controller(raw)
        weights = self.memory.read_weights(self._key(query), 1.) * self.valid
        weights = weights / weights.sum()
        if isinstance(features, ElectronicDensity):
            slots = self.valid.nonzero().flatten().tolist()
            if any(self._anchors[i] is None for i in slots):
                raise ValueError("Use a fresh density-only dictionary for full-state retrieval")
            distances = []
            for i in slots:
                sites, cores = self._anchors[i]
                if sites != features.sites:
                    raise ValueError("Orbital frame mismatch")
                distances.append(electronic_distance2(features.state, TensorTrain(cores), sites))
            d = torch.stack(distances).to(weights)
            # Learned concentration controls sharpness, preserving distance order.
            temperature = 1 + weights.square().sum()
            return torch.zeros_like(weights).index_copy(
                0, self.valid.nonzero().flatten(), (-temperature*d).softmax(0))
        return weights

    @torch.no_grad()
    def solve(self, features, apply_h, discover, k=4, tol=1e-7,
              ceiling=np.inf, refresh=False, expansions=0):
        """Return energy, state, residual and whether discover() was needed.

        discover() supplies a trusted independent reference for this geometry.
        A failed correction leaves the dictionary unchanged.
        """
        raw = self._features(features)
        key = self._key(raw)
        if expansions < 0 or k < 1 or not np.isfinite(tol) or tol < 0 or np.isnan(ceiling):
            raise ValueError("Invalid retrieval or acceptance parameters")
        def accepted(result):
            return result[2] <= tol and result[0] <= ceiling

        candidate = None
        if self.valid.any() and not refresh:
            weights = self._address(raw, features)
            slots = weights.masked_fill(~self.valid, -1).topk(min(k, int(self.valid.sum()))).indices
            span = self.states[slots].numpy().T
            result = continue_state(span, apply_h)
            if accepted(result):
                self.usage.mul_(.95).add_(weights)
                return (*result, False)

            # Expand with normalized Ritz residuals before invoking the oracle.
            for _ in range(expansions):
                e, state, residual = result
                if residual <= tol:
                    break
                direction = apply_h(state[:, None])[:, 0] - e*state
                span = np.column_stack((span, direction/residual))
                result = continue_state(span, apply_h)
                if accepted(result):
                    candidate = result[1]
                    break

        called = candidate is None
        v = np.asarray(discover() if called else candidate, dtype=complex)
        if v.shape != (self.states.shape[1],) or not np.isfinite(v).all():
            raise ValueError("Invalid discovered reference")
        result = continue_state(v[:, None], apply_h)
        if not accepted(result):
            raise ValueError("Independent reference failed acceptance")
        free = (~self.valid).nonzero().flatten()
        slot = int(free[0] if len(free) else self.usage.argmin())
        write = torch.zeros_like(self.usage)
        write[slot] = 1
        self.memory.write(key, write, erase_gate=1.)
        self.states[slot].copy_(torch.as_tensor(result[1]))
        self._anchors[slot] = (
            (features.sites, tuple(a.detach().cpu().clone() for a in features.state.cores))
            if isinstance(features, ElectronicDensity) else None)
        self.valid[slot] = True
        self.usage.mul_(.95)
        self.usage[slot] = 1
        return (*result, called)


def discovery_benchmark(expansions=2):
    """Count fallback solves separately from independent scoring diagonalizations."""
    from .subsystem_continuation import spin_path

    bank = ReferenceDiscovery(1, 8, 8)
    calls = 0
    errors = []
    for t in np.linspace(-1, 1, 41):
        h = spin_path(t)
        e, _, residual, called = bank.solve(
            [t], h.dot, lambda: np.linalg.eigh(h)[1][:, 0],
            expansions=expansions, tol=1e-6,
        )
        calls += called
        errors.append((residual, abs(e - np.linalg.eigvalsh(h)[0])))
    return calls, *np.max(errors, axis=0)


if __name__ == '__main__':
    print('expansions fallback_calls max_residual max_energy_error')
    for steps in (0, 2):
        print(steps, *discovery_benchmark(steps))
