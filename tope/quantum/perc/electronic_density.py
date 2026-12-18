"""Small active-space RDMs in a fixed orthonormal spin-orbital frame."""
from dataclasses import dataclass
import torch
from .electron_nuclear import TensorTrain, inner


@dataclass(frozen=True)
class ElectronicDensity:
    """gamma[p,q]=<p† q>, Gamma[p,q,r,s]=<p† q† s r>.

    The first cumulant is gamma. The second uses the number-conserving
    convention. Supply a fixed-N state for the usual contraction identities.
    """
    gamma: torch.Tensor
    Gamma: torch.Tensor

    @property
    def cumulant(self):
        direct = torch.einsum('pr,qs->pqrs', self.gamma, self.gamma)
        return self.Gamma - direct + direct.transpose(2, 3)

    def features(self):
        """Per orbital: population, coherence power, pair population,
        pair power and connected pair power. Lossy, phase-invariant keys.
        """
        pop = self.gamma.diagonal().real
        off = self.gamma - self.gamma.diagonal().diag()
        return torch.stack((
            pop, off.abs().square().sum(1),
            torch.einsum('pqpq->p', self.Gamma).real,
            self.Gamma.abs().square().sum((1, 2, 3)),
            self.cumulant.abs().square().sum((1, 2, 3)),
        ), dim=1)


def electronic_density(state: TensorTrain, orbital_sites):
    """Contract a joint EN train without expanding the wavefunction.

    List ALL electronic sites in train order (local basis empty, occupied).
    Remaining sites are nuclear spectators. O(M^4) overlaps and RDM storage.
    """
    sites = tuple(orbital_sites)
    if (not sites or sites != tuple(sorted(set(sites))) or
            any(i < 0 or i >= len(state.cores) or state.shape[i] != 2 for i in sites)):
        raise ValueError('expected ordered distinct binary electronic sites')
    weight = inner(state, state).real
    if not torch.isfinite(weight) or weight <= 0:
        raise ValueError('invalid state norm')

    def remove(x, p):
        cores = list(x.cores)
        for i in sites[:p]:
            a = cores[i]
            cores[i] = torch.stack((a[:, 0], -a[:, 1]), 1)
        a = cores[sites[p]][:, 1]
        cores[sites[p]] = torch.stack((a, torch.zeros_like(a)), 1)
        return TensorTrain(tuple(cores))

    def gram(vectors):
        return torch.stack([torch.stack([inner(x, y) for y in vectors])
                            for x in vectors]) / weight

    m = len(sites)
    singles = [remove(state, p) for p in range(m)]
    pairs = [remove(singles[p], q) for p in range(m) for q in range(p+1, m)]
    gamma = gram(singles)
    if not pairs:
        return ElectronicDensity(gamma, (gamma * 0).reshape(1, 1, 1, 1))
    i, j = torch.triu_indices(m, m, 1, device=gamma.device)
    block = gram(pairs)
    half = gamma.new_zeros(m, m, len(pairs))
    half[i, j] = block
    full = gamma.new_zeros(m, m, m, m)
    full[:, :, i, j] = half - half.transpose(0, 1)
    return ElectronicDensity(gamma, full - full.transpose(2, 3))
