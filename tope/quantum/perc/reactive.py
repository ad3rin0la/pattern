"""Differentiable higher-order energy and embedding primitives migrated from PESC."""
from typing import Sequence
import torch
from torch import Tensor, nn

class ReactiveHamiltonian(nn.Module):
    """Differentiable reference Hamiltonian with arbitrary-order hyperedges."""

    def __init__(self, feature_dim: int, hidden_dim: int = 64, max_order: int = 4):
        super().__init__()
        if feature_dim < 1 or hidden_dim < 1 or max_order < 1:
            raise ValueError("feature_dim, hidden_dim and max_order must be positive")
        self.max_order = max_order
        self.project = nn.Linear(feature_dim, hidden_dim)
        self.one_body = nn.Linear(hidden_dim, 1)
        self.order_weights = nn.Parameter(torch.zeros(max_order))
        self.distance_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, coordinates: Tensor, features: Tensor,
                hyperedges: Sequence[Sequence[int]] = ()) -> Tensor:
        if coordinates.ndim != 2 or coordinates.shape[-1] != 3:
            raise ValueError("coordinates must have shape (n_sites, 3)")
        if features.ndim != 2 or features.shape[0] != coordinates.shape[0]:
            raise ValueError("features must have shape (n_sites, feature_dim)")
        state = torch.tanh(self.project(features))
        energy = self.one_body(state).sum()
        for edge in hyperedges:
            edge = tuple(edge)
            if not edge or len(edge) > self.max_order or any(i < 0 or i >= len(state) for i in edge):
                raise ValueError("hyperedge has invalid order or site index")
            product = state[list(edge)].prod(dim=0).mean()
            distances = torch.pdist(coordinates[list(edge)]) if len(edge) > 1 else coordinates.new_zeros(1)
            geometry = torch.exp(-self.distance_scale.abs() * distances.square()).mean()
            energy = energy + self.order_weights[len(edge) - 1] * product * geometry
        return energy.squeeze()


class HigherOrderEmbedding(nn.Module):
    """Embed arbitrary PESC hyperedges into site responses."""

    def __init__(self, feature_dim: int, output_dim: int, max_order: int = 4):
        super().__init__()
        if max_order < 1:
            raise ValueError("max_order must be positive")
        self.max_order = max_order
        self.projection = nn.Linear(feature_dim, output_dim)
        self.order_scale = nn.Parameter(torch.ones(max_order))

    def forward(self, features: Tensor, hyperedges: Sequence[Sequence[int]]) -> Tensor:
        if features.ndim != 2:
            raise ValueError("features must be a rank-2 tensor")
        output = features.new_zeros((features.shape[0], self.projection.out_features))
        projected = self.projection(features)
        for edge in hyperedges:
            edge = tuple(edge)
            if not edge or len(edge) > self.max_order:
                raise ValueError("hyperedge order exceeds max_order")
            if any(i < 0 or i >= len(features) for i in edge):
                raise ValueError("hyperedge contains an invalid site index")
            message = projected[list(edge)].prod(dim=0) * self.order_scale[len(edge) - 1]
            output[list(edge)] = output[list(edge)] + message
        return output
