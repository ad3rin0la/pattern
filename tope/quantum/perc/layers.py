"""Complex push-forward and arbitrary-order nonlinear response."""

from math import exp, lgamma

import torch
from torch import nn


def push_forward(features, source, target, maps, target_count, weights=None):
    """Apply an edge list of linear fiber maps and sum in the target frames.

    Shapes are features [source cell, source fiber, channel], maps
    [edge, target fiber, source fiber], and source/target [edge]. Typed edge
    lists represent incidence, adjacency, split branches or pooling maps.
    """
    dtype = torch.promote_types(features.dtype, maps.dtype)
    messages = maps.to(dtype) @ features[source].to(dtype)
    if weights is not None:
        messages = messages * weights[:, None, None]
    output = messages.new_zeros((target_count, messages.shape[1], messages.shape[2]))
    return output.index_add(0, target, messages)


class QCCANN(nn.Module):
    """Trainable gauge-equivariant push-forward with optional invariant attention."""

    def __init__(self, channels, output_channels, attention=False, dtype=torch.float64):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, output_channels, dtype=dtype))
        nn.init.xavier_uniform_(self.weight)
        self.attention = nn.Linear(4, 1, dtype=dtype) if attention else None
        if self.attention is not None:
            nn.init.zeros_(self.attention.weight)
            nn.init.zeros_(self.attention.bias)

    def forward(self, features, source, target, maps, target_features, weights=None):
        # Target features are expressed in the same frames as transported sources.
        if self.attention is not None:
            dtype = torch.promote_types(features.dtype, maps.dtype)
            transported = maps.to(dtype) @ features[source].to(dtype)
            receiver = target_features[target]
            overlap = (receiver.conj() * transported).sum(dim=(-2, -1))
            invariants = torch.stack((
                receiver.abs().square().sum(dim=(-2, -1)),
                transported.abs().square().sum(dim=(-2, -1)),
                overlap.real,
                overlap.imag if overlap.is_complex() else torch.zeros_like(overlap),
            ), dim=-1)
            gate = 2 * self.attention(invariants.to(self.weight.dtype)).squeeze(-1).sigmoid()
            weights = gate if weights is None else gate * weights
        mapped = features @ self.weight.to(features.dtype)
        return push_forward(mapped, source, target, maps, len(target_features), weights)


def mix_tones(perturbations, channels, susceptibility, frequency_bins):
    """Group ordered nonlinear susceptibility terms by total frequency bin.

    perturbations stores one amplitude per input tone/channel pair. Each row of
    channels indexes an ordered tuple of arbitrary length n. susceptibility
    holds one coefficient per tuple and optional trailing observable axes.
    frequency_bins uses signed integer indices on a common angular-frequency grid.
    Returns (output bins, amplitudes) using the derivative convention 1/n!.
    """
    if (perturbations.ndim != 1 or channels.ndim != 2 or channels.shape[1] < 1
            or frequency_bins.shape != perturbations.shape
            or susceptibility.ndim < 1 or susceptibility.shape[0] != len(channels)):
        raise ValueError("incompatible tone, channel or susceptibility dimensions")
    if channels.dtype != torch.long or frequency_bins.dtype != torch.long:
        raise ValueError("channel and frequency-bin indices must be int64")
    if torch.any(channels < 0) or torch.any(channels >= len(perturbations)):
        raise ValueError("nonlinear term references an unknown tone")
    frequencies = frequency_bins[channels].sum(-1)
    bins, assignment = torch.unique(frequencies, sorted=True, return_inverse=True)
    products = perturbations[channels].prod(-1) * exp(-lgamma(channels.shape[1] + 1))
    values = susceptibility * products.reshape((-1,) + (1,) * (susceptibility.ndim - 1))
    return bins, values.new_zeros((len(bins),) + values.shape[1:]).index_add(0, assignment, values)
