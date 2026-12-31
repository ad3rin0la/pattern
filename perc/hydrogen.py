"""Restricted H2 benchmark with a Morse prior and learned pair residual."""
import torch
from .mlip import PERCCCANN


class HydrogenCCANN(PERCCCANN):
    def __init__(self):
        super().__init__(width=8, r_on=1.55, r_off=1.95)
        self.morse = torch.nn.Parameter(torch.tensor([5., 2., .74, -12.7]))

    def forward(self, z, positions, cells):
        if (z != 1).any():
            raise ValueError("hydrogen only")
        depth, rate, equilibrium, atom = self.morse
        energy = atom*len(z) + positions.sum()*0
        for c in cells:
            idx = list(c.sites)
            x = positions[idx]
            d = (x[0]-x[1]).norm()
            t = ((d-self.r_on)/(self.r_off-self.r_on)).clamp(0,1)
            cutoff = 1-t**3*(10-15*t+6*t*t)
            y = torch.exp(-rate*(d-equilibrium))
            from .foundation import pair_candidates
            residual = super().forward(z[idx], x, pair_candidates(2))
            energy = energy + cutoff*(depth*y*(y-2)+.05*residual)
        return energy
