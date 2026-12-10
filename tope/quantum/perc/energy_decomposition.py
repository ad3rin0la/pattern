"""Conservative global and local energy decomposition in eV/angstrom."""
import torch
from torch import nn

class StateReference(nn.Module):
    """Geometry-independent composition/state baseline; extensive atom term."""
    def __init__(self,width=24):
        super().__init__()
        self.atomic=nn.Embedding(119,1)
        nn.init.zeros_(self.atomic.weight)
        self.context=nn.Sequential(nn.Linear(width+2,width),nn.SiLU(),nn.Linear(width,1))
        self.species=nn.Embedding(119,width)
    def forward(self,z,charge=0,spin=0):
        h=self.species(z).mean(0)
        return self.atomic(z).sum()+self.context(torch.cat((h,h.new_tensor([charge,spin])))).squeeze()

def conservative_forces(energy,R,*,create_graph=False):
    return -torch.autograd.grad(energy,R,create_graph=create_graph,retain_graph=create_graph)[0]
