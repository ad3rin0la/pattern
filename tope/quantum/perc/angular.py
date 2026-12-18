"""Neutral H/He ground-sector scalar network, eV and angstrom."""
import json
import torch
from torch import nn


class AngularCCANN(nn.Module):
    def __init__(self, width=10, *, atomic_energies=None):
        super().__init__()
        if atomic_energies is None:
            atomic_energies = [0.,-12.69633892367049,-76.40369376390902]
        self.embed = nn.Embedding(len(atomic_energies),width,padding_idx=0)
        self.radial = nn.Linear(6,width)
        self.compete = nn.Linear(width,1)
        self.electronic = nn.Linear(width,2)
        self.update = nn.Sequential(nn.Linear(width*3+2,width),nn.SiLU(),
                                    nn.Linear(width,width))
        self.read = nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        self.register_buffer("atoms",torch.tensor(atomic_energies))

    def forward(self,z,x):
        # Batched, with 0 reserved for padding.
        valid = z>0
        mask = valid[:,:,None] & valid[:,None,:]
        mask = mask & ~torch.eye(z.size(1),device=x.device,dtype=torch.bool)
        delta = x[:,None]-x[:,:,None]
        d = (delta.square().sum(-1)+~mask).sqrt()
        unit = delta/d[...,None]
        w = torch.exp(1.5*(.8-d))*mask
        h = self.embed(z)
        radial = self.radial(torch.stack([d,1/d,w,w*w,torch.exp(-d),torch.exp(-3*d)],-1))
        # P1 and P2 angular messages sum over neighbours k other than j.
        cos = unit@unit.transpose(-1,-2)
        other = w[:,:,None,:]*(~torch.eye(z.size(1),device=x.device,dtype=torch.bool))
        p1 = (other*cos).sum(-1)
        p2 = (other*(3*cos.square()-1)*.5).sum(-1)
        for _ in range(2):
            edge = torch.tanh(radial+h[:,:,None]+h[:,None,:])
            affinity = w*torch.sigmoid(self.compete(edge).squeeze(-1))
            # Competing bonds consume the same local capacity.
            capacity = 1+affinity.sum(-1)
            bond = affinity/(capacity[:,:,None]*capacity[:,None,:]).sqrt()
            q,s = self.electronic(h).unbind(-1)
            charge = (bond*(q[:,None,:]-q[:,:,None])).sum(-1)
            spin = s.masked_fill(~valid,-torch.inf).softmax(-1)*(z.sum(-1)%2)[:,None]
            msg = edge*bond[...,None]
            h = h+self.update(torch.cat([msg.sum(2),(msg*p1[...,None]).sum(2),
                (msg*p2[...,None]).sum(2),charge[...,None],(bond@spin.unsqueeze(-1))],-1))
        residual = self.read(h).squeeze(-1)-self.read(self.embed(z)).squeeze(-1)
        rep = (z[:,:,None]*z[:,None,:]*torch.exp(-3*d)*mask/d).sum((1,2))*5
        return self.atoms[z].sum(-1)+rep+(residual*valid).sum(-1)

    def predict(self,z,r,training=False):
        if not len(z) or ((z<1)|(z>=len(self.atoms))).any():
            raise ValueError("unsupported atomic number")
        x = r if r.requires_grad else r.detach().requires_grad_(True)
        e = self(z[None],x[None])[0]
        return e,-torch.autograd.grad(e,x,create_graph=training)[0]


def load_member(path):
    with open(path) as stream:
        state = json.load(stream)
    model = AngularCCANN().double()
    model.load_state_dict({k:torch.tensor(v,dtype=torch.double) for k,v in state.items()})
    return model.eval()


class Committee:
    """Joint per-atom energy and maximum Cartesian force error bounds."""
    def __init__(self,members,calibration=None):
        self.members = members
        self.calibration = calibration or {}

    def moments(self,z,x):
        pairs = [m.predict(z,x) for m in self.members]
        e,f = [torch.stack(v).detach() for v in zip(*pairs)]
        return e.mean(),f.mean(0),e.std()/len(z)+.01,f.std(0).max()+.05

    def predict(self,z,x):
        return self.moments(z,x)[:2]

    def interval(self,z,x):
        family = { (1,1):"hh",(1,2):"heh",(2,2):"hehe",
                   (1,1,1):"bend",(1,1,1,1):"skew"}[tuple(sorted(z.tolist()))]
        scale = self.calibration[family]
        e,f,se,sf = self.moments(z,x)
        return e,f,scale*se*len(z),scale*sf


def load_angular(directory):
    """Load a float64 CPU committee with composition-specific error radii."""
    from pathlib import Path
    root = Path(directory)
    with (root/"calibration.json").open() as stream:
        calibration = json.load(stream)
    return Committee([load_member(root/f"angular{i}.json") for i in range(3)],calibration)
