"""Temporal electronic response for ResidentVerlet. All cells retain fixed
identity, column order, frame and symmetry. Reset when these change.
"""
from dataclasses import dataclass
import torch
from torch import nn
from .parallel_innovation import Generator, correct, stationary_energy
from .portable_response import portable_correct


@dataclass(frozen=True)
class Memory:
    keys: torch.Tensor
    values: torch.Tensor
    usage: torch.Tensor
    links: torch.Tensor
    precedence: torch.Tensor
    read: torch.Tensor


class TemporalGenerator(Generator):
    """One independently addressed bounded DNC bank per cell.
    Writes contain physically corrected states, never unvalidated predictions.
    """
    def __init__(self, features, dimension, width=32, heads=4, ranks=5, slots=8):
        super().__init__(features, dimension, width, heads, ranks)
        if slots < 1:
            raise ValueError("positive capacity required")
        self.slots = slots
        self.interface = nn.Linear(width, 8)

    def predict(self, features, ranks, edges, blocks, old=None):
        n, w = len(features), self.embed.out_features
        zeros = features.new_zeros
        s = self.slots
        if old is None:
            old = Memory(zeros(n,s,w), zeros(n,s,self.output.out_features),
                         zeros(n,s), zeros(n,s,s), zeros(n,s), zeros(n,s))
        if old.keys.shape != (n,s,w):
            raise ValueError("reset memory after changing topology")
        # Previous read conditions CCANN without mixing frames across banks.
        context = (old.read[:, None] @ old.keys).squeeze(1)
        guess, z = self(features, ranks, edges, blocks, context[:, None])
        gates = self.interface(z)
        mix = gates[:, :3].softmax(-1)
        alloc, write, free, reuse, sharp = gates[:, 3:].sigmoid().unbind(-1)
        weights = (old.keys * z[:,None]).sum(-1) * (1+sharp[:,None])/w**.5
        valid = old.usage > 0
        content = weights.masked_fill(~valid, torch.finfo(z.dtype).min).softmax(-1)*valid
        forward = (old.links @ old.read[...,None]).squeeze(-1)
        backward = (old.links.mT @ old.read[...,None]).squeeze(-1)
        read = (torch.stack((content, forward, backward),1)*mix[...,None]).sum(1)
        read = read / read.sum(1,keepdim=True).clamp_min(1e-8)
        recalled = (read[:,None] @ old.values).squeeze(1)
        seed = torch.lerp(guess, recalled, reuse[:,None]*valid.any(1,keepdim=True))
        usage = old.usage * (1-free[:,None]*old.read)
        # Least-used allocation with exclusive cumulative product.
        u, order = usage.sort(1)
        pref = torch.cat((torch.ones_like(u[:,:1]), u[:,:-1].cumprod(1)),1)
        allocation = torch.zeros_like(u).scatter(1,order,(1-u)*pref)
        address = write[:,None]*torch.lerp(content,allocation,alloc[:,None])
        address = torch.where(valid.any(1,keepdim=True), address, allocation)
        return seed, (old,z,read,usage,address)

    @staticmethod
    def commit(proposal, accepted):
        old,z,read,usage,p = proposal
        links = (1-p[:,:,None]-p[:,None,:])*old.links + p[:,:,None]*old.precedence[:,None,:]
        links = links.masked_fill(torch.eye(p.size(1),device=p.device,dtype=torch.bool),0.)
        precedence = (1-p.sum(1,keepdim=True))*old.precedence+p
        # Normalize writes into previously empty slots.
        amount = torch.where((old.usage == 0) & (p > 0),1.,p)[...,None]
        return Memory(torch.lerp(old.keys,z[:,None],amount),
                      torch.lerp(old.values,accepted[:,None],amount),
                      usage+(1-usage)*p,links,precedence,read)


@dataclass(frozen=True)
class Electronic:
    memory: Memory
    response: object
    base: object
    seed_error: torch.Tensor


class InnovationProvider:
    """build(r) returns A, RHS, features, ranks, edges, blocks, extra scalar.
    The optional base potential must exclude this additive response term.
    """
    def __init__(self, model, build, base=None, *, portable=False, **options):
        self.model, self.build, self.base = model, build, base
        self.portable, self.options = portable, options

    def __call__(self, positions, previous):
        r = positions.detach().requires_grad_()
        a,b,features,ranks,edges,blocks,extra = self.build(r)
        with torch.no_grad():
            seed, proposal = self.model.predict(features,ranks,edges,blocks,
                                                previous.memory if previous else None)
            if seed.shape != (b.size(0)*b.size(2), b.size(1)):
                raise ValueError("one seed per group-major response column required")
            solve = portable_correct if self.portable or r.device.type == 'mps' else correct
            seed = seed.reshape(len(b),b.size(2),-1).mT
            # Compare the network to a zero baseline and a transported state.
            # Fixed-frame identity transport only. Never trust the cached residual.
            candidates = [seed,torch.zeros_like(seed)]
            if previous is not None:
                if previous.response.state.shape != b.shape:
                    raise ValueError("reset after changing response groups")
                candidates.append(previous.response.state)
            guesses = torch.stack(candidates)
            errors = (b - a @ guesses).norm(dim=2)
            best, ids = errors.min(0)
            seed = guesses.gather(0,ids[None,:,None,:].expand_as(guesses[:1])).squeeze(0)
            # Preserve rank-one structure when per-column selection breaks it.
            threshold = self.options.get("tol", 1e-5 if solve is portable_correct else 1e-7)
            def rank_one_error(matrix):
                ids = matrix.square().sum(1).argmax(1)
                v = matrix.gather(2,ids[:,None,None].expand(-1,matrix.size(1),1))
                v = torch.nn.functional.normalize(v,dim=1)
                return (matrix-v@(v.mT@matrix)).norm(dim=1).amax(1)
            use_zero = ((rank_one_error(b) <= threshold*.25)
                        & (rank_one_error(b-a@seed) > threshold))
            seed = torch.where(use_zero[:,None,None],0.,seed)
            best = (b-a@seed).norm(dim=1)
            response = solve(a,b,seed,**self.options)
        e = stationary_energy(a,b,response.state) + extra
        f = -torch.autograd.grad(e,r)[0]
        state = None
        if self.base is not None:
            eb,fb,state = self.base(positions,previous.base if previous else None)
            e,f = e+eb,f+fb
        if not e.isfinite().all() or not f.isfinite().all():
            raise ArithmeticError("invalid trajectory")
        memory = self.model.commit(proposal,response.state.mT.flatten(0,1))
        return e.detach(),f.detach(),Electronic(memory,response,state,best)


class PolarizableBonds:
    """Independent isotropic induced dipoles on directed bonds in atomic units.
    One charge per source, common polarizability, no mutual induction.
    This optional model is additive only if excluded from the base potential.
    """
    def __init__(self, bonds, charges, polarizability, block_size=1):
        if not polarizability > 0 or block_size < 1 or len(bonds) % block_size:
            raise ValueError("invalid polarizability or block size")
        if not bonds or len(bonds) != len(charges):
            raise ValueError("one source charge per bond required")
        self.bonds, self.charges = bonds, charges
        self.alpha, self.block = polarizability, block_size

    def __call__(self, r):
        pairs = torch.as_tensor(self.bonds, device=r.device, dtype=torch.long)
        if pairs.shape != (len(self.bonds),2) or (pairs < 0).any() or (pairs >= len(r)).any():
            raise ValueError("invalid atom pair")
        delta = r[pairs[:,1]] - r[pairs[:,0]]
        radius = delta.norm(dim=1,keepdim=True)
        if (radius <= 0).any():
            raise ValueError("coincident sites")
        charge = r.new_tensor(self.charges).reshape(-1,1)
        field = charge*delta/radius.pow(3)
        ids = torch.arange(len(pairs),device=r.device)
        # Sparse directed line graph from shared atom incidences.
        incidence = {}
        for i, pair in enumerate(self.bonds):
            for atom in pair:
                incidence.setdefault(atom,[]).append(i)
        edges = sorted({(i,j) for cells in incidence.values() for i in cells for j in cells})
        edges = torch.tensor(edges,device=r.device).T
        features = torch.cat((radius,charge,field),1)
        a = torch.eye(3,device=r.device,dtype=r.dtype)[None]/self.alpha
        return a,field.T[None],features,torch.ones_like(ids),edges,ids.view(-1,self.block),r.new_zeros(())


def sequence_loss(model, samples):
    """Teacher-forced DNC training on fixed-frame sequences of checked solutions.
    Each sample contains the build tuple and a teacher state [G,D,N].
    The generator minimizes the true uncompressed equation residual.
    """
    memory = None
    losses = []
    for inputs, teacher in samples:
        a,b,features,ranks,edges,blocks,_ = inputs
        if teacher.shape != b.shape or not teacher.isfinite().all():
            raise ValueError("invalid teacher state")
        guess, proposal = model.predict(features,ranks,edges,blocks,memory)
        residual = b - a @ guess.reshape(len(b),b.size(2),-1).mT
        losses.append(residual.square().mean())
        memory = model.commit(proposal,teacher.detach().mT.flatten(0,1))
    if not losses:
        raise ValueError("empty sequence")
    return torch.stack(losses).mean()
