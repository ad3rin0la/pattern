"""Real SU(2) histories. No physical configuration-space vectors or matrices."""
from dataclasses import dataclass
import torch
from torch import nn
from .compression.su2_dmrg import _prepare, _MPO
from .mps_solver import su2_dmrg


def reference(terms, sites, positions, **options):
    """Keep the selected tree, including its graded ordering and sector caps."""
    return su2_dmrg(terms, sites, positions, engine="reference", **options).model


def pack(model, device):
    return [torch.cat([t.flatten() for t in node.blocks.values()]).to(device)
            for node in model.nodes]


def install(model, params):
    for node, p in zip(model.nodes, params, strict=True):
        off = 0
        for key, t in node.blocks.items():
            node.blocks[key] = p[off:off+t.numel()].detach().cpu().reshape_as(t).clone()
            off += t.numel()


class LocalGenerator(nn.Module):
    """Attention over nodes followed by sinusoidal/Gaussian CPPN channels."""
    def __init__(self, features, width, max_block):
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.attention = nn.MultiheadAttention(width, 2, batch_first=True)
        self.read = nn.Linear(2*width, max_block)

    def forward(self, features, params):
        x = self.embed(features)
        y = x + self.attention(x, x, x, need_weights=False)[0]
        updates = self.read(torch.cat((y.sin(), (-y.square()).exp()), -1))
        if max(p.numel() for p in params) > updates.size(-1):
            raise ValueError("generator block too small")
        return [p + d[:p.numel()] for p, d in zip(params, updates, strict=True)]


def minres(action, rhs, *, rtol=1e-10, atol=1e-13, maxiter=512):
    """Short-recurrence MINRES for consistent real symmetric systems.

    Start in the range for compatible singular systems. Verify the physical
    residual explicitly before accepting a Krylov convergence estimate.
    """
    if rhs.ndim != 1 or not (0 < rtol < 1 and 0 <= atol < float("inf") and maxiter > 0):
        raise ValueError("invalid MINRES arguments")
    x = torch.zeros_like(rhs)
    beta = rhs.norm()
    if not beta.isfinite():
        raise ArithmeticError("nonfinite right hand side")
    target = atol + rtol*beta
    if beta <= target:
        return x
    phi = beta
    v = rhs/beta
    previous = w1 = w2 = x
    cs, sn, dbar, eps = -1., 0., 0., 0.
    for _ in range(maxiter):
        y = action(v) - beta*previous
        alpha = v @ y
        y = y - alpha*v
        beta = y.norm()
        delta = cs*dbar + sn*alpha
        gbar = sn*dbar - cs*alpha
        oldeps, eps, dbar = eps, sn*beta, -cs*beta
        gamma = torch.hypot(gbar,beta)
        if not gamma.isfinite() or gamma == 0:
            break
        cs, sn = gbar/gamma, beta/gamma
        w = (v - oldeps*w2 - delta*w1)/gamma
        x = x + (cs*phi)*w
        phi = sn*phi
        if phi.abs() <= target and (action(x)-rhs).norm() <= target:
            return x
        if beta == 0:
            break
        previous, v = v, y/beta
        w2, w1 = w1, w
    error = (action(x)-rhs).norm()
    if error <= target:
        return x
    raise ArithmeticError(f"MINRES residual {float(error):.3g} exceeds {float(target):.3g}")


def implicit_response(hessian, mixed, cutoff=1e-10, *, maxiter=512):
    """Apply the stationary inverse by action, one right hand side at a time."""
    action = hessian if callable(hessian) else hessian.matmul
    if mixed.ndim == 2:
        return torch.stack([implicit_response(action,b,cutoff,maxiter=maxiter)
                            for b in mixed.T],dim=1)
    return minres(action,-mixed,rtol=cutoff,maxiter=maxiter)


class Chart:
    """Compile one fixed tree. Cache only parameter-independent CG tensors."""
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device
        self.bases = [model._core(n, True).to(device) for n in model.nodes]
        self.leaves = {}

        def visit(n):
            if n.leaf is not None:
                self.leaves[n.tree] = n.leaf.to(device)
            else:
                visit(n.left)
                visit(n.right)
        visit(model.root)
        self.identity = self.operator(model.identity, prepared=True)

    def operator(self, terms, prepared=False):
        data = terms if prepared else _prepare(terms, self.model.sites, self.model.order)
        if isinstance(data, _MPO):
            return _MPO(tuple(x.to(self.device) for x in data.cores))
        c, ops = data
        return c.to(self.device), tuple(x.to(self.device) for x in ops)

    def cores(self, params):
        return {n.tree: b @ p for n, b, p in zip(
            self.model.nodes, self.bases, params, strict=True)}

    def contract(self, left, right, op, cache=None):
        """Mixed tree environment. Cache scoped to a single operator and live cores."""
        def visit(t):
            if isinstance(t, int):
                key = t
                a = self.leaves[t]
                if cache is not None and key in cache:
                    return cache[key], key
                if isinstance(op, _MPO):
                    v = torch.einsum('pa,xypq,qb->xyab', a, op.cores[t], a)
                else:
                    v = torch.einsum('pa,tpq,qb->tab', a, op[1][t], a)
            else:
                l, kl = visit(t[0])
                r, kr = visit(t[1])
                key = (kl, kr, left[t], right[t])
                if cache is not None and key in cache:
                    return cache[key], key
                eq = 'xyab,yzcd,ace,bdf->xzef' if isinstance(op, _MPO) else 'tab,tcd,ace,bdf->tef'
                v = torch.einsum(eq, l, r, left[t], right[t])
            if cache is not None:
                cache[key] = v
            return v, key
        out, _ = visit(self.model.tree)
        return out.reshape(()) if isinstance(op, _MPO) else op[0] @ out.flatten()

    def energy(self, params, op):
        v = self.cores(params)
        return self.contract(v,v,op) / self.contract(v,v,self.identity)

    def matrix(self, rows, cols, op):
        cache = {}
        return torch.stack([torch.stack([self.contract(x,y,op,cache) for y in cols])
                            for x in rows])

    def _variation(self, v):
        # One vector of reduced perturbations, never a list of derivative states.
        sizes = [b.size(-1) for b in self.bases]
        x = self.bases[0].new_zeros(sum(sizes),requires_grad=True)
        increments = self.cores(x.split(sizes))
        return x, {t: v[t].detach()+increments[t] for t in v}

    @torch.enable_grad()
    def tangent(self, v, op, energy, **options):
        # Independent bra and ket offsets give the mixed derivative D^T D.
        x,left = self._variation(v)
        y,right = self._variation(v)
        overlap = self.contract(left,right,self.identity)
        grad, = torch.autograd.grad(overlap,x,create_graph=True)
        rhs, = torch.autograd.grad(self.contract(left,v,op) - energy.detach()*
                                   self.contract(left,v,self.identity),x,retain_graph=True)
        def action(direction):
            return torch.autograd.grad(grad,y,direction,retain_graph=True)[0]
        return minres(action,rhs,**options)

    @torch.enable_grad()
    def projected_pair(self,v,w,c,g,op,energy):
        x,left = self._variation(v)
        y,right = self._variation(w)
        overlap = self.contract(left,right,self.identity)
        grad, = torch.autograd.grad(overlap,x,create_graph=True)
        projected = torch.autograd.grad(grad,y,c,retain_graph=True)[0] @ g
        residual = self.contract(left,w,op)-energy*self.contract(left,w,self.identity)
        cross = torch.autograd.grad(residual,x)[0] @ c
        return projected,cross


def compose(a,b):
    """Ordered product for residual inner products in a common frame."""
    if isinstance(a,_MPO) and isinstance(b,_MPO):
        return _MPO(tuple(torch.einsum('ijpq,klqr->ikjlpr',x,y).flatten(0,1).flatten(1,2)
                          for x,y in zip(a.cores,b.cores,strict=True)))
    if isinstance(a,_MPO) or isinstance(b,_MPO):
        raise ValueError("use one operator format per batch")
    return (torch.outer(a[0],b[0]).flatten(),
            tuple((x[:,None] @ y[None,:]).flatten(0,1)
                  for x,y in zip(a[1],b[1],strict=True)))


@torch.no_grad()
def residual_grams(chart, params, ops, *, tangent=True):
    """Return full, tangent and normal Gram matrices. Operators must be Hermitian."""
    # Within this immutable batch, common reference subtrees share core objects.
    expanded = {}
    vs = []
    for p in params:
        v = {}
        for node,b,x in zip(chart.model.nodes,chart.bases,p,strict=True):
            key = (node.tree,x)
            if key not in expanded:
                expanded[key] = b @ x
            v[node.tree] = expanded[key]
        vs.append(v)
    overlaps = {}
    norms = [chart.contract(v,v,chart.identity,overlaps).sqrt() for v in vs]
    es = [chart.contract(v,v,o)/s.square() for v,o,s in zip(vs,ops,norms,strict=True)]
    ts = [chart.tangent(v,o,e) for v,o,e in zip(vs,ops,es)] if tangent else []
    full = es[0].new_zeros(len(vs),len(vs))
    tan, cross = torch.zeros_like(full), torch.zeros_like(full)
    for i,v in enumerate(vs):
        for j,w in enumerate(vs):
            if j >= i:
                if isinstance(ops[i],_MPO) or isinstance(ops[j],_MPO):
                    z = chart.contract(v,w,compose(ops[i],ops[j]))
                else:
                    # Bound the number of simultaneous product strings in H_i H_j.
                    def chunks(op):
                        for start in range(0,len(op[0]),64):
                            sl = slice(start,start+64)
                            yield op[0][sl],tuple(x[sl] for x in op[1])
                    z = sum(chart.contract(v,w,compose(a,b))
                            for a in chunks(ops[i]) for b in chunks(ops[j]))
                z -= es[j]*chart.contract(v,w,ops[i]) + es[i]*chart.contract(v,w,ops[j])
                z += es[i]*es[j]*chart.contract(v,w,chart.identity,overlaps)
                full[i,j] = full[j,i] = z/(norms[i]*norms[j])
            if tangent:
                projection, mixed = chart.projected_pair(v,w,ts[i],ts[j],ops[j],es[j])
                tan[i,j] = projection/(norms[i]*norms[j])
                cross[i,j] = mixed/(norms[i]*norms[j])
    if not all(z.isfinite().all() for z in (full,tan,cross)):
        raise ArithmeticError("invalid tree norm or residual")
    return (full,tan,full+tan-cross-cross.T) if tangent else (full,None,None)


@torch.no_grad()
def block_sweep(chart, params, ops, sweeps=2):
    """Batched local generalized Ritz correction on reduced multiplet blocks."""
    for _ in range(sweeps):
        for k in (*range(len(chart.bases)), *reversed(range(len(chart.bases)))):
            norms, actions = [], []
            for p,o in zip(params,ops,strict=True):
                v = chart.cores(p)
                t = chart.model.nodes[k].tree
                d = [v | {t:b} for b in chart.bases[k].unbind(-1)]
                norms.append(chart.matrix(d,d,chart.identity))
                actions.append(chart.matrix(d,d,o))
            n,h = torch.stack(norms),torch.stack(actions)
            if not torch.allclose(h,h.mT,atol=1e-9):
                raise ValueError("non-Hermitian effective action")
            s,u = torch.linalg.eigh(n)
            keep = s > s[:,-1:]*1e-12
            if not keep.any(-1).all():
                raise ArithmeticError("zero local metric")
            q = u * torch.where(keep,s.rsqrt(),0.)[:,None,:]
            a = q.mT @ h @ q
            shift = 1 + a.abs().sum((-1,-2))
            a += torch.diag_embed((~keep)*shift[:,None])
            update = q @ torch.linalg.eigh(a)[1][:,:,:1]
            for p,z in zip(params,update):
                p[k] = z[:,0]
    return params


def pivots(gram, tol):
    residual = gram.clone()
    ids = []
    for _ in range(len(gram)):
        j = int(residual.diagonal().argmax())
        if residual[j,j] <= tol**2:
            break
        ids.append(j)
        v = residual[:,j]/residual[j,j].sqrt()
        residual -= torch.outer(v,v)
        residual[j,:] = residual[:,j] = 0.
    return ids


@dataclass(frozen=True)
class TreeHistory:
    chart: Chart
    params: list
    energies: torch.Tensor
    gram: torch.Tensor
    pivots: tuple
    fallback: tuple
    innovation_gram: torch.Tensor
    reopened: tuple


class TreeProvider:
    """build(x) returns a list of bead operators. derivative(x) yields
    (coordinate index, bead, derivative operator) for stationary forces.
    """
    def __init__(self, chart, build, *, derivative=None, generator=None, features=None,
                 tol=1e-6, sweeps=3, split=False):
        if not 0 < tol < float('inf') or sweeps < 1:
            raise ValueError("invalid correction controls")
        self.chart, self.build, self.derivative = chart, build, derivative
        self.generator, self.features = generator, features
        self.tol, self.sweeps = tol, sweeps
        self.split = split

    @torch.no_grad()
    def evaluate(self,x,previous=None):
        c = self.chart
        ops = [c.operator(o) for o in self.build(x)]
        if not ops or (previous is not None and
                       (previous.chart is not c or len(previous.params)!=len(ops))):
            raise ValueError("incompatible history")
        seed = pack(c.model,c.device)
        ps = [list(seed) for _ in ops] if previous is None else [list(p) for p in previous.params]
        if self.generator is not None and previous is None:
            ps = [self.generator(f,p) for f,p in zip(self.features(x),ps,strict=True)]
        def gram():
            return residual_grams(c,ps,ops,tangent=False)[0]
        g,t,n = residual_grams(c,ps,ops,tangent=self.split)
        innovation = t+n if self.split else g
        ids = pivots(innovation,self.tol)
        stalled = []
        def solve(indices):
            block_sweep(c,[ps[i] for i in indices],[ops[i] for i in indices],self.sweeps)
        if ids:
            solve(ids)
            # An exactly vanishing sector can annihilate every single-node
            # derivative. Reopen allowed blocks before attempting transfer.
            after = gram()
            stalled = [i for i in ids if after[i,i] > self.tol**2]
            if stalled:
                rng = torch.Generator().manual_seed(0)
                for i in stalled:
                    ps[i] = [p + .01*torch.randn(p.shape,dtype=p.dtype,generator=rng).to(p.device)
                             for p in ps[i]]
                solve(stalled)
            # Try a solved chart on dependent histories; accept only lower energy.
            for j in range(len(ps)):
                if j not in ids:
                    i = ids[int(innovation[ids,j].abs().argmax())]
                    if c.energy(ps[i],ops[j]) < c.energy(ps[j],ops[j]):
                        ps[j] = list(ps[i])
            g = gram()
        fallback = (g.diagonal()>self.tol**2).nonzero().flatten().tolist()
        if fallback:
            solve(fallback)
            g = gram()
        if (g.diagonal().abs()>self.tol**2).any():
            raise ArithmeticError("unresolved tree residual; enrich the reference")
        energies = torch.stack([c.energy(p,o) for p,o in zip(ps,ops)])
        return TreeHistory(c,ps,energies,g,tuple(ids),tuple(fallback),innovation,tuple(stalled))

    def __call__(self,x,previous=None):
        if self.derivative is None:
            raise ValueError("supply Hamiltonian derivatives for dynamics")
        h = self.evaluate(x,previous)
        force = torch.zeros_like(x)
        for index,j,terms in self.derivative(x):
            force[index] -= self.chart.energy(h.params[j],self.chart.operator(terms))/len(h.params)
        return h.energies.mean(),force,h


@torch.enable_grad()
def stationary_transport(chart, params, op, perturbation, *, cutoff=1e-10, maxiter=512):
    """Stationary response using a reusable differentiation graph for HVPs."""
    sizes = [p.numel() for p in params]
    x = torch.cat(params).detach().requires_grad_(True)
    grad, = torch.autograd.grad(chart.energy(x.split(sizes),op),x,create_graph=True)
    b, = torch.autograd.grad(chart.energy(x.split(sizes),perturbation),x)
    def action(direction):
        return torch.autograd.grad(grad,x,direction,retain_graph=True)[0]
    return implicit_response(action,b,cutoff,maxiter=maxiter).split(sizes)


class TreeRing:
    """RingSampler adapter. Supply a certified lower bound for E2 per bead
    and a deterministic independent tensor reference for ambiguous decisions.
    """
    def __init__(self, provider, lower, reference_energy):
        self.provider, self.lower, self.reference_energy = provider, lower, reference_energy

    def __call__(self,x,previous=None):
        from types import SimpleNamespace
        h = self.provider.evaluate(x,None if previous is None else previous.tree)
        e = h.energies
        if len(e)!=len(x):
            raise ValueError("expected one tree per bead")
        gap = torch.as_tensor(self.lower(x),device=e.device,dtype=e.dtype).expand_as(e)-e
        if not (gap.isfinite() & (gap>0)).all():
            # Cannot identify the ground state by residual alone.
            energy = self.reference_energy(x)
            bound = e.new_zeros(())
        else:
            energy = e.mean()
            bound = (h.gram.diagonal().abs()/gap).mean()
        return energy,None,SimpleNamespace(tree=h,energy_bound=bound,
                                           beads=len(e))
