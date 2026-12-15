"""Resident magnetic environments for fixed-topology real SU(2) trees."""
import torch

from .su2_dmrg import _MPO, _prepare
from .transfer_kernels import transfer, product_local_matrix, static_ritz


class _Messages:
    def __init__(self, root, cores, operators, mpo, graph=None):
        self.graph = graph
        self.root, self.cores, self.mpo = root, cores, mpo
        self.up = {}
        self.outside = {}
        self.builds = 0

        def init(node):
            if node.leaf is None:
                init(node.left)
                init(node.right)
                return
            op = operators[node.tree]
            leaf = node.leaf.to(op)
            self.up[id(node)] = torch.einsum("pa,...pq,qb->...ab", leaf, op, leaf)

        init(root)
        shape = (1, 1, 1, 1) if mpo else (len(operators[0]), 1, 1)
        self.outside[id(root)] = operators[0].new_ones(shape)

    def inside(self, node):
        key = id(node)
        if key not in self.up:
            c = self.cores[key]
            rule = "xyab,yzcd,ace,bdf->xzef" if self.mpo else "tab,tcd,ace,bdf->tef"
            a, b = self.inside(node.left), self.inside(node.right)
            if self.mpo:
                self.up[key] = self.contract(rule, a, b, c, c)
            else:
                self.up[key] = self.kernel("transfer-up", transfer, a, b, c)
            self.builds += 1
        return self.up[key]

    def down(self, node):
        key = id(node)
        if key not in self.outside:
            parent = node.parent
            c = self.cores[id(parent)]
            if node is parent.left:
                sibling = parent.right
                rule = "yzcd,xzef,ace,bdf->xyab" if self.mpo else "tcd,tef,ace,bdf->tab"
            else:
                sibling = parent.left
                rule = "xyab,xzef,ace,bdf->yzcd" if self.mpo else "tab,tef,ace,bdf->tcd"
            a, b = self.inside(sibling), self.down(parent)
            if self.mpo:
                self.outside[key] = self.contract(rule, a, b, c, c)
            else:
                # Treat the two contracted axes as children, the open one as output.
                axes = (1,2,0) if node is parent.left else (0,2,1)
                self.outside[key] = self.kernel("transfer-down", transfer, a, b, c.permute(axes))
        return self.outside[key]

    def kernel(self, name, fn, *args):
        return fn(*args) if self.graph is None else self.graph.call(name, fn, *args)

    def contract(self, rule, *args):
        if self.graph is None:
            return torch.einsum(rule, *args)
        return self.graph.call('tree:'+rule, lambda *x: torch.einsum(rule, *x), *args)

    def changed(self, node):
        # A changed core invalidates its ancestors and every outside message
        # except those of the changed node and its ancestors.
        keep = {}
        while node is not None:
            key = id(node)
            self.up.pop(key, None)
            if key in self.outside:
                keep[key] = self.outside[key]
            node = node.parent
        self.outside = keep


class _Operator:
    def __init__(self, model, prepared, cores, run, batch, graph=None):
        self.parts = []
        if isinstance(prepared, _MPO):
            chunks = [(None, prepared.cores)]
        else:
            c, w = prepared
            chunks = ((run.tensor(c[i:i+batch]), [o[i:i+batch] for o in w])
                      for i in range(0, len(c), batch))
        for coeff, ops in chunks:
            messages = _Messages(model.root, cores, [run.tensor(o) for o in ops], coeff is None, graph=graph)
            self.parts.append((coeff, messages))

    def reweight(self, weights):
        """Only coefficients change; projected leaf operators and messages survive."""
        if sum(len(c) for c,_ in self.parts) != len(weights):
            raise ValueError("resident operator weight count changed")
        offset = 0
        for i, (c,m) in enumerate(self.parts):
            self.parts[i] = (weights[offset:offset+len(c)],m)
            offset += len(c)

    def value(self):
        return sum(m.inside(m.root).reshape(()) if c is None else
                   c @ m.inside(m.root).flatten() for c, m in self.parts)

    def matrix(self, node, basis):
        p = basis.shape[-1]
        out = basis.new_zeros(p, p)
        for c, m in self.parts:
            args = (m.inside(node.left), m.inside(node.right), m.down(node), basis)
            if c is None:
                v = m.contract("xyab,yzcd,xzef,bdfq->aceq", *args)
                out += basis.reshape(-1, p).T @ v.reshape(-1, p)
            else:
                out += m.kernel("product-local-matrix", product_local_matrix, *args, c)
        return out


class ResidentTree:
    """Fixed ordered SU(2) chart; reuse device bases, vectors and norm messages.

    Owns the model exclusively until export. Changing topology, rank, sectors
    or the local basis requires a new session. ProductPlan coefficients can
    change, but its operator snapshots and site order must remain fixed.
    """
    def __init__(self, model, plan, run, graph=None):
        graph = graph if graph is not None else getattr(run, 'graph', None)
        self.graph = graph
        if (tuple(model.order) != tuple(range(len(model.sites))) or
                tuple(s.dim for s in model.sites) != plan.dims or
                plan.execution is not run):
            raise ValueError("resident tree requires compatible ordered product chart")
        self.model, self.plan, self.run = model, plan, run
        self.bases = {id(n): run.tensor(model._core(n, True)) for n in model.nodes}
        self.cores = {id(n): run.tensor(model._core(n)) for n in model.nodes}
        self.vectors = {id(n): run.tensor(torch.cat([b.flatten() for b in n.blocks.values()]))
                        for n in model.nodes}
        self.batch = min(model.batch, max(1, model.local_elements //
                         max(b.numel() for b in self.bases.values())))
        self.norm = _Operator(model, model.identity, self.cores, run, self.batch, graph=graph)
        self.ham = None
        self.invalid = False

    def sweep(self, coefficients, sweeps=8, tolerance=1e-11):
        if self.invalid:
            raise RuntimeError("resident session invalidated by a failed sweep")
        try:
            return device_sweep(self.model, coefficients, sweeps, tolerance,
                                self.run, session=self,
                                profile=getattr(self.run, 'profile_sweeps', False))
        except Exception:
            self.invalid = True
            raise

    def export(self):
        """Explicit host synchronization for consumers of model.blocks."""
        if self.invalid:
            raise RuntimeError('cannot export invalid resident session')
        _export_vectors(self.model, self.vectors)
        return self.model


def _export_vectors(model, vectors):
    for node in model.nodes:
        vector = vectors[id(node)].cpu().double()
        offset = 0
        for key, block in node.blocks.items():
            node.blocks[key] = vector[offset:offset+block.numel()].reshape_as(block).clone()
            offset += block.numel()


@torch.no_grad()
def device_sweep(model, hamiltonian, sweeps, tolerance, run, *, session=None, graph=None, profile=False):
    if session is None:
        prepared = _prepare(hamiltonian, model.sites, model.order)
        bases = {id(n): run.tensor(model._core(n, True)) for n in model.nodes}
        cores = {id(n): run.tensor(model._core(n)) for n in model.nodes}
    else:
        if session.model is not model or session.run is not run:
            raise ValueError("resident tree owner mismatch")
        prepared = (session.plan.weights(hamiltonian), session.plan.ops)
        bases, cores = session.bases, session.cores
    batch = min(model.batch, max(1, model.local_elements // max(b.numel() for b in bases.values())))
    norm = (_Operator(model, model.identity, cores, run, batch, graph=graph)
            if session is None else session.norm)
    if session is not None and session.ham is not None:
        ham = session.ham
        ham.reweight(prepared[0])
    else:
        ham = _Operator(model, prepared, cores, run, batch,
                        graph=graph if session is None else session.graph)
        if session is not None:
            session.ham = ham
    single = run.dtype == torch.float32
    threshold = 2e-5 if single else 1e-8
    vectors = ({id(n): run.tensor(torch.cat([b.flatten() for b in n.blocks.values()]))
                for n in model.nodes} if session is None else session.vectors)
    from contextlib import nullcontext
    region = torch.profiler.record_function if profile else lambda _: nullcontext()
    deferred = getattr(run, 'deferred_audit', False) and not single
    history = []
    for _ in range(sweeps):
        valid = torch.ones((), dtype=torch.bool, device=run.device) if deferred else None
        for node in (*reversed(model.nodes), *model.nodes):
            basis = bases[id(node)]
            with region('perc::local_assembly'):
                metric, h = norm.matrix(node, basis), ham.matrix(node, basis)
            if deferred:
                with region('perc::static_ritz'):
                    vector, ok = static_ritz(metric, h, vectors[id(node)], threshold)
                valid = valid & ok
                vectors[id(node)] = vector
                cores[id(node)] = (basis.flatten(0, 2) @ vector).reshape(basis.shape[:-1])
                for _, messages in norm.parts + ham.parts:
                    messages.changed(node)
                continue
            if not torch.allclose(h, h.T, atol=threshold, rtol=threshold):
                raise ValueError("non-Hermitian local Hamiltonian")
            # Whiten in FP64 on Metal's host solver, without moving tree messages.
            if single:
                metric, h = metric.cpu().double(), h.cpu().double()
            # Equilibrate before truncation: a small diagonal may be a weak
            # Schmidt channel, not a linearly dependent basis vector.
            diag = metric.diagonal()
            scale = diag.clamp_min(1e-24).rsqrt()
            original_metric = metric
            metric = scale[:, None] * metric * scale
            with region('perc::metric_eigh'):
                ev, u = torch.linalg.eigh((metric + metric.T) / 2)
            keep = ev > max(1e-16, float(ev[-1]) * (1e-6 if single else 1e-12))
            if not keep.any():
                raise ValueError("singular local norm")
            q = scale[:, None] * u[:, keep] / ev[keep].sqrt()
            with region('perc::local_eigh'):
                _, v = torch.linalg.eigh(q.T @ ((h + h.T) / 2) @ q)
            # A truncated local metric can discard a component of the
            # previous state. Keep that state if the Ritz update raises energy.
            old = vectors[id(node)].cpu().double() if single else vectors[id(node)]
            candidate = q @ v[:, 0]
            def quotient(y):
                return (y @ h @ y) / (y @ original_metric @ y)
            if quotient(candidate) > quotient(old):
                continue
            vector = vectors[id(node)] = run.tensor(candidate)
            cores[id(node)] = (basis.flatten(0, 2) @ vector).reshape(basis.shape[:-1])
            for _, messages in norm.parts + ham.parts:
                messages.changed(node)
        with region('perc::sweep_audit'):
            denom = norm.value()
            e = ham.value() / denom
            if deferred:
                audit = valid & torch.isfinite(denom) & (denom > 1e-28) & torch.isfinite(e)
                # A single explicit host read for validity and sweep energy.
                audit_value, energy = torch.stack((audit.to(e.dtype),e)).tolist()
                if not audit_value:
                    raise ValueError("deferred tree sweep audit failed")
                history.append(energy)
            else:
                if not torch.isfinite(denom) or denom <= 1e-28:
                    raise ValueError("invalid tree norm")
                history.append(float(e))
        if len(history) > 1 and abs(history[-1] - history[-2]) <= tolerance:
            break

    if session is None:
        _export_vectors(model, vectors)
    model.local_solves += 2 * len(model.nodes) * len(history)
    model.max_local_dimension = max(model.max_local_dimension, *(b.shape[-1] for b in bases.values()))
    model.max_magnetic_dimension = max(model.max_magnetic_dimension,
                                       *(b.numel() // b.shape[-1] for b in bases.values()))
    model.history.extend(history)
    model.converged = len(history) > 1 and abs(history[-1] - history[-2]) <= tolerance
    return history[-1]
