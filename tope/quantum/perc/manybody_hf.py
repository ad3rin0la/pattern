"""Sparse effective fermion Hamiltonian in symmetric orthogonalized AO order."""
import torch


class ManyBodyInteraction:
    """Terms (creation indices, annihilation indices, coupling) in interleaved spin order.

    Each represents g*(O+O†)/2 with O = a†_i1 ... a†_ik a_jk ... a_j1.
    The one-electron core and nuclear constant remain separate.
    """
    def __init__(self, n, terms):
        self.n = n
        self.terms = []
        for rows, cols, g in terms:
            rows, cols = tuple(rows), tuple(cols)
            if (len(rows) < 2 or len(rows) != len(cols) or
                    any(len(set(t)) != len(t) for t in (rows, cols)) or
                    any(type(i) is not int or not 0 <= i < 2*n for i in rows+cols) or
                    sum(i%2 for i in rows) != sum(i%2 for i in cols)):
                raise ValueError("expected distinct spin-conserving index lists")
            value = torch.as_tensor(g)
            if value.ndim or value.is_complex() or not value.isfinite():
                raise ValueError("expected finite real coupling")
            self.terms.append((rows, cols, g))
        if not self.terms:
            raise ValueError("supply effective interaction terms")

    def energy(self, p, root):
        if root.shape != (self.n,self.n):
            raise ValueError("interaction basis size mismatch")
        d = root.T @ p @ root
        if d.ndim == 2:
            d = torch.stack((d/2,d/2))
        spin = torch.diag_embed(d.permute(1,2,0)).transpose(1,2).reshape(2*self.n,2*self.n)
        return sum(torch.as_tensor(g,device=p.device,dtype=p.dtype) *
                   torch.linalg.det(spin[list(i)][:,list(j)]) for i,j,g in self.terms)

    def field(self, p, root):
        # Differentiate Wick minors, including singular occupied subblocks.
        track = torch.is_grad_enabled() and (p.requires_grad or root.requires_grad or
                any(torch.is_tensor(g) and g.requires_grad for _,_,g in self.terms))
        with torch.enable_grad():
            density = p if p.requires_grad else p.detach().requires_grad_()
            grad, = torch.autograd.grad(self.energy(density, root), density, create_graph=track)
        return (grad+grad.mT)/2

    def transition(self, bra, ket):
        """Generalized Slater–Condon element via bordered overlap determinants."""
        overlap = bra.T @ ket
        result = overlap.new_zeros(())
        for rows, cols, g in self.terms:
            k = len(rows)
            if k > len(overlap):
                continue
            def element(i, j):
                top = torch.cat((overlap, bra[list(i)].T), dim=1)
                bottom = torch.cat((ket[list(j)], overlap.new_zeros(k,k)), dim=1)
                return (-1)**k * torch.linalg.det(torch.cat((top,bottom)))
            result = result + torch.as_tensor(g,device=bra.device,dtype=bra.dtype) * (
                element(rows,cols)+element(cols,rows))/2
        return result


def require_interaction(value):
    if not isinstance(value, ManyBodyInteraction):
        raise TypeError("PERC requires ManyBodyInteraction, not Coulomb integrals")
    return value


def molecular_interaction(options):
    if "interaction" in options:
        if "eri_format" in options:
            raise ValueError("specify interaction only once")
        options["eri_format"] = options.pop("interaction")
    require_interaction(options.get("eri_format"))
