"""Small neutral cluster CCANN with a fitted Gaussian radial network."""
from itertools import combinations
import torch
from tope.quantum.perc.mlip import PERCMLIP


class ManyBody(torch.nn.Module):
    def __init__(self, weights, ms=None):
        super().__init__()
        self.weights, self.ms = weights, ms

    def features(self, z, x):
        n = len(z)
        if not 1 <= n <= 4 or not set(z.tolist()) <= {1,2}:
            raise ValueError("H/He clusters of size 1 to 4 only")
        i,j = torch.triu_indices(n,n,1,device=x.device)
        d = (x[i]-x[j]).norm(dim=1)
        if (d<1e-6).any():
            raise ValueError("coincident atoms")
        # Edge -> atom -> edge messages. Exclude the receiving bond itself.
        occ = torch.exp(-1.8*(d-.74))
        degree = x.new_zeros(n).index_add(0,i,occ).index_add(0,j,occ)
        order = 1/(1+degree[i]+degree[j]-2*occ)
        rep = (z[i]*z[j]*torch.exp(-3*d)/d).sum()
        pair = (-5*occ*order).sum()
        # Isotropic Fourier shell averages, no distance cutoff.
        global_e = (.01*torch.sinc(d[:,None]*x.new_tensor([.25,.5])).sum(1)/(1+d*d)).sum()
        desc = [d.sum(),d.square().sum().sqrt(),degree.square().sum().sqrt(),
                (order*occ).sum()]
        many = x.sum()*0
        for k in (3,4):
            for sites in combinations(range(n),k):
                a,b = zip(*combinations(sites,2))
                lengths = (x[list(a)]-x[list(b)]).norm(dim=1)
                message = torch.exp(-lengths.mean())*degree[list(sites)].mean()
                many = many + message
                desc.append(message)
        # Symmetric pooling over all faces of the tetrahedron.
        if n==4:
            desc = desc[:4]+[sum(desc[4:8]),desc[-1]]
        return torch.stack(desc), rep+pair+global_e+many

    def key(self,z):
        ms = int(z.sum())%2 if self.ms is None else self.ms
        return ''.join(map(str,sorted(z.tolist())))+'_'+str(ms)

    def energy_score(self,z,x):
        atomic = sum(self.weights["atoms"][str(a)] for a in z.tolist())
        if len(z)==1 and self.ms in (None,int(z[0])%2):
            return atomic+x.sum()*0, x.sum()*0
        centers,coef,scale = self.weights[self.key(z)]
        desc,base = self.features(z,x)
        dist = ((desc-x.new_tensor(centers))/x.new_tensor(scale)).square().sum(1)
        activation = torch.exp(-dist)
        electronic = activation @ x.new_tensor(coef)
        # Smooth support proxy; thresholds are experimental.
        support = (activation.square().sum() / (activation.sum()+1e-15))
        score = 1.2 - 3*support
        if len(z)==3:
            a,b = x[1:]-x[0]
            score = score + 10*torch.linalg.cross(a,b).square().sum()
        if len(z)==4:
            # Full reference until transverse forces pass independent validation.
            score = x.sum()*0+1
        return atomic+base+electronic, score

    def predict(self,z,r,training=False):
        x = r if r.requires_grad else r.detach().requires_grad_(True)
        e,_ = self.energy_score(z,x)
        return e,-torch.autograd.grad(e,x,create_graph=training)[0]

    def adaptive(self,teacher):
        if hasattr(teacher,"ms") and self.ms != teacher.ms:
            raise ValueError("set matching explicit twice-Ms on both models")
        return PERCMLIP(self,reference=teacher,score=lambda z,x:self.energy_score(z,x)[1])
