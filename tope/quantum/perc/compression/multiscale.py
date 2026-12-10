"""Mass-weighted hierarchical coarse dynamics and static Schur operators.

Conservative reduced-coordinate dynamics with a fixed unresolved residual.
No claims about thermodynamic coarse graining, memory kernels, or exact
transfer of eliminated kinetic energy. Use force residuals to audit model.
"""
from dataclasses import dataclass
import torch


def schur_action(rr,re,ee,er,x):
    """Apply Schur complement without forming it; ee must be invertible."""
    return rr@x-re@torch.linalg.solve(ee,er@x)


@dataclass(frozen=True)
class MassHierarchy:
    masses: torch.Tensor
    maps: tuple  # each map is an orthonormal embedding of parent groups

    @classmethod
    def from_partitions(cls,masses,partitions):
        m=torch.as_tensor(masses,dtype=torch.float64)
        if m.ndim!=1 or not len(m) or torch.any(m<=0):raise ValueError("positive masses required")
        maps=[];weights=m
        for groups in partitions:
            ids=[i for g in groups for i in g]
            if sorted(ids)!=list(range(len(weights))) or not all(groups):raise ValueError("groups must partition previous level")
            p=weights.new_zeros((len(weights),len(groups)));new=[]
            for j,g in enumerate(groups):
                if not g:raise ValueError("empty group")
                w=weights[list(g)];total=w.sum()
                p[list(g),j]=(w/total).sqrt();new.append(total)
            maps.append(p);weights=torch.stack(new)
        return cls(m,tuple(maps))

    def embedding(self,level):
        if not 0<=level<=len(self.maps):raise ValueError("invalid hierarchy level")
        p=torch.eye(len(self.masses),dtype=self.masses.dtype,device=self.masses.device)
        for a in self.maps[:level]:p=p@a
        return p

    def project(self,positions,velocities,level):
        p=self.embedding(level);s=self.masses.sqrt()[:,None]
        x=s*positions;v=s*velocities
        q=p.T@x;u=p.T@v
        residual=x-p@q
        return q,u,residual,.5*(v-p@u).square().sum()

    def lift(self,q,residual,level):
        return (self.embedding(level)@q+residual)/self.masses.sqrt()[:,None]

    def reduced_force(self,forces,level):
        p=self.embedding(level);f=forces/self.masses.sqrt()[:,None]
        projected=p.T@f
        error=torch.linalg.norm(f-p@projected)
        return projected,error

    def step(self,q,u,residual,level,dt,energy_forces):
        """Velocity-Verlet on fixed reduced manifold. Callback returns (E,F)."""
        if dt<=0: raise ValueError("positive timestep required")
        _,f=energy_forces(self.lift(q,residual,level))
        a,_=self.reduced_force(f,level)
        u=u+.5*dt*a;q=q+dt*u
        e,f=energy_forces(self.lift(q,residual,level))
        a,error=self.reduced_force(f,level)
        u=u+.5*dt*a
        return q,u,e+.5*u.square().sum(),error
