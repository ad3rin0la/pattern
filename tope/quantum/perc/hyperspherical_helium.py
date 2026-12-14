"""Two-electron infinite-nuclear-mass Coulomb benchmark, atomic units.

x=(r1+r2)/sqrt(2), y=(r1-r2)/sqrt(2), R=sqrt(x^2+y^2).
Spatial singlet exchange symmetry is even degree on y. Trial radial
factor exp(-zeta R) is common to angular channels; not a converged
helium radial basis or an orbital active-space calculation.
"""
import math
import torch
from .hyperspherical import balanced
from .hyperspherical_tree import (AngularTree,AngularOperator,SharedAngularOperator,
    coulomb_subtree_term,random_tree,canonicalize_angular)
from .hyperspherical_recoupling import rotate_plane

A=balanced(range(3))
B=balanced(range(3,6))
TREE=(A,B)


def helium_trial(kmax,rank=1,*,seed=3):
    s=random_tree(TREE,kmax,rank,root_degrees=tuple(range(0,kmax+1,2)),seed=seed)
    cores=dict(s.cores)
    cores[TREE]={key:v for key,v in cores[TREE].items() if key[1]%2==0}
    return canonicalize_angular(AngularTree(TREE,cores))


def helium_angular_energy(state,*,Z=2.):
    if state.tree!=TREE or Z<=0 or any(kb%2 for _,kb,_ in state.cores[TREE]):
        raise ValueError("fixed helium singlet geometry and exchange parity required")
    ref=state.parameters()[0].real
    one=ref.new_ones(())
    kinetic=AngularOperator(kinetic_scale=1.).energy(state)
    rep=coulomb_subtree_term(TREE,B,one,total_mass=1.,reduced_mass=1.,
                             charge_product=1/math.sqrt(2))
    Vee=SharedAngularOperator(TREE,[rep]).energy(state)
    # r1=(x+y)/sqrt(2); coordinate change Q is -pi/4.
    # The wavefunction transforms by Q^T, a +pi/4 rotation.
    moved=state
    for i in range(3):
        moved=rotate_plane(moved,i,i+3,ref.new_tensor(math.pi/4))
    attr=coulomb_subtree_term(TREE,A,one,total_mass=1.,reduced_mass=1.,charge_product=-Z)
    Ven=2*SharedAngularOperator(TREE,[attr]).energy(moved)
    return kinetic,Ven+Vee


def helium_variational_energy(state,*,Z=2.):
    """Analytically minimize radial exponent of common exponential.
    <R^-1>=2*zeta/5, <R^-2>=4*zeta^2/20 for d=6.
    Energy = a*zeta^2+b*zeta; zeta>0. Variational upper bound.
    """
    L,V=helium_angular_energy(state,Z=Z)
    a=.5+L/10
    b=2*V/5
    if not bool(b.detach()<0):raise RuntimeError("unbound radial trial")
    zeta=-b/(2*a)
    return -b.square()/(4*a),zeta


def optimize_helium(kmax,rank=1,*,seed=3,steps=30,tol=1e-7):
    state=helium_trial(kmax,rank,seed=seed)
    opt=torch.optim.LBFGS(state.parameters(),max_iter=steps,tolerance_grad=tol*.05,
                         line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad();E,_=helium_variational_energy(state);E.backward();return E
    opt.step(closure);E=closure()
    residual=math.sqrt(sum(float(p.grad.norm().square()) for p in state.parameters() if p.grad is not None))
    return state,dict(energy=float(E.detach()),gradient_residual=residual,
                      converged=residual<=tol,parameters=sum(p.numel() for p in state.parameters()))
