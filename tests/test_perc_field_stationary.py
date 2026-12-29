"""Independent CPU numerical checks; also runnable without PyTorch."""
import importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

_spec = importlib.util.spec_from_file_location(
    "field_stationary", Path(__file__).parents[1] / "tope/quantum/perc/field_stationary.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def solve(source, i, j, weight, strength):
    def scatter(k, x):
        out = np.zeros_like(source)
        np.add.at(out, k, x)
        return out
    degree = np.bincount(np.r_[i, j], weights=np.r_[weight, weight], minlength=len(source))
    step = 1/(1+float(strength.max())+2*degree.max())
    f, residual = m.stationary_field(source, i, j, weight, strength, scatter, step=step, iterations=140)
    objective = lambda x: float(m.field_energy(x.reshape(source.shape), source, i, j, weight, strength))
    grad = lambda x: m.field_gradient(x.reshape(source.shape), source, i, j, weight, strength, scatter).ravel()
    return f, residual, objective, grad


def test_stationary_against_independent_bfgs():
    rng = np.random.default_rng(932)
    source = rng.normal(size=(5, 2, 4))
    i, j = np.arange(4), np.arange(1,5)
    f, residual, objective, grad = solve(source, i,j,np.full(4, .2), np.full((1,2,1), .6))
    ref = minimize(objective, np.zeros(f.size), jac=grad, method='BFGS', options={'gtol': 1e-10})
    assert np.linalg.norm(residual) < 1e-10
    assert abs(objective(f.ravel())-ref.fun) < 1e-11
    assert np.linalg.norm(f.ravel()-ref.x) < 3e-7
    a = rng.normal(size=f.size)
    eps = 1e-5
    # Audit analytic gradient independently away from the minimum.
    assert abs((objective(a+eps)-objective(a-eps))/(2*eps)-grad(a).sum()) < 1e-7


def test_connected_three_site_energy_and_size_consistency():
    source = np.array([.8, -.3, 1.1])[:,None,None]
    def energy(ids):
        s = source[list(ids)]
        i,j = np.triu_indices(len(ids),1)
        f, _, obj, _ = solve(s,i,j,np.full(len(i), .4),np.full((1,1,1), .7))
        return obj(f.ravel())
    from itertools import combinations
    increment = sum((-1)**(3-k)*energy(ids) for k in (1,2,3) for ids in combinations(range(3),k))
    assert abs(increment) > 1e-4
    i,j = np.array([0]),np.array([1])
    s, _, obj, _ = solve(source,i,j,np.array([.4]),np.full((1,1,1),.7))
    assert abs(obj(s.ravel()) - energy((0,1))-energy((2,))) < 1e-12
