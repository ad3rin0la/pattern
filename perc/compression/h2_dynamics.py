"""Conservative 1D H2 vibration on interpolated fixed electronic-rank charts.
Atomic units. Fitted BO curves, not on-the-fly electronic MD or a thermal ensemble.
"""
import json,math
from pathlib import Path
import numpy as np
import torch
from .h2_reference import operators
from .resource_extensions import smooth_energy,trajectory
D=torch.float64

def run():
    ids=[3,6,9,12]
    def h(R):return operators(float(R))[0][np.ix_(ids,ids)]
    _,U=np.linalg.eigh(h(1.4));v=U[:,0];grid=np.linspace(1.05,1.95,27);full=[];rank1=[]
    for R in grid:
        H=h(R);full.append(np.linalg.eigvalsh(H)[0]);rank1.append(v@H@v)
    def chart(vals):
        coeff=torch.tensor(np.polynomial.polynomial.polyfit((grid-1.4)/.55,vals,10),dtype=D)
        def energy(x):
            u=(x[0]-1.4)/.55;out=coeff[-1]
            for c in reversed(coeff[:-1]):out=out*u+c
            return out
        return energy
    low,high=chart(rank1),chart(full);score=lambda x:((x[0]-1.4).square()-.018**2)/(.075**2-.018**2);E=lambda x:smooth_energy(x,[low,high],[score])[0]
    errE=[];errF=[]
    for R in np.linspace(1.17,1.7,15)+.00037:
        t=torch.tensor([R],dtype=D,requires_grad=True);e=E(t);f=-torch.autograd.grad(e,t)[0].item();exact=np.linalg.eigvalsh(h(R))[0];delta=1e-4;force=-(np.linalg.eigvalsh(h(R+delta))[0]-np.linalg.eigvalsh(h(R-delta))[0])/(2*delta);errE.append(abs(e.item()-exact));errF.append(abs(f-force))
    rows=[]
    for dt in (4.,2.,1.):
        p,e=trajectory(torch.tensor([1.65],dtype=D),torch.zeros(1,dtype=D),918.076,E,dt,round(4000/dt));weights=torch.stack([smooth_energy(q,[low,high],[score])[1] for q in p]);rows.append(dict(dt_au=dt,steps=len(e)-1,max_drift_ha=float((e-e[0]).abs().max()),minimum_R=float(p.min()),maximum_R=float(p.max()),rank1_only_fraction=float((weights[:,0]>.999999).double().mean()),transition_fraction=float(((weights[:,0]>1e-6)&(weights[:,0]<.999999)).double().mean()),rank4_only_fraction=float((weights[:,1]>.999999).double().mean())))
    return dict(training_geometries=len(grid),independent_geometries=len(errE),max_energy_error_ha=max(errE),max_force_error_ha_per_bohr=max(errF),trajectories=rows,low_rank=1,high_rank=4,note='Rank4 is determinant-sector dimension; ground-state singlet is embedded in it. Interpolated fixed-chart BO surfaces, not on-the-fly electronic dynamics.')
if __name__=='__main__':
    torch.set_num_threads(1);r=run();Path(__file__).with_name('h2_dynamics_results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
