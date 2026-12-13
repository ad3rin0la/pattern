"""Conservative polynomial fit to synthetic electronic energies AND generalized forces.
Not a PERC model, not a molecular potential; independent pipeline control only.
"""
import json
from pathlib import Path
import numpy as np
from control import hamiltonian,exact,operators,KCAL
ROOT=Path(__file__).resolve().parent
powers=[(i,j) for i in range(7) for j in range(7-i)]
def basis(q,z,dq=0,dz=0):
    return np.array([(i if dq else 1)*(j if dz else 1)*q**(i-dq)*z**(j-dz) if i>=dq and j>=dz else 0 for i,j in powers])
def datum(q,z):
    H,D,_,_,_,_=hamiltonian(6,q,offset=.02*z);e,v=exact(H)
    _,occ,*_=operators(6);dz=.02*(occ@np.cos(np.pi*np.linspace(-1,1,6)))
    return np.array([e,float(v@(D@v)),float(v@(dz*v))])
train=[(q,z) for q in np.linspace(-1,1,9) for z in np.linspace(-1,1,5)]
test=[(q,z) for q in np.linspace(-.875,.875,8) for z in (-.75,-.25,.25,.75)]
A=[];Y=[]
for q,z in train:
    A.extend([basis(q,z),.2*basis(q,z,1),.2*basis(q,z,0,1)]);Y.extend(datum(q,z)*[1,.2,.2])
c=np.linalg.lstsq(A,Y,rcond=None)[0];errs=[]
for q,z in test:errs.append(np.array([basis(q,z)@c,basis(q,z,1)@c,basis(q,z,0,1)@c])-datum(q,z))
errs=np.array(errs);res={'provenance':'synthetic model, independent polynomial; not PERC potential','train_configurations':len(train),'held_out_configurations':len(test),'energy_rmse_kcal_mol':float(np.sqrt(np.mean(errs[:,0]**2))*KCAL),'generalized_force_rmse_Eh':float(np.sqrt(np.mean(errs[:,1:]**2))),'max_abs_energy_error_kcal_mol':float(np.max(abs(errs[:,0]))*KCAL),'powers':powers,'coefficients_Eh':c.tolist()}
(ROOT/'control_fit.json').write_text(json.dumps(res,indent=2));print(json.dumps({k:v for k,v in res.items() if k not in ('powers','coefficients_Eh')},indent=2))
