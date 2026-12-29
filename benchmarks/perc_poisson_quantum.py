"""Small independent electronic-state and asymptotic validation report."""
import json
from pathlib import Path
import sys,time
# Permit the native NumPy field regression without importing the optional
# PyTorch/PyG front end.
import types
p=Path(__file__).resolve().parents[1]
for name,folder in (("tope",p/"tope"),("tope.quantum",p/"tope"/"quantum")):
    mod=types.ModuleType(name);mod.__path__=[str(folder)];sys.modules[name]=mod
# The NumPy-only modules need the package path, not the full torch/PyG imports.
import types
p=Path(__file__).resolve().parents[1]
mod=types.ModuleType("tope.quantum.perc");mod.__path__=[str(p/"tope"/"quantum"/"perc")];sys.modules[mod.__name__]=mod
sys.path.insert(0,str(p/"tests"))
from test_perc_poisson_quantum import compare,hydrogen_basis_results
import numpy as np

def main():
    rows=[]
    for name,z,R,q,s in [
            ("H2_equilibrium",[1,1],[[0,0,0],[0,0,1.4]],0,0),
            ("H2_stretched",[1,1],[[0,0,0],[0,0,6.]],0,0),
            ("H2_plus",[1,1],[[0,0,-1],[0,0,1]],1,1),
            ("HeH_plus",[2,1],[[0,0,0],[0,0,1.5]],1,0),
            ("H4_chain",[1]*4,[[0,0,i*1.8] for i in range(4)],0,0)]:
        t=time.perf_counter()
        result,metrics=compare(z,R,q,s)
        row=dict(name=name,**metrics,validation_seconds=time.perf_counter()-t)
        if q:
            radii=np.array([30.,60.,120.,240.])
            V=result.potential(np.column_stack((radii,radii*0,radii*0)))
            row["monopole"]=[dict(radius=float(r),rV=float(r*v),error=float(abs(r*v-q))) for r,v in zip(radii,V)]
        rows.append(row)
        print(json.dumps(row),flush=True)
    report={"units":"Hartree, bohr","basis":"STO-3G","results":rows,
            "hydrogen_continuum_basis_convergence":hydrogen_basis_results()}
    if len(sys.argv)>1:
        Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+"\n")
    else:
        print(json.dumps(report,indent=2))
if __name__=="__main__": main()
