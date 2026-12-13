"""Independent finite molecular fragment screening benchmark (optional PySCF).

Reports exact-subset audit on a finite universe, not prospective cost savings.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from perc_cpu import isolate
isolate()
from tope.quantum.perc.counterpoise_reference import counterpoise_jets
from tope.quantum.perc.adaptive_topology import physical_scores,observable_complexes,audit_omission

def run(system,forces=False):
    water=np.array([[0.,0.,0.],[.9572,0.,0.],[-.239,.927,0.]])
    if system=="water":
        z=[8,1,1]*3;R=np.concatenate([water+v for v in ([0,0,0],[2.8,0,0],[1.4,2.6,0])]);groups=[list(range(i,i+3)) for i in (0,3,6)]
        options=lambda s:{"charge":0,"spin":0}
    elif system=="electrolyte":
        z=[3,9,8,1,1];R=np.concatenate([[[0,0,0],[3.,0,0]],water+[0,2.1,0]]);groups=[[0],[1],[2,3,4]]
        options=lambda s:{"charge":int(0 in s)-int(1 in s),"spin":0}
    else:
        z=[1,1]*3;R=np.array([[0,0,x] for x in (0,.74,2,2.74,4,4.74)]);groups=[[0,1],[2,3],[4,5]]
        options=lambda s:{"charge":0,"spin":0}
    jets=counterpoise_jets(z,R,groups,method="rhf",basis="sto-3g",subset_options=options,forces=forces,max_order=3)
    cells=[s for s in jets if len(s)>1]
    bounds={s:{"energy":abs(jets[s]["energy"])} for s in cells}
    tol={"energy":.01}
    if forces:
        tol["force"]=.02
        for s in cells:bounds[s]["force"]=float(np.linalg.norm(jets[s]["forces"]))
    scores={o:physical_scores({s:bounds[s] for s in cells},{o:t}) for o,t in tol.items()}
    complexes=observable_complexes(len(groups),scores,{o:1. for o in tol})
    # Greedy promotion until sum of omitted absolute coefficient norms fits tolerance.
    active=set().union(*(c.active for c in complexes.values()))
    audit=audit_omission(cells,active,bounds,tol,tail_bounds={o:0. for o in tol})
    while not audit.passed:
        s=max(set(cells)-active,key=lambda s:max(bounds[s][o]/tol[o] for o in tol));active.add(s)
        audit=audit_omission(cells,active,bounds,tol,tail_bounds={o:0. for o in tol})
    return {"system":system,"method":"counterpoise RHF/STO-3G","units":"eV, eV/angstrom","candidate_count":len(cells),"retained_count":sum(s in active for s in cells),"bounds":audit.bounds,"passed":audit.passed,"reference_evaluated_all_subsets":True}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--system",choices=["water","electrolyte","hydrogen"],default="water");p.add_argument("--forces",action="store_true");p.add_argument("--output",type=Path);a=p.parse_args()
    report=run(a.system,a.forces);s=json.dumps(report,indent=2);print(s)
    if a.output:a.output.write_text(s+"\n")
    raise SystemExit(0 if report["passed"] else 1)
