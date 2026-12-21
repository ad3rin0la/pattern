"""Split conformal calibration with disjoint, family-specific IID draws."""
import json
import math
import torch
from tope.quantum.perc.angular import Committee,load_member


def measure(model,row):
    _,_,z,x,e,f=row
    z=torch.tensor(z)
    x=torch.tensor(x,dtype=torch.double)
    a,b,se,sf=model.moments(z,x)
    de=abs(a.item()-e)/len(z)
    df=(b-torch.tensor(f,dtype=torch.double)).abs()
    return [max(de/se.item(),df.max().item()/sf.item()),de,df.mean().item(),se.item(),sf.item()]


if __name__=="__main__":
    torch.set_num_threads(1)
    model=Committee([load_member(f"angular{i}.json") for i in range(3)])
    rows=list(map(json.loads,open("angular.jsonl")))
    assert len(rows)==468
    report={}
    for family in sorted(set(r[0] for r in rows)):
        cal=[measure(model,r)[0] for r in rows if r[:2]==[family,"cal"]]
        assert len(cal)==20
        q=sorted(cal)[math.ceil(.90*(len(cal)+1))-1]
        model.calibration[family]=q
    with open("calibration.json","w") as out:
        json.dump(model.calibration,out)
    for family,q in model.calibration.items():
        test=[measure(model,r) for r in rows if r[:2]==[family,"test"]]
        assert len(test)==20
        score,e,f,se,sf=torch.tensor(test,dtype=torch.double).T
        report[family]=dict(covered=int((score<=q).sum()),energy_mae=e.mean().item(),
            force_mae=f.mean().item(),mean_energy_radius=q*se.mean().item(),
            mean_force_radius=q*sf.mean().item())
    print(json.dumps(report,indent=2))
