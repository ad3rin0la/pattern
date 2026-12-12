"""Manifest-driven independent molecular/periodic reference dataset.

Each record declares family/split, geometry, basis and method, plus
fragment charges/spins/active spaces as applicable. A failure stays a
failure; no lower-level label is substituted for a high-level method.
"""
import argparse,json
from pathlib import Path
from perc_cpu import isolate
isolate()
from tope.quantum.perc.counterpoise_reference import counterpoise_jets,block2_factory
from tope.quantum.perc.periodic_reference import periodic_jet

def main():
    from pyscf import lib
    lib.num_threads(1)
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--failures",type=Path,required=True)
    p.add_argument("--block2");p.add_argument("--bond-dim",type=int,default=256);a=p.parse_args()
    cfg=json.loads(a.manifest.read_text());groups={};ids=set();rows=[];errors=[]
    for r in cfg:
        if r["id"] in ids or r["split"] not in ("train","validation","test") or groups.setdefault(r["family"],r["split"])!=r["split"]:raise ValueError("id or family split leakage")
        ids.add(r["id"])
    factory=block2_factory(a.block2,bond_dim=a.bond_dim) if a.block2 else None
    for r in cfg:
        try:
            method=r["method"];options=dict(r.get("options",{}))
            if r["kind"]=="periodic":
                data=periodic_jet(r["z"],r["positions"],r["cell"],method=method,**options)
            elif r["kind"]=="fragment":
                table={tuple(x["subset"]):x["options"] for x in r.get("subset_options",[])}
                charges=r.get("fragment_charges",[0]*len(r["fragments"]))
                spins=r.get("fragment_spins",[0]*len(r["fragments"]))
                def opts(s):
                    if any(spins[i] for i in s) and s not in table:
                        raise ValueError("explicit spin coupling for open-shell subset required")
                    q=dict(charge=sum(charges[i] for i in s),spin=0)
                    q.update(table.get(s,{}))
                    if method.startswith("dmrg"):q["dmrg_factory"]=factory
                    return q
                jets=counterpoise_jets(r["z"],r["positions"],r["fragments"],method=method,subset_options=opts,**options)
                data=dict(coefficients=[dict(sites=list(s),**{k:v.tolist() if hasattr(v,"tolist") else v for k,v in j.items()}) for s,j in jets.items()])
            else:raise ValueError("unknown dataset kind")
            rows.append(dict(r,results=data))
        except Exception as exc:
            error=dict(id=r["id"],method=r["method"],error=str(exc));errors.append(error);print(json.dumps(error),flush=True)
        a.output.write_text("\n".join(json.dumps(x) for x in rows)+"\n")
        a.failures.write_text(json.dumps(errors,indent=2))
    print(json.dumps(dict(success=len(rows),failed=len(errors))))
    if not rows:raise RuntimeError("no successful reference labels")
if __name__=="__main__":main()
