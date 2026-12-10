"""Score independent reaction/spin-gap predictions with explicit stoichiometry.

JSON manifest: {"dataset": "...", "cases": [{"id": "...",
"reference_kcal_mol": 12.3, "terms": {"speciesA": -1, "speciesB": 1}}]}.
Predictions JSON: {"speciesA": energy_hartree, ...}. All energies must use
the same physical/reference convention for every stoichiometric reaction.
Missing predictions are failures, not silently removed.
"""
import argparse,json,math,statistics
from pathlib import Path

def score(manifest,predictions):
    rows=[]
    ids=set()
    for c in manifest["cases"]:
        if c["id"] in ids or not c["terms"]:raise ValueError("invalid manifest")
        ids.add(c["id"])
        try:
            ref=float(c["reference_kcal_mol"])
            value=627.509474*sum(float(v)*float(predictions[k]) for k,v in c["terms"].items())
            if not math.isfinite(value) or not math.isfinite(ref):raise ValueError("nonfinite")
            rows.append(dict(id=c["id"],status="ok",prediction_kcal_mol=value,error_kcal_mol=value-ref))
        except (KeyError,ValueError,TypeError) as e:
            rows.append(dict(id=c["id"],status="failed",error=str(e)))
    e=[r["error_kcal_mol"] for r in rows if r["status"]=="ok"]
    return dict(dataset=manifest["dataset"],n_total=len(rows),n_success=len(e),
                mae=statistics.mean(map(abs,e)) if e else None,
                rmse=math.sqrt(statistics.mean(x*x for x in e)) if e else None,
                max_abs=max(map(abs,e)) if e else None,cases=rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("manifest",type=Path);p.add_argument("predictions",type=Path)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=score(json.loads(a.manifest.read_text()),json.loads(a.predictions.read_text()))
    a.output.write_text(json.dumps(r,indent=2))
    return int(r["n_total"]!=r["n_success"] or r["n_total"]==0)
if __name__=="__main__":raise SystemExit(main())
