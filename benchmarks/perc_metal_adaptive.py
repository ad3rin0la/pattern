"""Train adaptive metal potentials or joint candidate controller from JSONL."""
import argparse,json
from pathlib import Path
from perc_cpu import isolate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("--mode",choices=("potential","joint"),default="potential")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--energy-tolerance",type=float,default=.04336)
    p.add_argument("--force-tolerance",type=float,default=.1)
    p.add_argument("--isolated",action="store_true")
    a=p.parse_args()
    if a.isolated:isolate()
    import torch
    torch.set_num_threads(1)
    if a.mode=="potential":
        from tope.quantum.perc.metal_training import load_records
        from tope.quantum.perc.metal_adaptive import train_adaptive
        m,report=train_adaptive(load_records(a.dataset),epochs=a.epochs)
    else:
        from tope.quantum.perc.metal_joint import train_metal_joint
        rows=[json.loads(l) for l in a.dataset.read_text().splitlines() if l.strip()]
        m,report=train_metal_joint(rows,et=a.energy_tolerance,ft=a.force_tolerance,epochs=a.epochs)
    torch.save(dict(state_dict=m.state_dict(),metadata=report),a.checkpoint)
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(a.report.read_text())
if __name__=="__main__":main()
