"""Train PERC on a curated JSONL energy/force data set; no labels bundled."""
import argparse
import json
from pathlib import Path
from perc_cpu import isolate

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--order",type=int,default=3)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--isolated",action="store_true")
    args=p.parse_args()
    if args.isolated:isolate()
    import torch
    from tope.quantum.perc.metal_training import load_records,train_grouped
    torch.set_num_threads(args.threads)
    model,report=train_grouped(load_records(args.dataset),epochs=args.epochs,order=args.order,seed=args.seed)
    torch.save({"state_dict":model.state_dict(),"metadata":report},args.checkpoint)
    args.report.write_text(json.dumps(report,indent=2))

if __name__=="__main__":main()
