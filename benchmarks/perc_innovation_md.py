"""Standalone PyTorch training and transfer benchmark with synthetic dipoles."""
import argparse
import importlib
from pathlib import Path
import sys
import types
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu', choices=['cpu','cuda','mps'])
    args = parser.parse_args()
    # Load only the Torch response modules without optional graph dependencies.
    pkg = types.ModuleType('_perc_response')
    pkg.__path__ = [str(Path(__file__).resolve().parents[1]/'tope/quantum/perc')]
    sys.modules[pkg.__name__] = pkg
    engine = importlib.import_module('_perc_response.innovation_md')
    torch.manual_seed(27)
    torch.set_num_threads(2)
    model = engine.TemporalGenerator(5,3,16,2,slots=4).to(args.device)
    opt = torch.optim.Adam(model.parameters(),lr=.01)

    def batch(n, offset):
        build = engine.PolarizableBonds([(2*i,2*i+1) for i in range(n)], [1.]*n, .5, 4)
        seq = []
        for t in range(4):
            r = torch.zeros(2*n,3,device=args.device)
            r[1::2,0] = torch.linspace(1.,2.,n,device=args.device)+offset+t*.005
            inputs = build(r)
            seq.append((inputs,inputs[1]*.5))
        return build,r,seq

    train = batch(16,0.)[-1]
    build,r,test = batch(64,.013)
    with torch.no_grad():
        start = float(engine.sequence_loss(model,test))
    for _ in range(100):
        opt.zero_grad()
        loss = engine.sequence_loss(model,train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        print('held-out residual MSE before/after',start,float(engine.sequence_loss(model,test)))
    provider = engine.InnovationProvider(model,build,portable=True,tol=1e-5)
    old = None
    for name,positions in [('cold',r),('replay',r),('moved',r*1.01)]:
        _,_,old = provider(positions,old)
        out = old.response
        print(name,'rank',int(out.ranks.sum()),'fallback',int(out.fallback.sum()),
              'max residual',float(out.residual.max()))


if __name__ == '__main__':
    main()
