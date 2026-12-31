"""Bounded molecular topology/precision comparison and spin-model stress test."""
import json,math
from itertools import product
import numpy as np
import torch
from .molecular_benchmark import operators,tt,mpo,jw
from .variational_resources import Chart,search_resources,target_values,ResourcePredictor
D=torch.float64
RECORDS=[]

def permutation_matrix(order):
    P=np.zeros((16,16))
    for c in product((0,1),repeat=4):
        old=sum(v<<(3-i) for i,v in enumerate(c));new=sum(c[k]<<(3-i) for i,k in enumerate(order));sgn=(-1)**sum(c[i]*c[j] for i in range(4) for j in range(i+1,4) if order.index(i)>order.index(j));P[new,old]=sgn
    return P

def evaluate(label,H,other,positions,reference=None):
    ids=[i for i in range(16) if ((i>>3)&1)+((i>>1)&1)==1 and ((i>>2)&1)+(i&1)==1];v,u=np.linalg.eigh(H[np.ix_(ids,ids)]);ref=np.zeros(16);ref[ids]=u[:,0]
    if reference is not None: ref=reference
    a=tt(ref,(2,)*4);full={'energy':H,**other};ws={k:mpo(v) for k,v in full.items()};tols={k:(1e-5 if k=='energy' else 1e-8 if 'residual' in k else 1e-4) for k in ws};targets=target_values(a,ws,tols)
    charts=[]
    for order in ((0,1,2,3),(0,2,1,3)):
        P=permutation_matrix(order);p=tt(P@ref,(2,)*4);w={k:mpo(P@z@P.T) for k,z in full.items()};cells=((0,1,2,3),);charts.append(Chart('interleaved' if order==(0,1,2,3) else 'spin_grouped',p,w,[positions[i] for i in order],cells,4))
    best,fits=search_resources(charts,targets,rank_caps=(1,2,4),precisions=('float32','float64'),steps=0,restarts=1,max_candidates=64,weights=(1.,.1,0.,.01,1e-5))
    for f in fits:
        feat=[max(f.ranks),sum(f.ranks),f.costs['geometry'],f.costs['topology'],32 if f.precision=='float32' else 64]
        score=max(f.contraction_errors[k]/tols[k] for k in tols)
        if math.isfinite(score):RECORDS.append((label,feat,score,f.feasible))
    return dict(case=label,reference_energy=float(ref@H@ref),reference_spin=float(ref@other['spin']@ref),reference_ranks=[z.shape[-1] for z in a[:-1]],reference_bytes=sum(z.numel()*z.element_size() for z in a),selected_chart=best.chart,ranks=best.ranks,precision=best.precision,bytes=best.costs['bytes'],geometry=best.costs['geometry'],topology=best.costs['topology'],errors=best.errors,contraction_precision=best.contraction_precision,contraction_errors=best.contraction_errors,feasible=sum(x.feasible for x in fits),evaluated=len(fits))

def run():
    rows=[]
    for R in (1.4,2.5,4.,6.):
        H,o=operators(R);h=1e-4;o['force']=-(operators(R+h)[0]-operators(R-h)[0])/(2*h)
        row=evaluate('H2 R='+str(R),H,o,[[0.],[0.],[R],[R]]);rows.append(row);print(json.dumps(row),flush=True)
    # Two-site, two-orbital Hubbard model: proxy for strong correlation, not metal data.
    a=[jw(4,k) for k in range(4)];n=[z.T@z for z in a];I=np.eye(16);sz=[.5*(n[2*i]-n[2*i+1]) for i in range(2)];sp=[a[2*i].T@a[2*i+1] for i in range(2)];splus=sum(sp);S2=sum(sz)@sum(sz)+.5*(splus@splus.T+splus.T@splus);spin=sz[0]@sz[1]+.5*(sp[0]@sp[1].T+sp[0].T@sp[1]);na=n[0]+n[2];nb=n[1]+n[3];o={'spin':spin,'charge':n[0]+n[1],'spin_residual':S2@S2,'number_residual':(na-I)@(na-I)+(nb-I)@(nb-I)}
    hop=sum(a[i].T@a[i+2]+a[i+2].T@a[i] for i in range(2));onsite=n[0]@n[1]+n[2]@n[3]
    for U in (2.,8.,20.):
        row=evaluate('Hubbard U/t='+str(U),-hop+U*onsite,o,[[0.],[0.],[1.],[1.]]);rows.append(row);print(json.dumps(row),flush=True)
    return rows
if __name__=='__main__':
    from pathlib import Path
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default='benchmark_results.json');args=p.parse_args()
    torch.set_num_threads(1);rows=run();out=Path(args.output);out.write_text(json.dumps(rows,indent=2)+'\n')
    h=[r for r in RECORDS if r[0].startswith('H2')];test=[r for r in RECORDS if r[0].startswith('Hubbard')]
    predictor=ResourcePredictor().fit([r[1] for r in h],[r[2] for r in h],[r[0] for r in h],['H2 R=6.0'])
    pred=predictor.predict([r[1] for r in test]);truth=torch.tensor([r[2] for r in test],dtype=D);info=dict(train_groups=3,calibration_groups=1,test_groups=3,test_candidates=len(test),empirical_upper_coverage=float((pred>=truth).double().mean()),feasible_candidates=sum(r[3] for r in test),predicted_feasible=int((pred<=1).sum()),false_predicted_feasible=int(((pred<=1)&(truth>1)).sum()),note='Ranking only; acceptance always independently audited. Tiny cross-family benchmark, no statistical guarantee.')
    out.with_name('predictor_results.json').write_text(json.dumps(info,indent=2)+'\n');print(info)
