import math
import torch
import pytest
from tope.quantum.perc.compression.variational_resources import *
from tope.quantum.perc.compression.observable_resources import product_observable, _expect
D=torch.float64
I=torch.eye(2,dtype=D); Z=torch.diag(torch.tensor([1.,-1.],dtype=D)); X=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
def op(a,b):return (a[None,None],b[None,None])
def bell():
 a=torch.eye(2,dtype=D).reshape(1,2,2)/2**.5;b=torch.eye(2,dtype=D).reshape(2,2,1);return a,b

def test_variational():
 a=bell();w={'Z0':op(Z,I)};t=target_values(a,w,{'Z0':1e-8});c=Chart('bell',a,w,[[0.],[1.]])
 b=fit_cores(c,t,caps=(1,),steps=0,restarts=1);f=fit_cores(c,t,caps=(1,),steps=100,restarts=4)
 assert not b.feasible and f.feasible and f.ranks==(1,)
 print('bell',b.errors,f.errors, f.costs)

def test_exact_charge():
 physical=(((0,0),(1,0)),((0,0),(0,1)),((0,0),(1,0)),((0,0),(0,1)))
 lay=path_layout(physical,[(1,1,0,0),(0,0,1,1)])
 a=tuple(torch.ones(len(lay.bonds[i]),2,len(lay.bonds[i+1]),dtype=D) for i in range(4))
 N=torch.diag(torch.tensor([0.,1.],dtype=D));Q=torch.diag(torch.tensor([1.,0.],dtype=D))
 # Exact projector onto one alpha and one beta, sum of four product terms via direct check.
 w={'local':tuple(z[None,None] for z in [N,I,I,I])}
 f=fit_cores(Chart('sector',a,w,[[0.],[0.],[1.],[1.]],layout=lay),[Target('local',.5,1e-8)],restarts=4)
 assert f.feasible
 state=f.cores[0]
 for b in f.cores[1:]:state=torch.tensordot(state,b,dims=([-1],[0]))
 state=state.squeeze(0).squeeze(-1)
 for config in __import__('itertools').product((0,1),repeat=4):
  if config[0]+config[2]!=1 or config[1]+config[3]!=1:assert state[config]==0
 print('charge',f.ranks,f.errors)

def test_precision_and_joint():
 a=bell();w={'Z0':op(Z,I)};t=target_values(a,w,{'Z0':1e-6});c=Chart('bell',a,w,[[0.],[1.]],cells=((0,1),),interaction_order=2)
 p,e=search_resources([c],t,rank_caps=(1,2),steps=100,restarts=4);assert p.ranks==(1,) and p.feasible
 assert abs(complex(contract_fit(p,w)['Z0'].item())-t[0].value)<=t[0].tolerance
 assert any(z.precision=='float32' for z in e) and any(z.precision=='float64' for z in e)
 print('joint',p.precision,p.costs,p.errors)

def test_conservative():
 r=torch.tensor([.43],dtype=D);fs=[lambda x:(x*x).sum(),lambda x:((x-1)**2).sum()+.3];s=[lambda x:x[0]]
 e,f,w=conservative_energy(r,fs,s);h=1e-5
 fd=-(conservative_energy(r+h,fs,s)[0]-conservative_energy(r-h,fs,s)[0])/(2*h)
 assert abs(float((f-fd).detach()))<1e-8 and abs(float(w.sum().detach())-1)<1e-12
 print('force',float(f),float(fd.detach()),abs(float((f-fd).detach())))

def test_predictor():
 p=ResourcePredictor().fit([[1],[2],[3],[4]],[3.,2.,1.,.5],['A','A','B','B'],['B']);q=p.predict([[3],[4]]);assert torch.all(q+1e-12>=torch.tensor([1.,.5]));print('predictor',q)

def test_infeasible():
 a=bell();w={'ZZ':op(Z,Z),'XX':op(X,X)};t=target_values(a,w,{'ZZ':1e-8,'XX':1e-8});c=Chart('bell',a,w,[[0.],[1.]])
 with pytest.raises(ValueError,match='no audited feasible'):search_resources([c],t,rank_caps=(1,),steps=50,restarts=3)

def test_interaction_order_audit():
 # Full energy is ZZ. A chart pretending it is zero cannot pass even if
 # it can match other targets; full audit is a separate operator constraint.
 a=bell();full={'E':op(Z,Z)};t=target_values(a,full,{'E':1e-8})
 c=Chart('body_order',a,full,[[0.],[1.]],cells=((0,1),),interaction_order=2)
 charts,targets=order_charts(c,{1:{'E':op(Z*0,I)},2:full},t)
 p,allfit=search_resources(charts,targets,rank_caps=(1,2),precisions=('float64',),steps=40,restarts=2)
 assert p.interaction_order==2 and all(not x.feasible for x in allfit if x.interaction_order==1)
 assert set(contract_fit(p,charts[1].operators))=={'E'} and set(contract_fit(p,charts[1].operators,include_audits=True))=={'E','full::E'}
