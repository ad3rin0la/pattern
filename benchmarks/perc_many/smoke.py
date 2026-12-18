from tope.quantum.perc.many_body import ManyBody
from tope.quantum.perc.spin_teacher import SpinTeacher
import json
import torch

weights=json.load(open("many.json"))
torch.set_num_threads(1)
z=torch.ones(3,dtype=torch.long)
x=torch.tensor([[0.,0.,0.],[.88,0.,0.],[.44,.762,0.]],dtype=torch.double)
model=ManyBody(weights,1)
e,f=model.predict(z,x)
p=[2,0,1]
a,b=model.predict(z[p],x[p]+1.)
torch.testing.assert_close(e,a)
torch.testing.assert_close(f[p],b)
assert model.energy_score(z,x)[1]>=1
from reference import fci
corrected,force=model.adaptive(SpinTeacher(1)).evaluate(z,x)
assert abs(float(corrected)-fci(x.numpy(),z.tolist(),1))<1e-6
print(corrected,force)
