import json
import torch
from tope.quantum.perc.dmrg_teacher import DMRGTeacher
from tope.quantum.perc.hydrogen import HydrogenCCANN

torch.set_num_threads(1)
z = torch.ones(4,dtype=torch.long)
r = torch.tensor([[0.,0.,0.],[.74,0.,0.],[0.,3.,0.],[.74,3.,0.]],dtype=torch.double)
ref = DMRGTeacher().energy(z,r)
print(ref,flush=True)
model = HydrogenCCANN().double()
with open("h2.json") as src:
    model.load_state_dict({k:torch.tensor(v,dtype=torch.double) for k,v in json.load(src).items()})
print(model.predict(z,r)[0].item())
