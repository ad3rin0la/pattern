from tope.quantum.perc.spin_teacher import SpinTeacher
from reference import fci
import json,torch
torch.set_num_threads(1)
for ms in (0,2,1):
    for i in range(25 if ms==2 else 4):
        x=torch.zeros((3 if ms==1 else 2,3),dtype=torch.double)
        x[1,0]=.51+.14*i
        if ms==1: x[2,0]=-1.04
        z=[1]*len(x)
        e=SpinTeacher(ms).energy(torch.tensor(z),x)
        assert abs(e-fci(x.numpy(),z,ms))<1e-6
        print(json.dumps([z,x.tolist(),ms,e]),flush=True)
