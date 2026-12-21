import time
import torch
from tope.quantum.perc.water import water_model, ActiveDMRG
from tope.quantum.perc.mlip import ACCELERATION

torch.set_num_threads(1)
z = torch.tensor([8,1,1])
x = torch.tensor([[0.,0,0],[.99,0,0],[-.19,.97,0]],dtype=torch.double)
model = water_model("cpp")
m = x.new_tensor([15.999,1.008,1.008])
v = torch.zeros_like(x)
v[1,0] = .002
t = time.perf_counter()
energies = []
for r,u,e,f in model.trajectory(z,x,v,m,.1,1000):
    energies.append(float(e + (m[:,None]*u.square()).sum()/(2*ACCELERATION)))
print("1000 steps seconds, NVE range eV, corrections", time.perf_counter()-t,
      max(energies)-min(energies),model.reference.cold+model.reference.warm)
for audit in (1,20):
    ref = ActiveDMRG(backend="cpp",audit=audit)
    t = time.perf_counter()
    e,f = ref(z,x)
    print("CAS water",float(e),f,ref.cold,ref.warm,time.perf_counter()-t)
    if audit==1:
        baseline = e,f
    else:
        torch.testing.assert_close((e,f),baseline,atol=2e-6,rtol=0)

x[1,0] = 1.05
print("score",model.score(z,x))
e,f = model.evaluate(z,x)
dx = torch.zeros_like(x)
dx[1,0] = 1e-5
fd = (model.evaluate(z,x-dx)[0]-model.evaluate(z,x+dx)[0])/2e-5
print("blended force",f[1,0].item(),fd.item())
assert abs(fd-f[1,0])<2e-5

model = water_model("cpp")
values = []
for r,u,e,f in model.trajectory(z,x,v,m,.1,12):
    values.append(float(e + (m[:,None]*u.square()).sum()/(2*ACCELERATION)))
print("12 adaptive steps NVE range eV, warm, cold",max(values)-min(values),
      model.reference.warm,model.reference.cold)
assert model.reference.warm > 0

for size in (6,10,14):
    z = torch.ones(size,dtype=torch.long)
    x = torch.zeros(size,3,dtype=torch.double)
    x[:,0] = torch.arange(size,dtype=torch.double)*1.3
    x[1::2,0] -= .5
    ref = ActiveDMRG(backend="cpp")
    t = time.perf_counter()
    e = ref.energy(z,x)
    x[-1,0] += .001
    warm = ref.energy(z,x)
    cold = ActiveDMRG(backend="cpp").energy(z,x)
    print(size,e,warm,cold,time.perf_counter()-t)
    assert abs(warm-cold)<1e-7
