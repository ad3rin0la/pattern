"""Uncalibrated challenge outside the five fitted composition families."""
from angular_data import label,geometry
from calibrate import measure,Committee,load_member
import numpy as np
import torch

torch.set_num_threads(1)
model=Committee([load_member(f"angular{i}.json") for i in range(3)])
rng=np.random.default_rng(9901)
for name,z,geoms in [
    ("H2He",[1,1,2],[geometry("bend",rng) for _ in range(10)]),
    ("bent H3",[1]*3,[np.array([[0.,0,0],[.88,0,0],[.44,.762,0]])]),
    ("wide H4",[1]*4,[np.array([[0.,0,0],[.89,0,0],[0,1.12,0],[.89,1.12,0]])])]:
    errors=[measure(model,[name,"challenge",*label(x,z)])[1:3] for x in geoms]
    print(name,np.mean(errors,axis=0))
