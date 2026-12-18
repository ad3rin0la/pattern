"""Independent draws per family. Central differences in angstrom."""
import json
import numpy as np
from angular_reference import fci


def geometry(family, rng):
    a,b = rng.uniform(.64,1.65,2)
    if family == "bend":
        t = rng.uniform(.95,3.09)
        return np.array([[a,0,0],[0,0,0],[b*np.cos(t),b*np.sin(t),0]])
    if family == "skew":
        u,v = rng.uniform(-.22,.22,2)
        return np.array([[0,0,0],[a,0,0],[u,b,0],[a+u,b,v]])
    return np.array([[0.,0,0],[rng.uniform(.53,2.9),0,0]])


def label(x,z):
    energy = lambda r: fci(r,z,sum(z)%2)
    f = np.zeros_like(x)
    for i in range(1,len(x)):
        for j in range(3):
            if not x[:,j].any():
                continue
            d = np.zeros_like(x)
            d[i,j] = 1e-4
            f[i,j] = (energy(x-d)-energy(x+d))/2e-4
    f[0] = -f.sum(0)
    return [z,x.tolist(),energy(x),f.tolist()]


if __name__ == "__main__":
    for k,(name,z) in enumerate([("bend",[1]*3),("skew",[1]*4),("hh",[1,1]),("heh",[2,1]),("hehe",[2,2])]):
        for j,(split,count) in enumerate([("fit",80 if k<2 else 36),("cal",20),("test",20)]):
            rng = np.random.default_rng(3901+100*k+j)
            for _ in range(count):
                print(json.dumps([name,split,*label(geometry(name,rng),z)]),flush=True)
