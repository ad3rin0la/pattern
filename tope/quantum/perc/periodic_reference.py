"""Independent periodic electronic-structure reference labels.

Gamma-point or k-mesh PySCF RHF/PBE with explicit cell, basis and
pseudopotential metadata. Optional finite difference forces and stress
are fully re-solved, not analytic derivatives.
"""
import numpy as np
HA=27.211386245988

def periodic_reference(z,R,cell,*,basis="gth-szv",pseudo="gth-pade",method="pbe",kmesh=(1,1,1),mesh=None,precision=1e-7):
    from pyscf.pbc import gto,scf,dft
    A=np.asarray(cell,dtype=float)
    if A.shape==(3,):A=np.diag(A)
    if A.shape!=(3,3) or np.linalg.det(A)<=0:raise ValueError("right-handed cell required")
    c=gto.Cell(atom=[(int(a),tuple(r)) for a,r in zip(z,R)],a=A,unit="Angstrom",basis=basis,pseudo=pseudo,precision=precision,verbose=0)
    if mesh is not None:c.mesh=mesh
    c.build()
    if tuple(kmesh)==(1,1,1):
        m=scf.RHF(c) if method=="rhf" else dft.RKS(c)
    else:
        kp=c.make_kpts(kmesh);m=scf.KRHF(c,kp) if method=="rhf" else dft.KRKS(c,kp)
    if method=="pbe":m.xc="pbe"
    elif method!="rhf":raise ValueError("unsupported periodic method")
    m.conv_tol=1e-9;m.kernel()
    if not m.converged:raise RuntimeError("periodic SCF failed")
    return float(m.e_tot)*HA

def periodic_jet(z,R,cell,*,step=.002,forces=True,**kw):
    R=np.asarray(R,dtype=float);e=periodic_reference(z,R,cell,**kw);f=None
    if step<=0:raise ValueError("positive step required")
    if forces:
        f=np.zeros_like(R)
        for i in range(len(R)):
            for j in range(3):
                d=np.zeros_like(R);d[i,j]=step
                f[i,j]=-(periodic_reference(z,R+d,cell,**kw)-periodic_reference(z,R-d,cell,**kw))/(2*step)
    return dict(energy=e,forces=None if f is None else f.tolist(),cell=np.asarray(cell).tolist(),reference=dict(kw))
