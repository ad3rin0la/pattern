"""Breit-Pauli SOC integral reference via libcint/PySCF.

All-electron, real spatial orbitals; no ECP SOC or picture-change correction.
Raw integral convention: (pq|rs) has p,q on differentiated electron 1.
The two-electron ordered-pair operator includes spin-own and spin-other
terms; no additional factor 1/2 when contracting the ordered-pair RDM.
"""
import numpy as np

def breit_pauli_integrals(mol,C=None,*,max_ao=48):
    """Return three Hermitian one-electron and two-electron SOC components.

    PySCF's real p* cross p kernels are multiplied by i Z (nuclear) and
    -i (electron-electron), respectively, and alpha_fs^2/2. Component
    matrices multiply spin operators sigma/2, not Pauli matrices.
    """
    from pyscf import lib
    n=mol.nao_nr()
    if n>max_ao or mol.has_ecp():raise ValueError("small all-electron basis required")
    C=np.eye(n) if C is None else np.asarray(C)
    if C.ndim!=2 or C.shape[0]!=n or np.iscomplexobj(C):raise ValueError("real orbital coefficient matrix required")
    h=np.zeros((3,n,n))
    for a in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(a)):
            h+=mol.atom_charge(a)*mol.intor("int1e_prinvxp",comp=3)
    g=mol.intor("int2e_p1vxp1",comp=3,aosym="s1").reshape(3,n,n,n,n)
    scale=.5/lib.param.LIGHT_SPEED**2
    h=1j*scale*np.einsum("xpq,pi,qj->xij",h,C,C,optimize=True)
    g=-1j*scale*np.einsum("xpqrs,pi,qj,rk,sl->xijkl",g,C,C,C,C,optimize=True)
    if not np.allclose(h,h.conj().transpose(0,2,1),atol=1e-10) or not np.allclose(g,g.conj().transpose(0,2,1,4,3),atol=1e-10):
        raise RuntimeError("SOC integral symmetry violation")
    return h,g

def spin_orbital_soc(h,g,*,max_orbitals=16):
    """Return h[p,q], v[p,r,q,s] in interleaved spin-orbital order.

    H2=sum v[p,r,q,s] a+_p a+_r a_s a_q (ordered-pair convention).
    Spin-own and spin-other terms have relative weights 1 and 2.
    """
    h=np.asarray(h);g=np.asarray(g);n=h.shape[1]
    if h.shape!=(3,n,n) or g.shape!=(3,n,n,n,n) or n>max_orbitals:
        raise ValueError("invalid or oversized SOC integrals")
    S=.5*np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    eye=np.eye(2)
    hso=sum(np.kron(x,y) for x,y in zip(h,S))
    v=np.zeros((2*n,)*4,dtype=complex)
    for a in range(3):
        v+=np.einsum("pqrs,ij,kl->pirkqjsl",g[a],S[a],eye).reshape((2*n,)*4)
        v+=2*np.einsum("pqrs,ij,kl->pirkqjsl",g[a],eye,S[a]).reshape((2*n,)*4)
    return hso,v

def soc_transition(h,v,one,two):
    """Matrix element with one[p,q]=<a+_p a_q>, two[p,r,q,s]=<a+_p a+_r a_s a_q>."""
    if h.shape!=one.shape or v.shape!=two.shape:raise ValueError("transition RDM shape mismatch")
    return np.einsum("pq,pq",h,one)+np.einsum("prqs,prqs",v,two)
