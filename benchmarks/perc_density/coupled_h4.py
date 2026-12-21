"""Coupled electronic/orbital relaxation of an ab initio H4 paired ansatz.

Two active electrons in two spatial orbitals, one frozen occupied orbital
and one external virtual. Optimize mixing of paired determinants and two
nonredundant active/virtual rotations. Electric-field perturbation probes
the coupled electronic/orbital response at fixed molecular geometry.
"""
import argparse
import json
from pathlib import Path
from types import ModuleType
import sys
import torch
from pyscf import gto,scf,ao2mo,lib

root=Path(__file__).resolve().parents[2]/"tope"/"quantum"
for name,path in [("_response_q",root),("_response_q.perc",root/"perc"),
                  ("_response_q.perc.compression",root/"perc"/"compression")]:
    package=ModuleType(name);package.__path__=[str(path)];sys.modules[name]=package
from _response_q.perc.coupled_response import optimize_coupled,coupled_response


def run(output):
    lib.num_threads(1);torch.set_num_threads(1)
    mol=gto.M(atom=[("H",(0,0,0)),("H",(0,0,.8)),("H",(.15,0,1.9)),
                    ("H",(.25,.1,3.1))],basis="sto-3g",unit="Angstrom",verbose=0)
    mf=scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:raise RuntimeError("RHF did not converge")
    C=torch.tensor(mf.mo_coeff)
    h=C.T@torch.tensor(mf.get_hcore())@C
    eri=torch.tensor(ao2mo.restore(1,ao2mo.kernel(mol,mf.mo_coeff),4))
    dip=C.T@torch.tensor(mol.intor("int1e_r",comp=3)[2])@C
    nuc=mol.energy_nuc()
    basis=torch.zeros(2,4,4,dtype=torch.double)
    basis[0,1,3]=basis[1,2,3]=1
    basis[0,3,1]=basis[1,3,2]=-1

    def energy(R,x,y):
        u=torch.matrix_exp(torch.einsum("k,kij->ij",y,basis))
        h1=u.T@(h+R[0]*dip)@u
        g=torch.einsum("pa,qb,rc,sd,pqrs->abcd",u,u,u,u,eri)
        core=nuc+2*h1[0,0]+g[0,0,0,0]
        def diagonal(i):
            return core+2*h1[i,i]+g[i,i,i,i]+4*g[0,0,i,i]-2*g[0,i,i,0]
        c,s=torch.cos(x[0]),torch.sin(x[0])
        return c*c*diagonal(1)+s*s*diagonal(2)+2*c*s*g[1,2,1,2]

    R=torch.tensor([.005],dtype=torch.double)
    x=torch.tensor([-.1],dtype=torch.double)
    y=torch.zeros(2,dtype=torch.double)
    frozen=optimize_coupled(lambda R,a,b:energy(R,a,y),R,x,torch.empty(0,dtype=x.dtype),
                           tolerance=1e-10)
    sol=optimize_coupled(energy,R,frozen.electronic,y,tolerance=1e-9,trust_radius=.2)
    if not sol.converged:raise RuntimeError("coupled solve did not converge")
    response=coupled_response(energy,R,sol,response_tolerance=1e-9)
    delta=1e-4
    neighbors=[optimize_coupled(energy,R+d,sol.electronic,sol.orbital,tolerance=1e-8)
               for d in (-delta,delta)]
    if not all(s.converged for s in neighbors):raise RuntimeError(f"neighbor solve failed: {neighbors}")
    v=[torch.cat((s.electronic,s.orbital)) for s in neighbors]
    fd=(v[1]-v[0])/(2*delta)
    r0=R.detach().requires_grad_(True)
    grad=torch.autograd.grad(energy(r0,sol.electronic,sol.orbital),r0)[0]
    params=torch.cat((sol.electronic,sol.orbital))
    # Independent energy difference along fully reoptimized branches.
    fd_force=-(neighbors[1].energy-neighbors[0].energy)/(2*delta)
    result=dict(model="H4 STO-3G paired CAS(2e,2o) plus two active/virtual orbital rotations",
                perturbation="electronic z-dipole coupling at fixed molecular geometry (nuclear dipole omitted)",
                field=float(R[0]),frozen_orbitals_energy=frozen.energy,
                optimized_energy=sol.energy,energy_lowering=frozen.energy-sol.energy,
                stationary_residual=sol.residual,response_residual=response.response_residual,
                parameter_response=response.parameter_response.flatten().tolist(),
                finite_difference_parameter_response=fd.tolist(),
                neighbor_stationary_residuals=[s.residual for s in neighbors],
                response_fd_error=float((fd-response.parameter_response.flatten()).norm()),
                generalized_force=float(-grad[0]),finite_difference_force=fd_force,
                force_fd_error=abs(float(-grad[0])-fd_force),
                relaxed_field_hessian=float(response.relaxed_hessian[0,0]),
                coordinates=params.tolist())
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("coupled_h4_results.json"))
    args=parser.parse_args()
    run(args.output)
