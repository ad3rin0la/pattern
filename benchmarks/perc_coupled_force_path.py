"""Static H2 molecular stretch, exact nonlinear sheaf forces, atomic units.
Real STO-3G integrals; geometry-dependent illustrative environment.
Independent re-solved finite differences at every point. Not CA chemistry.
"""
import argparse,json
from pathlib import Path
import torch
from perc_cpu import isolate
isolate()
from tope.quantum.perc import coupled_molecular_forces
D=torch.double
def environment(r,X,mol):
    d=torch.linalg.vector_norm(r[1]-r[0])
    return dict(K=(1.4+.05*d).reshape(1,1),b=(.2+.01*d).reshape(1),
      W=(.08*d*torch.diag(r.new_tensor([1.,-1.])))[None],quartic=(.6+.02*d).reshape(1),
      beta=(.2+.01*d).reshape(1),delta_h=.01*d*r.new_tensor([[0.,1.],[1.,0.]]),extra_energy=.005*d.square())
def run():
    torch.set_num_threads(1);rows=[]
    ref={v['distance_bohr']:v for v in json.loads(Path(__file__).with_name('independent_coupled_h2_reference.json').read_text())['rows']}
    for d in (1.2,1.4,1.8,2.5,3.0):
        R=torch.tensor([[0.,0.,0.],[0.,0.,d]],dtype=D);dr=torch.zeros_like(R);dr[1,2]=1e-4
        def calc(R):return coupled_molecular_forces([1,1],R,environment,solver_options=dict(cap=2,tol=1e-8))
        a=calc(R);fd=float(-(calc(R+dr)["energy"]-calc(R-dr)["energy"])/(2e-4));f=float(a["forces"][1,2]);err=abs(f-fd)
        rows.append(dict(distance_bohr=d,energy_Ha=float(a["energy"]),force_Ha_per_bohr=f,finite_difference=fd,force_error=err,
             electronic_residual=a["result"].electronic_residual,stalk_residual=a["result"].stalk_residual,energy_parity=a["energy_parity"]))
        rows[-1]['independent_energy_error_Ha']=abs(float(a['energy'])-ref[d]['energy_Ha'])
        rows[-1]['independent_force_error']=abs(f-ref[d]['fd_half_step'])
        if err>2e-6 or rows[-1]['independent_energy_error_Ha']>1e-7 or rows[-1]['independent_force_error']>2e-6:raise RuntimeError('molecular path force audit failed')
    return dict(scope="H2 real molecular integrals; illustrative nonlinear environment; exact fixed chart",rows=rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    s=json.dumps(run(),indent=2,allow_nan=False);print(s);a.output.write_text(s+"\n")
